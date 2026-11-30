//! PL6 (C3, P6): the planner for "half mode with exchange" (class B of the C3 notes, 141 programs, among them
//! FSR xbox_06/08/09 and the culling chain lib_cs_01451 / 01461). Planner only: no translation uses it yet.
//!
//! In half mode a console wave64 runs as two hardware subgroups of 32. Whatever needs one value per console wave
//! (a vote whose scalar escapes, SCC / ballot / count used as data, a first-lane read of a value that is not
//! uniform, a reduction) gets it from an exchange: each half's subgroup op, then the two words through a 2-dword
//! LDS slot per console wave with a workgroup barrier on each side. A barrier must be reached by every invocation
//! of the workgroup, so an exchange is only allowed at an *all-lane point*:
//!
//! * EXEC is the dispatch's EXEC there (every lane the wave started with, `Exec::Full`) on every path, and
//! * the point is not inside a region a half may take differently from the other half: after a branch on a
//!   scalar that depends on lanes (a vote, EXEC, VCC, a first-lane read; `Uni::Var`) and before that branch's
//!   immediate post-dominator, or after an EXEC branch (`s_cbranch_execz/nz`) taken with partial EXEC.
//!
//! The planner refuses (the program keeps the round emulation) when an exchange site or an `s_barrier` of the
//! program is not at an all-lane point: a barrier one half skips is a GPU hang (the device loss of runs
//! 121-124). It never guesses.

use crate::ir::{base_op, Insn, Kind, Operand};
use crate::w64_emulate_opt::{self as opt, Pos, Sb, BIT_SCC, BIT_VCC};

/// EXEC, relative to the dispatch's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Exec {
    Full,
    Part,
}

#[derive(Clone, Debug, PartialEq)]
struct State {
    exec: Exec,
    /// SGPRs (and VCC, SCC at BIT_VCC / BIT_SCC) whose value may differ between the two halves.
    var: Sb,
    /// SGPRs holding a copy of the full EXEC (a restore makes EXEC full again).
    saved_full: Sb,
}

impl State {
    fn entry() -> Self {
        State { exec: Exec::Full, var: Sb::default(), saved_full: Sb::default() }
    }

    fn join(&self, o: &State) -> State {
        State {
            exec: if self.exec == Exec::Full && o.exec == Exec::Full { Exec::Full } else { Exec::Part },
            var: self.var | o.var,
            saved_full: self.saved_full & o.saved_full,
        }
    }
}

fn special(x: &Operand) -> Option<&str> {
    match &x.kind {
        Kind::Special(t) => Some(t),
        _ => None,
    }
}

fn sb_of(x: &Operand) -> Sb {
    match &x.kind {
        Kind::Sgpr { r, n } => Sb::range(*r, r + (*n).max(1)),
        Kind::Special(t) if t.starts_with("vcc") => Sb::bit(BIT_VCC),
        _ => Sb::default(),
    }
}

fn writes_exec(ins: &Insn, op: &str) -> bool {
    op.contains("saveexec") || op.contains("wrexec") || op.starts_with("v_cmpx")
        || ins.args.first().and_then(special).is_some_and(|t| t.starts_with("exec"))
}

fn reads_exec_operand(ins: &Insn) -> bool {
    ins.args.iter().skip(1).any(|x| special(x).is_some_and(|t| t.starts_with("exec")))
}

/// One instruction on the state.
fn step(st: &mut State, ins: &Insn) {
    let op = base_op(&ins.op);
    let m = opt::meta(&ins.op);
    let (rd, mw, _) = opt::scalar_rw(ins, &m);
    let var_in = (rd & st.var).any() || reads_exec_operand(ins) || op.contains("saveexec");
    // Results that depend on lanes: vector ops writing scalars (compares, first-lane reads, readlane), anything
    // reading a lane-dependent scalar or EXEC.
    let var_out = var_in || op.starts_with("v_");
    let src = ins.args.get(1);
    let src_saved_full = src.is_some_and(|x| (sb_of(x) & st.saved_full).any() && sb_of(x).any() && (sb_of(x) & !st.saved_full).lo == 0);
    let mut saved_now = Sb::default();
    if writes_exec(ins, op) {
        let old = st.exec;
        let new = match op {
            "s_mov_b64" | "s_mov_b32" if src_saved_full => Exec::Full,
            "s_or_b64" | "s_or_b32" if ins.args.iter().skip(1).any(|x| { let s = sb_of(x); s.any() && (s & !st.saved_full).lo == 0 }) => Exec::Full,
            "s_or_saveexec_b64" | "s_or_saveexec_b32" if src_saved_full => Exec::Full,
            _ => Exec::Part,
        };
        if op.contains("saveexec") && old == Exec::Full {
            if let Some(d) = ins.args.first() {
                saved_now = sb_of(d);
            }
        }
        st.exec = new;
    } else if (op == "s_mov_b64" || op == "s_mov_b32") && ins.args.get(1).and_then(special).is_some_and(|t| t.starts_with("exec")) && st.exec == Exec::Full {
        if let Some(d) = ins.args.first() {
            saved_now = sb_of(d);
        }
    }
    // Writes.
    let mut w = mw;
    w.hi &= !0; // keep VCC / SCC / M0 bits
    if var_out {
        st.var |= w;
    } else {
        st.var = st.var & !w;
    }
    st.saved_full = (st.saved_full & !w) | saved_now;
}

/// The plan of a program.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HalfPlan {
    /// Before each instruction: an all-lane point.
    pub all_lane: Vec<Vec<bool>>,
    /// The exchange sites, each at an all-lane point.
    pub sites: Vec<Pos>,
    /// Workgroup barriers the exchanges add: two per site.
    pub barriers: usize,
}

/// Immediate post-dominators (`None`: the exit, or no path to an exit).
fn ipdoms(succ: &[Vec<usize>]) -> Vec<Option<usize>> {
    let n = succ.len();
    let words = (n + 64) / 64;
    let exit = n; // a virtual exit after every block without successors
    let full: Vec<u64> = vec![u64::MAX; words];
    let mut pd: Vec<Vec<u64>> = vec![full; n + 1];
    let set = |v: &mut Vec<u64>, i: usize| v[i / 64] |= 1 << (i % 64);
    pd[exit] = vec![0; words];
    set(&mut pd[exit], exit);
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let ss: Vec<usize> = if succ[b].is_empty() { vec![exit] } else { succ[b].clone() };
            let mut acc = vec![u64::MAX; words];
            for s in ss {
                for (a, x) in acc.iter_mut().zip(&pd[s]) {
                    *a &= *x;
                }
            }
            set(&mut acc, b);
            if acc != pd[b] {
                pd[b] = acc;
                changed = true;
            }
        }
    }
    let has = |v: &Vec<u64>, i: usize| v[i / 64] >> (i % 64) & 1 == 1;
    (0..n)
        .map(|b| {
            // The strict post-dominator that every other strict post-dominator of b post-dominates.
            let cands: Vec<usize> = (0..n).filter(|&c| c != b && has(&pd[b], c)).collect();
            cands.iter().copied().find(|&c| cands.iter().all(|&o| o == c || has(&pd[c], o)))
        })
        .collect()
}

/// Plans the exchanges of a program: `sites` are the positions that need one value per console wave (from the
/// lane-local survey's blockers of class B). `Err`: why the program must keep the round emulation.
pub fn plan(blocks: &[&[Insn]], succ: &[Vec<usize>], sites: &[Pos]) -> Result<HalfPlan, String> {
    let n = blocks.len();
    if n == 0 {
        return Ok(HalfPlan::default());
    }
    // ---- EXEC and lane-dependent scalars, forward ----
    let mut entry: Vec<Option<State>> = vec![None; n];
    entry[0] = Some(State::entry());
    let mut work = vec![0usize];
    let mut guard = 0usize;
    while let Some(b) = work.pop() {
        guard += 1;
        if guard > 64 * n + 64 {
            return Err("the half-mode analysis does not settle".into());
        }
        let mut st = entry[b].clone().expect("queued with a state");
        for ins in blocks[b] {
            step(&mut st, ins);
        }
        for &s in &succ[b] {
            let new = match &entry[s] {
                Some(o) => o.join(&st),
                None => st.clone(),
            };
            if entry[s].as_ref() != Some(&new) {
                entry[s] = Some(new);
                work.push(s);
            }
        }
    }
    // ---- regions a half may take on its own ----
    let ipd = ipdoms(succ);
    let mut divergent = vec![false; n];
    for b in 0..n {
        let Some(st0) = &entry[b] else { continue };
        let Some(term) = blocks[b].last() else { continue };
        let op = base_op(&term.op);
        let mut st = st0.clone();
        for ins in &blocks[b][..blocks[b].len() - 1] {
            step(&mut st, ins);
        }
        let split = match op {
            "s_cbranch_scc0" | "s_cbranch_scc1" => (st.var & Sb::bit(BIT_SCC)).any(),
            "s_cbranch_vccz" | "s_cbranch_vccnz" => true,
            "s_cbranch_execz" | "s_cbranch_execnz" => st.exec == Exec::Part,
            _ => false,
        };
        if !split || succ[b].len() < 2 {
            continue;
        }
        // Everything reachable from the branch before its immediate post-dominator.
        let stop = ipd[b];
        let mut stack: Vec<usize> = succ[b].clone();
        let mut seen = vec![false; n];
        while let Some(x) = stack.pop() {
            if Some(x) == stop || seen[x] {
                continue;
            }
            seen[x] = true;
            divergent[x] = true;
            stack.extend(succ[x].iter().copied());
        }
    }
    // ---- all-lane points ----
    let mut all_lane: Vec<Vec<bool>> = blocks.iter().map(|b| vec![false; b.len()]).collect();
    for b in 0..n {
        let Some(st0) = &entry[b] else { continue };
        let mut st = st0.clone();
        for (i, ins) in blocks[b].iter().enumerate() {
            all_lane[b][i] = st.exec == Exec::Full && !divergent[b];
            step(&mut st, ins);
        }
    }
    for (b, blk) in blocks.iter().enumerate() {
        for (i, ins) in blk.iter().enumerate() {
            if base_op(&ins.op) == "s_barrier" && !all_lane[b][i] {
                return Err(format!("s_barrier at 0x{:x} is inside divergence (a half could skip it)", ins.pc));
            }
        }
    }
    for &(b, i) in sites {
        if !all_lane.get(b).and_then(|r| r.get(i)).copied().unwrap_or(false) {
            let pc = blocks.get(b).and_then(|r| r.get(i)).map_or(0, |x| x.pc);
            return Err(format!("the exchange at 0x{pc:x} is not at an all-lane point"));
        }
    }
    Ok(HalfPlan { all_lane, sites: sites.to_vec(), barriers: 2 * sites.len() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_line;

    fn blocks(src: &[&[&str]]) -> Vec<Vec<Insn>> {
        let mut pc = 0;
        src.iter()
            .map(|b| {
                b.iter()
                    .map(|l| {
                        let mut i = parse_line(&format!("\t{l}")).expect("instruction");
                        i.pc = pc;
                        pc += 4;
                        i
                    })
                    .collect()
            })
            .collect()
    }

    fn run(src: &[&[&str]], succ: &[&[usize]], sites: &[Pos]) -> Result<HalfPlan, String> {
        let bl = blocks(src);
        let refs: Vec<&[Insn]> = bl.iter().map(Vec::as_slice).collect();
        let succ: Vec<Vec<usize>> = succ.iter().map(|s| s.to_vec()).collect();
        plan(&refs, &succ, sites)
    }

    #[test]
    fn straight_line_code_is_all_lane() {
        let p = run(&[&["v_readfirstlane_b32 s4, v1", "s_barrier", "s_endpgm"]], &[&[]], &[(0, 0)]).expect("plan");
        assert!(p.all_lane[0].iter().all(|&x| x));
        assert_eq!(p.barriers, 2);
    }

    /// if (v1 < v2) { ... } with the restore at the join: inside is partial, after it all lanes again.
    const IF: [&[&str]; 3] = [
        &["v_cmp_lt_f32_e64 s[8:9], v1, v2", "s_and_saveexec_b64 s[10:11], s[8:9]", "s_cbranch_execz 1"],
        &["v_add_f32_e32 v3, v3, v1", "s_branch 0"],
        &["s_or_b64 exec, exec, s[10:11]", "v_readfirstlane_b32 s4, v3", "s_endpgm"],
    ];

    #[test]
    fn an_if_is_partial_inside_and_full_after_the_restore() {
        let p = run(&IF, &[&[2, 1], &[2], &[]], &[(2, 1)]).expect("plan");
        assert!(!p.all_lane[1][0], "inside the if");
        assert!(!p.all_lane[2][0], "the restore itself still runs with partial EXEC");
        assert!(p.all_lane[2][1], "after the restore");
        let e = run(&IF, &[&[2, 1], &[2], &[]], &[(1, 0)]).unwrap_err();
        assert!(e.contains("not at an all-lane point"), "{e}");
    }

    #[test]
    fn a_barrier_inside_divergence_is_refused() {
        let mut b1: Vec<&str> = IF[1].to_vec();
        b1.insert(0, "s_barrier");
        let e = run(&[IF[0], &b1, IF[2]], &[&[2, 1], &[2], &[]], &[]).unwrap_err();
        assert!(e.contains("s_barrier") && e.contains("divergence"), "{e}");
    }

    #[test]
    fn a_branch_on_a_vote_splits_the_halves_until_it_rejoins() {
        // SCC from a mask op on a compare result: per half in half mode.
        let src: [&[&str]; 4] = [
            &["v_cmp_lt_f32_e64 s[8:9], v1, v2", "s_and_b64 s[12:13], s[8:9], exec", "s_cbranch_scc0 1"],
            &["v_add_f32_e32 v3, v3, v1", "s_branch 0"],
            &["v_mov_b32_e32 v4, 0", "s_branch 0"],
            &["s_barrier", "s_endpgm"],
        ];
        let p = run(&src, &[&[2, 1], &[3], &[3], &[]], &[]).expect("the barrier after the join is fine");
        assert!(!p.all_lane[1][0] && !p.all_lane[2][0]);
        assert!(p.all_lane[3][0]);
        let mut b2: Vec<&str> = src[2].to_vec();
        b2.insert(0, "s_barrier");
        let e = run(&[src[0], src[1], &b2, src[3]], &[&[2, 1], &[3], &[3], &[]], &[]).unwrap_err();
        assert!(e.contains("divergence"), "{e}");
    }

    #[test]
    fn a_branch_on_a_uniform_load_keeps_all_lanes() {
        let src: [&[&str]; 3] = [
            &["s_load_dword s4, s[0:1], 0x10", "s_waitcnt lgkmcnt(0)", "s_cmp_eq_u32 s4, 0", "s_cbranch_scc1 1"],
            &["s_barrier", "v_readfirstlane_b32 s5, v1", "s_branch 0"],
            &["s_endpgm"],
        ];
        let p = run(&src, &[&[2, 1], &[2], &[]], &[(1, 1)]).expect("plan");
        assert!(p.all_lane[1][0]);
    }
}
