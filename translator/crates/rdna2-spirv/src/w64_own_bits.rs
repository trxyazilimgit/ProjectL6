//! PL6 (C3, P7): the "own bits" proof for a lane mask the wave walks as bits (`RC_W64_OWN_BITS=1`, default off).
//!
//! The lane-local prover (`w64_lane_local`) refuses a program as soon as a lane mask is *gathered*
//! (`lane_masks::Analysis::gather`): a loop walks its bits (`s_ff1` picks a lane, the body runs for it, the bit is
//! cleared, back edge), so the register must hold the wave's real bits, which one lane alone cannot know. 44 used
//! wave64 compute programs stop there (C3 notes, class C-walk).
//!
//! Many walks only *serialize* the lanes: each iteration runs the body with EXEC = the one picked lane. Then lane L
//! needs only its own iteration, and its own iteration only needs to know that L is in the set. The gather can make
//! the register `own bit << L` (lane L's bit in its real position, 0 elsewhere): the walk then sees the set {L} or
//! {}, picks L, runs L's body with `c = L` exactly as the console did in the iteration that picked L, and ends. The
//! console's other iterations ran with L's EXEC bit clear, so they did nothing L can see, provided:
//!
//! 1. every vector, memory or LDS instruction of the loop runs with EXEC inside the picked lane's bit (`Gated`);
//! 2. the loop has no cross-lane instruction (readlane, readfirstlane, writelane, DPP, permlane, swizzle, mbcnt,
//!    ds_append), no scalar store / atomic / message / barrier;
//! 3. no scalar the loop writes is live where the loop exits, and the only scalar carried around the back edge is
//!    the walked set itself;
//! 4. the loop is entered and repeated only on a test that the remaining set is not empty, and left only on its
//!    "empty" outcome (lane L must not run a body with an empty set: `s_ff1` of 0 is -1, and `1 << -1` is lane 63's
//!    bit);
//! 5. EXEC at every exit is not a value derived from the walk;
//! 6. outside the loop, the walk's values are only copied or tested (the skip test before the loop);
//! 7. the loop does not both read and write memory (a serialized read-modify-write would race once the lanes run
//!    together), and has no atomic that returns a value.
//!
//! Memory order between lanes is what lane-local mode already assumes (`racefree`): stores of different lanes in
//! the walk may land in another order.
//!
//! This module is the proof only. `w64_lane_local` lets a proven gather through (`Proof::own_bits`) and
//! `gen::mask::mask_gather` emits the own bit in place of the wave's bits when the translation is lane-local.

use crate::ir::{base_op, Insn, Kind, Operand, SlistItem};
use crate::lane_masks::{Analysis, MaskKind};
use crate::w64_emulate_opt::{self as opt, Pos, Sb, BIT_M0, BIT_SCC, BIT_VCC};
use std::collections::{BTreeSet, VecDeque};

/// Whether `RC_W64_OWN_BITS` is set.
pub fn enabled() -> bool {
    pl6_env::var_os("RC_W64_OWN_BITS").is_some()
}

/// What a scalar holds, as far as the walk is concerned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Val {
    /// Nothing derived from the walk.
    Plain,
    /// A copy of EXEC taken when EXEC was not derived from the walk.
    SavedPlain,
    /// The walked set (real bits).
    Walk,
    /// `s_ff1` of the walked set: the picked lane.
    Cur,
    /// `1 << Cur`: the picked lane's bit.
    Bit,
    /// A lane mask inside the picked lane's bit (EXEC saved while gated, a compare made while gated).
    SavedGated,
    /// Some other value derived from the walk.
    Taint,
    /// SCC: a test of the walked set. `nonempty_on_1`: SCC=1 means the set left over is not empty.
    /// `after_removal`: the test speaks of the set after one removal written after it (`s_cmp_eq W, Bit`).
    Test { nonempty_on_1: bool, after_removal: bool },
}

impl Val {
    fn walky(self) -> bool {
        !matches!(self, Val::Plain | Val::SavedPlain)
    }

    fn join(self, o: Val) -> Val {
        if self == o {
            self
        } else if self.walky() || o.walky() {
            Val::Taint
        } else {
            Val::Plain
        }
    }
}

/// EXEC, as far as the walk is concerned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Exec {
    /// Not derived from the walk.
    Plain,
    /// Inside the picked lane's bit.
    Gated,
    /// Anything else.
    Unknown,
}

#[derive(Clone, Debug, PartialEq)]
struct State {
    s: Vec<Val>,
    vcc: Val,
    scc: Val,
    m0: Val,
    exec: Exec,
    /// Writes of a walked set since SCC became a [`Val::Test`] (saturating).
    since: u8,
}

impl State {
    fn plain() -> Self {
        State { s: vec![Val::Plain; 128], vcc: Val::Plain, scc: Val::Plain, m0: Val::Plain, exec: Exec::Plain, since: 0 }
    }

    fn join(&self, o: &State) -> State {
        State {
            s: self.s.iter().zip(&o.s).map(|(a, b)| a.join(*b)).collect(),
            vcc: self.vcc.join(o.vcc),
            scc: self.scc.join(o.scc),
            m0: self.m0.join(o.m0),
            exec: if self.exec == o.exec { self.exec } else { Exec::Unknown },
            since: self.since.max(o.since),
        }
    }

    fn get_bit(&self, k: u32) -> Val {
        match k {
            0..=127 => self.s[k as usize],
            BIT_VCC => self.vcc,
            BIT_SCC => self.scc,
            BIT_M0 => self.m0,
            _ => Val::Plain,
        }
    }

    fn set_bit(&mut self, k: u32, v: Val) {
        match k {
            0..=127 => self.s[k as usize] = v,
            BIT_VCC => self.vcc = v,
            BIT_SCC => self.scc = v,
            BIT_M0 => self.m0 = v,
            _ => {}
        }
    }
}

fn bits(sb: Sb) -> Vec<u32> {
    let mut v: Vec<u32> = (0..128).filter(|&i| sb.lo >> i & 1 == 1).collect();
    for (k, b) in [BIT_VCC, BIT_SCC, BIT_M0].into_iter().enumerate() {
        if sb.hi >> k & 1 == 1 {
            v.push(b);
        }
    }
    v
}

fn special(x: &Operand) -> Option<&str> {
    match &x.kind {
        Kind::Special(t) => Some(t),
        _ => None,
    }
}

/// The value an operand reads.
fn val_of(st: &State, x: &Operand) -> Val {
    match &x.kind {
        Kind::Sgpr { r, n } => (*r..r + n.max(&1)).filter(|&k| k < 128).map(|k| st.s[k as usize]).reduce(Val::join).unwrap_or(Val::Plain),
        Kind::Slist(items) => items
            .iter()
            .map(|i| match i {
                SlistItem::Sgpr(r) if *r < 128 => st.s[*r as usize],
                SlistItem::Name(_) => st.vcc,
                _ => Val::Plain,
            })
            .reduce(Val::join)
            .unwrap_or(Val::Plain),
        Kind::Special(t) if t.starts_with("vcc") => st.vcc,
        Kind::Special(t) if t.starts_with("exec") => match st.exec {
            Exec::Plain => Val::SavedPlain,
            Exec::Gated => Val::SavedGated,
            Exec::Unknown => Val::Taint,
        },
        Kind::Special(t) if t == "scc" || t == "src_scc" => st.scc,
        Kind::Special(t) if t == "m0" => st.m0,
        _ => Val::Plain,
    }
}

fn is_imm(x: &Operand, v: i128) -> bool {
    matches!(x.kind, Kind::Imm(k) if k == v)
}

fn writes_exec(ins: &Insn, op: &str) -> bool {
    op.contains("saveexec") || op.contains("wrexec") || op.starts_with("v_cmpx")
        || ins.args.first().and_then(special).is_some_and(|t| t.starts_with("exec"))
}

/// A vector, memory, LDS or export instruction: it acts per lane under EXEC.
fn is_vector(op: &str) -> bool {
    ["v_", "buffer_", "tbuffer_", "global_", "flat_", "scratch_", "ds_", "image_", "exp"].iter().any(|p| op.starts_with(p))
}

/// Instructions the walk's loop may not hold (rule 2).
fn forbidden(ins: &Insn, op: &str) -> bool {
    const P: [&str; 22] = [
        "v_readlane", "v_readfirstlane", "v_writelane", "v_permlane", "v_mbcnt", "ds_swizzle", "ds_bpermute",
        "ds_permute", "ds_append", "ds_consume", "ds_gws", "s_barrier", "s_sendmsg", "s_store", "s_buffer_store",
        "s_atomic", "s_buffer_atomic", "s_dcache", "s_icache", "s_setreg", "s_movrel", "exp",
    ];
    P.iter().any(|p| op.starts_with(p))
        || ins.op.ends_with("_dpp")
        || ins.mods.iter().any(|m| m.starts_with("dpp") || m.starts_with("row_") || m.starts_with("quad_perm") || m.starts_with("wave_"))
}

/// (reads memory, writes memory, an atomic that returns its old value).
fn memory(ins: &Insn, op: &str) -> (bool, bool, bool) {
    let atomic = op.contains("atomic") || (op.starts_with("ds_") && ["_add_", "_sub_", "_rsub_", "_inc_", "_dec_", "_min_", "_max_", "_and_", "_or_", "_xor_", "_mskor_", "_wrxchg", "_cmpst", "_cmpswap"].iter().any(|k| op.contains(k)));
    if atomic {
        let rtn = op.contains("_rtn") || ins.mods.iter().any(|m| m == "glc");
        return (rtn, true, rtn);
    }
    let read = op.starts_with("s_load") || op.starts_with("s_buffer_load") || op.contains("_load") || op.starts_with("ds_read")
        || op.starts_with("image_sample") || op.starts_with("image_gather") || op.starts_with("image_get");
    let write = op.contains("_store") || op.starts_with("ds_write");
    (read, write, false)
}

/// The SCC test outcome of a compare of the walked set (rule 4).
fn cmp_test(op: &str, a: Val, b: &Operand, bv: Val) -> Option<Val> {
    let lg = op.starts_with("s_cmp_lg");
    let eq = op.starts_with("s_cmp_eq");
    if !(lg || eq) || a != Val::Walk {
        return None;
    }
    if is_imm(b, 0) {
        return Some(Val::Test { nonempty_on_1: lg, after_removal: false });
    }
    // W == Bit: the set is the picked lane alone, so it is empty once the lane is removed.
    (bv == Val::Bit).then_some(Val::Test { nonempty_on_1: lg, after_removal: true })
}

/// One instruction on the state. `gather`: the registers the instruction is followed by a gather of.
fn step(st: &mut State, ins: &Insn, gather: &[(u32, MaskKind)]) {
    let m = opt::meta(&ins.op);
    let op = base_op(&ins.op);
    let (_, may_w, _) = opt::scalar_rw(ins, &m);
    let srcs: Vec<&Operand> = if ins.args.is_empty() { vec![] } else if writes_dest(op) { ins.args[1..].iter().collect() } else { ins.args.iter().collect() };
    let sv: Vec<Val> = srcs.iter().map(|x| val_of(st, x)).collect();
    let any = sv.iter().any(|v| v.walky());
    let a = sv.first().copied().unwrap_or(Val::Plain);
    let b = sv.get(1).copied().unwrap_or(Val::Plain);
    let mut dst: Option<Val> = None;
    let mut scc: Option<Val> = None;
    let mut removal = false;
    match op {
        "s_ff1_i32_b64" | "s_ff1_i32_b32" if a == Val::Walk => dst = Some(Val::Cur),
        "s_lshl_b64" | "s_lshl_b32" | "s_bfm_b64" | "s_bfm_b32" if srcs.first().is_some_and(|x| is_imm(x, 1)) && b == Val::Cur => {
            dst = Some(Val::Bit);
            scc = Some(Val::Taint);
        }
        "s_bitset0_b64" | "s_bitset0_b32" if ins.args.first().map(|d| val_of(st, d)) == Some(Val::Walk) && a == Val::Cur => {
            dst = Some(Val::Walk);
            removal = true;
        }
        "s_andn2_b64" | "s_andn2_b32" if a == Val::Walk && matches!(b, Val::Bit | Val::Plain | Val::SavedPlain) => {
            dst = Some(Val::Walk);
            scc = Some(Val::Test { nonempty_on_1: true, after_removal: false });
            removal = true;
        }
        "s_and_b64" | "s_and_b32" if (a == Val::Walk && !b.walky()) || (b == Val::Walk && !a.walky()) => {
            dst = Some(Val::Walk);
            scc = Some(Val::Test { nonempty_on_1: true, after_removal: false });
            removal = true;
        }
        "s_xor_b64" | "s_xor_b32" if (a == Val::Walk && b == Val::Bit) || (a == Val::Bit && b == Val::Walk) => {
            dst = Some(Val::Walk);
            scc = Some(Val::Test { nonempty_on_1: true, after_removal: false });
            removal = true;
        }
        "s_mov_b64" | "s_mov_b32" => {
            dst = Some(a);
            removal = a == Val::Walk;
        }
        _ if op.starts_with("s_cmp") => {
            let t = srcs.get(1).and_then(|x| cmp_test(op, a, x, b)).or_else(|| srcs.first().and_then(|x| cmp_test(op, b, x, a)));
            scc = Some(t.unwrap_or(if any { Val::Taint } else { Val::Plain }));
        }
        _ => {}
    }
    // EXEC (rules 1 and 5).
    if writes_exec(ins, op) {
        let ex = st.exec;
        let gated_src = sv.iter().any(|v| *v == Val::Bit);
        let new = if op.starts_with("v_cmpx") {
            if ex == Exec::Gated { Exec::Gated } else if any { Exec::Unknown } else { Exec::Plain }
        } else if op.contains("saveexec") {
            // The destination gets the old EXEC.
            dst = Some(match ex { Exec::Plain => Val::SavedPlain, Exec::Gated => Val::SavedGated, Exec::Unknown => Val::Taint });
            if op.starts_with("s_and_saveexec") {
                if gated_src || ex == Exec::Gated { Exec::Gated } else if any { Exec::Unknown } else { Exec::Plain }
            } else if op.starts_with("s_or_saveexec") {
                if a == Val::SavedPlain { Exec::Plain } else if ex == Exec::Gated && a == Val::SavedGated { Exec::Gated } else if any || ex != Exec::Plain { Exec::Unknown } else { Exec::Plain }
            } else if !any && ex == Exec::Plain { Exec::Plain } else { Exec::Unknown }
        } else {
            let other = srcs.iter().zip(&sv).find(|(x, _)| !special(x).is_some_and(|t| t.starts_with("exec"))).map(|(_, v)| *v).unwrap_or(Val::Plain);
            let reads_exec = srcs.iter().any(|x| special(x).is_some_and(|t| t.starts_with("exec")));
            match op {
                "s_mov_b64" | "s_mov_b32" => match a {
                    Val::Bit | Val::SavedGated => Exec::Gated,
                    Val::Plain | Val::SavedPlain => Exec::Plain,
                    _ => Exec::Unknown,
                },
                "s_and_b64" | "s_and_b32" if reads_exec => {
                    if other == Val::Bit || ex == Exec::Gated { Exec::Gated } else if other.walky() { Exec::Unknown } else { ex }
                }
                "s_andn2_b64" | "s_andn2_b32" if reads_exec && srcs.first().and_then(|x| special(x)).is_some_and(|t| t.starts_with("exec")) => {
                    if ex == Exec::Gated { Exec::Gated } else if other.walky() { Exec::Unknown } else { ex }
                }
                "s_or_b64" | "s_or_b32" if reads_exec => {
                    if other == Val::SavedPlain { Exec::Plain } else if ex == Exec::Gated && other == Val::SavedGated { Exec::Gated } else if !other.walky() && ex == Exec::Plain { Exec::Plain } else { Exec::Unknown }
                }
                "s_xor_b64" | "s_xor_b32" if reads_exec => {
                    if ex == Exec::Gated && other == Val::SavedGated { Exec::Gated } else if !other.walky() && ex == Exec::Plain { Exec::Plain } else { Exec::Unknown }
                }
                _ => if !any && ex == Exec::Plain { Exec::Plain } else { Exec::Unknown },
            }
        };
        st.exec = new;
    }
    let dv = dst.unwrap_or_else(|| {
        if op.starts_with("v_cmp") && st.exec == Exec::Gated {
            Val::SavedGated
        } else if any {
            Val::Taint
        } else {
            Val::Plain
        }
    });
    for k in bits(may_w) {
        if k == BIT_SCC {
            st.scc = scc.unwrap_or(if any { Val::Taint } else { Val::Plain });
        } else {
            st.set_bit(k, dv);
        }
    }
    if let Some(t) = scc.filter(|_| !bits(may_w).contains(&BIT_SCC)) {
        // A compare: SCC is its only result.
        st.scc = t;
    }
    if removal && dv == Val::Walk {
        st.since = st.since.saturating_add(1);
    }
    if matches!(st.scc, Val::Test { .. }) && scc.is_some_and(|t| matches!(t, Val::Test { .. })) {
        st.since = 0;
    }
    for &(r, _) in gather {
        if r < 128 {
            st.s[r as usize] = Val::Walk;
        }
    }
}

/// Instructions whose first operand is a destination (the rest are sources).
fn writes_dest(op: &str) -> bool {
    !(op.starts_with("s_cmp") || op.starts_with("s_bitcmp") || op.starts_with("s_cbranch") || op.starts_with("s_branch")
        || op.starts_with("v_cmpx") || op.contains("_store") || op.starts_with("ds_write") || op.starts_with("s_waitcnt")
        || op.starts_with("s_nop") || op.starts_with("s_endpgm") || op.starts_with("s_barrier") || op.starts_with("exp"))
}

/// The SCC test a block's conditional branch decides on, valid at the branch: (nonempty edge, empty edge).
fn test_edges(st: &State, term: &Insn, edges: &[usize]) -> Option<(usize, usize)> {
    let Val::Test { nonempty_on_1, after_removal } = st.scc else {
        return None;
    };
    let valid = if after_removal { st.since == 1 } else { st.since == 0 };
    if !valid {
        return None;
    }
    let [tgt, fall] = *edges else {
        return None;
    };
    let (on1, on0) = match base_op(&term.op) {
        "s_cbranch_scc1" => (tgt, fall),
        "s_cbranch_scc0" => (fall, tgt),
        _ => return None,
    };
    Some(if nonempty_on_1 { (on1, on0) } else { (on0, on1) })
}

/// The proof for the gather after instruction `at` (`regs`: what `lanes.gather` lists there). `raw_edges`: each
/// block's (branch target, fall-through) as in `w64_lane_local`. `Ok`: the loop's blocks.
pub fn prove(
    blocks: &[&[Insn]],
    raw_edges: &[Vec<usize>],
    succ: &[Vec<usize>],
    lanes: &Analysis,
    at: Pos,
) -> Result<BTreeSet<usize>, String> {
    let n = blocks.len();
    let (gb, gi) = at;
    let regs = lanes.gather.get(gb).and_then(|b| b.get(gi)).cloned().unwrap_or_default();
    if regs.is_empty() {
        return Err("no gather there".into());
    }
    let gather_at = |b: usize, i: usize| -> &[(u32, MaskKind)] { if (b, i) == at { &regs } else { &[] } };
    // ---- the fixpoint: states at block entry, and the seed after the gather ----
    let mut seed = State::plain();
    for &(r, _) in &regs {
        if r < 128 {
            seed.s[r as usize] = Val::Walk;
        }
    }
    // The gather follows the instruction that votes on the mask (lane_masks: after the s_cmp / s_and whose SCC the
    // skip branch reads). That vote is the lane's own bit, i.e. "the own set is not empty": a test of the walk.
    if let Some(ins) = blocks[gb].get(gi) {
        let op = base_op(&ins.op);
        let on_regs = |x: &Operand| matches!(x.kind, Kind::Sgpr { r, .. } if regs.iter().any(|&(g, _)| g == r));
        let zero = |x: &Operand| is_imm(x, 0);
        if op.starts_with("s_cmp_lg") || op.starts_with("s_cmp_eq") {
            let (a, b) = (ins.args.first(), ins.args.get(1));
            if let (Some(a), Some(b)) = (a, b) {
                if (on_regs(a) && zero(b)) || (on_regs(b) && zero(a)) {
                    seed.scc = Val::Test { nonempty_on_1: op.starts_with("s_cmp_lg"), after_removal: false };
                }
            }
        } else if ins.args.first().is_some_and(on_regs) && ["s_and_b", "s_andn2_b", "s_or_b"].iter().any(|p| op.starts_with(p)) {
            seed.scc = Val::Test { nonempty_on_1: true, after_removal: false };
        }
    }
    let mut entry: Vec<Option<State>> = vec![None; n];
    let mut work: VecDeque<usize> = VecDeque::from([gb]);
    let mut queued = vec![false; n];
    queued[gb] = true;
    let mut rounds = 0usize;
    let run = |b: usize, entry: &Vec<Option<State>>, mut f: Option<&mut dyn FnMut(usize, &State)>| -> Option<State> {
        let insns = blocks[b];
        let mut st: Option<State> = entry[b].clone();
        for (i, ins) in insns.iter().enumerate() {
            if b == gb && i == gi + 1 {
                st = Some(match st {
                    Some(s) => s.join(&seed),
                    None => seed.clone(),
                });
            }
            let Some(s) = st.as_mut() else { continue };
            if let Some(f) = f.as_mut() {
                f(i, s);
            }
            step(s, ins, gather_at(b, i));
        }
        if b == gb && gi + 1 >= insns.len() {
            st = Some(match st {
                Some(s) => s.join(&seed),
                None => seed.clone(),
            });
        }
        st
    };
    while let Some(b) = work.pop_front() {
        queued[b] = false;
        rounds += 1;
        if rounds > 64 * n + 64 {
            return Err("the walk analysis does not settle".into());
        }
        let Some(out) = run(b, &entry, None) else { continue };
        for &s in &succ[b] {
            let new = match &entry[s] {
                Some(old) => old.join(&out),
                None => out.clone(),
            };
            if entry[s].as_ref() != Some(&new) {
                entry[s] = Some(new);
                if !queued[s] {
                    queued[s] = true;
                    work.push_back(s);
                }
            }
        }
    }
    // ---- the loop: where s_ff1 picks from the set ----
    let mut heads = BTreeSet::new();
    for b in 0..n {
        let mut f = |i: usize, s: &State| {
            let ins = &blocks[b][i];
            let op = base_op(&ins.op);
            if op.starts_with("s_ff1") && ins.args.get(1).is_some_and(|x| val_of(s, x) == Val::Walk) {
                heads.insert(b);
            }
        };
        run(b, &entry, Some(&mut f));
    }
    if heads.is_empty() {
        return Err("the gathered mask is not walked by s_ff1".into());
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, ss) in succ.iter().enumerate() {
        for &s in ss {
            preds[s].push(b);
        }
    }
    let reach = |from: usize, edges: &Vec<Vec<usize>>| -> Vec<bool> {
        let mut seen = vec![false; n];
        let mut st = vec![from];
        while let Some(x) = st.pop() {
            for &y in &edges[x] {
                if !seen[y] {
                    seen[y] = true;
                    st.push(y);
                }
            }
        }
        seen
    };
    let succ_v: Vec<Vec<usize>> = succ.to_vec();
    let mut lp: BTreeSet<usize> = BTreeSet::new();
    for &h in &heads {
        let fwd = reach(h, &succ_v);
        let back = reach(h, &preds);
        if !fwd[h] {
            return Err(format!("s_ff1 of the walked mask in block {h} is not in a loop"));
        }
        lp.extend((0..n).filter(|&b| fwd[b] && back[b]));
    }
    // ---- liveness (rule 3) ----
    let (mut use_, mut kill) = (vec![Sb::default(); n], vec![Sb::default(); n]);
    let mut written = Sb::default();
    for (b, insns) in blocks.iter().enumerate() {
        let (mut u, mut k) = (Sb::default(), Sb::default());
        for ins in insns.iter() {
            let m = opt::meta(&ins.op);
            let (rd, mw, mk) = opt::scalar_rw(ins, &m);
            u |= rd & !k;
            k |= mk;
            if lp.contains(&b) {
                written |= mw;
            }
        }
        use_[b] = u;
        kill[b] = k;
    }
    let live_in = opt::solve_scalar_liveness(&use_, &kill, &preds);
    // ---- the checks ----
    let (mut reads_mem, mut writes_mem) = (false, false);
    let mut err: Option<String> = None;
    for b in 0..n {
        if entry[b].is_none() && !(b == gb) {
            if lp.contains(&b) {
                return Err(format!("loop block {b} is reached without the gather"));
            }
            continue;
        }
        let inside = lp.contains(&b);
        let mut f = |i: usize, s: &State| {
            if err.is_some() {
                return;
            }
            let ins = &blocks[b][i];
            let op = base_op(&ins.op);
            let at = |e: &str| format!("{} at 0x{:x}: {e}", ins.op, ins.pc);
            let srcs: &[Operand] = if ins.args.is_empty() { &[] } else if writes_dest(op) { &ins.args[1..] } else { &ins.args[..] };
            let walky = srcs.iter().any(|x| val_of(s, x).walky()) || (ins.args.first().is_some_and(|d| val_of(s, d).walky()) && op.starts_with("s_bitset"));
            if inside {
                if forbidden(ins, op) {
                    err = Some(at("cross-lane or wave-level instruction in the walk"));
                } else if is_vector(op) && s.exec != Exec::Gated {
                    err = Some(at("runs for more than the picked lane in the walk"));
                } else {
                    let (r, w, rtn) = memory(ins, op);
                    if rtn {
                        err = Some(at("an atomic that returns its old value in the walk"));
                    }
                    reads_mem |= r;
                    writes_mem |= w;
                }
            } else if walky && !(op.starts_with("s_mov") || op.starts_with("s_cmp") || op.starts_with("s_cbranch_scc")) {
                // Rule 6 (the gather's own instruction is before the seed, so it is not checked here).
                if !(b == gb && i <= gi) {
                    err = Some(at("reads the walked mask outside the walk"));
                }
            }
        };
        let out = run(b, &entry, Some(&mut f));
        if let Some(e) = err.take() {
            return Err(e);
        }
        let Some(out) = out else { continue };
        let term = blocks[b].last();
        for &t in &succ[b] {
            let (from_in, to_in) = (inside, lp.contains(&t));
            if from_in == to_in && !(to_in && heads.contains(&t)) {
                continue;
            }
            let te = term.and_then(|x| test_edges(&out, x, &raw_edges[b]));
            if !from_in && to_in {
                // Rule 4: entered on "not empty".
                if te.map(|(ne, _)| ne) != Some(t) {
                    return Err(format!("block {b} enters the walk at block {t} without a non-empty test"));
                }
            } else if from_in && to_in {
                // A back edge into a head: repeated on "not empty" only.
                if te.map(|(ne, _)| ne) != Some(t) {
                    return Err(format!("block {b} repeats the walk at block {t} without a non-empty test"));
                }
            } else {
                // An exit: on "empty" only, with EXEC not from the walk and no loop scalar live.
                if te.map(|(_, e)| e) != Some(t) {
                    return Err(format!("block {b} leaves the walk at block {t} other than on an empty set"));
                }
                if out.exec != Exec::Plain {
                    return Err(format!("EXEC leaving the walk at block {b} comes from the walk"));
                }
                let leak = live_in[t] & written;
                if leak.any() {
                    return Err(format!("scalars the walk writes are live after it at block {t}: {:?}", bits(leak)));
                }
            }
        }
    }
    if reads_mem && writes_mem {
        return Err("the walk reads and writes memory (a serialized read-modify-write)".into());
    }
    // Rule 3, the back edge: only the walked set is carried.
    for &h in &heads {
        let carried = live_in[h] & written;
        if let Some(st) = &entry[h] {
            for k in bits(carried) {
                if k != BIT_SCC && st.get_bit(k) != Val::Walk {
                    return Err(format!("the walk carries s{k} around its back edge"));
                }
            }
        }
    }
    Ok(lp)
}

/// Every gather of the program the proof holds for (empty when `RC_W64_OWN_BITS` is unset).
pub fn proven(blocks: &[&[Insn]], raw_edges: &[Vec<usize>], succ: &[Vec<usize>], lanes: &Analysis) -> BTreeSet<Pos> {
    let mut out = BTreeSet::new();
    if !enabled() {
        return out;
    }
    for (b, row) in lanes.gather.iter().enumerate() {
        for (i, g) in row.iter().enumerate() {
            if !g.is_empty() && prove(blocks, raw_edges, succ, lanes, (b, i)).is_ok() {
                out.insert((b, i));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_line;
    use crate::lane_masks;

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

    fn check(src: &[&[&str]], raw: &[&[usize]]) -> Result<BTreeSet<usize>, String> {
        let bl = blocks(src);
        let refs: Vec<&[Insn]> = bl.iter().map(Vec::as_slice).collect();
        let raw: Vec<Vec<usize>> = raw.iter().map(|e| e.to_vec()).collect();
        let succ: Vec<Vec<usize>> = raw.iter().map(|e| { let mut v = e.clone(); v.dedup(); v }).collect();
        let lanes = lane_masks::analyse(&refs, &succ, true);
        let at = lanes
            .gather
            .iter()
            .enumerate()
            .find_map(|(b, r)| r.iter().position(|g| !g.is_empty()).map(|i| (b, i)))
            .ok_or_else(|| "no gather".to_string())?;
        prove(&refs, &raw, &succ, &lanes, at)
    }

    /// The serializing walk: skip test, pick, gate EXEC to the picked lane, a store, restore, clear, repeat.
    const PRE: [&str; 4] = [
        "v_cmp_lt_f32_e64 s[28:29], v1, v2",
        "s_and_b64 s[26:27], s[28:29], exec",
        "s_cmp_lg_u64 s[26:27], 0",
        "s_cbranch_scc0 2",
    ];

    fn walk_body(extra: &[&'static str]) -> Vec<&'static str> {
        let mut v = vec![
            "s_ff1_i32_b64 s32, s[26:27]",
            "s_lshl_b64 s[34:35], 1, s32",
            "s_and_saveexec_b64 s[36:37], s[34:35]",
        ];
        v.extend_from_slice(extra);
        v.extend_from_slice(&[
            "s_mov_b64 exec, s[36:37]",
            "s_andn2_b64 s[26:27], s[26:27], s[34:35]",
            "s_cbranch_scc1 65530",
        ]);
        v
    }

    #[test]
    fn a_serializing_walk_is_proved() {
        let body = walk_body(&["global_store_dword v[4:5], v3, off"]);
        let r = check(&[&PRE, &body, &["s_endpgm"]], &[&[2, 1], &[1, 2], &[]]);
        assert_eq!(r, Ok(BTreeSet::from([1])), "{r:?}");
    }

    #[test]
    fn a_vector_op_before_the_gate_is_refused() {
        let mut body = walk_body(&[]);
        body.insert(0, "v_add_f32_e32 v3, v3, v1");
        let e = check(&[&PRE, &body, &["s_endpgm"]], &[&[2, 1], &[1, 2], &[]]).unwrap_err();
        assert!(e.contains("more than the picked lane"), "{e}");
    }

    #[test]
    fn a_counter_carried_around_the_walk_is_refused() {
        // s40 counts the lanes before this one: the allocation idiom a lane alone cannot know.
        let body = walk_body(&["v_mov_b32_e32 v6, s40", "s_add_u32 s40, s40, 1"]);
        let e = check(&[&PRE, &body, &["s_endpgm"]], &[&[2, 1], &[1, 2], &[]]).unwrap_err();
        assert!(e.contains("carries") || e.contains("live after"), "{e}");
    }

    #[test]
    fn a_read_modify_write_walk_is_refused() {
        let body = walk_body(&["ds_read_b32 v6, v4", "v_add_f32_e32 v6, v6, v3", "ds_write_b32 v4, v6"]);
        let e = check(&[&PRE, &body, &["s_endpgm"]], &[&[2, 1], &[1, 2], &[]]).unwrap_err();
        assert!(e.contains("read-modify-write"), "{e}");
    }

    #[test]
    fn a_walk_without_the_skip_test_is_refused() {
        let pre = ["v_cmp_lt_f32_e64 s[28:29], v1, v2", "s_and_b64 s[26:27], s[28:29], exec", "s_branch 0"];
        let body = walk_body(&["global_store_dword v[4:5], v3, off"]);
        let e = check(&[&pre, &body, &["s_endpgm"]], &[&[1, 1], &[1, 2], &[]]).unwrap_err();
        assert!(e.contains("without a non-empty test"), "{e}");
    }

    #[test]
    fn a_readlane_in_the_walk_is_refused() {
        let body = walk_body(&["v_readlane_b32 s41, v3, s32", "v_mov_b32_e32 v7, s41"]);
        let e = check(&[&PRE, &body, &["s_endpgm"]], &[&[2, 1], &[1, 2], &[]]).unwrap_err();
        assert!(e.contains("cross-lane"), "{e}");
    }

    #[test]
    fn an_elect_without_a_loop_is_refused() {
        let b0 = ["v_cmp_lt_f32_e64 s[28:29], v1, v2", "s_and_b64 s[26:27], s[28:29], exec", "s_ff1_i32_b64 s32, s[26:27]", "s_lshl_b64 s[34:35], 1, s32", "s_and_b64 exec, exec, s[34:35]", "global_store_dword v[4:5], v3, off", "s_endpgm"];
        let r = check(&[&b0], &[&[]]);
        assert!(r.is_err(), "{r:?}");
    }
}
