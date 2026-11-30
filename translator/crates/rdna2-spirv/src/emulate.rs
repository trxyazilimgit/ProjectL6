//! The program-level half of `--wave64-emulate` for compute shaders (the `g.emulate` parts of `translate` and
//! `assemble` in `tools/rdna2spirv.py`): blocks split into round segments, values spilled across rounds
//! (`x_spill`), folded lane-local regions (`emit_folded_region`), and the schedulers that run the segments
//! (`x_prologue`, `x_scheduler`, the structured plan's mini and tail schedulers). The per-instruction half is
//! `gen::emulate`.

use crate::gen::{Gen, Unsupported};
use crate::ir::{base_op, Insn};
use crate::structure::Item;
use crate::cfg::BRANCHES;
use crate::translate::{build_blocks, fit_shared_memory, park_masks};
use crate::w64_emulate_opt::{self as opt, Fold, Mode, Step};
use std::collections::{BTreeSet, HashMap};

const VOTED: [&str; 4] = [
    "s_cbranch_vccz",
    "s_cbranch_vccnz",
    "s_cbranch_execz",
    "s_cbranch_execnz",
];

/// Whether `op` is an LDS atomic (another wave may change LDS between this wave's per-lane reads).
fn lds_atomic(op: &str) -> bool {
    op.starts_with("ds_")
        && !["ds_read", "ds_write", "ds_swizzle", "ds_permute", "ds_bpermute", "ds_nop", "ds_gws"]
            .iter()
            .any(|p| op.starts_with(p))
}

fn vgprs(a: &crate::ir::Operand) -> Option<std::ops::Range<u32>> {
    match a.kind {
        crate::ir::Kind::Vgpr { r, n } => Some(r..r + n),
        _ => None,
    }
}

/// Beyond Python: the `ds_read*` / `v_readfirstlane_b32` pairs of a program with LDS atomics whose read value the
/// lanes keep using (`uni_reads` / `uni_rfl`, positions (block, index)). In hardware one `ds_read` returns the same
/// value to every lane that reads the same address, and the compiler relies on it: `s = readfirstlane(v)` stands in
/// for `v` (e.g. a CAS loop computing the new value from `s` and comparing with `v`). Emulated lanes read at
/// different times, so another wave's atomic can land in between; the readfirstlane then also gives `v` the first
/// lane's value in the lanes that read its address. Same block, no EXEC write or other write of `v` in between.
fn uniform_lds_reads(
    blocks: &[Vec<Insn>],
) -> (BTreeSet<(usize, usize)>, BTreeSet<(usize, usize)>) {
    let (mut reads, mut rfl) = (BTreeSet::new(), BTreeSet::new());
    if !blocks.iter().flatten().any(|i| lds_atomic(base_op(&i.op))) {
        return (reads, rfl);
    }
    let pure_def = |op: &str| {
        (op.starts_with("v_")
            && !op.starts_with("v_cmp")
            && !op.starts_with("v_readfirstlane")
            && !op.starts_with("v_readlane")
            && !op.starts_with("v_writelane"))
            || op.starts_with("ds_read")
    };
    for (b, blk) in blocks.iter().enumerate() {
        // VGPR -> index of the ds_read that last wrote it (no EXEC write since)
        let mut last: HashMap<u32, usize> = HashMap::new();
        for (i, ins) in blk.iter().enumerate() {
            let op = base_op(&ins.op);
            if op == "v_readfirstlane_b32" {
                if let Some(v) = ins.args.get(1).and_then(vgprs).map(|r| r.start) {
                    if let Some(&j) = last.get(&v) {
                        // Does a later instruction of the block read v before redefining it? (End of block: maybe.)
                        let mut used = true;
                        for later in &blk[i + 1..] {
                            let lop = base_op(&later.op);
                            let def = pure_def(lop);
                            let reads_v = later
                                .args
                                .iter()
                                .enumerate()
                                .filter(|(k, _)| !(def && *k == 0))
                                .any(|(_, a)| vgprs(a).is_some_and(|r| r.contains(&v)));
                            if reads_v {
                                used = true;
                                break;
                            }
                            if def && later.args.first().and_then(vgprs).is_some_and(|r| r.contains(&v)) {
                                used = false;
                                break;
                            }
                        }
                        if used {
                            reads.insert((b, j));
                            rfl.insert((b, i));
                        }
                    }
                }
            }
            if Gen::may_write_exec(ins) {
                last.clear();
            }
            if pure_def(op) {
                if let Some(r) = ins.args.first().and_then(vgprs) {
                    for v in r {
                        last.remove(&v);
                    }
                }
            }
            if matches!(
                op,
                "ds_read_b32" | "ds_read_b64" | "ds_read_b96" | "ds_read_b128" | "ds_read2_b32"
                    | "ds_read2st64_b32" | "ds_read2_b64" | "ds_read2st64_b64"
            ) {
                if let Some(r) = ins.args.first().and_then(vgprs) {
                    let n = match op {
                        "ds_read_b64" | "ds_read2_b32" | "ds_read2st64_b32" => 2,
                        "ds_read_b96" => 3,
                        "ds_read_b128" | "ds_read2_b64" | "ds_read2st64_b64" => 4,
                        _ => 1,
                    };
                    for v in r.start..r.start + n {
                        last.insert(v, i);
                    }
                }
            }
        }
    }
    (reads, rfl)
}

/// The emulated translation of a compute shader's program (`translate` with `g.emulate`): leaves `g.blocks`,
/// `g.x.segs` and the plan for [`place`].
pub(crate) fn translate_emulated(g: &mut Gen, insns: &[Insn]) -> Result<(), Unsupported> {
    let (blocks, raw_edges, succ) = build_blocks(g, insns)?;
    let refs: Vec<&[Insn]> = blocks.iter().map(Vec::as_slice).collect();
    park_masks(g, &refs, &succ);
    let scc_live = opt::scc_live_outs(&blocks, &succ);
    let (folds, fold_chain, absorbed) =
        opt::find_local_exec_folds(&blocks, &raw_edges, &succ, &g.lanes, &scc_live);
    let plan = opt::plan_structured_emulation(
        &blocks,
        &raw_edges,
        &succ,
        &folds,
        &fold_chain,
        &absorbed,
        &g.lanes,
        &scc_live,
        g.x.lanes,
    );
    (g.x.uni_reads, g.x.uni_rfl) = uniform_lds_reads(&blocks);
    // PL6 (Q3) RC_X_UNIFORM_RFL_CS=1: the same proof for compute (lib_cs_01213: 233 v_readfirstlane, mostly of
    // VGPRs a load with a scalar address filled, each one a round of the exchange emulation now), without the
    // thread-index case (None: only values one in every lane). NOT BUILT when written (2026-11-30).
    let rfl_cs = g.stage == "cs" && pl6_env::var_os("RC_X_UNIFORM_RFL_CS").is_some_and(|v| v == "1");
    if g.stage == "ms" && pl6_env::var_os("RC_X_UNIFORM_RFL").is_some() || rfl_cs {
        // v5 starts as the thread index in a mesh shader (`assemble_vsms`).
        let tid = if rfl_cs { None } else { Some(5) };
        (g.x.rfl_uni, g.x.rfl_tid) = crate::w64_lane_local::uniform_rfl_whole_wave(
            &blocks, &raw_edges, &succ, &g.lanes, &scc_live, tid,
        );
    }
    g.x.scc_live = Some(scc_live);
    g.x.planned = plan.is_some();
    g.x.has_mini = plan.as_ref().is_some_and(|p| !p.mini_blocks.is_empty());
    // PL6 (Q3): RC_DESC_MEMO / RC_ADDR_CACHE / RC_LOOP_PROBE, as for native compute.
    crate::translate::plan_q3(g, insns, &blocks, &succ);
    fit_shared_memory(g);
    g.exec_changes = blocks.iter().flatten().any(Gen::may_write_exec);
    g.x.seg = blocks.len() as u32 + 1;
    let ctx = Ctx {
        blocks: &blocks,
        raw_edges: &raw_edges,
    };
    let nb = blocks.len();
    // Chained blocks (round loop only; on by default for mesh, RC_NO_X_CHAIN_BLOCKS=1: off; RC_X_CHAIN_BLOCKS=1 also
    // for the other stages, which have no GPU check yet): a block that ends in s_branch, a scalar (SCC) branch, a fall-through
    // or a folded region continues at its successor in the same round, like a voted branch does. The memory the
    // segment touched since its last round carries into the successor (`chain_in`); a back edge chains only when
    // the successor was translated with at least that state (`chain_fixed`), so no access loses its order barrier.
    let chain_on = plan.is_none()
        && ((g.stage == "ms" && pl6_env::var_os("RC_NO_X_CHAIN_BLOCKS").is_none())
            || pl6_env::var_os("RC_X_CHAIN_BLOCKS").is_some());
    let mut chain_in = vec![0u8; nb];
    let mut chain_fixed: Vec<Option<u8>> = vec![None; nb];
    let chain_ok = |t: usize, d: u8, chain_in: &mut Vec<u8>, fixed: &Vec<Option<u8>>| -> bool {
        if !chain_on || t >= nb || absorbed.contains(&t) {
            return false;
        }
        match fixed[t] {
            Some(f) => d & !f == 0,
            None => {
                chain_in[t] |= d;
                true
            }
        }
    };
    for n in 0..nb {
        if absorbed.contains(&n) {
            g.blocks.push(Vec::new());
            g.x.absent.insert(n);
            g.succ.push(succ[n].clone());
            continue;
        }
        g.x.inline = plan.as_ref().is_some_and(|p| p.inline_blocks.contains(&n));
        let mini_idx = plan.as_ref().and_then(|p| p.mini_of_block.get(&n).copied());
        let mini_set = mini_idx.map(|m| plan.as_ref().expect("plan").mini_blocks[&m].clone());
        let in_tail = plan.as_ref().is_some_and(|p| p.tail_blocks.contains(&n));
        g.start_block(format!("%blk{n}"));
        g.x.marks.clear();
        g.loop_probe_block(n);
        g.x.dirty = if g.x.inline {
            plan.as_ref()
                .and_then(|p| p.dirty_in.get(&n).copied())
                .unwrap_or(0)
        } else if chain_on {
            chain_in[n]
        } else {
            0
        };
        if chain_on {
            chain_fixed[n] = Some(g.x.dirty);
        }
        g.x.tok.clear();
        g.x.mcache.clear();
        g.x.gen += 1;
        let mut cur = n;
        loop {
            let (term, body) = terminator(&blocks[cur]);
            g.insns(cur, body)?;
            if let Some(fd) = folds.get(&cur) {
                emit_folded_region(g, &ctx, fd)?;
                if let Some(&next) = fold_chain.get(&cur) {
                    cur = next;
                    g.x_forget();
                    continue;
                }
                let nxt_skip = fd.skip;
                let c = g.cu(nxt_skip as u32);
                g.emit(format!("OpStore %pc {c}"));
                if chain_ok(nxt_skip, g.x.dirty, &mut chain_in, &chain_fixed) {
                    g.emit("OpStore %x_chain %true");
                }
                if mini_set.as_ref().is_some_and(|m| !m.contains(&nxt_skip)) {
                    g.emit("OpStore %x_ldone %true");
                }
                g.succ.push(succ[n].clone());
                break;
            }
            let edges = &raw_edges[cur];
            let fall = match term {
                None => edges.first().copied(),
                Some(_) => edges.get(1).copied(),
            };
            match term {
                None | Some("s_endpgm") => {
                    let nxt = if term.is_none() { fall } else { None };
                    let c = g.cu(nxt.unwrap_or(nb) as u32);
                    g.emit(format!("OpStore %pc {c}"));
                    if nxt.is_none() {
                        g.emit("OpStore %done %true");
                    } else if chain_ok(nxt.unwrap(), g.x.dirty, &mut chain_in, &chain_fixed) {
                        g.emit("OpStore %x_chain %true");
                    }
                    if mini_set
                        .as_ref()
                        .is_some_and(|m| nxt.is_none_or(|x| !m.contains(&x)))
                    {
                        g.emit("OpStore %x_ldone %true");
                    }
                    g.succ.push(if cur != n {
                        nxt.into_iter().collect()
                    } else {
                        succ[n].clone()
                    });
                }
                Some(op) => {
                    let tgt = edges[0];
                    if op == "s_branch" {
                        let c = g.cu(tgt as u32);
                        g.emit(format!("OpStore %pc {c}"));
                        if chain_ok(tgt, g.x.dirty, &mut chain_in, &chain_fixed) {
                            g.emit("OpStore %x_chain %true");
                        }
                        if mini_set.as_ref().is_some_and(|m| !m.contains(&tgt)) {
                            g.emit("OpStore %x_ldone %true");
                        }
                        g.succ.push(if cur != n { vec![tgt] } else { succ[n].clone() });
                    } else {
                        let (marks0, body0) = (g.x.marks.len(), g.body.len());
                        let cond = g.branch_condition(op);
                        let alt = g.cu(fall.unwrap_or(nb) as u32);
                        let r = g.tmp();
                        let ct = g.cu(tgt as u32);
                        g.emit(format!("{r} = OpSelect %uint {cond} {ct} {alt}"));
                        g.emit(format!("OpStore %pc {r}"));
                        if !g.x.inline && VOTED.contains(&op) {
                            if g.x.marks.len() != marks0 + 1
                                || g.x.marks.last().expect("mark").0 < body0
                            {
                                return Err(Unsupported(
                                    "wave64 emulation: a voted branch must start its own segment"
                                        .into(),
                                ));
                            }
                            g.emit("OpStore %x_chain %true");
                            if chain_on {
                                let d = g.x.dirty;
                                for t in std::iter::once(tgt).chain(fall) {
                                    if t < nb && chain_fixed[t].is_none() {
                                        chain_in[t] |= d;
                                    }
                                }
                            }
                        } else if chain_on {
                            let d = g.x.dirty;
                            let ct = chain_ok(tgt, d, &mut chain_in, &chain_fixed);
                            let cf = fall.is_some_and(|f| chain_ok(f, d, &mut chain_in, &chain_fixed));
                            match (ct, cf) {
                                (true, true) => g.emit("OpStore %x_chain %true"),
                                (true, false) => g.emit(format!("OpStore %x_chain {cond}")),
                                (false, true) => {
                                    let nc = g.tmp();
                                    g.emit(format!("{nc} = OpLogicalNot %bool {cond}"));
                                    g.emit(format!("OpStore %x_chain {nc}"));
                                }
                                (false, false) => {}
                            }
                        }
                        if let Some(m) = &mini_set {
                            let tgt_in = m.contains(&tgt);
                            let fall_in = fall.is_some_and(|f| m.contains(&f));
                            if !tgt_in && !fall_in {
                                g.emit("OpStore %x_ldone %true");
                            } else if !tgt_in && fall_in {
                                g.emit(format!("OpStore %x_ldone {cond}"));
                            } else if tgt_in && !fall_in {
                                let nc = g.tmp();
                                g.emit(format!("{nc} = OpLogicalNot %bool {cond}"));
                                g.emit(format!("OpStore %x_ldone {nc}"));
                            }
                        }
                        g.succ.push(if cur != n {
                            let mut v = vec![tgt];
                            if let Some(f) = fall.filter(|f| *f != tgt) {
                                v.push(f);
                            }
                            v
                        } else {
                            succ[n].clone()
                        });
                    }
                }
            }
            break;
        }
        if g.x.inline && !g.x.marks.is_empty() {
            return Err(Unsupported(
                "wave64 emulation: unexpected x_split in inline block".into(),
            ));
        }
        let lines: Vec<String> = g.body.iter().map(|l| l.trim().to_string()).collect();
        // A sync-free region is emitted inline inside wave-divergent control flow: a barrier there (an exchange
        // round of an op the planner did not count as one) would not be reached by every invocation.
        if plan.as_ref().is_some_and(|p| p.sync_free_blocks.contains(&n))
            && lines.iter().any(|l| l.contains("OpControlBarrier"))
        {
            return Err(Unsupported(
                "wave64 emulation: a barrier in a sync-free region".into(),
            ));
        }
        if g.x.marks.is_empty() {
            g.blocks.push(lines);
        } else {
            let mut cuts = vec![0];
            cuts.extend(g.x.marks.iter().map(|m| m.0));
            cuts.push(lines.len());
            let parts: Vec<Vec<String>> = cuts
                .windows(2)
                .map(|w| lines[w[0]..w[1]].to_vec())
                .collect();
            let mut parts = x_spill(g, parts)?.into_iter();
            g.blocks.push(parts.next().expect("first segment"));
            let marks = std::mem::take(&mut g.x.marks);
            for ((_, seg), part) in marks.iter().zip(parts) {
                g.x.segs.insert(*seg, part);
                if let Some(m) = mini_idx {
                    g.x.mini_segs.entry(m).or_default().push(*seg);
                } else if in_tail {
                    g.x.tail_segs.push(*seg);
                }
            }
        }
    }
    g.x.inline = false;
    g.body.clear();
    g.x.plan.0 = plan;
    Ok(())
}

struct Ctx<'a> {
    blocks: &'a [Vec<Insn>],
    raw_edges: &'a [Vec<usize>],
}

/// A block's terminator (`s_endpgm` or a branch) and the instructions before it.
fn terminator(blk: &[Insn]) -> (Option<&'static str>, &[Insn]) {
    for (k, ins) in blk.iter().enumerate() {
        let op = base_op(&ins.op);
        if op == "s_endpgm" {
            return (Some("s_endpgm"), &blk[..k]);
        }
        if let Some(b) = BRANCHES.iter().find(|b| **b == op) {
            return (Some(b), &blk[..k]);
        }
    }
    (None, blk)
}

fn kind_bits(kinds: &BTreeSet<&'static str>, read: bool) -> u8 {
    kinds
        .iter()
        .map(|k| match (*k, read) {
            ("mem", true) => opt::MEM_R,
            ("mem", false) => opt::MEM_W,
            ("lds", true) => opt::LDS_R,
            _ => opt::LDS_W,
        })
        .fold(0, |a, b| a | b)
}

/// A safe lane-local `s_cbranch_execz/nz` region inline behind `if (%active)` (`emit_folded_region`).
fn emit_folded_region(g: &mut Gen, ctx: &Ctx, fd: &Fold) -> Result<(), Unsupported> {
    let d = g.x.dirty;
    let reads_w = kind_bits(&fd.mem_reads, false);
    let writes_any = kind_bits(&fd.mem_writes, true) | kind_bits(&fd.mem_writes, false);
    if d & reads_w != 0 || d & writes_any != 0 {
        g.x_order_barrier();
    }
    g.x_forget();
    let act = g.active_b();
    let (lbl_do, lbl_end) = (g.tmp(), g.tmp());
    g.emit(format!("OpSelectionMerge {lbl_end} None"));
    g.emit(format!("OpBranchConditional {act} {lbl_do} {lbl_end}"));
    g.emit(format!("{lbl_do} = OpLabel"));
    let marks_before = g.x.marks.len();
    let body_before = g.body.len();
    match &fd.sub_tree {
        None => {
            let (_, body) = terminator(&ctx.blocks[fd.run]);
            for (i, ins) in body.iter().enumerate() {
                g.insn(fd.run, i, ins)?;
            }
        }
        Some(tree) => sub_tree(g, ctx, fd, tree)?,
    }
    if g.x.marks.len() != marks_before
        || g.body[body_before..]
            .iter()
            .any(|l| l.contains("OpControlBarrier"))
    {
        return Err(Unsupported(
            "wave64 emulation: a round inside a folded lane-local region".into(),
        ));
    }
    g.emit(format!("OpBranch {lbl_end}"));
    g.emit(format!("{lbl_end} = OpLabel"));
    g.x.dirty |= kind_bits(&fd.mem_reads, true) | kind_bits(&fd.mem_writes, false);
    g.x_forget();
    Ok(())
}

enum SubStep<'a> {
    Items(&'a [Item]),
    Item(&'a Item),
    GuardEnd(String),
    LoopEnd(usize, String, String, String),
}

fn sub_tree(g: &mut Gen, ctx: &Ctx, fd: &Fold, tree: &[Item]) -> Result<(), Unsupported> {
    let order = &fd.order;
    let idx_of: HashMap<usize, usize> = order.iter().enumerate().map(|(i, u)| (*u, i)).collect();
    let sub_end = order.len();
    for i in 0..=sub_end {
        g.cu(i as u32);
    }
    let c0 = g.cu(0);
    g.emit(format!("OpStore %pc {c0}"));
    let idx = |u: Option<&usize>| u.and_then(|u| idx_of.get(u).copied()).unwrap_or(sub_end) as u32;
    let mut stack = vec![SubStep::Items(tree)];
    while let Some(step) = stack.pop() {
        match step {
            SubStep::Items(items) => stack.extend(items.iter().rev().map(SubStep::Item)),
            SubStep::Item(Item::Block(b)) => {
                let u = order[*b];
                let blbl = g.tmp();
                g.emit(format!("OpBranch {blbl}"));
                g.emit(format!("{blbl} = OpLabel"));
                g.x_forget();
                let (uterm, body) = terminator(&ctx.blocks[u]);
                for (i, ins) in body.iter().enumerate() {
                    g.insn(u, i, ins)?;
                }
                let uedges = &ctx.raw_edges[u];
                match uterm {
                    None | Some("s_endpgm") => {
                        let nxt = if uterm.is_none() && !uedges.is_empty() {
                            idx(uedges.first())
                        } else {
                            sub_end as u32
                        };
                        let c = g.cu(nxt);
                        g.emit(format!("OpStore %pc {c}"));
                    }
                    Some("s_branch") => {
                        let c = g.cu(idx(uedges.first()));
                        g.emit(format!("OpStore %pc {c}"));
                    }
                    Some(uop) => {
                        let utgt = g.cu(idx(uedges.first()));
                        let ufall = g.cu(if uedges.len() > 1 {
                            idx(uedges.get(1))
                        } else {
                            sub_end as u32
                        });
                        let ucond = if uop == "s_cbranch_execz" || uop == "s_cbranch_execnz" {
                            let uact = g.active_b();
                            if uop == "s_cbranch_execz" {
                                let c = g.tmp();
                                g.emit(format!("{c} = OpLogicalNot %bool {uact}"));
                                c
                            } else {
                                uact
                            }
                        } else {
                            g.branch_condition(uop)
                        };
                        let ur = g.tmp();
                        g.emit(format!("{ur} = OpSelect %uint {ucond} {utgt} {ufall}"));
                        g.emit(format!("OpStore %pc {ur}"));
                    }
                }
            }
            SubStep::Item(Item::Guard(id, items)) => {
                let [v, c, d, e] = std::array::from_fn(|_| g.tmp());
                g.emit(format!("{v} = OpLoad %uint %pc"));
                let k = g.cu(*id as u32);
                g.emit(format!("{c} = OpIEqual %bool {v} {k}"));
                g.emit(format!("OpSelectionMerge {e} None"));
                g.emit(format!("OpBranchConditional {c} {d} {e}"));
                g.emit(format!("{d} = OpLabel"));
                stack.push(SubStep::GuardEnd(e));
                stack.push(SubStep::Items(items));
            }
            SubStep::Item(Item::Loop(id, items)) => {
                let [head, top, cont, end] = std::array::from_fn(|_| g.tmp());
                g.emit(format!("OpBranch {head}"));
                g.emit(format!("{head} = OpLabel"));
                g.emit(format!("OpLoopMerge {end} {cont} None"));
                g.emit(format!("OpBranch {top}"));
                g.emit(format!("{top} = OpLabel"));
                stack.push(SubStep::LoopEnd(*id, head, cont, end));
                stack.push(SubStep::Items(items));
            }
            SubStep::GuardEnd(e) => {
                g.emit(format!("OpBranch {e}"));
                g.emit(format!("{e} = OpLabel"));
            }
            SubStep::LoopEnd(id, head, cont, end) => {
                let (v, again) = (g.tmp(), g.tmp());
                g.emit(format!("OpBranch {cont}"));
                g.emit(format!("{cont} = OpLabel"));
                g.emit(format!("{v} = OpLoad %uint %pc"));
                let k = g.cu(id as u32);
                g.emit(format!("{again} = OpIEqual %bool {v} {k}"));
                g.emit(format!("OpBranchConditional {again} {head} {end}"));
                g.emit(format!("{end} = OpLabel"));
            }
        }
    }
    Ok(())
}

/// The `%name` tokens of a line (`_ID_REF`), as (start, end) byte ranges.
fn id_refs(line: &str) -> Vec<(usize, usize)> {
    let b = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let mut j = i + 1;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') {
                j += 1;
            }
            if j > i + 1 {
                out.push((i, j));
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// `(id, opcode, type)` of a definition line (`_DEF`: `(%\w+) = (Op\w+)(?: (%\w+))?` at the start).
fn def_of(line: &str) -> Option<(&str, &str, Option<&str>)> {
    let word = |t: &str| {
        t.bytes()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == b'_')
            .count()
    };
    let rest = line.strip_prefix('%')?;
    let n = word(rest);
    if n == 0 {
        return None;
    }
    let id = &line[..1 + n];
    let rest = rest[n..].strip_prefix(" = ")?;
    if !rest.starts_with("Op") {
        return None;
    }
    let m = word(&rest[2..]);
    if m == 0 {
        return None;
    }
    let op = &rest[..2 + m];
    let ty = rest[2 + m..].strip_prefix(" %").and_then(|t| {
        let k = word(t);
        (k > 0).then(|| &rest[2 + m + 1..2 + m + 2 + k])
    });
    Some((id, op, ty))
}

/// Values defined in one segment and used in a later one go through a Function variable (`x_spill`).
fn x_spill(g: &mut Gen, parts: Vec<Vec<String>>) -> Result<Vec<Vec<String>>, Unsupported> {
    // id -> (segment, type, spill variable)
    let mut defs: HashMap<String, (usize, Option<String>, Option<String>)> = HashMap::new();
    let mut out: Vec<Vec<String>> = Vec::new();
    for (k, part) in parts.iter().enumerate() {
        let mut used: Vec<String> = Vec::new();
        for line in part {
            for (a, b) in id_refs(line) {
                let r = &line[a..b];
                if defs.contains_key(r) && !used.iter().any(|u| u == r) {
                    used.push(r.to_string());
                }
            }
        }
        let mut loads = Vec::new();
        let mut rename: HashMap<String, String> = HashMap::new();
        for r in &used {
            let (seg, typ, var) = defs[r].clone();
            let var = match var {
                Some(v) => v,
                None => {
                    let Some(typ) = typ.clone().filter(|t| !t.starts_with("%_ptr")) else {
                        return Err(Unsupported(
                            "wave64 emulation: a pointer lives across a round".into(),
                        ));
                    };
                    let ptr = match typ.as_str() {
                        "%uint" => "%_ptr_Function_uint".to_string(),
                        "%bool" => "%_ptr_Function_bool".to_string(),
                        t => g
                            .x
                            .ptr_types
                            .entry(t.to_string())
                            .or_insert_with(|| format!("%_ptr_Function_x_{}", &t[1..]))
                            .clone(),
                    };
                    let v = format!("%xs_{}", &r[1..]);
                    g.x.spills.push((v.clone(), ptr));
                    out[seg].push(format!("OpStore {v} {r}"));
                    defs.insert(r.clone(), (seg, Some(typ), Some(v.clone())));
                    v
                }
            };
            let new = format!("{r}_r{k}");
            loads.push(format!(
                "{new} = OpLoad {} {var}",
                defs[r].1.clone().unwrap_or_default()
            ));
            rename.insert(r.clone(), new);
        }
        let body: Vec<String> = if rename.is_empty() {
            part.clone()
        } else {
            part.iter()
                .map(|l| {
                    let mut s = String::with_capacity(l.len());
                    let mut last = 0;
                    for (a, b) in id_refs(l) {
                        s.push_str(&l[last..a]);
                        s.push_str(rename.get(&l[a..b]).map_or(&l[a..b], String::as_str));
                        last = b;
                    }
                    s.push_str(&l[last..]);
                    s
                })
                .collect()
        };
        loads.extend(body);
        out.push(loads);
        for line in part {
            if let Some((id, op, ty)) = def_of(line) {
                if op != "OpLabel" {
                    defs.insert(id.to_string(), (k, ty.map(str::to_string), None));
                }
            }
        }
    }
    Ok(out)
}

/// Constants the emulated assemble asks for before anything else (`assemble`'s `if gen.emulate:` block).
pub(crate) fn prelude(g: &mut Gen) -> Result<(), Unsupported> {
    let all: Vec<&Vec<String>> = g
        .blocks
        .iter()
        .enumerate()
        .filter(|(i, _)| !g.x.absent.contains(i))
        .map(|(_, b)| b)
        .chain(g.x.segs.values())
        .collect();
    if all
        .iter()
        .any(|b| b.iter().any(|l| l.contains("OpGroupNonUniform") || l.contains("%sg_lane")))
    {
        return Err(Unsupported(
            "wave64 emulation: a subgroup operation is left".into(),
        ));
    }
    g.uses_subgroup = false;
    g.uses_vote = false;
    g.uses_ballot = false;
    g.uses_wave_bits = false;
    g.ps.uses_quad = false;
    g.uses_bcast_first = false;
    let (waves, mask, sched, sink) = g.x_sizes();
    let zero = sink - mask;
    let threads = x_threads(g);
    let [sx, sy, _] = x_size(g);
    for v in [
        0,
        1,
        2,
        3,
        6,
        31,
        63,
        0x948,
        mask,
        sched,
        sink,
        sink + 1,
        zero - 1,
        threads,
        waves,
        sx,
        sx * sy,
        0xFFFF_FFC0,
    ] {
        g.cu(v);
    }
    let missing = g.x.lanes - threads;
    for k in 0..zero.max(missing).div_ceil(threads) {
        g.cu(k * threads);
    }
    if missing != 0 {
        g.cu(missing - 1);
        g.cu(g.x.lanes + threads);
    }
    Ok(())
}

fn x_size(g: &Gen) -> [u32; 3] {
    match (&g.cs, &g.vsms.ms) {
        (Some(c), _) => c.size,
        (None, Some(m)) => m.size,
        _ => [64, 1, 1],
    }
}

/// The emulation's Function variables (`assemble`'s `if gen.emulate: fn += ...`).
pub(crate) fn fn_vars(g: &Gen, fn_: &mut Vec<String>) {
    if !g.x.on {
        return;
    }
    fn_.extend(
        [
            "%x_it = OpVariable %_ptr_Function_uint Function %c0",
            "%x_bar = OpVariable %_ptr_Function_bool Function %false",
            "%x_chain = OpVariable %_ptr_Function_bool Function %false",
        ]
        .map(String::from),
    );
    if g.x.has_mini {
        fn_.push("%x_ldone = OpVariable %_ptr_Function_bool Function %false".into());
    }
    for (var, ptr) in &g.x.spills {
        fn_.push(format!("{var} = OpVariable {ptr} Function"));
    }
    if g.x.uses_perm {
        fn_.push("%x_perm = OpVariable %_ptr_Function_uint Function %c0".into());
    }
}

fn x_threads(g: &Gen) -> u32 {
    let [a, b, c] = x_size(g);
    a * b * c
}

fn c(g: &Gen, v: u32) -> String {
    g.consts[&v].clone()
}

fn barrier(g: &Gen) -> String {
    format!(
        "OpControlBarrier {} {} {}",
        c(g, 2),
        c(g, 2),
        c(g, 0x948)
    )
}

/// The emulated prologue (`x_prologue`): `%pc`/`%done`, the invocation's lane and wave, `%x_buf` zeroing.
fn x_prologue(g: &Gen, threads: u32) -> Vec<String> {
    let (_, x_mask, _, x_sink) = g.x_sizes();
    let [sx, sy, _] = x_size(g);
    let mut l = vec![
        "%pc = OpVariable %_ptr_Function_uint Function %c0".to_string(),
        "%done = OpVariable %_ptr_Function_bool Function %false".to_string(),
    ];
    if g.stage == "ms" {
        l.push("%x_li = OpLoad %uint %local_index".into());
    } else {
        l.extend([
            "%x_lid = OpLoad %v3uint %local_id".to_string(),
            "%x_lx = OpCompositeExtract %uint %x_lid 0".to_string(),
            "%x_ly = OpCompositeExtract %uint %x_lid 1".to_string(),
            "%x_lz = OpCompositeExtract %uint %x_lid 2".to_string(),
            format!("%x_ly2 = OpIMul %uint %x_ly {}", c(g, sx)),
            format!("%x_lz2 = OpIMul %uint %x_lz {}", c(g, sx * sy)),
            "%x_lxy = OpIAdd %uint %x_lx %x_ly2".to_string(),
            "%x_li = OpIAdd %uint %x_lxy %x_lz2".to_string(),
        ]);
    }
    l.extend([
        format!("%x_lane = OpBitwiseAnd %uint %x_li {}", c(g, 63)),
        format!("%x_wave = OpShiftRightLogical %uint %x_li {}", c(g, 6)),
        format!("%x_wbase = OpBitwiseAnd %uint %x_li {}", c(g, 0xFFFF_FFC0)),
    ]);
    let zero = x_sink - x_mask;
    for k in 0..zero.div_ceil(threads) {
        l.extend([
            format!("%x_z{k} = OpIAdd %uint %x_li {}", c(g, k * threads)),
            format!("%x_zm{k} = OpExtInst %uint %glsl UMin %x_z{k} {}", c(g, zero - 1)),
            format!("%x_zi{k} = OpIAdd %uint %x_zm{k} {}", c(g, x_mask)),
            format!("%x_zp{k} = OpAccessChain %_ptr_WG_uint_x %x_buf %x_zi{k}"),
            format!("OpStore %x_zp{k} {}", c(g, 0)),
        ]);
    }
    let missing = g.x.lanes - threads;
    let rounds = if missing != 0 {
        missing.div_ceil(threads)
    } else {
        0
    };
    for k in 0..rounds {
        for (par, base) in [(0, threads), (1, g.x.lanes + threads)] {
            l.extend([
                format!("%x_y{k}_{par} = OpIAdd %uint %x_li {}", c(g, k * threads)),
                format!(
                    "%x_ym{k}_{par} = OpExtInst %uint %glsl UMin %x_y{k}_{par} {}",
                    c(g, missing - 1)
                ),
                format!("%x_yi{k}_{par} = OpIAdd %uint %x_ym{k}_{par} {}", c(g, base)),
                format!("%x_yp{k}_{par} = OpAccessChain %_ptr_WG_uint_x %x_buf %x_yi{k}_{par}"),
                format!("OpStore %x_yp{k}_{par} {}", c(g, 0)),
            ]);
        }
    }
    l.push(barrier(g));
    l
}

/// The round loop's head switching over `seg_ids` (`x_round_loop_head`).
fn x_round_loop_head(g: &Gen, seg_ids: &[u32]) -> Vec<String> {
    let (x_waves, x_mask, x_sched, x_sink) = g.x_sizes();
    let mut l: Vec<String> = [
        "OpBranch %loop_head",
        "%loop_head = OpLabel",
        "OpLoopMerge %loop_exit %loop_cont None",
        "OpBranch %x_round",
        "%x_round = OpLabel",
        "%x_itv = OpLoad %uint %x_it",
    ]
    .map(String::from)
    .to_vec();
    l.extend([
        format!("%x_s = OpUMod %uint %x_itv {}", c(g, 3)),
        format!("%x_n1 = OpIAdd %uint %x_itv {}", c(g, 1)),
        format!("%x_sn = OpUMod %uint %x_n1 {}", c(g, 3)),
        format!("%x_m0 = OpIMul %uint %x_sn {}", c(g, x_waves)),
        "%x_m1 = OpIAdd %uint %x_m0 %x_wave".to_string(),
        format!("%x_m2 = OpIMul %uint %x_m1 {}", c(g, 2)),
        format!("%x_m3 = OpIAdd %uint %x_m2 {}", c(g, x_mask)),
        format!("%x_m4 = OpIAdd %uint %x_m3 {}", c(g, 1)),
        format!("%x_ml = OpIEqual %bool %x_lane {}", c(g, 0)),
        format!("%x_m5 = OpSelect %uint %x_ml %x_m3 {}", c(g, x_sink)),
        format!("%x_m6 = OpSelect %uint %x_ml %x_m4 {}", c(g, x_sink)),
        "%x_mp5 = OpAccessChain %_ptr_WG_uint_x %x_buf %x_m5".to_string(),
        format!("OpStore %x_mp5 {}", c(g, 0)),
        "%x_mp6 = OpAccessChain %_ptr_WG_uint_x %x_buf %x_m6".to_string(),
        format!("OpStore %x_mp6 {}", c(g, 0)),
        format!("%x_q0 = OpIMul %uint %x_sn {}", c(g, 2)),
        format!("%x_q1 = OpIAdd %uint %x_q0 {}", c(g, x_sched)),
        format!("%x_q2 = OpIAdd %uint %x_q1 {}", c(g, 1)),
        format!("%x_ql = OpIEqual %bool %x_li {}", c(g, 0)),
        format!("%x_q3 = OpSelect %uint %x_ql %x_q1 {}", c(g, x_sink)),
        format!("%x_q4 = OpSelect %uint %x_ql %x_q2 {}", c(g, x_sink)),
        "%x_qp3 = OpAccessChain %_ptr_WG_uint_x %x_buf %x_q3".to_string(),
        format!("OpStore %x_qp3 {}", c(g, 0)),
        "%x_qp4 = OpAccessChain %_ptr_WG_uint_x %x_buf %x_q4".to_string(),
        format!("OpStore %x_qp4 {}", c(g, 0)),
    ]);
    l.extend(
        [
            "%x_d = OpLoad %bool %done",
            "%x_b = OpLoad %bool %x_bar",
            "%x_nd = OpLogicalNot %bool %x_d",
            "%x_nb = OpLogicalNot %bool %x_b",
            "%x_run = OpLogicalAnd %bool %x_nd %x_nb",
            "OpSelectionMerge %x_ran None",
            "OpBranchConditional %x_run %dispatch %x_ran",
            "%dispatch = OpLabel",
            "OpBranch %x_ch_head",
            "%x_ch_head = OpLabel",
            "OpLoopMerge %x_ch_merge %x_ch_cont None",
            "OpBranch %x_ch_body",
            "%x_ch_body = OpLabel",
            "%pcv = OpLoad %uint %pc",
            "OpSelectionMerge %sw_merge None",
        ]
        .map(String::from),
    );
    l.push(switch("%pcv", "%sw_default", seg_ids));
    l
}

fn switch(v: &str, default: &str, ids: &[u32]) -> String {
    let cases: Vec<String> = ids.iter().map(|i| format!("{i} %blk{i}")).collect();
    format!("OpSwitch {v} {default} {}", cases.join(" "))
}

/// A local multi-wave round loop over one region (`x_mini_scheduler`).
fn x_mini_scheduler(g: &Gen, midx: usize, seg_ids: &[u32]) -> Vec<String> {
    let (x_waves, x_mask, x_sched, x_sink) = g.x_sizes();
    let p = format!("%xm{midx}");
    let mut l = vec![
        "OpStore %x_ldone %false".to_string(),
        format!("OpBranch {p}_head"),
        format!("{p}_head = OpLabel"),
        format!("OpLoopMerge {p}_exit {p}_cont None"),
        format!("OpBranch {p}_round"),
        format!("{p}_round = OpLabel"),
        format!("{p}_itv = OpLoad %uint %x_it"),
        format!("{p}_s = OpUMod %uint {p}_itv {}", c(g, 3)),
        format!("{p}_n1 = OpIAdd %uint {p}_itv {}", c(g, 1)),
        format!("{p}_sn = OpUMod %uint {p}_n1 {}", c(g, 3)),
        format!("{p}_m0 = OpIMul %uint {p}_sn {}", c(g, x_waves)),
        format!("{p}_m1 = OpIAdd %uint {p}_m0 %x_wave"),
        format!("{p}_m2 = OpIMul %uint {p}_m1 {}", c(g, 2)),
        format!("{p}_m3 = OpIAdd %uint {p}_m2 {}", c(g, x_mask)),
        format!("{p}_m4 = OpIAdd %uint {p}_m3 {}", c(g, 1)),
        format!("{p}_ml = OpIEqual %bool %x_lane {}", c(g, 0)),
        format!("{p}_m5 = OpSelect %uint {p}_ml {p}_m3 {}", c(g, x_sink)),
        format!("{p}_m6 = OpSelect %uint {p}_ml {p}_m4 {}", c(g, x_sink)),
        format!("{p}_mp5 = OpAccessChain %_ptr_WG_uint_x %x_buf {p}_m5"),
        format!("OpStore {p}_mp5 {}", c(g, 0)),
        format!("{p}_mp6 = OpAccessChain %_ptr_WG_uint_x %x_buf {p}_m6"),
        format!("OpStore {p}_mp6 {}", c(g, 0)),
        format!("{p}_q0 = OpIMul %uint {p}_sn {}", c(g, 2)),
        format!("{p}_q1 = OpIAdd %uint {p}_q0 {}", c(g, x_sched)),
        format!("{p}_q2 = OpIAdd %uint {p}_q1 {}", c(g, 1)),
        format!("{p}_ql = OpIEqual %bool %x_li {}", c(g, 0)),
        format!("{p}_q3 = OpSelect %uint {p}_ql {p}_q1 {}", c(g, x_sink)),
        format!("{p}_q4 = OpSelect %uint {p}_ql {p}_q2 {}", c(g, x_sink)),
        format!("{p}_qp3 = OpAccessChain %_ptr_WG_uint_x %x_buf {p}_q3"),
        format!("OpStore {p}_qp3 {}", c(g, 0)),
        format!("{p}_qp4 = OpAccessChain %_ptr_WG_uint_x %x_buf {p}_q4"),
        format!("OpStore {p}_qp4 {}", c(g, 0)),
        format!("{p}_d = OpLoad %bool %x_ldone"),
        format!("{p}_run = OpLogicalNot %bool {p}_d"),
        format!("OpSelectionMerge {p}_ran None"),
        format!("OpBranchConditional {p}_run {p}_dispatch {p}_ran"),
        format!("{p}_dispatch = OpLabel"),
        format!("OpBranch {p}_ch_head"),
        format!("{p}_ch_head = OpLabel"),
        format!("OpLoopMerge {p}_ch_merge {p}_ch_cont None"),
        format!("OpBranch {p}_ch_body"),
        format!("{p}_ch_body = OpLabel"),
        format!("{p}_pcv = OpLoad %uint %pc"),
        format!("OpSelectionMerge {p}_sw_merge None"),
    ];
    l.push(switch(&format!("{p}_pcv"), &format!("{p}_default"), seg_ids));
    l
}

/// The end of a mini-scheduler round (`x_mini_scheduler_tail`).
fn x_mini_scheduler_tail(g: &Gen, midx: usize) -> Vec<String> {
    let x_sched = g.x_sizes().2;
    let p = format!("%xm{midx}");
    vec![
        format!("{p}_default = OpLabel"),
        "OpStore %x_ldone %true".to_string(),
        format!("OpBranch {p}_sw_merge"),
        format!("{p}_sw_merge = OpLabel"),
        format!("OpBranch {p}_ch_cont"),
        format!("{p}_ch_cont = OpLabel"),
        format!("{p}_chv = OpLoad %bool %x_chain"),
        "OpStore %x_chain %false".to_string(),
        format!("OpBranchConditional {p}_chv {p}_ch_head {p}_ch_merge"),
        format!("{p}_ch_merge = OpLabel"),
        format!("OpBranch {p}_ran"),
        format!("{p}_ran = OpLabel"),
        format!("{p}_d2 = OpLoad %bool %x_ldone"),
        format!("{p}_nd2 = OpLogicalNot %bool {p}_d2"),
        format!("{p}_c0 = OpSelect %uint {p}_nd2 {} {}", c(g, 1), c(g, 0)),
        format!("{p}_s0 = OpIMul %uint {p}_s {}", c(g, 2)),
        format!("{p}_s1 = OpIAdd %uint {p}_s0 {}", c(g, x_sched)),
        format!("{p}_p0 = OpAccessChain %_ptr_WG_uint_x %x_buf {p}_s1"),
        format!("{p}_a0 = OpAtomicIAdd %uint {p}_p0 {} {} {p}_c0", c(g, 2), c(g, 0)),
        format!("OpBranch {p}_cont"),
        format!("{p}_cont = OpLabel"),
        barrier(g),
        format!("{p}_r0 = OpLoad %uint {p}_p0"),
        format!("{p}_it1 = OpIAdd %uint {p}_itv {}", c(g, 1)),
        format!("OpStore %x_it {p}_it1"),
        format!("{p}_fin = OpIEqual %bool {p}_r0 {}", c(g, 0)),
        format!("OpBranchConditional {p}_fin {p}_exit {p}_head"),
        format!("{p}_exit = OpLabel"),
    ]
}

/// The end of a round after the switch (`x_scheduler_tail`).
fn x_scheduler_tail(g: &Gen) -> Vec<String> {
    let x_sched = g.x_sizes().2;
    let mut l: Vec<String> = [
        "%sw_default = OpLabel",
        "OpStore %done %true",
        "OpBranch %sw_merge",
        "%sw_merge = OpLabel",
        "OpBranch %x_ch_cont",
        "%x_ch_cont = OpLabel",
        "%x_chv = OpLoad %bool %x_chain",
        "OpStore %x_chain %false",
        "OpBranchConditional %x_chv %x_ch_head %x_ch_merge",
        "%x_ch_merge = OpLabel",
        "OpBranch %x_ran",
        "%x_ran = OpLabel",
        "%x_d2 = OpLoad %bool %done",
        "%x_b2 = OpLoad %bool %x_bar",
        "%x_nd2 = OpLogicalNot %bool %x_d2",
        "%x_nb2 = OpLogicalNot %bool %x_b2",
        "%x_w = OpLogicalAnd %bool %x_nd2 %x_nb2",
    ]
    .map(String::from)
    .to_vec();
    l.extend([
        format!("%x_c0 = OpSelect %uint %x_nd2 {} {}", c(g, 1), c(g, 0)),
        format!("%x_c1 = OpSelect %uint %x_w {} {}", c(g, 1), c(g, 0)),
        format!("%x_s0 = OpIMul %uint %x_s {}", c(g, 2)),
        format!("%x_s1 = OpIAdd %uint %x_s0 {}", c(g, x_sched)),
        format!("%x_s2 = OpIAdd %uint %x_s1 {}", c(g, 1)),
        "%x_p0 = OpAccessChain %_ptr_WG_uint_x %x_buf %x_s1".to_string(),
        "%x_p1 = OpAccessChain %_ptr_WG_uint_x %x_buf %x_s2".to_string(),
        format!("%x_a0 = OpAtomicIAdd %uint %x_p0 {} {} %x_c0", c(g, 2), c(g, 0)),
        format!("%x_a1 = OpAtomicIAdd %uint %x_p1 {} {} %x_c1", c(g, 2), c(g, 0)),
        "OpBranch %loop_cont".to_string(),
        "%loop_cont = OpLabel".to_string(),
        barrier(g),
        "%x_r0 = OpLoad %uint %x_p0".to_string(),
        "%x_r1 = OpLoad %uint %x_p1".to_string(),
        format!("%x_rel = OpIEqual %bool %x_r1 {}", c(g, 0)),
        "%x_b3 = OpLoad %bool %x_bar".to_string(),
        "%x_nrel = OpLogicalNot %bool %x_rel".to_string(),
        "%x_b4 = OpLogicalAnd %bool %x_b3 %x_nrel".to_string(),
        "OpStore %x_bar %x_b4".to_string(),
        format!("%x_it1 = OpIAdd %uint %x_itv {}", c(g, 1)),
        "OpStore %x_it %x_it1".to_string(),
        format!("%x_fin = OpIEqual %bool %x_r0 {}", c(g, 0)),
        "OpBranchConditional %x_fin %loop_exit %loop_head".to_string(),
        "%loop_exit = OpLabel".to_string(),
    ]);
    l
}

fn seg_lines(g: &Gen, i: u32) -> &Vec<String> {
    if (i as usize) < g.blocks.len() {
        &g.blocks[i as usize]
    } else {
        &g.x.segs[&i]
    }
}

/// Places the emulated program (`assemble`'s emulate branches): returns (Function variables, flow lines).
pub(crate) fn place(g: &mut Gen) -> (Vec<String>, Vec<String>) {
    let plan_box = std::mem::take(&mut g.x.plan);
    let plan = plan_box.0.as_ref();
    let threads = x_threads(g);
    let mut lines = x_prologue(g, threads);
    let mut body: Vec<String> = Vec::new();
    match plan {
        Some(plan) => {
            let mut count = 0;
            match &plan.mode {
                Mode::InlineAll(tree) => {
                    crate::assemble::place_structured_count(g, tree, &mut body, &mut count)
                }
                Mode::Hybrid(steps) => {
                    for step in steps {
                        match step {
                            Step::InlineBlock(b) => {
                                body.push(format!("OpBranch %blk{b}"));
                                body.push(format!("%blk{b} = OpLabel"));
                                body.extend(g.blocks[*b].iter().cloned());
                            }
                            Step::InlineSyncFree(it, pre_bar) => {
                                if *pre_bar {
                                    body.push(barrier(g));
                                }
                                crate::assemble::place_structured_count(
                                    g,
                                    std::slice::from_ref(it),
                                    &mut body,
                                    &mut count,
                                );
                            }
                            Step::MiniScheduler(midx, mblocks, pre_bar) => {
                                if *pre_bar {
                                    body.push(barrier(g));
                                }
                                let mut ids: BTreeSet<u32> =
                                    mblocks.iter().map(|b| *b as u32).collect();
                                ids.extend(g.x.mini_segs.get(midx).into_iter().flatten());
                                let ids: Vec<u32> = ids.into_iter().collect();
                                body.extend(x_mini_scheduler(g, *midx, &ids));
                                for i in &ids {
                                    body.push(format!("%blk{i} = OpLabel"));
                                    body.extend(seg_lines(g, *i).iter().cloned());
                                    body.push(format!("OpBranch %xm{midx}_sw_merge"));
                                }
                                body.extend(x_mini_scheduler_tail(g, *midx));
                            }
                            Step::TailScheduler(tblocks, pre_bar) => {
                                if *pre_bar {
                                    body.push(barrier(g));
                                }
                                let mut ids: BTreeSet<u32> =
                                    tblocks.iter().map(|b| *b as u32).collect();
                                ids.extend(g.x.tail_segs.iter().copied());
                                let ids: Vec<u32> = ids.into_iter().collect();
                                body.extend(x_round_loop_head(g, &ids));
                                for i in &ids {
                                    body.push(format!("%blk{i} = OpLabel"));
                                    body.extend(seg_lines(g, *i).iter().cloned());
                                    body.push("OpBranch %sw_merge".into());
                                }
                                body.extend(x_scheduler_tail(g));
                            }
                        }
                    }
                }
            }
            let bars = lines
                .iter()
                .chain(&body)
                .filter(|l| l.contains("OpControlBarrier"))
                .count();
            if bars < 2 {
                body.push(barrier(g));
            }
        }
        None => {
            let mut ids: Vec<u32> = (0..g.blocks.len())
                .filter(|i| !g.x.absent.contains(i))
                .map(|i| i as u32)
                .collect();
            ids.extend(g.x.segs.keys().copied());
            ids.sort_unstable();
            lines.extend(x_round_loop_head(g, &ids));
            for i in &ids {
                body.push(format!("%blk{i} = OpLabel"));
                body.extend(seg_lines(g, *i).iter().cloned());
                body.push("OpBranch %sw_merge".into());
            }
            body.extend(x_scheduler_tail(g));
        }
    }
    let flow = lines.split_off(2);
    g.x.plan = plan_box;
    (lines, flow.into_iter().chain(body).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_line;

    fn block(lines: &[&str]) -> Vec<Insn> {
        lines.iter().map(|l| parse_line(&format!("\t{l}")).expect("instruction")).collect()
    }

    #[test]
    fn cas_loop_read_takes_the_first_lanes_value() {
        // lib_cs_03141's allocator: s19 = readfirstlane(v14) computes the new header, v14 is the CAS compare value.
        let cas = block(&[
            "ds_read_b32 v14, v10 offset:4108",
            "s_waitcnt lgkmcnt(0)",
            "v_readfirstlane_b32 s19, v14",
            "s_and_b32 s27, s19, 0xffffff",
            "v_mov_b32_e32 v7, s27",
            "ds_cmpst_rtn_b32 v7, v10, v14, v7 offset:4108",
        ]);
        let (reads, rfl) = uniform_lds_reads(&[cas.clone()]);
        assert_eq!(reads, BTreeSet::from([(0, 0)]));
        assert_eq!(rfl, BTreeSet::from([(0, 2)]));
        // No LDS atomic in the program: nothing to do.
        let plain = block(&[
            "ds_read_b32 v14, v10",
            "v_readfirstlane_b32 s19, v14",
            "v_add_nc_u32_e32 v1, v14, v1",
        ]);
        assert!(uniform_lds_reads(&[plain]).1.is_empty());
        // The vector value is redefined before any use, or EXEC changes between the read and the readfirstlane.
        let dead = block(&[
            "ds_read_b32 v14, v10",
            "v_readfirstlane_b32 s19, v14",
            "v_mov_b32_e32 v14, 0",
            "ds_add_u32 v10, v14",
        ]);
        assert!(uniform_lds_reads(&[dead]).1.is_empty());
        let exec = block(&[
            "ds_read_b32 v14, v10",
            "v_cmpx_gt_u32_e32 s10, v0",
            "v_readfirstlane_b32 s19, v14",
            "ds_add_u32 v10, v14",
        ]);
        assert!(uniform_lds_reads(&[exec]).1.is_empty());
    }
}
