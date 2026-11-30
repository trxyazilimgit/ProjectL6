//! The vertex and mesh shader halves of `translate()` in `tools/rdna2spirv.py`.
//!
//! * Mesh shaders (`ms`) run as NGG wave64 programs. PSV0 in the DXBC container gives NumThreads,
//!   MaxOutputVertices/Primitives and the output topology (triangles only). System inputs: v5 = the lane's first
//!   launch vertex id (linear group index * NumThreads + local index), s3 = merged-wave info with the wave id in
//!   [27:24]; user data in s0..s31 from push constants, as in every stage (`assemble_vsms`).
//! * Vertex shaders (`vs`): v0 = vertex id and v3 = instance id, both zero-based (VertexIndex - BaseVertex,
//!   InstanceIndex - BaseInstance). A call to the driver's fetch program (`s_swappc_b64`) is replaced by Vulkan
//!   vertex inputs written into v(4 + 4r + c) at entry.
//! * Both: pos1..pos3 exports map to ClipDistance / CullDistance / the misc vector by the OSG1 signature
//!   (`pos_export_layout`).

use crate::cfg::{fold_far_branches, BRANCHES};
use crate::gen::export_vs::Dist;
use crate::gen::{Gen, Unsupported};
use crate::inputs::{
    input_signature, mesh_psv, output_signature_full, vertex_input_locations, Sources,
};
use crate::ir::{base_op, Insn, Kind};
use crate::translate::{fit_shared_memory, lds_need, park_masks, translate_blocks};
use std::collections::{BTreeMap, BTreeSet};

/// pos export index -> component -> (clip or cull, index); misc system values; clip and cull counts.
pub type PosLayout = (
    BTreeMap<u32, BTreeMap<u32, (Dist, u32)>>,
    BTreeSet<u32>,
    u32,
    u32,
);

/// Maps pos1..pos3 export components to ClipDistance / CullDistance (`pos_export_layout`): pos0 is the position;
/// with a misc output (Layer, ViewportIndex, shading rate) pos1 is the misc vector and the distances start at pos2,
/// else at pos1; clip distances come before cull distances, packed four per export, eight at most.
pub fn pos_export_layout(osg1: &[(u32, u32, u32, u8, u8)]) -> PosLayout {
    let misc: BTreeSet<u32> = osg1
        .iter()
        .map(|e| e.2)
        .filter(|sv| matches!(sv, 4 | 5 | 23))
        .collect();
    let elems = |want: u32| {
        let mut v: Vec<(u32, u32, u8)> = osg1
            .iter()
            .filter(|e| e.2 == want)
            .map(|&(reg, sem, _, mask, _)| (sem, reg, mask))
            .collect();
        v.sort_unstable();
        v
    };
    let mut slots = Vec::new();
    let mut clip_n = 0;
    for (_, _, mask) in elems(2) {
        for c in 0..4 {
            if (mask >> c) & 1 != 0 {
                slots.push((Dist::Clip, clip_n));
                clip_n += 1;
            }
        }
    }
    let mut cull_n = 0;
    for (_, _, mask) in elems(3) {
        for c in 0..4 {
            if (mask >> c) & 1 != 0 {
                slots.push((Dist::Cull, cull_n));
                cull_n += 1;
            }
        }
    }
    let base = if misc.is_empty() { 1 } else { 2 };
    let mut map: BTreeMap<u32, BTreeMap<u32, (Dist, u32)>> = BTreeMap::new();
    for (k, t) in slots.iter().take(8).enumerate() {
        let k = k as u32;
        map.entry(base + k / 4).or_default().insert(k % 4, *t);
    }
    let clip_n = clip_n.min(8);
    let cull_n = cull_n.min(8 - clip_n);
    (map, misc, clip_n, cull_n)
}

/// Prefixes of instructions whose VGPR operands are all sources (`VGPR_READ_ONLY_PREFIXES`).
const VGPR_READ_ONLY_PREFIXES: [&str; 9] = [
    "exp",
    "buffer_store",
    "tbuffer_store",
    "image_store",
    "v_cmp",
    "ds_write",
    "global_store",
    "flat_store",
    "scratch_store",
];

/// Ops that also read their destination VGPR.
const READS_DST: [&str; 13] = [
    "v_swap_b32",
    "v_fmac_f32",
    "v_mac_f32",
    "v_mac_legacy_f32",
    "v_fmac_f16",
    "v_dot4c_i32_i8",
    "v_pk_fmac_f16",
    "v_dot2c_f32_f16",
    "v_dot2c_i32_i16",
    "v_dot2c_u32_u16",
    "v_dot4c_u32_u8",
    "v_dot8c_i32_i4",
    "v_dot8c_u32_u4",
];

/// VGPRs a straight-line program reads before writing them (`read_before_write_vgprs`).
pub fn read_before_write_vgprs(insns: &[Insn]) -> BTreeSet<u32> {
    let mut written = BTreeSet::new();
    let mut first = BTreeSet::new();
    for ins in insns {
        let (a, op) = (&ins.args, ins.op.as_str());
        if a.is_empty() {
            continue;
        }
        let reads_all = VGPR_READ_ONLY_PREFIXES.iter().any(|p| op.starts_with(p))
            || (op.starts_with("global_atomic_") && !ins.mods.iter().any(|m| m == "glc"));
        let sdwa_reads_dst = op.ends_with("_sdwa")
            && ins.mods.iter().any(|m| m == "dst_unused:UNUSED_PRESERVE")
            && ins
                .mods
                .iter()
                .any(|m| m.starts_with("dst_sel:BYTE_") || m.starts_with("dst_sel:WORD_"));
        let mut regs = Vec::new();
        let from = if reads_all || sdwa_reads_dst { 0 } else { 1 };
        for x in a.iter().skip(from) {
            match &x.kind {
                Kind::Vgpr { r, n } => regs.extend(*r..r + n),
                Kind::Vlist(rs) => regs.extend(rs.iter().copied()),
                _ => {}
            }
        }
        let bop = base_op(op);
        if (READS_DST.contains(&bop)
            || ((op.starts_with("global_load_") || op.starts_with("buffer_load_"))
                && op.contains("_d16")
                && !op.contains("format")))
            && matches!(a[0].kind, Kind::Vgpr { .. })
        {
            regs.push(a[0].reg().expect("vgpr"));
        }
        for r in regs {
            if !written.contains(&r) {
                first.insert(r);
            }
        }
        if !reads_all {
            if let Kind::Vgpr { r, n } = a[0].kind {
                if bop == "v_swap_b32" {
                    written.extend(a.iter().take(2).filter_map(|x| match x.kind {
                        Kind::Vgpr { r, .. } => Some(r),
                        _ => None,
                    }));
                } else {
                    written.extend(r..r + n);
                }
            }
        }
    }
    first
}

/// The mesh-shader setup of `translate` (PSV0 limits, LDS size, the constants `assemble` uses).
fn prepare_ms(g: &mut Gen, src: &Sources, insns: &[Insn]) -> Result<(), Unsupported> {
    let container = src.container()?;
    let psv = mesh_psv(&container).ok_or_else(|| Unsupported("mesh PSV0".into()))?;
    if psv.topology != 2 {
        return Err(Unsupported(format!("mesh topology {}", psv.topology)));
    }
    if !(1..=1024).contains(&psv.threads)
        || !(1..=256).contains(&psv.maxv)
        || !(1..=512).contains(&psv.maxp)
    {
        return Err(Unsupported("mesh limits".into()));
    }
    g.vsms.ms = Some(psv);
    g.cu(psv.threads);
    let need = lds_need(insns, i128::from(psv.shared.div_ceil(4)));
    let mut n = 16i128;
    while n < need {
        n *= 2;
    }
    g.lds_dwords = n.min(16384) as u32;
    g.cu(g.lds_dwords);
    g.cu(g.lds_dwords - 1);
    for i in [
        2, 3, 5, 6, 10, 12, 20, 24, 31, 63, 0x108, 0x1FF, 0xFFF, psv.maxv, psv.maxp,
    ] {
        g.cu(i);
    }
    Ok(())
}

/// The geometry shader setup of `translate`: input registers (position or not) from ISG1, outputs from OSG1, one
/// output vertex per `GS_OP_EMIT`.
fn prepare_gs(g: &mut Gen, src: &Sources, insns: &[Insn]) -> Result<(), Unsupported> {
    let container = src.container()?;
    let mut ins_by_reg: BTreeMap<u32, u32> = BTreeMap::new();
    for (reg, _, sv, _) in input_signature(&container) {
        if let Some(&old) = ins_by_reg.get(&reg) {
            if (old == 1) != (sv == 1) {
                return Err(Unsupported("gs signature".into()));
            }
        }
        ins_by_reg.entry(reg).or_insert(sv);
    }
    let ins: Vec<(u32, u32)> = ins_by_reg.into_iter().collect();
    let outs = crate::inputs::output_signature(&container);
    if ins.is_empty() || outs.is_empty() {
        return Err(Unsupported("gs signature".into()));
    }
    let n_emit = insns
        .iter()
        .filter(|i| {
            base_op(&i.op) == "s_sendmsg" && i.args.iter().any(|x| x.text().contains("GS_OP_EMIT"))
        })
        .count() as u32;
    if !(1..=64).contains(&n_emit) {
        return Err(Unsupported("gs emit count".into()));
    }
    let nreg = outs.iter().map(|(r, _)| *r).max().unwrap_or(0) + 1;
    g.vsms.gs = Some(crate::gen::gs::GsInfo {
        ins,
        outs,
        nreg,
        maxv: n_emit,
    });
    for i in [0, 1, 3, 8, 64, 128, 0x4000, nreg, 64 << 16] {
        g.cu(i);
    }
    for i in 0..=n_emit * nreg {
        g.cu(i);
    }
    Ok(())
}

/// The vertex/mesh stage setup of `translate`, from the mesh PSV0 to the fetch-call replacement; returns the
/// program without the fetch call.
pub fn prepare(g: &mut Gen, src: &Sources, insns: Vec<Insn>) -> Result<Vec<Insn>, Unsupported> {
    if g.stage == "gs" {
        prepare_gs(g, src, &insns)?;
    }
    if g.stage == "ms" {
        prepare_ms(g, src, &insns)?;
    }
    let container = src.container().ok();
    let (map, misc, clip, cull) = pos_export_layout(&output_signature_full(container.as_deref()));
    g.vsms.pos_map = map;
    g.vsms.pos_misc = misc;
    g.vsms.clip_count = clip;
    g.vsms.cull_count = cull;
    let mut insns = insns;
    if g.stage == "vs" && insns.iter().any(|i| base_op(&i.op) == "s_swappc_b64") {
        let container = src.container()?;
        let sig: Vec<_> = input_signature(&container)
            .into_iter()
            .filter(|s| s.2 == 0)
            .collect();
        let predicted: BTreeSet<u32> = sig
            .iter()
            .flat_map(|&(reg, ..)| (0..4).map(move |c| 4 + 4 * reg + c))
            .collect();
        let reads: BTreeSet<u32> = read_before_write_vgprs(&insns)
            .into_iter()
            .filter(|&r| r >= 4)
            .collect();
        if !reads.is_subset(&predicted) {
            return Err(Unsupported("fetch mapping".into()));
        }
        g.vsms.vertex_inputs = vertex_input_locations(&sig)?;
        g.vsms.vertex_signature = sig.clone();
        for (reg, _) in g.vsms.vertex_inputs.clone() {
            for c in 0..4 {
                g.cu(4 + 4 * reg + c);
            }
        }
        insns.retain(|i| base_op(&i.op) != "s_swappc_b64");
    }
    Ok(insns)
}

/// The rest of `translate` for a vertex or mesh shader: blocks or the straight line, then `assemble_vsms`.
pub fn finish(
    g: &mut Gen,
    insns: Vec<Insn>,
    opts: &crate::translate::Options,
) -> Result<String, Unsupported> {
    if g.ll.ms && !(g.stage == "ms" && g.wave64 && opts.wave64_emulate && g.vsms.ms.is_some()) {
        g.ll.ms = false;
    }
    if g.ll.ms {
        return ms_lane_local(g, fold_far_branches(insns));
    }
    if g.stage == "ms" && g.wave64 && opts.wave64_emulate {
        if let Some(m) = &g.vsms.ms {
            let [x, y, z] = m.size;
            g.x.on = true;
            g.x.lanes = (x * y * z).div_ceil(64) * 64;
        }
    }
    let insns = fold_far_branches(insns);
    if matches!(g.stage.as_str(), "vs" | "gs") && g.wave64 && opts.wave64_graphics_emulate {
        // The wave64 graphics emulation (`gen::lanes`), as for a pixel shader: the host forms a GS's subgroups
        // too, so a wave64 GS is exact as a partially filled wave.
        g.ps.w64 = crate::gen::lanes::Wave64Gfx::new(&insns);
    }
    let is_branch = |i: &Insn| BRANCHES.contains(&base_op(&i.op));
    if insns.iter().any(|i| is_branch(i) && i.is_empty()) {
        return Err(Unsupported("branch without encoding".into()));
    }
    if g.x.on {
        if g.stage == "ms" && pl6_env::var_os("RC_W64_LL_SURVEY").is_some() {
            g.ll.fail = Some(lane_local_survey(g, &insns));
        }
        crate::emulate::translate_emulated(g, &insns)?;
        return crate::assemble_vsms::assemble(g);
    }
    if insns.iter().any(is_branch) {
        translate_blocks(g, &insns)?;
        return crate::assemble_vsms::assemble(g);
    }
    park_masks(g, &[&insns[..]], &[vec![]]);
    fit_shared_memory(g);
    let end = insns
        .iter()
        .position(|i| base_op(&i.op) == "s_endpgm")
        .unwrap_or(insns.len());
    g.exec_changes = insns[..end].iter().any(Gen::may_write_exec);
    g.insns(0, &insns[..end])?;
    crate::assemble_vsms::assemble(g)
}

/// PL6 (Y2) RC_MS_LANE_LOCAL: a wave64 mesh program with every lane running alone (`LaneLocal::ms`): the native
/// blocks per lane where the prover (`w64_lane_local::prove_from`) approves every vote, spills per lane, first-lane
/// reads only where the source is the same in every lane (or the thread index with every lane on). Any `Err` (or a subgroup op left in the module) sends the program to
/// the emulation, with the reason in the index entry's `wave64_lane_local_refused`.
fn ms_lane_local(g: &mut Gen, insns: Vec<Insn>) -> Result<String, Unsupported> {
    g.ll.on = true;
    let insns = if g.ll.level2 { ms_const_bfm(g, insns) } else { insns };
    let (blocks, raw_edges, succ) = crate::translate::build_blocks(g, &insns)?;
    if g.ll.level2 {
        // Lanes of one wave can take different paths here; a barrier on some paths only is a hang on the host.
        if let Err(why) = ms_barrier_paths(&blocks, &succ, &BTreeSet::new()) {
            // One s_barrier off the common count (the console's lone-wave barrier, e.g. thread 0's ALLOC_REQ
            // block of _MS_VS_TransformD_c5fd36bb_Wrapped~23) is dropped when that makes every path equal and no LDS
            // access follows it before the next barrier (RC_MS_LL_NO_BARRIER_DROP=1: refuse instead).
            let fix = (pl6_env::var_os("RC_MS_LL_NO_BARRIER_DROP").is_none())
                .then(|| ms_unequal_barrier_fix(&blocks, &succ))
                .flatten();
            match fix {
                Some(p) => {
                    let pc = blocks[p.0][p.1].pc;
                    g.ll.assume.push(format!("barrier-drop-unequal@{pc:#x}"));
                    g.ll.drop_at.insert(p);
                }
                None => return Err(Unsupported(format!("lane-local: {why}"))),
            }
        }
    }
    let refs: Vec<&[Insn]> = blocks.iter().map(Vec::as_slice).collect();
    park_masks(g, &refs, &succ);
    let scc_live = crate::w64_emulate_opt::scc_live_outs(&blocks, &succ);
    if !g.ll.level2 {
        let memory = crate::w64_lane_local::Memory::Ordered;
        g.ll.proof =
            crate::w64_lane_local::prove_from(&blocks, &raw_edges, &succ, &g.lanes, &scc_live, memory, Some(5))
                .map_err(|e| Unsupported(format!("lane-local: {e}")))?;
    }
    // v5 starts as the thread index (`assemble_vsms`).
    (g.ll.ms_rfl, g.ll.ms_rfl_tid) =
        crate::w64_lane_local::uniform_rfl_whole_wave(&blocks, &raw_edges, &succ, &g.lanes, &scc_live, Some(5));
    if g.ll.level2 {
        ms_level2_plan(g, &blocks, &raw_edges, &succ, &scc_live);
    }
    let lds_w = blocks.iter().flatten().any(|i| {
        let op = base_op(&i.op);
        op.starts_with("ds_") && !op.starts_with("ds_read") && !op.starts_with("ds_swizzle")
    });
    g.ll.drop_barriers = !lds_w && g.ll.xch.is_empty() && pl6_env::var_os("RC_MS_LL_KEEP_BARRIERS").is_none();
    if g.ll.level2
        && !g.ll.drop_barriers
        && pl6_env::var_os("RC_MS_LL_KEEP_BARRIERS").is_none()
        && pl6_env::var("RC_MS_LL_MIN_BARRIERS").is_ok_and(|v| v == "1" || v == "2" || v == "3")
    {
        // 1 (= 3): the shared exchange barriers only (validated exact on 12985); 2: also drop the s_barriers the
        // phase analysis finds unneeded (EXPERIMENTAL: 12985 loses the device with barrier 1 dropped, cause open).
        let mode = pl6_env::var("RC_MS_LL_MIN_BARRIERS").unwrap_or_default();
        let (mut drop, note) = ms_min_barriers(&blocks, &succ);
        if mode != "2" {
            drop.clear();
        }
        ms_merge_exchanges(g, &blocks);
        g.ll.assume.push(note.clone());
        g.ll.barrier_note = note;
        g.ll.drop_at.extend(drop);
    }
    g.x.scc_live = Some(scc_live);
    fit_shared_memory(g);
    g.exec_changes = blocks.iter().flatten().any(Gen::may_write_exec);
    let is_branch = |i: &Insn| BRANCHES.contains(&base_op(&i.op));
    let end = blocks.len() as u32;
    g.x.seg = end + 1;
    crate::translate::translate_block_loop_pub(g, &blocks, &raw_edges, &succ, end, is_branch)?;
    // PL6 (Y2) RC_MS_LL_EXCLUDE_RULES=a,b: a program that needs one of these rules is refused (rule-level exclude).
    if let Ok(ex) = pl6_env::var("RC_MS_LL_EXCLUDE_RULES") {
        let ex: Vec<&str> = ex.split(',').map(str::trim).filter(|x| !x.is_empty()).collect();
        let hit: BTreeSet<String> = g
            .ll
            .assume
            .iter()
            .map(|a| crate::w64_lane_local::ll_rule(a).to_string())
            .filter(|r| ex.iter().any(|x| r.starts_with(x)))
            .collect();
        if !hit.is_empty() {
            let hit: Vec<String> = hit.into_iter().collect();
            g.ll.fails.push(format!("excluded rule {}", hit.join(", ")));
            g.ll.fail.get_or_insert_with(|| "excluded rule".into());
        }
    }
    if g.ll.fail.is_some() {
        // Every reason (`LaneLocal::fails`), not only the first.
        return Err(Unsupported(format!("lane-local: {}", g.ll.fails.join(" ;; "))));
    }
    crate::w64_lane_local::finish(g)?;
    let text = crate::assemble_vsms::assemble(g)?;
    match g.ll.fail.take() {
        Some(why) => Err(Unsupported(format!("lane-local: {why}"))),
        None => Ok(text),
    }
}

/// PL6 (Y2) RC_MS_LANE_LOCAL=2: the per-site choices of the "assumed" lane-local form (`LaneLocal::level2`).
/// * `s_cbranch_execz` whose skipped region is a plain forward region (every block in it leaves only to the region
///   or its end): the fall-through form, exact whenever any lane of the wave is active. Any other (a loop exit):
///   the lane's own bit.
/// * `v_readfirstlane_b32` with EXEC full in a block on every path to the end and on no cycle (every invocation
///   runs it once, so a workgroup barrier there is reached by all): exchanged through workgroup memory (exact).
/// * `v_readfirstlane_b32` of a `ds_read_b32` at a constant address earlier in its block, no LDS write in between:
///   the lane reads the address itself (assumes no other wave writes it in between).
/// * `v_readfirstlane_b32 s, v` followed by `v_cmp_ne/eq` of `s` and `v`: the uniform-test idiom (own value).
fn ms_level2_plan(
    g: &mut Gen,
    blocks: &[Vec<Insn>],
    raw_edges: &[Vec<usize>],
    succ: &[Vec<usize>],
    scc_live: &BTreeSet<crate::w64_emulate_opt::Pos>,
) {
    use crate::ir::{Kind, Operand};
    let full = crate::w64_lane_local::rfl_exec_full(blocks, raw_edges, succ, &g.lanes, scc_live, Some(5));
    let threads = g.vsms.ms.as_ref().map_or(64, |m| m.size.iter().product());
    let ll = &mut g.ll;
    ll.threads = threads;
    for (b, blk) in blocks.iter().enumerate() {
        for (i, ins) in blk.iter().enumerate() {
            ll.pcs.insert((b, i), ins.pc);
            if BRANCHES.contains(&base_op(&ins.op)) {
                ll.pcs.insert((b, usize::MAX), ins.pc);
            }
        }
    }
    for (n, blk) in blocks.iter().enumerate() {
        let Some(last) = blk.last() else { continue };
        if base_op(&last.op) != "s_cbranch_execz" || raw_edges[n].len() != 2 {
            continue;
        }
        let (tgt, fall) = (raw_edges[n][0], raw_edges[n][1]);
        if tgt > fall && (fall..tgt).all(|k| succ[k].iter().all(|&s| s >= fall && s <= tgt)) {
            ll.fall.insert(n);
        }
    }
    let ends: Vec<usize> = (0..blocks.len())
        .filter(|&b| blocks[b].iter().any(|i| base_op(&i.op) == "s_endpgm"))
        .collect();
    // A block every invocation runs exactly once: on every path from the entry to the one s_endpgm block, and
    // on no cycle (so a workgroup barrier in it is reached once by the whole workgroup, whatever lanes branched).
    let reach = |from: &[usize], skip: usize| -> Vec<bool> {
        let mut seen = vec![false; blocks.len()];
        let mut work: Vec<usize> = from.iter().copied().filter(|&x| x != skip).collect();
        while let Some(x) = work.pop() {
            if x >= blocks.len() || seen[x] {
                continue;
            }
            seen[x] = true;
            work.extend(succ[x].iter().copied().filter(|&y| y != skip));
        }
        seen
    };
    let once = |b: usize| -> bool {
        let &[end] = ends.as_slice() else { return false };
        let cut = b != 0 && !reach(&[0], b)[end];
        let in_cycle = reach(&succ[b], usize::MAX)[b];
        (b == 0 || cut) && !in_cycle
    };
    let vreg = |o: Option<&Operand>| match o.map(|x| &x.kind) {
        Some(Kind::Vgpr { r, n: 1 }) => Some(*r),
        _ => None,
    };
    let sreg = |o: Option<&Operand>| match o.map(|x| &x.kind) {
        Some(Kind::Sgpr { r, n: 1 }) => Some(*r),
        _ => None,
    };
    // Wave reductions with an idempotent op (`LaneLocal::red`).
    for (b, blk) in blocks.iter().enumerate() {
        let mut reduced: BTreeSet<u32> = BTreeSet::new();
        for (i, ins) in blk.iter().enumerate() {
            let op = base_op(&ins.op);
            let regs: Vec<Option<u32>> = ins.args.iter().map(|x| vreg(Some(x))).collect();
            let idem = ["v_min_u32", "v_min_i32", "v_max_u32", "v_max_i32", "v_min_f32", "v_max_f32", "v_and_b32", "v_or_b32"];
            if ins.op.ends_with("_dpp")
                && idem.iter().any(|p| ins.op.starts_with(p))
                && regs.len() == 3
                && regs[0].is_some()
                && regs[0] == regs[1]
                && regs[1] == regs[2]
            {
                ll.red.insert((b, i));
                reduced.extend(regs[0]);
            } else if op.starts_with("v_permlane") && regs.get(1).copied().flatten().is_some_and(|r| reduced.contains(&r)) {
                ll.red.insert((b, i));
                reduced.extend(regs[0]);
            } else if op == "v_readlane_b32"
                && regs.get(1).copied().flatten().is_some_and(|r| reduced.contains(&r))
                && matches!(ins.args.get(2).map(|x| &x.kind), Some(Kind::Imm(_)))
            {
                ll.red.insert((b, i));
            }
        }
    }
    for (b, blk) in blocks.iter().enumerate() {
        for (i, ins) in blk.iter().enumerate() {
            if base_op(&ins.op) != "v_readfirstlane_b32"
                || ll.ms_rfl.contains(&(b, i))
                || ll.ms_rfl_tid.contains(&(b, i))
            {
                continue;
            }
            if once(b) && full.contains(&(b, i)) {
                let slot = ll.xch.len() as u32;
                ll.xch.insert((b, i), slot);
                continue;
            }
            let (Some(v), Some(s)) = (vreg(ins.args.get(1)), sreg(ins.args.first())) else {
                continue;
            };
            let mut found = None;
            for j in (0..i).rev() {
                let pj = &blk[j];
                let op = base_op(&pj.op);
                if op.starts_with("ds_") && !op.starts_with("ds_read") {
                    break;
                }
                if op == "ds_read_b32" && vreg(pj.args.first()) == Some(v) {
                    let a = vreg(pj.args.get(1));
                    let off = pj
                        .mods
                        .iter()
                        .find_map(|m| m.strip_prefix("offset:").and_then(|x| x.parse::<u32>().ok()))
                        .unwrap_or(0);
                    let def = blk[..j].iter().rev().find(|d| a.is_some() && vreg(d.args.first()) == a);
                    if let Some(d) = def {
                        if base_op(&d.op) == "v_mov_b32" {
                            if let Some(Kind::Imm(k)) = d.args.get(1).map(|x| &x.kind) {
                                found = Some((*k as u32).wrapping_add(off));
                            }
                        }
                    }
                    break;
                }
                if vreg(pj.args.first()) == Some(v) {
                    break;
                }
            }
            if let Some(addr) = found {
                ll.lds_rfl.insert((b, i), addr);
                continue;
            }
            if let Some(c) = blk[i + 1..].iter().find(|x| base_op(&x.op).starts_with("v_cmp")) {
                let op = base_op(&c.op);
                let has_s = c.args.iter().skip(1).any(|x| sreg(Some(x)) == Some(s));
                let has_v = c.args.iter().skip(1).any(|x| vreg(Some(x)) == Some(v));
                if (op.starts_with("v_cmp_ne") || op.starts_with("v_cmp_eq")) && has_s && has_v {
                    ll.idiom_rfl.insert((b, i));
                }
            }
        }
    }
}

/// PL6 (Y2) level 2: `s_bfm_b64 s[r:r+1], size, offset` with immediates is a constant (e.g. 7, 23 = 0x3F800000,
/// 1.0f, in s[r]; the compiler builds float constants this way), not necessarily a lane mask: it becomes `s_mov_b64`
/// of the same value, so the lane mask analysis sees data. The bits are what the hardware writes either way; a use
/// as a mask goes through the data-to-mask path. Per-program validation decides.
fn ms_const_bfm(g: &mut Gen, mut insns: Vec<Insn>) -> Vec<Insn> {
    let imm = |o: Option<&crate::ir::Operand>| match o.map(|x| &x.kind) {
        Some(Kind::Imm(v)) => Some(*v),
        _ => None,
    };
    let sites: Vec<(usize, u32, u64)> = insns
        .iter()
        .enumerate()
        .filter(|(_, i)| base_op(&i.op) == "s_bfm_b64")
        .filter_map(|(k, i)| {
            let Some(Kind::Sgpr { r, n: 2 }) = i.args.first().map(|x| &x.kind) else { return None };
            let (size, off) = (imm(i.args.get(1))?, imm(i.args.get(2))?);
            let v = (((1u128 << (size as u32 & 63)) - 1) << (off as u32 & 63)) as u64;
            Some((k, *r, v))
        })
        .collect();
    // A wave64 VOP3 compare's SGPR destination is a pair; a wave32-syntax listing prints only its first register
    // (`v_cmp_ge_f32_e64 s56, ...` writes s[56:57]).
    for i in insns.iter_mut() {
        let op = base_op(&i.op).to_string();
        if op.starts_with("v_cmp_") && i.op.ends_with("_e64") {
            if let Some(Kind::Sgpr { r, n }) = i.args.first_mut().map(|x| &mut x.kind) {
                if *n == 1 && *r % 2 == 0 {
                    *n = 2;
                    g.ll.assume.push(format!("vopc-sdst64@{:#x}", i.pc));
                }
            }
        }
    }
    for (_, k, v) in sites.into_iter().map(|(k, r, v)| (r, k, v)) {
        let pc = insns[k].pc;
        insns[k].op = "s_mov_b64".into();
        insns[k].args.truncate(1);
        insns[k].args.push(crate::ir::Operand::new(Kind::Imm(v as i128)));
        g.ll.assume.push(format!("bfm-constant@{pc:#x}"));
    }
    insns
}

/// PL6 (Y2) level 2: every path from the entry to an end passes the same number of `s_barrier`s and none is in a
/// cycle. The console counts barrier arrivals per wave and a wave that ends no longer counts (a wave that skips
/// a barrier under EXEC=0 is fine there); lane-local lanes of one wave can take different paths and every host
/// invocation must reach each barrier (else the workgroup hangs: _MS_VS_TransformD_c5fd36bb_Wrapped~23).
fn ms_unequal_barrier_fix(blocks: &[Vec<Insn>], succ: &[Vec<usize>]) -> Option<(usize, usize)> {
    let bars: Vec<(usize, usize)> = blocks
        .iter()
        .enumerate()
        .flat_map(|(b, blk)| {
            blk.iter().enumerate().filter(|(_, i)| base_op(&i.op) == "s_barrier").map(move |(i, _)| (b, i))
        })
        .collect();
    let ok: Vec<(usize, usize)> = bars
        .iter()
        .copied()
        .filter(|&p| ms_barrier_paths(blocks, succ, &BTreeSet::from([p])).is_ok())
        .collect();
    let &[p] = ok.as_slice() else { return None };
    // No LDS access after it up to the next barrier on any path.
    let lds = |i: &Insn| base_op(&i.op).starts_with("ds_");
    let mut seen = BTreeSet::new();
    let mut work: Vec<(usize, usize)> = vec![(p.0, p.1 + 1)];
    while let Some((b, from)) = work.pop() {
        let mut stop = false;
        for i in &blocks[b][from..] {
            if lds(i) {
                return None;
            }
            if base_op(&i.op) == "s_barrier" {
                stop = true;
                break;
            }
        }
        if !stop {
            for &s in &succ[b] {
                if seen.insert(s) {
                    work.push((s, 0));
                }
            }
        }
    }
    Some(p)
}

fn ms_barrier_paths(blocks: &[Vec<Insn>], succ: &[Vec<usize>], skip: &BTreeSet<(usize, usize)>) -> Result<(), String> {
    let mut depth: Vec<Option<usize>> = vec![None; blocks.len()];
    if blocks.is_empty() {
        return Ok(());
    }
    depth[0] = Some(0);
    let mut work = vec![0usize];
    let mut end: Option<usize> = None;
    while let Some(b) = work.pop() {
        let d = depth[b].unwrap()
            + blocks[b]
                .iter()
                .enumerate()
                .filter(|(i, x)| base_op(&x.op) == "s_barrier" && !skip.contains(&(b, *i)))
                .count();
        if succ[b].is_empty() {
            match end {
                None => end = Some(d),
                Some(e) if e != d => {
                    return Err(format!("barriers on unequal paths ({e} and {d} to an end)"));
                }
                _ => {}
            }
        }
        for &s in &succ[b] {
            match depth[s] {
                None => {
                    depth[s] = Some(d);
                    work.push(s);
                }
                Some(e) if e != d => {
                    let pc = blocks[s].first().map_or(0, |i| i.pc);
                    return Err(format!("barriers on unequal paths ({e} and {d} at {pc:#x})"));
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// PL6 (Y2) RC_MS_LL_MIN_BARRIERS=1: the `s_barrier`s of a lane-local mesh program that guard no LDS dependence.
/// Every path must reach a block with the same barrier count (else nothing is dropped), so the k-th barrier on
/// any path is the same workgroup-wide barrier k and splits phase k from phase k+1. An LDS access has a
/// constant address when its address VGPR is a `v_mov_b32` immediate earlier in the block (plus `offset:`); any
/// other address conflicts with everything. Barrier k is kept when an access after it (up to the next kept
/// barrier) and one before it (since the last kept barrier) touch the same address and one is a write; it is
/// dropped otherwise. Any global/image store or atomic keeps every barrier.
fn ms_min_barriers(blocks: &[Vec<Insn>], succ: &[Vec<usize>]) -> (BTreeSet<(usize, usize)>, String) {
    let none = |why: &str| (BTreeSet::new(), format!("min-barriers: none dropped ({why})"));
    let vreg = |k: Option<&crate::ir::Operand>| match k.map(|x| &x.kind) {
        Some(Kind::Vgpr { r, n: 1 }) => Some(*r),
        _ => None,
    };
    for i in blocks.iter().flatten() {
        let op = base_op(&i.op);
        if op.contains("store") || op.contains("atomic") || (op.starts_with("ds_") && !op.starts_with("ds_read") && !op.starts_with("ds_write") && !op.starts_with("ds_swizzle")) {
            return none(&format!("{op} at {:#x}", i.pc));
        }
    }
    // Barrier count at each block entry.
    let mut depth: Vec<Option<usize>> = vec![None; blocks.len()];
    depth[0] = Some(0);
    let mut work = vec![0usize];
    while let Some(b) = work.pop() {
        let d = depth[b].unwrap() + blocks[b].iter().filter(|i| base_op(&i.op) == "s_barrier").count();
        for &s in &succ[b] {
            match depth[s] {
                None => {
                    depth[s] = Some(d);
                    work.push(s);
                }
                Some(e) if e != d => return none(&format!("block {s} reached after {e} and {d} barriers")),
                _ => {}
            }
        }
    }
    // (phase, write?, address) of each LDS access; the barrier positions by index.
    let mut acc: Vec<(usize, bool, Option<u32>)> = Vec::new();
    let mut bars: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for (b, blk) in blocks.iter().enumerate() {
        let Some(mut d) = depth[b] else { continue };
        for (i, ins) in blk.iter().enumerate() {
            let op = base_op(&ins.op);
            if op == "s_barrier" {
                bars.entry(d).or_default().push((b, i));
                d += 1;
                continue;
            }
            let (w, a) = if op.starts_with("ds_write") {
                (true, vreg(ins.args.first()))
            } else if op.starts_with("ds_read") {
                (false, vreg(ins.args.get(1)))
            } else if op.starts_with("ds_") {
                (true, None)
            } else {
                continue;
            };
            let off = ins.mods.iter().find_map(|m| m.strip_prefix("offset:").and_then(|x| x.parse::<u32>().ok())).unwrap_or(0);
            // The last instruction writing the address VGPR (a `ds_write`'s first operand is its address, not a result).
            let def = blk[..i]
                .iter()
                .rev()
                .find(|x| a.is_some() && !base_op(&x.op).starts_with("ds_write") && vreg(x.args.first()) == a);
            let addr = match (op, def) {
                ("ds_write_b32" | "ds_read_b32", Some(x)) if base_op(&x.op) == "v_mov_b32" => match x.args.get(1).map(|o| &o.kind) {
                    Some(Kind::Imm(k)) => Some((*k as u32).wrapping_add(off)),
                    _ => None,
                },
                _ => None,
            };
            acc.push((d, w, addr));
        }
    }
    let n = bars.keys().next_back().map_or(0, |k| k + 1);
    let clash = |x: &(usize, bool, Option<u32>), y: &(usize, bool, Option<u32>)| {
        (x.1 || y.1) && (x.2.is_none() || y.2.is_none() || x.2 == y.2)
    };
    let mut pending: Vec<(usize, bool, Option<u32>)> = acc.iter().filter(|a| a.0 == 0).copied().collect();
    let (mut drop, mut kept) = (BTreeSet::new(), Vec::new());
    for k in 0..n {
        let next: Vec<_> = acc.iter().filter(|a| a.0 == k + 1).copied().collect();
        if pending.iter().any(|p| next.iter().any(|q| clash(p, q))) {
            kept.push(k);
            pending = next;
        } else {
            drop.extend(bars.get(&k).into_iter().flatten().copied());
            pending.extend(next);
        }
    }
    let list: Vec<String> = acc
        .iter()
        .map(|(d, w, a)| format!("p{d}{}{}", if *w { "W" } else { "R" }, a.map_or("?".into(), |a| a.to_string())))
        .collect();
    let note = format!(
        "min-barriers: {} workgroup barriers, kept {:?}, dropped {} s_barrier; LDS {}",
        n,
        kept,
        drop.len(),
        list.join(" ")
    );
    (drop, note)
}

/// PL6 (Y2) RC_MS_LL_MIN_BARRIERS=1: first-lane exchanges in one block share the first one's barrier when the
/// later ones' source VGPR is not written in between (`LaneLocal::xch_follow`).
fn ms_merge_exchanges(g: &mut Gen, blocks: &[Vec<Insn>]) {
    let writes = |ins: &Insn, v: u32| match ins.args.first().map(|x| &x.kind) {
        Some(Kind::Vgpr { r, n }) => v >= *r && v < r + n,
        _ => false,
    } || base_op(&ins.op).starts_with("v_swap");
    let xs: Vec<((usize, usize), u32)> = g.ll.xch.iter().map(|(p, s)| (*p, *s)).collect();
    let mut leader: Option<(usize, usize)> = None;
    for ((b, i), slot) in xs {
        let ins = &blocks[b][i];
        let src = ins.args.get(1).cloned();
        let v = match src.as_ref().map(|x| &x.kind) {
            Some(Kind::Vgpr { r, n: 1 }) => Some(*r),
            _ => None,
        };
        let joined = match (leader, v, src) {
            (Some((lb, li)), Some(v), Some(src)) if lb == b && blocks[b][li + 1..i].iter().all(|x| !writes(x, v)) => {
                g.ll.xch_follow.entry((lb, li)).or_default().push((slot, src));
                g.ll.xch_nobar.insert((b, i));
                g.ll.assume.push(format!("xch-shared-barrier@{:#x}", ins.pc));
                true
            }
            _ => false,
        };
        if !joined {
            leader = Some((b, i));
        }
    }
}

/// `RC_W64_LL_SURVEY`: what the lane-local prover (`w64_lane_local`) says of a mesh shader, for the index entry's
/// `wave64_lane_local_refused`. Mesh shaders are not lowered lane-local; this only measures what stands in the way.
fn lane_local_survey(g: &Gen, insns: &[Insn]) -> String {
    let mut scratch = Gen::new(&g.stage, true, true);
    let Ok((blocks, raw_edges, succ)) = crate::translate::build_blocks(&mut scratch, insns) else {
        return "survey: no blocks".into();
    };
    let refs: Vec<&[Insn]> = blocks.iter().map(Vec::as_slice).collect();
    let lanes = crate::lane_masks::analyse(&refs, &succ, true);
    let live = crate::w64_emulate_opt::scc_live_outs(&blocks, &succ);
    let memory = crate::w64_lane_local::Memory::RaceFree;
    // v5 starts as the thread index (`assemble_vsms`).
    match crate::w64_lane_local::prove_from(&blocks, &raw_edges, &succ, &lanes, &live, memory, Some(5)) {
        Ok(p) => format!(
            "survey: proved, {} memory conflicts, {} thread-index reads",
            p.mem_conflicts,
            p.rfl_thread.len()
        ),
        Err(e) => {
            // Every refusal, not only the first (`w64_lane_local::blockers`).
            let all = crate::w64_lane_local::blockers(&blocks, &raw_edges, &succ, &lanes, &live, Some(5));
            format!("survey: {e} ;; all {}: {}", all.len(), all.join(" ;; "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_and_cull_layout() {
        // Two clip distances (xy) and one cull distance (x), no misc output: pos1 = clip0 clip1 cull0.
        let osg = [(0, 0, 1, 0xf, 0), (1, 0, 2, 0x3, 0), (2, 0, 3, 0x1, 0)];
        let (map, misc, clip, cull) = pos_export_layout(&osg);
        assert!(misc.is_empty());
        assert_eq!((clip, cull), (2, 1));
        assert_eq!(map[&1][&0], (Dist::Clip, 0));
        assert_eq!(map[&1][&2], (Dist::Cull, 0));
        // With a Layer output the distances move to pos2.
        let osg = [
            (0, 0, 1, 0xf, 0),
            (1, 0, 4, 0x1, 0),
            (2, 0, 2, 0xf, 0),
            (3, 1, 2, 0x1, 0),
        ];
        let (map, misc, clip, _) = pos_export_layout(&osg);
        assert_eq!(misc, BTreeSet::from([4]));
        assert_eq!(clip, 5);
        assert_eq!(map[&3][&0], (Dist::Clip, 4));
    }
}
