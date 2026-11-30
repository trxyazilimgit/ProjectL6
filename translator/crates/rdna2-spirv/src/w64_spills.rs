//! The part of `tools/wave64_halves.py` the translation of a wave64 vertex shader depends on (SHADER-10): its
//! `scalar_spills`, the `(vgpr, lane)` slots of VGPRs used only as SGPR spill storage, which `halves_analysis`
//! moves to parked scalar slots so a spill to lanes 32..63 stays exact on a 32-wide subgroup.
//!
//! The rest of the analysis (taint tiers, `uniform_readlane`) is not ported: a `v_readlane_b32` the spill slots
//! do not cover is refused in a wave64 vertex shader, since Python may read it from the lane's own copy. The tier
//! only goes to the index (the default `--wave64-graphics=warn` never refuses), so it is not needed here.

use crate::ir::{base_op, Insn, Kind, Operand};
use crate::lane_masks::{self, MaskReg};
use std::collections::{BTreeSet, HashSet};

const MOVREL: [&str; 5] = [
    "v_movrels_b32",
    "v_movreld_b32",
    "v_movrelsd_b32",
    "v_movrelsd_2_b32",
    "v_swaprel_b32",
];

fn vgprs(a: &Operand) -> Vec<u32> {
    match &a.kind {
        Kind::Vgpr { r, n } => (*r..r + n).collect(),
        Kind::Vlist(rs) => rs.clone(),
        _ => Vec::new(),
    }
}

fn single_vgpr(a: &Operand) -> Option<u32> {
    match a.kind {
        Kind::Vgpr { r, n: 1 } => Some(r),
        _ => None,
    }
}

fn imm(a: &Operand) -> Option<u32> {
    match a.kind {
        Kind::Imm(v) => Some((v & 63) as u32),
        _ => None,
    }
}

/// VGPRs that `wave64_halves.Analysis` can never put in its uniform set `u` (so no `v_readlane` of them is a
/// `uniform_readlane`): no vector ALU op other than `v_writelane` / `v_readlane` names them. Only a `v_*` result
/// (or a `v_swap` of a uniform register) joins `u`; memory loads and lane writes leave it, and `u` starts empty.
pub fn never_uniform(blocks: &[&[Insn]]) -> BTreeSet<u32> {
    let (mut lane, mut other) = (BTreeSet::new(), BTreeSet::new());
    for blk in blocks {
        for ins in blk.iter() {
            let op = base_op(&ins.op);
            if !op.starts_with("v_") {
                continue;
            }
            let set = if op == "v_writelane_b32" || op == "v_readlane_b32" {
                &mut lane
            } else {
                &mut other
            };
            for x in &ins.args {
                set.extend(vgprs(x));
            }
        }
    }
    lane.difference(&other).copied().collect()
}

/// PL6 (Y2), for the wave64 exchange emulation only: the spill slots `(vgpr, lane)` kept as per-invocation scalars,
/// decided slot by slot instead of VGPR by VGPR. The VGPR must be named only by `v_writelane_b32` /
/// `v_readlane_b32` at constant lanes (below any v_movrel), as in `pure_spill_vgprs`; a slot is left out (still
/// exchanged) when any write gives it a lane mask (EXEC, or a register the analysis holds as a mask) or any access
/// finds it holding a parked mask. A VGPR whose other lanes park masks no longer loses its scalar slots.
pub fn scalar_spill_slots(
    blocks: &[&[Insn]],
    succ: &[Vec<usize>],
    an: &lane_masks::Analysis,
) -> Vec<(u32, u32)> {
    let (mut cand, mut bad_vgpr, mut bad_slot) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    let mut movrel_min: Option<u32> = None;
    let mut seen = HashSet::new();
    let mut work = vec![0usize];
    while let Some(n) = work.pop() {
        if n < blocks.len() && seen.insert(n) {
            work.extend(succ[n].iter().copied());
        }
    }
    for (b, blk) in blocks.iter().enumerate() {
        for (i, ins) in blk.iter().enumerate() {
            let op = base_op(&ins.op);
            let a = &ins.args;
            let masks = &an.masks[b][i];
            if MOVREL.contains(&op) {
                for x in a {
                    if let Kind::Vgpr { r, .. } = x.kind {
                        movrel_min = Some(movrel_min.map_or(r, |m| m.min(r)));
                    }
                }
            }
            if op == "v_writelane_b32" && a.len() == 3 && !matches!(a[1].kind, Kind::Vgpr { .. }) {
                if let (Some(vr), Some(l)) = (single_vgpr(&a[0]), imm(&a[2])) {
                    let slot = lane_masks::lane_slot(&a[0], &a[2]);
                    let is_mask = matches!(&a[1].kind, Kind::Special(t) if t.starts_with("exec"))
                        || lane_masks::kind(masks, &a[1]).is_some_and(|k| k != lane_masks::MaskKind::Either);
                    if slot.is_some_and(|s| masks.contains_key(&s)) || is_mask {
                        bad_slot.insert((vr, l));
                    } else if seen.contains(&b) {
                        cand.insert((vr, l));
                    }
                    continue;
                }
            }
            if op == "v_readlane_b32" && a.len() == 3 {
                if let (Some(vr), Some(l)) = (single_vgpr(&a[1]), imm(&a[2])) {
                    let slot = lane_masks::lane_slot(&a[1], &a[2]);
                    if slot.is_some_and(|s| masks.contains_key(&s)) {
                        bad_slot.insert((vr, l));
                    }
                    continue;
                }
            }
            for x in a {
                bad_vgpr.extend(vgprs(x));
            }
        }
    }
    cand.into_iter()
        .filter(|s| {
            !bad_slot.contains(s) && !bad_vgpr.contains(&s.0) && movrel_min.is_none_or(|m| s.0 < m)
        })
        .collect()
}

/// PL6 (Y2): the flow-sensitive half of [`scalar_spill_slots`] under the exchange emulation. A VGPR named only by
/// `v_writelane_b32` of a non-VGPR source and `v_readlane_b32`, both at a constant lane, below any v_movrel, has
/// every write to a slot go through `writelane`; once the slot is parked, each of them also stores its scalar to
/// the parked SGPR, so that SGPR always equals the slot. A `v_readlane_b32` that only data writes reach (no lane
/// mask write and no path from the entry without a write, a forward must-analysis over the blocks) can read it
/// there instead of shuffling through an exchange round. Returns (slots to park, the reads (block, index)).
pub fn flow_spill_reads(
    blocks: &[&[Insn]],
    succ: &[Vec<usize>],
    an: &lane_masks::Analysis,
) -> (BTreeSet<(u32, u32)>, BTreeSet<(usize, usize)>) {
    const DATA: u8 = 1;
    const MASK: u8 = 2;
    const UNSET: u8 = 4;
    let mut bad_vgpr = BTreeSet::new();
    let mut slots = BTreeSet::new();
    let mut movrel_min: Option<u32> = None;
    // Per instruction: Some((slot, write kind)) of a spill write, Some((slot, 0)) of a spill read.
    let mut acc: Vec<Vec<Option<((u32, u32), u8)>>> = Vec::new();
    for (b, blk) in blocks.iter().enumerate() {
        let mut row = Vec::new();
        for (i, ins) in blk.iter().enumerate() {
            let op = base_op(&ins.op);
            let a = &ins.args;
            let masks = &an.masks[b][i];
            let mut this = None;
            if MOVREL.contains(&op) {
                for x in a {
                    if let Kind::Vgpr { r, .. } = x.kind {
                        movrel_min = Some(movrel_min.map_or(r, |m| m.min(r)));
                    }
                }
            }
            let spill = match op {
                "v_writelane_b32" if a.len() == 3 && !matches!(a[1].kind, Kind::Vgpr { .. }) => {
                    single_vgpr(&a[0]).zip(imm(&a[2]))
                }
                "v_readlane_b32" if a.len() == 3 => single_vgpr(&a[1]).zip(imm(&a[2])),
                _ => None,
            };
            match spill {
                Some(slot) if op == "v_writelane_b32" => {
                    let is_mask = matches!(&a[1].kind, Kind::Special(t) if t.starts_with("exec"))
                        || lane_masks::kind(masks, &a[1]).is_some_and(|k| k != lane_masks::MaskKind::Either);
                    slots.insert(slot);
                    this = Some((slot, if is_mask { MASK } else { DATA }));
                }
                Some(slot) => {
                    slots.insert(slot);
                    this = Some((slot, 0));
                }
                None => {
                    for x in a {
                        bad_vgpr.extend(vgprs(x));
                    }
                }
            }
            row.push(this);
        }
        acc.push(row);
    }
    let ok = |s: &(u32, u32)| !bad_vgpr.contains(&s.0) && movrel_min.is_none_or(|m| s.0 < m);
    let slots: Vec<(u32, u32)> = slots.into_iter().filter(|s| ok(s)).collect();
    let idx: std::collections::HashMap<(u32, u32), usize> =
        slots.iter().enumerate().map(|(k, s)| (*s, k)).collect();
    let nb = blocks.len();
    let mut ins_state: Vec<Option<Vec<u8>>> = vec![None; nb];
    if nb == 0 || slots.is_empty() {
        return (BTreeSet::new(), BTreeSet::new());
    }
    ins_state[0] = Some(vec![UNSET; slots.len()]);
    let mut work = vec![0usize];
    let transfer = |b: usize, st: &mut Vec<u8>| {
        for x in acc[b].iter().flatten() {
            if x.1 != 0 {
                if let Some(&k) = idx.get(&x.0) {
                    st[k] = x.1;
                }
            }
        }
    };
    while let Some(b) = work.pop() {
        let mut st = ins_state[b].clone().expect("reached");
        transfer(b, &mut st);
        for &s in &succ[b] {
            if s >= nb {
                continue;
            }
            match &mut ins_state[s] {
                Some(old) => {
                    let mut grew = false;
                    for (o, n) in old.iter_mut().zip(&st) {
                        if *o | *n != *o {
                            *o |= *n;
                            grew = true;
                        }
                    }
                    if grew {
                        work.push(s);
                    }
                }
                slot @ None => {
                    *slot = Some(st.clone());
                    work.push(s);
                }
            }
        }
    }
    let (mut park, mut reads) = (BTreeSet::new(), BTreeSet::new());
    for b in 0..nb {
        let Some(mut st) = ins_state[b].clone() else { continue };
        for (i, x) in acc[b].iter().enumerate() {
            let Some((slot, w)) = x else { continue };
            let Some(&k) = idx.get(slot) else { continue };
            if *w != 0 {
                st[k] = *w;
            } else if st[k] == DATA {
                reads.insert((b, i));
                park.insert(*slot);
            }
        }
    }
    (park, reads)
}

/// `Analysis._find_pure_spill_vgprs`: VGPRs only written by `v_writelane_b32` of a non-VGPR scalar at a constant
/// lane and only read by `v_readlane_b32` at a constant lane, never holding a parked lane mask, below any v_movrel.
fn pure_spill_vgprs(blocks: &[&[Insn]], an: &lane_masks::Analysis) -> BTreeSet<u32> {
    let (mut cand, mut bad) = (BTreeSet::new(), BTreeSet::new());
    let mut movrel_min: Option<u32> = None;
    for (b, blk) in blocks.iter().enumerate() {
        for (i, ins) in blk.iter().enumerate() {
            let op = base_op(&ins.op);
            let a = &ins.args;
            let masks = &an.masks[b][i];
            if MOVREL.contains(&op) {
                for x in a {
                    if let Kind::Vgpr { r, .. } = x.kind {
                        movrel_min = Some(movrel_min.map_or(r, |m| m.min(r)));
                    }
                }
            }
            if op == "v_writelane_b32"
                && a.len() == 3
                && imm(&a[2]).is_some()
                && !matches!(a[1].kind, Kind::Vgpr { .. })
            {
                if let Some(vr) = single_vgpr(&a[0]) {
                    let slot = lane_masks::lane_slot(&a[0], &a[2]);
                    let is_mask = matches!(&a[1].kind, Kind::Special(t) if t.starts_with("exec"))
                        || lane_masks::kind(masks, &a[1]).is_some_and(|k| k != lane_masks::MaskKind::Either);
                    if slot.is_some_and(|s| masks.contains_key(&s)) || is_mask {
                        bad.insert(vr);
                    } else {
                        cand.insert(vr);
                    }
                    continue;
                }
            }
            if op == "v_readlane_b32" && a.len() == 3 && imm(&a[2]).is_some() {
                if let Some(vr) = single_vgpr(&a[1]) {
                    let slot = lane_masks::lane_slot(&a[1], &a[2]);
                    if slot.is_some_and(|s| masks.contains_key(&s)) {
                        bad.insert(vr);
                    } else {
                        cand.insert(vr);
                    }
                    continue;
                }
            }
            for x in a {
                bad.extend(vgprs(x));
            }
        }
    }
    cand.into_iter()
        .filter(|v| !bad.contains(v) && movrel_min.is_none_or(|m| *v < m))
        .collect()
}

/// The `scalar_spills` of `wave64_halves.analyse`: every `v_writelane_b32` at a constant lane into a pure spill
/// VGPR, in a block reachable from the entry, gives its slot (a `v_readlane_b32` only adds slots some write
/// already gave), sorted.
pub fn scalar_spills(
    blocks: &[&[Insn]],
    succ: &[Vec<usize>],
    an: &lane_masks::Analysis,
) -> Vec<(u32, u32)> {
    let pure = pure_spill_vgprs(blocks, an);
    if pure.is_empty() {
        return Vec::new();
    }
    let mut seen = HashSet::new();
    let mut work = vec![0usize];
    while let Some(n) = work.pop() {
        if n < blocks.len() && seen.insert(n) {
            work.extend(succ[n].iter().copied());
        }
    }
    let mut out = BTreeSet::new();
    for (b, blk) in blocks.iter().enumerate() {
        if !seen.contains(&b) {
            continue;
        }
        for ins in blk.iter() {
            let a = &ins.args;
            if base_op(&ins.op) == "v_writelane_b32" && a.len() == 3 {
                if let (Some(vr), Some(l)) = (single_vgpr(&a[0]), imm(&a[2])) {
                    if pure.contains(&vr) {
                        out.insert((vr, l));
                    }
                }
            }
        }
    }
    out.into_iter().collect()
}

/// Whether `ins` reads or writes a spill slot of `spills` (`MaskReg::Lane` of a constant lane).
pub fn is_spill_access(ins: &Insn, spills: &BTreeSet<(u32, u32)>) -> bool {
    let a = &ins.args;
    let slot = match base_op(&ins.op) {
        "v_writelane_b32" if a.len() == 3 => lane_masks::lane_slot(&a[0], &a[2]),
        "v_readlane_b32" if a.len() == 3 => lane_masks::lane_slot(&a[1], &a[2]),
        _ => None,
    };
    matches!(slot, Some(MaskReg::Lane(v, l)) if spills.contains(&(v, l)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_line;

    fn block(lines: &[&str]) -> Vec<Insn> {
        lines.iter().map(|l| parse_line(&format!("\t{l}")).expect("instruction")).collect()
    }

    #[test]
    fn spill_slots_per_slot_under_the_emulation() {
        // lib_ms_13011's pattern: v127 holds SGPR spills in lanes 0/1 and a lane mask (vcc of a compare) in lane 7.
        let b = block(&[
            "v_writelane_b32 v127, s80, 0",
            "v_writelane_b32 v127, s81, 1",
            "v_cmp_gt_f32_e32 vcc, 0, v2",
            "v_writelane_b32 v127, vcc_lo, 7",
            "v_readlane_b32 s84, v127, 0",
            "v_readlane_b32 s85, v127, 1",
            "v_readlane_b32 vcc_lo, v127, 7",
            "s_endpgm",
        ]);
        let blocks = [b.as_slice()];
        let succ = vec![Vec::new()];
        let an = lane_masks::analyse(&blocks, &succ, true);
        // The whole-VGPR rule loses every slot of v127 (lane 7 takes a mask) ...
        assert!(scalar_spills(&blocks, &succ, &an).is_empty());
        // ... the per-slot rule keeps the two scalar spills and leaves the mask slot to the exchange.
        assert_eq!(scalar_spill_slots(&blocks, &succ, &an), vec![(127, 0), (127, 1)]);
        // Any other use of the VGPR (here a VALU read) disqualifies all its slots.
        let mut other = b.clone();
        other.insert(5, parse_line("\tv_mov_b32_e32 v1, v127").expect("instruction"));
        let ob = [other.as_slice()];
        let oan = lane_masks::analyse(&ob, &succ, true);
        assert!(scalar_spill_slots(&ob, &succ, &oan).is_empty());
    }

    #[test]
    fn flow_spill_reads_where_only_data_reaches() {
        // Lane 7 of v127 holds a scalar, then a lane mask, then a scalar again: the reads after a scalar write are
        // the parked SGPR's, the one after the mask write and the one before any write are not.
        let b = block(&[
            "v_readlane_b32 s90, v127, 7",
            "v_writelane_b32 v127, s80, 7",
            "v_readlane_b32 s84, v127, 7",
            "v_cmp_gt_f32_e32 vcc, 0, v2",
            "v_writelane_b32 v127, vcc_lo, 7",
            "v_readlane_b32 vcc_lo, v127, 7",
            "v_writelane_b32 v127, s81, 7",
            "v_readlane_b32 s85, v127, 7",
            "s_endpgm",
        ]);
        let blocks = [b.as_slice()];
        let succ = vec![Vec::new()];
        let an = lane_masks::analyse(&blocks, &succ, true);
        assert!(scalar_spill_slots(&blocks, &succ, &an).is_empty());
        let (park, reads) = flow_spill_reads(&blocks, &succ, &an);
        assert_eq!(park, BTreeSet::from([(127, 7)]));
        assert_eq!(reads, BTreeSet::from([(0, 2), (0, 7)]));
    }
}
