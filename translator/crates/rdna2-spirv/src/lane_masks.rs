//! Which scalar registers hold a lane mask: a port of `tools/lane_masks.py`.
//!
//! The translator runs one invocation per lane and keeps only that lane's bit of a lane mask. The few
//! instructions that read a whole mask (s_bcnt1, s_ff1, v_mbcnt, ...) collect the other lanes, so they need to
//! know whether a register holds a mask or plain 64-bit data. This analysis works it out from what wrote the
//! register, on every path: a register counts as a mask only if every path to the instruction wrote one.
//!
//! A register that holds a mask on one path into a block and data on another, and is read there (a loop that
//! walks the bits of a ballot: `s_ff1` on it, `s_xor` the bit away, back edge), would meet the two forms (this
//! lane's 0/~0 against real bits). Such a mask is *gathered*: at the end of each predecessor that brings it, the
//! register becomes the wave's real bits (`Analysis::gather`) and counts as data from there on, so the block sees
//! one form. A data register read as a mask takes this lane's bit, which is what the mask form held.

use crate::ir::{base_op, Insn, Kind, Operand, SlistItem};
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// What a register holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MaskKind {
    /// A full lane mask (64-bit pair, vcc, or a wave32 single register).
    Mask,
    /// The low half of a 64-bit lane mask.
    Lo,
    /// The high half of a 64-bit lane mask.
    Hi,
    /// A constant 0 or -1: no lanes or all lanes, and the same bits when read as data.
    Either,
}

impl MaskKind {
    fn is_mask(self) -> bool {
        self != Self::Either
    }
}

/// A register the analysis tracks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MaskReg {
    /// An SGPR.
    Sgpr(u32),
    /// `vcc`.
    Vcc,
    /// A mask parked in one lane of a VGPR (`v_writelane_b32`).
    Lane(u32, u32),
    /// A mask passing through a VGPR.
    V(u32),
}

impl MaskReg {
    fn vgpr(self) -> Option<u32> {
        match self {
            Self::Lane(v, _) | Self::V(v) => Some(v),
            _ => None,
        }
    }
}

/// Register -> what it holds, at one instruction.
pub type State = BTreeMap<MaskReg, MaskKind>;

const COPIES: [&str; 3] = ["s_mov_b", "s_not_b", "s_wqm_b"];
const BITWISE: [&str; 9] = [
    "s_and_b",
    "s_or_b",
    "s_xor_b",
    "s_andn2_b",
    "s_orn2_b",
    "s_nand_b",
    "s_nor_b",
    "s_xnor_b",
    "s_cselect_b",
];
const NO_DESTINATION: [&str; 24] = [
    "s_cmp",
    "s_bitcmp",
    "v_cmpx",
    "s_set",
    "s_rfe",
    "s_store_",
    "s_buffer_store_",
    "s_dcache_",
    "s_icache_",
    "s_sendmsg",
    "s_branch",
    "s_cbranch",
    "s_waitcnt",
    "s_nop",
    "s_sleep",
    "s_barrier",
    "s_endpgm",
    "exp",
    "buffer_store",
    "tbuffer_store",
    "global_store",
    "flat_store",
    "image_store",
    "ds_write",
];
const DS_HAS_DST: [&str; 8] = [
    "ds_read",
    "ds_swizzle",
    "ds_permute",
    "ds_bpermute",
    "ds_append",
    "ds_consume",
    "ds_ordered_count",
    "ds_nop",
];
const VGPR_REL_DST: [&str; 4] = [
    "v_movreld_b32",
    "v_movrelsd_b32",
    "v_movrelsd_2_b32",
    "v_swaprel_b32",
];
const SGPR_REL_DST: [&str; 3] = ["s_movreld_b32", "s_movreld_b64", "s_movrelsd_2_b32"];
const VECTOR_BITWISE: [&str; 10] = [
    "v_mov_b32",
    "v_or3_b32",
    "v_or_b32",
    "v_and_b32",
    "v_and_or_b32",
    "v_xor_b32",
    "v_xor3_b32",
    "v_xnor_b32",
    "v_bfi_b32",
    "v_not_b32",
];

fn starts_any(s: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| s.starts_with(p))
}

fn special(a: &Operand) -> Option<&str> {
    match &a.kind {
        Kind::Special(t) => Some(t),
        _ => None,
    }
}

/// The kind of value `a` holds (`kind`); `None` is data.
/// What `a` holds in `state` (`kind`).
pub fn kind(state: &State, a: &Operand) -> Option<MaskKind> {
    match &a.kind {
        Kind::Special(t) => match t.as_str() {
            "exec_lo" => Some(MaskKind::Lo),
            "exec_hi" => Some(MaskKind::Hi),
            "exec" => Some(MaskKind::Mask),
            "vcc" => state.get(&MaskReg::Vcc).copied(),
            "vcc_lo" | "vcc_hi" => {
                let vk = state.get(&MaskReg::Vcc).copied();
                if vk.is_some_and(MaskKind::is_mask) {
                    Some(if t == "vcc_lo" {
                        MaskKind::Lo
                    } else {
                        MaskKind::Hi
                    })
                } else if t == "vcc_lo" {
                    vk
                } else {
                    None
                }
            }
            _ => None,
        },
        Kind::Sgpr { r, n } => {
            let ks: Vec<Option<MaskKind>> = (0..*n)
                .map(|i| state.get(&MaskReg::Sgpr(r + i)).copied())
                .collect();
            if ks.contains(&None) {
                return None;
            }
            if *n == 2 && ks.iter().flatten().any(|k| k.is_mask()) {
                return Some(MaskKind::Mask);
            }
            let first = ks[0];
            if ks.iter().all(|k| *k == first) {
                first
            } else {
                None
            }
        }
        Kind::Vgpr { r, n: 1 } => state.get(&MaskReg::V(*r)).copied(),
        Kind::Imm(v) if *v == 0 || *v == -1 => Some(MaskKind::Either),
        _ => None,
    }
}

/// Records that `a` now holds `k` (`put`).
fn put(state: &mut State, a: &Operand, k: Option<MaskKind>) {
    let regs: Vec<MaskReg> = match &a.kind {
        Kind::Sgpr { r, n } => {
            if k == Some(MaskKind::Mask) && *n == 2 {
                state.insert(MaskReg::Sgpr(*r), MaskKind::Lo);
                state.insert(MaskReg::Sgpr(r + 1), MaskKind::Hi);
                return;
            }
            (*r..r + n).map(MaskReg::Sgpr).collect()
        }
        Kind::Slist(items) => items
            .iter()
            .map(|i| match i {
                SlistItem::Sgpr(r) => MaskReg::Sgpr(*r),
                SlistItem::Name(_) => MaskReg::Vcc,
            })
            .collect(),
        Kind::Special(t) if t == "vcc" => vec![MaskReg::Vcc],
        Kind::Special(t) if t == "vcc_lo" || t == "vcc_hi" => {
            if k.is_some() && state.get(&MaskReg::Vcc).is_some_and(|v| v.is_mask()) {
                state.insert(MaskReg::Vcc, MaskKind::Mask);
            } else if let (true, Some(k)) = (t == "vcc_lo", k) {
                state.insert(MaskReg::Vcc, k);
            } else {
                state.remove(&MaskReg::Vcc);
            }
            return;
        }
        _ => return,
    };
    for r in regs {
        match k {
            None => {
                state.remove(&r);
            }
            Some(k) => {
                state.insert(r, k);
            }
        }
    }
}

/// An operand a b32 mask op may take (`_maskable_b32`).
pub fn maskable_b32(x: &Operand) -> bool {
    match &x.kind {
        Kind::Sgpr { .. } | Kind::Imm(_) => true,
        Kind::Special(t) => t.starts_with("exec") || t.starts_with("vcc") || t == "null",
        _ => false,
    }
}

/// The state key of a mask parked in one lane of a VGPR (`lane_slot`).
pub fn lane_slot(vgpr: &Operand, lane: &Operand) -> Option<MaskReg> {
    match (&vgpr.kind, &lane.kind) {
        (Kind::Vgpr { r, .. }, Kind::Imm(v)) => Some(MaskReg::Lane(*r, (*v & 63) as u32)),
        _ => None,
    }
}

fn drop_vgprs(state: &mut State, written: impl Fn(u32) -> bool) {
    state.retain(|k, _| !k.vgpr().is_some_and(&written));
}

fn single_or_mask(ms: &BTreeSet<MaskKind>) -> MaskKind {
    if ms.len() == 1 {
        *ms.iter().next().expect("one")
    } else {
        MaskKind::Mask
    }
}

/// Updates `state` for one instruction (`step`); true when it writes a mask to a VGPR.
pub fn step(state: &mut State, ins: &Insn, wave64: bool) -> bool {
    let op = base_op(&ins.op);
    let a = &ins.args;
    if a.is_empty() || starts_any(op, &NO_DESTINATION) {
        return false;
    }
    let mods = &ins.mods;
    let has_mod = |m: &str| mods.iter().any(|x| x == m);
    if (op.starts_with("buffer_load") || op.starts_with("tbuffer_load")) && has_mod("lds") {
        return false;
    }
    if starts_any(
        op,
        &[
            "buffer_atomic",
            "global_atomic",
            "flat_atomic",
            "image_atomic",
            "s_atomic",
            "s_buffer_atomic",
        ],
    ) && !has_mod("glc")
    {
        return false;
    }
    if op.starts_with("ds_") && !starts_any(op, &DS_HAS_DST) && !op.contains("_rtn") {
        return false;
    }
    if op == "v_readfirstlane_b32" && a.len() == 2 {
        let k = kind(state, &a[1]);
        put(state, &a[0], k);
        return false;
    }
    if op == "v_writelane_b32" && a.len() == 3 {
        if let Some(slot) = lane_slot(&a[0], &a[2]) {
            if let Kind::Vgpr { r, .. } = a[0].kind {
                state.remove(&MaskReg::V(r));
            }
            match kind(state, &a[1]) {
                None => {
                    state.remove(&slot);
                }
                Some(k) => {
                    state.insert(slot, k);
                }
            }
            return false;
        }
    }
    if op == "v_readlane_b32" && a.len() == 3 {
        let k = lane_slot(&a[1], &a[2]).and_then(|s| state.get(&s).copied());
        put(state, &a[0], k);
        return false;
    }
    if op.starts_with("v_cmp") {
        let vcc = Operand::special("vcc");
        put(
            state,
            if a.len() == 2 { &vcc } else { &a[0] },
            Some(MaskKind::Mask),
        );
        return false;
    }
    if op == "v_swap_b32" {
        let mut written = HashSet::new();
        for x in &a[..2.min(a.len())] {
            if let Kind::Vgpr { r, n } = x.kind {
                written.extend(r..r + n);
            }
        }
        drop_vgprs(state, |v| written.contains(&v));
        return false;
    }
    if VGPR_REL_DST.contains(&op) {
        let n = if op == "v_swaprel_b32" { 2 } else { 1 };
        let lo = a[..n.min(a.len())]
            .iter()
            .filter_map(|x| match x.kind {
                Kind::Vgpr { r, .. } => Some(r),
                _ => None,
            })
            .min();
        if let Some(lo) = lo {
            drop_vgprs(state, |v| v >= lo);
        }
        return false;
    }
    if SGPR_REL_DST.contains(&op) {
        if let Kind::Sgpr { r: lo, .. } = a[0].kind {
            state.retain(|k, _| !matches!(k, MaskReg::Sgpr(s) if *s >= lo));
        }
        return false;
    }
    if let Kind::Vgpr { r, n } = a[0].kind {
        let plain_valu = VECTOR_BITWISE.contains(&op)
            && n == 1
            && !ins.op.ends_with("_sdwa")
            && !ins.op.ends_with("_dpp")
            && !ins.op.ends_with("_dpp8")
            && mods.is_empty()
            && !a[1..]
                .iter()
                .any(|x| x.neg == Some(true) || x.abs == Some(true) || x.sext == Some(true));
        let kinds: Vec<Option<MaskKind>> = if plain_valu {
            a[1..].iter().map(|x| kind(state, x)).collect()
        } else {
            vec![None]
        };
        drop_vgprs(state, |v| (r..r + n).contains(&v));
        if !kinds.contains(&None) && kinds.iter().flatten().any(|k| k.is_mask()) {
            let ms: BTreeSet<MaskKind> = kinds
                .iter()
                .flatten()
                .copied()
                .filter(|k| k.is_mask())
                .collect();
            state.insert(MaskReg::V(r), single_or_mask(&ms));
            return op != "v_mov_b32";
        }
    }
    let dst_t = special(&a[0]);
    if op.contains("_saveexec_b") || op.contains("_wrexec_b") {
        let k = if op.ends_with("_b32") {
            MaskKind::Lo
        } else {
            MaskKind::Mask
        };
        put(state, &a[0], Some(k));
    } else if op == "s_bfm_b64" {
        put(state, &a[0], wave64.then_some(MaskKind::Mask));
    } else if starts_any(op, &COPIES) && a.len() > 1 {
        let mut k = kind(state, &a[1]);
        let vcc_dst = matches!(dst_t, Some("vcc" | "vcc_lo"));
        let imm_b64 = matches!(k, None | Some(MaskKind::Either))
            && op.ends_with("b64")
            && matches!(a[1].kind, Kind::Imm(_));
        let not_b32 = op == "s_not_b32" && maskable_b32(&a[1]);
        if vcc_dst && (imm_b64 || not_b32) {
            k = Some(MaskKind::Mask);
        } else if op == "s_not_b32"
            && dst_t == Some("vcc_hi")
            && state.get(&MaskReg::Vcc).is_some_and(|v| v.is_mask())
            && maskable_b32(&a[1])
        {
            return false;
        }
        put(state, &a[0], k);
    } else if starts_any(op, &BITWISE) {
        let kinds: Vec<Option<MaskKind>> = a[1..].iter().map(|x| kind(state, x)).collect();
        let ms: BTreeSet<MaskKind> = kinds
            .iter()
            .flatten()
            .copied()
            .filter(|k| k.is_mask())
            .collect();
        let vcc_dst = matches!(dst_t, Some("vcc" | "vcc_lo"));
        let vcc_is_mask = state.get(&MaskReg::Vcc).is_some_and(|v| v.is_mask());
        if !kinds.contains(&None) {
            if op.ends_with("b32") && dst_t == Some("vcc_hi") && vcc_is_mask {
                return false;
            }
            let fallback = if op.ends_with("b64") && vcc_dst {
                MaskKind::Mask
            } else {
                MaskKind::Either
            };
            let k = if ms.is_empty() {
                fallback
            } else {
                single_or_mask(&ms)
            };
            put(state, &a[0], Some(k));
        } else if op.ends_with("b64")
            && (!ms.is_empty() || vcc_dst)
            && kinds
                .iter()
                .zip(&a[1..])
                .all(|(k, x)| k.is_some() || matches!(x.kind, Kind::Imm(_)))
        {
            let k = if ms.is_empty() {
                MaskKind::Mask
            } else {
                single_or_mask(&ms)
            };
            put(state, &a[0], Some(k));
        } else if op.ends_with("b32") && vcc_dst && a[1..].iter().all(maskable_b32) {
            put(state, &a[0], Some(MaskKind::Mask));
        } else if op.ends_with("b32")
            && dst_t == Some("vcc_hi")
            && vcc_is_mask
            && a[1..].iter().all(maskable_b32)
        {
            return false;
        } else {
            put(state, &a[0], None);
        }
    } else {
        put(state, &a[0], None);
        let carry = (op.starts_with("v_") && op.contains("_co_"))
            || matches!(
                op,
                "v_mad_u64_u32" | "v_mad_i64_i32" | "v_div_scale_f32" | "v_div_scale_f64"
            );
        if carry && a.len() > 1 {
            put(state, &a[1], Some(MaskKind::Mask));
        }
    }
    false
}

/// The analysis result, per block and instruction.
#[derive(Clone, Debug, Default)]
pub struct Analysis {
    /// Registers holding a lane mask before each instruction.
    pub masks: Vec<Vec<BTreeMap<MaskReg, MaskKind>>>,
    /// Instructions that compute a mask into a VGPR.
    pub writes: Vec<Vec<bool>>,
    /// Registers holding a constant 0 / -1 before each instruction.
    pub either: Vec<Vec<BTreeSet<MaskReg>>>,
    /// SGPRs holding a mask that become the wave's real bits right after this instruction (module doc):
    /// the register and the mask half it got (`Lo`/`Hi` of a wave64 mask, `Mask` for a whole wave32 one).
    pub gather: Vec<Vec<Vec<(u32, MaskKind)>>>,
    /// Before each instruction: VCC holds 64-bit scalar data in %vcc / %vcc_hi on every path ([`vcc_data`]).
    /// Empty with `RC_NO_VCC_DATA=1`.
    pub vcc_data: Vec<Vec<bool>>,
    /// Before each instruction: VCC holds such data on some path (diagnostics: `RC_DEBUG_VCC`).
    pub vcc_data_some: Vec<Vec<bool>>,
}

impl Analysis {
    /// Whether some instruction gathers a mask into real bits.
    pub fn gathers(&self) -> bool {
        self.gather.iter().flatten().any(|g| !g.is_empty())
    }

    /// Whether instruction (`b`, `i`) is followed by a gather (an exchange of the whole wave).
    pub fn gathers_at(&self, b: usize, i: usize) -> bool {
        self.gather.get(b).and_then(|x| x.get(i)).is_some_and(|g| !g.is_empty())
    }

    /// Whether VCC holds 64-bit data on every path to instruction (`b`, `i`) ([`vcc_data`]).
    pub fn vcc_data_at(&self, b: usize, i: usize) -> bool {
        self.vcc_data.get(b).and_then(|x| x.get(i)).copied().unwrap_or(false)
    }
}

/// Whether `x` names VCC or one of its halves.
fn mentions_vcc(x: &Operand) -> bool {
    match &x.kind {
        Kind::Special(t) => t.starts_with("vcc"),
        Kind::Slist(items) => items.iter().any(|i| matches!(i, SlistItem::Name(_))),
        _ => false,
    }
}

/// What an instruction does to VCC as data ([`vcc_data`]): `None` leaves it, `Some(true)` writes all 64 bits as
/// data into %vcc / %vcc_hi, `Some(false)` writes it some other way (a lane mask, an unknown form). `before` is the
/// mask state before it. Over-counts writes (an unclear operand is a write), never under-counts them.
fn vcc_effect(ins: &Insn, before: &State, wave64: bool) -> Option<bool> {
    let op = base_op(&ins.op);
    let a = &ins.args;
    let d = a.first()?;
    if SGPR_REL_DST.contains(&op) {
        return Some(false);
    }
    let implicit = op.starts_with("v_cmp") && !op.starts_with("v_cmpx") && a.len() == 2;
    // A VOP3b carry-out / scale flag (as in `step`).
    let carry = (op.starts_with("v_") && op.contains("_co_"))
        || matches!(op, "v_mad_u64_u32" | "v_mad_i64_i32" | "v_div_scale_f32" | "v_div_scale_f64");
    let sdst = carry && a.get(1).is_some_and(mentions_vcc);
    let dst = mentions_vcc(d) && !starts_any(op, &NO_DESTINATION);
    if implicit || sdst {
        return Some(false);
    }
    if !dst {
        return None;
    }
    let load = op.starts_with("s_load_dword") || op.starts_with("s_buffer_load_dword");
    let is_mask = |x: &Operand| kind(before, x).is_some_and(MaskKind::is_mask);
    let mut after = before.clone();
    step(&mut after, ins, wave64);
    let data_after = !after.get(&MaskReg::Vcc).is_some_and(|k| k.is_mask());
    let full = match &d.kind {
        Kind::Special(t) if t == "vcc" => match a.get(1).map(|x| &x.kind) {
            Some(Kind::Special(s)) if op == "s_mov_b64" && s == "vcc" => return None,
            // `mov64` keeps a non-mask pair as data (lib_ms_12985 parks two V# words in VCC).
            Some(Kind::Sgpr { n: 2, .. }) if op == "s_mov_b64" => !is_mask(&a[1]),
            _ => op == "s_getpc_b64" || (load && op.ends_with("x2")),
        },
        // One half written as data (`dst`): the pair stays data. A mask source makes it a mask write.
        Kind::Special(t) if t == "vcc_lo" || t == "vcc_hi" => {
            if op.starts_with("v_cmp") || op.contains("exec") || a[1..].iter().any(is_mask) || !data_after {
                return Some(false);
            }
            return None;
        }
        Kind::Slist(items) if load => {
            let names = items.iter().filter(|i| matches!(i, SlistItem::Name(_))).count();
            if names < 2 {
                return if data_after { None } else { Some(false) };
            }
            true
        }
        _ => false,
    };
    Some(full && data_after)
}

/// Where VCC holds 64-bit scalar data, the pair %vcc / %vcc_hi, rather than this lane's mask bit: before each
/// instruction, (on every path, on some path). Only the writes that store both words as data count
/// ([`vcc_effect`]: `s_mov_b64 vcc, s[a:b]` of a non-mask pair, `s_getpc_b64 vcc`, a scalar load into VCC or into a
/// list ending in it); a data write of one half keeps the state, any other write ends it.
///
/// Where every path brings data, a read of VCC as a 64-bit value takes both words and a read as a lane mask takes
/// this lane's bit of them; where a path brings a mask, reads keep the mask form (lane-bit copies).
pub fn vcc_data(blocks: &[&[Insn]], succ: &[Vec<usize>], a: &Analysis, wave64: bool) -> (Vec<Vec<bool>>, Vec<Vec<bool>>) {
    let before = |b: usize, i: usize| -> State {
        let mut st: State = a.masks[b][i].clone();
        for r in &a.either[b][i] {
            st.insert(*r, MaskKind::Either);
        }
        st
    };
    let eff: Vec<Vec<Option<bool>>> = blocks
        .iter()
        .enumerate()
        .map(|(b, blk)| {
            blk.iter()
                .enumerate()
                .map(|(i, ins)| {
                    let touches = ins.args.iter().any(mentions_vcc)
                        || base_op(&ins.op).starts_with("v_cmp")
                        || SGPR_REL_DST.contains(&base_op(&ins.op));
                    if touches {
                        vcc_effect(ins, &before(b, i), wave64)
                    } else {
                        None
                    }
                })
                .collect()
        })
        .collect();
    let out = |b: usize, inp: (bool, bool)| -> (bool, bool) {
        eff[b].iter().rev().find_map(|e| *e).map_or(inp, |v| (v, v))
    };
    let mut entry: Vec<Option<(bool, bool)>> = vec![None; blocks.len()];
    let mut work = Vec::new();
    if !blocks.is_empty() {
        entry[0] = Some((false, false));
        work.push(0);
    }
    while let Some(n) = work.pop() {
        let o = out(n, entry[n].unwrap_or((false, false)));
        for &s in &succ[n] {
            let merged = match entry[s] {
                None => o,
                Some((all, some)) => (all && o.0, some || o.1),
            };
            if entry[s] != Some(merged) {
                entry[s] = Some(merged);
                work.push(s);
            }
        }
    }
    let (mut all, mut some) = (Vec::new(), Vec::new());
    for (b, e) in eff.iter().enumerate() {
        let mut cur = entry[b].unwrap_or((false, false));
        let (mut x, mut y) = (Vec::with_capacity(e.len()), Vec::with_capacity(e.len()));
        for v in e {
            x.push(cur.0);
            y.push(cur.1);
            if let Some(v) = v {
                cur = (*v, *v);
            }
        }
        all.push(x);
        some.push(y);
    }
    if pl6_env::var_os("RC_DEBUG_VCC").is_some() {
        // Reads of VCC where one path brings data and another a mask (they keep the mask form).
        for (b, blk) in blocks.iter().enumerate() {
            for (i, ins) in blk.iter().enumerate() {
                if some[b][i] && !all[b][i] && ins.args.iter().skip(1).any(mentions_vcc) {
                    eprintln!("vcc mixed read block {b} pc 0x{:x}: {}", ins.pc, ins.op);
                }
            }
        }
    }
    (all, some)
}

/// [`vcc_data`] into `a`, unless `RC_NO_VCC_DATA=1`.
fn with_vcc_data(mut a: Analysis, blocks: &[&[Insn]], succ: &[Vec<usize>], wave64: bool) -> Analysis {
    if pl6_env::var_os("RC_NO_VCC_DATA").is_none() {
        let (all, some) = vcc_data(blocks, succ, &a, wave64);
        a.vcc_data = all;
        a.vcc_data_some = some;
    }
    a
}

/// Where block `blk` gathers (`Analysis::gather`): after its last instruction before the branch that ends it.
fn gather_point(blk: &[Insn]) -> Option<usize> {
    let last = blk.last()?;
    let op = base_op(&last.op);
    let term = ["s_branch", "s_cbranch", "s_endpgm", "s_setpc"].iter().any(|t| op.starts_with(t));
    if term {
        blk.len().checked_sub(2)
    } else {
        Some(blk.len() - 1)
    }
}

/// Whether a mask of kind `k` can be gathered into an SGPR's real bits: a wave64 half, or a wave32 mask (a whole
/// wave64 mask in one register is VOP3's way to name a pair, which a data read would not see).
fn gatherable(k: MaskKind, wave64: bool) -> bool {
    match k {
        MaskKind::Lo | MaskKind::Hi => wave64,
        MaskKind::Mask => !wave64,
        MaskKind::Either => false,
    }
}

/// `step`, then at a block's gather point (`here`) its SGPRs that hold a mask become data; returns what to gather.
fn step_gathered(
    state: &mut State,
    ins: &Insn,
    wave64: bool,
    here: Option<&BTreeSet<u32>>,
) -> (bool, Vec<(u32, MaskKind)>) {
    let w = step(state, ins, wave64);
    let mut g = Vec::new();
    for &r in here.into_iter().flatten() {
        if let Some(k) = state.get(&MaskReg::Sgpr(r)).copied().filter(|&k| gatherable(k, wave64)) {
            state.remove(&MaskReg::Sgpr(r));
            g.push((r, k));
        }
    }
    (w, g)
}

/// The SGPRs an instruction reads and the ones it surely writes, for liveness (reads over-, writes under-counted).
fn sgpr_uses_defs(ins: &Insn) -> (Vec<u32>, Vec<u32>) {
    let op = base_op(&ins.op);
    let regs = |x: &Operand| -> Vec<u32> {
        match &x.kind {
            Kind::Sgpr { r, n } => (*r..r + n).collect(),
            Kind::Slist(items) => items
                .iter()
                .filter_map(|i| match i {
                    SlistItem::Sgpr(r) => Some(*r),
                    SlistItem::Name(_) => None,
                })
                .collect(),
            _ => Vec::new(),
        }
    };
    let (mut uses, mut defs) = (Vec::new(), Vec::new());
    for x in ins.args.iter().skip(1) {
        uses.extend(regs(x));
    }
    if let Some(d) = ins.args.first() {
        let no_dst = starts_any(op, &NO_DESTINATION) || op.starts_with("ds_") || op.contains("store");
        let rmw = op.contains("k_") || op.starts_with("s_cmov") || op.contains("atomic");
        if no_dst || rmw || !(op.starts_with("s_") || op.starts_with("v_")) {
            uses.extend(regs(d));
        } else {
            defs.extend(regs(d));
        }
    }
    (uses, defs)
}

/// The SGPRs whose whole word some path from each block's start reads before writing them (`word_live_in`).
///
/// A read as a mask (EXEC/VCC written from it, the select of `v_cndmask`, a carry-in) sees the same lane bit in
/// either form, so only the other reads count: `s_ff1`, `s_bcnt1`, compares, arithmetic, data operands. A mask op
/// writing an SGPR (`s_and_b64 s[0:1], s[0:1], exec`) passes its sources on only when that SGPR is read so.
fn word_live_in(blocks: &[&[Insn]], succ: &[Vec<usize>]) -> Vec<BTreeSet<u32>> {
    let n = blocks.len();
    let mut live: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
    let sregs = |x: &Operand| -> Vec<u32> {
        match &x.kind {
            Kind::Sgpr { r, n } => (*r..r + n).collect(),
            _ => Vec::new(),
        }
    };
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let mut cur: BTreeSet<u32> = BTreeSet::new();
            for &x in &succ[b] {
                cur.extend(live[x].iter().copied());
            }
            for ins in blocks[b].iter().rev() {
                let op = base_op(&ins.op);
                let a = &ins.args;
                let (uses, defs) = sgpr_uses_defs(ins);
                let dst_live = defs.iter().any(|r| cur.contains(r));
                for r in &defs {
                    cur.remove(r);
                }
                let mask_dst = a.first().and_then(special).is_some_and(|t| {
                    t.starts_with("exec") || t.starts_with("vcc")
                });
                let mask_op = starts_any(op, &BITWISE)
                    || starts_any(op, &COPIES)
                    || op.contains("_saveexec_b")
                    || op.contains("_wrexec_b");
                let read: Vec<u32> = if mask_op && (mask_dst || op.contains("exec_b")) {
                    Vec::new()
                } else if mask_op && matches!(a.first().map(|d| &d.kind), Some(Kind::Sgpr { .. })) {
                    if dst_live {
                        uses
                    } else {
                        Vec::new()
                    }
                } else if op.starts_with("v_cndmask") || (op.starts_with("v_") && op.contains("_co_ci_")) {
                    let mut u = Vec::new();
                    for x in &a[1..a.len().saturating_sub(1)] {
                        u.extend(sregs(x));
                    }
                    u
                } else {
                    uses
                };
                cur.extend(read);
            }
            if cur != live[b] {
                live[b] = cur;
                changed = true;
            }
        }
    }
    live
}

/// Runs the analysis over `blocks` with successors `succ` (`analyse`). An SGPR whose mask meets data where a block
/// begins that reads it is gathered into real bits at the end of each predecessor that brings the mask (module
/// doc); `RC_NO_MASK_GATHER=1` turns that off.
pub fn analyse(blocks: &[&[Insn]], succ: &[Vec<usize>], wave64: bool) -> Analysis {
    let mut at_end: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); blocks.len()];
    if pl6_env::var_os("RC_NO_MASK_GATHER").is_some() {
        return with_vcc_data(analyse_with(blocks, succ, wave64, &at_end).0, blocks, succ, wave64);
    }
    let live = word_live_in(blocks, succ);
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
    for (b, ss) in succ.iter().enumerate() {
        for &s in ss {
            preds[s].push(b);
        }
    }
    loop {
        let (a, entry) = analyse_with(blocks, succ, wave64, &at_end);
        let outs: Vec<Option<State>> = (0..blocks.len())
            .map(|b| {
                let mut st = entry[b].clone()?;
                let gp = gather_point(blocks[b]);
                for (i, ins) in blocks[b].iter().enumerate() {
                    step_gathered(&mut st, ins, wave64, (gp == Some(i)).then_some(&at_end[b]));
                }
                Some(st)
            })
            .collect();
        let mut more = false;
        for (s, ps) in preds.iter().enumerate() {
            let ins: Vec<(usize, &State)> = ps.iter().filter_map(|&p| Some((p, outs[p].as_ref()?))).collect();
            if ins.len() < 2 {
                continue;
            }
            for &r in &live[s] {
                let k = |st: &State| st.get(&MaskReg::Sgpr(r)).copied();
                if !ins.iter().any(|(_, st)| k(st).is_none()) {
                    continue;
                }
                for &(p, st) in &ins {
                    let can = k(st).is_some_and(|k| gatherable(k, wave64));
                    if can && gather_point(blocks[p]).is_some() && at_end[p].insert(r) {
                        more = true;
                        // A pair's other half goes with it, so the pair is read as one 64-bit value.
                        at_end[p].insert(r ^ 1);
                    }
                }
            }
        }
        if !more {
            if pl6_env::var_os("RC_DEBUG_GATHER").is_some() {
                for (b, blk) in a.gather.iter().enumerate() {
                    for (i, g) in blk.iter().enumerate() {
                        if !g.is_empty() {
                            eprintln!("gather block {b} after {} (pc 0x{:x}): {g:?}", blocks[b][i].op, blocks[b][i].pc);
                        }
                    }
                }
            }
            return with_vcc_data(a, blocks, succ, wave64);
        }
    }
}

fn analyse_with(
    blocks: &[&[Insn]],
    succ: &[Vec<usize>],
    wave64: bool,
    at_end: &[BTreeSet<u32>],
) -> (Analysis, Vec<Option<State>>) {
    let mut entry: Vec<Option<State>> = vec![None; blocks.len()];
    let mut work = Vec::new();
    if !blocks.is_empty() {
        entry[0] = Some(State::new());
        work.push(0);
    }
    while let Some(n) = work.pop() {
        let mut state = entry[n].clone().unwrap_or_default();
        let gp = gather_point(blocks[n]);
        for (i, ins) in blocks[n].iter().enumerate() {
            step_gathered(&mut state, ins, wave64, (gp == Some(i)).then_some(&at_end[n]));
        }
        for &s in &succ[n] {
            let merged = match &entry[s] {
                None => state.clone(),
                Some(old) => old
                    .iter()
                    .filter_map(|(r, &a)| {
                        let b = *state.get(r)?;
                        Some((
                            *r,
                            if a == b {
                                a
                            } else if a == MaskKind::Either {
                                b
                            } else if b == MaskKind::Either {
                                a
                            } else {
                                MaskKind::Mask
                            },
                        ))
                    })
                    .collect(),
            };
            if entry[s].as_ref() != Some(&merged) {
                entry[s] = Some(merged);
                work.push(s);
            }
        }
    }
    let mut out = Analysis::default();
    for (n, blk) in blocks.iter().enumerate() {
        let mut state = entry[n].clone().unwrap_or_default();
        let (mut m, mut w, mut e, mut g) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let gp = gather_point(blk);
        for (i, ins) in blk.iter().enumerate() {
            m.push(
                state
                    .iter()
                    .filter(|(_, k)| k.is_mask())
                    .map(|(r, k)| (*r, *k))
                    .collect(),
            );
            e.push(
                state
                    .iter()
                    .filter(|(_, k)| **k == MaskKind::Either)
                    .map(|(r, _)| *r)
                    .collect(),
            );
            let (wr, ga) = step_gathered(&mut state, ins, wave64, (gp == Some(i)).then_some(&at_end[n]));
            w.push(wr);
            g.push(ga);
        }
        out.masks.push(m);
        out.writes.push(w);
        out.either.push(e);
        out.gather.push(g);
    }
    (out, entry)
}

/// The `(vgpr, lane)` slots some `v_readlane_b32` fetches a mask from (`parked`), sorted.
pub fn parked(blocks: &[&[Insn]], analysis: &Analysis) -> Vec<(u32, u32)> {
    let mut found = BTreeSet::new();
    for (b, blk) in blocks.iter().enumerate() {
        for (i, ins) in blk.iter().enumerate() {
            let a = &ins.args;
            if base_op(&ins.op) == "v_readlane_b32" && a.len() == 3 {
                if let Some(slot @ MaskReg::Lane(v, l)) = lane_slot(&a[1], &a[2]) {
                    if analysis.masks[b][i].contains_key(&slot) {
                        found.insert((v, l));
                    }
                }
            }
        }
    }
    found.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_line;

    fn prog(lines: &[&str]) -> Vec<Insn> {
        lines.iter().map(|l| parse_line(l).expect("insn")).collect()
    }

    #[test]
    fn compares_saves_and_either() {
        let p = prog(&[
            "v_cmp_gt_f32_e32 vcc_lo, 0, v1",
            "s_and_saveexec_b32 s0, vcc_lo",
            "s_mov_b32 s9, 0",
            "s_bcnt1_i32_b32 s1, s0",
            "v_writelane_b32 v3, s0, 5",
            "v_readlane_b32 s2, v3, 5",
        ]);
        let a = analyse(&[&p], &[vec![]], false);
        assert_eq!(a.masks[0][1].get(&MaskReg::Vcc), Some(&MaskKind::Mask));
        assert_eq!(a.masks[0][3].get(&MaskReg::Sgpr(0)), Some(&MaskKind::Lo));
        assert!(a.either[0][3].contains(&MaskReg::Sgpr(9)));
        assert_eq!(a.masks[0][5].get(&MaskReg::Lane(3, 5)), Some(&MaskKind::Lo));
        assert_eq!(parked(&[&p], &a), [(3, 5)]);
    }

    #[test]
    fn merge_drops_disagreeing_paths() {
        let b0 = prog(&["s_mov_b32 s4, exec_lo"]);
        let b1 = prog(&["s_mov_b32 s4, s7"]);
        let b2 = prog(&["s_nop 0"]);
        let a = analyse(&[&b0, &b1, &b2], &[vec![1, 2], vec![2], vec![]], false);
        assert!(a.masks[2][0].is_empty());
        assert!(!a.gathers());
    }

    /// lib_cs_03010: a ballot (s[26:27]) whose bits a loop walks; the back edge writes data (s35 = bit ^ s26).
    #[test]
    fn a_mask_walked_by_a_loop_is_gathered_where_it_is_written() {
        let b0 = prog(&[
            "v_cmp_lt_f32_e64 s[28:29], v1, v2",
            "s_and_b64 s[26:27], s[28:29], exec",
            "s_cmp_lg_i32 s26, 0",
            "s_cbranch_scc0 2",
        ]);
        let b1 = prog(&[
            "s_ff1_i32_b32 s32, s26",
            "s_lshl_b32 s32, 1, s32",
            "s_xor_b32 s35, s32, s26",
            "s_cmp_eq_i32 s26, s32",
            "s_mov_b32 s26, s35",
            "s_cbranch_scc0 65530",
        ]);
        let b2 = prog(&["s_endpgm"]);
        let (blocks, succ) = ([&b0[..], &b1[..], &b2[..]], [vec![1, 2], vec![1, 2], vec![]]);
        let a = analyse(&blocks, &succ, true);
        // Gathered once, where the walk begins (after the s_cmp, before the branch); nothing else moves.
        assert_eq!(a.gather[0][2], [(26, MaskKind::Lo), (27, MaskKind::Hi)]);
        let others = a.gather.iter().flatten().filter(|g| !g.is_empty()).count();
        assert_eq!(others, 1);
        assert_eq!(a.masks[0][2].get(&MaskReg::Sgpr(26)), Some(&MaskKind::Lo), "s_cmp votes on the mask");
        for i in 0..b1.len() {
            assert!(!a.masks[1][i].contains_key(&MaskReg::Sgpr(26)), "the loop reads real bits");
        }
        let (off, _) = analyse_with(&blocks, &succ, true, &vec![BTreeSet::new(); 3]);
        assert!(!off.gathers());
        assert!(!off.masks[1][0].contains_key(&MaskReg::Sgpr(26)));
    }

    #[test]
    fn a_mask_read_only_as_a_mask_after_the_merge_is_left_alone() {
        let b0 = prog(&["v_cmp_lt_f32_e64 s[28:29], v1, v2", "s_and_b64 s[26:27], s[28:29], exec", "s_cbranch_scc0 2"]);
        let b1 = prog(&["s_mov_b32 s26, s3", "s_cbranch_scc0 1"]);
        let b2 = prog(&[
            "s_and_b64 exec, s[26:27], exec",
            "v_cndmask_b32_e64 v1, 0, v2, s[26:27]",
            "s_andn2_b64 s[28:29], s[26:27], exec",
            "s_endpgm",
        ]);
        let a = analyse(&[&b0, &b1, &b2], &[vec![1, 2], vec![2], vec![]], true);
        assert!(!a.gathers(), "a lane reads its own bit, the same in either form");
        let b2 = prog(&["s_bcnt1_i32_b64 s4, s[26:27]", "s_endpgm"]);
        let a = analyse(&[&b0, &b1, &b2], &[vec![1, 2], vec![2], vec![]], true);
        assert_eq!(a.gather[0][1], [(26, MaskKind::Lo), (27, MaskKind::Hi)]);
    }

    #[test]
    fn a_mask_the_loop_overwrites_before_reading_is_left_alone() {
        let b0 = prog(&["s_and_b64 s[26:27], vcc, exec", "s_cbranch_scc0 2"]);
        let b1 = prog(&["s_mov_b32 s26, s3", "s_ff1_i32_b32 s32, s26", "s_mov_b32 s26, s35", "s_cbranch_scc0 65530"]);
        let b2 = prog(&["s_endpgm"]);
        let a = analyse(&[&b0, &b1, &b2], &[vec![1, 2], vec![1, 2], vec![]], true);
        assert!(!a.gathers(), "s26 is dead where the paths meet; s27 is never read");
    }

    /// lib_ms_12985: two V# words parked in VCC across a loop (`s_mov_b64 vcc, s[62:63]` ... `s_mov_b64 s[62:63],
    /// vcc`), after a scalar load into a range ending in VCC. VCC is data on every path into the loop head.
    #[test]
    fn a_data_pair_parked_in_vcc_stays_data_across_blocks() {
        let b0 = prog(&["s_buffer_load_dwordx4 s[104:107], s[60:63], 0x100", "v_mul_f32_e64 v52, vcc_hi, -2.0"]);
        let b1 = prog(&["s_mov_b64 s[62:63], vcc"]);
        let b2 = prog(&[
            "s_lshl_b32 s83, vcc_hi, 5",
            "s_mov_b32 vcc_lo, s83",
            "s_mov_b64 vcc, s[62:63]",
            "v_cndmask_b32_e32 v1, v2, v3, vcc_lo",
            "s_cbranch_scc0 65530",
        ]);
        let b3 = prog(&["v_cmp_gt_f32_e32 vcc_lo, 0, v1", "s_mov_b64 s[4:5], vcc", "s_endpgm"]);
        let succ = [vec![1], vec![2], vec![1, 3], vec![]];
        let a = analyse(&[&b0, &b1, &b2, &b3], &succ, true);
        assert!(!a.vcc_data[0][0] && a.vcc_data[0][1], "the load into s[104:107] writes VCC as data");
        assert!(a.vcc_data[1][0], "both paths into the loop head bring data");
        assert!(a.vcc_data[2].iter().all(|&d| d), "a data write of vcc_lo keeps the pair data");
        assert!(a.vcc_data[3][0] && !a.vcc_data[3][1], "a compare makes VCC a lane mask");
        // A compare on the way in: the loop head sees a mask on one path (lane-bit copies), data on the other.
        let b0 = prog(&["v_cmp_gt_f32_e32 vcc_lo, 0, v1"]);
        let b2 = prog(&["s_mov_b64 vcc, s[70:71]", "v_cndmask_b32_e32 v1, v2, v3, vcc_lo", "s_cbranch_scc0 65530"]);
        let a = analyse(&[&b0, &b1, &b2, &b3], &succ, true);
        assert!(!a.vcc_data[1][0] && a.vcc_data_some[1][0]);
        assert!(a.vcc_data[2][1], "s_mov_b64 vcc, s[70:71] writes data again");
        // A mask pair moved into VCC is a mask write.
        let b0 = prog(&["v_cmp_gt_f32_e64 s[62:63], 0, v1"]);
        let b2 = prog(&["s_mov_b64 vcc, s[62:63]", "s_endpgm"]);
        let a = analyse(&[&b0, &b2], &[vec![1], vec![]], true);
        assert!(!a.vcc_data[1][1] && !a.vcc_data_some[1][1]);
    }
}
