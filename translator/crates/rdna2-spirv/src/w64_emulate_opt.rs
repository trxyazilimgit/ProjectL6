//! Exact CFG/dataflow optimizations for `--wave64-emulate`: a port of `tools/wave64_emulate_opt.py`.
//!
//! * [`scc_live_outs`]: the instructions whose SCC write can reach an SCC read (a dead SCC of a mask op needs no
//!   cross-lane vote).
//! * [`find_local_exec_folds`]: lane-local `s_cbranch_execz` / `s_cbranch_execnz` regions that can be emitted
//!   inline behind `if (%active)` with no exchange round, and the `skip` blocks chained after them.
//! * [`plan_structured_emulation`]: the structured emission plan (all inline for a one-wave workgroup; inline
//!   spine, sync-free regions and local mini-schedulers for several waves), or `None` for the global round loop.
//!
//! Python keys instructions by `id(ins)`; here an instruction is its [`Pos`], `(block, index in block)`, over the
//! blocks passed in (after `split_irreducible`). Python's `lane_masks[id(ins)]` is `lanes.masks[b][i]` and
//! `mask_writes` is `lanes.writes[b][i]`. A dirty set `{("mem", "r"), ...}` is a bitmask of [`MEM_R`],
//! [`MEM_W`], [`LDS_R`], [`LDS_W`].

use crate::ir::{base_op, Insn, Kind, Operand, SlistItem};
use crate::lane_masks::{Analysis, MaskKind, MaskReg};
use crate::structure::{self, Item};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ops::{BitAnd, BitOr, BitOrAssign, Not};

/// An instruction: (block, index within the block).
pub type Pos = (usize, usize);

/// Dirty bit: memory read.
pub const MEM_R: u8 = 1;
/// Dirty bit: memory written.
pub const MEM_W: u8 = 2;
/// Dirty bit: LDS read.
pub const LDS_R: u8 = 4;
/// Dirty bit: LDS written.
pub const LDS_W: u8 = 8;

const BRANCHES: [&str; 7] = [
    "s_branch",
    "s_cbranch_scc0",
    "s_cbranch_scc1",
    "s_cbranch_vccz",
    "s_cbranch_vccnz",
    "s_cbranch_execz",
    "s_cbranch_execnz",
];

const SCC_IMPLICIT_READS: [&str; 9] = [
    "s_cbranch_scc0",
    "s_cbranch_scc1",
    "s_cselect_b32",
    "s_cselect_b64",
    "s_cmov_b32",
    "s_cmov_b64",
    "s_cmovk_i32",
    "s_addc_u32",
    "s_subb_u32",
];

const SAVEEXEC_KINDS: [&str; 10] = [
    "and", "or", "xor", "andn1", "andn2", "orn1", "orn2", "nand", "nor", "xnor",
];

const SCC_UNCONDITIONAL_WRITES: [&str; 65] = [
    "s_and_b64",
    "s_or_b64",
    "s_xor_b64",
    "s_andn2_b64",
    "s_orn2_b64",
    "s_nand_b64",
    "s_nor_b64",
    "s_xnor_b64",
    "s_not_b64",
    "s_and_b32",
    "s_or_b32",
    "s_xor_b32",
    "s_andn2_b32",
    "s_orn2_b32",
    "s_nand_b32",
    "s_nor_b32",
    "s_xnor_b32",
    "s_not_b32",
    "s_and_b32_mask",
    "s_or_b32_mask",
    "s_add_u32",
    "s_addc_u32",
    "s_sub_u32",
    "s_subb_u32",
    "s_add_i32",
    "s_sub_i32",
    "s_addk_i32",
    "s_lshl1_add_u32",
    "s_lshl2_add_u32",
    "s_lshl3_add_u32",
    "s_lshl4_add_u32",
    "s_min_u32",
    "s_max_u32",
    "s_min_i32",
    "s_max_i32",
    "s_abs_i32",
    "s_absdiff_i32",
    "s_lshl_b32",
    "s_lshr_b32",
    "s_ashr_i32",
    "s_lshl_b64",
    "s_bfe_u32",
    "s_bfe_i32",
    "s_bfe_u64",
    "s_bfe_i64",
    "s_bcnt0_i32_b32",
    "s_bcnt1_i32_b32",
    "s_bcnt0_i32_b64",
    "s_bcnt1_i32_b64",
    "s_wqm_b32",
    "s_wqm_b64",
    "s_quadmask_b32",
    "s_quadmask_b64",
    "s_cmp_eq_u32",
    "s_cmp_lg_u32",
    "s_cmp_gt_u32",
    "s_cmp_ge_u32",
    "s_cmp_lt_u32",
    "s_cmp_le_u32",
    "s_cmp_eq_i32",
    "s_cmp_lg_i32",
    "s_cmp_gt_i32",
    "s_cmp_ge_i32",
    "s_cmp_lt_i32",
    "s_cmp_le_i32",
];

const SCC_UNCONDITIONAL_WRITES2: [&str; 6] = [
    "s_cmp_eq_u64",
    "s_cmp_lg_u64",
    "s_bitcmp0_b32",
    "s_bitcmp1_b32",
    "s_bitcmp0_b64",
    "s_bitcmp1_b64",
];

const MASK_WORD_READERS: [&str; 10] = [
    "s_bcnt0_i32_b32",
    "s_bcnt1_i32_b32",
    "s_bcnt0_i32_b64",
    "s_bcnt1_i32_b64",
    "s_ff0_i32_b32",
    "s_ff1_i32_b32",
    "s_ff0_i32_b64",
    "s_ff1_i32_b64",
    "s_flbit_i32_b32",
    "s_flbit_i32",
];

const MASK_SCC_VOTE_OPS: [&str; 13] = [
    "s_and_b64",
    "s_or_b64",
    "s_xor_b64",
    "s_andn2_b64",
    "s_orn2_b64",
    "s_nand_b64",
    "s_nor_b64",
    "s_xnor_b64",
    "s_not_b64",
    "s_and_b32_mask",
    "s_or_b32_mask",
    "s_wqm_b32",
    "s_wqm_b64",
];

pub(crate) const BIT_VCC: u32 = 128;
pub(crate) const BIT_SCC: u32 = 129;
pub(crate) const BIT_M0: u32 = 130;

const IMPLICIT_VCC_READS: [&str; 13] = [
    "v_cndmask_b32",
    "v_addc_co_u32",
    "v_subb_co_u32",
    "v_subbrev_co_u32",
    "v_add_co_ci_u32",
    "v_sub_co_ci_u32",
    "v_subrev_co_ci_u32",
    "v_addc_u32",
    "v_subb_u32",
    "v_div_fmas_f32",
    "v_div_fmas_f64",
    "s_cbranch_vccz",
    "s_cbranch_vccnz",
];

const NO_DEST_PREFIXES: [&str; 44] = [
    "s_cmp",
    "s_bitcmp",
    "v_cmpx",
    "exp",
    "buffer_store",
    "global_store",
    "flat_store",
    "scratch_store",
    "tbuffer_store",
    "image_store",
    "ds_write",
    "ds_store",
    "s_store",
    "s_buffer_store",
    "s_cbranch",
    "s_branch",
    "s_waitcnt",
    "s_nop",
    "s_endpgm",
    "s_barrier",
    "s_sendmsg",
    "s_setprio",
    "s_inst_prefetch",
    "s_clause",
    "s_trap",
    "s_icache",
    "s_dcache",
    "s_sleep",
    "s_code_end",
    "s_denorm_mode",
    "s_round_mode",
    "s_ttracedata",
    "v_nop",
    "v_clrexcp",
    "v_pipeflush",
    "s_set",
    "s_sethalt",
    "s_setkill",
    "s_wakeup",
    "s_version",
    "buffer_gl",
    "buffer_wbinvl",
    "ds_gws",
    "ds_nop",
];

const SOP2_B32_LOGIC: [&str; 9] = [
    "s_and_b32",
    "s_or_b32",
    "s_xor_b32",
    "s_andn2_b32",
    "s_orn2_b32",
    "s_nand_b32",
    "s_nor_b32",
    "s_xnor_b32",
    "s_not_b32",
];

const FORBIDDEN_FOLD_OPS: [&str; 30] = [
    "s_barrier",
    "s_sendmsg",
    "s_setpc_b64",
    "s_swappc_b64",
    "s_trap",
    "s_sethalt",
    "s_setkill",
    "s_sleep",
    "s_setprio",
    "s_round_mode",
    "s_denorm_mode",
    "v_readlane_b32",
    "v_readfirstlane_b32",
    "v_writelane_b32",
    "v_permlane16_b32",
    "v_permlanex16_b32",
    "ds_bpermute_b32",
    "ds_permute_b32",
    "ds_swizzle_b32",
    "ds_gws_init",
    "ds_gws_sema_v",
    "ds_gws_sema_br",
    "ds_gws_sema_p",
    "ds_gws_barrier",
    "ds_consume",
    "ds_append",
    "ds_ordered_count",
    "s_wqm_b32",
    "s_wqm_b64",
    "s_quadmask_b32",
];

const FORBIDDEN_FOLD_OPS2: [&str; 1] = ["s_quadmask_b64"];

/// Ops whose emulated form runs exchange rounds (a workgroup barrier), wherever they are. Beyond Python:
/// `ds_append` / `ds_consume` (Python refuses them under the emulation; `gen::lds::ds_append_emulated` runs two
/// rounds), so a guard holding one is never a sync-free region (whose inline barrier would sit in wave-divergent
/// control flow and hang the workgroup).
const ALWAYS_BARRIER_OPS: [&str; 12] = [
    "s_barrier",
    "ds_append",
    "ds_consume",
    "v_readlane_b32",
    "v_readfirstlane_b32",
    "v_permlane16_b32",
    "v_permlanex16_b32",
    "ds_bpermute_b32",
    "ds_permute_b32",
    "ds_swizzle_b32",
    "s_wqm_b32",
    "s_wqm_b64",
];

const VOTED_BRANCHES: [&str; 4] = [
    "s_cbranch_execz",
    "s_cbranch_execnz",
    "s_cbranch_vccz",
    "s_cbranch_vccnz",
];

const SCALAR_NO_SCC_PREFIXES: [&str; 17] = [
    "s_mov",
    "s_cselect",
    "s_load",
    "s_buffer_load",
    "s_getpc",
    "s_nop",
    "s_waitcnt",
    "s_clause",
    "s_inst_prefetch",
    "s_pack",
    "s_mul_i32",
    "s_mul_hi",
    "s_mulk",
    "s_ff",
    "s_flbit",
    "s_bfm",
    "s_get_waveid",
];

const F_CMOV_RD_DEST: u8 = 1;
const F_NO_KILL_DEST: u8 = 2;
pub(crate) const F_FORBIDDEN_FOLD: u8 = 4;
const F_ALWAYS_BARRIER: u8 = 8;
const F_WRITES_EXEC_OP: u8 = 16;
const F_SCC_VOTE_ALWAYS_MASK: u8 = 32;
const F_SOP2_B32_LOGIC: u8 = 64;
const F_VOTED_BRANCH: u8 = 128;

/// The `("mem"/"lds", ...)` names of the dirty bits of one access direction (`reads` = the `_R` bits).
pub fn dirty_kinds(d: u8, reads: bool) -> BTreeSet<&'static str> {
    let (m, l) = if reads {
        (MEM_R, LDS_R)
    } else {
        (MEM_W, LDS_W)
    };
    let mut s = BTreeSet::new();
    if d & m != 0 {
        s.insert("mem");
    }
    if d & l != 0 {
        s.insert("lds");
    }
    s
}

/// A set of scalar registers: s0..s127 in `lo`, vcc / scc / m0 in bits 0..2 of `hi`.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Sb {
    pub(crate) lo: u128,
    pub(crate) hi: u8,
}

impl Sb {
    const ALL_SGPRS: Sb = Sb {
        lo: u128::MAX,
        hi: 0,
    };

    pub(crate) fn bit(i: u32) -> Sb {
        if i < 128 {
            Sb { lo: 1 << i, hi: 0 }
        } else {
            Sb {
                lo: 0,
                hi: 1 << (i - 128),
            }
        }
    }

    /// Bits `[lo, hi)` of the SGPR range.
    pub(crate) fn range(lo: u32, hi: u32) -> Sb {
        if hi <= lo {
            return Sb::default();
        }
        let w = hi - lo;
        let m = if w >= 128 {
            u128::MAX
        } else {
            (1u128 << w) - 1
        };
        Sb { lo: m << lo, hi: 0 }
    }

    pub(crate) fn any(self) -> bool {
        self.lo != 0 || self.hi != 0
    }
}

impl BitOr for Sb {
    type Output = Sb;
    fn bitor(self, o: Sb) -> Sb {
        Sb {
            lo: self.lo | o.lo,
            hi: self.hi | o.hi,
        }
    }
}

impl BitOrAssign for Sb {
    fn bitor_assign(&mut self, o: Sb) {
        *self = *self | o;
    }
}

impl BitAnd for Sb {
    type Output = Sb;
    fn bitand(self, o: Sb) -> Sb {
        Sb {
            lo: self.lo & o.lo,
            hi: self.hi & o.hi,
        }
    }
}

impl Not for Sb {
    type Output = Sb;
    fn not(self) -> Sb {
        Sb {
            lo: !self.lo,
            hi: !self.hi & 7,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rw {
    Movrel,
    Term,
    NoDest,
    Vcmp,
    Atomic,
    DsRet,
    DsNoret,
    Sopk,
    Default,
    Vop3b,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MaskChk {
    None,
    WordReader,
    Mbcnt,
    Scmp,
    SccVote,
}

/// `_get_op_meta`: static facts about one mnemonic.
pub(crate) struct Meta<'a> {
    pub(crate) op: &'a str,
    pub(crate) is_term: bool,
    pub(crate) scc_imp_read: bool,
    pub(crate) scc_uncond_write: bool,
    rw: Rw,
    base_rd: Sb,
    base_mw: Sb,
    base_mk: Sb,
    pub(crate) flags: u8,
    /// `(lds, reads, writes)`.
    pub(crate) x_mem: Option<(bool, bool, bool)>,
    /// `(reads, writes)`.
    pub(crate) scratch: Option<(bool, bool)>,
    pub(crate) mask_chk: MaskChk,
    pub(crate) x_mem_dirty: u8,
}

fn starts_any(s: &str, p: &[&str]) -> bool {
    p.iter().any(|x| s.starts_with(x))
}

fn is_saveexec_wrexec(op: &str) -> bool {
    for w in ["32", "64"] {
        for k in SAVEEXEC_KINDS {
            if op == format!("s_{k}_saveexec_b{w}") {
                return true;
            }
        }
        for k in ["andn1", "andn2"] {
            if op == format!("s_{k}_wrexec_b{w}") {
                return true;
            }
        }
    }
    false
}

/// `_x_memory_order_access`: `(lds, reads, writes)` of a memory access ordered by `Gen.x_memory_order`.
fn x_memory_order_access(op: &str) -> Option<(bool, bool, bool)> {
    if [
        "ds_swizzle_b32",
        "ds_bpermute_b32",
        "ds_permute_b32",
        "ds_nop",
    ]
    .contains(&op)
    {
        return None;
    }
    let lds = if op.starts_with("ds_") {
        true
    } else if starts_any(
        op,
        &[
            "buffer_",
            "tbuffer_",
            "global_",
            "flat_",
            "image_load",
            "image_store",
            "image_atomic",
            "s_load_",
            "s_buffer_load_",
        ],
    ) {
        false
    } else {
        return None;
    };
    let store = op.contains("store") || op.starts_with("ds_write");
    let reads = !store;
    let writes = store || op.contains("atomic") || (lds && !op.starts_with("ds_read"));
    Some((lds, reads, writes))
}

pub(crate) fn meta(raw_op: &str) -> Meta<'_> {
    let op = base_op(raw_op);
    let is_term = op == "s_endpgm" || BRANCHES.contains(&op);
    let scc_imp_read = SCC_IMPLICIT_READS.contains(&op)
        || starts_any(op, &["s_getreg", "s_setreg", "s_save_status"]);
    let saveexec = is_saveexec_wrexec(op);
    let scc_uncond_write = saveexec
        || SCC_UNCONDITIONAL_WRITES.contains(&op)
        || SCC_UNCONDITIONAL_WRITES2.contains(&op);
    let rw = if op.starts_with("s_movrel") {
        Rw::Movrel
    } else if is_term {
        Rw::Term
    } else if starts_any(op, &["s_cmp", "s_bitcmp", "v_cmpx"]) || starts_any(op, &NO_DEST_PREFIXES)
    {
        Rw::NoDest
    } else if op.starts_with("v_cmp") {
        Rw::Vcmp
    } else if starts_any(
        op,
        &[
            "buffer_atomic",
            "global_atomic",
            "flat_atomic",
            "image_atomic",
        ],
    ) {
        Rw::Atomic
    } else if op.starts_with("ds_") {
        let returns = starts_any(
            op,
            &[
                "ds_read",
                "ds_bpermute",
                "ds_permute",
                "ds_swizzle",
                "ds_consume",
                "ds_append",
            ],
        ) || op.contains("_rtn");
        if returns {
            Rw::DsRet
        } else {
            Rw::DsNoret
        }
    } else if ["s_addk_i32", "s_mulk_i32", "s_cmovk_i32"].contains(&op) {
        Rw::Sopk
    } else if op == "s_movk_i32" {
        Rw::Default
    } else if op.starts_with("v_")
        && (op.contains("_co_")
            || [
                "v_mad_u64_u32",
                "v_mad_i64_i32",
                "v_div_scale_f32",
                "v_div_scale_f64",
            ]
            .contains(&op))
    {
        Rw::Vop3b
    } else {
        Rw::Default
    };
    let mut base_rd = Sb::default();
    if IMPLICIT_VCC_READS.contains(&op) {
        base_rd |= Sb::bit(BIT_VCC);
    }
    if scc_imp_read {
        base_rd |= Sb::bit(BIT_SCC);
    }
    if starts_any(
        op,
        &["ds_", "s_sendmsg", "v_interp", "v_movrel", "v_swaprel"],
    ) {
        base_rd |= Sb::bit(BIT_M0);
    }
    let (mut base_mw, mut base_mk) = (Sb::default(), Sb::default());
    if scc_uncond_write {
        base_mw |= Sb::bit(BIT_SCC);
        base_mk |= Sb::bit(BIT_SCC);
    } else if op.starts_with("s_") && !starts_any(op, &SCALAR_NO_SCC_PREFIXES) {
        base_mw |= Sb::bit(BIT_SCC);
    }
    let x_mem = x_memory_order_access(op);
    let mut x_mem_dirty = 0;
    let mut scratch = None;
    if let Some((lds, r, w)) = x_mem {
        if lds {
            if r {
                x_mem_dirty |= LDS_R;
            }
            if w {
                x_mem_dirty |= LDS_W;
            }
        } else {
            if r {
                x_mem_dirty |= MEM_R;
            }
            if w {
                x_mem_dirty |= MEM_W;
            }
        }
    } else if op.starts_with("scratch_") {
        scratch = Some(if op.contains("store") || op.contains("atomic") {
            (op.contains("atomic"), true)
        } else {
            (true, false)
        });
    }
    let mut flags = 0;
    if op == "s_cmov_b32" || op == "s_cmov_b64" {
        flags |= F_CMOV_RD_DEST | F_NO_KILL_DEST;
    } else if op == "s_cmovk_i32" {
        flags |= F_NO_KILL_DEST;
    }
    let is_dpp = raw_op.ends_with("_dpp") || raw_op.ends_with("_dpp8");
    if is_dpp
        || FORBIDDEN_FOLD_OPS.contains(&op)
        || FORBIDDEN_FOLD_OPS2.contains(&op)
        || starts_any(
            op,
            &[
                "s_movrel",
                "s_setreg",
                "s_getreg",
                "s_store",
                "s_buffer_store",
                "s_atomic",
                "ds_gws",
                "exp",
            ],
        )
        || (x_mem.is_none()
            && scratch.is_none()
            && !starts_any(op, &["image_sample", "image_gather", "image_bvh"])
            && (op.contains("store") || op.contains("atomic")))
    {
        flags |= F_FORBIDDEN_FOLD;
    }
    if is_dpp || ALWAYS_BARRIER_OPS.contains(&op) || op.starts_with("s_movrel") {
        flags |= F_ALWAYS_BARRIER;
    }
    if op.starts_with("v_cmpx") || op.contains("saveexec") || op.contains("wrexec") {
        flags |= F_WRITES_EXEC_OP;
    }
    let scc_vote_op = saveexec || MASK_SCC_VOTE_OPS.contains(&op);
    if scc_vote_op && (op.contains("saveexec") || op.contains("wrexec") || op.ends_with("_mask")) {
        flags |= F_SCC_VOTE_ALWAYS_MASK;
    }
    if SOP2_B32_LOGIC.contains(&op) {
        flags |= F_SOP2_B32_LOGIC;
    }
    if VOTED_BRANCHES.contains(&op) {
        flags |= F_VOTED_BRANCH;
    }
    let mask_chk = if MASK_WORD_READERS.contains(&op) {
        MaskChk::WordReader
    } else if op == "v_mbcnt_lo_u32_b32" || op == "v_mbcnt_hi_u32_b32" {
        MaskChk::Mbcnt
    } else if starts_any(op, &["s_cmp", "s_bitcmp"]) {
        MaskChk::Scmp
    } else if scc_vote_op {
        MaskChk::SccVote
    } else {
        MaskChk::None
    };
    Meta {
        op,
        is_term,
        scc_imp_read,
        scc_uncond_write,
        rw,
        base_rd,
        base_mw,
        base_mk,
        flags,
        x_mem,
        scratch,
        mask_chk,
        x_mem_dirty,
    }
}

/// `_active_insns`: the block up to and including its terminator.
pub(crate) fn active_len(blk: &[Insn]) -> usize {
    blk.iter()
        .position(|i| meta(&i.op).is_term)
        .map_or(blk.len(), |k| k + 1)
}

fn special_t(x: &Operand) -> Option<&str> {
    match &x.kind {
        Kind::Special(t) => Some(t),
        _ => None,
    }
}

pub(crate) fn is_scc_operand(x: &Operand) -> bool {
    matches!(special_t(x), Some("scc" | "src_scc"))
}

fn has_vcc_or_exec(x: &Operand) -> bool {
    match &x.kind {
        Kind::Special(t) => t.starts_with("exec") || t.starts_with("vcc"),
        Kind::Slist(items) => items
            .iter()
            .any(|i| matches!(i, SlistItem::Name(s) if s.starts_with("vcc"))),
        _ => false,
    }
}

fn sgpr_mask(r: u32, n: u32) -> Sb {
    if n == 1 {
        if r < 128 {
            Sb::bit(r)
        } else {
            Sb::default()
        }
    } else {
        Sb::range(r, (r + n).min(128))
    }
}

fn slist_mask(items: &[SlistItem]) -> Sb {
    let mut m = Sb::default();
    for it in items {
        match it {
            SlistItem::Sgpr(i) if *i < 128 => m |= Sb::bit(*i),
            SlistItem::Name(s) if s.starts_with("vcc") => m |= Sb::bit(BIT_VCC),
            _ => {}
        }
    }
    m
}

/// `_scalar_rw_with_meta`: (read, may write, must kill) scalar registers of `ins`.
pub(crate) fn scalar_rw(ins: &Insn, m: &Meta) -> (Sb, Sb, Sb) {
    match m.rw {
        Rw::Movrel => {
            return (
                Sb::ALL_SGPRS | Sb::bit(BIT_M0),
                Sb::ALL_SGPRS,
                Sb::default(),
            )
        }
        Rw::Term => return (m.base_rd, Sb::default(), Sb::default()),
        _ => {}
    }
    let a = &ins.args;
    let len_a = a.len();
    let mut vcc_imp_w = Sb::default();
    let first = usize::from(len_a > 0);
    let (dest_n, src_start) = match m.rw {
        Rw::Default | Rw::DsRet => (first, 1),
        Rw::NoDest | Rw::DsNoret => (0, 0),
        Rw::Vcmp => {
            if len_a == 2 {
                vcc_imp_w = Sb::bit(BIT_VCC);
                (0, 0)
            } else {
                (first, 1)
            }
        }
        Rw::Vop3b => {
            if len_a > 2
                && matches!(
                    a[1].kind,
                    Kind::Sgpr { .. } | Kind::Special(_) | Kind::Slist(_)
                )
            {
                (2, 2)
            } else {
                (first, 1)
            }
        }
        Rw::Sopk => (first, 0),
        _ => {
            // Atomic
            let glc = len_a > 0 && ins.mods.iter().any(|x| x == "glc");
            (usize::from(glc), 0)
        }
    };
    let mut rd = m.base_rd;
    let mut may_w = m.base_mw | vcc_imp_w;
    let no_kill_dest = m.flags & F_NO_KILL_DEST != 0;
    let mut must_kill = m.base_mk
        | if no_kill_dest {
            Sb::default()
        } else {
            vcc_imp_w
        };
    let cmov_rd_dest = m.flags & F_CMOV_RD_DEST != 0;
    for (idx, x) in a.iter().enumerate() {
        match &x.kind {
            Kind::Sgpr { r, n } => {
                let mk = sgpr_mask(*r, *n);
                if idx >= src_start {
                    rd |= mk;
                }
                if idx < dest_n {
                    if cmov_rd_dest {
                        rd |= mk;
                    }
                    may_w |= mk;
                    if !no_kill_dest {
                        must_kill |= mk;
                    }
                }
            }
            Kind::Special(t) => {
                let mk = if t.starts_with("vcc") {
                    Sb::bit(BIT_VCC)
                } else if t == "scc" || t == "src_scc" {
                    let b = Sb::bit(BIT_SCC);
                    rd |= b;
                    b
                } else if t == "m0" {
                    Sb::bit(BIT_M0)
                } else {
                    continue;
                };
                if idx >= src_start {
                    rd |= mk;
                }
                if idx < dest_n {
                    if cmov_rd_dest {
                        rd |= mk;
                    }
                    may_w |= mk;
                    if !no_kill_dest && t != "vcc_lo" && t != "vcc_hi" {
                        must_kill |= mk;
                    }
                }
            }
            Kind::Slist(items) => {
                let mk = slist_mask(items);
                if idx >= src_start {
                    rd |= mk;
                }
                if idx < dest_n {
                    if cmov_rd_dest {
                        rd |= mk;
                    }
                    may_w |= mk;
                    if !no_kill_dest {
                        let (mut has_lo, mut has_hi) = (false, false);
                        for it in items {
                            match it {
                                SlistItem::Sgpr(i) => {
                                    if *i < 128 {
                                        must_kill |= Sb::bit(*i);
                                    }
                                }
                                SlistItem::Name(s) if s == "vcc_lo" => has_lo = true,
                                SlistItem::Name(s) if s == "vcc_hi" => has_hi = true,
                                _ => {}
                            }
                        }
                        if has_lo && has_hi {
                            must_kill |= Sb::bit(BIT_VCC);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    (rd, may_w, must_kill)
}

pub(crate) fn solve_scalar_liveness(use_: &[Sb], kill: &[Sb], preds: &[Vec<usize>]) -> Vec<Sb> {
    let n = use_.len();
    let mut live_in = use_.to_vec();
    let mut live_out = vec![Sb::default(); n];
    let mut in_work: Vec<bool> = live_in.iter().map(|u| u.any()).collect();
    let mut work: VecDeque<usize> = (0..n).filter(|&b| in_work[b]).collect();
    while let Some(b) = work.pop_front() {
        in_work[b] = false;
        let bi = live_in[b];
        for &p in &preds[b] {
            let new_out = live_out[p] | bi;
            if new_out != live_out[p] {
                live_out[p] = new_out;
                let new_in = use_[p] | (new_out & !kill[p]);
                if new_in != live_in[p] {
                    live_in[p] = new_in;
                    if !in_work[p] {
                        in_work[p] = true;
                        work.push_back(p);
                    }
                }
            }
        }
    }
    live_in
}

/// The instructions whose SCC result may be read before being unconditionally overwritten (`scc_live_outs`).
pub fn scc_live_outs(blocks: &[Vec<Insn>], succ: &[Vec<usize>]) -> BTreeSet<Pos> {
    let n = blocks.len();
    let mut out = BTreeSet::new();
    if n == 0 {
        return out;
    }
    let mut preds = vec![Vec::new(); n];
    for (b, ss) in succ.iter().enumerate().take(n) {
        for &s in ss {
            preds[s].push(b);
        }
    }
    let active: Vec<&[Insn]> = blocks.iter().map(|b| &b[..active_len(b)]).collect();
    let mut use_ = vec![false; n];
    let mut kill = vec![false; n];
    for (b, insns) in active.iter().enumerate() {
        let (mut k, mut u) = (false, false);
        for ins in *insns {
            let m = meta(&ins.op);
            if m.scc_imp_read || ins.args.iter().any(is_scc_operand) {
                u = true;
                break;
            }
            if m.scc_uncond_write {
                k = true;
                break;
            }
        }
        use_[b] = u;
        kill[b] = k;
    }
    let mut live_in = use_.clone();
    let mut live_out = vec![false; n];
    let mut work: Vec<usize> = (0..n).filter(|&b| live_in[b]).collect();
    while let Some(b) = work.pop() {
        for &p in &preds[b] {
            if !live_out[p] {
                live_out[p] = true;
                if !kill[p] && !live_in[p] {
                    live_in[p] = true;
                    work.push(p);
                }
            }
        }
    }
    for (b, insns) in active.iter().enumerate() {
        let mut live = live_out[b];
        for (i, ins) in insns.iter().enumerate().rev() {
            if live {
                out.insert((b, i));
            }
            let m = meta(&ins.op);
            if m.scc_imp_read {
                live = true;
            } else {
                if live && m.scc_uncond_write {
                    live = false;
                }
                if !live && ins.args.iter().any(is_scc_operand) {
                    live = true;
                }
            }
        }
    }
    out
}

/// `_postdominators`: immediate post-dominators over `succ` with the virtual exit `n` (index `n` of the result;
/// `None` = not reached backwards from the exit).
fn postdominators(succ: &[Vec<usize>]) -> Vec<Option<usize>> {
    let n = succ.len();
    let exit = n;
    let mut rev = vec![Vec::new(); n + 1];
    for (b, ss) in succ.iter().enumerate().take(n) {
        if ss.is_empty() {
            rev[exit].push(b);
        } else {
            for &s in ss {
                rev[s].push(b);
            }
        }
    }
    let mut state = vec![0u8; n + 1];
    state[exit] = 1;
    let mut order = Vec::new();
    let mut stack: Vec<(usize, usize)> = vec![(exit, 0)];
    while let Some(&mut (v, ref mut it)) = stack.last_mut() {
        let mut pushed = None;
        while *it < rev[v].len() {
            let w = rev[v][*it];
            *it += 1;
            if state[w] == 0 {
                state[w] = 1;
                pushed = Some(w);
                break;
            }
        }
        if let Some(w) = pushed {
            stack.push((w, 0));
        } else {
            state[v] = 2;
            order.push(v);
            stack.pop();
        }
    }
    let rpo: Vec<usize> = order.into_iter().rev().collect();
    let mut pos = vec![usize::MAX; n + 1];
    for (i, &v) in rpo.iter().enumerate() {
        pos[v] = i;
    }
    let mut ipdom: Vec<Option<usize>> = vec![None; n + 1];
    ipdom[exit] = Some(exit);
    let orig_succ = |v: usize| -> Vec<usize> {
        if v == exit {
            Vec::new()
        } else if succ[v].is_empty() {
            vec![exit]
        } else {
            succ[v].clone()
        }
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &v in rpo.iter().skip(1) {
            let mut new: Option<usize> = None;
            for p in orig_succ(v) {
                if ipdom[p].is_none() {
                    continue;
                }
                let Some(cur) = new else {
                    new = Some(p);
                    continue;
                };
                let (mut a, mut b) = (p, cur);
                while a != b {
                    while pos[a] > pos[b] {
                        a = ipdom[a].unwrap();
                    }
                    while pos[b] > pos[a] {
                        b = ipdom[b].unwrap();
                    }
                }
                new = Some(a);
            }
            if new.is_some() && ipdom[v] != new {
                ipdom[v] = new;
                changed = true;
            }
        }
    }
    ipdom
}

pub(crate) type Masks = BTreeMap<MaskReg, MaskKind>;

fn holds_lane_mask(x: &Operand, lm: &Masks) -> bool {
    match &x.kind {
        Kind::Slist(items) => {
            !items.is_empty()
                && items.iter().any(|it| match it {
                    SlistItem::Sgpr(i) => lm.contains_key(&MaskReg::Sgpr(*i)),
                    SlistItem::Name(s) => s.starts_with("vcc") && lm.contains_key(&MaskReg::Vcc),
                })
        }
        Kind::Special(t) => {
            t.starts_with("exec") || (t.starts_with("vcc") && lm.contains_key(&MaskReg::Vcc))
        }
        Kind::Sgpr { r, n } => (0..*n).all(|i| lm.contains_key(&MaskReg::Sgpr(r + i))),
        _ => false,
    }
}

fn is_mask_op(x: &Operand, lm: &Masks) -> bool {
    holds_lane_mask(x, lm) || has_vcc_or_exec(x)
}

fn is_exec_op_arg(x: &Operand) -> bool {
    special_t(x) == Some("exec")
}

fn sgpr_pair(x: &Operand) -> Option<u32> {
    match x.kind {
        Kind::Sgpr { r, n: 2 } => Some(r),
        _ => None,
    }
}

fn writes_exec_operand(a: &[Operand]) -> bool {
    a.first()
        .and_then(special_t)
        .is_some_and(|t| t.starts_with("exec"))
}

/// The memory statistics of a block or region: (mem ops, mem read, mem written, lds ops, lds read, lds written).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemStats {
    /// Memory accesses.
    pub mem_ops: usize,
    /// Some memory access reads.
    pub mem_r: bool,
    /// Some memory access writes.
    pub mem_w: bool,
    /// LDS accesses.
    pub lds_ops: usize,
    /// Some LDS access reads.
    pub lds_r: bool,
    /// Some LDS access writes.
    pub lds_w: bool,
}

impl MemStats {
    fn add_access(&mut self, m: &Meta) {
        if let Some((lds, r, w)) = m.x_mem {
            if lds {
                self.lds_ops += 1;
                self.lds_r |= r;
                self.lds_w |= w;
            } else {
                self.mem_ops += 1;
                self.mem_r |= r;
                self.mem_w |= w;
            }
        } else if let Some((r, w)) = m.scratch {
            self.mem_ops += 1;
            self.mem_r |= r;
            self.mem_w |= w;
        }
    }

    fn merge(&mut self, o: &MemStats) {
        self.mem_ops += o.mem_ops;
        self.mem_r |= o.mem_r;
        self.mem_w |= o.mem_w;
        self.lds_ops += o.lds_ops;
        self.lds_r |= o.lds_r;
        self.lds_w |= o.lds_w;
    }

    fn reads(&self) -> u8 {
        (if self.mem_r { MEM_R } else { 0 }) | (if self.lds_r { LDS_R } else { 0 })
    }

    fn writes(&self) -> u8 {
        (if self.mem_w { MEM_W } else { 0 }) | (if self.lds_w { LDS_W } else { 0 })
    }
}

type SgprWrite<'a> = (Sb, &'a str, &'a [Operand]);

struct BlkInfo<'a> {
    clean: bool,
    mem: MemStats,
    may_w: Sb,
    exec_writes: Vec<(&'a str, &'a [Operand])>,
    sgpr_write_ops: Vec<SgprWrite<'a>>,
}

fn is_zero_val(x: &Operand, zero_pairs: &BTreeSet<u32>) -> bool {
    if is_exec_op_arg(x) {
        return true;
    }
    if matches!(x.kind, Kind::Imm(0)) {
        return true;
    }
    sgpr_pair(x).is_some_and(|r| zero_pairs.contains(&r))
}

fn write_preserves_zero(op: &str, a: &[Operand], zp: &BTreeSet<u32>, for_exec: bool) -> bool {
    if for_exec {
        if op.starts_with("v_cmpx")
            || [
                "s_and_saveexec_b64",
                "s_and_saveexec_b32",
                "s_andn1_saveexec_b64",
                "s_andn1_saveexec_b32",
                "s_andn1_wrexec_b64",
                "s_andn1_wrexec_b32",
            ]
            .contains(&op)
        {
            return true;
        }
        if [
            "s_andn2_saveexec_b64",
            "s_or_saveexec_b64",
            "s_xor_saveexec_b64",
            "s_andn2_wrexec_b64",
        ]
        .contains(&op)
        {
            return a.len() >= 2 && is_zero_val(&a[1], zp);
        }
        if a.is_empty() || !is_exec_op_arg(&a[0]) {
            return false;
        }
    } else {
        if op.ends_with("_saveexec_b64") || op == "s_andn1_wrexec_b64" {
            return true;
        }
        if op == "s_andn2_wrexec_b64" {
            return a.len() >= 2 && is_zero_val(&a[1], zp);
        }
    }
    if op == "s_and_b64" && a.len() == 3 {
        return is_zero_val(&a[1], zp) || is_zero_val(&a[2], zp);
    }
    if op == "s_andn2_b64" && a.len() == 3 {
        return is_zero_val(&a[1], zp);
    }
    if (op == "s_or_b64" || op == "s_xor_b64") && a.len() == 3 {
        return is_zero_val(&a[1], zp) && is_zero_val(&a[2], zp);
    }
    if op == "s_mov_b64" && a.len() == 2 {
        return is_zero_val(&a[1], zp);
    }
    false
}

/// `_exec_writes_stay_inactive`.
fn exec_writes_stay_inactive(region: &BTreeSet<usize>, info: &[BlkInfo], run_live_in: Sb) -> bool {
    if !region.iter().any(|&u| !info[u].exec_writes.is_empty()) {
        return true;
    }
    let mut writers: BTreeMap<u32, Vec<&SgprWrite>> = BTreeMap::new();
    for &u in region {
        for item in &info[u].sgpr_write_ops {
            let mut bits = item.0.lo;
            while bits != 0 {
                let r = bits.trailing_zeros();
                writers.entry(r).or_default().push(item);
                bits &= bits - 1;
            }
        }
    }
    let mut zero_pairs = BTreeSet::new();
    for (&r, w0) in &writers {
        if r >= 127 || (Sb::range(r, r + 2) & run_live_in).any() {
            continue;
        }
        if Some(w0) != writers.get(&(r + 1)) {
            continue;
        }
        let pair = Sb::range(r, r + 2);
        if w0
            .iter()
            .all(|(bits, _, a)| *bits == pair && !a.is_empty() && sgpr_pair(&a[0]) == Some(r))
        {
            zero_pairs.insert(r);
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for r in zero_pairs.clone() {
            if !writers[&r]
                .iter()
                .all(|(_, op, a)| write_preserves_zero(op, a, &zero_pairs, false))
            {
                zero_pairs.remove(&r);
                changed = true;
            }
        }
    }
    for &u in region {
        for (op, a) in &info[u].exec_writes {
            if !write_preserves_zero(op, a, &zero_pairs, true) {
                return false;
            }
        }
    }
    true
}

fn tree_has_loop(tree: &[Item]) -> bool {
    tree.iter().any(|it| match it {
        Item::Block(_) => false,
        Item::Loop(..) => true,
        Item::Guard(_, body) => tree_has_loop(body),
    })
}

fn collect_blocks(tree: &[Item], out: &mut BTreeSet<usize>) {
    for it in tree {
        match it {
            Item::Block(b) => {
                out.insert(*b);
            }
            Item::Guard(_, body) | Item::Loop(_, body) => collect_blocks(body, out),
        }
    }
}

fn blocks_in_item(it: &Item) -> BTreeSet<usize> {
    let mut s = BTreeSet::new();
    collect_blocks(std::slice::from_ref(it), &mut s);
    s
}

fn map_tree_ids(tree: &[Item], mapping: &[usize]) -> Vec<Item> {
    tree.iter()
        .map(|it| match it {
            Item::Block(b) => Item::Block(mapping[*b]),
            Item::Guard(g, body) => Item::Guard(mapping[*g], map_tree_ids(body, mapping)),
            Item::Loop(h, body) => Item::Loop(mapping[*h], map_tree_ids(body, mapping)),
        })
        .collect()
}

fn drop_tree_block(tree: &[Item], b: usize) -> Vec<Item> {
    let mut out = Vec::new();
    for it in tree {
        match it {
            Item::Block(x) => {
                if *x != b {
                    out.push(it.clone());
                }
            }
            Item::Guard(_, body) if body.as_slice() == [Item::Block(b)] => {}
            Item::Guard(g, body) => out.push(Item::Guard(*g, drop_tree_block(body, b))),
            Item::Loop(h, body) => out.push(Item::Loop(*h, drop_tree_block(body, b))),
        }
    }
    out
}

enum Tag {
    Root,
    Guard(usize, BTreeSet<i64>),
    Loop(usize),
}

struct Frame {
    q: VecDeque<Item>,
    dst: Vec<Item>,
    cur: BTreeSet<i64>,
    tag: Tag,
}

/// `_unwrap_known_pc_guards`: drops each guard whose block `%pc` is known to name on every path reaching it.
fn unwrap_known_pc_guards(
    tree: Vec<Item>,
    out_pcs: &HashMap<usize, BTreeSet<i64>>,
    entry_pc: i64,
) -> Vec<Item> {
    let mut stack = vec![Frame {
        q: tree.into(),
        dst: Vec::new(),
        cur: BTreeSet::from([entry_pc]),
        tag: Tag::Root,
    }];
    loop {
        let top = stack.len() - 1;
        if stack[top].q.is_empty() {
            if top > 0 {
                if let Tag::Guard(_, skip) = &stack[top].tag {
                    if stack[top].cur.len() == 1 {
                        let nxt = *stack[top].cur.iter().next().unwrap();
                        let splice = matches!(stack[top - 1].q.front(),
                            Some(Item::Guard(g, _)) if *g as i64 == nxt)
                            && !skip.contains(&nxt);
                        if splice {
                            if let Some(Item::Guard(_, body)) = stack[top - 1].q.pop_front() {
                                for child in body.into_iter().rev() {
                                    stack[top].q.push_front(child);
                                }
                            }
                            continue;
                        }
                    }
                }
            }
            let f = stack.pop().unwrap();
            let Some(parent) = stack.last_mut() else {
                return f.dst;
            };
            match f.tag {
                Tag::Guard(g, skip) => {
                    parent.dst.push(Item::Guard(g, f.dst));
                    parent.cur = skip.union(&f.cur).copied().collect();
                }
                Tag::Loop(h) => {
                    parent.dst.push(Item::Loop(h, f.dst));
                    let mut c = f.cur;
                    c.remove(&(h as i64));
                    parent.cur = c;
                }
                Tag::Root => unreachable!(),
            }
            continue;
        }
        let it = stack[top].q.pop_front().unwrap();
        match it {
            Item::Block(b) => {
                stack[top].dst.push(Item::Block(b));
                stack[top].cur = out_pcs[&b].clone();
            }
            Item::Guard(g, body) => {
                if stack[top].cur.len() == 1 && stack[top].cur.contains(&(g as i64)) {
                    for child in body.into_iter().rev() {
                        stack[top].q.push_front(child);
                    }
                } else {
                    let mut skip = stack[top].cur.clone();
                    skip.remove(&(g as i64));
                    stack.push(Frame {
                        q: body.into(),
                        dst: Vec::new(),
                        cur: BTreeSet::from([g as i64]),
                        tag: Tag::Guard(g, skip),
                    });
                }
            }
            Item::Loop(h, body) => {
                let mut cur = stack[top].cur.clone();
                cur.insert(h as i64);
                stack.push(Frame {
                    q: body.into(),
                    dst: Vec::new(),
                    cur,
                    tag: Tag::Loop(h),
                });
            }
        }
    }
}

fn region_has_cycle(region: &BTreeSet<usize>, succ: &[Vec<usize>]) -> bool {
    let mut color: HashMap<usize, u8> = HashMap::new();
    for &start in region {
        if color.contains_key(&start) {
            continue;
        }
        color.insert(start, 1);
        let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
        while let Some(&mut (u, ref mut it)) = stack.last_mut() {
            let mut next = None;
            while *it < succ[u].len() {
                let v = succ[u][*it];
                *it += 1;
                if !region.contains(&v) {
                    continue;
                }
                match color.get(&v).copied().unwrap_or(0) {
                    1 => return true,
                    0 => {
                        next = Some(v);
                        break;
                    }
                    _ => {}
                }
            }
            if let Some(v) = next {
                color.insert(v, 1);
                stack.push((v, 0));
            } else {
                color.insert(u, 2);
                stack.pop();
            }
        }
    }
    false
}

/// A lane-local `s_cbranch_execz` / `s_cbranch_execnz` region emitted inline (`find_local_exec_folds`).
#[derive(Clone, Debug, PartialEq)]
pub struct Fold {
    /// The first block of the region.
    pub run: usize,
    /// The join block after it.
    pub skip: usize,
    /// The region's blocks.
    pub region: BTreeSet<usize>,
    /// `run`, then the other region blocks in ascending order (the sub-CFG's ids are indices into this).
    pub order: Vec<usize>,
    /// The structured tree of a multi-block region over indices into `order` (`None` for one block).
    pub sub_tree: Option<Vec<Item>>,
    /// `"mem"` / `"lds"` the region reads.
    pub mem_reads: BTreeSet<&'static str>,
    /// `"mem"` / `"lds"` the region writes.
    pub mem_writes: BTreeSet<&'static str>,
    /// The region's memory statistics.
    pub mem_stats: MemStats,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Term<'a> {
    Fall,
    End,
    Br(&'a str),
}

pub(crate) fn mask_check(m: &Meta, ins: &Insn, lm: &Masks, scc_live_here: bool) -> bool {
    let a = &ins.args;
    match m.mask_chk {
        MaskChk::None => false,
        MaskChk::SccVote => {
            if !scc_live_here {
                return false;
            }
            if m.flags & F_SCC_VOTE_ALWAYS_MASK != 0 || a.first().is_some_and(has_vcc_or_exec) {
                return true;
            }
            a.iter().skip(1).any(|x| is_mask_op(x, lm))
        }
        MaskChk::WordReader => a.len() > 1 && holds_lane_mask(&a[1], lm),
        MaskChk::Mbcnt => {
            a.len() > 1 && !matches!(a[1].kind, Kind::Imm(_)) && holds_lane_mask(&a[1], lm)
        }
        MaskChk::Scmp => a.iter().any(|x| holds_lane_mask(x, lm)),
    }
}

/// The folds, the chained skips (`head -> skip`), and every absorbed block (`find_local_exec_folds`).
pub fn find_local_exec_folds(
    blocks: &[Vec<Insn>],
    raw_edges: &[Vec<usize>],
    succ: &[Vec<usize>],
    lanes: &Analysis,
    scc_live: &BTreeSet<Pos>,
) -> (
    BTreeMap<usize, Fold>,
    BTreeMap<usize, usize>,
    BTreeSet<usize>,
) {
    let n = blocks.len();
    if n < 2 {
        return Default::default();
    }
    let active: Vec<&[Insn]> = blocks.iter().map(|b| &b[..active_len(b)]).collect();
    let mut preds: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    let mut pred_list: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, ss) in succ.iter().enumerate().take(n) {
        for &s in ss {
            preds[s].insert(b);
            pred_list[s].push(b);
        }
    }
    let ipdom = postdominators(succ);
    let mut use_ = vec![Sb::default(); n];
    let mut kill = vec![Sb::default(); n];
    let mut info: Vec<BlkInfo> = Vec::with_capacity(n);
    let mut terms: Vec<Term> = Vec::with_capacity(n);
    for (b, insns) in active.iter().enumerate() {
        let (mut u_mask, mut k_mask) = (Sb::default(), Sb::default());
        let mut clean = true;
        let mut mem = MemStats::default();
        let mut may_w = Sb::default();
        let mut exec_writes = Vec::new();
        let mut sgpr_write_ops = Vec::new();
        let mut term = Term::Fall;
        for (i, ins) in insns.iter().enumerate() {
            let m = meta(&ins.op);
            let (rd, ins_mw, mk) = scalar_rw(ins, &m);
            u_mask |= rd & !k_mask;
            k_mask |= mk;
            if m.is_term {
                term = if m.op == "s_endpgm" {
                    Term::End
                } else {
                    Term::Br(m.op)
                };
                break;
            }
            if !clean {
                continue;
            }
            if lanes.writes[b][i] {
                clean = false;
                continue;
            }
            if m.flags & F_FORBIDDEN_FOLD != 0 {
                clean = false;
                continue;
            }
            mem.add_access(&m);
            if mask_check(&m, ins, &lanes.masks[b][i], scc_live.contains(&(b, i)))
                || lanes.gathers_at(b, i)
            {
                clean = false;
                continue;
            }
            may_w |= ins_mw;
            let s_bits = ins_mw & Sb::ALL_SGPRS;
            if s_bits.any() {
                sgpr_write_ops.push((s_bits, m.op, &ins.args[..]));
            }
            if m.flags & F_WRITES_EXEC_OP != 0 || writes_exec_operand(&ins.args) {
                exec_writes.push((m.op, &ins.args[..]));
            }
        }
        use_[b] = u_mask;
        kill[b] = k_mask;
        terms.push(term);
        info.push(if clean {
            BlkInfo {
                clean,
                mem,
                may_w,
                exec_writes,
                sgpr_write_ops,
            }
        } else {
            BlkInfo {
                clean: false,
                mem: MemStats::default(),
                may_w: Sb::default(),
                exec_writes: Vec::new(),
                sgpr_write_ops: Vec::new(),
            }
        });
    }
    let live_in = solve_scalar_liveness(&use_, &kill, &pred_list);

    struct Cand {
        b: usize,
        run: usize,
        skip: usize,
        region: BTreeSet<usize>,
        mem: MemStats,
    }
    let mut candidates = Vec::new();
    for b in 0..n {
        let op = match terms[b] {
            Term::Br(op) if op == "s_cbranch_execz" || op == "s_cbranch_execnz" => op,
            _ => continue,
        };
        let edges = &raw_edges[b];
        if edges.len() < 2 {
            continue;
        }
        let (tgt, fall) = (edges[0], edges[1]);
        let (run, skip) = if op == "s_cbranch_execz" {
            (fall, tgt)
        } else {
            (tgt, fall)
        };
        if run == skip || skip >= n || ipdom[b] != Some(skip) {
            continue;
        }
        let mut region = BTreeSet::new();
        let mut work = vec![run];
        let mut ok = true;
        while let Some(u) = work.pop() {
            if u == skip || region.contains(&u) {
                continue;
            }
            if u == b || u == 0 || succ[u].is_empty() || !info[u].clean {
                ok = false;
                break;
            }
            region.insert(u);
            for &s in &succ[u] {
                if s != skip && !region.contains(&s) {
                    work.push(s);
                }
            }
        }
        if !ok || region.is_empty() {
            continue;
        }
        if region.iter().any(|&u| {
            preds[u]
                .iter()
                .any(|p| !(region.contains(p) || (u == run && *p == b)))
        }) {
            continue;
        }
        let mut mem = MemStats::default();
        for &u in &region {
            mem.merge(&info[u].mem);
        }
        if (mem.mem_w && mem.mem_ops > 1) || (mem.lds_w && mem.lds_ops > 1) {
            continue;
        }
        if (mem.mem_w || mem.lds_w) && region_has_cycle(&region, succ) {
            continue;
        }
        let mut region_may_w = Sb::default();
        for &u in &region {
            region_may_w |= info[u].may_w;
        }
        if (region_may_w & live_in[skip]).any() {
            continue;
        }
        if !exec_writes_stay_inactive(&region, &info, live_in[run]) {
            continue;
        }
        candidates.push(Cand {
            b,
            run,
            skip,
            region,
            mem,
        });
    }
    candidates.sort_by_key(|c| (c.region.len(), c.b));
    let mut valid: BTreeMap<usize, Fold> = BTreeMap::new();
    for c in candidates {
        let (b, run, skip, region) = (c.b, c.run, c.skip, c.region);
        let mut ok = true;
        for &u in &region {
            match terms[u] {
                Term::End => {
                    ok = false;
                    break;
                }
                Term::Br(top) => {
                    if top == "s_cbranch_vccz" || top == "s_cbranch_vccnz" {
                        ok = false;
                        break;
                    }
                    if top == "s_cbranch_execz" || top == "s_cbranch_execnz" {
                        let fine = valid
                            .get(&u)
                            .is_some_and(|v| region.contains(&v.skip) || v.skip == skip);
                        if !fine {
                            ok = false;
                            break;
                        }
                    }
                }
                Term::Fall => {}
            }
        }
        if !ok {
            continue;
        }
        let (order, sub_tree) = if region.len() == 1 {
            (vec![run], None)
        } else {
            let mut order = vec![run];
            order.extend(region.iter().copied().filter(|&u| u != run));
            let idx_of: HashMap<usize, usize> =
                order.iter().enumerate().map(|(i, &u)| (u, i)).collect();
            let sub_end = order.len();
            let idx = |s: usize| idx_of.get(&s).copied().unwrap_or(sub_end);
            let mut sub_succ: Vec<Vec<usize>> = order
                .iter()
                .map(|&u| {
                    let mut v = Vec::new();
                    for &s in &succ[u] {
                        let x = idx(s);
                        if !v.contains(&x) {
                            v.push(x);
                        }
                    }
                    v
                })
                .collect();
            sub_succ.push(Vec::new());
            let Some(tree) = structure::structure(&sub_succ) else {
                continue;
            };
            let tree = drop_tree_block(&tree, sub_end);
            let mut sub_out_pcs: HashMap<usize, BTreeSet<i64>> = HashMap::new();
            for (i, &u) in order.iter().enumerate() {
                let uedges = &raw_edges[u];
                let s: BTreeSet<i64> = match terms[u] {
                    Term::Fall | Term::End => {
                        let v = if terms[u] == Term::Fall && !uedges.is_empty() {
                            idx(uedges[0])
                        } else {
                            sub_end
                        };
                        BTreeSet::from([v as i64])
                    }
                    Term::Br("s_branch") => BTreeSet::from([idx(uedges[0]) as i64]),
                    Term::Br(_) => BTreeSet::from([
                        idx(uedges[0]) as i64,
                        if uedges.len() > 1 {
                            idx(uedges[1])
                        } else {
                            sub_end
                        } as i64,
                    ]),
                };
                sub_out_pcs.insert(i, s);
            }
            (order, Some(unwrap_known_pc_guards(tree, &sub_out_pcs, 0)))
        };
        let mem = c.mem;
        valid.insert(
            b,
            Fold {
                run,
                skip,
                region,
                order,
                sub_tree,
                mem_reads: dirty_kinds(mem.reads(), true),
                mem_writes: dirty_kinds(mem.writes(), false),
                mem_stats: mem,
            },
        );
    }
    let mut keys: Vec<(usize, usize)> = valid.iter().map(|(&k, v)| (v.region.len(), k)).collect();
    keys.sort_by_key(|&(len, k)| (std::cmp::Reverse(len), k));
    let mut selected: BTreeMap<usize, Fold> = BTreeMap::new();
    let mut in_region: BTreeSet<usize> = BTreeSet::new();
    for (_, b) in keys {
        let fd = &valid[&b];
        if in_region.contains(&b) || fd.region.iter().any(|u| in_region.contains(u)) {
            continue;
        }
        in_region.extend(fd.region.iter().copied());
        selected.insert(b, fd.clone());
    }
    let mut fold_chain = BTreeMap::new();
    let mut chained = BTreeSet::new();
    let mut parent_chain: HashMap<usize, usize> = HashMap::new();
    let chain_root = |pc: &HashMap<usize, usize>, mut x: usize| {
        while let Some(&p) = pc.get(&x) {
            x = p;
        }
        x
    };
    for (&b, fd) in &selected {
        let skip = fd.skip;
        if skip == 0 || in_region.contains(&skip) || chained.contains(&skip) {
            continue;
        }
        if !preds[skip].iter().all(|p| *p == b || fd.region.contains(p)) {
            continue;
        }
        if chain_root(&parent_chain, skip) == chain_root(&parent_chain, b) {
            continue;
        }
        fold_chain.insert(b, skip);
        parent_chain.insert(skip, b);
        chained.insert(skip);
    }
    let absorbed = in_region.union(&chained).copied().collect();
    (selected, fold_chain, absorbed)
}

fn is_uniform_scc_safe(active: &[&[Insn]], lanes: &Analysis, scc_live: &BTreeSet<Pos>) -> bool {
    if scc_live.is_empty() {
        return true;
    }
    for (b, insns) in active.iter().enumerate() {
        for (i, ins) in insns.iter().enumerate() {
            if !scc_live.contains(&(b, i)) {
                continue;
            }
            let m = meta(&ins.op);
            if m.flags & F_SOP2_B32_LOGIC == 0 {
                continue;
            }
            let lm = &lanes.masks[b][i];
            if writes_exec_operand(&ins.args)
                || ins.args.iter().skip(1).any(|x| holds_lane_mask(x, lm))
            {
                return false;
            }
        }
    }
    true
}

fn insn_may_barrier(ins: &Insn, m: &Meta, lm: &Masks, scc_live_here: bool) -> bool {
    if m.is_term {
        return false;
    }
    if m.flags & F_ALWAYS_BARRIER != 0 {
        return true;
    }
    mask_check(m, ins, lm, scc_live_here)
}

fn dirty_conflicts(dirty: u8, reads: u8, writes: u8) -> bool {
    // reads/writes as R bits / W bits of the domains touched.
    let read_dom = (reads & MEM_R != 0, reads & LDS_R != 0);
    let write_dom = (writes & MEM_W != 0, writes & LDS_W != 0);
    (read_dom.0 && dirty & MEM_W != 0)
        || (read_dom.1 && dirty & LDS_W != 0)
        || (write_dom.0 && dirty & (MEM_R | MEM_W) != 0)
        || (write_dom.1 && dirty & (LDS_R | LDS_W) != 0)
}

/// One step of a `structured_hybrid` plan, in emission order.
#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    /// A top-level block emitted inline.
    InlineBlock(usize),
    /// A barrier-free guard or loop emitted inline (structured), after a barrier when `true`.
    InlineSyncFree(Item, bool),
    /// A local round loop over the blocks of one wave-divergent item: (mini index, blocks, pre-barrier).
    MiniScheduler(usize, BTreeSet<usize>, bool),
    /// The rest of the program in the global round loop: (blocks, pre-barrier).
    TailScheduler(BTreeSet<usize>, bool),
}

/// The plan's form.
#[derive(Clone, Debug, PartialEq)]
pub enum Mode {
    /// `inline_all`: the whole program as this structured tree (block ids).
    InlineAll(Vec<Item>),
    /// `structured_hybrid`: these steps.
    Hybrid(Vec<Step>),
}

/// `plan_structured_emulation`'s result.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// The form.
    pub mode: Mode,
    /// The dirty set on entry to each inline block.
    pub dirty_in: BTreeMap<usize, u8>,
    /// Blocks emitted inline (direct barriers, no x_split).
    pub inline_blocks: BTreeSet<usize>,
    /// Inline blocks of sync-free regions (no barrier allowed in them).
    pub sync_free_blocks: BTreeSet<usize>,
    /// Block -> its mini-scheduler.
    pub mini_of_block: BTreeMap<usize, usize>,
    /// Mini-scheduler -> its blocks.
    pub mini_blocks: BTreeMap<usize, BTreeSet<usize>>,
    /// Blocks of the tail scheduler.
    pub tail_blocks: BTreeSet<usize>,
}

/// The structured emission plan, or `None` for the global round loop (`plan_structured_emulation`).
#[allow(clippy::too_many_arguments)]
pub fn plan_structured_emulation(
    blocks: &[Vec<Insn>],
    raw_edges: &[Vec<usize>],
    succ: &[Vec<usize>],
    folds: &BTreeMap<usize, Fold>,
    fold_chain: &BTreeMap<usize, usize>,
    absorbed: &BTreeSet<usize>,
    lanes: &Analysis,
    scc_live: &BTreeSet<Pos>,
    x_lanes: u32,
) -> Option<Plan> {
    let n = blocks.len();
    let eff_blocks: Vec<usize> = (0..n).filter(|b| !absorbed.contains(b)).collect();
    if eff_blocks.len() < 2 {
        return None;
    }
    let active: Vec<&[Insn]> = blocks.iter().map(|b| &b[..active_len(b)]).collect();
    if !is_uniform_scc_safe(&active, lanes, scc_live) {
        return None;
    }
    let eff_idx: HashMap<usize, usize> = eff_blocks
        .iter()
        .enumerate()
        .map(|(i, &b)| (b, i))
        .collect();
    let mut chain_of: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut eff_succ: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut eff_succ_compact = Vec::new();
    for &b in &eff_blocks {
        let mut chain = vec![b];
        let mut cur = b;
        while folds.contains_key(&cur) {
            let Some(&nx) = fold_chain.get(&cur) else {
                break;
            };
            cur = nx;
            chain.push(cur);
        }
        let tail = *chain.last().unwrap();
        let nxt = match folds.get(&tail) {
            Some(fd) => vec![fd.skip],
            None => succ[tail].clone(),
        };
        if nxt.iter().any(|s| !eff_idx.contains_key(s)) {
            return None;
        }
        eff_succ_compact.push(nxt.iter().map(|s| eff_idx[s]).collect::<Vec<_>>());
        eff_succ.insert(b, nxt);
        chain_of.insert(b, chain);
    }
    let compact_tree = structure::structure(&eff_succ_compact)?;
    let tree = map_tree_ids(&compact_tree, &eff_blocks);
    let mut out_pcs: HashMap<usize, BTreeSet<i64>> = HashMap::new();
    for &b in &eff_blocks {
        let tail = *chain_of[&b].last().unwrap();
        let mut s: BTreeSet<i64> = eff_succ[&b].iter().map(|&x| x as i64).collect();
        if s.is_empty() {
            s.insert(-1);
        } else if !folds.contains_key(&tail) && raw_edges[tail].len() == 1 {
            if let Some(last) = active[tail].last() {
                let op = base_op(&last.op);
                if BRANCHES.contains(&op) && op != "s_branch" {
                    s.insert(-1);
                }
            }
        }
        out_pcs.insert(b, s);
    }
    let tree = unwrap_known_pc_guards(tree, &out_pcs, eff_blocks[0] as i64);

    #[derive(Default, Clone, Copy)]
    struct Sum {
        sbarrier: bool,
        endpgm: bool,
        may_barrier: bool,
        mem: MemStats,
        clears_dirty: bool,
        gen_dirty: u8,
    }
    let mut sums: HashMap<usize, Sum> = HashMap::new();
    for &b in &eff_blocks {
        let mut s = Sum::default();
        let chain = &chain_of[&b];
        let last_c = chain.len() - 1;
        for (idx_c, &cur) in chain.iter().enumerate() {
            for (i, ins) in active[cur].iter().enumerate() {
                let m = meta(&ins.op);
                if m.is_term {
                    if m.op == "s_endpgm" {
                        s.endpgm = true;
                    } else if idx_c == last_c
                        && !folds.contains_key(&cur)
                        && m.flags & F_VOTED_BRANCH != 0
                    {
                        s.may_barrier = true;
                        s.clears_dirty = true;
                        s.gen_dirty = 0;
                    }
                    break;
                }
                if m.op == "s_barrier" {
                    s.sbarrier = true;
                    s.may_barrier = true;
                    s.clears_dirty = true;
                    s.gen_dirty = 0;
                    continue;
                }
                if !s.may_barrier
                    && (insn_may_barrier(ins, &m, &lanes.masks[cur][i], scc_live.contains(&(cur, i)))
                        || lanes.gathers_at(cur, i))
                {
                    s.may_barrier = true;
                }
                if m.x_mem.is_some() {
                    s.mem.add_access(&m);
                    s.gen_dirty |= m.x_mem_dirty;
                } else if m.scratch.is_some() {
                    s.mem.add_access(&m);
                }
            }
            if let Some(fd) = folds.get(&cur) {
                s.mem.merge(&fd.mem_stats);
                for k in &fd.mem_reads {
                    s.gen_dirty |= if *k == "lds" { LDS_R } else { MEM_R };
                }
                for k in &fd.mem_writes {
                    s.gen_dirty |= if *k == "lds" { LDS_W } else { MEM_W };
                }
            }
        }
        sums.insert(b, s);
    }

    if x_lanes == 64 {
        let mut dirty_in: BTreeMap<usize, u8> = eff_blocks.iter().map(|&b| (b, 0)).collect();
        let mut work: VecDeque<usize> = eff_blocks.iter().copied().collect();
        let mut in_work: BTreeSet<usize> = eff_blocks.iter().copied().collect();
        while let Some(u) = work.pop_front() {
            in_work.remove(&u);
            let su = sums[&u];
            let d_out = if su.clears_dirty {
                su.gen_dirty
            } else {
                dirty_in[&u] | su.gen_dirty
            };
            if d_out != 0 {
                for &v in &eff_succ[&u] {
                    let old = dirty_in[&v];
                    let new = old | d_out;
                    if new != old {
                        dirty_in.insert(v, new);
                        if in_work.insert(v) {
                            work.push_back(v);
                        }
                    }
                }
            }
        }
        return Some(Plan {
            mode: Mode::InlineAll(tree),
            dirty_in,
            inline_blocks: eff_blocks.iter().copied().collect(),
            sync_free_blocks: BTreeSet::new(),
            mini_of_block: BTreeMap::new(),
            mini_blocks: BTreeMap::new(),
            tail_blocks: BTreeSet::new(),
        });
    }

    let ipdom_c = postdominators(&eff_succ_compact);
    let m_eff = eff_blocks.len();
    let mut entry_pdoms = BTreeSet::new();
    if ipdom_c.iter().filter(|x| x.is_some()).count() == m_eff + 1 && ipdom_c[0].is_some() {
        let mut cur_c = 0;
        while cur_c != m_eff {
            entry_pdoms.insert(eff_blocks[cur_c]);
            match ipdom_c[cur_c] {
                Some(nx) if nx != cur_c => cur_c = nx,
                _ => break,
            }
        }
    }
    let mut eff_preds: HashMap<usize, BTreeSet<usize>> =
        eff_blocks.iter().map(|&b| (b, BTreeSet::new())).collect();
    for &u in &eff_blocks {
        for &v in &eff_succ[&u] {
            eff_preds.get_mut(&v).unwrap().insert(u);
        }
    }
    let mut flat_top: Vec<Item> = Vec::new();
    let mut q: VecDeque<Item> = tree.into();
    let mut seen_before: BTreeSet<usize> = BTreeSet::new();
    let mut saw_endpgm = false;
    while let Some(it) = q.pop_front() {
        if !saw_endpgm {
            if let Item::Guard(entry_b, sub) = &it {
                if entry_pdoms.contains(entry_b) && !sub.is_empty() {
                    let need: Option<BTreeSet<usize>> = match &sub[0] {
                        Item::Block(x) if x == entry_b => Some(eff_preds[entry_b].clone()),
                        Item::Loop(h, _) if h == entry_b => {
                            let nodes = blocks_in_item(&sub[0]);
                            Some(eff_preds[entry_b].difference(&nodes).copied().collect())
                        }
                        _ => None,
                    };
                    if need.is_some_and(|nd| nd.is_subset(&seen_before)) {
                        let Item::Guard(_, sub) = it else {
                            unreachable!()
                        };
                        for child in sub.into_iter().rev() {
                            q.push_front(child);
                        }
                        continue;
                    }
                }
            }
        }
        let it_blocks = blocks_in_item(&it);
        if it_blocks.iter().any(|u| sums[u].endpgm) {
            saw_endpgm = true;
        }
        seen_before.extend(it_blocks);
        flat_top.push(it);
    }
    for it in &flat_top {
        if !matches!(it, Item::Block(_)) && blocks_in_item(it).iter().any(|u| sums[u].sbarrier) {
            return None;
        }
    }
    let check_sync_free = |it: &Item| -> Option<(u8, u8)> {
        let sub_blocks = blocks_in_item(it);
        let has_loop = tree_has_loop(std::slice::from_ref(it));
        let mut mem = MemStats::default();
        for u in &sub_blocks {
            let s = sums[u];
            if s.may_barrier || s.endpgm || s.sbarrier {
                return None;
            }
            mem.merge(&s.mem);
        }
        if has_loop {
            if mem.mem_w || mem.lds_w {
                return None;
            }
        } else if (mem.mem_w && mem.mem_ops > 1) || (mem.lds_w && mem.lds_ops > 1) {
            return None;
        }
        Some((mem.reads(), mem.writes()))
    };
    let mut steps = Vec::new();
    let mut dirty_in = BTreeMap::new();
    let mut inline_blocks = BTreeSet::new();
    let mut sync_free_blocks = BTreeSet::new();
    let mut mini_of_block = BTreeMap::new();
    let mut mini_blocks = BTreeMap::new();
    let mut tail_blocks = BTreeSet::new();
    let mut cur_dirty: u8 = 0;
    let mut mini_idx = 0;
    let last = flat_top.len() - 1;
    for (idx_it, it) in flat_top.iter().enumerate() {
        let it_blocks = blocks_in_item(it);
        let has_end = it_blocks.iter().any(|u| sums[u].endpgm);
        if let Item::Block(b) = it {
            if !has_end || idx_it == last {
                let b = *b;
                dirty_in.insert(b, cur_dirty);
                inline_blocks.insert(b);
                let s = sums[&b];
                cur_dirty = if s.clears_dirty {
                    s.gen_dirty
                } else {
                    cur_dirty | s.gen_dirty
                };
                steps.push(Step::InlineBlock(b));
                continue;
            }
        }
        if has_end {
            let mut rem = BTreeSet::new();
            for r in &flat_top[idx_it..] {
                rem.extend(blocks_in_item(r));
            }
            tail_blocks = rem.clone();
            steps.push(Step::TailScheduler(rem, cur_dirty != 0));
            break;
        }
        if let Some((reads, writes)) = check_sync_free(it) {
            let pre_bar = dirty_conflicts(cur_dirty, reads, writes);
            if pre_bar {
                cur_dirty = 0;
            }
            for &u in &it_blocks {
                dirty_in.insert(u, 0);
                inline_blocks.insert(u);
                sync_free_blocks.insert(u);
            }
            cur_dirty |= reads | writes;
            steps.push(Step::InlineSyncFree(it.clone(), pre_bar));
        } else {
            let pre_bar = cur_dirty != 0;
            cur_dirty = 0;
            for &u in &it_blocks {
                mini_of_block.insert(u, mini_idx);
            }
            mini_blocks.insert(mini_idx, it_blocks.clone());
            steps.push(Step::MiniScheduler(mini_idx, it_blocks, pre_bar));
            mini_idx += 1;
        }
    }
    if steps.len() == 1 && matches!(steps[0], Step::TailScheduler(..) | Step::MiniScheduler(..)) {
        return None;
    }
    Some(Plan {
        mode: Mode::Hybrid(steps),
        dirty_in,
        inline_blocks,
        sync_free_blocks,
        mini_of_block,
        mini_blocks,
        tail_blocks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn post(succ: &[Vec<usize>]) -> Vec<Option<usize>> {
        postdominators(succ)
    }

    #[test]
    fn postdominators_diamond() {
        // 0 -> 1, 2; 1 -> 3; 2 -> 3; 3 -> exit
        let p = post(&[vec![1, 2], vec![3], vec![3], vec![]]);
        assert_eq!(p, vec![Some(3), Some(3), Some(3), Some(4), Some(4)]);
    }

    #[test]
    fn unwrap_guard_known_pc() {
        // block 0 always goes to 1: guard 1 unwraps.
        let tree = vec![Item::Block(0), Item::Guard(1, vec![Item::Block(1)])];
        let pcs = HashMap::from([(0, BTreeSet::from([1i64])), (1, BTreeSet::from([2i64]))]);
        assert_eq!(
            unwrap_known_pc_guards(tree, &pcs, 0),
            vec![Item::Block(0), Item::Block(1)]
        );
    }

    fn operand(x: &serde_json::Value) -> Operand {
        let k = x["k"].as_str().unwrap_or("");
        let r = x["r"].as_u64().unwrap_or(0) as u32;
        let n = x["n"].as_u64().unwrap_or(1) as u32;
        Operand::new(match k {
            "sgpr" => Kind::Sgpr { r, n },
            "vgpr" => Kind::Vgpr { r, n },
            "special" => Kind::Special(x["t"].as_str().unwrap().to_string()),
            "imm" => Kind::Imm(
                x["v"]
                    .as_i64()
                    .map_or_else(|| x["v"].as_u64().unwrap() as i128, i128::from),
            ),
            "fimm" => Kind::Fimm(x["v"].as_f64().unwrap()),
            "slist" => Kind::Slist(
                x["r"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|i| match i.as_u64() {
                        Some(v) => SlistItem::Sgpr(v as u32),
                        None => SlistItem::Name(i.as_str().unwrap().to_string()),
                    })
                    .collect(),
            ),
            other => Kind::Raw(other.to_string()),
        })
    }

    fn tree_json(t: &[Item]) -> serde_json::Value {
        serde_json::Value::Array(t.iter().map(item_json).collect())
    }

    fn item_json(it: &Item) -> serde_json::Value {
        use serde_json::json;
        match it {
            Item::Block(b) => json!(["block", b]),
            Item::Guard(g, body) => json!(["guard", g, tree_json(body)]),
            Item::Loop(h, body) => json!(["loop", h, tree_json(body)]),
        }
    }

    fn usizes(v: &serde_json::Value) -> Vec<usize> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect()
    }

    fn str_map<V>(
        x: &BTreeMap<usize, V>,
        f: impl Fn(&V) -> serde_json::Value,
    ) -> serde_json::Map<String, serde_json::Value> {
        x.iter().map(|(k, v)| (k.to_string(), f(v))).collect()
    }

    fn plan_json(p: &Option<Plan>) -> serde_json::Value {
        use serde_json::{json, Value};
        let Some(p) = p else {
            return Value::Null;
        };
        let mode = match &p.mode {
            Mode::InlineAll(t) => json!(["inline_all", tree_json(t)]),
            Mode::Hybrid(steps) => {
                let s: Vec<Value> = steps
                    .iter()
                    .map(|s| match s {
                        Step::InlineBlock(b) => json!(["inline_block", b]),
                        Step::InlineSyncFree(it, pb) => {
                            json!(["inline_sync_free", item_json(it), pb])
                        }
                        Step::MiniScheduler(m, bl, pb) => json!(["mini_scheduler", m, bl, pb]),
                        Step::TailScheduler(bl, pb) => json!(["tail_scheduler", bl, pb]),
                    })
                    .collect();
                json!(["structured_hybrid", s])
            }
        };
        json!({"mode": mode, "dirty_in": str_map(&p.dirty_in, |v| json!(v)),
               "inline_blocks": p.inline_blocks, "sync_free_blocks": p.sync_free_blocks,
               "mini_of_block": str_map(&p.mini_of_block, |v| json!(v)), "mini_blocks": str_map(&p.mini_blocks, |v| json!(v)),
               "tail_blocks": p.tail_blocks})
    }

    fn load(rec: &serde_json::Value) -> (Vec<Vec<Insn>>, Analysis) {
        use serde_json::json;
        let blocks: Vec<Vec<Insn>> = rec["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| {
                b.as_array()
                    .unwrap()
                    .iter()
                    .map(|i| Insn {
                        op: i["op"].as_str().unwrap().to_string(),
                        args: i["args"].as_array().unwrap().iter().map(operand).collect(),
                        mods: i["mods"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|m| m.as_str().unwrap().to_string())
                            .collect(),
                        enc: None,
                        pc: 0,
                        target: None,
                    })
                    .collect()
            })
            .collect();
        let mut lanes = Analysis::default();
        for b in rec["masks"].as_array().unwrap() {
            let mut row = Vec::new();
            for m in b.as_array().unwrap() {
                let mut st = BTreeMap::new();
                for kv in m.as_array().unwrap() {
                    let key = if kv[0] == json!("vcc") {
                        MaskReg::Vcc
                    } else {
                        MaskReg::Sgpr(kv[0][1].as_u64().unwrap() as u32)
                    };
                    let k = match kv[1].as_str().unwrap() {
                        "mask" => MaskKind::Mask,
                        "mask_lo" => MaskKind::Lo,
                        "mask_hi" => MaskKind::Hi,
                        other => panic!("{other}"),
                    };
                    st.insert(key, k);
                }
                row.push(st);
            }
            lanes.masks.push(row);
        }
        for b in rec["writes"].as_array().unwrap() {
            lanes.writes.push(
                b.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_bool().unwrap())
                    .collect(),
            );
        }
        (blocks, lanes)
    }

    /// Compares with the dumps of the scratchpad's `w64opt_dump.py` (directory in `W64OPT_DUMP`).
    #[test]
    #[ignore]
    fn matches_python_dumps() {
        use serde_json::{json, Value};
        let dir = pl6_env::var("W64OPT_DUMP").expect("W64OPT_DUMP");
        let (mut same, mut diff) = (0, 0);
        let mut entries: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().collect();
        entries.sort_by_key(|e| e.path());
        for e in entries {
            let rec: Value =
                serde_json::from_str(&std::fs::read_to_string(e.path()).unwrap()).unwrap();
            if rec.get("raw_edges").is_none() {
                continue;
            }
            let (blocks, lanes) = load(&rec);
            let lists = |v: &Value| -> Vec<Vec<usize>> {
                v.as_array().unwrap().iter().map(usizes).collect()
            };
            let succ = lists(&rec["succ"]);
            let raw_edges = lists(&rec["raw_edges"]);
            let scc = scc_live_outs(&blocks, &succ);
            let scc_json: Vec<Value> = scc.iter().map(|(b, i)| json!([b, i])).collect();
            let (folds, chain, absorbed) =
                find_local_exec_folds(&blocks, &raw_edges, &succ, &lanes, &scc);
            let folds_json: serde_json::Map<String, Value> = folds
                .iter()
                .map(|(b, f)| {
                    (
                        b.to_string(),
                        json!({"run": f.run, "skip": f.skip, "region": f.region, "order": f.order,
                               "sub_tree": f.sub_tree.as_ref().map(|t| tree_json(t)),
                               "mem_reads": f.mem_reads, "mem_writes": f.mem_writes}),
                    )
                })
                .collect();
            let mut got = json!({"scc_live": scc_json, "folds": folds_json,
                                 "fold_chain": str_map(&chain, |v| json!(v)), "absorbed": absorbed});
            let mut want = json!({"scc_live": rec["scc_live"], "folds": rec["folds"],
                                  "fold_chain": rec["fold_chain"], "absorbed": rec["absorbed"]});
            if let Some(x_lanes) = rec.get("x_lanes") {
                let plan = plan_structured_emulation(
                    &blocks,
                    &raw_edges,
                    &succ,
                    &folds,
                    &chain,
                    &absorbed,
                    &lanes,
                    &scc,
                    x_lanes.as_u64().unwrap() as u32,
                );
                got["plan"] = plan_json(&plan);
                want["plan"] = rec["plan"].clone();
            }
            if got == want {
                same += 1;
            } else {
                diff += 1;
                for k in ["scc_live", "folds", "fold_chain", "absorbed", "plan"] {
                    if got.get(k) != want.get(k) {
                        eprintln!("{}: {k} differs", e.path().display());
                    }
                }
            }
        }
        eprintln!("same {same} different {diff}");
        assert_eq!(diff, 0);
    }

    fn ins(op: &str, args: Vec<Operand>) -> Insn {
        Insn {
            op: op.into(),
            args,
            mods: Vec::new(),
            enc: None,
            pc: 0,
            target: None,
        }
    }

    /// Two waves; a wave-divergent guard holding `ds_append` must not be planned as a sync-free region: its
    /// exchange rounds are barriers, which inline in the guard would not be reached by every invocation.
    #[test]
    fn ds_append_guard_is_not_sync_free() {
        let v = |r| Operand::new(Kind::Vgpr { r, n: 1 });
        let s2 = |r| Operand::new(Kind::Sgpr { r, n: 2 });
        let blocks = vec![
            vec![
                ins("v_cmp_gt_u32_e32", vec![Operand::special("vcc"), Operand::new(Kind::Imm(5)), v(0)]),
                ins("s_and_saveexec_b64", vec![s2(0), Operand::special("vcc")]),
                ins("s_cbranch_execz", vec![Operand::new(Kind::Imm(2))]),
            ],
            vec![ins("ds_append", vec![v(1)]), ins("v_mov_b32_e32", vec![v(2), v(1)])],
            vec![
                ins("s_or_b64", vec![Operand::special("exec"), Operand::special("exec"), s2(0)]),
                ins("s_endpgm", vec![]),
            ],
        ];
        let raw_edges = vec![vec![2, 1], vec![2], vec![]];
        let succ = vec![vec![2, 1], vec![2], vec![]];
        let mut lanes = Analysis::default();
        for b in &blocks {
            lanes.masks.push(vec![BTreeMap::new(); b.len()]);
            lanes.writes.push(vec![false; b.len()]);
        }
        lanes.masks[0][1].insert(MaskReg::Vcc, MaskKind::Mask);
        lanes.masks[2][0].insert(MaskReg::Sgpr(0), MaskKind::Mask);
        let scc = scc_live_outs(&blocks, &succ);
        let (folds, chain, absorbed) = find_local_exec_folds(&blocks, &raw_edges, &succ, &lanes, &scc);
        assert!(!absorbed.contains(&1), "ds_append must not fold");
        let plan = plan_structured_emulation(
            &blocks, &raw_edges, &succ, &folds, &chain, &absorbed, &lanes, &scc, 128,
        );
        if let Some(p) = plan {
            assert!(!p.sync_free_blocks.contains(&1), "{:?}", p.mode);
        }
    }

    #[test]
    fn dirty_conflicts_matches_python() {
        assert!(dirty_conflicts(MEM_W, MEM_R, 0));
        assert!(!dirty_conflicts(MEM_R, MEM_R, 0));
        assert!(dirty_conflicts(LDS_R, 0, LDS_W));
        assert!(!dirty_conflicts(LDS_R | LDS_W, MEM_R, 0));
    }
}
