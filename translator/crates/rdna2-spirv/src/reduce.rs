//! Wave reductions written as a DPP/permlane tree (`WaveActiveMin` and friends as the console compiler emits them),
//! found before translation so they do not depend on the host subgroup holding every console lane.
//!
//! The idiom, with EXEC forced to every lane of the wave:
//!
//! ```text
//! s_or_saveexec_b32 s65, -1                 ; EXEC = all lanes, s65 = the lanes that were on
//! v_cndmask_b32_e64 v126, ID, v66, s65      ; a lane that was off (or was never launched) holds the identity
//! v_min_u32_dpp v126, v126, v126 quad_perm:[1,0,3,2] fi:1   ; pairs
//! v_min_u32_dpp v126, v126, v126 quad_perm:[2,3,0,1] fi:1   ; quads
//! v_min_u32_dpp v126, v126, v126 row_half_mirror fi:1       ; 8 lanes
//! v_min_u32_dpp v126, v126, v126 row_mirror fi:1            ; a 16-lane row
//! v_permlanex16_b32 v127, v126, 0, 0                        ; the other row of the 32
//! v_min_u32_e32 v126, v127, v126                            ; every lane: the 32-lane reduction
//! s_mov_b32 exec_lo, s65
//! v_readlane_b32 s64, v126, 31                              ; (wave64: and lane 63)
//! ```
//!
//! On the console every lane of the wave exists, so lane 31 always holds the result. A host subgroup can hold fewer
//! invocations (a small primitive, a partial workgroup), and a shuffle from an invocation that is not there is
//! undefined in SPIR-V (garbage on NVIDIA): loop bounds made of such a reduction run for 2^27 trips.
//!
//! What a missing invocation stands for: a console lane that was not launched (or was off before the window),
//! which the identity select gives ID. So the exact host result is the reduction over the invocations present,
//! the missing ones counting as ID. Two lowerings give it:
//!
//! * `group`: one `OpGroupNonUniform<Op>` (`Reduce`) per 32-lane half of the subgroup (each half is one wave32 wave
//!   in a pixel shader; a wave64's halves are what lanes 31 and 63 read). Used for integer operations, when ID is the
//!   operation's neutral element and the permlane temporary is read nowhere else (its exact value, the other row's
//!   reduction, is not computed).
//! * `tree`: the same tree, every fetch from a missing invocation replaced by the value of the lowest present lane
//!   of the source's aligned block (2, 4, 8, 16 or 32 lanes, the block that already holds one value after the
//!   previous step), or ID when none of the block is there. This is exact (bit for bit, floats too) because after
//!   each step every lane of a block holds the same value (the operations are commutative), and a block with no
//!   lane present is made of console lanes holding ID, whose combination is ID (`RedOp::keeps`). Every register the
//!   chain writes ends with its exact console value.
//!
//! Reads of the result with `v_readlane_b32 sD, vR, k` (k a constant) in the same block take the reduction of k's
//! half (`Role::Read`). A `v_readfirstlane_b32` needs nothing: the first running lane exists.

use crate::gen::Gen;
use crate::ir::{base_op, Insn, Kind, Operand};
use std::collections::BTreeMap;

/// The operation a reduction chain applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RedOp {
    /// `v_min_u32`.
    UMin,
    /// `v_max_u32`.
    UMax,
    /// `v_min_i32`.
    SMin,
    /// `v_max_i32`.
    SMax,
    /// `v_or_b32`.
    Or,
    /// `v_and_b32`.
    And,
    /// `v_xor_b32`.
    Xor,
    /// `v_add_nc_u32`.
    IAdd,
    /// `v_add_f32`.
    FAdd,
    /// `v_min_f32`.
    FMin,
    /// `v_max_f32`.
    FMax,
}

impl RedOp {
    /// The operation of a VOP2 opcode (`base_op`), when it is a commutative one a reduction tree may use.
    pub fn of(op: &str) -> Option<Self> {
        Some(match op {
            "v_min_u32" => Self::UMin,
            "v_max_u32" => Self::UMax,
            "v_min_i32" => Self::SMin,
            "v_max_i32" => Self::SMax,
            "v_or_b32" => Self::Or,
            "v_and_b32" => Self::And,
            "v_xor_b32" => Self::Xor,
            "v_add_nc_u32" | "v_add_u32" => Self::IAdd,
            "v_add_f32" => Self::FAdd,
            "v_min_f32" => Self::FMin,
            "v_max_f32" => Self::FMax,
            _ => return None,
        })
    }

    /// The neutral element (for FAdd -0.0, which leaves every value as it is).
    pub fn neutral(self) -> u32 {
        match self {
            Self::UMin | Self::And => u32::MAX,
            Self::UMax | Self::Or | Self::Xor | Self::IAdd => 0,
            Self::SMin => i32::MAX as u32,
            Self::SMax => i32::MIN as u32,
            Self::FAdd => 0x8000_0000,
            Self::FMin => 0x7F80_0000,
            Self::FMax => 0xFF80_0000,
        }
    }

    /// `op(id, id) == id`: a block of console lanes that all hold `id` combines to `id` again.
    pub fn keeps(self, id: u32) -> bool {
        match self {
            Self::UMin | Self::UMax | Self::SMin | Self::SMax | Self::Or | Self::And | Self::FMin | Self::FMax => true,
            Self::Xor | Self::IAdd => id == 0,
            Self::FAdd => id == 0 || id == 0x8000_0000,
        }
    }

    /// The subgroup arithmetic instruction of an integer operation.
    pub fn group_op(self) -> Option<&'static str> {
        Some(match self {
            Self::UMin => "OpGroupNonUniformUMin",
            Self::UMax => "OpGroupNonUniformUMax",
            Self::SMin => "OpGroupNonUniformSMin",
            Self::SMax => "OpGroupNonUniformSMax",
            Self::Or => "OpGroupNonUniformBitwiseOr",
            Self::And => "OpGroupNonUniformBitwiseAnd",
            Self::Xor => "OpGroupNonUniformBitwiseXor",
            Self::IAdd => "OpGroupNonUniformIAdd",
            Self::FAdd | Self::FMin | Self::FMax => return None,
        })
    }
}

/// One recognised reduction chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chain {
    /// The operation.
    pub op: RedOp,
    /// The reduced VGPR (source and result).
    pub r: u32,
    /// The permlane temporary.
    pub t: u32,
    /// What a lane that was off holds when the tree starts (the identity select's constant), if found.
    pub id: Option<u32>,
    /// One subgroup operation per half instead of the tree.
    pub group: bool,
}

impl Chain {
    /// The value a missing lane stands for: the select's constant, else the neutral element.
    pub fn fill(&self) -> u32 {
        self.id.unwrap_or_else(|| self.op.neutral())
    }
}

/// What an instruction is in a chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// DPP step `k` (0..4) of chain `c`: its sources are aligned blocks of `1 << k` lanes.
    Step(usize, u32),
    /// The `v_permlanex16_b32`: the other 16-lane row.
    Perm(usize),
    /// The final combine: every lane holds its 32-lane half's reduction.
    Comb(usize),
    /// `v_readlane_b32` of the result at a constant lane.
    Read(usize),
    /// RC_RED_CROSS=1 (wave64): `v_readlane_b32` of lane 32..63 after the cross-half combine `v_<op> vR, sX, vR`
    /// (SGPR `.1`): op(sX, the upper half's reduction).
    Cross(usize, u32),
}

/// The chains of a program and the role of each instruction in them, by (block, index).
#[derive(Clone, Debug, Default)]
pub struct Plan {
    /// The chains, in program order.
    pub chains: Vec<Chain>,
    /// (block, index) -> role.
    pub roles: BTreeMap<(usize, usize), Role>,
}

impl Plan {
    /// The role of instruction `index` of block `block`.
    pub fn role(&self, block: usize, index: usize) -> Option<Role> {
        self.roles.get(&(block, index)).copied()
    }

    /// Chains lowered with subgroup operations and with the exact tree.
    pub fn counts(&self) -> (usize, usize) {
        let g = self.chains.iter().filter(|c| c.group).count();
        (g, self.chains.len() - g)
    }
}

const STEPS: [&str; 4] = ["quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_half_mirror", "row_mirror"];

fn vgpr1(a: &Operand) -> Option<u32> {
    match a.kind {
        Kind::Vgpr { r, n: 1 } if !a.neg.unwrap_or(false) && !a.abs.unwrap_or(false) => Some(r),
        _ => None,
    }
}

/// Whether any operand of `ins` is (or covers) VGPR `r`.
fn names_vgpr(ins: &Insn, r: u32) -> bool {
    ins.args.iter().any(|a| match &a.kind {
        Kind::Vgpr { r: b, n } => (*b..b + n).contains(&r),
        Kind::Vlist(v) => v.contains(&r),
        _ => false,
    })
}

fn imm_u32(a: &Operand) -> Option<u32> {
    match a.kind {
        Kind::Imm(v) if (-(1i128 << 31)..(1i128 << 32)).contains(&v) => Some(v as u32),
        Kind::Fimm(f) => Some((f as f32).to_bits()),
        _ => None,
    }
}

/// A DPP step of a butterfly: `op_dpp vR, vR, vR <ctrl> fi:1` with full row and bank masks. Returns R.
fn dpp_step(ins: &Insn, base: &str, ctrl: &str) -> Option<u32> {
    if !ins.op.ends_with("_dpp") || ins.op.contains("_sdwa") || base_op(&ins.op) != base || ins.args.len() != 3 {
        return None;
    }
    let mut seen = false;
    for m in &ins.mods {
        let m = m.replace(' ', "");
        if m == ctrl.replace(' ', "") {
            seen = true;
        } else if m == "fi:1" || m.starts_with("bound_ctrl:") {
        } else if let Some(v) = m.strip_prefix("row_mask:").or_else(|| m.strip_prefix("bank_mask:")) {
            if !(v == "0xf" || v == "0xF" || v == "15") {
                return None;
            }
        } else {
            return None;
        }
    }
    if !seen || !ins.mods.iter().any(|m| m == "fi:1") {
        return None;
    }
    let r = vgpr1(&ins.args[0])?;
    (vgpr1(&ins.args[1]) == Some(r) && vgpr1(&ins.args[2]) == Some(r)).then_some(r)
}

/// The last EXEC write before `i` in `blk` sets every lane: `(index, saved mask register)`.
fn exec_all_before(blk: &[Insn], i: usize, wave64: bool) -> Option<(usize, Option<Operand>)> {
    let j = (0..i).rev().find(|&j| Gen::may_write_exec(&blk[j]))?;
    let ins = &blk[j];
    let op = base_op(&ins.op);
    let a = &ins.args;
    let all = |x: &Operand, wide: bool| match x.kind {
        Kind::Imm(v) => v == -1 || (!wide && v == 0xFFFF_FFFF),
        _ => false,
    };
    match op {
        "s_or_saveexec_b32" if !wave64 && a.len() == 2 && all(&a[1], false) => Some((j, Some(a[0].clone()))),
        "s_or_saveexec_b64" if a.len() == 2 && all(&a[1], true) => Some((j, Some(a[0].clone()))),
        "s_mov_b32" if !wave64 && a.len() == 2 && matches!(&a[0].kind, Kind::Special(t) if t == "exec_lo") && all(&a[1], false) => {
            Some((j, None))
        }
        "s_mov_b64" if a.len() == 2 && matches!(&a[0].kind, Kind::Special(t) if t == "exec") && all(&a[1], true) => {
            Some((j, None))
        }
        _ => None,
    }
}

/// An instruction that may stand between two members of a chain: it names neither register and leaves EXEC.
fn bystander(ins: &Insn, regs: &[u32]) -> bool {
    let op = base_op(&ins.op);
    op != "s_endpgm" && !Gen::may_write_exec(ins) && !regs.iter().any(|r| names_vgpr(ins, *r))
}

/// The identity select before step 0: `v_cndmask_b32_e64 vR, ID, vB, sX` with sX the mask the EXEC-all write saved,
/// after that write, and nothing writing sX in between.
fn identity(blk: &[Insn], exec_at: usize, saved: &Option<Operand>, step0: usize, r: u32) -> Option<u32> {
    let saved = saved.as_ref()?;
    let j = (exec_at + 1..step0).rev().find(|&j| names_vgpr(&blk[j], r))?;
    let ins = &blk[j];
    if base_op(&ins.op) != "v_cndmask_b32" || ins.args.len() != 4 || vgpr1(&ins.args[0]) != Some(r) {
        return None;
    }
    if !ins.mods.is_empty() {
        return None;
    }
    let id = imm_u32(&ins.args[1])?;
    let Kind::Sgpr { r: s, n } = saved.kind else { return None };
    // A wave64 VOP3 mask operand is the pair, printed as its first register.
    if !matches!(ins.args[3].kind, Kind::Sgpr { r: m, .. } if m == s) {
        return None;
    }
    let touched = (exec_at + 1..j).any(|k| {
        blk[k].args.first().is_some_and(|d| matches!(d.kind, Kind::Sgpr { r: a, n: m } if a < s + n && s < a + m))
    });
    (!touched).then_some(id)
}

/// Finds the chains of one block.
fn block_chains(blk: &[Insn], b: usize, wave64: bool, plan: &mut Plan) {
    let mut i = 0;
    while i < blk.len() {
        let base = base_op(&blk[i].op);
        let Some(op) = RedOp::of(base) else {
            i += 1;
            continue;
        };
        let Some(r) = dpp_step(&blk[i], base, STEPS[0]) else {
            i += 1;
            continue;
        };
        let Some((exec_at, saved)) = exec_all_before(blk, i, wave64) else {
            i += 1;
            continue;
        };
        // Steps 1..3.
        let mut at = vec![i];
        let mut j = i + 1;
        while at.len() < 4 && j < blk.len() {
            if dpp_step(&blk[j], base, STEPS[at.len()]) == Some(r) {
                at.push(j);
            } else if !bystander(&blk[j], &[r]) {
                break;
            }
            j += 1;
        }
        if at.len() < 4 {
            i += 1;
            continue;
        }
        // The permlane.
        let mut perm = None;
        while j < blk.len() {
            let ins = &blk[j];
            if base_op(&ins.op) == "v_permlanex16_b32" && ins.args.len() == 4 && vgpr1(&ins.args[1]) == Some(r) {
                if let Some(t) = vgpr1(&ins.args[0]).filter(|t| *t != r) {
                    perm = Some((j, t));
                }
                break;
            }
            if !bystander(ins, &[r]) {
                break;
            }
            j += 1;
        }
        let Some((pj, t)) = perm else {
            i += 1;
            continue;
        };
        // The combine.
        let mut comb = None;
        j = pj + 1;
        while j < blk.len() {
            let ins = &blk[j];
            if names_vgpr(ins, r) || names_vgpr(ins, t) {
                let a = &ins.args;
                let plain = !ins.op.ends_with("_dpp") && !ins.op.ends_with("_sdwa") && ins.mods.is_empty();
                if plain && base_op(&ins.op) == base && a.len() == 3 && vgpr1(&a[0]) == Some(r) {
                    let (x, y) = (vgpr1(&a[1]), vgpr1(&a[2]));
                    if (x, y) == (Some(t), Some(r)) || (x, y) == (Some(r), Some(t)) {
                        comb = Some(j);
                    }
                }
                break;
            }
            if Gen::may_write_exec(ins) || base_op(&ins.op) == "s_endpgm" {
                break;
            }
            j += 1;
        }
        let Some(cj) = comb else {
            i += 1;
            continue;
        };
        let id = identity(blk, exec_at, &saved, i, r).filter(|v| op.keeps(*v));
        let c = plan.chains.len();
        plan.chains.push(Chain { op, r, t, id, group: false });
        for (k, &s) in at.iter().enumerate() {
            plan.roles.insert((b, s), Role::Step(c, k as u32));
        }
        plan.roles.insert((b, pj), Role::Perm(c));
        plan.roles.insert((b, cj), Role::Comb(c));
        // Reads of the result at a constant lane, until something else writes R.
        // RC_RED_CROSS=1 (`cross_enabled`): the SGPRs reads of a lower-half lane wrote, whether EXEC may have changed
        // since the combine, and the SGPR of the cross-half combine once it ran.
        let cross_on = wave64 && cross_enabled() && op.group_op().is_some();
        let (mut lo_reads, mut exec_moved, mut cross): (Vec<u32>, bool, Option<u32>) = (Vec::new(), false, None);
        for (k, ins) in blk.iter().enumerate().skip(cj + 1) {
            let op = base_op(&ins.op);
            if op == "v_readlane_b32" && ins.args.len() == 3 && vgpr1(&ins.args[1]) == Some(r) {
                if let Some(lane) = imm_u32(&ins.args[2]) {
                    match cross {
                        Some(sx) if lane & 63 >= 32 => {
                            plan.roles.insert((b, k), Role::Cross(c, sx));
                        }
                        // A lower lane after the cross combine exists: the plain shuffle reads it.
                        Some(_) => {}
                        None => {
                            plan.roles.insert((b, k), Role::Read(c));
                            if let (true, Kind::Sgpr { r: s, n: 1 }) = (lane & 63 < 32, &ins.args[0].kind) {
                                let s = *s;
                                lo_reads.push(s);
                            }
                        }
                    }
                }
                continue;
            }
            if cross_on {
                if Gen::may_write_exec(ins) {
                    exec_moved = true;
                }
                // An SGPR write ends what it held: a lower-half read's value, or the cross combine's operand.
                if let Some(Kind::Sgpr { r: a, n }) = ins.args.first().map(|d| &d.kind) {
                    let (a, n) = (*a, *n);
                    lo_reads.retain(|s| !(a..a + n).contains(s));
                    if cross.is_some_and(|s| (a..a + n).contains(&s)) {
                        cross = None;
                    }
                }
                if cross.is_none() && !exec_moved {
                    if let Some(sx) = cross_comb(ins, base, r, &lo_reads) {
                        cross = Some(sx);
                        continue;
                    }
                }
            }
            let writes_r = ins.args.first().is_some_and(|d| matches!(d.kind, Kind::Vgpr { r: a, n } if (a..a + n).contains(&r)));
            let store = op.starts_with("buffer_store")
                || op.starts_with("global_store")
                || op.starts_with("image_store")
                || op.starts_with("ds_write")
                || op.starts_with("scratch_store")
                || op == "exp";
            if (writes_r && !store) || op == "v_writelane_b32" && vgpr1(&ins.args[0]) == Some(r) || op.starts_with("v_movrel") || op.starts_with("v_swap") {
                break;
            }
        }
        i = cj + 1;
    }
}

/// PL6 (Q3) RC_X_RED=1: the integer chains that take the group lowering (`Chain::group`) also under the wave64
/// exchange emulation: one exchange of the chain's input and each half's reduction from the 64 slots, instead of one
/// exchange round per DPP step, permlane and readlane. Exact: integer min/max/and/or/xor/add do not depend on the
/// order. Unset: no module changes.
pub fn x_red_enabled() -> bool {
    pl6_env::var_os("RC_X_RED").is_some_and(|v| v == "1")
}

/// RC_RED_CROSS=1: a wave64 integer chain's cross-half combine and the reads after it (`Role::Cross`). Unset: no
/// module changes.
pub fn cross_enabled() -> bool {
    pl6_env::var_os("RC_RED_CROSS").is_some_and(|v| v == "1")
}

/// `v_<op> vR, sX, vR` (or `vR, vR, sX`): plain, the chain's own operation, sX an SGPR that a read of a lower-half
/// lane of R wrote, EXEC still all lanes. Every lane then holds op(lower half, its own half), so lanes 32..63 hold
/// the wave's reduction (lib_ps_09457's light-list waterfall: readlane 0, v_min_u32 v54, s11, v54, readlane 63).
/// Returns sX.
fn cross_comb(ins: &Insn, base: &str, r: u32, lo_reads: &[u32]) -> Option<u32> {
    let plain = !ins.op.ends_with("_dpp") && !ins.op.ends_with("_sdwa") && ins.mods.is_empty();
    if !plain || base_op(&ins.op) != base || ins.args.len() != 3 || vgpr1(&ins.args[0]) != Some(r) {
        return None;
    }
    let sgpr = |a: &Operand| match a.kind {
        Kind::Sgpr { r: s, n: 1 } if lo_reads.contains(&s) => Some(s),
        _ => None,
    };
    let (a, b) = (&ins.args[1], &ins.args[2]);
    match (sgpr(a), sgpr(b)) {
        (Some(s), None) if vgpr1(b) == Some(r) => Some(s),
        (None, Some(s)) if vgpr1(a) == Some(r) => Some(s),
        _ => None,
    }
}

/// No path from chain `c`'s combine reads its temporary before a chain's permlane rewrites it.
fn temp_dead(blocks: &[&[Insn]], succ: &[Vec<usize>], plan: &Plan, c: usize) -> bool {
    let t = plan.chains[c].t;
    let Some((&(b0, i0), _)) = plan.roles.iter().find(|(_, r)| **r == Role::Comb(c)) else {
        return false;
    };
    // Scans block b from index i: Some(true) = rewritten, Some(false) = named, None = falls through.
    let scan = |b: usize, i: usize| -> Option<bool> {
        for (k, ins) in blocks[b].iter().enumerate().skip(i) {
            match plan.role(b, k) {
                Some(Role::Perm(o)) if plan.chains[o].t == t => return Some(true),
                Some(Role::Comb(o)) if plan.chains[o].t == t => continue,
                _ => {}
            }
            if names_vgpr(ins, t) {
                return Some(false);
            }
        }
        None
    };
    let mut seen = std::collections::BTreeSet::new();
    let mut work = Vec::new();
    match scan(b0, i0 + 1) {
        Some(x) => return x,
        None => work.extend(succ.get(b0).into_iter().flatten().copied()),
    }
    while let Some(b) = work.pop() {
        if b >= blocks.len() || !seen.insert(b) {
            continue;
        }
        match scan(b, 0) {
            Some(true) => {}
            Some(false) => return false,
            None => work.extend(succ[b].iter().copied()),
        }
    }
    true
}

/// The reduction chains of a program (`blocks` as the translator splits it).
pub fn plan(blocks: &[&[Insn]], succ: &[Vec<usize>], wave64: bool) -> Plan {
    let mut plan = Plan::default();
    for (b, blk) in blocks.iter().enumerate() {
        block_chains(blk, b, wave64, &mut plan);
    }
    // The group lowering leaves the permlane temporary unwritten: only where no path from the chain reaches an
    // instruction naming it before another chain's permlane writes it again (in every lane: EXEC is all there).
    let dead: Vec<bool> = (0..plan.chains.len()).map(|c| temp_dead(blocks, succ, &plan, c)).collect();
    for (c, chain) in plan.chains.iter_mut().enumerate() {
        chain.group = chain.op.group_op().is_some() && chain.id == Some(chain.op.neutral()) && dead[c];
    }
    plan
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::ir::parse_line;

    pub(crate) fn lines(src: &[&str]) -> Vec<Insn> {
        src.iter()
            .enumerate()
            .map(|(k, l)| {
                let mut i = parse_line(&format!("\t{l}")).expect("instruction");
                i.pc = 4 * k;
                i
            })
            .collect()
    }

    /// Tests that set RC_RED_CROSS / RC_X_RED hold this (the harness runs tests on several threads).
    pub(crate) static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub(crate) const MIN_CHAIN: [&str; 12] = [
        "s_or_saveexec_b32 s65, -1",
        "v_cndmask_b32_e64 v126, -1, v66, s65",
        "v_min_u32_dpp v126, v126, v126 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf fi:1",
        "v_min_u32_dpp v126, v126, v126 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf fi:1",
        "v_min_u32_dpp v126, v126, v126 row_half_mirror row_mask:0xf bank_mask:0xf fi:1",
        "v_min_u32_dpp v126, v126, v126 row_mirror row_mask:0xf bank_mask:0xf fi:1",
        "v_permlanex16_b32 v127, v126, 0, 0",
        "v_min_u32_e32 v126, v127, v126",
        "s_mov_b32 exec_lo, s65",
        "s_or_saveexec_b32 s68, -1",
        "v_readlane_b32 s64, v126, 31",
        "s_lshr_b32 s69, s64, 5",
    ];

    #[test]
    fn the_console_min_reduction_is_one_chain_with_its_identity_and_read() {
        let p = lines(&MIN_CHAIN);
        let plan = plan(&[&p], &[vec![]], false);
        assert_eq!(
            plan.chains,
            [Chain { op: RedOp::UMin, r: 126, t: 127, id: Some(u32::MAX), group: true }]
        );
        let roles: Vec<_> = plan.roles.iter().map(|(k, v)| (k.1, *v)).collect();
        assert_eq!(
            roles,
            [
                (2, Role::Step(0, 0)),
                (3, Role::Step(0, 1)),
                (4, Role::Step(0, 2)),
                (5, Role::Step(0, 3)),
                (6, Role::Perm(0)),
                (7, Role::Comb(0)),
                (10, Role::Read(0))
            ]
        );
    }

    #[test]
    fn a_temporary_used_before_the_chain_only_is_dead_after_it() {
        let mut src = vec!["v_lshrrev_b64 v[126:127], 0, v[8:9]", "v_mov_b32_e32 v3, v127"];
        src.extend(MIN_CHAIN);
        assert!(plan(&[&lines(&src)], &[vec![]], false).chains[0].group);
    }

    #[test]
    fn two_chains_sharing_their_temporary_both_take_the_group_operation() {
        let mut src = MIN_CHAIN.to_vec();
        let max: Vec<String> = MIN_CHAIN[1..8].iter().map(|l| l.replace("min_u32", "max_u32").replace("-1, v66", "0, v67").replace("s65", "s68")).collect();
        src.extend(max.iter().map(String::as_str));
        let plan = plan(&[&lines(&src)], &[vec![]], false);
        assert_eq!(plan.chains.len(), 2);
        assert!(plan.chains.iter().all(|c| c.group), "{:?}", plan.chains);
    }

    #[test]
    fn a_temporary_read_elsewhere_or_a_float_sum_keeps_the_exact_tree() {
        let mut src = MIN_CHAIN.to_vec();
        src.push("v_mov_b32_e32 v3, v127");
        let p = lines(&src);
        assert!(!plan(&[&p], &[vec![]], false).chains[0].group);
        let f: Vec<String> = MIN_CHAIN.iter().map(|l| l.replace("min_u32", "add_f32").replace("-1, v66", "0, v66")).collect();
        let p = lines(&f.iter().map(String::as_str).collect::<Vec<_>>());
        let c = &plan(&[&p], &[vec![]], false).chains[0];
        assert_eq!((c.op, c.id, c.group), (RedOp::FAdd, Some(0), false));
    }

    #[test]
    fn no_chain_without_exec_forced_on_or_with_a_broken_step() {
        let mut src = MIN_CHAIN.to_vec();
        src[0] = "s_and_saveexec_b32 s65, s3";
        assert!(plan(&[&lines(&src)], &[vec![]], false).chains.is_empty());
        let mut src = MIN_CHAIN.to_vec();
        src[4] = "v_min_u32_dpp v126, v126, v126 row_half_mirror row_mask:0x5 bank_mask:0xf fi:1";
        assert!(plan(&[&lines(&src)], &[vec![]], false).chains.is_empty());
        let mut src = MIN_CHAIN.to_vec();
        src.insert(4, "v_add_nc_u32_e32 v126, 1, v126");
        assert!(plan(&[&lines(&src)], &[vec![]], false).chains.is_empty());
    }

    #[test]
    fn an_unknown_identity_takes_the_neutral_element_and_the_tree() {
        let mut src = MIN_CHAIN.to_vec();
        src[1] = "v_mov_b32_e32 v126, v66";
        let plan = plan(&[&lines(&src)], &[vec![]], false);
        assert_eq!(plan.chains[0].id, None);
        assert_eq!(plan.chains[0].fill(), u32::MAX);
        assert!(!plan.chains[0].group);
    }

    #[test]
    fn a_wave64_reduction_reads_both_halves() {
        let src = [
            "s_or_saveexec_b64 s[12:13], -1",
            "v_cndmask_b32_e64 v22, 0, v0, s[12:13]",
            "v_or_b32_dpp v22, v22, v22 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf fi:1",
            "s_mov_b32 s40, 7",
            "v_or_b32_dpp v22, v22, v22 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf fi:1",
            "v_or_b32_dpp v22, v22, v22 row_half_mirror row_mask:0xf bank_mask:0xf fi:1",
            "v_or_b32_dpp v22, v22, v22 row_mirror row_mask:0xf bank_mask:0xf fi:1",
            "v_permlanex16_b32 v23, v22, 0, 0",
            "v_or_b32_e32 v22, v23, v22",
            "v_readlane_b32 s4, v22, 31",
            "s_mov_b64 exec, s[12:13]",
            "v_readlane_b32 s5, v22, 63",
            "s_or_b32 s4, s4, s5",
        ];
        let plan = plan(&[&lines(&src)], &[vec![]], true);
        assert_eq!(plan.chains[0].id, Some(0));
        let mut one = src.to_vec();
        one[1] = "v_cndmask_b32_e64 v22, 0, v0, s12";
        assert_eq!(super::plan(&[&lines(&one)], &[vec![]], true).chains[0].id, Some(0));
        assert!(plan.chains[0].group);
        assert_eq!(plan.role(0, 9), Some(Role::Read(0)));
        assert_eq!(plan.role(0, 11), Some(Role::Read(0)));
        assert_eq!(plan.role(0, 3), None);
    }
}
