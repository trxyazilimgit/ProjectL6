//! `v_readlane_b32` / `v_writelane_b32` (ports of those `Gen._insn` branches of `tools/rdna2spirv.py`), and the
//! wave64 graphics emulation for devices whose subgroups are narrower than 64 lanes (a Rust-only option).
//!
//! # Wave64 graphics emulation (`Wave64Gfx`)
//!
//! A vertex or pixel shader's subgroups are formed by the host and cannot exchange data with each other, so the
//! 64-lane wave of a wave64 program cannot be rebuilt from two 32-lane subgroups. What *can* be made exact is the
//! execution in which the wave is one subgroup and its lanes at or past the subgroup size were never launched: a
//! partially filled wave64, which AMD hardware launches too (the last wave of a draw, a primitive batch flush). In
//! that execution the lanes of the subgroup are lanes 0..size-1 of the wave, every lane mask's high bits are 0,
//! lane counts, ranks and first lanes are those of the launched lanes, and quads stay whole (derivatives are
//! unaffected). The translation already computes all of that from per-lane mask bits and subgroup reductions. Two
//! things it did not: a read of a lane that does not exist (a shuffle index past the subgroup is undefined in
//! SPIR-V and returns garbage on NVIDIA), and a `v_writelane_b32` into such a lane, which hardware keeps in the
//! inactive lane's VGPR — the SGPR spill idiom, where the compiler parks scalars in lanes 32..63 and reads them
//! back with `v_readlane_b32`. With the emulation:
//!
//! * a lane index `l` (masked to 0..63) that is an invocation of the subgroup (its bit of a ballot of all
//!   invocations) is a shuffle as before;
//! * otherwise (past the subgroup size, or a lane a partial subgroup leaves empty), `v_writelane_b32` stores the (wave-uniform) scalar in a per-VGPR array of 64 words that
//!   stands in for the unlaunched lanes, and `v_readlane_b32` reads it back (0 where nothing was written: an
//!   unlaunched lane's register is undefined on hardware, so any value is one hardware can give).
//!
//! The writes are uniform because `v_writelane_b32` takes an SGPR or constant and runs once per wave (outside any
//! EXEC-masked run), so every invocation of the subgroup keeps the same copy of the array.

use super::{File, Gen, Unsupported};
use crate::ir::{Insn, Kind, Operand};
use crate::lane_masks::{lane_slot, MaskReg};
use std::collections::BTreeSet;

/// State of the wave64 graphics emulation (see the module docs).
#[derive(Clone, Debug, Default)]
pub struct Wave64Gfx {
    /// The emulation is on for this program (wave64 VS/PS with the option set).
    pub enabled: bool,
    /// VGPRs some `v_writelane_b32` writes: each gets `%w64u_v<r>`, its unlaunched lanes.
    pub upper: BTreeSet<u32>,
}

impl Wave64Gfx {
    /// Sets the emulation up for a program (the VGPRs written by `v_writelane_b32`).
    pub fn new(insns: &[Insn]) -> Self {
        let upper = insns
            .iter()
            .filter(|i| crate::ir::base_op(&i.op) == "v_writelane_b32")
            .filter_map(|i| i.args.first().and_then(Operand::reg))
            .collect();
        Self {
            enabled: true,
            upper,
        }
    }
}

impl Gen {
    fn lane_mask_bits(&self) -> u32 {
        if self.wave64 {
            63
        } else {
            31
        }
    }

    /// `%bool` lane `m` is an invocation of this subgroup: its bit of a ballot of every invocation (a lane past
    /// the subgroup size, or one the host left empty in a partial subgroup, is not).
    fn lane_exists(&mut self, m: &str) -> String {
        self.uses_subgroup = true;
        self.uses_ballot = true;
        let [bal, wi, w, sh, shr, bit] = std::array::from_fn(|_| self.tmp());
        let c3 = self.cu(3);
        self.emit(format!(
            "{bal} = OpGroupNonUniformBallot %v4uint_bal {c3} %true"
        ));
        let c5 = self.cu(5);
        self.emit(format!("{wi} = OpShiftRightLogical %uint {m} {c5}"));
        self.emit(format!("{w} = OpVectorExtractDynamic %uint {bal} {wi}"));
        let c31 = self.cu(31);
        self.emit(format!("{sh} = OpBitwiseAnd %uint {m} {c31}"));
        self.emit(format!("{shr} = OpShiftRightLogical %uint {w} {sh}"));
        let c1 = self.cu(1);
        self.emit(format!("{bit} = OpBitwiseAnd %uint {shr} {c1}"));
        self.tmp_bool_nz(&bit)
    }

    /// `r` = `v` of wave lane `m` (`g_shuffle`); under the wave64 graphics emulation a lane past the subgroup
    /// reads VGPR `reg`'s unlaunched-lane copy, or 0.
    pub(super) fn shuffle_lane(&mut self, v: &str, m: &str, reg: Option<u32>) -> String {
        if !self.ps.w64.enabled {
            let src = self.wave_source_lane(m);
            let r = self.tmp();
            self.emit(format!(
                "{r} = OpGroupNonUniformShuffle %uint %c3 {v} {src}"
            ));
            return r;
        }
        let inside = self.lane_exists(m);
        let [idx, sh, r] = std::array::from_fn(|_| self.tmp());
        let z = self.cu(0);
        self.emit(format!("{idx} = OpSelect %uint {inside} {m} {z}"));
        self.emit(format!(
            "{sh} = OpGroupNonUniformShuffle %uint %c3 {v} {idx}"
        ));
        let up = match reg.filter(|r| self.ps.w64.upper.contains(r)) {
            Some(rg) => {
                let (p, u) = (self.tmp(), self.tmp());
                self.emit(format!(
                    "{p} = OpAccessChain %_ptr_Function_uint %w64u_v{rg} {m}"
                ));
                self.emit(format!("{u} = OpLoad %uint {p}"));
                u
            }
            None => z,
        };
        self.emit(format!("{r} = OpSelect %uint {inside} {sh} {up}"));
        r
    }

    /// `v_readlane_b32`: sD = vS[lane].
    pub(super) fn readlane(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let slot = lane_slot(&a[1], &a[2]);
        if let Some(MaskReg::Lane(vr, l)) = slot {
            if self.cur_masks.contains_key(&MaskReg::Lane(vr, l)) {
                // A lane mask parked by v_writelane: this lane's bit comes back from its slot.
                let s = *self
                    .parked
                    .get(&(vr, l))
                    .ok_or_else(|| Unsupported("parked mask slot".into()))?;
                let v = self.load_reg(File::Sgpr, s);
                return self.dst(&a[0], &v);
            }
        }
        if let Some(MaskReg::Lane(v, l)) = slot {
            if (self.x.on || self.ll.ms || self.w32_flow) && self.w64_flow_reads.contains(&self.x.pos) {
                // PL6 (Y2): only data writes reach this read; the parked SGPR holds the slot (`flow_spill_reads`).
                let p = self.parked[&(v, l)];
                let r = self.load_reg(File::Sgpr, p);
                return self.dst(&a[0], &r);
            }
            if self.w64_spills.contains(&(v, l)) {
                // An SGPR spill (`w64_spills::scalar_spills`): per-wave state, kept in its spare SGPR slot, so it
                // does not depend on which lanes the host subgroup holds.
                let p = self.parked[&(v, l)];
                let r = self.load_reg(File::Sgpr, p);
                return self.dst(&a[0], &r);
            }
        }
        if self.ll.ms && self.ll.level3 {
            // PL6 (Y2) RC_MS_LANE_LOCAL=3: a readlane of data: the parked SGPR where v_writelane keeps the slot,
            // else the lane's own value.
            let pc = self.ll_pc();
            if let Some(MaskReg::Lane(v, l)) = slot {
                if let Some(&p) = self.parked.get(&(v, l)) {
                    self.ll.assume.push(format!("readlane-parked@{pc:#x}"));
                    let r = self.load_reg(File::Sgpr, p);
                    return self.dst(&a[0], &r);
                }
            }
            self.ll.assume.push(format!("readlane-own@{pc:#x}"));
            let v = self.src_u(&a[1])?;
            return self.dst(&a[0], &v);
        }
        // A wave64 VS/GS VGPR that no vector op other than v_writelane/v_readlane names never joins wave64_halves'
        // uniform set, so Python shuffles its v_readlane (`w64_spills::never_uniform`, rc-vsms).
        let never_uniform = matches!(self.stage.as_str(), "vs" | "gs")
            && matches!(a[1].kind, Kind::Vgpr { r, .. } if self.w64_never_uniform.contains(&r));
        if self.wave64
            && !self.ps.w64.enabled
            && !never_uniform
            && matches!(self.stage.as_str(), "vs" | "ps" | "gs")
        {
            return Err(Unsupported(
                "rust: wave64 graphics readlane (wave64_halves)".into(),
            ));
        }
        self.uses_subgroup = true;
        let v = self.src_u(&a[1])?;
        let ln = self.src_u(&a[2])?;
        let m = self.tmp();
        let r = if self.ps.w64.enabled {
            None
        } else {
            Some(self.tmp())
        };
        let k = self.cu(self.lane_mask_bits());
        self.emit(format!("{m} = OpBitwiseAnd %uint {ln} {k}"));
        if self.ps.w64.enabled && pl6_env::var_os("RC_HI_LANE_REPORT").is_some() {
            // PL6 (Q3) RC_HI_LANE_REPORT=1: a readlane the graphics emulation serves from the subgroup or 0 (no
            // reduction role, no spill slot): a constant lane 32..63, or a lane from a register. Report only.
            let lane = match &a[2].kind {
                Kind::Imm(l) => Some(*l & 63),
                _ => None,
            };
            let upper = a[1].reg().is_some_and(|r| self.ps.w64.upper.contains(&r));
            if lane.is_none_or(|l| l >= 32) {
                eprintln!(
                    "hi_lane_read {:08x} at {:?} lane {} upper {}",
                    self.module_id,
                    self.cur_insn,
                    lane.map_or("reg".to_string(), |l| l.to_string()),
                    upper
                );
            }
        }
        let res = match r {
            Some(_) if self.red_guards() => {
                // Lane m may not be an invocation of this subgroup (a partial subgroup): the reading lane's own
                // value then, never an undefined one (`gen::reduce`).
                self.red_guarded += 1;
                let phys = self.wave_source_lane(&m);
                self.red_fetch(&v, &phys, 1, &v)
            }
            Some(r) => {
                self.g_shuffle(&r, &v, &m);
                r
            }
            None => self.shuffle_lane(&v, &m, a[1].reg()),
        };
        self.dst(&a[0], &res)
    }

    /// `v_writelane_b32`: vD[lane] = sS, independent of EXEC.
    pub(super) fn writelane(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let Kind::Vgpr { r: dreg, .. } = a[0].kind else {
            return Err(Unsupported("v_writelane_b32 destination".into()));
        };
        let slot = lane_slot(&a[0], &a[2]);
        if let Some(MaskReg::Lane(v, l)) = slot {
            if self.w64_spills.contains(&(v, l)) {
                let p = self.parked[&(v, l)];
                let x = self.src_u(&a[1])?;
                self.store_reg(File::Sgpr, p, &x);
                return Ok(());
            }
        }
        if self.wave64 && !self.ps.w64.enabled && matches!(self.stage.as_str(), "vs" | "ps" | "gs")
        {
            return Err(Unsupported(
                "rust: wave64 graphics writelane (wave64_halves)".into(),
            ));
        }
        self.uses_subgroup = true;
        let val = self.src_u(&a[1])?;
        let ln = self.src_u(&a[2])?;
        if let Some(MaskReg::Lane(vr, l)) = slot {
            if let Some(&s) = self.parked.get(&(vr, l)) {
                self.store_reg(File::Sgpr, s, &val);
            }
        }
        let [me, m, eq, old, r] = std::array::from_fn(|_| self.tmp());
        if self.stage == "cs" || self.stage == "ms" || (self.stage == "ps" && !self.wave64) {
            let wl = self.wave_lane()?;
            self.emit(format!("{me} = OpCopyObject %uint {wl}"));
        } else {
            self.emit(format!("{me} = OpLoad %uint %sg_lane"));
        }
        let k = self.cu(self.lane_mask_bits());
        self.emit(format!("{m} = OpBitwiseAnd %uint {ln} {k}"));
        self.emit(format!("{eq} = OpIEqual %bool {me} {m}"));
        let p = self.reg_ptr(File::Vgpr, dreg);
        self.emit(format!("{old} = OpLoad %uint {p}"));
        self.emit(format!("{r} = OpSelect %uint {eq} {val} {old}"));
        self.emit(format!("OpStore {p} {r}"));
        if self.ps.w64.enabled {
            // The unlaunched lanes' copy: read only for a lane past the subgroup, so it can always be written.
            let q = self.tmp();
            self.emit(format!(
                "{q} = OpAccessChain %_ptr_Function_uint %w64u_v{dreg} {m}"
            ));
            self.emit(format!("OpStore {q} {val}"));
        }
        Ok(())
    }
}

impl Gen {
    /// `r` = the lane subgroup shuffles index (`sub_lane`): the wave lane of a wave32 fragment, else the subgroup
    /// lane.
    pub(super) fn sub_lane(&mut self, r: &str) -> Result<(), Unsupported> {
        if self.x.on || (self.stage == "ps" && !self.wave64) {
            let wl = self.wave_lane()?;
            self.emit(format!("{r} = OpCopyObject %uint {wl}"));
        } else {
            self.emit(format!("{r} = OpLoad %uint %sg_lane"));
        }
        Ok(())
    }

    /// `v_permlane16_b32` / `v_permlanex16_b32`: lane l reads lane sel[l & 15] of its own (plain) or the other
    /// (x16) 16-lane half of its 32-lane row. op_sel:[FI, BOUND_CTRL] decide what an EXEC-off source gives. The
    /// source lane stays in the reader's 32-lane row, so in the subgroup under the wave64 graphics emulation too.
    pub(super) fn permlane16(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        self.uses_subgroup = true;
        let v = self.src_u(&a[1])?;
        let s1 = self.src_u(&a[2])?;
        let s2 = self.src_u(&a[3])?;
        let [lane, within, hi8, sh, nib1, nib2, nib, row, src] =
            std::array::from_fn(|_| self.tmp());
        self.sub_lane(&lane)?;
        let c15 = self.cu(15);
        self.emit(format!("{within} = OpBitwiseAnd %uint {lane} {c15}"));
        let c8 = self.cu(8);
        self.emit(format!("{hi8} = OpUGreaterThanEqual %bool {within} {c8}"));
        let w7 = self.tmp();
        let c7 = self.cu(7);
        self.emit(format!("{w7} = OpBitwiseAnd %uint {within} {c7}"));
        let c4 = self.cu(4);
        self.emit(format!("{sh} = OpIMul %uint {w7} {c4}"));
        self.emit(format!("{nib1} = OpBitFieldUExtract %uint {s1} {sh} {c4}"));
        self.emit(format!("{nib2} = OpBitFieldUExtract %uint {s2} {sh} {c4}"));
        self.emit(format!("{nib} = OpSelect %uint {hi8} {nib2} {nib1}"));
        let half = self.tmp();
        let cm = self.cu(0xFFFF_FFF0);
        self.emit(format!("{half} = OpBitwiseAnd %uint {lane} {cm}"));
        if op == "v_permlanex16_b32" {
            let c16 = self.cu(16);
            self.emit(format!("{row} = OpBitwiseXor %uint {half} {c16}"));
        } else {
            self.emit(format!("{row} = OpCopyObject %uint {half}"));
        }
        self.emit(format!("{src} = OpBitwiseOr %uint {row} {nib}"));
        let (sel, _) = super::valu::opsel_bits(mods, 2);
        let (fi, bc) = (sel[0] != 0, sel[1] != 0);
        let Kind::Vgpr { r: dreg, .. } = a[0].kind else {
            return Err(Unsupported(format!("{op} destination")));
        };
        if fi {
            let r = self.tmp();
            self.g_shuffle(&r, &v, &src);
            return self.dst(&a[0], &r);
        }
        if self.x.on {
            let r = self.tmp();
            self.g_shuffle(&r, &v, &src);
            let [sa, ok, r2] = std::array::from_fn(|_| self.tmp());
            let act_b = self.active_b();
            let (c1, c0) = (self.cu(1), self.cu(0));
            self.emit(format!("{sa} = OpSelect %uint {act_b} {c1} {c0}"));
            let act = self.tmp();
            self.g_shuffle(&act, &sa, &src);
            let c0 = self.cu(0);
            self.emit(format!("{ok} = OpINotEqual %bool {act} {c0}"));
            if bc {
                self.emit(format!("{r2} = OpSelect %uint {ok} {r} {c0}"));
            } else {
                let (ptr, old) = (self.tmp(), self.tmp());
                let cr = self.cu(dreg);
                self.emit(format!("{ptr} = OpAccessChain %_ptr_Function_uint %vgpr {cr}"));
                self.emit(format!("{old} = OpLoad %uint {ptr}"));
                self.emit(format!("{r2} = OpSelect %uint {ok} {r} {old}"));
            }
            return self.dst(&a[0], &r2);
        }
        let [sa, ballot, present, safe_src, r, act, got, ok, mask] =
            std::array::from_fn(|_| self.tmp());
        let act_b = self.active_b();
        let (c1, c0) = (self.cu(1), self.cu(0));
        self.emit(format!("{sa} = OpSelect %uint {act_b} {c1} {c0}"));
        let physical = self.wave_source_lane(&src);
        self.emit(format!(
            "{ballot} = OpGroupNonUniformBallot %v4uint_bal %c3 %true"
        ));
        self.emit(format!(
            "{present} = OpGroupNonUniformBallotBitExtract %bool %c3 {ballot} {physical}"
        ));
        self.emit(format!(
            "{safe_src} = OpSelect %uint {present} {src} {lane}"
        ));
        let s = self.wave_source_lane(&safe_src);
        self.emit(format!("{r} = OpGroupNonUniformShuffle %uint %c3 {v} {s}"));
        let s = self.wave_source_lane(&safe_src);
        self.emit(format!(
            "{act} = OpGroupNonUniformShuffle %uint %c3 {sa} {s}"
        ));
        let z = self.cu(0);
        self.emit(format!("{got} = OpINotEqual %bool {act} {z}"));
        self.emit(format!("{ok} = OpLogicalAnd %bool {present} {got}"));
        self.uses_ballot = true;
        let all = self.cu(0xFFFF_FFFF);
        self.emit(format!("{mask} = OpSelect %uint {ok} {all} {z}"));
        let r2 = if bc {
            let r2 = self.tmp();
            self.emit(format!("{r2} = OpBitwiseAnd %uint {r} {mask}"));
            r2
        } else {
            let [ptr, old, keep, newv, oldv, r2] = std::array::from_fn(|_| self.tmp());
            let cr = self.cu(dreg);
            self.emit(format!(
                "{ptr} = OpAccessChain %_ptr_Function_uint %vgpr {cr}"
            ));
            self.emit(format!("{old} = OpLoad %uint {ptr}"));
            self.emit(format!("{keep} = OpNot %uint {mask}"));
            self.emit(format!("{newv} = OpBitwiseAnd %uint {r} {mask}"));
            self.emit(format!("{oldv} = OpBitwiseAnd %uint {old} {keep}"));
            self.emit(format!("{r2} = OpBitwiseOr %uint {newv} {oldv}"));
            r2
        };
        self.dst_with(&a[0], &r2, true)
    }
}

/// Types of the emulation's unlaunched-lane arrays (`assemble`).
pub fn w64_types(g: &mut Gen, types: &mut Vec<String>) {
    if !g.ps.w64.upper.is_empty() {
        let c64 = g.cu(64);
        types.push(format!("%w64u_arr = OpTypeArray %uint {c64}"));
        types.push("%_ptr_Function_w64u = OpTypePointer Function %w64u_arr".into());
        types.push("%null_w64u = OpConstantNull %w64u_arr".into());
    }
}

/// The entry block's unlaunched-lane arrays.
pub fn w64_vars(g: &Gen, fn_: &mut Vec<String>) {
    for r in &g.ps.w64.upper {
        fn_.push(format!(
            "%w64u_v{r} = OpVariable %_ptr_Function_w64u Function %null_w64u"
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::operand;

    fn w64_ps(upper: &[u32]) -> Gen {
        let mut g = Gen::new("ps", true, true);
        g.wave64 = true;
        g.ps.w64 = Wave64Gfx {
            enabled: true,
            upper: upper.iter().copied().collect(),
        };
        g
    }

    fn body(g: &Gen) -> String {
        g.body
            .iter()
            .map(|l| l.trim())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Without the emulation a wave64 pixel shader's lane reads are refused (Python's wave64_halves decides them).
    #[test]
    fn refused_without_the_emulation() {
        let mut g = Gen::new("ps", true, true);
        g.wave64 = true;
        let a = [operand("s4"), operand("v5"), operand("40")];
        assert!(g.readlane(&a).is_err());
        let a = [operand("v5"), operand("s4"), operand("40")];
        assert!(g.writelane(&a).is_err());
    }

    /// A spill to lane 40 lands in the unlaunched-lane copy, and the read of lane 40 takes it when the lane is not an
    /// invocation of the subgroup.
    #[test]
    fn spill_past_the_subgroup_round_trips() {
        let mut g = w64_ps(&[5]);
        g.writelane(&[operand("v5"), operand("s4"), operand("40")])
            .unwrap();
        let w = body(&g);
        assert!(
            w.contains("OpAccessChain %_ptr_Function_uint %w64u_v5"),
            "{w}"
        );
        assert!(w.contains("OpBitwiseAnd %uint %c28 %c3f"), "{w}");
        g.body.clear();
        g.readlane(&[operand("s6"), operand("v5"), operand("40")])
            .unwrap();
        let r = body(&g);
        // lane exists: a ballot of every invocation, bit 40 of it
        assert!(
            r.contains("OpGroupNonUniformBallot %v4uint_bal %c3 %true"),
            "{r}"
        );
        assert!(r.contains("OpVectorExtractDynamic %uint"), "{r}");
        // the shuffle never indexes past the subgroup
        let shuffle = r
            .lines()
            .find(|l| l.contains("OpGroupNonUniformShuffle"))
            .unwrap();
        let idx = shuffle.split_whitespace().last().unwrap();
        assert!(
            r.lines()
                .any(|l| l.starts_with(&format!("{idx} = OpSelect %uint"))),
            "{r}"
        );
        assert!(r.contains("%w64u_v5"), "{r}");
        let mut types = Vec::new();
        w64_types(&mut g, &mut types);
        assert_eq!(types.len(), 3);
        let mut f = Vec::new();
        w64_vars(&g, &mut f);
        assert_eq!(
            f,
            ["%w64u_v5 = OpVariable %_ptr_Function_w64u Function %null_w64u"]
        );
    }

    /// A VGPR no v_writelane writes reads 0 from a missing lane, and nothing declares an array for it.
    #[test]
    fn missing_lane_without_spill_reads_zero() {
        let mut g = w64_ps(&[]);
        g.readlane(&[operand("s6"), operand("v7"), operand("s2")])
            .unwrap();
        let r = body(&g);
        assert!(!r.contains("w64u"), "{r}");
        let last = r.lines().last().unwrap();
        assert!(last.starts_with("OpStore"), "{r}");
        assert!(r.contains("OpSelect %uint") && r.contains("%c0"), "{r}");
    }
}
