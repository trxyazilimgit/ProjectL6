//! Lane masks in SALU instructions: an operand read as this lane's 0 / ~0 (`mask_src`), the EXEC / VCC / SGPR
//! destinations (`mask_dst`, `exec_half_write`), the SCC votes (`scc_from_mask`, `scc_any_half`, `scc_logic`) and
//! the 32-bit bitwise ops on EXEC / VCC (`_mask_b32_dst_half`, `sop2_b32_srcs`). The forms that need the whole
//! wave's mask as bits (`wave_mask`, `put_mask`) are refused.

use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};
use crate::lane_masks::{MaskKind, MaskReg};

/// A 32-lane half of a wave64 mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Half {
    Lo,
    Hi,
}

/// The 32-bit bitwise SALU ops that may work on a lane mask (`MASK_SOP2_B32`).
pub(super) const MASK_SOP2_B32: &[&str] = &[
    "s_and_b32",
    "s_or_b32",
    "s_xor_b32",
    "s_andn2_b32",
    "s_orn2_b32",
    "s_nand_b32",
    "s_nor_b32",
    "s_xnor_b32",
    "s_cselect_b32",
];

/// An operand a mask-writing 32-bit op reads through `mask_src` (`_maskable_b32`).
fn maskable(x: &Operand) -> bool {
    match &x.kind {
        Kind::Sgpr { .. } | Kind::Imm(_) => true,
        Kind::Special(t) => t.starts_with("exec") || t.starts_with("vcc") || t == "null",
        _ => false,
    }
}

fn special(a: &Operand) -> Option<&str> {
    match &a.kind {
        Kind::Special(t) => Some(t.as_str()),
        _ => None,
    }
}

impl Gen {
    /// `s_not_b32`, on data or a lane mask.
    pub(super) fn s_not(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let (to_mask, half) = self.mask_b32_dst_half(&a[0], &a[1..2]);
        if let (Some(x), false, false) = (self.imm_val(&a[1]), to_mask, self.holds_lane_mask(&a[1]))
        {
            let val = !x;
            let r = self.cu(val);
            self.dst(&a[0], &r)?;
            if let Kind::Sgpr { r, n: 1 } = a[0].kind {
                self.sgpr_imm.insert(r, val);
            }
            let c = self.cu(u32::from(val != 0));
            self.emit(format!("OpStore %scc {c}"));
            return Ok(());
        }
        let x = if to_mask && maskable(&a[1]) {
            self.mask_b32_src(&a[1], half)?
        } else {
            self.src_u(&a[1])?
        };
        let r = self.tmp();
        self.emit(format!("{r} = OpNot %uint {x}"));
        self.store_b32_mask_dst(&a[0], &r, to_mask)?;
        self.scc_logic(a, &r)
    }

    /// `s_mov_b32 exec_lo/exec_hi` from a constant or a non-mask SGPR: each lane takes its own bit.
    pub(super) fn mov_exec_half(&mut self, a: &[Operand]) -> Result<bool, Unsupported> {
        let Some(t) = special(&a[0]) else {
            return Ok(false);
        };
        let hi = t == "exec_hi";
        let src = &a[1];
        let applies = (t == "exec_lo" || hi)
            && (hi
                || matches!(src.kind, Kind::Imm(_) | Kind::Fimm(_))
                || (matches!(src.kind, Kind::Sgpr { .. }) && !self.holds_lane_mask(src)));
        if !applies {
            return Ok(false);
        }
        let konst = match src.kind {
            Kind::Imm(v) => Some(v as u32),
            Kind::Fimm(v) => Some((v as f32).to_bits()),
            _ => None,
        };
        let val = match (konst, &src.kind) {
            (Some(_), _) => String::new(),
            (None, Kind::Sgpr { .. }) => self.mask_src(src, false)?,
            _ => self.src_u(src)?,
        };
        let half = if hi { Half::Hi } else { Half::Lo };
        self.exec_half_write(half, &val, konst)?;
        Ok(true)
    }

    /// A lane-mask operand as this lane's 0 / ~0 (`mask_src`): a constant gives lane L its bit L of the 64-bit
    /// value (`wide`) or of the 32-bit one.
    pub(super) fn mask_src(&mut self, a: &Operand, wide: bool) -> Result<String, Unsupported> {
        match &a.kind {
            Kind::Sgpr { r, n } => {
                let pair = *n == 2;
                if self.holds_lane_mask(a) {
                    if self.wave64 && wide && pair {
                        let lo = self.load_reg(File::Sgpr, *r);
                        let hi = self.load_reg(File::Sgpr, r + 1);
                        let (up, sel) = (self.tmp(), self.tmp());
                        let lane = self.wave_lane()?;
                        let c32 = self.cu(32);
                        self.emit(format!("{up} = OpUGreaterThanEqual %bool {lane} {c32}"));
                        self.emit(format!("{sel} = OpSelect %uint {up} {hi} {lo}"));
                        return Ok(sel);
                    }
                    return Ok(self.load_reg(File::Sgpr, *r));
                }
                let lane = self.wave_lane()?;
                let mut word = self.load_reg(File::Sgpr, *r);
                if pair && wide && self.wave64 {
                    let hi = self.load_reg(File::Sgpr, r + 1);
                    let (up, sel) = (self.tmp(), self.tmp());
                    let c32 = self.cu(32);
                    self.emit(format!("{up} = OpUGreaterThanEqual %bool {lane} {c32}"));
                    self.emit(format!("{sel} = OpSelect %uint {up} {hi} {word}"));
                    word = sel;
                }
                let [sh, shr, bit, r] = std::array::from_fn(|_| self.tmp());
                let c31 = self.cu(31);
                self.emit(format!("{sh} = OpBitwiseAnd %uint {lane} {c31}"));
                self.emit(format!("{shr} = OpShiftRightLogical %uint {word} {sh}"));
                let c1 = self.cu(1);
                self.emit(format!("{bit} = OpBitwiseAnd %uint {shr} {c1}"));
                let nz = self.tmp_bool_nz(&bit);
                let (all, z) = (self.cu(0xFFFF_FFFF), self.cu(0));
                self.emit(format!("{r} = OpSelect %uint {nz} {all} {z}"));
                Ok(r)
            }
            Kind::Special(t) if t == "null" => Ok(self.cu(0)),
            Kind::Special(t) if t == "vcc_hi" && !self.wave64 && self.vcc_hi_lane => {
                // wave32: vcc_hi is its own register (%vcc_hi), not the upper half of VCC, once a lane mask has
                // been written there (a rust-only form). Otherwise read VCC, as tools/rdna2spirv.py does.
                let v = self.tmp();
                self.emit(format!("{v} = OpLoad %uint %vcc_hi"));
                Ok(v)
            }
            // Beyond Python: VCC holding 64-bit data on every path (`cur_vcc_data`): this lane's bit of it, as for
            // a data SGPR pair.
            Kind::Special(t) if self.cur_vcc_data && (t == "vcc" || t == "vcc_lo" || t == "vcc_hi") => {
                let lane = self.wave_lane()?;
                let mut word = self.tmp();
                let var = if t == "vcc_hi" { "%vcc_hi" } else { "%vcc" };
                self.emit(format!("{word} = OpLoad %uint {var}"));
                if t == "vcc" && wide && self.wave64 {
                    let (hi, up, sel) = (self.tmp(), self.tmp(), self.tmp());
                    let c32 = self.cu(32);
                    self.emit(format!("{hi} = OpLoad %uint %vcc_hi"));
                    self.emit(format!("{up} = OpUGreaterThanEqual %bool {lane} {c32}"));
                    self.emit(format!("{sel} = OpSelect %uint {up} {hi} {word}"));
                    word = sel;
                }
                let [sh, shr, bit, r] = std::array::from_fn(|_| self.tmp());
                let c31 = self.cu(31);
                self.emit(format!("{sh} = OpBitwiseAnd %uint {lane} {c31}"));
                self.emit(format!("{shr} = OpShiftRightLogical %uint {word} {sh}"));
                let c1 = self.cu(1);
                self.emit(format!("{bit} = OpBitwiseAnd %uint {shr} {c1}"));
                let nz = self.tmp_bool_nz(&bit);
                let (all, z) = (self.cu(0xFFFF_FFFF), self.cu(0));
                self.emit(format!("{r} = OpSelect %uint {nz} {all} {z}"));
                Ok(r)
            }
            Kind::Special(t) if t == "vcc" || t == "vcc_lo" || t == "vcc_hi" => {
                let v = self.tmp();
                self.emit(format!("{v} = OpLoad %uint %vcc"));
                Ok(v)
            }
            Kind::Special(t) if t == "exec" || t == "exec_lo" || t == "exec_hi" => {
                Ok(self.exec_value())
            }
            Kind::Imm(v) => {
                let w64 = wide && self.wave64;
                let v = (*v as u64) & if w64 { u64::MAX } else { 0xFFFF_FFFF };
                let (lo, hi) = (v as u32, (v >> 32) as u32);
                if (lo == 0 || lo == u32::MAX) && (hi == lo || !w64) {
                    return Ok(self.cu(lo));
                }
                let lane = self.wave_lane()?;
                let [sh, word, shr, bit, r] = std::array::from_fn(|_| self.tmp());
                let c31 = self.cu(31);
                self.emit(format!("{sh} = OpBitwiseAnd %uint {lane} {c31}"));
                if w64 && hi != lo {
                    let up = self.tmp();
                    let c32 = self.cu(32);
                    self.emit(format!("{up} = OpUGreaterThanEqual %bool {lane} {c32}"));
                    let (ch, cl) = (self.cu(hi), self.cu(lo));
                    self.emit(format!("{word} = OpSelect %uint {up} {ch} {cl}"));
                } else {
                    let cl = self.cu(lo);
                    self.emit(format!("{word} = OpCopyObject %uint {cl}"));
                }
                self.emit(format!("{shr} = OpShiftRightLogical %uint {word} {sh}"));
                let c1 = self.cu(1);
                self.emit(format!("{bit} = OpBitwiseAnd %uint {shr} {c1}"));
                let nz = self.tmp_bool_nz(&bit);
                let (all, z) = (self.cu(0xFFFF_FFFF), self.cu(0));
                self.emit(format!("{r} = OpSelect %uint {nz} {all} {z}"));
                Ok(r)
            }
            _ => Err(Unsupported("mask operand".into())),
        }
    }

    /// Stores this lane's mask value (`mask_dst`).
    pub(super) fn mask_dst(&mut self, d: &Operand, v: &str) -> Result<(), Unsupported> {
        match &d.kind {
            Kind::Special(t) if t == "exec" || t == "exec_lo" => self.set_exec(v),
            Kind::Special(t) if t == "null" => {}
            Kind::Sgpr { r, n } => {
                self.store_reg(File::Sgpr, *r, v);
                if *n == 2 {
                    self.store_reg(File::Sgpr, r + 1, v);
                }
            }
            Kind::Special(t) if t == "vcc" || t == "vcc_lo" => {
                self.emit(format!("OpStore %vcc {v}"))
            }
            Kind::Special(t) if t == "vcc_hi" && !self.wave64 => {
{
                self.vcc_hi_lane = true;
                self.emit(format!("OpStore %vcc_hi {v}"))
            }
            }
            _ => return Err(Unsupported("mask destination".into())),
        }
        Ok(())
    }

    /// One 32-bit half of EXEC (`exec_half_write`): from a mask value, or from a constant's own bit per lane.
    pub(super) fn exec_half_write(
        &mut self,
        half: Half,
        val: &str,
        konst: Option<u32>,
    ) -> Result<(), Unsupported> {
        let lane = self.wave_lane()?;
        let [rel, inh, bit, on, cur, new] = std::array::from_fn(|_| self.tmp());
        let c32 = self.cu(32);
        if half == Half::Lo {
            self.emit(format!("{inh} = OpULessThan %bool {lane} {c32}"));
            self.emit(format!("{rel} = OpCopyObject %uint {lane}"));
        } else {
            self.emit(format!("{inh} = OpUGreaterThanEqual %bool {lane} {c32}"));
            self.emit(format!("{rel} = OpISub %uint {lane} {c32}"));
        }
        let z = self.cu(0);
        if let Some(k) = konst {
            let r31 = self.tmp();
            let c31 = self.cu(31);
            self.emit(format!("{r31} = OpBitwiseAnd %uint {rel} {c31}"));
            let shr = self.tmp();
            let ck = self.cu(k);
            self.emit(format!("{shr} = OpShiftRightLogical %uint {ck} {r31}"));
            let c1 = self.cu(1);
            self.emit(format!("{bit} = OpBitwiseAnd %uint {shr} {c1}"));
            self.emit(format!("{on} = OpINotEqual %bool {bit} {z}"));
        } else {
            self.emit(format!("{on} = OpINotEqual %bool {val} {z}"));
        }
        self.emit(format!("{cur} = OpLoad %bool %active"));
        self.emit(format!("{new} = OpSelect %bool {inh} {on} {cur}"));
        self.emit(format!("OpStore %active {new}"));
        self.uses_active = true;
        Ok(())
    }

    /// SCC = the wave's mask is non-zero: a subgroup vote (`scc_from_mask`).
    pub(super) fn scc_from_mask(&mut self, v: &str) {
        if self.x.cur_scc_dead {
            return;
        }
        let (any, z) = (self.tmp(), self.tmp());
        let nz = self.tmp_bool_nz(v);
        self.g_vote(&any, "Any", &nz);
        self.uses_vote = true;
        let (c1, c0) = (self.cu(1), self.cu(0));
        self.emit(format!("{z} = OpSelect %uint {any} {c1} {c0}"));
        self.emit(format!("OpStore %scc {z}"));
    }

    /// SCC = some lane (of one wave64 half) has `v` non-zero (`scc_any_half`).
    pub(super) fn scc_any_half(&mut self, v: &str, half: Option<Half>) -> Result<(), Unsupported> {
        if self.x.cur_scc_dead {
            return Ok(());
        }
        let mut mine = self.tmp_bool_nz(v);
        if self.ll.on && half.is_some() {
            if self.ll.level3 {
                let pc = self.ll_pc();
                self.ll.assume.push(format!("half-vote-own@{pc:#x}"));
            } else {
                self.ll_fail("a vote of one half of the wave".into());
            }
        }
        if let Some(h) = half {
            let [lane, inh, both] = std::array::from_fn(|_| self.tmp());
            let wl = self.wave_lane()?;
            self.emit(format!("{lane} = OpCopyObject %uint {wl}"));
            let c32 = self.cu(32);
            let k = if h == Half::Hi {
                "OpUGreaterThanEqual"
            } else {
                "OpULessThan"
            };
            self.emit(format!("{inh} = {k} %bool {lane} {c32}"));
            self.emit(format!("{both} = OpLogicalAnd %bool {inh} {mine}"));
            mine = both;
        }
        let any = self.tmp();
        self.g_vote(&any, "Any", &mine);
        self.uses_vote = true;
        let z = self.tmp();
        let (c1, c0) = (self.cu(1), self.cu(0));
        self.emit(format!("{z} = OpSelect %uint {any} {c1} {c0}"));
        self.emit(format!("OpStore %scc {z}"));
        Ok(())
    }

    /// The wave64 half a 32-bit mask operand holds (`mask_half`).
    pub(super) fn mask_half(&self, a: &Operand) -> Option<Half> {
        match &a.kind {
            Kind::Special(t) if t == "exec_lo" || t == "vcc_lo" => Some(Half::Lo),
            Kind::Special(t) if t == "exec_hi" || t == "vcc_hi" => Some(Half::Hi),
            Kind::Sgpr { r, n: 1 } => match self.cur_masks.get(&MaskReg::Sgpr(*r)) {
                Some(MaskKind::Lo) => Some(Half::Lo),
                Some(MaskKind::Hi) => Some(Half::Hi),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether a 32-bit bitwise SALU op writes EXEC / VCC as a mask, and which wave64 half (`_mask_b32_dst_half`).
    pub(super) fn mask_b32_dst_half(&self, d: &Operand, srcs: &[Operand]) -> (bool, Option<Half>) {
        let Some(t) = special(d) else {
            return (false, None);
        };
        if !self.wave64 {
            return (matches!(t, "exec_lo" | "vcc_lo" | "exec" | "vcc"), None);
        }
        let half = if t.ends_with("_hi") {
            Half::Hi
        } else {
            Half::Lo
        };
        if t == "exec_lo" || t == "exec_hi" {
            return (true, Some(half));
        }
        if (t == "vcc_lo" || t == "vcc_hi")
            && (self.cur_masks.contains_key(&MaskReg::Vcc)
                || srcs.iter().any(|s| self.holds_lane_mask(s)))
        {
            return (true, Some(half));
        }
        (false, None)
    }

    pub(super) fn mask_b32_src(
        &mut self,
        s: &Operand,
        dst_half: Option<Half>,
    ) -> Result<String, Unsupported> {
        if self.wave64 && dst_half.is_some() && self.holds_lane_mask(s) {
            if let Some(sh) = self.mask_half(s) {
                if Some(sh) != dst_half {
                    // Opposite wave64 half (e.g. exec_lo <- vcc_hi): collect that half's 32-bit mask and take bit
                    // lane & 31 (`_mask_b32_src`).
                    let (lo, hi) = self.wave_mask(s)?;
                    let word = if sh == Half::Hi { hi } else { lo };
                    let lane = self.wave_lane()?;
                    let [s5, shr, bit, r] = std::array::from_fn(|_| self.tmp());
                    let c31 = self.cu(31);
                    self.emit(format!("{s5} = OpBitwiseAnd %uint {lane} {c31}"));
                    self.emit(format!("{shr} = OpShiftRightLogical %uint {word} {s5}"));
                    let c1 = self.cu(1);
                    self.emit(format!("{bit} = OpBitwiseAnd %uint {shr} {c1}"));
                    let nz = self.tmp_bool_nz(&bit);
                    let (ones, zero) = (self.cu(0xFFFF_FFFF), self.cu(0));
                    self.emit(format!("{r} = OpSelect %uint {nz} {ones} {zero}"));
                    return Ok(r);
                }
            }
        }
        self.mask_src(s, false)
    }

    /// The two sources of a 32-bit SOP2, through `mask_src` when it writes EXEC / VCC (`sop2_b32_srcs`).
    pub(super) fn sop2_b32_srcs(
        &mut self,
        op: &str,
        a: &[Operand],
    ) -> Result<(String, String), Unsupported> {
        if MASK_SOP2_B32.contains(&op) && a.len() >= 3 {
            let (to_mask, half) = self.mask_b32_dst_half(&a[0], &a[1..3]);
            if to_mask && a[1..3].iter().all(maskable) {
                let x = self.mask_b32_src(&a[1], half)?;
                let y = self.mask_b32_src(&a[2], half)?;
                return Ok((x, y));
            }
        }
        Ok((self.src_u(&a[1])?, self.src_u(&a[2])?))
    }

    /// Stores a 32-bit bitwise result; one half of a wave64 VCC mask is refused (`_store_b32_mask_dst`).
    pub(super) fn store_b32_mask_dst(
        &mut self,
        d: &Operand,
        val: &str,
        to_mask: bool,
    ) -> Result<(), Unsupported> {
        if to_mask && self.wave64 && matches!(special(d), Some("vcc_lo" | "vcc_hi")) {
            return self.vcc_half_write(d, val);
        }
        self.dst(d, val)
    }

    /// SCC of a 32-bit bitwise SALU op: a vote when it works on a lane mask (`scc_logic`).
    pub(super) fn scc_logic(&mut self, a: &[Operand], r: &str) -> Result<(), Unsupported> {
        let srcs = &a[1..];
        let (to_mask, half) = self.mask_b32_dst_half(&a[0], srcs);
        let mask_srcs: Vec<&Operand> = srcs.iter().filter(|s| self.holds_lane_mask(s)).collect();
        if to_mask {
            return self.scc_any_half(r, half);
        }
        if mask_srcs.is_empty() {
            self.scc_nonzero(r);
            return Ok(());
        }
        if !self.wave64 {
            self.scc_from_mask(r);
            return Ok(());
        }
        let mut halves: Vec<Half> = mask_srcs.iter().filter_map(|s| self.mask_half(s)).collect();
        halves.dedup();
        match halves.as_slice() {
            [] => self.scc_from_mask(r),
            [h] => return self.scc_any_half(r, Some(*h)),
            _ => self.scc_nonzero(r),
        }
        Ok(())
    }
}

impl Gen {
    /// f(S0, EXEC) for one lane's mask bit (`exec_logic`, `EXEC_LOGIC`).
    pub(super) fn exec_logic(&mut self, kind: &str, s0: &str, exec: &str) -> Option<String> {
        let (k, n0, ne, nr) = match kind {
            "and" => ("OpBitwiseAnd", false, false, false),
            "or" => ("OpBitwiseOr", false, false, false),
            "xor" => ("OpBitwiseXor", false, false, false),
            "andn1" => ("OpBitwiseAnd", true, false, false),
            "andn2" => ("OpBitwiseAnd", false, true, false),
            "orn1" => ("OpBitwiseOr", true, false, false),
            "orn2" => ("OpBitwiseOr", false, true, false),
            "nand" => ("OpBitwiseAnd", false, false, true),
            "nor" => ("OpBitwiseOr", false, false, true),
            "xnor" => ("OpBitwiseXor", false, false, true),
            _ => return None,
        };
        let not = |g: &mut Gen, v: &str| {
            let t = g.tmp();
            g.emit(format!("{t} = OpNot %uint {v}"));
            t
        };
        let s0 = if n0 { not(self, s0) } else { s0.to_string() };
        let exec = if ne {
            not(self, exec)
        } else {
            exec.to_string()
        };
        let r = self.tmp();
        self.emit(format!("{r} = {k} %uint {s0} {exec}"));
        Some(if nr { not(self, &r) } else { r })
    }

    /// `mask_dst`, except that a 32-bit half of EXEC / VCC in wave64 changes only that half's lanes (`put_mask`).
    pub(super) fn put_mask(&mut self, d: &Operand, v: &str) -> Result<(), Unsupported> {
        match special(d) {
            Some(t @ ("exec_lo" | "exec_hi")) => {
                let h = if t.ends_with("hi") {
                    Half::Hi
                } else {
                    Half::Lo
                };
                self.exec_half_write(h, v, None)
            }
            Some(t @ ("vcc_lo" | "vcc_hi")) => {
                let hi = t.ends_with("hi");
                let [lane, inh, cur, new] = std::array::from_fn(|_| self.tmp());
                let wl = self.wave_lane()?;
                self.emit(format!("{lane} = OpCopyObject %uint {wl}"));
                let k = if hi {
                    "OpUGreaterThanEqual"
                } else {
                    "OpULessThan"
                };
                let c32 = self.cu(32);
                self.emit(format!("{inh} = {k} %bool {lane} {c32}"));
                self.emit(format!("{cur} = OpLoad %uint %vcc"));
                self.emit(format!("{new} = OpSelect %uint {inh} {v} {cur}"));
                self.emit(format!("OpStore %vcc {new}"));
                Ok(())
            }
            _ => self.mask_dst(d, v),
        }
    }

    /// `s_<op>_saveexec_b32/b64`: D = EXEC; EXEC = f(S0, EXEC); SCC = EXEC != 0. Returns `None` for an op
    /// outside `EXEC_LOGIC`.
    pub(super) fn saveexec(&mut self, op: &str, a: &[Operand]) -> Option<Result<(), Unsupported>> {
        let kind = op.strip_prefix("s_")?.split("_saveexec").next()?;
        if !matches!(
            kind,
            "and" | "or" | "xor" | "andn1" | "andn2" | "orn1" | "orn2" | "nand" | "nor" | "xnor"
        ) {
            return None;
        }
        Some(self.saveexec_kind(kind, op.ends_with("_b32"), a))
    }

    fn saveexec_kind(&mut self, kind: &str, b32: bool, a: &[Operand]) -> Result<(), Unsupported> {
        let saved = self.exec_value();
        let half32 = self.wave64 && b32;
        let src =
            if half32 && self.holds_lane_mask(&a[1]) && self.mask_half(&a[1]) == Some(Half::Hi) {
                // A high-half mask as the source of EXEC_LO: lane l takes bit l of the high word.
                let (_, hi_w) = self.wave_mask(&a[1])?;
                self.word_bit_mask(&hi_w)?
            } else {
                self.mask_src(&a[1], !b32)?
            };
        let r = self
            .exec_logic(kind, &src, &saved)
            .expect("EXEC_LOGIC kind");
        if half32 {
            if matches!(special(&a[0]), Some("exec_hi" | "vcc_hi")) {
                // EXEC_LO saved into a high half: lane 32 + l takes bit l of the low word.
                let (lo_w, _) = self.wave_mask(&Operand::special("exec"))?;
                let mapped = self.word_bit_mask(&lo_w)?;
                self.put_mask(&a[0], &mapped)?;
            } else {
                self.put_mask(&a[0], &saved)?;
            }
            self.exec_half_write(Half::Lo, &r, None)?;
            return self.scc_any_half(&r, Some(Half::Lo));
        }
        self.mask_dst(&a[0], &saved)?;
        self.set_exec(&r);
        self.scc_from_mask(&r);
        Ok(())
    }
}

impl Gen {
    /// The whole wave's lane mask in `a` as real bits (lanes 0-31, lanes 32-63) (`wave_mask`, not emulated):
    /// each lane puts its bit at its own position and the subgroup ORs them together.
    pub(super) fn wave_mask(&mut self, a: &Operand) -> Result<(String, String), Unsupported> {
        self.uses_subgroup = true;
        let special = matches!(&a.kind, Kind::Special(t) if t.starts_with("exec"));
        let key = if self.x.on { self.x_mask_key(a) } else { None };
        if let Some(hit) = key.as_ref().and_then(|k| self.x.mcache.get(k)) {
            return Ok(hit.clone());
        }
        let v = if special {
            self.exec_value()
        } else {
            self.mask_src(a, true)?
        };
        let mine = self.tmp_bool_nz(&v);
        let res = self.wave_bits(&mine)?;
        if let Some(k) = key {
            self.x.mcache.insert(k, res.clone());
        }
        Ok(res)
    }

    /// The wave's real mask bits (lanes 0-31, lanes 32-63) of this lane's bool `mine` (`wave_mask`).
    pub(super) fn wave_bits(&mut self, mine: &str) -> Result<(String, String), Unsupported> {
        self.uses_subgroup = true;
        if self.x.on {
            let (lo_in, hi_in) = self.lane_bits(mine)?;
            let (_, res) = self.x_round(None, Some((Some(&lo_in), Some(&hi_in))));
            let (lo, hi) = res.expect("x_round bits");
            return Ok((lo, hi.expect("both words")));
        }
        if self.stage == "ps" && !self.wave64 {
            // A wave32 fragment: its word of a ballot (the other half of a 64-wide subgroup is another wave).
            let ballot = self.tmp();
            let c3 = self.cu(3);
            self.emit(format!(
                "{ballot} = OpGroupNonUniformBallot %v4uint_bal {c3} {mine}"
            ));
            let word = self.wave32_ballot_word(&ballot);
            self.uses_ballot = true;
            return Ok((word, self.cu(0)));
        }
        if self.ll.ms && !self.ll.level3 {
            // A lane mask used as data (its bits counted, walked, compared): no per-lane meaning.
            let pc = self.ll_pc();
            self.ll_fail(format!("a lane mask used as the wave's bits (data) at {pc:#x}"));
        }
        self.uses_wave_bits = true;
        let lane = self.wave_lane()?;
        let [low, sh, bit, b, lo_in, hi_in, lo, hi] = std::array::from_fn(|_| self.tmp());
        let c32 = self.cu(32);
        self.emit(format!("{low} = OpULessThan %bool {lane} {c32}"));
        let c31 = self.cu(31);
        self.emit(format!("{sh} = OpBitwiseAnd %uint {lane} {c31}"));
        let c1 = self.cu(1);
        self.emit(format!("{bit} = OpShiftLeftLogical %uint {c1} {sh}"));
        let z = self.cu(0);
        self.emit(format!("{b} = OpSelect %uint {mine} {bit} {z}"));
        self.emit(format!("{lo_in} = OpSelect %uint {low} {b} {z}"));
        self.emit(format!("{hi_in} = OpSelect %uint {low} {z} {b}"));
        if self.ll.on && self.ll.level3 {
            // PL6 (Y2) RC_MS_LANE_LOCAL=3: the mask holds the lane's own bit alone, at its console lane.
            let pc = self.ll_pc();
            self.ll.assume.push(format!("mask-data-own@{pc:#x}"));
            return Ok((lo_in, hi_in));
        }
        let c3 = self.cu(3);
        self.emit(format!(
            "{lo} = OpGroupNonUniformBitwiseOr %uint {c3} Reduce {lo_in}"
        ));
        self.emit(format!(
            "{hi} = OpGroupNonUniformBitwiseOr %uint {c3} Reduce {hi_in}"
        ));
        Ok((lo, hi))
    }

    /// After an instruction: the masks it wrote to gathered SGPRs (`lane_masks::Analysis::gather`) become the
    /// wave's real bits, one exchange per value (a pair's halves share theirs).
    pub(super) fn mask_gather(&mut self, regs: &[(u32, MaskKind)]) -> Result<(), Unsupported> {
        let mut i = 0;
        while i < regs.len() {
            let (r, k) = regs[i];
            let v = self.load_reg(File::Sgpr, r);
            let mine = self.tmp_bool_nz(&v);
            // PL6 (C3, P7): lane-local, the prover lets a gather through only as an own-bits walk
            // (`w64_own_bits`): the lane's own bit in its real position, no exchange.
            let (lo, hi) = if self.ll.on { self.lane_bits(&mine)? } else { self.wave_bits(&mine)? };
            let pair = k == MaskKind::Lo && regs.get(i + 1) == Some(&(r + 1, MaskKind::Hi));
            if pair {
                self.store_reg(File::Sgpr, r, &lo);
                self.store_reg(File::Sgpr, r + 1, &hi);
                i += 2;
            } else {
                self.store_reg(File::Sgpr, r, if k == MaskKind::Hi { &hi } else { &lo });
                i += 1;
            }
            self.mask_gathers += 1;
        }
        Ok(())
    }

    /// `v_mbcnt_lo/hi_u32_b32`: the set bits of the mask in lanes below this one (lo: lanes 0-31, hi: 32-63),
    /// plus src1.
    pub(super) fn mbcnt(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        self.uses_subgroup = true;
        let lo_op = op.ends_with("lo_u32_b32");
        let (mask, acc) = if self.holds_lane_mask(&a[1]) {
            let half = if self.wave64 {
                self.mask_half(&a[1])
            } else {
                None
            };
            let idx = match half {
                Some(h) => usize::from(h == Half::Hi),
                None => usize::from(!lo_op),
            };
            let (wlo, whi) = self.wave_mask(&a[1])?;
            let mask = if idx == 1 { whi } else { wlo };
            (mask, self.src_u(&a[2])?)
        } else {
            (self.src_u(&a[1])?, self.src_u(&a[2])?)
        };
        let [lane, rel, below, inrange, one, m1, cnt, r] = std::array::from_fn(|_| self.tmp());
        let wl = self.wave_lane()?;
        self.emit(format!("{lane} = OpCopyObject %uint {wl}"));
        if lo_op {
            self.emit(format!("{rel} = OpCopyObject %uint {lane}"));
        } else {
            let c32 = self.cu(32);
            self.emit(format!("{rel} = OpISub %uint {lane} {c32}"));
        }
        let c32 = self.cu(32);
        self.emit(format!("{inrange} = OpULessThan %bool {rel} {c32}"));
        let c1 = self.cu(1);
        self.emit(format!("{one} = OpShiftLeftLogical %uint {c1} {rel}"));
        self.emit(format!("{m1} = OpISub %uint {one} {c1}"));
        let mut big = self.tmp();
        let other = self.cu(if lo_op { 0xFFFF_FFFF } else { 0 });
        self.emit(format!("{big} = OpSelect %uint {inrange} {m1} {other}"));
        if !lo_op {
            let (lt32, fixed) = (self.tmp(), self.tmp());
            let c32 = self.cu(32);
            self.emit(format!("{lt32} = OpULessThan %bool {lane} {c32}"));
            let z = self.cu(0);
            self.emit(format!("{fixed} = OpSelect %uint {lt32} {z} {big}"));
            big = fixed;
        }
        self.emit(format!("{below} = OpBitwiseAnd %uint {mask} {big}"));
        self.emit(format!("{cnt} = OpBitCount %uint {below}"));
        self.emit(format!("{r} = OpIAdd %uint {cnt} {acc}"));
        self.dst(&a[0], &r)
    }
}

impl Gen {
    /// `s_andn1/andn2_wrexec_b32/b64`: EXEC = f(S0, EXEC); D = EXEC; SCC = EXEC != 0. The wave64 `_b32` form
    /// works on EXEC_LO (a high-half source or destination is refused).
    pub(super) fn wrexec(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let kind = op[2..]
            .split("_wrexec")
            .next()
            .unwrap_or_default()
            .to_string();
        let half32 = self.wave64 && op.ends_with("_b32");
        if half32 && self.holds_lane_mask(&a[1]) && self.mask_half(&a[1]) == Some(Half::Hi) {
            return Err(Unsupported("rust: wrexec from the high mask half".into()));
        }
        let x = self.mask_src(&a[1], op.ends_with("b64"))?;
        let y = self.exec_value();
        let r = self.exec_logic(&kind, &x, &y).expect("EXEC_LOGIC kind");
        if half32 {
            self.exec_half_write(Half::Lo, &r, None)?;
            if matches!(special(&a[0]), Some("exec_hi" | "vcc_hi")) {
                return Err(Unsupported("rust: wrexec into a high mask half".into()));
            }
            self.put_mask(&a[0], &r)?;
            return self.scc_any_half(&r, Some(Half::Lo));
        }
        self.set_exec(&r);
        self.mask_dst(&a[0], &r)?;
        self.scc_from_mask(&r);
        Ok(())
    }

    /// `s_bfm_b64`: in wave32 constant 64-bit data (`mov64` of the value); in wave64 a lane mask, this lane on
    /// when offset <= lane < offset + size (mod 64).
    pub(super) fn s_bfm_b64(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        if !self.wave64 {
            let (Some(size), Some(off)) = (self.imm_val(&a[1]), self.imm_val(&a[2])) else {
                return Err(Unsupported(
                    "s_bfm_b64 with a run-time operand in wave32".into(),
                ));
            };
            let v = ((1u128 << (size & 63)) - 1) << (off & 63);
            let v = (v as u64) as i128;
            return self.mov64(&a[0], &Operand::new(Kind::Imm(v)));
        }
        let (size, off) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
        let lane = self.wave_lane()?;
        let [sz, of, end, ge, lt, on, m] = std::array::from_fn(|_| self.tmp());
        let c63 = self.cu(63);
        self.emit(format!("{sz} = OpBitwiseAnd %uint {size} {c63}"));
        self.emit(format!("{of} = OpBitwiseAnd %uint {off} {c63}"));
        self.emit(format!("{end} = OpIAdd %uint {of} {sz}"));
        self.emit(format!("{ge} = OpUGreaterThanEqual %bool {lane} {of}"));
        self.emit(format!("{lt} = OpULessThan %bool {lane} {end}"));
        self.emit(format!("{on} = OpLogicalAnd %bool {ge} {lt}"));
        let (all, z) = (self.cu(0xFFFF_FFFF), self.cu(0));
        self.emit(format!("{m} = OpSelect %uint {on} {all} {z}"));
        self.mask_dst(&a[0], &m)
    }
}

impl Gen {
    /// Bit (lane & 31) of mask word `w` as this lane's mask value, 0 / ~0.
    fn word_bit_mask(&mut self, w: &str) -> Result<String, Unsupported> {
        let [sh, shr, bit, out] = std::array::from_fn(|_| self.tmp());
        let wl = self.wave_lane()?;
        let c31 = self.cu(31);
        self.emit(format!("{sh} = OpBitwiseAnd %uint {wl} {c31}"));
        self.emit(format!("{shr} = OpShiftRightLogical %uint {w} {sh}"));
        let c1 = self.cu(1);
        self.emit(format!("{bit} = OpBitwiseAnd %uint {shr} {c1}"));
        let nz = self.tmp_bool_nz(&bit);
        let (all, z) = (self.cu(0xFFFF_FFFF), self.cu(0));
        self.emit(format!("{out} = OpSelect %uint {nz} {all} {z}"));
        Ok(out)
    }
}
