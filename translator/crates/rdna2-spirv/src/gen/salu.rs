//! Scalar ALU families of `Gen._insn` on plain 32-bit data: moves, bitfield masks, SOP2 arithmetic and logic,
//! carries through SCC. A lane-mask operand (EXEC, a VCC or SGPR the lane-mask analysis found holding a mask) is
//! refused here; those forms need the wave-wide mask reads, which are not ported yet.

use super::mask::Half;
use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};
use crate::lane_masks::MaskReg;

impl Gen {
    /// SCC = a `%bool` as 1/0 (`set_scc`).
    pub fn set_scc(&mut self, b: &str) {
        let r = self.tmp();
        let (one, zero) = (self.cu(1), self.cu(0));
        self.emit(format!("{r} = OpSelect %uint {b} {one} {zero}"));
        self.emit(format!("OpStore %scc {r}"));
    }

    /// SCC = `v != 0` (`scc_nonzero`).
    pub fn scc_nonzero(&mut self, v: &str) {
        let b = self.tmp_bool_nz(v);
        self.set_scc(&b);
    }

    /// SCC = signed overflow of `r = x + y` (or `x - y`) (`scc_add_overflow`).
    pub(super) fn scc_add_overflow(&mut self, x: &str, y: &str, r: &str, sub: bool) {
        let (a1, a2, m, sh) = (self.tmp(), self.tmp(), self.tmp(), self.tmp());
        if sub {
            self.emit(format!("{a1} = OpBitwiseXor %uint {x} {y}"));
            self.emit(format!("{a2} = OpBitwiseXor %uint {x} {r}"));
        } else {
            self.emit(format!("{a1} = OpBitwiseXor %uint {x} {r}"));
            self.emit(format!("{a2} = OpBitwiseXor %uint {y} {r}"));
        }
        self.emit(format!("{m} = OpBitwiseAnd %uint {a1} {a2}"));
        let c31 = self.cu(31);
        self.emit(format!("{sh} = OpShiftRightLogical %uint {m} {c31}"));
        self.scc_nonzero(&sh);
    }

    /// Whether `a` certainly holds a lane mask at the current instruction (`holds_lane_mask`).
    pub fn holds_lane_mask(&self, a: &Operand) -> bool {
        let vcc = self.cur_masks.contains_key(&MaskReg::Vcc);
        match &a.kind {
            Kind::Special(t) => {
                t.starts_with("exec")
                    || ((t == "vcc" || t == "vcc_lo") && vcc)
                    || (t == "vcc_hi" && self.wave64 && vcc)
            }
            Kind::Sgpr { r, n } => {
                let mask = |i: u32| self.cur_masks.contains_key(&MaskReg::Sgpr(r + i));
                if *n == 2 {
                    (0..2).any(mask)
                        && (0..2)
                            .all(|i| mask(i) || self.cur_either.contains(&MaskReg::Sgpr(r + i)))
                } else {
                    (0..*n).all(mask)
                }
            }
            _ => false,
        }
    }

    fn remember(&mut self, d: &Operand, val: Option<u32>) {
        if let (Some(v), Kind::Sgpr { r, n: 1 }) = (val, &d.kind) {
            self.sgpr_imm.insert(*r, v);
        }
    }

    /// `s_movk_i32`: a sign-extended 16-bit immediate.
    pub(super) fn s_movk(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let Kind::Imm(v) = a[1].kind else {
            return Err(Unsupported("s_movk_i32 operand".into()));
        };
        let v = (v & 0xFFFF) as u32;
        let val = if v & 0x8000 != 0 {
            v.wrapping_sub(0x10000)
        } else {
            v
        };
        let c = self.cu(val);
        self.dst(&a[0], &c)?;
        if let Kind::Sgpr { r, .. } = a[0].kind {
            if self.desc_cache_ok() {
                self.sgpr_imm.insert(r, val);
            }
        }
        Ok(())
    }

    /// `s_mov_b64` on data (`mov64`); EXEC and VCC destinations are lane-mask writes.
    pub(super) fn mov64(&mut self, d: &Operand, s: &Operand) -> Result<(), Unsupported> {
        match &d.kind {
            Kind::Special(t) if t == "exec" => {
                let v = self.mask_src(s, true)?;
                self.set_exec(&v);
                return Ok(());
            }
            Kind::Special(t) if t == "vcc" && matches!(&s.kind, Kind::Special(x) if x == "vcc") => return Ok(()),
            // Beyond Python: a pair that is not a lane mask is data in VCC (%vcc / %vcc_hi), as `lane_masks`
            // records it (`vcc_data`). lib_ms_12985 parks two V# words there (`s_mov_b64 vcc, s[62:63]` ...
            // `s_mov_b64 s[62:63], vcc`); this lane's bit of them made the scalar per-invocation and split the wave.
            Kind::Special(t)
                if t == "vcc"
                    && matches!(s.kind, Kind::Sgpr { n: 2, .. })
                    && !self.holds_lane_mask(s)
                    && !self.lanes.vcc_data.is_empty() =>
            {
                let Kind::Sgpr { r, .. } = s.kind else { unreachable!() };
                let (lo, hi) = (self.load_reg(File::Sgpr, r), self.load_reg(File::Sgpr, r + 1));
                self.emit(format!("OpStore %vcc {lo}"));
                self.emit(format!("OpStore %vcc_hi {hi}"));
                return Ok(());
            }
            Kind::Special(t) if t == "vcc" || t == "vcc_lo" => {
                let v = self.mask_src(s, true)?;
                self.emit(format!("OpStore %vcc {v}"));
                return Ok(());
            }
            _ => {}
        }
        let Kind::Sgpr { r: dr, n: 2 } = d.kind else {
            return Err(Unsupported("s_mov_b64 destination".into()));
        };
        let (mut lit_lo, mut lit_hi) = (None, None);
        let (lo, hi) = match &s.kind {
            Kind::Special(t) if t == "exec" => {
                let v = self.exec_value();
                (v.clone(), v)
            }
            Kind::Sgpr { r, n: 2 } => {
                lit_lo = self.sgpr_imm.get(r).copied();
                lit_hi = self.sgpr_imm.get(&(r + 1)).copied();
                (
                    self.load_reg(File::Sgpr, *r),
                    self.load_reg(File::Sgpr, r + 1),
                )
            }
            Kind::Imm(v) => {
                let v = *v as u64;
                lit_lo = Some(v as u32);
                lit_hi = Some((v >> 32) as u32);
                (self.cu(v as u32), self.cu((v >> 32) as u32))
            }
            // Beyond Python: VCC holding an address from `s_getpc_b64 vcc` (`vcc_data`, and no mask on any path) is
            // the pair %vcc / %vcc_hi. Copying %vcc into both halves, as for a lane mask, made
            // `s_getpc_b64 vcc; s_add_u32 vcc_lo, vcc_lo, K; s_mov_b64 s[a:b], vcc` a pointer whose high word is the
            // low word (a GPU fault). The same where VCC holds data on every path (`cur_vcc_data`, across blocks).
            // Other VCC values keep the lane-bit copy (what a mask save/restore needs).
            Kind::Special(t)
                if t == "vcc"
                    && (self.cur_vcc_data
                        || (self.vcc_data
                            && !self.cur_masks.contains_key(&MaskReg::Vcc)
                            && !self.cur_either.contains(&MaskReg::Vcc))) =>
            {
                let (lo, hi) = (self.tmp(), self.tmp());
                self.emit(format!("{lo} = OpLoad %uint %vcc"));
                self.emit(format!("{hi} = OpLoad %uint %vcc_hi"));
                (lo, hi)
            }
            Kind::Special(t) if t == "vcc" => {
                let t = self.tmp();
                self.emit(format!("{t} = OpLoad %uint %vcc"));
                (t.clone(), t)
            }
            _ => return Err(Unsupported("s_mov_b64 source".into())),
        };
        self.store_reg(File::Sgpr, dr, &lo);
        self.store_reg(File::Sgpr, dr + 1, &hi);
        if self.desc_cache_ok() {
            if let Some(v) = lit_lo {
                self.sgpr_imm.insert(dr, v);
            }
            if let Some(v) = lit_hi {
                self.sgpr_imm.insert(dr + 1, v);
            }
        }
        Ok(())
    }

    /// `s_bfm_b32`: `((1 << (S0 & 31)) - 1) << (S1 & 31)`.
    pub(super) fn s_bfm_b32(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let val = match (self.imm_val(&a[1]), self.imm_val(&a[2])) {
            (Some(x), Some(y)) => Some(((1u64 << (x & 31)) - 1).wrapping_shl(y & 31) as u32),
            _ => None,
        };
        let (x, y) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
        let ids: Vec<String> = (0..6).map(|_| self.tmp()).collect();
        let [w, o, _one, sh, mm, r] = <[String; 6]>::try_from(ids).expect("6 ids");
        let c31 = self.cu(31);
        self.emit(format!("{w} = OpBitwiseAnd %uint {x} {c31}"));
        self.emit(format!("{o} = OpBitwiseAnd %uint {y} {c31}"));
        let c1 = self.cu(1);
        self.emit(format!("{sh} = OpShiftLeftLogical %uint {c1} {w}"));
        self.emit(format!("{mm} = OpISub %uint {sh} {c1}"));
        self.emit(format!("{r} = OpShiftLeftLogical %uint {mm} {o}"));
        self.dst(&a[0], &r)?;
        self.remember(&a[0], val);
        Ok(())
    }

    /// `v_add_nc_u32`-style VALU ops and `s_and/or/lshl/lshr/mul` (`U2` / `S2`).
    pub(super) fn u2_s2(&mut self, op: &str, a: &[Operand], s2: bool) -> Result<(), Unsupported> {
        let is_mask_op = super::mask::MASK_SOP2_B32.contains(&op);
        let to_mask = is_mask_op && self.mask_b32_dst_half(&a[0], &a[1..3]).0;
        let is_mask =
            to_mask || (is_mask_op && (self.holds_lane_mask(&a[1]) || self.holds_lane_mask(&a[2])));
        if s2 && !is_mask {
            if let (Some(x), Some(y)) = (self.imm_val(&a[1]), self.imm_val(&a[2])) {
                let folded = match op {
                    "s_and_b32" => x & y,
                    "s_or_b32" => x | y,
                    "s_lshl_b32" => x.wrapping_shl(y & 31),
                    "s_lshr_b32" => x >> (y & 31),
                    _ => x.wrapping_mul(y),
                };
                let r = self.cu(folded);
                self.dst(&a[0], &r)?;
                if op != "s_or_b32" {
                    self.remember(&a[0], Some(folded));
                }
                if op != "s_mul_i32" {
                    let c = self.cu(u32::from(folded != 0));
                    self.emit(format!("OpStore %scc {c}"));
                }
                return Ok(());
            }
        }
        let r = self.tmp();
        let kind = match op {
            "v_add_nc_u32" => "OpIAdd",
            "v_sub_nc_u32" => "OpISub",
            "v_and_b32" | "s_and_b32" => "OpBitwiseAnd",
            "v_or_b32" | "s_or_b32" => "OpBitwiseOr",
            "v_xor_b32" => "OpBitwiseXor",
            "v_mul_u32_u24" => "mul24",
            "s_lshl_b32" => "OpShiftLeftLogical",
            "s_lshr_b32" => "OpShiftRightLogical",
            _ => "OpIMul",
        };
        if kind == "mul24" {
            let (x, y) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
            let (xm, ym) = (self.tmp(), self.tmp());
            let m = self.cu(0xFF_FFFF);
            self.emit(format!("{xm} = OpBitwiseAnd %uint {x} {m}"));
            self.emit(format!("{ym} = OpBitwiseAnd %uint {y} {m}"));
            self.emit(format!("{r} = OpIMul %uint {xm} {ym}"));
        } else {
            let (x, y) = if op == "s_lshl_b32" || op == "s_lshr_b32" {
                let y = match self.imm_val(&a[2]) {
                    Some(v) => self.cu(v & 31),
                    None => {
                        let raw = self.src_u(&a[2])?;
                        let m = self.tmp();
                        let c31 = self.cu(31);
                        self.emit(format!("{m} = OpBitwiseAnd %uint {raw} {c31}"));
                        m
                    }
                };
                (self.src_u(&a[1])?, y)
            } else {
                self.sop2_b32_srcs(op, a)?
            };
            self.emit(format!("{r} = {kind} %uint {x} {y}"));
        }
        self.store_b32_mask_dst(&a[0], &r, to_mask)?;
        if matches!(op, "s_and_b32" | "s_or_b32") {
            self.scc_logic(a, &r)?;
        } else if matches!(op, "s_lshl_b32" | "s_lshr_b32") {
            self.scc_nonzero(&r);
        }
        Ok(())
    }

    /// `s_add_u32`, `s_addc_u32`, `s_sub_u32`, `s_subb_u32`: carry or borrow through SCC.
    pub(super) fn s_add_carry(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let sub = op.starts_with("s_sub");
        let mut val = None;
        if op == "s_add_u32" || op == "s_sub_u32" {
            if let (Some(x), Some(y)) = (self.imm_val(&a[1]), self.imm_val(&a[2])) {
                val = Some(if sub {
                    x.wrapping_sub(y)
                } else {
                    x.wrapping_add(y)
                });
            }
        }
        let (x, y) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
        let k = if sub { "OpISubBorrow" } else { "OpIAddCarry" };
        let (s1, r1, c1) = (self.tmp(), self.tmp(), self.tmp());
        self.emit(format!("{s1} = {k} %umul {x} {y}"));
        self.emit(format!("{r1} = OpCompositeExtract %uint {s1} 0"));
        self.emit(format!("{c1} = OpCompositeExtract %uint {s1} 1"));
        let (mut r, mut carry) = (r1.clone(), c1.clone());
        if op == "s_addc_u32" || op == "s_subb_u32" {
            let ids: Vec<String> = (0..5).map(|_| self.tmp()).collect();
            let [cin, s2, r2, c2, cc] = <[String; 5]>::try_from(ids).expect("5 ids");
            self.emit(format!("{cin} = OpLoad %uint %scc"));
            self.emit(format!("{s2} = {k} %umul {r1} {cin}"));
            self.emit(format!("{r2} = OpCompositeExtract %uint {s2} 0"));
            self.emit(format!("{c2} = OpCompositeExtract %uint {s2} 1"));
            self.emit(format!("{cc} = OpBitwiseOr %uint {c1} {c2}"));
            r = r2;
            carry = cc;
        }
        self.dst(&a[0], &r)?;
        self.emit(format!("OpStore %scc {carry}"));
        self.remember(&a[0], val);
        Ok(())
    }

    /// `s_lshlN_add_u32`: `(S0 << N) + S1`, SCC = the 64-bit sum's carry.
    pub(super) fn s_lshl_add(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let n: u32 = op[6..7].parse().expect("shift digit");
        let val = match (self.imm_val(&a[1]), self.imm_val(&a[2])) {
            (Some(x), Some(y)) => Some((u64::from(x) << n).wrapping_add(u64::from(y)) as u32),
            _ => None,
        };
        let (x, y) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
        let ids: Vec<String> = (0..6).map(|_| self.tmp()).collect();
        let [sh, out, s, r, c, ovf] = <[String; 6]>::try_from(ids).expect("6 ids");
        let cn = self.cu(n);
        self.emit(format!("{sh} = OpShiftLeftLogical %uint {x} {cn}"));
        let cr = self.cu(32 - n);
        self.emit(format!("{out} = OpShiftRightLogical %uint {x} {cr}"));
        self.emit(format!("{s} = OpIAddCarry %umul {sh} {y}"));
        self.emit(format!("{r} = OpCompositeExtract %uint {s} 0"));
        self.emit(format!("{c} = OpCompositeExtract %uint {s} 1"));
        self.emit(format!("{ovf} = OpBitwiseOr %uint {out} {c}"));
        self.dst(&a[0], &r)?;
        self.scc_nonzero(&ovf);
        self.remember(&a[0], val);
        Ok(())
    }

    /// `s_add_i32`, `s_sub_i32`, `s_min/max_u32`, `s_cselect_b32` and the inverted bitwise ops on data.
    pub(super) fn sop2_misc(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let to_mask =
            super::mask::MASK_SOP2_B32.contains(&op) && self.mask_b32_dst_half(&a[0], &a[1..3]).0;
        let bitwise = matches!(
            op,
            "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32" | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32"
        );
        let is_mask =
            bitwise && (to_mask || self.holds_lane_mask(&a[1]) || self.holds_lane_mask(&a[2]));
        let (xv, yv) = (self.imm_val(&a[1]), self.imm_val(&a[2]));
        let mut val = None;
        if let (Some(x), Some(y), false) = (xv, yv, is_mask) {
            match op {
                "s_xor_b32" => {
                    let v = x ^ y;
                    let r = self.cu(v);
                    self.dst(&a[0], &r)?;
                    self.remember(&a[0], Some(v));
                    let c = self.cu(u32::from(v != 0));
                    self.emit(format!("OpStore %scc {c}"));
                    return Ok(());
                }
                "s_andn2_b32" => val = Some(x & !y),
                "s_orn2_b32" => val = Some(x | !y),
                "s_nand_b32" => val = Some(!(x & y)),
                "s_nor_b32" => val = Some(!(x | y)),
                "s_xnor_b32" => val = Some(!(x ^ y)),
                "s_min_u32" => val = Some(x.min(y)),
                "s_max_u32" => val = Some(x.max(y)),
                "s_add_i32" => val = Some(x.wrapping_add(y)),
                "s_sub_i32" => val = Some(x.wrapping_sub(y)),
                _ => {}
            }
        }
        let (x, y) = self.sop2_b32_srcs(op, a)?;
        let r = self.tmp();
        match op {
            "s_cselect_b32" => {
                let (c, b) = (self.tmp(), self.tmp());
                self.emit(format!("{c} = OpLoad %uint %scc"));
                let z = self.cu(0);
                self.emit(format!("{b} = OpINotEqual %bool {c} {z}"));
                self.emit(format!("{r} = OpSelect %uint {b} {x} {y}"));
            }
            "s_andn2_b32" | "s_orn2_b32" => {
                let n = self.tmp();
                self.emit(format!("{n} = OpNot %uint {y}"));
                let k = if op == "s_andn2_b32" {
                    "OpBitwiseAnd"
                } else {
                    "OpBitwiseOr"
                };
                self.emit(format!("{r} = {k} %uint {x} {n}"));
            }
            "s_min_u32" | "s_max_u32" => {
                let k = if op == "s_min_u32" { "UMin" } else { "UMax" };
                self.emit(format!("{r} = OpExtInst %uint %glsl {k} {x} {y}"));
            }
            "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" => {
                let t = self.tmp();
                let k = match op {
                    "s_nand_b32" => "OpBitwiseAnd",
                    "s_nor_b32" => "OpBitwiseOr",
                    _ => "OpBitwiseXor",
                };
                self.emit(format!("{t} = {k} %uint {x} {y}"));
                self.emit(format!("{r} = OpNot %uint {t}"));
            }
            _ => {
                let k = match op {
                    "s_add_i32" => "OpIAdd",
                    "s_sub_i32" => "OpISub",
                    _ => "OpBitwiseXor",
                };
                self.emit(format!("{r} = {k} %uint {x} {y}"));
            }
        }
        self.store_b32_mask_dst(&a[0], &r, to_mask)?;
        match op {
            "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32" | "s_nand_b32" | "s_nor_b32"
            | "s_xnor_b32" => self.scc_logic(a, &r)?,
            "s_add_i32" | "s_sub_i32" => self.scc_add_overflow(&x, &y, &r, op == "s_sub_i32"),
            "s_min_u32" | "s_max_u32" => {
                let b = self.tmp();
                let k = if op == "s_min_u32" {
                    "OpULessThan"
                } else {
                    "OpUGreaterThan"
                };
                self.emit(format!("{b} = {k} %bool {x} {y}"));
                self.set_scc(&b);
            }
            _ => {}
        }
        self.remember(&a[0], val);
        Ok(())
    }
}

impl Gen {
    /// `s_pack_ll/lh/hh_b32_b16`: the low half from S0, the high half from S1.
    pub(super) fn s_pack(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let hh = op == "s_pack_hh_b32_b16";
        let ll = op == "s_pack_ll_b32_b16";
        let val = match (self.imm_val(&a[1]), self.imm_val(&a[2])) {
            (Some(x), Some(y)) => {
                let lo = if hh { x >> 16 } else { x & 0xFFFF };
                let hi = if ll {
                    (y & 0xFFFF) << 16
                } else {
                    y & 0xFFFF_0000
                };
                Some(lo | hi)
            }
            _ => None,
        };
        let (x, y) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
        let (lo, hi, r) = (self.tmp(), self.tmp(), self.tmp());
        if hh {
            let c = self.cu(16);
            self.emit(format!("{lo} = OpShiftRightLogical %uint {x} {c}"));
        } else {
            let c = self.cu(0xFFFF);
            self.emit(format!("{lo} = OpBitwiseAnd %uint {x} {c}"));
        }
        if ll {
            let c = self.cu(16);
            self.emit(format!("{hi} = OpShiftLeftLogical %uint {y} {c}"));
        } else {
            let c = self.cu(0xFFFF_0000);
            self.emit(format!("{hi} = OpBitwiseAnd %uint {y} {c}"));
        }
        self.emit(format!("{r} = OpBitwiseOr %uint {lo} {hi}"));
        self.dst(&a[0], &r)?;
        self.remember(&a[0], val);
        Ok(())
    }
}

impl Gen {
    /// `s_bitcmp0/1_b32/b64`: SCC = whether bit S1 of S0 is 0 / 1 (`bitcmp`; lane-mask operands refused).
    pub(super) fn bitcmp(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let is_64 = op.ends_with("b64");
        let one = op.starts_with("s_bitcmp1");
        // Beyond Python: a lane mask's bit is a lane's vote, so the wave gathers its mask as real bits first.
        let gathered = if self.holds_lane_mask(&a[0]) {
            let half = if self.wave64 { self.mask_half(&a[0]) } else { None };
            let (wlo, whi) = self.wave_mask(&a[0])?;
            Some(if is_64 {
                (wlo, Some(whi))
            } else if half == Some(Half::Hi) {
                (whi, None)
            } else {
                (wlo, None)
            })
        } else {
            None
        };
        let (lo, hi) = if let Some(g) = gathered { g } else { match a[0].kind {
            Kind::Sgpr { r, n: 2 } if is_64 => (
                self.load_reg(File::Sgpr, r),
                Some(self.load_reg(File::Sgpr, r + 1)),
            ),
            Kind::Imm(v) if is_64 => {
                let v = v as u64;
                (self.cu(v as u32), Some(self.cu((v >> 32) as u32)))
            }
            _ if is_64 => return Err(Unsupported("rust: s_bitcmp mask source".into())),
            _ => (self.src_u(&a[0])?, None),
        } };
        let sh = self.src_u(&a[1])?;
        let m = self.tmp();
        let c = self.cu(if is_64 { 63 } else { 31 });
        self.emit(format!("{m} = OpBitwiseAnd %uint {sh} {c}"));
        let (word, sh32) = match hi {
            Some(hi) => {
                let is_hi = self.tmp();
                let c32 = self.cu(32);
                self.emit(format!("{is_hi} = OpUGreaterThanEqual %bool {m} {c32}"));
                let word = self.tmp();
                self.emit(format!("{word} = OpSelect %uint {is_hi} {hi} {lo}"));
                let sh32 = self.tmp();
                let c31 = self.cu(31);
                self.emit(format!("{sh32} = OpBitwiseAnd %uint {m} {c31}"));
                (word, sh32)
            }
            None => (lo, m),
        };
        let (shifted, bit) = (self.tmp(), self.tmp());
        self.emit(format!(
            "{shifted} = OpShiftRightLogical %uint {word} {sh32}"
        ));
        let c1 = self.cu(1);
        self.emit(format!("{bit} = OpBitwiseAnd %uint {shifted} {c1}"));
        let cond = self.tmp();
        let k = if one { "OpINotEqual" } else { "OpIEqual" };
        let z = self.cu(0);
        self.emit(format!("{cond} = {k} %bool {bit} {z}"));
        let res = self.tmp();
        self.emit(format!("{res} = OpSelect %uint {cond} {c1} {z}"));
        self.emit(format!("OpStore %scc {res}"));
        Ok(())
    }
}

impl Gen {
    pub(super) fn is_mask_op(&self, x: &Operand) -> bool {
        self.holds_lane_mask(x)
            || matches!(&x.kind, Kind::Special(t) if t.starts_with("exec") || t.starts_with("vcc"))
    }

    /// The two dwords of 64-bit SALU data (`src64_data`).
    pub(super) fn src64_data(&mut self, s: &Operand, op: &str) -> Result<(String, String), Unsupported> {
        match &s.kind {
            Kind::Sgpr { r, n: 2 } => Ok((
                self.load_reg(File::Sgpr, *r),
                self.load_reg(File::Sgpr, r + 1),
            )),
            Kind::Imm(v) => {
                let v = *v as u64;
                Ok((self.cu(v as u32), self.cu((v >> 32) as u32)))
            }
            Kind::Special(t) if t == "null" => Ok((self.cu(0), self.cu(0))),
            _ => Err(Unsupported(format!("{op} source"))),
        }
    }

    /// Stores 64-bit SALU data to an SGPR pair (`dst64_data`).
    pub(super) fn dst64_data(
        &mut self,
        d: &Operand,
        lo: &str,
        hi: &str,
        op: &str,
        allow_null: bool,
    ) -> Result<(), Unsupported> {
        match &d.kind {
            Kind::Special(t) if allow_null && t == "null" => Ok(()),
            Kind::Sgpr { r, n: 2 } => {
                self.store_reg(File::Sgpr, *r, lo);
                self.store_reg(File::Sgpr, r + 1, hi);
                Ok(())
            }
            _ => Err(Unsupported(format!("{op} destination"))),
        }
    }

    /// `s_and/or/xor/andn2/orn2/nand/nor/xnor_b64` and `s_cselect_b64` on 64-bit data; lane masks refused.
    pub(super) fn logic_b64(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let dst_mask =
            matches!(&a[0].kind, Kind::Special(t) if t.starts_with("exec") || t.starts_with("vcc"));
        if dst_mask || self.is_mask_op(&a[1]) || self.is_mask_op(&a[2]) {
            let (x, mut y) = (self.mask_src(&a[1], true)?, self.mask_src(&a[2], true)?);
            if op == "s_cselect_b64" {
                let (c, b, r) = (self.tmp(), self.tmp(), self.tmp());
                self.emit(format!("{c} = OpLoad %uint %scc"));
                let z = self.cu(0);
                self.emit(format!("{b} = OpINotEqual %bool {c} {z}"));
                self.emit(format!("{r} = OpSelect %uint {b} {x} {y}"));
                return self.mask_dst(&a[0], &r);
            }
            let kind = op.split('_').nth(1).unwrap_or_default();
            let k = match kind {
                "and" | "andn2" | "nand" => "OpBitwiseAnd",
                "or" | "orn2" | "nor" => "OpBitwiseOr",
                _ => "OpBitwiseXor",
            };
            let mut r = self.tmp();
            if op.ends_with("n2_b64") {
                let n = self.tmp();
                self.emit(format!("{n} = OpNot %uint {y}"));
                y = n;
            }
            self.emit(format!("{r} = {k} %uint {x} {y}"));
            if matches!(kind, "nand" | "nor" | "xnor") {
                let t = r;
                r = self.tmp();
                self.emit(format!("{r} = OpNot %uint {t}"));
            }
            self.mask_dst(&a[0], &r)?;
            self.scc_from_mask(&r);
            return Ok(());
        }
        if op == "s_cselect_b64" {
            if !matches!(a[0].kind, Kind::Sgpr { n: 2, .. }) {
                return Err(Unsupported("s_cselect_b64 destination".into()));
            }
            let ((lo1, hi1), (lo2, hi2)) =
                (self.src64_data(&a[1], op)?, self.src64_data(&a[2], op)?);
            let (c, b, rlo, rhi) = (self.tmp(), self.tmp(), self.tmp(), self.tmp());
            self.emit(format!("{c} = OpLoad %uint %scc"));
            let z = self.cu(0);
            self.emit(format!("{b} = OpINotEqual %bool {c} {z}"));
            self.emit(format!("{rlo} = OpSelect %uint {b} {lo1} {lo2}"));
            self.emit(format!("{rhi} = OpSelect %uint {b} {hi1} {hi2}"));
            return self.dst64_data(&a[0], &rlo, &rhi, op, false);
        }
        let kind = op.split('_').nth(1).unwrap_or_default();
        let k = match kind {
            "and" | "andn2" | "nand" => "OpBitwiseAnd",
            "or" | "orn2" | "nor" => "OpBitwiseOr",
            _ => "OpBitwiseXor",
        };
        let inv = matches!(kind, "nand" | "nor" | "xnor");
        if !(matches!(a[0].kind, Kind::Sgpr { n: 2, .. })
            || matches!(&a[0].kind, Kind::Special(t) if t == "null"))
        {
            return Err(Unsupported(format!("{op} destination")));
        }
        let ((xlo, xhi), (mut ylo, mut yhi)) =
            (self.src64_data(&a[1], op)?, self.src64_data(&a[2], op)?);
        if op.ends_with("n2_b64") {
            let (nlo, nhi) = (self.tmp(), self.tmp());
            self.emit(format!("{nlo} = OpNot %uint {ylo}"));
            self.emit(format!("{nhi} = OpNot %uint {yhi}"));
            (ylo, yhi) = (nlo, nhi);
        }
        let (mut rlo, mut rhi) = (self.tmp(), self.tmp());
        self.emit(format!("{rlo} = {k} %uint {xlo} {ylo}"));
        self.emit(format!("{rhi} = {k} %uint {xhi} {yhi}"));
        if inv {
            let (tlo, thi) = (rlo, rhi);
            (rlo, rhi) = (self.tmp(), self.tmp());
            self.emit(format!("{rlo} = OpNot %uint {tlo}"));
            self.emit(format!("{rhi} = OpNot %uint {thi}"));
        }
        self.dst64_data(&a[0], &rlo, &rhi, op, true)?;
        let orr = self.tmp();
        self.emit(format!("{orr} = OpBitwiseOr %uint {rlo} {rhi}"));
        self.scc_nonzero(&orr);
        Ok(())
    }
}

/// `s_bitreplicate_b64_b32` of a 32-bit value: D[2i+1] = D[2i] = S0[i].
pub fn bitreplicate(x: u32) -> u64 {
    (0..32).fold(0u64, |d, i| d | (u64::from((x >> i) & 1) * 3) << (2 * i))
}

impl Gen {
    /// Zero-extended 16-bit half of `u` (`u16_half`).
    pub(super) fn u16_half_of(&mut self, u: &str, hi: bool) -> String {
        let h = self.tmp();
        if hi {
            let c = self.cu(16);
            self.emit(format!("{h} = OpShiftRightLogical %uint {u} {c}"));
        } else {
            let c = self.cu(0xFFFF);
            self.emit(format!("{h} = OpBitwiseAnd %uint {u} {c}"));
        }
        h
    }

    /// `s_bitreplicate_b64_b32`: D[2i+1] = D[2i] = S0[i]; SCC is not written. On scalar data as in Python. A
    /// constant into EXEC or VCC (a lane mask, refused by Python, rust-only) is replicated at translation time
    /// and gives each lane its bit of the 64-bit result.
    pub(super) fn s_bitreplicate(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let op = "s_bitreplicate_b64_b32";
        let (d, x) = (&a[0], &a[1]);
        let d_mask =
            matches!(&d.kind, Kind::Special(t) if t.starts_with("exec") || t.starts_with("vcc"));
        if d_mask || self.is_mask_op(x) {
            let Kind::Imm(k) = x.kind else {
                return Err(Unsupported(format!("{op} on a lane mask")));
            };
            if !matches!(&d.kind, Kind::Special(t) if t == "exec" || t == "vcc") {
                return Err(Unsupported(format!("{op} on a lane mask")));
            }
            let rep = bitreplicate(k as u32);
            let v = self.mask_src(&Operand::new(Kind::Imm(i128::from(rep))), true)?;
            return self.mask_dst(d, &v);
        }
        let w = self.src_u(x)?;
        let mut out = Vec::new();
        for hi in [false, true] {
            let mut t = self.u16_half_of(&w, hi);
            for (sh, m) in [
                (8, 0x00FF_00FF),
                (4, 0x0F0F_0F0F),
                (2, 0x3333_3333),
                (1, 0x5555_5555),
            ] {
                let [u, o, n] = std::array::from_fn(|_| self.tmp());
                let c = self.cu(sh);
                self.emit(format!("{u} = OpShiftLeftLogical %uint {t} {c}"));
                self.emit(format!("{o} = OpBitwiseOr %uint {t} {u}"));
                let c = self.cu(m);
                self.emit(format!("{n} = OpBitwiseAnd %uint {o} {c}"));
                t = n;
            }
            let (u, r) = (self.tmp(), self.tmp());
            let c = self.cu(1);
            self.emit(format!("{u} = OpShiftLeftLogical %uint {t} {c}"));
            self.emit(format!("{r} = OpBitwiseOr %uint {t} {u}"));
            out.push(r);
        }
        self.dst64_data(d, &out[0], &out[1], op, false)
    }
}

#[cfg(test)]
mod bitreplicate_tests {
    use super::*;

    /// `s_mov_b64 s[52:53], vcc` after `s_getpc_b64 vcc` copies the address pair; a lane mask in VCC keeps the
    /// lane-bit copy in both halves.
    #[test]
    fn mov64_from_vcc_data_is_the_pair() {
        let copy = |data: bool| {
            let mut g = Gen::new("cs", false, false);
            g.wave64 = true;
            g.vcc_data = data;
            g.mov64(
                &Operand::new(Kind::Sgpr { r: 52, n: 2 }),
                &Operand::new(Kind::Special("vcc".into())),
            )
            .expect("mov64");
            g.body.join("
")
        };
        let pair = copy(true);
        assert!(pair.contains("OpLoad %uint %vcc_hi"), "{pair}");
        let mask = copy(false);
        assert!(!mask.contains("%vcc_hi"), "{mask}");
    }

    /// lib_ms_12985: `s_mov_b64 vcc, s[62:63]` of a data pair keeps both words (%vcc / %vcc_hi); a mask pair is
    /// this lane's bit. Where VCC is data on every path, `s_mov_b64 s[a:b], vcc` copies the pair and a mask read
    /// takes this lane's bit of the 64-bit value.
    #[test]
    fn vcc_holds_a_data_pair() {
        let gen = || {
            let mut g = Gen::new("cs", false, false);
            g.wave64 = true;
            g.cs = Some(super::super::CsInfo { user: 2, tgid: vec![0], tid: 0, size: [64, 1, 1], tg_size: false });
            g.lanes.vcc_data = vec![vec![false]];
            g
        };
        let (vcc, pair) = (Operand::new(Kind::Special("vcc".into())), Operand::new(Kind::Sgpr { r: 62, n: 2 }));
        let mut g = gen();
        g.mov64(&vcc, &pair).expect("mov64");
        let body = g.body.join("\n");
        assert!(body.contains("OpStore %vcc_hi"), "{body}");
        let mut g = gen();
        g.cur_masks.insert(MaskReg::Sgpr(62), crate::lane_masks::MaskKind::Lo);
        g.cur_masks.insert(MaskReg::Sgpr(63), crate::lane_masks::MaskKind::Hi);
        g.mov64(&vcc, &pair).expect("mov64");
        let body = g.body.join("\n");
        assert!(!body.contains("%vcc_hi"), "a mask pair: {body}");
        let mut g = gen();
        g.lanes.vcc_data.clear();
        g.mov64(&vcc, &pair).expect("mov64");
        assert!(!g.body.join("\n").contains("%vcc_hi"), "RC_NO_VCC_DATA: the old lane-bit write");
        let mut g = gen();
        g.cur_vcc_data = true;
        g.mov64(&pair, &vcc).expect("mov64");
        let m = g.mask_src(&vcc, true).expect("mask_src");
        let body = g.body.join("\n");
        assert_eq!(body.matches("OpLoad %uint %vcc_hi").count(), 2, "{body}");
        assert!(body.contains(&format!("{m} = OpSelect")), "{body}");
    }

    #[test]
    fn replicates_each_bit() {
        assert_eq!(bitreplicate(0xf000f), 0x0000_00ff_0000_00ff);
        assert_eq!(bitreplicate(0x30003), 0x0000_000f_0000_000f);
        assert_eq!(bitreplicate(0xff00ff), 0x0000_ffff_0000_ffff);
        assert_eq!(bitreplicate(0x8000_0000), 0xc000_0000_0000_0000);
    }

    #[test]
    fn exec_from_a_constant_is_a_lane_mask() {
        let mut g = Gen::new("cs", false, false);
        g.wave64 = true;
        g.cs = Some(super::super::CsInfo {
            user: 2,
            tgid: vec![0],
            tid: 0,
            size: [64, 1, 1],
            tg_size: false,
        });
        g.s_bitreplicate(&[
            Operand::new(Kind::Special("exec".into())),
            Operand::new(Kind::Imm(0xf000f)),
        ])
        .expect("bitreplicate");
        let body = g.body.join("\n");
        // 0xff in both halves: the same word for every lane, its bit by lane & 31.
        assert!(body.contains("OpCopyObject %uint %cff"), "{body}");
        assert!(body.contains("OpStore %active"), "{body}");
    }
}

impl Gen {
    /// `s_not_b64`: a lane mask (EXEC/VCC destination or mask source) per lane, else 64-bit data; SCC = D != 0.
    pub(super) fn s_not_b64(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let dst_mask =
            matches!(&a[0].kind, Kind::Special(t) if t.starts_with("exec") || t.starts_with("vcc"));
        if dst_mask || self.is_mask_op(&a[1]) {
            let v = self.mask_src(&a[1], true)?;
            let r = self.tmp();
            self.emit(format!("{r} = OpNot %uint {v}"));
            self.mask_dst(&a[0], &r)?;
            self.scc_from_mask(&r);
            return Ok(());
        }
        if !matches!(&a[0].kind, Kind::Sgpr { n: 2, .. })
            && !matches!(&a[0].kind, Kind::Special(t) if t == "null")
        {
            return Err(Unsupported("s_not_b64 destination".into()));
        }
        let (vlo, vhi) = self.src64_data(&a[1], "s_not_b64")?;
        let (rlo, rhi) = (self.tmp(), self.tmp());
        self.emit(format!("{rlo} = OpNot %uint {vlo}"));
        self.emit(format!("{rhi} = OpNot %uint {vhi}"));
        self.dst64_data(&a[0], &rlo, &rhi, "s_not_b64", true)?;
        let orr = self.tmp();
        self.emit(format!("{orr} = OpBitwiseOr %uint {rlo} {rhi}"));
        self.scc_nonzero(&orr);
        Ok(())
    }

    /// `s_bcnt0/1_i32_b32/b64`: count of zero / one bits (of a whole-wave lane mask, or data); SCC = D != 0.
    pub(super) fn s_bcnt(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let b64 = op.ends_with("b64");
        let (mut lo, mut hi);
        if self.holds_lane_mask(&a[1]) {
            (lo, hi) = self.wave_mask(&a[1])?;
            if !b64 && self.wave64 {
                if let Some(h) = self.mask_half(&a[1]) {
                    lo = if h == Half::Hi { hi.clone() } else { lo };
                    hi = self.cu(0);
                }
            }
        } else if b64 && matches!(&a[1].kind, Kind::Sgpr { n: 2, .. } | Kind::Imm(_)) {
            (lo, hi) = self.src64_data(&a[1], op)?;
        } else if b64 {
            lo = self.mask_src(&a[1], true)?;
            hi = self.cu(0);
        } else {
            lo = self.src_u(&a[1])?;
            hi = self.cu(0);
        }
        if op.contains("bcnt0") {
            let nlo = self.tmp();
            self.emit(format!("{nlo} = OpNot %uint {lo}"));
            lo = nlo;
            if b64 {
                let nhi = self.tmp();
                self.emit(format!("{nhi} = OpNot %uint {hi}"));
                hi = nhi;
            }
        }
        let (c1, c2, mut r) = (self.tmp(), self.tmp(), self.tmp());
        self.emit(format!("{c1} = OpBitCount %uint {lo}"));
        if b64 || op.contains("bcnt1") {
            self.emit(format!("{c2} = OpBitCount %uint {hi}"));
            self.emit(format!("{r} = OpIAdd %uint {c1} {c2}"));
        } else {
            r = c1;
        }
        self.dst(&a[0], &r)?;
        let z = self.tmp();
        let nz = self.tmp_bool_nz(&r);
        let (c1, c0) = (self.cu(1), self.cu(0));
        self.emit(format!("{z} = OpSelect %uint {nz} {c1} {c0}"));
        self.emit("OpStore %scc ".to_string() + &z);
        Ok(())
    }
}

impl Gen {
    /// `s_ff1/ff0_i32_b32/b64`: the lowest set (ff1) or clear (ff0) bit, -1 when none.
    pub(super) fn s_ff(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let b64 = op.ends_with("b64");
        let (mut lo, mut hi);
        if self.holds_lane_mask(&a[1]) {
            (lo, hi) = self.wave_mask(&a[1])?;
            if !b64 && self.wave64 {
                if let Some(h) = self.mask_half(&a[1]) {
                    lo = if h == Half::Hi { hi.clone() } else { lo };
                    hi = self.cu(0);
                }
            }
        } else if !b64 {
            lo = self.src_u(&a[1])?;
            hi = self.cu(0);
        } else if matches!(a[1].kind, Kind::Imm(_)) {
            (lo, hi) = self.src64_data(&a[1], op)?;
        } else if let Kind::Sgpr { r, n: 2 } = a[1].kind {
            lo = self.load_reg(File::Sgpr, r);
            hi = self.load_reg(File::Sgpr, r + 1);
        } else {
            lo = self.mask_src(&a[1], true)?;
            hi = self.cu(0);
        }
        if op.contains("ff0") {
            let nlo = self.tmp();
            self.emit(format!("{nlo} = OpNot %uint {lo}"));
            lo = nlo;
            if b64 {
                let nhi = self.tmp();
                self.emit(format!("{nhi} = OpNot %uint {hi}"));
                hi = nhi;
            }
        }
        let [l, h, hp, lz, r] = std::array::from_fn(|_| self.tmp());
        let li = self.as_int(&lo);
        self.emit(format!("{l} = OpExtInst %int %glsl FindILsb {li}"));
        let r = if b64 {
            let hii = self.as_int(&hi);
            self.emit(format!("{h} = OpExtInst %int %glsl FindILsb {hii}"));
            let hu = self.tmp();
            self.emit(format!("{hu} = OpBitcast %uint {h}"));
            let hz = self.tmp();
            let c0 = self.cu(0);
            self.emit(format!("{hz} = OpIEqual %bool {hi} {c0}"));
            let c32 = self.cu(32);
            self.emit(format!("{hp} = OpIAdd %uint {hu} {c32}"));
            let hsel = self.tmp();
            let call = self.cu(0xFFFF_FFFF);
            self.emit(format!("{hsel} = OpSelect %uint {hz} {call} {hp}"));
            let c0 = self.cu(0);
            self.emit(format!("{lz} = OpIEqual %bool {lo} {c0}"));
            let lu = self.tmp();
            self.emit(format!("{lu} = OpBitcast %uint {l}"));
            self.emit(format!("{r} = OpSelect %uint {lz} {hsel} {lu}"));
            r
        } else {
            let lu = self.tmp();
            self.emit(format!("{lu} = OpBitcast %uint {l}"));
            lu
        };
        self.dst(&a[0], &r)
    }

    /// `s_lshl_b64`, `s_lshr_b64`, `s_ashr_i64` on an SGPR pair by (S1 & 63); SCC = D != 0.
    pub(super) fn shift64(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let Kind::Sgpr { r: dr, n: 2 } = a[0].kind else {
            return Err(Unsupported(format!("{op} destination")));
        };
        let (lo, hi) = match a[1].kind {
            Kind::Sgpr { r, n: 2 } => (
                self.load_reg(File::Sgpr, r),
                self.load_reg(File::Sgpr, r + 1),
            ),
            Kind::Imm(v) => {
                let v = v as u64;
                (self.cu(v as u32), self.cu((v >> 32) as u32))
            }
            _ => return Err(Unsupported(format!("{op} source"))),
        };
        let sh = self.src_u(&a[2])?;
        let [l64, h64, t, v64, m, s64, r, rlo, rh, rhi] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{l64} = OpUConvert %ulong {lo}"));
        self.emit(format!("{h64} = OpUConvert %ulong {hi}"));
        self.emit(format!("{t} = OpShiftLeftLogical %ulong {h64} %c64_32"));
        self.emit(format!("{v64} = OpBitwiseOr %ulong {t} {l64}"));
        let c = self.cu(63);
        self.emit(format!("{m} = OpBitwiseAnd %uint {sh} {c}"));
        self.emit(format!("{s64} = OpUConvert %ulong {m}"));
        match op {
            "s_ashr_i64" => {
                let (vs64, rs64) = (self.tmp(), self.tmp());
                self.emit(format!("{vs64} = OpBitcast %long {v64}"));
                self.emit(format!(
                    "{rs64} = OpShiftRightArithmetic %long {vs64} {s64}"
                ));
                self.emit(format!("{r} = OpBitcast %ulong {rs64}"));
            }
            "s_lshl_b64" => self.emit(format!("{r} = OpShiftLeftLogical %ulong {v64} {s64}")),
            _ => self.emit(format!("{r} = OpShiftRightLogical %ulong {v64} {s64}")),
        }
        self.emit(format!("{rlo} = OpUConvert %uint {r}"));
        self.emit(format!("{rh} = OpShiftRightLogical %ulong {r} %c64_32"));
        self.emit(format!("{rhi} = OpUConvert %uint {rh}"));
        self.store_reg(File::Sgpr, dr, &rlo);
        self.store_reg(File::Sgpr, dr + 1, &rhi);
        let (_nz, z) = (self.tmp(), self.tmp());
        let orr = self.tmp();
        self.emit(format!("{orr} = OpBitwiseOr %uint {rlo} {rhi}"));
        let b = self.tmp_bool_nz(&orr);
        let (c1, c0) = (self.cu(1), self.cu(0));
        self.emit(format!("{z} = OpSelect %uint {b} {c1} {c0}"));
        self.emit(format!("OpStore %scc {z}"));
        self.uses_psb = true;
        Ok(())
    }

    /// `v_bfi_b32`: D = (S0 & S1) | (~S0 & S2), a constant contiguous mask as one bitfield insert.
    pub(super) fn v_bfi(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let mask = if a[1].sdwa_sel.is_some() {
            None
        } else {
            self.imm_val(&a[1])
        };
        let mut y = self.src_u(&a[2])?;
        let z = self.src_u(&a[3])?;
        if mask == Some(0) {
            return self.dst(&a[0], &z);
        }
        if mask == Some(0xFFFF_FFFF) {
            return self.dst(&a[0], &y);
        }
        let (x, n) = if let Some(mask) = mask {
            let offset = mask.trailing_zeros();
            let width = mask.count_ones();
            if u64::from(mask) == ((1u64 << width) - 1) << offset {
                if offset != 0 {
                    let shifted = self.tmp();
                    let c = self.cu(offset);
                    self.emit(format!("{shifted} = OpShiftRightLogical %uint {y} {c}"));
                    y = shifted;
                }
                let r = self.tmp();
                let (co, cw) = (self.cu(offset), self.cu(width));
                self.emit(format!("{r} = OpBitFieldInsert %uint {z} {y} {co} {cw}"));
                return self.dst(&a[0], &r);
            }
            (self.cu(mask), self.cu(!mask))
        } else {
            let x = self.src_u(&a[1])?;
            let n = self.tmp();
            self.emit(format!("{n} = OpNot %uint {x}"));
            (x, n)
        };
        let [p, q, r] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{p} = OpBitwiseAnd %uint {x} {y}"));
        self.emit(format!("{q} = OpBitwiseAnd %uint {n} {z}"));
        self.emit(format!("{r} = OpBitwiseOr %uint {p} {q}"));
        self.dst(&a[0], &r)
    }

    /// `v_cvt_pkrtz_f16_f32`: two f32 as f16 toward zero, packed low | high << 16.
    pub(super) fn cvt_pkrtz(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let (x, y) = (self.src_f(&a[1])?, self.src_f(&a[2])?);
        let lo = self.f16_bits(&x, true, false, None);
        let hi = self.f16_bits(&y, true, false, None);
        let (sh, r) = (self.tmp(), self.tmp());
        let c = self.cu(16);
        self.emit(format!("{sh} = OpShiftLeftLogical %uint {hi} {c}"));
        self.emit(format!("{r} = OpBitwiseOr %uint {lo} {sh}"));
        self.dst(&a[0], &r)
    }
}

impl Gen {
    /// `v_ffbl_b32`, `v_ffbh_u32`, `s_flbit_i32_b32` and a plain-value `s_ff1_i32_b32`: lowest set bit, or
    /// leading zeros from the top, -1 when the value is 0.
    pub(super) fn ffb(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let x = if op == "s_flbit_i32_b32" && self.holds_lane_mask(&a[1]) {
            self.scalar_word(&a[1])?
        } else {
            self.src_u(&a[1])?
        };
        let r = self.tmp();
        if op == "v_ffbl_b32" || op == "s_ff1_i32_b32" {
            let ri = self.tmp();
            let xi = self.as_int(&x);
            self.emit(format!("{ri} = OpExtInst %int %glsl FindILsb {xi}"));
            self.emit(format!("{r} = OpBitcast %uint {ri}"));
        } else {
            let [m, z, d] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{m} = OpExtInst %int %glsl FindUMsb {x}"));
            let mu = self.tmp();
            self.emit(format!("{mu} = OpBitcast %uint {m}"));
            let c = self.cu(31);
            self.emit(format!("{d} = OpISub %uint {c} {mu}"));
            let c = self.cu(0);
            self.emit(format!("{z} = OpIEqual %bool {x} {c}"));
            let c = self.cu(0xFFFF_FFFF);
            self.emit(format!("{r} = OpSelect %uint {z} {c} {d}"));
        }
        self.dst(&a[0], &r)
    }
}

impl Gen {
    /// `s_min_i32`, `s_max_i32`: signed; SCC = S0 was chosen (strictly). Constant operands fold.
    pub(super) fn s_minmax_i32(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let min = op == "s_min_i32";
        if let (Some(xv), Some(yv)) = (self.imm_val(&a[1]), self.imm_val(&a[2])) {
            let (xi, yi) = (xv as i32, yv as i32);
            let (val, scc) = if min {
                (if xi < yi { xi } else { yi }, xi < yi)
            } else {
                (if xi > yi { xi } else { yi }, xi > yi)
            };
            let val = val as u32;
            let r = self.cu(val);
            self.dst(&a[0], &r)?;
            self.remember(&a[0], Some(val));
            let c = self.cu(u32::from(scc));
            self.emit(format!("OpStore %scc {c}"));
            return Ok(());
        }
        let (x, y) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
        let r = self.tmp();
        let f = if min { "SMin" } else { "SMax" };
        self.emit(format!("{r} = OpExtInst %uint %glsl {f} {x} {y}"));
        self.dst(&a[0], &r)?;
        let (c, z) = (self.tmp(), self.tmp());
        let (xi, yi) = (self.as_int(&x), self.as_int(&y));
        let k = if min { "OpSLessThan" } else { "OpSGreaterThan" };
        self.emit(format!("{c} = {k} %bool {xi} {yi}"));
        let (c1, c0) = (self.cu(1), self.cu(0));
        self.emit(format!("{z} = OpSelect %uint {c} {c1} {c0}"));
        self.emit(format!("OpStore %scc {z}"));
        Ok(())
    }

    /// `s_abs_i32`: SCC = D != 0. A constant folds.
    pub(super) fn s_abs_i32(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        if let Some(xv) = self.imm_val(&a[1]) {
            let val = (xv as i32).unsigned_abs();
            let r = self.cu(val);
            self.dst(&a[0], &r)?;
            self.remember(&a[0], Some(val));
            let c = self.cu(u32::from(val != 0));
            self.emit(format!("OpStore %scc {c}"));
            return Ok(());
        }
        let x = self.src_u(&a[1])?;
        let [i, ab, r, nz, sc] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{i} = OpBitcast %int {x}"));
        self.emit(format!("{ab} = OpExtInst %int %glsl SAbs {i}"));
        self.emit(format!("{r} = OpBitcast %uint {ab}"));
        let c = self.cu(0);
        self.emit(format!("{nz} = OpINotEqual %bool {r} {c}"));
        let (c1, c0) = (self.cu(1), self.cu(0));
        self.emit(format!("{sc} = OpSelect %uint {nz} {c1} {c0}"));
        self.dst(&a[0], &r)?;
        self.emit(format!("OpStore %scc {sc}"));
        Ok(())
    }

    /// `s_bitset0_b32` / `s_bitset1_b32`: clear / set bit (S0 & 31) of D.
    pub(super) fn s_bitset_b32(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let b = self.src_u(&a[1])?;
        let [m, sh, n, r] = std::array::from_fn(|_| self.tmp());
        let c = self.cu(31);
        self.emit(format!("{m} = OpBitwiseAnd %uint {b} {c}"));
        let c = self.cu(1);
        self.emit(format!("{sh} = OpShiftLeftLogical %uint {c} {m}"));
        if op == "s_bitset1_b32" {
            let d = self.src_u(&a[0])?;
            self.emit(format!("{n} = OpCopyObject %uint {d}"));
            self.emit(format!("{r} = OpBitwiseOr %uint {n} {sh}"));
        } else {
            self.emit(format!("{n} = OpNot %uint {sh}"));
            let d = self.src_u(&a[0])?;
            self.emit(format!("{r} = OpBitwiseAnd %uint {d} {n}"));
        }
        self.dst(&a[0], &r)
    }

    /// `v_not_b32`.
    pub(super) fn v_not(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let x = self.src_u(&a[1])?;
        let r = self.tmp();
        self.emit(format!("{r} = OpNot %uint {x}"));
        self.dst(&a[0], &r)
    }

    /// `v_mul_legacy_f32`: 0 * anything is +0, denormals flushed in and out; omod turns -0 into +0.
    pub(super) fn mul_legacy(&mut self, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let x0 = self.src_f(&a[1])?;
        let x = self.flush_f32(&x0);
        let y0 = self.src_f(&a[2])?;
        let y = self.flush_f32(&y0);
        let r = if self.compact {
            self.helper_call("mul_legacy", "%float", &["%float", "%float"], &[&x, &y], |g, p| {
                g.mul_legacy_core(&p[0], &p[1])
            })
        } else {
            self.mul_legacy_core(&x, &y)
        };
        let c = self.clamp_mods(&r, mods, true);
        let mut r = self.flush_f32(&c);
        if mods.iter().any(|m| matches!(m.as_str(), "mul:2" | "mul:4" | "div:2")) {
            let (z, pos) = (self.tmp(), self.tmp());
            self.emit(format!("{z} = OpFOrdEqual %bool {r} %f0"));
            self.emit(format!("{pos} = OpSelect %float {z} %f0 {r}"));
            r = pos;
        }
        let u = self.tou(&r);
        self.dst(&a[0], &u)
    }
}

impl Gen {
    /// The product of `v_mul_legacy_f32` of flushed `x`, `y` before output modifiers: flushed, +0 when an operand
    /// is zero.
    fn mul_legacy_core(&mut self, x: &str, y: &str) -> String {
        let [m, zx, zy, either, r] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{m} = OpFMul %float {x} {y}"));
        self.emit(format!("{zx} = OpFOrdEqual %bool {x} %f0"));
        self.emit(format!("{zy} = OpFOrdEqual %bool {y} %f0"));
        self.emit(format!("{either} = OpLogicalOr %bool {zx} {zy}"));
        let fm = self.flush_f32(&m);
        self.emit(format!("{r} = OpSelect %float {either} %f0 {fm}"));
        r
    }

    /// `s_absdiff_i32`: D = |S0 - S1| (the difference wraps first); SCC = D != 0.
    pub(super) fn s_absdiff(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        if let (Some(xv), Some(yv)) = (self.imm_val(&a[1]), self.imm_val(&a[2])) {
            let val = (xv.wrapping_sub(yv) as i32).unsigned_abs();
            let r = self.cu(val);
            self.dst(&a[0], &r)?;
            self.remember(&a[0], Some(val));
            let c = self.cu(u32::from(val != 0));
            self.emit(format!("OpStore %scc {c}"));
            return Ok(());
        }
        let (x, y) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
        let [d, ab, r] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{d} = OpISub %uint {x} {y}"));
        let di = self.as_int(&d);
        self.emit(format!("{ab} = OpExtInst %int %glsl SAbs {di}"));
        self.emit(format!("{r} = OpBitcast %uint {ab}"));
        self.dst(&a[0], &r)?;
        self.scc_nonzero(&r);
        Ok(())
    }

    /// `s_flbit_i32_b64` / `s_flbit_i32_i64`: leading zeros (or sign copies) of 64-bit data, -1 when none.
    pub(super) fn s_flbit64(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        // Beyond Python: a lane mask is gathered into the wave's real bits first.
        let gathered = if self.holds_lane_mask(&a[1]) {
            let full = self.is_full_wave_mask(&a[1]);
            Some(self.u64_halves(&a[1], full)?)
        } else {
            None
        };
        let (mut lo, mut hi) = if let Some(g) = gathered { g } else { match a[1].kind {
            Kind::Sgpr { r, n: 2 } => (self.load_reg(File::Sgpr, r), self.load_reg(File::Sgpr, r + 1)),
            Kind::Imm(v) => {
                let v = v as u64;
                (self.cu(v as u32), self.cu((v >> 32) as u32))
            }
            _ => return Err(Unsupported(format!("{op} source"))),
        } };
        if op == "s_flbit_i32_i64" {
            let [neg, nlo, nhi, slo, shi] = std::array::from_fn(|_| self.tmp());
            let hii = self.as_int(&hi);
            let z = self.cu(0);
            let zi = self.as_int(&z);
            self.emit(format!("{neg} = OpSLessThan %bool {hii} {zi}"));
            self.emit(format!("{nlo} = OpNot %uint {lo}"));
            self.emit(format!("{nhi} = OpNot %uint {hi}"));
            self.emit(format!("{slo} = OpSelect %uint {neg} {nlo} {lo}"));
            self.emit(format!("{shi} = OpSelect %uint {neg} {nhi} {hi}"));
            (lo, hi) = (slo, shi);
        }
        let [mh, ml, mhu, mlu, ch, cl, hz, lz, r0, r] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{mh} = OpExtInst %int %glsl FindUMsb {hi}"));
        self.emit(format!("{ml} = OpExtInst %int %glsl FindUMsb {lo}"));
        self.emit(format!("{mhu} = OpBitcast %uint {mh}"));
        self.emit(format!("{mlu} = OpBitcast %uint {ml}"));
        let c = self.cu(31);
        self.emit(format!("{ch} = OpISub %uint {c} {mhu}"));
        let c = self.cu(63);
        self.emit(format!("{cl} = OpISub %uint {c} {mlu}"));
        let c = self.cu(0);
        self.emit(format!("{hz} = OpIEqual %bool {hi} {c}"));
        let c = self.cu(0);
        self.emit(format!("{lz} = OpIEqual %bool {lo} {c}"));
        let c = self.cu(0xFFFF_FFFF);
        self.emit(format!("{r0} = OpSelect %uint {lz} {c} {cl}"));
        self.emit(format!("{r} = OpSelect %uint {hz} {r0} {ch}"));
        self.dst(&a[0], &r)
    }

    /// `v_ffbh_i32` / `s_flbit_i32`: bits from the top before the first one differing from the sign, -1 if none.
    pub(super) fn ffbh_i32(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let xu = if op == "s_flbit_i32" && self.holds_lane_mask(&a[1]) {
            self.scalar_word(&a[1])?
        } else {
            self.src_u(&a[1])?
        };
        let x = self.as_int(&xu);
        let [f, none, sub, r] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{f} = OpExtInst %int %glsl FindSMsb {x}"));
        let z = self.cu(0);
        let zi = self.as_int(&z);
        self.emit(format!("{none} = OpSLessThan %bool {f} {zi}"));
        let c = self.cu(31);
        let ci = self.as_int(&c);
        self.emit(format!("{sub} = OpISub %int {ci} {f}"));
        let subu = self.tmp();
        self.emit(format!("{subu} = OpBitcast %uint {sub}"));
        let c = self.cu(0xFFFF_FFFF);
        self.emit(format!("{r} = OpSelect %uint {none} {c} {subu}"));
        self.dst(&a[0], &r)
    }

    /// `s_sext_i32_i8` / `s_sext_i32_i16`: SCC is not written. A constant folds.
    pub(super) fn s_sext(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let i8_ = op.ends_with("i8");
        if let Some(xv) = self.imm_val(&a[1]) {
            let val = if i8_ { xv as u8 as i8 as i32 as u32 } else { xv as u16 as i16 as i32 as u32 };
            let r = self.cu(val);
            self.dst(&a[0], &r)?;
            self.remember(&a[0], Some(val));
            return Ok(());
        }
        let x = self.src_u(&a[1])?;
        let r = self.tmp();
        let (c0, cw) = (self.cu(0), self.cu(if i8_ { 8 } else { 16 }));
        self.emit(format!("{r} = OpBitFieldSExtract %uint {x} {c0} {cw}"));
        self.dst(&a[0], &r)
    }

    /// `v_bfm_b32`: D = ((1 << (S0 & 31)) - 1) << (S1 & 31), constants folded.
    pub(super) fn v_bfm(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let (w, o) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
        let width = if a[1].sdwa_sel.is_some() { None } else { self.imm_val(&a[1]) };
        let offset = if a[2].sdwa_sel.is_some() { None } else { self.imm_val(&a[2]) };
        let mask = if let Some(width) = width {
            let bits = ((1u64 << (width & 31)) - 1) as u32;
            if let Some(off) = offset {
                let c = self.cu(bits << (off & 31));
                return self.dst(&a[0], &c);
            }
            if bits == 0 {
                let c = self.cu(0);
                return self.dst(&a[0], &c);
            }
            self.cu(bits)
        } else {
            let [wm, one, mask] = std::array::from_fn(|_| self.tmp());
            let c = self.cu(31);
            self.emit(format!("{wm} = OpBitwiseAnd %uint {w} {c}"));
            let c = self.cu(1);
            self.emit(format!("{one} = OpShiftLeftLogical %uint {c} {wm}"));
            let c = self.cu(1);
            self.emit(format!("{mask} = OpISub %uint {one} {c}"));
            mask
        };
        let shift = match offset {
            None => {
                let s = self.tmp();
                let c = self.cu(31);
                self.emit(format!("{s} = OpBitwiseAnd %uint {o} {c}"));
                s
            }
            Some(off) if off & 31 != 0 => self.cu(off & 31),
            Some(_) => return self.dst(&a[0], &mask),
        };
        let r = self.tmp();
        self.emit(format!("{r} = OpShiftLeftLogical %uint {mask} {shift}"));
        self.dst(&a[0], &r)
    }

    /// `v_cvt_pk_u8_f32`: S0 to u8 (nearest even, clamped, NaN -> 0) inserted at byte S1 of S2.
    pub(super) fn cvt_pk_u8(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let (x, byte, base) = (self.src_f(&a[1])?, self.src_u(&a[2])?, self.src_u(&a[3])?);
        let [c, rn, u, sh, mask, nmask, keep, ins, r] = std::array::from_fn(|_| self.tmp());
        let [mag, not_nan, safe] = std::array::from_fn(|_| self.tmp());
        let xu = self.tou(&x);
        let k = self.cu(0x7FFF_FFFF);
        self.emit(format!("{mag} = OpBitwiseAnd %uint {xu} {k}"));
        let k = self.cu(0x7F80_0001);
        self.emit(format!("{not_nan} = OpULessThan %bool {mag} {k}"));
        self.emit(format!("{safe} = OpSelect %float {not_nan} {x} %f0"));
        let k = self.fconst(255.0);
        self.emit(format!("{c} = OpExtInst %float %glsl FClamp {safe} %f0 {k}"));
        self.emit(format!("{rn} = OpExtInst %float %glsl RoundEven {c}"));
        self.emit(format!("{u} = OpConvertFToU %uint {rn}"));
        let b3 = self.tmp();
        let k = self.cu(3);
        self.emit(format!("{b3} = OpBitwiseAnd %uint {byte} {k}"));
        let k = self.cu(8);
        self.emit(format!("{sh} = OpIMul %uint {b3} {k}"));
        let k = self.cu(0xFF);
        self.emit(format!("{mask} = OpShiftLeftLogical %uint {k} {sh}"));
        self.emit(format!("{nmask} = OpNot %uint {mask}"));
        self.emit(format!("{keep} = OpBitwiseAnd %uint {base} {nmask}"));
        self.emit(format!("{ins} = OpShiftLeftLogical %uint {u} {sh}"));
        self.emit(format!("{r} = OpBitwiseOr %uint {keep} {ins}"));
        self.dst(&a[0], &r)
    }

    /// `v_mul_i32_i24` / `v_mad_i32_i24`: signed 24-bit operands, low 32 bits (+ S2).
    pub(super) fn mul_i24(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let (x, y) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
        let [xs, ys, r] = std::array::from_fn(|_| self.tmp());
        let (c0, c24) = (self.cu(0), self.cu(24));
        self.emit(format!("{xs} = OpBitFieldSExtract %uint {x} {c0} {c24}"));
        self.emit(format!("{ys} = OpBitFieldSExtract %uint {y} {c0} {c24}"));
        self.emit(format!("{r} = OpIMul %uint {xs} {ys}"));
        if op == "v_mad_i32_i24" {
            let r2 = self.tmp();
            let z = self.src_u(&a[3])?;
            self.emit(format!("{r2} = OpIAdd %uint {r} {z}"));
            return self.dst(&a[0], &r2);
        }
        self.dst(&a[0], &r)
    }

    /// `v_pack_b32_f16`: two f16 halves (op_sel picks high ones), abs then neg as bit moves.
    pub(super) fn pack_b32_f16(&mut self, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let (sb, _) = super::valu::opsel_bits(mods, 2);
        let mut halves = Vec::new();
        for (i, src) in a[1..3].iter().enumerate() {
            let u = self.src_h(src)?;
            let mut m = self.u16_half_of(&u, sb[i] != 0);
            if src.abs == Some(true) {
                let t = self.tmp();
                let c = self.cu(0x7FFF);
                self.emit(format!("{t} = OpBitwiseAnd %uint {m} {c}"));
                m = t;
            }
            if src.neg == Some(true) {
                let t = self.tmp();
                let c = self.cu(0x8000);
                self.emit(format!("{t} = OpBitwiseXor %uint {m} {c}"));
                m = t;
            }
            halves.push(m);
        }
        let (hi, r) = (self.tmp(), self.tmp());
        let c = self.cu(16);
        self.emit(format!("{hi} = OpShiftLeftLogical %uint {} {c}", halves[1]));
        self.emit(format!("{r} = OpBitwiseOr %uint {} {hi}", halves[0]));
        self.dst(&a[0], &r)
    }

    /// `v_frexp_mant_f32`, `v_frexp_exp_i32_f32`, `v_ldexp_f32`: bit-exact on the binary32 word.
    pub(super) fn frexp_ldexp(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let x = self.src_u(&a[1])?;
        let [e, em1, isnorm, isden, sgn, r] = std::array::from_fn(|_| self.tmp());
        let (c23, c8) = (self.cu(23), self.cu(8));
        self.emit(format!("{e} = OpBitFieldUExtract %uint {x} {c23} {c8}"));
        let c = self.cu(1);
        self.emit(format!("{em1} = OpISub %uint {e} {c}"));
        let c = self.cu(254);
        self.emit(format!("{isnorm} = OpULessThan %bool {em1} {c}"));
        let c = self.cu(0);
        self.emit(format!("{isden} = OpIEqual %bool {e} {c}"));
        let c = self.cu(0x8000_0000);
        self.emit(format!("{sgn} = OpBitwiseAnd %uint {x} {c}"));
        let other = self.tmp();
        self.emit(format!("{other} = OpSelect %uint {isden} {sgn} {x}"));
        if op == "v_frexp_exp_i32_f32" {
            let ex = self.tmp();
            let c = self.cu(126);
            self.emit(format!("{ex} = OpISub %uint {e} {c}"));
            let c = self.cu(0);
            self.emit(format!("{r} = OpSelect %uint {isnorm} {ex} {c}"));
            return self.dst(&a[0], &r);
        }
        if op == "v_frexp_mant_f32" {
            let (keep, m) = (self.tmp(), self.tmp());
            let c = self.cu(0x807F_FFFF);
            self.emit(format!("{keep} = OpBitwiseAnd %uint {x} {c}"));
            let c = self.cu(0x3F00_0000);
            self.emit(format!("{m} = OpBitwiseOr %uint {keep} {c}"));
            self.emit(format!("{r} = OpSelect %uint {isnorm} {m} {other}"));
        } else {
            let n = self.src_u(&a[2])?;
            let [nb, small, neg, lim, nc, e2, e2m1, valid, pos, over] = std::array::from_fn(|_| self.tmp());
            let c = self.cu(512);
            self.emit(format!("{nb} = OpIAdd %uint {n} {c}"));
            let c = self.cu(1025);
            self.emit(format!("{small} = OpULessThan %bool {nb} {c}"));
            let (c31, c1) = (self.cu(31), self.cu(1));
            self.emit(format!("{neg} = OpBitFieldUExtract %uint {n} {c31} {c1}"));
            let negb = self.tmp_bool_nz(&neg);
            let (k1, k2) = (self.cu(0xFFFF_FE00), self.cu(512));
            self.emit(format!("{lim} = OpSelect %uint {negb} {k1} {k2}"));
            self.emit(format!("{nc} = OpSelect %uint {small} {n} {lim}"));
            self.emit(format!("{e2} = OpIAdd %uint {e} {nc}"));
            let c = self.cu(1);
            self.emit(format!("{e2m1} = OpISub %uint {e2} {c}"));
            let c = self.cu(254);
            self.emit(format!("{valid} = OpULessThan %bool {e2m1} {c}"));
            let (c31, c1) = (self.cu(31), self.cu(1));
            self.emit(format!("{pos} = OpBitFieldUExtract %uint {e2} {c31} {c1}"));
            let posb = self.tmp();
            let c = self.cu(0);
            self.emit(format!("{posb} = OpIEqual %bool {pos} {c}"));
            let e2nz = self.tmp_bool_nz(&e2);
            self.emit(format!("{over} = OpLogicalAnd %bool {posb} {e2nz}"));
            let [sh, keep, norm, inf, ov] = std::array::from_fn(|_| self.tmp());
            let c = self.cu(23);
            self.emit(format!("{sh} = OpShiftLeftLogical %uint {e2} {c}"));
            let c = self.cu(0x807F_FFFF);
            self.emit(format!("{keep} = OpBitwiseAnd %uint {x} {c}"));
            self.emit(format!("{norm} = OpBitwiseOr %uint {keep} {sh}"));
            let c = self.cu(0x7F80_0000);
            self.emit(format!("{inf} = OpBitwiseOr %uint {sgn} {c}"));
            self.emit(format!("{ov} = OpSelect %uint {over} {inf} {sgn}"));
            let scaled = self.tmp();
            self.emit(format!("{scaled} = OpSelect %uint {valid} {norm} {ov}"));
            self.emit(format!("{r} = OpSelect %uint {isnorm} {scaled} {other}"));
        }
        let f = self.tof(&r);
        let c = self.clamp_mods(&f, mods, true);
        let u = self.tou(&c);
        self.dst(&a[0], &u)
    }

    /// `v_add_nc_i32`, `v_sub_nc_i32` and the clamped `v_add/sub/subrev_nc_u32`: saturating with clamp.
    pub(super) fn add_nc_clamp(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let (mut x, mut y) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
        if op == "v_subrev_nc_u32" {
            std::mem::swap(&mut x, &mut y);
        }
        let sub = op.contains("_sub");
        let r = self.tmp();
        if op.ends_with("_u32") {
            let [s, w, c] = std::array::from_fn(|_| self.tmp());
            let k = if sub { "OpISubBorrow" } else { "OpIAddCarry" };
            self.emit(format!("{s} = {k} %umul {x} {y}"));
            self.emit(format!("{w} = OpCompositeExtract %uint {s} 0"));
            self.emit(format!("{c} = OpCompositeExtract %uint {s} 1"));
            let sat = if sub { self.cu(0) } else { self.cu(0xFFFF_FFFF) };
            let cb = self.tmp_bool_nz(&c);
            self.emit(format!("{r} = OpSelect %uint {cb} {sat} {w}"));
            return self.dst(&a[0], &r);
        }
        let w = self.tmp();
        let k = if sub { "OpISub" } else { "OpIAdd" };
        self.emit(format!("{w} = {k} %uint {x} {y}"));
        if !mods.iter().any(|m| m == "clamp") {
            return self.dst(&a[0], &w);
        }
        let [t1, t2, ov, neg, lim] = std::array::from_fn(|_| self.tmp());
        if sub {
            self.emit(format!("{t1} = OpBitwiseXor %uint {x} {y}"));
        } else {
            self.emit(format!("{t1} = OpBitwiseXor %uint {y} {w}"));
        }
        self.emit(format!("{t2} = OpBitwiseXor %uint {x} {w}"));
        let ovm = self.tmp();
        self.emit(format!("{ovm} = OpBitwiseAnd %uint {t1} {t2}"));
        let oi = self.as_int(&ovm);
        let z = self.cu(0);
        let zi = self.as_int(&z);
        self.emit(format!("{ov} = OpSLessThan %bool {oi} {zi}"));
        let xi = self.as_int(&x);
        let z = self.cu(0);
        let zi = self.as_int(&z);
        self.emit(format!("{neg} = OpSLessThan %bool {xi} {zi}"));
        let (k1, k2) = (self.cu(0x8000_0000), self.cu(0x7FFF_FFFF));
        self.emit(format!("{lim} = OpSelect %uint {neg} {k1} {k2}"));
        self.emit(format!("{r} = OpSelect %uint {ov} {lim} {w}"));
        self.dst(&a[0], &r)
    }

    /// 64-bit `v_cmp(x)_{eq,ne,lg,lt,le,gt,ge}_{u64,i64}` on register pairs.
    pub(super) fn cmp64(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let cmpx = op.starts_with("v_cmpx_");
        let (d, x, y) = if cmpx { (None, &a[a.len() - 2], &a[a.len() - 1]) } else { (Some(&a[0]), &a[1], &a[2]) };
        let pair = |g: &mut Gen, s: &Operand| -> Result<(String, String), Unsupported> {
            if let Kind::Vgpr { r, n: 2 } = s.kind {
                return Ok((g.load_reg(File::Vgpr, r), g.load_reg(File::Vgpr, r + 1)));
            }
            g.src64_data(s, op)
        };
        let (x0, x1) = pair(self, x)?;
        let (y0, y1) = pair(self, y)?;
        let cond = op.split('_').nth(2).unwrap_or_default();
        let signed = op.ends_with("_i64");
        let res = if matches!(cond, "eq" | "ne" | "lg") {
            let [e0, e1, eq, _r] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{e0} = OpIEqual %bool {x0} {y0}"));
            self.emit(format!("{e1} = OpIEqual %bool {x1} {y1}"));
            self.emit(format!("{eq} = OpLogicalAnd %bool {e0} {e1}"));
            let mut eq = eq;
            if cond != "eq" {
                let ne = self.tmp();
                self.emit(format!("{ne} = OpLogicalNot %bool {eq}"));
                eq = ne;
            }
            // (the Python allocates `r` in the four above and its own select tmps below)
            let both = self.tmp();
            let act = self.active_b();
            self.emit(format!("{both} = OpLogicalAnd %bool {eq} {act}"));
            if cmpx {
                self.emit(format!("OpStore %active {both}"));
                self.uses_active = true;
                return Ok(());
            }
            let all = self.cu(0xFFFF_FFFF);
            let z = self.cu(0);
            self.emit(format!("{_r} = OpSelect %uint {both} {all} {z}"));
            _r
        } else {
            let (hi_op, lo_op) = match cond {
                "lt" => ("LessThan", "ULessThan"),
                "le" => ("LessThan", "ULessThanEqual"),
                "gt" => ("GreaterThan", "UGreaterThan"),
                "ge" => ("GreaterThan", "UGreaterThanEqual"),
                _ => return Err(Unsupported(format!("rust: {op}"))),
            };
            let (hx, hy) = if signed { (self.as_int(&x1), self.as_int(&y1)) } else { (x1.clone(), y1.clone()) };
            let [hlt, heq, llt, both, res, r] = std::array::from_fn(|_| self.tmp());
            let su = if signed { "S" } else { "U" };
            self.emit(format!("{hlt} = Op{su}{hi_op} %bool {hx} {hy}"));
            self.emit(format!("{heq} = OpIEqual %bool {x1} {y1}"));
            self.emit(format!("{llt} = Op{lo_op} %bool {x0} {y0}"));
            self.emit(format!("{both} = OpLogicalAnd %bool {heq} {llt}"));
            self.emit(format!("{res} = OpLogicalOr %bool {hlt} {both}"));
            let ra = self.tmp();
            let act = self.active_b();
            self.emit(format!("{ra} = OpLogicalAnd %bool {res} {act}"));
            if cmpx {
                self.emit(format!("OpStore %active {ra}"));
                self.uses_active = true;
                return Ok(());
            }
            let all = self.cu(0xFFFF_FFFF);
            let z = self.cu(0);
            self.emit(format!("{r} = OpSelect %uint {ra} {all} {z}"));
            r
        };
        self.mask_dst(d.expect("v_cmp destination"), &res)
    }
}

impl Gen {
    /// A 32-bit scalar operand as the wave sees it: a lane mask is gathered into its real bits (its half of a
    /// wave64 mask), anything else is read as usual (beyond Python).
    pub(super) fn scalar_word(&mut self, x: &Operand) -> Result<String, Unsupported> {
        if !self.holds_lane_mask(x) {
            return self.src_u(x);
        }
        let half = if self.wave64 { self.mask_half(x) } else { None };
        let (lo, hi) = self.wave_mask(x)?;
        Ok(if half == Some(Half::Hi) { hi } else { lo })
    }
}
