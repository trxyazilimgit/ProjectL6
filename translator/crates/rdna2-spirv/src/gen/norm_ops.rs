//! `v_cvt_pknorm_i16_f32` / `v_cvt_pknorm_u16_f32`, `v_cvt_u16_f16` / `v_cvt_i16_f16`, `s_brev_b64` and
//! `v_mad_u64_u32` / `v_mad_i64_i32`: ports of those `Gen._insn` branches of `tools/rdna2spirv.py` (the old pipeline
//! translated the programs that use them; the Rust port refused them).

use super::valu::opsel_bits;
use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};

impl Gen {
    /// `v_cvt_pknorm_i16_f32`, `v_cvt_pknorm_u16_f32`: D = {norm16(S1), norm16(S0)}. Each f32 is clamped to [-1, 1]
    /// (i16) or [0, 1] (u16), scaled by 32767 or 65535 and rounded to nearest even once from the exact product (a
    /// tie of the rounded f32 product is resolved by the sign of the product's exact error, as RDNA2 does); NaN gives
    /// 0. VOP3 clamp is a hardware no-op here (measured on gfx1036); other modifiers are refused.
    pub(super) fn cvt_pknorm_f32(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        if mods.iter().any(|m| m != "clamp") {
            return Err(Unsupported(format!("{op} modifiers")));
        }
        let snorm = op == "v_cvt_pknorm_i16_f32";
        let mut halves = Vec::new();
        for src in &a[1..3] {
            let f = self.src_f(src)?;
            let [nan, z, c, m, rr, i, h] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{nan} = OpIsNan %bool {f}"));
            self.emit(format!("{z} = OpSelect %float {nan} %f0 {f}"));
            let lo = if snorm {
                self.fconst(-1.0)
            } else {
                "%f0".to_string()
            };
            self.emit(format!("{c} = OpExtInst %float %glsl FClamp {z} {lo} %f1"));
            let scale = self.fconst(if snorm { 32767.0 } else { 65535.0 });
            self.emit(format!("{m} = OpFMul %float {c} {scale}"));
            let [re, nm, e, fl, fr, tie, epos, eneg, up, pick] =
                std::array::from_fn(|_| self.tmp());
            self.emit(format!("{re} = OpExtInst %float %glsl RoundEven {m}"));
            self.emit(format!("{nm} = OpFNegate %float {m}"));
            self.emit(format!("{e} = OpExtInst %float %glsl Fma {c} {scale} {nm}"));
            self.emit(format!("{fl} = OpExtInst %float %glsl Floor {m}"));
            self.emit(format!("{fr} = OpFSub %float {m} {fl}"));
            let half = self.fconst(0.5);
            self.emit(format!("{tie} = OpFOrdEqual %bool {fr} {half}"));
            self.emit(format!("{epos} = OpFOrdGreaterThan %bool {e} %f0"));
            self.emit(format!("{eneg} = OpFOrdLessThan %bool {e} %f0"));
            self.emit(format!("{up} = OpFAdd %float {fl} %f1"));
            self.emit(format!("{pick} = OpSelect %float {epos} {up} {re}"));
            let adj = self.tmp();
            self.emit(format!("{adj} = OpSelect %float {eneg} {fl} {pick}"));
            self.emit(format!("{rr} = OpSelect %float {tie} {adj} {re}"));
            if snorm {
                let si = self.tmp();
                self.emit(format!("{si} = OpConvertFToS %int {rr}"));
                self.emit(format!("{i} = OpBitcast %uint {si}"));
            } else {
                self.emit(format!("{i} = OpConvertFToU %uint {rr}"));
            }
            let mask = self.cu(0xFFFF);
            self.emit(format!("{h} = OpBitwiseAnd %uint {i} {mask}"));
            halves.push(h);
        }
        let (sh, r) = (self.tmp(), self.tmp());
        let c16 = self.cu(16);
        self.emit(format!(
            "{sh} = OpShiftLeftLogical %uint {} {c16}",
            halves[1]
        ));
        self.emit(format!("{r} = OpBitwiseOr %uint {} {sh}", halves[0]));
        self.dst(&a[0], &r)
    }

    /// `v_cvt_u16_f16`, `v_cvt_i16_f16`: the f16 of the low half (op_sel: the high half) truncated toward zero,
    /// saturated to the 16-bit range, NaN -> 0, into the low half (op_sel destination bit: the high half) of D; the
    /// other half is kept. Output modifiers are refused.
    pub(super) fn cvt_16_f16(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        if mods
            .iter()
            .any(|m| m == "clamp" || m.starts_with("mul:") || m.starts_with("div:"))
        {
            return Err(Unsupported(format!("{op} output modifier")));
        }
        let (sel, dhi) = opsel_bits(mods, 1);
        let x = self.f16_in(&a[1], sel[0] != 0)?;
        let [nan, xs, tr, cl, conv, lo] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{nan} = OpIsNan %bool {x}"));
        self.emit(format!("{xs} = OpSelect %float {nan} %f0 {x}"));
        self.emit(format!("{tr} = OpExtInst %float %glsl Trunc {xs}"));
        let signed = op == "v_cvt_i16_f16";
        let (lo_b, hi_b) = if signed {
            (-32768.0, 32767.0)
        } else {
            (0.0, 65535.0)
        };
        let (cl_lo, cl_hi) = (self.fconst(lo_b), self.fconst(hi_b));
        self.emit(format!(
            "{cl} = OpExtInst %float %glsl FClamp {tr} {cl_lo} {cl_hi}"
        ));
        if signed {
            let ci = self.tmp();
            self.emit(format!("{ci} = OpConvertFToS %int {cl}"));
            self.emit(format!("{conv} = OpBitcast %uint {ci}"));
        } else {
            self.emit(format!("{conv} = OpConvertFToU %uint {cl}"));
        }
        let mask = self.cu(0xFFFF);
        self.emit(format!("{lo} = OpBitwiseAnd %uint {conv} {mask}"));
        if dhi == 0 {
            return self.write_lo16(&a[0], &lo);
        }
        let Kind::Vgpr { r: dr, .. } = a[0].kind else {
            return Err(Unsupported("op_sel destination".into()));
        };
        let [old, keep, sh16, v] = std::array::from_fn(|_| self.tmp());
        let cur = self.load_reg(File::Vgpr, dr);
        self.emit(format!("{old} = OpCopyObject %uint {cur}"));
        let mask = self.cu(0xFFFF);
        self.emit(format!("{keep} = OpBitwiseAnd %uint {old} {mask}"));
        let c16 = self.cu(16);
        self.emit(format!("{sh16} = OpShiftLeftLogical %uint {lo} {c16}"));
        self.emit(format!("{v} = OpBitwiseOr %uint {keep} {sh16}"));
        self.dst(&a[0], &v)
    }

    /// `s_brev_b64`: D.lo = reverse(S0.hi), D.hi = reverse(S0.lo); SCC is not written. The pair is 64-bit data (as
    /// for `s_lshl_b64`); a lane-mask source is refused.
    pub(super) fn s_brev64(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let Kind::Sgpr { r: dr, n: 2 } = a[0].kind else {
            return Err(Unsupported(format!("{op} operands")));
        };
        if self.holds_lane_mask(&a[1]) {
            return Err(Unsupported(format!("{op} operands")));
        }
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
        let (rlo, rhi) = (self.tmp(), self.tmp());
        self.emit(format!("{rlo} = OpBitReverse %uint {hi}"));
        self.emit(format!("{rhi} = OpBitReverse %uint {lo}"));
        self.store_reg(File::Sgpr, dr, &rlo);
        self.store_reg(File::Sgpr, dr + 1, &rhi);
        Ok(())
    }

    /// `v_mad_u64_u32`, `v_mad_i64_i32`: {sdst, v[d:d+1]} = S0 * S1 + S2 as a 65-bit result: the 32 x 32 -> 64-bit
    /// product (unsigned or signed) plus the 64-bit S2. sdst (a lane mask) gets bit 64: the carry out for u64, the
    /// sign of the exact sum for i64.
    pub(super) fn mad_64_32(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        let Kind::Vgpr { r: vd, n: 2 } = a[0].kind else {
            return Err(Unsupported(format!("{op} operands")));
        };
        if a.len() < 5 || mods.iter().any(|m| m == "clamp") {
            return Err(Unsupported(format!("{op} operands")));
        }
        let (sd, s0, s1, s2) = (&a[1], &a[2], &a[3], &a[4]);
        let signed = op == "v_mad_i64_i32";
        let (c_lo, c_hi) = match s2.kind {
            Kind::Vgpr { r, n: 2 } => (
                self.load_reg(File::Vgpr, r),
                self.load_reg(File::Vgpr, r + 1),
            ),
            Kind::Sgpr { r, n: 2 } => (
                self.load_reg(File::Sgpr, r),
                self.load_reg(File::Sgpr, r + 1),
            ),
            Kind::Imm(v) => {
                let v = v as u64;
                (self.cu(v as u32), self.cu((v >> 32) as u32))
            }
            _ => return Err(Unsupported(format!("{op} operands"))),
        };
        let (x, y) = (self.src_u(s0)?, self.src_u(s1)?);
        let [pm, p_lo, p_hi] = std::array::from_fn(|_| self.tmp());
        if signed {
            let ph = self.tmp();
            let (xi, yi) = (self.as_int(&x), self.as_int(&y));
            self.emit(format!("{pm} = OpSMulExtended %smul {xi} {yi}"));
            let pl = self.tmp();
            self.emit(format!("{pl} = OpCompositeExtract %int {pm} 0"));
            self.emit(format!("{ph} = OpCompositeExtract %int {pm} 1"));
            self.emit(format!("{p_lo} = OpBitcast %uint {pl}"));
            self.emit(format!("{p_hi} = OpBitcast %uint {ph}"));
        } else {
            self.emit(format!("{pm} = OpUMulExtended %umul {x} {y}"));
            self.emit(format!("{p_lo} = OpCompositeExtract %uint {pm} 0"));
            self.emit(format!("{p_hi} = OpCompositeExtract %uint {pm} 1"));
        }
        let [s_lo, r_lo, c0, s_h1, h1, c1, s_h2, r_hi, c2] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{s_lo} = OpIAddCarry %umul {p_lo} {c_lo}"));
        self.emit(format!("{r_lo} = OpCompositeExtract %uint {s_lo} 0"));
        self.emit(format!("{c0} = OpCompositeExtract %uint {s_lo} 1"));
        self.emit(format!("{s_h1} = OpIAddCarry %umul {p_hi} {c_hi}"));
        self.emit(format!("{h1} = OpCompositeExtract %uint {s_h1} 0"));
        self.emit(format!("{c1} = OpCompositeExtract %uint {s_h1} 1"));
        self.emit(format!("{s_h2} = OpIAddCarry %umul {h1} {c0}"));
        self.emit(format!("{r_hi} = OpCompositeExtract %uint {s_h2} 0"));
        self.emit(format!("{c2} = OpCompositeExtract %uint {s_h2} 1"));
        let bit64 = if signed {
            // Sign of the exact sum: the operands' common sign if they agree, else the wrapped sum's sign.
            let [sp, sc, sr, same, neg] = std::array::from_fn(|_| self.tmp());
            let c31 = self.cu(31);
            self.emit(format!("{sp} = OpShiftRightLogical %uint {p_hi} {c31}"));
            self.emit(format!("{sc} = OpShiftRightLogical %uint {c_hi} {c31}"));
            self.emit(format!("{sr} = OpShiftRightLogical %uint {r_hi} {c31}"));
            self.emit(format!("{same} = OpIEqual %bool {sp} {sc}"));
            self.emit(format!("{neg} = OpSelect %uint {same} {sp} {sr}"));
            neg
        } else {
            let b = self.tmp();
            self.emit(format!("{b} = OpBitwiseOr %uint {c1} {c2}"));
            b
        };
        let d0 = Operand::new(Kind::Vgpr { r: vd, n: 1 });
        let d1 = Operand::new(Kind::Vgpr { r: vd + 1, n: 1 });
        self.dst(&d0, &r_lo)?;
        self.dst(&d1, &r_hi)?;
        if !matches!(&sd.kind, Kind::Special(t) if t == "null") {
            let (bm, m) = (self.tmp(), self.tmp());
            let nz = self.tmp_bool_nz(&bit64);
            let act = self.active_b();
            self.emit(format!("{bm} = OpLogicalAnd %bool {nz} {act}"));
            let (ones, zero) = (self.cu(0xFFFF_FFFF), self.cu(0));
            self.emit(format!("{m} = OpSelect %uint {bm} {ones} {zero}"));
            self.mask_dst(sd, &m)?;
        }
        Ok(())
    }
}
