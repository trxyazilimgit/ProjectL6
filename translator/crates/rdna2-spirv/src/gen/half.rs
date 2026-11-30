//! A few f16 and f32 VALU ops: `src_h`, `v_cvt_f32_f16`, `v_med3_f32` (`med3_f`), plus `v_swap_b32`,
//! `s_brev_b32` and `s_ashr_i32`, ported from `tools/rdna2spirv.py`.

use super::{Gen, Unsupported};
use crate::ir::{Kind, Operand};

/// f64 -> IEEE binary16 bits, round to nearest even, as Python's `struct.pack("<e", v)` (None on overflow).
pub(super) fn f16_bits_of(v: f64) -> Option<u16> {
    if v.is_nan() {
        return Some(0x7E00);
    }
    let sign: u16 = if v.is_sign_negative() { 0x8000 } else { 0 };
    let a = v.abs();
    if a.is_infinite() {
        return Some(sign | 0x7C00);
    }
    if a >= 65520.0 {
        return None;
    }
    let e = if a == 0.0 {
        -14
    } else {
        (a.log2().floor() as i32).max(-14)
    };
    let ulp = 2f64.powi(e - 10);
    let q = a / ulp;
    let mut m = q.floor();
    let frac = q - m;
    if frac > 0.5 || (frac == 0.5 && (m as u64) % 2 == 1) {
        m += 1.0;
    }
    let m = m as u32;
    let bits = if e == -14 && m < 1024 {
        m
    } else {
        let (mut e, mut m) = (e, m);
        if m >= 2048 {
            m >>= 1;
            e += 1;
        }
        if e > 15 {
            return None;
        }
        (((e + 15) as u32) << 10) | (m & 0x3FF)
    };
    Some(sign | bits as u16)
}

impl Gen {
    /// Raw 32 bits of a 16-bit float op's operand before its neg/abs (`src_h`): an inline float constant is
    /// its f16 value in the low half.
    pub(super) fn src_h(&mut self, s: &Operand) -> Result<String, Unsupported> {
        if let Kind::Fimm(v) = s.kind {
            let h = f16_bits_of(v)
                .ok_or_else(|| Unsupported("f16 inline constant out of range".into()))?;
            let c = self.cu(u32::from(h));
            return Ok(match &s.sdwa_sel {
                Some(sel) => self.sdwa_src(&c, sel, s.sext == Some(true)),
                None => c,
            });
        }
        let mut plain = s.clone();
        plain.neg = Some(false);
        plain.abs = Some(false);
        self.src_u(&plain)
    }

    /// `v_cvt_f32_f16`.
    pub(super) fn cvt_f32_f16(
        &mut self,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        let u = self.src_h(&a[1])?;
        let (v2, f) = (self.tmp(), self.tmp());
        self.emit(format!(
            "{v2} = OpExtInst %v2float %glsl UnpackHalf2x16 {u}"
        ));
        self.emit(format!("{f} = OpCompositeExtract %float {v2} 0"));
        let fu = self.tou(&f);
        let m = self.modify(&fu, &a[1]);
        let mf = self.tof(&m);
        let r = self.clamp_mods(&mf, mods, true);
        let r = self.tou(&r);
        self.dst(&a[0], &r)
    }

    /// `v_med3_f32` (`med3_f` without f16 selects): the NaN-free median, or min3 with the NaN-ignoring min
    /// when an operand is NaN.
    pub(super) fn med3_f32(&mut self, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let srcs = &a[1..4];
        let vals: Vec<String> = srcs
            .iter()
            .map(|s| self.src_f(s))
            .collect::<Result<_, _>>()?;
        let (x, y, z) = (&vals[0], &vals[1], &vals[2]);
        let [lo, hi, m1, m] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{lo} = OpExtInst %float %glsl NMin {x} {y}"));
        self.emit(format!("{hi} = OpExtInst %float %glsl NMax {x} {y}"));
        self.emit(format!("{m1} = OpExtInst %float %glsl NMax {z} {lo}"));
        self.emit(format!("{m} = OpExtInst %float %glsl NMin {m1} {hi}"));
        let mut checks = Vec::new();
        let mut preds: Vec<Option<String>> = Vec::new();
        for (v, s) in vals.iter().zip(srcs) {
            let bits = match s.kind {
                Kind::Imm(b) => Some(b as u32),
                Kind::Fimm(f) => Some((f as f32).to_bits()),
                _ => None,
            };
            if let Some(bits) = bits {
                if !(bits & 0x7F80_0000 == 0x7F80_0000 && bits & 0x7F_FFFF != 0) {
                    preds.push(None);
                    continue;
                }
            }
            let c = self.tmp();
            self.emit(format!("{c} = OpIsNan %bool {v}"));
            checks.push(c.clone());
            preds.push(Some(c));
        }
        let r = if checks.is_empty() {
            m
        } else {
            let mut nan = checks[0].clone();
            for c in &checks[1..] {
                let o = self.tmp();
                self.emit(format!("{o} = OpLogicalOr %bool {nan} {c}"));
                nan = o;
            }
            let sel_first =
                |g: &mut Self, res: String, first: &str, pred: &Option<String>| match pred {
                    None => res,
                    Some(p) => {
                        let s = g.tmp();
                        g.emit(format!("{s} = OpSelect %float {p} {first} {res}"));
                        s
                    }
                };
            let mn1 = sel_first(self, lo.clone(), x, &preds[1]);
            let r0 = self.tmp();
            self.emit(format!("{r0} = OpExtInst %float %glsl NMin {mn1} {z}"));
            let mn = sel_first(self, r0, &mn1, &preds[2]);
            let r = self.tmp();
            self.emit(format!("{r} = OpSelect %float {nan} {mn} {m}"));
            r
        };
        let r = self.clamp_mods(&r, mods, true);
        let u = self.tou(&r);
        self.dst(&a[0], &u)
    }

    /// `v_swap_b32`, `s_brev_b32`, `s_ashr_i32`.
    pub(super) fn misc_small(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        match op {
            "v_swap_b32" => {
                let (x, y) = (self.src_u(&a[0])?, self.src_u(&a[1])?);
                let (xc, yc) = (self.tmp(), self.tmp());
                self.emit(format!("{xc} = OpCopyObject %uint {x}"));
                self.emit(format!("{yc} = OpCopyObject %uint {y}"));
                self.dst(&a[0], &yc)?;
                self.dst(&a[1], &xc)
            }
            "s_brev_b32" => {
                let x = self.src_u(&a[1])?;
                let r = self.tmp();
                self.emit(format!("{r} = OpBitReverse %uint {x}"));
                self.dst(&a[0], &r)
            }
            _ => {
                let (x, sh) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
                let [m, xi, ri, r] = std::array::from_fn(|_| self.tmp());
                let c31 = self.cu(31);
                self.emit(format!("{m} = OpBitwiseAnd %uint {sh} {c31}"));
                self.emit(format!("{xi} = OpBitcast %int {x}"));
                self.emit(format!("{ri} = OpShiftRightArithmetic %int {xi} {m}"));
                self.emit(format!("{r} = OpBitcast %uint {ri}"));
                self.dst(&a[0], &r)?;
                let z = self.tmp();
                let nz = self.tmp_bool_nz(&r);
                let (c1, c0) = (self.cu(1), self.cu(0));
                self.emit(format!("{z} = OpSelect %uint {nz} {c1} {c0}"));
                self.emit(format!("OpStore %scc {z}"));
                Ok(())
            }
        }
    }
}

impl Gen {
    /// Operand `s` as an f16 (low half, or the high half when `hi`) widened to f32, then its neg/abs (`f16_in`).
    /// A zero-exponent half is widened exactly with integer ops.
    pub(super) fn f16_in(&mut self, s: &Operand, hi: bool) -> Result<String, Unsupported> {
        let u = self.src_h(s)?;
        let out = if self.compact {
            let name = if hi { "f16_hi" } else { "f16_lo" };
            self.helper_call(name, "%float", &["%uint"], &[&u], |g, p| g.f16_widen(&p[0], hi))
        } else {
            self.f16_widen(&u, hi)
        };
        let ou = self.tou(&out);
        let m = self.modify(&ou, s);
        Ok(self.tof(&m))
    }

    /// The f16 in the low (or high) half of `u` widened to f32, a zero-exponent half exactly (`f16_in`'s core).
    fn f16_widen(&mut self, u: &str, hi: bool) -> String {
        let (v2, f) = (self.tmp(), self.tmp());
        self.emit(format!(
            "{v2} = OpExtInst %v2float %glsl UnpackHalf2x16 {u}"
        ));
        self.emit(format!(
            "{f} = OpCompositeExtract %float {v2} {}",
            u8::from(hi)
        ));
        let [ex, small, mant, mf, den, neg, isneg, sden, out] = std::array::from_fn(|_| self.tmp());
        let h = self.tmp();
        if hi {
            let c = self.cu(16);
            self.emit(format!("{h} = OpShiftRightLogical %uint {u} {c}"));
        } else {
            let c = self.cu(0xFFFF);
            self.emit(format!("{h} = OpBitwiseAnd %uint {u} {c}"));
        }
        let c = self.cu(0x7C00);
        self.emit(format!("{ex} = OpBitwiseAnd %uint {h} {c}"));
        let z = self.cu(0);
        self.emit(format!("{small} = OpIEqual %bool {ex} {z}"));
        let c = self.cu(0x3FF);
        self.emit(format!("{mant} = OpBitwiseAnd %uint {h} {c}"));
        self.emit(format!("{mf} = OpConvertUToF %float {mant}"));
        let k = self.fconst(2f32.powi(-24));
        self.emit(format!("{den} = OpFMul %float {mf} {k}"));
        self.emit(format!("{neg} = OpFNegate %float {den}"));
        let c = self.cu(0x8000);
        self.emit(format!("{isneg} = OpUGreaterThanEqual %bool {h} {c}"));
        self.emit(format!("{sden} = OpSelect %float {isneg} {neg} {den}"));
        self.emit(format!("{out} = OpSelect %float {small} {sden} {f}"));
        out
    }

    /// A subnormal f32 reads as a zero of its sign (`flush_f32`).
    pub(super) fn flush_f32(&mut self, f: &str) -> String {
        if self.compact {
            return self.helper_call("flush_f32", "%float", &["%float"], &[f], |g, p| {
                g.flush_f32_inline(&p[0])
            });
        }
        self.flush_f32_inline(f)
    }

    fn flush_f32_inline(&mut self, f: &str) -> String {
        let [a, small, sign, z, r] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{a} = OpExtInst %float %glsl FAbs {f}"));
        let k = self.fconst(2f32.powi(-126));
        self.emit(format!("{small} = OpFOrdLessThan %bool {a} {k}"));
        let fu = self.tou(f);
        let c = self.cu(0x8000_0000);
        self.emit(format!("{sign} = OpBitwiseAnd %uint {fu} {c}"));
        self.emit(format!("{z} = OpBitcast %float {sign}"));
        self.emit(format!("{r} = OpSelect %float {small} {z} {f}"));
        r
    }

    /// The three operands of `v_fma_mix*` (`fma_mix_srcs`): an f16 at op_sel[i] when op_sel_hi[i], else a
    /// flushed f32.
    pub(super) fn fma_mix_srcs(
        &mut self,
        a: &[Operand],
        mods: &[String],
    ) -> Result<Vec<String>, Unsupported> {
        let bits = |key: &str| -> [bool; 3] {
            let mut out = [false; 3];
            if let Some(m) = mods.iter().find_map(|m| m.strip_prefix(key)) {
                let inner = m.trim_start_matches('[').trim_end_matches(']');
                for (i, x) in inner.split(',').take(3).enumerate() {
                    out[i] = x.trim() == "1";
                }
            }
            out
        };
        let (sb, hb) = (bits("op_sel:"), bits("op_sel_hi:"));
        let mut vals = Vec::new();
        for (i, src) in a[1..4].iter().enumerate() {
            vals.push(if hb[i] {
                self.f16_in(src, sb[i])?
            } else {
                let f = self.src_f(src)?;
                self.flush_f32(&f)
            });
        }
        Ok(vals)
    }

    /// `v_fma_mix_f32`.
    pub(super) fn fma_mix_f32(
        &mut self,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        let v = self.fma_mix_srcs(a, mods)?;
        let r = self.tmp();
        self.emit(format!(
            "{r} = OpExtInst %float %glsl Fma {} {} {}",
            v[0], v[1], v[2]
        ));
        let r = self.clamp_mods(&r, mods, true);
        let u = self.tou(&r);
        self.dst(&a[0], &u)
    }
}

impl Gen {
    pub(super) fn emit_and(&mut self, v: &str, k: u32) -> String {
        let r = self.tmp();
        let c = self.cu(k);
        self.emit(format!("{r} = OpBitwiseAnd %uint {v} {c}"));
        r
    }

    pub(super) fn unless_rtz(&mut self, is_z: &str, v: &str) -> String {
        let r = self.tmp();
        let z = self.cu(0);
        self.emit(format!("{r} = OpSelect %uint {is_z} {z} {v}"));
        r
    }

    /// f32 `f` -> f16 bits in the low 16 bits, with integer ops only (`f16_bits`): nearest even, or toward zero
    /// (`rtz`, finite overflow to +-65504), or chosen at run time by `is_z`.
    pub(super) fn f16_bits(
        &mut self,
        f: &str,
        rtz: bool,
        exact_tiny: bool,
        is_z: Option<&str>,
    ) -> String {
        let [x, sgn, sg, a] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{x} = OpBitcast %uint {f}"));
        let c = self.cu(16);
        self.emit(format!("{sgn} = OpShiftRightLogical %uint {x} {c}"));
        let c = self.cu(0x8000);
        self.emit(format!("{sg} = OpBitwiseAnd %uint {sgn} {c}"));
        let c = self.cu(0x7FFF_FFFF);
        self.emit(format!("{a} = OpBitwiseAnd %uint {x} {c}"));
        let (m, nh) = (self.tmp(), self.tmp());
        let c = self.cu(0x3800_0000);
        self.emit(format!("{m} = OpISub %uint {a} {c}"));
        if rtz {
            let c = self.cu(13);
            self.emit(format!("{nh} = OpShiftRightLogical %uint {m} {c}"));
        } else {
            let [lsb, bias, mb] = std::array::from_fn(|_| self.tmp());
            let (c13, c1) = (self.cu(13), self.cu(1));
            self.emit(format!("{lsb} = OpBitFieldUExtract %uint {m} {c13} {c1}"));
            let c = self.cu(0xFFF);
            self.emit(format!("{bias} = OpIAdd %uint {lsb} {c}"));
            let bias = match is_z {
                Some(z) => self.unless_rtz(z, &bias),
                None => bias,
            };
            self.emit(format!("{mb} = OpIAdd %uint {m} {bias}"));
            let c = self.cu(13);
            self.emit(format!("{nh} = OpShiftRightLogical %uint {mb} {c}"));
        }
        let [e, man, sh, short, shc, sub] = std::array::from_fn(|_| self.tmp());
        let c = self.cu(23);
        self.emit(format!("{e} = OpShiftRightLogical %uint {a} {c}"));
        let c8 = self.cu(0x80_0000);
        let am = self.emit_and(&a, 0x7F_FFFF);
        self.emit(format!("{man} = OpBitwiseOr %uint {c8} {am}"));
        let c = self.cu(126);
        self.emit(format!("{sh} = OpISub %uint {c} {e}"));
        let c25 = self.cu(25);
        self.emit(format!("{short} = OpULessThan %bool {sh} {c25}"));
        self.emit(format!("{shc} = OpSelect %uint {short} {sh} {c25}"));
        self.emit(format!("{sub} = OpShiftRightLogical %uint {man} {shc}"));
        let mut sub = sub;
        if !rtz && !exact_tiny {
            let [one, half, below, odd, bias2, mb2, sub2] = std::array::from_fn(|_| self.tmp());
            let c1 = self.cu(1);
            self.emit(format!("{one} = OpShiftLeftLogical %uint {c1} {shc}"));
            self.emit(format!("{half} = OpShiftRightLogical %uint {one} {c1}"));
            self.emit(format!("{below} = OpISub %uint {half} {c1}"));
            self.emit(format!("{odd} = OpBitwiseAnd %uint {sub} {c1}"));
            self.emit(format!("{bias2} = OpIAdd %uint {below} {odd}"));
            let bias2 = match is_z {
                Some(z) => self.unless_rtz(z, &bias2),
                None => bias2,
            };
            self.emit(format!("{mb2} = OpIAdd %uint {man} {bias2}"));
            self.emit(format!("{sub2} = OpShiftRightLogical %uint {mb2} {shc}"));
            sub = sub2;
        }
        let [isn, big, isinf, isnan] = std::array::from_fn(|_| self.tmp());
        let c = self.cu(0x3880_0000);
        self.emit(format!("{isn} = OpUGreaterThanEqual %bool {a} {c}"));
        let [r1, _r2, r3, r4, r5, nanb, res] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{r1} = OpSelect %uint {isn} {nh} {sub}"));
        if rtz {
            let c = self.cu(0x4780_0000);
            self.emit(format!("{big} = OpUGreaterThanEqual %bool {a} {c}"));
            let c = self.cu(0x7BFF);
            self.emit(format!("{r3} = OpSelect %uint {big} {c} {r1}"));
        } else if let Some(z) = is_z {
            let (limit, top) = (self.tmp(), self.tmp());
            let (c1, c2) = (self.cu(0x4780_0000), self.cu(0x477F_F000));
            self.emit(format!("{limit} = OpSelect %uint {z} {c1} {c2}"));
            let (c1, c2) = (self.cu(0x7BFF), self.cu(0x7C00));
            self.emit(format!("{top} = OpSelect %uint {z} {c1} {c2}"));
            self.emit(format!("{big} = OpUGreaterThanEqual %bool {a} {limit}"));
            self.emit(format!("{r3} = OpSelect %uint {big} {top} {r1}"));
        } else {
            let c = self.cu(0x477F_F000);
            self.emit(format!("{big} = OpUGreaterThanEqual %bool {a} {c}"));
            let c = self.cu(0x7C00);
            self.emit(format!("{r3} = OpSelect %uint {big} {c} {r1}"));
        }
        let r4 = if rtz || is_z.is_some() {
            let c = self.cu(0x7F80_0000);
            self.emit(format!("{isinf} = OpIEqual %bool {a} {c}"));
            let c = self.cu(0x7C00);
            self.emit(format!("{r4} = OpSelect %uint {isinf} {c} {r3}"));
            r4
        } else {
            r3
        };
        let pay = self.tmp();
        let c = self.cu(13);
        self.emit(format!("{pay} = OpShiftRightLogical %uint {a} {c}"));
        let pm = self.emit_and(&pay, 0x3FF);
        let c = self.cu(0x7E00);
        self.emit(format!("{nanb} = OpBitwiseOr %uint {pm} {c}"));
        let c = self.cu(0x7F80_0000);
        self.emit(format!("{isnan} = OpUGreaterThan %bool {a} {c}"));
        self.emit(format!("{r5} = OpSelect %uint {isnan} {nanb} {r4}"));
        self.emit(format!("{res} = OpBitwiseOr %uint {r5} {sg}"));
        res
    }

    /// f32 -> f16 bits as a VALU f16 result rounds it (`f16_res`).
    pub(super) fn f16_res(&mut self, f: &str) -> String {
        if !self.round_mode {
            return self.f16_bits(f, false, false, None);
        }
        let (m, is_z) = (self.tmp(), self.tmp());
        self.emit(format!("{m} = OpLoad %uint %mode_r16"));
        let c = self.cu(3);
        self.emit(format!("{is_z} = OpIEqual %bool {m} {c}"));
        self.f16_bits(f, false, false, Some(&is_z))
    }

    /// A 16-bit result into the low half of VGPR `d`, keeping the high half (`write_lo16`).
    pub(super) fn write_lo16(&mut self, d: &Operand, lo16: &str) -> Result<(), Unsupported> {
        let Kind::Vgpr { r: dr, .. } = d.kind else {
            return self.dst(d, lo16);
        };
        if d.sdwa_dst.is_some() {
            return self.dst(d, lo16);
        }
        let [old, keep, r] = std::array::from_fn(|_| self.tmp());
        let v = self.load_reg(super::File::Vgpr, dr);
        self.emit(format!("{old} = OpCopyObject %uint {v}"));
        let c = self.cu(0xFFFF_0000);
        self.emit(format!("{keep} = OpBitwiseAnd %uint {old} {c}"));
        self.emit(format!("{r} = OpBitwiseOr %uint {keep} {lo16}"));
        self.dst(d, &r)
    }

    /// `v_cvt_f16_f32`: the low half gets the f16, the high half is kept. VOP3 omod is not ported (refused).
    pub(super) fn cvt_f16_f32(
        &mut self,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        if mods
            .iter()
            .any(|m| matches!(m.as_str(), "mul:2" | "mul:4" | "div:2"))
        {
            return Err(Unsupported("rust: v_cvt_f16_f32 omod".into()));
        }
        let x = self.src_f(&a[1])?;
        let mut h = self.f16_res(&x);
        if mods.iter().any(|m| m == "clamp") {
            let (v2, f) = (self.tmp(), self.tmp());
            self.emit(format!(
                "{v2} = OpExtInst %v2float %glsl UnpackHalf2x16 {h}"
            ));
            self.emit(format!("{f} = OpCompositeExtract %float {v2} 0"));
            let c = self.clamp_mods(&f, &["clamp".to_string()], true);
            h = self.f16_bits(&c, false, false, None);
        }
        self.write_lo16(&a[0], &h)
    }
}

#[cfg(test)]
mod tests {
    use super::f16_bits_of as h;

    #[test]
    fn inline_constants() {
        assert_eq!(h(0.5), Some(0x3800));
        assert_eq!(h(1.0), Some(0x3C00));
        assert_eq!(h(-2.0), Some(0xC000));
        assert_eq!(h(4.0), Some(0x4400));
        assert_eq!(h(0.0), Some(0));
        assert_eq!(h(0.15915494309189535), Some(0x3118));
        assert_eq!(h(65504.0), Some(0x7BFF));
        assert_eq!(h(70000.0), None);
        assert_eq!(h(5.960464477539063e-8), Some(1));
    }
}

