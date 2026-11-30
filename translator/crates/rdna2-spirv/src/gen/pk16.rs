//! `v_mul_hi_i32`, `v_cvt_pk_u16_u32` / `v_cvt_pk_i16_i32`, `v_alignbit_b32` and the packed f16 add / mul / fma
//! (ports of those `Gen._insn` branches of `tools/rdna2spirv.py`).

use super::{Gen, Unsupported};
use crate::ir::Operand;

/// A VOP3P modifier list (`op_sel:[1,0]`) padded with 0 to `default`'s length; `default` when absent.
fn pk_bits(mods: &[String], name: &str, default: &[u32]) -> Vec<u32> {
    let Some(m) = mods
        .iter()
        .find(|m| m.strip_prefix(name).is_some_and(|r| r.starts_with(':')))
    else {
        return default.to_vec();
    };
    let inner = m.split('[').nth(1).unwrap_or("").trim_end_matches(']');
    let mut v: Vec<u32> = inner
        .split(',')
        .map(|t| t.trim().parse().unwrap_or(0))
        .collect();
    v.extend(std::iter::repeat_n(0, default.len()));
    v.truncate(default.len());
    v
}

impl Gen {
    /// `v_mul_hi_i32`: the high 32 bits of the signed 64-bit product.
    pub(super) fn mul_hi_i32(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let x = self.src_u(&a[1])?;
        let x = self.as_int(&x);
        let y = self.src_u(&a[2])?;
        let y = self.as_int(&y);
        let [s, hi, r] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{s} = OpSMulExtended %smul {x} {y}"));
        self.emit(format!("{hi} = OpCompositeExtract %int {s} 1"));
        self.emit(format!("{r} = OpBitcast %uint {hi}"));
        self.dst(&a[0], &r)
    }

    /// `v_cvt_pk_u16_u32` / `v_cvt_pk_i16_i32`: D = {sat16(S1), sat16(S0)}.
    pub(super) fn cvt_pk_16(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        if mods.iter().any(|m| m == "clamp") {
            return Err(Unsupported(format!("{op} clamp")));
        }
        let mut halves = Vec::new();
        for src in &a[1..3] {
            let v = self.src_u(src)?;
            halves.push(self.saturate_int16(&v, op == "v_cvt_pk_i16_i32"));
        }
        let (sh, r) = (self.tmp(), self.tmp());
        let c16 = self.cu(16);
        self.emit(format!("{sh} = OpShiftLeftLogical %uint {} {c16}", halves[1]));
        self.emit(format!("{r} = OpBitwiseOr %uint {} {sh}", halves[0]));
        self.dst(&a[0], &r)
    }

    /// `v_alignbit_b32`: the low 32 bits of `{src0, src1} >> (src2 & 31)`.
    pub(super) fn alignbit(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        if let Some(sh_val) = self.imm_val(&a[3]) {
            let m_val = sh_val & 31;
            if m_val == 0 {
                let v = self.src_u(&a[2])?;
                return self.dst(&a[0], &v);
            }
            let hi = self.src_u(&a[1])?;
            let lo = self.src_u(&a[2])?;
            let [a1, b1, r] = std::array::from_fn(|_| self.tmp());
            let cm = self.cu(m_val);
            self.emit(format!("{a1} = OpShiftRightLogical %uint {lo} {cm}"));
            let ci = self.cu(32 - m_val);
            self.emit(format!("{b1} = OpShiftLeftLogical %uint {hi} {ci}"));
            self.emit(format!("{r} = OpBitwiseOr %uint {a1} {b1}"));
            return self.dst(&a[0], &r);
        }
        let hi = self.src_u(&a[1])?;
        let lo = self.src_u(&a[2])?;
        let sh = self.src_u(&a[3])?;
        let [m, inv0, inv, a1, b1, nz, r0, r] = std::array::from_fn(|_| self.tmp());
        let c31 = self.cu(31);
        self.emit(format!("{m} = OpBitwiseAnd %uint {sh} {c31}"));
        let c32 = self.cu(32);
        self.emit(format!("{inv0} = OpISub %uint {c32} {m}"));
        self.emit(format!("{inv} = OpBitwiseAnd %uint {inv0} {c31}"));
        self.emit(format!("{a1} = OpShiftRightLogical %uint {lo} {m}"));
        self.emit(format!("{b1} = OpShiftLeftLogical %uint {hi} {inv}"));
        self.emit(format!("{r0} = OpBitwiseOr %uint {a1} {b1}"));
        let c0 = self.cu(0);
        self.emit(format!("{nz} = OpINotEqual %bool {m} {c0}"));
        self.emit(format!("{r} = OpSelect %uint {nz} {r0} {lo}"));
        self.dst(&a[0], &r)
    }

    /// `sum_toward_zero`: an f32 sum stepped one ulp toward zero when MODE rounds f16 toward zero and the f32
    /// rounding went away from zero.
    pub(super) fn sum_toward_zero(&mut self, x: &str, y: &str, r: &str) -> String {
        if !self.round_mode {
            return r.to_string();
        }
        let [bb, t1, t2, t3, e] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{bb} = OpFSub %float {r} {x}"));
        self.emit(format!("{t1} = OpFSub %float {r} {bb}"));
        self.emit(format!("{t2} = OpFSub %float {x} {t1}"));
        self.emit(format!("{t3} = OpFSub %float {y} {bb}"));
        self.emit(format!("{e} = OpFAdd %float {t2} {t3}"));
        let [rp, rn, ep, en, a1, a2, away, m, isz, step] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{rp} = OpFOrdGreaterThan %bool {r} %f0"));
        self.emit(format!("{rn} = OpFOrdLessThan %bool {r} %f0"));
        self.emit(format!("{ep} = OpFOrdGreaterThan %bool {e} %f0"));
        self.emit(format!("{en} = OpFOrdLessThan %bool {e} %f0"));
        self.emit(format!("{a1} = OpLogicalAnd %bool {rp} {en}"));
        self.emit(format!("{a2} = OpLogicalAnd %bool {rn} {ep}"));
        self.emit(format!("{away} = OpLogicalOr %bool {a1} {a2}"));
        self.emit(format!("{m} = OpLoad %uint %mode_r16"));
        let c3 = self.cu(3);
        self.emit(format!("{isz} = OpIEqual %bool {m} {c3}"));
        self.emit(format!("{step} = OpLogicalAnd %bool {away} {isz}"));
        let u = self.tou(r);
        let (dec, su) = (self.tmp(), self.tmp());
        let c1 = self.cu(1);
        self.emit(format!("{dec} = OpISub %uint {u} {c1}"));
        self.emit(format!("{su} = OpSelect %uint {step} {dec} {u}"));
        self.tof(&su)
    }

    pub(super) fn sum_toward_zero2(&mut self, x: &str, y: &str, r: &str) -> String {
        if !self.round_mode {
            return r.to_string();
        }
        let mut out = Vec::new();
        for i in 0..2 {
            let [xi, yi, ri] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{xi} = OpCompositeExtract %float {x} {i}"));
            self.emit(format!("{yi} = OpCompositeExtract %float {y} {i}"));
            self.emit(format!("{ri} = OpCompositeExtract %float {r} {i}"));
            out.push(self.sum_toward_zero(&xi, &yi, &ri));
        }
        let v = self.tmp();
        self.emit(format!(
            "{v} = OpCompositeConstruct %v2float {} {}",
            out[0], out[1]
        ));
        v
    }

    pub(super) fn f16_res_tiny(&mut self, f: &str, exact_tiny: bool) -> String {
        if !self.round_mode {
            return self.f16_bits(f, false, exact_tiny, None);
        }
        let (m, is_z) = (self.tmp(), self.tmp());
        self.emit(format!("{m} = OpLoad %uint %mode_r16"));
        let c = self.cu(3);
        self.emit(format!("{is_z} = OpIEqual %bool {m} {c}"));
        self.f16_bits(f, false, exact_tiny, Some(&is_z))
    }

    /// Two f32 values as one uint of f16 halves (`f16_pack2`).
    pub(super) fn f16_pack2(&mut self, lo: &str, hi: &str, exact_tiny: bool) -> String {
        let a = self.f16_res_tiny(lo, exact_tiny);
        let b = self.f16_res_tiny(hi, exact_tiny);
        let (sh, r) = (self.tmp(), self.tmp());
        let c16 = self.cu(16);
        self.emit(format!("{sh} = OpShiftLeftLogical %uint {b} {c16}"));
        self.emit(format!("{r} = OpBitwiseOr %uint {a} {sh}"));
        r
    }

    /// `v_pk_add_f16`, `v_pk_mul_f16`, `v_pk_fma_f16`: packed f16x2 (VOP3P) with op_sel / op_sel_hi / neg.
    pub(super) fn pk_f16(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        let ns = if op == "v_pk_fma_f16" { 3 } else { 2 };
        let sel = pk_bits(mods, "op_sel", &vec![0; ns]);
        let selhi = pk_bits(mods, "op_sel_hi", &vec![1; ns]);
        let nlo = pk_bits(mods, "neg_lo", &vec![0; ns]);
        let nhi = pk_bits(mods, "neg_hi", &vec![0; ns]);
        let mut srcs = Vec::new();
        for i in 0..ns {
            let u = self.src_h(&a[1 + i])?;
            let v2 = self.tmp();
            self.emit(format!("{v2} = OpExtInst %v2float %glsl UnpackHalf2x16 {u}"));
            let mut comps = Vec::new();
            for (half_sel, neg) in [(sel[i], nlo[i]), (selhi[i], nhi[i])] {
                let mut c = self.tmp();
                self.emit(format!("{c} = OpCompositeExtract %float {v2} {half_sel}"));
                if neg != 0 {
                    let n2 = self.tmp();
                    self.emit(format!("{n2} = OpFNegate %float {c}"));
                    c = n2;
                }
                comps.push(c);
            }
            let vv = self.tmp();
            self.emit(format!(
                "{vv} = OpCompositeConstruct %v2float {} {}",
                comps[0], comps[1]
            ));
            srcs.push(vv);
        }
        let (vx, vy) = (srcs[0].clone(), srcs[1].clone());
        let mut r = self.tmp();
        if op == "v_pk_fma_f16" {
            let mut comps = Vec::new();
            for k in 0..2 {
                let ex: [String; 3] = std::array::from_fn(|_| self.tmp());
                for (e, v) in ex.iter().zip([&vx, &vy, &srcs[2]]) {
                    self.emit(format!("{e} = OpCompositeExtract %float {v} {k}"));
                }
                comps.push(self.fma_f16_odd(&ex[0], &ex[1], &ex[2]));
            }
            self.emit(format!(
                "{r} = OpCompositeConstruct %v2float {} {}",
                comps[0], comps[1]
            ));
        } else {
            let add = op == "v_pk_add_f16";
            let k = if add { "OpFAdd" } else { "OpFMul" };
            self.emit(format!("{r} = {k} %v2float {vx} {vy}"));
            if add {
                r = self.sum_toward_zero2(&vx, &vy, &r);
            }
        }
        if mods.iter().any(|m| m == "clamp") {
            let c = self.tmp();
            let (z2, o2) = (self.tmp(), self.tmp());
            self.emit(format!("{z2} = OpCompositeConstruct %v2float %f0 %f0"));
            self.emit(format!("{o2} = OpCompositeConstruct %v2float %f1 %f1"));
            self.clamp01("%v2float", &c, &r, &z2, &o2);
            r = c;
        }
        let p = self.tmp();
        let (c0, c1) = (self.tmp(), self.tmp());
        self.emit(format!("{c0} = OpCompositeExtract %float {r} 0"));
        self.emit(format!("{c1} = OpCompositeExtract %float {r} 1"));
        let packed = self.f16_pack2(&c0, &c1, op == "v_pk_add_f16");
        self.emit(format!("{p} = OpCopyObject %uint {packed}"));
        self.dst(&a[0], &p)
    }
}

#[cfg(test)]
mod tests {
    use super::pk_bits;

    #[test]
    fn vop3p_lists() {
        let m = vec!["neg_lo:[1,0]".to_string(), "op_sel_hi:[0,1,1]".to_string()];
        assert_eq!(pk_bits(&m, "neg_lo", &[0, 0, 0]), vec![1, 0, 0]);
        assert_eq!(pk_bits(&m, "op_sel_hi", &[1, 1, 1]), vec![0, 1, 1]);
        assert_eq!(pk_bits(&m, "op_sel", &[0, 0]), vec![0, 0]);
    }
}
