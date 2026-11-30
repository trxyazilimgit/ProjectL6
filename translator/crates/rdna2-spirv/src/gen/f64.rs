//! `v_add_f64` and `v_cvt_f32_f64`: register pairs as doubles (shaderFloat64). Port of that branch of
//! `Gen._insn` and of `f64_source_words`, `dst_f64`, `clamp_mods_f64`, `dconst` and `f64_add_mode` in
//! `tools/rdna2spirv.py`.

use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};

impl Gen {
    /// The two words of an f64 source (`f64_source_words`).
    fn f64_source_words(&mut self, s: &Operand, op: &str) -> Result<(String, String), Unsupported> {
        let bits: u64 = match s.kind {
            Kind::Vgpr { r, n: 2 } => return Ok((self.load_reg(File::Vgpr, r), self.load_reg(File::Vgpr, r + 1))),
            Kind::Sgpr { r, n: 2 } => return Ok((self.load_reg(File::Sgpr, r), self.load_reg(File::Sgpr, r + 1))),
            Kind::Imm(v) if s.f64_literal => {
                return Ok((self.cu(0), self.cu((v as u64 & 0xFFFF_FFFF) as u32)));
            }
            Kind::Fimm(v) if s.f64_literal => {
                // Python takes src["v"] & 0xFFFFFFFF of the literal: a float literal has no such form.
                let _ = v;
                return Err(Unsupported(format!("{op} operand")));
            }
            Kind::Fimm(v) => v.to_bits(),
            Kind::Imm(v) => v as u64,
            _ => return Err(Unsupported(format!("{op} operand"))),
        };
        Ok((self.cu((bits & 0xFFFF_FFFF) as u32), self.cu((bits >> 32) as u32)))
    }

    /// An f64 source as a `%double`, its abs then neg applied.
    fn f64_src(&mut self, s: &Operand, op: &str) -> Result<String, Unsupported> {
        let (lo, hi) = self.f64_source_words(s, op)?;
        let (v2, mut d) = (self.tmp(), self.tmp());
        self.emit(format!("{v2} = OpCompositeConstruct %v2uint_d {lo} {hi}"));
        self.emit(format!("{d} = OpBitcast %double {v2}"));
        if s.abs == Some(true) {
            let t = self.tmp();
            self.emit(format!("{t} = OpExtInst %double %glsl FAbs {d}"));
            d = t;
        }
        if s.neg == Some(true) {
            let t = self.tmp();
            self.emit(format!("{t} = OpFNegate %double {d}"));
            d = t;
        }
        Ok(d)
    }

    /// A `%double` constant (`dconst`): its two words, bitcast.
    fn dconst(&mut self, x: f64) -> String {
        let bits = x.to_bits();
        let (lo, hi) = (self.cu((bits & 0xFFFF_FFFF) as u32), self.cu((bits >> 32) as u32));
        let (v2, d) = (self.tmp(), self.tmp());
        self.emit(format!("{v2} = OpCompositeConstruct %v2uint_d {lo} {hi}"));
        self.emit(format!("{d} = OpBitcast %double {v2}"));
        d
    }

    /// `clamp_mods_f64`: omod scales first, then clamp to [0, 1] (GLSL.std.450 FClamp).
    fn clamp_mods_f64(&mut self, v: &str, mods: &[String]) -> String {
        let mut v = v.to_string();
        for m in mods {
            let k = match m.as_str() {
                "mul:2" => 2.0,
                "mul:4" => 4.0,
                "div:2" => 0.5,
                _ => continue,
            };
            let g = self.tmp();
            let c = self.dconst(k);
            self.emit(format!("{g} = OpFMul %double {v} {c}"));
            v = g;
        }
        if mods.iter().any(|m| m == "clamp") {
            let g = self.tmp();
            let (z, o) = (self.dconst(0.0), self.dconst(1.0));
            self.clamp01("%double", &g, &v, &z, &o);
            return g;
        }
        v
    }

    /// `dst_f64`: a `%double` into the VGPR pair `d`, output modifiers applied.
    fn dst_f64(&mut self, d: &Operand, value: &str, mods: &[String], op: &str) -> Result<(), Unsupported> {
        let Kind::Vgpr { r, n: 2 } = d.kind else {
            return Err(Unsupported(format!("{op} destination")));
        };
        let result = self.clamp_mods_f64(value, mods);
        let pair = self.tmp();
        self.emit(format!("{pair} = OpBitcast %v2uint_d {result}"));
        for i in 0..2 {
            let word = self.tmp();
            self.emit(format!("{word} = OpCompositeExtract %uint {pair} {i}"));
            self.dst(&Operand::new(Kind::Vgpr { r: r + i, n: 1 }), &word)?;
        }
        Ok(())
    }

    /// `v_add_f64`, `v_cvt_f32_f64`.
    pub(super) fn f64_op(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        self.uses_f64 = true;
        if op == "v_cvt_f32_f64" {
            let x = self.f64_src(&a[1], op)?;
            let r = self.tmp();
            self.emit(format!("{r} = OpFConvert %float {x}"));
            let c = self.clamp_mods(&r, mods, true);
            let u = self.tou(&c);
            return self.dst(&a[0], &u);
        }
        let x = self.f64_src(&a[1], op)?;
        let y = self.f64_src(&a[2], op)?;
        let mut r = self.tmp();
        self.emit(format!("{r} = OpFAdd %double {x} {y}"));
        if self.round_mode {
            // MODE rounds the sum itself; clamp/omod then apply to the rounded value, as on the hardware.
            let [m2, mlo, mhi, n2, rd] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{m2} = OpBitcast %v2uint_d {r}"));
            self.emit(format!("{mlo} = OpCompositeExtract %uint {m2} 0"));
            self.emit(format!("{mhi} = OpCompositeExtract %uint {m2} 1"));
            let (mlo, mhi) = self.f64_add_mode(&x, &y, &r, &mlo, &mhi);
            self.emit(format!("{n2} = OpCompositeConstruct %v2uint_d {mlo} {mhi}"));
            self.emit(format!("{rd} = OpBitcast %double {n2}"));
            r = rd;
        }
        // VOP3 f64 ops carry HasClamp and HasOMod (LLVM VOPProfile, f64 is a modifier type).
        self.dst_f64(&a[0], &r, mods, op)
    }

    /// `f64_add_mode`: under MODE round toward zero, a sum that the nearest rounding took away from zero steps one
    /// ulp back (FastTwoSum on the magnitude-ordered operands; a finite sum that overflowed becomes +-DBL_MAX).
    fn f64_add_mode(&mut self, x: &str, y: &str, r: &str, lo: &str, hi: &str) -> (String, String) {
        let [xv, xlo, xhi, yv, ylo, yhi, axhi, ayhi] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{xv} = OpBitcast %v2uint_d {x}"));
        self.emit(format!("{xlo} = OpCompositeExtract %uint {xv} 0"));
        self.emit(format!("{xhi} = OpCompositeExtract %uint {xv} 1"));
        self.emit(format!("{yv} = OpBitcast %v2uint_d {y}"));
        self.emit(format!("{ylo} = OpCompositeExtract %uint {yv} 0"));
        self.emit(format!("{yhi} = OpCompositeExtract %uint {yv} 1"));
        let mask = self.cu(0x7FFF_FFFF);
        self.emit(format!("{axhi} = OpBitwiseAnd %uint {xhi} {mask}"));
        self.emit(format!("{ayhi} = OpBitwiseAnd %uint {yhi} {mask}"));
        let [hlt, heq, llt, tie, swap, a, b] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{hlt} = OpULessThan %bool {axhi} {ayhi}"));
        self.emit(format!("{heq} = OpIEqual %bool {axhi} {ayhi}"));
        self.emit(format!("{llt} = OpULessThan %bool {xlo} {ylo}"));
        self.emit(format!("{tie} = OpLogicalAnd %bool {heq} {llt}"));
        self.emit(format!("{swap} = OpLogicalOr %bool {hlt} {tie}"));
        self.emit(format!("{a} = OpSelect %double {swap} {y} {x}"));
        self.emit(format!("{b} = OpSelect %double {swap} {x} {y}"));
        let (bb, e) = (self.tmp(), self.tmp());
        self.emit(format!("{bb} = OpFSub %double {r} {a}"));
        self.emit(format!("{e} = OpFSub %double {b} {bb}"));
        let (z2, zd) = (self.tmp(), self.tmp());
        let c0 = self.cu(0);
        self.emit(format!("{z2} = OpCompositeConstruct %v2uint_d {c0} {c0}"));
        self.emit(format!("{zd} = OpBitcast %double {z2}"));
        let [en, rp, ep, rn, a1, a2, away] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{rp} = OpFOrdGreaterThan %bool {r} {zd}"));
        self.emit(format!("{rn} = OpFOrdLessThan %bool {r} {zd}"));
        self.emit(format!("{en} = OpFOrdLessThan %bool {e} {zd}"));
        self.emit(format!("{ep} = OpFOrdGreaterThan %bool {e} {zd}"));
        self.emit(format!("{a1} = OpLogicalAnd %bool {rp} {en}"));
        self.emit(format!("{a2} = OpLogicalAnd %bool {rn} {ep}"));
        self.emit(format!("{away} = OpLogicalOr %bool {a1} {a2}"));
        // overflow: r is inf while x and y are finite
        let [ri, xi, yi, xn, yn, xs, ys, xf, of] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{ri} = OpIsInf %bool {r}"));
        self.emit(format!("{xi} = OpIsInf %bool {x}"));
        self.emit(format!("{yi} = OpIsInf %bool {y}"));
        self.emit(format!("{xn} = OpIsNan %bool {x}"));
        self.emit(format!("{yn} = OpIsNan %bool {y}"));
        self.emit(format!("{xs} = OpLogicalOr %bool {xi} {xn}"));
        self.emit(format!("{ys} = OpLogicalOr %bool {yi} {yn}"));
        self.emit(format!("{xf} = OpLogicalOr %bool {xs} {ys}"));
        let nf = self.tmp();
        self.emit(format!("{nf} = OpLogicalNot %bool {xf}"));
        self.emit(format!("{of} = OpLogicalAnd %bool {ri} {nf}"));
        let [step, any, m, isz] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{any} = OpLogicalOr %bool {away} {of}"));
        self.emit(format!("{m} = OpLoad %uint %mode_r16"));
        let c3 = self.cu(3);
        self.emit(format!("{isz} = OpIEqual %bool {m} {c3}"));
        self.emit(format!("{step} = OpLogicalAnd %bool {any} {isz}"));
        // one ulp toward zero on the magnitude bits: (hi:lo) - 1 (inf - 1 = DBL_MAX)
        let [nlo, bor, bu, nhi, rlo, rhi] = std::array::from_fn(|_| self.tmp());
        let c1 = self.cu(1);
        self.emit(format!("{nlo} = OpISub %uint {lo} {c1}"));
        let c0 = self.cu(0);
        self.emit(format!("{bor} = OpIEqual %bool {lo} {c0}"));
        self.emit(format!("{bu} = OpSelect %uint {bor} {c1} {c0}"));
        self.emit(format!("{nhi} = OpISub %uint {hi} {bu}"));
        self.emit(format!("{rlo} = OpSelect %uint {step} {nlo} {lo}"));
        self.emit(format!("{rhi} = OpSelect %uint {step} {nhi} {hi}"));
        (rlo, rhi)
    }
}
