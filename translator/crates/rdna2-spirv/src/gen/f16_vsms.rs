//! f16 results the vertex corpora need beyond gen/half.rs: `v_fma_mixlo_f16` / `v_fma_mixhi_f16` (ports of
//! `Gen.fma_mix_odd`, `Gen.f16_out` and `Gen.put_f16_bits` of `tools/rdna2spirv.py`).

use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};

impl Gen {
    fn land(&mut self, a: &str, b: &str) -> String {
        let r = self.tmp();
        self.emit(format!("{r} = OpLogicalAnd %bool {a} {b}"));
        r
    }

    /// fma(x, y, z) rounded to f32 with round-to-odd, so narrowing it to f16 rounds exactly once (`fma_mix_odd`).
    fn fma_mix_odd(&mut self, x: &str, y: &str, z: &str) -> String {
        let [r, p, np, pe, s, bb, sb, da, db, se] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{r} = OpExtInst %float %glsl Fma {x} {y} {z}"));
        self.emit(format!("{p} = OpFMul %float {x} {y}"));
        self.emit(format!("{np} = OpFNegate %float {p}"));
        self.emit(format!("{pe} = OpExtInst %float %glsl Fma {x} {y} {np}"));
        self.emit(format!("{s} = OpFAdd %float {p} {z}"));
        self.emit(format!("{bb} = OpFSub %float {s} {p}"));
        self.emit(format!("{sb} = OpFSub %float {s} {bb}"));
        self.emit(format!("{da} = OpFSub %float {p} {sb}"));
        self.emit(format!("{db} = OpFSub %float {z} {bb}"));
        self.emit(format!("{se} = OpFAdd %float {da} {db}"));
        let [tt, d0, res] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{tt} = OpFAdd %float {se} {pe}"));
        self.emit(format!("{d0} = OpFSub %float {s} {r}"));
        self.emit(format!("{res} = OpFAdd %float {d0} {tt}"));
        let [rbits, mag, lsb, even, nzr, ok, need] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{rbits} = OpBitcast %uint {r}"));
        let c = self.cu(0x7FFF_FFFF);
        self.emit(format!("{mag} = OpBitwiseAnd %uint {rbits} {c}"));
        let c1 = self.cu(1);
        self.emit(format!("{lsb} = OpBitwiseAnd %uint {rbits} {c1}"));
        let c0 = self.cu(0);
        self.emit(format!("{even} = OpIEqual %bool {lsb} {c0}"));
        self.emit(format!("{nzr} = OpULessThan %bool {c0} {mag}"));
        let c = self.cu(0x7F80_0000);
        self.emit(format!("{ok} = OpULessThan %bool {mag} {c}"));
        let (rnz, rfin) = (self.tmp(), self.tmp());
        self.emit(format!("{rnz} = OpFUnordNotEqual %bool {res} %f0"));
        self.emit(format!("{rfin} = OpFOrdEqual %bool {res} {res}"));
        let inexact = self.land(&rnz, &rfin);
        let [xb, yb, pb, pmag, ptiny, xnz, ynz, tiny, tsign, ebits0] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{pb} = OpBitcast %uint {p}"));
        let c = self.cu(0x7FFF_FFFF);
        self.emit(format!("{pmag} = OpBitwiseAnd %uint {pb} {c}"));
        let c = self.cu(0x1F80_0000);
        self.emit(format!("{ptiny} = OpULessThan %bool {pmag} {c}"));
        self.emit(format!("{xnz} = OpFUnordNotEqual %bool {x} %f0"));
        self.emit(format!("{ynz} = OpFUnordNotEqual %bool {y} %f0"));
        let both = self.land(&xnz, &ynz);
        self.emit(format!("{tiny} = OpLogicalAnd %bool {ptiny} {both}"));
        self.emit(format!("{xb} = OpBitcast %uint {x}"));
        self.emit(format!("{yb} = OpBitcast %uint {y}"));
        self.emit(format!("{tsign} = OpBitwiseXor %uint {xb} {yb}"));
        let (inexact2, ebits) = (self.tmp(), self.tmp());
        self.emit(format!("{inexact2} = OpLogicalOr %bool {inexact} {tiny}"));
        let l1 = self.land(&even, &inexact2);
        let l2 = self.land(&nzr, &ok);
        self.emit(format!("{need} = OpLogicalAnd %bool {l1} {l2}"));
        self.emit(format!("{ebits0} = OpBitcast %uint {res}"));
        self.emit(format!("{ebits} = OpSelect %uint {tiny} {tsign} {ebits0}"));
        let [xs, same, up, dn, adj, out, rr] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{xs} = OpBitwiseXor %uint {rbits} {ebits}"));
        let c = self.cu(0x8000_0000);
        self.emit(format!("{same} = OpULessThan %bool {xs} {c}"));
        self.emit(format!("{up} = OpIAdd %uint {rbits} {c1}"));
        self.emit(format!("{dn} = OpISub %uint {rbits} {c1}"));
        self.emit(format!("{adj} = OpSelect %uint {same} {up} {dn}"));
        self.emit(format!("{out} = OpSelect %uint {need} {adj} {rbits}"));
        self.emit(format!("{rr} = OpBitcast %float {out}"));
        let [ri, xi, yi, zi, anyi, ovf, sg, mx, fin, rfl] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{ri} = OpIsInf %bool {r}"));
        self.emit(format!("{xi} = OpIsInf %bool {x}"));
        self.emit(format!("{yi} = OpIsInf %bool {y}"));
        self.emit(format!("{zi} = OpIsInf %bool {z}"));
        let (xyi, nai) = (self.tmp(), self.tmp());
        self.emit(format!("{xyi} = OpLogicalOr %bool {xi} {yi}"));
        self.emit(format!("{anyi} = OpLogicalOr %bool {xyi} {zi}"));
        self.emit(format!("{nai} = OpLogicalNot %bool {anyi}"));
        self.emit(format!("{ovf} = OpLogicalAnd %bool {ri} {nai}"));
        self.emit(format!("{sg} = OpBitwiseAnd %uint {rbits} {c}"));
        let c = self.cu(0x7F7F_FFFF);
        self.emit(format!("{mx} = OpBitwiseOr %uint {sg} {c}"));
        self.emit(format!("{fin} = OpSelect %uint {ovf} {mx} {out}"));
        self.emit(format!("{rfl} = OpBitcast %float {fin}"));
        rfl
    }

    /// 16-bit `lo` into the low half of `d`, or the high half when `hi`, keeping the other half (`put_f16_bits`).
    pub(super) fn put_f16_bits(&mut self, d: &Operand, lo: &str, hi: bool) -> Result<(), Unsupported> {
        if !hi {
            return self.write_lo16(d, lo);
        }
        let Kind::Vgpr { r: dr, .. } = d.kind else {
            return Err(Unsupported("op_sel destination".into()));
        };
        let [old, keep, sh16, v] = std::array::from_fn(|_| self.tmp());
        let cur = self.load_reg(File::Vgpr, dr);
        self.emit(format!("{old} = OpCopyObject %uint {cur}"));
        let c = self.cu(0xFFFF);
        self.emit(format!("{keep} = OpBitwiseAnd %uint {old} {c}"));
        let c = self.cu(16);
        self.emit(format!("{sh16} = OpShiftLeftLogical %uint {lo} {c}"));
        self.emit(format!("{v} = OpBitwiseOr %uint {keep} {sh16}"));
        self.dst(d, &v)
    }

    /// fma of f16 values (widened) rounded to f32 with round-to-odd (`fma_f16_odd`).
    pub(super) fn fma_f16_odd(&mut self, x: &str, y: &str, z: &str) -> String {
        let [pr, s, bb, sb, da, db, err] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{pr} = OpFMul %float {x} {y}"));
        self.emit(format!("{s} = OpFAdd %float {pr} {z}"));
        self.emit(format!("{bb} = OpFSub %float {s} {pr}"));
        self.emit(format!("{sb} = OpFSub %float {s} {bb}"));
        self.emit(format!("{da} = OpFSub %float {pr} {sb}"));
        self.emit(format!("{db} = OpFSub %float {z} {bb}"));
        self.emit(format!("{err} = OpFAdd %float {da} {db}"));
        let [sbits, ebits, lsb, even, nz, fin, need, same, xs, up, dn, adj, res, r] =
            std::array::from_fn(|_| self.tmp());
        self.emit(format!("{sbits} = OpBitcast %uint {s}"));
        self.emit(format!("{ebits} = OpBitcast %uint {err}"));
        let (c1, c0) = (self.cu(1), self.cu(0));
        self.emit(format!("{lsb} = OpBitwiseAnd %uint {sbits} {c1}"));
        self.emit(format!("{even} = OpIEqual %bool {lsb} {c0}"));
        self.emit(format!("{nz} = OpFUnordNotEqual %bool {err} %f0"));
        self.emit(format!("{fin} = OpFOrdEqual %bool {err} {err}"));
        let l = self.land(&nz, &fin);
        self.emit(format!("{need} = OpLogicalAnd %bool {even} {l}"));
        self.emit(format!("{xs} = OpBitwiseXor %uint {sbits} {ebits}"));
        let c = self.cu(0x8000_0000);
        self.emit(format!("{same} = OpULessThan %bool {xs} {c}"));
        self.emit(format!("{up} = OpIAdd %uint {sbits} {c1}"));
        self.emit(format!("{dn} = OpISub %uint {sbits} {c1}"));
        self.emit(format!("{adj} = OpSelect %uint {same} {up} {dn}"));
        self.emit(format!("{res} = OpSelect %uint {need} {adj} {sbits}"));
        self.emit(format!("{r} = OpBitcast %float {res}"));
        r
    }

    /// `v_fmac_f16`: D = fma(S0, S1, D), the halves picked by op_sel, rounded once to f16.
    pub(super) fn fmac_f16(&mut self, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let (sel, dhi) = super::valu::opsel_bits(mods, 3);
        let x = self.f16_in(&a[1], sel[0] != 0)?;
        let y = self.f16_in(&a[2], sel[1] != 0)?;
        let z = self.f16_in(&a[0], sel[2] != 0)?;
        let r = self.fma_f16_odd(&x, &y, &z);
        let r = self.clamp_mods(&r, mods, false);
        let lo = self.f16_res(&r);
        self.put_f16_bits(&a[0], &lo, dhi != 0)
    }

    /// `v_fma_mixlo_f16` / `v_fma_mixhi_f16`: the mixed fma rounded once to f16, into the low or high half.
    pub(super) fn fma_mix_f16(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let v = self.fma_mix_srcs(a, mods)?;
        let r = self.fma_mix_odd(&v[0], &v[1], &v[2]);
        let r = self.clamp_mods(&r, mods, false);
        let lo = self.f16_res(&r);
        self.put_f16_bits(&a[0], &lo, op == "v_fma_mixhi_f16")
    }
}
