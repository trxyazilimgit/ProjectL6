//! Vector and scalar ops the vertex, mesh and geometry corpora need, ported from `Gen._insn` of
//! `tools/rdna2spirv.py` (v_bcnt, f16 mixes, cube, v_rcp_iflag, v_xad, v_mad/mac(_legacy), v_madak/madmk, v_perm,
//! v_movrel*, the GS sendmsg/LDS ring). The ops shader-recompiler also ported (salu.rs: v_bfm, v_bfi, find-bit,
//! s_not_b64, s_bcnt, s_min/max, s_abs, s_sext, s_bitset, v_cvt_pk_u8, v_pack_b32_f16, v_mul_legacy, s_getpc) are
//! dispatched there only.

use super::{Gen, Unsupported};
use crate::ir::{Insn, Kind, Operand};

impl Gen {
    /// The ops of this file, or `None` for any other instruction.
    pub(super) fn alu_vsms(&mut self, ins: &Insn, op: &str) -> Option<Result<(), Unsupported>> {
        let a = &ins.args;
        Some(match op {
            "s_sendmsg" if self.stage == "gs" && !a.is_empty() => self.gs_sendmsg(a),
            _ if self.stage == "gs"
                && op.starts_with("ds_")
                && !op.starts_with("ds_swizzle")
                && !op.starts_with("ds_bpermute")
                && !op.starts_with("ds_permute") =>
            {
                self.gs_ds(op, a, &ins.mods)
            }
            "v_bcnt_u32_b32" => self.v_bcnt(a),
            "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => self.fma_mix_f16(op, a, &ins.mods),
            "v_fmac_f16" => self.fmac_f16(a, &ins.mods),
            "v_xad_u32" => self.v_xad(a),
            "v_mad_legacy_f32" | "v_mac_legacy_f32" => self.mad_legacy(op, a, &ins.mods),
            "v_mad_f32" | "v_mac_f32" => self.mad_f32(op, a, &ins.mods),
            "v_perm_b32" => self.v_perm(a),
            "v_madak_f32" | "v_madmk_f32" => (|| {
                let (x, y, z) = (self.src_f(&a[1])?, self.src_f(&a[2])?, self.src_f(&a[3])?);
                let (m, r) = (self.tmp(), self.tmp());
                self.emit(format!("{m} = OpFMul %float {x} {y}"));
                self.emit(format!("{r} = OpFAdd %float {m} {z}"));
                let u = self.tou(&r);
                self.dst(&a[0], &u)
            })(),
            "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32" => self.movrel(op, a),
            "v_rcp_iflag_f32" => (|| {
                let x = self.src_f(&a[1])?;
                let r = self.tmp();
                self.emit(format!("{r} = OpFDiv %float %f1 {x}"));
                let r = self.clamp_mods(&r, &ins.mods, true);
                let u = self.tou(&r);
                self.dst(&a[0], &u)
            })(),
            "v_cubema_f32" | "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" => self.cube(op, a, &ins.mods),
            _ => return None,
        })
    }

    /// Pointer to VGPR `reg + offset`, VGPR 0 when out of range, and whether it was in range (`relative_vgpr_ptr`).
    fn relative_vgpr_ptr(&mut self, reg: u32, offset: &str) -> (String, String) {
        let [index, valid, safe, ptr] = std::array::from_fn(|_| self.tmp());
        let c = self.cu(reg);
        self.emit(format!("{index} = OpIAdd %uint {c} {offset}"));
        self.emit(format!("{valid} = OpULessThan %bool {index} %n256"));
        let c0 = self.cu(0);
        self.emit(format!("{safe} = OpSelect %uint {valid} {index} {c0}"));
        self.emit(format!("{ptr} = OpAccessChain %_ptr_Function_uint %vgpr {safe}"));
        (ptr, valid)
    }

    /// `v_movrels_b32` (read VGPR[S0 + M0]), `v_movreld_b32` (write VGPR[D + M0]), `v_movrelsd_b32` (both),
    /// `v_movrelsd_2_b32` (each side by its own M0 field).
    fn movrel(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let (Kind::Vgpr { r: dr, .. }, Kind::Vgpr { r: sr, .. }) = (&a[0].kind, &a[1].kind) else {
            return Err(Unsupported(format!("{op} operands")));
        };
        let (dr, sr) = (*dr, *sr);
        let m0 = self.tmp();
        self.emit(format!("{m0} = OpLoad %uint %m0"));
        let (mut m0_src, mut m0_dst) = (m0.clone(), m0.clone());
        if op == "v_movrelsd_2_b32" {
            let [s, hi, d] = std::array::from_fn(|_| self.tmp());
            let c = self.cu(0x3FF);
            self.emit(format!("{s} = OpBitwiseAnd %uint {m0} {c}"));
            let c16 = self.cu(16);
            self.emit(format!("{hi} = OpShiftRightLogical %uint {m0} {c16}"));
            self.emit(format!("{d} = OpBitwiseAnd %uint {hi} {c}"));
            (m0_src, m0_dst) = (s, d);
        }
        let v = if op == "v_movreld_b32" {
            self.load_reg(super::File::Vgpr, sr)
        } else {
            let (sp, _) = self.relative_vgpr_ptr(sr, &m0_src);
            let v = self.tmp();
            self.emit(format!("{v} = OpLoad %uint {sp}"));
            v
        };
        if op == "v_movrels_b32" {
            return self.dst(&a[0], &v);
        }
        let (dp, valid) = self.relative_vgpr_ptr(dr, &m0_dst);
        let [old, write, sel] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{old} = OpLoad %uint {dp}"));
        let act = self.active_b();
        self.emit(format!("{write} = OpLogicalAnd %bool {act} {valid}"));
        self.emit(format!("{sel} = OpSelect %uint {write} {v} {old}"));
        self.emit(format!("OpStore {dp} {sel}"));
        Ok(())
    }

    /// `v_xad_u32`: (S0 ^ S1) + S2.
    fn v_xad(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let (x, y, z) = (self.src_u(&a[1])?, self.src_u(&a[2])?, self.src_u(&a[3])?);
        let (t, r) = (self.tmp(), self.tmp());
        self.emit(format!("{t} = OpBitwiseXor %uint {x} {y}"));
        self.emit(format!("{r} = OpIAdd %uint {t} {z}"));
        self.dst(&a[0], &r)
    }

    /// A subnormal sum flushed before output modifiers and again after them (`flush_f32_mods`).
    fn flush_f32_mods(&mut self, v: &str, mods: &[String]) -> String {
        let v = self.flush_f32(v);
        if mods
            .iter()
            .any(|m| m == "clamp" || m.starts_with("mul:") || m.starts_with("div:"))
        {
            let c = self.clamp_mods(&v, mods, true);
            return self.flush_f32(&c);
        }
        v
    }

    /// `v_mad_legacy_f32` / `v_mac_legacy_f32`: 0 * anything is 0 after the flush, then the add.
    fn mad_legacy(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let srcs = if op == "v_mac_legacy_f32" {
            [&a[1], &a[2], &a[0]]
        } else {
            [&a[1], &a[2], &a[3]]
        };
        let mut v = Vec::new();
        for s in srcs {
            let f = self.src_f(s)?;
            v.push(self.flush_f32(&f));
        }
        let (x, y, z) = (&v[0], &v[1], &v[2]);
        let [m, zx, zy, either, sel, r] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{m} = OpFMul %float {x} {y}"));
        self.emit(format!("{zx} = OpFOrdEqual %bool {x} %f0"));
        self.emit(format!("{zy} = OpFOrdEqual %bool {y} %f0"));
        self.emit(format!("{either} = OpLogicalOr %bool {zx} {zy}"));
        let mf = self.flush_f32(&m);
        self.emit(format!("{sel} = OpSelect %float {either} %f0 {mf}"));
        self.emit(format!("{r} = OpFAdd %float {sel} {z}"));
        let r = self.flush_f32_mods(&r, mods);
        let u = self.tou(&r);
        self.dst(&a[0], &u)
    }

    /// `v_mad_f32` / `v_mac_f32`: unfused, every step flushed.
    fn mad_f32(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let (x, y, z) = if op == "v_mac_f32" {
            (self.src_f(&a[1])?, self.src_f(&a[2])?, self.src_f(&a[0])?)
        } else {
            (self.src_f(&a[1])?, self.src_f(&a[2])?, self.src_f(&a[3])?)
        };
        let (x, y, z) = (self.flush_f32(&x), self.flush_f32(&y), self.flush_f32(&z));
        let (m, r) = (self.tmp(), self.tmp());
        self.emit(format!("{m} = OpFMul %float {x} {y}"));
        let mf = self.flush_f32(&m);
        self.emit(format!("{r} = OpFAdd %float {mf} {z}"));
        let r = self.flush_f32_mods(&r, mods);
        let u = self.tou(&r);
        self.dst(&a[0], &u)
    }

    /// `v_perm_b32` with a known selector (`permute_known_selector`).
    fn perm_known(&mut self, s0: &str, s1: &str, selector: u32) -> String {
        if selector == 0x0302_0100 {
            return s1.to_string();
        }
        if selector == 0x0706_0504 {
            return s0.to_string();
        }
        let bytes: Vec<u32> = (0..4).map(|i| (selector >> (8 * i)) & 0xFF).collect();
        let init: u32 = bytes
            .iter()
            .enumerate()
            .filter(|(_, c)| **c > 12)
            .map(|(i, _)| 0xFFu32 << (8 * i))
            .sum();
        let mut out = self.cu(init);
        for (i, &code) in bytes.iter().enumerate() {
            if code >= 12 {
                continue;
            }
            let (byte, result) = (self.tmp(), self.tmp());
            if code < 8 {
                let src = if code < 4 { s1 } else { s0 };
                let (o, c8) = (self.cu(8 * (code & 3)), self.cu(8));
                self.emit(format!("{byte} = OpBitFieldUExtract %uint {src} {o} {c8}"));
            } else {
                let src = if code < 10 { s1 } else { s0 };
                let (o, c1) = (self.cu(15 + 16 * (code & 1)), self.cu(1));
                self.emit(format!("{byte} = OpBitFieldSExtract %uint {src} {o} {c1}"));
            }
            let (o, c8) = (self.cu(8 * i as u32), self.cu(8));
            self.emit(format!("{result} = OpBitFieldInsert %uint {out} {byte} {o} {c8}"));
            out = result;
        }
        out
    }

    /// `v_perm_b32`: byte i of the result picks from the 8 bytes {S0, S1} by selector byte i.
    fn v_perm(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let (s0, s1) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
        if let Some(selector) = self.imm_val(&a[3]) {
            let r = self.perm_known(&s0, &s1, selector);
            return self.dst(&a[0], &r);
        }
        let sel = self.src_u(&a[3])?;
        let mut out = self.cu(0);
        for i in 0..4u32 {
            let [sb, lo_pick, hi_pick, k, b, k3, sh, chosen, inrange, val, shifted, acc] =
                std::array::from_fn(|_| self.tmp());
            let (o, c8) = (self.cu(8 * i), self.cu(8));
            self.emit(format!("{sb} = OpBitFieldUExtract %uint {sel} {o} {c8}"));
            let c = self.cu(7);
            self.emit(format!("{k} = OpBitwiseAnd %uint {sb} {c}"));
            let c = self.cu(4);
            self.emit(format!("{b} = OpULessThan %bool {k} {c}"));
            let c = self.cu(3);
            self.emit(format!("{k3} = OpBitwiseAnd %uint {k} {c}"));
            self.emit(format!("{sh} = OpIMul %uint {k3} {c8}"));
            self.emit(format!("{lo_pick} = OpShiftRightLogical %uint {s1} {sh}"));
            self.emit(format!("{hi_pick} = OpShiftRightLogical %uint {s0} {sh}"));
            self.emit(format!("{chosen} = OpSelect %uint {b} {lo_pick} {hi_pick}"));
            self.emit(format!("{inrange} = OpULessThan %bool {sb} {c8}"));
            let [k2, in_s1, sgn_src, sgn_sh, sgn_bit, sgn, sb_hi, is_sgn, cst, ff, big] =
                std::array::from_fn(|_| self.tmp());
            let c = self.cu(2);
            self.emit(format!("{k2} = OpBitwiseAnd %uint {k3} {c}"));
            let c0 = self.cu(0);
            self.emit(format!("{in_s1} = OpIEqual %bool {k2} {c0}"));
            self.emit(format!("{sgn_src} = OpSelect %uint {in_s1} {s1} {s0}"));
            let (c15, c4, c1) = (self.cu(15), self.cu(4), self.cu(1));
            self.emit(format!("{sgn_sh} = OpBitFieldInsert %uint {c15} {k3} {c4} {c1}"));
            self.emit(format!("{sgn_bit} = OpBitFieldUExtract %uint {sgn_src} {sgn_sh} {c1}"));
            let cff = self.cu(0xFF);
            self.emit(format!("{sgn} = OpIMul %uint {sgn_bit} {cff}"));
            let c = self.cu(0xFC);
            self.emit(format!("{sb_hi} = OpBitwiseAnd %uint {sb} {c}"));
            self.emit(format!("{is_sgn} = OpIEqual %bool {sb_hi} {c8}"));
            let c = self.cu(13);
            self.emit(format!("{big} = OpUGreaterThanEqual %bool {sb} {c}"));
            self.emit(format!("{cst} = OpSelect %uint {big} {cff} {c0}"));
            self.emit(format!("{ff} = OpSelect %uint {is_sgn} {sgn} {cst}"));
            self.emit(format!("{val} = OpSelect %uint {inrange} {chosen} {ff}"));
            let m8 = self.tmp();
            self.emit(format!("{m8} = OpBitwiseAnd %uint {val} {cff}"));
            self.emit(format!("{shifted} = OpShiftLeftLogical %uint {m8} {o}"));
            self.emit(format!("{acc} = OpBitwiseOr %uint {out} {shifted}"));
            out = acc;
        }
        self.dst(&a[0], &out)
    }

    /// `v_bcnt_u32_b32`: set bits of S0 plus S1.
    fn v_bcnt(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let (x, acc) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
        let (c, r) = (self.tmp(), self.tmp());
        self.emit(format!("{c} = OpBitCount %uint {x}"));
        self.emit(format!("{r} = OpIAdd %uint {c} {acc}"));
        self.dst(&a[0], &r)
    }
}
