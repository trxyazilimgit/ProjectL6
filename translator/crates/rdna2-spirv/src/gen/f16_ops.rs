//! 16-bit float ALU ops and packed 16-bit ops, ported from `Gen._insn` of `tools/rdna2spirv.py`:
//! v_add/sub/subrev/mul/max/min_f16, v_rcp/rsq/sqrt/exp/log/floor/ceil/trunc/rndne_f16, v_med3/min3/max3_f16, v_fma_f16, v_fmaak/fmamk_f16, v_pk_fmac_f16, v_pk_max/min_f16, the packed
//! 16-bit integer ops (add/sub/mul_lo/mad/max/min, shifts) and v_alignbyte_b32. (v_pk_add/mul/fma_f16,
//! v_mul_hi_i32, v_cvt_pk_u16_u32 and v_alignbit_b32 are pk16.rs on rc-w64cs.) Temporaries are
//! allocated in Python's order so the modules come out identical.

use super::{Gen, Unsupported};
use crate::ir::{Insn, Kind, Operand};

/// `all_f16_nan_cond`: every half a constant NaN, a half that is never NaN, or a run-time condition.
enum NanCond {
    Always,
    Never,
    Cond(String),
}

/// A VOP3P `name:[...]` list, padded with 0 and cut to `n` entries (`bits` of the packed f16 ops).
fn pk_bits_padded(mods: &[String], name: &str, default: u32, n: usize) -> Vec<u32> {
    let key = format!("{name}:");
    match mods.iter().find(|m| m.starts_with(&key)) {
        None => vec![default; n],
        Some(m) => {
            let body = m.split_once('[').map_or("", |x| x.1).trim_end_matches(']');
            let mut v: Vec<u32> = body.split(',').map(|x| x.trim().parse().unwrap_or(0)).collect();
            v.resize(v.len() + n, 0);
            v.truncate(n);
            v
        }
    }
}

/// A VOP3P `name:[...]` list as written, or `None` when absent; `Err` when it doesn't parse.
fn pk_bits_raw(mods: &[String], name: &str) -> Result<Option<Vec<i64>>, ()> {
    let key = format!("{name}:");
    let Some(m) = mods.iter().find(|m| m.starts_with(&key)) else {
        return Ok(None);
    };
    let body = m.split_once('[').ok_or(())?.1;
    let body = body.strip_suffix(']').ok_or(())?;
    body.split(',')
        .map(|x| x.trim().parse::<i64>().map_err(|_| ()))
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

fn has_mod(o: &Operand, neg: bool) -> bool {
    if neg {
        o.neg == Some(true)
    } else {
        o.abs == Some(true)
    }
}

impl Gen {
    /// The ops of this file, or `None` for any other instruction.
    pub(super) fn f16_ops(&mut self, ins: &Insn, op: &str) -> Option<Result<(), Unsupported>> {
        let a = &ins.args;
        let mods = &ins.mods;
        Some(match op {
            "v_add_f16" | "v_sub_f16" | "v_subrev_f16" | "v_mul_f16" | "v_max_f16" | "v_min_f16" => {
                self.f16_binary(op, a, mods)
            }
            "v_fma_f16" => (|| {
                let (sel, dhi) = super::valu::opsel_bits(mods, 3);
                let mut v = Vec::new();
                for (i, s) in a[1..4].iter().enumerate() {
                    v.push(self.f16_in(s, sel[i] != 0)?);
                }
                let r = self.fma_f16_odd(&v[0], &v[1], &v[2]);
                let r = self.clamp_mods(&r, mods, false);
                self.f16_out(&a[0], &r, dhi != 0, false)
            })(),
            "v_fmamk_f16" | "v_fmaak_f16" => (|| {
                let mut v = Vec::new();
                for s in &a[1..4] {
                    v.push(self.f16_in(s, false)?);
                }
                let r = self.fma_f16_odd(&v[0], &v[1], &v[2]);
                self.f16_out(&a[0], &r, false, false)
            })(),
            "v_rcp_f16" | "v_rsq_f16" | "v_sqrt_f16" | "v_exp_f16" | "v_log_f16" | "v_floor_f16"
            | "v_ceil_f16" | "v_trunc_f16" | "v_rndne_f16" => self.f16_unary(op, a, mods),
            "v_med3_f16" | "v_min3_f16" | "v_max3_f16" => self.minmax3_f16(op, a, mods),
            "v_pk_fmac_f16" => self.pk_fmac_f16(ins),
            "v_pk_max_f16" | "v_pk_min_f16" => self.pk_minmax_f16(op, a, mods),
            "v_pk_add_u16" | "v_pk_add_i16" | "v_pk_sub_u16" | "v_pk_sub_i16" | "v_pk_mul_lo_u16"
            | "v_pk_mad_u16" | "v_pk_mad_i16" | "v_pk_max_u16" | "v_pk_max_i16" | "v_pk_min_u16"
            | "v_pk_min_i16" => self.pk_int16(op, a, mods),
            "v_pk_lshlrev_b16" | "v_pk_lshrrev_b16" | "v_pk_ashrrev_i16" => self.pk_shift16(op, a, mods),
            "v_alignbyte_b32" => self.alignbyte_b32(a),
            _ => return None,
        })
    }

    /// `f16_out`: narrow f32 `r` to f16 and write it to the low (or, with `hi`, the high) half of `d`.
    fn f16_out(&mut self, d: &Operand, r: &str, hi: bool, exact_tiny: bool) -> Result<(), Unsupported> {
        let lo = self.f16_res_tiny(r, exact_tiny);
        self.put_f16_bits(d, &lo, hi)
    }

    /// `_f16_const_nan`: whether `s`'s half `hi` is a NaN known at translate time.
    fn f16_const_nan(s: &Operand, hi: bool) -> Option<bool> {
        if s.sdwa_sel.is_some() {
            return None;
        }
        match s.kind {
            Kind::Fimm(v) => Some(v.is_nan()),
            Kind::Imm(v) => {
                let w = (v as u64 & 0xFFFF_FFFF) as u32;
                let hv = (w >> if hi { 16 } else { 0 }) & 0xFFFF;
                Some((hv & 0x7FFF) > 0x7C00)
            }
            _ => None,
        }
    }

    /// `_f16_half_word`.
    fn f16_half_word(&mut self, u: &str, hi: bool) -> String {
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

    /// `all_f16_nan_cond` over (half bits, constant NaN status) pairs.
    fn all_f16_nan_cond(&mut self, pairs: &[(String, Option<bool>)]) -> NanCond {
        if pairs.iter().any(|(_, st)| *st == Some(false)) {
            return NanCond::Never;
        }
        let mut checks = Vec::new();
        for (h, st) in pairs {
            if st.is_none() {
                let (ab, cond) = (self.tmp(), self.tmp());
                let c = self.cu(0x7FFF);
                self.emit(format!("{ab} = OpBitwiseAnd %uint {h} {c}"));
                let c = self.cu(0x7C00);
                self.emit(format!("{cond} = OpUGreaterThan %bool {ab} {c}"));
                checks.push(cond);
            }
        }
        let Some(first) = checks.first().cloned() else {
            return NanCond::Always;
        };
        let mut cond = first;
        for c in &checks[1..] {
            let nxt = self.tmp();
            self.emit(format!("{nxt} = OpLogicalAnd %bool {cond} {c}"));
            cond = nxt;
        }
        NanCond::Cond(cond)
    }

    /// `f16_in_bits`: `f16_in` plus the raw half (with neg/abs applied when `apply_mods`) and its constant NaN status.
    pub(super) fn f16_in_bits(
        &mut self,
        s: &Operand,
        hi: bool,
        apply_mods: bool,
    ) -> Result<(String, String, Option<bool>), Unsupported> {
        let u = self.src_h(s)?;
        let (v2, f) = (self.tmp(), self.tmp());
        self.emit(format!("{v2} = OpExtInst %v2float %glsl UnpackHalf2x16 {u}"));
        self.emit(format!("{f} = OpCompositeExtract %float {v2} {}", u8::from(hi)));
        let [ex, small, mant, mf, den, neg, isneg, sden, out] = std::array::from_fn(|_| self.tmp());
        let h = self.f16_half_word(&u, hi);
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
        let mut h_mod = h;
        if apply_mods {
            if has_mod(s, false) {
                let ha = self.tmp();
                let c = self.cu(0x7FFF);
                self.emit(format!("{ha} = OpBitwiseAnd %uint {h_mod} {c}"));
                h_mod = ha;
            }
            if has_mod(s, true) {
                let hn = self.tmp();
                let c = self.cu(0x8000);
                self.emit(format!("{hn} = OpBitwiseXor %uint {h_mod} {c}"));
                h_mod = hn;
            }
        }
        let ou = self.tou(&out);
        let m = self.modify(&ou, s);
        let v = self.tof(&m);
        Ok((v, h_mod, Self::f16_const_nan(s, hi)))
    }

    /// The f16 unary ops on the half op_sel picks, into the destination half op_sel picks (the other half is
    /// kept): v_rcp/rsq/sqrt_f16 with the hardware edge results (SPIR-V leaves 1/0, InverseSqrt(x <= 0) and
    /// Sqrt(x < 0) undefined, so those operands become 1.0 and rcp/rsq(+-0) = +-inf, rsq/sqrt of a negative =
    /// 0xfe00 are selected afterwards), v_exp/log_f16, v_floor/ceil/trunc/rndne_f16. rcp, rsq, sqrt, exp and log
    /// ignore MODE rounding. Ported from the f16 unary branch of `Gen._insn` (tools/rdna2spirv.py); v_fract_f16 is
    /// not ported.
    fn f16_unary(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let (sel, dhi) = super::valu::opsel_bits(mods, 1);
        let f = self.f16_in(&a[1], sel[0] != 0)?;
        let mut r = self.tmp();
        let func = match op {
            "v_rsq_f16" => Some("InverseSqrt"),
            "v_sqrt_f16" => Some("Sqrt"),
            "v_exp_f16" => Some("Exp2"),
            "v_log_f16" => Some("Log2"),
            "v_floor_f16" => Some("Floor"),
            "v_ceil_f16" => Some("Ceil"),
            "v_trunc_f16" => Some("Trunc"),
            "v_rndne_f16" => Some("RoundEven"),
            _ => None,
        };
        let mut x = f.clone();
        let mut edge = None;
        if matches!(op, "v_rcp_f16" | "v_rsq_f16" | "v_sqrt_f16") {
            let [sg, zero, below, bad] = std::array::from_fn(|_| self.tmp());
            let fu = self.tou(&f);
            let c = self.cu(0x8000_0000);
            self.emit(format!("{sg} = OpBitwiseAnd %uint {fu} {c}"));
            self.emit(format!("{zero} = OpFOrdEqual %bool {f} %f0"));
            self.emit(format!("{below} = OpFOrdLessThan %bool {f} %f0"));
            match op {
                "v_rcp_f16" => self.emit(format!("{bad} = OpCopyObject %bool {zero}")),
                "v_rsq_f16" => self.emit(format!("{bad} = OpFOrdLessThanEqual %bool {f} %f0")),
                _ => self.emit(format!("{bad} = OpCopyObject %bool {below}")),
            }
            x = self.tmp();
            self.emit(format!("{x} = OpSelect %float {bad} %f1 {f}"));
            edge = Some((sg, zero, below));
        }
        match func {
            Some(k) => self.emit(format!("{r} = OpExtInst %float %glsl {k} {x}")),
            None => self.emit(format!("{r} = OpFDiv %float %f1 {x}")),
        }
        if let Some((sg, zero, below)) = edge {
            let (ib, inf) = (self.tmp(), self.tmp());
            let nan_bits = self.cu(0xFFC0_0000);
            let nan = self.tof(&nan_bits);
            let t = self.tmp();
            let c = self.cu(0x7F80_0000);
            self.emit(format!("{ib} = OpBitwiseOr %uint {sg} {c}"));
            self.emit(format!("{inf} = OpBitcast %float {ib}"));
            if op != "v_sqrt_f16" {
                self.emit(format!("{t} = OpSelect %float {zero} {inf} {r}"));
                r = t;
            }
            if op != "v_rcp_f16" {
                let t = self.tmp();
                self.emit(format!("{t} = OpSelect %float {below} {nan} {r}"));
                r = t;
            }
        }
        let r = self.clamp_mods(&r, mods, false);
        let lo = if matches!(op, "v_rcp_f16" | "v_rsq_f16" | "v_sqrt_f16" | "v_exp_f16" | "v_log_f16") {
            self.f16_bits(&r, false, false, None)
        } else {
            self.f16_res(&r)
        };
        self.put_f16_bits(&a[0], &lo, dhi != 0)
    }

    /// v_med3_f16, v_min3_f16, v_max3_f16 on the halves op_sel picks (`_read_f16_minmax_srcs`, `med3_f` with
    /// selects, `_finish_f16_minmax_out` of tools/rdna2spirv.py): with any NaN operand med3 is min3 with the
    /// NaN-ignoring min; every operand a NaN gives src0's (modified) half.
    fn minmax3_f16(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let (sel, dhi) = super::valu::opsel_bits(mods, 3);
        let srcs = &a[1..4];
        let (vals, all_nan) = if mods.iter().any(|m| m == "clamp") {
            let mut v = Vec::new();
            for (i, s) in srcs.iter().enumerate() {
                v.push(self.f16_in(s, sel[i] != 0)?);
            }
            (v, None)
        } else {
            let mut v = Vec::new();
            let mut raw = Vec::new();
            for (i, s) in srcs.iter().enumerate() {
                let (x, h, st) = self.f16_in_bits(s, sel[i] != 0, i == 0)?;
                v.push(x);
                raw.push((h, st));
            }
            let all = self.all_f16_nan_cond(&raw);
            (v, Some((all, raw[0].0.clone())))
        };
        let r = if op == "v_med3_f16" {
            self.med3_f16_vals(&vals, srcs, &sel)
        } else {
            let f = if op.contains("max") { "NMax" } else { "NMin" };
            let (m, r) = (self.tmp(), self.tmp());
            self.emit(format!("{m} = OpExtInst %float %glsl {f} {} {}", vals[0], vals[1]));
            self.emit(format!("{r} = OpExtInst %float %glsl {f} {m} {}", vals[2]));
            r
        };
        let r = self.clamp_mods(&r, mods, false);
        match all_nan {
            None | Some((NanCond::Never, _)) => self.f16_out(&a[0], &r, dhi != 0, false),
            Some((NanCond::Always, h0)) => self.put_f16_bits(&a[0], &h0, dhi != 0),
            Some((NanCond::Cond(c), h0)) => {
                let lo = self.f16_res(&r);
                let s = self.tmp();
                self.emit(format!("{s} = OpSelect %uint {c} {h0} {lo}"));
                self.put_f16_bits(&a[0], &s, dhi != 0)
            }
        }
    }

    /// `med3_f` with f16 selects: the NaN-free median, or (any operand a NaN) NMin(NMin(x, y), z).
    fn med3_f16_vals(&mut self, vals: &[String], srcs: &[Operand], sel: &[u32]) -> String {
        let (x, y, z) = (&vals[0], &vals[1], &vals[2]);
        let [lo, hi, m1, m] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{lo} = OpExtInst %float %glsl NMin {x} {y}"));
        self.emit(format!("{hi} = OpExtInst %float %glsl NMax {x} {y}"));
        self.emit(format!("{m1} = OpExtInst %float %glsl NMax {z} {lo}"));
        self.emit(format!("{m} = OpExtInst %float %glsl NMin {m1} {hi}"));
        let mut checks = Vec::new();
        for (i, (v, s)) in vals.iter().zip(srcs).enumerate() {
            let bits = match s.kind {
                Kind::Imm(b) => Some(b as u32),
                Kind::Fimm(f) => Some((f as f32).to_bits()),
                _ => None,
            };
            if let Some(bits) = bits {
                let h = (if sel[i] != 0 { bits >> 16 } else { bits }) & 0xFFFF;
                if !((h & 0x7C00) == 0x7C00 && h & 0x3FF != 0) {
                    continue;
                }
            }
            let c = self.tmp();
            self.emit(format!("{c} = OpIsNan %bool {v}"));
            checks.push(c);
        }
        let Some(first) = checks.first().cloned() else {
            return m;
        };
        let mut nan = first;
        for c in &checks[1..] {
            let o = self.tmp();
            self.emit(format!("{o} = OpLogicalOr %bool {nan} {c}"));
            nan = o;
        }
        let mn = self.tmp();
        self.emit(format!("{mn} = OpExtInst %float %glsl NMin {lo} {z}"));
        let r = self.tmp();
        self.emit(format!("{r} = OpSelect %float {nan} {mn} {m}"));
        r
    }

    /// v_add/sub/subrev/mul/max/min_f16 on the halves op_sel picks; the other destination half is kept.
    fn f16_binary(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let (sel, dhi) = super::valu::opsel_bits(mods, 2);
        let minmax = op == "v_max_f16" || op == "v_min_f16";
        let mut vals = Vec::new();
        let mut nan: Option<(NanCond, String)> = None;
        if minmax && !mods.iter().any(|m| m == "clamp") {
            let mut raw = Vec::new();
            for (i, s) in a[1..3].iter().enumerate() {
                let (v, h, st) = self.f16_in_bits(s, sel[i] != 0, i == 0)?;
                vals.push(v);
                raw.push((h, st));
            }
            let all = self.all_f16_nan_cond(&raw);
            nan = Some((all, raw[0].0.clone()));
        } else {
            for (i, s) in a[1..3].iter().enumerate() {
                vals.push(self.f16_in(s, sel[i] != 0)?);
            }
        }
        if op == "v_subrev_f16" {
            vals.reverse();
        }
        let r = self.tmp();
        let k = match op {
            "v_add_f16" => Some("OpFAdd"),
            "v_sub_f16" | "v_subrev_f16" => Some("OpFSub"),
            "v_mul_f16" => Some("OpFMul"),
            _ => None,
        };
        let Some(k) = k else {
            let f = if op.contains("max") { "NMax" } else { "NMin" };
            self.emit(format!("{r} = OpExtInst %float %glsl {f} {} {}", vals[0], vals[1]));
            let r = self.clamp_mods(&r, mods, false);
            return match nan {
                None => self.f16_out(&a[0], &r, dhi != 0, false),
                Some((NanCond::Never, _)) => self.f16_out(&a[0], &r, dhi != 0, false),
                Some((NanCond::Always, h0)) => self.put_f16_bits(&a[0], &h0, dhi != 0),
                Some((NanCond::Cond(c), h0)) => {
                    let lo = self.f16_res(&r);
                    let s = self.tmp();
                    self.emit(format!("{s} = OpSelect %uint {c} {h0} {lo}"));
                    self.put_f16_bits(&a[0], &s, dhi != 0)
                }
            };
        };
        self.emit(format!("{r} = {k} %float {} {}", vals[0], vals[1]));
        let mut r = r;
        if k == "OpFAdd" {
            r = self.sum_toward_zero(&vals[0], &vals[1], &r);
        } else if k == "OpFSub" && self.round_mode {
            let ny = self.tmp();
            self.emit(format!("{ny} = OpFNegate %float {}", vals[1]));
            r = self.sum_toward_zero(&vals[0], &ny, &r);
        }
        let r = self.clamp_mods(&r, mods, false);
        self.f16_out(&a[0], &r, dhi != 0, k != "OpFMul")
    }

    /// `v_pk_fmac_f16`: D.f16[k] = fma(S0.f16[k], S1.f16[k], D.f16[k]), each half rounded once.
    fn pk_fmac_f16(&mut self, ins: &Insn) -> Result<(), Unsupported> {
        let a = &ins.args;
        let non_dpp = if ins.op.ends_with("_dpp") {
            ins.mods.iter().any(|m| {
                !matches!(m.as_str(), "row_mirror" | "row_half_mirror")
                    && ![
                        "dpp8:", "quad_perm:", "row_shl:", "row_shr:", "row_ror:", "row_share:",
                        "row_xmask:", "fi:", "bound_ctrl:", "row_mask:", "bank_mask:",
                    ]
                    .iter()
                    .any(|p| m.starts_with(p))
            })
        } else {
            !ins.mods.is_empty()
        };
        if non_dpp
            || ins.op.ends_with("_sdwa")
            || a.iter().any(|s| has_mod(s, true) || has_mod(s, false))
            || !matches!(a[0].kind, Kind::Vgpr { .. })
        {
            return Err(Unsupported("v_pk_fmac_f16 modifiers".into()));
        }
        let mut vecs = Vec::new();
        for s in [&a[1], &a[2], &a[0]] {
            let u = self.src_h(s)?;
            let v2 = self.tmp();
            self.emit(format!("{v2} = OpExtInst %v2float %glsl UnpackHalf2x16 {u}"));
            vecs.push(v2);
        }
        let mut comps = Vec::new();
        for k in 0..2 {
            let ex: [String; 3] = std::array::from_fn(|_| self.tmp());
            for (e, v) in ex.iter().zip(&vecs) {
                self.emit(format!("{e} = OpCompositeExtract %float {v} {k}"));
            }
            comps.push(self.fma_f16_odd(&ex[0], &ex[1], &ex[2]));
        }
        let p = self.tmp();
        let packed = self.f16_pack2(&comps[0], &comps[1], false);
        self.emit(format!("{p} = OpCopyObject %uint {packed}"));
        self.dst(&a[0], &p)
    }

    /// v_pk_max_f16 / v_pk_min_f16 (the add/mul/fma forms are pk16.rs on rc-w64cs).
    fn pk_minmax_f16(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let ns = 2;
        let sel = pk_bits_padded(mods, "op_sel", 0, ns);
        let selhi = pk_bits_padded(mods, "op_sel_hi", 1, ns);
        let nlo = pk_bits_padded(mods, "neg_lo", 0, ns);
        let nhi = pk_bits_padded(mods, "neg_hi", 0, ns);
        let clamp = mods.iter().any(|m| m == "clamp");
        let track = (op == "v_pk_min_f16" || op == "v_pk_max_f16") && !clamp;
        let mut pk_raw: [Vec<String>; 2] = [Vec::new(), Vec::new()];
        let mut pk_st: [Vec<Option<bool>>; 2] = [Vec::new(), Vec::new()];
        let mut pk_h0: Vec<String> = Vec::new();
        let mut srcs = Vec::new();
        for i in 0..ns {
            let u = self.src_h(&a[1 + i])?;
            let v2 = self.tmp();
            self.emit(format!("{v2} = OpExtInst %v2float %glsl UnpackHalf2x16 {u}"));
            let mut comps = Vec::new();
            let mut extracted: [Option<String>; 2] = [None, None];
            for (half_sel, neg) in [(sel[i], nlo[i]), (selhi[i], nhi[i])] {
                let mut c = self.tmp();
                self.emit(format!("{c} = OpCompositeExtract %float {v2} {half_sel}"));
                if neg != 0 {
                    let n2 = self.tmp();
                    self.emit(format!("{n2} = OpFNegate %float {c}"));
                    c = n2;
                }
                comps.push(c);
                if track {
                    let hs = (half_sel != 0) as usize;
                    if extracted[hs].is_none() {
                        extracted[hs] = Some(self.f16_half_word(&u, half_sel != 0));
                    }
                    let h_bits = extracted[hs].clone().unwrap_or_default();
                    if i < 2 {
                        pk_raw[i].push(h_bits.clone());
                        pk_st[i].push(Self::f16_const_nan(&a[1 + i], half_sel != 0));
                    }
                    if i == 0 {
                        if neg != 0 {
                            let hn = self.tmp();
                            let c = self.cu(0x8000);
                            self.emit(format!("{hn} = OpBitwiseXor %uint {h_bits} {c}"));
                            pk_h0.push(hn);
                        } else {
                            pk_h0.push(h_bits);
                        }
                    }
                }
            }
            let vv = self.tmp();
            self.emit(format!("{vv} = OpCompositeConstruct %v2float {} {}", comps[0], comps[1]));
            srcs.push(vv);
        }
        let (vx, vy) = (srcs[0].clone(), srcs[1].clone());
        let mut r = self.tmp();
        let f = if op.contains("max") { "NMax" } else { "NMin" };
        self.emit(format!("{r} = OpExtInst %v2float %glsl {f} {vx} {vy}"));
        if clamp {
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
        if track {
            let mut lanes = Vec::new();
            for (k, cv) in [&c0, &c1].into_iter().enumerate() {
                let pairs = [
                    (pk_raw[0][k].clone(), pk_st[0][k]),
                    (pk_raw[1][k].clone(), pk_st[1][k]),
                ];
                match self.all_f16_nan_cond(&pairs) {
                    NanCond::Always => lanes.push(pk_h0[k].clone()),
                    NanCond::Never => lanes.push(self.f16_res(cv)),
                    NanCond::Cond(both) => {
                        let hk = self.f16_res(cv);
                        let s = self.tmp();
                        self.emit(format!("{s} = OpSelect %uint {both} {} {hk}", pk_h0[k]));
                        lanes.push(s);
                    }
                }
            }
            let sh = self.tmp();
            let c = self.cu(16);
            self.emit(format!("{sh} = OpShiftLeftLogical %uint {} {c}", lanes[1]));
            self.emit(format!("{p} = OpBitwiseOr %uint {} {sh}", lanes[0]));
        } else {
            let packed = self.f16_pack2(&c0, &c1, false);
            self.emit(format!("{p} = OpCopyObject %uint {packed}"));
        }
        self.dst(&a[0], &p)
    }

    /// Packed 16-bit integer VOP3P ops (add/sub/mul_lo/mad/max/min).
    fn pk_int16(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let ns = if op.contains("_mad_") { 3 } else { 2 };
        let refuse = || Unsupported(format!("{op} modifiers"));
        let bits = |name: &str, default: i64| -> Result<Vec<i64>, Unsupported> {
            Ok(pk_bits_raw(mods, name).map_err(|_| refuse())?.unwrap_or_else(|| vec![default; ns]))
        };
        let (sel, selhi) = (bits("op_sel", 0)?, bits("op_sel_hi", 1)?);
        if sel.len() != ns
            || selhi.len() != ns
            || mods.iter().any(|m| {
                m != "clamp"
                    && !["op_sel:", "op_sel_hi:", "neg_lo:", "neg_hi:"].iter().any(|p| m.starts_with(p))
            })
            || bits("neg_lo", 0)?.iter().any(|x| *x != 0)
            || bits("neg_hi", 0)?.iter().any(|x| *x != 0)
        {
            return Err(refuse());
        }
        let kind = op["v_pk_".len()..].rsplit_once('_').map_or("", |x| x.0);
        let signed = op.ends_with("i16");
        let clamp = mods.iter().any(|m| m == "clamp") && matches!(kind, "add" | "sub" | "mad");
        let mut srcs = Vec::new();
        for s in &a[1..1 + ns] {
            srcs.push(self.src_u(s)?);
        }
        let ext = if signed { "OpBitFieldSExtract" } else { "OpBitFieldUExtract" };
        let mut halves = Vec::new();
        for sl in [&sel, &selhi] {
            let mut v = Vec::new();
            for i in 0..ns {
                let e = self.tmp();
                let (o, w) = (self.cu((16 * sl[i]) as u32), self.cu(16));
                self.emit(format!("{e} = {ext} %uint {} {o} {w}", srcs[i]));
                v.push(e);
            }
            let mut r = self.tmp();
            match kind {
                "add" | "sub" => {
                    let k = if kind == "add" { "OpIAdd" } else { "OpISub" };
                    self.emit(format!("{r} = {k} %uint {} {}", v[0], v[1]));
                }
                "mul_lo" => {
                    let xs = self.tmp();
                    let c = self.cu(16);
                    self.emit(format!("{xs} = OpShiftLeftLogical %uint {} {c}", v[0]));
                    let p16 = self.tmp();
                    self.emit(format!("{p16} = OpIMul %uint {xs} {}", v[1]));
                    self.emit(format!("{r} = OpShiftRightLogical %uint {p16} {c}"));
                }
                "mad" => {
                    let m = self.tmp();
                    self.emit(format!("{m} = OpIMul %uint {} {}", v[0], v[1]));
                    self.emit(format!("{r} = OpIAdd %uint {m} {}", v[2]));
                }
                _ => {
                    let f = format!(
                        "{}{}",
                        if signed { "S" } else { "U" },
                        if kind == "max" { "Max" } else { "Min" }
                    );
                    self.emit(format!("{r} = OpExtInst %uint %glsl {f} {} {}", v[0], v[1]));
                }
            }
            if clamp {
                let c = self.tmp();
                if signed {
                    let (lo, hi) = (self.cu(0xFFFF_8000), self.cu(0x7FFF));
                    self.emit(format!("{c} = OpExtInst %uint %glsl SClamp {r} {lo} {hi}"));
                } else if kind == "sub" {
                    let lt = self.tmp();
                    self.emit(format!("{lt} = OpULessThan %bool {} {}", v[0], v[1]));
                    let z = self.cu(0);
                    self.emit(format!("{c} = OpSelect %uint {lt} {z} {r}"));
                } else {
                    let k = self.cu(0xFFFF);
                    self.emit(format!("{c} = OpExtInst %uint %glsl UMin {r} {k}"));
                }
                r = c;
            }
            let r16 = self.tmp();
            let k = self.cu(0xFFFF);
            self.emit(format!("{r16} = OpBitwiseAnd %uint {r} {k}"));
            halves.push(r16);
        }
        let (hi, r) = (self.tmp(), self.tmp());
        let c = self.cu(16);
        self.emit(format!("{hi} = OpShiftLeftLogical %uint {} {c}", halves[1]));
        self.emit(format!("{r} = OpBitwiseOr %uint {} {hi}", halves[0]));
        self.dst(&a[0], &r)
    }

    /// Packed 16-bit shifts: v_pk_lshlrev_b16 / v_pk_lshrrev_b16 / v_pk_ashrrev_i16.
    fn pk_shift16(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let refuse = || Unsupported(format!("{op} modifiers"));
        let bits = |name: &str, default: i64| -> Result<Vec<i64>, Unsupported> {
            Ok(pk_bits_raw(mods, name).map_err(|_| refuse())?.unwrap_or_else(|| vec![default; 2]))
        };
        if mods.iter().any(|m| m == "clamp") {
            return Err(Unsupported(format!("{op} clamp")));
        }
        if mods
            .iter()
            .any(|m| !["op_sel:", "op_sel_hi:", "neg_lo:", "neg_hi:"].iter().any(|p| m.starts_with(p)))
            || a.iter().any(|s| has_mod(s, true) || has_mod(s, false))
        {
            return Err(refuse());
        }
        let cut = |mut v: Vec<i64>| {
            if v.len() == 3 {
                v.truncate(2);
            }
            v
        };
        let (sel, selhi) = (cut(bits("op_sel", 0)?), cut(bits("op_sel_hi", 1)?));
        let (nlo, nhi) = (cut(bits("neg_lo", 0)?), cut(bits("neg_hi", 0)?));
        if sel.len() != 2
            || selhi.len() != 2
            || nlo.len() != 2
            || nhi.len() != 2
            || sel.iter().chain(&selhi).any(|b| *b != 0 && *b != 1)
            || nlo.iter().chain(&nhi).any(|b| *b != 0)
        {
            return Err(refuse());
        }
        let sh_src = self.src_u(&a[1])?;
        let val_src = self.src_u(&a[2])?;
        let signed = op.ends_with("i16");
        let mut halves = Vec::new();
        for sl in [&sel, &selhi] {
            let [amt, val, am, r16] = std::array::from_fn(|_| self.tmp());
            if sl[0] != 0 {
                let half = self.tmp();
                let c = self.cu(16);
                self.emit(format!("{half} = OpShiftRightLogical %uint {sh_src} {c}"));
                let c = self.cu(15);
                self.emit(format!("{amt} = OpBitwiseAnd %uint {half} {c}"));
            } else {
                let (c0, c4) = (self.cu(0), self.cu(4));
                self.emit(format!("{amt} = OpBitFieldUExtract %uint {sh_src} {c0} {c4}"));
            }
            if sl[1] != 0 {
                let right = if signed { "OpShiftRightArithmetic" } else { "OpShiftRightLogical" };
                let c = self.cu(16);
                self.emit(format!("{val} = {right} %uint {val_src} {c}"));
            } else {
                let ext = if signed { "OpBitFieldSExtract" } else { "OpBitFieldUExtract" };
                let (c0, c16) = (self.cu(0), self.cu(16));
                self.emit(format!("{val} = {ext} %uint {val_src} {c0} {c16}"));
            }
            let k = match op {
                "v_pk_lshlrev_b16" => "OpShiftLeftLogical",
                "v_pk_lshrrev_b16" => "OpShiftRightLogical",
                _ => "OpShiftRightArithmetic",
            };
            self.emit(format!("{am} = {k} %uint {val} {amt}"));
            let c = self.cu(0xFFFF);
            self.emit(format!("{r16} = OpBitwiseAnd %uint {am} {c}"));
            halves.push(r16);
        }
        let (hi, r) = (self.tmp(), self.tmp());
        let c = self.cu(16);
        self.emit(format!("{hi} = OpShiftLeftLogical %uint {} {c}", halves[1]));
        self.emit(format!("{r} = OpBitwiseOr %uint {} {hi}", halves[0]));
        self.dst(&a[0], &r)
    }

    /// `v_alignbyte_b32`: ({src0, src1} >> 8 * (src2 & 3)) low 32 bits.
    fn alignbyte_b32(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        if let Some(sh) = self.imm_val(&a[3]) {
            let m = (sh & 3) * 8;
            if m == 0 {
                let u = self.src_u(&a[2])?;
                return self.dst(&a[0], &u);
            }
            let hi = self.src_u(&a[1])?;
            let lo = self.src_u(&a[2])?;
            let [a1, b1, r] = std::array::from_fn(|_| self.tmp());
            let (cm, ci) = (self.cu(m), self.cu(32 - m));
            self.emit(format!("{a1} = OpShiftRightLogical %uint {lo} {cm}"));
            self.emit(format!("{b1} = OpShiftLeftLogical %uint {hi} {ci}"));
            self.emit(format!("{r} = OpBitwiseOr %uint {a1} {b1}"));
            return self.dst(&a[0], &r);
        }
        let hi = self.src_u(&a[1])?;
        let lo = self.src_u(&a[2])?;
        let sh = self.src_u(&a[3])?;
        let [m, b, inv0, inv, a1, b1, nz, r0, r] = std::array::from_fn(|_| self.tmp());
        let c = self.cu(3);
        self.emit(format!("{m} = OpBitwiseAnd %uint {sh} {c}"));
        self.emit(format!("{b} = OpShiftLeftLogical %uint {m} {c}"));
        let c = self.cu(32);
        self.emit(format!("{inv0} = OpISub %uint {c} {b}"));
        let c = self.cu(31);
        self.emit(format!("{inv} = OpBitwiseAnd %uint {inv0} {c}"));
        self.emit(format!("{a1} = OpShiftRightLogical %uint {lo} {b}"));
        self.emit(format!("{b1} = OpShiftLeftLogical %uint {hi} {inv}"));
        self.emit(format!("{r0} = OpBitwiseOr %uint {a1} {b1}"));
        let c = self.cu(0);
        self.emit(format!("{nz} = OpINotEqual %bool {b} {c}"));
        self.emit(format!("{r} = OpSelect %uint {nz} {r0} {lo}"));
        self.dst(&a[0], &r)
    }
}
