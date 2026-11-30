//! Compares: `v_cmp_*` into VCC or an SGPR mask, `v_cmpx_*` into EXEC, `s_cmp_*` / `s_cmpk_*` into SCC (`compare`,
//! `compare_x`, `write_compare_result`). 32-bit integer and f32 types; a scalar compare of a lane mask needs the
//! wave-wide mask reads and is refused.

use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};

/// Where a compare's result goes.
enum Dest<'a> {
    Scc,
    Exec,
    Mask(&'a Operand),
}

fn float_op(cond: &str) -> Option<&'static str> {
    Some(match cond {
        "lt" => "OpFOrdLessThan",
        "le" => "OpFOrdLessThanEqual",
        "gt" => "OpFOrdGreaterThan",
        "ge" => "OpFOrdGreaterThanEqual",
        "eq" => "OpFOrdEqual",
        "neq" => "OpFUnordNotEqual",
        "lg" => "OpFOrdNotEqual",
        "nlg" => "OpFUnordEqual",
        "nlt" => "OpFUnordGreaterThanEqual",
        "ngt" => "OpFUnordLessThanEqual",
        "nle" => "OpFUnordGreaterThan",
        "nge" => "OpFUnordLessThan",
        _ => return None,
    })
}

fn int_op(cond: &str, signed: bool) -> Option<&'static str> {
    Some(match (cond, signed) {
        ("lt", true) => "OpSLessThan",
        ("lt", false) => "OpULessThan",
        ("le", true) => "OpSLessThanEqual",
        ("le", false) => "OpULessThanEqual",
        ("gt", true) => "OpSGreaterThan",
        ("gt", false) => "OpUGreaterThan",
        ("ge", true) => "OpSGreaterThanEqual",
        ("ge", false) => "OpUGreaterThanEqual",
        ("eq", _) => "OpIEqual",
        ("ne" | "lg", _) => "OpINotEqual",
        _ => return None,
    })
}

impl Gen {
    /// `v_cmp_*`, `v_cmpx_*`, `s_cmp_*`, `s_cmpk_*`.
    pub(super) fn compare_op(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        if let Some(rest) = op.strip_prefix("s_cmpk_") {
            let Kind::Imm(v) = a[1].kind else {
                return Err(Unsupported(format!("{op} operand")));
            };
            let mut v = v & 0xFFFF;
            if rest.ends_with("i32") && v & 0x8000 != 0 {
                v -= 0x10000;
            }
            let k = Operand {
                kind: Kind::Imm(v),
                ..a[1].clone()
            };
            let srcs = [a[0].clone(), k];
            return self.compare(&format!("s_cmp_{rest}"), &srcs, Dest::Scc, &[]);
        }
        if op.starts_with("s_cmp_") {
            return self.compare(op, &a[0..2], Dest::Scc, &[]);
        }
        let srcs = &a[a.len() - 2..];
        if let Some(rest) = op.strip_prefix("v_cmpx_") {
            return self.compare(&format!("v_cmp_{rest}"), srcs, Dest::Exec, mods);
        }
        self.compare(op, srcs, Dest::Mask(&a[0]), mods)
    }

    fn compare(
        &mut self,
        op: &str,
        srcs: &[Operand],
        dest: Dest,
        mods: &[String],
    ) -> Result<(), Unsupported> {
        let (sel, _) = super::valu::opsel_bits(mods, 2);
        let parts: Vec<&str> = op.split('_').collect();
        let (cond, ty) = (parts[2], parts[3]);
        let scalar = matches!(dest, Dest::Scc);
        let is_float = ty == "f32" || ty == "f16";
        let (x, y, k) = match ty {
            "f32" => {
                let (x, y) = (self.src_f(&srcs[0])?, self.src_f(&srcs[1])?);
                (x, y, float_op(cond))
            }
            // f16: op_sel picks each source's half, compared as f32 (exact for f16 values).
            "f16" => {
                let x = self.f16_in(&srcs[0], sel[0] != 0)?;
                let y = self.f16_in(&srcs[1], sel[1] != 0)?;
                (x, y, float_op(cond))
            }
            "u32" | "i32" => {
                // Beyond Python: a scalar compare of a lane mask compares the wave's gathered mask word.
                let (mut x, mut y) = if scalar
                    && (self.holds_lane_mask(&srcs[0]) || self.holds_lane_mask(&srcs[1]))
                {
                    (self.scalar_word(&srcs[0])?, self.scalar_word(&srcs[1])?)
                } else {
                    (self.src_u(&srcs[0])?, self.src_u(&srcs[1])?)
                };
                if ty == "i32" {
                    x = self.as_int(&x);
                    y = self.as_int(&y);
                }
                (x, y, int_op(cond, ty == "i32"))
            }
            // 16-bit integer compares: the op_sel halves, sign- or zero-extended (`compare`).
            "u16" | "i16" => {
                let (x, y) = (self.src_u(&srcs[0])?, self.src_u(&srcs[1])?);
                let (xs, ys) = (self.tmp(), self.tmp());
                let f = if ty == "i16" { "OpBitFieldSExtract" } else { "OpBitFieldUExtract" };
                let (o0, c16) = (self.cu(if sel[0] != 0 { 16 } else { 0 }), self.cu(16));
                self.emit(format!("{xs} = {f} %uint {x} {o0} {c16}"));
                let (o1, c16) = (self.cu(if sel[1] != 0 { 16 } else { 0 }), self.cu(16));
                self.emit(format!("{ys} = {f} %uint {y} {o1} {c16}"));
                let (x, y) = if ty == "i16" { (self.as_int(&xs), self.as_int(&ys)) } else { (xs, ys) };
                (x, y, int_op(cond, ty == "i16"))
            }
            _ => return Err(Unsupported(format!("rust: {op}"))),
        };
        let mut b = self.tmp();
        let constant: &[&str] = if is_float {
            &["f", "tru", "o", "u"]
        } else {
            &["f", "t"]
        };
        if constant.contains(&cond) {
            if cond == "o" || cond == "u" {
                let (nx, ny, either) = (self.tmp(), self.tmp(), self.tmp());
                self.emit(format!("{nx} = OpIsNan %bool {x}"));
                self.emit(format!("{ny} = OpIsNan %bool {y}"));
                self.emit(format!("{either} = OpLogicalOr %bool {nx} {ny}"));
                if cond == "u" {
                    b = either;
                } else {
                    self.emit(format!("{b} = OpLogicalNot %bool {either}"));
                }
            } else {
                let v = if cond == "f" { "%false" } else { "%true" };
                self.emit(format!("{b} = OpCopyObject %bool {v}"));
            }
        } else if let Some(k) = k {
            if is_float && cond == "lg" {
                let (lt, gt) = (self.tmp(), self.tmp());
                self.emit(format!("{lt} = OpFOrdLessThan %bool {x} {y}"));
                self.emit(format!("{gt} = OpFOrdGreaterThan %bool {x} {y}"));
                self.emit(format!("{b} = OpLogicalOr %bool {lt} {gt}"));
            } else {
                self.emit(format!("{b} = {k} %bool {x} {y}"));
            }
        } else {
            return Err(Unsupported(op.to_string()));
        }
        self.write_compare_result(&b, dest)
    }

    fn write_compare_result(&mut self, b: &str, dest: Dest) -> Result<(), Unsupported> {
        let r = self.tmp();
        let scalar = matches!(dest, Dest::Scc);
        let mut bm = b.to_string();
        if matches!(dest, Dest::Mask(_)) {
            bm = self.tmp();
            let act = self.active_b();
            self.emit(format!("{bm} = OpLogicalAnd %bool {b} {act}"));
        }
        let (one, zero) = (self.cu(if scalar { 1 } else { 0xFFFF_FFFF }), self.cu(0));
        self.emit(format!("{r} = OpSelect %uint {bm} {one} {zero}"));
        match dest {
            Dest::Scc => self.emit(format!("OpStore %scc {r}")),
            Dest::Exec => {
                let (a2, a3) = (self.tmp(), self.tmp());
                self.emit(format!("{a2} = OpLoad %bool %active"));
                self.emit(format!("{a3} = OpLogicalAnd %bool {a2} {b}"));
                self.emit(format!("OpStore %active {a3}"));
                self.uses_active = true;
            }
            Dest::Mask(d) => match &d.kind {
                Kind::Special(t) if t == "vcc" || t == "vcc_lo" => {
                    self.emit(format!("OpStore %vcc {r}"))
                }
                // wave32: vcc_hi is a plain SGPR (107) holding this lane's mask word (Python: "v_cmp destination").
                Kind::Special(t) if t == "vcc_hi" && !self.wave64 => {
                    self.vcc_hi_lane = true;
                    self.emit(format!("OpStore %vcc_hi {r}"))
                }
                Kind::Sgpr { r: s, n } => {
                    self.store_reg(File::Sgpr, *s, &r);
                    if *n == 2 {
                        self.store_reg(File::Sgpr, s + 1, &r);
                    }
                }
                _ => return Err(Unsupported("v_cmp destination".into())),
            },
        }
        Ok(())
    }

    /// `s_mulk_i32`, `s_addk_i32`: `D = D op simm16`.
    pub(super) fn s_opk(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let Kind::Imm(v) = a[1].kind else {
            return Err(Unsupported(format!("{op} operand")));
        };
        let v = (v & 0xFFFF) as u32;
        let k = if v & 0x8000 != 0 {
            v.wrapping_sub(0x10000)
        } else {
            v
        };
        let x = self.src_u(&a[0])?;
        let r = self.tmp();
        let c = self.cu(k);
        let opk = if op == "s_mulk_i32" {
            "OpIMul"
        } else {
            "OpIAdd"
        };
        self.emit(format!("{r} = {opk} %uint {x} {c}"));
        self.dst(&a[0], &r)?;
        if op == "s_addk_i32" {
            self.scc_add_overflow(&x, &c, &r, false);
        }
        Ok(())
    }
}

impl Gen {
    fn b(&mut self, line: String) -> String {
        let t = self.tmp();
        self.emit(format!("{t} = {line}"));
        t
    }

    /// `v_cmp_class_f32`, `v_cmpx_class_f32`: the source's IEEE class against the 10-bit mask (`cmp_class`).
    pub(super) fn cmp_class_f32(
        &mut self,
        a: &[Operand],
        exec_only: bool,
        f16: bool,
        mods: &[String],
    ) -> Result<(), Unsupported> {
        if f16
            && mods
                .iter()
                .any(|m| m == "clamp" || m.starts_with("mul:") || m.starts_with("div:"))
        {
            return Err(Unsupported("v_cmp_class_f16 output modifier".into()));
        }
        let src = &a[a.len() - 2];
        let (sign, absu, exp, man, emax, quiet_at);
        if f16 {
            let mask = self.src_h(&a[a.len() - 1])?;
            let (sel, dhi) = super::valu::opsel_bits(mods, 2);
            if sel[1] != 0 || dhi != 0 {
                return Err(Unsupported("v_cmp_class_f16 op_sel".into()));
            }
            let mut u = self.src_h(src)?;
            if sel[0] != 0 {
                let t = self.tmp();
                let c = self.cu(16);
                self.emit(format!("{t} = OpShiftRightLogical %uint {u} {c}"));
                u = t;
            }
            let mut h = self.tmp();
            let c = self.cu(0xFFFF);
            self.emit(format!("{h} = OpBitwiseAnd %uint {u} {c}"));
            if src.abs == Some(true) {
                let t = self.tmp();
                let c = self.cu(0x7FFF);
                self.emit(format!("{t} = OpBitwiseAnd %uint {h} {c}"));
                h = t;
            }
            if src.neg == Some(true) {
                let t = self.tmp();
                let c = self.cu(0x8000);
                self.emit(format!("{t} = OpBitwiseXor %uint {h} {c}"));
                h = t;
            }
            let [s_, a_, e_, m_] = std::array::from_fn(|_| self.tmp());
            let c = self.cu(15);
            self.emit(format!("{s_} = OpShiftRightLogical %uint {h} {c}"));
            let c = self.cu(0x7FFF);
            self.emit(format!("{a_} = OpBitwiseAnd %uint {h} {c}"));
            let c = self.cu(10);
            self.emit(format!("{e_} = OpShiftRightLogical %uint {a_} {c}"));
            let c = self.cu(0x3FF);
            self.emit(format!("{m_} = OpBitwiseAnd %uint {a_} {c}"));
            (sign, absu, exp, man, emax, quiet_at) = (s_, a_, e_, m_, 31u32, 0x200u32);
            return self.cmp_class_tail(a, exec_only, mask, sign, absu, exp, man, emax, quiet_at);
        }
        let mask = self.src_u(&a[a.len() - 1])?;
        let plain = Operand {
            abs: None,
            neg: None,
            ..src.clone()
        };
        let mut u = self.src_u(&plain)?;
        if src.abs == Some(true) {
            let g = self.tmp();
            let c = self.cu(0x7FFF_FFFF);
            self.emit(format!("{g} = OpBitwiseAnd %uint {u} {c}"));
            u = g;
        }
        if src.neg == Some(true) {
            let g = self.tmp();
            let c = self.cu(0x8000_0000);
            self.emit(format!("{g} = OpBitwiseXor %uint {u} {c}"));
            u = g;
        }
        let (s_, a_) = (self.tmp(), self.tmp());
        let (c31, cabs) = (self.cu(31), self.cu(0x7FFF_FFFF));
        self.emit(format!("{s_} = OpShiftRightLogical %uint {u} {c31}"));
        self.emit(format!("{a_} = OpBitwiseAnd %uint {u} {cabs}"));
        let (e_, m_) = (self.tmp(), self.tmp());
        let (c23, cm) = (self.cu(23), self.cu(0x7F_FFFF));
        self.emit(format!("{e_} = OpShiftRightLogical %uint {a_} {c23}"));
        self.emit(format!("{m_} = OpBitwiseAnd %uint {a_} {cm}"));
        (sign, absu, exp, man, emax, quiet_at) = (s_, a_, e_, m_, 255u32, 0x40_0000u32);
        self.cmp_class_tail(a, exec_only, mask, sign, absu, exp, man, emax, quiet_at)
    }

    #[allow(clippy::too_many_arguments)]
    fn cmp_class_tail(
        &mut self,
        a: &[Operand],
        exec_only: bool,
        mask: String,
        sign: String,
        absu: String,
        exp: String,
        man: String,
        emax: u32,
        quiet_at: u32,
    ) -> Result<(), Unsupported> {
        let neg = self.tmp_bool_nz(&sign);
        let (z, c255, cq) = (self.cu(0), self.cu(emax), self.cu(quiet_at));
        let is_zero = self.b(format!("OpIEqual %bool {absu} {z}"));
        let exp0 = self.b(format!("OpIEqual %bool {exp} {z}"));
        let expmax = self.b(format!("OpIEqual %bool {exp} {c255}"));
        let man0 = self.b(format!("OpIEqual %bool {man} {z}"));
        let quiet = self.b(format!("OpUGreaterThanEqual %bool {man} {cq}"));
        let man_nz = self.b(format!("OpLogicalNot %bool {man0}"));
        let is_inf = self.b(format!("OpLogicalAnd %bool {expmax} {man0}"));
        let is_nan = self.b(format!("OpLogicalAnd %bool {expmax} {man_nz}"));
        let not_quiet = self.b(format!("OpLogicalNot %bool {quiet}"));
        let snan = self.b(format!("OpLogicalAnd %bool {is_nan} {not_quiet}"));
        let qnan = self.b(format!("OpLogicalAnd %bool {is_nan} {quiet}"));
        let denorm = self.b(format!("OpLogicalAnd %bool {exp0} {man_nz}"));
        let n0 = self.b(format!("OpLogicalNot %bool {exp0}"));
        let n1 = self.b(format!("OpLogicalNot %bool {expmax}"));
        let normal = self.b(format!("OpLogicalAnd %bool {n0} {n1}"));
        let pos = self.b(format!("OpLogicalNot %bool {neg}"));
        let mut classes = vec![snan, qnan];
        for (x, s) in [
            (&is_inf, &neg),
            (&normal, &neg),
            (&denorm, &neg),
            (&is_zero, &neg),
            (&is_zero, &pos),
            (&denorm, &pos),
            (&normal, &pos),
            (&is_inf, &pos),
        ] {
            let c = self.b(format!("OpLogicalAnd %bool {x} {s}"));
            classes.push(c);
        }
        let mut acc = "%false".to_string();
        for (i, c) in classes.iter().enumerate() {
            let ci = self.cu(1 << i);
            let bit = self.b(format!("OpBitwiseAnd %uint {mask} {ci}"));
            let on = self.b(format!("OpINotEqual %bool {bit} {z}"));
            let hit = self.b(format!("OpLogicalAnd %bool {on} {c}"));
            acc = self.b(format!("OpLogicalOr %bool {acc} {hit}"));
        }
        let act = self.active_b();
        let acc = self.b(format!("OpLogicalAnd %bool {acc} {act}"));
        if exec_only {
            self.emit(format!("OpStore %active {acc}"));
            self.uses_active = true;
            return Ok(());
        }
        let all = self.cu(0xFFFF_FFFF);
        let r = self.b(format!("OpSelect %uint {acc} {all} {z}"));
        let d = &a[0];
        match &d.kind {
            _ if a.len() == 2 => self.emit(format!("OpStore %vcc {r}")),
            Kind::Special(t) if t == "vcc" || t == "vcc_lo" => {
                self.emit(format!("OpStore %vcc {r}"))
            }
            Kind::Special(t) if t == "exec" || t == "exec_lo" => self.set_exec(&r),
            Kind::Special(t) if t == "null" => {}
            Kind::Special(t) if t == "vcc_hi" && !self.wave64 => {
                self.vcc_hi_lane = true;
                self.emit(format!("OpStore %vcc_hi {r}"))
            }
            Kind::Sgpr { r: s, n } => {
                self.store_reg(File::Sgpr, *s, &r);
                if *n == 2 {
                    self.store_reg(File::Sgpr, s + 1, &r);
                }
            }
            _ => return Err(Unsupported("mask destination".into())),
        }
        Ok(())
    }

    /// `s_mul_hi_u32`: the high word of the 64-bit product; SCC is not written.
    pub(super) fn s_mul_hi_u32(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let (x, y) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
        let (s, r) = (self.tmp(), self.tmp());
        self.emit(format!("{s} = OpUMulExtended %umul {x} {y}"));
        self.emit(format!("{r} = OpCompositeExtract %uint {s} 1"));
        self.dst(&a[0], &r)
    }
}
