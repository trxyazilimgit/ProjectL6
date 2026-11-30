//! PL6 (C3): the signed-byte dot products `v_dot4_i32_i8` / `v_dot4c_i32_i8` as one shared module function.
//!
//! The inline form (`Gen::dot4_i8`, valu.rs) spends 16 instructions (8 `OpBitFieldSExtract`, 4 `OpIMul`, 4 `OpIAdd`)
//! at every use; the FidelityFX ML upscaler passes use the op thousands of times (fspx xbox_05: 2,240 uses, 61% of
//! the module body). Here the same arithmetic, in the same order, is the body of `%h_dot4_i8(x, y, acc)` and each
//! use is one `OpFunctionCall`. The semantics are those of `dot4_i8` without modifiers: the four products of the
//! sign-extended bytes k of `x` and `y` (bits 8k..8k+7), summed, plus `acc`, modulo 2^32 (no saturation without
//! `clamp`).
//!
//! Only the plain form takes the helper. A use with any modifier (`clamp`, `op_sel`, `op_sel_hi`, `neg_*`) goes
//! the inline way, as before. So do non-`compact` modules (Python's spelling) and every use when
//! `RC_NO_DOT4_HELPER=1` is set: those modules are byte-identical to the ones made before this file existed.
//! No extension is needed (core SPIR-V only; the runtime does not enable `shaderIntegerDotProduct`).

use super::{Gen, Unsupported};
use crate::ir::Operand;

/// The helper's parameter types: x, y, the addend.
const DOT4_PARAMS: &[&str] = &["%uint", "%uint", "%int"];

/// `RC_NO_DOT4_HELPER=1`: every dot4 is inline, as before.
fn helper_off() -> bool {
    pl6_env::var_os("RC_NO_DOT4_HELPER").is_some()
}

impl Gen {
    /// `v_dot4_i32_i8 D, S0, S1, S2` / `v_dot4c_i32_i8 D, S0, S1` (D is the addend) through `%h_dot4_i8`.
    /// `Ok(false)`: not taken (a modifier, not `compact`, or switched off); the caller lowers it inline.
    pub(super) fn dot4_i8_helper(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<bool, Unsupported> {
        if !self.compact || !mods.is_empty() || helper_off() {
            return Ok(false);
        }
        let vop3p = op == "v_dot4_i32_i8";
        if a.len() < if vop3p { 4 } else { 3 } {
            return Ok(false);
        }
        let (x, y) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
        let acc = if vop3p { self.src_u(&a[3])? } else { self.src_u(&a[0])? };
        // The addend is passed as %int: the signature (uint, uint, int) -> uint differs from every other function
        // type of the module (the emulation's round functions are uint^n -> uint, `x.round_fn_types`), which would
        // otherwise be declared twice (spirv-val: duplicate non-aggregate type). OpIAdd takes mixed signedness.
        let acc_i = self.as_int(&acc);
        let r = self.helper_call(
            "dot4_i8",
            "%uint",
            DOT4_PARAMS,
            &[&x, &y, &acc_i],
            |g, p| g.dot4_i8_body(&p[0], &p[1], &p[2]),
        );
        self.dst(&a[0], &r)?;
        Ok(true)
    }

    /// The helper's body: `acc + sum_k sext(x.byte k) * sext(y.byte k)` mod 2^32 (`dot4_i8`'s order).
    fn dot4_i8_body(&mut self, x: &str, y: &str, acc: &str) -> String {
        let c8 = self.cu(8);
        let mut dot: Option<String> = None;
        for p in 0..4u32 {
            let [xb, yb, prod] = std::array::from_fn(|_| self.tmp());
            let off = self.cu(8 * p);
            self.emit(format!("{xb} = OpBitFieldSExtract %uint {x} {off} {c8}"));
            self.emit(format!("{yb} = OpBitFieldSExtract %uint {y} {off} {c8}"));
            self.emit(format!("{prod} = OpIMul %uint {xb} {yb}"));
            dot = Some(match dot {
                None => prod,
                Some(d) => {
                    let s = self.tmp();
                    self.emit(format!("{s} = OpIAdd %uint {d} {prod}"));
                    s
                }
            });
        }
        let total = self.tmp();
        self.emit(format!("{total} = OpIAdd %uint {acc} {}", dot.unwrap_or_default()));
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// The ISA: D = S2 + sum over k of sext8(S0[8k+7:8k]) * sext8(S1[8k+7:8k]), wrapping (no clamp).
    fn isa(x: u32, y: u32, acc: u32) -> u32 {
        (0..4).fold(acc, |s, k| {
            let a = (x >> (8 * k)) as u8 as i8 as i32;
            let b = (y >> (8 * k)) as u8 as i8 as i32;
            s.wrapping_add((a * b) as u32)
        })
    }

    /// Runs the helper's lines (the only ops it uses) on concrete values.
    fn run(g: &Gen, x: u32, y: u32, acc: u32) -> u32 {
        let f = &g.helper_fns["%h_dot4_i8"];
        let mut v: HashMap<String, u32> = g.consts.iter().map(|(k, n)| (n.clone(), *k)).collect();
        v.insert("%h_dot4_i8_p0".into(), x);
        v.insert("%h_dot4_i8_p1".into(), y);
        v.insert("%h_dot4_i8_p2".into(), acc);
        for l in f {
            let t: Vec<&str> = l.split_whitespace().collect();
            if t.len() >= 2 && t[0] == "OpReturnValue" {
                return v[t[1]];
            }
            if t.len() < 5 || t[1] != "=" {
                continue;
            }
            let o = |i: usize| v[t[i]];
            let r = match t[2] {
                "OpBitFieldSExtract" => {
                    let (off, cnt) = (o(5), o(6));
                    (((o(4) >> off) << (32 - cnt)) as i32 >> (32 - cnt)) as u32
                }
                "OpIMul" => o(4).wrapping_mul(o(5)),
                "OpIAdd" => o(4).wrapping_add(o(5)),
                "OpFunctionParameter" | "OpFunction" => continue,
                other => panic!("unexpected op {other} in the helper"),
            };
            v.insert(t[0].to_string(), r);
        }
        panic!("no OpReturnValue");
    }

    fn gen_with_helper() -> Gen {
        let mut g = Gen::new("cs", true, true);
        g.compact = true;
        let r = g.helper_call("dot4_i8", "%uint", DOT4_PARAMS, &["%t1", "%t2", "%t3"], |g, p| {
            g.dot4_i8_body(&p[0], &p[1], &p[2])
        });
        assert!(r.starts_with("%t"));
        g
    }

    #[test]
    fn dot4_helper_matches_the_isa() {
        let g = gen_with_helper();
        let f = &g.helper_fns["%h_dot4_i8"];
        assert_eq!(f[0], "%h_dot4_i8 = OpFunction %uint None %fn_h0");
        assert_eq!(g.helper_type_lines(), ["%fn_h0 = OpTypeFunction %uint %uint %uint %int"]);
        let edge = [
            0u32, 1, 0x7f, 0x80, 0xff, 0x7f7f_7f7f, 0x8080_8080, 0xffff_ffff, 0x0102_0304, 0x80ff_7f01,
            0x302_fb02, 0xfaf8_0114, 0xefff_f90a, 0x7fff_ffff, 0x8000_0000,
        ];
        let accs = [0u32, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0xffff_0000, 12345];
        for &x in &edge {
            for &y in &edge {
                for &acc in &accs {
                    assert_eq!(run(&g, x, y, acc), isa(x, y, acc), "x {x:#x} y {y:#x} acc {acc:#x}");
                }
            }
        }
        // Extremes of the sum: (-128)^2 * 4 = 65536, 127 * -128 * 4 = -65024; wrap past i32::MAX.
        assert_eq!(run(&g, 0x8080_8080, 0x8080_8080, 0), 65536);
        assert_eq!(run(&g, 0x7f7f_7f7f, 0x8080_8080, 0) as i32, -65024);
        assert_eq!(run(&g, 0x8080_8080, 0x8080_8080, 0x7fff_ffff), 0x8000_ffff);
        let mut s = 0x1234_5678u32;
        for _ in 0..20000 {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let (x, y, acc) = (s, s.rotate_left(11) ^ 0x9e37_79b9, s.wrapping_mul(2_654_435_761));
            assert_eq!(run(&g, x, y, acc), isa(x, y, acc));
        }
    }

    #[test]
    fn dot4_helper_is_shared_and_gated() {
        let mut g = gen_with_helper();
        let _ = g.helper_call("dot4_i8", "%uint", DOT4_PARAMS, &["%t4", "%t5", "%t6"], |g, p| {
            g.dot4_i8_body(&p[0], &p[1], &p[2])
        });
        assert_eq!(g.helper_fns.len(), 1);
        let calls = g.body.iter().filter(|l| l.contains("OpFunctionCall %uint %h_dot4_i8 ")).count();
        assert_eq!(calls, 2);
        // Not compact (Python's spelling) or with a modifier: the caller's inline lowering.
        let mut p = Gen::new("cs", true, true);
        assert!(!p.dot4_i8_helper("v_dot4c_i32_i8", &[], &[]).unwrap());
        p.compact = true;
        assert!(!p.dot4_i8_helper("v_dot4_i32_i8", &[], &["clamp".into()]).unwrap());
        assert!(p.helper_fns.is_empty() && p.body.is_empty());
    }
}
