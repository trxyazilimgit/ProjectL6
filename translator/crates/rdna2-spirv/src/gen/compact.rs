//! Beyond Python: `compact` modules (`Gen::compact`). The translation is the same; only its spelling is smaller.
//! Float constants are typed `OpConstant %float` declarations instead of an `OpBitcast` at every use, and the
//! idioms that repeat at every float operand or memory access (`flush_f32`, `host_addr`, `f16_in`) are module
//! functions called with the same arguments instead of inline copies of the same instructions.

use super::Gen;

/// The exact SPIR-V hex-float literal of an f32 that is zero or normal; `None` for subnormals, infinities and NaNs
/// (those keep their `OpBitcast` of the `%uint` constant).
pub fn float_literal(bits: u32) -> Option<String> {
    let sign = if bits >> 31 != 0 { "-" } else { "" };
    let exp = (bits >> 23) & 0xff;
    let man = bits & 0x7f_ffff;
    if exp == 0 {
        return (man == 0).then(|| format!("{sign}0x0p+0"));
    }
    if exp == 0xff {
        return None;
    }
    let e = exp as i32 - 127;
    let frac = format!("{:06x}", man << 1);
    let frac = frac.trim_end_matches('0');
    Some(if frac.is_empty() {
        format!("{sign}0x1p{e:+}")
    } else {
        format!("{sign}0x1.{frac}p{e:+}")
    })
}

impl Gen {
    /// `compact`: the typed float constant with the bits of `%uint` constant `u`, if `u` is one and has a literal.
    pub(crate) fn const_float(&mut self, u: &str) -> Option<String> {
        if !self.compact {
            return None;
        }
        let v = u32::from_str_radix(u.strip_prefix("%c")?, 16).ok()?;
        if self.consts.get(&v).map(String::as_str) != Some(u) {
            return None;
        }
        float_literal(v)?;
        Some(
            self.fconsts
                .entry(v)
                .or_insert_with(|| format!("%fk{v:x}"))
                .clone(),
        )
    }

    /// The `OpConstant %float` lines of `fconsts`.
    pub(crate) fn float_constant_lines(&self) -> Vec<String> {
        self.fconsts
            .iter()
            .map(|(v, id)| {
                format!("{id} = OpConstant %float {}", float_literal(*v).expect("literal"))
            })
            .collect()
    }

    /// `compact`: calls the module function `%h_<name>` (result type `ret`, parameter types `params`) with `args`,
    /// creating it on first use from what `body` emits for the parameter ids; `body` returns the result id.
    pub(crate) fn helper_call(
        &mut self,
        name: &str,
        ret: &str,
        params: &[&str],
        args: &[&str],
        body: impl FnOnce(&mut Gen, &[String]) -> String,
    ) -> String {
        let f = format!("%h_{name}");
        if !self.helper_fns.contains_key(&f) {
            let key = format!("{ret} {}", params.join(" "));
            let n = self.helper_types.len();
            let ty = self
                .helper_types
                .entry(key)
                .or_insert_with(|| format!("%fn_h{n}"))
                .clone();
            let ps: Vec<String> = (0..params.len()).map(|i| format!("{f}_p{i}")).collect();
            // The helper's bitcasts are its own: none of them may stand in for a value of the caller.
            let memo = self.bitcast_from.clone();
            let mut result = String::new();
            let lines = self.with_body(|g| result = body(g, &ps));
            self.bitcast_from = memo;
            let mut fl = vec![format!("{f} = OpFunction {ret} None {ty}")];
            fl.extend(
                ps.iter()
                    .zip(params)
                    .map(|(p, t)| format!("{p} = OpFunctionParameter {t}")),
            );
            fl.push(format!("{f}_entry = OpLabel"));
            fl.extend(lines);
            fl.push(format!("OpReturnValue {result}"));
            fl.push("OpFunctionEnd".into());
            self.helper_fns.insert(f.clone(), fl);
        }
        let r = self.tmp();
        self.emit(format!("{r} = OpFunctionCall {ret} {f} {}", args.join(" ")));
        r
    }

    /// The `OpTypeFunction` lines of the helpers.
    pub(crate) fn helper_type_lines(&self) -> Vec<String> {
        self.helper_types
            .iter()
            .map(|(key, id)| format!("{id} = OpTypeFunction {key}"))
            .collect()
    }

    /// All helper function lines, in creation order.
    pub(crate) fn helper_lines(&self) -> Vec<String> {
        self.helper_fns.values().flatten().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_literals_are_exact() {
        let mut text = String::from(
            "OpCapability Shader\nOpMemoryModel Logical GLSL450\n%float = OpTypeFloat 32\n",
        );
        let samples: Vec<u32> = [
            0u32, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 0x3f00_0000, 0x0080_0000, 0x7f7f_ffff,
            0xff7f_ffff, 0x3380_0000, 0x4f7f_fffe, 0x3eaa_aaab, 0x0080_0001, 0x1234_5678,
        ]
        .into_iter()
        .chain((1..2000u32).map(|i| i.wrapping_mul(0x9e37_79b9)))
        .filter(|b| float_literal(*b).is_some())
        .collect();
        for (i, b) in samples.iter().enumerate() {
            text.push_str(&format!("%k{i} = OpConstant %float {}\n", float_literal(*b).unwrap()));
        }
        let words = crate::asm::assemble_words(&text, "vulkan1.3").expect("assembles");
        // Each OpConstant is 4 words: opcode, type, id, value. Collect the values in order.
        let mut got = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let (n, op) = ((words[i] >> 16) as usize, words[i] & 0xffff);
            if op == 43 {
                got.push(words[i + 3]);
            }
            i += n;
        }
        assert_eq!(got, samples);
        assert_eq!(float_literal(0x0000_0001), None);
        assert_eq!(float_literal(0x7fc0_0000), None);
        assert_eq!(float_literal(0x7f80_0000), None);
    }

    #[test]
    fn compact_constants_and_helpers() {
        let mut g = Gen::new("ps", true, true);
        g.compact = true;
        assert_eq!(g.fconst(0.5), "%fk3f000000");
        let c = g.cu(0x3f00_0000);
        assert_eq!(g.tou("%fk3f000000"), c);
        // A NaN keeps its bitcast.
        let nan = g.fconst(f32::from_bits(0x7fc0_0000));
        assert!(nan.starts_with("%t"));
        let x = g.tof("%t100");
        let a = g.flush_f32(&x);
        let b = g.flush_f32(&x);
        assert_ne!(a, b);
        assert_eq!(g.helper_fns.len(), 1);
        let calls = g.body.iter().filter(|l| l.contains("OpFunctionCall %float %h_flush_f32")).count();
        assert_eq!(calls, 2);
        let f = &g.helper_fns["%h_flush_f32"];
        assert_eq!(f[0], "%h_flush_f32 = OpFunction %float None %fn_h0");
        assert_eq!(f[1], "%h_flush_f32_p0 = OpFunctionParameter %float");
        assert!(f.iter().any(|l| l.contains("FAbs %h_flush_f32_p0")));
        assert_eq!(g.helper_type_lines(), ["%fn_h0 = OpTypeFunction %float %float"]);
        assert_eq!(g.float_constant_lines()[0], "%fk800000 = OpConstant %float 0x1p-126");
        // Off: Python's spelling.
        let mut p = Gen::new("ps", true, true);
        let y = p.tof("%t100");
        p.flush_f32(&y);
        assert!(p.helper_fns.is_empty() && p.fconsts.is_empty());
        assert!(p.body.iter().any(|l| l.contains("FAbs")));
    }
}
