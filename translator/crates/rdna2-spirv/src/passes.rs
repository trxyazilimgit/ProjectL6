//! Text passes over the finished SPIR-V assembly: ports of `dedupe_types` and `no_contraction` in
//! `tools/rdna2spirv.py`.

use fancy_regex::Regex;
use std::collections::HashMap;
use std::sync::LazyLock;

static TYPE_DECL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*(%\w+) = (OpTypeVector|OpTypePointer) (.*)$").expect("regex")
});
static ID_REF: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"%\w+").expect("regex"));
static FLOAT_ARITH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^\s*(%\w+) = Op(?:FMul|FAdd|FSub|FDiv|FNegate|FRem|FMod) ").expect("regex")
});

/// `DontInline` on every function but `%main` (`translate::Options::noinline`): `None` becomes `DontInline`,
/// `Pure` becomes `Pure|DontInline`. A function that asks to be inlined (`Inline`, e.g. a small or
/// cross-invocation `outline` function) keeps its control. A function-control hint, so the module's semantics do
/// not change.
pub fn dont_inline(text: &str) -> String {
    dont_inline_but(text, &[])
}

/// `dont_inline` but the functions named in `skip` keep their control (PL6 Q3 `RC_DESC_LOOKUP_INLINE=1`:
/// `%desc_lookup_fn`, because NVIDIA 621.01 ran a second image access of lib_cs_01976 with the first one's
/// descriptor when the lookup was a real call; the lookup results were right, the sampled image was not).
pub fn dont_inline_but(text: &str, skip: &[&str]) -> String {
    let mut out = String::with_capacity(text.len() + 256);
    for (i, line) in text.split('\n').enumerate() {
        if i > 0 {
            out.push('\n');
        }
        if let Some((lhs, rhs)) = line.split_once(" = OpFunction ") {
            if lhs.trim() != "%main" && !skip.contains(&lhs.trim()) {
                let mut w: Vec<&str> = rhs.split(' ').collect();
                if w.len() == 3 && !w[1].contains("Inline") {
                    let ctl = match w[1] {
                        "None" => "DontInline".to_string(),
                        c => format!("{c}|DontInline"),
                    };
                    w[1] = &ctl;
                    out.push_str(lhs);
                    out.push_str(" = OpFunction ");
                    out.push_str(&w.join(" "));
                    continue;
                }
            }
        }
        out.push_str(line);
    }
    out
}

/// SPIR-V forbids duplicate non-aggregate types. Separate features may each declare a `uint4` vector or the same
/// pointer type: keep the first `OpTypeVector`/`OpTypePointer` declaration of each and rename the others
/// everywhere.
pub fn dedupe_types(text: &str) -> String {
    let mut alias: HashMap<String, String> = HashMap::new();
    let mut seen: HashMap<(String, String), String> = HashMap::new();
    let lines: Vec<&str> = text.split('\n').collect();
    let mut out: Vec<&str> = Vec::with_capacity(lines.len());
    for (i, line) in lines.iter().enumerate() {
        if line.contains(" = OpFunction ") {
            out.extend(&lines[i..]);
            break;
        }
        if let Ok(Some(m)) = TYPE_DECL.captures(line) {
            let (name, opc, rest) = (&m[1], &m[2], &m[3]);
            let rest = ID_REF.replace_all(rest, |t: &fancy_regex::Captures| {
                alias
                    .get(&t[0])
                    .cloned()
                    .unwrap_or_else(|| t[0].to_string())
            });
            let key = (opc.to_string(), rest.into_owned());
            if let Some(first) = seen.get(&key) {
                alias.insert(name.to_string(), first.clone());
                continue;
            }
            seen.insert(key, name.to_string());
        }
        out.push(line);
    }
    if alias.is_empty() {
        return text.to_string();
    }
    let joined = out.join("\n");
    // Python's `(?:k1|k2|...)\b` (longest first) over names that all start with `%`: a match is always a whole
    // `%\w+` token, so a token-wise replacement is the same, with no regex backtracking over a large module
    // (fancy-regex gave up with BacktrackLimitExceeded on one).
    let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let b = joined.as_bytes();
    let mut res = String::with_capacity(joined.len());
    let (mut i, mut last) = (0, 0);
    while i < b.len() {
        if b[i] != b'%' {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < b.len() && word(b[j]) {
            j += 1;
        }
        if let Some(to) = alias.get(&joined[i..j]) {
            res.push_str(&joined[last..i]);
            res.push_str(to);
            last = j;
        }
        i = j;
    }
    res.push_str(&joined[last..]);
    res
}

/// Decorates every float multiply, add, subtract, divide, negate and remainder `NoContraction`, so a driver keeps
/// the hardware's separate roundings (its fused instructions are emitted as Fma).
pub fn no_contraction(text: &str) -> String {
    let ids: Vec<String> = FLOAT_ARITH
        .captures_iter(text)
        .flatten()
        .map(|c| c[1].to_string())
        .collect();
    let Some(at) = text.find("\n%void = OpTypeVoid") else {
        return text.to_string();
    };
    if ids.is_empty() {
        return text.to_string();
    }
    let decorations: String = ids
        .iter()
        .map(|i| format!("\n         OpDecorate {i} NoContraction"))
        .collect();
    format!("{}{decorations}{}", &text[..at], &text[at..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_get_dont_inline() {
        let text = "%h = OpFunction %float None %fn_h\n%p = OpFunction %uint Pure %fn_p\n\
                    %d = OpFunction %uint DontInline %fn_p\n%main = OpFunction %void None %fn\nOpReturn";
        assert_eq!(
            dont_inline(text),
            "%h = OpFunction %float DontInline %fn_h\n%p = OpFunction %uint Pure|DontInline %fn_p\n\
             %d = OpFunction %uint DontInline %fn_p\n%main = OpFunction %void None %fn\nOpReturn"
        );
    }

    #[test]
    fn skipped_helper_keeps_its_control() {
        let text = "%desc_lookup_fn = OpFunction %uint None %fn_d\n%h = OpFunction %float None %fn_h\n\
                    %main = OpFunction %void None %fn";
        assert_eq!(
            dont_inline_but(text, &["%desc_lookup_fn"]),
            "%desc_lookup_fn = OpFunction %uint None %fn_d\n%h = OpFunction %float DontInline %fn_h\n\
             %main = OpFunction %void None %fn"
        );
    }

    #[test]
    fn duplicate_types_are_merged() {
        let text = "%v4uint = OpTypeVector %uint 4\n%v4uint_st = OpTypeVector %uint 4\n\
                    %p = OpTypePointer Function %v4uint_st\n%p2 = OpTypePointer Function %v4uint\n\
                    %f = OpFunction %void None %fn\n%x = OpLoad %v4uint_st %p2";
        assert_eq!(
            dedupe_types(text),
            "%v4uint = OpTypeVector %uint 4\n%p = OpTypePointer Function %v4uint\n\
             %f = OpFunction %void None %fn\n%x = OpLoad %v4uint %p"
        );
        assert_eq!(
            dedupe_types("%a = OpTypeVector %uint 2"),
            "%a = OpTypeVector %uint 2"
        );
    }

    #[test]
    fn float_arithmetic_is_decorated() {
        let text = "OpCapability Shader\n%void = OpTypeVoid\n  %t1 = OpFMul %float %a %b\n  %t2 = OpFAdd %float %t1 %b";
        assert_eq!(
            no_contraction(text),
            "OpCapability Shader\n         OpDecorate %t1 NoContraction\n         OpDecorate %t2 NoContraction\n\
             %void = OpTypeVoid\n  %t1 = OpFMul %float %a %b\n  %t2 = OpFAdd %float %t1 %b"
        );
    }
}
