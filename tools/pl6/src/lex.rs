//! A small segmenter for C, C++ and Rust sources: which byte ranges are code, comments or string/char literals.
//! It is not a full lexer; it only has to be right about where code ends and a literal or comment begins, so the
//! env-call rewrite never touches text inside strings or comments.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Code,
    Comment,
    Str,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lang {
    Cpp,
    Rust,
}

/// (start, end, kind) spans covering the whole text, in order.
pub fn segments(text: &str, lang: Lang) -> Vec<(usize, usize, Kind)> {
    let b = text.as_bytes();
    let n = b.len();
    let mut out: Vec<(usize, usize, Kind)> = Vec::new();
    let push = |s: usize, e: usize, k: Kind, out: &mut Vec<(usize, usize, Kind)>| {
        if e > s {
            if let Some(last) = out.last_mut() {
                if last.2 == k && last.1 == s {
                    last.1 = e;
                    return;
                }
            }
            out.push((s, e, k));
        }
    };
    let mut i = 0;
    let mut code_start = 0;
    while i < n {
        let c = b[i];
        // comments
        if c == b'/' && i + 1 < n && b[i + 1] == b'/' {
            push(code_start, i, Kind::Code, &mut out);
            let s = i;
            while i < n && b[i] != b'\n' {
                // a C/C++ line comment continues over a backslash-newline
                if lang == Lang::Cpp && b[i] == b'\\' && i + 1 < n && (b[i + 1] == b'\n' || b[i + 1] == b'\r') {
                    i += 1;
                    if b[i] == b'\r' && i + 1 < n && b[i + 1] == b'\n' {
                        i += 1;
                    }
                }
                i += 1;
            }
            push(s, i, Kind::Comment, &mut out);
            code_start = i;
            continue;
        }
        if c == b'/' && i + 1 < n && b[i + 1] == b'*' {
            push(code_start, i, Kind::Code, &mut out);
            let s = i;
            i += 2;
            let mut depth = 1;
            while i < n && depth > 0 {
                if b[i] == b'*' && i + 1 < n && b[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else if lang == Lang::Rust && b[i] == b'/' && i + 1 < n && b[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            push(s, i, Kind::Comment, &mut out);
            code_start = i;
            continue;
        }
        // raw strings
        if lang == Lang::Cpp && c == b'R' && i + 1 < n && b[i + 1] == b'"' && !ident_before(b, i) || cpp_prefixed_raw(b, i, lang)
        {
            let q = b[i..].iter().position(|&x| x == b'"').unwrap() + i;
            let s = start_of_prefix(b, i);
            push(code_start, s, Kind::Code, &mut out);
            if let Some(p) = b[q + 1..].iter().position(|&x| x == b'(') {
                let delim = &text[q + 1..q + 1 + p];
                let close = format!("){}\"", delim);
                let body = q + 1 + p + 1;
                let e = text[body..].find(&close).map(|k| body + k + close.len()).unwrap_or(n);
                push(s, e, Kind::Str, &mut out);
                i = e;
            } else {
                i = q + 1;
                push(s, i, Kind::Str, &mut out);
            }
            code_start = i;
            continue;
        }
        if lang == Lang::Rust && (c == b'r' || (c == b'b' && i + 1 < n && b[i + 1] == b'r')) && !ident_before(b, i) {
            let mut j = i + if c == b'b' { 2 } else { 1 };
            let mut hashes = 0;
            while j < n && b[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < n && b[j] == b'"' && (hashes > 0 || j == i + 1 || (c == b'b' && j == i + 2)) {
                push(code_start, i, Kind::Code, &mut out);
                let close: String = std::iter::once('"').chain(std::iter::repeat('#').take(hashes)).collect();
                let e = text[j + 1..].find(&close).map(|k| j + 1 + k + close.len()).unwrap_or(n);
                push(i, e, Kind::Str, &mut out);
                i = e;
                code_start = i;
                continue;
            }
        }
        if c == b'"' {
            let s = start_of_prefix(b, i);
            push(code_start, s, Kind::Code, &mut out);
            i += 1;
            while i < n && b[i] != b'"' {
                if b[i] == b'\\' {
                    i += 1;
                }
                if lang == Lang::Cpp && i < n && b[i] == b'\n' {
                    break; // unterminated: stop at the line end
                }
                i += 1;
            }
            i = (i + 1).min(n);
            push(s, i, Kind::Str, &mut out);
            code_start = i;
            continue;
        }
        if c == b'\'' {
            // C++14 digit separators: 1'000'000
            if lang == Lang::Cpp && i > 0 && b[i - 1].is_ascii_hexdigit() && ident_before(b, i) && number_before(b, i) {
                i += 1;
                continue;
            }
            if lang == Lang::Rust {
                // a char literal is 'x' or '\..'; otherwise it is a lifetime or label
                let is_char = (i + 2 < n && b[i + 1] != b'\\' && b[i + 2] == b'\'')
                    || (i + 1 < n && b[i + 1] == b'\\')
                    || (i + 1 < n && b[i + 1] >= 0x80 && text[i + 1..].chars().nth(1) == Some('\''));
                if !is_char {
                    i += 1;
                    continue;
                }
            }
            let s = start_of_prefix(b, i);
            push(code_start, s, Kind::Code, &mut out);
            i += 1;
            while i < n && b[i] != b'\'' && b[i] != b'\n' {
                if b[i] == b'\\' {
                    i += 1;
                }
                i += 1;
            }
            i = (i + 1).min(n);
            push(s, i, Kind::Str, &mut out);
            code_start = i;
            continue;
        }
        i += 1;
    }
    push(code_start, n, Kind::Code, &mut out);
    out
}

fn ident_before(b: &[u8], i: usize) -> bool {
    i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_')
}

fn number_before(b: &[u8], i: usize) -> bool {
    let mut j = i;
    while j > 0 && (b[j - 1].is_ascii_alphanumeric() || b[j - 1] == b'\'' || b[j - 1] == b'.') {
        j -= 1;
    }
    j < i && b[j].is_ascii_digit()
}

/// L"..", u8"..", u"..", U"..": the literal starts at the prefix.
fn start_of_prefix(b: &[u8], i: usize) -> usize {
    let mut s = i;
    for p in [&b"u8R"[..], b"LR", b"uR", b"UR", b"u8", b"L", b"u", b"U", b"R", b"b"] {
        if s >= p.len() && &b[s - p.len()..s] == p && (s - p.len() == 0 || !ident_before(b, s - p.len())) {
            s -= p.len();
            break;
        }
    }
    s
}

fn cpp_prefixed_raw(b: &[u8], i: usize, lang: Lang) -> bool {
    if lang != Lang::Cpp || ident_before(b, i) {
        return false;
    }
    for p in [&b"u8R\""[..], b"LR\"", b"uR\"", b"UR\""] {
        if b.len() >= i + p.len() && &b[i..i + p.len()] == p {
            return true;
        }
    }
    false
}

/// Per-byte flag: true where the byte is code.
pub fn code_mask(text: &str, lang: Lang) -> Vec<bool> {
    let mut m = vec![false; text.len()];
    for (s, e, k) in segments(text, lang) {
        if k == Kind::Code {
            for x in &mut m[s..e] {
                *x = true;
            }
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    fn kinds(t: &str, l: Lang) -> Vec<(String, Kind)> {
        segments(t, l).into_iter().map(|(s, e, k)| (t[s..e].to_string(), k)).collect()
    }
    #[test]
    fn cpp_strings_and_comments() {
        let k = kinds("a(\"x\\\"y\"); // c\nb(L\"w\"); /* z */ c('\\'');", Lang::Cpp);
        assert_eq!(k[1], ("\"x\\\"y\"".into(), Kind::Str));
        assert_eq!(k[3], ("// c".into(), Kind::Comment));
        assert_eq!(k[5], ("L\"w\"".into(), Kind::Str));
        assert!(k.iter().any(|(s, kk)| s == "'\\''" && *kk == Kind::Str));
    }
    #[test]
    fn cpp_raw_string() {
        let k = kinds("x = R\"(a \"q\" b)\"; y", Lang::Cpp);
        assert_eq!(k[1], ("R\"(a \"q\" b)\"".into(), Kind::Str));
        assert_eq!(k[2].1, Kind::Code);
    }
    #[test]
    fn digit_separator_is_code() {
        let k = kinds("int x = 1'000'000; f(\"s\");", Lang::Cpp);
        assert_eq!(k[0], ("int x = 1'000'000; f(".into(), Kind::Code));
    }
    #[test]
    fn rust_lifetimes_and_raw() {
        let k = kinds("fn f<'a>(x: &'a str) { let c = 'q'; let r = r#\"a\"b\"#; }", Lang::Rust);
        assert!(k.iter().any(|(s, kk)| s == "'q'" && *kk == Kind::Str));
        assert!(k.iter().any(|(s, kk)| s == "r#\"a\"b\"#" && *kk == Kind::Str));
        assert!(k[0].0.contains("<'a>"));
    }
}
