//! Rewrites environment reads so every one goes through the single read point (runtime/pl6_env.h for C++, the
//! pl6-env crate for Rust). The call shape and the arguments stay exactly as they were: only the function changes,
//! and the read point calls the same OS/CRT function after checking the name against the registry.

use crate::lex::{self, Lang};

/// C/C++ read functions and their read-point replacements. `std::` and a leading `::` are folded into the match.
const CPP_CALLS: &[(&str, &str)] = &[
    ("GetEnvironmentVariableA", "pl6_env::GetA"),
    ("GetEnvironmentVariableW", "pl6_env::GetW"),
    ("getenv_s", "pl6_env::getenv_s"),
    ("_wdupenv_s", "pl6_env::wdupenv_s"),
    ("_dupenv_s", "pl6_env::dupenv_s"),
    ("_wgetenv", "pl6_env::wgetenv"),
    ("getenv", "pl6_env::getenv"),
];

fn is_ident(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// Result of a rewrite: new text and (function, count) per rewritten call.
pub struct Rewrite {
    pub text: String,
    pub calls: Vec<(String, usize)>,
}

fn bump(calls: &mut Vec<(String, usize)>, f: &str) {
    if let Some(e) = calls.iter_mut().find(|(n, _)| n == f) {
        e.1 += 1;
    } else {
        calls.push((f.to_string(), 1));
    }
}

/// Rewrites the C/C++ env reads in code regions. `include` is the relative include path of pl6_env.h; it is added
/// when at least one call was rewritten.
pub fn rewrite_cpp(text: &str, include: &str) -> Rewrite {
    let mask = lex::code_mask(text, Lang::Cpp);
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len() + 64);
    let mut calls = Vec::new();
    let mut i = 0;
    let mut last = 0;
    while i < b.len() {
        if !mask[i] || !(b[i].is_ascii_alphabetic() || b[i] == b'_') || (i > 0 && is_ident(b[i - 1])) {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < b.len() && is_ident(b[j]) {
            j += 1;
        }
        let word = &text[i..j];
        if let Some((_, repl)) = CPP_CALLS.iter().find(|(f, _)| *f == word) {
            // must be a call: optional spaces then '('
            let mut k = j;
            while k < b.len() && (b[k] == b' ' || b[k] == b'\t') {
                k += 1;
            }
            // qualifier before: "std::" or "::" (global) is replaced too; member access (".", "->") is not ours
            let mut s = i;
            let before = &text[..i];
            let qualified_other = before.ends_with("::") && !before.ends_with("std::") && {
                let t = before.trim_end_matches("::");
                t.ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
            };
            if before.ends_with("std::") {
                s = i - 5;
            } else if before.ends_with("::") && !qualified_other {
                s = i - 2;
            }
            let member = before.ends_with('.') || before.ends_with("->");
            // declarations and definitions of a function with that name are not calls
            let decl = {
                let line_start = before.rfind('\n').map_or(0, |p| p + 1);
                let head = before[line_start..].trim();
                head.ends_with("WINAPI") || head.ends_with("DWORD") || head.ends_with("char*") || head.ends_with("errno_t")
                    || head.starts_with('#')
            };
            if k < b.len() && b[k] == b'(' && !member && !qualified_other && !decl {
                out.push_str(&text[last..s]);
                out.push_str(repl);
                bump(&mut calls, word);
                last = j;
            }
        }
        i = j;
    }
    out.push_str(&text[last..]);
    if !calls.is_empty() {
        out = add_include(&out, include);
    }
    Rewrite { text: out, calls }
}

/// Inserts `#include "<inc>"` before the first `#include` at column 0 (after `#pragma once` in a header), or at the
/// top. Does nothing if the file already includes it.
pub fn add_include(text: &str, inc: &str) -> String {
    let line = format!("#include \"{inc}\"  // PROJECT L6: the single read point for environment switches\n");
    if text.contains(&format!("#include \"{inc}\"")) {
        return text.to_string();
    }
    // the first #include outside every #if (an include guard does not count)
    let mut pos = None;
    let mut off = 0;
    let mut depth = 0i32;
    let mut guard = false;
    let mut prev_ifndef = false;
    for l in text.split_inclusive('\n') {
        let t = l.trim_start();
        if prev_ifndef && t.starts_with("#define") && depth == 1 && !guard {
            guard = true;
        }
        prev_ifndef = false;
        if t.starts_with("#if") {
            depth += 1;
            prev_ifndef = t.starts_with("#ifndef") && depth == 1;
        } else if t.starts_with("#endif") {
            depth -= 1;
        } else if t.starts_with("#include") && depth == i32::from(guard) {
            pos = Some(off);
            break;
        }
        off += l.len();
    }
    let pos = pos.unwrap_or_else(|| {
        let mut off = 0;
        for l in text.split_inclusive('\n') {
            off += l.len();
            if l.trim_start().starts_with("#pragma once") {
                return off;
            }
        }
        0
    });
    format!("{}{}{}", &text[..pos], line, &text[pos..])
}

/// Rewrites Rust `std::env::var(..)` / `std::env::var_os(..)` (also `env::var` after `use std::env`) to the
/// pl6-env crate.
pub fn rewrite_rust(text: &str) -> Rewrite {
    let mask = lex::code_mask(text, Lang::Rust);
    let mut out = String::with_capacity(text.len());
    let mut calls = Vec::new();
    let pats: &[(&str, &str)] = &[
        ("std::env::var_os(", "pl6_env::var_os("),
        ("std::env::var(", "pl6_env::var("),
        ("env::var_os(", "pl6_env::var_os("),
        ("env::var(", "pl6_env::var("),
    ];
    let b = text.as_bytes();
    let mut i = 0;
    let mut last = 0;
    while i < b.len() {
        if !mask[i] || (i > 0 && (is_ident(b[i - 1]) || b[i - 1] == b':')) {
            i += 1;
            continue;
        }
        let mut hit = None;
        for (p, r) in pats {
            if text[i..].starts_with(p) {
                hit = Some((*p, *r));
                break;
            }
        }
        if let Some((p, r)) = hit {
            out.push_str(&text[last..i]);
            out.push_str(r);
            bump(&mut calls, p.trim_end_matches('('));
            i += p.len();
            last = i;
        } else {
            i += 1;
        }
    }
    out.push_str(&text[last..]);
    Rewrite { text: out, calls }
}

/// Inserts `pl6_env::warn_environment();` as the first statement of `fn main()`.
pub fn insert_rust_main_warn(text: &str) -> Option<String> {
    if text.contains("pl6_env::warn_environment()") {
        return Some(text.to_string());
    }
    let p = text.find("fn main()")?;
    let brace = text[p..].find('{')? + p;
    Some(format!(
        "{}\n    pl6_env::warn_environment(); // PROJECT L6: unknown or old switch names in the environment{}",
        &text[..brace + 1],
        &text[brace + 1..]
    ))
}

/// Inserts `pl6_env::warn_environment();` as the first statement of the C++ `wmain`.
pub fn insert_cpp_main_warn(text: &str) -> Option<String> {
    if text.contains("pl6_env::warn_environment()") {
        return Some(text.to_string());
    }
    let p = text.find("\nint wmain(")?;
    let brace = text[p..].find('{')? + p;
    Some(format!(
        "{}\n    pl6_env::warn_environment();  // PROJECT L6: unknown or old switch names in the environment{}",
        &text[..brace + 1],
        &text[brace + 1..]
    ))
}

/// Counts `thread_local` / `__declspec(thread)` in code regions (comments and strings do not count).
pub fn count_thread_local(text: &str, lang: Lang) -> usize {
    let mask = lex::code_mask(text, lang);
    let mut n = 0;
    for pat in ["thread_local", "__declspec(thread)"] {
        let mut from = 0;
        while let Some(p) = text[from..].find(pat).map(|x| x + from) {
            let b = text.as_bytes();
            let left = p == 0 || !is_ident(b[p - 1]);
            let e = p + pat.len();
            let right = e >= b.len() || !is_ident(b[e]) || pat.ends_with(')');
            // Rust's `thread_local!` macro counts too
            if mask[p] && left && right {
                n += 1;
            }
            from = e;
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpp_calls_rewritten_strings_and_comments_not() {
        let src = "#pragma once\n#include <cstdlib>\n// GetEnvironmentVariableA(\"X\") in a comment\nbool f() {\n    char v[4] = {};\n    const char* s = \"getenv(\";\n    return GetEnvironmentVariableA(\"PROJECTL6_X\", v, sizeof v) && std::getenv(\"PROJECTL6_Y\") && ::getenv_s(nullptr, v, 4, \"Z\") == 0;\n}\n";
        let r = rewrite_cpp(src, "../pl6_env.h");
        assert!(r.text.contains("return pl6_env::GetA(\"PROJECTL6_X\", v, sizeof v) && pl6_env::getenv(\"PROJECTL6_Y\") && pl6_env::getenv_s(nullptr"));
        assert!(r.text.contains("// GetEnvironmentVariableA(\"X\") in a comment"));
        assert!(r.text.contains("\"getenv(\""));
        assert!(r.text.starts_with("#pragma once\n#include \"../pl6_env.h\""));
        assert_eq!(r.calls.iter().map(|c| c.1).sum::<usize>(), 3);
        // idempotent
        let again = rewrite_cpp(&r.text, "../pl6_env.h");
        assert_eq!(again.text, r.text);
        assert!(again.calls.is_empty());
    }

    #[test]
    fn include_goes_outside_conditional_blocks() {
        let src = "// c\n#ifndef GUEST\n#include \"a.h\"\n#endif\n#include <b>\nint x;\n";
        assert_eq!(add_include(src, "p.h"), "// c\n#ifndef GUEST\n#include \"a.h\"\n#endif\n#include \"p.h\"  // PROJECT L6: the single read point for environment switches\n#include <b>\nint x;\n");
        let guarded = "#ifndef X_H\n#define X_H\n#include <a>\n#endif\n";
        assert!(add_include(guarded, "p.h").starts_with("#ifndef X_H\n#define X_H\n#include \"p.h\""));
        let none = "#ifdef A\n#include <a>\n#endif\nint y;\n";
        assert!(add_include(none, "p.h").starts_with("#include \"p.h\""));
    }

    #[test]
    fn cpp_member_qualified_and_address_of_untouched() {
        let src = "#include <x>\nauto a = obj.getenv(\"k\"); auto b = &GetEnvironmentVariableW; auto c = my::getenv(\"k\"); auto d = getenv_safe(\"k\");\n";
        let r = rewrite_cpp(src, "pl6_env.h");
        assert_eq!(r.text, src);
    }

    #[test]
    fn rust_calls_rewritten() {
        let src = "fn main() {\n    let a = std::env::var(\"RC_X\").ok();\n    let b = std::env::var_os(\"PATH\");\n    let s = \"std::env::var(\";\n    let c = std::env::args();\n}\n";
        let r = rewrite_rust(src);
        assert!(r.text.contains("let a = pl6_env::var(\"RC_X\")"));
        assert!(r.text.contains("let b = pl6_env::var_os(\"PATH\")"));
        assert!(r.text.contains("\"std::env::var(\""));
        assert!(r.text.contains("std::env::args()"));
        let m = insert_rust_main_warn(&r.text).unwrap();
        assert!(m.starts_with("fn main() {\n    pl6_env::warn_environment();"));
        assert_eq!(insert_rust_main_warn(&m).unwrap(), m);
    }

    #[test]
    fn thread_local_counted_in_code_only() {
        let src = "// no thread_local here\nthread_local int a; static thread_local bool b; __declspec(thread) int c; const char* s = \"thread_local\";\n";
        assert_eq!(count_thread_local(src, Lang::Cpp), 3);
    }
}
