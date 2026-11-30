//! JSON as the old install scripts wrote the installed trees' `index.json`: Python's
//! `json.dump(obj, f, indent=1, ensure_ascii=False)` (one member per line, one space per level, keys in the
//! document's order, non-ASCII written as is, floats as Python's `repr`).
//!
//! A new index entry first goes through [`sorted`]: the translator writes its entries with sorted keys
//! (`meta::python_json`) and the scripts loaded and re-dumped them in that order, so the installed entries are
//! sorted at every level.

use serde_json::{Map, Value};
use std::fmt::Write;

/// `v` with the keys of every object sorted (as `meta::python_json` writes them).
pub fn sorted(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let mut out = Map::new();
            for k in keys {
                out.insert(k.clone(), sorted(&m[k]));
            }
            Value::Object(out)
        }
        Value::Array(a) => Value::Array(a.iter().map(sorted).collect()),
        x => x.clone(),
    }
}

/// `json.dumps(v, indent=1, ensure_ascii=False)`.
pub fn dump(v: &Value) -> String {
    let mut s = String::new();
    write_value(&mut s, v, 0);
    s
}

/// What `json.dump` wrote to a file opened in text mode: [`dump`] with the platform's line ends (CRLF on
/// Windows; JSON strings hold no raw line break).
pub fn dump_file(v: &Value) -> String {
    let s = dump(v);
    if cfg!(windows) {
        s.replace('\n', "\r\n")
    } else {
        s
    }
}

/// Python's `repr(float)`: the shortest text that reads back, positional for decimal exponents -4..16, else
/// `1e-05` / `1.5e+16`; integral values keep `.0`.
pub fn float_repr(f: f64) -> String {
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let e = format!("{f:e}");
    let (mant, exp) = e.split_once('e').expect("{:e} has an exponent");
    let exp: i32 = exp.parse().expect("exponent");
    if (-4..16).contains(&exp) {
        let p = format!("{f}");
        if p.contains('.') {
            p
        } else {
            p + ".0"
        }
    } else {
        format!("{mant}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

fn write_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn indent(out: &mut String, level: usize) {
    out.push('\n');
    for _ in 0..level {
        out.push(' ');
    }
}

fn write_value(out: &mut String, v: &Value, level: usize) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if n.is_f64() {
                out.push_str(&float_repr(n.as_f64().expect("f64")));
            } else {
                let _ = write!(out, "{n}");
            }
        }
        Value::String(s) => write_str(out, s),
        Value::Array(a) => {
            if a.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                indent(out, level + 1);
                write_value(out, x, level + 1);
            }
            indent(out, level);
            out.push(']');
        }
        Value::Object(m) => {
            if m.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                indent(out, level + 1);
                write_str(out, k);
                out.push_str(": ");
                write_value(out, x, level + 1);
            }
            indent(out, level);
            out.push('}');
        }
    }
}

/// Python's `str()` of a JSON value, as the CHANGED list's columns print entry fields.
pub fn py_str(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::String(s) => s.clone(),
        Value::Number(n) if n.is_f64() => float_repr(n.as_f64().expect("f64")),
        Value::Number(n) => n.to_string(),
        x => x.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn dumps_like_python_indent_1() {
        let v: Value = serde_json::from_str(
            r#"{"b": {"z": [1, 2.5, "é\n"], "a": {}}, "a": [], "c": null, "d": true, "e": 3.0}"#,
        )
        .unwrap();
        // json.dumps(v, indent=1, ensure_ascii=False)
        let want = "{\n \"b\": {\n  \"z\": [\n   1,\n   2.5,\n   \"\u{e9}\\n\"\n  ],\n  \"a\": {}\n },\n \"a\": [],\n \"c\": null,\n \"d\": true,\n \"e\": 3.0\n}";
        assert_eq!(dump(&v), want);
    }

    #[test]
    fn sorts_every_level() {
        let v = json!({"b": 1, "a": {"y": 1, "x": [ {"q": 1, "p": 2} ]}});
        assert_eq!(
            dump(&sorted(&v)),
            "{\n \"a\": {\n  \"x\": [\n   {\n    \"p\": 2,\n    \"q\": 1\n   }\n  ],\n  \"y\": 1\n },\n \"b\": 1\n}"
        );
    }

    #[test]
    fn floats_as_python_repr() {
        assert_eq!(float_repr(1.0), "1.0");
        assert_eq!(float_repr(0.1), "0.1");
        assert_eq!(float_repr(1e-5), "1e-05");
        assert_eq!(float_repr(0.0001), "0.0001");
        assert_eq!(float_repr(1.5e16), "1.5e+16");
        assert_eq!(float_repr(1e16), "1e+16");
        assert_eq!(float_repr(123456789012345.0), "123456789012345.0");
        assert_eq!(float_repr(-2.5), "-2.5");
    }

    /// `PROJECTL6_PYJSON_FILE=<an index.json json.dump wrote> cargo test -- --ignored`: read and written back byte for byte.
    #[test]
    #[ignore]
    fn round_trips_an_installed_index() {
        let p = pl6_env::var("PROJECTL6_PYJSON_FILE").expect("PROJECTL6_PYJSON_FILE");
        let text = std::fs::read_to_string(&p).unwrap();
        let v: Value = serde_json::from_str(&text).unwrap();
        assert!(dump_file(&v) == text, "{p} does not round-trip");
    }

    #[test]
    fn control_characters_escaped_lowercase() {
        assert_eq!(dump(&json!("\u{1}\u{1f}\u{7f}")), "\"\\u0001\\u001f\u{7f}\"");
        assert_eq!(py_str(&json!(true)), "True");
        assert_eq!(py_str(&json!(8)), "8");
        assert_eq!(py_str(&json!("x")), "x");
    }
}
