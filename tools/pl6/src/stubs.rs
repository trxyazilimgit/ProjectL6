//! `pl6 gen-d3d12-stubs`: logging stubs for D3D12 COM interfaces, generated from the Windows SDK's d3d12.h at build
//! time (runtime/CMakeLists.txt). For each requested interface it writes a class `<Interface>Stubs` deriving from it
//! that overrides every method of its chain (except IUnknown's) with a body that reports the call once through
//! rt::d3d12::stub() and returns E_NOTIMPL, nothing or a value-initialised result. The runtime's COM objects derive
//! from these, so their vtables have exactly the SDK's method order and the compiler rejects a missing method.
//! Same output as the former Python generator (only the first comment line differs).

use std::collections::BTreeMap;

#[derive(Debug, Clone)]
enum Item {
    Pre(String),
    Method { ret: String, name: String, params: String, constq: bool },
}

/// Comments become one space; string and char literals stay.
fn strip_comments(t: &str) -> String {
    let b = t.as_bytes();
    let mut o: Vec<u8> = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == b'"' || c == b'\'' {
            let q = c;
            let s = i;
            i += 1;
            let mut closed = false;
            while i < b.len() {
                if b[i] == b'\\' && i + 1 < b.len() {
                    i += 2;
                    continue;
                }
                if b[i] == q {
                    i += 1;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if closed {
                o.extend_from_slice(&b[s..i]);
            } else {
                // no closing quote: the regex would not match here; keep the quote and go on after it
                o.push(q);
                i = s + 1;
            }
            continue;
        }
        if c == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
            if let Some(e) = t[i + 2..].find("*/") {
                i = i + 2 + e + 2;
                o.push(b' ');
                continue;
            }
        }
        if c == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' && b[i] != b'\r' {
                i += 1;
            }
            o.push(b' ');
            continue;
        }
        o.push(c);
        i += 1;
    }
    String::from_utf8_lossy(&o).into_owned()
}

fn is_ws(c: u8) -> bool {
    c == b' ' || c == b'\t' || c == b'\n' || c == b'\r' || c == 0x0b || c == 0x0c
}
fn is_w(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

struct Cur<'a> {
    b: &'a [u8],
    i: usize,
}
impl Cur<'_> {
    fn ws(&mut self) -> usize {
        let s = self.i;
        while self.i < self.b.len() && is_ws(self.b[self.i]) {
            self.i += 1;
        }
        self.i - s
    }
    fn lit(&mut self, s: &str) -> bool {
        if self.b[self.i..].starts_with(s.as_bytes()) {
            self.i += s.len();
            true
        } else {
            false
        }
    }
    fn word(&mut self) -> Option<String> {
        let s = self.i;
        while self.i < self.b.len() && is_w(self.b[self.i]) {
            self.i += 1;
        }
        (self.i > s).then(|| String::from_utf8_lossy(&self.b[s..self.i]).into_owned())
    }
}

/// The INTERFACE pattern at `p` (which points at "MIDL_INTERFACE(\""): (name, base, body, end).
fn interface_at(t: &str, p: usize) -> Option<(String, String, String, usize)> {
    let b = t.as_bytes();
    let mut c = Cur { b, i: p + "MIDL_INTERFACE(\"".len() };
    let s = c.i;
    while c.i < b.len() && (b[c.i].is_ascii_hexdigit() || b[c.i] == b'-') {
        c.i += 1;
    }
    if c.i == s || !c.lit("\")") {
        return None;
    }
    let ws_start = c.i;
    c.ws();
    if !b[ws_start..c.i].contains(&b'\n') {
        return None;
    }
    let name = c.word()?;
    c.ws();
    if !c.lit(":") {
        return None;
    }
    c.ws();
    if !c.lit("public") || c.ws() == 0 {
        return None;
    }
    let base = c.word()?;
    c.ws();
    if !c.lit("{") {
        return None;
    }
    c.ws();
    if !c.lit("public:") {
        return None;
    }
    let body_start = c.i;
    let mut k = body_start;
    while let Some(nl) = t[k..].find('\n').map(|x| x + k) {
        let mut j = nl + 1;
        while j < b.len() && is_ws(b[j]) {
            j += 1;
        }
        if t[j..].starts_with("};") {
            return Some((name, base, t[body_start..nl].to_string(), j + 2));
        }
        k = nl + 1;
    }
    None
}

fn collapse(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn ends_eq0(s: &str) -> bool {
    // =\s*0\s*;\s*$
    let t = s.trim_end();
    let Some(t) = t.strip_suffix(';') else { return false };
    let t = t.trim_end();
    let Some(t) = t.strip_suffix('0') else { return false };
    t.trim_end().ends_with('=')
}

fn parse_method(d: &str) -> Option<Item> {
    let rest = d.strip_prefix("virtual")?;
    if !rest.starts_with(|c: char| c.is_whitespace()) {
        return None;
    }
    let rest = rest.trim_start();
    let k = rest.find("STDMETHODCALLTYPE")?;
    let ret = rest[..k].trim_end();
    let after = &rest[k + "STDMETHODCALLTYPE".len()..];
    if !after.starts_with(|c: char| c.is_whitespace()) {
        return None;
    }
    let after = after.trim_start();
    let nlen = after.bytes().take_while(|&c| is_w(c)).count();
    if nlen == 0 {
        return None;
    }
    let name = &after[..nlen];
    let after = after[nlen..].trim_start();
    let after = after.strip_prefix('(')?;
    // tail: ) [const] = 0 ;
    let t = after.trim_end().strip_suffix(';')?.trim_end().strip_suffix('0')?.trim_end().strip_suffix('=')?.trim_end();
    let (t, constq) = match t.strip_suffix("const") {
        Some(x) if x.trim_end().ends_with(')') => (x.trim_end(), true),
        _ => (t, false),
    };
    let params = t.strip_suffix(')')?;
    Some(Item::Method { ret: collapse(ret), name: name.to_string(), params: collapse(params), constq })
}

fn parse_interfaces(text: &str) -> Result<BTreeMap<String, (String, Vec<Item>)>, String> {
    let t = strip_comments(text);
    let mut out = BTreeMap::new();
    let mut from = 0;
    while let Some(p) = t[from..].find("MIDL_INTERFACE(\"").map(|x| x + from) {
        let Some((name, base, body, end)) = interface_at(&t, p) else {
            from = p + 1;
            continue;
        };
        let mut items = Vec::new();
        let mut pending: Vec<String> = Vec::new();
        for line in body.split('\n') {
            let s = line.trim();
            if s.is_empty() {
                continue;
            }
            if s.starts_with('#') && pending.is_empty() {
                items.push(Item::Pre(s.to_string()));
                continue;
            }
            pending.push(s.to_string());
            if ends_eq0(s) {
                let decl = pending.join(" ");
                pending.clear();
                let m = parse_method(&decl).ok_or_else(|| format!("{name}: cannot parse {decl:?}"))?;
                items.push(m);
            }
        }
        if !pending.is_empty() {
            return Err(format!("{name}: unterminated declaration {:?}", pending.join(" ")));
        }
        out.insert(name, (base, items));
        from = end;
    }
    Ok(out)
}

fn chain(ifs: &BTreeMap<String, (String, Vec<Item>)>, leaf: &str) -> Result<Vec<String>, String> {
    let mut names = Vec::new();
    let mut name = leaf.to_string();
    while name != "IUnknown" {
        let Some((base, _)) = ifs.get(&name) else { return Err(format!("interface {name} not found in d3d12.h")) };
        if names.contains(&name) {
            return Err(format!("circular inheritance in d3d12.h at {name}"));
        }
        names.push(name.clone());
        name = base.clone();
    }
    names.reverse();
    Ok(names)
}

fn emit_class(ifs: &BTreeMap<String, (String, Vec<Item>)>, leaf: &str) -> Result<String, String> {
    let mut l = vec![format!("class {leaf}Stubs : public {leaf} {{"), "public:".to_string()];
    for name in chain(ifs, leaf)? {
        l.push(format!("    // {name}"));
        for it in &ifs[&name].1 {
            match it {
                Item::Pre(p) => l.push(p.clone()),
                Item::Method { ret, name: m, params, constq } => {
                    let result = match ret.as_str() {
                        "void" => "",
                        "HRESULT" => " return E_NOTIMPL;",
                        _ => " return {};",
                    };
                    let sig = format!("{ret} STDMETHODCALLTYPE {m}({params}){}", if *constq { " const" } else { "" });
                    l.push(format!("    {sig} override {{ ::rt::d3d12::stub(\"{name}::{m}\");{result} }}"));
                }
            }
        }
    }
    l.push("};".to_string());
    Ok(l.join("\n"))
}

pub fn generate(header_text: &str, header_name: &str, leaves: &[String]) -> Result<String, String> {
    let ifs = parse_interfaces(header_text)?;
    let mut parts = vec![
        format!("// Generated by pl6 gen-d3d12-stubs from {header_name}. Do not edit."),
        "#pragma once".to_string(),
        "#include <d3d12.h>".to_string(),
        "namespace rt::d3d12 { void stub(const char* method); }".to_string(),
        "#pragma warning(push)".to_string(),
        "#pragma warning(disable : 4100)  // unreferenced parameters".to_string(),
    ];
    let mut seen: Vec<&String> = Vec::new();
    for leaf in leaves {
        if seen.contains(&leaf) {
            continue;
        }
        seen.push(leaf);
        parts.push(emit_class(&ifs, leaf)?);
    }
    parts.push("#pragma warning(pop)".to_string());
    Ok(parts.join("\n") + "\n")
}

pub fn find_header() -> Option<std::path::PathBuf> {
    let inc = std::env::var_os("INCLUDE")?;
    for d in std::env::split_paths(&inc) {
        let p = d.join("d3d12.h");
        if !d.as_os_str().is_empty() && p.is_file() {
            return Some(p);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    const H: &str = "MIDL_INTERFACE(\"0ec870a6-5d7e-4c22-8cfc-5baae07616ed\")\n    ID3D12Base : public IUnknown\n    {\n    public:\n        virtual HRESULT STDMETHODCALLTYPE GetA( \n            /* [in] */ UINT x,\n            _Out_  void *p) = 0;\n        \n#if defined(_MSC_VER)\n        virtual D3D12_DESC STDMETHODCALLTYPE GetDesc( void) = 0;\n#endif\n        virtual UINT STDMETHODCALLTYPE Count( void) const = 0;\n    };\nMIDL_INTERFACE(\"aaaaaaaa-0000-0000-0000-000000000000\")\n    ID3D12Leaf : public ID3D12Base\n    {\n    public:\n        virtual void STDMETHODCALLTYPE Go( void) = 0; // tail\n    };\n";
    #[test]
    fn generates_chain_with_preprocessor_lines() {
        let out = generate(H, "d3d12.h", &["ID3D12Leaf".to_string(), "ID3D12Leaf".to_string()]).unwrap();
        let want = "class ID3D12LeafStubs : public ID3D12Leaf {\npublic:\n    // ID3D12Base\n    HRESULT STDMETHODCALLTYPE GetA(UINT x, _Out_ void *p) override { ::rt::d3d12::stub(\"ID3D12Base::GetA\"); return E_NOTIMPL; }\n#if defined(_MSC_VER)\n    D3D12_DESC STDMETHODCALLTYPE GetDesc(void) override { ::rt::d3d12::stub(\"ID3D12Base::GetDesc\"); return {}; }\n#endif\n    UINT STDMETHODCALLTYPE Count(void) const override { ::rt::d3d12::stub(\"ID3D12Base::Count\"); return {}; }\n    // ID3D12Leaf\n    void STDMETHODCALLTYPE Go(void) override { ::rt::d3d12::stub(\"ID3D12Leaf::Go\"); }\n};";
        assert!(out.contains(want), "{out}");
        assert_eq!(out.matches("class ").count(), 1);
    }
}
