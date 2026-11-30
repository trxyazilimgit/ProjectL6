//! The switch registry: census of every environment switch name in the migrated sources, joined with the
//! 2026-11-28 catalogue, and generation of runtime/pl6_switches.h (the one registry file) plus the C++ read point
//! runtime/pl6_env.h and the Rust read point crate.

use crate::hidden as h;
use crate::json::{self, Json};
use crate::lex::{self, Kind, Lang};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Default)]
pub struct Switch {
    pub name: String,
    pub old: BTreeSet<String>,
    pub sites: Vec<String>,
    pub typ: String,
    pub default: String,
    pub area: String,
    pub kind: String,
    pub status: String,
    pub values: String,
    pub desc: String,
    pub in_catalogue: bool,
    pub set_by_scripts: bool,
}

/// Translator switch names keep their names (catalogue: "çevirmen anahtarı, adı değişmiyor").
pub fn is_translator_name(n: &str) -> bool {
    n.starts_with("RC_") || n.starts_with("SR_") || n == "CFG_CASES" || n == "W64OPT_DUMP"
}

pub fn is_switch_name(n: &str) -> bool {
    let ok = !n.is_empty() && n.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_');
    ok && (n.starts_with("PROJECTL6_") && n.len() > 10 || is_translator_name(n))
}

fn is_old_switch_name(n: &str) -> bool {
    let up = format!("{}_", h::old_name_upper());
    let ok = !n.is_empty() && n.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_');
    ok && ((n.starts_with(&up) && n.len() > up.len()) || (n.starts_with("PL6_") && n.len() > 4))
}

/// The new name of an old switch name.
pub fn renamed(n: &str) -> String {
    let up = format!("{}_", h::old_name_upper());
    if let Some(r) = n.strip_prefix(&up) {
        format!("PROJECTL6_{r}")
    } else if let Some(r) = n.strip_prefix("PL6_") {
        format!("PROJECTL6_{r}")
    } else {
        n.to_string()
    }
}

fn literal_body(lit: &str) -> &str {
    let s = lit.trim_start_matches(|c| c == 'L' || c == 'u' || c == 'U' || c == '8');
    s.strip_prefix('"').and_then(|x| x.strip_suffix('"')).unwrap_or("")
}

/// String literals that are exactly a switch name: (name, line). `old` selects the pre-migration prefixes.
pub fn literal_names(text: &str, lang: Lang, old: bool) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    for (s, e, k) in lex::segments(text, lang) {
        if k != Kind::Str {
            continue;
        }
        let body = literal_body(&text[s..e]);
        let ok = if old { is_old_switch_name(body) || is_translator_name(body) } else { is_switch_name(body) };
        if !ok {
            continue;
        }
        if lang == Lang::Rust {
            let before = text[..s].trim_end();
            if !(before.ends_with("var(") || before.ends_with("var_os(")) {
                continue;
            }
        }
        let line = text[..s].matches('\n').count() + 1;
        out.push((body.to_string(), line));
    }
    out
}

/// Names set (or mentioned) by scripts, converted to the new names.
pub fn script_names(text: &str) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    let b = text.as_bytes();
    let up = h::old_name_upper();
    for pre in [format!("{up}_"), "PL6_".to_string(), "PROJECTL6_".to_string(), "RC_".to_string()] {
        let mut from = 0;
        while let Some(p) = text[from..].find(&pre).map(|x| x + from) {
            let left = p == 0 || !(b[p - 1].is_ascii_alphanumeric() || b[p - 1] == b'_');
            let mut e = p + pre.len();
            while e < b.len() && (b[e].is_ascii_uppercase() || b[e].is_ascii_digit() || b[e] == b'_') {
                e += 1;
            }
            if left && e > p + pre.len() {
                set.insert(renamed(text[p..e].trim_end_matches('_')));
            }
            from = e.max(p + 1);
        }
    }
    set
}

/// The catalogue rows by new name.
pub fn load_catalogue(text: &str) -> Result<BTreeMap<String, Json>, String> {
    let j = json::parse(text)?;
    let mut m = BTreeMap::new();
    if let Json::Arr(rows) = j {
        for r in rows {
            let old = r.str("old");
            let mut new = r.str("new");
            if new.is_empty() {
                new = renamed(&old);
            }
            m.insert(new, r);
        }
    }
    Ok(m)
}

fn infer_type(values: &str, code_line: &str) -> &'static str {
    let v = values.to_lowercase();
    if v.contains("yol") || v.contains("klasör") || v.contains("dosya") || v.contains("path") {
        return "path";
    }
    if v.contains("0 =") || v.contains("1 =") || v.contains("açık") || v.contains("kapalı") {
        return "flag";
    }
    if v.contains(" mb") || v.contains("mib") || v.contains(" ms") || v.contains("sayı") || v.contains("saniye") || v.contains("adet") {
        return "number";
    }
    let c = code_line;
    if c.contains("== '1'") || c.contains("== '0'") || c.contains("!= '0'") || c.contains("is_none()") || c.contains("is_some()")
        || c.contains("env_off") || c.contains("_one(") || c.contains("env_is_zero")
    {
        return "flag";
    }
    if c.contains("strtoul") || c.contains("strtoull") || c.contains("atoi") || c.contains("stoi") || c.contains("strtod")
        || c.contains("unsigned(") || c.contains("parse")
    {
        return "number";
    }
    if c.contains("path") || c.contains("dir") || c.contains("file") {
        return "path";
    }
    "string"
}

fn infer_default(values: &str) -> &'static str {
    let v = values.to_lowercase();
    if v.contains("ayarlanmazsa açık") || v.contains("tanımsız = açık") || v.contains("varsayılan açık") {
        "1"
    } else if v.contains("ayarlanmazsa kapalı") || v.contains("tanımsız = kapalı") || v.contains("varsayılan kapalı") {
        "0"
    } else {
        ""
    }
}

fn infer_area(file: &str, name: &str) -> &'static str {
    let n = name;
    let diag = ["DUMP", "TRACE", "LOG", "CAPTURE", "PROBE", "STATS", "CENSUS", "WATCH", "DIAG", "WITNESS", "REPORT", "VERBOSE"];
    if diag.iter().any(|d| n.contains(d)) {
        return "teshis";
    }
    if is_translator_name(n) || file.starts_with("translator") {
        return "shader";
    }
    let f = file.to_lowercase();
    for (k, a) in [
        ("dstorage", "depolama"),
        ("file_system", "depolama"),
        ("gameinput", "giris"),
        ("audio", "ses"),
        ("xmem", "bellek"),
        ("heap", "bellek"),
        ("pso", "pipeline"),
        ("present", "sunum"),
        ("xdxr", "isin"),
        ("bvh", "isin"),
        ("main.cpp", "baslatma"),
        ("pe_loader", "baslatma"),
        ("startup", "baslatma"),
    ] {
        if f.contains(k) {
            return a;
        }
    }
    if n.contains("VRAM") {
        return "vram";
    }
    if n.contains("PIPELINE") || n.contains("PSO") || n.contains("PRECOMPILE") {
        return "pipeline";
    }
    "diger"
}

/// Builds the registry from (path, new text, lang) files; `old_names` maps new name -> old names seen in the input.
pub fn build(
    files: &[(String, String, Lang)],
    old_names: &BTreeMap<String, BTreeSet<String>>,
    catalogue: &BTreeMap<String, Json>,
    scripts: &BTreeSet<String>,
) -> BTreeMap<String, Switch> {
    let mut reg: BTreeMap<String, Switch> = BTreeMap::new();
    for (path, text, lang) in files {
        let lines: Vec<&str> = text.lines().collect();
        for (name, line) in literal_names(text, *lang, false) {
            let s = reg.entry(name.clone()).or_insert_with(|| Switch { name: name.clone(), ..Default::default() });
            s.sites.push(format!("{path}:{line}"));
            if s.typ.is_empty() {
                s.typ = infer_type("", lines.get(line - 1).copied().unwrap_or("")).to_string();
                s.area = infer_area(path, &name).to_string();
            }
        }
    }
    for s in reg.values_mut() {
        if let Some(o) = old_names.get(&s.name) {
            s.old = o.clone();
        }
        s.set_by_scripts = scripts.contains(&s.name);
        if let Some(row) = catalogue.get(&s.name) {
            s.in_catalogue = true;
            s.values = row.str("values");
            s.desc = row.str("desc");
            s.kind = row.str("kind");
            s.status = row.str("status");
            let a = row.str("area");
            if !a.is_empty() {
                s.area = a;
            }
            let t = infer_type(&s.values, "");
            if t != "string" {
                s.typ = t.to_string();
            }
            s.default = infer_default(&s.values).to_string();
        } else {
            s.status = if s.set_by_scripts { "kullanımda".into() } else { "yalnızca kodda".into() };
            s.kind = "yeni".into();
            s.desc = "(2026-11-28 kataloğundan sonra eklendi; açıklama yazılmadı)".into();
        }
        // a dead candidate that a script sets now is in use again
        if s.status == "ölü aday" && s.set_by_scripts {
            s.status = "kullanımda".into();
        }
    }
    reg
}

fn c_escape(s: &str) -> String {
    let s = s.replace('\\', "\\\\").replace('"', "\\\"").replace(['\n', '\r'], " ");
    // the registry must not reintroduce the old names through descriptions
    let mut t = crate::rules::Tally::default();
    crate::rules::apply(&s, true, &crate::rules::Protect { needles: vec![] }, &mut t)
}

/// runtime/pl6_switches.h
pub fn switches_header(reg: &BTreeMap<String, Switch>) -> String {
    let mut o = String::from("\u{feff}");
    o.push_str(
        "// PROJECT L6 switch registry: every environment switch the runtime and the translator read, one line each,\n\
         // sorted by name. This is the only place switches are defined: runtime/pl6_env.h (C++) and\n\
         // translator/crates/pl6-env (Rust) read their names from here, and both warn at start-up about a\n\
         // PROJECTL6_* variable in the environment that is not listed.\n\
         //\n\
         //   PROJECTL6_SWITCH(name, type, \"default\", area, \"kind\", \"status\", \"values\", \"description\")\n\
         //\n\
         // type: flag | number | path | string. default: what an unset switch means (\"\" = see values).\n\
         // area/kind/status: the catalogue's words (status \"ölü aday\" = dead candidate, removal list under review).\n\
         // Translator switches (RC_*, SR_*) keep their names. Generated once by `pl6 migrate`; edit by hand from now on.\n\
         // The file is UTF-8 with a byte order mark so every compiler reads the descriptions the same way.\n\
         #ifndef PROJECTL6_SWITCH\n\
         #error \"include pl6_env.h instead of pl6_switches.h\"\n\
         #endif\n",
    );
    for s in reg.values() {
        let kind = if s.kind.is_empty() { "-".to_string() } else { s.kind.clone() };
        let status = if s.status.is_empty() { "-".to_string() } else { s.status.clone() };
        o.push_str(&format!(
            "PROJECTL6_SWITCH({}, {}, \"{}\", {}, \"{}\", \"{}\", \"{}\", \"{}\")\n",
            s.name,
            if s.typ.is_empty() { "string" } else { &s.typ },
            c_escape(&s.default),
            if s.area.is_empty() { "diger" } else { &s.area },
            kind,
            status,
            c_escape(&s.values),
            c_escape(&s.desc)
        ));
    }
    o
}

/// runtime/pl6_env.h: the C++ single read point.
pub const ENV_HEADER: &str = include_str!("../templates/pl6_env.h");

/// translator/crates/pl6-env
pub const RUST_CARGO: &str = include_str!("../templates/pl6-env/Cargo.toml");
pub const RUST_BUILD: &str = include_str!("../templates/pl6-env/build.rs");
pub const RUST_LIB: &str = include_str!("../templates/pl6-env/src/lib.rs");

/// The census table (tab separated) for the notes: new name, old names, status, set by scripts, sites, type, area.
pub fn census_tsv(reg: &BTreeMap<String, Switch>, catalogue: &BTreeMap<String, Json>) -> String {
    let mut o = String::from("new\told\tin_catalogue\tstatus\tset_by_scripts\tsites\ttype\tarea\tfirst_site\n");
    for s in reg.values() {
        o.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            s.name,
            s.old.iter().cloned().collect::<Vec<_>>().join(","),
            if s.in_catalogue { "yes" } else { "NEW" },
            s.status,
            if s.set_by_scripts { "yes" } else { "no" },
            s.sites.len(),
            s.typ,
            s.area,
            s.sites.first().cloned().unwrap_or_default()
        ));
    }
    for (name, row) in catalogue {
        if !reg.contains_key(name) {
            o.push_str(&format!("{}\t{}\tREMOVED\t{}\t-\t0\t-\t{}\t{}\n", name, row.str("old"), row.str("status"), row.str("area"), row.str("where")));
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literal_names_cpp_and_rust() {
        let cpp = "bool a = pl6_env::GetA(\"PROJECTL6_X\", v, 4); const char* m = \"PROJECTL6_Y is on\"; auto w = L\"PROJECTL6_W\";";
        let n: Vec<String> = literal_names(cpp, Lang::Cpp, false).into_iter().map(|x| x.0).collect();
        assert_eq!(n, vec!["PROJECTL6_X", "PROJECTL6_W"]);
        let rs = "let a = pl6_env::var(\"RC_A\"); let b = \"RC_B\"; let c = pl6_env::var_os(\"PROJECTL6_C\");";
        let n: Vec<String> = literal_names(rs, Lang::Rust, false).into_iter().map(|x| x.0).collect();
        assert_eq!(n, vec!["RC_A", "PROJECTL6_C"]);
    }

    #[test]
    fn rename_and_scripts() {
        let old = format!("{}_FRAME_DUMP", h::old_name_upper());
        assert_eq!(renamed(&old), "PROJECTL6_FRAME_DUMP");
        assert_eq!(renamed("PL6_WAIT_HOLD"), "PROJECTL6_WAIT_HOLD");
        assert_eq!(renamed("RC_X"), "RC_X");
        let s = script_names(&format!("$env:{old} = '1'; PL6_A=0;XPL6_B=1"));
        assert!(s.contains("PROJECTL6_FRAME_DUMP") && s.contains("PROJECTL6_A") && !s.contains("PROJECTL6_B"));
    }

    #[test]
    fn header_lines_are_sorted_and_escaped() {
        let mut reg = BTreeMap::new();
        for n in ["PROJECTL6_B", "PROJECTL6_A"] {
            reg.insert(n.to_string(), Switch { name: n.into(), typ: "flag".into(), desc: "say \"hi\"".into(), ..Default::default() });
        }
        let hdr = switches_header(&reg);
        let a = hdr.find("PROJECTL6_SWITCH(PROJECTL6_A").unwrap();
        let b = hdr.find("PROJECTL6_SWITCH(PROJECTL6_B").unwrap();
        assert!(a < b);
        assert!(hdr.contains("\"say \\\"hi\\\"\""));
    }
}
