//! The program set, as `build_v3.py` built it: every entry of the reference tree's indexes (`shaders_v2\spirv`,
//! folders `""`, `libgfx`, `lib`, `bvh`, `fspx`, `exe`), each with its candidate roots under `work\` (every root
//! that lists it, the folder's preferred roots first), and the identity field its translation must match.
//! Also the selection (`--only`, `--list`, `--stage`, `--sub`) and the machine-code prefilter.

use crate::commands::translate::{jobs, Job};
use crate::corpus;
use anyhow::{Context, Result};
use rdna2_spirv::inputs::Stages;
use rdna2_spirv::meta::sha256_hex;
use serde_json::{Map, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// The translated folders of a tree, in `build_v3.py`'s order (`""` is the root index).
pub const SUBS: [&str; 6] = ["", "libgfx", "lib", "bvh", "fspx", "exe"];

/// The roots (relative to `work\`) a folder's programs are taken from first.
pub fn prefer(sub: &str) -> &'static [&'static str] {
    match sub {
        "" => &["shaders/dxbc"],
        "libgfx" => &["library", "library_ms", "library_ps5", "library_all"],
        "lib" => &["library", "library_all"],
        "bvh" => &["embedded_bvh/dxbc"],
        "fspx" => &["shaders/fspx"],
        "exe" => &["exe_embedded/dxbc"],
        _ => &[],
    }
}

/// A folder's name in reports (`root` for `""`).
pub fn sub_label(sub: &str) -> &str {
    if sub.is_empty() {
        "root"
    } else {
        sub
    }
}

/// A program's key: `sub/name`, or `name` in the root index.
pub fn key_of(sub: &str, name: &str) -> String {
    if sub.is_empty() {
        name.to_string()
    } else {
        format!("{sub}/{name}")
    }
}

/// Where a root's listing of one program comes from (as `translate` reads it).
pub enum Src {
    /// A staged program (`fspx/<name>.json` + `.code`), decoded with the native decoder.
    Staged(corpus::Staged),
    /// A `disasm/<name>.s` listing.
    File(PathBuf),
}

/// What a root offers, loaded once.
pub struct RootData {
    /// The root's stage table (its index.json).
    pub stages: Arc<Stages>,
    /// `translate`'s jobs by name.
    pub jobs: HashMap<String, Job>,
    /// The listings by name.
    pub src: HashMap<String, Src>,
}

impl RootData {
    /// The listing `translate` would read (`None`: no code range).
    pub fn listing(&self, name: &str) -> Result<Option<String>> {
        match self.src.get(name) {
            None => Ok(None),
            Some(Src::Staged(s)) => s.listing(),
            Some(Src::File(p)) => Ok(Some(
                String::from_utf8_lossy(&std::fs::read(p).with_context(|| format!("reading {}", p.display()))?)
                    .into_owned(),
            )),
        }
    }
}

/// One staged root under `work\`.
pub struct Root {
    /// Its folder.
    pub path: PathBuf,
    /// Relative to `work\`, with `\` (as `os.path.relpath` printed it).
    pub rel: String,
    /// Whether `translate` reads it as staged programs (it has `fspx\`, or no `disasm\`).
    pub staged: bool,
    data: OnceLock<std::result::Result<Arc<RootData>, String>>,
}

impl Root {
    /// The root's programs (loaded on first use).
    pub fn data(&self) -> std::result::Result<Arc<RootData>, String> {
        self.data
            .get_or_init(|| {
                let load = || -> Result<RootData> {
                    let stages = Arc::new(Stages::load(&self.path));
                    let js = jobs(&self.path, &stages)?;
                    let mut src = HashMap::new();
                    if self.staged {
                        for s in corpus::list(&self.path)? {
                            src.insert(s.name.clone(), Src::Staged(s));
                        }
                    } else {
                        for j in &js {
                            let p = self.path.join("disasm").join(format!("{}.s", j.name));
                            src.insert(j.name.clone(), Src::File(p));
                        }
                    }
                    Ok(RootData {
                        stages,
                        jobs: js.into_iter().map(|j| (j.name.clone(), j)).collect(),
                        src,
                    })
                };
                load().map(Arc::new).map_err(|e| format!("{e:#}"))
            })
            .clone()
    }

    /// The input size of a program, for the memory estimate: its listing's bytes, or ~30x its code file's.
    pub fn input_bytes(&self, name: &str) -> u64 {
        let p = if self.staged {
            self.path.join("fspx").join(format!("{name}.code"))
        } else {
            self.path.join("disasm").join(format!("{name}.s"))
        };
        let n = std::fs::metadata(p).map_or(0, |m| m.len());
        if self.staged {
            n * 30
        } else {
            n
        }
    }
}

fn sorted_entries(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut v: Vec<(String, PathBuf)> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .map(|e| (e.file_name().to_string_lossy().into_owned(), e.path()))
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

/// `build_v3.roots()`: every folder of `work` and every folder one level below, that has `disasm\` or `fspx\`.
pub fn find_roots(work: &Path) -> Vec<Root> {
    let mut out = Vec::new();
    for (d, p) in sorted_entries(work) {
        if !p.is_dir() {
            continue;
        }
        let mut qs = vec![(d.clone(), p.clone())];
        for (e, q) in sorted_entries(&p) {
            if q.is_dir() {
                qs.push((format!("{d}\\{e}"), q));
            }
        }
        for (rel, q) in qs {
            if q.join("disasm").is_dir() || q.join("fspx").is_dir() {
                out.push(Root {
                    staged: q.join("fspx").is_dir() || !q.join("disasm").is_dir(),
                    path: q,
                    rel,
                    data: OnceLock::new(),
                });
            }
        }
    }
    out
}

/// The names a root lists: `disasm\*.s` and `fspx\*.code`.
fn names_in(root: &Path) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for (sub, ext) in [("disasm", ".s"), ("fspx", ".code")] {
        if let Ok(rd) = std::fs::read_dir(root.join(sub)) {
            for e in rd.flatten() {
                let f = e.file_name().to_string_lossy().into_owned();
                if let Some(n) = f.strip_suffix(ext) {
                    names.insert(n.to_string());
                }
            }
        }
    }
    names
}

/// One program of the reference tree.
pub struct Program {
    /// Folder (`""` for the root index).
    pub sub: String,
    /// Name.
    pub name: String,
    /// `sub/name` or `name`.
    pub key: String,
    /// Candidate roots (indexes into the root list), in the order they are tried.
    pub cands: Vec<usize>,
    /// The reference index entry.
    pub reference: Map<String, Value>,
    /// The identity field and value a translation must carry (`fspx_code_sha256`, else `fssm_sha256`, else
    /// `src_sha256` of the reference entry).
    pub identity: Option<(String, Value)>,
    /// The stage (reference entry, else the name's prefix).
    pub stage: String,
}

fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Number(n) => n.as_f64() != Some(0.0),
    }
}

/// Reads an index.json as an object.
pub fn read_index(path: &Path) -> Result<Map<String, Value>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    match serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))? {
        Value::Object(m) => Ok(m),
        _ => anyhow::bail!("{} is not an object", path.display()),
    }
}

/// The roots and the program set (`build_v3.py`'s `todo`).
pub fn enumerate(work: &Path, reference: &Path) -> Result<(Vec<Root>, Vec<Program>)> {
    let roots = find_roots(work);
    let names: Vec<BTreeSet<String>> = std::thread::scope(|s| {
        let hs: Vec<_> = roots.iter().map(|r| s.spawn(|| names_in(&r.path))).collect();
        hs.into_iter().map(|h| h.join().expect("names")).collect()
    });
    let mut have: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, ns) in names.iter().enumerate() {
        for n in ns {
            have.entry(n.as_str()).or_default().push(i);
        }
    }
    let norm = |s: &str| s.replace('\\', "/");
    let mut out = Vec::new();
    let indexes: Vec<Result<Map<String, Value>>> = std::thread::scope(|s| {
        let hs: Vec<_> = SUBS.iter().map(|sub| s.spawn(move || read_index(&reference.join(sub).join("index.json")))).collect();
        hs.into_iter().map(|h| h.join().expect("index reader")).collect()
    });
    for (sub, idx) in SUBS.into_iter().zip(indexes) {
        let idx = idx?;
        let pref: Vec<usize> = prefer(sub)
            .iter()
            .filter_map(|p| roots.iter().position(|r| norm(&r.rel) == *p))
            .collect();
        for (name, e) in idx {
            let Value::Object(e) = e else { continue };
            let c = have.get(name.as_str()).cloned().unwrap_or_default();
            let mut cands: Vec<usize> = pref.iter().copied().filter(|r| c.contains(r)).collect();
            cands.extend(c.iter().copied().filter(|r| !pref.contains(r)));
            let identity = ["fspx_code_sha256", "fssm_sha256", "src_sha256"]
                .iter()
                .find(|f| e.get(**f).is_some_and(truthy))
                .map(|f| (f.to_string(), e[*f].clone()));
            let stage = match e.get("stage").and_then(Value::as_str) {
                Some(s) if !s.is_empty() => s.to_string(),
                _ if name.as_bytes().get(2) == Some(&b'_') => name[..2].to_lowercase(),
                _ => "?".into(),
            };
            out.push(Program {
                key: key_of(sub, &name),
                sub: sub.to_string(),
                cands,
                reference: e,
                identity,
                stage,
                name,
            });
        }
    }
    Ok((roots, out))
}

/// The identity value a translation of `name` from `root` will carry in `field` (`meta::collect`'s rules), or
/// `None` when it will carry none; `Err` when it cannot be told before translating.
pub fn predict_identity(
    root: &Path,
    name: &str,
    field: &str,
    listing: Option<&str>,
) -> std::result::Result<Option<String>, ()> {
    let fssm = root.join("fssm").join(format!("{name}.fssm"));
    let hash = |p: &Path| std::fs::read(p).ok().map(|d| sha256_hex(&d));
    match field {
        "fssm_sha256" => Ok(if fssm.is_file() { hash(&fssm) } else { None }),
        "fspx_code_sha256" => Ok(if fssm.is_file() {
            None
        } else {
            hash(&root.join("fspx").join(format!("{name}.code")))
        }),
        "src_sha256" => Ok(listing.map(|t| sha256_hex(t.as_bytes()))),
        _ => Err(()),
    }
}

/// A digest of everything the translator reads for `name` in `root` (the listing, the stage, and the fssm, fspx
/// code/json/state and dxbc files): two candidates with the same digest translate alike.
pub fn input_digest(root: &Path, name: &str, stage: &str, listing: Option<&str>) -> String {
    let mut buf: Vec<u8> = Vec::new();
    let mut part = |tag: &str, data: Option<&[u8]>| {
        buf.extend_from_slice(tag.as_bytes());
        match data {
            None => buf.push(0),
            Some(d) => {
                buf.push(1);
                buf.extend_from_slice(&(d.len() as u64).to_le_bytes());
                buf.extend_from_slice(d);
            }
        }
    };
    part("name", Some(name.as_bytes()));
    part("stage", Some(stage.as_bytes()));
    part("listing", listing.map(str::as_bytes));
    for p in [
        root.join("fssm").join(format!("{name}.fssm")),
        root.join("fspx").join(format!("{name}.code")),
        root.join("fspx").join(format!("{name}.json")),
        root.join("fspx").join(format!("{name}.state")),
    ] {
        let d = std::fs::read(&p).ok();
        part("file", d.as_deref());
    }
    // The container the translator reads: <name>.dxbc, or the carve container (Sources::container_path).
    let container = rdna2_spirv::inputs::Sources {
        root: root.to_path_buf(),
        name: name.to_string(),
    }
    .container_path()
    .and_then(|p| std::fs::read(p).ok());
    part("file", container.as_deref());
    sha256_hex(&buf)
}

/// A `--only` pattern: a glob (`*`, `?`) over the key, or `re:<regex>`.
pub enum Pattern {
    /// Glob.
    Glob(String),
    /// Regular expression (searched in the key).
    Re(fancy_regex::Regex),
}

impl Pattern {
    /// Parses one pattern.
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s.strip_prefix("re:") {
            Some(r) => Pattern::Re(fancy_regex::Regex::new(r).with_context(|| format!("--only {s}"))?),
            None => Pattern::Glob(s.to_string()),
        })
    }

    /// Whether `key` matches.
    pub fn matches(&self, key: &str) -> bool {
        match self {
            Pattern::Glob(g) => glob(g.as_bytes(), key.as_bytes()),
            Pattern::Re(r) => r.is_match(key).unwrap_or(false),
        }
    }
}

/// `*` (any run) and `?` (one character) over the whole text.
pub fn glob(p: &[u8], t: &[u8]) -> bool {
    let (mut pi, mut ti) = (0, 0);
    let (mut star, mut mark) = (None, 0);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star = Some(pi);
            mark = ti;
            pi += 1;
        } else if let Some(s) = star {
            pi = s + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|&c| c == b'*')
}

/// One line of a list file: the key it names, or `None` for a blank or comment line. A comment is `#` at the
/// start followed by a space (or alone), or `#` after whitespace; program names may begin with `#`
/// (`#PS_..._Wrapped`), so a `#` glued to a name is part of it.
pub fn list_line(line: &str) -> Option<&str> {
    let mut end = line.len();
    let b = line.as_bytes();
    for i in 1..b.len() {
        if b[i] == b'#' && b[i - 1].is_ascii_whitespace() {
            end = i;
            break;
        }
    }
    let k = line[..end].trim();
    if k.is_empty() || k == "#" || k.starts_with("# ") || k.starts_with("#\t") {
        return None;
    }
    Some(k)
}

/// A `--list` / EXCLUDE file: `sub/name` lines (a program) or `name` lines (that name in every folder); `#`
/// starts a comment.
#[derive(Default)]
pub struct KeyList {
    keys: HashSet<(String, String)>,
    names: HashSet<String>,
}

impl KeyList {
    /// Parses the text of a list.
    #[cfg(test)]
    pub fn parse(text: &str) -> Self {
        let mut l = KeyList::default();
        l.add(text);
        l
    }

    /// Adds the lines of `text`.
    pub fn add(&mut self, text: &str) {
        for line in text.lines() {
            let Some(k) = list_line(line) else { continue };
            if k.is_empty() {
                continue;
            }
            match k.split_once('/') {
                Some((s, n)) if SUBS.contains(&s) || !s.is_empty() => {
                    self.keys.insert((s.to_string(), n.to_string()));
                }
                _ => {
                    self.names.insert(k.to_string());
                }
            }
        }
    }

    /// Whether the list names program `sub/name`.
    pub fn contains(&self, sub: &str, name: &str) -> bool {
        self.names.contains(name) || self.keys.contains(&(sub.to_string(), name.to_string()))
    }
}

/// The selection flags.
#[derive(Default)]
pub struct Selection {
    /// `--only` patterns (any).
    pub only: Vec<Pattern>,
    /// `--list` files (any).
    pub list: Option<KeyList>,
    /// `--stage` (any).
    pub stages: Vec<String>,
    /// `--sub` folders (any; `root` for `""`).
    pub subs: Vec<String>,
}

impl Selection {
    /// Whether `p` is selected (before the prefilter).
    pub fn selects(&self, p: &Program) -> bool {
        (self.only.is_empty() || self.only.iter().any(|o| o.matches(&p.key)))
            && self.list.as_ref().is_none_or(|l| l.contains(&p.sub, &p.name))
            && (self.stages.is_empty() || self.stages.iter().any(|s| s == &p.stage))
            && (self.subs.is_empty() || self.subs.iter().any(|s| s == sub_label(&p.sub) || s == &p.sub))
    }
}

/// The named prefilter patterns (`--has-pattern`).
pub const PATTERNS: &[(&str, &str)] = &[
    ("dpp", "a DPP instruction (_dpp, quad_perm:, row_*, dpp8:)"),
    ("readlane", "v_readlane / v_writelane"),
    ("permlane", "v_permlane*"),
    ("reduce", "a DPP or permlane chain and a v_readlane (wave reductions)"),
    ("ff1", "s_ff1 / s_ff0 / s_flbit / s_bcnt (lane-mask walks)"),
    ("w64", "a wave64 program (installed entry, else reference)"),
    ("w64-emu", "a wave64 program the installed module emulates (wave64_emulated)"),
    ("lane-local", "an installed wave64 lane-local module"),
    ("w64-ff1", "w64-emu and ff1"),
    ("mesh", "a mesh shader (stage ms)"),
    ("lds", "an LDS instruction (ds_*)"),
    ("barrier", "s_barrier"),
    ("vcc-data", "VCC as 64-bit data: s_mov_b64 / s_getpc_b64 / s_load_dwordx2 with vcc, an SGPR range into s106/s107"),
];

/// The facts the prefilter reads from one listing.
#[derive(Default, Debug, Clone)]
pub struct Facts {
    /// Mnemonics present.
    pub ops: HashSet<String>,
    /// DPP seen.
    pub dpp: bool,
    /// VCC moved or loaded as 64-bit data, or an SGPR range running into s106/s107 (`vcc-data`).
    pub vcc: bool,
}

/// Scans a listing's instruction lines (tab-indented mnemonic first, as the native decoder and llvm-mc write).
pub fn facts(listing: &str) -> Facts {
    let mut f = Facts::default();
    for line in listing.lines() {
        if !line.starts_with('\t') && !line.starts_with(' ') {
            continue;
        }
        let code = line.split(';').next().unwrap_or_default();
        let Some(op) = code.split_whitespace().next() else { continue };
        if op.ends_with(':') {
            continue;
        }
        if op.ends_with("_dpp") || code.contains("quad_perm:") || code.contains(" row_") || code.contains("dpp8:") {
            f.dpp = true;
        }
        if !f.vcc && vcc_data_line(op, code) {
            f.vcc = true;
        }
        if !f.ops.contains(op) {
            f.ops.insert(op.to_string());
        }
    }
    f
}

/// Whether an instruction line can hold VCC as 64-bit data (the `vcc-data` pattern; over-counts): a 64-bit move,
/// `s_getpc_b64` or a two-dword scalar load naming vcc, or an SGPR range into s106/s107 (the native decoder's
/// `s[92:107]`, llvm-mc's `[s104,s105,vcc_lo,vcc_hi]`).
fn vcc_data_line(op: &str, code: &str) -> bool {
    code.contains(":107]")
        || code.contains(":106]")
        || code.contains("vcc_hi]")
        || (matches!(op, "s_mov_b64" | "s_getpc_b64" | "s_load_dwordx2" | "s_buffer_load_dwordx2") && code.contains("vcc"))
}

/// The prefilter: `--has-op` (any mnemonic prefix) and `--has-pattern` (any item; `a+b` needs both).
#[derive(Default)]
pub struct Prefilter {
    /// Mnemonic prefixes.
    pub ops: Vec<String>,
    /// Pattern alternatives, each a conjunction.
    pub patterns: Vec<Vec<String>>,
}

impl Prefilter {
    /// From the flags; unknown pattern names are an error.
    pub fn new(ops: &[String], patterns: &[String]) -> Result<Self> {
        let mut out = Prefilter {
            ops: ops.iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
            patterns: Vec::new(),
        };
        for p in patterns {
            let conj: Vec<String> = p.split('+').map(|s| s.trim().to_string()).collect();
            for c in &conj {
                if !PATTERNS.iter().any(|(n, _)| n == c) {
                    let known: Vec<&str> = PATTERNS.iter().map(|(n, _)| *n).collect();
                    anyhow::bail!("--has-pattern {c}: known patterns are {}", known.join(", "));
                }
            }
            out.patterns.push(conj);
        }
        Ok(out)
    }

    /// Whether any condition is set.
    pub fn active(&self) -> bool {
        !self.ops.is_empty() || !self.patterns.is_empty()
    }

    /// Whether the patterns need the listing (else the entries alone decide).
    pub fn needs_listing(&self) -> bool {
        !self.ops.is_empty()
            || self.patterns.iter().flatten().any(|p| {
                !matches!(p.as_str(), "w64" | "w64-emu" | "lane-local" | "mesh")
            })
    }

    fn pattern(name: &str, f: &Facts, p: &Program, inst: Option<&Map<String, Value>>) -> bool {
        let any = |pre: &[&str]| f.ops.iter().any(|o| pre.iter().any(|x| o.starts_with(x)));
        let e = inst.unwrap_or(&p.reference);
        let flag = |k: &str| e.get(k).and_then(Value::as_bool).unwrap_or(false);
        match name {
            "dpp" => f.dpp,
            "readlane" => any(&["v_readlane", "v_writelane"]),
            "permlane" => any(&["v_permlane"]),
            "reduce" => (f.dpp || any(&["v_permlane"])) && any(&["v_readlane"]),
            "ff1" => any(&["s_ff1", "s_ff0", "s_flbit", "s_bcnt"]),
            "w64" => flag("wave64"),
            "w64-emu" => flag("wave64") && (flag("wave64_emulated") || flag("wave64_graphics_emulated")),
            "lane-local" => flag("wave64_lane_local"),
            "w64-ff1" => {
                flag("wave64")
                    && (flag("wave64_emulated") || flag("wave64_graphics_emulated"))
                    && any(&["s_ff1", "s_ff0", "s_flbit", "s_bcnt"])
            }
            "mesh" => p.stage == "ms",
            "lds" => any(&["ds_"]),
            "barrier" => any(&["s_barrier"]),
            "vcc-data" => f.vcc,
            _ => false,
        }
    }

    /// Whether program `p` (its listing's facts `f`, its installed entry `inst`) can be affected.
    pub fn keeps(&self, f: &Facts, p: &Program, inst: Option<&Map<String, Value>>) -> bool {
        let ops = self.ops.is_empty() || f.ops.iter().any(|o| self.ops.iter().any(|x| o.starts_with(x.as_str())));
        let pats = self.patterns.is_empty()
            || self
                .patterns
                .iter()
                .any(|conj| conj.iter().all(|n| Self::pattern(n, f, p, inst)));
        ops && pats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn prog(sub: &str, name: &str, e: Value) -> Program {
        let Value::Object(reference) = e else { panic!() };
        let stage = reference.get("stage").and_then(Value::as_str).unwrap_or("?").to_string();
        Program {
            key: key_of(sub, name),
            sub: sub.into(),
            name: name.into(),
            cands: vec![],
            reference,
            identity: None,
            stage,
        }
    }

    #[test]
    fn globs() {
        assert!(glob(b"libgfx/lib_ps_*", b"libgfx/lib_ps_00012"));
        assert!(!glob(b"libgfx/lib_ps_*", b"libgfx/lib_cs_00012"));
        assert!(glob(b"*_cs_0?012", b"lib/lib_cs_01012"));
        assert!(glob(b"*", b""));
        assert!(!glob(b"a*b", b"acbd"));
        assert!(Pattern::parse("re:lib_ms_1(7|8)").unwrap().matches("libgfx/lib_ms_17240"));
    }

    #[test]
    fn selection_combines_flags() {
        let ps = prog("libgfx", "lib_ps_00001", json!({"stage": "ps"}));
        let ms = prog("libgfx", "lib_ms_00002", json!({"stage": "ms"}));
        let root = prog("", "!Foo_Wrapped", json!({"stage": "cs"}));
        assert_eq!(list_line("#PS_Glass_026ff189_Wrapped~2"), Some("#PS_Glass_026ff189_Wrapped~2"));
        assert_eq!(list_line("libgfx/lib_cs_01009   # A/B FAILED"), Some("libgfx/lib_cs_01009"));
        assert_eq!(list_line("# One program per line"), None);
        assert_eq!(list_line("   "), None);
        let list = KeyList::parse("# header\nlibgfx/lib_ms_00002  # why\n!Foo_Wrapped\n");
        let s = Selection {
            list: Some(list),
            ..Selection::default()
        };
        assert!(!s.selects(&ps) && s.selects(&ms) && s.selects(&root));
        let s = Selection {
            stages: vec!["ps".into(), "ms".into()],
            subs: vec!["libgfx".into()],
            ..Selection::default()
        };
        assert!(s.selects(&ps) && s.selects(&ms) && !s.selects(&root));
        let s = Selection {
            subs: vec!["root".into()],
            only: vec![Pattern::parse("!*").unwrap()],
            ..Selection::default()
        };
        assert!(!s.selects(&ps) && s.selects(&root));
    }

    #[test]
    fn prefilter_reads_mnemonics_and_entries() {
        let listing = "; lib_cs_1 code 0x0..0x40 (fspx), gfx1013\n\
                       \tv_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf ; encoding: [0x0]\n\
                       \tv_readlane_b32 s0, v1, 31                ; encoding: [0x0]\n\
                       \ts_ff1_i32_b32 s2, s3\n";
        let f = facts(listing);
        assert!(f.dpp && f.ops.contains("v_readlane_b32"));
        let emu = prog("libgfx", "lib_cs_1", json!({"stage": "cs", "wave64": true, "wave64_emulated": true}));
        let ll = json!({"wave64": true, "wave64_lane_local": true});
        let pf = Prefilter::new(&[], &["reduce".into()]).unwrap();
        assert!(pf.keeps(&f, &emu, None));
        let pf = Prefilter::new(&[], &["w64-ff1".into()]).unwrap();
        assert!(pf.keeps(&f, &emu, None));
        assert!(!pf.keeps(&f, &emu, ll.as_object()), "installed entry wins: lane-local, not emulated");
        let pf = Prefilter::new(&[], &["mesh".into(), "lane-local+ff1".into()]).unwrap();
        assert!(pf.keeps(&f, &emu, ll.as_object()) && !pf.keeps(&f, &emu, None));
        let pf = Prefilter::new(&["v_permlane".into()], &[]).unwrap();
        assert!(!pf.keeps(&f, &emu, None));
        assert!(Prefilter::new(&[], &["nope".into()]).is_err());
        assert!(!Prefilter::new(&[], &["mesh".into()]).unwrap().needs_listing());
        let pf = Prefilter::new(&[], &["vcc-data".into()]).unwrap();
        assert!(!pf.keeps(&f, &emu, None));
        for l in [
            "\ts_mov_b64 vcc, s[62:63]\n",
            "\ts_mov_b64 s[62:63], vcc\n",
            "\ts_buffer_load_dwordx16 s[92:107], s[88:91], s92\n",
        ] {
            assert!(pf.keeps(&facts(l), &emu, None), "{l}");
        }
        let other = "\ts_mov_b64 s[60:61], s[104:105]\n\tv_cndmask_b32_e32 v1, v2, v3, vcc\n";
        assert!(!pf.keeps(&facts(other), &emu, None));
    }
}
