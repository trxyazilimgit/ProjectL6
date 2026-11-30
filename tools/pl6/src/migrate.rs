//! `pl6 migrate`: builds the new tree from the old repositories in one repeatable, idempotent step.
//!
//! Input: a config (local/migrate.cfg, not tracked: it names the old repositories and folders) listing sources as
//! (repository, commit, path in the repository, path in the new tree), single files, exclusions, the switch
//! catalogue and the script folders for the census. Files are read from the commits (git), never from a working
//! tree. Every text file goes through the rename map (rules.rs), C++ and Rust env reads through the single read
//! point (envrw.rs), and a few anchored patches remove the Python build steps. Generated: the switch registry and the
//! read points. A later source replaces the whole subtree of an earlier one at the same place.
//!
//! `--dry-run` computes everything and writes only the report; a real run writes the files that changed and removes
//! the files an earlier run wrote that are no longer produced. Paths the tool does not own (tools/pl6, scripts,
//! local, build and target folders, .git) are never touched.

use crate::envrw;
use crate::hidden as h;
use crate::lex::Lang;
use crate::registry;
use crate::rules::{self, Protect, Tally};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

pub struct Source {
    pub repo: PathBuf,
    pub rev: String,
    pub from: String,
    pub to: String,
}

#[derive(Default)]
pub struct Config {
    pub sources: Vec<Source>,
    pub files: Vec<(PathBuf, String)>,
    pub excludes: Vec<String>,
    pub catalogue: Option<PathBuf>,
    pub scripts: Vec<PathBuf>,
}

pub fn parse_config(text: &str) -> Result<Config, String> {
    let mut c = Config::default();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let w: Vec<&str> = line.split_whitespace().collect();
        let bad = || format!("config line {}: {line}", n + 1);
        match w[0] {
            "source" if w.len() == 5 => c.sources.push(Source { repo: w[1].into(), rev: w[2].into(), from: w[3].into(), to: w[4].into() }),
            "file" if w.len() == 3 => c.files.push((w[1].into(), w[2].into())),
            "exclude" if w.len() == 2 => c.excludes.push(w[1].into()),
            "catalogue" if w.len() == 2 => c.catalogue = Some(w[1].into()),
            "scripts" if w.len() == 2 => c.scripts.push(w[1].into()),
            _ => return Err(bad()),
        }
    }
    Ok(c)
}

/// Glob over '/'-separated paths: `**` any number of segments, `*` within a segment.
pub fn glob(pat: &str, path: &str) -> bool {
    fn m(p: &[&str], s: &[&str]) -> bool {
        match (p.first(), s.first()) {
            (None, None) => true,
            (Some(&"**"), _) => m(&p[1..], s) || (!s.is_empty() && m(p, &s[1..])),
            (Some(x), Some(y)) => seg(x, y) && m(&p[1..], &s[1..]),
            _ => false,
        }
    }
    fn seg(p: &str, s: &str) -> bool {
        let pb = p.as_bytes();
        let sb = s.as_bytes();
        fn go(p: &[u8], s: &[u8]) -> bool {
            match p.first() {
                None => s.is_empty(),
                Some(b'*') => go(&p[1..], s) || (!s.is_empty() && go(p, &s[1..])),
                Some(c) => !s.is_empty() && s[0].eq_ignore_ascii_case(c) && go(&p[1..], &s[1..]),
            }
        }
        go(pb, sb)
    }
    let p: Vec<&str> = pat.split('/').collect();
    let s: Vec<&str> = path.split('/').collect();
    m(&p, &s)
}

/// Paths the migration never writes or removes.
pub fn owned_elsewhere(rel: &str) -> bool {
    let first = rel.split('/').next().unwrap_or("");
    rel.starts_with("tools/pl6/")
        || first == "scripts"
        || first == "local"
        || first == ".git"
        || {
            // folders only (not files such as build.rs): build outputs and cargo targets
            let segs: Vec<&str> = rel.split('/').collect();
            segs[..segs.len().saturating_sub(1)].iter().any(|s| *s == "target" || *s == "build" || s.starts_with("build_") || s.starts_with("build-"))
        }
}

fn is_text(data: &[u8]) -> bool {
    !data.iter().take(8000).any(|&b| b == 0) && std::str::from_utf8(data).is_ok()
}

fn ext(p: &str) -> &str {
    p.rsplit_once('.').map_or("", |x| x.1)
}

fn cpp_lang(p: &str) -> bool {
    matches!(ext(p), "cpp" | "cc" | "cxx" | "c" | "h" | "hpp" | "hxx")
}

/// The include path of runtime/pl6_env.h from the folder of `p`.
fn rel_include(p: &str) -> String {
    let depth = p.matches('/').count() - 1; // below runtime/
    let mut s = String::new();
    for _ in 0..depth {
        s.push_str("../");
    }
    s.push_str("pl6_env.h");
    s
}

pub struct Patch {
    pub file: &'static str,
    pub old: String,
    pub new: String,
    /// expected occurrences (0 = any number >= 1)
    pub count: usize,
    pub why: &'static str,
}

/// Anchored patches, applied after the rename (so anchors use the new names).
pub fn patches() -> Vec<Patch> {
    let cm = "runtime/CMakeLists.txt";
    vec![
        Patch {
            file: cm,
            old: "project(projectl6rt LANGUAGES CXX)\n".into(),
            new: "project(projectl6rt LANGUAGES CXX)\n\n# PROJECT L6: build-time generators run through the pl6 tool (tools/pl6; scripts/build.ps1 builds it\n# first and passes PROJECTL6_TOOL). There is no Python: the checks that were Python scripts are not registered.\nfind_program(PROJECTL6_TOOL pl6 HINTS \"${CMAKE_CURRENT_SOURCE_DIR}/../tools/pl6/target/release\")\nset(Python3_FOUND FALSE)\n".into(),
            count: 1,
            why: "tool lookup, no Python",
        },
        Patch {
            file: cm,
            old: "find_package(Python3 COMPONENTS Interpreter QUIET)".into(),
            new: "set(Python3_FOUND FALSE)  # PROJECT L6: no Python".into(),
            count: 0,
            why: "no Python interpreter lookup",
        },
        Patch {
            file: cm,
            old: "if(TARGET projectl6rt AND Python3_FOUND AND _stubs_header_ok)".into(),
            new: "if(TARGET projectl6rt AND PROJECTL6_TOOL AND _stubs_header_ok)".into(),
            count: 1,
            why: "D3D12 stubs generated by pl6",
        },
        Patch {
            file: cm,
            old: "COMMAND \"${Python3_EXECUTABLE}\" -I ${CMAKE_CURRENT_SOURCE_DIR}/../tools/gen_d3d12_stubs.py --out ${PROJECTL6_STUBS}".into(),
            new: "COMMAND \"${PROJECTL6_TOOL}\" gen-d3d12-stubs --out ${PROJECTL6_STUBS}".into(),
            count: 1,
            why: "D3D12 stubs generated by pl6",
        },
        Patch {
            file: cm,
            old: "DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/../tools/gen_d3d12_stubs.py ${PROJECTL6_D3D12_HEADER}".into(),
            new: "DEPENDS ${PROJECTL6_TOOL} ${PROJECTL6_D3D12_HEADER}".into(),
            count: 1,
            why: "D3D12 stubs generated by pl6",
        },
        Patch {
            file: cm,
            old: "if(PROJECTL6_LLVM_MC AND PROJECTL6_SPIRV_AS AND PROJECTL6_SPIRV_VAL)".into(),
            new: "if(PROJECTL6_LLVM_MC AND PROJECTL6_SPIRV_AS AND PROJECTL6_SPIRV_VAL AND Python3_FOUND)  # build.py: Python".into(),
            count: 1,
            why: "translated-shader tests need the Python build.py",
        },
        Patch {
            file: cm,
            old: "if(PROJECTL6_LLVM_MC AND Vulkan_GLSLANG_VALIDATOR_EXECUTABLE)".into(),
            new: "if(PROJECTL6_LLVM_MC AND Vulkan_GLSLANG_VALIDATOR_EXECUTABLE AND Python3_FOUND)  # build.py: Python".into(),
            count: 1,
            why: "wave tests need the Python build.py",
        },
        Patch {
            file: cm,
            old: "    add_test(NAME d3d12_trace COMMAND \"${Python3_EXECUTABLE}\" -I\n             \"${CMAKE_CURRENT_SOURCE_DIR}/test/check_d3d12_trace.py\" \"$<TARGET_FILE:d3d12_gcl8_test>\" ${_trace_runner})\n".into(),
            new: "    if(Python3_FOUND)  # PROJECT L6: never (the trace check is a Python script)\n      add_test(NAME d3d12_trace COMMAND \"${Python3_EXECUTABLE}\" -I\n               \"${CMAKE_CURRENT_SOURCE_DIR}/test/check_d3d12_trace.py\" \"$<TARGET_FILE:d3d12_gcl8_test>\" ${_trace_runner})\n    endif()\n".into(),
            count: 1,
            why: "unguarded Python test",
        },
        Patch {
            file: cm,
            old: "message(STATUS \"Python 3 or d3d12.h missing: the D3D12 COM objects and d3d12_com_test are not built\")".into(),
            new: "message(STATUS \"pl6 (PROJECTL6_TOOL) or d3d12.h missing: the D3D12 COM objects and d3d12_com_test are not built\")".into(),
            count: 1,
            why: "message",
        },
    ]
}

/// Rust crates (folder of Cargo.toml) under the translator workspace.
fn crate_of(p: &str) -> Option<String> {
    let rest = p.strip_prefix("translator/crates/")?;
    let name = rest.split('/').next()?;
    Some(format!("translator/crates/{name}"))
}

fn add_cargo_dep(toml: &str, dep_line: &str) -> String {
    if toml.contains("pl6-env") {
        return toml.to_string();
    }
    if let Some(p) = toml.find("\n[dependencies]\n") {
        let at = p + "\n[dependencies]\n".len();
        format!("{}{}\n{}", &toml[..at], dep_line, &toml[at..])
    } else {
        format!("{}\n[dependencies]\n{}\n", toml.trim_end(), dep_line)
    }
}

fn patch_workspace(toml: &str) -> Option<String> {
    if toml.contains("crates/pl6-env") {
        return Some(toml.to_string());
    }
    let m = toml.find("members = [")?;
    let close = toml[m..].find(']')? + m;
    let mut s = format!("{}    \"crates/pl6-env\",\n{}", &toml[..close], &toml[close..]);
    let d = s.find("[workspace.dependencies]\n")? + "[workspace.dependencies]\n".len();
    s.insert_str(d, "pl6-env = { path = \"crates/pl6-env\" }\n");
    Some(s)
}

pub struct Outcome {
    pub files: BTreeMap<String, Vec<u8>>,
    pub tally: Tally,
    pub per_file: BTreeMap<String, Tally>,
    pub env_calls: BTreeMap<String, Vec<(String, usize)>>,
    pub notes: Vec<String>,
    pub manual: Vec<String>,
    pub registry: BTreeMap<String, registry::Switch>,
    pub catalogue: BTreeMap<String, crate::json::Json>,
    pub tl_before: BTreeMap<String, usize>,
    pub tl_after: BTreeMap<String, usize>,
    pub excluded: BTreeMap<String, usize>,
    pub revs: Vec<String>,
}

pub fn build(cfg: &Config) -> Result<Outcome, String> {
    let protect = Protect::default_set();
    let mut raw: BTreeMap<String, (Vec<u8>, String)> = BTreeMap::new(); // dest -> (data, origin)
    let mut excluded: BTreeMap<String, usize> = BTreeMap::new();
    let mut notes = Vec::new();
    let mut revs = Vec::new();
    for s in &cfg.sources {
        let full = crate::git::rev_parse(&s.repo, &s.rev)?;
        revs.push(format!("{} @ {} ({}) : {} -> {}", s.repo.display(), s.rev, &full[..12], s.from, s.to));
        let entries = crate::git::read_tree(&s.repo, &full, &s.from)?;
        let to_prefix = s.to.trim_end_matches('/').to_string() + "/";
        let from_prefix = s.from.trim_end_matches('/').to_string() + "/";
        raw.retain(|k, _| !(k == &s.to || k.starts_with(&to_prefix)));
        if entries.is_empty() {
            return Err(format!("{} @ {}: nothing under {}", s.repo.display(), s.rev, s.from));
        }
        for e in entries {
            let rel = if e.path == s.from {
                s.to.clone()
            } else {
                format!("{}{}", to_prefix, e.path.strip_prefix(&from_prefix).unwrap_or(&e.path))
            };
            if e.mode == "160000" {
                *excluded.entry("submodule".into()).or_default() += 1;
                notes.push(format!("submodule not copied: {}", e.path));
                continue;
            }
            if e.mode == "120000" {
                *excluded.entry("symlink".into()).or_default() += 1;
                notes.push(format!("symlink not copied: {}", e.path));
                continue;
            }
            if let Some(x) = cfg.excludes.iter().find(|g| glob(g, &rel)) {
                *excluded.entry(format!("exclude {x}")).or_default() += 1;
                continue;
            }
            raw.insert(rel, (e.data, format!("{}@{}", s.repo.display(), &full[..9])));
        }
    }
    for (p, dest) in &cfg.files {
        let data = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
        revs.push(format!("{} (file) -> {dest}", p.display()));
        raw.insert(dest.clone(), (data, p.display().to_string()));
    }

    let mut files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut tally = Tally::default();
    let mut per_file: BTreeMap<String, Tally> = BTreeMap::new();
    let mut env_calls: BTreeMap<String, Vec<(String, usize)>> = BTreeMap::new();
    let mut manual = Vec::new();
    let mut old_names: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut census_files: Vec<(String, String, Lang)> = Vec::new();
    let mut tl_before = BTreeMap::new();
    let mut tl_after = BTreeMap::new();
    let mut rust_crates_rewritten: BTreeSet<String> = BTreeSet::new();
    let patches = patches();
    let mut patch_hits: Vec<usize> = vec![0; patches.len()];

    for (rel0, (data, _origin)) in &raw {
        let mut t = Tally::default();
        let rel = rules::apply_path(rel0, &mut t);
        if !is_text(data) {
            // binary: copied as is; the final scan reports any forbidden bytes
            files.insert(rel, data.clone());
            continue;
        }
        let text = std::str::from_utf8(data).unwrap();
        let lang = if cpp_lang(&rel) {
            Some(Lang::Cpp)
        } else if ext(&rel) == "rs" {
            Some(Lang::Rust)
        } else {
            None
        };
        if let Some(l) = lang {
            for (n, _) in registry::literal_names(text, l, true) {
                old_names.entry(registry::renamed(&n)).or_default().insert(n);
            }
            let c = envrw::count_thread_local(text, l);
            if c > 0 {
                tl_before.insert(rel.clone(), c);
            }
        }
        let docs = ext(&rel) == "md";
        let mut out = rules::apply(text, docs, &protect, &mut t);

        // env reads through the read point
        if lang == Some(Lang::Cpp) && rel.starts_with("runtime/") && !rel.starts_with("runtime/test/fixtures/") {
            let r = envrw::rewrite_cpp(&out, &rel_include(&rel));
            if !r.calls.is_empty() {
                env_calls.insert(rel.clone(), r.calls.clone());
            }
            out = r.text;
        } else if lang == Some(Lang::Cpp) {
            let r = envrw::rewrite_cpp(&out, "pl6_env.h");
            if !r.calls.is_empty() {
                manual.push(format!("{rel}: {} env read(s) left as they are (third-party or a title-side test fixture)", r.calls.iter().map(|c| c.1).sum::<usize>()));
            }
        }
        if lang == Some(Lang::Rust) && (rel.starts_with("translator/") || rel.starts_with("runtime/xma_decoder/")) {
            let r = envrw::rewrite_rust(&out);
            if !r.calls.is_empty() {
                env_calls.insert(rel.clone(), r.calls.clone());
                if let Some(c) = crate_of(&rel) {
                    rust_crates_rewritten.insert(c);
                } else {
                    manual.push(format!("{rel}: Rust env reads in a crate outside the translator workspace (needs a pl6-env path dependency)"));
                }
                out = r.text;
            }
        }
        if rel == "runtime/loader/main.cpp" {
            match envrw::insert_cpp_main_warn(&out) {
                Some(s) => out = s,
                None => manual.push("runtime/loader/main.cpp: wmain not found for the start-up switch warning".into()),
            }
        }
        if rel.starts_with("translator/crates/") && rel.ends_with("/src/main.rs") && (rel.contains("/shader-recompiler/src/") || rel.contains("/pl6-panel/src/")) {
            match envrw::insert_rust_main_warn(&out) {
                Some(s) => {
                    out = s;
                    if let Some(c) = crate_of(&rel) {
                        rust_crates_rewritten.insert(c);
                    }
                }
                None => manual.push(format!("{rel}: fn main not found for the start-up switch warning")),
            }
        }
        for (i, p) in patches.iter().enumerate() {
            if p.file == rel {
                let n = out.matches(p.old.as_str()).count();
                patch_hits[i] += n;
                if n > 0 {
                    out = out.replace(p.old.as_str(), &p.new);
                    for _ in 0..n {
                        t.add("build patch (no Python)", p.why, "patched");
                    }
                }
            }
        }
        if let Some(l) = lang {
            let c = envrw::count_thread_local(&out, l);
            if c > 0 {
                tl_after.insert(rel.clone(), c);
            }
            if rel.starts_with("runtime/") || rel.starts_with("translator/") {
                census_files.push((rel.clone(), out.clone(), l));
            }
        }
        if !docs && t.counts.contains_key("personal path") {
            manual.push(format!("{rel}: a hard-coded path of this PC became a placeholder (<data-root>, %USERPROFILE%, ...); the code must take it from a parameter or a switch"));
        }
        if t.total() > 0 {
            tally.merge(&t);
            per_file.insert(rel.clone(), t);
        }
        files.insert(rel, out.into_bytes());
    }
    for (i, p) in patches.iter().enumerate() {
        let ok = if p.count == 0 { patch_hits[i] >= 1 } else { patch_hits[i] == p.count };
        if !ok {
            manual.push(format!("patch not applied as expected ({} hits, wanted {}): {} in {}", patch_hits[i], if p.count == 0 { ">=1".to_string() } else { p.count.to_string() }, p.why, p.file));
        }
    }

    // Cargo: the read-point crate joins the translator workspace; crates that read env depend on it
    if let Some(ws) = files.get("translator/Cargo.toml").map(|b| String::from_utf8_lossy(b).into_owned()) {
        match patch_workspace(&ws) {
            Some(s) => {
                files.insert("translator/Cargo.toml".into(), s.into_bytes());
            }
            None => manual.push("translator/Cargo.toml: members/workspace.dependencies not found".into()),
        }
        for c in &rust_crates_rewritten {
            let p = format!("{c}/Cargo.toml");
            if let Some(b) = files.get(&p) {
                let s = add_cargo_dep(&String::from_utf8_lossy(b), "pl6-env.workspace = true");
                files.insert(p, s.into_bytes());
            } else {
                manual.push(format!("{p} missing"));
            }
        }
    }

    // registry
    let catalogue = match &cfg.catalogue {
        Some(p) => registry::load_catalogue(&std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?)?,
        None => BTreeMap::new(),
    };
    let mut scripts = BTreeSet::new();
    for d in &cfg.scripts {
        scan_scripts(d, &mut scripts, 0);
    }
    let reg = registry::build(&census_files, &old_names, &catalogue, &scripts);
    files.insert("runtime/pl6_switches.h".into(), registry::switches_header(&reg).into_bytes());
    files.insert("runtime/pl6_env.h".into(), registry::ENV_HEADER.as_bytes().to_vec());
    files.insert("translator/crates/pl6-env/Cargo.toml".into(), registry::RUST_CARGO.as_bytes().to_vec());
    files.insert("translator/crates/pl6-env/build.rs".into(), registry::RUST_BUILD.as_bytes().to_vec());
    files.insert("translator/crates/pl6-env/src/lib.rs".into(), registry::RUST_LIB.as_bytes().to_vec());
    files.insert(".gitignore".into(), GITIGNORE.as_bytes().to_vec());

    Ok(Outcome { files, tally, per_file, env_calls, notes, manual, registry: reg, catalogue, tl_before, tl_after, excluded, revs })
}

fn scan_scripts(d: &Path, out: &mut BTreeSet<String>, depth: usize) {
    let Ok(rd) = std::fs::read_dir(d) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if depth < 1 {
                scan_scripts(&p, out, depth + 1);
            }
            continue;
        }
        let x = p.extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
        if matches!(x.as_str(), "ps1" | "cmd" | "bat" | "sh" | "env") {
            if let Ok(t) = std::fs::read(&p) {
                out.extend(registry::script_names(&String::from_utf8_lossy(&t)));
            }
        }
    }
}

pub const GITIGNORE: &str = "# ---- never commit the game or anything made from it ----\n\
reports/\nwork/\ncarve/\n*.xvd\n*.msixvc\n*.dxbc\n*.fssm\n*.spv\n*.spvasm\n*.dds\n*.bk2\n*.obj\n*.glb\n*.ogg\n*.wav\n\n\
# ---- build output and caches ----\nbuild/\nbuild-*/\nbuild_*/\ntarget/\nbin/\nobj/\n*.exe\n*.dll\n*.pdb\n*.ilk\n*.lib\n*.exp\n*.log\n.vs/\n\n\
# ---- machine-local: paths of this PC, migration config and reports ----\n/local/\n\n\
# ---- third-party SDKs that are never committed (DLSS and others) ----\n/sdk/\n**/dlss_sdk/\n";

/// Everything currently on disk under `out` that the migration may manage (not owned elsewhere).
pub fn existing(out: &Path) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    fn walk(base: &Path, d: &Path, set: &mut BTreeSet<String>) {
        let Ok(rd) = std::fs::read_dir(d) else { return };
        for e in rd.flatten() {
            let p = e.path();
            let rel = p.strip_prefix(base).unwrap().to_string_lossy().replace('\\', "/");
            if owned_elsewhere(&(rel.clone() + "/")) || owned_elsewhere(&rel) {
                continue;
            }
            if p.is_dir() {
                walk(base, &p, set);
            } else {
                set.insert(rel);
            }
        }
    }
    walk(out, out, &mut set);
    set
}

pub struct Diff {
    pub added: Vec<String>,
    pub changed: Vec<String>,
    pub same: usize,
    pub removed: Vec<String>,
}

pub fn diff(o: &Outcome, out: &Path) -> Diff {
    let on_disk = existing(out);
    let mut d = Diff { added: vec![], changed: vec![], same: 0, removed: vec![] };
    for (rel, data) in &o.files {
        match std::fs::read(out.join(rel)) {
            Ok(cur) if &cur == data => d.same += 1,
            Ok(_) => d.changed.push(rel.clone()),
            Err(_) => d.added.push(rel.clone()),
        }
    }
    for rel in on_disk {
        if !o.files.contains_key(&rel) {
            d.removed.push(rel);
        }
    }
    d
}

pub fn write(o: &Outcome, d: &Diff, out: &Path) -> Result<(), String> {
    for rel in d.added.iter().chain(d.changed.iter()) {
        if owned_elsewhere(rel) {
            return Err(format!("refusing to write {rel}: owned elsewhere"));
        }
        let p = out.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        std::fs::write(&p, &o.files[rel]).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    for rel in &d.removed {
        let p = out.join(rel);
        std::fs::remove_file(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(())
}

/// Forbidden words in the produced tree (and the tool's own folders on disk): (class, file, line, text).
pub fn scan(files: &BTreeMap<String, Vec<u8>>, extra_roots: &[PathBuf], base: &Path) -> Vec<(String, String, usize, String)> {
    let mut all: Vec<(String, Vec<u8>)> = files.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    for r in extra_roots {
        let mut stack = vec![r.clone()];
        while let Some(d) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&d) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                let name = p.file_name().and_then(|x| x.to_str()).unwrap_or("");
                if p.is_dir() {
                    if name != "target" {
                        stack.push(p);
                    }
                } else if let Ok(b) = std::fs::read(&p) {
                    let rel = p.strip_prefix(base).unwrap_or(&p).to_string_lossy().replace('\\', "/");
                    all.push((rel, b));
                }
            }
        }
    }
    let mut hits = Vec::new();
    let words = h::forbidden();
    for (rel, data) in &all {
        let text = String::from_utf8_lossy(data);
        let lower_path = rel.to_lowercase();
        for (class, w, ci) in &words {
            let wl = w.to_lowercase();
            if *ci && lower_path.contains(&wl) {
                hits.push((class.to_string(), rel.clone(), 0, "(file name)".into()));
            }
        }
        for (n, line) in text.lines().enumerate() {
            let low = line.to_lowercase();
            for (class, w, ci) in &words {
                let hit = if *ci {
                    low.contains(&w.to_lowercase())
                } else {
                    // the abbreviation counts as a word only (not inside identifiers such as SPIR-V opcode names)
                    let b = line.as_bytes();
                    let mut f = 0;
                    let mut any = false;
                    while let Some(p) = line[f..].find(w.as_str()).map(|x| x + f) {
                        let l = p == 0 || !b[p - 1].is_ascii_alphanumeric();
                        let e = p + w.len();
                        let r = e >= b.len() || !b[e].is_ascii_alphabetic();
                        if l && r {
                            any = true;
                            break;
                        }
                        f = p + 1;
                    }
                    any
                };
                if hit {
                    let snippet: String = line.chars().take(160).collect();
                    hits.push((class.to_string(), rel.clone(), n + 1, snippet));
                }
            }
        }
    }
    hits
}

/// The report text (summary) and tables written to the report folder.
pub fn report(o: &Outcome, d: &Diff, hits: &[(String, String, usize, String)], dir: &Path, dry: bool) -> Result<String, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut s = String::new();
    let _ = writeln!(s, "pl6 migrate {}", if dry { "--dry-run" } else { "(written)" });
    for r in &o.revs {
        let _ = writeln!(s, "  source {r}");
    }
    let _ = writeln!(s, "files produced: {}  (added {}, changed {}, unchanged {}, removed {})", o.files.len(), d.added.len(), d.changed.len(), d.same, d.removed.len());
    let _ = writeln!(s, "excluded:");
    for (k, v) in &o.excluded {
        let _ = writeln!(s, "  {v:6}  {k}");
    }
    let _ = writeln!(s, "replacements by class ({} total):", o.tally.total());
    for (k, v) in &o.tally.counts {
        let _ = writeln!(s, "  {v:7}  {k}");
    }
    let calls: usize = o.env_calls.values().flat_map(|v| v.iter().map(|c| c.1)).sum();
    let mut by_fn: BTreeMap<&str, usize> = BTreeMap::new();
    for v in o.env_calls.values() {
        for (f, n) in v {
            *by_fn.entry(f.as_str()).or_default() += n;
        }
    }
    let _ = writeln!(s, "env reads moved to the read point: {calls} in {} files", o.env_calls.len());
    for (f, n) in &by_fn {
        let _ = writeln!(s, "  {n:6}  {f}");
    }
    let new = o.registry.values().filter(|x| !x.in_catalogue).count();
    let dead: Vec<&registry::Switch> = o.registry.values().filter(|x| x.status == "ölü aday").collect();
    let removed = o.catalogue.keys().filter(|k| !o.registry.contains_key(*k)).count();
    let _ = writeln!(s, "switch registry: {} switches ({} in the 2026-11-28 catalogue, {} new since), {} catalogue entries no longer read by the migrated code, {} dead candidates (review list)", o.registry.len(), o.registry.len() - new, new, removed, dead.len());
    let tb: usize = o.tl_before.values().sum();
    let ta: usize = o.tl_after.values().sum();
    let _ = writeln!(s, "thread_local / __declspec(thread) in code: before {tb}, after {ta} ({})", if tb == ta { "unchanged" } else { "CHANGED" });
    let py = o.files.keys().filter(|k| k.ends_with(".py")).count();
    let _ = writeln!(s, "python files in the output: {py}");
    let mut by_class: BTreeMap<&str, usize> = BTreeMap::new();
    for h in hits {
        *by_class.entry(h.0.as_str()).or_default() += 1;
    }
    let _ = writeln!(s, "forbidden words left: {}", hits.len());
    for (k, v) in &by_class {
        let _ = writeln!(s, "  {v:6}  {k}");
    }
    let _ = writeln!(s, "needs a human decision / not mechanical: {}", o.manual.len());
    for m in &o.manual {
        let _ = writeln!(s, "  - {m}");
    }
    for n in &o.notes {
        let _ = writeln!(s, "  note: {n}");
    }
    std::fs::write(dir.join("summary.txt"), &s).map_err(|e| e.to_string())?;

    let mut t = String::from("class\told\tnew\tcount\n");
    for (class, m) in &o.tally.pairs {
        for ((a, b), n) in m {
            let _ = writeln!(t, "{class}\t{a}\t{b}\t{n}");
        }
    }
    std::fs::write(dir.join("rename_map.tsv"), t).map_err(|e| e.to_string())?;
    let mut t = String::from("file\tclass\tcount\n");
    for (f, tl) in &o.per_file {
        for (c, n) in &tl.counts {
            let _ = writeln!(t, "{f}\t{c}\t{n}");
        }
    }
    std::fs::write(dir.join("changes_by_file.tsv"), t).map_err(|e| e.to_string())?;
    let mut t = String::from("file\tfunction\tcount\n");
    for (f, v) in &o.env_calls {
        for (fun, n) in v {
            let _ = writeln!(t, "{f}\t{fun}\t{n}");
        }
    }
    std::fs::write(dir.join("env_reads.tsv"), t).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("switch_census.tsv"), registry::census_tsv(&o.registry, &o.catalogue)).map_err(|e| e.to_string())?;
    let mut t = String::from("name\told\tsites\tarea\tkind\tfirst_site\tdescription\n");
    for x in dead {
        let _ = writeln!(t, "{}\t{}\t{}\t{}\t{}\t{}\t{}", x.name, x.old.iter().cloned().collect::<Vec<_>>().join(","), x.sites.len(), x.area, x.kind, x.sites.first().cloned().unwrap_or_default(), x.desc);
    }
    std::fs::write(dir.join("dead_candidates.tsv"), t).map_err(|e| e.to_string())?;
    let mut t = String::from("class\tfile\tline\ttext\n");
    for (c, f, l, x) in hits {
        let _ = writeln!(t, "{c}\t{f}\t{l}\t{x}");
    }
    std::fs::write(dir.join("forbidden_left.tsv"), t).map_err(|e| e.to_string())?;
    let mut t = String::from("file\tbefore\tafter\n");
    let keys: BTreeSet<&String> = o.tl_before.keys().chain(o.tl_after.keys()).collect();
    for k in keys {
        let _ = writeln!(t, "{k}\t{}\t{}", o.tl_before.get(k).unwrap_or(&0), o.tl_after.get(k).unwrap_or(&0));
    }
    std::fs::write(dir.join("thread_local.tsv"), t).map_err(|e| e.to_string())?;
    let mut t = String::new();
    for x in d.added.iter().map(|x| format!("A {x}")).chain(d.changed.iter().map(|x| format!("M {x}"))).chain(d.removed.iter().map(|x| format!("D {x}"))) {
        let _ = writeln!(t, "{x}");
    }
    std::fs::write(dir.join("diff.txt"), t).map_err(|e| e.to_string())?;
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn globs() {
        assert!(glob("**/*.py", "tools/a/b.py"));
        assert!(glob("**/*.py", "x.py"));
        assert!(glob("docs/i18n/**", "docs/i18n/tr/quickstart.md"));
        assert!(!glob("docs/i18n/**", "docs/design.md"));
        assert!(glob("runtime/test/shaders/*.py", "runtime/test/shaders/build.py"));
    }
    #[test]
    fn ownership() {
        assert!(owned_elsewhere("tools/pl6/src/main.rs"));
        assert!(owned_elsewhere("scripts/build.ps1"));
        assert!(owned_elsewhere("runtime/build_pc/x.obj"));
        assert!(owned_elsewhere("translator/target/x"));
        assert!(!owned_elsewhere("runtime/loader/main.cpp"));
        assert!(!owned_elsewhere("translator/crates/pl6-env/build.rs"));
        assert!(!owned_elsewhere("translator/tools/csreplay/build.cmd"));
    }
    #[test]
    fn include_paths() {
        assert_eq!(rel_include("runtime/loader/main.cpp"), "../pl6_env.h");
        assert_eq!(rel_include("runtime/test/fixtures/a.cpp"), "../../pl6_env.h");
        assert_eq!(rel_include("runtime/x.cpp"), "pl6_env.h");
    }
    #[test]
    fn cargo_edits() {
        let ws = "[workspace]\nmembers = [\n    \"crates/a\",\n]\n\n[workspace.dependencies]\na = { path = \"crates/a\" }\n";
        let p = patch_workspace(ws).unwrap();
        assert!(p.contains("    \"crates/a\",\n    \"crates/pl6-env\",\n]"));
        assert!(p.contains("[workspace.dependencies]\npl6-env = { path = \"crates/pl6-env\" }\n"));
        assert_eq!(patch_workspace(&p).unwrap(), p);
        let c = add_cargo_dep("[package]\nname = \"x\"\n\n[dependencies]\nanyhow.workspace = true\n", "pl6-env.workspace = true");
        assert!(c.contains("[dependencies]\npl6-env.workspace = true\nanyhow"));
    }
}
