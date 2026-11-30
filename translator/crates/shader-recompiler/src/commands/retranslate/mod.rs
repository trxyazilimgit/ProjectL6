//! `retranslate`: translate the whole program set (or a selection) again in one process, find what differs from
//! an installed tree, and install only that (or revert it). Replaces the Python driver (`build_v3.py --only`,
//! `install_s.py`, `revert_s.py`, `revert_v2w.py`).
//!
//! Per program the outcome is the one `build_v3.py` reaches with the same translator: the reference tree's index
//! names the program; its candidate roots under `work\` are tried in order (the folder's preferred roots first);
//! a candidate is accepted when the translator (`translate --wave64-emulate`, the same per-program options and
//! `RC_*` environment) writes it, spirv-val passes and its identity field equals the reference entry's. A program
//! no candidate yields is a *fallback* (the installed module stays).
//!
//! What is faster, with the same outcome:
//! - one process, one work-stealing pool over all cores, largest programs first, a memory budget
//!   ([`sched`]) instead of 150-name chunk processes 3 at a time;
//! - every root is listed once (not once per chunk);
//! - a candidate whose identity field is known to differ (the fssm/fspx code hash or the listing's hash, read
//!   before translating) or whose inputs are byte-identical to a candidate that already failed is not translated
//!   again (the outcome would be the same), and no round waits for the slowest chunk of the round before;
//! - modules are compared in memory with the installed tree (size, then a hash cached in a manifest); only the
//!   ones that differ are validated with spirv-val (an installed module was validated when it was installed) and
//!   written.

mod manifest;
mod programs;
mod progress;
mod pyjson;
mod sched;
mod tree;

use crate::commands::translate::{locate_spirv_val, process, validate, Outcome};
use anyhow::{bail, Context, Result};
use manifest::{Cmp, Manifest};
use programs::{sub_label, Prefilter, Program, Root, Selection};
use rdna2_spirv::meta::sha256_hex;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Stack of a translation thread: deep programs must not overflow (a stack overflow ends the whole process).
const STACK: usize = 256 << 20;

/// The memory estimate of one program: a base plus this many MB per MB of listing (calibrated on the largest
/// programs, see the notes).
const EST_BASE_MB: u64 = 40;
const EST_MB_PER_LISTING_MB: u64 = 150;

/// `retranslate`'s flags.
#[derive(clap::Args, Debug)]
pub struct Args {
    /// The data root. Only the staged roots come from it (<top>\work, when --work is not given); the environment
    /// is not read (PROJECTL6_TOP names the repository, for the panel); the shader trees have no built-in names. scripts\retranslate.ps1 passes --work, --reference and
    /// --installed from local\paths.psd1.
    #[arg(long)]
    pub top: Option<PathBuf>,
    /// The staged roots (default: <top>\work). Read only.
    #[arg(long)]
    pub work: Option<PathBuf>,
    /// The reference tree's spirv folder: its indexes name the programs and their identity. Required. Read only;
    /// revert links back to it.
    #[arg(long)]
    pub reference: Option<PathBuf>,
    /// The installed tree (holding spirv\) to compare with and install into. Required.
    #[arg(long)]
    pub installed: Option<PathBuf>,
    /// Report what would change; write nothing in the installed tree (the default mode).
    #[arg(long)]
    pub dry_run: bool,
    /// Write the changed modules into the installed tree, update its index.json files and append to its CHANGED
    /// list.
    #[arg(long, conflicts_with = "dry_run")]
    pub install: bool,
    /// Revert the CHANGED list's live rows named in this file (`sub/name` lines), or `all`; translates nothing.
    #[arg(long, conflicts_with_all = ["install", "dry_run"])]
    pub revert: Option<String>,
    /// Only programs whose key (`sub/name`, or `name` in the root index) matches: a glob (`*`, `?`) or
    /// `re:<regex>`. Repeatable (any).
    #[arg(long)]
    pub only: Vec<String>,
    /// Only the programs of these files (`sub/name` or `name` lines, `#` comments). Repeatable.
    #[arg(long)]
    pub list: Vec<PathBuf>,
    /// Only these stages (ps, vs, cs, ms, gs, ...).
    #[arg(long, value_delimiter = ',')]
    pub stage: Vec<String>,
    /// Only these folders (root, libgfx, lib, bvh, fspx, exe).
    #[arg(long, value_delimiter = ',')]
    pub sub: Vec<String>,
    /// Prefilter: only programs whose machine code has one of these mnemonics (prefix match, e.g. v_readlane).
    #[arg(long, value_delimiter = ',')]
    pub has_op: Vec<String>,
    /// Prefilter: only programs matching one of these patterns (`a+b`: both); `--has-pattern help` lists them.
    #[arg(long, value_delimiter = ',')]
    pub has_pattern: Vec<String>,
    /// Stop after the selection and the prefilter (with --changed-list: write the selection there).
    #[arg(long)]
    pub select_only: bool,
    /// At most this many programs (after the selection; for tests).
    #[arg(long)]
    pub limit: Option<usize>,
    /// Worker threads (default: every logical core).
    #[arg(long)]
    pub jobs: Option<usize>,
    /// Memory budget for the translations running at once, in MB.
    #[arg(long, default_value_t = 6144)]
    pub mem_budget_mb: u64,
    /// A translation taking longer is stopped (then retried once, alone, at the end); 0: no limit.
    #[arg(long, default_value_t = 1800)]
    pub timeout: u64,
    /// As `translate --wave64-lane-local`.
    #[arg(long, value_parser = ["off", "ordered", "racefree"])]
    pub wave64_lane_local: Option<String>,
    /// As `translate --wave64-lane-local-list`.
    #[arg(long)]
    pub wave64_lane_local_list: Option<PathBuf>,
    /// spirv-val executable (default: PATH, then the newest C:\VulkanSDK\*\Bin).
    #[arg(long)]
    pub spirv_val: Option<PathBuf>,
    /// Do not validate changed modules.
    #[arg(long)]
    pub no_validate: bool,
    /// Validate every module, also those equal to the installed one.
    #[arg(long)]
    pub validate_all: bool,
    /// The manifest of the installed tree (default: <installed>\pl6_manifest.tsv).
    #[arg(long)]
    pub manifest: Option<PathBuf>,
    /// Keep the manifest in memory only.
    #[arg(long)]
    pub no_manifest: bool,
    /// Programs never translated or installed, besides <installed>\EXCLUDE.txt. Repeatable.
    #[arg(long)]
    pub exclude: Vec<PathBuf>,
    /// Ignore <installed>\EXCLUDE.txt.
    #[arg(long)]
    pub no_default_exclude: bool,
    /// The CHANGED list (default: <installed>\CHANGED_S.txt, the one install_s.py / revert_s.py use).
    #[arg(long)]
    pub changed_file: Option<PathBuf>,
    /// The backup folder (default: <installed>\_S_backup).
    #[arg(long)]
    pub backup_dir: Option<PathBuf>,
    /// The note column of the CHANGED rows.
    #[arg(long, default_value = "")]
    pub note: String,
    /// Write the changed programs' keys here (one per line: a --list for a later run).
    #[arg(long)]
    pub changed_list: Option<PathBuf>,
    /// Also write each changed module to <out>\<sub>\<name>.spv and their entries to <out>\changed.json.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// The machine-readable report (default: retranslate_report.json in the current folder).
    #[arg(long)]
    pub report: Option<PathBuf>,
    /// Scratch folder for spirv-val inputs (default: the system temp folder).
    #[arg(long)]
    pub tmp: Option<PathBuf>,
    /// Source containers for staged pipeline-library programs whose root has no <name>.dxbc, by stage digest
    /// (stage_shader_dump.py --carve): a carve folder with index.json or a folder of loose *.dxbc; relative to
    /// --work. Repeatable. Without it no carve container is used.
    #[arg(long)]
    pub carve: Vec<PathBuf>,
    /// Also print one JSON progress object a line on stdout (at most every 500 ms and at the end; see
    /// `progress`). The other output is unchanged.
    #[arg(long)]
    pub progress_json: bool,
    /// Where the progress file goes (default: `%LOCALAPPDATA%/ProjectL6/retranslate/<pid>.json`; see `progress`).
    #[arg(long)]
    pub progress_file: Option<PathBuf>,
    /// Write no progress file.
    #[arg(long, conflicts_with = "progress_file")]
    pub no_progress_file: bool,
    /// PL6 witness sidecars only: write <dir>\<sub>\<name>.sites.txt (the installed layout: root programs in <dir>
    /// itself) for every selected program from its listing, translate nothing and install nothing (every program
    /// is reported unchanged). The runtime reads them from PROJECTL6_WITNESS_SITES_DIR (or next to the modules).
    #[arg(long, conflicts_with_all = ["install", "out"])]
    pub sites_only: Option<PathBuf>,
    /// PL6 (Q3) index fields only: with --install, set these fields (comma list, e.g. `memory_writes`) of the
    /// installed index entries from the new translation and touch nothing else: a program whose new module is not
    /// byte-identical to the installed one is reported as a fallback ("entry-only: module differs") and left alone;
    /// no module is written, backed up or listed in CHANGED. Other entry differences are ignored.
    #[arg(long, value_delimiter = ',', conflicts_with_all = ["sites_only", "out"])]
    pub entry_only: Vec<String>,
}

/// The outcome of one program.
enum Verdict {
    Unchanged {
        root: usize,
    },
    Changed {
        root: usize,
        kind: &'static str,
        old_bytes: u64,
        new_bytes: u64,
        entry: Map<String, Value>,
        staged: Option<PathBuf>,
    },
    Fallback {
        reasons: Vec<String>,
    },
    Excluded,
}

enum Step {
    Done(Verdict),
    /// Timed out at candidate `at` under load: retried alone at the end.
    Timeout { at: usize, reasons: Vec<String> },
}

enum Attempt {
    Ok { spv: Vec<u8>, entry: Map<String, Value> },
    Failed(String),
    Timeout,
}

struct Ctx<'a> {
    roots: &'a [Root],
    installed_spirv: PathBuf,
    installed: HashMap<String, Map<String, Value>>,
    manifest: Manifest,
    spirv_val: Option<PathBuf>,
    validate_all: bool,
    timeout: Option<Duration>,
    stage_dir: Option<PathBuf>,
    out: Option<PathBuf>,
    sites_only: Option<PathBuf>,
    /// --entry-only fields (empty: off).
    entry_only: Vec<String>,
    val_dir: PathBuf,
    val_seq: AtomicUsize,
    mispredict: AtomicUsize,
    skipped_identity: AtomicUsize,
    skipped_same_inputs: AtomicUsize,
    translations: AtomicUsize,
    validations: AtomicUsize,
}

fn short(e: &str) -> String {
    let l = e.lines().next().unwrap_or_default();
    l.chars().take(160).collect()
}

fn translate_one(ctx: &Ctx, root: &Root, data: Arc<programs::RootData>, name: &str, ticket: Option<Arc<sched::Ticket>>) -> Attempt {
    ctx.translations.fetch_add(1, Relaxed);
    let (tx, rx) = std::sync::mpsc::channel();
    let (path, name) = (root.path.clone(), name.to_string());
    let spawned = std::thread::Builder::new()
        .name(format!("pl6-{name}"))
        .stack_size(STACK)
        .spawn(move || {
            let _hold = ticket;
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let job = data.jobs.get(&name).expect("checked");
                process(&path, job, &data.stages, true, None)
            }));
            let a = match r {
                Err(_) => Attempt::Failed("panic outside the translator".into()),
                Ok(Err(e)) => Attempt::Failed(format!("{e:#}")),
                Ok(Ok(Outcome::NoCode)) => Attempt::Failed("no code range".into()),
                Ok(Ok(Outcome::Refused(e))) => Attempt::Failed(e),
                Ok(Ok(Outcome::Translated { spv, entry, .. })) => Attempt::Ok { spv, entry },
            };
            let _ = tx.send(a);
        });
    if let Err(e) = spawned {
        return Attempt::Failed(format!("cannot start a thread: {e}"));
    }
    match ctx.timeout {
        None => rx.recv().unwrap_or(Attempt::Failed("translation thread lost".into())),
        Some(t) => match rx.recv_timeout(t) {
            Ok(a) => a,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Attempt::Timeout,
            Err(_) => Attempt::Failed("translation thread lost".into()),
        },
    }
}

fn write_file(path: &Path, data: &[u8]) -> Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    std::fs::write(path, data).with_context(|| format!("writing {}", path.display()))
}

/// Runs program `p` from candidate `from`; with `alone` a timeout counts as a refusal (the retry).
fn run_program(ctx: &Ctx, p: &Program, from: usize, alone: bool, ticket: Option<Arc<sched::Ticket>>) -> Result<Step> {
    let mut reasons = Vec::new();
    let mut failed: Vec<String> = Vec::new();
    for ci in from..p.cands.len() {
        let root = &ctx.roots[p.cands[ci]];
        let rel = &root.rel;
        let data = match root.data() {
            Ok(d) => d,
            Err(e) => {
                reasons.push(format!("{rel}: root unreadable ({})", short(&e)));
                continue;
            }
        };
        if !data.jobs.contains_key(&p.name) {
            reasons.push(format!("{rel}: refused or invalid (not a program of this root)"));
            continue;
        }
        let mut listing: Option<Option<String>> = None;
        let mut get_listing = || -> Option<String> {
            listing.get_or_insert_with(|| data.listing(&p.name).ok().flatten()).clone()
        };
        if let Some((f, want)) = &p.identity {
            let l = if f == "src_sha256" { get_listing() } else { None };
            if let Ok(got) = programs::predict_identity(&root.path, &p.name, f, l.as_deref()) {
                if got.map(Value::String).as_ref() != Some(want) {
                    ctx.skipped_identity.fetch_add(1, Relaxed);
                    reasons.push(format!("{rel}: other source ({f})"));
                    continue;
                }
            }
        }
        // --sites-only: the witness sidecar from this root's listing, no translation.
        if let Some(d) = &ctx.sites_only {
            if let Some(l) = get_listing() {
                let t = rdna2_spirv::gen::witness_sites_text(&p.name, &l);
                write_file(&d.join(&p.sub).join(format!("{}.sites.txt", p.name)), t.as_bytes())?;
                return Ok(Step::Done(Verdict::Unchanged { root: ci }));
            }
            reasons.push(format!("{rel}: no listing for the sites"));
            continue;
        }
        let stage = data.stages.stage_of(&p.name);
        let mut digest = None;
        if !failed.is_empty() {
            let d = programs::input_digest(&root.path, &p.name, &stage, get_listing().as_deref());
            if failed.contains(&d) {
                ctx.skipped_same_inputs.fetch_add(1, Relaxed);
                reasons.push(format!("{rel}: refused or invalid (inputs identical to a root that failed)"));
                continue;
            }
            digest = Some(d);
        }
        let mut fail = |why: String, reasons: &mut Vec<String>, get_listing: &mut dyn FnMut() -> Option<String>| {
            reasons.push(format!("{rel}: refused or invalid ({})", short(&why)));
            failed.push(digest.clone().unwrap_or_else(|| {
                programs::input_digest(&root.path, &p.name, &stage, get_listing().as_deref())
            }));
        };
        match translate_one(ctx, root, Arc::clone(&data), &p.name, ticket.clone()) {
            Attempt::Timeout if alone => {
                reasons.push(format!("{rel}: timeout ({}s, alone)", ctx.timeout.unwrap_or_default().as_secs()));
            }
            Attempt::Timeout => return Ok(Step::Timeout { at: ci, reasons }),
            Attempt::Failed(e) => fail(e, &mut reasons, &mut get_listing),
            Attempt::Ok { spv, entry } => {
                if let Some((f, want)) = &p.identity {
                    if entry.get(f) != Some(want) {
                        ctx.mispredict.fetch_add(1, Relaxed);
                        reasons.push(format!("{rel}: other source ({f})"));
                        continue;
                    }
                }
                let Value::Object(entry) = pyjson::sorted(&Value::Object(entry)) else { unreachable!() };
                let sha = sha256_hex(&spv);
                let dst = ctx.installed_spirv.join(&p.sub).join(format!("{}.spv", p.name));
                let cmp = ctx.manifest.compare(&p.key, &dst, &spv, &sha);
                let inst = ctx.installed.get(&p.sub).and_then(|m| m.get(&p.name));
                let entry_same = inst.and_then(Value::as_object) == Some(&entry);
                if !ctx.entry_only.is_empty() {
                    // PL6 (Q3) --entry-only: the installed module's bytes themselves, not the manifest's word.
                    let same = std::fs::read(&dst).is_ok_and(|d| d == spv);
                    let Some(old) = inst.and_then(Value::as_object).filter(|_| same) else {
                        reasons.push(format!("{rel}: entry-only: module differs from the installed one (not touched)"));
                        return Ok(Step::Done(Verdict::Fallback { reasons }));
                    };
                    let mut merged = old.clone();
                    for f in &ctx.entry_only {
                        match entry.get(f) {
                            Some(v) => merged.insert(f.clone(), v.clone()),
                            None => merged.remove(f),
                        };
                    }
                    let Value::Object(merged) = pyjson::sorted(&Value::Object(merged)) else { unreachable!() };
                    if &merged == old {
                        return Ok(Step::Done(Verdict::Unchanged { root: ci }));
                    }
                    return Ok(Step::Done(Verdict::Changed {
                        root: ci,
                        kind: "entry",
                        old_bytes: spv.len() as u64,
                        new_bytes: spv.len() as u64,
                        entry: merged,
                        staged: None,
                    }));
                }
                if cmp != Cmp::Same || ctx.validate_all {
                    if let Some(sv) = &ctx.spirv_val {
                        ctx.validations.fetch_add(1, Relaxed);
                        let f = ctx.val_dir.join(format!("v{}.spv", ctx.val_seq.fetch_add(1, Relaxed)));
                        write_file(&f, &spv)?;
                        let verdict = validate(sv, &f);
                        let _ = std::fs::remove_file(&f);
                        if let Err(e) = verdict {
                            fail(format!("spirv-val: {e}"), &mut reasons, &mut get_listing);
                            continue;
                        }
                    }
                }
                if cmp == Cmp::Same && entry_same {
                    return Ok(Step::Done(Verdict::Unchanged { root: ci }));
                }
                let kind = match (cmp, entry_same) {
                    (Cmp::Missing, _) => "new",
                    (Cmp::Same, _) => "entry",
                    (_, true) => "spv",
                    (_, false) => "spv+entry",
                };
                let file = format!("{}.spv", p.name);
                let mut staged = None;
                if let Some(d) = &ctx.stage_dir {
                    let f = d.join(sub_label(&p.sub)).join(&file);
                    write_file(&f, &spv)?;
                    staged = Some(f);
                }
                if let Some(d) = &ctx.out {
                    write_file(&d.join(sub_label(&p.sub)).join(&file), &spv)?;
                    // PL6 witness: the module's sites (pc, base register, where the base came from) next to it.
                    if rdna2_spirv::assemble::witness_on() {
                        if let Some(l) = get_listing() {
                            let t = rdna2_spirv::gen::witness_sites_text(&p.name, &l);
                            write_file(&d.join(sub_label(&p.sub)).join(format!("{}.sites.txt", p.name)), t.as_bytes())?;
                        }
                    }
                }
                return Ok(Step::Done(Verdict::Changed {
                    root: ci,
                    kind,
                    old_bytes: std::fs::metadata(&dst).map_or(0, |m| m.len()),
                    new_bytes: spv.len() as u64,
                    entry,
                    staged,
                }));
            }
        }
    }
    if p.cands.is_empty() {
        reasons.push("no listing in any root under work".into());
    }
    Ok(Step::Done(Verdict::Fallback { reasons }))
}

/// This process's peak working set in MB.
fn peak_rss_mb() -> Option<u64> {
    if cfg!(windows) {
        let out = std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                &format!("(Get-Process -Id {}).PeakWorkingSet64", std::process::id()),
            ])
            .output()
            .ok()?;
        String::from_utf8_lossy(&out.stdout).trim().parse::<u64>().ok().map(|b| b >> 20)
    } else {
        let s = std::fs::read_to_string("/proc/self/status").ok()?;
        let l = s.lines().find(|l| l.starts_with("VmHWM:"))?;
        l.split_whitespace().nth(1)?.parse::<u64>().ok().map(|k| k >> 10)
    }
}

/// Runs the command.
pub fn main(a: Args) -> Result<()> {
    let t0 = Instant::now();
    if a.has_pattern.iter().any(|p| p == "help") {
        for (n, d) in programs::PATTERNS {
            println!("  {n:12} {d}");
        }
        return Ok(());
    }
    let top = a.top.clone();
    let work = a
        .work
        .clone()
        .or_else(|| top.as_ref().map(|t| t.join("work")))
        .context("--work (or --top, whose work\\ folder is used) is needed")?;
    rdna2_spirv::inputs::set_carve_folders(a.carve.iter().map(|c| work.join(c)).collect());
    let required = |v: &Option<PathBuf>, flag: &str, what: &str| -> Result<PathBuf> {
        v.clone().with_context(|| format!("{flag} is needed ({what}); scripts\\retranslate.ps1 takes it from local\\paths.psd1"))
    };
    let reference = required(&a.reference, "--reference", "the reference tree's spirv folder")?;
    let installed = required(&a.installed, "--installed", "the installed shader tree, holding spirv\\")?;
    let installed_spirv = installed.join("spirv");
    let layout = tree::Layout {
        reference: reference.clone(),
        spirv: installed_spirv.clone(),
        backup: a.backup_dir.clone().unwrap_or_else(|| installed.join("_S_backup")),
        changed: a.changed_file.clone().unwrap_or_else(|| installed.join("CHANGED_S.txt")),
    };
    let manifest_path = (!a.no_manifest).then(|| a.manifest.clone().unwrap_or_else(|| installed.join("pl6_manifest.tsv")));

    if let Some(r) = &a.revert {
        let keys = if r == "all" {
            None
        } else {
            let text = std::fs::read_to_string(r).with_context(|| format!("reading {r}"))?;
            Some(
                text.lines()
                    .filter_map(programs::list_line).map(String::from)
                    .filter(|l| !l.is_empty())
                    .collect::<HashSet<String>>(),
            )
        };
        let done = tree::revert(&layout, keys.as_ref())?;
        let m = Manifest::load(manifest_path.as_deref());
        for k in &done {
            m.forget(k);
        }
        m.save()?;
        println!("reverted {} programs ({:.1}s)", done.len(), t0.elapsed().as_secs_f64());
        return Ok(());
    }

    if let Some(mode) = &a.wave64_lane_local {
        std::env::set_var("RC_W64_LANE_LOCAL", mode);
    }
    if let Some(list) = &a.wave64_lane_local_list {
        std::env::set_var("RC_W64_LANE_LOCAL_LIST", list);
    }
    let progress_file = if a.no_progress_file { None } else { a.progress_file.clone().or_else(progress::default_file) };
    let run_facts = {
        let mode = if a.sites_only.is_some() {
            "sites-only"
        } else if a.select_only {
            "select-only"
        } else if a.install && !a.entry_only.is_empty() {
            "entry-only"
        } else if a.install {
            "install"
        } else {
            "dry-run"
        };
        let lists: Vec<_> = a.list.iter().map(|p| json!({"path": p, "programs": progress::list_programs(p)})).collect();
        let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        json!({"pid": std::process::id(), "started_unix_s": started, "mode": mode, "lists": lists,
               "only": a.only, "jobs": a.jobs, "note": a.note, "report": a.report, "installed": a.installed, "top": a.top,
               "args": std::env::args().collect::<Vec<_>>()})
    };
    let prog = progress::Progress::start(a.progress_json, t0, progress_file, run_facts);
    let _progress_guard = progress::Guard(std::sync::Arc::clone(&prog));
    prog.phase("enumerate", 0);
    let jobs = a
        .jobs
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()))
        .max(1);

    // The program set.
    let (enumerated, inst_read) = std::thread::scope(|sc| {
        let hs: Vec<_> = programs::SUBS
            .iter()
            .map(|s| {
                let p = installed_spirv.join(s).join("index.json");
                sc.spawn(move || p.is_file().then(|| programs::read_index(&p).map(|m| (s.to_string(), m))))
            })
            .collect();
        let e = programs::enumerate(&work, &reference);
        (e, hs.into_iter().map(|h| h.join().expect("index reader")).collect::<Vec<_>>())
    });
    let (roots, progs) = enumerated?;
    let mut installed_idx = HashMap::new();
    for r in inst_read.into_iter().flatten() {
        let (s, m) = r?;
        installed_idx.insert(s, m);
    }
    let t_enum = t0.elapsed();
    prog.set(progs.len(), progs.len());

    // Selection.
    let mut sel = Selection {
        only: a.only.iter().map(|s| programs::Pattern::parse(s)).collect::<Result<_>>()?,
        stages: a.stage.clone(),
        subs: a.sub.clone(),
        ..Selection::default()
    };
    if !a.list.is_empty() {
        let mut l = programs::KeyList::default();
        for f in &a.list {
            l.add(&std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?);
        }
        sel.list = Some(l);
    }
    let mut excl = programs::KeyList::default();
    let default_ex = installed.join("EXCLUDE.txt");
    if !a.no_default_exclude && default_ex.is_file() {
        excl.add(&std::fs::read_to_string(&default_ex)?);
    }
    for f in &a.exclude {
        excl.add(&std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?);
    }
    let mut selected: Vec<usize> = (0..progs.len()).filter(|&i| sel.selects(&progs[i])).collect();
    let pf = Prefilter::new(&a.has_op, &a.has_pattern)?;
    let mut prefilter_report = Value::Null;
    if pf.active() {
        let tp = Instant::now();
        let before = selected.len();
        prog.phase("prefilter", before);
        let keep: Vec<AtomicBool> = selected.iter().map(|_| AtomicBool::new(true)).collect();
        let next = AtomicUsize::new(0);
        let undecided = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..jobs {
                s.spawn(|| loop {
                    let k = next.fetch_add(1, Relaxed);
                    let Some(&i) = selected.get(k) else { break };
                    let p = &progs[i];
                    prog.finished(Some(&p.key));
                    let inst = installed_idx.get(&p.sub).and_then(|m| m.get(&p.name)).and_then(Value::as_object);
                    let facts = if pf.needs_listing() {
                        match first_listing(&roots, p) {
                            Some(l) => programs::facts(&l),
                            None => {
                                // Nothing to read the code from: keep it (the translation decides).
                                undecided.fetch_add(1, Relaxed);
                                continue;
                            }
                        }
                    } else {
                        programs::Facts::default()
                    };
                    keep[k].store(pf.keeps(&facts, p, inst), Relaxed);
                });
            }
        });
        selected = selected
            .iter()
            .zip(&keep)
            .filter(|(_, k)| k.load(Relaxed))
            .map(|(i, _)| *i)
            .collect();
        let secs = tp.elapsed().as_secs_f64();
        println!(
            "prefilter: {} of {before} programs kept in {secs:.1}s ({} undecided, kept)",
            selected.len(),
            undecided.load(Relaxed)
        );
        prefilter_report = json!({"seconds": secs, "examined": before, "kept": selected.len(),
                                  "undecided_kept": undecided.load(Relaxed)});
    }
    if let Some(n) = a.limit {
        selected.truncate(n);
    }
    println!(
        "{} programs in {} ({} roots), {} selected; enumerated in {:.1}s",
        progs.len(),
        reference.display(),
        roots.len(),
        selected.len(),
        t_enum.as_secs_f64()
    );
    if a.select_only {
        if let Some(f) = &a.changed_list {
            let text: String = selected.iter().map(|&i| format!("{}\n", progs[i].key)).collect();
            std::fs::write(f, text).with_context(|| format!("writing {}", f.display()))?;
        }
        let report = json!({"mode": "select-only", "programs": progs.len(), "selected": selected.len(),
            "prefilter": prefilter_report, "wall_s": t0.elapsed().as_secs_f64(),
            "keys": selected.iter().map(|&i| progs[i].key.clone()).collect::<Vec<_>>()});
        let rp = a.report.clone().unwrap_or_else(|| PathBuf::from("retranslate_report.json"));
        std::fs::write(&rp, serde_json::to_string_pretty(&report)?)?;
        prog.finish(None);
        return Ok(());
    }

    // Translation.
    let spirv_val = if a.no_validate {
        None
    } else {
        Some(locate_spirv_val(a.spirv_val.as_deref()).context("spirv-val not found (--spirv-val, or --no-validate)")?)
    };
    let tmp = a
        .tmp
        .clone()
        .unwrap_or_else(std::env::temp_dir)
        .join(format!("pl6-retranslate-{}", std::process::id()));
    std::fs::create_dir_all(&tmp)?;
    let stage_dir = a.install.then(|| installed.join(format!(".pl6_staging_{}", std::process::id())));
    let ctx = Ctx {
        roots: &roots,
        installed_spirv: installed_spirv.clone(),
        installed: installed_idx,
        manifest: Manifest::load(manifest_path.as_deref()),
        spirv_val,
        validate_all: a.validate_all,
        timeout: (a.timeout > 0).then(|| Duration::from_secs(a.timeout)),
        stage_dir,
        out: a.out.clone(),
        sites_only: a.sites_only.clone(),
        entry_only: a.entry_only.clone(),
        val_dir: tmp.clone(),
        val_seq: 0.into(),
        mispredict: 0.into(),
        skipped_identity: 0.into(),
        skipped_same_inputs: 0.into(),
        translations: 0.into(),
        validations: 0.into(),
    };
    let mut steps: Vec<Option<Step>> = Vec::with_capacity(selected.len());
    let mut work_items = Vec::new();
    for (k, &i) in selected.iter().enumerate() {
        let p = &progs[i];
        if excl.contains(&p.sub, &p.name) {
            steps.push(Some(Step::Done(Verdict::Excluded)));
        } else {
            steps.push(None);
            work_items.push(k);
        }
    }
    // Memory estimates (first candidate's input size), largest first.
    let est: Vec<(usize, u64)> = {
        let v: Vec<AtomicUsize> = work_items.iter().map(|_| AtomicUsize::new(0)).collect();
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..jobs.min(8) {
                s.spawn(|| loop {
                    let j = next.fetch_add(1, Relaxed);
                    let Some(&k) = work_items.get(j) else { break };
                    let p = &progs[selected[k]];
                    let b = p.cands.first().map_or(0, |&r| roots[r].input_bytes(&p.name));
                    v[j].store(b as usize, Relaxed);
                });
            }
        });
        work_items
            .iter()
            .zip(&v)
            .map(|(&k, b)| (k, EST_BASE_MB + (b.load(Relaxed) as u64 * EST_MB_PER_LISTING_MB >> 20)))
            .collect()
    };
    let est_of: HashMap<usize, u64> = est.iter().copied().collect();
    let sch = sched::Sched::new(est.iter().copied(), a.mem_budget_mb, jobs);
    let results: Mutex<Vec<Option<Step>>> = Mutex::new(steps);
    let total = work_items.len();
    let done = AtomicUsize::new(0);
    let changed_n = AtomicUsize::new(0);
    let fallback_n = AtomicUsize::new(0);
    let running: Mutex<Vec<Option<(String, Instant)>>> = Mutex::new(vec![None; jobs]);
    let finished = AtomicBool::new(false);
    let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let tt = Instant::now();
    prog.phase("translate", total);
    println!("translating {total} programs on {jobs} threads, memory budget {} MB", a.mem_budget_mb);
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut last = Instant::now();
            while !finished.load(Relaxed) {
                std::thread::sleep(Duration::from_millis(200));
                if last.elapsed().as_secs() < 15 || finished.load(Relaxed) {
                    continue;
                }
                last = Instant::now();
                let k = done.load(Relaxed);
                let el = tt.elapsed().as_secs_f64();
                let slow: Vec<String> = running
                    .lock()
                    .expect("running")
                    .iter()
                    .flatten()
                    .filter(|(_, t)| t.elapsed().as_secs() >= 60)
                    .map(|(n, t)| format!("{n} ({}s)", t.elapsed().as_secs()))
                    .collect();
                let (waiting, run) = sch.counts();
                println!(
                    "  {k}/{total} ({}%) {el:.0}s {:.1}/s, changed {}, fallback {}, running {run}, waiting {waiting}{}",
                    100 * k / total.max(1),
                    k as f64 / el.max(0.001),
                    changed_n.load(Relaxed),
                    fallback_n.load(Relaxed),
                    if slow.is_empty() { String::new() } else { format!("; slow: {}", slow.join(", ")) }
                );
            }
        });
        let workers: Vec<_> = (0..jobs)
            .map(|w| {
                let (ctx, sch, results, running, done, changed_n, fallback_n, first_err) =
                    (&ctx, &sch, &results, &running, &done, &changed_n, &fallback_n, &first_err);
                let (progs, selected, prog) = (&progs, &selected, &prog);
                s.spawn(move || {
                    while let Some(t) = sch.next() {
                        if first_err.lock().expect("err").is_some() {
                            break;
                        }
                        let k = t.item;
                        let p = &progs[selected[k]];
                        running.lock().expect("running")[w] = Some((p.key.clone(), Instant::now()));
                        let r = run_program(ctx, p, 0, false, Some(Arc::new(t)));
                        running.lock().expect("running")[w] = None;
                        match r {
                            Ok(step) => {
                                match &step {
                                    Step::Done(Verdict::Changed { .. }) => {
                                        changed_n.fetch_add(1, Relaxed);
                                        prog.changed.fetch_add(1, Relaxed);
                                    }
                                    Step::Done(Verdict::Fallback { .. }) => {
                                        fallback_n.fetch_add(1, Relaxed);
                                        prog.fallback.fetch_add(1, Relaxed);
                                    }
                                    Step::Done(Verdict::Unchanged { .. }) => {
                                        prog.unchanged.fetch_add(1, Relaxed);
                                    }
                                    _ => {}
                                }
                                results.lock().expect("results")[k] = Some(step);
                            }
                            Err(e) => {
                                *first_err.lock().expect("err") = Some(e);
                            }
                        }
                        done.fetch_add(1, Relaxed);
                        prog.finished(Some(&p.key));
                    }
                })
            })
            .collect();
        for w in workers {
            let _ = w.join();
        }
        finished.store(true, Relaxed);
    });
    if let Some(e) = first_err.into_inner().expect("err") {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(e);
    }
    let t_pool = tt.elapsed();
    let mut results = results.into_inner().expect("results");

    // One serial retry for the programs that timed out under load.
    let mut retries = Vec::new();
    for k in 0..results.len() {
        if let Some(Step::Timeout { at, reasons }) = &results[k] {
            let (at, mut reasons) = (*at, reasons.clone());
            let p = &progs[selected[k]];
            let rel = roots[p.cands[at]].rel.clone();
            let tr = Instant::now();
            let step = run_program(&ctx, p, at, true, None)?;
            let outcome = match &step {
                Step::Done(Verdict::Fallback { reasons: r }) => {
                    reasons.extend(r.iter().cloned());
                    "fallback"
                }
                Step::Done(Verdict::Changed { .. }) => "changed",
                Step::Done(_) => "unchanged",
                Step::Timeout { .. } => "timeout",
            };
            println!(
                "retry {}: timed out in {rel} after {}s next to other work; alone: {outcome} ({:.0}s)",
                p.key,
                a.timeout,
                tr.elapsed().as_secs_f64()
            );
            retries.push(json!({"key": p.key, "root": rel, "reason": format!("timeout {}s under load", a.timeout),
                                "outcome": outcome, "seconds": tr.elapsed().as_secs_f64()}));
            results[k] = Some(match step {
                Step::Done(Verdict::Fallback { .. }) => Step::Done(Verdict::Fallback { reasons }),
                s => s,
            });
        }
    }

    // Tally.
    let mut groups: BTreeMap<String, [usize; 5]> = BTreeMap::new();
    let (mut n_un, mut n_ch, mut n_fb, mut n_ex) = (0, 0, 0, 0);
    let mut fb_ref_entry = 0;
    let mut changed_rows = Vec::new();
    let mut fallback_rows = Vec::new();
    let mut install_items = Vec::new();
    let mut entry_items: Vec<(String, String, Map<String, Value>)> = Vec::new();
    let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
    let mut roots_used: BTreeMap<String, usize> = BTreeMap::new();
    let mut out_entries: BTreeMap<String, Value> = BTreeMap::new();
    for (k, r) in results.into_iter().enumerate() {
        let p = &progs[selected[k]];
        let g = groups.entry(format!("{}/{}", sub_label(&p.sub), p.stage)).or_default();
        g[0] += 1;
        match r {
            Some(Step::Done(Verdict::Unchanged { root })) => {
                n_un += 1;
                *roots_used.entry(roots[p.cands[root]].rel.clone()).or_default() += 1;
                g[1] += 1;
            }
            Some(Step::Done(Verdict::Changed { root, kind, old_bytes, new_bytes, entry, staged })) => {
                *roots_used.entry(roots[p.cands[root]].rel.clone()).or_default() += 1;
                n_ch += 1;
                g[2] += 1;
                *kinds.entry(kind).or_default() += 1;
                changed_rows.push(json!({"key": p.key, "root": roots[p.cands[root]].rel, "kind": kind,
                    "old_bytes": old_bytes, "new_bytes": new_bytes, "mode": tree::mode(&entry),
                    "wave_reduce": entry.get("wave_reduce"), "scalar_spill_slots": entry.get("scalar_spill_slots"),
                    "lane_mask_gathers": entry.get("lane_mask_gathers"),
                    "mesh_user_data_shift": entry.get("mesh_user_data_shift"),
                    "est_mb": est_of.get(&k)}));
                if ctx.out.is_some() {
                    out_entries.insert(p.key.clone(), Value::Object(entry.clone()));
                }
                if let Some(staged) = staged {
                    install_items.push(tree::Item { sub: p.sub.clone(), name: p.name.clone(), staged, entry });
                } else if !ctx.entry_only.is_empty() {
                    entry_items.push((p.sub.clone(), p.name.clone(), entry));
                }
            }
            Some(Step::Done(Verdict::Fallback { reasons })) => {
                n_fb += 1;
                g[3] += 1;
                let inst = ctx.installed.get(&p.sub).and_then(|m| m.get(&p.name)).and_then(Value::as_object);
                let is_ref = inst == Some(&p.reference);
                fb_ref_entry += is_ref as usize;
                fallback_rows.push(json!({"key": p.key, "installed_entry_is_reference": is_ref,
                                          "reasons": reasons}));
            }
            Some(Step::Done(Verdict::Excluded)) => {
                n_ex += 1;
                g[4] += 1;
            }
            Some(Step::Timeout { .. }) | None => unreachable!("every program has an outcome"),
        }
    }

    // Install.
    let mut installed_rows = 0;
    if a.install && !install_items.is_empty() {
        prog.phase("install", install_items.len());
        let shas: Vec<(String, PathBuf, String)> = install_items
            .iter()
            .map(|it| {
                let sha = std::fs::read(&it.staged).map(|d| sha256_hex(&d)).unwrap_or_default();
                (programs::key_of(&it.sub, &it.name), installed_spirv.join(&it.sub).join(format!("{}.spv", it.name)), sha)
            })
            .collect();
        let rows = tree::install(&layout, install_items, &a.note)?;
        installed_rows = rows.len();
        prog.set(installed_rows, installed_rows);
        for (key, dst, sha) in shas {
            ctx.manifest.record(&key, &dst, &sha);
        }
        println!("installed {installed_rows} modules; CHANGED rows appended to {}", layout.changed.display());
    }
    if a.install && !entry_items.is_empty() {
        let n = tree::install_entries(&layout, entry_items)?;
        println!("entry-only: updated {n} index entries (fields {}); no module written", a.entry_only.join(","));
    }
    if let Some(d) = &ctx.stage_dir {
        let _ = std::fs::remove_dir_all(d);
    }
    let _ = std::fs::remove_dir_all(&tmp);
    if let Some(d) = &ctx.out {
        std::fs::create_dir_all(d)?;
        let m: Map<String, Value> = out_entries.into_iter().collect();
        std::fs::write(d.join("changed.json"), pyjson::dump_file(&Value::Object(m)))?;
    }
    ctx.manifest.save()?;
    if let Some(f) = &a.changed_list {
        let text: String = changed_rows.iter().map(|r| format!("{}\n", r["key"].as_str().unwrap_or(""))).collect();
        std::fs::write(f, text).with_context(|| format!("writing {}", f.display()))?;
    }

    // Report.
    let wall = t0.elapsed().as_secs_f64();
    let peak = peak_rss_mb();
    let (mhits, mreads) = ctx.manifest.stats();
    println!("by folder/stage (selected, unchanged, changed, fallback, excluded):");
    for (g, c) in &groups {
        println!("  {g:14} {:6} {:6} {:6} {:6} {:4}", c[0], c[1], c[2], c[3], c[4]);
    }
    if !kinds.is_empty() {
        println!("changed by kind: {kinds:?}");
    }
    let n = selected.len();
    println!(
        "SUMMARY {}: programs {n}, changed {n_ch}, unchanged {n_un}, failed(fallback) {n_fb}, excluded {n_ex}, \
         retried {}, wall {wall:.1}s (pool {:.1}s), {:.1} programs/s, peak RSS {} MB; {} translations, \
         {} skipped (other source), {} skipped (same inputs as a failed root), {} spirv-val runs, \
         manifest {mhits} cached / {mreads} read",
        if a.install { "install" } else { "dry-run" },
        retries.len(),
        t_pool.as_secs_f64(),
        n as f64 / wall.max(0.001),
        peak.map_or("?".into(), |p| p.to_string()),
        ctx.translations.load(Relaxed),
        ctx.skipped_identity.load(Relaxed),
        ctx.skipped_same_inputs.load(Relaxed),
        ctx.validations.load(Relaxed),
    );
    let report = json!({
        "tool": "shader-recompiler retranslate",
        "version": env!("CARGO_PKG_VERSION"),
        "mode": if a.install { "install" } else { "dry-run" },
        "args": std::env::args().collect::<Vec<_>>(),
        "env": std::env::vars().filter(|(k, _)| k.starts_with("RC_")).collect::<BTreeMap<_, _>>(),
        "work": work, "reference": reference, "installed": installed,
        "jobs": jobs, "mem_budget_mb": a.mem_budget_mb, "peak_reserved_mb": sch.peak_reserved(),
        "programs_total": progs.len(), "selected": n, "prefilter": prefilter_report,
        "unchanged": n_un, "changed": n_ch, "fallback": n_fb, "excluded": n_ex,
        "fallback_installed_entry_is_reference": fb_ref_entry,
        "changed_by_kind": kinds, "roots_used": roots_used, "installed_rows": installed_rows,
        "translations": ctx.translations.load(Relaxed),
        "skipped_other_source": ctx.skipped_identity.load(Relaxed),
        "skipped_same_inputs": ctx.skipped_same_inputs.load(Relaxed),
        "identity_mispredicted": ctx.mispredict.load(Relaxed),
        "spirv_val_runs": ctx.validations.load(Relaxed),
        "manifest": {"path": manifest_path, "cached": mhits, "read": mreads},
        "wall_s": wall, "pool_s": t_pool.as_secs_f64(), "enumerate_s": t_enum.as_secs_f64(),
        "programs_per_s": n as f64 / wall.max(0.001), "peak_rss_mb": peak,
        "groups": groups.iter().map(|(g, c)| (g.clone(), json!({"selected": c[0], "unchanged": c[1],
            "changed": c[2], "fallback": c[3], "excluded": c[4]}))).collect::<Map<String, Value>>(),
        "retries": retries,
        "changed_programs": changed_rows,
        "fallback_programs": fallback_rows,
    });
    let rp = a.report.clone().unwrap_or_else(|| PathBuf::from("retranslate_report.json"));
    std::fs::write(&rp, serde_json::to_string_pretty(&report)?).with_context(|| format!("writing {}", rp.display()))?;
    println!("report: {}", rp.display());
    prog.set(n_un + n_ch + n_fb, n - n_ex);
    prog.finish(peak);
    if ctx.mispredict.load(Relaxed) > 0 {
        bail!("{} identity predictions were wrong (a bug in retranslate's pre-check)", ctx.mispredict.load(Relaxed));
    }
    Ok(())
}

/// The listing of the first candidate whose identity matches (the one translated first).
fn first_listing(roots: &[Root], p: &Program) -> Option<String> {
    for &r in &p.cands {
        let root = &roots[r];
        let Ok(data) = root.data() else { continue };
        if !data.jobs.contains_key(&p.name) {
            continue;
        }
        let Ok(Some(l)) = data.listing(&p.name) else { continue };
        if let Some((f, want)) = &p.identity {
            if let Ok(got) = programs::predict_identity(&root.path, &p.name, f, Some(&l)) {
                if got.map(Value::String).as_ref() != Some(want) {
                    continue;
                }
            }
        }
        return Some(l);
    }
    None
}
