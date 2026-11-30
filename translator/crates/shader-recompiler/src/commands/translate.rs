//! `translate`: the Rust translator over a staged root, in place of `tools/rdna2spirv.py`.
//!
//! Every program of `<root>/fspx/` is decoded in memory with the native decoder (no llvm-mc, no `.s` files),
//! translated, assembled and validated with `spirv-val` when it is found. A valid module is written as
//! `<out>/<name>.spv` and gets an `index.json` entry with the fields the Python translator writes plus the ABI
//! fields ([`rdna2_spirv::abi::fields`]). A program the Rust translator refuses is listed with its reason (a
//! later step can hand those to the Python translator); its stale `.spv` and index entry are removed, as Python
//! does.
//!
//! A root without `fspx/` but with `disasm/<name>.s` listings (an llvm-mc corpus) is read from those listings.

use crate::corpus;
use anyhow::{bail, Context, Result};
use rdna2_spirv::asm::{self, Generator};
use rdna2_spirv::inputs::{Sources, Stages};
use rdna2_spirv::translate::{translate_program, Options as TranslateOptions};
use rdna2_spirv::{abi, meta};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::{Duration, Instant};

/// One program to translate: its name, stage and listing.
pub struct Job {
    /// Program name.
    pub name: String,
    /// Stage from the root's index (or the name's prefix); `cs?` for a program the index lacks.
    pub stage: String,
    /// Where the listing comes from.
    source: JobSource,
}

enum JobSource {
    Staged(corpus::Staged),
    Listing(PathBuf),
}

impl Job {
    /// The listing text, or `None` when the program has no code range.
    fn listing(&self) -> Result<Option<String>> {
        match &self.source {
            JobSource::Staged(s) => s.listing(),
            JobSource::Listing(p) => Ok(Some(
                String::from_utf8_lossy(
                    &std::fs::read(p).with_context(|| format!("reading {}", p.display()))?,
                )
                .into_owned(),
            )),
        }
    }
}

/// The programs of a root, sorted by name: its staged programs, or its `disasm/*.s` listings when it has no
/// `fspx/` folder.
pub fn jobs(root: &Path, stages: &Stages) -> Result<Vec<Job>> {
    if !root.join("fspx").is_dir() && root.join("disasm").is_dir() {
        let mut out = Vec::new();
        for e in std::fs::read_dir(root.join("disasm"))? {
            let p = e?.path();
            if p.extension().is_some_and(|x| x == "s") {
                let name = p
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                out.push(Job {
                    stage: stages.stage_of(&name),
                    name,
                    source: JobSource::Listing(p),
                });
            }
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        return Ok(out);
    }
    Ok(corpus::list(root)?
        .into_iter()
        .map(|s| {
            // The translator reads the stage from the root's index (a program missing there is refused as
            // `stage ?`, as in Python); the label falls back to the staged metadata's.
            let stage = match stages.stage_of(&s.name) {
                st if st == "?" && !s.meta.stage.is_empty() => format!("{}?", s.meta.stage),
                st => st,
            };
            Job {
                name: s.name.clone(),
                stage,
                source: JobSource::Staged(s),
            }
        })
        .collect())
}

/// How one program fared.
#[derive(Debug)]
pub enum Outcome {
    /// Translated and assembled: the module, its assembly text and its index entry.
    Translated {
        /// SPIR-V binary.
        spv: Vec<u8>,
        /// Assembly text.
        asm: String,
        /// Index entry (with the ABI fields).
        entry: Map<String, Value>,
    },
    /// The translator refused it (`Unsupported`), or panicked.
    Refused(String),
    /// No code range in the staged metadata.
    NoCode,
}

/// The `spirv-val` to run: `--spirv-val`, `$PATH`, `%VULKAN_SDK%\Bin`, or the newest `C:\VulkanSDK\*\Bin`.
pub fn locate_spirv_val(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    let exe = if cfg!(windows) {
        "spirv-val.exe"
    } else {
        "spirv-val"
    };
    if let Some(path) = pl6_env::var_os("PATH") {
        for d in std::env::split_paths(&path) {
            if d.join(exe).is_file() {
                return Some(d.join(exe));
            }
        }
    }
    // The SDK the Vulkan installer names (VULKAN_SDK), then its default install folder.
    if let Some(sdk) = pl6_env::var_os("VULKAN_SDK") {
        let p = PathBuf::from(sdk).join("Bin").join(exe);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut sdks: Vec<PathBuf> = std::fs::read_dir(r"C:\VulkanSDK")
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path().join("Bin").join(exe)))
        .filter(|p| p.is_file())
        .collect();
    sdks.sort();
    sdks.pop()
}

/// A grouping key for a refusal reason: hexadecimal numbers (offsets, encodings) folded away.
pub fn reason_key(reason: &str) -> String {
    let mut out = String::with_capacity(reason.len());
    let b = reason.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'0' && b.get(i + 1) == Some(&b'x') {
            out.push_str("0x_");
            i += 2;
            while i < b.len() && b[i].is_ascii_hexdigit() {
                i += 1;
            }
        } else {
            let ch = reason[i..].chars().next().expect("char");
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .unwrap_or_else(|| "?".into())
}

/// Silences the default panic message: a translator panic is reported as a refusal.
fn quiet_panics() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| std::panic::set_hook(Box::new(|_| {})));
}

/// `RC_W64_LANE_LOCAL` (set by `translate --wave64-lane-local`): which wave64 compute shaders are lowered
/// lane-local instead of emulated. `off`: none. `ordered`: only the approved programs in which the emulation
/// would order no memory access between lanes, so nothing is assumed. Otherwise (the default) `racefree`: every
/// program the prover approves, taking the lanes of a wave not to race on memory.
pub fn lane_local_mode() -> Option<rdna2_spirv::w64_lane_local::Memory> {
    use rdna2_spirv::w64_lane_local::Memory;
    match pl6_env::var("RC_W64_LANE_LOCAL").ok().as_deref() {
        Some("off") => None,
        Some("ordered") => Some(Memory::Ordered),
        _ => Some(Memory::RaceFree),
    }
}

/// `RC_W64_LANE_LOCAL_LIST` (set by `translate --wave64-lane-local-list FILE`): the programs that get
/// `racefree` whatever the mode is, one program name or `src_sha256` per line (`#` starts a comment). These are
/// the programs someone has checked against the emulated module on the GPU with the game's inputs.
fn lane_local_list() -> &'static std::collections::HashSet<String> {
    static LIST: std::sync::OnceLock<std::collections::HashSet<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        let Some(path) = pl6_env::var_os("RC_W64_LANE_LOCAL_LIST") else {
            return Default::default();
        };
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("--wave64-lane-local-list {}: {e}", Path::new(&path).display()));
        text.lines()
            .map(|l| l.split('#').next().unwrap_or_default().trim().to_string())
            .filter(|l| !l.is_empty())
            .collect()
    })
}

/// The lane-local mode of one program and where it comes from (the index entry's `wave64_lane_local_mode` and
/// `wave64_lane_local_mode_from`): `racefree` for a listed program, else the default mode.
fn lane_local_for(name: &str, listing: &str) -> (Option<rdna2_spirv::w64_lane_local::Memory>, &'static str) {
    use rdna2_spirv::w64_lane_local::Memory;
    let list = lane_local_list();
    if !list.is_empty() {
        if list.contains(name) {
            return (Some(Memory::RaceFree), "list: name");
        }
        if list.contains(&meta::sha256_hex(listing.as_bytes())) {
            return (Some(Memory::RaceFree), "list: src_sha256");
        }
    }
    (lane_local_mode(), "default")
}

/// Translates one program and builds its index entry. With a `timeout`, the translator runs on its own thread
/// and a program that takes longer is refused (`rust: timeout`); its thread is left to finish (or die with the
/// process), so one runaway program does not hold a worker.
pub fn process(
    root: &Path,
    job: &Job,
    stages: &Arc<Stages>,
    wave64_emulate: bool,
    timeout: Option<Duration>,
) -> Result<Outcome> {
    let Some(text) = job.listing()? else {
        return Ok(Outcome::NoCode);
    };
    let src = Sources {
        root: root.to_path_buf(),
        name: job.name.clone(),
    };
    quiet_panics();
    let timing = pl6_env::var_os("RC_TIMING").is_some();
    let t = Instant::now();
    let (ll_mode, ll_from) = lane_local_for(&job.name, &text);
    let run = {
        let (src, text, stages) = (src.clone(), text.clone(), Arc::clone(stages));
        // --wave64-emulate: the wave64 graphics emulation (partially filled waves) and the compute/mesh exchange
        // rounds (Python's --wave64-emulate).
        let topts = TranslateOptions {
            wave64_graphics_emulate: wave64_emulate,
            wave64_emulate,
            // --wave64-lane-local (RC_W64_LANE_LOCAL=off|ordered|racefree, default racefree): wave64 compute
            // shaders whose lanes provably do not need each other run without exchange rounds
            // (rdna2_spirv::w64_lane_local).
            wave64_lane_local: ll_mode,
            // Only a listed program may trade a structured emulated module for a lane-local dispatcher.
            wave64_lane_local_dispatcher: ll_from != "default",
            // Smaller modules, same semantics (rdna2_spirv::gen::compact); RC_NO_COMPACT=1 gives Python's spelling.
            compact: pl6_env::var_os("RC_NO_COMPACT").is_none(),
            // One 64-bit title-window entry load (rdna2_spirv::translate::Options::tw64); RC_NO_TW64=1: two.
            tw64: pl6_env::var_os("RC_NO_TW64").is_none(),
            // One bounds computation per s_buffer_load_dwordxN (Options::sbound); RC_NO_SBOUND=1: per dword.
            sbound: pl6_env::var_os("RC_NO_SBOUND").is_none(),
            // DontInline on the helper functions (Options::noinline); RC_NO_NOINLINE=1: the driver's choice.
            noinline: pl6_env::var_os("RC_NO_NOINLINE").is_none(),
            // Shared functions for repeated instruction expansions (Options::outline); RC_NO_OUTLINE=1: inline.
            outline: pl6_env::var_os("RC_NO_OUTLINE").is_none(),
            // Block-local register forwarding (Options::forward); RC_NO_FORWARD=1: every load and store kept.
            forward: pl6_env::var_os("RC_NO_FORWARD").is_none(),
        };
        move || {
            std::panic::catch_unwind(|| translate_program(&src, &text, &stages, &topts))
                .map_err(|p| format!("translator panic: {}", panic_text(p.as_ref())))
        }
    };
    let result = match timeout {
        None => run(),
        Some(limit) => {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _ = tx.send(run());
            });
            match rx.recv_timeout(limit) {
                Ok(r) => r,
                Err(_) => {
                    return Ok(Outcome::Refused(format!(
                        "rust: timeout ({}s)",
                        limit.as_secs()
                    )))
                }
            }
        }
    };
    let program = match result {
        Err(e) => return Ok(Outcome::Refused(e)),
        Ok(Err(e)) => return Ok(Outcome::Refused(e.0)),
        Ok(Ok(p)) => p,
    };
    let t_translate = t.elapsed();
    let g = &program.gen;
    if g.wave64 && !g.ps.w64.enabled && ["vs", "ps", "gs"].contains(&g.stage.as_str()) {
        // Python's index entry carries the `wave64_graphics` tier of wave64_halves.analyse (not ported): leave the
        // program to the Python translator (--fallback-python) rather than write an entry without it. With
        // --wave64-emulate the module is exact on narrower subgroups and says so (`wave64_graphics_emulated`).
        return Ok(Outcome::Refused(
            "rust: wave64 graphics tier (wave64_halves not ported; --wave64-emulate translates it)".into(),
        ));
    }
    let spv = match asm::assemble_as(&program.asm, "vulkan1.2", Generator::SpirvAs) {
        Ok(b) => b,
        Err(e) => return Ok(Outcome::Refused(format!("rust assembler: {e}"))),
    };
    let t_assemble = t.elapsed();
    let mut entry = meta::shader_meta(g, &program.asm, Some(text.as_bytes()), &src);
    if timing {
        eprintln!(
            "{}: translate {:.2}s, assemble {:.2}s, meta {:.2}s",
            job.name,
            t_translate.as_secs_f64(),
            (t_assemble - t_translate).as_secs_f64(),
            (t.elapsed() - t_assemble).as_secs_f64()
        );
    }
    if let Value::Object(f) = abi::fields() {
        entry.extend(f);
    }
    if wave64_emulate && g.wave64 && g.stage == "cs" {
        // Which lane-local mode this program was offered, and why (the default, or the list).
        let mode = match ll_mode {
            None => "off",
            Some(rdna2_spirv::w64_lane_local::Memory::Ordered) => "ordered",
            Some(rdna2_spirv::w64_lane_local::Memory::RaceFree) => "racefree",
        };
        entry.insert("wave64_lane_local_mode".into(), Value::String(mode.into()));
        entry.insert("wave64_lane_local_mode_from".into(), Value::String(ll_from.into()));
    }
    Ok(Outcome::Translated {
        spv,
        asm: program.asm,
        entry,
    })
}

/// Runs `spirv-val` on a module written at `path`; `Err` holds the first line of its complaint.
pub fn validate(spirv_val: &Path, path: &Path) -> Result<(), String> {
    let dir = path.parent().unwrap_or(Path::new("."));
    let name = path.file_name().unwrap_or_default();
    let out = Command::new(spirv_val)
        .args([
            "--target-env",
            "vulkan1.2",
            "--allow-offset-texture-operand",
        ])
        .arg(name)
        .current_dir(dir)
        .output()
        .map_err(|e| format!("cannot run {}: {e}", spirv_val.display()))?;
    if out.status.success() {
        return Ok(());
    }
    let text =
        String::from_utf8_lossy(&out.stderr).into_owned() + &String::from_utf8_lossy(&out.stdout);
    Err(text
        .lines()
        .next()
        .unwrap_or("?")
        .chars()
        .take(90)
        .collect())
}

/// Options of a run.
pub struct Options {
    /// The staged root.
    pub root: PathBuf,
    /// Output folder.
    pub out: PathBuf,
    /// Only these programs.
    pub names: Option<Vec<String>>,
    /// Worker threads.
    pub jobs: usize,
    /// `--wave64-emulate`: the wave64 graphics emulation for VS/PS/GS (`Options::wave64_graphics_emulate`); wave64
    /// cs/ms programs are refused (their workgroup-memory emulated form is not ported: the Python fallback makes it).
    pub wave64_emulate: bool,
    /// `--shard i/n`: every n-th program from i; writes `index.part<i>.json` and `shard<i>.json`.
    pub shard: Option<(usize, usize)>,
    /// At most this many programs (before sharding).
    pub limit: Option<usize>,
    /// Also write `<name>.spvasm`.
    pub write_asm: bool,
    /// Refuse a program whose translation takes longer.
    pub timeout: Option<Duration>,
    /// `spirv-val` (None: modules are written unvalidated).
    pub spirv_val: Option<PathBuf>,
    /// `--fallback-python`: `tools/rdna2spirv.py`, run on the programs the Rust translator refuses (or whose module
    /// spirv-val rejects); its entries join the index with the ABI fields and `"translator": "python"`.
    pub fallback_python: Option<PathBuf>,
    /// The Python interpreter for the fallback.
    pub python: String,
}

/// The result of a run.
#[derive(Debug, Default)]
pub struct Report {
    /// Programs selected.
    pub programs: usize,
    /// Translated by the Rust translator.
    pub translated: usize,
    /// Written (valid, or unvalidated without spirv-val).
    pub written: usize,
    /// Refused programs and why.
    pub refused: Vec<(String, String)>,
    /// Translated modules spirv-val rejected.
    pub invalid: Vec<(String, String)>,
    /// Programs without a code range.
    pub no_code: usize,
    /// Refusal histogram (full reason, as the Python translator prints it).
    pub why: BTreeMap<String, usize>,
    /// Where the index went.
    pub index: PathBuf,
    /// Programs the Python fallback translated (they are in the index).
    pub python_translated: Vec<String>,
    /// Programs the Python fallback was given and did not translate.
    pub python_refused: Vec<String>,
    /// The fallback's log (Python's output).
    pub python_log: Option<PathBuf>,
}

fn write_atomic(path: &Path, data: &[u8]) -> Result<()> {
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, data).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("renaming to {}", path.display()))
}

/// Writes an index as the Python translator's `write_index` does.
pub fn write_index(path: &Path, index: &Map<String, Value>) -> Result<()> {
    write_atomic(
        path,
        meta::python_json(&Value::Object(index.clone())).as_bytes(),
    )
}

/// Runs `f` over `items` on `jobs` threads and returns the results in item order. Every 15 seconds it prints
/// the progress and the items that have been running for over a minute (a translator stuck on one program shows
/// up by name).
pub fn parallel<T: Sync, R: Send>(
    items: &[T],
    name: impl Fn(&T) -> &str + Sync,
    jobs: usize,
    label: &str,
    f: impl Fn(&T) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    let total = items.len();
    let jobs = jobs.max(1);
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let ids = AtomicUsize::new(0);
    let running: Mutex<Vec<Option<(usize, Instant)>>> = Mutex::new(vec![None; jobs]);
    let results: Mutex<Vec<(usize, R)>> = Mutex::new(Vec::with_capacity(total));
    let finished = std::sync::atomic::AtomicBool::new(false);
    let t0 = Instant::now();
    std::thread::scope(|s| -> Result<()> {
        s.spawn(|| {
            let mut last = Instant::now();
            while !finished.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(200));
                if last.elapsed().as_secs() < 15 || finished.load(Ordering::Relaxed) {
                    continue;
                }
                last = Instant::now();
                let k = done.load(Ordering::Relaxed);
                let slow: Vec<String> = running
                    .lock()
                    .expect("running")
                    .iter()
                    .flatten()
                    .filter(|(_, t)| t.elapsed().as_secs() >= 60)
                    .map(|(i, t)| format!("{} ({}s)", name(&items[*i]), t.elapsed().as_secs()))
                    .collect();
                println!(
                    "  {label}: {k}/{total} ({}%), {:.0}s{}",
                    100 * k / total.max(1),
                    t0.elapsed().as_secs_f64(),
                    if slow.is_empty() {
                        String::new()
                    } else {
                        format!("; slow: {}", slow.join(", "))
                    }
                );
            }
        });
        let workers: Vec<_> = (0..jobs)
            .map(|_| {
                s.spawn(|| -> Result<()> {
                    let w = ids.fetch_add(1, Ordering::Relaxed);
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(i) else { break };
                        running.lock().expect("running")[w] = Some((i, Instant::now()));
                        let r = f(item);
                        running.lock().expect("running")[w] = None;
                        results.lock().expect("results").push((i, r?));
                        done.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(())
                })
            })
            .collect();
        let mut out = Ok(());
        for w in workers {
            let r = w.join().expect("worker panicked");
            if out.is_ok() {
                out = r;
            }
        }
        finished.store(true, Ordering::Relaxed);
        out
    })?;
    let mut results = results.into_inner().expect("results");
    results.sort_by_key(|(i, _)| *i);
    Ok(results.into_iter().map(|(_, r)| r).collect())
}

/// Translates the root.
pub fn run(opts: &Options) -> Result<Report> {
    let abs = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    if abs(&opts.out).starts_with(abs(&opts.root)) {
        bail!(
            "--out {} is inside the input root; choose a separate output folder",
            opts.out.display()
        );
    }
    std::fs::create_dir_all(&opts.out)
        .with_context(|| format!("creating {}", opts.out.display()))?;
    let stages = Arc::new(Stages::load(&opts.root));
    let mut all = jobs(&opts.root, &stages)?;
    if let Some(names) = &opts.names {
        all.retain(|j| names.contains(&j.name));
    }
    if let Some(n) = opts.limit {
        all.truncate(n);
    }
    let mut index_path = opts.out.join("index.json");
    if let Some((i, n)) = opts.shard {
        all = all.into_iter().skip(i).step_by(n).collect();
        let part = opts.out.join(format!("index.part{i}.json"));
        let _ = std::fs::remove_file(&part);
        let _ = std::fs::remove_file(&index_path);
        let mut marker = Map::new();
        marker.insert("count".into(), n.into());
        marker.insert("index".into(), i.into());
        write_index(&opts.out.join(format!("shard{i}.json")), &marker)?;
        index_path = part;
    }
    let total = all.len();
    let done = parallel(
        &all,
        |j| &j.name,
        opts.jobs,
        "translate",
        |job| one(opts, job, &stages),
    )?;
    let results: Vec<(String, Done)> = all.iter().map(|j| j.name.clone()).zip(done).collect();
    let mut report = Report {
        programs: total,
        ..Report::default()
    };
    let mut index: Map<String, Value> = Map::new();
    if opts.shard.is_none() {
        if let Ok(text) = std::fs::read_to_string(&index_path) {
            if let Ok(Value::Object(old)) = serde_json::from_str(&text) {
                index = old;
            }
        }
    }
    for (name, r) in results {
        match r {
            Done::Written(entry) => {
                report.translated += 1;
                report.written += 1;
                index.insert(name, Value::Object(entry));
            }
            Done::Invalid(e) => {
                report.translated += 1;
                *report.why.entry(format!("INVALID: {e}")).or_default() += 1;
                index.remove(&name);
                report.invalid.push((name, e));
            }
            Done::Refused(e) => {
                *report.why.entry(e.clone()).or_default() += 1;
                index.remove(&name);
                report.refused.push((name, e));
            }
            Done::NoCode => report.no_code += 1,
        }
    }
    if let Some(tool) = &opts.fallback_python {
        let failed: Vec<&Job> = report
            .refused
            .iter()
            .chain(&report.invalid)
            .filter_map(|(n, _)| all.iter().find(|j| &j.name == n))
            .collect();
        if !failed.is_empty() {
            python_fallback(opts, tool, &failed, &mut index, &mut report)?;
        }
    }
    write_index(&index_path, &index)?;
    report.index = index_path;
    Ok(report)
}

/// The label of an index entry the Python fallback wrote.
pub const PYTHON_TRANSLATOR: &str = "python";

/// Copies `from` to `to` (creating `to`'s folder) when `from` is a file.
fn copy_if_file(from: &Path, to: &Path) -> Result<()> {
    if from.is_file() {
        if let Some(d) = to.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::copy(from, to)
            .with_context(|| format!("copying {} to {}", from.display(), to.display()))?;
    }
    Ok(())
}

/// Runs the Python translator on `jobs` (the programs the Rust translator did not write) and adds what it
/// translates to `index`. Python reads a listing folder whose parent is the program root, so a scratch root under
/// `--out` gets each program's listing (the text the Rust translator read: the native decoder's for a staged
/// program) and its inputs (`fspx/`, `fssm/`, `<name>.*` and the root's `*.json`). Python runs with the same flags
/// (`--wave64-emulate`) in up to `--jobs` shards; the scratch root is removed afterwards and Python's output goes
/// to `python-fallback.log`.
fn python_fallback(
    opts: &Options,
    tool: &Path,
    jobs: &[&Job],
    index: &mut Map<String, Value>,
    report: &mut Report,
) -> Result<()> {
    let tag = opts.shard.map_or(String::new(), |(i, _)| format!(".part{i}"));
    let scratch = opts.out.join(format!("python-fallback{tag}"));
    let _ = std::fs::remove_dir_all(&scratch);
    let root = scratch.join("root");
    let listings = root.join("disasm");
    let pyout = scratch.join("out");
    std::fs::create_dir_all(&listings)?;
    std::fs::create_dir_all(&pyout)?;
    let top: Vec<std::fs::DirEntry> = std::fs::read_dir(&opts.root)?.flatten().collect();
    for e in &top {
        if e.path().extension().is_some_and(|x| x == "json") {
            copy_if_file(&e.path(), &root.join(e.file_name()))?;
        }
    }
    let subs: Vec<(&str, Vec<std::fs::DirEntry>)> = ["fspx", "fssm"]
        .iter()
        .map(|sub| {
            let files = std::fs::read_dir(opts.root.join(sub))
                .map(|rd| rd.flatten().collect())
                .unwrap_or_default();
            (*sub, files)
        })
        .collect();
    let mut names = Vec::new();
    for job in jobs {
        let Some(text) = job.listing()? else { continue };
        std::fs::write(listings.join(format!("{}.s", job.name)), text)?;
        let prefix = format!("{}.", job.name);
        for (sub, files) in &subs {
            for e in files {
                if e.file_name().to_string_lossy().starts_with(&prefix) {
                    copy_if_file(&e.path(), &root.join(sub).join(e.file_name()))?;
                }
            }
        }
        for e in &top {
            if e.file_name().to_string_lossy().starts_with(&prefix) {
                copy_if_file(&e.path(), &root.join(e.file_name()))?;
            }
        }
        names.push(job.name.clone());
    }
    let shards = opts.jobs.clamp(1, names.len().max(1));
    let log_path = opts.out.join(format!("python-fallback{tag}.log"));
    let log = std::fs::File::create(&log_path)
        .with_context(|| format!("creating {}", log_path.display()))?;
    eprintln!(
        "python fallback: {} programs, {shards} shard(s), log {}",
        names.len(),
        log_path.display()
    );
    let mut children = Vec::new();
    for i in 0..shards {
        let mut c = std::process::Command::new(&opts.python);
        c.arg("-I").arg(tool).arg(&listings).arg("--out").arg(&pyout);
        if opts.wave64_emulate {
            c.arg("--wave64-emulate");
        }
        c.arg("--shard").arg(format!("{i}/{shards}"));
        c.stdout(log.try_clone()?).stderr(log.try_clone()?);
        if let Some(dir) = opts.spirv_val.as_deref().and_then(Path::parent) {
            // Python validates with the spirv-val on PATH: put the one this run uses first.
            let mut dirs = vec![dir.to_path_buf()];
            dirs.extend(std::env::split_paths(
                &pl6_env::var_os("PATH").unwrap_or_default(),
            ));
            c.env("PATH", std::env::join_paths(dirs)?);
        }
        children.push(
            c.spawn()
                .with_context(|| format!("starting {} {}", opts.python, tool.display()))?,
        );
    }
    for mut c in children {
        let status = c.wait()?;
        if !status.success() {
            bail!(
                "the Python translator failed ({status}); see {}",
                log_path.display()
            );
        }
    }
    let mut py: Map<String, Value> = Map::new();
    for e in std::fs::read_dir(&pyout)?.flatten() {
        let f = e.file_name().to_string_lossy().into_owned();
        if f.starts_with("index") && f.ends_with(".json") {
            let text = std::fs::read_to_string(e.path())?;
            if let Value::Object(m) = serde_json::from_str(&text)
                .with_context(|| format!("reading {}", e.path().display()))?
            {
                py.extend(m);
            }
        }
    }
    let Value::Object(abi) = abi::fields() else {
        unreachable!("abi::fields is an object")
    };
    for name in names {
        let spv = pyout.join(format!("{name}.spv"));
        match py.remove(&name) {
            Some(Value::Object(mut entry)) if spv.is_file() => {
                std::fs::copy(&spv, opts.out.join(format!("{name}.spv")))?;
                let asm = pyout.join(format!("{name}.spvasm"));
                if opts.write_asm && asm.is_file() {
                    std::fs::copy(&asm, opts.out.join(format!("{name}.spvasm")))?;
                }
                entry.extend(abi.clone());
                entry.insert("translator".into(), PYTHON_TRANSLATOR.into());
                index.insert(name.clone(), Value::Object(entry));
                report.python_translated.push(name);
            }
            _ => report.python_refused.push(name),
        }
    }
    let _ = std::fs::remove_dir_all(&scratch);
    report.python_log = Some(log_path);
    Ok(())
}

enum Done {
    Written(Map<String, Value>),
    Invalid(String),
    Refused(String),
    NoCode,
}

fn one(opts: &Options, job: &Job, stages: &Arc<Stages>) -> Result<Done> {
    let spv_path = opts.out.join(format!("{}.spv", job.name));
    let asm_path = opts.out.join(format!("{}.spvasm", job.name));
    let drop_stale = || {
        let _ = std::fs::remove_file(&spv_path);
    };
    match process(&opts.root, job, stages, opts.wave64_emulate, opts.timeout)? {
        Outcome::NoCode => Ok(Done::NoCode),
        Outcome::Refused(e) => {
            drop_stale();
            Ok(Done::Refused(e))
        }
        Outcome::Translated { spv, asm, entry } => {
            if opts.write_asm {
                std::fs::write(&asm_path, &asm)
                    .with_context(|| format!("writing {}", asm_path.display()))?;
            }
            let tmp = opts.out.join(format!(".{}.spv.tmp", job.name));
            std::fs::write(&tmp, &spv).with_context(|| format!("writing {}", tmp.display()))?;
            let verdict = match &opts.spirv_val {
                Some(sv) => validate(sv, &tmp),
                None => Ok(()),
            };
            match verdict {
                Ok(()) => {
                    std::fs::rename(&tmp, &spv_path)
                        .with_context(|| format!("writing {}", spv_path.display()))?;
                    Ok(Done::Written(entry))
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&tmp);
                    if !opts.write_asm {
                        // Keep the text for diagnosis, as Python does on a rejection.
                        let _ = std::fs::write(&asm_path, &asm);
                    }
                    drop_stale();
                    Ok(Done::Invalid(e))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reason_keys_fold_numbers() {
        assert_eq!(
            reason_key("v_foo at 0x1a4: the blob holds 0xdead"),
            "v_foo at 0x_: the blob holds 0x_"
        );
        assert_eq!(reason_key("rust: stage ps"), "rust: stage ps");
    }
}
