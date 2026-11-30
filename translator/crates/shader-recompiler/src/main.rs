//! `shader-recompiler`: ProjectL6's shader pipeline.
//!
//! Unpacks the title's pipeline library from the shader archive, decodes the RDNA2 programs natively, translates them
//! to SPIR-V, validates them and (on request) installs them into the runtime's shader folder.

mod commands;
mod corpus;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use commands::coverage as cover_cmd;

/// The most worker threads or processes any command starts (the machine stays usable).
const MAX_JOBS: usize = 8;

#[derive(Parser)]
#[command(
    name = "shader-recompiler",
    version,
    about = "ProjectL6 shader recompiler"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Write disasm/<name>.s listings of staged programs with the native decoder.
    Disasm {
        /// A staged folder (with fspx/).
        root: PathBuf,
        /// Output folder (default: <root>/disasm).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Only these programs.
        #[arg(long, value_delimiter = ',')]
        names: Option<Vec<String>>,
        /// Worker threads (at most 8).
        #[arg(long, default_value_t = MAX_JOBS)]
        jobs: usize,
    },
    /// Assemble every <name>.spvasm of a folder with the Rust assembler and compare it with <name>.spv.
    CheckAsm {
        /// A translator output folder.
        dir: PathBuf,
        /// SPIR-V target environment.
        #[arg(long, default_value = "vulkan1.2")]
        target_env: String,
        /// The .spv files came from tools/spirv_asm.py (generator word 0), not spirv-as.
        #[arg(long)]
        python_assembler: bool,
    },
    /// Parse .s listings with the Rust port of tools/shader_ir.py and with Python, and compare.
    CheckIr {
        /// A folder of .s listings.
        dir: PathBuf,
        /// ProjectL6's tools/ folder.
        #[arg(long)]
        tools: PathBuf,
        /// Python interpreter.
        #[arg(long, default_value = "python")]
        python: String,
        /// Compare at most N listings.
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Flag installed shaders whose index entry lacks the current runtime ABI (they must be translated again).
    CheckInstalled {
        /// The SPIR-V folder (e.g. work/shaders/spirv); every index.json at or below it is checked.
        dir: PathBuf,
        /// Print every stale entry, not only the first 10 per index.
        #[arg(long)]
        all: bool,
    },
    /// Translate a root's listings with the Rust translator and compare with the Python translator's output.
    CheckXlate {
        /// A root with disasm/<name>.s (and its index.json, fspx/, .dxbc).
        root: PathBuf,
        /// The Python translator's output for this root (<name>.spvasm, <name>.spv).
        #[arg(long)]
        reference: PathBuf,
        /// tools/rdna2spirv.py, to make the reference when it does not exist.
        #[arg(long)]
        python_tool: Option<PathBuf>,
        /// Python interpreter.
        #[arg(long, default_value = "python")]
        python: String,
        /// Compare at most N programs.
        #[arg(long)]
        limit: Option<usize>,
        /// Worker threads (at most 8; heavy runs should use 4).
        #[arg(long, default_value_t = 4)]
        jobs: usize,
        /// Print every different program, not only the first 10.
        #[arg(long)]
        all: bool,
        /// Both translators with --wave64-emulate (the reference must be made with it).
        #[arg(long)]
        wave64_emulate: bool,
    },
    /// Translate a staged root with the Rust translator: <name>.spv, index.json (with the ABI fields), refusals.
    Translate {
        /// A staged root (fspx/ + index.json + .dxbc), or a root with disasm/*.s listings.
        root: PathBuf,
        /// Output folder (outside the root).
        #[arg(long)]
        out: PathBuf,
        /// Only these programs.
        #[arg(long, value_delimiter = ',')]
        names: Option<Vec<String>>,
        /// Only the programs named in this file, one per line (names may contain ',' or start with '-'); added
        /// to --names.
        #[arg(long)]
        names_file: Option<PathBuf>,
        /// Worker threads (at most 8).
        #[arg(long, default_value_t = 4)]
        jobs: usize,
        /// Wave64 VS/PS/GS: the Rust wave64 graphics emulation (Options::wave64_graphics_emulate). Wave64 CS/MS: the
        /// workgroup-memory emulation (not ported: refused, so --fallback-python makes them).
        #[arg(long)]
        wave64_emulate: bool,
        /// With --wave64-emulate: a wave64 compute shader whose lanes provably do not need each other runs every
        /// lane alone, with no exchange rounds (rdna2_spirv::w64_lane_local); the others stay emulated.
        /// `racefree` (the default): every proved program, taking the lanes of a wave not to race on memory
        /// between two s_barriers (not provable from the code). `ordered`: only programs with no memory access the
        /// emulation would order between the lanes of a wave: exact, nothing assumed. `off`: always emulated.
        #[arg(long, value_parser = ["off", "ordered", "racefree"])]
        wave64_lane_local: Option<String>,
        /// A file of program names or src_sha256 values, one per line (# comments): these programs get
        /// `racefree` whatever --wave64-lane-local says, and may become a lane-local barrier-round dispatcher.
        /// For the programs checked against the emulated module on the GPU with the game's inputs.
        #[arg(long)]
        wave64_lane_local_list: Option<PathBuf>,
        /// i/n: every n-th program from i; writes index.part<i>.json and shard<i>.json.
        #[arg(long, value_parser = parse_shard)]
        shard: Option<(usize, usize)>,
        /// At most N programs (before sharding).
        #[arg(long)]
        limit: Option<usize>,
        /// Also write <name>.spvasm.
        #[arg(long)]
        asm: bool,
        /// spirv-val executable (default: PATH, then the newest C:\VulkanSDK\*\Bin).
        #[arg(long)]
        spirv_val: Option<PathBuf>,
        /// Do not validate (modules are written unvalidated).
        #[arg(long)]
        no_validate: bool,
        /// Print every refused program, not only the first 10.
        #[arg(long)]
        all: bool,
        /// Refuse a program whose translation takes longer than this many seconds (0: no limit).
        #[arg(long, default_value_t = 0)]
        timeout: u64,
        /// Write the refused and invalid programs' names here, one per line (for a Python fallback run).
        #[arg(long)]
        refused_list: Option<PathBuf>,
        /// tools/rdna2spirv.py: translate the programs Rust refuses (or whose module spirv-val rejects) with it, with
        /// the same flags; its entries join the index with the ABI fields and "translator": "python".
        #[arg(long)]
        fallback_python: Option<PathBuf>,
        /// Python interpreter for --fallback-python.
        #[arg(long, default_value = "python")]
        python: String,
        /// CI check: fail (exit status 1) when any program is refused or its module fails spirv-val, i.e. would
        /// need the Python fallback.
        #[arg(long, conflicts_with = "fallback_python")]
        no_python_fallback: bool,
    },
    /// Merge a translation output folder into a runtime shader folder's index.json (backup first).
    Install {
        /// The translation output folder (index.json + <name>.spv).
        out: PathBuf,
        /// The runtime shader folder (e.g. work/shaders/spirv/libgfx).
        spirv: PathBuf,
        /// Replace entries the runtime index already has.
        #[arg(long)]
        replace: bool,
        /// Only these programs.
        #[arg(long, value_delimiter = ',')]
        names: Option<Vec<String>>,
        /// Report what would happen without writing anything.
        #[arg(long)]
        dry_run: bool,
    },
    /// Per-stage counts of programs the Rust translator translates and refuses, with the top refusal reasons.
    Coverage {
        /// Staged roots.
        #[arg(required = true)]
        roots: Vec<PathBuf>,
        /// Worker threads (at most 8).
        #[arg(long, default_value_t = 4)]
        jobs: usize,
        /// At most N programs per root.
        #[arg(long)]
        limit: Option<usize>,
        /// Reasons to print per root.
        #[arg(long, default_value_t = 15)]
        top: usize,
        /// Also run spirv-val on the translated modules (written to --scratch and deleted).
        #[arg(long)]
        validate: bool,
        /// spirv-val executable.
        #[arg(long)]
        spirv_val: Option<PathBuf>,
        /// Folder for the modules spirv-val reads (default: the system temp folder).
        #[arg(long)]
        scratch: Option<PathBuf>,
        /// Count a program whose translation takes longer than this many seconds as refused (0: no limit).
        #[arg(long, default_value_t = 120)]
        timeout: u64,
        /// Write the full report as JSON here.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Count as `translate --wave64-emulate` would.
        #[arg(long)]
        wave64_emulate: bool,
    },
    /// Translate the wave64 vertex, pixel and geometry shaders of a root with the wave64 graphics emulation and spirv-val
    /// every module.
    CheckW64 {
        /// A root with disasm/<name>.s (and its index.json, fspx/, .dxbc).
        root: PathBuf,
        /// The Python translator's output for this root, for its wave64_graphics tiers.
        #[arg(long)]
        reference: Option<PathBuf>,
        /// Keep the modules here (<name>.spvasm, <name>.spv).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Write "<name>	<reason>" of every refused program to this file.
        #[arg(long)]
        refusals: Option<PathBuf>,
        /// The validator.
        #[arg(long, default_value = "spirv-val")]
        spirv_val: String,
        /// Check at most N programs.
        #[arg(long)]
        limit: Option<usize>,
        /// Worker threads.
        #[arg(long, default_value_t = 4)]
        jobs: usize,
    },
    /// Translate the whole program set (or a selection) again in one process, compare with an installed tree
    /// in memory, and report (--dry-run), install (--install) or revert (--revert) what differs.
    Retranslate(Box<commands::retranslate::Args>),
    /// Compare the native decoder with llvm-mc instruction by instruction on staged programs.
    VerifyDecoder {
        /// Staged folders (with fspx/).
        #[arg(required = true)]
        corpus: Vec<PathBuf>,
        /// Decode at most N programs per folder.
        #[arg(long)]
        limit: Option<usize>,
        /// Worker threads and llvm-mc processes (at most 8).
        #[arg(long, default_value_t = MAX_JOBS)]
        jobs: usize,
        /// llvm-mc executable (default: $LLVM_MC, ~/.pl6/llvm-mc, PATH).
        #[arg(long)]
        llvm_mc: Option<PathBuf>,
        /// CPU for llvm-mc.
        #[arg(long, default_value = "gfx1013")]
        mcpu: String,
        /// Write the full report (all groups with examples) here.
        #[arg(long)]
        report: Option<PathBuf>,
    },
}

/// `i/n` with n >= 1 and i < n.
fn parse_shard(s: &str) -> Result<(usize, usize), String> {
    let (i, n) = s.split_once('/').ok_or("expected i/n, for example 0/8")?;
    let (i, n): (usize, usize) = (
        i.parse().map_err(|_| "i is not a number")?,
        n.parse().map_err(|_| "n is not a number")?,
    );
    if n == 0 || i >= n {
        return Err("need n >= 1 and 0 <= i < n".into());
    }
    Ok((i, n))
}

fn main() -> Result<()> {
    pl6_env::warn_environment(); // PROJECT L6: unknown or old switch names in the environment
    let cli = Cli::parse();
    match cli.command {
        Command::Disasm {
            root,
            out,
            names,
            jobs,
        } => {
            let out = out.unwrap_or_else(|| root.join("disasm"));
            let n = commands::disasm::run(&root, &out, jobs.clamp(1, MAX_JOBS), names.as_deref())?;
            println!("{n} listings written to {}", out.display());
        }
        Command::CheckAsm {
            dir,
            target_env,
            python_assembler,
        } => {
            let t = commands::check_asm::run(&dir, &target_env, !python_assembler)?;
            println!(
                "{} pairs: {} identical, {} different, {} refused",
                t.pairs,
                t.identical,
                t.different.len(),
                t.refused.len()
            );
            for n in t.different.iter().take(10) {
                println!("  different: {n}");
            }
            for (n, e) in t.refused.iter().take(10) {
                println!("  refused: {n}: {e}");
            }
        }
        Command::CheckIr {
            dir,
            tools,
            python,
            limit,
        } => {
            let t = commands::check_ir::run(&dir, &tools, &python, limit)?;
            println!(
                "{} listings: {} identical, {} different",
                t.files,
                t.identical,
                t.different.len()
            );
            for (n, d) in t.different.iter().take(10) {
                println!("  {n}: {d}");
            }
        }
        Command::CheckInstalled { dir, all } => {
            let reports = commands::check_installed::run(&dir)?;
            let stale: usize = reports.iter().map(|r| r.stale.len()).sum();
            for r in &reports {
                println!(
                    "{}: {} current, {} stale (abi {}), {} of them pre-window (heap_base + VA: they fault)",
                    r.path.display(),
                    r.current,
                    r.stale.len(),
                    rdna2_spirv::abi::ABI_VERSION,
                    r.pre_window.len()
                );
                for n in r.pre_window.iter().take(if all { usize::MAX } else { 10 }) {
                    println!("  pre-window: {n}");
                }
                for (n, why) in r.stale.iter().take(if all { usize::MAX } else { 10 }) {
                    println!("  stale: {n}: {why}");
                }
            }
            if stale > 0 {
                anyhow::bail!("{stale} installed shaders are stale: translate them again");
            }
        }
        Command::CheckXlate {
            root,
            reference,
            python_tool,
            python,
            limit,
            jobs,
            all,
            wave64_emulate,
        } => {
            let t = commands::check_xlate::run(&commands::check_xlate::Options {
                wave64_emulate,
                root,
                reference,
                python_tool,
                python,
                limit,
                jobs: jobs.clamp(1, MAX_JOBS),
            })?;
            println!(
                "{} programs: {} identical, {} unsupported, {} different, {} intended divergence ({} refused by both, {} rust-only)",
                t.programs,
                t.identical,
                t.unsupported_count() + t.both_refused,
                t.different.len(),
                t.intended.len(),
                t.both_refused,
                t.rust_only_valid.len() + t.rust_only_invalid.len()
            );
            let mut reasons: Vec<_> = t.unsupported.iter().collect();
            reasons.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
            for (r, n) in reasons.iter().take(60) {
                println!("  {n:6}  unsupported: {r}");
            }
            for (n, d) in t.different.iter().take(if all { usize::MAX } else { 10 }) {
                println!("  different: {n}: {d}");
            }
            for (n, bug, d) in &t.intended {
                println!("  intended ({bug}): {n}: {d}");
            }
            for b in commands::check_xlate::KNOWN_PYTHON_BUGS {
                if t.intended.iter().any(|(_, id, _)| *id == b.id) {
                    println!("  known python bug {}: {}", b.id, b.what);
                }
            }
            let mut both: Vec<_> = t.both_refused_reasons.iter().collect();
            both.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
            for (r, n) in both.iter().take(if all { usize::MAX } else { 15 }) {
                println!("  {n:6}  both refused, rust: {r}");
            }
            println!(
                "rust-only (python refused): {} pass spirv-val, {} fail",
                t.rust_only_valid.len(),
                t.rust_only_invalid.len()
            );
            for n in t
                .rust_only_valid
                .iter()
                .take(if all { usize::MAX } else { 10 })
            {
                println!("  rust-only valid: {n}");
            }
            for (n, d) in t
                .rust_only_invalid
                .iter()
                .take(if all { usize::MAX } else { 10 })
            {
                println!("  rust-only INVALID: {n}: {d}");
            }
        }
        Command::Translate {
            root,
            out,
            names,
            names_file,
            jobs,
            wave64_emulate,
            wave64_lane_local,
            wave64_lane_local_list,
            shard,
            limit,
            asm,
            spirv_val,
            no_validate,
            all,
            timeout,
            refused_list,
            fallback_python,
            python,
            no_python_fallback,
        } => {
            let names = match names_file {
                None => names,
                Some(f) => {
                    let text = std::fs::read_to_string(&f)
                        .with_context(|| format!("reading {}", f.display()))?;
                    let mut v = names.unwrap_or_default();
                    v.extend(text.lines().map(|l| l.trim_end_matches('\r')).filter(|l| !l.is_empty()).map(String::from));
                    Some(v)
                }
            };
            if let Some(mode) = wave64_lane_local {
                // Read by commands::translate::lane_local_mode in every worker; set before any thread starts.
                std::env::set_var("RC_W64_LANE_LOCAL", mode);
            }
            if let Some(list) = wave64_lane_local_list {
                std::env::set_var("RC_W64_LANE_LOCAL_LIST", list);
            }
            let spirv_val = if no_validate {
                None
            } else {
                commands::translate::locate_spirv_val(spirv_val.as_deref())
            };
            if spirv_val.is_none() && !no_validate {
                eprintln!(
                    "warning: spirv-val not found (--spirv-val); modules are written unvalidated"
                );
            }
            let validated = spirv_val.is_some();
            let r = commands::translate::run(&commands::translate::Options {
                root,
                out,
                names,
                jobs: jobs.clamp(1, MAX_JOBS),
                wave64_emulate,
                shard,
                limit,
                write_asm: asm,
                spirv_val,
                timeout: (timeout > 0).then(|| std::time::Duration::from_secs(timeout)),
                fallback_python,
                python,
            })?;
            println!(
                "{} shaders: {} translated, {} {}",
                r.programs - r.no_code,
                r.translated,
                r.written,
                if validated {
                    "pass spirv-val"
                } else {
                    "written (spirv-val skipped)"
                }
            );
            if rdna2_spirv::gen::insn::opstats::on() {
                let all = rdna2_spirv::gen::insn::opstats::snapshot();
                let total: u64 = all.iter().map(|e| e.3).sum();
                println!("RC_OPSTATS: by estimated machine cost (cost, % of {total}, cost each, count, lines, lines each):");
                for (op, count, lines, cost) in all.iter().take(40) {
                    println!(
                        "  {cost:9} {:5.1}% {:7.1} {count:8} {lines:9} {:7.1}  {op}",
                        100.0 * *cost as f64 / total.max(1) as f64,
                        *cost as f64 / *count as f64,
                        *lines as f64 / *count as f64
                    );
                }
            }
            let mut why: Vec<_> = r.why.iter().collect();
            why.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
            for (k, v) in why.iter().take(25) {
                println!("  {v:6}  {k}");
            }
            for (n, e) in r.refused.iter().take(if all { usize::MAX } else { 10 }) {
                println!("  refused: {n}: {e}");
            }
            if let Some(path) = refused_list {
                let names: String = r
                    .refused
                    .iter()
                    .chain(&r.invalid)
                    .map(|(n, _)| format!("{n}\n"))
                    .collect();
                std::fs::write(&path, names)
                    .with_context(|| format!("writing {}", path.display()))?;
            }
            if let Some(log) = &r.python_log {
                println!(
                    "python fallback: {} translated (\"translator\": \"python\"), {} refused by both; log {}",
                    r.python_translated.len(),
                    r.python_refused.len(),
                    log.display()
                );
                println!(
                    "index: {} rust + {} python = {} entries",
                    r.written,
                    r.python_translated.len(),
                    r.written + r.python_translated.len()
                );
            }
            println!("index: {}", r.index.display());
            if no_python_fallback && !(r.refused.is_empty() && r.invalid.is_empty()) {
                for (n, e) in &r.invalid {
                    println!("  invalid: {n}: {e}");
                }
                anyhow::bail!(
                    "--no-python-fallback: {} programs would fall back to Python ({} refused, {} fail spirv-val)",
                    r.refused.len() + r.invalid.len(),
                    r.refused.len(),
                    r.invalid.len()
                );
            }
        }
        Command::Install {
            out,
            spirv,
            replace,
            names,
            dry_run,
        } => {
            let r = commands::install::run(&commands::install::Options {
                out,
                spirv,
                replace,
                names,
                dry_run,
            })?;
            println!(
                "{}{} added, {} replaced, {} already installed (kept), {} refused (abi), {} without .spv; {} entries",
                if dry_run { "dry run: " } else { "" },
                r.added,
                r.replaced,
                r.existing,
                r.stale.len(),
                r.missing.len(),
                r.total
            );
            for (n, why) in r.stale.iter().take(10) {
                println!("  refused: {n}: {why}");
            }
            if let Some(b) = r.backup {
                println!("backup: {}", b.display());
            }
        }
        Command::Coverage {
            roots,
            jobs,
            limit,
            top,
            validate,
            spirv_val,
            scratch,
            timeout,
            json,
            wave64_emulate,
        } => {
            let spirv_val = if validate {
                Some(
                    commands::translate::locate_spirv_val(spirv_val.as_deref())
                        .context("spirv-val not found (--spirv-val)")?,
                )
            } else {
                None
            };
            let opts = cover_cmd::Options {
                wave64_emulate,
                jobs: jobs.clamp(1, MAX_JOBS),
                limit,
                spirv_val,
                timeout: (timeout > 0).then(|| std::time::Duration::from_secs(timeout)),
                scratch: scratch.unwrap_or_else(|| {
                    std::env::temp_dir().join(format!("rc-coverage-{}", std::process::id()))
                }),
            };
            let mut all = Vec::new();
            for root in &roots {
                let c = cover_cmd::root(root, &opts)?;
                cover_cmd::print(&c, top);
                all.push(c);
            }
            if opts.spirv_val.is_some() {
                let _ = std::fs::remove_dir(&opts.scratch);
            }
            if let Some(path) = json {
                std::fs::write(&path, serde_json::to_string_pretty(&all)?)
                    .with_context(|| format!("writing {}", path.display()))?;
            }
        }
        Command::CheckW64 {
            root,
            reference,
            out,
            refusals,
            spirv_val,
            limit,
            jobs,
        } => {
            let t = commands::check_w64::run(&commands::check_w64::Options {
                root,
                reference,
                out,
                spirv_val,
                limit,
                jobs: jobs.clamp(1, MAX_JOBS),
            })?;
            println!(
                "{} wave64 VS/PS programs: {} exact (emulated, spirv-val clean), {} refused, {} invalid",
                t.wave64_graphics,
                t.exact,
                t.refused.values().sum::<usize>(),
                t.invalid.len()
            );
            for (tier, (n, e)) in &t.by_tier {
                println!("  python tier {tier}: {n} programs, {e} exact now");
            }
            let mut reasons: Vec<_> = t.refused.iter().collect();
            reasons.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
            for (r, n) in reasons.iter().take(25) {
                println!("  {n:6}  refused: {r}");
            }
            if let Some(f) = refusals {
                let text: String = t
                    .refused_programs
                    .iter()
                    .map(|(n, r)| {
                        format!(
                            "{n}	{r}
"
                        )
                    })
                    .collect();
                std::fs::write(&f, text).with_context(|| format!("writing {}", f.display()))?;
            }
            for (n, d) in t.invalid.iter().take(20) {
                println!("  invalid: {n}: {d}");
            }
        }
        Command::Retranslate(a) => commands::retranslate::main(*a)?,
        Command::VerifyDecoder {
            corpus,
            limit,
            jobs,
            llvm_mc,
            mcpu,
            report,
        } => {
            let llvm_mc = llvm_mc
                .or_else(llvm_mc::LlvmMc::locate)
                .context("llvm-mc not found (--llvm-mc)")?;
            commands::verify::run(&commands::verify::Options {
                corpus,
                limit,
                jobs: jobs.clamp(1, MAX_JOBS),
                llvm_mc,
                mcpu,
                report,
            })?;
        }
    }
    Ok(())
}
