//! `check-xlate`: translates every listing of a root with the Rust translator and compares the result with the
//! Python translator's output (`<name>.spvasm` text, `<name>.spv` bytes) for the same root.
//!
//! A program the Rust port refuses counts as unsupported; it says nothing about Python's result. A program it
//! translates must give the same text as Python and, assembled, the bytes of Python's validated `.spv`.

use anyhow::{bail, Context, Result};
use rdna2_spirv::asm;
use rdna2_spirv::inputs::Stages;
use rdna2_spirv::translate::{translate_with, Options as TranslateOptions};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// How one program compared.
#[derive(Debug)]
enum Outcome {
    Identical,
    Unsupported(String),
    /// Refused by both translators (the Rust port's reason).
    BothRefused(String),
    /// Python refused it, the Rust port translated it (features only the port has); `Ok` when spirv-val accepts it.
    RustOnly(Result<(), String>),
    Different(String),
    /// Differs from Python where Python is known to be wrong (`KNOWN_PYTHON_BUGS`): (bug id, first difference).
    Intended(&'static str, String),
}

/// A known bug of the Python translator the Rust port fixes on purpose. A program whose Rust text differs from
/// Python's and that [`PythonBug::applies`] to is reported as an intended divergence, not as different.
pub struct PythonBug {
    /// Short id, printed with the program.
    pub id: &'static str,
    /// What Python does wrong and what the port does instead.
    pub what: &'static str,
    /// Whether the bug can explain this program's difference: (listing text, Rust module text, Python module text).
    applies: fn(&str, &str, &str) -> bool,
}

/// Instruction lines of a listing (tab-indented) that name `token` as an operand.
fn listing_uses(listing: &str, token: &str) -> bool {
    listing.lines().filter(|l| l.starts_with('\t')).any(|l| {
        let code = l.split("//").next().unwrap_or("");
        code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .any(|w| w == token)
    })
}

/// The Python translator's known bugs the port does not reproduce.
/// The listing of a program Python's code-marker heuristic makes wave64 while the port keeps it wave32: wave32-only
/// EXEC ops, `s_bfm_b64` or a _b64 op on vcc/exec, and none of the other wave64 markers.
fn wave32_data_b64(listing: &str) -> bool {
    let (mut w32, mut data64) = (false, false);
    for l in listing.lines().filter(|l| l.starts_with('\t')) {
        let code = l.split("//").next().unwrap_or("");
        let code = code.split(';').next().unwrap_or("");
        let mut words = code.split_whitespace();
        let op = words.next().unwrap_or("");
        let base = op.trim_end_matches("_e32").trim_end_matches("_e64");
        let operands: Vec<&str> = code[code.find(op).map_or(0, |i| i + op.len())..]
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .filter(|w| !w.is_empty())
            .collect();
        if operands.contains(&"exec_hi")
            || base == "v_mbcnt_hi_u32_b32"
            || base.ends_with("_saveexec_b64")
            || base.ends_with("_wrexec_b64")
            || ["s_bcnt0_i32_b64", "s_bcnt1_i32_b64", "s_ff0_i32_b64", "s_ff1_i32_b64", "s_wqm_b64"].contains(&base)
        {
            return false;
        }
        w32 |= base.ends_with("_saveexec_b32") || base.ends_with("_wrexec_b32");
        data64 |= base == "s_bfm_b64"
            || (base.ends_with("_b64") && operands.iter().any(|w| *w == "vcc" || *w == "exec"));
    }
    w32 && data64
}

/// The Python translator's known bugs the port does not reproduce.
pub const KNOWN_PYTHON_BUGS: &[PythonBug] = &[PythonBug {
    id: "digest-prologue-24",
    what: "a kind-6 program opening with a 24-byte digest prologue (groups of 0xD580xxxx / v_cndmask_b32 v255 / data word; fspx_unpack only knows the 36-byte one): Python runs the prologue words as code, the port enters after them (shader-recompiler d8f5c006a)",
    applies: |listing, module, python| {
        let first = listing.lines().find(|l| l.starts_with('\t')).unwrap_or("");
        let stores = |m: &str| m.matches("OpStore %reg_v255 ").count();
        first.trim_start().starts_with("v_cndmask_b32_e32 v255,") && stores(module) < stores(python)
    },
},
PythonBug {
    id: "lane-mask-scalar",
    what: "s_bitcmp / s_cmp_*_u32/i32 / s_flbit_* of an SGPR holding a lane mask: Python reads only this lane's bit (a subgroup Any), the port gathers the wave's real mask bits first (an extra subgroup BitwiseOr reduce; shader-recompiler 794d5f636)",
    applies: |listing, module, python| {
        let gathers = |m: &str| m.matches("OpGroupNonUniformBitwiseOr %uint %c3 Reduce").count();
        gathers(module) > gathers(python)
            && listing.lines().filter(|l| l.starts_with('\t')).any(|l| {
                let op = l.split_whitespace().next().unwrap_or("");
                op.starts_with("s_bitcmp") || op.starts_with("s_cmp_") || op.starts_with("s_flbit")
            })
    },
},
PythonBug {
    id: "wave32-data-b64",
    what: "without an FSSM/FSPX wave size, Python takes s_bfm_b64 or a _b64 op on vcc/exec (64-bit data) as wave64 evidence even in code with *_saveexec_b32 / *_wrexec_b32; the port keeps such a program wave32",
    applies: |listing, _, _| wave32_data_b64(listing),
},
PythonBug {
    id: "w64-lds-uniform-read",
    what: "wave64 emulation of a program with LDS atomics: a ds_read value that v_readfirstlane_b32 makes scalar is also given to the lanes that read the first lane's address (one hardware ds_read returns one value; emulated lanes read at different times, e.g. lib_cs_03141's CAS loop compared a stale header); Python keeps each lane's own read (shader-recompiler emulate::uniform_lds_reads)",
    applies: |listing, module, python| {
        let copies = |m: &str| m.matches("= OpCopyObject %uint").count();
        let atomic = listing.lines().filter(|l| l.starts_with('\t')).any(|l| {
            let op = l.split_whitespace().next().unwrap_or("");
            op.starts_with("ds_")
                && !["ds_read", "ds_write", "ds_swizzle", "ds_permute", "ds_bpermute", "ds_nop", "ds_gws"]
                    .iter()
                    .any(|p| op.starts_with(p))
        });
        atomic && listing_uses(listing, "v_readfirstlane_b32") && copies(module) > copies(python)
    },
},
PythonBug {
    id: "wave32-vcc_hi",
    what: "wave32 vcc_hi is SGPR 107, its own register: Python reads it as VCC when it is a lane-mask source (and refuses it as a compare destination); the port keeps %vcc_hi (shader-recompiler 96f693f4c; e.g. lib_cs_01541, lib_cs_01544)",
    applies: |listing, module, _| listing_uses(listing, "vcc_hi") && module.contains("%vcc_hi"),
}];

fn intended(listing: &Path, module: &str, python: &str) -> Option<&'static str> {
    let text = std::fs::read_to_string(listing).ok()?;
    KNOWN_PYTHON_BUGS
        .iter()
        .find(|b| (b.applies)(&text, module, python))
        .map(|b| b.id)
}

/// Totals of a check.
#[derive(Debug, Default)]
pub struct Totals {
    /// Programs compared.
    pub programs: usize,
    /// Same text and bytes as Python.
    pub identical: usize,
    /// Refusal reasons of the Rust port and their counts, for programs Python translated.
    pub unsupported: BTreeMap<String, usize>,
    /// Programs both translators refused.
    pub both_refused: usize,
    /// The Rust port's reasons for programs both refused.
    pub both_refused_reasons: BTreeMap<String, usize>,
    /// Programs that differ, with the first difference.
    pub different: Vec<(String, String)>,
    /// Programs that differ because of a known Python bug ([`KNOWN_PYTHON_BUGS`]): (name, bug id, first difference).
    pub intended: Vec<(String, &'static str, String)>,
    /// Programs only the Rust port translates whose module spirv-val accepts.
    pub rust_only_valid: Vec<String>,
    /// Programs only the Rust port translates whose module spirv-val rejects, with its first message.
    pub rust_only_invalid: Vec<(String, String)>,
}

impl Totals {
    /// Programs the Rust port refused.
    pub fn unsupported_count(&self) -> usize {
        self.unsupported.values().sum()
    }
}

/// Options of a check.
pub struct Options {
    /// The root with `disasm/`.
    pub root: PathBuf,
    /// The Python translator's output folder for this root (made with `--python-tool` when missing).
    pub reference: PathBuf,
    /// `tools/rdna2spirv.py`, to make the reference.
    pub python_tool: Option<PathBuf>,
    /// Python interpreter.
    pub python: String,
    /// Compare at most N programs.
    pub limit: Option<usize>,
    /// Worker threads.
    pub jobs: usize,
    /// Both translators with `--wave64-emulate` (the reference is made with it too).
    pub wave64_emulate: bool,
}

/// The first line where two texts differ, as `line N: rust ... | python ...`.
fn first_diff(got: &str, want: &str) -> String {
    let (mut g, mut w) = (got.lines(), want.lines());
    for n in 1.. {
        match (g.next(), w.next()) {
            (None, None) => return "trailing newline".into(),
            (a, b) if a == b => continue,
            (a, b) => {
                return format!(
                    "line {n}: rust {:?} | python {:?}",
                    a.unwrap_or("<end>").trim(),
                    b.unwrap_or("<end>").trim()
                )
            }
        }
    }
    unreachable!()
}

fn compare(listing: &Path, reference: &Path, stages: &Stages, topts: &TranslateOptions) -> Outcome {
    let name = listing
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let want = std::fs::read_to_string(reference.join(format!("{name}.spvasm")));
    let res = translate_with(listing, stages, topts);
    // SR_XLATE_REASONS=1: print each refused program with the Rust port's full reason.
    if let Err(e) = &res {
        if pl6_env::var_os("SR_XLATE_REASONS").is_some() {
            eprintln!("refused {name}: {}", e.0);
        }
    }
    let text = match res {
        Ok(t) => t,
        Err(e) if want.is_err() => {
            return Outcome::BothRefused(
                e.0.split_whitespace().take(3).collect::<Vec<_>>().join(" "),
            )
        }
        Err(e) => {
            let reason = e.0;
            // Group by the reason's leading words, not every operand.
            let key: String = reason
                .split_whitespace()
                .take(3)
                .collect::<Vec<_>>()
                .join(" ");
            return Outcome::Unsupported(key);
        }
    };
    let Ok(want) = want else {
        return Outcome::RustOnly(validate(&name, &text));
    };
    if text != want {
        // SR_XLATE_DUMP=<dir>: keep the Rust text of a different program for a diff against the reference.
        if let Some(dir) = pl6_env::var_os("SR_XLATE_DUMP") {
            let _ = std::fs::write(
                std::path::Path::new(&dir).join(format!("{name}.spvasm")),
                &text,
            );
        }
        if let Some(bug) = intended(listing, &text, &want) {
            return Outcome::Intended(bug, first_diff(&text, &want));
        }
        return Outcome::Different(first_diff(&text, &want));
    }
    match std::fs::read(reference.join(format!("{name}.spv"))) {
        Ok(spv) => match asm::assemble_as(&text, "vulkan1.2", asm::Generator::SpirvAs) {
            Ok(bytes) if bytes == spv => Outcome::Identical,
            Ok(_) => Outcome::Different("same text, different .spv bytes".into()),
            Err(e) => Outcome::Different(format!("same text, Rust assembler: {e}")),
        },
        Err(_) => {
            Outcome::Different("same text, python's module failed validation (no .spv)".into())
        }
    }
}

/// Assembles `text` and runs `spirv-val` on it with the Python translator's flags.
fn validate(name: &str, text: &str) -> Result<(), String> {
    let bytes = asm::assemble_as(text, "vulkan1.2", asm::Generator::SpirvAs)
        .map_err(|e| format!("assembler: {e}"))?;
    let path = std::env::temp_dir().join(format!("check_xlate_{}_{name}.spv", std::process::id()));
    std::fs::write(&path, &bytes).map_err(|e| e.to_string())?;
    let out = Command::new("spirv-val")
        .args([
            "--target-env",
            "vulkan1.2",
            "--allow-offset-texture-operand",
        ])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    let out = out.map_err(|e| format!("spirv-val: {e}"))?;
    if out.status.success() {
        return Ok(());
    }
    let msg =
        String::from_utf8_lossy(&out.stderr).to_string() + &String::from_utf8_lossy(&out.stdout);
    Err(msg
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("spirv-val failed")
        .to_string())
}

/// Runs Python's translator on the root, in `jobs` shards, into `reference`.
fn make_reference(opts: &Options, tool: &Path) -> Result<()> {
    std::fs::create_dir_all(&opts.reference)?;
    let disasm = opts.root.join("disasm");
    let shards = opts.jobs.max(1);
    let children: Vec<_> = (0..shards)
        .map(|i| {
            Command::new(&opts.python)
                .arg("-I")
                .arg(tool)
                .arg(&disasm)
                .arg("--out")
                .arg(&opts.reference)
                .args(opts.wave64_emulate.then_some("--wave64-emulate"))
                .arg("--shard")
                .arg(format!("{i}/{shards}"))
                .stdout(std::process::Stdio::null())
                .spawn()
                .with_context(|| format!("starting {}", opts.python))
        })
        .collect::<Result<_>>()?;
    for mut c in children {
        let status = c.wait()?;
        if !status.success() {
            bail!("python translator failed: {status}");
        }
    }
    Ok(())
}

/// Compares every listing of the root.
pub fn run(opts: &Options) -> Result<Totals> {
    if !opts.reference.is_dir() {
        let Some(tool) = &opts.python_tool else {
            bail!(
                "{} does not exist (pass --python-tool to make it)",
                opts.reference.display()
            );
        };
        make_reference(opts, tool)?;
    }
    let disasm = opts.root.join("disasm");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&disasm)
        .with_context(|| format!("listing {}", disasm.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "s"))
        .collect();
    files.sort();
    // SR_XLATE_ONLY=<name>,<name>: compare only these programs (by file stem).
    if let Ok(only) = pl6_env::var("SR_XLATE_ONLY") {
        let want: Vec<&str> = only.split(',').map(str::trim).collect();
        files.retain(|f| {
            f.file_stem()
                .is_some_and(|s| want.contains(&s.to_string_lossy().as_ref()))
        });
    }
    if let Some(n) = opts.limit {
        files.truncate(n);
    }
    let stages = Stages::load(&opts.root);
    let topts = TranslateOptions {
        // Python has no wave64 graphics emulation: --wave64-emulate only changes compute and mesh shaders there.
        wave64_graphics_emulate: false,
        wave64_emulate: opts.wave64_emulate,
        // Python has no lane-local lowering.
        wave64_lane_local: None,
        wave64_lane_local_dispatcher: false,
        // Python's spelling: the compact one is checked against this one, not against Python.
        compact: false,
        tw64: false,
        sbound: false,
        noinline: false,
        outline: false,
        forward: false,
    };
    let next = AtomicUsize::new(0);
    let results = Mutex::new(Vec::with_capacity(files.len()));
    std::thread::scope(|s| {
        for _ in 0..opts.jobs.max(1) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(f) = files.get(i) else { break };
                let out = compare(f, &opts.reference, &stages, &topts);
                results.lock().expect("results").push((i, out));
            });
        }
    });
    let mut results = results.into_inner().expect("results");
    results.sort_by_key(|(i, _)| *i);
    let mut t = Totals::default();
    for (i, out) in results {
        t.programs += 1;
        match out {
            Outcome::Identical => t.identical += 1,
            Outcome::BothRefused(r) => {
                t.both_refused += 1;
                *t.both_refused_reasons.entry(r).or_default() += 1;
            }
            Outcome::RustOnly(r) => {
                let name = files[i]
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                match r {
                    Ok(()) => t.rust_only_valid.push(name),
                    Err(e) => t.rust_only_invalid.push((name, e)),
                }
            }
            Outcome::Unsupported(r) => *t.unsupported.entry(r).or_default() += 1,
            Outcome::Intended(bug, d) => {
                let name = files[i]
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                t.intended.push((name, bug, d));
            }
            Outcome::Different(d) => {
                let name = files[i]
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                t.different.push((name, d));
            }
        }
    }
    Ok(t)
}
