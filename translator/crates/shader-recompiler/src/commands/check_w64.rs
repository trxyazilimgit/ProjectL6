//! `check-w64`: translates every wave64 vertex, pixel and geometry shader of a root with the wave64 graphics emulation
//! (`rdna2_spirv::gen::lanes`), assembles each module and runs `spirv-val` on it, and counts how many of the
//! programs Python's translator rated tier C (inexact on 32-wide subgroups) are now translated exactly.

use anyhow::{Context, Result};
use rdna2_spirv::asm;
use rdna2_spirv::inputs::Stages;
use rdna2_spirv::translate::{translate_full, Options as XOptions};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Options of a check.
pub struct Options {
    /// The root with `disasm/`.
    pub root: PathBuf,
    /// The Python translator's output folder for this root, for its `wave64_graphics` tiers (optional).
    pub reference: Option<PathBuf>,
    /// Where to keep the modules (`<name>.spvasm`, `<name>.spv`); a temporary folder when absent.
    pub out: Option<PathBuf>,
    /// The validator.
    pub spirv_val: String,
    /// Check at most N programs.
    pub limit: Option<usize>,
    /// Worker threads.
    pub jobs: usize,
}

/// Totals of a check.
#[derive(Debug, Default)]
pub struct Totals {
    /// Wave64 VS/PS programs looked at.
    pub wave64_graphics: usize,
    /// Of those, translated with the emulation and valid.
    pub exact: usize,
    /// Refusal reasons (first words) and counts.
    pub refused: BTreeMap<String, usize>,
    /// Modules that failed to assemble or validate, with the first error line.
    pub invalid: Vec<(String, String)>,
    /// Each refused program and its whole reason.
    pub refused_programs: Vec<(String, String)>,
    /// Python's tier of each program (from the reference) -> (programs, exact now).
    pub by_tier: BTreeMap<String, (usize, usize)>,
}

enum Outcome {
    NotWave64Graphics,
    Exact,
    Refused(String, String),
    Invalid(String),
}

/// `wave64_graphics` tiers in the reference's index files.
fn tiers(reference: &Path) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let Ok(dir) = std::fs::read_dir(reference) else {
        return out;
    };
    for e in dir.flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        if !(n.starts_with("index") && n.ends_with(".json")) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(e.path()) else {
            continue;
        };
        let Ok(Value::Object(m)) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        for (k, v) in m {
            if let Some(t) = v.get("wave64_graphics").and_then(Value::as_str) {
                out.insert(k, t.to_string());
            }
        }
    }
    out
}

fn check(listing: &Path, stages: &Stages, out: &Path, spirv_val: &str) -> Outcome {
    let name = listing
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let opts = XOptions {
        wave64_graphics_emulate: true,
        ..Default::default()
    };
    let t = match translate_full(listing, stages, &opts) {
        Ok(t) => t,
        Err(e) => {
            let st = stages.stage_of(&name);
            if !["vs", "ps", "gs"].contains(&st.as_str()) {
                return Outcome::NotWave64Graphics;
            }
            let key: String = e.0.split_whitespace().take(3).collect::<Vec<_>>().join(" ");
            return Outcome::Refused(key, e.0);
        }
    };
    if !(t.wave64 && ["vs", "ps", "gs"].contains(&t.stage.as_str())) {
        return Outcome::NotWave64Graphics;
    }
    let bytes = match asm::assemble_as(&t.text, "vulkan1.2", asm::Generator::SpirvAs) {
        Ok(b) => b,
        Err(e) => return Outcome::Invalid(format!("assembler: {e}")),
    };
    let spv = out.join(format!("{name}.spv"));
    if let Err(e) = std::fs::write(out.join(format!("{name}.spvasm")), &t.text)
        .and_then(|()| std::fs::write(&spv, &bytes))
    {
        return Outcome::Invalid(format!("writing: {e}"));
    }
    match Command::new(spirv_val)
        .args([
            "--target-env",
            "vulkan1.2",
            "--allow-offset-texture-operand",
        ])
        .arg(&spv)
        .output()
    {
        Ok(o) if o.status.success() => Outcome::Exact,
        Ok(o) => {
            let err = String::from_utf8_lossy(&o.stderr);
            Outcome::Invalid(err.lines().next().unwrap_or("spirv-val failed").to_string())
        }
        Err(e) => Outcome::Invalid(format!("running {spirv_val}: {e}")),
    }
}

/// Checks every listing of the root.
pub fn run(opts: &Options) -> Result<Totals> {
    let disasm = opts.root.join("disasm");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&disasm)
        .with_context(|| format!("listing {}", disasm.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "s"))
        .collect();
    files.sort();
    if let Some(n) = opts.limit {
        files.truncate(n);
    }
    let tmp;
    let out = match &opts.out {
        Some(o) => o.clone(),
        None => {
            tmp = std::env::temp_dir().join(format!("check-w64-{}", std::process::id()));
            tmp
        }
    };
    std::fs::create_dir_all(&out).with_context(|| format!("creating {}", out.display()))?;
    let stages = Stages::load(&opts.root);
    let next = AtomicUsize::new(0);
    let results = Mutex::new(Vec::with_capacity(files.len()));
    std::thread::scope(|s| {
        for _ in 0..opts.jobs.max(1) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(f) = files.get(i) else { break };
                let o = check(f, &stages, &out, &opts.spirv_val);
                results.lock().expect("results").push((i, o));
            });
        }
    });
    if opts.out.is_none() {
        let _ = std::fs::remove_dir_all(&out);
    }
    let tier = opts.reference.as_deref().map(tiers).unwrap_or_default();
    let mut results = results.into_inner().expect("results");
    results.sort_by_key(|(i, _)| *i);
    let mut t = Totals::default();
    for (i, o) in results {
        let name = files[i]
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        // A program Python rated is wave64 graphics even when the Rust port refuses it before it knows.
        let rated = tier.get(&name).cloned();
        let exact = match o {
            Outcome::NotWave64Graphics if rated.is_none() => continue,
            Outcome::NotWave64Graphics => {
                *t.refused.entry("not wave64 VS/PS here".into()).or_default() += 1;
                false
            }
            Outcome::Exact => {
                t.exact += 1;
                true
            }
            Outcome::Refused(..) if rated.is_none() && !tier.is_empty() => continue,
            Outcome::Refused(r, full) => {
                t.refused_programs.push((name.clone(), full));
                *t.refused.entry(r).or_default() += 1;
                false
            }
            Outcome::Invalid(e) => {
                t.invalid.push((name.clone(), e));
                false
            }
        };
        t.wave64_graphics += 1;
        let e = t
            .by_tier
            .entry(rated.unwrap_or_else(|| "unrated".into()))
            .or_default();
        e.0 += 1;
        if exact {
            e.1 += 1;
        }
    }
    Ok(t)
}
