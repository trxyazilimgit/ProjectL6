//! `coverage`: how much of each corpus the Rust translator handles, per stage, with the top refusal reasons — the
//! progress dashboard of the port. Nothing is written unless `--json` names a report file.

use super::translate::{self, Outcome};
use anyhow::Result;
use rdna2_spirv::inputs::Stages;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Counts of one stage.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct Counts {
    /// Programs with code.
    pub programs: usize,
    /// Translated and assembled.
    pub translated: usize,
    /// spirv-val rejected the module (`--validate`).
    pub invalid: usize,
    /// Refused.
    pub refused: usize,
}

/// The coverage of one root.
#[derive(Debug, Default, serde::Serialize)]
pub struct RootCoverage {
    /// The root.
    pub root: PathBuf,
    /// Counts per stage.
    pub stages: BTreeMap<String, Counts>,
    /// Refusal reasons (grouped by [`translate::reason_key`]) and counts.
    pub reasons: BTreeMap<String, usize>,
    /// Programs without a code range.
    pub no_code: usize,
}

/// Options of a coverage run.
pub struct Options {
    /// Worker threads.
    pub jobs: usize,
    /// At most N programs per root.
    pub limit: Option<usize>,
    /// Validate translated modules with this spirv-val (written to `scratch`).
    pub spirv_val: Option<PathBuf>,
    /// Folder for the modules spirv-val reads.
    pub scratch: PathBuf,
    /// Translate as `translate --wave64-emulate` does.
    pub wave64_emulate: bool,
    /// Refuse a program whose translation takes longer.
    pub timeout: Option<std::time::Duration>,
}

/// Measures one root.
pub fn root(root: &Path, opts: &Options) -> Result<RootCoverage> {
    let stages = std::sync::Arc::new(Stages::load(root));
    let mut jobs = translate::jobs(root, &stages)?;
    if let Some(n) = opts.limit {
        jobs.truncate(n);
    }
    if opts.spirv_val.is_some() {
        std::fs::create_dir_all(&opts.scratch)?;
    }
    let cov = Mutex::new(RootCoverage {
        root: root.to_path_buf(),
        ..Default::default()
    });
    translate::parallel(
        &jobs,
        |j| &j.name,
        opts.jobs,
        "coverage",
        |job| -> Result<()> {
            let out = translate::process(root, job, &stages, opts.wave64_emulate, opts.timeout)?;
            let verdict = match (&out, &opts.spirv_val) {
                (Outcome::Translated { spv, .. }, Some(sv)) => {
                    let p = opts.scratch.join(format!("{}.spv", job.name));
                    std::fs::write(&p, spv)?;
                    let v = translate::validate(sv, &p);
                    let _ = std::fs::remove_file(&p);
                    v.err()
                }
                _ => None,
            };
            let mut c = cov.lock().expect("coverage");
            if matches!(out, Outcome::NoCode) {
                c.no_code += 1;
                return Ok(());
            }
            let st = c.stages.entry(job.stage.clone()).or_default();
            st.programs += 1;
            match out {
                Outcome::Translated { .. } => {
                    st.translated += 1;
                    if let Some(e) = verdict {
                        st.invalid += 1;
                        *c.reasons.entry(format!("INVALID: {e}")).or_default() += 1;
                    }
                }
                Outcome::Refused(e) => {
                    st.refused += 1;
                    *c.reasons.entry(translate::reason_key(&e)).or_default() += 1;
                }
                Outcome::NoCode => {}
            }
            Ok(())
        },
    )?;
    Ok(cov.into_inner().expect("coverage"))
}

/// Prints one root's table and its top reasons.
pub fn print(c: &RootCoverage, top: usize) {
    println!("{}", c.root.display());
    println!(
        "  {:<6} {:>8} {:>10} {:>8} {:>8} {:>7}",
        "stage", "programs", "translated", "invalid", "refused", "rust %"
    );
    let mut sum = Counts::default();
    for (stage, n) in &c.stages {
        row(stage, n);
        sum.programs += n.programs;
        sum.translated += n.translated;
        sum.invalid += n.invalid;
        sum.refused += n.refused;
    }
    if c.stages.len() > 1 {
        row("all", &sum);
    }
    if c.no_code > 0 {
        println!("  ({} programs without a code range)", c.no_code);
    }
    let mut reasons: Vec<_> = c.reasons.iter().collect();
    reasons.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    for (r, n) in reasons.iter().take(top) {
        println!("  {n:6}  {r}");
    }
}

fn row(stage: &str, n: &Counts) {
    let ok = n.translated - n.invalid;
    let pct = if n.programs == 0 {
        0.0
    } else {
        100.0 * ok as f64 / n.programs as f64
    };
    println!(
        "  {:<6} {:>8} {:>10} {:>8} {:>8} {:>6.1}%",
        stage, n.programs, n.translated, n.invalid, n.refused, pct
    );
}
