//! `disasm`: writes `disasm/<name>.s` listings of staged programs with the native decoder.

use crate::corpus;
use anyhow::{Context, Result};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Writes the listing of every staged program of `root` to `out` (default `root/disasm`). Returns the number of
/// listings written.
pub fn run(root: &Path, out: &Path, jobs: usize, names: Option<&[String]>) -> Result<usize> {
    let mut programs = corpus::list(root)?;
    if let Some(names) = names {
        programs.retain(|p| names.contains(&p.name));
    }
    std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    let next = AtomicUsize::new(0);
    let written = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..jobs.max(1))
            .map(|_| {
                s.spawn(|| -> Result<()> {
                    while let Some(p) = programs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let Some(text) = p.listing()? else {
                            continue;
                        };
                        let path = out.join(format!("{}.s", p.name));
                        std::fs::write(&path, text)
                            .with_context(|| format!("writing {}", path.display()))?;
                        written.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(())
                })
            })
            .collect();
        workers
            .into_iter()
            .try_for_each(|w| w.join().expect("worker panicked"))
    })?;
    Ok(written.into_inner())
}
