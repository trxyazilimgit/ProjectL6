//! `check-asm`: assembles every `<name>.spvasm` of a folder with the Rust assembler and compares the words with
//! the `<name>.spv` the translator wrote next to it (with `spirv-as` or `tools/spirv_asm.py`).

use anyhow::{Context, Result};
use rdna2_spirv::asm;
use std::path::Path;

/// Totals of a check.
#[derive(Debug, Default)]
pub struct Totals {
    /// `.spvasm` files with a `.spv` beside them.
    pub pairs: usize,
    /// Byte-identical results.
    pub identical: usize,
    /// Different results (first few names kept).
    pub different: Vec<String>,
    /// Text the Rust assembler refused.
    pub refused: Vec<(String, String)>,
}

/// Compares every pair in `dir`. The `.spv` came from `spirv-as` when `spirv_as` is set (its generator word),
/// from `tools/spirv_asm.py` otherwise.
pub fn run(dir: &Path, target_env: &str, spirv_as: bool) -> Result<Totals> {
    let generator = if spirv_as {
        asm::Generator::SpirvAs
    } else {
        asm::Generator::Python
    };
    let mut t = Totals::default();
    let mut names: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("listing {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().is_some_and(|e| e == "spvasm") && p.with_extension("spv").is_file()
        })
        .collect();
    names.sort();
    for path in names {
        t.pairs += 1;
        let name = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let text = std::fs::read_to_string(&path)?;
        let want = std::fs::read(path.with_extension("spv"))?;
        match asm::assemble_as(&text, target_env, generator) {
            Ok(got) if got == want => t.identical += 1,
            Ok(_) => t.different.push(name),
            Err(e) => t.refused.push((name, e.to_string())),
        }
    }
    Ok(t)
}
