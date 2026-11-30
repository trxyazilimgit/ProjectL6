//! Staged programs: the `fspx/<name>.code` + `fspx/<name>.json` pairs `tools/shader_library.py` (or
//! `shader-recompiler unpack`) writes.

use anyhow::{Context, Result};
use rdna2_decode::listing::{listing, Header};
use serde::Deserialize;
use std::path::{Path, PathBuf};

/// The parts of `fspx/<name>.json` the pipeline reads.
#[derive(Debug, Clone, Deserialize)]
pub struct Meta {
    /// The stage (`ps`, `vs`, `ms`, `cs`). A program carved from the FidelityFX DLL (`fspx_unpack`) has no
    /// `stage`: those are all compute.
    #[serde(default = "compute")]
    pub stage: String,
    /// The code range after the prologue.
    pub code: CodeRange,
    /// Compute programs: the dispatch state's wave32 flag.
    #[serde(default)]
    pub wave32: Option<bool>,
}

fn compute() -> String {
    "cs".into()
}

/// `code: {start, end}`: the decoded range of the `.code` file (`end` null when no `s_endpgm` was found).
#[derive(Debug, Clone, Deserialize)]
pub struct CodeRange {
    /// First instruction byte.
    pub start: usize,
    /// End of the code (exclusive).
    pub end: Option<usize>,
}

/// One staged program.
#[derive(Debug, Clone)]
pub struct Staged {
    /// Program name (`lib_ps_04927`).
    pub name: String,
    /// The `.code` file.
    pub code_path: PathBuf,
    /// Its metadata.
    pub meta: Meta,
}

impl Staged {
    /// The bytes of the code range, or `None` when the program has no code range.
    pub fn code(&self) -> Result<Option<(Vec<u8>, usize, usize)>> {
        let Some(end) = self.meta.code.end else {
            return Ok(None);
        };
        let bytes = std::fs::read(&self.code_path)
            .with_context(|| format!("reading {}", self.code_path.display()))?;
        let start = self.meta.code.start.min(bytes.len());
        let end = end.min(bytes.len());
        Ok(Some((bytes[start..end].to_vec(), start, end)))
    }
}

impl Staged {
    /// The `.s` listing of the program with the native decoder (what `disasm` writes), or `None` when the program
    /// has no code range.
    pub fn listing(&self) -> Result<Option<String>> {
        let Some((code, start, end)) = self.code()? else {
            return Ok(None);
        };
        let header = Header {
            name: &self.name,
            start,
            end,
            source: "fspx",
            mcpu: "gfx1013",
            wave64: self.meta.wave32 != Some(true),
            // Graphics programs have no wave32 flag: the translator decides their wave size and widens the
            // lane-mask operands itself (a pair here would drop the low SGPR of a wave32 program's compare).
            lane_mask_pairs: self.meta.wave32 == Some(false),
        };
        Ok(Some(listing(&header, &code)))
    }
}

/// Lists the staged programs of a folder (its `fspx/` subfolder, or the folder itself), sorted by name.
pub fn list(root: &Path) -> Result<Vec<Staged>> {
    let dir = if root.join("fspx").is_dir() {
        root.join("fspx")
    } else {
        root.to_path_buf()
    };
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&dir).with_context(|| format!("listing {}", dir.display()))? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let code_path = path.with_extension("code");
        if !code_path.is_file() {
            continue;
        }
        let text = std::fs::read_to_string(&path)?;
        let meta: Meta =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        out.push(Staged {
            name,
            code_path,
            meta,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}
