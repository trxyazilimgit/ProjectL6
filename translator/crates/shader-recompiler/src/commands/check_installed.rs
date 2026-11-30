//! `check-installed`: finds installed shaders built against an older runtime ABI.
//!
//! Every `index.json` under the folder (the folder's own and those of its subfolders, e.g. `libgfx/`, `lib/`)
//! maps a program name to its entry. An entry without an `abi` field, or with one other than
//! [`rdna2_spirv::abi::ABI_VERSION`], is stale: its SPIR-V may validate and still fault on the current runtime, so
//! it has to be translated again.

use anyhow::{Context, Result};
use rdna2_spirv::abi;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The result for one `index.json`.
#[derive(Debug, Default)]
pub struct IndexReport {
    /// The index file.
    pub path: PathBuf,
    /// Entries at the current ABI.
    pub current: usize,
    /// Stale entries: name and reason.
    pub stale: Vec<(String, String)>,
    /// Stale entries whose module reads memory as `heap_base + VA` without the title address window: they fault
    /// on the current runtime as soon as they read a V# or constant in title memory.
    pub pre_window: Vec<String>,
}

/// What a module's words say about how it reaches Xbox addresses.
#[derive(Debug, PartialEq, Eq)]
pub enum Addressing {
    /// No PhysicalStorageBufferAddresses: the module reads no Xbox address.
    NoMemory,
    /// Reads the title address window header (the uint constant [`TITLE_WINDOW_HEADER`]).
    Window,
    /// Physical storage buffer addresses without the window: `heap_base + VA` only.
    PreWindow,
}

/// heap_base + this byte offset holds the title address window header (`TITLE_WINDOW_HEADER` in rdna2spirv.py).
pub const TITLE_WINDOW_HEADER: u32 = 0x10000 - 32;

/// Classifies a SPIR-V module by its capabilities and constants; `None` when the words are not a module.
pub fn addressing(words: &[u32]) -> Option<Addressing> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return None;
    }
    let (mut psb, mut window) = (false, false);
    let mut i = 5;
    while i < words.len() {
        let (op, len) = (words[i] & 0xFFFF, (words[i] >> 16) as usize);
        if len == 0 || i + len > words.len() {
            return None;
        }
        match op {
            // OpCapability PhysicalStorageBufferAddresses
            17 if len == 2 && words[i + 1] == 5347 => psb = true,
            // OpConstant <type> <id> <value>
            43 if len == 4 && words[i + 3] == TITLE_WINDOW_HEADER => window = true,
            // OpFunction: the declarations are over.
            54 => break,
            _ => {}
        }
        i += len;
    }
    Some(match (psb, window) {
        (false, _) => Addressing::NoMemory,
        (true, true) => Addressing::Window,
        (true, false) => Addressing::PreWindow,
    })
}

/// The module an entry names (`file`, else `<name>.spv` next to the index).
fn module_words(index: &Path, name: &str, entry: &serde_json::Value) -> Option<Vec<u32>> {
    let file = entry
        .get("file")
        .and_then(serde_json::Value::as_str)
        .map_or_else(|| format!("{name}.spv"), str::to_string);
    let bytes = std::fs::read(index.parent()?.join(file)).ok()?;
    if bytes.len() % 4 != 0 {
        return None;
    }
    Some(
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

/// All `index.json` files at or below `dir`, sorted.
fn indexes(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    let mut work = vec![dir.to_path_buf()];
    while let Some(d) = work.pop() {
        for e in std::fs::read_dir(&d).with_context(|| format!("listing {}", d.display()))? {
            let p = e?.path();
            if p.is_dir() {
                work.push(p);
            } else if p.file_name().is_some_and(|n| n == "index.json") {
                out.push(p);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Checks one index's entries against the current ABI.
pub fn check_index(path: &Path) -> Result<IndexReport> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let entries: BTreeMap<String, serde_json::Value> =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    let mut r = IndexReport {
        path: path.to_path_buf(),
        ..IndexReport::default()
    };
    for (name, entry) in entries {
        match abi::stale_reason(&entry) {
            None => r.current += 1,
            Some(why) => {
                if module_words(path, &name, &entry)
                    .and_then(|w| addressing(&w))
                    .is_some_and(|a| a == Addressing::PreWindow)
                {
                    r.pre_window.push(name.clone());
                }
                r.stale.push((name, why));
            }
        }
    }
    Ok(r)
}

/// Checks every index at or below `dir`.
pub fn run(dir: &Path) -> Result<Vec<IndexReport>> {
    indexes(dir)?.iter().map(|p| check_index(p)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_entries_without_the_current_abi() {
        let dir = std::env::temp_dir().join(format!("check_installed_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("lib")).unwrap();
        let current = abi::fields();
        let index = serde_json::json!({ "old": { "file": "old.spv" }, "new": current, "older": { "abi": 0 } });
        std::fs::write(dir.join("lib/index.json"), index.to_string()).unwrap();
        let reports = run(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].current, 1);
        let names: Vec<&str> = reports[0].stale.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["old", "older"]);
    }

    fn module(psb: bool, window: bool) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0500, 0, 100, 0];
        w.extend([(2 << 16) | 17, 1]);
        if psb {
            w.extend([(2 << 16) | 17, 5347]);
        }
        w.extend([(4 << 16) | 21, 2, 32, 0]);
        w.extend([(4 << 16) | 43, 2, 3, if window { TITLE_WINDOW_HEADER } else { 7 }]);
        w.extend([(5 << 16) | 54, 1, 4, 0, 5]);
        w
    }

    #[test]
    fn tells_pre_window_modules_apart() {
        assert_eq!(addressing(&module(false, false)), Some(Addressing::NoMemory));
        assert_eq!(addressing(&module(true, true)), Some(Addressing::Window));
        assert_eq!(addressing(&module(true, false)), Some(Addressing::PreWindow));
        assert_eq!(addressing(&[1, 2, 3]), None);
    }
}
