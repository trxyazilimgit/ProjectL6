//! `install`: merges a translation output folder (`index.json` + `<name>.spv`) into a runtime shader folder's
//! `index.json` (e.g. `work/shaders/spirv/libgfx`).
//!
//! The runtime's index is backed up first (`index.json.bak-<unix seconds>`). An entry the runtime already has is
//! kept unless `--replace`; an entry without the current ABI ([`rdna2_spirv::abi::stale_reason`]) is refused,
//! since its module may validate and still lose the device; an entry whose `.spv` is missing is skipped.

use super::translate::write_index;
use anyhow::{Context, Result};
use rdna2_spirv::abi;
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

/// Options of an install.
pub struct Options {
    /// The translation output folder.
    pub out: PathBuf,
    /// The runtime folder whose `index.json` receives the entries.
    pub spirv: PathBuf,
    /// Replace entries the runtime index already has.
    pub replace: bool,
    /// Only these programs.
    pub names: Option<Vec<String>>,
    /// Report what would happen without writing.
    pub dry_run: bool,
}

/// What an install did.
#[derive(Debug, Default)]
pub struct Report {
    /// Entries added.
    pub added: usize,
    /// Entries replaced (`--replace`).
    pub replaced: usize,
    /// Entries the runtime already had (kept).
    pub existing: usize,
    /// Entries refused for their ABI: name and reason.
    pub stale: Vec<(String, String)>,
    /// Entries without their `.spv`.
    pub missing: Vec<String>,
    /// Entries in the runtime index afterwards.
    pub total: usize,
    /// The backup written, if any.
    pub backup: Option<PathBuf>,
}

fn read_index(path: &Path) -> Result<Map<String, Value>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    match serde_json::from_str(text).with_context(|| format!("parsing {}", path.display()))? {
        Value::Object(m) => Ok(m),
        _ => anyhow::bail!("{} is not a JSON object", path.display()),
    }
}

/// Installs the output folder's entries.
pub fn run(opts: &Options) -> Result<Report> {
    let src = read_index(&opts.out.join("index.json"))?;
    let dst_path = opts.spirv.join("index.json");
    let mut dst = if dst_path.is_file() {
        read_index(&dst_path)?
    } else {
        Map::new()
    };
    let mut r = Report::default();
    let mut copies = Vec::new();
    for (name, entry) in &src {
        if opts.names.as_ref().is_some_and(|n| !n.contains(name)) {
            continue;
        }
        if let Some(why) = abi::stale_reason(entry) {
            r.stale.push((name.clone(), why));
            continue;
        }
        let spv = opts.out.join(format!("{name}.spv"));
        if !spv.is_file() {
            r.missing.push(name.clone());
            continue;
        }
        if dst.contains_key(name) {
            if !opts.replace {
                r.existing += 1;
                continue;
            }
            r.replaced += 1;
        } else {
            r.added += 1;
        }
        copies.push((spv, opts.spirv.join(format!("{name}.spv"))));
        dst.insert(name.clone(), entry.clone());
    }
    r.total = dst.len();
    if opts.dry_run || copies.is_empty() {
        return Ok(r);
    }
    std::fs::create_dir_all(&opts.spirv)
        .with_context(|| format!("creating {}", opts.spirv.display()))?;
    if dst_path.is_file() {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let backup = opts.spirv.join(format!("index.json.bak-{secs}"));
        std::fs::copy(&dst_path, &backup)
            .with_context(|| format!("backing up to {}", backup.display()))?;
        r.backup = Some(backup);
    }
    for (from, to) in &copies {
        std::fs::copy(from, to).with_context(|| format!("copying {}", from.display()))?;
    }
    write_index(&dst_path, &dst)?;
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installs_current_entries_only() {
        let base = std::env::temp_dir().join(format!("install_test_{}", std::process::id()));
        let (out, lib) = (base.join("out"), base.join("lib"));
        std::fs::create_dir_all(&out).unwrap();
        std::fs::create_dir_all(&lib).unwrap();
        let mut cur = abi::fields();
        cur["stage"] = "cs".into();
        let index =
            serde_json::json!({ "new": cur, "old": { "stage": "cs" }, "have": cur, "nospv": cur });
        std::fs::write(out.join("index.json"), index.to_string()).unwrap();
        for n in ["new", "old", "have"] {
            std::fs::write(out.join(format!("{n}.spv")), b"x").unwrap();
        }
        std::fs::write(lib.join("index.json"), r#"{"have": {"stage": "cs"}}"#).unwrap();
        let opts = Options {
            out: out.clone(),
            spirv: lib.clone(),
            replace: false,
            names: None,
            dry_run: false,
        };
        let r = run(&opts).unwrap();
        let after = read_index(&lib.join("index.json")).unwrap();
        let backup_ok = r.backup.as_ref().is_some_and(|b| b.is_file());
        std::fs::remove_dir_all(&base).unwrap();
        assert_eq!(
            (r.added, r.existing, r.stale.len(), r.missing.len()),
            (1, 1, 1, 1)
        );
        assert!(backup_ok);
        assert_eq!(after.len(), 2);
        assert!(abi::stale_reason(&after["new"]).is_none());
    }
}
