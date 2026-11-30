//! Installing into and reverting an installed tree, compatible with `install_s.py` / `revert_s.py`: the same
//! CHANGED list (`CHANGED_S.txt`: one row per replacement, `\treverted` appended on revert), the same backup
//! folder (`_S_backup\<sub>\<name>.spv` + `index_prev.json`: the state before the first replacement of a module
//! that was not a hard link to the reference tree), and never a write through a hard link: a module is written to
//! a temporary file in the same folder and renamed over the old name; an index is written to `index.json.tmp`
//! and renamed.

use super::programs::{key_of, read_index};
use super::pyjson;
use anyhow::{Context, Result};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

/// The CHANGED list's header (`install_s.py`'s).
pub const CHANGED_HEADER: &str = "# program\tprev_bytes\tnew_bytes\tprev_from\twave_reduce\tscalar_spill_slots\twave64_mode\tmesh_user_data_shift\tnote\n";

/// The installed tree's layout.
pub struct Layout {
    /// The reference tree's `spirv` folder (what hard links point to; revert's fallback).
    pub reference: PathBuf,
    /// The installed tree's `spirv` folder.
    pub spirv: PathBuf,
    /// Backup folder.
    pub backup: PathBuf,
    /// CHANGED list.
    pub changed: PathBuf,
}

/// Writes `index` as the install scripts did (temporary file + rename).
pub fn save_index(path: &Path, index: &Map<String, Value>) -> Result<()> {
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    std::fs::write(&tmp, pyjson::dump_file(&Value::Object(index.clone())))
        .with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("renaming to {}", path.display()))
}

/// Writes `data` to `dst` through a temporary file in the same folder and a rename (a hard link at `dst` keeps
/// its other names' contents).
pub fn write_replace(dst: &Path, data: &[u8]) -> Result<()> {
    let name = dst.file_name().unwrap_or_default().to_string_lossy();
    let tmp = dst.with_file_name(format!(".{name}.pl6tmp"));
    std::fs::write(&tmp, data).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, dst).with_context(|| format!("renaming to {}", dst.display()))
}

/// Whether `a` and `b` are one file (hard links share size, modification and creation times).
pub fn same_file(a: &Path, b: &Path) -> bool {
    let (Ok(x), Ok(y)) = (std::fs::metadata(a), std::fs::metadata(b)) else {
        return false;
    };
    x.len() == y.len()
        && x.modified().ok() == y.modified().ok()
        && x.created().ok() == y.created().ok()
        && std::fs::read(a).ok() == std::fs::read(b).ok()
}

/// The keys of the CHANGED list's rows that are not reverted.
pub fn live_keys(changed: &Path) -> HashSet<String> {
    std::fs::read_to_string(changed)
        .map(|t| {
            t.lines()
                .skip(1)
                .filter(|r| !r.is_empty() && !r.ends_with("\treverted"))
                .map(|r| r.split('\t').next().unwrap_or_default().to_string())
                .collect()
        })
        .unwrap_or_default()
}

/// `install_s.mode(e)`.
pub fn mode(e: &Map<String, Value>) -> &'static str {
    let t = |k: &str| e.get(k).is_some_and(|v| !matches!(v, Value::Null | Value::Bool(false)));
    if !t("wave64") {
        "wave32"
    } else if t("wave64_lane_local") {
        "lane-local"
    } else if t("wave64_emulated") || t("wave64_graphics_emulated") {
        "emulated"
    } else {
        "native64"
    }
}

/// One module to install.
pub struct Item {
    /// Folder.
    pub sub: String,
    /// Name.
    pub name: String,
    /// The new module (staged on disk next to the tree).
    pub staged: PathBuf,
    /// The new index entry.
    pub entry: Map<String, Value>,
}

/// Installs `items`; returns the CHANGED rows written (`key`, row).
pub fn install(l: &Layout, items: Vec<Item>, note: &str) -> Result<Vec<(String, String)>> {
    let mine = live_keys(&l.changed);
    let mut by_sub: BTreeMap<String, Vec<Item>> = BTreeMap::new();
    for it in items {
        by_sub.entry(it.sub.clone()).or_default().push(it);
    }
    let mut rows = Vec::new();
    for (s, items) in by_sub {
        let ip = l.spirv.join(&s).join("index.json");
        let mut idx = read_index(&ip)?;
        let prevp = l.backup.join(&s).join("index_prev.json");
        let mut prev = if prevp.is_file() { read_index(&prevp)? } else { Map::new() };
        let prev_len = prev.len();
        for it in items {
            let key = key_of(&s, &it.name);
            let dst = l.spirv.join(&s).join(format!("{}.spv", it.name));
            let exists = dst.is_file();
            let linked = exists && same_file(&dst, &l.reference.join(&s).join(format!("{}.spv", it.name)));
            let old_size = std::fs::metadata(&dst).map_or(0, |m| m.len());
            if exists && !linked && !mine.contains(&key) {
                let b = l.backup.join(&s).join(format!("{}.spv", it.name));
                if !b.exists() {
                    std::fs::create_dir_all(b.parent().expect("parent"))?;
                    std::fs::copy(&dst, &b).with_context(|| format!("backing up {}", dst.display()))?;
                    if let Some(e) = idx.get(&it.name) {
                        prev.insert(it.name.clone(), e.clone());
                    }
                }
            }
            // The staged file sits next to the tree: a rename replaces the name, never the linked contents.
            std::fs::rename(&it.staged, &dst).or_else(|_| -> Result<()> {
                let data = std::fs::read(&it.staged)?;
                write_replace(&dst, &data)?;
                let _ = std::fs::remove_file(&it.staged);
                Ok(())
            })?;
            let new_size = std::fs::metadata(&dst).map_or(0, |m| m.len());
            let e = &it.entry;
            let wr = match e.get("wave_reduce") {
                Some(Value::Object(m)) if !m.is_empty() => m
                    .iter()
                    .map(|(k, v)| format!("{k}={}", pyjson::py_str(v)))
                    .collect::<Vec<_>>()
                    .join(","),
                _ => "-".into(),
            };
            let col = |k: &str| e.get(k).map_or("-".into(), pyjson::py_str);
            rows.push((
                key.clone(),
                [
                    key,
                    old_size.to_string(),
                    new_size.to_string(),
                    if !exists { "none" } else if linked { "v2" } else { "v2w" }.into(),
                    wr,
                    col("scalar_spill_slots"),
                    mode(e).into(),
                    col("mesh_user_data_shift"),
                    note.into(),
                ]
                .join("\t"),
            ));
            idx.insert(it.name, Value::Object(it.entry));
        }
        save_index(&ip, &idx)?;
        if prev.len() != prev_len {
            std::fs::create_dir_all(l.backup.join(&s))?;
            save_index(&prevp, &prev)?;
        }
    }
    if !rows.is_empty() {
        use std::io::Write;
        let new_file = !l.changed.exists();
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&l.changed)
            .with_context(|| format!("opening {}", l.changed.display()))?;
        if new_file {
            f.write_all(CHANGED_HEADER.as_bytes())?;
        }
        let text: String = rows.iter().map(|(_, r)| format!("{r}\n")).collect();
        f.write_all(text.as_bytes())?;
    }
    Ok(rows)
}

/// PL6 (Q3) `--entry-only`: replaces the index entries of `(sub, name)` and nothing else (no module, backup or
/// CHANGED row). Returns the count.
pub fn install_entries(l: &Layout, items: Vec<(String, String, Map<String, Value>)>) -> Result<usize> {
    let mut by_sub: BTreeMap<String, Vec<(String, Map<String, Value>)>> = BTreeMap::new();
    let n = items.len();
    for (s, name, e) in items {
        by_sub.entry(s).or_default().push((name, e));
    }
    for (s, items) in by_sub {
        let ip = l.spirv.join(&s).join("index.json");
        let mut idx = read_index(&ip)?;
        for (name, e) in items {
            idx.insert(name, Value::Object(e));
        }
        save_index(&ip, &idx)?;
    }
    Ok(n)
}

/// Reverts the live CHANGED rows of `keys` (`None`: all): a backed-up module comes back with its earlier entry,
/// any other is hard-linked to the reference module again with the reference entry. Returns the keys reverted.
pub fn revert(l: &Layout, keys: Option<&HashSet<String>>) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(&l.changed).with_context(|| format!("reading {}", l.changed.display()))?;
    let rows: Vec<&str> = text.lines().collect();
    let live = live_keys(&l.changed);
    let mut todo: Vec<String> = Vec::new();
    for r in rows.iter().skip(1) {
        let k = r.split('\t').next().unwrap_or_default();
        if live.contains(k) && keys.is_none_or(|ks| ks.contains(k)) && !todo.iter().any(|t| t == k) {
            todo.push(k.to_string());
        }
    }
    let mut by_sub: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for k in &todo {
        let (s, n) = k.split_once('/').unwrap_or(("", k));
        by_sub.entry(s.to_string()).or_default().push(n.to_string());
    }
    for (s, names) in &by_sub {
        let ip = l.spirv.join(s).join("index.json");
        let mut idx = read_index(&ip)?;
        let v2 = read_index(&l.reference.join(s).join("index.json"))?;
        let prevp = l.backup.join(s).join("index_prev.json");
        let prev = if prevp.is_file() { read_index(&prevp)? } else { Map::new() };
        for n in names {
            let dst = l.spirv.join(s).join(format!("{n}.spv"));
            let b = l.backup.join(s).join(format!("{n}.spv"));
            let _ = std::fs::remove_file(&dst);
            if b.exists() && prev.contains_key(n) {
                std::fs::copy(&b, &dst).with_context(|| format!("restoring {}", dst.display()))?;
                idx.insert(n.clone(), prev[n].clone());
            } else {
                let src = l.reference.join(s).join(format!("{n}.spv"));
                std::fs::hard_link(&src, &dst)
                    .with_context(|| format!("linking {} to {}", dst.display(), src.display()))?;
                match v2.get(n) {
                    Some(e) => idx.insert(n.clone(), e.clone()),
                    None => idx.remove(n),
                };
            }
        }
        save_index(&ip, &idx)?;
    }
    let ks: HashSet<&str> = todo.iter().map(String::as_str).collect();
    let mut out = String::new();
    for r in &rows {
        let k = r.split('\t').next().unwrap_or_default();
        out.push_str(r);
        if ks.contains(k) && !r.ends_with("\treverted") && !r.starts_with('#') {
            out.push_str("\treverted");
        }
        out.push('\n');
    }
    let tmp = PathBuf::from(format!("{}.tmp", l.changed.display()));
    std::fs::write(&tmp, out)?;
    std::fs::rename(&tmp, &l.changed)?;
    Ok(todo)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn obj(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn install_then_revert_on_a_linked_tree() {
        let top = std::env::temp_dir().join(format!("pl6_tree_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&top);
        let (v2, inst) = (top.join("v2"), top.join("v2w").join("spirv"));
        for d in [v2.join("libgfx"), inst.join("libgfx")] {
            std::fs::create_dir_all(d).unwrap();
        }
        // a: linked to v2. b: an earlier v2w module (not a link).
        std::fs::write(v2.join("libgfx/a.spv"), b"v2-a").unwrap();
        std::fs::write(v2.join("libgfx/b.spv"), b"v2-b").unwrap();
        std::fs::hard_link(v2.join("libgfx/a.spv"), inst.join("libgfx/a.spv")).unwrap();
        std::fs::write(inst.join("libgfx/b.spv"), b"w-b").unwrap();
        let v2idx = obj(json!({"a": {"stage": "cs", "v": 2}, "b": {"stage": "cs", "v": 2}}));
        std::fs::write(v2.join("libgfx/index.json"), rdna2_spirv::meta::python_json(&Value::Object(v2idx))).unwrap();
        let wb = json!({"stage": "cs", "v": "w"});
        save_index(&inst.join("libgfx/index.json"), &obj(json!({"a": {"stage": "cs", "v": 2}, "b": wb}))).unwrap();
        let l = Layout {
            reference: v2.clone(),
            spirv: inst.clone(),
            backup: top.join("v2w/_S_backup"),
            changed: top.join("v2w/CHANGED_S.txt"),
        };
        let stage = top.join("v2w/.stage");
        std::fs::create_dir_all(&stage).unwrap();
        let mut items = Vec::new();
        for n in ["a", "b"] {
            let p = stage.join(format!("{n}.spv"));
            std::fs::write(&p, format!("new-{n}!")).unwrap();
            items.push(Item {
                sub: "libgfx".into(),
                name: n.into(),
                staged: p,
                entry: obj(json!({"mesh_user_data_shift": 8, "stage": "ms", "v": 3, "wave64": true, "wave64_emulated": true})),
            });
        }
        let rows = install(&l, items, "test").unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].1, "libgfx/a\t4\t6\tv2\t-\t-\temulated\t8\ttest");
        assert_eq!(rows[1].1, "libgfx/b\t3\t6\tv2w\t-\t-\temulated\t8\ttest");
        // Not written through the link.
        assert_eq!(std::fs::read(v2.join("libgfx/a.spv")).unwrap(), b"v2-a");
        assert_eq!(std::fs::read(inst.join("libgfx/a.spv")).unwrap(), b"new-a!");
        assert_eq!(std::fs::read(l.backup.join("libgfx/b.spv")).unwrap(), b"w-b");
        assert!(!l.backup.join("libgfx/a.spv").exists());
        let idx = read_index(&inst.join("libgfx/index.json")).unwrap();
        assert_eq!(idx["a"]["v"], json!(3));
        assert_eq!(read_index(&l.backup.join("libgfx/index_prev.json")).unwrap()["b"], wb);
        let text = std::fs::read_to_string(&l.changed).unwrap();
        assert!(text.starts_with(CHANGED_HEADER));
        assert_eq!(live_keys(&l.changed).len(), 2);

        // Revert one, then the rest.
        let one: HashSet<String> = ["libgfx/b".to_string()].into();
        assert_eq!(revert(&l, Some(&one)).unwrap(), ["libgfx/b"]);
        assert_eq!(std::fs::read(inst.join("libgfx/b.spv")).unwrap(), b"w-b");
        assert_eq!(read_index(&inst.join("libgfx/index.json")).unwrap()["b"], wb);
        assert_eq!(revert(&l, None).unwrap(), ["libgfx/a"]);
        assert!(same_file(&inst.join("libgfx/a.spv"), &v2.join("libgfx/a.spv")));
        assert_eq!(read_index(&inst.join("libgfx/index.json")).unwrap()["a"]["v"], json!(2));
        assert!(live_keys(&l.changed).is_empty());
        assert_eq!(std::fs::read_to_string(&l.changed).unwrap().matches("\treverted").count(), 2);
        let _ = std::fs::remove_dir_all(&top);
    }
}
