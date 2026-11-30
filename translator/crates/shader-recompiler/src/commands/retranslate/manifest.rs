//! The installed tree's manifest: program key -> (size, mtime, SHA-256) of its `.spv`, cached next to the tree
//! (`pl6_manifest.tsv`) so a run need not read the installed modules again. A record counts only while the file's
//! size and mtime still match it; a file whose size differs from the new module's is never read at all.

use anyhow::{Context, Result};
use rdna2_spirv::meta::sha256_hex;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::UNIX_EPOCH;

#[derive(Clone, Debug, PartialEq)]
struct Rec {
    size: u64,
    mtime_ns: u128,
    sha: String,
}

/// How a new module compares with the installed file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    /// No installed file.
    Missing,
    /// Same bytes.
    Same,
    /// Different bytes (`size_differs`: told by the size alone, the file was not read).
    Differs {
        /// The sizes differ.
        size_differs: bool,
    },
}

/// The manifest.
pub struct Manifest {
    path: Option<PathBuf>,
    recs: Mutex<HashMap<String, Rec>>,
    hits: std::sync::atomic::AtomicUsize,
    reads: std::sync::atomic::AtomicUsize,
    dirty: std::sync::atomic::AtomicBool,
}

fn stat(file: &Path) -> Option<(u64, u128)> {
    let m = std::fs::metadata(file).ok()?;
    if !m.is_file() {
        return None;
    }
    let t = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    Some((m.len(), t))
}

impl Manifest {
    /// Loads `path` (a missing or unreadable file is an empty manifest); `None`: in memory only.
    pub fn load(path: Option<&Path>) -> Self {
        let mut recs = HashMap::new();
        if let Some(text) = path.and_then(|p| std::fs::read_to_string(p).ok()) {
            for l in text.lines() {
                let f: Vec<&str> = l.split('\t').collect();
                if let [k, size, t, sha] = f[..] {
                    if let (Ok(size), Ok(t)) = (size.parse(), t.parse()) {
                        recs.insert(
                            k.to_string(),
                            Rec {
                                size,
                                mtime_ns: t,
                                sha: sha.to_string(),
                            },
                        );
                    }
                }
            }
        }
        Manifest {
            path: path.map(Path::to_path_buf),
            recs: Mutex::new(recs),
            hits: 0.into(),
            reads: 0.into(),
            dirty: false.into(),
        }
    }

    /// Compares `new` (whose SHA-256 is `new_sha`) with the installed `file` of program `key`.
    pub fn compare(&self, key: &str, file: &Path, new: &[u8], new_sha: &str) -> Cmp {
        use std::sync::atomic::Ordering::Relaxed;
        let Some((size, t)) = stat(file) else {
            return Cmp::Missing;
        };
        if size != new.len() as u64 {
            return Cmp::Differs { size_differs: true };
        }
        let cached = self.recs.lock().expect("manifest").get(key).cloned();
        let sha = match cached {
            Some(r) if r.size == size && r.mtime_ns == t => {
                self.hits.fetch_add(1, Relaxed);
                r.sha
            }
            _ => {
                let Ok(bytes) = std::fs::read(file) else {
                    return Cmp::Missing;
                };
                self.reads.fetch_add(1, Relaxed);
                let sha = sha256_hex(&bytes);
                self.recs.lock().expect("manifest").insert(
                    key.to_string(),
                    Rec {
                        size,
                        mtime_ns: t,
                        sha: sha.clone(),
                    },
                );
                self.dirty.store(true, Relaxed);
                sha
            }
        };
        if sha == new_sha {
            Cmp::Same
        } else {
            Cmp::Differs {
                size_differs: false,
            }
        }
    }

    /// Records a file just written (its bytes' SHA-256 is `sha`).
    pub fn record(&self, key: &str, file: &Path, sha: &str) {
        if let Some((size, t)) = stat(file) {
            self.recs.lock().expect("manifest").insert(
                key.to_string(),
                Rec {
                    size,
                    mtime_ns: t,
                    sha: sha.to_string(),
                },
            );
            self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Forgets a program (its file was replaced by a revert).
    pub fn forget(&self, key: &str) {
        if self.recs.lock().expect("manifest").remove(key).is_some() {
            self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// (records used, installed files read).
    pub fn stats(&self) -> (usize, usize) {
        use std::sync::atomic::Ordering::Relaxed;
        (self.hits.load(Relaxed), self.reads.load(Relaxed))
    }

    /// Writes the manifest back (temporary file + rename) when it changed.
    pub fn save(&self) -> Result<()> {
        let Some(path) = &self.path else { return Ok(()) };
        if !self.dirty.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(());
        }
        let recs = self.recs.lock().expect("manifest");
        let mut keys: Vec<&String> = recs.keys().collect();
        keys.sort();
        let mut out = String::new();
        for k in keys {
            let r = &recs[k];
            out.push_str(&format!("{k}\t{}\t{}\t{}\n", r.size, r.mtime_ns, r.sha));
        }
        let tmp = path.with_extension("tsv.tmp");
        std::fs::write(&tmp, out).with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, path).with_context(|| format!("renaming to {}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_hash_is_used_until_the_file_changes() {
        let dir = std::env::temp_dir().join(format!("pl6_manifest_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("a.spv");
        let mp = dir.join("m.tsv");
        std::fs::write(&f, b"abcd").unwrap();
        let m = Manifest::load(Some(&mp));
        assert_eq!(m.compare("a", &f, b"abcd", &sha256_hex(b"abcd")), Cmp::Same);
        assert_eq!(m.compare("a", &f, b"abce", &sha256_hex(b"abce")), Cmp::Differs { size_differs: false });
        assert_eq!(m.compare("a", &f, b"abc", &sha256_hex(b"abc")), Cmp::Differs { size_differs: true });
        assert_eq!(m.stats(), (1, 1));
        m.save().unwrap();
        // A second run reads the record, not the file.
        let m2 = Manifest::load(Some(&mp));
        assert_eq!(m2.compare("a", &f, b"abcd", &sha256_hex(b"abcd")), Cmp::Same);
        assert_eq!(m2.stats(), (1, 0));
        // Same size, new contents and mtime: the record no longer counts.
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&f, b"wxyz").unwrap();
        let t = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
        std::fs::File::options().write(true).open(&f).unwrap().set_modified(t).unwrap();
        assert_eq!(m2.compare("a", &f, b"abcd", &sha256_hex(b"abcd")), Cmp::Differs { size_differs: false });
        assert_eq!(m2.stats(), (1, 1));
        assert_eq!(m2.compare("b", &dir.join("none.spv"), b"x", "x"), Cmp::Missing);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
