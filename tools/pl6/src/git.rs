//! Reads files of a commit straight from a git repository (`git ls-tree` + `git cat-file --batch`), so a migration
//! takes exactly what is committed at the given ref: no working-tree state, nothing ignored, no build outputs.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

pub struct Entry {
    pub path: String,
    pub mode: String,
    pub data: Vec<u8>,
}

fn git(repo: &Path) -> Command {
    let mut c = Command::new("git");
    c.arg("-C").arg(repo);
    c
}

/// The full commit id of `rev`.
pub fn rev_parse(repo: &Path, rev: &str) -> Result<String, String> {
    let o = git(repo).args(["rev-parse", "--verify", &format!("{rev}^{{commit}}")]).output().map_err(|e| format!("git: {e}"))?;
    if !o.status.success() {
        return Err(format!("{}: {rev}: {}", repo.display(), String::from_utf8_lossy(&o.stderr).trim()));
    }
    Ok(String::from_utf8_lossy(&o.stdout).trim().to_string())
}

/// Every blob under `prefix` at `rev` (submodules and symlinks are listed with empty data and their mode).
pub fn read_tree(repo: &Path, rev: &str, prefix: &str) -> Result<Vec<Entry>, String> {
    let mut args = vec!["ls-tree", "-r", "-z", "--full-tree", rev];
    if !prefix.is_empty() {
        args.push("--");
        args.push(prefix);
    }
    let o = git(repo).args(&args).output().map_err(|e| format!("git ls-tree: {e}"))?;
    if !o.status.success() {
        return Err(format!("git ls-tree {rev} {prefix}: {}", String::from_utf8_lossy(&o.stderr).trim()));
    }
    let mut list = Vec::new();
    for rec in o.stdout.split(|&b| b == 0).filter(|r| !r.is_empty()) {
        let rec = String::from_utf8_lossy(rec);
        let (meta, path) = rec.split_once('\t').ok_or("bad ls-tree line")?;
        let mut m = meta.split(' ');
        let mode = m.next().unwrap_or("").to_string();
        let kind = m.next().unwrap_or("").to_string();
        let id = m.next().unwrap_or("").to_string();
        list.push((mode, kind, id, path.to_string()));
    }
    let mut child = git(repo)
        .args(["cat-file", "--batch"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("git cat-file: {e}"))?;
    let mut stdin = child.stdin.take().unwrap();
    let ids: Vec<String> = list.iter().filter(|x| x.1 == "blob").map(|x| x.2.clone()).collect();
    let writer = std::thread::spawn(move || {
        for id in ids {
            if writeln!(stdin, "{id}").is_err() {
                break;
            }
        }
    });
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let mut entries = Vec::new();
    for (mode, kind, _id, path) in list {
        if kind != "blob" {
            entries.push(Entry { path, mode, data: Vec::new() });
            continue;
        }
        let mut header = String::new();
        out.read_line(&mut header).map_err(|e| e.to_string())?;
        let size: usize = header.split(' ').nth(2).and_then(|s| s.trim().parse().ok()).ok_or_else(|| format!("bad cat-file header {header:?}"))?;
        let mut data = vec![0u8; size];
        out.read_exact(&mut data).map_err(|e| e.to_string())?;
        let mut nl = [0u8; 1];
        out.read_exact(&mut nl).map_err(|e| e.to_string())?;
        entries.push(Entry { path, mode, data });
    }
    writer.join().ok();
    child.wait().ok();
    Ok(entries)
}
