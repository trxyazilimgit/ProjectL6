//! `check-ir`: parses `.s` listings with the Rust port of `tools/shader_ir.py` and with the Python original, and
//! compares the results field by field.

use anyhow::{bail, Context, Result};
use rdna2_spirv::ir;
use serde_json::Value;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Python side: reads paths on stdin, prints one JSON object per path.
const DUMP: &str = r#"
import json, sys
sys.path.insert(0, sys.argv[1])
from shader_ir import parse_file
for line in sys.stdin:
    info = parse_file(line.rstrip("\n"))
    print(json.dumps(info), flush=False)
"#;

/// Totals of a check.
#[derive(Debug, Default)]
pub struct Totals {
    /// Listings compared.
    pub files: usize,
    /// Listings parsed identically.
    pub identical: usize,
    /// The first differences: (file, what differs).
    pub different: Vec<(String, String)>,
}

/// The first difference between two JSON values, as a path.
fn diff(a: &Value, b: &Value, path: &str) -> Option<String> {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for k in x.keys().chain(y.keys()) {
                match (x.get(k), y.get(k)) {
                    (Some(p), Some(q)) => {
                        if let Some(d) = diff(p, q, &format!("{path}.{k}")) {
                            return Some(d);
                        }
                    }
                    (p, q) => return Some(format!("{path}.{k}: rust {p:?} python {q:?}")),
                }
            }
            None
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                return Some(format!("{path}: {} vs {} entries", x.len(), y.len()));
            }
            x.iter()
                .zip(y)
                .enumerate()
                .find_map(|(i, (p, q))| diff(p, q, &format!("{path}[{i}]")))
        }
        (Value::Number(x), Value::Number(y)) if x.as_f64() == y.as_f64() => None,
        _ if a == b => None,
        _ => Some(format!("{path}: rust {a} python {b}")),
    }
}

/// Compares every `.s` file of `dir` (at most `limit`).
pub fn run(dir: &Path, tools: &Path, python: &str, limit: Option<usize>) -> Result<Totals> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("listing {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "s"))
        .collect();
    files.sort();
    if let Some(n) = limit {
        files.truncate(n);
    }
    let mut child = Command::new(python)
        .args(["-I", "-c", DUMP])
        .arg(tools)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .with_context(|| format!("starting {python}"))?;
    let mut stdin = child.stdin.take().expect("piped");
    let list: String = files.iter().map(|f| format!("{}\n", f.display())).collect();
    let writer = std::thread::spawn(move || stdin.write_all(list.as_bytes()));
    let reader = BufReader::new(child.stdout.take().expect("piped"));
    let mut t = Totals::default();
    let mut lines = reader.lines();
    for f in &files {
        let Some(line) = lines.next() else {
            bail!("python stopped before {}", f.display())
        };
        let want: Value = serde_json::from_str(&line?)?;
        let name = f
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let bytes = std::fs::read(f)?;
        let got = ir::parse_listing(&name, &String::from_utf8_lossy(&bytes)).to_json();
        t.files += 1;
        match diff(&got, &want, "") {
            None => t.identical += 1,
            Some(d) => t.different.push((name, d)),
        }
    }
    writer.join().expect("writer")?;
    child.wait()?;
    Ok(t)
}
