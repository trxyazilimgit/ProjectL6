//! Progress for front ends (the PROJECT L6 panel), two ways:
//!
//! - `--progress-json`: one JSON object a line on stdout, at most every 500 ms while something changes, at every
//!   phase change and once at the end (phase `done`);
//! - the progress file (on by default, `--no-progress-file` turns it off, `--progress-file <path>` moves it):
//!   `%LOCALAPPDATA%\ProjectL6\retranslate\<pid>.json`, the same object plus the run's fixed facts under `run`,
//!   rewritten about every second (through a `.tmp` and a rename) and removed when the run ends, also on an error.
//!   A run killed from outside leaves its file behind: a reader checks that `run.pid` still lives.
//!
//! The object: `{"phase":"enumerate|prefilter|translate|validate|install|done","done":n,"total":n,"changed":n,
//! "unchanged":n,"fallback":n,"rate_per_s":x,"eta_s":x,"elapsed_s":x,"current":"<last finished key>",
//! "peak_rss_mb":n}`; the file adds `"run":{"pid","started_unix_s","mode","lists":[{"path","programs"}],"jobs",
//! "note","report","installed","args"}`. spirv-val runs inside each program's translation, so `translate` covers
//! validation too; `validate` is part of the schema for a front end but not emitted on its own.
//! With neither on, nothing is printed or written and no thread is started.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The default progress file of this process: `%LOCALAPPDATA%\ProjectL6\retranslate\<pid>.json`.
pub fn default_file() -> Option<PathBuf> {
    let base = pl6_env::var_os("LOCALAPPDATA")?;
    Some(PathBuf::from(base).join("ProjectL6").join("retranslate").join(format!("{}.json", std::process::id())))
}

/// Programs named in a `--list` file (`#` comments and blank lines left out); None when it cannot be read.
pub fn list_programs(p: &Path) -> Option<usize> {
    let t = std::fs::read_to_string(p).ok()?;
    Some(t.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).count())
}

/// The shared progress state.
pub struct Progress {
    on: bool,
    file: Option<PathBuf>,
    run: Value,
    t0: Instant,
    phase: Mutex<(&'static str, Instant)>,
    /// Finished items of the current phase.
    pub done: AtomicUsize,
    /// Items of the current phase.
    pub total: AtomicUsize,
    /// Programs changed so far.
    pub changed: AtomicUsize,
    /// Programs unchanged so far.
    pub unchanged: AtomicUsize,
    /// Programs falling back so far.
    pub fallback: AtomicUsize,
    current: Mutex<String>,
    peak_mb: AtomicU64,
    stop: AtomicBool,
    /// A change since the last line.
    dirty: AtomicBool,
}

impl Progress {
    /// A progress stream; `on`: lines on stdout; `file`: the progress file with `run`'s fixed facts. Neither:
    /// every call is a no-op.
    pub fn start(on: bool, t0: Instant, file: Option<PathBuf>, run: Value) -> Arc<Self> {
        let p = Arc::new(Progress {
            on,
            file,
            run,
            t0,
            phase: Mutex::new(("enumerate", Instant::now())),
            done: 0.into(),
            total: 0.into(),
            changed: 0.into(),
            unchanged: 0.into(),
            fallback: 0.into(),
            current: Mutex::new(String::new()),
            peak_mb: 0.into(),
            stop: false.into(),
            dirty: false.into(),
        });
        if p.active() {
            if let Some(d) = p.file.as_deref().and_then(Path::parent) {
                let _ = std::fs::create_dir_all(d);
            }
            p.write_file();
            let q = Arc::clone(&p);
            std::thread::spawn(move || {
                let mut last = Instant::now() - Duration::from_secs(1);
                let mut last_file = Instant::now();
                while !q.stop.load(Relaxed) {
                    std::thread::sleep(Duration::from_millis(100));
                    if q.stop.load(Relaxed) {
                        break;
                    }
                    if q.on && last.elapsed() >= Duration::from_millis(500) && q.dirty.swap(false, Relaxed) {
                        q.emit();
                        last = Instant::now();
                    }
                    if last_file.elapsed() >= Duration::from_secs(1) {
                        q.write_file();
                        last_file = Instant::now();
                    }
                }
            });
            // The peak working set costs a child process on Windows: sampled every 10 s on its own thread.
            let q = Arc::clone(&p);
            std::thread::spawn(move || {
                while !q.stop.load(Relaxed) {
                    if let Some(mb) = super::peak_rss_mb() {
                        q.peak_mb.fetch_max(mb, Relaxed);
                        q.dirty.store(true, Relaxed);
                    }
                    for _ in 0..100 {
                        if q.stop.load(Relaxed) {
                            return;
                        }
                        std::thread::sleep(Duration::from_millis(100));
                    }
                }
            });
        }
        p
    }

    fn active(&self) -> bool {
        self.on || self.file.is_some()
    }

    /// Enters `phase` with `total` items (done back to 0) and prints a line at once.
    pub fn phase(&self, phase: &'static str, total: usize) {
        if !self.active() {
            return;
        }
        *self.phase.lock().expect("phase") = (phase, Instant::now());
        self.total.store(total, Relaxed);
        self.done.store(0, Relaxed);
        if self.on {
            self.emit();
        }
        self.write_file();
    }

    /// One item of the current phase finished (`key`: its name, if any).
    pub fn finished(&self, key: Option<&str>) {
        if !self.active() {
            return;
        }
        if let Some(k) = key {
            k.clone_into(&mut self.current.lock().expect("current"));
        }
        self.done.fetch_add(1, Relaxed);
        self.dirty.store(true, Relaxed);
    }

    /// Sets the counters of the current phase directly.
    pub fn set(&self, done: usize, total: usize) {
        self.done.store(done, Relaxed);
        self.total.store(total, Relaxed);
        self.dirty.store(true, Relaxed);
    }

    /// The last line (phase `done`); stops the threads and removes the progress file.
    pub fn finish(&self, peak_mb: Option<u64>) {
        if !self.active() {
            return;
        }
        self.stop.store(true, Relaxed);
        if let Some(mb) = peak_mb {
            self.peak_mb.fetch_max(mb, Relaxed);
        }
        // The rate stays the one of the last phase (its start is kept).
        self.phase.lock().expect("phase").0 = "done";
        if self.on {
            self.emit();
        }
        self.remove_file();
    }

    /// Stops the threads and removes the progress file (the run ends, maybe on an error).
    pub fn close(&self) {
        self.stop.store(true, Relaxed);
        self.remove_file();
    }

    fn remove_file(&self) {
        if let Some(f) = &self.file {
            let _ = std::fs::remove_file(f);
            let _ = std::fs::remove_file(f.with_extension("json.tmp"));
        }
    }

    fn object(&self) -> Value {
        let (phase, since) = *self.phase.lock().expect("phase");
        let done = self.done.load(Relaxed);
        let total = self.total.load(Relaxed);
        let in_phase = since.elapsed().as_secs_f64();
        let rate = if in_phase > 0.0 { done as f64 / in_phase } else { 0.0 };
        let eta = if phase == "done" {
            0.0
        } else if rate > 0.0 {
            total.saturating_sub(done) as f64 / rate
        } else {
            -1.0
        };
        json!({
            "phase": phase,
            "done": done,
            "total": total,
            "changed": self.changed.load(Relaxed),
            "unchanged": self.unchanged.load(Relaxed),
            "fallback": self.fallback.load(Relaxed),
            "rate_per_s": (rate * 100.0).round() / 100.0,
            "eta_s": eta.round(),
            "elapsed_s": (self.t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
            "current": self.current.lock().expect("current").as_str(),
            "peak_rss_mb": self.peak_mb.load(Relaxed),
        })
    }

    fn emit(&self) {
        println!("{}", self.object());
    }

    fn write_file(&self) {
        let Some(f) = &self.file else { return };
        if self.stop.load(Relaxed) {
            return;
        }
        let mut o = self.object();
        o["run"] = self.run.clone();
        let tmp = f.with_extension("json.tmp");
        if std::fs::write(&tmp, o.to_string()).is_ok() {
            let _ = std::fs::rename(&tmp, f);
        }
    }
}

/// Closes the progress (removes its file) when the run ends by any path, an error included.
pub struct Guard(pub Arc<Progress>);

impl Drop for Guard {
    fn drop(&mut self) {
        self.0.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The file is written with the run's facts, rewritten, and removed at the end; a guard removes it on an
    /// early return.
    #[test]
    fn progress_file_lifecycle() {
        let d = std::env::temp_dir().join(format!("rt_progress_test_{}", std::process::id()));
        let f = d.join("x.json");
        let p = Progress::start(false, Instant::now(), Some(f.clone()), json!({"pid": 7, "mode": "dry-run"}));
        p.phase("translate", 10);
        p.finished(Some("lib/lib_cs_1"));
        std::thread::sleep(Duration::from_millis(1300));
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
        assert_eq!(v["phase"], "translate");
        assert_eq!(v["total"], 10);
        assert_eq!(v["done"], 1);
        assert_eq!(v["run"]["mode"], "dry-run");
        p.finish(None);
        assert!(!f.exists());
        let f2 = d.join("y.json");
        {
            let p = Progress::start(false, Instant::now(), Some(f2.clone()), json!({}));
            let _g = Guard(Arc::clone(&p));
            assert!(f2.exists());
        }
        assert!(!f2.exists());
        let l = d.join("l.txt");
        std::fs::write(&l, "# c\nlib/a\n\nlibgfx/b\n").unwrap();
        assert_eq!(list_programs(&l), Some(2));
        let _ = std::fs::remove_dir_all(&d);
    }
}
