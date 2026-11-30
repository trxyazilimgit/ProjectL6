//! Translator runs started outside the panel (from a shell, frozen `sr_*.exe` copies): what each one is (from its
//! command line) and how far it got (from the progress file newer translators write every second:
//! `%LOCALAPPDATA%\ProjectL6\retranslate\<pid>.json`, removed at exit). Older copies write none: then only the
//! command line, the run time and the CPU time are known.

use crate::procs::ProcInfo;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// What a run does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// `--install`.
    Install,
    /// No `--install` (the default: report only).
    #[default]
    DryRun,
    /// `--sites-only`.
    Sites,
    /// `--select-only`.
    Select,
    /// `--revert`.
    Revert,
}

/// A `--list` file and its program count.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ListFile {
    /// The path as given.
    pub path: String,
    /// Programs in it (None: unreadable).
    pub programs: Option<usize>,
}

impl ListFile {
    /// The file name.
    pub fn name(&self) -> &str {
        self.path.rsplit(['\\', '/']).next().unwrap_or(&self.path)
    }
}

/// What the command line says.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CmdInfo {
    /// Mode.
    pub mode: Mode,
    /// `--list` files.
    pub lists: Vec<ListFile>,
    /// `--only` patterns.
    pub only: Vec<String>,
    /// `--jobs`.
    pub jobs: Option<usize>,
    /// `--note`.
    pub note: String,
    /// `--report`.
    pub report: Option<String>,
}

/// The progress file (newer translators).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct ProgressFile {
    /// enumerate, prefilter, translate, install, done.
    pub phase: String,
    /// Finished items of the phase.
    pub done: u64,
    /// Items of the phase.
    pub total: u64,
    /// Changed so far.
    pub changed: u64,
    /// Unchanged so far.
    pub unchanged: u64,
    /// Fallback so far.
    pub fallback: u64,
    /// Items per second in the phase.
    pub rate_per_s: f64,
    /// Seconds left (-1: unknown).
    pub eta_s: f64,
    /// Seconds since the start.
    pub elapsed_s: f64,
    /// The last finished key.
    pub current: String,
    /// Peak working set, MB.
    pub peak_rss_mb: u64,
    /// The run's fixed facts.
    pub run: RunFacts,
}

/// The progress file's `run`.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct RunFacts {
    /// Process id.
    pub pid: u32,
    /// The lists with their program counts.
    pub lists: Vec<RunList>,
}

/// One list in `run.lists`.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct RunList {
    /// Path.
    pub path: String,
    /// Programs.
    pub programs: Option<usize>,
}

/// One running translator as the panel shows it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExtRun {
    /// The process.
    pub proc: ProcInfo,
    /// From its command line.
    pub info: CmdInfo,
    /// From its progress file, when it writes one.
    pub progress: Option<ProgressFile>,
}

/// The command line's facts; `args[0]` is the program.
pub fn parse_args(args: &[String]) -> CmdInfo {
    let mut c = CmdInfo::default();
    let mut i = 1;
    let val = |i: usize| args.get(i + 1).cloned();
    while i < args.len() {
        let a = args[i].as_str();
        let (k, inline) = match a.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v.to_string())),
            _ => (a, None),
        };
        let mut take = || {
            if inline.is_some() {
                inline.clone()
            } else {
                i += 1;
                val(i - 1)
            }
        };
        match k {
            "--install" => c.mode = Mode::Install,
            "--sites-only" => {
                c.mode = Mode::Sites;
                take();
            }
            "--select-only" => c.mode = Mode::Select,
            "--revert" => {
                c.mode = Mode::Revert;
                take();
            }
            "--list" => {
                if let Some(p) = take() {
                    c.lists.push(ListFile { path: p, programs: None });
                }
            }
            "--only" => {
                if let Some(p) = take() {
                    c.only.push(p);
                }
            }
            "--jobs" => c.jobs = take().and_then(|v| v.parse().ok()),
            "--note" => c.note = take().unwrap_or_default(),
            "--report" => c.report = take(),
            _ => {}
        }
        i += 1;
    }
    c
}

/// Programs named in a list file.
fn count_list(text: &str) -> usize {
    text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).count()
}

/// The folder of the progress files.
pub fn progress_dir() -> PathBuf {
    crate::env::panel_dir().join("retranslate")
}

/// Reads one progress file (None: missing or half written).
pub fn read_progress(p: &Path) -> Option<ProgressFile> {
    let t = std::fs::read_to_string(p).ok()?;
    serde_json::from_str(t.trim_start_matches('\u{feff}')).ok()
}

/// Builds the runs each second; keeps list counts by (path, write time) so a big list is read once.
#[derive(Default)]
pub struct Watcher {
    lists: HashMap<String, (Option<SystemTime>, Option<usize>)>,
}

impl Watcher {
    /// The runs of `procs`, reading the progress files in `dir`.
    pub fn runs(&mut self, procs: &[ProcInfo], dir: &Path) -> Vec<ExtRun> {
        procs
            .iter()
            .map(|p| {
                let mut info = parse_args(&p.args);
                let progress = read_progress(&dir.join(format!("{}.json", p.pid))).filter(|f| f.run.pid == 0 || f.run.pid == p.pid);
                for lf in &mut info.lists {
                    lf.programs = progress
                        .as_ref()
                        .and_then(|f| f.run.lists.iter().find(|r| r.path == lf.path).and_then(|r| r.programs))
                        .or_else(|| self.count(&lf.path));
                }
                ExtRun { proc: p.clone(), info, progress }
            })
            .collect()
    }

    fn count(&mut self, path: &str) -> Option<usize> {
        let t = std::fs::metadata(path).and_then(|m| m.modified()).ok();
        if let Some((mt, n)) = self.lists.get(path) {
            if *mt == t {
                return *n;
            }
        }
        let n = std::fs::read_to_string(path).ok().map(|x| count_list(&x));
        self.lists.insert(path.to_string(), (t, n));
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn args_parse() {
        let c = parse_args(&v(&[
            "sr_q3_e.exe", "retranslate", "--top", "C:/t", "--installed", "C:/t/shaders_v3", "--list", "C:/n/q3_a.txt", "--list=C:/n/q3_b.txt",
            "--install", "--jobs", "6", "--report", "C:/n/r.json", "--note", "q3 lane-local pass",
        ]));
        assert_eq!(c.mode, Mode::Install);
        assert_eq!(c.lists.iter().map(|l| l.name()).collect::<Vec<_>>(), ["q3_a.txt", "q3_b.txt"]);
        assert_eq!(c.jobs, Some(6));
        assert_eq!(c.note, "q3 lane-local pass");
        assert_eq!(c.report.as_deref(), Some("C:/n/r.json"));
        assert_eq!(parse_args(&v(&["sr.exe", "retranslate", "--only", "lib/*"])).mode, Mode::DryRun);
        assert_eq!(parse_args(&v(&["sr.exe", "retranslate", "--sites-only", "C:/s"])).mode, Mode::Sites);
    }

    /// The progress file, the list counts, and a run without one.
    #[test]
    fn runs_with_and_without_progress() {
        let d = std::env::temp_dir().join(format!("pl6_ext_tr_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let list = d.join("q3_list.txt");
        std::fs::write(&list, "# x\nlib/lib_cs_1\nlibgfx/lib_ms_2\n\nlibgfx/lib_ps_3\n").unwrap();
        std::fs::write(
            d.join("41.json"),
            r#"{"phase":"translate","done":120,"total":480,"changed":30,"unchanged":85,"fallback":5,"rate_per_s":2.5,"eta_s":144,"elapsed_s":61.2,"current":"lib/lib_cs_9","peak_rss_mb":900,"run":{"pid":41,"mode":"install","lists":[{"path":"X","programs":480}],"jobs":6,"note":"n"}}"#,
        )
        .unwrap();
        let args = |pid: u32| ProcInfo {
            pid,
            args: v(&["sr_q3.exe", "retranslate", "--list", list.to_str().unwrap(), "--jobs", "4"]),
            ..ProcInfo::default()
        };
        let mut w = Watcher::default();
        let r = w.runs(&[args(41), args(42)], &d);
        assert_eq!(r[0].progress.as_ref().map(|p| (p.done, p.total)), Some((120, 480)));
        assert_eq!(r[0].info.lists[0].programs, Some(3));
        assert!(r[1].progress.is_none());
        assert_eq!(r[1].info.lists[0].programs, Some(3));
        let _ = std::fs::remove_dir_all(&d);
    }
}
