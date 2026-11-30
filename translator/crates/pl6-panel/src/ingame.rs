//! Pipelines a game run compiled in the game (first-seen variants: their target formats / state are only known at
//! the first draw, so no precompile could have had them). Normal by itself; a real problem only when the same key is
//! compiled in-game in two runs in a row (the cache does not keep it), or when some had no key / could not be
//! journaled. The runtime lists each run's compiles in `ingame_compiled.txt` (renamed `.covered.txt` once a
//! precompile folded them in); the panel keeps its own short history of those lists so a rename loses nothing.

use crate::parse::play::side_cache_compiled;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Runs kept in the panel's history.
const KEEP_RUNS: usize = 20;
/// Names listed with a repeat warning.
pub const REPEAT_NAMES: usize = 5;
/// In-game compile time past which the precompile hint shows, ms.
pub const HINT_MS: f64 = 30_000.0;

/// A saved run's in-game compiles, from its log.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InGame {
    /// Pipelines compiled in the game.
    pub compiled: u64,
    /// Of them without a key (cannot be journaled or found again).
    pub no_key: u64,
    /// Of them not written to the journal.
    pub journal_no: u64,
    /// Sum of "pipeline creation N ms: compiled into the side cache", ms.
    pub compile_ms: f64,
    /// Sum of "draw waited N ms for its pipeline variant" (all variants, cache hits too), ms.
    pub draw_wait_ms: f64,
    /// Pipelines created in all (the last `pipeline caches:` line: main + side hits + compiled).
    pub cache_total: Option<u64>,
}

impl InGame {
    /// Some had no key or could not be journaled: they will be compiled again.
    pub fn lost(&self) -> bool {
        self.no_key > 0 || self.journal_no > 0
    }
}

/// The first number of `s` (digits and a dot).
fn lead_num(s: &str) -> Option<f64> {
    let t: String = s.trim_start().chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
    t.parse().ok()
}

/// The number right after `key` in `s`.
fn num_after(s: &str, key: &str) -> Option<f64> {
    s.find(key).and_then(|i| lead_num(&s[i + key.len()..]))
}

/// A saved run's in-game compiles from its log text (None when it has no cache line at all).
pub fn from_log(text: &str) -> Option<InGame> {
    let mut g = InGame::default();
    let mut summary = false;
    for l in text.lines() {
        if let Some(i) = l.find("pso: this run compiled ") {
            // The line repeats with growing counts; the last one holds.
            let r = &l[i + "pso: this run compiled ".len()..];
            if let Some(n) = lead_num(r) {
                summary = true;
                g.compiled = n as u64;
                g.no_key = num_after(r, "no key ").unwrap_or(0.0) as u64;
                // "now in the journal: yes (8 yes, 0 no)".
                g.journal_no = r
                    .find("now in the journal: ")
                    .and_then(|j| r[j..].find(" yes, ").map(|k| &r[j + k + " yes, ".len()..]))
                    .and_then(lead_num)
                    .unwrap_or(0.0) as u64;
            }
        } else if let Some(i) = l.find("pipeline creation ") {
            let r = &l[i + "pipeline creation ".len()..];
            if r.contains("ms: compiled into the side cache") {
                g.compile_ms += lead_num(r).unwrap_or(0.0);
            }
        } else if let Some(i) = l.find("pipeline caches: ") {
            // `2308 main-cache hits, 21 side-cache hits, 2 compiled into the side cache`.
            let r = &l[i + "pipeline caches: ".len()..];
            let m = lead_num(r).unwrap_or(0.0);
            let s = num_after(r, "hits, ").unwrap_or(0.0);
            let c = num_after(r, "side-cache hits, ").unwrap_or(0.0);
            g.cache_total = Some((m + s + c) as u64);
        } else if let Some(i) = l.find("draw waited ") {
            let r = &l[i + "draw waited ".len()..];
            if r.contains("ms for its pipeline variant") {
                g.draw_wait_ms += lead_num(r).unwrap_or(0.0);
            }
        }
    }
    if !summary {
        g.compiled = side_cache_compiled(text)?;
    }
    Some(g)
}

/// One run's list in `ingame_compiled.txt`: its header line and (key, name) rows.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RunList {
    /// "# run pid 52528, 2026-11-29 14:33:44".
    pub header: String,
    /// (key, pipeline name).
    pub entries: Vec<(String, String)>,
}

impl RunList {
    /// The header's date ("2026-11-29 14:33:44"), for ordering.
    fn when(&self) -> &str {
        self.header.rsplit(", ").next().unwrap_or("")
    }
}

/// The run lists of one `ingame_compiled*.txt` text.
pub fn parse_lists(text: &str) -> Vec<RunList> {
    let mut v: Vec<RunList> = Vec::new();
    for l in text.lines() {
        let l = l.trim_end_matches('\r').trim_start_matches('\u{feff}');
        if l.starts_with("# run") {
            v.push(RunList { header: l.to_string(), entries: Vec::new() });
        } else if !l.is_empty() && !l.starts_with('#') {
            let mut f = l.split('\t');
            let key = f.next().unwrap_or("").trim().to_string();
            let name = f.nth(2).unwrap_or("").trim().to_string();
            if key.is_empty() {
                continue;
            }
            if v.is_empty() {
                v.push(RunList::default());
            }
            v.last_mut().unwrap().entries.push((key, name));
        }
    }
    v
}

/// Merges `new` lists into `hist` (same header: the longer wins), ordered by date, the last `KEEP_RUNS` kept.
/// True when `hist` changed.
pub fn merge(hist: &mut Vec<RunList>, new: Vec<RunList>) -> bool {
    let before = hist.clone();
    for r in new {
        if r.header.is_empty() {
            continue;
        }
        match hist.iter_mut().find(|h| h.header == r.header) {
            Some(h) if h.entries.len() < r.entries.len() => *h = r,
            Some(_) => {}
            None => hist.push(r),
        }
    }
    hist.sort_by(|a, b| a.when().cmp(b.when()));
    if hist.len() > KEEP_RUNS {
        hist.drain(..hist.len() - KEEP_RUNS);
    }
    *hist != before
}

/// Pipelines compiled in-game in both of the last two listed runs: (count, the first names).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Repeat {
    /// Keys compiled in both runs.
    pub count: usize,
    /// The first `REPEAT_NAMES` names.
    pub names: Vec<String>,
}

/// The repeat between the last two runs of `hist` (None when there is none).
pub fn repeat(hist: &[RunList]) -> Option<Repeat> {
    let [.., prev, last] = hist else { return None };
    let seen: std::collections::HashSet<&str> = prev.entries.iter().map(|e| e.0.as_str()).collect();
    let mut names = Vec::new();
    let mut count = 0;
    let mut done = std::collections::HashSet::new();
    for (k, n) in &last.entries {
        if seen.contains(k.as_str()) && done.insert(k.as_str()) {
            count += 1;
            if names.len() < REPEAT_NAMES {
                names.push(if n.is_empty() { k.clone() } else { n.clone() });
            }
        }
    }
    (count > 0).then_some(Repeat { count, names })
}

/// The runtime's lists, read only.
fn runtime_files(pso: &Path) -> [PathBuf; 2] {
    [pso.join("ingame_compiled.covered.txt"), pso.join("ingame_compiled.txt")]
}

/// Reads the runtime's lists, merges them into the panel's history file (written only on a change, no BOM) and
/// returns the repeat between the last two runs.
pub fn refresh(pso: &Path, hist_file: &Path) -> Option<Repeat> {
    let mut hist: Vec<RunList> = std::fs::read_to_string(hist_file)
        .ok()
        .and_then(|t| serde_json::from_str(t.trim_start_matches('\u{feff}')).ok())
        .unwrap_or_default();
    let mut new = Vec::new();
    for p in runtime_files(pso) {
        if let Ok(t) = std::fs::read_to_string(&p) {
            new.extend(parse_lists(&t));
        }
    }
    if merge(&mut hist, new) {
        if let Some(d) = hist_file.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        if let Ok(j) = serde_json::to_string(&hist) {
            let _ = std::fs::write(hist_file, j);
        }
    }
    repeat(&hist)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real lines from run 220.
    #[test]
    fn log_counts_and_time() {
        let t = "[rt] d3d12: draw waited 4291 ms for its pipeline variant (target formats, waited for its background build) #8: ms=libgfx/lib_ms_12830 ps=libgfx/lib_ps_12834
[rt] d3d12: pipeline creation 4342 ms: compiled into the side cache (result 0)
[rt] pso: this run compiled 7 pipelines in-game (graphics 7: ms+ps 7, ms 0, vs+ps 0, rect-list 0, other 0; compute 0; no key 0); now in the journal: yes (7 yes, 0 no); listed in C:/x/ingame_compiled.txt
[rt] d3d12: pipeline creation 2626 ms: compiled into the side cache (result 0)
[rt] d3d12: pipeline creation 924 ms: main-cache hit (result 0)
[rt] pso: this run compiled 8 pipelines in-game (graphics 8: ms+ps 7, ms 0, vs+ps 1, rect-list 0, other 0; compute 0; no key 0); now in the journal: yes (8 yes, 0 no); listed in C:/x/ingame_compiled.txt";
        let g = from_log(t).unwrap();
        assert_eq!((g.compiled, g.no_key, g.journal_no), (8, 0, 0));
        assert_eq!(g.compile_ms, 4342.0 + 2626.0);
        assert_eq!(g.draw_wait_ms, 4291.0);
        assert!(!g.lost());
        let bad = from_log("[rt] pso: this run compiled 3 pipelines in-game (graphics 3: ms+ps 3; compute 0; no key 1); now in the journal: yes (1 yes, 2 no)").unwrap();
        assert_eq!((bad.no_key, bad.journal_no), (1, 2));
        assert!(bad.lost());
        // Older logs: only the cache line.
        let old = from_log("[rt] d3d12: pipeline caches: 5 main-cache hits, 2 side-cache hits, 4 compiled into the side cache").unwrap();
        assert_eq!((old.compiled, old.cache_total), (4, Some(11)));
        assert_eq!(from_log("nothing"), None);
    }

    /// Lists, merge and the repeat between the last two runs.
    #[test]
    fn lists_merge_repeat() {
        let a = "# run pid 1, 2026-11-29 14:33:44\nk1\tG\tms+ps\tlibgfx/lib_ms_1+libgfx/lib_ps_2\tc\tx\nk2\tG\tvs+ps\tlibgfx/lib_vs_3+libgfx/lib_ps_4\tc\tx\n";
        let b = "# run pid 2, 2026-11-29 14:55:34\r\nk2\tG\tvs+ps\tlibgfx/lib_vs_3+libgfx/lib_ps_4\tc\tx\r\nk3\tC\tcs\tlib/lib_cs_5\tc\tx\r\n";
        let la = parse_lists(a);
        assert_eq!(la.len(), 1);
        assert_eq!(la[0].entries[0], ("k1".into(), "libgfx/lib_ms_1+libgfx/lib_ps_2".into()));
        let mut h = Vec::new();
        // The newer run first: merge orders by date.
        assert!(merge(&mut h, parse_lists(b)));
        assert!(repeat(&h).is_none());
        assert!(merge(&mut h, la.clone()));
        assert!(!merge(&mut h, la));
        assert_eq!(h[0].header, "# run pid 1, 2026-11-29 14:33:44");
        let r = repeat(&h).unwrap();
        assert_eq!((r.count, r.names.clone()), (1, vec!["libgfx/lib_vs_3+libgfx/lib_ps_4".to_string()]));
        // A third run with nothing in common: no repeat.
        merge(&mut h, parse_lists("# run pid 3, 2026-11-29 15:06:33\nk9\tG\tms\tm\tc\tx\n"));
        assert!(repeat(&h).is_none());
    }

    /// The panel's history file round trip (scratch dir under the target folder).
    #[test]
    fn refresh_writes_history() {
        let d = std::env::temp_dir().join(format!("pl6_ingame_test_{}", std::process::id()));
        let pso = d.join("pso");
        std::fs::create_dir_all(&pso).unwrap();
        std::fs::write(pso.join("ingame_compiled.covered.txt"), "# run pid 1, 2026-01-01 00:00:01\nk1\tG\tms\tA\tc\tx\n").unwrap();
        std::fs::write(pso.join("ingame_compiled.txt"), "# run pid 2, 2026-01-01 00:00:02\nk1\tG\tms\tA\tc\tx\n").unwrap();
        let hf = d.join("panel").join("ingame_history.json");
        assert_eq!(refresh(&pso, &hf).map(|r| r.count), Some(1));
        let t = std::fs::read(&hf).unwrap();
        assert_ne!(&t[..1], b"\xef");
        // The runtime renamed / dropped its lists: the history still knows.
        std::fs::remove_dir_all(&pso).unwrap();
        assert_eq!(refresh(&pso, &hf).map(|r| r.count), Some(1));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The real files, when present: they parse.
    #[test]
    fn real_lists_parse() {
        for p in runtime_files(&crate::env::pso_dir()) {
            if let Ok(t) = std::fs::read_to_string(&p) {
                let v = parse_lists(&t);
                assert!(v.iter().all(|r| r.header.starts_with("# run")), "{}", p.display());
            }
        }
    }
}

#[cfg(test)]
mod real {
    /// Run 220 when saved: 8 first-seen variants, nothing lost, the wait from its side-cache lines.
    #[test]
    fn run_220() {
        let Some(t) = crate::env::saved_log("play.log.seriess220.txt") else { return };
        let g = super::from_log(&String::from_utf8_lossy(&t)).unwrap();
        eprintln!("run 220: {g:?}");
        assert_eq!(g.compiled, 8);
        assert!(!g.lost());
        assert!(g.compile_ms > 0.0);
        let lists: Vec<_> = [crate::env::pso_dir().join("ingame_compiled.covered.txt"), crate::env::pso_dir().join("ingame_compiled.txt")]
            .iter()
            .filter_map(|p| std::fs::read_to_string(p).ok())
            .flat_map(|t| super::parse_lists(&t))
            .collect();
        let mut h = Vec::new();
        super::merge(&mut h, lists);
        eprintln!("lists {:?} repeat {:?}", h.iter().map(|r| (r.header.clone(), r.entries.len())).collect::<Vec<_>>(), super::repeat(&h));
    }
}
