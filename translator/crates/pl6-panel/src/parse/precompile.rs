//! The precompile log (`precompile.log`, the runtime's stderr under `--precompile`).

use super::{after, num_after, num_before, parse_f, parse_u};
use std::collections::VecDeque;

/// How many finished modules the card lists.
pub const RECENT: usize = 20;

/// One finished module.
#[derive(Clone, Debug, PartialEq)]
pub struct Finished {
    /// `sub/name` (or `a+b` for a graphics pipeline).
    pub name: String,
    /// Compile time in ms.
    pub ms: u64,
    /// `compiled`, `cached`, or what the line says.
    pub how: String,
    /// The words of the module, when the line says.
    pub words: Option<u64>,
}

/// A pipeline cache write.
#[derive(Clone, Debug, PartialEq)]
pub struct CacheWrite {
    /// Bytes written.
    pub bytes: u64,
    /// Seconds the write took.
    pub secs: f64,
    /// The run's minute (of the last progress line) when it happened.
    pub run_min: Option<f64>,
    /// Seen live by the panel (not in the first read of an older part of the log).
    pub seen_at: Option<std::time::SystemTime>,
}

/// The state read from the log so far.
#[derive(Clone, Debug, Default)]
pub struct PrecompileState {
    /// Lines parsed.
    pub lines: u64,
    /// `journal`, `deferred`, ... (the progress line's bracket), or what the last phase line says.
    pub phase: String,
    /// Done / total of the current phase.
    pub done: u64,
    /// Total of the current phase.
    pub total: u64,
    /// Giants done.
    pub giants_done: u64,
    /// Giants in all.
    pub giants_total: u64,
    /// Builds in flight.
    pub in_flight: u64,
    /// Giants in flight.
    pub in_flight_giants: u64,
    /// Modules a minute (the progress line's window).
    pub mods_per_min: f64,
    /// Giants a minute.
    pub giants_per_min: f64,
    /// Minutes left, if the line knows.
    pub eta_min: Option<f64>,
    /// Minutes since the phase started (progress line).
    pub run_min: Option<f64>,
    /// Working set MiB.
    pub ws_mib: u64,
    /// Committed MiB.
    pub committed_mib: u64,
    /// Free physical MiB.
    pub free_mib: u64,
    /// Physical MiB.
    pub phys_mib: u64,
    /// The last cache write.
    pub last_write: Option<CacheWrite>,
    /// The cache size loaded at the start.
    pub loaded_bytes: Option<u64>,
    /// Failed pipelines (journal + deferred + warm-up, the largest count each phase reported).
    pub failed_journal: u64,
    /// Failed in the deferred phase.
    pub failed_deferred: u64,
    /// The journal phase ended (its summary line).
    pub journal_summary: Option<String>,
    /// The deferred phase's summary line(s).
    pub deferred_summary: Option<String>,
    /// The run finished (the deferred phase's last line).
    pub finished: bool,
    /// The last finished modules, newest last.
    pub recent: VecDeque<Finished>,
    /// Builds finished (lines seen).
    pub finished_count: u64,
    /// The journal phase (graphics + small compute): done / total.
    pub journal_progress: Option<(u64, u64)>,
    /// The deferred phase (big compute): done / total.
    pub deferred_progress: Option<(u64, u64)>,
    /// Lines that look like errors.
    pub errors: u64,
    /// The plan ("plan: N pipelines: ..."): all, graphics, compute, giants, forced (compiled in-game by the last runs).
    pub plan: Option<Plan>,
    /// The plan's "left out" count and its text after the count.
    pub plan_left: Option<(u64, String)>,
    /// The self-check: listed, covered, newer, not covered, names (the line's tail).
    pub self_check: Option<SelfCheck>,
}

/// The precompile's plan line.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Plan {
    /// Pipelines in all.
    pub all: u64,
    /// Graphics.
    pub graphics: u64,
    /// ms+ps, ms, vs+ps, rect-list, other.
    pub gfx_kinds: [u64; 5],
    /// Compute.
    pub compute: u64,
    /// Of it giants.
    pub giants: u64,
    /// Put first as compiled in-game by the last runs.
    pub forced: u64,
}

/// The precompile's self-check line.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SelfCheck {
    /// Pipelines the last runs compiled in-game.
    pub listed: u64,
    /// Covered now.
    pub covered: u64,
    /// Built from newer shader files than that run had.
    pub newer: u64,
    /// Not covered.
    pub missing: u64,
    /// The rest of the line (the names not covered, the moved note).
    pub tail: String,
}

impl SelfCheck {
    /// Green: nothing left uncovered.
    pub fn ok(&self) -> bool {
        self.missing == 0
    }
}

/// Parses the plan / self-check lines into `st`; true when the line was one.
fn plan_line(st: &mut PrecompileState, line: &str) -> bool {
    if let Some(r) = after(line, "--precompile: plan: left out ") {
        let n = parse_u(r.split(':').next().unwrap_or("")).unwrap_or(0);
        st.plan_left = Some((n, r.split_once(": ").map_or("", |x| x.1).trim().to_string()));
    } else if let Some(r) = after(line, "--precompile: plan: ") {
        let k = |key: &str| num_after(r, key).unwrap_or(0.0) as u64;
        st.plan = Some(Plan {
            all: num_before(r, " pipelines:").unwrap_or(0.0) as u64,
            graphics: k("graphics "),
            gfx_kinds: [k("(ms+ps "), k(", ms "), k("vs+ps "), k("rect-list "), k("other ")],
            compute: k("compute "),
            giants: k("(giants "),
            forced: num_before(r, " first as compiled in-game").map_or(0, |x| x as u64),
        });
    } else if let Some(r) = after(line, "--precompile: self-check: ") {
        if !r.contains("compiled in-game") {
            return false;
        }
        st.self_check = Some(SelfCheck {
            listed: num_before(r, " pipelines the last runs").unwrap_or(0.0) as u64,
            covered: num_before(r, " covered,").unwrap_or(0.0) as u64,
            newer: num_before(r, " built from newer").unwrap_or(0.0) as u64,
            missing: num_before(r, " not covered").unwrap_or(0.0) as u64,
            tail: r.split_once(" not covered").map_or("", |x| x.1).trim().to_string(),
        });
    } else {
        return false;
    }
    true
}

impl PrecompileState {
    /// Feeds one line; `live`: the panel saw it being written (for wall-clock stamps).
    pub fn feed(&mut self, line: &str, live: bool) {
        self.feed_line(line, live);
        // The split: the journal phase builds the graphics pipelines (and the small compute ones), the deferred
        // phase the big compute ones.
        match self.phase.as_str() {
            "journal" if self.total > 0 => self.journal_progress = Some((self.done, self.total)),
            "deferred" | "done" if self.total > 0 && self.journal_summary.is_some() => {
                self.deferred_progress = Some((self.done, self.total))
            }
            _ => {}
        }
        if line.contains("--precompile: journal: ") {
            if let Some(j) = &self.journal_summary {
                // `1854 of 1854 pipelines in ...`
                if let (Some(d), Some(t)) = (parse_u(j.split(' ').next().unwrap_or("")), num_after(j, " of ")) {
                    self.journal_progress = Some((d, t as u64));
                }
            }
        }
    }

    fn feed_line(&mut self, line: &str, live: bool) {
        self.lines += 1;
        if is_error(line) {
            self.errors += 1;
        }
        if plan_line(self, line) {
            return;
        }
        if let Some(rest) = after(line, "PL6 progress [") {
            self.progress(rest);
        } else if let Some(rest) = after(line, "pso warmup slow build: #") {
            // `#91 end NAME (key ..) tid N: T ms, compiled`
            if let Some(r) = after(rest, " end ") {
                let name = r.split(' ').next().unwrap_or_default().to_string();
                let tail = r.rsplit_once(": ").map_or("", |x| x.1);
                let ms = num_before(tail, " ms").unwrap_or(0.0) as u64;
                let how = tail.rsplit_once(", ").map_or("", |x| x.1).trim().to_string();
                self.push(Finished { name, ms, how, words: None });
            }
        } else if let Some(rest) = after(line, "pso warmup: ") {
            // `100 of 1885 after 14.0 s (100 built, 0 failed, 0 stale, ...)`
            if self.run_min.is_none() || self.phase.is_empty() {
                if let (Some(d), Some(t)) = (parse_u(rest.split(' ').next().unwrap_or("")), num_after(rest, " of ")) {
                    self.done = d;
                    self.total = t as u64;
                    if self.phase.is_empty() {
                        "journal".clone_into(&mut self.phase);
                    }
                }
            }
            if let Some(f) = num_before(rest, " failed") {
                self.failed_journal = self.failed_journal.max(f as u64);
            }
        } else if let Some(rest) = after(line, "--precompile: journal: ").filter(|r| r.contains(" pipelines in ")) {
            // `1854 of 1854 pipelines in 3086.7 s (0 failed, 0 stale)`
            if let Some(f) = num_before(rest, " failed") {
                self.failed_journal = self.failed_journal.max(f as u64);
            }
            self.journal_summary = Some(rest.trim().to_string());
            "deferred".clone_into(&mut self.phase);
        } else if let Some(rest) = after(line, "--precompile: deferred compute") {
            let rest = rest.trim_start_matches([' ', ':']);
            if rest.starts_with("on ") {
                self.deferred_summary = Some(rest.to_string());
            } else {
                // `944 of 944 built (0 compiled, the rest from the cache; 0 failed); 3144.9 s in all`
                if let Some(f) = num_before(rest, " failed") {
                    self.failed_deferred = self.failed_deferred.max(f as u64);
                }
                if let (Some(d), Some(t)) = (parse_u(rest.split(' ').next().unwrap_or("")), num_after(rest, " of ")) {
                    self.done = d;
                    self.total = t as u64;
                }
                self.deferred_summary = Some(rest.to_string());
                if rest.contains(" in all") {
                    self.finished = true;
                    "done".clone_into(&mut self.phase);
                    self.in_flight = 0;
                    self.in_flight_giants = 0;
                    self.eta_min = Some(0.0);
                }
            }
        } else if let Some(rest) = after(line, "--precompile: ") {
            // `485/2247 libgfx/lib_cs_01641 (1288187 words): 160255 ms (compiled); working set ...`
            let mut it = rest.splitn(2, ' ');
            let head = it.next().unwrap_or("");
            if let Some((d, t)) = head.split_once('/') {
                if let (Some(d), Some(t)) = (parse_u(d), parse_u(t)) {
                    let r = it.next().unwrap_or("");
                    let name = r.split(' ').next().unwrap_or_default().to_string();
                    let words = num_after(r, "(").filter(|_| r.contains(" words)")).map(|w| w as u64);
                    let after_colon = r.split_once("): ").map_or("", |x| x.1);
                    let ms = num_before(after_colon, " ms").unwrap_or(0.0) as u64;
                    let how = after_colon
                        .split_once('(')
                        .and_then(|x| x.1.split_once(')'))
                        .map_or("", |x| x.0)
                        .to_string();
                    if self.phase.is_empty() || self.phase == "journal" {
                        "deferred".clone_into(&mut self.phase);
                    }
                    if self.run_min.is_none() || self.phase == "deferred" {
                        self.done = d;
                        self.total = t;
                    }
                    if let Some(ws) = num_after(r, "working set ") {
                        self.ws_mib = ws as u64;
                    }
                    if let Some(c) = num_after(r, "committed ") {
                        self.committed_mib = c as u64;
                    }
                    self.push(Finished { name, ms, how, words });
                }
            }
        } else if let Some(rest) = after(line, "pipeline cache: wrote ") {
            let bytes = parse_u(rest.split(' ').next().unwrap_or("")).unwrap_or(0);
            let secs = rest.rsplit_once(" in ").and_then(|x| num_before(x.1, " s")).unwrap_or(0.0);
            self.last_write = Some(CacheWrite {
                bytes,
                secs,
                run_min: self.run_min,
                seen_at: live.then(std::time::SystemTime::now),
            });
        } else if let Some(rest) = after(line, "pipeline cache: loaded ") {
            self.loaded_bytes = parse_u(rest.split(' ').next().unwrap_or(""));
        }
    }

    fn push(&mut self, f: Finished) {
        self.finished_count += 1;
        if self.recent.len() == RECENT {
            self.recent.pop_front();
        }
        self.recent.push_back(f);
    }

    /// `journal, 22.5 min]: 874/1854 done (giants 91/230), 18 in flight (18 giants), 19.8 modules/min and 4.5
    /// giants/min over the last 9.5 min, ETA 31 min; working set 28513 MiB, committed 31856 MiB, 25740 MiB free of
    /// 65267`
    fn progress(&mut self, rest: &str) {
        if let Some((ph, r)) = rest.split_once(']') {
            let mut p = ph.split(',');
            let name = p.next().unwrap_or("").trim();
            if !name.is_empty() {
                name.clone_into(&mut self.phase);
            }
            self.run_min = p.next().and_then(|m| num_before(m, " min"));
            let r = r.trim_start_matches([':', ' ']);
            if let Some((d, t)) = r.split(' ').next().and_then(|x| x.split_once('/')) {
                if let (Some(d), Some(t)) = (parse_u(d), parse_u(t)) {
                    self.done = d;
                    self.total = t;
                }
            }
            if let Some(g) = after(r, "(giants ") {
                if let Some((d, t)) = g.split(')').next().and_then(|x| x.split_once('/')) {
                    self.giants_done = parse_u(d).unwrap_or(0);
                    self.giants_total = parse_u(t).unwrap_or(0);
                }
            }
            self.in_flight = num_before(r, " in flight").unwrap_or(0.0) as u64;
            self.in_flight_giants = after(r, " in flight (").and_then(|x| num_before(x, " giants")).unwrap_or(0.0) as u64;
            self.mods_per_min = num_before(r, " modules/min").unwrap_or(0.0);
            self.giants_per_min = after(r, " modules/min and ").and_then(|x| num_before(x, " giants/min")).unwrap_or(0.0);
            self.eta_min = after(r, "ETA ").and_then(|x| {
                let w = x.split(' ').next().unwrap_or("");
                parse_f(w)
            });
            if let Some(v) = num_after(r, "working set ") {
                self.ws_mib = v as u64;
            }
            if let Some(v) = num_after(r, "committed ") {
                self.committed_mib = v as u64;
            }
            if let Some(v) = num_before(r, " MiB free") {
                self.free_mib = v as u64;
            }
            if let Some(v) = num_after(r, " free of ") {
                self.phys_mib = v as u64;
            }
        }
    }

    /// All failed pipelines reported.
    pub fn failed(&self) -> u64 {
        self.failed_journal + self.failed_deferred
    }
}

pub use super::level::is_error;

#[cfg(test)]
mod tests {
    use super::*;

    const PROGRESS: &str = "[rt] pso: PL6 progress [journal, 22.5 min]: 874/1854 done (giants 91/230), 18 in flight (18 giants), 19.8 modules/min and 4.5 giants/min over the last 9.5 min, ETA 31 min; working set 28513 MiB, committed 31856 MiB, 25740 MiB free of 65267";

    #[test]
    fn progress_line() {
        let mut s = PrecompileState::default();
        s.feed(PROGRESS, true);
        assert_eq!(s.phase, "journal");
        assert_eq!((s.done, s.total, s.giants_done, s.giants_total), (874, 1854, 91, 230));
        assert_eq!((s.in_flight, s.in_flight_giants), (18, 18));
        assert_eq!(s.mods_per_min, 19.8);
        assert_eq!(s.giants_per_min, 4.5);
        assert_eq!(s.eta_min, Some(31.0));
        assert_eq!(s.run_min, Some(22.5));
        assert_eq!((s.ws_mib, s.committed_mib, s.free_mib, s.phys_mib), (28513, 31856, 25740, 65267));
    }

    #[test]
    fn progress_line_without_eta() {
        let mut s = PrecompileState::default();
        s.feed("[rt] pso: PL6 progress [journal, 0.4 min]: 210/1885 done (giants 0/236), 18 in flight (1 giants), 0.0 modules/min and 0.0 giants/min over the last 0.0 min, ETA unknown yet; working set 6346 MiB, committed 7504 MiB, 42796 MiB free of 65267", false);
        assert_eq!((s.done, s.total, s.giants_total, s.in_flight_giants), (210, 1885, 236, 1));
        assert_eq!(s.eta_min, None);
        assert_eq!(s.free_mib, 42796);
    }

    #[test]
    fn module_line() {
        let mut s = PrecompileState::default();
        s.feed("[rt] pso: --precompile: 485/2247 libgfx/lib_cs_01641 (1288187 words): 160255 ms (compiled); working set 3255 MiB, committed 4313 MiB", true);
        assert_eq!((s.done, s.total), (485, 2247));
        let f = s.recent.back().unwrap();
        assert_eq!(f.name, "libgfx/lib_cs_01641");
        assert_eq!((f.ms, f.how.as_str(), f.words), (160255, "compiled", Some(1288187)));
        assert_eq!(s.ws_mib, 3255);
        s.feed("[rt] pso: --precompile: 1/2247 libgfx/lib_cs_01637 (1570779 words): 159 ms (cached); working set 3255 MiB, committed 4313 MiB", true);
        assert_eq!(s.recent.back().unwrap().how, "cached");
    }

    #[test]
    fn slow_build_and_warmup() {
        let mut s = PrecompileState::default();
        s.feed("[rt] pso warmup: 100 of 1885 after 14.0 s (100 built, 2 failed, 0 stale, 165 rebuilt by name)", false);
        assert_eq!((s.done, s.total, s.failed()), (100, 1885, 2));
        s.feed("[rt] pso warmup slow build: #91 end libgfx/lib_ms_11080+libgfx/lib_ps_11079 (key 8e68d54b90122871) tid 100016: 6004 ms, compiled", false);
        let f = s.recent.back().unwrap();
        assert_eq!(f.name, "libgfx/lib_ms_11080+libgfx/lib_ps_11079");
        assert_eq!((f.ms, f.how.as_str()), (6004, "compiled"));
    }

    #[test]
    fn phase_lines_and_cache() {
        let mut s = PrecompileState::default();
        s.feed("[rt] d3d12: pipeline cache: loaded 3925301233 bytes from C:\\x\\pipeline_cache.bin", false);
        assert_eq!(s.loaded_bytes, Some(3925301233));
        s.feed(PROGRESS, false);
        s.feed("[rt] d3d12: pipeline cache: wrote 3076763403 bytes to C:\\x\\pipeline_cache.bin in 44.47 s", true);
        let w = s.last_write.clone().unwrap();
        assert_eq!((w.bytes, w.secs, w.run_min), (3076763403, 44.47, Some(22.5)));
        assert!(w.seen_at.is_some());
        s.feed("[rt] pso: --precompile: journal: 1854 of 1854 pipelines in 3086.7 s (3 failed, 0 stale)", false);
        assert_eq!(s.failed(), 3);
        assert_eq!(s.phase, "deferred");
        s.feed("[rt] pso: --precompile: deferred compute on 18 threads: 944 in 5 s, 11234.0 shaders/min (0 compiled: 0.0/min); 0 waits for memory; peak working set 38999 MiB", false);
        assert!(!s.finished);
        s.feed("[rt] pso: --precompile: deferred compute: 944 of 944 built (0 compiled, the rest from the cache; 1 failed); 3144.9 s in all", false);
        assert!(s.finished);
        assert_eq!((s.done, s.total, s.failed()), (944, 944, 4));
        assert_eq!(s.phase, "done");
        assert_eq!(s.journal_progress, Some((1854, 1854)));
        assert_eq!(s.deferred_progress, Some((944, 944)));
    }

    #[test]
    fn recent_is_capped() {
        let mut s = PrecompileState::default();
        for i in 0..50 {
            s.feed(&format!("[rt] pso: --precompile: {i}/50 lib/lib_cs_{i:05} (10 words): 5 ms (cached); working set 1 MiB, committed 1 MiB"), false);
        }
        assert_eq!(s.recent.len(), RECENT);
        assert_eq!(s.recent.back().unwrap().name, "lib/lib_cs_00049");
        assert_eq!(s.finished_count, 50);
    }

    #[test]
    fn errors() {
        assert!(is_error("[rt] vulkan: VK_ERROR_DEVICE_LOST: the GPU device was lost"));
        assert!(!is_error("[rt] pso warmup: 25 of 1885 after 7.8 s (25 built, 0 failed, 0 stale, 68 rebuilt by name)"));
        assert!(is_error("[rt] pso: build failed: lib/x"));
    }

    /// Real lines: the tail of the live precompile.log (only the last 300 KB is read), when it exists.
    #[test]
    fn real_log_tail() {
        let p = crate::env::precompile_log();
        let Some(text) = crate::tail::read_tail_text(&p, 300 << 10) else { return };
        let mut s = PrecompileState::default();
        for l in text.lines() {
            s.feed(l, false);
        }
        assert!(s.lines > 0);
        if text.contains("PL6 progress [") {
            assert!(s.total > 0, "a progress line gives a total");
            assert!(!s.phase.is_empty());
        }
    }
}
