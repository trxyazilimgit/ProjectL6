//! The translator's output (`retranslate --progress-json`): JSON progress lines between its usual text.

use serde_json::Value;

/// The state read from the translator's output so far.
#[derive(Clone, Debug, Default)]
pub struct TranslateState {
    /// Lines parsed.
    pub lines: u64,
    /// enumerate, prefilter, translate, validate, install, done.
    pub phase: String,
    /// Done of the phase.
    pub done: u64,
    /// Total of the phase.
    pub total: u64,
    /// Programs changed.
    pub changed: u64,
    /// Programs unchanged.
    pub unchanged: u64,
    /// Programs falling back.
    pub fallback: u64,
    /// Items a second.
    pub rate: f64,
    /// Seconds left (negative: unknown).
    pub eta_s: f64,
    /// Seconds since the start.
    pub elapsed_s: f64,
    /// The last finished program.
    pub current: String,
    /// Peak working set MB.
    pub peak_mb: u64,
    /// The enumeration line.
    pub enumeration: Option<String>,
    /// The "translating N programs on T threads" line.
    pub translating: Option<String>,
    /// The SUMMARY line.
    pub summary: Option<String>,
    /// The report path the translator printed.
    pub report: Option<String>,
    /// An `Error:` line.
    pub error: Option<String>,
}

impl TranslateState {
    /// Feeds one line.
    pub fn feed(&mut self, line: &str) {
        self.lines += 1;
        let l = line.trim();
        if l.starts_with("{\"phase\"") {
            if let Ok(v) = serde_json::from_str::<Value>(l) {
                self.progress(&v);
                return;
            }
        }
        if l.starts_with("SUMMARY ") {
            self.summary = Some(l.to_string());
        } else if let Some(r) = l.strip_prefix("report: ") {
            self.report = Some(r.to_string());
        } else if l.starts_with("translating ") && l.contains(" programs on ") {
            self.translating = Some(l.to_string());
        } else if l.contains(" programs in ") && l.contains(" selected; enumerated in ") {
            self.enumeration = Some(l.to_string());
        } else if l.starts_with("Error: ") || l.starts_with("error: ") {
            self.error = Some(l.to_string());
        }
    }

    fn progress(&mut self, v: &Value) {
        let u = |k: &str| v.get(k).and_then(Value::as_u64).unwrap_or(0);
        let f = |k: &str| v.get(k).and_then(Value::as_f64).unwrap_or(0.0);
        self.phase = v.get("phase").and_then(Value::as_str).unwrap_or("").to_string();
        self.done = u("done");
        self.total = u("total");
        self.changed = u("changed");
        self.unchanged = u("unchanged");
        self.fallback = u("fallback");
        self.rate = f("rate_per_s");
        self.eta_s = v.get("eta_s").and_then(Value::as_f64).unwrap_or(-1.0);
        self.elapsed_s = f("elapsed_s");
        if let Some(c) = v.get("current").and_then(Value::as_str) {
            if !c.is_empty() {
                self.current = c.to_string();
            }
        }
        self.peak_mb = self.peak_mb.max(u("peak_rss_mb"));
    }

    /// A progress JSON line (hidden in the log pane).
    pub fn is_progress_line(line: &str) -> bool {
        line.trim_start().starts_with("{\"phase\"")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_and_summary() {
        let mut s = TranslateState::default();
        s.feed("48111 programs in C:\\L\\shaders_v2\\spirv (30 roots), 1 selected; enumerated in 16.4s");
        assert!(s.enumeration.is_some());
        s.feed("translating 1 programs on 22 threads, memory budget 6144 MB");
        assert!(s.translating.is_some());
        s.feed(r#"{"phase":"translate","done":1,"total":1,"changed":0,"unchanged":1,"fallback":0,"rate_per_s":0.16,"eta_s":0.0,"elapsed_s":22.8,"current":"lib/lib_cs_01726","peak_rss_mb":949}"#);
        assert_eq!((s.phase.as_str(), s.done, s.total, s.unchanged), ("translate", 1, 1, 1));
        assert_eq!(s.current, "lib/lib_cs_01726");
        assert_eq!(s.peak_mb, 949);
        assert_eq!(s.rate, 0.16);
        s.feed("SUMMARY dry-run: programs 1, changed 0, unchanged 1, failed(fallback) 0, excluded 0, retried 0, wall 22.8s (pool 6.4s), 0.0 programs/s, peak RSS 1788 MB; 1 translations, 0 skipped (other source), 0 skipped (same inputs as a failed root), 0 spirv-val runs, manifest 1 cached / 0 read");
        assert!(s.summary.as_deref().unwrap().starts_with("SUMMARY dry-run"));
        s.feed("report: C:\\x\\retranslate_report.json");
        assert_eq!(s.report.as_deref(), Some("C:\\x\\retranslate_report.json"));
        s.feed(r#"{"phase":"done","done":1,"total":1,"changed":0,"unchanged":1,"fallback":0,"rate_per_s":0.16,"eta_s":0.0,"elapsed_s":23.9,"current":"","peak_rss_mb":1788}"#);
        assert_eq!(s.phase, "done");
        assert_eq!(s.current, "lib/lib_cs_01726", "an empty current keeps the last one");
        assert_eq!(s.peak_mb, 1788);
    }

    #[test]
    fn unknown_eta_and_errors() {
        let mut s = TranslateState::default();
        s.feed(r#"{"phase":"enumerate","done":0,"total":0,"changed":0,"unchanged":0,"fallback":0,"rate_per_s":0.0,"eta_s":-1.0,"elapsed_s":0.2,"current":"","peak_rss_mb":0}"#);
        assert_eq!(s.eta_s, -1.0);
        assert!(TranslateState::is_progress_line(r#"{"phase":"x"}"#));
        s.feed("Error: spirv-val not found (--spirv-val, or --no-validate)");
        assert!(s.error.is_some());
    }
}
