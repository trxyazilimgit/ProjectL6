//! The panel's settings (last choices, window geometry) in %LOCALAPPDATA%\ProjectL6\panel.json.

use crate::jobs::{GameOpts, TranslateOpts};
use serde::{Deserialize, Serialize};

/// Everything remembered.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Translation card.
    pub translate: TranslateOpts,
    /// Precompile mode index.
    pub precompile_mode: usize,
    /// Game card.
    pub game: GameOpts,
    /// Window inner size in points.
    pub window_size: Option<[f32; 2]>,
    /// Window outer position in points.
    pub window_pos: Option<[f32; 2]>,
    /// The log pane is collapsed.
    pub log_collapsed: bool,
    /// The log pane's filter.
    pub log_filter: String,
    /// Show only error lines.
    pub log_errors_only: bool,
    /// The log pane's height share (0.15 - 0.85 of the window).
    pub log_share: f32,
    /// The UI language (None: not chosen yet, Windows' UI language decides).
    pub lang: Option<crate::i18n::Lang>,
    /// The tab shown last.
    pub tab: usize,
    /// The recent-lines strip under the tabs is open.
    pub strip_open: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            translate: TranslateOpts::default(),
            precompile_mode: 0,
            game: GameOpts::default(),
            window_size: None,
            window_pos: None,
            log_collapsed: false,
            log_filter: String::new(),
            log_errors_only: false,
            log_share: 0.35,
            lang: None,
            tab: 0,
            strip_open: true,
        }
    }
}

impl Settings {
    /// Reads the settings (defaults when missing or unreadable).
    pub fn load() -> Self {
        std::fs::read_to_string(crate::env::settings_file())
            .ok()
            .and_then(|t| Self::parse(&t))
            .unwrap_or_default()
    }

    /// Parses the settings text; a UTF-8 byte-order mark (some editors and PowerShell 5 write one) is skipped.
    pub fn parse(t: &str) -> Option<Self> {
        serde_json::from_str(t.trim_start_matches('\u{feff}')).ok()
    }

    /// Writes the settings (on a helper thread: the UI never waits for the disk).
    pub fn save(&self) {
        let s = self.clone();
        std::thread::spawn(move || {
            let p = crate::env::settings_file();
            if let Some(d) = p.parent() {
                let _ = std::fs::create_dir_all(d);
            }
            if let Ok(t) = serde_json::to_string_pretty(&s) {
                let tmp = p.with_extension("json.tmp");
                if std::fs::write(&tmp, t).is_ok() {
                    let _ = std::fs::rename(&tmp, &p);
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tab saved last opens again, also when the file starts with a byte-order mark.
    #[test]
    fn tab_survives_a_bom() {
        let s = Settings { tab: 2, ..Settings::default() };
        let t = serde_json::to_string_pretty(&s).unwrap();
        assert_eq!(Settings::parse(&t).unwrap().tab, 2);
        assert_eq!(Settings::parse(&format!("\u{feff}{t}")).unwrap().tab, 2);
        assert!(Settings::parse("not json").is_none());
    }
}
