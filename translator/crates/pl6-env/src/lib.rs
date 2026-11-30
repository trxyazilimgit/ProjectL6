//! PROJECT L6: the translator's single read point for environment switches.
//!
//! `var` and `var_os` behave exactly like `std::env::var` / `std::env::var_os`; before reading they check a
//! switch-like name (PROJECTL6_*, RC_*, SR_*) against the registry, runtime/pl6_switches.h, and report a name that is
//! not listed once on stderr. `warn_environment` (called first in `main`) reports such variables in the environment
//! and old-style names (another prefix in front of a registered PROJECTL6_ switch's suffix), which are not read.

use std::ffi::{OsStr, OsString};
use std::sync::Mutex;

include!(concat!(env!("OUT_DIR"), "/switches.rs"));

static REPORTED: Mutex<Vec<String>> = Mutex::new(Vec::new());

const PREFIX: &str = "PROJECTL6_";

fn switch_like(name: &str) -> bool {
    name.starts_with(PREFIX) || name.starts_with("RC_") || name.starts_with("SR_")
}

/// True when `name` is in the registry.
pub fn known(name: &str) -> bool {
    NAMES.binary_search(&name).is_ok()
}

fn note(name: &OsStr) {
    let Some(name) = name.to_str() else { return };
    if !switch_like(name) || known(name) {
        return;
    }
    let mut seen = REPORTED.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.iter().any(|s| s == name) {
        seen.push(name.to_string());
        eprintln!("[pl6-env] {name} is read but not listed in runtime/pl6_switches.h");
    }
}

/// `std::env::var` through the registry check.
pub fn var<K: AsRef<OsStr>>(key: K) -> Result<String, std::env::VarError> {
    note(key.as_ref());
    std::env::var(key)
}

/// `std::env::var_os` through the registry check.
pub fn var_os<K: AsRef<OsStr>>(key: K) -> Option<OsString> {
    note(key.as_ref());
    std::env::var_os(key)
}

/// Reports unknown switch-like variables and old names in the environment.
pub fn warn_environment() {
    for (k, _) in std::env::vars_os() {
        let Some(name) = k.to_str() else { continue };
        if switch_like(name) {
            if !known(name) {
                eprintln!("[pl6-env] {name} is set but not listed in runtime/pl6_switches.h");
            }
            continue;
        }
        let Some((prefix, suffix)) = name.split_once('_') else { continue };
        if prefix.is_empty() || !prefix.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit()) {
            continue;
        }
        let new = format!("{PREFIX}{suffix}");
        if known(&new) {
            eprintln!("[pl6-env] {name} is an old name and is not read; set {new} instead");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn names_are_sorted_and_prefixed() {
        assert!(NAMES.windows(2).all(|w| w[0] < w[1]));
        assert!(NAMES.iter().all(|n| switch_like(n) || *n == "CFG_CASES" || *n == "W64OPT_DUMP"));
    }
}
