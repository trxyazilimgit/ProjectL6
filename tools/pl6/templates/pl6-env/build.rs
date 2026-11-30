//! Reads the switch names from the one registry file, runtime/pl6_switches.h, into a Rust table.

use std::fmt::Write as _;

fn main() {
    let manifest = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let registry = manifest.join("../../../runtime/pl6_switches.h");
    println!("cargo:rerun-if-changed={}", registry.display());
    let text = std::fs::read_to_string(&registry).unwrap_or_else(|e| panic!("{}: {e}", registry.display()));
    let mut names: Vec<&str> = text
        .lines()
        .filter_map(|l| l.strip_prefix("PROJECTL6_SWITCH("))
        .filter_map(|l| l.split(',').next())
        .map(str::trim)
        .collect();
    names.sort_unstable();
    let mut out = String::from("/// Every registered switch name, sorted.\npub const NAMES: &[&str] = &[\n");
    for n in names {
        let _ = writeln!(out, "    {n:?},");
    }
    out.push_str("];\n");
    let dest = std::path::PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR")).join("switches.rs");
    std::fs::write(dest, out).expect("write switches.rs");
}
