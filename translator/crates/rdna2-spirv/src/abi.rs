//! The runtime ABI translated shaders are built against.
//!
//! A translated module relies on a contract with the runtime that loads it: push-constant layout, where the
//! title address window sits, how descriptors are looked up, and so on. A module translated against an older
//! contract still validates, so the runtime would load it without complaint and then fault on the GPU (a lost
//! device). Shaders translated before the title address window existed used `heap_base + VA`, and the runtime
//! that expects the window lost the device on the language screen.
//!
//! Every `index.json` entry the Rust translator writes carries [`ABI_VERSION`] as `"abi"` and [`ABI_FEATURES`]
//! as `"abi_features"`. Merging, installing and `check-installed` refuse an entry whose `abi` is missing or
//! lower than [`ABI_VERSION`], so it is translated again instead of being loaded.
//!
//! **When the runtime contract changes, bump [`ABI_VERSION`] (and name the new feature in [`ABI_FEATURES`]).
//! That is the only step: every shader installed under the old number is then flagged as stale.** The field is
//! index metadata only and does not change the SPIR-V.

/// The runtime ABI version. Bump it whenever the contract between translated shaders and the runtime changes.
pub const ABI_VERSION: u32 = 1;

/// The ABI features a module built at [`ABI_VERSION`] relies on, recorded in each index entry for diagnosis.
pub const ABI_FEATURES: &[&str] = &[
    // Xbox virtual addresses go through the title address window (push constants), not `heap_base + VA`.
    "title_window",
    // Descriptors are looked up through the runtime's descriptor map buffer (`desc_lookup`).
    "desc_map",
    // User SGPRs arrive as 32 push-constant words.
    "user_data_32",
    // Window header dword 6 (arena + 0xFFF8) may hold the arena size in bytes; 0 reads as 4 GiB. A VA outside the
    // window and at or above it reads window page 0 (the scratch page) instead of heap base + VA (gen/memory.rs).
    "arena_limit_header",
    // Window header dword 7 (arena + 0xFFFC) may hold the lowest VA outside the arena the runtime hands out (upload,
    // readback and sparse buffers: device address minus heap base), in 64 KiB units; the clamp above stops there.
    "out_of_arena_header",
    // Header bytes 0xFFD0..0xFFDF (arena + 0xFFD0) may hold the runtime's two outside-arena VA bands (u32 first / end
    // pages, 64 KiB units of VA mod 2^48, low band then high band; all zero = none). When any is published, the clamp
    // spares only the arena, the window and the bands (a band VA keeps heap base + its sign-extended 48 bits) instead
    // of stopping at dword 7.
    "va_band_header",
    // Header bytes 0xFFC8 / 0xFFCC may hold the 64-bit device address of a writable sink (at least 128 KiB + 1 KiB):
    // clamped stores and atomics go there at VA & 0xffff instead of the scratch page; 0 = the scratch page.
    "write_sink_header",
];

/// Why an index entry cannot be loaded against this ABI, or `None` when it is current.
pub fn stale_reason(entry: &serde_json::Value) -> Option<String> {
    match entry.get("abi").and_then(serde_json::Value::as_u64) {
        None => Some("no abi field (translated before the ABI was recorded)".into()),
        Some(v) if v < u64::from(ABI_VERSION) => Some(format!("abi {v} < {ABI_VERSION}")),
        Some(v) if v > u64::from(ABI_VERSION) => {
            Some(format!("abi {v} is newer than this tool ({ABI_VERSION})"))
        }
        Some(_) => None,
    }
}

/// The ABI fields for an index entry.
pub fn fields() -> serde_json::Value {
    let mut features: Vec<&str> = ABI_FEATURES.to_vec();
    // Header bytes 0xFFB0..0xFFC7 may hold the runtime's page map of the band VAs (device address, then the low and
    // high band's first page and page count): a band VA past the arena whose page bit is clear is clamped too.
    if crate::assemble::page_map_on() {
        features.push("va_page_map_header");
    }
    // Header bytes 0xFFA8 / 0xFFAC may hold the device address of the runtime's witness ring: every clamped access
    // appends (module id, site, VA) there (gen/memory.rs witness_call).
    if crate::assemble::witness_on() {
        features.push("witness_ring_header");
    }
    serde_json::json!({ "abi": ABI_VERSION, "abi_features": features })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn stale_entries() {
        assert!(stale_reason(&json!({"file": "a.spv"})).is_some());
        assert!(stale_reason(&json!({"abi": 0})).is_some());
        assert!(stale_reason(&fields()).is_none());
    }
}
