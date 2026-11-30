//! Which log lines are real errors (red in the log pane). Periodic status lines that merely mention errors or
//! failures with a zero count ("0 errors", "failed: none", "(0 failed") are not.

/// A real error line.
pub fn is_error(line: &str) -> bool {
    const ALWAYS: [&str; 6] =
        ["VK_ERROR_DEVICE_LOST", "device fault", "read invalid address", "write invalid address", "crash:", "panicked"];
    if ALWAYS.iter().any(|p| line.contains(p)) {
        return true;
    }
    // A host exception the runtime says it may still handle (null accesses it recovers from) is routine.
    if line.contains("exception 0x") && !line.contains("(may yet be handled)") {
        return true;
    }
    if word_with_count(line, "failed") || word_with_count(line, "error") {
        return true;
    }
    line.contains("VK_ERROR_") || line.starts_with("Error:") || line.starts_with("error:")
}

/// `word` (any case, also as a prefix: "errors", "failed(fallback)") occurs with a non-zero or no count: the number
/// right before it, or right after it (`failed 3`, `failed: none`).
fn word_with_count(line: &str, word: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    let mut from = 0;
    while let Some(i) = lower[from..].find(word).map(|i| i + from) {
        from = i + word.len();
        // Inside a longer identifier (VK_ERROR_..., "errorlevel"): skip.
        let prev = lower[..i].chars().next_back();
        if prev.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') {
            continue;
        }
        let before = lower[..i].trim_end();
        let num_before: String = before.chars().rev().take_while(|c| c.is_ascii_digit()).collect();
        if !num_before.is_empty() {
            if num_before.chars().any(|c| c != '0') {
                return true;
            }
            continue;
        }
        if before.ends_with(" no") || before.ends_with("without") {
            continue;
        }
        // The rest of the word ("errors", "failed(fallback)") and what follows.
        let rest = &lower[from..];
        let rest = rest.trim_start_matches(|c: char| c.is_ascii_alphabetic());
        let rest = rest.trim_start_matches(['(', ')', ':', ' ', '=']).trim_start_matches("fallback)").trim_start();
        if rest.starts_with("none") || rest.starts_with('0') && !rest[1..].starts_with(|c: char| c.is_ascii_digit()) {
            continue;
        }
        let n: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !n.is_empty() {
            if n.chars().any(|c| c != '0') {
                return true;
            }
            continue;
        }
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::is_error;

    #[test]
    fn status_lines_are_not_errors() {
        for l in [
            "[rt] audio: APU summary at 94365234 ms: activate 2 process 122 reset 0 deactivate 1, 0 errors, 116496 frames decoded, 5529 polls, 125 results returned, 0 pending; 0 DSP submits; coprocessor command:count 2:1",
            "[rt] async summary: 10 begun, 10 completed; pending: none failed: none",
            "[rt] pso warmup: 25 of 1885 after 7.8 s (25 built, 0 failed, 0 stale, 68 rebuilt by name)",
            "[rt] pso: --precompile: journal: 1854 of 1854 pipelines in 3086.7 s (0 failed, 0 stale)",
            "[rt] pso: --precompile: deferred compute: 944 of 944 built (0 compiled, the rest from the cache; 0 failed); 3144.9 s in all",
            "[rt] dstorage summary: 19029 enqueued, 19028 ok, 0 failed, 0 cancelled; 751 status entries (0 with a failure), 0 fence signals",
            "SUMMARY dry-run: programs 1, changed 0, unchanged 1, failed(fallback) 0, excluded 0, retried 0",
            "[rt] d3d12: PROJECTL6_HEAP_SYNC over 10.0 s: 697 syncs, 501 GPU waits 42 ms in all, longest 4 ms, 0 gave up",
            "[rt] null access (may yet be handled): exception 0xc0000005 at host:ntdll.dll+0x1ff2a read 0x668 (page state 0x10000 type 0x0 protect 0x1) thread 89544",
            "[rt] pso warmup slow build: #91 end libgfx/lib_ms_11080+libgfx/lib_ps_11079 (key 8e68d54b90122871) tid 100016: 6004 ms, compiled",
        ] {
            assert!(!is_error(l), "not an error: {l}");
        }
    }

    #[test]
    fn real_errors() {
        for l in [
            "[rt] vulkan: VK_ERROR_DEVICE_LOST: the GPU device was lost; fences now read UINT64_MAX",
            "[rt] vulkan: device fault (5): ; 2 addresses, 0 vendor records",
            "[rt] vulkan:   read invalid address 0x52f4db000 (precision 0x1000)",
            "[rt] vulkan:   write invalid address 0x52f4db000 (precision 0x1000)",
            "[rt] crash: access violation in the title",
            "[rt] unhandled: exception 0xc0000005 at title+0x1234",
            "[rt] pso warmup: 100 of 1885 after 14.0 s (100 built, 2 failed, 0 stale, 165 rebuilt by name)",
            "[rt] d3d12: WriteToSubresource/ReadFromSubresource staging copy failed; replay result 10",
            "[rt] audio: APU summary at 1 ms: activate 0 process 0 reset 0 deactivate 0, 3 errors, 0 frames decoded",
            "[rt] async summary: 11 begun, 10 completed; pending: none failed: 1",
            "Error: spirv-val not found (--spirv-val, or --no-validate)",
            "[rt] loader: error opening the overlay",
        ] {
            assert!(is_error(l), "an error: {l}");
        }
    }
}
