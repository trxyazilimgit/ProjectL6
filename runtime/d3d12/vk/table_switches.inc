// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 1922-2030):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: table import switches, V# plausibility, giant_lru.
// Preceded by: diag/diag_va_history.inc.
static bool pl6_root_view_import() {
    static const bool on = pl6_on("PROJECTL6_ROOT_VIEW_IMPORT");
    return on;
}
static std::uint64_t pl6_root_view_bytes() {
    static const std::uint64_t bytes = [] {
        char v[16] = {};
        unsigned long kb = 128;
        if (pl6_env::GetA("PROJECTL6_ROOT_VIEW_IMPORT_KB", v, sizeof v)) kb = std::strtoul(v, nullptr, 10);
        return std::uint64_t(std::clamp<unsigned long>(kb, 1, 4096)) << 10;
    }();
    return bytes;
}
static bool pl6_table_retry() {
    static const bool on = pl6_on("PROJECTL6_TABLE_RETRY");
    return on;
}
static bool pl6_slot31_import() {
    static const bool on = pl6_on("PROJECTL6_SLOT31_IMPORT");
    return on;
}
static bool pl6_slot31_reimport() {
    static const bool on = pl6_slot31_import() && pl6_on("PROJECTL6_SLOT31_REIMPORT");
    return on;
}
static bool pl6_vsharp_strict() {
    static const bool on = pl6_on("PROJECTL6_VSHARP_STRICT");
    return on;
}
// The slot-31 GPU page range (the 16 GiB the title reserves at 0x4400000000 for queue slot 31's mappings).
static bool in_slot31_range(std::uint64_t va) { return va >= 0x4400000000ull && va < 0x4800000000ull; }
// A buffer descriptor's word 3: a FORMAT (bits 18:12) and four DST_SELs (3 bits each) of 0, 1 or 4..7.
static bool vsharp_word3_plausible(std::uint32_t d3) {
    if (!((d3 >> 12) & 0x7f)) return false;
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t sel = (d3 >> (3 * i)) & 7;
        if (sel == 2 || sel == 3) return false;
    }
    return true;
}

class PipelineState;  // the pipeline LRU set (DeviceState::lru_pipelines)

// The giant LRU's shared state (giant_lru_round; PipelineState::build_compute logs each rebuild and feeds the thrash
// guard: a giant built again within 2 s of its eviction raises the count cap by 8).
namespace giant_lru {
inline std::size_t words_threshold() {
    static const std::size_t words = [] {
        char t[24] = {};
        return pl6_env::GetA("PROJECTL6_LRU_GIANT_WORDS", t, sizeof t) ? std::size_t(std::strtoull(t, nullptr, 10))
                                                                                : std::size_t(500000);
    }();
    return words;
}
inline std::atomic<unsigned> cap_bonus{0};          // +8 per thrash
// The ISA estimates and caps giant_lru_round works with (its comments say where each number comes from); shared
// with PROJECTL6_PIPELINE_PRELOAD, which keeps what it builds ahead under them.
struct Caps {
    double cap_mib, mib_per_mword, total_budget, graphics_mib_per_mword, small_mib_per_mword, mid_mib_per_mword;
};
inline const Caps& caps() {
    static const Caps c = [] {
        const auto env = [](const char* name, double fallback) {
            char t[24] = {};
            return pl6_env::GetA(name, t, sizeof t) ? std::strtod(t, nullptr) : fallback;
        };
        return Caps{env("PROJECTL6_LRU_GIANT_CAP_MB", 600),         env("PROJECTL6_LRU_GIANT_MIB_PER_MWORD", 4.2),
                    env("PROJECTL6_ISA_BUDGET_MB", 700),            env("PROJECTL6_ISA_GRAPHICS_MIB_PER_MWORD", 0.5),
                    env("PROJECTL6_ISA_SMALL_MIB_PER_MWORD", 2.0),  env("PROJECTL6_ISA_MID_MIB_PER_MWORD", 3.0)};
    }();
    return c;
}
inline double isa_mib(std::size_t words) {
    const Caps& c = caps();
    const double rate = words < 50000 ? c.small_mib_per_mword : words < 200000 ? c.mid_mib_per_mword : c.mib_per_mword;
    return double(words) / 1e6 * rate;
}
// The SPIR-V words of every graphics pipeline the driver built (each stage's module, per vkCreateGraphicsPipelines
// that succeeded): their machine code fills the same doubling code heap (run 86: ms=lib_ms_13064 took the +768 MiB
// step at a 2.1 GiB share). Never lowered: graphics pipelines are kept.
inline std::atomic<std::uint64_t> graphics_words{0};
inline std::atomic<std::uint64_t> rebuilds{0}, thrashes{0}, evictions{0};
inline std::atomic<std::uint64_t> rebuild_ms_total{0};
inline std::atomic<std::uint64_t> rebuild_ms_max{0};
// Every deferred pipeline the LRU evicted and a dispatch made again, giant or not; a thrash raises the giants' cap
// only for a giant. Logged: every giant, the first 64 others, then every 64th other.
inline void note_rebuild(const std::string& name, std::size_t words, double ms, double since_eviction_ms, bool giant) {
    const std::uint64_t n = rebuilds.fetch_add(1) + 1;
    const std::uint64_t whole = std::uint64_t(ms);
    rebuild_ms_total.fetch_add(whole);
    for (std::uint64_t m = rebuild_ms_max.load(); whole > m && !rebuild_ms_max.compare_exchange_weak(m, whole);) {
    }
    const bool thrash = since_eviction_ms >= 0 && since_eviction_ms < 2000.0;
    if (thrash) {
        thrashes.fetch_add(1);
        if (giant) cap_bonus.fetch_add(8);
    }
    static std::atomic<std::uint64_t> other_rebuilds{0};
    const std::uint64_t other = giant ? 0 : other_rebuilds.fetch_add(1) + 1;
    if (other > 64 && other % 64) return;
    std::fprintf(stderr, "[rt] d3d12: giant lru: rebuilt %s (%zu words%s) in %.0f ms, %.0f ms after its eviction "
                         "(rebuild %llu, %.0f ms average, %llu thrashes)%s\n", name.c_str(), words,
                 giant ? "" : ", under the giant size", ms, since_eviction_ms, static_cast<unsigned long long>(n),
                 double(rebuild_ms_total.load()) / double(n), static_cast<unsigned long long>(thrashes.load()),
                 !thrash ? "" : giant ? "; THRASH: rebuilt within 2 s, cap raised by 8 giants' worth"
                                      : "; THRASH: rebuilt within 2 s");
}
}  // namespace giant_lru

