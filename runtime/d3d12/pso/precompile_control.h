// projectl6rt --precompile: what to compile (PROJECTL6_PRECOMPILE_USED / PROJECTL6_PRECOMPILE_EXTRA), how far it is (a progress
// line every 30 s), and how it stops (Ctrl+C or <PSO dir>\precompile.stop: no new compile starts, the cache is
// saved, the process ends once the compiles under way are done; a second Ctrl+C saves and ends it at once).
//
//   PROJECTL6_PRECOMPILE_USED=1 (or a file): only the pipelines whose shaders are named in used_order.txt (<PSO dir>,
//       written by game runs in the order shaders were first bound) or the file given, in that order (first used
//       first) instead of the largest first; the journal phase and the deferred compute phase both. The rest is
//       skipped and counted.
//   PROJECTL6_PRECOMPILE_EXTRA=<file>: more names (one a line), ranked after the used list.
//   PROJECTL6_PRECOMPILE_GIANT_WORDS: what the progress line counts as a giant (default 300000 words).
//   PROJECTL6_PRECOMPILE_FLUSH_S: the main pipeline cache is written every this many seconds (default 300; 0 off).
//   PROJECTL6_PRECOMPILE_DEDUP=0: keep journaled pipelines that are the same pipeline once rebuilt by name (default: one).
//   PROJECTL6_PRECOMPILE_USED_LAYER_MODULES=1: the used filter asks for the modules the layer made itself too ("rect-list
//       geometry", "depth24 depth-only fragment": never in used_order.txt), which left out every rect-list variant
//       (run 177: 250 compiled in-game). Default: those are not asked for.
//   PROJECTL6_PRECOMPILE_INGAME_LIST=0: game runs do not list what they compile in-game (<PSO dir>\ingame_compiled.txt),
//       and --precompile neither builds those first nor checks them at its end (pso_store.h, note_ingame).
#pragma once

#include "../../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <windows.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>

namespace pl6::precompile {

inline unsigned env_number(const char* name, unsigned fallback) {
    char v[32] = {};
    if (!pl6_env::GetA(name, v, sizeof v)) return fallback;
    char* end = nullptr;
    const unsigned long n = std::strtoul(v, &end, 10);
    return end != v ? unsigned(n) : fallback;
}

inline std::uint64_t giant_words() {
    static const std::uint64_t words = env_number("PROJECTL6_PRECOMPILE_GIANT_WORDS", 300000);
    return words;
}

// ---- the used list -------------------------------------------------------------------------------------------
struct UsedList {
    bool on = false;
    std::filesystem::path path, extra_path;
    std::size_t used_names = 0, extra_names = 0;
    std::unordered_map<std::string, std::uint32_t> rank;  // name -> rank (used lines first, then the extra list)

    // ~0u: not listed.
    std::uint32_t rank_of(const std::string& name) const {
        const auto it = rank.find(name);
        return it == rank.end() ? ~std::uint32_t(0) : it->second;
    }
};

inline std::size_t read_names_into(const std::filesystem::path& path, std::unordered_map<std::string, std::uint32_t>& out) {
    std::ifstream in(path);
    std::size_t added = 0;
    for (std::string line; std::getline(in, line);) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
        if (line.empty()) continue;
        if (out.emplace(line, std::uint32_t(out.size())).second) ++added;
    }
    return added;
}

// Read once. `pso_dir` is the PSO folder (pso_store::data_dir()).
inline const UsedList& used_list(const std::filesystem::path& pso_dir) {
    static const UsedList* list = [&] {
        auto* l = new UsedList;  // never destroyed
        char v[MAX_PATH] = {};
        if (!pl6_env::GetA("PROJECTL6_PRECOMPILE_USED", v, sizeof v) || !v[0] || (v[0] == '0' && !v[1]))
            return l;
        l->on = true;
        l->path = (v[0] == '1' && !v[1]) ? pso_dir / L"used_order.txt" : std::filesystem::path(v);
        l->used_names = read_names_into(l->path, l->rank);
        char e[MAX_PATH] = {};
        if (pl6_env::GetA("PROJECTL6_PRECOMPILE_EXTRA", e, sizeof e) && e[0]) {
            l->extra_path = std::filesystem::path(e);
            l->extra_names = read_names_into(l->extra_path, l->rank);
        }
        std::fprintf(stderr, "[rt] pso: PROJECTL6_PRECOMPILE_USED: %zu names from %s%s%s (%zu more from it); only pipelines "
                             "of these shaders are compiled, in this order\n",
                     l->used_names, l->path.string().c_str(), l->extra_path.empty() ? "" : ", PROJECTL6_PRECOMPILE_EXTRA ",
                     l->extra_path.string().c_str(), l->extra_names);
        if (!l->used_names && !l->extra_names)
            std::fprintf(stderr, "[rt] pso: PROJECTL6_PRECOMPILE_USED: the list is empty or missing: nothing will be "
                                 "compiled\n");
        return l;
    }();
    return *list;
}

// ---- progress and stop -----------------------------------------------------------------------------------------
struct Progress {
    std::atomic<const char*> phase{"starting"};
    std::atomic<std::size_t> total{0}, done{0}, giants_total{0}, giants_done{0}, skipped{0};
    std::atomic<int> in_flight{0}, giants_in_flight{0};
    std::atomic<std::uint64_t> phase_started_ms{GetTickCount64()};

    void begin(const char* name, std::size_t items, std::size_t giants, std::size_t skipped_items) {
        total.store(items);
        giants_total.store(giants);
        done.store(0);
        giants_done.store(0);
        skipped.store(skipped_items);
        phase_started_ms.store(GetTickCount64());
        phase.store(name);
    }
    void start_one(bool giant) {
        in_flight.fetch_add(1, std::memory_order_relaxed);
        if (giant) giants_in_flight.fetch_add(1, std::memory_order_relaxed);
    }
    void end_one(bool giant) {
        in_flight.fetch_sub(1, std::memory_order_relaxed);
        done.fetch_add(1, std::memory_order_relaxed);
        if (giant) {
            giants_in_flight.fetch_sub(1, std::memory_order_relaxed);
            giants_done.fetch_add(1, std::memory_order_relaxed);
        }
    }
};

inline Progress& progress() {
    static Progress* p = new Progress;  // never destroyed: detached threads may still count
    return *p;
}

// No new compile starts once set (Ctrl+C, precompile.stop).
inline std::atomic<bool>& stop_requested() {
    static std::atomic<bool> stop{false};
    return stop;
}

}  // namespace pl6::precompile
