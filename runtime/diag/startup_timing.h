// Startup timing (default on; PROJECTL6_STARTUP_TIMING=0 turns it off): what the black minute before the first image
// is spent on.
//   [rt] startup: <milestone> at <ms> ms[ (detail)]         once per milestone, ms since the process started
//   [rt] startup sinks at <s> s: <category> <ms> ms (<calls>[, <MiB> MiB]) ...   every 5 s for the first 2 minutes
// A category sums the wall time its calls took on every thread (so parallel work can sum past the elapsed time).
// Needs no Windows: the process start is handed in by main (set_origin_offset_ms), else the first use is time 0.
#pragma once

#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>

namespace pl6::startup {

enum Sink : unsigned {
    spirv_read,     // ShaderLibrary::spirv_shared: .spv files read from disk (cache misses)
    shader_module,  // vkCreateShaderModule
    pipeline,       // vkCreateGraphicsPipelines / vkCreateComputePipelines
    xmem_import,    // title pages imported for the GPU (import_host_range)
    dstorage,       // DirectStorage requests executed (file read + decode)
    execute,        // ExecuteCommandLists (upload + replay)
    file_open,      // CreateFile through the shims
    kSinks
};
inline constexpr const char* kSinkNames[kSinks] = {"spirv-read", "shader-module", "pipeline", "xmem-import",
                                                   "dstorage",   "execute",       "file-open"};

struct State {
    std::chrono::steady_clock::time_point origin = std::chrono::steady_clock::now();
    std::atomic<std::int64_t> origin_offset_ms{0};  // ms between the process start and `origin`
    std::atomic<std::uint64_t> ns[kSinks]{}, calls[kSinks]{}, bytes[kSinks]{};
    std::mutex mutex;
    std::set<std::string> seen;
    std::atomic<bool> reporter{false};
};
inline State& state() {
    static State* s = new State;  // immortal: used from late teardown paths too
    return *s;
}
inline bool enabled() {
    static const bool on = [] {
        const char* v = pl6_env::getenv("PROJECTL6_STARTUP_TIMING");
        return !(v && v[0] == '0');
    }();
    return on;
}
inline std::uint64_t ms() {
    State& s = state();
    const auto d = std::chrono::steady_clock::now() - s.origin;
    return std::uint64_t(s.origin_offset_ms.load(std::memory_order_relaxed) +
                         std::chrono::duration_cast<std::chrono::milliseconds>(d).count());
}
inline void set_origin_offset_ms(std::int64_t offset) {
    state().origin_offset_ms.store(offset, std::memory_order_relaxed);
}

inline void print_sinks(const char* when) {
    State& s = state();
    std::string line;
    char item[96];
    for (unsigned i = 0; i < kSinks; ++i) {
        const std::uint64_t c = s.calls[i].load(std::memory_order_relaxed);
        if (!c) continue;
        const std::uint64_t b = s.bytes[i].load(std::memory_order_relaxed);
        if (b)
            std::snprintf(item, sizeof item, " %s %llu ms (%llu, %.1f MiB)", kSinkNames[i],
                          static_cast<unsigned long long>(s.ns[i].load(std::memory_order_relaxed) / 1000000),
                          static_cast<unsigned long long>(c), b / 1048576.0);
        else
            std::snprintf(item, sizeof item, " %s %llu ms (%llu)", kSinkNames[i],
                          static_cast<unsigned long long>(s.ns[i].load(std::memory_order_relaxed) / 1000000),
                          static_cast<unsigned long long>(c));
        line += item;
    }
    std::fprintf(stderr, "[rt] startup sinks %s %.1f s:%s\n", when, ms() / 1000.0, line.empty() ? " none" : line.c_str());
}

inline void start_reporter() {
    State& s = state();
    if (s.reporter.exchange(true)) return;
    std::thread([] {
        while (ms() < 120000) {
            std::this_thread::sleep_for(std::chrono::seconds(5));
            print_sinks("at");
        }
    }).detach();
}

// Logs `name` the first time it is reached (later calls cost a lock and a set lookup: keep them off hot paths, or
// guard them with a static flag).
inline void milestone(const char* name, const char* detail = nullptr) {
    if (!enabled()) return;
    State& s = state();
    {
        std::lock_guard lock(s.mutex);
        if (!s.seen.insert(name).second) return;
    }
    std::fprintf(stderr, "[rt] startup: %s at %llu ms%s%s%s\n", name, static_cast<unsigned long long>(ms()),
                 detail ? " (" : "", detail ? detail : "", detail ? ")" : "");
    // No thread before the title's image and TLS are set up: the reporter starts at the next milestone.
    if (std::strcmp(name, "runtime init") != 0) start_reporter();
}
// A milestone reached once: the flag keeps later calls to one relaxed load.
#define PROJECTL6_STARTUP_ONCE(name, detail)                                        \
    do {                                                                          \
        static std::atomic<bool> pl6_startup_once_{false};                    \
        if (!pl6_startup_once_.load(std::memory_order_relaxed) &&             \
            !pl6_startup_once_.exchange(true))                                \
            ::pl6::startup::milestone(name, detail);                          \
    } while (0)

inline void add(Sink sink, std::uint64_t ns, std::uint64_t bytes = 0) {
    State& s = state();
    s.ns[sink].fetch_add(ns, std::memory_order_relaxed);
    s.calls[sink].fetch_add(1, std::memory_order_relaxed);
    if (bytes) s.bytes[sink].fetch_add(bytes, std::memory_order_relaxed);
}

// Times its scope into a sink.
struct Scope {
    Sink sink;
    std::uint64_t bytes = 0;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    explicit Scope(Sink s, std::uint64_t b = 0) : sink(s), bytes(b) {}
    ~Scope() {
        if (!enabled()) return;
        add(sink, std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - t0).count()),
            bytes);
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

// Every 1000th shader module: the cumulative split of the module path so far.
inline void note_module() {
    if (!enabled()) return;
    static std::atomic<std::uint64_t> modules{0};
    const std::uint64_t n = modules.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n == 1) milestone("first shader module");
    if (n % 1000) return;
    State& s = state();
    const auto msof = [&](Sink k) {
        return static_cast<unsigned long long>(s.ns[k].load(std::memory_order_relaxed) / 1000000);
    };
    std::fprintf(stderr,
                 "[rt] startup: %llu shader modules at %llu ms: spirv read %llu ms (%llu files, %.1f MiB), "
                 "vkCreateShaderModule %llu ms, pipelines %llu ms (%llu)\n",
                 static_cast<unsigned long long>(n), static_cast<unsigned long long>(ms()), msof(spirv_read),
                 static_cast<unsigned long long>(s.calls[spirv_read].load(std::memory_order_relaxed)),
                 s.bytes[spirv_read].load(std::memory_order_relaxed) / 1048576.0, msof(shader_module), msof(pipeline),
                 static_cast<unsigned long long>(s.calls[pipeline].load(std::memory_order_relaxed)));
}

}  // namespace pl6::startup
