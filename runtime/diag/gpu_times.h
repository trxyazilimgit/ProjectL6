// PROJECTL6_GPU_TIMES: real GPU time per pipeline (timestamp queries), and the slow-frame guards that use it.
//
// Included at the end of gpu_checkpoints.h (its wrappers call in here; it uses the breadcrumb slots, slot_of, and the
// pipeline names). No thread_local (the executable's TLS block must not grow), no allocation per draw.
//
// PROJECTL6_GPU_TIMES (default: on when the breadcrumbs are on, PROJECTL6_DEVICE_FAULT=1; =0 off; =1 on; =2 verbose: also a
// line per presented frame). Every ExecuteCommandLists command buffer of a graphics/compute queue family gets a
// timestamp query pool of PROJECTL6_GPU_TIMES_QUERIES (default 2048, 64..16384) queries. A timestamp (BOTTOM_OF_PIPE) is
// written at the command buffer's start, whenever the pipeline (or the kind of transfer command) changes from one
// draw/dispatch/copy to the next, and at its end. A span is the time between two timestamps: "everything before it
// finished" to "everything up to its end finished", so the spans of a command buffer add up to its GPU time exactly
// and overlap goes to the command that finishes later. Consecutive commands of one pipeline are one span (calls
// counted). Barriers, rendering begin/end and queries open no span: their cost lands in the next span. Past the cap
// the rest of the command buffer is one span "(past PROJECTL6_GPU_TIMES_QUERIES)". Results are read without waiting when
// the command buffer retires (VulkanQueue::recycle_finished), never with VK_QUERY_RESULT_WAIT_BIT.
// Every PROJECTL6_GPU_TIMES_PERIOD_S (default 5) a report (format: notes T3_gpu_times.md, "Log line formats").
//
// Slow-frame guards (all default off):
//   PROJECTL6_SUBMIT_SPLIT=n: the command buffer is ended and submitted (a separate vkQueueSubmit, the next part in a new
//     command buffer, in order on the same queue) after every n draws of slow pipelines; PROJECTL6_SUBMIT_SPLIT_DISPATCHES=m
//     (default n) the same for dispatches; PROJECTL6_SUBMIT_SPLIT_MS=k: after k ms of estimated GPU time (needs the
//     PROJECTL6_GPU_TIMES history: mean ms per call of each pipeline). Slow: name contains a part of PROJECTL6_SUBMIT_SPLIT_SLOW
//     (comma/semicolon list); without that list every mesh draw and every wave64-emulated program; with or without
//     it, a pipeline whose mean call took PROJECTL6_SUBMIT_SPLIT_SLOW_MS (default 1.0) or more. Only between two commands,
//     with no query, conditional rendering or rendering scope open. Splits cannot shorten one long draw.
//   PROJECTL6_GPU_SLOW_MS (default 1500, 0 off; needs the breadcrumbs): a watchdog line when one command buffer has been
//     executing longer than that (and again at each doubling): which command, how many draws/dispatches remain.
#pragma once

#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace pl6::gpu_times {

inline int env_int(const char* name, int fallback) {
    const char* v = pl6_env::getenv(name);
    if (!v || !*v) return fallback;
    return std::atoi(v);
}
inline double env_double(const char* name, double fallback) {
    const char* v = pl6_env::getenv(name);
    if (!v || !*v) return fallback;
    return std::atof(v);
}
inline std::vector<std::string> env_names(const char* name) {
    std::vector<std::string> out;
    const char* v = pl6_env::getenv(name);
    if (!v) return out;
    std::string cur;
    for (const char* p = v;; ++p) {
        if (!*p || *p == ',' || *p == ';' || *p == ' ') {
            if (!cur.empty() && cur != "0") out.push_back(cur);
            cur.clear();
            if (!*p) break;
        } else {
            cur += *p;
        }
    }
    return out;
}

// 0 off, 1 on, 2 verbose. Read once, after the breadcrumbs were set up (first asked by gpu_checkpoints::install).
inline int mode() {
    static const int m = [] {
        const char* v = pl6_env::getenv("PROJECTL6_GPU_TIMES");
        if (!v || !*v) return gpu_checkpoints::crumbs_on() ? 1 : 0;
        if (v[0] == '0') return 0;
        return std::atoi(v) >= 2 ? 2 : 1;
    }();
    return m;
}

struct SplitConfig {
    unsigned draws = 0, dispatches = 0;
    double ms = 0, slow_ms = 1.0;
    std::vector<std::string> names;
};
inline const SplitConfig& split_config() {
    static const SplitConfig c = [] {
        SplitConfig s;
        s.draws = unsigned((std::max)(0, env_int("PROJECTL6_SUBMIT_SPLIT", 0)));
        s.dispatches = unsigned((std::max)(0, env_int("PROJECTL6_SUBMIT_SPLIT_DISPATCHES", int(s.draws))));
        s.ms = (std::max)(0.0, env_double("PROJECTL6_SUBMIT_SPLIT_MS", 0.0));
        s.slow_ms = (std::max)(0.0, env_double("PROJECTL6_SUBMIT_SPLIT_SLOW_MS", 1.0));
        s.names = env_names("PROJECTL6_SUBMIT_SPLIT_SLOW");
        return s;
    }();
    return c;
}
inline bool split_on() {
    const SplitConfig& c = split_config();
    return c.draws || c.dispatches || c.ms > 0;
}
// The wrappers feed this file (spans, the split state): installed when either is on.
inline bool wrappers_wanted() { return mode() != 0 || split_on(); }

enum Class : std::uint8_t { kMesh = 0, kDraw, kCompute, kTransfer, kOther, kClasses };
inline const char* const kClassNames[kClasses] = {"mesh", "draw", "compute", "transfer", "other"};
inline const char* const kStart = "(command buffer start: uploads, barriers before the first command)";
inline const char* const kOverflow = "(past PROJECTL6_GPU_TIMES_QUERIES)";
inline bool is_pipeline(Class c) { return c == kMesh || c == kDraw || c == kCompute; }

// ---- device ----------------------------------------------------------------------------------------------------
inline VkDevice g_device = VK_NULL_HANDLE;
inline PFN_vkCreateQueryPool g_create_pool = nullptr;
inline PFN_vkCmdResetQueryPool g_cmd_reset = nullptr;
inline PFN_vkCmdWriteTimestamp g_cmd_timestamp = nullptr;
inline PFN_vkGetQueryPoolResults g_results = nullptr;
inline double g_period_ns = 1.0;
inline std::uint32_t g_cap = 2048;
inline constexpr std::uint32_t kFamilies = 16;
inline std::uint64_t g_family_mask[kFamilies] = {};  // 0: no timestamps on that family (or no graphics/compute)
inline std::atomic<bool> g_ready{false};
inline std::atomic<std::uint64_t> g_frame{0};  // PresentX calls seen (frame())

inline void start_watchdog();
// At device creation (after the breadcrumbs): the query entry points and what each queue family can time.
inline void init(VkDevice device, PFN_vkGetDeviceProcAddr gdpa, double timestamp_period,
                 const VkQueueFamilyProperties* families, std::uint32_t family_count) {
    static std::once_flag once;
    std::call_once(once, [&] {
        if (!wrappers_wanted()) return;
        g_device = device;
        g_create_pool = reinterpret_cast<PFN_vkCreateQueryPool>(gdpa(device, "vkCreateQueryPool"));
        g_cmd_reset = reinterpret_cast<PFN_vkCmdResetQueryPool>(gdpa(device, "vkCmdResetQueryPool"));
        g_cmd_timestamp = reinterpret_cast<PFN_vkCmdWriteTimestamp>(gdpa(device, "vkCmdWriteTimestamp"));
        g_results = reinterpret_cast<PFN_vkGetQueryPoolResults>(gdpa(device, "vkGetQueryPoolResults"));
        g_period_ns = timestamp_period > 0 ? timestamp_period : 1.0;
        g_cap = std::uint32_t(std::clamp(env_int("PROJECTL6_GPU_TIMES_QUERIES", 2048), 64, 16384));
        unsigned timed = 0;
        for (std::uint32_t i = 0; i < family_count && i < kFamilies; ++i) {
            const VkQueueFamilyProperties& f = families[i];
            const bool kind = (f.queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != 0;
            const std::uint32_t bits = f.timestampValidBits;
            g_family_mask[i] = !kind || !bits ? 0 : bits >= 64 ? ~0ull : ((1ull << bits) - 1);
            timed += g_family_mask[i] != 0;
        }
        const bool ok = g_create_pool && g_cmd_reset && g_cmd_timestamp && g_results && timed && mode();
        g_ready.store(ok, std::memory_order_release);
        const SplitConfig& s = split_config();
        std::fprintf(stderr, "[rt] vulkan: PROJECTL6_GPU_TIMES: %s (mode %d, %u queries per command buffer, %u of %u queue "
                     "families timed, %.3f ns per tick, report every %d s); PROJECTL6_SUBMIT_SPLIT %u draws / %u dispatches / "
                     "%.1f ms (slow: %s, or >= %.2f ms per call); PROJECTL6_GPU_SLOW_MS %d\n",
                     ok ? "on" : "off", mode(), g_cap, timed, family_count, g_period_ns,
                     (std::max)(1, env_int("PROJECTL6_GPU_TIMES_PERIOD_S", 5)), s.draws, s.dispatches, s.ms,
                     s.names.empty() ? "every mesh draw and wave64-emulated program" : "PROJECTL6_SUBMIT_SPLIT_SLOW names",
                     s.slow_ms, env_int("PROJECTL6_GPU_SLOW_MS", 1500));
        start_watchdog();
    });
}

// ---- per command buffer (the breadcrumb slot of the VkCommandBuffer) ------------------------------------------
struct Span {
    const void* key;  // VkPipeline (pipeline classes) or a string literal
    std::uint32_t calls;
    Class cls;
};
struct Slot {
    VkQueryPool pool = VK_NULL_HANDLE;
    Span* spans = nullptr;             // g_cap entries, made once with the pool
    std::uint64_t* results = nullptr;  // 2 * g_cap words (value, availability)
    std::uint32_t written = 0;         // timestamps written in this recording
    const void* key = nullptr;
    Class cls = kOther;
    VkPipeline bound[2] = {};          // graphics, compute
    std::uint32_t family = 0;
    std::uint64_t frame = 0;
    std::uint64_t last_end = 0;        // the previous recording's last timestamp (a stale pool shows values below it)
    bool timing = false, overflow = false;
    std::atomic<int> state{0};         // 0 idle, 1 recording, 2 ended, not retired
    // PROJECTL6_SUBMIT_SPLIT
    int queries = 0;
    bool rendering = false, conditional = false, split_due = false;
    std::uint32_t slow_draws = 0, slow_dispatches = 0;
    double est_ms = 0;
    // watchdog
    std::atomic<std::uint32_t> begin_crumb{0}, end_crumb{0};
    std::atomic<std::uint64_t> running_since{0};
    std::atomic<std::uint64_t> ended_ms{0};  // crumb_now_ms at the end of its recording (PROJECTL6_NEAR: submitted at or after)
    std::atomic<std::uint64_t> warned_ms{0};
    std::atomic<std::uint32_t> commands{0};
};
inline Slot g_slots[gpu_checkpoints::kSlots];
inline Slot* slot(VkCommandBuffer cb) {
    const std::uint32_t s = gpu_checkpoints::slot_of(cb);
    return s == ~0u ? nullptr : &g_slots[s];
}

// ---- accumulation (g_mutex) -----------------------------------------------------------------------------------
struct Acc {
    double ms = 0, max_ms = 0;
    std::uint64_t calls = 0, spans = 0;
    Class cls = kOther;
};
struct FrameAcc {
    std::uint64_t frame = ~0ull;
    double ms = 0;
    std::uint32_t buffers = 0;
};
inline constexpr std::size_t kFrameRing = 256;
inline std::mutex g_mutex;
inline std::unordered_map<const void*, Acc> g_acc;  // this period, by key
inline double g_class_ms[kClasses] = {};
inline FrameAcc g_frames[kFrameRing];
inline std::uint64_t g_buffers = 0, g_overflowed = 0, g_unread = 0, g_spans = 0;
inline std::uint64_t g_splits = 0, g_split_room = 0;
inline std::unordered_map<std::string, std::uint64_t> g_budget_skips;  // PROJECTL6_PIPELINE_WAIT_BUDGET_MS, this period
inline std::uint64_t g_budget_skipped = 0;
inline std::uint64_t g_period_first_frame = 0;
inline std::chrono::steady_clock::time_point g_period_start{};
// Mean ms per call by pipeline, over the run (PROJECTL6_SUBMIT_SPLIT_MS / _SLOW_MS): its own lock, read per draw.
inline std::mutex g_est_mutex;
inline std::unordered_map<const void*, float> g_est;

// PROJECTL6_VRAM_MIRROR_RANK (d3d12/vk/device_vk.cpp): GPU ms per second by pipeline name, a running mean over the reports
// (half the last report, half before). Filled only once the mirror asks for it; its own lock.
inline std::atomic<bool> g_rank_wanted{false};
inline std::mutex g_rank_mutex;
inline std::unordered_map<std::string, double> g_rank_ms;
inline void rank_ms_by_name(std::unordered_map<std::string, double>& out) {
    std::lock_guard lock(g_rank_mutex);
    out = g_rank_ms;
}

// Shader names translated with --wave64-emulate (ShaderEntry::emulated), noted at module creation.
inline std::mutex g_emulated_mutex;
inline std::unordered_set<std::string> g_emulated;
inline void note_emulated(const std::string& name) {
    if (!wrappers_wanted() || name.empty()) return;
    std::lock_guard lock(g_emulated_mutex);
    g_emulated.insert(name);
}
// A pipeline name ("a = b + c"): whether one of its module names is a wave64-emulated program.
inline bool name_emulated(const std::string& name) {
    std::lock_guard lock(g_emulated_mutex);
    if (g_emulated.empty()) return false;
    std::size_t at = 0;
    while (at < name.size()) {
        std::size_t end = name.find_first_of("+=", at);
        if (end == std::string::npos) end = name.size();
        std::size_t a = at, b = end;
        while (a < b && name[a] == ' ') ++a;
        while (b > a && name[b - 1] == ' ') --b;
        if (b > a && g_emulated.count(name.substr(a, b - a))) return true;
        at = end + 1;
    }
    return false;
}
inline std::string key_name(const void* key, Class cls) {
    if (!key) return "(no pipeline bound)";
    if (!is_pipeline(cls)) return static_cast<const char*>(key);
    std::lock_guard lock(gpu_checkpoints::names_mutex);
    const auto it = gpu_checkpoints::pipeline_names.find(reinterpret_cast<VkPipeline>(const_cast<void*>(key)));
    if (it != gpu_checkpoints::pipeline_names.end()) return it->second;
    char buf[48];
    std::snprintf(buf, sizeof buf, "(unnamed pipeline %p)", key);
    return buf;
}

inline void maybe_print(bool from_present);

// ---- recording ---------------------------------------------------------------------------------------------------
inline void write_ts(VkCommandBuffer cb, Slot& t) {
    g_cmd_timestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, t.pool, t.written);
    ++t.written;
}

// After vkBeginCommandBuffer of an ExecuteCommandLists command buffer (outside any render pass instance). True when
// the slot is followed (the caller then calls end, and retire or abandon).
inline bool begin(VkCommandBuffer cb, std::uint32_t family, std::uint32_t begin_crumb) {
    if (!wrappers_wanted()) return false;
    Slot* p = slot(cb);
    if (!p) return false;
    Slot& t = *p;
    t.written = 0;
    t.key = kStart;
    t.cls = kOther;
    t.bound[0] = t.bound[1] = VK_NULL_HANDLE;
    t.family = family;
    t.frame = g_frame.load(std::memory_order_relaxed);
    t.timing = t.overflow = false;
    t.queries = 0;
    t.rendering = t.conditional = t.split_due = false;
    t.slow_draws = t.slow_dispatches = 0;
    t.est_ms = 0;
    t.commands.store(0, std::memory_order_relaxed);
    t.running_since.store(0, std::memory_order_relaxed);
    t.warned_ms.store(0, std::memory_order_relaxed);
    t.end_crumb.store(0, std::memory_order_relaxed);
    t.begin_crumb.store(begin_crumb, std::memory_order_relaxed);
    if (g_ready.load(std::memory_order_acquire) && family < kFamilies && g_family_mask[family]) {
        if (!t.pool) {
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = g_cap;
            if (g_create_pool(g_device, &info, nullptr, &t.pool) == VK_SUCCESS) {
                t.spans = new Span[g_cap];
                t.results = new std::uint64_t[std::size_t(g_cap) * 2];
            } else {
                t.pool = VK_NULL_HANDLE;
                static std::atomic<unsigned> told{0};
                if (told.fetch_add(1, std::memory_order_relaxed) < 4)
                    std::fprintf(stderr, "[rt] vulkan: PROJECTL6_GPU_TIMES: a timestamp pool of %u queries could not be "
                                 "made; that command buffer is not timed\n", g_cap);
            }
        }
        if (t.pool) {
            g_cmd_reset(cb, t.pool, 0, g_cap);
            write_ts(cb, t);
            t.spans[0] = {kStart, 0, kOther};
            t.timing = true;
        }
    }
    t.state.store(1, std::memory_order_release);
    return true;
}

// Before vkEndCommandBuffer: the last timestamp. `end_crumb`: the command buffer's last breadcrumb (watchdog).
inline void end(VkCommandBuffer cb, std::uint32_t end_crumb) {
    if (!wrappers_wanted()) return;
    Slot* p = slot(cb);
    if (!p || p->state.load(std::memory_order_relaxed) != 1) return;
    Slot& t = *p;
    if (t.timing) {
        if (t.written < g_cap) write_ts(cb, t);
        else t.timing = false;  // cannot happen (a query is kept for this), but never read past the pool
    }
    t.ended_ms.store(gpu_checkpoints::crumb_now_ms(), std::memory_order_relaxed);
    t.end_crumb.store(end_crumb, std::memory_order_relaxed);
    t.state.store(2, std::memory_order_release);
}

// The command buffer was reset without being submitted (its reset never ran: the pool holds the last recording's).
inline void abandon(VkCommandBuffer cb) {
    if (!wrappers_wanted()) return;
    if (Slot* p = slot(cb)) p->state.store(0, std::memory_order_release);
}

inline bool is_slow(const void* key, Class cls);
// A draw/dispatch/copy about to be recorded (the wrappers, before the real command).
inline void command(VkCommandBuffer cb, const void* key, Class cls) {
    if (!wrappers_wanted()) return;
    Slot* p = slot(cb);
    if (!p || p->state.load(std::memory_order_relaxed) != 1) return;
    Slot& t = *p;
    t.commands.fetch_add(1, std::memory_order_relaxed);
    if (split_on() && is_pipeline(cls)) {
        const SplitConfig& c = split_config();
        if (c.ms > 0) {
            std::lock_guard lock(g_est_mutex);
            const auto it = g_est.find(key);
            if (it != g_est.end()) t.est_ms += it->second;
        }
        if ((c.draws && cls != kCompute) || (c.dispatches && cls == kCompute)) {
            if (is_slow(key, cls)) {
                if (cls == kCompute) ++t.slow_dispatches;
                else ++t.slow_draws;
            }
        }
        if ((c.draws && t.slow_draws >= c.draws) || (c.dispatches && t.slow_dispatches >= c.dispatches) ||
            (c.ms > 0 && t.est_ms >= c.ms))
            t.split_due = true;
    }
    if (!t.timing) return;
    if (key == t.key && cls == t.cls) {
        ++t.spans[t.written - 1].calls;
        return;
    }
    if (t.overflow) {
        ++t.spans[t.written - 1].calls;
        return;
    }
    if (t.written + 2 < g_cap) {
        write_ts(cb, t);
        t.spans[t.written - 1] = {key, 1, cls};
        t.key = key;
        t.cls = cls;
    } else if (t.written + 1 < g_cap) {
        write_ts(cb, t);
        t.spans[t.written - 1] = {kOverflow, 1, kOther};
        t.key = kOverflow;
        t.cls = kOther;
        t.overflow = true;
    }
}
inline void command_bound(VkCommandBuffer cb, bool compute, Class cls) {
    if (!wrappers_wanted()) return;
    Slot* p = slot(cb);
    if (!p) return;
    command(cb, reinterpret_cast<const void*>(p->bound[compute ? 1 : 0]), cls);
}
inline void note_bind(VkCommandBuffer cb, VkPipelineBindPoint point, VkPipeline pipeline) {
    if (!wrappers_wanted() || (point != VK_PIPELINE_BIND_POINT_GRAPHICS && point != VK_PIPELINE_BIND_POINT_COMPUTE))
        return;
    if (Slot* p = slot(cb)) p->bound[point == VK_PIPELINE_BIND_POINT_COMPUTE ? 1 : 0] = pipeline;
}
inline void note_query(VkCommandBuffer cb, int delta) {
    if (!split_on()) return;
    if (Slot* p = slot(cb)) p->queries += delta;
}
inline void note_rendering(VkCommandBuffer cb, bool open) {
    if (!split_on()) return;
    if (Slot* p = slot(cb)) p->rendering = open;
}
inline void note_conditional(VkCommandBuffer cb, bool open) {
    if (!split_on()) return;
    if (Slot* p = slot(cb)) p->conditional = open;
}

// ---- PROJECTL6_SUBMIT_SPLIT --------------------------------------------------------------------------------------------
struct SlowEntry {
    std::string name;
    bool slow = false;
};
inline std::mutex g_slow_mutex;
inline std::unordered_map<const void*, SlowEntry> g_slow;
inline bool is_slow(const void* key, Class cls) {
    const SplitConfig& c = split_config();
    if (c.slow_ms > 0) {
        std::lock_guard lock(g_est_mutex);
        const auto it = g_est.find(key);
        if (it != g_est.end() && it->second >= c.slow_ms) return true;
    }
    if (c.names.empty() && cls == kMesh) return true;
    std::string name = key_name(key, cls);
    std::lock_guard lock(g_slow_mutex);
    SlowEntry& e = g_slow[key];  // a node per pipeline handle, once
    if (e.name != name) {        // new, or a handle the driver reused
        bool slow = false;
        if (c.names.empty()) {
            slow = name_emulated(name);
        } else {
            for (const std::string& n : c.names)
                if (name.find(n) != std::string::npos) slow = true;
        }
        e.name = std::move(name);
        e.slow = slow;
    }
    return e.slow;
}
// Between two commands of the replay (emit): a split is due and nothing is open that may not span command buffers.
inline bool split_due(VkCommandBuffer cb) {
    if (!split_on()) return false;
    Slot* p = slot(cb);
    if (!p || p->state.load(std::memory_order_relaxed) != 1 || !p->split_due) return false;
    return !p->rendering && !p->conditional && p->queries <= 0;
}
inline void note_split(bool done) {
    std::lock_guard lock(g_mutex);
    if (done) ++g_splits;
    else ++g_split_room;
}

// ---- PROJECTL6_PIPELINE_WAIT_BUDGET_MS ---------------------------------------------------------------------------------
inline void note_budget_skip(const std::string* name) {
    std::lock_guard lock(g_mutex);
    ++g_budget_skipped;
    if (g_budget_skips.size() < 512 || g_budget_skips.count(name ? *name : std::string("?")))
        ++g_budget_skips[name ? *name : std::string("?")];
}

// ---- resolve ------------------------------------------------------------------------------------------------------
// Reads the pool without waiting; `lost`: only print (device-loss report), no accumulation.
inline std::uint32_t read(Slot& t) {
    if (!t.timing || t.written < 2 || !t.pool) return 0;
    const VkResult r = g_results(g_device, t.pool, 0, t.written, std::size_t(t.written) * 16, t.results, 16,
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (r != VK_SUCCESS && r != VK_NOT_READY) return 0;
    return t.written;
}
inline double span_ms(const Slot& t, std::uint32_t j) {
    const std::uint64_t mask = g_family_mask[t.family < kFamilies ? t.family : 0];
    const std::uint64_t a = t.results[2 * j] & mask, b = t.results[2 * (j + 1)] & mask;
    return double((b - a) & mask) * g_period_ns / 1e6;
}
inline bool span_ok(const Slot& t, std::uint32_t j) {
    return t.results[2 * j + 1] && t.results[2 * (j + 1) + 1] && (t.results[2 * j] & ~0ull) >= t.last_end;
}

// The command buffer completed (VulkanQueue::recycle_finished, the queue's own thread).
inline void retire(VkCommandBuffer cb) {
    if (!wrappers_wanted()) return;
    Slot* p = slot(cb);
    if (!p) return;
    Slot& t = *p;
    int expected = 2;
    if (!t.state.compare_exchange_strong(expected, 0, std::memory_order_acq_rel)) return;
    const std::uint32_t n = read(t);
    if (n >= 2) {
        std::lock_guard lock(g_mutex);
        ++g_buffers;
        g_overflowed += t.overflow;
        double total = 0;
        for (std::uint32_t j = 0; j + 1 < n; ++j) {
            if (!span_ok(t, j)) {
                ++g_unread;
                continue;
            }
            const double ms = span_ms(t, j);
            if (ms > 600000.0) {  // a wrapped or garbage pair
                ++g_unread;
                continue;
            }
            const Span& s = t.spans[j];
            Acc& a = g_acc[s.key];
            a.cls = s.cls;
            a.ms += ms;
            a.max_ms = (std::max)(a.max_ms, ms);
            a.calls += s.calls;
            ++a.spans;
            g_class_ms[s.cls] += ms;
            ++g_spans;
            total += ms;
            if (split_on() && is_pipeline(s.cls) && s.calls) {
                std::lock_guard est(g_est_mutex);
                float& e = g_est[s.key];
                const float per_call = float(ms / double(s.calls));
                e = e == 0.0f ? per_call : 0.75f * e + 0.25f * per_call;
            }
        }
        FrameAcc& f = g_frames[t.frame % kFrameRing];
        if (f.frame != t.frame) f = FrameAcc{t.frame, 0, 0};
        f.ms += total;
        ++f.buffers;
        if (t.results[2 * (n - 1) + 1]) t.last_end = t.results[2 * (n - 1)];
    }
    maybe_print(false);
}

// ---- reports ------------------------------------------------------------------------------------------------------
inline void print_period_locked(double seconds, std::uint64_t frame_now) {
    const std::uint64_t frames = frame_now - g_period_first_frame;
    const double per = double((std::max<std::uint64_t>)(frames, 1));
    double total = 0;
    for (double c : g_class_ms) total += c;
    // Per-frame max: frames of this period whose work is old enough to have retired (3 presents back).
    double frame_max = 0;
    for (const FrameAcc& f : g_frames)
        if (f.frame != ~0ull && f.frame >= g_period_first_frame && f.frame + 3 <= frame_now)
            frame_max = (std::max)(frame_max, f.ms);
    std::fprintf(stderr, "[rt] vulkan: PROJECTL6_GPU_TIMES over %.1f s: frames %llu | gpu_ms_per_frame_mean %.2f | "
                 "gpu_ms_per_frame_max %.2f | gpu_ms_total %.2f | spans %llu | command_buffers %llu | overflowed %llu "
                 "| unread_spans %llu%s\n", seconds, static_cast<unsigned long long>(frames), total / per, frame_max,
                 total, static_cast<unsigned long long>(g_spans), static_cast<unsigned long long>(g_buffers),
                 static_cast<unsigned long long>(g_overflowed), static_cast<unsigned long long>(g_unread),
                 frames ? "" : " | no PresentX in the period: per-frame values are per period");
    // By name (the LRU rebuilds pipelines under new handles).
    struct Row {
        double ms = 0, max_ms = 0;
        std::uint64_t calls = 0;
        Class cls = kOther;
    };
    std::unordered_map<std::string, Row> rows;
    for (const auto& [key, a] : g_acc) {
        Row& r = rows[key_name(key, a.cls)];
        r.ms += a.ms;
        r.max_ms = (std::max)(r.max_ms, a.max_ms);
        r.calls += a.calls;
        r.cls = a.cls;
    }
    if (g_rank_wanted.load(std::memory_order_relaxed) && seconds > 0) {
        std::lock_guard lock(g_rank_mutex);
        for (auto& [name, ms] : g_rank_ms) ms *= 0.5;
        for (const auto& [name, r] : rows)
            if (r.cls == kCompute) g_rank_ms[name] += 0.5 * r.ms / seconds;
    }
    std::vector<std::pair<std::string, Row>> sorted(rows.begin(), rows.end());
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    double emulated_ms = 0;
    std::uint64_t emulated_calls = 0;
    for (const auto& [name, r] : sorted)
        if (is_pipeline(r.cls) && name_emulated(name)) emulated_ms += r.ms, emulated_calls += r.calls;
    for (std::size_t i = 0; i < sorted.size() && i < 15; ++i) {
        const Row& r = sorted[i].second;
        std::fprintf(stderr, "[rt] vulkan: PROJECTL6_GPU_TIMES top %zu | %s | class %s | total_ms %.2f | ms_per_frame %.2f | "
                     "calls_per_frame %.1f | max_span_ms %.2f | share %.1f%% | wave64_emulated %d\n", i + 1,
                     sorted[i].first.c_str(), kClassNames[r.cls], r.ms, r.ms / per, double(r.calls) / per, r.max_ms,
                     total > 0 ? 100.0 * r.ms / total : 0.0, is_pipeline(r.cls) && name_emulated(sorted[i].first));
    }
    for (int c = 0; c < kClasses; ++c)
        std::fprintf(stderr, "[rt] vulkan: PROJECTL6_GPU_TIMES class %s | total_ms %.2f | ms_per_frame %.2f | share %.1f%%\n",
                     kClassNames[c], g_class_ms[c], g_class_ms[c] / per, total > 0 ? 100.0 * g_class_ms[c] / total : 0.0);
    std::fprintf(stderr, "[rt] vulkan: PROJECTL6_GPU_TIMES class wave64_emulated | total_ms %.2f | ms_per_frame %.2f | share "
                 "%.1f%% | calls_per_frame %.1f\n", emulated_ms, emulated_ms / per,
                 total > 0 ? 100.0 * emulated_ms / total : 0.0, double(emulated_calls) / per);
    if (split_on())
        std::fprintf(stderr, "[rt] vulkan: PROJECTL6_SUBMIT_SPLIT over %.1f s: splits %llu | splits_per_frame %.2f | "
                     "not_split_no_room %llu\n", seconds, static_cast<unsigned long long>(g_splits),
                     double(g_splits) / per, static_cast<unsigned long long>(g_split_room));
    if (g_budget_skipped) {
        std::string list;
        std::vector<std::pair<std::string, std::uint64_t>> skips(g_budget_skips.begin(), g_budget_skips.end());
        std::sort(skips.begin(), skips.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        for (std::size_t i = 0; i < skips.size() && i < 12; ++i)
            list += (i ? " | " : "") + skips[i].first + " = " + std::to_string(skips[i].second);
        std::fprintf(stderr, "[rt] vulkan: PROJECTL6_PIPELINE_WAIT_BUDGET over %.1f s: skipped_draws %llu | %s\n", seconds,
                     static_cast<unsigned long long>(g_budget_skipped), list.c_str());
    }
    g_acc.clear();
    for (double& c : g_class_ms) c = 0;
    g_buffers = g_overflowed = g_unread = g_spans = g_splits = g_split_room = g_budget_skipped = 0;
    g_budget_skips.clear();
    g_period_first_frame = frame_now;
}
inline void maybe_print(bool from_present) {
    static const int period_s = (std::max)(1, env_int("PROJECTL6_GPU_TIMES_PERIOD_S", 5));
    const auto now = std::chrono::steady_clock::now();
    std::unique_lock lock(g_mutex, std::try_to_lock);  // never wait for a report on a queue thread
    if (!lock.owns_lock()) return;
    if (g_period_start == std::chrono::steady_clock::time_point{}) {
        g_period_start = now;
        g_period_first_frame = g_frame.load(std::memory_order_relaxed);
        return;
    }
    const double seconds = std::chrono::duration<double>(now - g_period_start).count();
    (void)from_present;
    if (seconds < double(period_s)) return;
    print_period_locked(seconds, g_frame.load(std::memory_order_relaxed));
    g_period_start = now;
}

// PresentX (the frame hook): a frame ends. Verbose: the frame 3 presents back (its work has mostly retired).
inline void frame() {
    const std::uint64_t f = g_frame.fetch_add(1, std::memory_order_relaxed) + 1;
    static const bool budget = env_int("PROJECTL6_PIPELINE_WAIT_BUDGET_MS", 0) > 0;
    if (!wrappers_wanted() && !budget) return;
    if (mode() >= 2 && f > 4) {
        std::lock_guard lock(g_mutex);
        const FrameAcc& a = g_frames[(f - 4) % kFrameRing];
        if (a.frame == f - 4)
            std::fprintf(stderr, "[rt] vulkan: PROJECTL6_GPU_TIMES frame %llu | gpu_ms %.2f | command_buffers %u\n",
                         static_cast<unsigned long long>(f - 4), a.ms, a.buffers);
    }
    maybe_print(true);
}

// At device loss (VulkanContext::mark_device_lost): every command buffer not retired, the spans that resolved.
inline void report_lost_impl() {
    if (!g_ready.load(std::memory_order_acquire)) return;
    std::unique_lock lock(gpu_checkpoints::slot_mutex, std::try_to_lock);
    if (!lock.owns_lock()) {
        std::fprintf(stderr, "[rt] vulkan: PROJECTL6_GPU_TIMES at device loss: the slot table is busy, no report\n");
        return;
    }
    std::vector<std::pair<VkCommandBuffer, std::uint32_t>> all(gpu_checkpoints::slots.begin(),
                                                               gpu_checkpoints::slots.end());
    lock.unlock();
    unsigned shown = 0;
    for (const auto& [cb, s] : all) {
        Slot& t = g_slots[s];
        const int state = t.state.load(std::memory_order_acquire);
        if (state == 0 || !t.timing || shown >= 24) continue;
        ++shown;
        const std::uint32_t n = read(t);
        std::uint32_t resolved = 0, first_open = ~0u;
        double ms = 0;
        for (std::uint32_t j = 0; j + 1 < n; ++j) {
            if (span_ok(t, j)) {
                ++resolved;
                ms += span_ms(t, j);
            } else if (first_open == ~0u && t.results[2 * j + 1] && t.results[2 * j] >= t.last_end) {
                first_open = j;  // began (its start timestamp is there), never ended
            }
        }
        const std::uint32_t spans = t.written ? t.written - (state == 2 ? 1 : 0) : 0;
        std::string at = first_open == ~0u ? std::string("none")
                                           : "#" + std::to_string(first_open) + " " +
                                                 key_name(t.spans[first_open].key, t.spans[first_open].cls) + " (" +
                                                 std::to_string(t.spans[first_open].calls) + " calls)";
        std::fprintf(stderr, "[rt] vulkan: PROJECTL6_GPU_TIMES at device loss | cb %p | frame %llu | %s | spans %u | "
                     "resolved %u | resolved_ms %.2f | began_not_ended %s\n", static_cast<void*>(cb),
                     static_cast<unsigned long long>(t.frame), state == 1 ? "recording" : "submitted", spans,
                     resolved, ms, at.c_str());
        // The resolved spans, slowest first (at most 12).
        std::uint32_t order[12];
        std::uint32_t k = 0;
        for (std::uint32_t j = 0; j + 1 < n; ++j) {
            if (!span_ok(t, j)) continue;
            const double v = span_ms(t, j);
            std::uint32_t pos = k < 12 ? k++ : 12;
            if (pos == 12) {
                if (v <= span_ms(t, order[11])) continue;
                pos = 11;
            }
            while (pos > 0 && span_ms(t, order[pos - 1]) < v) {
                order[pos] = order[pos - 1];
                --pos;
            }
            order[pos] = j;
        }
        for (std::uint32_t i = 0; i < k; ++i)
            std::fprintf(stderr, "[rt] vulkan: PROJECTL6_GPU_TIMES lost span | cb %p | #%u | %s | class %s | ms %.2f | "
                         "calls %u\n", static_cast<void*>(cb), order[i],
                         key_name(t.spans[order[i]].key, t.spans[order[i]].cls).c_str(),
                         kClassNames[t.spans[order[i]].cls], span_ms(t, order[i]), t.spans[order[i]].calls);
    }
    std::fflush(stderr);
}
inline void report_lost() noexcept {
    try {
        report_lost_impl();
    } catch (...) {
    }
}

// ---- PROJECTL6_GPU_SLOW_MS watchdog (needs the breadcrumbs) ---------------------------------------------------------
// PROJECTL6_NEAR (the fault report): when the longest-running command buffer the watchdog sees began executing (crumb_now_ms
// clock; 0: none running). The fault happened at or after it.
inline std::atomic<std::uint64_t> g_oldest_running_since{0};
inline std::atomic<std::uint64_t> g_oldest_running_ended{0};  // that command buffer's recording end
inline std::uint64_t oldest_running_recorded_age_ms() {
    const std::uint64_t ended = g_oldest_running_ended.load(std::memory_order_relaxed);
    const std::uint64_t now = gpu_checkpoints::crumb_now_ms();
    return ended && now > ended ? now - ended : 0;
}
inline std::uint64_t oldest_running_age_ms() {
    const std::uint64_t since = g_oldest_running_since.load(std::memory_order_relaxed);
    const std::uint64_t now = gpu_checkpoints::crumb_now_ms();
    return since && now > since ? now - since : 0;
}
// PROJECTL6_FAULT_TABLES: the command the last PROJECTL6_GPU_SLOW line named (crumb_text).
inline std::mutex g_slow_text_mutex;
inline char g_slow_text[256] = {};
inline void watchdog_loop(unsigned slow_ms) {
    using namespace gpu_checkpoints;
    struct Hit {
        VkCommandBuffer cb;
        std::uint32_t slot;
        std::uint64_t ms;
    };
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (!crumb_words) continue;  // the breadcrumb buffer was not made
        const std::uint64_t now = crumb_now_ms();
        Hit hits[8];
        std::size_t n = 0;
        std::uint64_t oldest_since = 0, oldest_ended = 0;
        {
            std::lock_guard lock(slot_mutex);
            for (const auto& [cb, s] : slots) {
                Slot& t = g_slots[s];
                if (t.state.load(std::memory_order_acquire) != 2) {
                    t.running_since.store(0, std::memory_order_relaxed);
                    continue;
                }
                const std::uint32_t b = t.begin_crumb.load(std::memory_order_relaxed);
                const std::uint32_t e = t.end_crumb.load(std::memory_order_relaxed);
                const std::uint32_t started = crumb_words[s * 2], finished = crumb_words[s * 2 + 1];
                const bool running = b && started >= b && (!e || finished < e);
                if (!running) {
                    t.running_since.store(0, std::memory_order_relaxed);
                    continue;
                }
                std::uint64_t since = t.running_since.load(std::memory_order_relaxed);
                if (!since) t.running_since.store(since = now, std::memory_order_relaxed);
                if (!oldest_since || since < oldest_since) {
                    oldest_since = since;
                    oldest_ended = t.ended_ms.load(std::memory_order_relaxed);
                }
                const std::uint64_t ms = now - since;
                const std::uint64_t warned = t.warned_ms.load(std::memory_order_relaxed);
                if (ms >= slow_ms && ms >= 2 * warned && n < std::size(hits)) {
                    t.warned_ms.store(ms, std::memory_order_relaxed);
                    hits[n++] = {cb, s, ms};
                }
            }
        }
        g_oldest_running_since.store(oldest_since, std::memory_order_relaxed);
        g_oldest_running_ended.store(oldest_ended, std::memory_order_relaxed);
        for (std::size_t i = 0; i < n; ++i) {
            const Hit& h = hits[i];
            Slot& t = g_slots[h.slot];
            const std::uint32_t started = crumb_words[h.slot * 2];
            const std::uint32_t e = t.end_crumb.load(std::memory_order_relaxed);
            const std::uint32_t oldest = sampled_oldest[h.slot].load(std::memory_order_relaxed);
            const std::uint32_t at = oldest && now - sampled_ms[h.slot].load(std::memory_order_relaxed) < 1000
                                         ? oldest : started;
            unsigned left = 0;
            for (std::uint32_t k = 0; k < kRing; ++k) {
                const Crumb& c = crumbs[k];
                const std::uint32_t id = c.id.load(std::memory_order_acquire);
                if (id <= at || (e && id >= e) || c.command_buffer.load(std::memory_order_relaxed) != h.cb) continue;
                if (c.tag.load(std::memory_order_relaxed)) continue;  // barriers, rendering, queries
                void* m = c.marker.load(std::memory_order_relaxed);
                if (!m || m == kCopyBuffer || m == kCopyBufferToImage || m == kCopyImageToBuffer || m == kCopyImage)
                    continue;
                ++left;
            }
            std::fprintf(stderr, "[rt] vulkan: PROJECTL6_GPU_SLOW | cb %p | frame %llu | executing_ms %llu | in %s%s | "
                         "draws_dispatches_after_it %u | recorded %u\n", static_cast<void*>(h.cb),
                         static_cast<unsigned long long>(t.frame), static_cast<unsigned long long>(h.ms),
                         crumb_text(at).c_str(), crumb_args_text(at).c_str(), left,
                         t.commands.load(std::memory_order_relaxed));
            {
                std::lock_guard lock(g_slow_text_mutex);
                std::snprintf(g_slow_text, sizeof g_slow_text, "%s", crumb_text(at).c_str());
            }
        }
    }
}
inline void start_watchdog() {
    const int slow_ms = env_int("PROJECTL6_GPU_SLOW_MS", 1500);
    if (slow_ms <= 0 || !gpu_checkpoints::crumbs_on()) return;
    std::thread([slow_ms] { watchdog_loop(unsigned(slow_ms)); }).detach();
}

}  // namespace pl6::gpu_times
