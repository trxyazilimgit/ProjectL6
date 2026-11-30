// The Vulkan calls that make the driver change GPU memory or its mappings (paging-queue work under WDDM):
// vkAllocateMemory (imports too), vkFreeMemory, vkBind{Buffer,Image}Memory, vkCreate{Compute,Graphics}Pipelines,
// vkCreate/DestroyBuffer and Image. Each is timed on the submit log's clock into a ring of 8192. A hang dump prints
// the calls still running, the ones of 100 ms or more in the 10 s before the stall (the first submission the GPU did
// not reach), and the last 20 started before it whatever their length: a device whose queues all stop at once,
// with nothing they wait on unsignalled (run 66), points at a paging operation.
//
// Experiments on the device-wide stall that comes only with the full pipeline cache (run 66 hangs, run 67 with
// the cache moved aside does not), each off by default and meant one at a time:
//   PROJECTL6_PIPELINE_RATE=N            at most N pipeline creations (vkCreate*Pipelines calls) start per 100 ms,
//                                      urgent ones included (a token bucket over the whole process);
//   PROJECTL6_PIPELINE_SERIALIZE=1       pipeline creation, vkAllocateMemory (host imports included), vkFreeMemory
//                                      and vkBind*Memory run one at a time under one lock;
//   PROJECTL6_PIPELINE_AFTER_IMPORT_MS=Q a pipeline creation first waits until no host import has started for Q ms
//                                      (2 s at most per call), so the cache's fast creations do not land in the
//                                      title's import burst;
//   PROJECTL6_PIPELINE_CACHE_USE=all|graphics|compute|none
//                                      which creations get the loaded pipeline cache: the others pass none (and
//                                      compile), the blob still loaded. "none" keeps the 2.47 GB blob mapped and
//                                      loaded but used by nothing: no hang then rules out the blob itself.
//
// install() replaces the pointers of a VulkanDeviceFunctions-like table (members named as the Vulkan entry points)
// by timing wrappers; one device per process, so the real pointers are globals.
#pragma once

#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include "frame_times.h"  // PROJECTL6_VK_MEMORY_TIMES
#include "submit_log.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <thread>
#include <tuple>
#include <type_traits>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_set>
#include <unordered_map>
#include <map>
#include <cstring>
#include <vector>

namespace pl6::driver_calls {

struct Call {
    double start = 0, end = -1;  // submit_log::now_ms(); end -1: still running
    const char* name = "";
    std::uint64_t detail = 0;  // allocate: bytes; bind: offset; create pipelines: count
    std::uint32_t extra = 0;   // allocate: memory type | 0x80000000 for a host import
    std::uint32_t tid = 0;
    std::uint64_t seq = 0;
};

inline std::mutex mutex;
inline std::vector<Call> ring(8192);
inline std::uint64_t count = 0;

// The OS thread id where the thread dumps print it (Windows), a hash of std::thread::id elsewhere.
#ifdef _WIN32
extern "C" __declspec(dllimport) unsigned long __stdcall GetCurrentThreadId();
inline std::uint32_t this_tid() { return std::uint32_t(::GetCurrentThreadId()); }
#else
inline std::uint32_t this_tid() { return std::uint32_t(std::hash<std::thread::id>{}(std::this_thread::get_id())); }
#endif

inline std::uint64_t begin(const char* name, std::uint64_t detail = 0, std::uint32_t extra = 0) {
    std::lock_guard lock(mutex);
    const std::uint64_t seq = ++count;
    Call& c = ring[seq % ring.size()];
    c = {submit_log::now_ms(), -1, name, detail, extra, this_tid(), seq};
    return seq;
}
inline void end(std::uint64_t seq) {
    const double now = submit_log::now_ms();
    std::lock_guard lock(mutex);
    Call& c = ring[seq % ring.size()];
    if (c.seq == seq) c.end = now;
    if (now - c.start >= 1000.0 && c.seq == seq)
        std::fprintf(stderr, "[rt] driver call: %s took %.0f ms on tid %u (at %.0f ms on the submit-log clock)\n",
                     c.name, now - c.start, c.tid, c.start);
}

struct Scope {
    std::uint64_t seq;
    Scope(const char* name, std::uint64_t detail = 0, std::uint32_t extra = 0) : seq(begin(name, detail, extra)) {}
    ~Scope() { end(seq); }
};

namespace gate {

inline unsigned long env_number(const char* name) {
    const char* v = pl6_env::getenv(name);
    return v ? std::strtoul(v, nullptr, 10) : 0;
}
inline const unsigned long rate = env_number("PROJECTL6_PIPELINE_RATE");
inline const bool serialize = env_number("PROJECTL6_PIPELINE_SERIALIZE") == 1;
inline const unsigned long after_import_ms = env_number("PROJECTL6_PIPELINE_AFTER_IMPORT_MS");
// bit 0: graphics creations use the cache, bit 1: compute ones.
inline const unsigned cache_use = [] {
    const char* v = pl6_env::getenv("PROJECTL6_PIPELINE_CACHE_USE");
    if (!v || !*v) return 3u;
    const std::string s = v;
    return s == "graphics" ? 1u : s == "compute" ? 2u : s == "none" ? 0u : 3u;
}();
inline std::mutex serial;          // PROJECTL6_PIPELINE_SERIALIZE
inline std::mutex bucket_mutex;    // PROJECTL6_PIPELINE_RATE
inline double bucket_window = -1;  // the 100 ms window's start
inline unsigned long bucket_used = 0;
inline std::atomic<double> last_import_ms{-1e18};
inline std::atomic<unsigned long long> rate_waits{0}, import_waits{0};

inline void announce() {
    static const bool once = [] {
        if (rate || serialize || after_import_ms || cache_use != 3)
            std::fprintf(stderr, "[rt] driver calls: PROJECTL6_PIPELINE_RATE=%lu per 100 ms, PROJECTL6_PIPELINE_SERIALIZE=%d, "
                         "PROJECTL6_PIPELINE_AFTER_IMPORT_MS=%lu, PROJECTL6_PIPELINE_CACHE_USE=%s\n", rate, serialize ? 1 : 0,
                         after_import_ms, cache_use == 3 ? "all" : cache_use == 1 ? "graphics" : cache_use == 2 ? "compute" : "none");
        return true;
    }();
    (void)once;
}

// Before a pipeline creation: the import quiet time, then the rate.
inline void before_pipeline() {
    if (after_import_ms) {
        const double from = submit_log::now_ms();
        bool waited = false;
        while (submit_log::now_ms() - last_import_ms.load(std::memory_order_relaxed) < double(after_import_ms) &&
               submit_log::now_ms() - from < 2000.0) {
            waited = true;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (waited) import_waits.fetch_add(1, std::memory_order_relaxed);
    }
    if (rate) {
        for (bool counted = false;;) {
            {
                std::lock_guard lock(bucket_mutex);
                const double now = submit_log::now_ms();
                if (now - bucket_window >= 100.0) {
                    bucket_window = now;
                    bucket_used = 0;
                }
                if (bucket_used < rate) {
                    ++bucket_used;
                    return;
                }
            }
            if (!counted) rate_waits.fetch_add(1, std::memory_order_relaxed), counted = true;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
}

// PROJECTL6_PIPELINE_CACHE_COMPUTE=<spec>: which compute pipelines get the loaded pipeline cache (the others are
// created with none, so they compile), to bisect the compute pipelines whose cached binaries stall the GPU (tests E
// and F: graphics from the cache is fine, compute is not). <spec>:
//   list:a,b,c     these names (as the logs print them: lib/lib_cs_01726, libgfx/lib_cs_01830, ...);
//   range:lo-hi    the names whose bucket, FNV-1a of the name mod 1000, is in [lo, hi] (stable across runs);
//   words>N, words<N  by SPIR-V size in words.
// Unset: all of them (as before). Every compute pipeline given the cache is logged once by name.
struct ComputeCacheSpec {
    enum Kind { all, list, range, more, less } kind = all;
    std::unordered_set<std::string> names;
    unsigned long lo = 0, hi = 0;
    unsigned long long words = 0;
};
inline unsigned name_bucket(const std::string& name) {
    std::uint32_t h = 2166136261u;
    for (const unsigned char c : name) h = (h ^ c) * 16777619u;
    return h % 1000u;
}
inline const ComputeCacheSpec& compute_cache_spec() {
    static const ComputeCacheSpec spec = [] {
        ComputeCacheSpec out;
        const char* v = pl6_env::getenv("PROJECTL6_PIPELINE_CACHE_COMPUTE");
        if (!v || !*v) return out;
        const std::string text = v;
        if (text.rfind("list:", 0) == 0) {
            out.kind = ComputeCacheSpec::list;
            std::string rest = text.substr(5), item;
            for (const char c : rest + ",") {
                if (c == ',') {
                    if (!item.empty()) out.names.insert(item);
                    item.clear();
                } else if (c != ' ') {
                    item += c;
                }
            }
        } else if (text.rfind("range:", 0) == 0) {
            out.kind = ComputeCacheSpec::range;
            char* end = nullptr;
            out.lo = std::strtoul(text.c_str() + 6, &end, 10);
            out.hi = end && *end == '-' ? std::strtoul(end + 1, nullptr, 10) : out.lo;
        } else if (text.rfind("words>", 0) == 0) {
            out.kind = ComputeCacheSpec::more;
            out.words = std::strtoull(text.c_str() + 6, nullptr, 10);
        } else if (text.rfind("words<", 0) == 0) {
            out.kind = ComputeCacheSpec::less;
            out.words = std::strtoull(text.c_str() + 6, nullptr, 10);
        } else {
            std::fprintf(stderr, "[rt] driver calls: PROJECTL6_PIPELINE_CACHE_COMPUTE=%s not understood (list:a,b | "
                         "range:lo-hi | words>N | words<N): every compute pipeline gets the cache\n", v);
            return out;
        }
        std::fprintf(stderr, "[rt] driver calls: PROJECTL6_PIPELINE_CACHE_COMPUTE=%s: only those compute pipelines get "
                     "the pipeline cache (%zu names, buckets %lu-%lu, words %llu)\n", v, out.names.size(), out.lo,
                     out.hi, out.words);
        return out;
    }();
    return spec;
}
// Whether the compute pipeline `name` (`words` of SPIR-V) is created with the pipeline cache.
inline bool compute_gets_cache(const std::string& name, std::size_t words) {
    const ComputeCacheSpec& spec = compute_cache_spec();
    if (spec.kind == ComputeCacheSpec::all) return true;
    bool yes = false;
    switch (spec.kind) {
        case ComputeCacheSpec::list: yes = spec.names.count(name) != 0; break;
        case ComputeCacheSpec::range: {
            const unsigned b = name_bucket(name);
            yes = b >= spec.lo && b <= spec.hi;
            break;
        }
        case ComputeCacheSpec::more: yes = words > spec.words; break;
        case ComputeCacheSpec::less: yes = words < spec.words; break;
        default: yes = true;
    }
    static std::mutex logged_mutex;
    static std::unordered_set<std::string> logged;
    static unsigned long given = 0, denied = 0;
    std::lock_guard lock(logged_mutex);
    if (logged.insert(name).second) {
        ++(yes ? given : denied);
        if (yes)
            std::fprintf(stderr, "[rt] cache-compute: %s (%zu words, bucket %u) gets the pipeline cache (%lu given, %lu "
                         "denied so far)\n", name.c_str(), words, name_bucket(name), given, denied);
    }
    return yes;
}

// WHY THIS LIMIT EXISTS - read before removing or "optimizing" it.
// With the full pipeline cache (the 2.47 GB blob --precompile writes) the boot stalled the WHOLE GPU, device-wide,
// in runs 57-72: every VkQueue stopped at once, no wait unsignalled, the GPU never began the next command buffer,
// and a present thread sat in win32u!NtDxgkSubmitPresentToHwQueue for good. Tests A (cache loaded, used by no
// pipeline), E (cache for graphics only), D (the game's own small cache) did not stall; F (everything from the
// cache) did; G1 (only the 79 compute pipelines of 800,000 words or more) and G2 (only the smaller ones) did not.
// So no single cached binary is bad: it is the DENSITY of compute pipeline creations served from the cache - about
// 450 deferred prebuilds landing within ~15 s of each other (30-70 per second, while the title imports ~1.4 GB of
// host memory) - that wedges the driver's paging/scheduling. Spacing those creations out is the fix.
// Removing this limit, raising it, or moving builds around it brings the boot hang back. Before changing it,
// re-test a full boot WITH the full pipeline cache (several runs: it stalled at 37-50 s).
// UPDATE (V1, H): the rate alone does not prevent it. With this limit V1 still stalled (later, ~93 s), at the same
// count as F: about 1905 compute pipelines created. The stall follows a cumulative count/size of created pipelines,
// so the real fix is not to prebuild every journaled compute pipeline in game runs (LazyComputeWorkers::on in
// d3d12/vk/device_vk.cpp: off by default; test H created 507 and did not stall). This limit stays as a safety net
// for PROJECTL6_LAZY_PREBUILD=1.
//
// PROJECTL6_PIPELINE_DEFERRED_RATE=<n> (default 2, 0: off): at most n deferred (background prebuild) compute pipeline
// creations start per 100 ms, i.e. 20 per second, process-wide. 20/s is below the 30-70/s of the stalled windows (F,
// 57-66) and leaves the ~450 prebuilds about 25 s, in the background. Builds a submission needs now are not held
// (they pass `urgent`, and a build that becomes urgent while held leaves at once), nor are graphics pipelines,
// the PSO store's warm-up or --precompile (a separate process with no title GPU work): see their notes.
inline unsigned long deferred_rate() {
    static const unsigned long rate = [] {
        const char* v = pl6_env::getenv("PROJECTL6_PIPELINE_DEFERRED_RATE");
        const unsigned long r = v ? std::strtoul(v, nullptr, 10) : 2ul;
        std::fprintf(stderr, "[rt] driver calls: deferred compute pipeline creations: %s (PROJECTL6_PIPELINE_DEFERRED_RATE; "
                     "the full-cache boot stall, runs 57-72)\n", r ? (std::to_string(r * 10) + " per second").c_str() : "unlimited");
        return r;
    }();
    return rate;
}
inline std::mutex deferred_mutex;
inline double deferred_window = -1;
inline unsigned long deferred_used = 0;
inline std::atomic<unsigned long long> deferred_waits{0};

// Called right before a deferred compute pipeline creation. `urgent`: set when a submission starts to need it.
inline void pace_deferred_compute(const std::atomic<bool>* urgent) {
    const unsigned long rate = deferred_rate();
    if (!rate) return;
    for (bool counted = false;;) {
        if (urgent && urgent->load(std::memory_order_relaxed)) return;
        {
            std::lock_guard lock(deferred_mutex);
            const double now = submit_log::now_ms();
            if (now - deferred_window >= 100.0) {
                deferred_window = now;
                deferred_used = 0;
            }
            if (deferred_used < rate) {
                ++deferred_used;
                return;
            }
        }
        if (!counted) deferred_waits.fetch_add(1, std::memory_order_relaxed), counted = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

// Holds the serialization lock for a call when PROJECTL6_PIPELINE_SERIALIZE=1.
struct Serial {
    std::unique_lock<std::mutex> lock;
    Serial() {
        if (serialize) lock = std::unique_lock(serial);
    }
};

}  // namespace gate

// What each live VkDeviceMemory is, for the VRAM breakdown (vram_report): its size, memory type, and the category
// the allocating code named afterwards (tag(); "runtime (internal)" when none did). No thread_local: the TLS
// template must not grow.
struct LiveMemory {
    VkDeviceSize size = 0;
    std::uint32_t type = 0;
    bool import = false;
    const char* category = "";
};
inline std::mutex live_mutex;
// Device-local bytes in `live` (what the runtime allocated itself): heap usage less this is the driver's own share
// (shader/ISA heap and the like), which the budget steering counts (DeviceState::over_budget).
inline std::atomic<std::uint64_t> counted_local{0};
inline std::unordered_map<VkDeviceMemory, LiveMemory> live;
inline VkPhysicalDeviceMemoryProperties memory_properties{};
inline std::atomic<bool> have_memory_properties{false};
inline void tag(VkDeviceMemory memory, const char* category) {
    if (!memory) return;
    std::lock_guard lock(live_mutex);
    if (const auto it = live.find(memory); it != live.end()) it->second.category = category;
}
inline void set_memory_properties(const VkPhysicalDeviceMemoryProperties& p) {
    memory_properties = p;
    have_memory_properties.store(true, std::memory_order_release);
}

inline bool type_is_local(std::uint32_t type) {
    return have_memory_properties.load(std::memory_order_acquire) && type < memory_properties.memoryTypeCount &&
           (memory_properties.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
}

// ---- What a compute pipeline costs the driver in VRAM (its ISA and the like) ----
// The device-local heap usage (VK_EXT_memory_budget) read before and after each vkCreateComputePipelines of the
// game (PipelineState::build_compute), less what the runtime allocated meanwhile. Run 79: the driver's own share
// grew from 247 MiB to 2145 MiB while 640 deferred compute pipelines (277M SPIR-V words, the largest 1.5M) were
// built, and the GPU stalled at 302 s. Builds run on several threads, so a delta measured while another build ran
// ("shared") may include its cost; the driver also grows its heap in blocks, so one build may show a whole block.
inline PFN_vkGetPhysicalDeviceMemoryProperties2 budget_query = nullptr;
inline VkPhysicalDevice budget_physical = VK_NULL_HANDLE;
inline void set_budget_query(PFN_vkGetPhysicalDeviceMemoryProperties2 fn, VkPhysicalDevice physical) {
    budget_physical = physical;
    budget_query = fn;
}
inline std::uint64_t local_usage() {
    if (!budget_query || !have_memory_properties.load(std::memory_order_acquire)) return 0;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &budget};
    budget_query(budget_physical, &properties);
    std::uint64_t used = 0;
    for (std::uint32_t i = 0; i < properties.memoryProperties.memoryHeapCount; ++i)
        if (properties.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) used += budget.heapUsage[i];
    return used;
}
struct IsaCost {
    std::string name;
    std::int64_t delta = 0;  // bytes: driver-own device-local growth across the build
    std::size_t words = 0;
    bool shared = false;     // another build ran meanwhile
};
inline std::mutex isa_mutex;
inline std::vector<IsaCost> isa_costs;  // the largest 64 kept
inline std::atomic<int> isa_in_flight{0};
inline std::atomic<int> isa_started{0};
inline std::atomic<std::int64_t> isa_total{0};
inline std::atomic<std::uint64_t> isa_builds{0};
// PROJECTL6_ISA_PROBE_SOLO=1 (diagnostic): a giant compute build (500k SPIR-V words and up) runs with no other
// pipeline build in flight, so its IsaProbe sample is its own (run 80: the giants were all "shared", in 192-768 MiB
// blocks). Every pipeline creation takes isa_solo_mutex shared; a giant's build takes it exclusively around its
// vkCreateComputePipelines (the wrapper then skips the shared lock on that thread). Builds wait meanwhile, urgent
// ones too: for measuring only.
inline bool isa_solo() {
    static const bool on = [] {
        const char* v = pl6_env::getenv("PROJECTL6_ISA_PROBE_SOLO");
        return v && v[0] == '1';
    }();
    return on;
}
inline std::shared_mutex isa_solo_mutex;
inline std::atomic<std::uint32_t> isa_solo_owner{0};
struct IsaSoloShared {
    bool held = false;
    IsaSoloShared() {
        if (!isa_solo() || isa_solo_owner.load(std::memory_order_acquire) == this_tid()) return;
        isa_solo_mutex.lock_shared();
        held = true;
    }
    ~IsaSoloShared() {
        if (held) isa_solo_mutex.unlock_shared();
    }
};
struct IsaSoloExclusive {
    bool held = false;
    explicit IsaSoloExclusive(std::size_t words) {
        if (!isa_solo() || words < 500000) return;
        isa_solo_mutex.lock();
        isa_solo_owner.store(this_tid(), std::memory_order_release);
        held = true;
    }
    ~IsaSoloExclusive() {
        if (!held) return;
        isa_solo_owner.store(0, std::memory_order_release);
        isa_solo_mutex.unlock();
    }
};

struct IsaProbe {
    std::uint64_t own_before = 0;
    int started_before = 0;
    bool overlapped = false;
    bool open = true;
    static std::uint64_t own() {
        const std::uint64_t used = local_usage();
        const std::uint64_t counted = counted_local.load();
        return used > counted ? used - counted : 0;
    }
    IsaProbe() {
        overlapped = isa_in_flight.fetch_add(1) != 0;
        started_before = isa_started.fetch_add(1) + 1;
        own_before = own();
    }
    void done(const std::string& name, std::size_t words) {
        const std::uint64_t after = own();
        overlapped |= isa_in_flight.fetch_sub(1) != 1 || isa_started.load() != started_before;
        open = false;
        if (!budget_query) return;
        const std::int64_t delta = std::int64_t(after) - std::int64_t(own_before);
        isa_total.fetch_add(delta);
        isa_builds.fetch_add(1);
        std::lock_guard lock(isa_mutex);
        isa_costs.push_back({name, delta, words, overlapped});
        std::sort(isa_costs.begin(), isa_costs.end(), [](const IsaCost& a, const IsaCost& b) { return a.delta > b.delta; });
        if (isa_costs.size() > 64) isa_costs.resize(64);
    }
    ~IsaProbe() {
        if (open) isa_in_flight.fetch_sub(1);
    }
};
inline std::string isa_report() {
    std::string out;
    char line[256];
    std::snprintf(line, sizeof line, "compute pipeline driver VRAM: %llu builds measured, %.1f MiB driver-own growth "
                  "across them; top 20 by MiB (shared = another build ran meanwhile):\n",
                  static_cast<unsigned long long>(isa_builds.load()), double(isa_total.load()) / 1048576.0);
    out += line;
    std::lock_guard lock(isa_mutex);
    for (std::size_t i = 0; i < isa_costs.size() && i < 20; ++i) {
        std::snprintf(line, sizeof line, "  %8.1f MiB  %8zu words  %s%s\n", double(isa_costs[i].delta) / 1048576.0,
                      isa_costs[i].words, isa_costs[i].name.c_str(), isa_costs[i].shared ? " (shared)" : "");
        out += line;
    }
    return out;
}

inline PFN_vkAllocateMemory real_allocate = nullptr;
inline PFN_vkFreeMemory real_free = nullptr;
inline PFN_vkBindBufferMemory real_bind_buffer = nullptr;
inline PFN_vkBindImageMemory real_bind_image = nullptr;
inline PFN_vkCreateComputePipelines real_compute = nullptr;
inline PFN_vkCreateGraphicsPipelines real_graphics = nullptr;
inline PFN_vkCreateBuffer real_create_buffer = nullptr;
inline PFN_vkDestroyBuffer real_destroy_buffer = nullptr;
inline PFN_vkCreateImage real_create_image = nullptr;
inline PFN_vkDestroyImage real_destroy_image = nullptr;

inline VkResult VKAPI_CALL allocate(VkDevice d, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* a,
                                    VkDeviceMemory* out) {
    bool import = false;
    for (auto* p = info ? static_cast<const VkBaseInStructure*>(info->pNext) : nullptr; p; p = p->pNext)
        import = import || p->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    if (import) gate::last_import_ms.store(submit_log::now_ms(), std::memory_order_relaxed);
    gate::Serial serial;
    Scope s(import ? "vkAllocateMemory (host import)" : "vkAllocateMemory", info ? info->allocationSize : 0,
            (info ? info->memoryTypeIndex : 0) | (import ? 0x80000000u : 0u));
    const auto t0 = frame_times::vk_memory_times() ? std::chrono::steady_clock::now()
                                                    : std::chrono::steady_clock::time_point{};
    const VkResult r = real_allocate(d, info, a, out);
    if (frame_times::vk_memory_times())
        frame_times::note_vk_memory(false, frame_times::ns_between(t0, std::chrono::steady_clock::now()),
                                    info ? info->allocationSize : 0);
    if (import) gate::last_import_ms.store(submit_log::now_ms(), std::memory_order_relaxed);
    if (r == VK_SUCCESS && out && *out && info) {
        std::lock_guard lock(live_mutex);
        if (type_is_local(info->memoryTypeIndex)) counted_local.fetch_add(info->allocationSize);
        live[*out] = {info->allocationSize, info->memoryTypeIndex, import,
                      import ? "title memory imported (host)" : "runtime (internal)"};
    }
    return r;
}
inline void VKAPI_CALL free_memory(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks* a) {
    gate::Serial serial;
    std::uint32_t mib = 0;
    if (m) {
        std::lock_guard lock(live_mutex);
        if (const auto it = live.find(m); it != live.end()) {
            mib = std::uint32_t((it->second.size + (1u << 20) - 1) >> 20);
            if (type_is_local(it->second.type)) counted_local.fetch_sub(it->second.size);
            live.erase(it);
        }
    }
    Scope s("vkFreeMemory", reinterpret_cast<std::uint64_t>(m), mib);  // extra: its size in MiB
    const auto t0 = frame_times::vk_memory_times() ? std::chrono::steady_clock::now()
                                                    : std::chrono::steady_clock::time_point{};
    real_free(d, m, a);
    if (frame_times::vk_memory_times())
        frame_times::note_vk_memory(true, frame_times::ns_between(t0, std::chrono::steady_clock::now()),
                                    std::uint64_t(mib) << 20);
}

// PROJECTL6_VK_MEMORY_TIMES: the helpers (predicate reducer, predicated copier, indirect dispatch counter) look their
// entry points up through the vkGetDeviceProcAddr they are given, not through the table, so their vkAllocateMemory
// and vkFreeMemory were not seen. timed_get hands them one that returns timing-only wrappers for those two (no live
// accounting, no gate: only the clock), and the real function for everything else. One device per process.
inline PFN_vkGetDeviceProcAddr helper_real_get = nullptr;
inline PFN_vkAllocateMemory helper_real_allocate = nullptr;
inline PFN_vkFreeMemory helper_real_free = nullptr;
inline VkResult VKAPI_CALL helper_allocate(VkDevice d, const VkMemoryAllocateInfo* info,
                                           const VkAllocationCallbacks* a, VkDeviceMemory* out) {
    const auto t0 = std::chrono::steady_clock::now();
    const VkResult r = helper_real_allocate(d, info, a, out);
    frame_times::note_vk_memory(false, frame_times::ns_between(t0, std::chrono::steady_clock::now()),
                                info ? info->allocationSize : 0);
    return r;
}
inline void VKAPI_CALL helper_free(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks* a) {
    const auto t0 = std::chrono::steady_clock::now();
    helper_real_free(d, m, a);
    frame_times::note_vk_memory(true, frame_times::ns_between(t0, std::chrono::steady_clock::now()), 0);
}
inline PFN_vkVoidFunction VKAPI_CALL timed_device_proc(VkDevice d, const char* name) {
    if (name && helper_real_allocate && std::strcmp(name, "vkAllocateMemory") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&helper_allocate);
    if (name && helper_real_free && std::strcmp(name, "vkFreeMemory") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&helper_free);
    return helper_real_get(d, name);
}
// `get` itself when PROJECTL6_VK_MEMORY_TIMES is off.
inline PFN_vkGetDeviceProcAddr timed_get(PFN_vkGetDeviceProcAddr get, VkDevice device) {
    if (!get || !frame_times::vk_memory_times()) return get;
    if (!helper_real_get) {
        helper_real_allocate = reinterpret_cast<PFN_vkAllocateMemory>(get(device, "vkAllocateMemory"));
        helper_real_free = reinterpret_cast<PFN_vkFreeMemory>(get(device, "vkFreeMemory"));
        helper_real_get = get;
    }
    return get == helper_real_get ? &timed_device_proc : get;
}
inline VkResult VKAPI_CALL bind_buffer(VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize o) {
    gate::Serial serial;
    Scope s("vkBindBufferMemory", o);
    return real_bind_buffer(d, b, m, o);
}
inline VkResult VKAPI_CALL bind_image(VkDevice d, VkImage i, VkDeviceMemory m, VkDeviceSize o) {
    gate::Serial serial;
    Scope s("vkBindImageMemory", o);
    return real_bind_image(d, i, m, o);
}
inline VkResult VKAPI_CALL compute(VkDevice d, VkPipelineCache c, std::uint32_t n,
                                   const VkComputePipelineCreateInfo* infos, const VkAllocationCallbacks* a,
                                   VkPipeline* out) {
    gate::before_pipeline();
    gate::Serial serial;
    IsaSoloShared solo;
    Scope s("vkCreateComputePipelines", n);
    return real_compute(d, (gate::cache_use & 2) ? c : VK_NULL_HANDLE, n, infos, a, out);
}
inline VkResult VKAPI_CALL graphics(VkDevice d, VkPipelineCache c, std::uint32_t n,
                                    const VkGraphicsPipelineCreateInfo* infos, const VkAllocationCallbacks* a,
                                    VkPipeline* out) {
    gate::before_pipeline();
    gate::Serial serial;
    IsaSoloShared solo;
    Scope s("vkCreateGraphicsPipelines", n);
    return real_graphics(d, (gate::cache_use & 1) ? c : VK_NULL_HANDLE, n, infos, a, out);
}
inline VkResult VKAPI_CALL create_buffer(VkDevice d, const VkBufferCreateInfo* info, const VkAllocationCallbacks* a,
                                         VkBuffer* out) {
    Scope s("vkCreateBuffer", info ? info->size : 0, info ? info->flags : 0);
    return real_create_buffer(d, info, a, out);
}
inline void VKAPI_CALL destroy_buffer(VkDevice d, VkBuffer b, const VkAllocationCallbacks* a) {
    Scope s("vkDestroyBuffer");
    real_destroy_buffer(d, b, a);
}
inline VkResult VKAPI_CALL create_image(VkDevice d, const VkImageCreateInfo* info, const VkAllocationCallbacks* a,
                                        VkImage* out) {
    Scope s("vkCreateImage", info ? std::uint64_t(info->extent.width) * info->extent.height : 0,
            info ? info->flags : 0);
    return real_create_image(d, info, a, out);
}
inline void VKAPI_CALL destroy_image(VkDevice d, VkImage i, const VkAllocationCallbacks* a) {
    Scope s("vkDestroyImage");
    real_destroy_image(d, i, a);
}

// PROJECTL6_DRIVER_CALLS=0 leaves the table as it is.
template <class Table>
void install(Table& vk) {
    static const bool off = [] {
        const char* v = pl6_env::getenv("PROJECTL6_DRIVER_CALLS");
        return v && v[0] == '0';
    }();
    if (off) return;
    gate::announce();
#define PROJECTL6_WRAP(member, real, wrapper)                     \
    if (vk.member && vk.member != wrapper) {                    \
        if (!real) real = vk.member;                            \
        if (vk.member == real) vk.member = wrapper;             \
    }
    PROJECTL6_WRAP(vkAllocateMemory, real_allocate, allocate)
    PROJECTL6_WRAP(vkFreeMemory, real_free, free_memory)
    PROJECTL6_WRAP(vkBindBufferMemory, real_bind_buffer, bind_buffer)
    PROJECTL6_WRAP(vkBindImageMemory, real_bind_image, bind_image)
    PROJECTL6_WRAP(vkCreateComputePipelines, real_compute, compute)
    PROJECTL6_WRAP(vkCreateGraphicsPipelines, real_graphics, graphics)
    PROJECTL6_WRAP(vkCreateBuffer, real_create_buffer, create_buffer)
    PROJECTL6_WRAP(vkDestroyBuffer, real_destroy_buffer, destroy_buffer)
    PROJECTL6_WRAP(vkCreateImage, real_create_image, create_image)
    PROJECTL6_WRAP(vkDestroyImage, real_destroy_image, destroy_image)
#undef PROJECTL6_WRAP
}

// For a hang dump. `stall_ms`: when the first submission the GPU has not reached was made (negative: unknown, the
// last calls are printed up to now).
inline std::string report(double stall_ms) {
    std::lock_guard lock(mutex);
    std::string out;
    char line[256];
    const double now = submit_log::now_ms();
    const double at = stall_ms >= 0 ? stall_ms : now;
    std::snprintf(line, sizeof line, "driver calls: %llu in all; stall at %.0f ms%s, now %.0f ms; pipeline "
                  "creations held by PROJECTL6_PIPELINE_RATE %llu, by PROJECTL6_PIPELINE_AFTER_IMPORT_MS %llu, by "
                  "PROJECTL6_PIPELINE_DEFERRED_RATE %llu\n",
                  static_cast<unsigned long long>(count), at, stall_ms >= 0 ? "" : " (unknown: now)", now,
                  gate::rate_waits.load(), gate::import_waits.load(), gate::deferred_waits.load());
    out += line;
    const std::uint64_t first = count >= ring.size() ? count - ring.size() + 1 : 1;
    const auto print = [&](const Call& c, const char* mark) {
        const double took = (c.end < 0 ? now : c.end) - c.start;
        std::snprintf(line, sizeof line, "  %s#%llu %s at %.0f ms (%+.0f from the stall): %s %.0f ms, tid %u, "
                      "detail 0x%llx, extra 0x%x\n", mark, static_cast<unsigned long long>(c.seq), c.name, c.start,
                      c.start - at, c.end < 0 ? "STILL RUNNING for" : "took", took, c.tid,
                      static_cast<unsigned long long>(c.detail), c.extra);
        out += line;
    };
    unsigned running = 0, slow = 0;
    for (std::uint64_t s = first; s <= count; ++s) {
        const Call& c = ring[s % ring.size()];
        if (c.seq == s && c.end < 0) {
            if (!running++) out += " still running:\n";
            print(c, "");
        }
    }
    for (std::uint64_t s = first; s <= count; ++s) {
        const Call& c = ring[s % ring.size()];
        if (c.seq != s || c.end < 0) continue;
        if (c.end - c.start >= 100.0 && c.start >= at - 10000.0 && c.start <= at + 1000.0) {
            if (!slow++) out += " 100 ms or more, in the 10 s before the stall (to 1 s after):\n";
            print(c, "");
        }
    }
    std::vector<const Call*> before;
    for (std::uint64_t s = count; s >= first && before.size() < 20; --s) {
        const Call& c = ring[s % ring.size()];
        if (c.seq == s && c.start <= at) before.push_back(&c);
        if (s == 1) break;
    }
    out += " the last 20 started before the stall:\n";
    for (auto it = before.rbegin(); it != before.rend(); ++it) print(**it, "");
    // For each VkQueue's first unreached submission: what was freed or destroyed from 50 ms before it to 50 ms after.
    for (const auto& [what, when] : submit_log::stall_points) {
        unsigned n = 0;
        std::uint64_t mib = 0;
        std::string lines;
        for (std::uint64_t q = first; q <= count; ++q) {
            const Call& c = ring[q % ring.size()];
            if (c.seq != q || c.start < when - 50.0 || c.start > when + 50.0) continue;
            if (std::strcmp(c.name, "vkFreeMemory") && std::strcmp(c.name, "vkDestroyImage") &&
                std::strcmp(c.name, "vkDestroyBuffer"))
                continue;
            ++n;
            if (!std::strcmp(c.name, "vkFreeMemory")) mib += c.extra;
            if (n <= 24) {
                std::snprintf(line, sizeof line, "    %s at %.1f ms (%+.1f), tid %u, detail 0x%llx%s\n", c.name,
                              c.start, c.start - when, c.tid, static_cast<unsigned long long>(c.detail),
                              !std::strcmp(c.name, "vkFreeMemory") ? (", " + std::to_string(c.extra) + " MiB").c_str() : "");
                lines += line;
            }
        }
        std::snprintf(line, sizeof line, " freed within 50 ms of %s (at %.0f ms): %u frees/destroys, %llu MiB freed\n",
                      what.c_str(), when, n, static_cast<unsigned long long>(mib));
        out += line;
        out += lines;
    }
    return out;
}

// ---- Driver-own VRAM by call class (PROJECTL6_DRIVER_ATTRIB=1, diagnostic) ----
// Runs 79-81 stalled with the driver's own device-local share (heap usage less counted_local) at ~2.1 GiB, and
// destroying pipelines gave nothing back (run 81); offline, one process creating a giant compute pipeline grows it
// by 5-17 MiB only and a real dispatch by nothing. So every driver call that can make the driver allocate device
// memory is wrapped: the share is read before and after the call and the difference added to the call's class.
// At most one sample at a time and one start per PROJECTL6_DRIVER_ATTRIB_MS (default 2) ms, so the cost stays low;
// vkQueueSubmit only every PROJECTL6_DRIVER_ATTRIB_SUBMIT_EVERY-th (default 8) call. Calls on other threads during a
// sample land in it too (the numbers are approximate); what grew outside any sample is "unattributed". Each class
// also gives an estimate scaled by calls / sampled calls. Printed with vram_report (the 30 s vram log and the hang
// dumps), and every 25 pipeline creations one line "[rt] attrib: ..." (also under projectl6rt --precompile).
namespace attrib {
enum Class : int {
    compute_pipelines, graphics_pipelines, pipeline_cache, shader_module, destroy_pipeline, descriptor_pool,
    descriptor_sets, descriptor_set_layout, pipeline_layout, command_pool, command_buffers, begin_command_buffer,
    end_command_buffer, reset_command_buffer, query_pool, create_buffer, create_image, image_view, sampler,
    bind_buffer, bind_image, allocate_memory, free_memory, map_memory, queue_submit, queue_bind_sparse,
    acceleration_structure, semaphore, event, class_count
};
inline const char* const names[class_count] = {
    "vkCreateComputePipelines", "vkCreateGraphicsPipelines", "vkCreatePipelineCache", "vkCreateShaderModule",
    "vkDestroyPipeline", "vkCreateDescriptorPool", "vkAllocateDescriptorSets", "vkCreateDescriptorSetLayout",
    "vkCreatePipelineLayout", "vkCreateCommandPool", "vkAllocateCommandBuffers", "vkBeginCommandBuffer",
    "vkEndCommandBuffer", "vkResetCommandBuffer", "vkCreateQueryPool", "vkCreateBuffer", "vkCreateImage",
    "vkCreateImageView", "vkCreateSampler", "vkBindBufferMemory", "vkBindImageMemory", "vkAllocateMemory",
    "vkFreeMemory", "vkMapMemory", "vkQueueSubmit", "vkQueueBindSparse", "vkCreateAccelerationStructureKHR",
    "vkCreateSemaphore", "vkCreateEvent"};
inline unsigned long env_or(const char* name, unsigned long fallback) {
    const char* v = pl6_env::getenv(name);
    return v && *v ? std::strtoul(v, nullptr, 10) : fallback;
}
inline bool on() {
    static const bool enabled = [] {
        const char* v = pl6_env::getenv("PROJECTL6_DRIVER_ATTRIB");
        return v && v[0] == '1';
    }();
    return enabled;
}
inline const double min_gap_ms = double(env_or("PROJECTL6_DRIVER_ATTRIB_MS", 2));
inline const unsigned long submit_every = std::max(1ul, env_or("PROJECTL6_DRIVER_ATTRIB_SUBMIT_EVERY", 8));
struct Stat {
    std::atomic<std::uint64_t> calls{0}, sampled{0};
    std::atomic<std::int64_t> delta{0}, largest{0};  // bytes
};
inline Stat stats[class_count];
inline std::atomic<bool> busy{false};
inline std::atomic<double> last_start{-1e18};
inline std::atomic<std::int64_t> sampled_total{0};  // sum of every sample's delta
inline std::atomic<std::int64_t> first_own{-1};     // the share at the first sample
inline std::atomic<std::uint64_t> pipelines{0};     // pipelines created (both kinds), for the periodic line
// The last pipeline-creation sample of 16 MiB or more, for its creator to name (claim_big, from the runtime's
// DriverTimer, which knows the pipeline's shaders): its thread and delta. No thread_local (the TLS template).
inline std::atomic<std::uint32_t> big_tid{0};
inline std::atomic<std::int64_t> big_delta{0};
inline std::mutex big_mutex;
inline char largest_name[2][192] = {};  // compute, graphics: the largest named sample's pipeline
inline std::int64_t largest_named[2] = {0, 0};
inline std::int64_t own_now() {
    const std::uint64_t used = local_usage(), counted = counted_local.load();
    return std::int64_t(used) - std::int64_t(counted);
}
struct Probe {
    int cls;
    bool sampling = false;
    std::int64_t before = 0;
    explicit Probe(int c) : cls(c) {
        const std::uint64_t n = stats[c].calls.fetch_add(1) + 1;
        if (!budget_query || (c == queue_submit && n % submit_every)) return;
        const double now = submit_log::now_ms();
        if (now - last_start.load(std::memory_order_relaxed) < min_gap_ms) return;
        bool expected = false;
        if (!busy.compare_exchange_strong(expected, true)) return;
        last_start.store(now, std::memory_order_relaxed);
        sampling = true;
        before = own_now();
        std::int64_t unset = -1;
        first_own.compare_exchange_strong(unset, before);
    }
    ~Probe() {
        if (!sampling) return;
        const std::int64_t d = own_now() - before;
        busy.store(false);
        Stat& s = stats[cls];
        s.sampled.fetch_add(1);
        s.delta.fetch_add(d);
        sampled_total.fetch_add(d);
        for (std::int64_t l = s.largest.load(); d > l && !s.largest.compare_exchange_weak(l, d);) {
        }
        if ((cls == compute_pipelines || cls == graphics_pipelines) && d >= (std::int64_t(16) << 20)) {
            big_delta.store(d);
            big_tid.store(GetCurrentThreadId());
        }
    }
};
// The creating thread names the pipeline of a big sample it made: logged, and kept for the report when the largest.
inline void claim_big(bool graphics, const char* name) {
    std::uint32_t expected = GetCurrentThreadId();
    if (!name || big_tid.load() != expected || !big_tid.compare_exchange_strong(expected, 0)) return;
    const std::int64_t d = big_delta.load();
    std::fprintf(stderr, "[rt] attrib: %s pipeline grew the driver share %+.1f MiB: %s (now %.1f MiB)\n",
                 graphics ? "graphics" : "compute", double(d) / 1048576.0, name, double(own_now()) / 1048576.0);
    std::lock_guard<std::mutex> lock(big_mutex);
    if (d > largest_named[graphics]) {
        largest_named[graphics] = d;
        std::snprintf(largest_name[graphics], sizeof largest_name[graphics], "%s", name);
    }
}
inline std::string report() {
    if (!on()) return {};
    struct Row {
        int cls;
        double mib, estimate_mib;
    };
    std::vector<Row> rows;
    for (int c = 0; c < class_count; ++c) {
        const Stat& s = stats[c];
        const std::uint64_t sampled = s.sampled.load(), calls = s.calls.load();
        if (!calls) continue;
        const double mib = double(s.delta.load()) / 1048576.0;
        rows.push_back({c, mib, sampled ? mib * double(calls) / double(sampled) : 0.0});
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.estimate_mib > b.estimate_mib; });
    const std::int64_t first = first_own.load(), now = own_now();
    const double growth = first < 0 ? 0.0 : double(now - first) / 1048576.0;
    const double sampled = double(sampled_total.load()) / 1048576.0;
    std::string out;
    char line[256];
    std::snprintf(line, sizeof line, "driver-own VRAM by call class (PROJECTL6_DRIVER_ATTRIB): now %.1f MiB, %+.1f since "
                  "the first sample, %+.1f in samples, %+.1f unattributed; top classes by estimate:\n",
                  double(now) / 1048576.0, growth, sampled, growth - sampled);
    out += line;
    for (std::size_t i = 0; i < rows.size() && i < 12; ++i) {
        const Stat& s = stats[rows[i].cls];
        std::snprintf(line, sizeof line, "  %-34s %+9.1f MiB sampled (est. %+9.1f), %llu of %llu calls sampled, "
                      "largest %+.1f MiB\n", names[rows[i].cls], rows[i].mib, rows[i].estimate_mib,
                      static_cast<unsigned long long>(s.sampled.load()), static_cast<unsigned long long>(s.calls.load()),
                      double(s.largest.load()) / 1048576.0);
        out += line;
    }
    std::lock_guard<std::mutex> lock(big_mutex);
    for (int g = 0; g < 2; ++g) {
        if (!largest_named[g]) continue;
        std::snprintf(line, sizeof line, "  largest named %s pipeline sample: %+.1f MiB, %s\n",
                      g ? "graphics" : "compute", double(largest_named[g]) / 1048576.0, largest_name[g]);
        out += line;
    }
    return out;
}
// Every 25 pipeline creations: the curve of the share against pipelines made.
inline void note_pipelines(std::uint32_t n) {
    const std::uint64_t before = pipelines.fetch_add(n), after = before + n;
    if (after / 25 == before / 25 || !budget_query) return;
    const double own = double(own_now()) / 1048576.0;
    std::fprintf(stderr, "[rt] attrib: %llu pipelines created, driver-own %.1f MiB (compute %+.1f, graphics %+.1f MiB "
                 "sampled), at %.1f s\n", static_cast<unsigned long long>(after), own,
                 double(stats[compute_pipelines].delta.load()) / 1048576.0,
                 double(stats[graphics_pipelines].delta.load()) / 1048576.0, submit_log::now_ms() / 1000.0);
}

template <int C, class F>
struct Hook;
template <int C, class R, class... A>
struct Hook<C, R(VKAPI_PTR*)(A...)> {
    static inline R(VKAPI_PTR* real)(A...) = nullptr;
    static R VKAPI_CALL call(A... a) {
        if constexpr (std::is_void_v<R>) {
            Probe p(C);
            real(a...);
        } else {
            R r;
            {
                Probe p(C);
                r = real(a...);
            }
            if constexpr (C == compute_pipelines || C == graphics_pipelines) {
                // (VkDevice, VkPipelineCache, count, infos, allocator, out)
                note_pipelines(std::uint32_t(std::get<2>(std::forward_as_tuple(a...))));
            }
            return r;
        }
    }
};
template <int C, class Member>
void wrap(Member& member) {
    using H = Hook<C, Member>;
    if (!member || member == &H::call) return;
    if (!H::real) H::real = member;
    if (member == H::real) member = &H::call;
}
}  // namespace attrib

// The live device memory by category and heap kind (device-local or not), from the allocations made through the
// wrapped table: what the runtime itself holds, apart from the driver's own (shader heap, internal buffers), which
// is the heap's usage less what is counted here.
inline std::string vram_report(const VkDeviceSize* heap_usage = nullptr, const VkDeviceSize* heap_budget = nullptr) {
    struct Sum {
        double local = 0, other = 0;
        std::uint64_t count = 0;
    };
    std::map<std::string, Sum> sums;
    double local_total = 0;
    {
        std::lock_guard lock(live_mutex);
        const bool props = have_memory_properties.load(std::memory_order_acquire);
        for (const auto& [memory, m] : live) {
            bool local = false;
            if (props && m.type < memory_properties.memoryTypeCount)
                local = (memory_properties.memoryTypes[m.type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
            Sum& sum = sums[m.category];
            (local ? sum.local : sum.other) += double(m.size);
            if (local) local_total += double(m.size);
            ++sum.count;
        }
    }
    std::string out = "VRAM breakdown (live allocations through the runtime; MiB device-local / elsewhere / count):\n";
    char line[256];
    for (const auto& [category, sum] : sums) {
        std::snprintf(line, sizeof line, "  %-44s %9.1f / %9.1f / %llu\n", category.c_str(), sum.local / 1048576.0,
                      sum.other / 1048576.0, static_cast<unsigned long long>(sum.count));
        out += line;
    }
    if (heap_usage && heap_budget && have_memory_properties.load()) {
        double usage = 0, budget = 0;
        for (std::uint32_t i = 0; i < memory_properties.memoryHeapCount; ++i)
            if (memory_properties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                usage += double(heap_usage[i]);
                budget += double(heap_budget[i]);
            }
        std::snprintf(line, sizeof line, "  device-local: counted %.1f MiB, heap usage %.1f MiB, so the driver's own "
                      "(shader heap and the like) about %.1f MiB; budget %.1f MiB (%s)\n", local_total / 1048576.0,
                      usage / 1048576.0, (usage - local_total) / 1048576.0, budget / 1048576.0,
                      usage > budget ? "OVER BUDGET" : "within budget");
        out += line;
    }
    out += isa_report();
    out += attrib::report();
    return out;
}

// PROJECTL6_DRIVER_ATTRIB=1: the attribution wrappers, outermost (over install()'s own). Separate from install()
// because attrib is defined after it.
template <class Table>
void install_attrib(Table& vk) {
    if (!attrib::on()) return;
    attrib::wrap<attrib::compute_pipelines>(vk.vkCreateComputePipelines);
    attrib::wrap<attrib::graphics_pipelines>(vk.vkCreateGraphicsPipelines);
    attrib::wrap<attrib::pipeline_cache>(vk.vkCreatePipelineCache);
    attrib::wrap<attrib::shader_module>(vk.vkCreateShaderModule);
    attrib::wrap<attrib::destroy_pipeline>(vk.vkDestroyPipeline);
    attrib::wrap<attrib::descriptor_pool>(vk.vkCreateDescriptorPool);
    attrib::wrap<attrib::descriptor_sets>(vk.vkAllocateDescriptorSets);
    attrib::wrap<attrib::descriptor_set_layout>(vk.vkCreateDescriptorSetLayout);
    attrib::wrap<attrib::pipeline_layout>(vk.vkCreatePipelineLayout);
    attrib::wrap<attrib::command_pool>(vk.vkCreateCommandPool);
    attrib::wrap<attrib::command_buffers>(vk.vkAllocateCommandBuffers);
    attrib::wrap<attrib::begin_command_buffer>(vk.vkBeginCommandBuffer);
    attrib::wrap<attrib::end_command_buffer>(vk.vkEndCommandBuffer);
    attrib::wrap<attrib::reset_command_buffer>(vk.vkResetCommandBuffer);
    attrib::wrap<attrib::query_pool>(vk.vkCreateQueryPool);
    attrib::wrap<attrib::create_buffer>(vk.vkCreateBuffer);
    attrib::wrap<attrib::create_image>(vk.vkCreateImage);
    attrib::wrap<attrib::image_view>(vk.vkCreateImageView);
    attrib::wrap<attrib::sampler>(vk.vkCreateSampler);
    attrib::wrap<attrib::bind_buffer>(vk.vkBindBufferMemory);
    attrib::wrap<attrib::bind_image>(vk.vkBindImageMemory);
    attrib::wrap<attrib::allocate_memory>(vk.vkAllocateMemory);
    attrib::wrap<attrib::free_memory>(vk.vkFreeMemory);
    attrib::wrap<attrib::map_memory>(vk.vkMapMemory);
    attrib::wrap<attrib::queue_submit>(vk.vkQueueSubmit);
    attrib::wrap<attrib::queue_bind_sparse>(vk.vkQueueBindSparse);
    attrib::wrap<attrib::acceleration_structure>(vk.vkCreateAccelerationStructureKHR);
    attrib::wrap<attrib::semaphore>(vk.vkCreateSemaphore);
    attrib::wrap<attrib::event>(vk.vkCreateEvent);
    std::fprintf(stderr, "[rt] vulkan: PROJECTL6_DRIVER_ATTRIB=1: driver-own VRAM is sampled around %d call classes "
                 "(at most one start per %.0f ms, vkQueueSubmit every %luth)\n", int(attrib::class_count),
                 attrib::min_gap_ms, attrib::submit_every);
}

}  // namespace pl6::driver_calls
