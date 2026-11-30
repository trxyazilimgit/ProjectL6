// PROJECTL6_FRAME_TIMES (default on; =0 off): where a frame's CPU time goes, in our own calls only. The title's own work
// between our calls is not seen. Per period (PROJECTL6_GPU_TIMES_PERIOD_S, default 5) one line:
//   [rt] d3d12: PROJECTL6_FRAME_TIMES over <s> s: frames <n> | wall_ms_per_frame_mean <x> | wall_ms_per_frame_max <x> |
//   <bucket>_ms <ms per frame> ... | ecl_calls_per_frame <x> | ecl_max_ms <x>
// Buckets are summed over every thread (queues submit from several), so they can add up past the wall time:
//   ecl            ExecuteCommandLists on the title's queue proxy, all of it (heap sync and the replay included)
//   heap_copy      PROJECTL6_HEAP_SYNC compare + copy of the placed descriptor heaps
//   heap_wait      PROJECTL6_HEAP_SYNC_WAIT: the wait for the GPU before a changed heap page is copied
//   prebuild_gfx   graphics pipeline variants waited for before the queue lock (prebuild_graphics)
//   room           wait for a free command buffer (the GPU 64 submissions behind)
//   prebuild_cs    deferred compute pipelines built/waited for (prebuild_compute)
//   prepare        resource lock + resolving the lists (pipelines, descriptors, buffers; draws' variant waits)
//   tracker        the layout tracker lock
//   record         recording the Vulkan command buffer (bindless flush + replay emit)
//   submit         vkQueueSubmit (incl. PROJECTL6_SUBMIT_SPLIT's extra submits are in record)
//   present        PresentX (the blit and its wait for the previous present)
//   latency        WaitFrameEventX (PROJECTL6_FRAME_LATENCY)
// Appended after ecl_max_ms (summed over every thread too; per frame):
//   submit_lock_ms     VulkanQueue::submit's wait for the context's submit mutex (part of submit_ms, or of record_ms
//                      for PROJECTL6_SUBMIT_SPLIT parts, or of neither for signal-only submits)
//   queue_submit_ms    the vkQueueSubmit call itself in VulkanQueue::submit
//   staging_ms         WriteToSubresource/ReadFromSubresource staging copies, all of each call (buffer, pack,
//                      submit, wait); their execute's parts are also in prepare..submit
//   present_wait_ms    PresentX: the waits for this frame's and (PROJECTL6_PRESENT_AHEAD) the previous blit, the acquire
//                      and its fence (GPU-bound time spent on the presenting thread)
//   present_submit_ms  PresentX: the blit's wait for the submit mutex and its vkQueueSubmit
//   present_handoff_ms PresentX: vkQueuePresentKHR, or handing it to the present thread (present_on_thread)
//   submits_per_frame  VulkanQueue::submit calls (command-buffer submits and signal-only submits)
//   signal_submits_per_frame  of them, the signal-only ones (D3D12 Signal, staging and upload-ring signals)
//   staging_copies_per_frame  staging copies (one execute each, plus a signal unless PROJECTL6_STAGING_ONE_SUBMIT fused it)
//   fused_signals_per_frame   signals carried by the copy's own submit (PROJECTL6_STAGING_ONE_SUBMIT)
// Then the time outside ExecuteCommandLists (all threads, per frame), from our entry points the title may block in:
//   staging_read_ms    of staging_ms, the ReadFromSubresource reads (they wait for the GPU)
//   outside_map_ms, outside_create_resource_ms, outside_create_pipeline_ms  Map/Unmap, Create{Placed,Committed,
//                      Reserved}Resource, Create*PipelineState
//   outside_fence_wait_ms  ID3D12Fence::SetEventOnCompletion with no event (a blocking wait)
//   fault_handler_ms   PROJECTL6_HEAP_SYNC_TRACK's write-fault handler (count: write_faults_per_frame)
//   variant_wait_in_ecl_ms / variant_wait_outside_ecl_ms  a draw waiting for its pipeline variant's build
//   capture_ms, dump_ms  PROJECTL6_CS_CAPTURE's work before a dispatch, the frame dump's work in ExecuteCommandLists
//   lock_window_page_ms, lock_pipeline_info_ms, lock_alias_pages_ms  contended waits for those mutexes (only the
//                      time after a failed try_lock)
//   lock_waits_in_ecl_ms  of those lock waits, the ones on the thread in ExecuteCommandLists (inside ecl_ms)
//   tracker_wait_in_ecl_ms  waits for the layout tracker lock on the thread in ExecuteCommandLists, at every site
//                      that takes it (tracker_ms times only the last one, before recording)
//   tracker_hold_ms    the layout tracker lock held by executes (all threads), tracker_hold_in_prepare_ms the part
//                      of it before the lists were prepared (taken early by predication, copy scratch, counted
//                      dispatches, depth24 copies), tracker_hold_in_ecl_ms the holds by the ExecuteCommandLists
//                      thread. Holds of 200 ms or more and waits of 200 ms or more are logged with the threads.
//   tracker_gap_*_ms   what tracker_ms (prepared to tracked) is made of besides the lock wait, all threads: the
//                      segment query pools, the query plan (and occlusion helper), recycle_finished and the command
//                      buffer reset in acquire(), and vkBeginCommandBuffer with its first checkpoints
//   after_submit_ms    from vkQueueSubmit's return to the tracker lock's release (commits, retires, bindless)
//   slot_before_locks_ms  PROJECTL6_SLOT_BEFORE_LOCKS: the command buffer taken (and reset) before the locks
//   prepare_resource_wait_ms  the part of prepare_ms spent waiting for resource_mutex_ (shared, all threads)
//   fence_dispatch_delay_ms  the fence dispatcher: per entry, from its wait's return to its event or callback
//   fence_callbacks_ms the dispatcher's callbacks (held CPU Signals and the pumps they start)
//   fence_event_wait_ms  per SetEventOnCompletion with an event, from the call to its SetEvent (all threads)
//   staging_on_present_thread_ms  staging work on the presenting thread outside ExecuteCommandLists
//   outside_on_present_thread_ms  every outside_* / lock / capture / staging part above on the presenting thread
//                      while it was not in ExecuteCommandLists
//   ecl_on_present_thread_ms  ExecuteCommandLists on the presenting thread
//   vk_allocate_memory_ms / vk_free_memory_ms  PROJECTL6_VK_MEMORY_TIMES: every vkAllocateMemory (host imports included) and
//                      vkFreeMemory on every thread, the table's (driver_calls wrappers) and the helpers' (predicate,
//                      counted dispatch, predicated copy, through timed_device_proc); vk_memory_in_ecl_ms the part of
//                      both on the thread in ExecuteCommandLists. Counts: vk_allocates_per_frame, vk_frees_per_frame.
//                      A call of 50 ms or more is logged (the first 32, then at powers of two).
//   helper_batch_release_ms / helper_batch_make_ms  a finished slot's helper batches released (VulkanQueue::
//                      release_batches) and the predicate and counted-dispatch batches made in prepare (all threads)
// PROJECTL6_COST_SPLIT (default on; =0 off, also with PROJECTL6_FRAME_TIMES=0): where prepare, record and the title's recording
// calls go (all threads, per frame):
//   table_scan_gfx_ms / table_scan_cs_ms  the root-table import scans of draws and dispatches (import_graphics_tables,
//                      import_compute_tables; what PROJECTL6_TABLE_SCAN_STATS sums), table_scan_on_present_thread_ms
//                      the part of both on the presenting thread outside ExecuteCommandLists
//   table_scan_hash_ms / _lookup_ms / _decode_ms / _import_ms  console_import_table_buffers in parts: the content
//                      hash with the texture stamp and census; the scan caches; the V# decode and the seen set; the
//                      rest (unimported checks, retries, the imports)
//   record_api_ms      the title's Draw*, DispatchMesh, Dispatch and ExecuteIndirect calls on its command lists, all
//                      of each call; record_api_on_present_thread_ms the part on the presenting thread
//   prepare_draws_ms .. prepare_other_ms  replay prepare by command kind (draws, of them prepare_draw_variants_ms the
//                      pipeline variant lookups, dispatches, ExecuteIndirect, copies, barriers, everything else)
//   record_draws_ms .. record_other_ms  emit (recording the Vulkan commands) by the same kinds
//   unaccounted_ms     wall - ecl_on_present_thread - present - latency - outside_on_present_thread: the presenting
//                      thread's time in the title's own code or in calls not timed here (an estimate: latency is
//                      WaitFrameEventX on whichever thread calls it)
// "The presenting thread": the thread of the last PresentX. Inside/outside ExecuteCommandLists: an atomic of the
// thread id in ExecuteCommandLists (the last one to enter, if several queues execute at once).
// Cost: a few relaxed atomic adds per ExecuteCommandLists. No thread_local, no allocation.
#pragma once

#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace pl6::frame_times {

enum Bucket : int { kEcl = 0, kHeapCopy, kHeapWait, kPrebuildGfx, kRoom, kPrebuildCs, kPrepare, kTracker, kRecord,
                    kSubmit, kPresent, kLatency, kBuckets };
inline const char* const kBucketNames[kBuckets] = {"ecl", "heap_copy", "heap_wait", "prebuild_gfx", "room",
                                                   "prebuild_cs", "prepare", "tracker", "record", "submit",
                                                   "present", "latency"};

inline bool on() {
    static const bool enabled = [] {
        const char* v = pl6_env::getenv("PROJECTL6_FRAME_TIMES");
        return !(v && v[0] == '0');
    }();
    return enabled;
}

inline std::atomic<std::uint64_t> g_ns[kBuckets] = {};
inline std::atomic<std::uint64_t> g_ecl_calls{0}, g_ecl_max_ns{0};

// The appended fields (see the top).
enum Extra : int { kSubmitLock = 0, kQueueSubmit, kStaging, kPresentWait, kPresentSubmit, kPresentHandoff,
                   // printed after the counts (the outside-ExecuteCommandLists fields)
                   kStagingRead, kOutsideMap, kOutsideCreateResource, kOutsideCreatePipeline, kOutsideFenceWait,
                   kFaultHandler, kVariantWaitIn, kVariantWaitOut, kCapture, kDump, kLockWindowPage,
                   kLockPipelineInfo, kLockAliasPages, kLockWaitInEcl, kTrackerWaitInEcl, kTrackerHold,
                   kTrackerHoldPrepare, kTrackerHoldInEcl, kGapPools, kGapPlan, kGapRecycle, kGapReset, kGapBegin,
                   kAfterSubmit, kSlotBeforeLocks, kPrepareResourceWait, kFenceDispatchDelay, kFenceCallbacks,
                   kFenceEventWait, kStagingPresentThread, kOutsidePresentThread, kEclPresentThread, kVkAllocate, kVkFree, kVkMemoryInEcl, kHelperRelease, kHelperMake,
                   // PROJECTL6_COST_SPLIT
                   kScanGfx, kScanCs, kScanPresent, kScanHash, kScanLookup, kScanDecode, kScanImport, kRecordApi,
                   kRecordApiPresent, kPrepDraw, kPrepVariant, kPrepDispatch, kPrepIndirect, kPrepCopy, kPrepBarrier,
                   kPrepOther, kEmitDraw, kEmitDispatch, kEmitIndirect, kEmitCopy, kEmitBarrier, kEmitOther,
                   kAllExtras };
constexpr int kExtras = kStagingRead;  // the first group
inline const char* const kExtraNames[kAllExtras] = {
    "submit_lock", "queue_submit", "staging", "present_wait", "present_submit", "present_handoff",
    "staging_read", "outside_map", "outside_create_resource", "outside_create_pipeline", "outside_fence_wait",
    "fault_handler", "variant_wait_in_ecl", "variant_wait_outside_ecl", "capture", "dump", "lock_window_page",
    "lock_pipeline_info", "lock_alias_pages", "lock_waits_in_ecl", "tracker_wait_in_ecl", "tracker_hold",
    "tracker_hold_in_prepare", "tracker_hold_in_ecl", "tracker_gap_pools", "tracker_gap_plan",
    "tracker_gap_recycle", "tracker_gap_reset", "tracker_gap_begin", "after_submit", "slot_before_locks",
    "prepare_resource_wait", "fence_dispatch_delay", "fence_callbacks", "fence_event_wait",
    "staging_on_present_thread", "outside_on_present_thread", "ecl_on_present_thread", "vk_allocate_memory",
    "vk_free_memory", "vk_memory_in_ecl", "helper_batch_release", "helper_batch_make",
    "table_scan_gfx", "table_scan_cs", "table_scan_on_present_thread", "table_scan_hash", "table_scan_lookup",
    "table_scan_decode", "table_scan_import", "record_api", "record_api_on_present_thread", "prepare_draws",
    "prepare_draw_variants", "prepare_dispatches", "prepare_indirect", "prepare_copies", "prepare_barriers",
    "prepare_other", "record_draws", "record_dispatches", "record_indirect", "record_copies", "record_barriers",
    "record_other"};
enum Count : int { kSubmits = 0, kSignalSubmits, kStagingCopies, kFusedSignals, kWriteFaults, kVkAllocates, kVkFrees,
                  kCounts };
inline const char* const kCountNames[kCounts] = {"submits", "signal_submits", "staging_copies", "fused_signals",
                                                 "write_faults", "vk_allocates", "vk_frees"};
inline std::atomic<std::uint64_t> g_extra_ns[kAllExtras] = {};
inline std::atomic<std::uint64_t> g_counts[kCounts] = {};

using sclock = std::chrono::steady_clock;
inline std::uint64_t ns_between(sclock::time_point a, sclock::time_point b) {
    if (a.time_since_epoch().count() == 0 || b.time_since_epoch().count() == 0 || b < a) return 0;
    return std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}
inline void add(Bucket b, std::uint64_t ns) {
    if (!on() || !ns) return;
    g_ns[b].fetch_add(ns, std::memory_order_relaxed);
}
inline void add(Bucket b, sclock::time_point from, sclock::time_point to) { add(b, ns_between(from, to)); }
// The presenting thread and the thread in ExecuteCommandLists (0: none), as hashed thread ids (never 0).
inline std::size_t this_thread_key() { return std::hash<std::thread::id>{}(std::this_thread::get_id()) | 1; }
inline std::atomic<std::size_t> g_present_thread{0}, g_ecl_thread{0};
inline void ecl_enter() {
    if (on()) g_ecl_thread.store(this_thread_key(), std::memory_order_relaxed);
}
inline void add_ecl(std::uint64_t ns) {
    if (!on()) return;
    g_ns[kEcl].fetch_add(ns, std::memory_order_relaxed);
    g_ecl_calls.fetch_add(1, std::memory_order_relaxed);
    std::uint64_t seen = g_ecl_max_ns.load(std::memory_order_relaxed);
    while (ns > seen && !g_ecl_max_ns.compare_exchange_weak(seen, ns, std::memory_order_relaxed)) {}
    std::size_t self = this_thread_key();
    if (self == g_present_thread.load(std::memory_order_relaxed))
        g_extra_ns[kEclPresentThread].fetch_add(ns, std::memory_order_relaxed);
    g_ecl_thread.compare_exchange_strong(self, 0, std::memory_order_relaxed);  // leaves it if another entered since
}

inline void add_extra(Extra e, std::uint64_t ns) {
    if (!on() || !ns) return;
    g_extra_ns[e].fetch_add(ns, std::memory_order_relaxed);
}
inline void add_extra(Extra e, sclock::time_point from, sclock::time_point to) { add_extra(e, ns_between(from, to)); }
inline void count(Count c, std::uint64_t n = 1) {
    if (!on() || !n) return;
    g_counts[c].fetch_add(n, std::memory_order_relaxed);
}
struct ExtraScope {
    Extra extra;
    sclock::time_point start = on() ? sclock::now() : sclock::time_point{};
    ~ExtraScope() {
        if (on()) add_extra(extra, start, sclock::now());
    }
};

// True on the thread now in ExecuteCommandLists (the last one to enter).
inline bool in_ecl() { return g_ecl_thread.load(std::memory_order_relaxed) == this_thread_key(); }

// PROJECTL6_VK_MEMORY_TIMES (default on; =0 off, also with PROJECTL6_FRAME_TIMES=0): the vkAllocateMemory / vkFreeMemory time
// on every thread (the fields above). note_vk_memory is called by the timing wrappers around each call.
inline bool vk_memory_times() {
    static const bool enabled = [] {
        const char* v = pl6_env::getenv("PROJECTL6_VK_MEMORY_TIMES");
        return on() && !(v && v[0] == '0');
    }();
    return enabled;
}
// PROJECTL6_COST_SPLIT: on, and the clock read only then.
inline bool cost_split() {
    static const bool enabled = [] {
        const char* v = pl6_env::getenv("PROJECTL6_COST_SPLIT");
        return on() && !(v && v[0] == '0');
    }();
    return enabled;
}
inline bool on_present_thread_outside_ecl() {
    return this_thread_key() == g_present_thread.load(std::memory_order_relaxed) && !in_ecl();
}
// Adds its time to `extra`, and to `present` too on the presenting thread outside ExecuteCommandLists (kAllExtras:
// no such field).
struct SplitScope {
    Extra extra;
    Extra present = kAllExtras;
    sclock::time_point start = cost_split() ? sclock::now() : sclock::time_point{};
    ~SplitScope() {
        if (!cost_split()) return;
        const std::uint64_t ns = ns_between(start, sclock::now());
        if (!ns) return;
        g_extra_ns[extra].fetch_add(ns, std::memory_order_relaxed);
        if (present != kAllExtras && on_present_thread_outside_ecl())
            g_extra_ns[present].fetch_add(ns, std::memory_order_relaxed);
    }
};
// Phases of one call, each added to its field: mark(i) ends the phase before it and starts phase i.
struct PhaseSplit {
    const Extra* fields;
    int phase = 0;
    sclock::time_point at = cost_split() ? sclock::now() : sclock::time_point{};
    void mark(int next) {
        if (!cost_split()) return;
        const sclock::time_point now = sclock::now();
        g_extra_ns[fields[phase]].fetch_add(ns_between(at, now), std::memory_order_relaxed);
        at = now;
        phase = next;
    }
    ~PhaseSplit() { mark(phase); }
};

inline void note_vk_memory(bool free, std::uint64_t ns, std::uint64_t bytes) {
    if (!vk_memory_times()) return;
    g_extra_ns[free ? kVkFree : kVkAllocate].fetch_add(ns, std::memory_order_relaxed);
    g_counts[free ? kVkFrees : kVkAllocates].fetch_add(1, std::memory_order_relaxed);
    const bool ecl = in_ecl();
    if (ecl) g_extra_ns[kVkMemoryInEcl].fetch_add(ns, std::memory_order_relaxed);
    if (ns < 50000000ull) return;
    static std::atomic<unsigned> slow{0};
    const unsigned n = slow.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 32 || (n & (n - 1)) == 0)
        std::fprintf(stderr, "[rt] vulkan: PROJECTL6_VK_MEMORY_TIMES: %s took %.1f ms (%llu bytes; %s; #%u)\n",
                     free ? "vkFreeMemory" : "vkAllocateMemory", double(ns) / 1e6,
                     static_cast<unsigned long long>(bytes),
                     ecl ? "on the thread in ExecuteCommandLists" : "another thread", n);
}
// An entry point timed for the outside-ExecuteCommandLists fields: its own field, and with `top` (a call the title
// makes, not one nested in another timed one) outside_on_present_thread when it runs on the presenting thread
// outside ExecuteCommandLists. Staging work there goes to staging_on_present_thread (it nests in Map/Unmap or the
// capture, so it is not added to outside_on_present_thread).
inline void add_outside(Extra e, std::uint64_t ns, bool top) {
    if (!on() || !ns || e < 0 || e >= kAllExtras) return;  // kAllExtras: not timed
    g_extra_ns[e].fetch_add(ns, std::memory_order_relaxed);
    if (this_thread_key() != g_present_thread.load(std::memory_order_relaxed) || in_ecl()) return;
    if (top) g_extra_ns[kOutsidePresentThread].fetch_add(ns, std::memory_order_relaxed);
    if (e == kStaging) g_extra_ns[kStagingPresentThread].fetch_add(ns, std::memory_order_relaxed);
}
struct OutsideScope {
    Extra extra;
    bool top = true;
    sclock::time_point start = on() ? sclock::now() : sclock::time_point{};
    ~OutsideScope() {
        if (on()) add_outside(extra, ns_between(start, sclock::now()), top);
    }
};

// A mutex lock whose contended wait is timed (field e): try_lock first, the clock only when it fails. For a mutex
// that names its owner (OwnedMutex), a wait of 200 ms or more is logged with the owner's thread id (the first 32 per
// field, then at powers of two).
template<class Mutex>
inline void lock_timed(Mutex& m, Extra e) {
    if (m.try_lock()) return;
    const sclock::time_point start = on() ? sclock::now() : sclock::time_point{};
    unsigned long owner = 0;
    if constexpr (requires { m.owner(); }) owner = on() ? m.owner() : 0;
    m.lock();
    if (on()) {
        const std::uint64_t ns = ns_between(start, sclock::now());
        add_outside(e, ns, false);
        const bool ecl = in_ecl();
        if (ecl) g_extra_ns[kLockWaitInEcl].fetch_add(ns, std::memory_order_relaxed);
        if constexpr (requires { m.owner(); }) {
            static std::atomic<unsigned> long_waits[kAllExtras] = {};
            if (ns >= 200000000ull && e >= 0 && e < kAllExtras) {
                const unsigned n = long_waits[e].fetch_add(1, std::memory_order_relaxed) + 1;
                if (n <= 32 || (n & (n - 1)) == 0)
                    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_FRAME_TIMES: %s wait #%u of %.1f ms (%s) behind tid %lu\n",
                                 kExtraNames[e], n, double(ns) / 1e6,
                                 ecl ? "in ExecuteCommandLists" : "another thread", owner);
            }
        }
    }
}

// Scoped: adds the time from construction to destruction.
struct Scope {
    Bucket bucket;
    sclock::time_point start = on() ? sclock::now() : sclock::time_point{};
    ~Scope() {
        if (on()) add(bucket, start, sclock::now());
    }
};

// steady_ms at the last PresentX (0: none yet), kept with PROJECTL6_FRAME_TIMES off too: the crash log names a write or a
// call at address 0 after a long time without one as the title's own GPU watchdog (main.cpp, log_crash).
inline std::uint64_t steady_ms() {
    return std::uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count());
}
inline std::atomic<std::uint64_t> g_last_present_ms{0};

// At each PresentX (before it): a frame boundary; the period's line when it is due.
inline void frame() {
    g_last_present_ms.store(steady_ms(), std::memory_order_relaxed);
    if (!on()) return;
    g_present_thread.store(this_thread_key(), std::memory_order_relaxed);
    static std::mutex m;  // a leaf
    static sclock::time_point period_start{}, last{};
    static std::uint64_t frames = 0;
    static double wall_max_ms = 0, wall_sum_ms = 0;
    static const int period_s = [] {
        const char* v = pl6_env::getenv("PROJECTL6_GPU_TIMES_PERIOD_S");
        const int n = v ? std::atoi(v) : 5;
        return n > 0 ? n : 5;
    }();
    const auto now = sclock::now();
    std::lock_guard lock(m);
    if (last.time_since_epoch().count()) {
        const double ms = std::chrono::duration<double, std::milli>(now - last).count();
        wall_sum_ms += ms;
        wall_max_ms = (std::max)(wall_max_ms, ms);
        ++frames;
    } else {
        period_start = now;
    }
    last = now;
    const double seconds = std::chrono::duration<double>(now - period_start).count();
    if (seconds < double(period_s)) return;
    const double per = double(frames ? frames : 1);
    char line[4096];
    int at = std::snprintf(line, sizeof line, "[rt] d3d12: PROJECTL6_FRAME_TIMES over %.1f s: frames %llu | "
                           "wall_ms_per_frame_mean %.2f | wall_ms_per_frame_max %.2f", seconds,
                           static_cast<unsigned long long>(frames), wall_sum_ms / per, wall_max_ms);
    double bucket_ms[kBuckets] = {}, extra_ms[kAllExtras] = {};
    for (int b = 0; b < kBuckets; ++b) bucket_ms[b] = double(g_ns[b].exchange(0, std::memory_order_relaxed)) / 1e6 / per;
    for (int e = 0; e < kAllExtras; ++e)
        extra_ms[e] = double(g_extra_ns[e].exchange(0, std::memory_order_relaxed)) / 1e6 / per;
    const auto put = [&](const char* fmt, const char* name, double v) {
        at = int(std::strlen(line));
        if (at > 0 && at < int(sizeof line) - 96) std::snprintf(line + at, sizeof line - std::size_t(at), fmt, name, v);
    };
    for (int b = 0; b < kBuckets; ++b) put(" | %s_ms %.2f", kBucketNames[b], bucket_ms[b]);
    at = int(std::strlen(line));
    if (at > 0 && at < int(sizeof line) - 96)
        std::snprintf(line + at, sizeof line - std::size_t(at), " | ecl_calls_per_frame %.1f | ecl_max_ms %.2f",
                      double(g_ecl_calls.exchange(0, std::memory_order_relaxed)) / per,
                      double(g_ecl_max_ns.exchange(0, std::memory_order_relaxed)) / 1e6);
    for (int e = 0; e < kExtras; ++e) put(" | %s_ms %.2f", kExtraNames[e], extra_ms[e]);
    for (int c = 0; c < kCounts; ++c)
        put(" | %s_per_frame %.1f", kCountNames[c], double(g_counts[c].exchange(0, std::memory_order_relaxed)) / per);
    for (int e = kExtras; e < kAllExtras; ++e) put(" | %s_ms %.2f", kExtraNames[e], extra_ms[e]);
    put(" | %s_ms %.2f", "unaccounted",
        wall_sum_ms / per - extra_ms[kEclPresentThread] - bucket_ms[kPresent] - bucket_ms[kLatency] -
            extra_ms[kOutsidePresentThread]);
    at = int(std::strlen(line));
    if (at > 0 && at < int(sizeof line) - 1) std::snprintf(line + at, sizeof line - std::size_t(at), "\n");
    std::fputs(line, stderr);
    frames = 0;
    wall_max_ms = wall_sum_ms = 0;
    period_start = now;
}

}  // namespace pl6::frame_times
