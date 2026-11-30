// PROJECTL6_WAIT_HOLD: while the title's render path is blocked in the runtime waiting for pipelines, hold what would
// otherwise run ahead of the picture.
//
// Measured (runs 166 and 176): at the first cutscene the title's ExecuteCommandLists blocked in
// VulkanContext::prebuild_compute / prebuild_graphics (300 deferred compute pipelines, 3.8 s; 260 graphics variants,
// 1.3 s; more later) while its audio and its clock ran on: the cutscene's sound started at once and its first frame
// (the title card) came 15 s (run 176) to 144 s (run 166) late.
//
// Every place the title waits for pipelines inside the runtime opens a Scope (begin/end below): the counter is what
// PROJECTL6_PIPELINE_PRELOAD pauses on (d3d12/vk/device_vk.cpp, ComputePreload), hold or no hold. When the first of the
// current waits has lasted PROJECTL6_WAIT_HOLD_MS (default 250 ms), a hold starts (the watcher thread below) and lasts
// until the last of those waits ends (the same end() that closes the scope), at most PROJECTL6_WAIT_HOLD_MAX_MS (default
// 120000: the watcher ends it then and no new hold starts before the waits end), and never past a device loss
// (VulkanContext::mark_device_lost calls release_for_good) or process exit (atexit). While it holds:
//   audio  (PROJECTL6_WAIT_HOLD_AUDIO, default on): a title thread entering the console audio shims (xbox/audio_hal.cpp:
//          xapu decode commands and results, the coprocessor, the DSP) is parked at the entry, before any lock, until
//          the hold ends. The title's audio engine then stops producing and submitting; its stream positions stay
//          where they were and it goes on from there. No ramp: the title mixes into the host's WASAPI itself, which no
//          shim touches, so the device plays out what was queued (~tens of ms) and then silence; a click is possible
//          where the last queued sample is not zero.
//   clock  (PROJECTL6_WAIT_HOLD_CLOCK, default on): the title reads time through its imports QueryPerformanceCounter
//          (api-ms-win-core-profile-l1-1-0) and GetTickCount64 (api-ms-win-core-sysinfo-l1-1-0), both bound to
//          xbox/title_clock.cpp, which answer title_qpc() / title_tick(): real time less the time held so far, and
//          frozen while a hold lasts, so the cutscene timeline does not jump ahead. Wall-clock reads (GetSystemTime*,
//          GetLocalTime, MFGetSystemTime) are not changed. The runtime's own calls are its own imports: unchanged.
// PROJECTL6_WAIT_HOLD=0: no hold (the wait counter still runs for the preload).
//
// Lock order: `mutex` is a leaf. It is taken by begin/end (title threads inside the runtime, no other runtime lock
// required to be free), by the watcher and by audio_gate (title audio threads at shim entry, no lock held). Nothing
// is called with it held except fprintf. No thread_local; no allocation per call.
#pragma once

#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>

namespace pl6::wait_hold {

struct Config {
    bool on = true;     // PROJECTL6_WAIT_HOLD
    bool audio = true;  // PROJECTL6_WAIT_HOLD_AUDIO
    bool clock = true;  // PROJECTL6_WAIT_HOLD_CLOCK
    unsigned hold_ms = 250;     // PROJECTL6_WAIT_HOLD_MS
    unsigned max_ms = 120000;   // PROJECTL6_WAIT_HOLD_MAX_MS
};

inline const Config& config() {
    static const Config c = [] {
        const auto flag = [](const char* name, bool fallback) {
            char v[8] = {};
            if (!pl6_env::GetA(name, v, sizeof v)) return fallback;
            return v[0] != '0';
        };
        const auto number = [](const char* name, unsigned fallback) {
            char v[24] = {};
            if (!pl6_env::GetA(name, v, sizeof v)) return fallback;
            char* end = nullptr;
            const unsigned long n = std::strtoul(v, &end, 10);
            return end != v ? unsigned(n) : fallback;
        };
        Config out;
        out.on = flag("PROJECTL6_WAIT_HOLD", true);
        out.audio = flag("PROJECTL6_WAIT_HOLD_AUDIO", true);
        out.clock = flag("PROJECTL6_WAIT_HOLD_CLOCK", true);
        out.hold_ms = std::max(10u, number("PROJECTL6_WAIT_HOLD_MS", 250));
        out.max_ms = std::max(out.hold_ms, number("PROJECTL6_WAIT_HOLD_MAX_MS", 120000));
        std::fprintf(stderr, "[rt] PROJECTL6_WAIT_HOLD: %s (after %u ms of a title wait for pipelines; audio %s, title clock "
                     "%s; at most %u ms a hold; PROJECTL6_WAIT_HOLD=0 off)\n", out.on ? "on" : "off", out.hold_ms,
                     out.audio ? "parked" : "not held (PROJECTL6_WAIT_HOLD_AUDIO=0)",
                     out.clock ? "frozen" : "not held (PROJECTL6_WAIT_HOLD_CLOCK=0)", out.max_ms);
        return out;
    }();
    return c;
}

inline long long qpc_now() {
    LARGE_INTEGER t{};
    QueryPerformanceCounter(&t);
    return t.QuadPart;
}
inline long long qpc_freq() {
    static const long long f = [] {
        LARGE_INTEGER t{};
        QueryPerformanceFrequency(&t);
        return t.QuadPart ? t.QuadPart : 10000000ll;
    }();
    return f;
}
inline double qpc_ms(long long ticks) { return double(ticks) * 1000.0 / double(qpc_freq()); }

// ---- The title's clock ----------------------------------------------------------------------------------------------
// A seqlock over (frozen_at, offset): readers never block; the writer (hold start / end, under `mutex`) makes the
// sequence odd, reads the time, stores, and makes it even again. The real time is read inside the read section, so
// a reader that sees a hold's end also reads a time after it (no step back).
inline std::atomic<std::uint32_t> clock_seq{0};
inline std::atomic<long long> clock_frozen_at{0};  // QPC at the current hold's start; 0: no hold
inline std::atomic<long long> clock_offset{0};     // QPC ticks of every ended hold
inline std::atomic<ULONGLONG> last_title_tick{0};  // GetTickCount64 answers never go back

inline bool clock_on() { return config().on && config().clock; }

// QueryPerformanceCounter as the title sees it.
inline long long title_qpc() {
    if (!clock_on()) return qpc_now();
    for (;;) {
        const std::uint32_t s1 = clock_seq.load(std::memory_order_acquire);
        if (s1 & 1u) {
            YieldProcessor();
            continue;
        }
        const long long real = qpc_now();
        const long long at = clock_frozen_at.load(std::memory_order_relaxed);
        const long long off = clock_offset.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (clock_seq.load(std::memory_order_relaxed) != s1) continue;
        return (at && real > at ? at : real) - off;
    }
}

// GetTickCount64 as the title sees it: the held time taken off, never smaller than an earlier answer.
inline ULONGLONG title_tick() {
    const ULONGLONG real = GetTickCount64();
    if (!clock_on()) return real;
    long long held = 0;
    for (;;) {
        const std::uint32_t s1 = clock_seq.load(std::memory_order_acquire);
        if (s1 & 1u) {
            YieldProcessor();
            continue;
        }
        const long long now = qpc_now();
        const long long at = clock_frozen_at.load(std::memory_order_relaxed);
        const long long off = clock_offset.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (clock_seq.load(std::memory_order_relaxed) != s1) continue;
        held = off + (at && now > at ? now - at : 0);
        break;
    }
    const ULONGLONG held_ms = ULONGLONG(held * 1000 / qpc_freq());
    ULONGLONG v = real > held_ms ? real - held_ms : 0;
    ULONGLONG last = last_title_tick.load(std::memory_order_relaxed);
    while (v > last && !last_title_tick.compare_exchange_weak(last, v, std::memory_order_relaxed)) {
    }
    return std::max(v, last);
}

// ---- Waits and holds ------------------------------------------------------------------------------------------------
inline std::mutex mutex;                      // leaf; guards what follows up to the atomics
inline std::condition_variable changed;       // a hold ended (audio_gate waits on it)
inline unsigned waits = 0;                    // title waits for pipelines in progress
inline long long busy_since = 0;              // QPC when `waits` went from 0 to 1
inline const char* busy_what = "";            // what the first of them waits for (a string literal)
inline bool holding = false;
inline bool suppressed = false;               // the watchdog ended this busy period's hold
inline bool for_good = false;                 // device lost or exit: no more holds
inline long long hold_started = 0;            // QPC
inline unsigned hold_count = 0;
inline long long held_total = 0;              // QPC ticks over every ended hold (applied to the clock when on)
inline unsigned parked_calls = 0;             // audio calls parked in this hold
inline unsigned parked_threads = 0;           // distinct threads among them (up to 16 told apart)
inline DWORD parked_tids[16] = {};
inline bool watcher_started = false;
inline std::atomic<unsigned> waits_now{0};    // mirror of `waits` for lock-free readers (the preload)
inline std::atomic<bool> holding_now{false};  // mirror of `holding` (audio_gate's fast path)
inline std::atomic<std::uint64_t> waits_begun{0};

// True while some title thread waits in the runtime for pipelines.
inline bool title_waiting() { return waits_now.load(std::memory_order_relaxed) != 0; }
inline bool hold_active() { return holding_now.load(std::memory_order_relaxed); }

inline void start_hold_locked(long long now) {
    holding = true;
    holding_now.store(true, std::memory_order_relaxed);
    ++hold_count;
    parked_calls = 0;
    parked_threads = 0;
    clock_seq.fetch_add(1, std::memory_order_acq_rel);  // odd: readers retry
    hold_started = qpc_now();
    clock_frozen_at.store(hold_started, std::memory_order_relaxed);
    clock_seq.fetch_add(1, std::memory_order_release);
    std::fprintf(stderr, "[rt] PROJECTL6_WAIT_HOLD: hold #%u started: the title has waited %.0f ms for %s (%u waits); "
                 "audio %s, title clock %s\n", hold_count, qpc_ms(now - busy_since), busy_what, waits,
                 config().audio ? "parked" : "running", clock_on() ? "frozen" : "running");
}

inline void end_hold_locked(const char* why) {
    if (!holding) return;
    clock_seq.fetch_add(1, std::memory_order_acq_rel);
    const long long end = qpc_now();
    const long long held = end - hold_started;
    held_total += held;
    clock_offset.store(clock_on() ? held_total : 0, std::memory_order_relaxed);
    clock_frozen_at.store(0, std::memory_order_relaxed);
    clock_seq.fetch_add(1, std::memory_order_release);
    holding = false;
    holding_now.store(false, std::memory_order_relaxed);
    const double ms = qpc_ms(held);
    std::fprintf(stderr, "[rt] PROJECTL6_WAIT_HOLD: hold #%u ended after %.0f ms (%s): audio %u calls parked on %u threads "
                 "(~%.0f frames of 48 kHz not produced per stream), title clock offset +%.0f ms (%.0f ms in all over "
                 "%u holds%s)\n", hold_count, ms, why, parked_calls, parked_threads, ms * 48.0, clock_on() ? ms : 0.0,
                 clock_on() ? qpc_ms(held_total) : 0.0, hold_count, clock_on() ? "" : "; clock not held");
    changed.notify_all();
}

// Device lost or process exit: ends a hold and starts none after.
inline void release_for_good(const char* why) {
    std::lock_guard lock(mutex);
    for_good = true;
    end_hold_locked(why);
}

inline void watch() {
    for (;;) {
        Sleep(waits_now.load(std::memory_order_relaxed) ? 10 : 50);
        std::lock_guard lock(mutex);
        if (for_good) {
            end_hold_locked("released for good");
            continue;
        }
        const long long now = qpc_now();
        const Config& c = config();
        if (holding && qpc_ms(now - hold_started) >= double(c.max_ms)) {
            end_hold_locked("watchdog: PROJECTL6_WAIT_HOLD_MAX_MS");
            suppressed = true;
            continue;
        }
        if (!holding && waits && !suppressed && qpc_ms(now - busy_since) >= double(c.hold_ms)) start_hold_locked(now);
    }
}

// A title thread starts waiting in the runtime for pipelines (`what`: a string literal).
inline void begin(const char* what) {
    bool start_watcher = false;
    {
        std::lock_guard lock(mutex);
        if (waits++ == 0) {
            busy_since = qpc_now();
            busy_what = what;
            suppressed = false;
        }
        waits_now.store(waits, std::memory_order_relaxed);
        if (config().on && !watcher_started) start_watcher = watcher_started = true;
    }
    waits_begun.fetch_add(1, std::memory_order_relaxed);
    if (start_watcher) {
        std::atexit([] { release_for_good("process exit"); });
        std::thread([] {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
            watch();
        }).detach();
    }
}

// The wait begun last on this path ends; the last one ends the hold.
inline void end() {
    std::lock_guard lock(mutex);
    if (waits) --waits;
    waits_now.store(waits, std::memory_order_relaxed);
    if (!waits) {
        end_hold_locked("the wait ended");
        suppressed = false;
    }
}

class Scope {
public:
    explicit Scope(const char* what) { begin(what); }
    ~Scope() { end(); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

// At the entry of a console audio shim (no lock held): parks the calling title thread while a hold lasts.
inline void audio_gate() {
    if (!holding_now.load(std::memory_order_relaxed)) return;
    const Config& c = config();
    if (!c.on || !c.audio) return;
    std::unique_lock lock(mutex);
    if (!holding) return;
    ++parked_calls;
    const DWORD tid = GetCurrentThreadId();
    bool known = false;
    for (unsigned i = 0; i < parked_threads && i < 16; ++i) known = known || parked_tids[i] == tid;
    if (!known) {
        if (parked_threads < 16) parked_tids[parked_threads] = tid;
        ++parked_threads;
    }
    // The hold always ends (the wait, the watchdog, a device loss, exit); the deadline is a second fence.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(c.max_ms + 1000);
    changed.wait_until(lock, deadline, [] { return !holding; });
}

}  // namespace pl6::wait_hold
