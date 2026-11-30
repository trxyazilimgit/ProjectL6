// The last raw submissions to every VkQueue, whatever made them (a VulkanQueue's batches and sparse binds, the
// presenter's blit and vkQueuePresentKHR, timestamp calibration), with the semaphores each waits on and signals.
// A hang dump prints them: a VkQueue blocked by a wait outside the ticket accounting (a binary semaphore with no
// signal pending, a present-engine wait) shows up here when the per-queue tickets only show the work stuck behind it.
//
// Binary semaphores keep a count of signals submitted and not yet waited on: a wait submitted while it is 0, or a
// signal while it is 1, is invalid use that can block a queue forever without a lost device.
#pragma once

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace pl6::submit_log {

struct Semaphore {
    VkSemaphore semaphore = VK_NULL_HANDLE;
    std::uint64_t value = 0;  // timeline value; binary: 0
    bool binary = false;
    int pending = 0;  // binary: signals pending before this operation
    // timeline wait: no signal reaching `value` had been submitted (by any queue) nor reached when it was
    // submitted. On one VkQueue that waits forever: the signal queued behind it can never run.
    bool early = false;
    std::uint64_t submitted = 0;  // timeline wait: the highest GPU signal submitted for it before this one
};

struct Entry {
    std::uint64_t seq = 0;
    double at_ms = 0;
    const char* tag = "";
    int result = 0;
    std::uint32_t command_buffers = 0;
    bool fence = false;
    std::vector<Semaphore> waits, signals;
};

struct Ring {
    std::vector<Entry> entries = std::vector<Entry>(1024);
    std::uint64_t count = 0;
};

inline std::mutex mutex;
inline std::unordered_map<VkQueue, Ring> rings;
inline std::unordered_map<VkSemaphore, int> binary_pending;
inline std::unordered_set<VkSemaphore> live_timelines;  // recorded and not destroyed: safe to query
inline std::uint64_t sequence = 0;
inline std::uint64_t misuse = 0;
inline std::uint64_t early_waits = 0;
inline std::unordered_map<VkSemaphore, std::uint64_t> signal_submitted;  // timeline: highest GPU signal submitted
// Set by every VulkanQueue: reads a timeline's value when a wait looks early (it may have been signalled on the CPU).
inline std::atomic<PFN_vkGetSemaphoreCounterValue> counter_fn{nullptr};
inline std::atomic<VkDevice> counter_device{VK_NULL_HANDLE};

inline double now_ms() {
    static const auto start = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// `wait_values`/`signal_values` null: those semaphores are binary. A failed operation is recorded, but does not
// change the binary counts.
inline void record(VkQueue queue, const char* tag, VkResult result, std::span<const VkSemaphore> waits,
                   const std::uint64_t* wait_values, std::span<const VkSemaphore> signals,
                   const std::uint64_t* signal_values, std::uint32_t command_buffers = 0, bool fence = false) {
    std::lock_guard lock(mutex);
    Ring& ring = rings[queue];
    Entry& e = ring.entries[ring.count++ % ring.entries.size()];
    e.seq = ++sequence;
    e.at_ms = now_ms();
    e.tag = tag;
    e.result = int(result);
    e.command_buffers = command_buffers;
    e.fence = fence;
    e.waits.clear();
    e.signals.clear();
    // A present the engine rejected as out of date or with a lost surface still waits on its semaphores.
    const bool ok = result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR || result == VK_ERROR_OUT_OF_DATE_KHR ||
                    result == VK_ERROR_SURFACE_LOST_KHR;
    for (std::size_t i = 0; i < waits.size(); ++i) {
        Semaphore s{waits[i], wait_values ? wait_values[i] : 0, !wait_values, 0};
        if (s.binary) {
            int& pending = binary_pending[s.semaphore];
            s.pending = pending;
            if (ok) {
                if (pending <= 0) {
                    ++misuse;
                    std::fprintf(stderr, "[rt] vulkan: submit-log: %s on queue %p waits on binary semaphore %p with "
                                 "no signal pending\n", tag, static_cast<void*>(queue), static_cast<void*>(s.semaphore));
                }
                pending = pending > 0 ? pending - 1 : 0;
            }
        } else {
            live_timelines.insert(s.semaphore);
            const auto it = signal_submitted.find(s.semaphore);
            s.submitted = it == signal_submitted.end() ? 0 : it->second;
            if (ok && s.value > s.submitted) {
                std::uint64_t now = 0;
                const auto counter = counter_fn.load(std::memory_order_relaxed);
                const bool read = counter && counter(counter_device.load(std::memory_order_relaxed), s.semaphore,
                                                     &now) == VK_SUCCESS;
                if (!read || now < s.value) {
                    s.early = true;
                    const std::uint64_t n = ++early_waits;
                    if (n <= 32 || (n & (n - 1)) == 0)
                        std::fprintf(stderr, "[rt] vulkan: submit-log: %s on VkQueue %p waits on timeline %p for %llu "
                                     "before any signal reaching it was submitted (highest submitted %llu, value now "
                                     "%llu%s; early wait #%llu)\n", tag, static_cast<void*>(queue),
                                     static_cast<void*>(s.semaphore), static_cast<unsigned long long>(s.value),
                                     static_cast<unsigned long long>(s.submitted), static_cast<unsigned long long>(now),
                                     read ? "" : ", unread", static_cast<unsigned long long>(n));
                }
            }
        }
        e.waits.push_back(s);
    }
    for (std::size_t i = 0; i < signals.size(); ++i) {
        Semaphore s{signals[i], signal_values ? signal_values[i] : 0, !signal_values, 0};
        if (s.binary) {
            int& pending = binary_pending[s.semaphore];
            s.pending = pending;
            if (ok) {
                if (pending > 0) {
                    ++misuse;
                    std::fprintf(stderr, "[rt] vulkan: submit-log: %s on queue %p signals binary semaphore %p that "
                                 "already has a signal pending\n", tag, static_cast<void*>(queue),
                                 static_cast<void*>(s.semaphore));
                }
                ++pending;
            }
        } else {
            live_timelines.insert(s.semaphore);
            if (ok) {
                std::uint64_t& high = signal_submitted[s.semaphore];
                if (s.value > high) high = s.value;
            }
        }
        e.signals.push_back(s);
    }
}

// Before vkDestroySemaphore: the dump no longer queries it.
inline void forget(VkSemaphore semaphore) {
    if (!semaphore) return;
    std::lock_guard lock(mutex);
    live_timelines.erase(semaphore);
    binary_pending.erase(semaphore);
    signal_submitted.erase(semaphore);
}

// For a hang dump. `counter` reads a live timeline semaphore's GPU value (null: not read). Per VkQueue: the first
// operation in the ring with a signal the GPU has not reached (the one the queue is stuck in, or behind), the 8
// before it and the 8 after, every sparse bind and every early wait in the ring, and the last 4 operations.
// The earliest submit time (now_ms) of a first unreached operation over all VkQueues in the last report; -1: none.
inline double last_stall_ms = -1;
// Every VkQueue's first unreached operation in the last report: (queue tag, submit time).
inline std::vector<std::pair<std::string, double>> stall_points;

inline std::string report(PFN_vkGetSemaphoreCounterValue counter, VkDevice device) {
    std::lock_guard lock(mutex);
    last_stall_ms = -1;
    stall_points.clear();
    std::string out;
    char line[320];
    std::snprintf(line, sizeof line, "raw submissions: %zu VkQueues, %llu in all, %llu binary-semaphore misuses, %llu "
                  "early timeline waits (now %.0f ms)\n", rings.size(), static_cast<unsigned long long>(sequence),
                  static_cast<unsigned long long>(misuse), static_cast<unsigned long long>(early_waits), now_ms());
    out += line;
    std::unordered_map<VkSemaphore, std::uint64_t> gpu_values;  // read once per dump
    const auto gpu = [&](VkSemaphore semaphore, std::uint64_t* value) {
        const auto it = gpu_values.find(semaphore);
        if (it != gpu_values.end()) return *value = it->second, it->second != UINT64_MAX;
        std::uint64_t v = UINT64_MAX;
        if (!counter || !live_timelines.count(semaphore) || counter(device, semaphore, &v) != VK_SUCCESS) v = UINT64_MAX;
        gpu_values[semaphore] = v;
        *value = v;
        return v != UINT64_MAX;
    };
    const auto describe = [&](const Semaphore& s) {
        if (s.binary) {
            const auto it = binary_pending.find(s.semaphore);
            std::snprintf(line, sizeof line, " %p binary (pending before %d, now %d)", static_cast<void*>(s.semaphore),
                          s.pending, it == binary_pending.end() ? -1 : it->second);
        } else {
            std::uint64_t value = 0;
            if (gpu(s.semaphore, &value))
                std::snprintf(line, sizeof line, " %p timeline %llu (GPU %llu%s%s)", static_cast<void*>(s.semaphore),
                              static_cast<unsigned long long>(s.value), static_cast<unsigned long long>(value),
                              value >= s.value ? "" : ", NOT REACHED", s.early ? ", EARLY WAIT" : "");
            else
                std::snprintf(line, sizeof line, " %p timeline %llu (GPU ?%s)", static_cast<void*>(s.semaphore),
                              static_cast<unsigned long long>(s.value), s.early ? ", EARLY WAIT" : "");
        }
        out += line;
    };
    const auto print = [&](const Entry& e, const char* mark) {
        std::snprintf(line, sizeof line, "    %s#%llu at %.0f ms %s: result %d, %u command buffers%s; waits:", mark,
                      static_cast<unsigned long long>(e.seq), e.at_ms, e.tag, e.result, e.command_buffers,
                      e.fence ? ", fence" : "");
        out += line;
        if (e.waits.empty()) out += " none";
        for (const auto& s : e.waits) describe(s);
        out += "; signals:";
        if (e.signals.empty()) out += " none";
        for (const auto& s : e.signals) describe(s);
        out += "\n";
    };
    const auto unreached = [&](const Entry& e) {
        for (const auto& s : e.signals) {
            std::uint64_t value = 0;
            if (!s.binary && gpu(s.semaphore, &value) && value < s.value) return true;
        }
        return false;
    };
    for (const auto& [queue, ring] : rings) {
        const std::size_t size = ring.entries.size();
        const std::uint64_t first = ring.count > size ? ring.count - size : 0;
        const auto at = [&](std::uint64_t i) -> const Entry& { return ring.entries[i % size]; };
        std::uint64_t stuck = ring.count;
        for (std::uint64_t i = first; i < ring.count && stuck == ring.count; ++i)
            if (unreached(at(i))) stuck = i;
        std::snprintf(line, sizeof line, "  VkQueue %p: %llu operations, %llu in the ring\n", static_cast<void*>(queue),
                      static_cast<unsigned long long>(ring.count), static_cast<unsigned long long>(ring.count - first));
        out += line;
        if (stuck == ring.count) {
            out += "   every signal in the ring is reached\n";
        } else {
            if (last_stall_ms < 0 || at(stuck).at_ms < last_stall_ms) last_stall_ms = at(stuck).at_ms;
            {
                char what[96];
                std::snprintf(what, sizeof what, "VkQueue %p #%llu %s", static_cast<void*>(queue),
                              static_cast<unsigned long long>(at(stuck).seq), at(stuck).tag);
                stall_points.emplace_back(what, at(stuck).at_ms);
            }
            std::snprintf(line, sizeof line, "   first operation with a signal not reached: #%llu%s; around it:\n",
                          static_cast<unsigned long long>(at(stuck).seq),
                          stuck == first ? " (the oldest in the ring: the blocker may be older)" : "");
            out += line;
            const std::uint64_t from = stuck >= first + 8 ? stuck - 8 : first;
            const std::uint64_t to = std::min<std::uint64_t>(ring.count, stuck + 9);
            for (std::uint64_t i = from; i < to; ++i) print(at(i), i == stuck ? "> " : "  ");
        }
        unsigned sparse = 0, early = 0;
        for (std::uint64_t i = first; i < ring.count; ++i) {
            const Entry& e = at(i);
            const bool is_sparse = std::strcmp(e.tag, "bind sparse") == 0;
            bool is_early = false;
            for (const auto& s : e.waits) is_early = is_early || s.early;
            if (!is_sparse && !is_early) continue;
            if (!sparse && !early) out += "   sparse binds and early waits in the ring:\n";
            sparse += is_sparse;
            early += is_early;
            print(e, "  ");
        }
        std::snprintf(line, sizeof line, "   %u sparse binds, %u with an early wait; the last 4:\n", sparse, early);
        out += line;
        for (std::uint64_t i = ring.count >= first + 4 ? ring.count - 4 : first; i < ring.count; ++i)
            print(at(i), "  ");
    }
    return out;
}

}  // namespace pl6::submit_log
