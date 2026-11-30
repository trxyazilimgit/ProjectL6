// PROJECTL6_BATCH_RECYCLE (default on; =0 off): the per-submission helper buffers of the predicate reducer and the
// indirect dispatch counter are kept for reuse when their slot finishes instead of being freed, and the next batch
// takes a kept one of the same size class instead of allocating.
//
// Why: each submission with a predicate or a counted ExecuteIndirect made a VkBuffer + VkDeviceMemory (and for the
// predicate a descriptor pool) in prepare, inside the tracker lock, and freed them when the slot was reused, again
// inside the tracker lock (VulkanQueue::acquire). vkAllocateMemory / vkFreeMemory are kernel calls on Windows
// (NtGdiDdDDICreateAllocation / DestroyAllocation2; run 107 had a free of 5 s). Run 260 (PROJECTL6_SLOT_RESET_AHEAD=1)
// showed it: vkResetCommandPool moved to its own thread, which the hang dump caught idle, and still 255-340 ms per
// frame stayed in "resetting the command buffer" (tracker_gap_reset), the span that also frees these batches.
//
// Exactness: a kept buffer is only handed out again after the slot that used it completed (its timeline ticket),
// exactly when it would have been freed. Every word the GPU reads from it is written first in the same command
// buffer (the predicate: copied and reduced before conditional rendering reads it; the counter: every record up to
// MaxCommandCount written, the ones past the GPU count as zero groups), so a reused buffer holds what a new one
// would. Size classes are powers of two; a buffer is never smaller than asked. Kept spares are capped per helper
// (kMaxSpares buffers, kMaxSpareBytes in all); beyond the cap they are freed as before.
#pragma once
#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace pl6 {

inline bool batch_recycle() {
    static const bool on = [] {
        const char* v = pl6_env::getenv("PROJECTL6_BATCH_RECYCLE");
        const bool enabled = !(v && v[0] == '0');
        std::fprintf(stderr, "[rt] vulkan: PROJECTL6_BATCH_RECYCLE: %s (predicate and counted-dispatch buffers %s)\n",
                     enabled ? "on" : "off", enabled ? "kept for reuse" : "freed with their slot, as before");
        return enabled;
    }();
    return on;
}

// The power of two at or above `n`, at least `floor`.
inline std::uint64_t batch_size_class(std::uint64_t n, std::uint64_t floor) {
    std::uint64_t c = floor;
    while (c < n && c < (std::uint64_t(1) << 62)) c <<= 1;
    return c < n ? n : c;
}

constexpr std::size_t kBatchMaxSpares = 256;
constexpr std::uint64_t kBatchMaxSpareBytes = 64ull << 20;

}  // namespace pl6

namespace pl6 {

// PROJECTL6_COUNTED_ARENA (default on; =0 off): a submission's counted ExecuteIndirect dispatches share their batch's
// output buffers: each one's records go at the next kCountedArenaAlign offset of the batch's last buffer, and a new
// buffer (at least kCountedArenaChunk, a size class, so PROJECTL6_BATCH_RECYCLE keeps and hands it out again) is taken
// only when they do not fit. Run 262: 400-1200 vkAllocateMemory and 360-665 vkFreeMemory per frame, 150-400 ms of
// frees, nearly all from one buffer per counted dispatch (the 256-buffer spare cap spilled the rest).
// Exactness: each dispatch still has its own MaxCommandCount * 12 bytes, written in full by the count shader
// before its indirect dispatch reads them (the emit's barriers are global memory barriers); only the offset moves.
inline bool counted_arena() {
    static const bool on = [] {
        const char* v = pl6_env::getenv("PROJECTL6_COUNTED_ARENA");
        const bool enabled = !(v && v[0] == '0');
        std::fprintf(stderr, "[rt] vulkan: PROJECTL6_COUNTED_ARENA: %s (counted dispatches %s)\n", enabled ? "on" : "off",
                     enabled ? "share their batch's output buffers" : "get one output buffer each, as before");
        return enabled;
    }();
    return on;
}

constexpr std::uint64_t kCountedArenaChunk = 1ull << 20;
constexpr std::uint64_t kCountedArenaAlign = 256;

}  // namespace pl6
