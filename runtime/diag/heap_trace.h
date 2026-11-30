#pragma once
// Diagnostic (PROJECTL6_PAGE_TRACE=1, retail build A only): what fills the title's general CPU heap, for Series run 31.
// That run's int3 at title+0x2219650 is the heap's "allocation failed" report (0x4fac3c0 -> 0x2219620, 0x2027c8
// bytes) and its crash at 0x35d38e4 the job that got the null buffer. The heap is the allocator object at
// 0x1471c2808 (set up at 0x1e1d4bd over XMemVirtualAlloc attributes 0x283: 1,339,031,552 bytes in the Series S
// profile, 2,305,818,624 in the Series X one; the table at RVA 0x6186250 picked by XSystemGetDeviceType() == 6).
//
// Its vtable (RVA 0x61883a0) allocates in [0] 0x221a620 and frees in [2] 0x53ea000; both are reached only through
// the vtable, so the hooks are on the functions they call directly, filtered on the heap's block manager
// (this + 0x38):
//   0x10ca6d0 (manager, size, alignment) -> the block's offset from the heap's base, 0xffffffff when full; observed
//             after it returns (code_hooks.h make_observe_args_result_thunk).
//   0x53ea050 (manager, offset): the free.
// Every live block is kept (offset -> requested size, site) so live = allocated - freed per call site. A site is the
// allocation's caller past the vtable call (and past the 0x4fac3c0 "allocate or report" wrapper), with the next title
// return address above it, both found on the stack. A summary every 5 s and on the first failures: live bytes against
// the heap, the live blocks by size, the top 20 sites by live bytes.

#include <windows.h>

#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>

#include "../d3d12/xs/xg_xs.h"

namespace rt::heap_trace {

inline constexpr std::uint64_t kImage = 0x140000000ull;
inline constexpr std::uint64_t kManager = kImage + 0x71c2808 + 0x38;
inline constexpr std::uint64_t kHeapBytes = 1339031552ull;  // the Series S profile's size of this heap
inline constexpr std::uint64_t kTextBegin = kImage + 0x1000, kTextEnd = kImage + 0x1000 + 0x5f3f966;

struct Site {
    std::uint64_t live_bytes = 0, live_count = 0, allocs = 0, total_bytes = 0, frees = 0;
    std::uint64_t min_size = ~0ull, max_size = 0;
};
struct Block {
    std::uint64_t size;
    std::uint64_t site;
};

struct State {
    SRWLOCK lock = SRWLOCK_INIT;
    std::unordered_map<std::uint32_t, Block> blocks;
    std::unordered_map<std::uint64_t, Site> sites;
    std::uint64_t bucket_bytes[64] = {}, bucket_count[64] = {};
    std::uint64_t live = 0, peak = 0, allocs = 0, frees = 0, unknown_frees = 0, reused = 0, failures = 0;
    std::uint64_t last_summary = 0;
};
inline State& state() {
    static State* s = new State;  // never destroyed: the hooks may run during exit
    return *s;
}

inline bool title_code(std::uint64_t v) { return v >= kTextBegin && v < kTextEnd; }
inline std::uint32_t rva(std::uint64_t v) { return static_cast<std::uint32_t>(v - kImage); }
inline unsigned bucket_of(std::uint64_t size) {
    unsigned b = 0;
    while (b < 63 && (std::uint64_t(1) << (b + 1)) <= size) ++b;
    return b;
}

// The site of an allocation: (caller past the vtable call and the 0x4fac3c0 wrapper) << 32 | the next title return
// address above it.
inline std::uint64_t site_of(std::uint64_t ret, const std::uint64_t* stack, unsigned* frame = nullptr) {
    // Slots up to the thread's stack base only.
    const auto base = reinterpret_cast<std::uint64_t>(reinterpret_cast<NT_TIB*>(NtCurrentTeb())->StackBase);
    const auto at = reinterpret_cast<std::uint64_t>(stack);
    const unsigned slots = base > at ? unsigned(std::min<std::uint64_t>((base - at) / 8, 64)) : 0;
    auto slot = [&](unsigned k) { return k < slots ? stack[k] : 0; };
    unsigned i = 0;
    std::uint64_t c1 = ret;
    if (ret == kImage + 0x221a662) {  // inside the vtable's allocate 0x221a620: its return address is 9 slots up
        i = 9;
        c1 = slot(i);
        if (c1 == kImage + 0x4fac3d7) {  // through 0x104070 (a tail jump) from 0x4fac3c0: 10 slots further
            i = 19;
            c1 = slot(i);
        }
        ++i;
    }
    if (frame) *frame = i;  // the first slot of c1's frame (its rsp at the call)
    std::uint64_t c2 = 0;
    for (unsigned k = i; k < i + 40 && k < slots; ++k)
        if (title_code(stack[k]) && stack[k] != c1) {
            c2 = stack[k];
            break;
        }
    return (std::uint64_t(title_code(c1) ? rva(c1) : 0xffffffffu) << 32) | (c2 ? rva(c2) : 0);
}

inline void summary_locked(State& s, const char* why) {
    std::fprintf(stderr,
                 "[rt] heap-trace (%s): heap 0x1471c2808 live %llu bytes (%.1f%% of %llu), peak %llu, %llu allocations, "
                 "%llu frees, %llu live blocks, %llu frees of unknown blocks, %llu offsets reused without a free, "
                 "%llu failures\n",
                 why, (unsigned long long)s.live, 100.0 * double(s.live) / double(kHeapBytes),
                 (unsigned long long)kHeapBytes, (unsigned long long)s.peak, (unsigned long long)s.allocs,
                 (unsigned long long)s.frees, (unsigned long long)s.blocks.size(),
                 (unsigned long long)s.unknown_frees, (unsigned long long)s.reused, (unsigned long long)s.failures);
    for (unsigned b = 0; b < 64; ++b)
        if (s.bucket_count[b])
            std::fprintf(stderr, "[rt] heap-trace:   size %llu..%llu: %llu live blocks, %llu bytes\n",
                         (unsigned long long)(std::uint64_t(1) << b),
                         (unsigned long long)((std::uint64_t(2) << b) - 1), (unsigned long long)s.bucket_count[b],
                         (unsigned long long)s.bucket_bytes[b]);
    std::vector<std::pair<std::uint64_t, Site>> top(s.sites.begin(), s.sites.end());
    const std::size_t n = std::min<std::size_t>(20, top.size());
    std::partial_sort(top.begin(), top.begin() + n, top.end(),
                      [](const auto& a, const auto& b) { return a.second.live_bytes > b.second.live_bytes; });
    for (std::size_t k = 0; k < n; ++k) {
        const Site& t = top[k].second;
        std::fprintf(stderr,
                     "[rt] heap-trace:   #%zu title+0x%x (from title+0x%x): live %llu bytes in %llu blocks; %llu "
                     "allocations (%llu bytes, %llu..%llu each), %llu frees\n",
                     k + 1, unsigned(top[k].first >> 32), unsigned(top[k].first & 0xffffffffu),
                     (unsigned long long)t.live_bytes, (unsigned long long)t.live_count,
                     (unsigned long long)t.allocs, (unsigned long long)t.total_bytes,
                     (unsigned long long)(t.allocs ? t.min_size : 0), (unsigned long long)t.max_size,
                     (unsigned long long)t.frees);
    }
}

inline void remove_locked(State& s, std::uint32_t offset, bool count_free) {
    auto it = s.blocks.find(offset);
    if (it == s.blocks.end()) {
        if (count_free) ++s.unknown_frees;
        return;
    }
    const Block b = it->second;
    s.blocks.erase(it);
    s.live -= b.size;
    const unsigned k = bucket_of(b.size);
    s.bucket_bytes[k] -= b.size;
    --s.bucket_count[k];
    Site& t = s.sites[b.site];
    t.live_bytes -= b.size;
    --t.live_count;
    if (count_free) ++t.frees;
}

// Site 0x193e248: a GPU resource's memory, sized at 0x193e1cd by 0xabfad0 (the title's GetResourceAllocationInfo
// wrapper: device slot 25) from the D3D12_RESOURCE_DESC at its [rsp+0x90], the size at [rsp+0x70] (that frame is
// `frame` slots up the stack). Logs that desc, the title's size and the console XG size of the same desc (0 when not
// described), the first 64 then powers of two.
inline void resource_memory(std::uint64_t size, const std::uint64_t* stack, unsigned frame) {
    static std::atomic<unsigned> shown{0};
    const unsigned n = shown.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n > 64 && (n & (n - 1))) return;
    const auto base = reinterpret_cast<std::uint64_t>(reinterpret_cast<NT_TIB*>(NtCurrentTeb())->StackBase);
    const std::uint64_t* f = stack + frame;
    if (reinterpret_cast<std::uint64_t>(f + 0x90 / 8 + 7) > base) return;
    D3D12_RESOURCE_DESC d{};
    std::memcpy(&d, f + 0x90 / 8, sizeof d);
    const std::uint64_t asked = f[0x70 / 8];
    std::uint64_t xg_alignment = 0;
    const bool plausible = d.Dimension >= D3D12_RESOURCE_DIMENSION_BUFFER &&
                           d.Dimension <= D3D12_RESOURCE_DIMENSION_TEXTURE3D && d.Width && d.Width <= (1ull << 34);
    const std::uint64_t console = plausible ? rt::xg::console_texture_size(d, &xg_alignment) : 0;
    std::fprintf(stderr, "[rt] heap-trace: resource memory #%u: %llu bytes (title's size %llu) for dimension %d "
                         "%llux%ux%u mips %u format %u layout 0x%x flags 0x%x; console XG size %llu\n",
                 n, (unsigned long long)size, (unsigned long long)asked, int(d.Dimension),
                 (unsigned long long)d.Width, d.Height, unsigned(d.DepthOrArraySize), unsigned(d.MipLevels),
                 unsigned(d.Format), unsigned(d.Layout), unsigned(d.Flags), (unsigned long long)console);
}

// 0x10ca6d0 returned `result` for (manager args[0], size args[1], alignment args[2]).
inline std::uint64_t on_alloc(std::uint64_t result, const std::uint64_t* args, std::uint64_t ret,
                              const std::uint64_t* stack) {
    if (args[0] != kManager) return result;
    State& s = state();
    const std::uint64_t size = args[1];
    unsigned frame = 0;
    const std::uint64_t site = site_of(ret, stack, &frame);
    if ((site >> 32) == 0x193e248) resource_memory(size, stack, frame);
    const std::uint64_t now = GetTickCount64();
    AcquireSRWLockExclusive(&s.lock);
    ++s.allocs;
    if (static_cast<std::uint32_t>(result) == 0xffffffffu) {
        const std::uint64_t failure = ++s.failures;
        if (failure <= 4) {
            std::fprintf(stderr, "[rt] heap-trace: allocation FAILED #%llu: %llu bytes (alignment %llu) at title+0x%x "
                                 "(from title+0x%x)\n",
                         (unsigned long long)failure, (unsigned long long)size, (unsigned long long)args[2],
                         unsigned(site >> 32), unsigned(site & 0xffffffffu));
            summary_locked(s, "failure");
            s.last_summary = now;
        }
    } else {
        const auto offset = static_cast<std::uint32_t>(result);
        if (s.blocks.count(offset)) {
            ++s.reused;
            remove_locked(s, offset, false);
        }
        s.blocks.emplace(offset, Block{size, site});
        s.live += size;
        s.peak = std::max(s.peak, s.live);
        const unsigned k = bucket_of(size);
        s.bucket_bytes[k] += size;
        ++s.bucket_count[k];
        Site& t = s.sites[site];
        t.live_bytes += size;
        ++t.live_count;
        ++t.allocs;
        t.total_bytes += size;
        t.min_size = std::min(t.min_size, size);
        t.max_size = std::max(t.max_size, size);
    }
    if (now - s.last_summary >= 5000) {
        s.last_summary = now;
        summary_locked(s, "periodic");
    }
    ReleaseSRWLockExclusive(&s.lock);
    return result;
}

// 0x53ea050 (manager rcx, offset rdx); regs as make_observe_thunk passes them (regs[4] rdx, regs[5] rcx).
inline void on_free(const std::uint64_t* regs, std::uint64_t) {
    if (regs[5] != kManager) return;
    State& s = state();
    AcquireSRWLockExclusive(&s.lock);
    ++s.frees;
    remove_locked(s, static_cast<std::uint32_t>(regs[4]), true);
    ReleaseSRWLockExclusive(&s.lock);
}

}  // namespace rt::heap_trace
