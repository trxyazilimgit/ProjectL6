#pragma once
// Diagnostic (PROJECTL6_PAGE_TRACE=1, default off; retail build A only): observe-only tracing of the title's GPU page
// manager, for the crash at title+0xf2cae9 (Series runs 17 and 21): the deferred page-op processor at RVA 0xf2c460
// unmaps a page whose table entry is already empty (the lookup at 0x221ba60 returns 0xffffffff), links that -1 into
// its free list and reads a reserved page. The trace answers whether a page is unmapped twice or without a map, and
// what came before it.
//
// Hooked by redirecting the image's direct calls (code_hooks.h, as the bink probe): each thunk records, then runs
// the original with the caller's arguments and returns its result unchanged. Nothing else in title memory is written.
//   0xf2c460 (one caller, 0xe8900; rcx = the op queue: u32 ops [rcx]..[rcx+8], kind bits 29-31, page bits 8-28,
//            count low byte + 1): every queued op is recorded.
//   0x55aa6a0 map (page ecx, physical index edx; three callers inside 0xf2c460).
//   0x221ba60 lookup-and-clear for an unmap (page ecx; returns the physical index or 0xffffffff when the entry was
//            already empty; three callers inside 0xf2c460).
// Also recorded, from the runtime: d3d12_xs queue slot 31 ops (queue_gpu_page_mappings), DStorage page-array
// deliveries and partial decompressions, and the title's skipped int3 asserts (the chunk-read asserts
// 0x4ffd868 / 0x4ffd879).
// Volume is bounded: a ring of the last 8192 records, dumped (the last 512) on a crash; each failed unmap (the first
// 32) is printed with the ring's earlier records of the same page; a summary every 30 s.

#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace rt::page_trace {

enum Kind : std::uint32_t {
    queue_op = 1,    // a: queue word, b: op kind, c: first page, d: page count
    map = 2,         // a: page, b: physical index, c: caller
    unmap = 3,       // a: page, b: physical index returned, c: caller
    unmap_fail = 4,  // a: page, c: caller (the lookup returned 0xffffffff)
    xs31 = 5,        // a: va, b: op kind, c: pool page, d: pages
    dstorage = 6,    // a: first physical page number, b: offset, c: bytes, d: request options
    partial = 7,     // a: decoded bytes, b: destination bytes, c: 0 zlib / 1 BCPack
    int3 = 8,        // a: title RVA, b: rdi, c: r13, d: r14
    process = 9,     // a: queue, b: ops in it, c: caller
    enqueue = 10,    // a: first page, b: op kind, c: pages, d: caller (the wrapper at 0xf7c20's caller)
    refadj = 11,     // a: first page, b: pages, c: caller (0xf7c90: the entries' low-15-bit counts dropped by one)
    chunk = 12,      // a: offset, b: length, c: chunk start, d: chunk size | flags << 40 (a read 0x4ffd520 asserts on)
};

struct Record {
    std::uint64_t ms;
    std::uint32_t kind;
    std::uint32_t thread;
    std::uint64_t a, b, c, d;
};

inline constexpr std::uint32_t kRing = 8192;
inline Record ring[kRing];
inline std::atomic<std::uint64_t> next{0};
inline std::atomic<std::uint64_t> counts[13];
inline std::atomic<std::uint64_t> last_summary{0};
inline constexpr std::uint64_t kImage = 0x140000000ull;

inline bool enabled() {
    static const bool on = [] {
        char v[4] = {};
        return pl6_env::GetA("PROJECTL6_PAGE_TRACE", v, sizeof v) && v[0] == '1';
    }();
    return on;
}

inline const char* kind_name(std::uint32_t k) {
    static const char* names[] = {"?",        "queue-op", "map",     "unmap",   "UNMAP-FAIL", "xs31",
                                  "dstorage", "partial",  "int3",    "process", "enqueue",    "refadj",
                                  "BAD-CHUNK-READ"};
    return k < 13 ? names[k] : "?";
}

inline void print(const Record& r) {
    const auto rva = [](std::uint64_t v) { return v >= kImage && v < kImage + 0x10000000ull ? v - kImage : v; };
    switch (r.kind) {
    case queue_op:
        std::fprintf(stderr, "[rt] page-trace:   %llu ms t%u queue-op word 0x%08llx kind %llu page 0x%llx count %llu\n",
                     (unsigned long long)r.ms, r.thread, (unsigned long long)r.a, (unsigned long long)r.b,
                     (unsigned long long)r.c, (unsigned long long)r.d);
        break;
    case map: case unmap: case unmap_fail:
        std::fprintf(stderr, "[rt] page-trace:   %llu ms t%u %s page 0x%llx phys 0x%llx caller title+0x%llx\n",
                     (unsigned long long)r.ms, r.thread, kind_name(r.kind), (unsigned long long)r.a,
                     (unsigned long long)r.b, (unsigned long long)rva(r.c));
        break;
    case int3: case process:
        std::fprintf(stderr, "[rt] page-trace:   %llu ms t%u %s 0x%llx 0x%llx 0x%llx 0x%llx\n", (unsigned long long)r.ms,
                     r.thread, kind_name(r.kind), (unsigned long long)rva(r.a), (unsigned long long)r.b,
                     (unsigned long long)rva(r.c), (unsigned long long)r.d);
        break;
    default:
        std::fprintf(stderr, "[rt] page-trace:   %llu ms t%u %s 0x%llx 0x%llx 0x%llx 0x%llx\n", (unsigned long long)r.ms,
                     r.thread, kind_name(r.kind), (unsigned long long)r.a, (unsigned long long)r.b,
                     (unsigned long long)r.c, (unsigned long long)r.d);
    }
}

inline void summary(std::uint64_t now) {
    std::fprintf(stderr,
                 "[rt] page-trace: summary at %llu ms: %llu processes, %llu queue ops, %llu maps, %llu unmaps, "
                 "%llu FAILED unmaps, %llu slot-31 ops, %llu dstorage deliveries, %llu partial, %llu int3, "
                 "%llu enqueues, %llu refcount drops\n",
                 (unsigned long long)now, (unsigned long long)counts[process].load(),
                 (unsigned long long)counts[queue_op].load(), (unsigned long long)counts[map].load(),
                 (unsigned long long)counts[unmap].load(), (unsigned long long)counts[unmap_fail].load(),
                 (unsigned long long)counts[xs31].load(), (unsigned long long)counts[dstorage].load(),
                 (unsigned long long)counts[partial].load(), (unsigned long long)counts[int3].load(),
                 (unsigned long long)counts[enqueue].load(), (unsigned long long)counts[refadj].load());
}

inline void note(std::uint32_t kind, std::uint64_t a, std::uint64_t b = 0, std::uint64_t c = 0, std::uint64_t d = 0) {
    if (!enabled()) return;
    const std::uint64_t now = GetTickCount64();
    const std::uint64_t i = next.fetch_add(1, std::memory_order_relaxed);
    ring[i % kRing] = {now, kind, GetCurrentThreadId(), a, b, c, d};
    if (kind < 13) counts[kind].fetch_add(1, std::memory_order_relaxed);
    std::uint64_t last = last_summary.load(std::memory_order_relaxed);
    if (now - last >= 30000 && last_summary.compare_exchange_strong(last, now)) summary(now);
}

// The last operation of each GPU page ever touched (the ring keeps only the last 8192 records): five packed words
// per page, (ms << 32) | (kind << 28) | caller RVA (28 bits), 0 for none. 2^21 pages (the table's index width), one
// 80 MiB allocation made at the first use; only touched pages take memory.
enum Slot : unsigned { s_enq_map, s_enq_unmap, s_map, s_unmap, s_ref, kSlots };
inline constexpr std::uint32_t kPages = 1u << 21;
inline std::atomic<std::uint64_t*> table{nullptr};
inline std::uint64_t* page_table() {
    std::uint64_t* t = table.load(std::memory_order_acquire);
    if (t) return t;
    auto* fresh = static_cast<std::uint64_t*>(
        VirtualAlloc(nullptr, std::size_t(kPages) * kSlots * 8, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!fresh) return nullptr;
    std::uint64_t* expected = nullptr;
    if (!table.compare_exchange_strong(expected, fresh)) {
        VirtualFree(fresh, 0, MEM_RELEASE);
        return expected;
    }
    return fresh;
}
inline std::uint64_t rva28(std::uint64_t a) {
    return a >= kImage && a < kImage + 0x10000000ull ? a - kImage : 0xfffffff;
}
inline void touch(std::uint64_t page, Slot slot, std::uint32_t kind, std::uint64_t caller) {
    if (page >= kPages) return;
    if (std::uint64_t* t = page_table())
        t[page * kSlots + slot] = (GetTickCount64() & 0xffffffffull) << 32 | std::uint64_t(kind & 0xf) << 28 |
                                  rva28(caller);
}
inline std::uint64_t slot_of(std::uint64_t page, Slot slot) {
    std::uint64_t* t = page < kPages ? table.load(std::memory_order_acquire) : nullptr;
    return t ? t[page * kSlots + slot] : 0;
}
inline void print_page(std::uint64_t page) {
    static const char* names[] = {"enqueued map (kind 0-2)", "enqueued unmap (kind 3-5)", "map", "unmap",
                                  "refcount drop"};
    for (unsigned k = 0; k < kSlots; ++k) {
        const std::uint64_t v = slot_of(page, Slot(k));
        if (!v)
            std::fprintf(stderr, "[rt] page-trace:   page 0x%llx last %s: never\n", (unsigned long long)page, names[k]);
        else
            std::fprintf(stderr, "[rt] page-trace:   page 0x%llx last %s: %llu ms kind %llu caller title+0x%llx\n",
                         (unsigned long long)page, names[k], (unsigned long long)(v >> 32),
                         (unsigned long long)((v >> 28) & 0xf), (unsigned long long)(v & 0xfffffff));
    }
}
// Image return addresses on the stack above an observe thunk's saved registers (regs[7] is the caller).
inline void print_stack(const std::uint64_t* regs) {
    std::fprintf(stderr, "[rt] page-trace:   stack:");
    int shown = 0;
    for (int k = 7; k < 7 + 96 && shown < 12; ++k) {
        std::uint64_t w = 0;
        SIZE_T got = 0;
        if (!ReadProcessMemory(GetCurrentProcess(), regs + k, &w, 8, &got)) break;
        if (w > kImage + 0x1000 && w < kImage + 0x6000000ull) {
            std::fprintf(stderr, " title+0x%llx", (unsigned long long)(w - kImage));
            ++shown;
        }
    }
    std::fprintf(stderr, "\n");
}

// The ring's records of `page` before index `upto` (queue ops covering it, maps, unmaps, failures), oldest first.
inline void history(std::uint64_t page, std::uint64_t upto) {
    const std::uint64_t first = upto > kRing ? upto - kRing : 0;
    int shown = 0;
    for (std::uint64_t i = first; i < upto && shown < 48; ++i) {
        const Record& r = ring[i % kRing];
        const bool hit = ((r.kind == map || r.kind == unmap || r.kind == unmap_fail) && r.a == page) ||
                         (r.kind == queue_op && page >= r.c && page < r.c + r.d);
        if (!hit) continue;
        print(r);
        ++shown;
    }
    if (!shown) std::fprintf(stderr, "[rt] page-trace:   (no earlier record of the page in the ring)\n");
}

inline void failed_unmap(std::uint64_t page, std::uint64_t caller) {
    note(unmap_fail, page, 0xffffffffu, caller);
    static std::atomic<unsigned> n{0};
    const unsigned k = n.fetch_add(1, std::memory_order_relaxed) + 1;
    if (k > 32 && (k & (k - 1)) != 0) return;
    std::fprintf(stderr, "[rt] page-trace: FAILED unmap #%u: page 0x%llx's entry was already empty (caller title+0x%llx); "
                 "its history:\n", k, (unsigned long long)page, (unsigned long long)(caller - kImage));
    const std::uint64_t upto = next.load(std::memory_order_relaxed) - 1;
    history(page, upto);
    print_page(page);
    // The latest int3 asserts and partial decompressions before it, for the time correlation.
    int int3s = 0, partials = 0;
    const std::uint64_t low = upto > kRing ? upto - kRing : 0;
    for (std::uint64_t i = upto; i-- > low && (int3s < 4 || partials < 4);) {
        const Record& r = ring[i % kRing];
        if (r.kind == int3 && int3s < 4) { print(r); ++int3s; }
        if (r.kind == partial && partials < 4) { print(r); ++partials; }
    }
}

inline void dump_on_crash() {
    if (!enabled()) return;
    const std::uint64_t end = next.load(std::memory_order_relaxed);
    const std::uint64_t n = end < 512 ? end : 512;
    summary(GetTickCount64());
    std::fprintf(stderr, "[rt] page-trace: the last %llu of %llu records (oldest first):\n", (unsigned long long)n,
                 (unsigned long long)end);
    for (std::uint64_t i = end - n; i < end; ++i) print(ring[i % kRing]);
    std::fflush(stderr);
}

// The thunk targets (called with the saved registers / the original's result).
// regs: r11, r10, r9, r8, rdx, rcx, rax as the pre-thunk pushed them.
inline void on_process(const std::uint64_t* regs, std::uint64_t ret) {
    const std::uint64_t q = regs[5];
    std::uint64_t begin = 0, end = 0;
    SIZE_T got = 0;
    if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(q), &begin, 8, &got) ||
        !ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(q + 8), &end, 8, &got))
        return;
    const std::uint64_t ops = end > begin ? (end - begin) / 4 : 0;
    if (!ops) return;  // the processor returns at once
    note(process, q, ops, ret);
    for (std::uint64_t i = 0; i < ops && i < 4096; ++i) {
        std::uint32_t w = 0;
        if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(begin + 4 * i), &w, 4, &got)) break;
        note(queue_op, w, w >> 29, (w >> 8) & 0x1fffff, (w & 0xff) + 1);
    }
}
inline void on_map(const std::uint64_t* regs, std::uint64_t ret) {
    note(map, std::uint32_t(regs[5]), std::uint32_t(regs[4]), ret);
    touch(std::uint32_t(regs[5]), s_map, 0, ret);
}
inline std::uint32_t on_lookup(std::uint32_t result, std::uint64_t page, std::uint64_t ret) {
    if (result == 0xffffffffu) failed_unmap(std::uint32_t(page), ret);
    else note(unmap, std::uint32_t(page), result, ret);
    touch(std::uint32_t(page), s_unmap, result == 0xffffffffu ? 1 : 0, ret);
    return result;
}
// The GPU range's base, for va -> page (the global the enqueue wrapper at 0xf7c20 compares against).
inline std::uint64_t gpu_base() {
    std::uint64_t b = 0;
    SIZE_T got = 0;
    ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(kImage + 0x9e1dac0), &b, 8, &got);
    return b;
}
// 0xf7c20(queue, kind, va, bytes): the only way ops reach the queue (six callers; kind 5 only from 0x4f8ef15).
// An unmap-kind op (3-5) of a page whose last enqueued op was not a map is printed with its stack (first 32).
inline void on_enqueue(const std::uint64_t* regs, std::uint64_t ret) {
    const std::uint32_t kind = std::uint32_t(regs[4]);
    const std::uint64_t va = regs[3], bytes = regs[2], base = gpu_base();
    if (va < base) return;
    const std::uint64_t first = (va - base) >> 16, pages = bytes >> 16;
    note(enqueue, first, kind, pages, ret);
    const bool unmap_kind = kind >= 3;
    std::uint64_t bad = ~0ull;
    for (std::uint64_t p = first; p < first + pages && p < first + 4096; ++p) {
        if (unmap_kind && bad == ~0ull) {
            const std::uint64_t m = slot_of(p, s_enq_map), u = slot_of(p, s_enq_unmap);
            if (!m || (u && (u >> 32) >= (m >> 32))) bad = p;
        }
        touch(p, unmap_kind ? s_enq_unmap : s_enq_map, kind, ret);
    }
    if (bad == ~0ull) return;
    static std::atomic<unsigned> n{0};
    const unsigned k = n.fetch_add(1, std::memory_order_relaxed) + 1;
    if (k > 32 && (k & (k - 1)) != 0) return;
    std::fprintf(stderr, "[rt] page-trace: SUSPECT enqueue #%u: kind %u of pages 0x%llx + %llu (va 0x%llx) from "
                 "title+0x%llx; page 0x%llx had no map enqueued since its last unmap (state before this op:)\n", k,
                 kind, (unsigned long long)first, (unsigned long long)pages, (unsigned long long)va,
                 (unsigned long long)(ret - kImage), (unsigned long long)bad);
    print_page(bad);
    print_stack(regs);
}
// 0xf7c90(page, pages): one caller (0x4f8ee94, the release path that then enqueues kind 3, 4 or 5).
// 0x4ffd520(table, reader, offset, destination, length): the chunked resource read whose int3s at
// 0x4ffd868 / 0x4ffd879 assert that a compressed chunk is read whole from its start. The title's own lookup is
// repeated here (entries [table+0x20], count [table+0x28]; an entry's bits 30+ are its start in 4 KiB units, bits
// 26-29 its compression) and a read that would assert is printed (first 32, then powers of two) with the chunks
// around it and the title stack, so the resource and the DStorage request after it can be matched.
// The chunk of the table at `table` that a read of `length` bytes at `offset` would assert on (0x4ffd520 walks the
// chunks the read covers: a compressed one must be read whole from its start, 0x4ffd868 / 0x4ffd879); false when
// none would. Entries [table+0x20], count [table+0x28]; an entry's bits 30-51 are its start in 4 KiB units (bits
// 52+ hold padding), bits 26-29 its compression.
struct BadChunk {
    std::uint64_t entries = 0, pos = 0, rest = 0, start = 0, size = 0, flags = 0;
    std::uint32_t index = 0, count = 0;
};
inline bool find_bad_chunk(std::uint64_t table, std::uint64_t offset, std::uint64_t length, BadChunk& b) {
    SIZE_T got = 0;
    const HANDLE self = GetCurrentProcess();
    b = BadChunk{};
    if (!ReadProcessMemory(self, reinterpret_cast<const void*>(table + 0x20), &b.entries, 8, &got) ||
        !ReadProcessMemory(self, reinterpret_cast<const void*>(table + 0x28), &b.count, 4, &got) || !b.entries ||
        b.count < 2 || b.count > (1u << 20))
        return false;
    const auto entry = [&](std::uint32_t i) {
        std::uint64_t e = 0;
        ReadProcessMemory(self, reinterpret_cast<const void*>(b.entries + 8ull * i), &e, 8, &got);
        return e;
    };
    const auto page = [](std::uint64_t v) { return (v >> 30) & 0x3fffff; };
    std::uint64_t pos = offset, rest = length;
    for (int steps = 0; rest && steps < 4096; ++steps) {
        std::uint32_t lo = 0, hi = b.count - 1;
        while (hi - lo > 1) {
            const std::uint32_t mid = (lo + hi) / 2;
            if (page(entry(mid)) << 12 <= pos) lo = mid;
            else hi = mid;
        }
        const std::uint64_t e = entry(lo), start = page(e) << 12, size = (page(entry(lo + 1)) - page(e)) << 12;
        const std::uint64_t flags = (e >> 26) & 0xf;
        if (!size || pos < start) return false;
        if (flags && (pos != start || rest < size)) {
            b.pos = pos, b.rest = rest, b.start = start, b.size = size, b.flags = flags, b.index = lo;
            return true;
        }
        const std::uint64_t take = std::min(rest, start + size - pos);
        pos += take;
        rest -= take;
    }
    return false;
}
// Bad reads are printed one by one up to 40, then at powers of two.
inline bool print_bad(std::atomic<unsigned>& n, unsigned& k) {
    k = n.fetch_add(1, std::memory_order_relaxed) + 1;
    return k <= 40 || (k & (k - 1)) == 0;
}
inline void on_chunk_read(const std::uint64_t* regs, std::uint64_t ret) {
    const std::uint64_t table = regs[5], offset = regs[3];
    std::uint64_t length = 0;
    SIZE_T got = 0;
    const HANDLE self = GetCurrentProcess();
    BadChunk bad;
    if (!ReadProcessMemory(self, regs + 12, &length, 8, &got) || !find_bad_chunk(table, offset, length, bad)) return;
    const std::uint64_t entries = bad.entries, start = bad.start, size = bad.size, flags = bad.flags;
    const std::uint32_t lo = bad.index, count = bad.count;
    const auto entry = [&](std::uint32_t i) {
        std::uint64_t e = 0;
        ReadProcessMemory(self, reinterpret_cast<const void*>(entries + 8ull * i), &e, 8, &got);
        return e;
    };
    const auto page = [](std::uint64_t v) { return (v >> 30) & 0x3fffff; };
    note(chunk, offset, length, start, size | flags << 40);
    static std::atomic<unsigned> n{0};
    unsigned k = 0;
    if (!print_bad(n, k)) return;
    std::fprintf(stderr, "[rt] page-trace: BAD chunk read #%u: 0x%llx bytes at 0x%llx (0x%llx left at 0x%llx), but "
                 "chunk %u of %u is compressed (flags %llu) at 0x%llx + 0x%llx; table 0x%llx reader 0x%llx destination 0x%llx caller title+0x%llx\n",
                 k, (unsigned long long)length, (unsigned long long)offset, (unsigned long long)bad.rest,
                 (unsigned long long)bad.pos, lo, count, (unsigned long long)flags,
                 (unsigned long long)start, (unsigned long long)size, (unsigned long long)table,
                 (unsigned long long)regs[4], (unsigned long long)regs[2], (unsigned long long)(ret - kImage));
    for (std::uint32_t i = lo > 2 ? lo - 2 : 0; i < count && i <= lo + 3; ++i) {
        const std::uint64_t v = entry(i);
        std::fprintf(stderr, "[rt] page-trace:   chunk %u: entry 0x%016llx start 0x%llx flags %llu%s\n", i,
                     (unsigned long long)v, (unsigned long long)(page(v) << 12),
                     (unsigned long long)((v >> 26) & 0xf), i == lo ? "  <- this read" : "");
    }
    std::uint64_t head[2] = {};
    ReadProcessMemory(self, reinterpret_cast<const void*>(table), head, sizeof head, &got);
    std::fprintf(stderr, "[rt] page-trace:   table [0] 0x%llx (the read request's source) [8] 0x%llx (its size)\n",
                 (unsigned long long)head[0], (unsigned long long)head[1]);
    print_stack(regs);
}
// 0x1941b0(table, offset, destination, arg4, length): the resource read in front of 0x4ffd520 (via a vtable call).
// Two callers in the resource loader read a resource's segments: 0x43c4b41 (length: a page count from the streaming
// module, & 0xfff0000) and 0x43c4bd8 (length = the resource header's u16 page count at [r15 + 0x20 + 2 * idx], idx =
// (desc[4] & 7) - (handle >> 61) + (desc[0] < 0x10000000), desc = 0x9c3e1d0 + 0x38 * ([r12] & 0xfff)). A read the
// chunk table would refuse (on_chunk_read's rule) prints the header's page counts and the module entry, so the
// word that holds the chunk's real size shows which index the console would have used. Full-register thunk
// (make_observe_full_thunk): regs[0] r15, regs[3] r12, regs[12] rdx, regs[13] rcx, regs[15] return, regs[20] length.
inline void on_resource_read(const std::uint64_t* regs, std::uint64_t ret) {
    const std::uint64_t r15 = regs[0], r12 = regs[3], table = regs[13], offset = regs[12];
    const std::uint64_t length = regs[20];
    const std::uint64_t caller = ret - kImage;
    if (caller != 0x43c4bdd && caller != 0x43c4b46) return;
    BadChunk bad;
    if (!find_bad_chunk(table, offset, length, bad)) return;
    const std::uint64_t start = bad.start, size = bad.size, flags = bad.flags;
    const std::uint32_t lo = bad.index;
    SIZE_T got = 0;
    const HANDLE self = GetCurrentProcess();
    static std::atomic<unsigned> n{0};
    unsigned k = 0;
    if (!print_bad(n, k)) return;
    std::uint32_t head[2] = {};
    std::uint16_t words[12] = {};  // [r15 + 0x18 .. 0x2f]
    std::uint32_t module = 0;
    std::uint32_t desc[14] = {};
    ReadProcessMemory(self, reinterpret_cast<const void*>(r15), head, sizeof head, &got);
    ReadProcessMemory(self, reinterpret_cast<const void*>(r15 + 0x18), words, sizeof words, &got);
    ReadProcessMemory(self, reinterpret_cast<const void*>(r12), &module, 4, &got);
    ReadProcessMemory(self, reinterpret_cast<const void*>(kImage + 0x9c3e1d0 + 0x38ull * (module & 0xfff)), desc,
                      sizeof desc, &got);
    std::fprintf(stderr, "[rt] page-trace: BAD resource read #%u from title+0x%llx: 0x%llx bytes at 0x%llx (0x%llx "
                 "left at 0x%llx), chunk %u is 0x%llx bytes at 0x%llx (flags %llu)\n", k, (unsigned long long)caller,
                 (unsigned long long)length, (unsigned long long)offset, (unsigned long long)bad.rest,
                 (unsigned long long)bad.pos, lo, (unsigned long long)size,
                 (unsigned long long)start, (unsigned long long)flags);
    std::fprintf(stderr, "[rt] page-trace:   header r15 0x%llx: [0] 0x%08x [4] 0x%08x pages +18..+2e:", (unsigned long long)r15,
                 head[0], head[1]);
    for (int i = 0; i < 12; ++i) std::fprintf(stderr, " %u", words[i]);
    std::fprintf(stderr, "\n[rt] page-trace:   module [r12] 0x%08x -> desc #%u:", module, module & 0xfff);
    for (int i = 0; i < 14; ++i) std::fprintf(stderr, " %08x", desc[i]);
    std::fprintf(stderr, "\n");
    print_stack(regs + 8);
}
inline void on_refadj(const std::uint64_t* regs, std::uint64_t ret) {
    const std::uint64_t first = std::uint32_t(regs[5]), pages = std::uint32_t(regs[4]);
    note(refadj, first, pages, ret);
    for (std::uint64_t p = first; p < first + pages && p < first + 4096; ++p) touch(p, s_ref, 0, ret);
}

// 0x4fd2940(address, resource): a page-table entry's GPU address (the 16-byte entries of the table 0x43c4e6d walks
// before its kind-5 releases): the resource's GetGPUVirtualAddress (vtable +0x58) when it has one, else `address`,
// then moved from the CPU range [0x149e1dad0, + size 0x149e1dac8) into the GPU window at 0x149e1dac0. A result
// outside the window is printed (first 64, then every power of two) with where it came from: Series runs 34-35 free
// pages there that were never mapped (int3 0xf7c5c, FAILED unmaps).
inline std::uint64_t on_translate(std::uint64_t result, const std::uint64_t* args, std::uint64_t caller,
                                  const std::uint64_t*) {
    auto global = [](std::uint64_t rva) {
        std::uint64_t v = 0;
        SIZE_T got = 0;
        ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(kImage + rva), &v, 8, &got);
        return v;
    };
    const std::uint64_t gpu = global(0x9e1dac0), size = global(0x9e1dac8), cpu = global(0x9e1dad0);
    if (result >= gpu && result < gpu + size) return result;
    static std::atomic<unsigned> n{0};
    const unsigned k = n.fetch_add(1, std::memory_order_relaxed) + 1;
    if (k > 64 && (k & (k - 1)) != 0) return result;
    const std::uint64_t fallback = args[0], object = args[1];
    std::uint64_t vtable = 0, raw = 0;
    char module[MAX_PATH] = "?";
    unsigned dimension = 0, format = 0, height = 0, depth = 0;
    std::uint64_t width = 0;
    if (object) {
        SIZE_T got = 0;
        ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(object), &vtable, 8, &got);
        HMODULE owner = nullptr;
        if (vtable && GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                             GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                         reinterpret_cast<LPCSTR>(vtable), &owner)) {
            char path[MAX_PATH] = {};
            GetModuleFileNameA(owner, path, MAX_PATH);
            const char* slash = std::strrchr(path, '\\');
            std::snprintf(module, sizeof module, "%s+0x%llx", slash ? slash + 1 : path,
                          (unsigned long long)(vtable - reinterpret_cast<std::uint64_t>(owner)));
            if (owner == GetModuleHandleA(nullptr)) {  // one of our resources: its GPU VA and desc
                const auto* slots = reinterpret_cast<void* const*>(vtable);
                raw = reinterpret_cast<std::uint64_t (*)(std::uint64_t)>(slots[11])(object);
                alignas(8) std::uint8_t desc[64] = {};
                reinterpret_cast<void* (*)(std::uint64_t, void*)>(slots[10])(object, desc);
                // D3D12_RESOURCE_DESC: Dimension +0, Alignment +8, Width +16, Height +24, DepthOrArraySize +28,
                // MipLevels +30, Format +32.
                std::memcpy(&dimension, desc, 4);
                std::memcpy(&width, desc + 16, 8);
                std::memcpy(&height, desc + 24, 4);
                std::uint16_t d16 = 0;
                std::memcpy(&d16, desc + 28, 2);
                depth = d16;
                std::memcpy(&format, desc + 32, 4);
            }
        }
    }
    std::fprintf(stderr, "[rt] page-trace: address #%u outside the GPU window: 0x%llx from title+0x%llx; entry address "
                 "0x%llx, resource 0x%llx (vtable %s, GPU VA 0x%llx, dimension %u %llux%ux%u format %u); window 0x%llx + "
                 "0x%llx, CPU range 0x%llx%s", k, (unsigned long long)result, (unsigned long long)(caller - kImage),
                 (unsigned long long)fallback, (unsigned long long)object, module, (unsigned long long)raw, dimension,
                 (unsigned long long)width, height, depth, format, (unsigned long long)gpu, (unsigned long long)size,
                 (unsigned long long)cpu, "\n");
    return result;
}

}  // namespace rt::page_trace
