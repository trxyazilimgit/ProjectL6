// PROJECTL6_TEXTURE_WB_DIAG (default off; =1 on): which GPU-written textures at the title's addresses the title's CPU reads.
//
// On the console a texture's memory is the title's: what the GPU renders, clears, copies or stores into a render
// target / depth / UAV texture is in the title's pages afterwards, and CPU code may read it (a 1x1 luminance target, a
// readback of a small table, an occlusion or visibility result). The PC texture is a Vulkan image the title's pages
// never see, so such a read finds whatever the pages held before (zero, or the texels the title loaded from disk).
// This diagnostic finds those reads before a write-back (PROJECTL6_TEXTURE_WRITEBACK) is written for them:
//   - every title texture with the RT / depth / UAV flags is registered (d3d12_xs title_texture_hook), with its
//     address, size, format and layout word;
//   - the command lists note each write they record into one: draw (render target or depth), clear (RTV / DSV / UAV),
//     copy and resolve destinations, with the pipeline of a draw (compute UAV stores through tables are not seen: a
//     UAV texture with no other writer is reported as "UAV, writer not tracked");
//   - once a small one (PROJECTL6_TEXTURE_WB_GUARD_KB, default 64 KiB) has been written, its first 4 KiB page gets a
//     one-shot PAGE_GUARD; the first CPU access raises STATUS_GUARD_PAGE_VIOLATION, the handler records the address,
//     the instruction, the access kind and the title return addresses on the stack, and execution continues (the
//     system has already cleared the guard). An access from the runtime's own code (a page comparison, a census read)
//     re-arms the page at the next report; one from the title is logged with the texture and its last writer.
//   - every 10 s (from the present): the counts, and the new title reads, at most 64 logged in full.
// A guarded page is not imported into the title window while armed (the window refuses PAGE_GUARD pages): the
// diagnostic can change which buffer reads of a texture's pages succeed; it is a diagnostic, off by default.
#pragma once

#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

namespace pl6::texture_wb {

inline bool on() {
    static const bool v = [] {
        char b[4] = {};
        return pl6_env::GetA("PROJECTL6_TEXTURE_WB_DIAG", b, sizeof b) && b[0] == '1';
    }();
    return v;
}
inline std::uint64_t guard_bytes() {
    static const std::uint64_t v = [] {
        char b[16] = {};
        const DWORD n = pl6_env::GetA("PROJECTL6_TEXTURE_WB_GUARD_KB", b, sizeof b);
        const unsigned long long kb = n && n < sizeof b ? std::strtoull(b, nullptr, 10) : 64;
        return std::uint64_t(kb) << 10;
    }();
    return v;
}

enum Writer : std::uint8_t {
    kNone, kDrawTarget, kDrawDepth, kClearRtv, kClearDsv, kClearUav, kCopyRegion, kCopyResource, kResolve, kWriters
};
inline const char* writer_name(unsigned k) {
    static const char* const names[kWriters] = {"none", "draw (render target)", "draw (depth)", "ClearRenderTargetView",
                                                "ClearDepthStencilView", "ClearUnorderedAccessView", "CopyTextureRegion",
                                                "CopyResource", "ResolveSubresource"};
    return k < kWriters ? names[k] : "?";
}

struct Entry {
    std::atomic<std::uintptr_t> id{0};  // the ID3D12Resource pointer (0: free)
    std::uint64_t address = 0, bytes = 0;
    int format = 0;
    unsigned width = 0, height = 0, mips = 0, flags = 0, layout = 0;
    std::atomic<std::uint64_t> writes{0};
    std::atomic<std::uint8_t> last_kind{0};
    std::atomic<std::uintptr_t> last_pipeline{0};
    std::atomic<ULONGLONG> last_tick{0};
    std::atomic<std::uint8_t> guard{0};  // 0 not armed, 1 armed, 2 fired by the title, 3 fired by other code
    std::uint64_t title_reads = 0;       // under the mutex (report)
};

constexpr std::size_t kEntries = 4096, kSlots = 8192, kArmed = 1024, kRing = 256;
inline Entry g_entries[kEntries];
inline std::atomic<std::uint32_t> g_slot[kSlots];  // id hash -> entry index + 1 (0 empty, ~0u deleted)
inline std::atomic<unsigned> g_count{0};             // registered now
inline std::mutex g_mutex;                           // registration, arming and the report
inline std::atomic<std::uint64_t> g_armed[kArmed];   // guarded page addresses (0 free)

struct Event {
    std::uint64_t page = 0, address = 0, rip = 0, access = 0;
    std::uint64_t stack[6] = {};
    DWORD tid = 0;
    ULONGLONG tick = 0;
};
inline Event g_ring[kRing];
inline std::atomic<std::uint64_t> g_ring_head{0};  // events written
inline std::uint64_t g_ring_read = 0;              // under g_mutex
inline std::uint64_t g_aliases = 0;  // under g_mutex: textures created over a written GPU-writable one
inline std::atomic<std::uint64_t> g_unmatched{0};  // guard violations at pages not armed here (other users of guards)

constexpr std::uint64_t kTitleImage = 0x140000000ull;  // startup_trace's kImage: the title's fixed image base
inline bool in_title(std::uint64_t pc) { return pc >= kTitleImage + 0x1000 && pc < kTitleImage + 0x10000000; }

inline std::size_t slot_of(std::uintptr_t id) { return std::size_t((std::uint64_t(id) * 0x9E3779B97F4A7C15ull) >> 51); }

inline Entry* find(std::uintptr_t id) {
    if (!id) return nullptr;
    for (std::size_t k = 0, s = slot_of(id); k < kSlots; ++k, s = (s + 1) & (kSlots - 1)) {
        const std::uint32_t v = g_slot[s].load(std::memory_order_acquire);
        if (!v) return nullptr;
        if (v == ~0u) continue;
        Entry& e = g_entries[v - 1];
        if (e.id.load(std::memory_order_acquire) == id) return &e;
    }
    return nullptr;
}

// The hot path (command-list recording): one relaxed load when nothing is registered.
inline void note_write(std::uintptr_t id, Writer kind, std::uintptr_t pipeline = 0) {
    if (!id || !g_count.load(std::memory_order_relaxed)) return;
    Entry* e = find(id);
    if (!e) return;
    e->writes.fetch_add(1, std::memory_order_relaxed);
    e->last_kind.store(kind, std::memory_order_relaxed);
    e->last_pipeline.store(pipeline, std::memory_order_relaxed);
    e->last_tick.store(GetTickCount64(), std::memory_order_relaxed);
}

inline LONG CALLBACK guard_handler(EXCEPTION_POINTERS* x) {
    const EXCEPTION_RECORD* r = x->ExceptionRecord;
    if (r->ExceptionCode != STATUS_GUARD_PAGE_VIOLATION || r->NumberParameters < 2) return EXCEPTION_CONTINUE_SEARCH;
    const std::uint64_t address = r->ExceptionInformation[1], page = address & ~std::uint64_t(0xfff);
    bool ours = false;
    for (std::size_t k = 0; k < kArmed && !ours; ++k) {
        std::uint64_t want = page;
        ours = g_armed[k].load(std::memory_order_relaxed) == page && g_armed[k].compare_exchange_strong(want, 0);
    }
    if (!ours) {
        g_unmatched.fetch_add(1, std::memory_order_relaxed);
        return EXCEPTION_CONTINUE_SEARCH;
    }
    const std::uint64_t n = g_ring_head.load(std::memory_order_relaxed);
    Event& ev = g_ring[n % kRing];
    ev.page = page;
    ev.address = address;
    ev.rip = x->ContextRecord->Rip;
    ev.access = r->ExceptionInformation[0];
    ev.tid = GetCurrentThreadId();
    ev.tick = GetTickCount64();
    // Return addresses into the title on this thread's stack (a heuristic, not an unwind), bounded by the stack.
    const auto* tib = reinterpret_cast<const NT_TIB*>(NtCurrentTeb());
    const auto* sp = reinterpret_cast<const std::uint64_t*>(x->ContextRecord->Rsp);
    const auto* top = static_cast<const std::uint64_t*>(tib->StackBase);
    std::size_t found = 0;
    for (std::size_t k = 0; k < 256 && sp + k < top && found < 6; ++k)
        if (in_title(sp[k])) ev.stack[found++] = sp[k];
    for (; found < 6; ++found) ev.stack[found] = 0;
    g_ring_head.store(n + 1, std::memory_order_release);
    return EXCEPTION_CONTINUE_EXECUTION;  // the system cleared the guard: the access runs again and succeeds
}

// d3d12_xs title_texture_hook: a title texture. Only GPU-writable ones (RT / depth / UAV flags) are kept.
inline void note_texture(std::uintptr_t id, const void* address, std::uint64_t bytes, int format, unsigned width,
                         unsigned height, unsigned mips, unsigned flags, unsigned layout) {
    if (!on() || !id || !address) return;
    std::lock_guard lock(g_mutex);
    // Case (c): a texture created over the pages of a GPU-writable one that a recorded command wrote (an alias the
    // title re-creates there: on the console it sees those texels, here its upload reads the title's pages).
    {
        const std::uint64_t lo = reinterpret_cast<std::uint64_t>(address), hi = lo + std::max<std::uint64_t>(bytes, 1);
        for (const Entry& e : g_entries) {
            const std::uintptr_t other = e.id.load(std::memory_order_relaxed);
            if (!other || other == id || !e.writes.load(std::memory_order_relaxed) || e.address >= hi ||
                e.address + std::max<std::uint64_t>(e.bytes, 1) <= lo)
                continue;
            const std::uint64_t n = ++g_aliases;
            if (n <= 48 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TEXTURE_WB_DIAG: alias #%llu: texture 0x%llx %ux%u format %d layout 0x%x "
                             "flags 0x%x (%llu bytes) created over GPU-written texture 0x%llx %ux%u format %d (%llu writes, "
                             "last %s %llu ms before)\n",
                             static_cast<unsigned long long>(n), static_cast<unsigned long long>(lo), width, height, format,
                             layout, flags, static_cast<unsigned long long>(bytes),
                             static_cast<unsigned long long>(e.address), e.width, e.height, e.format,
                             static_cast<unsigned long long>(e.writes.load(std::memory_order_relaxed)),
                             writer_name(e.last_kind.load(std::memory_order_relaxed)),
                             static_cast<unsigned long long>(GetTickCount64() - e.last_tick.load(std::memory_order_relaxed)));
            break;
        }
    }
    if (!(flags & 0x7u)) return;  // ALLOW_RENDER_TARGET | DEPTH_STENCIL | UNORDERED_ACCESS
    static const bool handler = [] { return AddVectoredExceptionHandler(1, &guard_handler) != nullptr; }();
    (void)handler;
    if (find(id)) return;
    std::size_t i = 0;
    while (i < kEntries && g_entries[i].id.load(std::memory_order_relaxed)) ++i;
    if (i == kEntries) return;
    Entry& e = g_entries[i];
    e.address = reinterpret_cast<std::uint64_t>(address);
    e.bytes = bytes;
    e.format = format;
    e.width = width;
    e.height = height;
    e.mips = mips;
    e.flags = flags;
    e.layout = layout;
    e.writes.store(0, std::memory_order_relaxed);
    e.last_kind.store(kNone, std::memory_order_relaxed);
    e.last_pipeline.store(0, std::memory_order_relaxed);
    e.last_tick.store(0, std::memory_order_relaxed);
    e.guard.store(0, std::memory_order_relaxed);
    e.title_reads = 0;
    e.id.store(id, std::memory_order_release);
    for (std::size_t k = 0, s = slot_of(id); k < kSlots; ++k, s = (s + 1) & (kSlots - 1)) {
        const std::uint32_t v = g_slot[s].load(std::memory_order_relaxed);
        if (!v || v == ~0u) {
            g_slot[s].store(std::uint32_t(i + 1), std::memory_order_release);
            break;
        }
    }
    g_count.fetch_add(1, std::memory_order_relaxed);
}

// g_mutex held: the guard of `page` is taken back (the texture went, or the report re-arms it elsewhere).
inline void disarm_locked(std::uint64_t page) {
    for (std::size_t k = 0; k < kArmed; ++k) {
        std::uint64_t want = page;
        if (g_armed[k].load(std::memory_order_relaxed) == page && g_armed[k].compare_exchange_strong(want, 0)) {
            MEMORY_BASIC_INFORMATION m{};
            DWORD old = 0;
            if (VirtualQuery(reinterpret_cast<void*>(page), &m, sizeof m) && (m.Protect & PAGE_GUARD))
                VirtualProtect(reinterpret_cast<void*>(page), 0x1000, m.Protect & ~DWORD(PAGE_GUARD), &old);
        }
    }
}

// ~Resource: the texture goes (its pages go back to the title).
inline void forget(std::uintptr_t id) {
    if (!id || !g_count.load(std::memory_order_relaxed)) return;
    std::lock_guard lock(g_mutex);
    Entry* e = find(id);
    if (!e) return;
    if (e->guard.load(std::memory_order_relaxed) == 1) disarm_locked(e->address & ~std::uint64_t(0xfff));
    for (std::size_t k = 0, s = slot_of(id); k < kSlots; ++k, s = (s + 1) & (kSlots - 1)) {
        const std::uint32_t v = g_slot[s].load(std::memory_order_relaxed);
        if (!v) break;
        if (v != ~0u && &g_entries[v - 1] == e) {
            g_slot[s].store(~0u, std::memory_order_release);
            break;
        }
    }
    e->id.store(0, std::memory_order_release);
    g_count.fetch_sub(1, std::memory_order_relaxed);
}

// g_mutex held: one-shot guard on the first page of `e`.
inline bool arm_locked(Entry& e) {
    const std::uint64_t page = e.address & ~std::uint64_t(0xfff);
    MEMORY_BASIC_INFORMATION m{};
    if (!VirtualQuery(reinterpret_cast<void*>(page), &m, sizeof m) || m.State != MEM_COMMIT ||
        (m.Protect & (PAGE_GUARD | PAGE_NOACCESS)) || !m.Protect)
        return false;
    std::size_t k = 0;
    while (k < kArmed && g_armed[k].load(std::memory_order_relaxed)) ++k;
    if (k == kArmed) return false;
    g_armed[k].store(page, std::memory_order_release);  // before the guard: the handler must know it
    DWORD old = 0;
    if (!VirtualProtect(reinterpret_cast<void*>(page), 0x1000, m.Protect | PAGE_GUARD, &old)) {
        g_armed[k].store(0, std::memory_order_relaxed);
        return false;
    }
    e.guard.store(1, std::memory_order_relaxed);
    return true;
}

struct Totals {
    std::uint64_t armed = 0, title_fired = 0, other_fired = 0, logged = 0;
};
inline Totals g_totals;  // under g_mutex

// Every present; prints at most once per 10 s. `name` gives a pipeline's name (console_pipeline_info).
inline void report(std::string (*name)(std::uintptr_t)) {
    if (!on()) return;
    static std::atomic<ULONGLONG> last{0};
    const ULONGLONG now = GetTickCount64();
    ULONGLONG before = last.load(std::memory_order_relaxed);
    if (now - before < 10000 || !last.compare_exchange_strong(before, now)) return;
    std::lock_guard lock(g_mutex);
    const auto describe = [&](const Entry& e) {
        char b[512];
        const unsigned k = e.last_kind.load(std::memory_order_relaxed);
        const ULONGLONG t = e.last_tick.load(std::memory_order_relaxed);
        const std::uintptr_t p = e.last_pipeline.load(std::memory_order_relaxed);
        std::snprintf(b, sizeof b, "texture 0x%llx %ux%u mips %u format %d layout 0x%x flags 0x%x (%llu bytes), %llu "
                      "writes recorded, last %s%s%s%s", static_cast<unsigned long long>(e.address), e.width, e.height,
                      e.mips, e.format, e.layout, e.flags, static_cast<unsigned long long>(e.bytes),
                      static_cast<unsigned long long>(e.writes.load(std::memory_order_relaxed)),
                      k ? writer_name(k) : (e.flags & 4) ? "UAV, writer not tracked (compute through a table)" : "none",
                      p && name ? " [" : "", p && name ? name(p).c_str() : "", p && name ? "]" : "");
        std::string s = b;
        if (t) {
            std::snprintf(b, sizeof b, " %llu ms before", static_cast<unsigned long long>(now - t));
            s += b;
        }
        return s;
    };
    // The guard events since the last report.
    const std::uint64_t head = g_ring_head.load(std::memory_order_acquire);
    if (head - g_ring_read > kRing) g_ring_read = head - kRing;
    for (; g_ring_read < head; ++g_ring_read) {
        const Event ev = g_ring[g_ring_read % kRing];
        Entry* hit = nullptr;
        for (Entry& e : g_entries)
            if (e.id.load(std::memory_order_relaxed) && (e.address & ~std::uint64_t(0xfff)) == ev.page &&
                e.guard.load(std::memory_order_relaxed) == 1) {
                hit = &e;
                break;
            }
        const bool title = in_title(ev.rip);
        if (!title) {
            ++g_totals.other_fired;
            if (hit) {
                hit->guard.store(0, std::memory_order_relaxed);  // armed again below, if it still qualifies
            }
            continue;
        }
        ++g_totals.title_fired;
        if (hit) {
            hit->guard.store(2, std::memory_order_relaxed);
            ++hit->title_reads;
        }
        if (g_totals.logged++ >= 64) continue;
        std::string stack;
        for (const std::uint64_t s : ev.stack)
            if (s) {
                char b[24];
                std::snprintf(b, sizeof b, " +0x%llx", static_cast<unsigned long long>(s - kTitleImage));
                stack += b;
            }
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TEXTURE_WB_DIAG: title %s at 0x%llx (+0x%llx into the page) by +0x%llx "
                     "(thread %lu; stack%s): %s\n",
                     ev.access == 1 ? "WRITE" : ev.access == 8 ? "execute" : "READ",
                     static_cast<unsigned long long>(ev.address), static_cast<unsigned long long>(ev.address - ev.page),
                     static_cast<unsigned long long>(ev.rip - kTitleImage), static_cast<unsigned long>(ev.tid),
                     stack.empty() ? " none" : stack.c_str(),
                     hit ? describe(*hit).c_str() : "the texture went before the report");
    }
    // Arm: small textures written at least once, not armed yet.
    unsigned registered = 0, written = 0, little = 0, little_written = 0, armed_now = 0, title_read = 0, by_kind[kWriters] = {};
    std::uint64_t bytes = 0;
    for (Entry& e : g_entries) {
        if (!e.id.load(std::memory_order_relaxed)) continue;
        ++registered;
        bytes += e.bytes;
        const bool w = e.writes.load(std::memory_order_relaxed) != 0;
        written += w;
        ++by_kind[std::min<unsigned>(e.last_kind.load(std::memory_order_relaxed), kWriters - 1)];
        const bool s = e.bytes && e.bytes <= guard_bytes();
        little += s;
        little_written += s && w;
        const std::uint8_t g = e.guard.load(std::memory_order_relaxed);
        title_read += g == 2;
        if (s && (w || (e.flags & 4)) && g == 0 && arm_locked(e)) {
            ++armed_now;
            ++g_totals.armed;
        }
    }
    std::string kinds;
    for (unsigned k = 0; k < kWriters; ++k)
        if (by_kind[k]) {
            char b[64];
            std::snprintf(b, sizeof b, "%s%s %u", kinds.empty() ? "" : ", ", writer_name(k), by_kind[k]);
            kinds += b;
        }
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TEXTURE_WB_DIAG: %u GPU-writable title textures (%.1f MiB), %u written by a "
                 "recorded command; %u of at most %llu KiB (%u written); guards: %u armed now, %llu in all, fired by the "
                 "title %llu (%u textures), by other code %llu (re-armed), %llu guard faults not ours; %llu textures created over a written one (aliases); last writer: %s\n",
                 registered, double(bytes) / 1048576.0, written, little,
                 static_cast<unsigned long long>(guard_bytes() >> 10), little_written, armed_now,
                 static_cast<unsigned long long>(g_totals.armed), static_cast<unsigned long long>(g_totals.title_fired),
                 title_read, static_cast<unsigned long long>(g_totals.other_fired),
                 static_cast<unsigned long long>(g_unmatched.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_aliases), kinds.c_str());
}

}  // namespace pl6::texture_wb
