// PROJECTL6_HEAP_SYNC_TRACK: which 4 KiB pages of a title-placed descriptor heap the CPU wrote since the last mirror sync,
// without comparing the whole heap (d3d12/vk/device_vk.cpp, sync_placed_descriptor_heaps).
//
// Why not GetWriteWatch: the 38 MiB heap the title places (0x48B6010000, run 186) is part of its descriptor-heap pool,
// which it backs with XMemMapPhysicalPages; xmem maps those as views of pagefile-backed sections, and write watching
// exists only for private VirtualAlloc memory. Page protection works on views and private memory alike.
//
// How: every fully covered 4 KiB page of the heap is made read-only ("armed"). The first CPU write to an armed page
// faults; on_fault (a vectored handler, first in the chain) marks the page dirty, makes it writable again and lets the
// write run again. A sync (collect) takes the dirty pages, makes them read-only again and only then reads them, so a
// write that lands after the re-protect faults and is seen by the next sync, and one before it is in memory when the
// page is read (VirtualProtect returns after the TLB shootdown on every processor; x86 stores retired before it are
// visible by then). The fault side and the sync side both change a page's state under one lock (g_lock), so a page can
// never end up writable and not dirty.
//
// What the CPU fault cannot see, and how it is covered:
//   - a host mapping change over the heap (xmem remaps or merges views, the title maps another physical page there):
//     the new view is writable. Each 64 KiB block keeps the PROJECTL6_IMPORT_GEN word (rt::xmem::page_gen_word) it was
//     armed under; a block whose word changed is compared in full and armed again;
//   - writes through another mapping of the same physical page (a second view, xmem's write_physical for
//     DirectStorage): xmem reports them for watched pages (rt::xmem::watched_page_hook): a written page is dirty, a
//     block whose page is mapped somewhere else as well is never armed (compared at every sync);
//   - GPU writes into the title's pages (the slot-133 UAV buffer over the pool) and kernel-mode writes: not seen.
//     The caller compares a rolling slice of the heap at every sync (PROJECTL6_HEAP_SYNC_TRACK_BACKSTOP) and counts what
//     it finds; PROJECTL6_HEAP_SYNC_VERIFY=1 compares everything and logs every page the tracking missed.
//   - the parts of a heap that do not fill a 4 KiB page (an unaligned start or end) are compared at every sync.
// A kernel-mode write into an armed page (a ReadFile into the heap) fails with ERROR_NOACCESS instead of faulting:
// the file shims (the title's ReadFile, DirectStorage's plain reads into title memory) call guard_kernel_write
// first, which takes the blocks the read may write out of the tracking (PROJECTL6_HEAP_SYNC_TRACK_KERNEL).
//
// Lock order: rt::xmem's lock -> g_lock (watched_page_hook runs under xmem's lock). Under g_lock only VirtualProtect,
// VirtualQuery and the trackers' arrays: no allocation, no other lock, no logging. The watch hook into xmem (it takes
// xmem's lock) is called without g_lock, from init and the destructor only. No thread_local; nothing allocated per sync once the vectors are warm.
#pragma once

#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <windows.h>
#include <intrin.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#include "../diag/frame_times.h"  // PROJECTL6_FRAME_TIMES: fault_handler_ms

namespace pl6::heap_track {

constexpr std::size_t kPage = 4096, kBlock = 65536, kPagesPerBlock = kBlock / kPage;

// The memory model's hooks (xmem), both optional. gen: the 64 KiB block's mapping generation word (bits 0-7: changes
// in progress). watch: [va, va + bytes) is watched (on) or not any more; while it is, xmem reports writes through other
// mappings of its pages and pages mapped there that are mapped elsewhere too (note_external, through
// rt::xmem::watched_page_hook), including those already so when the watch starts. Called without g_lock.
using GenFn = std::uint64_t (*)(std::uintptr_t block_va);
using WatchFn = void (*)(std::uintptr_t va, std::size_t bytes, bool on);
// True when the GPU may write [va, va + bytes): such a block is never armed (compared at every sync), since a GPU write
// raises no CPU fault. Optional; called from init without g_lock.
using GpuWriteFn = bool (*)(std::uintptr_t va, std::size_t bytes);

struct Counters {
    std::atomic<std::uint64_t> faults{0};      // first writes to armed pages
    std::atomic<std::uint64_t> spurious{0};    // faults on a page another thread had made writable already
    std::atomic<std::uint64_t> protects{0};    // VirtualProtect calls to arm
    std::atomic<std::uint64_t> protect_fails{0};
    std::atomic<std::uint64_t> remaps{0};      // blocks whose mapping changed under them
    std::atomic<std::uint64_t> external{0};    // writes xmem reported (write_physical)
    std::atomic<std::uint64_t> aliased{0};     // blocks never armed: a page mapped elsewhere too
    // PROJECTL6_HEAP_SYNC_TRACK_KERNEL: kernel-mode writes (ReadFile and the like) into a tracked heap's range, those of
    // them that found armed pages (each would have failed with ERROR_NOACCESS), the blocks they took out of the
    // tracking; and ERROR_NOACCESS results our file shims saw.
    std::atomic<std::uint64_t> kernel_calls{0}, kernel_avoided{0}, kernel_blocks{0}, noaccess{0};
    // Guard trackers (init_guard, PROJECTL6_VRAM_MIRROR_COMPUTE): blocks guarded, resolves by cause (Tracker::Cause),
    // dwords a resolve kept from the title (written behind the guard), resolves that could not write the title (the
    // view went), the QPC ticks resolves took and the bytes they copied back. (C++20: atomics start at zero.)
    // guard_spurious: faults in a guard range that found the page already given back (another thread resolved the
    // block between the fault and the handler: run 257 crashed on one), run again. guard_kernel_reads: kernel
    // calls reading title memory (the title's WriteFile) that had a guarded block resolved first.
    std::atomic<std::uint64_t> guard_installs{0}, guard_resolves[10], guard_external{0}, guard_lost{0},
        guard_ticks{0}, guard_bytes{0}, guard_spurious{0}, guard_kernel_reads{0}, guard_skipped{0};
};
inline Counters g_counters;

class Tracker;
inline SRWLOCK g_lock = SRWLOCK_INIT;
inline Tracker* g_trackers[64] = {};          // under g_lock (64: PROJECTL6_RESIDENT_HEAP has one per resident import)
inline std::atomic<void*> g_handler{nullptr};  // on_fault's vectored registration
struct Range {
    std::uintptr_t lo = 0, hi = 0;
};
inline Range g_retired[16] = {};               // the last trackers removed (under g_lock)
inline unsigned g_retired_next = 0;
inline std::atomic<std::uintptr_t> g_lo{~std::uintptr_t(0)}, g_hi{0};  // prefilter for the fault handler
inline GenFn g_gen = nullptr;
inline WatchFn g_watch = nullptr;
inline GpuWriteFn g_gpu_write = nullptr;
inline std::atomic<int> g_suspend{0};  // GPU imports of title pages in progress (begin_foreign): nothing is armed
// The thread that reads or writes guarded title bytes under g_lock (guard_block / resolve / verify): a fault it takes
// there is not handled (on_fault would wait for g_lock forever); its __try sees it.
inline std::atomic<DWORD> g_guard_owner{0};
alignas(64) inline std::uint8_t g_guard_buf[kBlock];  // a pool block's bytes during a resolve (under g_lock)
// PROJECTL6_VRAM_MIRROR_SKIP_RO: xmem's GPU-protection generation (rt::xmem::gpu_access_gen, bumped after every change of
// the GPU protection records), set by the D3D12 layer. A block guarded as GPU read-only (guard_block's gpu_ro) whose
// generation is still the one read before its class was looked up cannot have been written by the GPU: its resolve
// only gives the protection back (no pool read). Null: never skipped.
inline const std::atomic<std::uint64_t>* g_prot_gen = nullptr;
// PROJECTL6_VRAM_MIRROR_STREAM_READ: a resolve reads the pool (write-combined BAR memory) with streaming loads.
inline bool g_stream_read = false;
// PROJECTL6_VRAM_MIRROR_RO_READABLE (needs g_prot_gen): a block guarded as GPU read-only is PAGE_READONLY, not
// PAGE_NOACCESS: the title still holds the copy's bytes and the GPU cannot change the copy, so reads run free and
// only a write (or a kernel write, an import, an external write: their own hooks) resolves it. When the generation
// moves, the D3D12 layer looks at each such block again before the next submission (readable_blocks /
// tighten_block): still GPU read-only, it stays readable under the new generation; else it becomes PAGE_NOACCESS.
inline bool g_ro_readable = false;

// Copies bytes out of write-combined memory: MOVNTDQA in 64-byte lines (both 16-byte aligned) when g_stream_read,
// else memcpy. The pool is device memory mapped for the host: it never faults, no __try.
inline void wc_read(std::uint8_t* to, const std::uint8_t* from, std::size_t bytes) {
    std::size_t i = 0;
    if (g_stream_read && !((reinterpret_cast<std::uintptr_t>(from) | reinterpret_cast<std::uintptr_t>(to)) & 15)) {
        for (; i + 64 <= bytes; i += 64) {
            __m128i* s = reinterpret_cast<__m128i*>(const_cast<std::uint8_t*>(from + i));
            const __m128i a = _mm_stream_load_si128(s), b = _mm_stream_load_si128(s + 1),
                          c = _mm_stream_load_si128(s + 2), d = _mm_stream_load_si128(s + 3);
            _mm_store_si128(reinterpret_cast<__m128i*>(to + i), a);
            _mm_store_si128(reinterpret_cast<__m128i*>(to + i + 16), b);
            _mm_store_si128(reinterpret_cast<__m128i*>(to + i + 32), c);
            _mm_store_si128(reinterpret_cast<__m128i*>(to + i + 48), d);
        }
    }
    std::memcpy(to + i, from + i, bytes - i);
}

// Guarded block copies with __try (no C++ objects here). False: the title bytes could not be read.
inline bool guard_copy_in(std::uint8_t* to, const std::uint8_t* title, std::size_t bytes) {
    __try {
        std::memcpy(to, title, bytes);
        return true;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
}
// title := pool where the title still equals the shadow (nothing wrote it behind the guard); a dword that differs
// from the shadow was written behind the guard (another mapping, a kernel write) and stays. Returns those dwords, or
// -1 when the title could not be read or written.
inline long long guard_merge_out(std::uint32_t* title, const std::uint32_t* shadow, const std::uint32_t* pool,
                                 std::size_t dwords) {
    long long kept = 0;
    __try {
        for (std::size_t k = 0; k < dwords; ++k) {
            const std::uint32_t t = title[k];
            if (t != shadow[k]) {
                ++kept;
            } else if (t != pool[k]) {
                title[k] = pool[k];
            }
        }
        return kept;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return -1;
    }
}
// Dwords where the title differs from the shadow (-1: unreadable).
inline long long guard_diff(const std::uint32_t* title, const std::uint32_t* shadow, std::size_t dwords) {
    long long n = 0;
    __try {
        for (std::size_t k = 0; k < dwords; ++k) n += title[k] != shadow[k];
        return n;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return -1;
    }
}

inline std::int64_t qpc_frequency() {
    static const std::int64_t f = [] {
        LARGE_INTEGER v{};
        QueryPerformanceFrequency(&v);
        return v.QuadPart ? v.QuadPart : 1;
    }();
    return f;
}

inline bool writable(DWORD protect) {
    const DWORD p = protect & 0xff;
    return p == PAGE_READWRITE || p == PAGE_EXECUTE_READWRITE;
}

class Tracker {
public:
    enum : std::uint8_t { kNeedArm = 0, kArmed = 1, kUntracked = 2 };

    // ---- Guard mode (PROJECTL6_VRAM_MIRROR_COMPUTE) ----------------------------------------------------------------
    // A guard tracker's 64 KiB blocks each stand for a VRAM copy the GPU reads and writes (pool) with a host shadow
    // of what the title held when the copy was made. A guarded block is PAGE_NOACCESS: the first CPU access of any
    // kind (title or runtime thread, read or write), a kernel write (before_kernel_write), a GPU import of the range
    // (begin_foreign), a write through another mapping or a second mapping of its pages (note_external) resolves it:
    // title := pool where the title still equals the shadow, shadow := pool, the block's protection comes back, and
    // the access runs again. The caller learns of it (take_resolved) and gives the page its import back. Lock order as
    // above; under g_lock a resolve reads the pool (host-visible VRAM) and writes the title, nothing else.
    enum Cause : std::uint8_t {
        kCauseCpu = 1,      // a CPU access (fault)
        kCauseKernel = 2,   // a kernel-mode write was about to start (ReadFile into it)
        kCauseForeign = 3,  // a GPU import of its pages (VK_EXT_external_memory_host needs them writable)
        kCauseExternal = 4, // xmem wrote its physical page through another mapping
        kCauseAlias = 5,    // its physical page is mapped elsewhere too
        kCauseDrop = 6,     // the caller: a new window entry (remap, unmap, re-import) or a VkBuffer access
        kCauseEvict = 7,    // the caller: eviction or shutdown
        kCauseVerify = 8,   // the caller: PROJECTL6_VRAM_MIRROR_VERIFY found the title changed behind the guard
    };

    // [cpu, cpu + bytes), both 64 KiB aligned; no block is guarded until guard_block.
    bool init_guard(const std::uint8_t* cpu, std::size_t bytes) {
        if ((reinterpret_cast<std::uintptr_t>(cpu) | bytes) & (kBlock - 1) || !bytes) return false;
        noaccess_ = true;
        const std::size_t blocks = bytes / kBlock;
        gstate_.reset(new (std::nothrow) std::uint8_t[blocks]());
        alias_.reset(new (std::nothrow) std::uint8_t[blocks]());
        cause_.reset(new (std::nothrow) std::uint8_t[blocks]());
        pool_.reset(new (std::nothrow) std::uint8_t*[blocks]());
        shadow_.reset(new (std::nothrow) std::uint8_t*[blocks]());
        ro_.reset(new (std::nothrow) std::uint8_t[blocks]());
        ro_gen_.reset(new (std::nothrow) std::uint64_t[blocks]());
        rd_.reset(new (std::nothrow) std::uint8_t[blocks]());
        if (!gstate_ || !alias_ || !cause_ || !pool_ || !shadow_ || !ro_ || !ro_gen_ || !rd_) return false;
        const bool ok = init(cpu, bytes, true);  // (g_gpu_write is not consulted for a guard tracker)
        if (ok) {
            AcquireSRWLockExclusive(&g_lock);
            std::memset(state_.get(), kUntracked, blocks_);  // collect is never called on a guard tracker
            ReleaseSRWLockExclusive(&g_lock);
            handler_first();
        }
        return ok;
    }
    bool guard() const { return noaccess_; }

    // Guards the block at block_va: title bytes -> shadow and pool, then PAGE_NOACCESS. False (nothing changed) when
    // the block is aliased, not committed read-write in one region, being remapped, or guarded already. Takes g_lock.
    // gpu_ro: the caller read prot_gen, then found the block GPU read-only (PROJECTL6_VRAM_MIRROR_SKIP_RO).
    bool guard_block(std::uintptr_t block_va, std::uint8_t* pool, std::uint8_t* shadow, bool gpu_ro = false,
                     std::uint64_t prot_gen = 0) {
        if (!noaccess_ || block_va < lo_ || block_va >= hi_ || (block_va & (kBlock - 1))) return false;
        const std::size_t b = block_va / kBlock - first_block_;
        const bool readable = g_ro_readable && gpu_ro && g_prot_gen;
        AcquireSRWLockExclusive(&g_lock);
        bool ok = false;
        const std::uint64_t g0 = g_gen ? g_gen(block_va) : 0;
        MEMORY_BASIC_INFORMATION m{};
        if (!alias_[b] && gstate_[b] != 1 && !(g0 & 0xff) &&
            VirtualQuery(reinterpret_cast<void*>(block_va), &m, sizeof m) && m.State == MEM_COMMIT &&
            (m.Protect & 0xff) == PAGE_READWRITE &&
            reinterpret_cast<std::uintptr_t>(m.BaseAddress) + m.RegionSize >= block_va + kBlock) {
            rw_[b] = m.Protect;
            DWORD old = 0;
            g_guard_owner.store(GetCurrentThreadId(), std::memory_order_release);
            // Read-only first: a write meanwhile waits in on_fault for g_lock and resolves the block right after.
            if (VirtualProtect(reinterpret_cast<void*>(block_va), kBlock, (m.Protect & ~DWORD(0xff)) | PAGE_READONLY,
                               &old)) {
                if (guard_copy_in(shadow, reinterpret_cast<const std::uint8_t*>(block_va), kBlock)) {
                    std::memcpy(pool, shadow, kBlock);
                    const std::uint64_t g1 = g_gen ? g_gen(block_va) : 0;
                    // PROJECTL6_VRAM_MIRROR_RO_READABLE: a GPU read-only block stays at the read-only step.
                    ok = g1 == g0 && (readable ||
                                      VirtualProtect(reinterpret_cast<void*>(block_va), kBlock, PAGE_NOACCESS, &old));
                }
                if (!ok) VirtualProtect(reinterpret_cast<void*>(block_va), kBlock, rw_[b], &old);
            }
            g_guard_owner.store(0, std::memory_order_release);
        }
        if (ok) {
            gstate_[b] = 1;
            pool_[b] = pool;
            shadow_[b] = shadow;
            gen_[b] = g0;
            ro_[b] = gpu_ro && g_prot_gen;
            ro_gen_[b] = prot_gen;
            rd_[b] = readable;
            g_counters.guard_installs.fetch_add(1, std::memory_order_relaxed);
        }
        ReleaseSRWLockExclusive(&g_lock);
        return ok;
    }

    // Resolves the block at block_va now (the caller's causes). True when it was guarded. Takes g_lock.
    bool resolve_block(std::uintptr_t block_va, std::uint8_t cause) {
        if (!noaccess_ || block_va < lo_ || block_va >= hi_) return false;
        AcquireSRWLockExclusive(&g_lock);
        const bool was = resolve_locked(block_va / kBlock - first_block_, cause);
        ReleaseSRWLockExclusive(&g_lock);
        return was;
    }

    // PROJECTL6_VRAM_MIRROR_RO_READABLE: the guarded blocks left PAGE_READONLY (block VA, the generation they were judged
    // GPU read-only under). Takes g_lock shared.
    void readable_blocks(std::vector<std::pair<std::uintptr_t, std::uint64_t>>& out) const {
        if (!noaccess_ || !rd_) return;
        AcquireSRWLockShared(&g_lock);
        for (std::size_t b = 0; b < blocks_; ++b)
            if (gstate_[b] == 1 && rd_[b]) out.push_back({block_va(b), ro_gen_[b]});
        ReleaseSRWLockShared(&g_lock);
    }
    // The generation moved from `seen` to `now` (the caller read `now`, then the class): a block still GPU read-only
    // stays readable under `now`; else it becomes PAGE_NOACCESS (its resolve then reads the pool: ro_gen_ is old).
    // A block that cannot be tightened is given back (cause drop; the caller's return path). False when the block is
    // no longer that readable block. Takes g_lock.
    bool tighten_block(std::uintptr_t block_va, std::uint64_t seen, std::uint64_t now, bool still_ro) {
        if (!noaccess_ || !rd_ || block_va < lo_ || block_va >= hi_) return false;
        const std::size_t b = block_va / kBlock - first_block_;
        AcquireSRWLockExclusive(&g_lock);
        bool done = false;
        if (gstate_[b] == 1 && rd_[b] && ro_gen_[b] == seen) {
            done = true;
            if (still_ro) {
                ro_gen_[b] = now;
            } else {
                DWORD old = 0;
                if (VirtualProtect(reinterpret_cast<void*>(block_va), kBlock, PAGE_NOACCESS, &old)) rd_[b] = 0;
                else resolve_locked(b, kCauseDrop);
            }
        }
        ReleaseSRWLockExclusive(&g_lock);
        return done;
    }

    // The blocks resolved since the last call (block VA, cause), each once.
    void take_resolved(std::vector<std::pair<std::uintptr_t, std::uint8_t>>& out) {
        if (!noaccess_) return;
        AcquireSRWLockExclusive(&g_lock);
        for (std::size_t b = 0; b < blocks_; ++b)
            if (gstate_[b] == 2) {
                out.push_back({block_va(b), cause_[b]});
                gstate_[b] = 3;
            }
        ReleaseSRWLockExclusive(&g_lock);
    }

    // PROJECTL6_VRAM_MIRROR_VERIFY: dwords where the guarded title block differs from its shadow (nothing may write it
    // while guarded); -1 not guarded or unreadable, -2 no longer PAGE_NOACCESS (a remap the caller did not hear of). Read-only for the compare (a CPU read meanwhile sees the title's
    // bytes, which are the shadow's unless this finds a difference). Takes g_lock.
    long long verify_block(std::uintptr_t block_va) {
        if (!noaccess_ || block_va < lo_ || block_va >= hi_) return -1;
        const std::size_t b = block_va / kBlock - first_block_;
        long long n = -1;
        AcquireSRWLockExclusive(&g_lock);
        MEMORY_BASIC_INFORMATION m{};
        const DWORD want = rd_[b] ? PAGE_READONLY : PAGE_NOACCESS;  // PROJECTL6_VRAM_MIRROR_RO_READABLE
        if (gstate_[b] == 1 && (!VirtualQuery(reinterpret_cast<void*>(block_va), &m, sizeof m) ||
                                m.State != MEM_COMMIT || (m.Protect & 0xff) != want)) {
            n = -2;  // not PAGE_NOACCESS any more: remapped or unmapped behind the guard
        } else if (gstate_[b] == 1) {
            DWORD old = 0;
            g_guard_owner.store(GetCurrentThreadId(), std::memory_order_release);
            if (VirtualProtect(reinterpret_cast<void*>(block_va), kBlock, (rw_[b] & ~DWORD(0xff)) | PAGE_READONLY,
                               &old)) {
                n = guard_diff(reinterpret_cast<const std::uint32_t*>(block_va),
                               reinterpret_cast<const std::uint32_t*>(shadow_[b]), kBlock / 4);
                if (!rd_[b]) VirtualProtect(reinterpret_cast<void*>(block_va), kBlock, PAGE_NOACCESS, &old);
            }
            g_guard_owner.store(0, std::memory_order_release);
        }
        ReleaseSRWLockExclusive(&g_lock);
        return n;
    }

    // True when no tracker covers any byte of [lo, hi).
    static bool range_free(std::uintptr_t lo, std::uintptr_t hi) {
        bool free = true;
        AcquireSRWLockShared(&g_lock);
        for (Tracker* t : g_trackers)
            if (t && lo < t->hi_ && t->lo_ < hi) free = false;
        ReleaseSRWLockShared(&g_lock);
        return free;
    }

    // The heap's bytes [cpu, cpu + bytes). False (nothing tracked) when no whole 4 KiB page is inside or there is no
    // room in the registry.
    // arm_gpu_writable: arm blocks g_gpu_write names too (a caller whose GPU accesses never reach these CPU pages, e.g.
    // PROJECTL6_VRAM_MIRROR_PAGES' VRAM copies; the default leaves them compared at every sync).
    bool init(const std::uint8_t* cpu, std::size_t bytes, bool arm_gpu_writable = false) {
        cpu_ = reinterpret_cast<std::uintptr_t>(cpu);
        bytes_ = bytes;
        lo_ = (cpu_ + kPage - 1) & ~std::uintptr_t(kPage - 1);
        hi_ = (cpu_ + bytes) & ~std::uintptr_t(kPage - 1);
        if (hi_ <= lo_) return false;
        pages_ = (hi_ - lo_) / kPage;
        first_block_ = lo_ / kBlock;
        blocks_ = (hi_ - 1) / kBlock - first_block_ + 1;
        dirty_.reset(new (std::nothrow) std::uint8_t[pages_]);
        armed_.reset(new (std::nothrow) std::uint8_t[pages_]);
        state_.reset(new (std::nothrow) std::uint8_t[blocks_]);
        arm_fails_.reset(new (std::nothrow) std::uint8_t[blocks_]);
        gen_.reset(new (std::nothrow) std::uint64_t[blocks_]);
        rw_.reset(new (std::nothrow) DWORD[blocks_]());
        if (!dirty_ || !armed_ || !state_ || !arm_fails_ || !gen_ || !rw_) return false;
        std::memset(dirty_.get(), 1, pages_);  // the first sync compares everything
        std::memset(armed_.get(), 0, pages_);
        std::memset(state_.get(), kNeedArm, blocks_);
        if (g_gpu_write && !arm_gpu_writable)
            for (std::size_t b = 0; b < blocks_; ++b) {
                const std::uintptr_t a = (std::max)(block_va(b), lo_), e = (std::min)(block_va(b) + kBlock, hi_);
                if (g_gpu_write(a, e - a)) {
                    state_[b] = kUntracked;
                    ++gpu_blocks_;
                }
            }
        std::memset(arm_fails_.get(), 0, blocks_);
        flags_.assign((pages_ + 63) / 64, 0);  // sized here: collect never allocates under g_lock
        AcquireSRWLockExclusive(&g_lock);
        bool placed = false;
        for (Tracker*& t : g_trackers)
            if (!t) {
                t = this;
                placed = true;
                break;
            }
        if (placed) refresh_prefilter_locked();
        ReleaseSRWLockExclusive(&g_lock);
        if (!placed) return false;
        registered_ = true;
        install_handler();
        if (g_watch) g_watch(lo_, hi_ - lo_, true);
        return true;
    }

    ~Tracker() {
        if (!registered_) return;
        if (g_watch) g_watch(lo_, hi_ - lo_, false);
        AcquireSRWLockExclusive(&g_lock);
        if (noaccess_)  // guarded blocks give the title its bytes back first (their protection comes back with it)
            for (std::size_t b = 0; b < blocks_; ++b) resolve_locked(b, kCauseEvict);
        for (std::size_t b = 0; b < blocks_; ++b) {
            std::size_t p0, p1;
            block_pages(b, p0, p1);
            for (std::size_t p = p0; p < p1;) {
                if (!armed_[p]) {
                    ++p;
                    continue;
                }
                std::size_t q = p;
                while (q < p1 && armed_[q]) armed_[q++] = 0;
                DWORD old = 0;
                VirtualProtect(reinterpret_cast<void*>(lo_ + p * kPage), (q - p) * kPage, rw_[b], &old);
                p = q;
            }
        }
        for (Tracker*& t : g_trackers)
            if (t == this) t = nullptr;
        // A write that faulted before the protection came back runs again (on_fault: retired ranges).
        g_retired[g_retired_next++ % std::size(g_retired)] = Range{lo_, hi_};
        refresh_prefilter_locked();
        ReleaseSRWLockExclusive(&g_lock);
    }

    struct Collected {
        std::uint32_t flagged = 0;     // pages the tracking flagged (dirty, a changed or unarmed block, an edge)
        std::uint32_t armed_blocks = 0, untracked_blocks = 0, rearmed_blocks = 0;
        // This sync's VirtualProtect calls to arm (re-protects of dirty runs, block arms) and how many it left for a
        // later sync because of the budget; the QPC ticks spent waiting for g_lock and holding it.
        std::uint32_t protects = 0, deferred = 0;
        std::int64_t lock_wait_ticks = 0, locked_ticks = 0;
    };

    // One sync: appends to `out` (ascending, no duplicates) the heap-relative page indices (page k = bytes
    // [cpu + k * 4096, cpu + (k + 1) * 4096), the caller's indexing) that may hold bytes the caller's last read of them
    // does not. Every page not listed is armed: a later write to it is flagged for the next call.
    // budget (PROJECTL6_HEAP_SYNC_TRACK_ARM_BUDGET; 0: none): at most this many VirtualProtect calls to arm in this sync,
    // which bounds how long g_lock is held (a title thread's write fault waits for it). A block whose dirty pages or
    // whose arming would go past it is left not armed: compared in full at every sync until a later one arms it.
    Collected collect(std::vector<std::uint32_t>& out, unsigned budget = 0) {
        Collected c;
        LARGE_INTEGER q0{}, q1{}, q2{};
        QueryPerformanceCounter(&q0);
        AcquireSRWLockExclusive(&g_lock);
        QueryPerformanceCounter(&q1);
        const auto spent = [&] { return budget && c.protects >= budget; };
        // A GPU import of title pages in progress (begin_foreign): pages are flagged but none is armed; the dirty ones
        // stay dirty, so the first sync after it compares and arms them.
        const bool suspended = g_suspend.load(std::memory_order_acquire) > 0;
        for (std::size_t b = 0; b < blocks_; ++b) {
            std::size_t p0, p1;
            block_pages(b, p0, p1);
            if (state_[b] == kArmed && g_gen && g_gen(block_va(b)) != gen_[b]) {
                state_[b] = kNeedArm;  // remapped since: the new view is writable and its bytes unknown
                g_counters.remaps.fetch_add(1, std::memory_order_relaxed);
            }
            if (state_[b] == kArmed) {
                // The dirty pages: flagged, and armed again (a write xmem reported leaves its page armed).
                for (std::size_t p = p0; p < p1 && state_[b] == kArmed;) {
                    if (!dirty_[p]) {
                        ++p;
                        continue;
                    }
                    std::size_t q = p;
                    while (q < p1 && dirty_[q]) {
                        if (!suspended) dirty_[q] = 0;
                        flag(q);
                        ++q;
                    }
                    for (std::size_t r = p; r < q && !suspended;) {
                        if (armed_[r]) {
                            ++r;
                            continue;
                        }
                        std::size_t s = r;
                        while (s < q && !armed_[s]) ++s;
                        if (spent()) {
                            state_[b] = kNeedArm;  // over the budget: compared in full, armed by a later sync
                            break;
                        }
                        ++c.protects;
                        if (!protect(b, r, s)) {
                            state_[b] = kNeedArm;  // compared in full and armed again below
                            break;
                        }
                        for (std::size_t k = r; k < s; ++k) armed_[k] = 1;
                        r = s;
                    }
                    p = q;
                }
                if (state_[b] == kArmed) {
                    ++c.armed_blocks;
                    continue;
                }
            }
            // Not armed (new, remapped, a failed protect, aliased): every page is compared this time.
            for (std::size_t p = p0; p < p1; ++p) {
                dirty_[p] = 0;
                flag(p);
            }
            if (state_[b] == kUntracked) {
                ++c.untracked_blocks;
                continue;
            }
            ++c.rearmed_blocks;
            if (suspended) continue;
            if (spent()) {
                ++c.deferred;
                continue;
            }
            ++c.protects;
            arm_block_locked(b, p0, p1);  // before the caller reads the pages: a write after it faults
        }
        QueryPerformanceCounter(&q2);
        ReleaseSRWLockExclusive(&g_lock);
        c.lock_wait_ticks = q1.QuadPart - q0.QuadPart;
        c.locked_ticks = q2.QuadPart - q1.QuadPart;
        // The heap-relative pages: the edges (bytes outside every whole page) always, then the flagged pages.
        c.flagged = emit(out);
        return c;
    }

    // PROJECTL6_HEAP_SYNC_VERIFY: true when heap-relative page k is flagged for the next sync now (a write after collect).
    bool flagged_now(std::uint32_t k) {
        const std::uintptr_t a = cpu_ + std::uintptr_t(k) * kPage, e = (std::min)(a + kPage, cpu_ + bytes_);
        if (a < lo_ || e > hi_) return true;  // an edge: compared every time
        bool any = false;
        AcquireSRWLockExclusive(&g_lock);
        for (std::size_t p = (a - lo_) / kPage; p <= (e - 1 - lo_) / kPage && p < pages_; ++p) {
            const std::size_t b = (lo_ + p * kPage) / kBlock - first_block_;
            any |= dirty_[p] != 0 || !armed_[p] || state_[b] != kArmed;
        }
        ReleaseSRWLockExclusive(&g_lock);
        return any;
    }

    std::uintptr_t lo() const { return lo_; }
    std::uintptr_t hi() const { return hi_; }
    // Bytes of the heap compared at every sync because the GPU may write them, and bytes tracked by protection.
    std::size_t gpu_bytes() const { return (std::min)(gpu_blocks_ * kBlock, hi_ - lo_); }

    // The caller's rolling backstop position (heap-relative page), kept here so it lives as long as the heap.
    std::size_t backstop_cursor = 0;

    // For log lines: the state of the 64 KiB block holding `va`.
    const char* block_state_text(std::uintptr_t va) {
        if (va < lo_ || va >= hi_) return "edge (compared every sync)";
        AcquireSRWLockExclusive(&g_lock);
        const std::size_t b = va / kBlock - first_block_, p = (va - lo_) / kPage;
        const std::uint8_t s = state_[b], armed = armed_[p], dirty = dirty_[p];
        ReleaseSRWLockExclusive(&g_lock);
        if (s == kUntracked) return "untracked (aliased or unprotectable)";
        if (s == kNeedArm) return "waiting to be armed";
        return armed ? (dirty ? "armed, page dirty" : "armed, page read-only") : "armed, page writable";
    }

    // xmem's report (under its lock): bytes written through another mapping (alias false), or a page of the range
    // mapped at another address too (alias true).
    static void note_external(std::uintptr_t va, std::size_t bytes, bool alias) {
        AcquireSRWLockExclusive(&g_lock);
        for (Tracker* t : g_trackers) {
            if (!t || va + bytes <= t->lo_ || va >= t->hi_) continue;
            const std::uintptr_t a = (std::max)(va, t->lo_), e = (std::min)(va + bytes, t->hi_);
            if (t->noaccess_) {  // guard: the block goes back to the title (an aliased one is never guarded again)
                for (std::size_t b = a / kBlock - t->first_block_; b <= (e - 1) / kBlock - t->first_block_; ++b) {
                    if (alias) t->alias_[b] = 1;
                    t->resolve_locked(b, alias ? kCauseAlias : kCauseExternal);
                }
                continue;
            }
            if (alias) {
                for (std::size_t b = a / kBlock - t->first_block_; b <= (e - 1) / kBlock - t->first_block_; ++b) {
                    if (t->state_[b] != kUntracked) g_counters.aliased.fetch_add(1, std::memory_order_relaxed);
                    t->state_[b] = kUntracked;
                }
            } else {
                for (std::size_t p = (a - t->lo_) / kPage; p <= (e - 1 - t->lo_) / kPage; ++p) t->dirty_[p] = 1;
                g_counters.external.fetch_add(1, std::memory_order_relaxed);
            }
        }
        ReleaseSRWLockExclusive(&g_lock);
    }

    // A GPU import of title pages (VK_EXT_external_memory_host) needs them writable: the NVIDIA driver refuses a
    // read-only host range (xmem.cpp, host_protection). While one runs over [va, va + bytes), the armed pages there
    // are made writable (and dirty, so the next sync compares them) and no sync arms any page (see collect).
    // Only an import over a tracked heap suspends arming (true: end_foreign is due). Imports elsewhere (the GPU page
    // mappings' pages, one by one) change nothing.
    static bool begin_foreign(std::uintptr_t va, std::size_t bytes) {
        if (va + bytes <= g_lo.load(std::memory_order_acquire) || va >= g_hi.load(std::memory_order_acquire)) return false;
        bool any = false;
        AcquireSRWLockExclusive(&g_lock);
        for (Tracker* t : g_trackers) {
            if (!t || va + bytes <= t->lo_ || va >= t->hi_) continue;
            if (t->noaccess_) {  // guard: resolved (writable again); nothing to suspend
                const std::uintptr_t a = (std::max)(va, t->lo_), e = (std::min)(va + bytes, t->hi_);
                for (std::size_t b = a / kBlock - t->first_block_; b <= (e - 1) / kBlock - t->first_block_; ++b)
                    t->resolve_locked(b, kCauseForeign);
                continue;
            }
            if (!any) g_suspend.fetch_add(1, std::memory_order_acq_rel);  // under g_lock: collect reads it there
            any = true;
            const std::size_t p0 = ((std::max)(va, t->lo_) - t->lo_) / kPage;
            const std::size_t p1 = ((std::min)(va + bytes, t->hi_) - t->lo_ + kPage - 1) / kPage;
            for (std::size_t p = p0; p < p1;) {
                if (!t->armed_[p]) {
                    ++p;
                    continue;
                }
                const std::size_t b = (t->lo_ + p * kPage) / kBlock - t->first_block_;
                std::size_t q = p;
                while (q < p1 && t->armed_[q] && (t->lo_ + q * kPage) / kBlock - t->first_block_ == b) ++q;
                DWORD old = 0;
                VirtualProtect(reinterpret_cast<void*>(t->lo_ + p * kPage), (q - p) * kPage, t->rw_[b], &old);
                for (std::size_t k = p; k < q; ++k) {
                    t->armed_[k] = 0;
                    t->dirty_[k] = 1;
                }
                p = q;
            }
        }
        ReleaseSRWLockExclusive(&g_lock);
        return any;
    }
    static void end_foreign() { g_suspend.fetch_sub(1, std::memory_order_acq_rel); }

    // A kernel-mode write into [va, va + bytes) is about to start (a ReadFile into title memory; it may complete
    // later, overlapped): a read-only page there would fail it with ERROR_NOACCESS (the kernel's probe raises no
    // fault on_fault could see). Every 64 KiB block it may write leaves the tracking for good: its armed pages are
    // made writable and dirty, and the block is compared at every sync from now on. Lock-free outside tracked heaps.
    struct KernelWrite {
        bool tracked = false;           // the range overlaps a tracked heap
        std::uint32_t armed_pages = 0;  // armed pages made writable (each would have failed the write)
        std::uint32_t blocks = 0;       // blocks taken out of the tracking now
    };
    static KernelWrite before_kernel_write(std::uintptr_t va, std::size_t bytes) {
        KernelWrite k;
        if (!bytes || va + bytes <= g_lo.load(std::memory_order_acquire) || va >= g_hi.load(std::memory_order_acquire))
            return k;
        AcquireSRWLockExclusive(&g_lock);
        for (Tracker* t : g_trackers) {
            if (!t || va + bytes <= t->lo_ || va >= t->hi_) continue;
            k.tracked = true;
            const std::uintptr_t a = (std::max)(va, t->lo_), e = (std::min)(va + bytes, t->hi_);
            if (t->noaccess_) {  // guard: resolved first, so the kernel writes the title's own bytes
                for (std::size_t b = a / kBlock - t->first_block_; b <= (e - 1) / kBlock - t->first_block_; ++b)
                    if (t->resolve_locked(b, kCauseKernel)) ++k.blocks;
                continue;
            }
            for (std::size_t b = a / kBlock - t->first_block_; b <= (e - 1) / kBlock - t->first_block_; ++b) {
                std::size_t p0, p1;
                t->block_pages(b, p0, p1);
                // An untracked block can still hold armed pages (one found aliased after it was armed).
                for (std::size_t p = p0; p < p1;) {
                    if (!t->armed_[p]) {
                        ++p;
                        continue;
                    }
                    std::size_t q = p;
                    while (q < p1 && t->armed_[q]) ++q;
                    DWORD old = 0;
                    VirtualProtect(reinterpret_cast<void*>(t->lo_ + p * kPage), (q - p) * kPage, t->rw_[b], &old);
                    for (std::size_t r = p; r < q; ++r) {
                        t->armed_[r] = 0;
                        t->dirty_[r] = 1;
                    }
                    k.armed_pages += std::uint32_t(q - p);
                    p = q;
                }
                if (t->state_[b] != kUntracked) {
                    t->state_[b] = kUntracked;
                    ++k.blocks;
                }
            }
        }
        ReleaseSRWLockExclusive(&g_lock);
        if (k.tracked) g_counters.kernel_calls.fetch_add(1, std::memory_order_relaxed);
        if (k.armed_pages) g_counters.kernel_avoided.fetch_add(1, std::memory_order_relaxed);
        g_counters.kernel_blocks.fetch_add(k.blocks, std::memory_order_relaxed);
        return k;
    }

    // Before a kernel-mode read of [va, va + bytes) (the title's WriteFile): a guarded (PAGE_NOACCESS) block there
    // would fail the call with ERROR_NOACCESS and no exception, so it is resolved first. Write-tracked pages are
    // readable and left alone. The blocks resolved.
    static std::uint32_t before_kernel_read(std::uintptr_t va, std::size_t bytes) {
        std::uint32_t n = 0;
        if (!bytes || va + bytes <= g_lo.load(std::memory_order_acquire) || va >= g_hi.load(std::memory_order_acquire))
            return n;
        AcquireSRWLockExclusive(&g_lock);
        for (Tracker* t : g_trackers) {
            if (!t || !t->noaccess_ || va + bytes <= t->lo_ || va >= t->hi_) continue;
            const std::uintptr_t a = (std::max)(va, t->lo_), e = (std::min)(va + bytes, t->hi_);
            for (std::size_t b = a / kBlock - t->first_block_; b <= (e - 1) / kBlock - t->first_block_; ++b)
                if (t->resolve_locked(b, kCauseKernel)) ++n;
        }
        ReleaseSRWLockExclusive(&g_lock);
        if (n) g_counters.guard_kernel_reads.fetch_add(1, std::memory_order_relaxed);
        return n;
    }

    // The vectored handler: a write to an armed page.
    static LONG CALLBACK on_fault(EXCEPTION_POINTERS* info) {
        const EXCEPTION_RECORD* r = info ? info->ExceptionRecord : nullptr;
        // 1: a write (every tracker); 0: a read (guard trackers only: PAGE_NOACCESS).
        if (!r || r->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r->NumberParameters < 2 ||
            r->ExceptionInformation[0] > 1)
            return EXCEPTION_CONTINUE_SEARCH;
        const bool write = r->ExceptionInformation[0] == 1;
        const std::uintptr_t at = r->ExceptionInformation[1];
        if (at < g_lo.load(std::memory_order_acquire) || at >= g_hi.load(std::memory_order_acquire))
            return EXCEPTION_CONTINUE_SEARCH;
        // A fault of the thread that touches guarded bytes under g_lock: its own __try handles it.
        if (g_guard_owner.load(std::memory_order_acquire) == GetCurrentThreadId()) return EXCEPTION_CONTINUE_SEARCH;
        LONG result = EXCEPTION_CONTINUE_SEARCH;
        // PROJECTL6_FRAME_TIMES: fault_handler_ms / write_faults_per_frame (from here: the dispatch before it is not seen).
        const frame_times::OutsideScope timed{frame_times::kFaultHandler, false};
        frame_times::count(frame_times::kWriteFaults);
        AcquireSRWLockExclusive(&g_lock);
        bool ours = false, in_guard = false;
        for (const Range& gone : g_retired) ours |= at >= gone.lo && at < gone.hi;
        for (Tracker* t : g_trackers) {
            if (!t || at < t->lo_ || at >= t->hi_) continue;
            if (t->noaccess_) {
                // A guarded block: resolved here. One resolved (or given back) by another thread between the fault
                // and this lock (run 257: a read that found the page PAGE_READWRITE) is run again below. A block
                // never guarded is left to a heap tracker made later inside the range (the loop goes on), but a
                // page that is accessible now still runs again.
                in_guard = true;
                const std::uint8_t s = t->gstate_[at / kBlock - t->first_block_];
                if (s == 0) continue;
                ours = true;
                if (s == 1 && t->resolve_locked(at / kBlock - t->first_block_, kCauseCpu))
                    result = EXCEPTION_CONTINUE_EXECUTION;
                break;
            }
            if (!write) break;  // a read of a write-tracked page: not ours
            ours = true;
            const std::size_t p = (at - t->lo_) / kPage;
            if (t->armed_[p]) {
                const std::size_t b = (t->lo_ + p * kPage) / kBlock - t->first_block_;
                DWORD old = 0;
                if (VirtualProtect(reinterpret_cast<void*>(t->lo_ + p * kPage), kPage, t->rw_[b], &old)) {
                    t->armed_[p] = 0;
                    t->dirty_[p] = 1;
                    g_counters.faults.fetch_add(1, std::memory_order_relaxed);
                    result = EXCEPTION_CONTINUE_EXECUTION;
                }
            }
            break;
        }
        if (result != EXCEPTION_CONTINUE_EXECUTION) {
            // Another thread made the page writable after this write faulted (or the tracker is gone and restored
            // it): run the write again. A page that is not writable now is not ours to handle (a view being
            // remapped, a real fault): the next handler decides.
            MEMORY_BASIC_INFORMATION m{};
            if ((ours || in_guard) && VirtualQuery(reinterpret_cast<void*>(at), &m, sizeof m) && m.State == MEM_COMMIT &&
                !(m.Protect & PAGE_GUARD) &&
                (writable(m.Protect) ||
                 (!write && ((m.Protect & 0xff) == PAGE_READONLY || (m.Protect & 0xff) == PAGE_EXECUTE_READ)))) {
                (in_guard ? g_counters.guard_spurious : g_counters.spurious).fetch_add(1, std::memory_order_relaxed);
                result = EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        ReleaseSRWLockExclusive(&g_lock);
        return result;
    }

private:
    // Guard: block b back to the title (g_lock held): its protection, then title := pool where the title still
    // equals the shadow, shadow := pool. True when it was guarded.
    bool resolve_locked(std::size_t b, std::uint8_t cause) {
        if (!noaccess_ || b >= blocks_ || gstate_[b] != 1) return false;
        LARGE_INTEGER q0{}, q1{};
        QueryPerformanceCounter(&q0);
        const std::uintptr_t va = block_va(b);
        g_guard_owner.store(GetCurrentThreadId(), std::memory_order_release);
        DWORD old = 0;
        long long kept = -1;
        // PROJECTL6_VRAM_MIRROR_SKIP_RO: GPU read-only since before its class was looked up, so pool == shadow (the bytes
        // the guard took) and the title (NOACCESS since) still holds them: only the protection goes back.
        if (ro_[b] && g_prot_gen && g_prot_gen->load(std::memory_order_acquire) == ro_gen_[b]) {
            if (VirtualProtect(reinterpret_cast<void*>(va), kBlock, rw_[b], &old)) kept = 0;
            g_counters.guard_skipped.fetch_add(1, std::memory_order_relaxed);
        } else {
            wc_read(g_guard_buf, pool_[b], kBlock);  // host-visible VRAM: never faults
            if (VirtualProtect(reinterpret_cast<void*>(va), kBlock, rw_[b], &old))
                kept = guard_merge_out(reinterpret_cast<std::uint32_t*>(va),
                                       reinterpret_cast<const std::uint32_t*>(shadow_[b]),
                                       reinterpret_cast<const std::uint32_t*>(g_guard_buf), kBlock / 4);
            std::memcpy(shadow_[b], g_guard_buf, kBlock);  // what the title got (the caller's merge after the GPU)
            if (kept >= 0) g_counters.guard_bytes.fetch_add(kBlock, std::memory_order_relaxed);
        }
        g_guard_owner.store(0, std::memory_order_release);
        gstate_[b] = 2;
        cause_[b] = cause;
        if (kept < 0) {
            g_counters.guard_lost.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_counters.guard_external.fetch_add(std::uint64_t(kept), std::memory_order_relaxed);
        }
        g_counters.guard_resolves[cause < 10 ? cause : 0].fetch_add(1, std::memory_order_relaxed);
        QueryPerformanceCounter(&q1);
        g_counters.guard_ticks.fetch_add(std::uint64_t(q1.QuadPart - q0.QuadPart), std::memory_order_relaxed);
        return true;
    }

    static void install_handler() {
        static const bool installed = [] {
            g_handler.store(AddVectoredExceptionHandler(1, &Tracker::on_fault), std::memory_order_release);
            return true;
        }();
        (void)installed;
    }

    // The first guard tracker puts on_fault first in the vectored chain again: handlers added since (xmem's remap
    // handler, the startup trace, main's emulators) would see a guard fault before it. The new registration comes
    // first, then the old one goes, so no write-tracked fault finds the chain without it. (The crash report is the
    // unhandled-exception filter: it runs after every vectored handler declined.)
    static void handler_first() {
        static const bool moved = [] {
            void* fresh = AddVectoredExceptionHandler(1, &Tracker::on_fault);
            if (!fresh) return false;
            void* old = g_handler.exchange(fresh, std::memory_order_acq_rel);
            if (old) RemoveVectoredExceptionHandler(old);
            return true;
        }();
        (void)moved;
    }

    static void refresh_prefilter_locked() {
        std::uintptr_t lo = ~std::uintptr_t(0), hi = 0;
        for (Tracker* t : g_trackers)
            if (t) {
                lo = (std::min)(lo, t->lo_);
                hi = (std::max)(hi, t->hi_);
            }
        // The trackers just removed too: a fault that raced the removal (a guard tracker evicted after its blocks
        // were given back) still reaches the spurious check instead of the crash report.
        for (const Range& gone : g_retired)
            if (gone.hi) {
                lo = (std::min)(lo, gone.lo);
                hi = (std::max)(hi, gone.hi);
            }
        g_lo.store(lo, std::memory_order_release);
        g_hi.store(hi, std::memory_order_release);
    }

    std::uintptr_t block_va(std::size_t b) const { return (first_block_ + b) * kBlock; }
    void block_pages(std::size_t b, std::size_t& p0, std::size_t& p1) const {
        const std::uintptr_t a = (std::max)(block_va(b), lo_), e = (std::min)(block_va(b) + kBlock, hi_);
        p0 = (a - lo_) / kPage;
        p1 = (e - lo_) / kPage;
    }

    // Pages [p0, p1) of block b read-only (g_lock held).
    bool protect(std::size_t b, std::size_t p0, std::size_t p1) {
        DWORD old = 0;
        g_counters.protects.fetch_add(1, std::memory_order_relaxed);
        const DWORD ro = (rw_[b] & ~DWORD(0xff)) | PAGE_READONLY;
        if (VirtualProtect(reinterpret_cast<void*>(lo_ + p0 * kPage), (p1 - p0) * kPage, ro, &old)) return true;
        g_counters.protect_fails.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    // Arms block b (g_lock held): its mapping generation before and after the protect must match, else the block
    // stays NeedArm (a remap ran meanwhile; its pages were flagged for this sync anyway).
    void arm_block_locked(std::size_t b, std::size_t p0, std::size_t p1) {
        const std::uint64_t g0 = g_gen ? g_gen(block_va(b)) : 0;
        if (g0 & 0xff) return;  // a mapping change in progress: next time
        // The block's protection to give back: read-write (with its modifiers), as the title mapped it. A block left
        // partly read-only by an earlier arm keeps the protection recorded then.
        MEMORY_BASIC_INFORMATION m{};
        const bool known = VirtualQuery(reinterpret_cast<void*>(lo_ + p0 * kPage), &m, sizeof m) &&
                           m.State == MEM_COMMIT;
        if (known && (m.Protect & 0xff) == PAGE_READWRITE) rw_[b] = m.Protect;
        if (!known || !rw_[b] || ((m.Protect & 0xff) != PAGE_READWRITE && (m.Protect & 0xff) != PAGE_READONLY)) {
            // Not committed, or another protection: compared every time, retried a few times.
            if (++arm_fails_[b] >= 8) state_[b] = kUntracked;
            return;
        }
        if (!protect(b, p0, p1)) {
            if (++arm_fails_[b] >= 8) state_[b] = kUntracked;
            return;
        }
        for (std::size_t p = p0; p < p1; ++p) armed_[p] = 1;
        gen_[b] = g0;
        const std::uint64_t g1 = g_gen ? g_gen(block_va(b)) : 0;
        state_[b] = g1 == g0 ? kArmed : kNeedArm;
    }

    // Flagged page bitmap for emit (one bit per page), reused.
    void flag(std::size_t p) {
        if (flags_.size() < (pages_ + 63) / 64) flags_.assign((pages_ + 63) / 64, 0);
        flags_[p / 64] |= std::uint64_t(1) << (p % 64);
        ++mark_;
    }

    std::uint32_t emit(std::vector<std::uint32_t>& out) {
        const std::size_t heap_pages = (bytes_ + kPage - 1) / kPage;
        std::uint32_t n = 0;
        std::int64_t last = -1;
        const auto push = [&](std::size_t k) {
            if (k >= heap_pages || std::int64_t(k) <= last) return;
            out.push_back(std::uint32_t(k));
            last = std::int64_t(k);
            ++n;
        };
        // The heap-relative page that holds bytes of [cpu, lo) (the unaligned head: less than a page).
        if (lo_ > cpu_) push(0);
        if (mark_)
            for (std::size_t w = 0; w < flags_.size(); ++w) {
                std::uint64_t bits = flags_[w];
                flags_[w] = 0;
                while (bits) {
                    const unsigned i = unsigned(ctz64(bits));
                    bits &= bits - 1;
                    const std::size_t p = w * 64 + i;
                    const std::uintptr_t a = lo_ + p * kPage;
                    push((a - cpu_) / kPage);                // the heap page holding its first byte
                    push((a + kPage - 1 - cpu_) / kPage);    // and its last (another one when the heap is unaligned)
                }
            }
        // The unaligned tail [hi, cpu + bytes).
        if (hi_ < cpu_ + bytes_)
            for (std::size_t k = (hi_ - cpu_) / kPage; k <= (bytes_ - 1) / kPage; ++k) push(k);
        mark_ = 0;
        return n;
    }

    static int ctz64(std::uint64_t v) {
        unsigned long i = 0;
        _BitScanForward64(&i, v);
        return int(i);
    }

    std::uintptr_t cpu_ = 0, lo_ = 0, hi_ = 0;
    std::size_t bytes_ = 0, pages_ = 0, first_block_ = 0, blocks_ = 0;
    std::unique_ptr<std::uint8_t[]> dirty_, armed_, state_, arm_fails_;
    std::unique_ptr<std::uint64_t[]> gen_;
    std::unique_ptr<DWORD[]> rw_;
    std::vector<std::uint64_t> flags_;  // used by collect only (the caller serialises syncs)
    std::size_t mark_ = 0;
    std::size_t gpu_blocks_ = 0;  // blocks the GPU may write (g_gpu_write): compared every sync
    bool registered_ = false;
    // Guard mode (init_guard): per block 0 not guarded, 1 guarded, 2 resolved (not reported), 3 resolved and
    // reported; aliased (never guarded); the resolve's cause; the pool and shadow bytes it stands for.
    bool noaccess_ = false;
    std::unique_ptr<std::uint8_t[]> gstate_, alias_, cause_;
    std::unique_ptr<std::uint8_t*[]> pool_, shadow_;
    std::unique_ptr<std::uint8_t[]> ro_;       // guarded as GPU read-only (PROJECTL6_VRAM_MIRROR_SKIP_RO)
    std::unique_ptr<std::uint64_t[]> ro_gen_;  // the GPU-protection generation read before that class was found
    std::unique_ptr<std::uint8_t[]> rd_;       // left PAGE_READONLY (PROJECTL6_VRAM_MIRROR_RO_READABLE)
};

}  // namespace pl6::heap_track

namespace pl6::heap_track {
// Scoped begin_foreign / end_foreign around a GPU import of [va, va + bytes).
struct ForeignAccess {
    ForeignAccess(const void* va, std::size_t bytes)
        : on(Tracker::begin_foreign(reinterpret_cast<std::uintptr_t>(va), bytes)) {}
    ~ForeignAccess() {
        if (on) Tracker::end_foreign();
    }
    const bool on;
    ForeignAccess(const ForeignAccess&) = delete;
    ForeignAccess& operator=(const ForeignAccess&) = delete;
};

// PROJECTL6_HEAP_SYNC_TRACK_KERNEL (default 1; 0: off, kernel writes meet armed pages as before): the file shims (the
// title's ReadFile, DirectStorage's plain file reads into title memory) call guard_kernel_write before the read.
inline bool kernel_guard_on() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_HEAP_SYNC_TRACK_KERNEL", v, sizeof v) && v[0] == '0');
    }();
    return on;
}

// Before a kernel-mode write of [va, va + bytes) (what: the call, for the line): takes the blocks it may write out
// of the tracking (Tracker::before_kernel_write) and logs the first such writes. Keeps GetLastError.
inline void guard_kernel_write(const char* what, const void* va, std::size_t bytes) {
    if (!kernel_guard_on()) return;
    const DWORD error = GetLastError();
    const Tracker::KernelWrite k = Tracker::before_kernel_write(reinterpret_cast<std::uintptr_t>(va), bytes);
    if (k.armed_pages || k.blocks) {
        static std::atomic<unsigned> logged{0};
        const unsigned n = logged.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 32 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_HEAP_SYNC_TRACK: kernel write into %s: %s into %p + %zu bytes; %u armed "
                         "pages made writable, %u blocks no longer tracked (compared at every sync) (#%u)\n",
                         k.armed_pages ? "an armed page avoided" : "a tracked heap block (no page armed)", what, va,
                         bytes, k.armed_pages, k.blocks, n);
    }
    SetLastError(error);
}

// Before a kernel-mode read of [va, va + bytes) (the title's WriteFile): guarded blocks there go back to the title
// first (Tracker::before_kernel_read). Keeps GetLastError. No logging: the 10 s mirror line has the count.
inline void guard_kernel_read(const void* va, std::size_t bytes) {
    const DWORD error = GetLastError();
    Tracker::before_kernel_read(reinterpret_cast<std::uintptr_t>(va), bytes);
    SetLastError(error);
}

// After a file shim's call failed with `error`: an access error returned to the title (a kernel write into a page it
// could not write) is counted and its first ones logged. Keeps GetLastError.
inline void note_kernel_write_result(const char* what, const void* va, std::size_t bytes, DWORD error) {
    if (error != ERROR_NOACCESS && error != ERROR_INVALID_USER_BUFFER) return;
    const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(va);
    const bool in_heap = !(a + bytes <= g_lo.load(std::memory_order_acquire) || a >= g_hi.load(std::memory_order_acquire));
    const std::uint64_t n = g_counters.noaccess.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 32 || (n & (n - 1)) == 0)
        std::fprintf(stderr, "[rt] file: %s returned %s to the title: buffer %p + %zu bytes, %s (#%llu)\n", what,
                     error == ERROR_NOACCESS ? "ERROR_NOACCESS" : "ERROR_INVALID_USER_BUFFER", va, bytes,
                     in_heap ? "INSIDE a tracked descriptor heap" : "not in a tracked heap",
                     static_cast<unsigned long long>(n));
    SetLastError(error);
}
}  // namespace pl6::heap_track
