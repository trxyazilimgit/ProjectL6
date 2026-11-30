// Shim registry: reimplementations of console-only imports.
// Add a DLL by writing a xbox/<dll>.cpp with a SHIM_TABLE and listing it in CMakeLists.txt.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace rt::xmem {
// PROJECTL6_POOL_WATCH (loader/main.cpp): the base of the first XMemVirtualAlloc'd range with attributes 0x183 (the title heap
// of 1 GiB or more, which holds its small-object pool objects), 0 until there is one. Set once, by XMemVirtualAlloc.
inline std::atomic<std::uintptr_t> g_first_pool_heap{0};
// PROJECTL6_IMPORT_GEN: one word per 64 KiB page of host mapping changes, so a GPU host-pointer import can tell whether the
// pages under it were remapped while it was being made or after (run 162: a live import, a correct table entry and a
// committed page, and the GPU faulted reading it). Bits 0-7: changes in progress over the page (nesting depth),
// 8-31: generation (bumped when a change begins), 32-63: GetTickCount64() (low 32 bits) when the last change began.
// Every change of a page's host mapping wraps itself in a PageChange BEFORE it calls page_unmap_hook and keeps it
// until the new mapping is in place. The title's memory range [256 GiB, 384 GiB) has a word per page (16 MiB, only
// touched pages are ever backed); other addresses share 65536 hashed words (a change there may show on another page).
inline constexpr std::uintptr_t kPageGenLo = std::uintptr_t(256) << 30, kPageGenHi = std::uintptr_t(384) << 30;
inline std::atomic<std::uint64_t>& page_gen_word(std::uintptr_t va) {
    static std::atomic<std::uint64_t> direct[(kPageGenHi - kPageGenLo) >> 16];
    static std::atomic<std::uint64_t> hashed[1u << 16];
    if (va >= kPageGenLo && va < kPageGenHi) return direct[(va - kPageGenLo) >> 16];
    return hashed[((std::uint64_t(va) >> 16) * 0x9E3779B97F4A7C15ull) >> 48];
}
inline bool page_gen_exact(std::uintptr_t va) { return va >= kPageGenLo && va < kPageGenHi; }
inline void page_change_begin(std::uintptr_t lo, std::uintptr_t hi, std::uint32_t tick) {
    for (std::uintptr_t p = lo & ~std::uintptr_t(0xffff); p < hi; p += 0x10000) {
        std::atomic<std::uint64_t>& w = page_gen_word(p);
        std::uint64_t v = w.load(std::memory_order_relaxed);
        std::uint64_t next;
        do {
            const std::uint64_t depth = (v & 0xff) + 1 > 0xff ? 0xff : (v & 0xff) + 1;
            const std::uint64_t gen = ((v >> 8) + 1) & 0xffffff;
            next = (std::uint64_t(tick) << 32) | (gen << 8) | depth;
        } while (!w.compare_exchange_weak(v, next, std::memory_order_seq_cst, std::memory_order_relaxed));
    }
}
inline void page_change_end(std::uintptr_t lo, std::uintptr_t hi) {
    for (std::uintptr_t p = lo & ~std::uintptr_t(0xffff); p < hi; p += 0x10000) {
        std::atomic<std::uint64_t>& w = page_gen_word(p);
        std::uint64_t v = w.load(std::memory_order_relaxed);
        while ((v & 0xff) && !w.compare_exchange_weak(v, v - 1, std::memory_order_seq_cst, std::memory_order_relaxed)) {
        }
    }
}
// `tick`: GetTickCount64() (the callers have windows.h; this header does not).
struct PageChange {
    std::uintptr_t lo, hi;
    PageChange(std::uintptr_t l, std::uintptr_t h, std::uint64_t tick) : lo(l), hi(h) {
        page_change_begin(lo, hi, std::uint32_t(tick));
    }
    ~PageChange() { page_change_end(lo, hi); }
    PageChange(const PageChange&) = delete;
    PageChange& operator=(const PageChange&) = delete;
};

// Set by xmem.cpp when it is linked: writes into a physical page by its page number (see write_physical there).
// dstorage.cpp scatters DestinationIsPhysicalPages requests through it; null in builds without the xmem shim.
inline bool (*write_physical_hook)(std::uintptr_t frame, std::size_t offset, const void* data, std::size_t size) = nullptr;
// Set by the D3D12 layer: called (under xmem's lock) when the title unmaps a physical page or maps another page
// over it, so GPU imports of the old page are dropped. Null when nothing imports title pages.
inline void (*page_unmap_hook)(std::uintptr_t va, std::size_t bytes) = nullptr;
// Set by the console device (d3d12_xs): called (under xmem's lock) only when the title really unmaps a page or maps
// another one over it, not when xmem remaps a view of the same pages. Slot-133 textures placed there are released.
// Must not take a lock that is held around xmem calls, nor release resources inline.
inline void (*page_gone_hook)(std::uintptr_t va, std::size_t bytes) = nullptr;
// Set by xmem: makes [va, va + bytes) of mapped physical pages one host view when they are consecutive in one
// section, so a GPU host-pointer import can cover it (imports stop at a view's end). True when it is one view.
// Takes xmem's lock and calls page_unmap_hook: not to be called with a lock page_unmap_hook takes.
inline bool (*merge_range)(std::uintptr_t va, std::size_t bytes) = nullptr;
// Set by xmem.cpp: maps `count` 64 KiB pages at `va` to the physical pages mapped at `source` (0: unmaps them), the
// host side of the console queue's GPU page mappings (d3d12_xs queue slot 31). Returns the pages done. Takes xmem's
// lock and calls page_unmap_hook / page_gone_hook.
inline std::size_t (*alias_pages_hook)(std::uintptr_t va, std::uintptr_t source, std::size_t count) = nullptr;
// Set by xmem.cpp: the 64 KiB pages of title memory that got new bytes since the last call, as the addresses they
// show at: a physical page mapped there (XMemMapPhysicalPages, a GPU page map) or written through write_physical
// (DirectStorage), at every address it is mapped. Sorted, without duplicates. True when more changed than was kept
// (then everything counts as changed). Takes xmem's lock.
inline bool (*take_touched_pages)(std::vector<std::uintptr_t>& addresses) = nullptr;
// PROJECTL6_HEAP_SYNC_TRACK (vk/heap_track.h): set by xmem.cpp: starts (on) or ends watching [va, va + bytes) of title
// memory whose CPU writes are tracked by page protection. While a page there is watched, xmem reports through
// watched_page_hook (under its lock): writes into it through another mapping (write_physical; alias false), and its
// physical page being mapped at another address too (alias true; reported at once for pages already so). Takes
// xmem's lock: not to be called with a lock watched_page_hook takes.
inline void (*watch_range_hook)(std::uintptr_t va, std::size_t bytes, bool on) = nullptr;
// Set by the D3D12 layer (PROJECTL6_HEAP_SYNC_TRACK). Called under xmem's lock; takes only the tracker's own leaf lock.
inline void (*watched_page_hook)(std::uintptr_t va, std::size_t bytes, bool alias) = nullptr;
// Set by xmem.cpp (PROJECTL6_HEAP_SYNC_TRACK): 1 when the console protection the title gave [va, va + bytes) at XMemVirtualAlloc
// lets the GPU write part of it (PAGE_GRAPHICS_READWRITE or _EXECUTE_READWRITE), 0 when all of it is GPU read-only or
// no-access, -1 when part of it was not allocated through XMemVirtualAlloc. Takes a leaf lock of its own.
inline int (*gpu_write_hook)(std::uintptr_t va, std::size_t bytes) = nullptr;
// Bumped by xmem.cpp after every change of the records gpu_write_hook reads (PROJECTL6_VRAM_MIRROR_SKIP_RO: a class read
// after loading it stays true while it is unchanged).
inline std::atomic<std::uint64_t> gpu_access_gen{0};
// For a hang dump: who holds xmem's page-state lock, and since when ("xmem lock: free" ...). Null until xmem.cpp sets it.
inline std::string (*describe_lock)() = nullptr;
// Set by xmem.cpp: commits `bytes` of read-write memory where title memory goes (256..384 GiB, inside the GPU's
// title address window, so the translated shaders reach it at its own address), or anywhere when there is no room
// there. Null on failure. Used for memory the console hands out as CPU and GPU visible at one address (the console
// command list's upload allocations, d3d12_xs slot 148).
inline void* (*commit_title_memory_hook)(std::size_t bytes) = nullptr;
// PROJECTL6_ZERO_TEXTURES (d3d12, upload_urgent_layouts): what xmem knows of the 64 KiB pages of [va, va + bytes): pages
// with a physical page mapped (XMemMapPhysicalPages or a slot-31 GPU page map), those a slot-31 map put there, those
// inside a placeholder region with nothing mapped, and the rest; and how many got a DirectStorage write (through
// their address, or into the physical page mapped there), with the latest such write (low 32 bits of
// GetTickCount64, 0: none). Takes xmem's lock: not to be called with a lock page_unmap_hook takes.
struct PageCensus {
    std::uint32_t pages = 0, mapped = 0, gpu_alias = 0, placeholder = 0, other = 0, dstorage_va = 0,
                  dstorage_page = 0, last_dstorage = 0;
    std::uintptr_t first_page_number = 0;
};
inline void (*page_census_hook)(std::uintptr_t va, std::size_t bytes, PageCensus& out) = nullptr;
}  // namespace rt::xmem

// PROJECTL6_ZERO_TEXTURES: the last DirectStorage write into each 64 KiB page, by title address (memory destinations, the
// title range [256 GiB, 384 GiB)) and by physical page (DestinationIsPhysicalPages; index: page number / 16, the
// first 64 GiB of numbers): low 32 bits of GetTickCount64 | 1, 0 none. 12 MiB of zero-filled statics.
namespace rt::dstorage_dest {
inline constexpr std::size_t kVaPages = (rt::xmem::kPageGenHi - rt::xmem::kPageGenLo) >> 16;
inline constexpr std::size_t kPages = std::size_t(1) << 20;
inline std::atomic<std::uint32_t> va_tick[kVaPages];
inline std::atomic<std::uint32_t> page_tick[kPages];
inline void note_va(std::uintptr_t va, std::size_t bytes, std::uint64_t tick) {
    const std::uint32_t t = std::uint32_t(tick) | 1;
    for (std::uintptr_t p = va & ~std::uintptr_t(0xffff); p < va + bytes; p += 0x10000)
        if (p >= rt::xmem::kPageGenLo && p < rt::xmem::kPageGenHi)
            va_tick[(p - rt::xmem::kPageGenLo) >> 16].store(t, std::memory_order_relaxed);
}
inline void note_page(std::uintptr_t page_number, std::uint64_t tick) {
    const std::size_t i = std::size_t(page_number >> 4);
    if (i < kPages) page_tick[i].store(std::uint32_t(tick) | 1, std::memory_order_relaxed);
}
inline std::uint32_t va_written(std::uintptr_t page) {
    return page >= rt::xmem::kPageGenLo && page < rt::xmem::kPageGenHi
               ? va_tick[(page - rt::xmem::kPageGenLo) >> 16].load(std::memory_order_relaxed)
               : 0;
}
inline std::uint32_t page_written(std::uintptr_t page_number) {
    const std::size_t i = std::size_t(page_number >> 4);
    return i < kPages ? page_tick[i].load(std::memory_order_relaxed) : 0;
}
}  // namespace rt::dstorage_dest

namespace rt::shims {

struct Entry {
    const char* dll;   // lower-case, with .dll
    const char* name;  // export name, or "#ordinal"
    void* fn;
};

// Registers a static table at startup.
struct Table {
    Table(const Entry* entries, size_t count);
};

void* find(const std::string& dll_lower, const std::string& name);

// Whether the shims own a whole module: the registry serves names from it and it is not a host system DLL (kernel32,
// kernelbase, the CRTs, api-ms-* sets, vulkan-1) of which only a few functions are replaced. A title's
// LoadLibrary/GetModuleHandle of an owned module gets a pseudo-handle that GetProcAddress resolves through find()
// (library_loader.cpp). `dll_lower` is a lower-case file name with ".dll".
bool owns_dll(const std::string& dll_lower);

// What a call to an import that has no binding does. Chosen by the environment variable PROJECTL6_UNIMPLEMENTED
// (read once, on the first call):
//   log   (default)  print the name once and return 0, in rax and xmm0
//   fail             as log, but return E_NOTIMPL for imports classified as HRESULT-returning (classify_import)
//   stop             on the first call print the import, the caller's return address as module+RVA and rcx, rdx, r8,
//                    r9 as received; then break if a debugger is attached, else end the process with exit code 3
// Out parameters are never written in any mode.
enum class UnimplementedPolicy { Log, Fail, Stop };

// Whether an import is known to return an HRESULT. Judged by DLL and name only; see registry.cpp for the list and
// where each entry comes from. Unknown imports are Other.
enum class ReturnClass { HResult, Other };

inline constexpr uint32_t kENotImpl = 0x80004001u;  // E_NOTIMPL

// "log", "fail" or "stop", any case. Empty or null is log without complaint; anything else is log with *valid = false.
UnimplementedPolicy parse_unimplemented_policy(const char* text, bool* valid = nullptr);
UnimplementedPolicy unimplemented_policy();
void set_unimplemented_policy(UnimplementedPolicy policy);  // overrides the environment (tests)
ReturnClass classify_import(const std::string& dll, const std::string& name);

// Resolves an address to a mapped module for the `stop` message. A Loader registers itself; `fn` returns true and
// fills the module's file name and the address's RVA when the address is inside one of its modules.
using ModuleLookup = bool (*)(void* ctx, uint64_t address, std::string& module, uint32_t& rva);
void add_module_lookup(void* ctx, ModuleLookup fn);
// "a.dll+0x1234" for an address inside a mapped module, "host:ntdll.dll+0x1234" inside a host module, else the bare
// address in hex. Used by the startup trace (startup_trace.h).
std::string module_offset(uint64_t address);
void remove_module_lookup(void* ctx);

// The base of the mapped module holding `address`, through the same lookups. False if no live Loader maps it.
bool mapped_image_base(uint64_t address, uint64_t& base);

// Run-time LoadLibrary / GetModuleHandle / GetProcAddress / FreeLibrary for bundled package DLLs managed by a live
// Loader. Registered in Loader::Loader and removed in Loader::~Loader.
struct BundledModuleOps {
    void* (*find_loaded)(void* ctx, const std::string& dll_lower);
    void* (*load_bundled)(void* ctx, const std::string& dll_lower, uint32_t flags, bool& handled);
    void* (*get_proc)(void* ctx, void* module, const std::string& sym, bool& owns_handle);
    bool (*owns_handle)(void* ctx, void* module);
};
void add_bundled_loader(void* ctx, const BundledModuleOps* ops);
void remove_bundled_loader(void* ctx);

void* find_loaded_bundled_module(const std::string& dll_lower);
void* load_bundled_module(const std::string& dll_lower, uint32_t flags, bool& handled);
void* get_bundled_proc_address(void* module, const std::string& sym, bool& owns_handle);
bool owns_bundled_module_handle(void* module);

// Test seam: called at the top of every unimplemented-import call with the address of rt_unimplemented's return
// address slot (so a test can check stack alignment) and from inside the call (so it can walk the stack).
using TestHook = void (*)(const void* return_address_slot);
void set_unimplemented_test_hook(TestHook hook);

// Makes a small thunk for an import with no binding; calling it follows the policy above. It passes the caller's
// return address and the first four argument registers through unchanged.
void* make_unimplemented_thunk(const std::string& dll, const std::string& name);

// Prints every unimplemented import that has been called.
void report_called_unimplemented();

}  // namespace rt::shims

#define SHIM_TABLE(id, ...)                                                       \
    static const ::rt::shims::Entry id##_entries[] = {__VA_ARGS__};               \
    static ::rt::shims::Table id##_table(id##_entries, sizeof(id##_entries) / sizeof(id##_entries[0]))
