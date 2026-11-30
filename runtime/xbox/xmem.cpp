// xmem.dll: the GDK's tracked allocator. Mapped onto the CRT's aligned heap and VirtualQueryEx.
//
// The measured ABI (docs from the clean-room spec) shows four imports:
//   XMemAlloc(size, attributes)
//   XMemFree(ptr, attributes)
//   XMemVirtualQuery(process, address, out64)
//   XMemGetWorkingSetStatistics(kind, out)   (kind 0x20000001 at all seven FSR call sites)
//
// ASSUMPTION: the attribute word is not decoded by the measured call sites (one passes 0x5e50000). Until a call
// site shows the alignment/type fields, every block is 64-byte aligned (covers cache lines and SIMD) and a size of
// zero is rounded up to one byte so the result is a stable, non-null pointer that XMemFree can release.
#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <windows.h>
#include <intrin.h>
#include <malloc.h>
#include <psapi.h>

#include "console_memory.h"
#include "../diag/owned_mutex.h"
#include "../diag/frame_times.h"  // PROJECTL6_FRAME_TIMES: lock_alias_pages_ms

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../loader/shims.h"
#include "../loader/startup_trace.h"

namespace {

constexpr size_t kAlign = 64;
constexpr size_t kNoSize = static_cast<size_t>(-1);  // XMemFree has no size field

// projectl6rt --trace FILE: the first XMemAlloc, XMemFree and XMemVirtualAlloc call for each distinct raw attribute word go to the
// startup trace as an "xmem_attributes" event (api, the word, the size for an allocation, the caller as module+RVA). The
// bits of the attribute word are not known yet; this records them from a real run without logging every allocation,
// which would fill the file. Off: one relaxed load per call.
void note_attributes(const char* api, uint64_t attributes, size_t size, const void* caller) {
    if (!rt::startup_trace::enabled()) return;
    static std::mutex mutex;
    static std::set<std::pair<std::string, uint64_t>> seen;
    {
        const std::lock_guard lock(mutex);
        if (!seen.insert({api, attributes}).second) return;
    }
    std::string fields = std::string("\"api\":\"") + api +
                         "\",\"attributes\":" + rt::startup_trace::quote(rt::startup_trace::hex(attributes));
    if (size != kNoSize) fields += ",\"size\":" + std::to_string(size);
    fields += ",\"caller\":" +
              rt::startup_trace::quote(rt::startup_trace::where(reinterpret_cast<uint64_t>(caller)));
    rt::startup_trace::event("xmem_attributes", fields);
}

// A failed allocation is logged (first 32, then every power of two) with its caller: a title that runs out of a
// pool hands a null resource on, and the crash comes far from the cause.
void note_alloc_failure(const char* what, SIZE_T size, ULONGLONG attributes, DWORD type, DWORD protect, void* caller) {
    const DWORD error = GetLastError();  // the caller's error code survives the logging
    static std::atomic<unsigned> failures{0};
    const unsigned n = failures.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 32 || (n & (n - 1)) == 0)
        std::fprintf(stderr, "[rt] xmem: %s FAILED #%u: %llu bytes, attributes 0x%llx, type 0x%lx, protect 0x%lx, "
                     "error %lu, caller %s\n", what, n, static_cast<unsigned long long>(size),
                     static_cast<unsigned long long>(attributes), static_cast<unsigned long>(type),
                     static_cast<unsigned long>(protect), error,
                     rt::startup_trace::where(reinterpret_cast<uint64_t>(caller)).c_str());
    SetLastError(error);
}

void* __stdcall XMemAlloc(size_t size, uint64_t attributes) {
    note_attributes("XMemAlloc", attributes, size, _ReturnAddress());
    void* p = _aligned_malloc(size ? size : 1, kAlign);
    if (!p) note_alloc_failure("XMemAlloc", size, attributes, 0, 0, _ReturnAddress());
    return p;
}

void __stdcall XMemFree(void* p, uint64_t attributes) {
    note_attributes("XMemFree", attributes, kNoSize, _ReturnAddress());
    _aligned_free(p);
}

// XMemAllocDefault / XMemFreeDefault: the GDK's own allocator, which a title's allocation hooks (the executable's
// __XMemAllocationHooks__ export) fall back to. The retail executable's default hook node for every allocator id
// tail-calls XMemAllocDefault (RVA 0x4deb540 -> import thunk 0x5f3fd40). Same block as XMemAlloc.
void* __stdcall XMemAllocDefault(size_t size, uint64_t attributes) {
    note_attributes("XMemAllocDefault", attributes, size, _ReturnAddress());
    void* p = _aligned_malloc(size ? size : 1, kAlign);
    if (!p) note_alloc_failure("XMemAllocDefault", size, attributes, 0, 0, _ReturnAddress());
    return p;
}

void __stdcall XMemFreeDefault(void* p, uint64_t attributes) {
    note_attributes("XMemFreeDefault", attributes, kNoSize, _ReturnAddress());
    _aligned_free(p);
}

// Measured call sites pass a zeroed 64-byte structure. Only the MEMORY_BASIC_INFORMATION-compatible prefix is
// known: callers read at least the base and size fields. Fill that prefix from VirtualQueryEx and zero the rest.
constexpr size_t kVirtualQueryOutSize = 64;
static_assert(sizeof(MEMORY_BASIC_INFORMATION) <= kVirtualQueryOutSize,
              "the 64-byte XMemVirtualQuery output must hold MEMORY_BASIC_INFORMATION");

// Returns the number of bytes written (the VirtualQuery convention) or 0 on failure. The exact return type and the
// meaning of every output field are not fully known; callers in the package only test for success.
SIZE_T __stdcall XMemVirtualQuery(HANDLE process, const void* address, void* out) {
    if (!out) return 0;
    std::memset(out, 0, kVirtualQueryOutSize);
    if (!address) return 0;

    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[rt] xmem: XMemVirtualQuery: fields after MEMORY_BASIC_INFORMATION are unknown; "
                     "the 64-byte output is zero-filled there\n");
    }

    // A null handle means the current process; GetCurrentProcess() is the (HANDLE)-1 pseudo handle.
    HANDLE target = process ? process : GetCurrentProcess();
    MEMORY_BASIC_INFORMATION info{};
    SIZE_T written = VirtualQueryEx(target, address, &info, sizeof(info));
    if (!written) return 0;

    std::memcpy(out, &info, written < kVirtualQueryOutSize ? written : kVirtualQueryOutSize);
    return written;
}

// BOOL XMemGetWorkingSetStatistics(UINT32 kind, XMEM_WORKING_SET_STATISTICS* stats). Measured at all seven call sites
// in amd_fidelityfx_upscaler_xbox.dll (build A; calls at RVAs 0x26b3, 0x2ea1, 0x39a9, 0x7452, 0x74d2, 0x7568,
// 0x75b1): ECX is the constant 0x20000001 (its meaning is not known) and RDX points at a stack buffer (0x80 bytes
// where the frame shows it). The caller reads a 64-bit size at +8 and treats a zero return as "no data". Taking the
// pointer from the first argument wrote to address 0x20000001.
// The measured FSR sites establish argument shape, kind and the 64-bit working-set read at +8; +0's title-total memory
// limit interpretation is inferred from other Series implementations (xcl, xbox-emulator) and title engine telemetry
// sizing memory pools (RT-220). Note that if GlobalMemoryStatusEx reports 0 physical memory, XMem falls back to the
// 12 GiB title limit, whereas XSystemGetAppMemoryUsageLimit remains 0.
BOOL __stdcall XMemGetWorkingSetStatistics(uint32_t /*kind*/, void* stats) {
    if (!stats) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[rt] xmem: XMemGetWorkingSetStatistics(nullptr) -> FALSE\n");
        }
        return FALSE;
    }

    PROCESS_MEMORY_COUNTERS pmc{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return FALSE;

    // The console's title memory, not the host's RAM (console_memory.h).
    uint64_t total_memory = rt::console_memory::title_limit();

    uint8_t* bytes = static_cast<uint8_t*>(stats);
    std::memset(bytes, 0, 16);
    std::memcpy(bytes + 0, &total_memory, sizeof(total_memory));
    uint64_t working_set = pmc.WorkingSetSize;
    std::memcpy(bytes + 8, &working_set, sizeof(working_set));
    return TRUE;
}

// The console's allocation type selects the page size with bits the host reads differently, so they are never
// forwarded as Win32 flags:
//   MEM_LARGE_PAGES (0x20000000) alone                        2 MiB pages
//   MEM_LARGE_PAGES | MEM_PHYSICAL (0x20400000)               64 KiB pages
//   MEM_4MB_PAGES (0x80000000), with or without MEM_LARGE_PAGES  4 MiB pages
// Values: the GDK's names as read in OpenScarlett (include/openscarlett/kernel/kernelx_abi.h, MIT) and xbox-emulator
// (crates/compat/xmem/src/virt.rs, GPL-3.0-or-later), which also picked this approach: on the host, MEM_LARGE_PAGES
// needs SeLockMemoryPrivilege and MEM_4MB_PAGES is rejected outright, so the shim serves every page size from
// ordinary pages and keeps what a title can see of the page size: the base is aligned to it and the region is a
// whole number of pages. The host still pages 4 KiB at a time underneath, which a title cannot observe except through
// TLB timing. Any other combination of these bits fails with ERROR_INVALID_PARAMETER.
constexpr DWORD kXmemLargePages = 0x20000000;
constexpr DWORD kXmemPhysical = 0x00400000;
constexpr DWORD kXmem64kPages = kXmemLargePages | kXmemPhysical;
constexpr DWORD kXmem4MbPages = 0x80000000;
constexpr DWORD kXmemPageModeMask = kXmem64kPages | kXmem4MbPages;
constexpr SIZE_T kXmemPageSize64k = 0x10000;
constexpr SIZE_T kXmemPageSize2M = 0x200000;
constexpr SIZE_T kXmemPageSize4M = 0x400000;
constexpr DWORD kVirtualAllocOperations = MEM_COMMIT | MEM_RESERVE | MEM_RESET | MEM_RESET_UNDO;
constexpr DWORD kXmemHostAllocationTypeMask = kVirtualAllocOperations | MEM_TOP_DOWN | MEM_WRITE_WATCH;
// Console-only allocation annotations (#3390). Preserve the caller's ordinary Win32 protection bits.
constexpr DWORD kConsoleAllocationTags = 0x10000000 | 0x40000000;  // MEM_GRAPHICS | MEM_TITLE
constexpr DWORD kConsoleProtectionTag = 0x04000000;
// The Win32 placeholder bits, as the retail executable uses them (measured, RVA 0x1e86440, the descriptor-heap pool):
//   XMemVirtualAlloc(null, 185 MiB, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER (0x42000), attributes 0x7, PAGE_NOACCESS);
//   VirtualFree(part, size, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER (0x8002)) four times: split into five placeholders;
//   XMemVirtualAlloc(part, size, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER (0x4000) | 64 KiB pages, 0x27, 0x1004 ...);
//   XMemAllocatePhysicalPages + XMemMapPhysicalPages into the parts.
// VirtualFree is the host's, so the split is real; the reservation that replaces a placeholder is left a placeholder
// here (the physical-page mapper maps its views over placeholders). MEM_REPLACE_PLACEHOLDER outside a placeholder made
// by this shim is dropped, as before: the mapper converts a reserve-only range on first use.
constexpr DWORD kConsoleReserveHint = MEM_REPLACE_PLACEHOLDER;
// PAGE_GRAPHICS_NOACCESS (0x800) through PAGE_GRAPHICS_NOCACHE (0x40000): the GPU half of a console protection word.
constexpr DWORD kGraphicsProtectionMask = 0x0007F800;
constexpr DWORD kCpuProtectionMask = 0xFF;  // PAGE_NOACCESS .. PAGE_EXECUTE_WRITECOPY

// The guest page size the allocation type asks for, or 0 for the host's own pages. False for a combination that names
// no page size.
bool guest_page_size(DWORD allocation_type, SIZE_T& page) {
    switch (allocation_type & kXmemPageModeMask) {
        case 0: page = 0; return true;
        case kXmem64kPages: page = kXmemPageSize64k; return true;
        case kXmemLargePages: page = kXmemPageSize2M; return true;
        case kXmem4MbPages:
        case kXmem4MbPages | kXmemLargePages: page = kXmemPageSize4M; return true;
        default: return false;
    }
}

bool round_up_size(SIZE_T value, SIZE_T alignment, SIZE_T& rounded) {
    const SIZE_T max = (std::numeric_limits<SIZE_T>::max)();
    if (alignment == 0 || (alignment & (alignment - 1)) != 0 || value > max - (alignment - 1)) return false;
    rounded = (value + alignment - 1) & ~(alignment - 1);
    return true;
}

// A console protection word as the host reads it: the console tag and the GPU half (PAGE_GRAPHICS_*) are dropped,
// the CPU half and its modifiers (PAGE_GUARD, PAGE_NOCACHE, PAGE_WRITECOMBINE) are kept. Measured words: 0x801
// (graphics no-access, CPU no-access), 0x2004, 0x2404, 0x22004. A word with a GPU half and no CPU half gets
// PAGE_NOACCESS, or PAGE_READWRITE when the GPU may write: the D3D12 layer reads GPU memory from the CPU side.
DWORD host_protection(DWORD protect) {
    const DWORD graphics = protect & kGraphicsProtectionMask;
    DWORD host = protect & ~(kGraphicsProtectionMask | kConsoleProtectionTag);
    if (graphics != 0 && (host & kCpuProtectionMask) == 0) {
        const DWORD gpu_writes = PAGE_GRAPHICS_READWRITE | PAGE_GRAPHICS_EXECUTE_READWRITE;
        host |= (graphics & gpu_writes) ? PAGE_READWRITE : PAGE_NOACCESS;
    }
    // Pages the GPU reads are imported into Vulkan (VK_EXT_external_memory_host), and the NVIDIA driver refuses a
    // host range that is not writable: measured (26.11, a probe outside the game) vkAllocateMemory returns
    // VK_ERROR_OUT_OF_DEVICE_MEMORY for committed PAGE_NOACCESS and PAGE_READONLY pages and for an empty placeholder,
    // and imports 8 GiB of 64 KiB section views and aliases without a failure. So a word with a GPU half and a
    // no-access or read-only CPU half (GPU-only and CPU-read-only resources) left those pages unimportable: the
    // GPU read the window's shared scratch page instead (Series S run 7: "import ... failed in vkAllocateMemory
    // (VkResult -2)" from ~3.2 GiB on). Such pages are writable on the host now; the title does not write them,
    // and a stray write no longer faults. PROJECTL6_XMEM_GPU_WRITABLE=0 keeps the old protection.
    static const bool gpu_writable = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_XMEM_GPU_WRITABLE", v, sizeof v) && v[0] == '0');
    }();
    // GPU access: PAGE_GRAPHICS_READONLY .. PAGE_GRAPHICS_EXECUTE_READWRITE (not NOACCESS 0x800, not the modifiers).
    if (gpu_writable && (graphics & 0x1F000u) != 0) {
        const DWORD cpu = host & kCpuProtectionMask;
        DWORD upgraded = cpu;
        if (cpu == PAGE_NOACCESS || cpu == PAGE_READONLY) upgraded = PAGE_READWRITE;
        else if (cpu == PAGE_EXECUTE || cpu == PAGE_EXECUTE_READ) upgraded = PAGE_EXECUTE_READWRITE;
        host = (host & ~kCpuProtectionMask) | upgraded;
    }
    // Write-combined and uncached pages make every plain CPU read uncached (about 45 MB/s measured). They are kept
    // by default: with them dropped (19e9f2268) the GPU imports of the title's pages (VK_EXT_external_memory_host)
    // failed after about 1.1 GiB in the Series S runs, against 3.8 GiB with them. The D3D12 layer reads them with
    // streaming loads instead (read_title_bytes). PROJECTL6_XMEM_WRITECOMBINE=0 drops them. That 1.1 GiB was most
    // likely not a limit: one import of an unpinnable range makes every later allocation of the device fail until
    // a free (d3d12/vk/device_vk.cpp, PROJECTL6_IMPORT_FAIL_RESET), and cached private and section pages import
    // as well as write-combined ones in a test process. To be tried with =0 now.
    static const bool keep_combining = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_XMEM_WRITECOMBINE", v, sizeof v) && v[0] == '0');
    }();
    if (!keep_combining) host &= ~DWORD(PAGE_WRITECOMBINE | PAGE_NOCACHE);
    return host;
}

// VirtualAlloc2, MapViewOfFile3 and UnmapViewOfFile2 (Windows 10 1803 and later; Wine has them too) are looked up
// rather than imported so the runtime still loads where they are missing. PROJECTL6_XMEM_NO_VIRTUALALLOC2 (any value)
// makes the shim behave as if VirtualAlloc2 were missing, so the test suite runs the fallback below as well
// (xmem_probe).
using VirtualAlloc2Fn = PVOID(WINAPI*)(HANDLE, PVOID, SIZE_T, ULONG, ULONG, MEM_EXTENDED_PARAMETER*, ULONG);
using MapViewOfFile3Fn = PVOID(WINAPI*)(HANDLE, HANDLE, PVOID, ULONG64, SIZE_T, ULONG, ULONG,
                                        MEM_EXTENDED_PARAMETER*, ULONG);
using UnmapViewOfFile2Fn = BOOL(WINAPI*)(HANDLE, PVOID, ULONG);

FARPROC kernelbase_proc(const char* name) {
    HMODULE kernelbase = GetModuleHandleW(L"kernelbase.dll");
    return kernelbase ? GetProcAddress(kernelbase, name) : nullptr;
}

VirtualAlloc2Fn virtual_alloc2() {
    static const VirtualAlloc2Fn fn = []() -> VirtualAlloc2Fn {
        if (pl6_env::GetW(L"PROJECTL6_XMEM_NO_VIRTUALALLOC2", nullptr, 0) != 0) return nullptr;
        return reinterpret_cast<VirtualAlloc2Fn>(reinterpret_cast<void*>(kernelbase_proc("VirtualAlloc2")));
    }();
    return fn;
}

// The physical-page mapper needs VirtualAlloc2 even when PROJECTL6_XMEM_NO_VIRTUALALLOC2 hides it from the aligned
// reservation path: placeholders have no fallback.
VirtualAlloc2Fn placeholder_alloc2() {
    static const VirtualAlloc2Fn fn =
        reinterpret_cast<VirtualAlloc2Fn>(reinterpret_cast<void*>(kernelbase_proc("VirtualAlloc2")));
    return fn;
}

MapViewOfFile3Fn map_view_of_file3() {
    static const MapViewOfFile3Fn fn =
        reinterpret_cast<MapViewOfFile3Fn>(reinterpret_cast<void*>(kernelbase_proc("MapViewOfFile3")));
    return fn;
}

UnmapViewOfFile2Fn unmap_view_of_file2() {
    static const UnmapViewOfFile2Fn fn =
        reinterpret_cast<UnmapViewOfFile2Fn>(reinterpret_cast<void*>(kernelbase_proc("UnmapViewOfFile2")));
    return fn;
}

// The console's GPU addresses are 40 bits, and a title uses its CPU addresses as GPU addresses. XboxBvhBuilder.dll
// checks it: BuildRaytracingAccelerationStructure throws E_INVALIDARG ("DestAccelerationStructureData can not have more
// than 40b of address set", XboxBvhBuilder+0xc900) for any address at or above 1 << 40, and Windows' randomized
// bottom-up allocations land at 0x1ab'xxxx'xxxx and up (run 40: attributes 0x283 pool at 0x1b3e7800000, BVH destination
// 0x1b400000000 -> C++ exception from game+0xfe4ff2). New regions without an address therefore go to
// [kConsoleAddressLow, kConsoleAddressLimit) = [256 GiB, 384 GiB) with VirtualAlloc2's address requirements:
//   - below 1 TiB, for the 40-bit check;
//   - 128 GiB wide, so the D3D12 layer's 256 GiB title address window (d3d12/vk/device_vk.cpp, TitleWindow: centred
//     on the first range a resource is placed in) covers all of it wherever that first range is;
//   - at 256 GiB or more, so that window starts at 128 GiB or more and never takes in the arena's VAs below 4 GiB
//     (translated shaders look an address up in the window first; a window at 0 would send arena VAs to its pages).
// When that fails (no VirtualAlloc2, or no room), the old placement is used and logged. PROJECTL6_XMEM_ANY_ADDRESS=1
// turns this off.
constexpr ULONG_PTR kConsoleAddressLow = ULONG_PTR(256) << 30;
constexpr ULONG_PTR kConsoleAddressLimit = ULONG_PTR(384) << 30;
static_assert(kConsoleAddressLimit <= (ULONG_PTR(1) << 40), "console GPU addresses are 40 bits");

bool place_below_console_limit() {
    static const bool yes = [] {
        char v[8] = {};
        return !(pl6_env::GetA("PROJECTL6_XMEM_ANY_ADDRESS", v, sizeof v) && v[0] == '1');
    }();
    return yes;
}

// Held exclusively across ensure_placeholder's release and re-reserve of a range, and shared by every allocation
// placed in [kConsoleAddressLow, kConsoleAddressLimit). Those allocations take the lowest free range there, which is
// exactly the hole a release leaves: run 41 lost a reservation in that gap ("could not re-reserve 0x407e4a0000.. as a
// placeholder (error 487)"), XMemMapPhysicalPages failed, the title hit its int3 at +0x2216a27 and then wrote to the
// reserve-only page (+0x25a2277). A leaf lock: nothing else is taken while it is held. An SRWLOCK, no TLS.
SRWLOCK console_range_lock = SRWLOCK_INIT;

// VirtualAlloc2(nullptr, ...) inside [kConsoleAddressLow, kConsoleAddressLimit); nullptr (and the host's error) when it cannot.
void* alloc_below_console_limit(SIZE_T size, SIZE_T alignment, ULONG type, ULONG protect) {
    if (!place_below_console_limit()) return nullptr;
    const VirtualAlloc2Fn alloc2 = placeholder_alloc2();
    if (!alloc2) return nullptr;
    struct Shared {
        Shared() { AcquireSRWLockShared(&console_range_lock); }
        ~Shared() { ReleaseSRWLockShared(&console_range_lock); }
    } const shared;
    MEM_ADDRESS_REQUIREMENTS requirements{};
    requirements.Alignment = alignment > 0x10000 ? alignment : 0;
    requirements.LowestStartingAddress = reinterpret_cast<void*>(kConsoleAddressLow);
    requirements.HighestEndingAddress = reinterpret_cast<void*>(kConsoleAddressLimit - 1);
    MEM_EXTENDED_PARAMETER parameter{};
    parameter.Type = MemExtendedParameterAddressRequirements;
    parameter.Pointer = &requirements;
    void* const p = alloc2(GetCurrentProcess(), nullptr, size, type, protect, &parameter, 1);
    if (!p) {
        static std::atomic<unsigned> shown{0};
        if (shown.fetch_add(1, std::memory_order_relaxed) < 8)
            std::fprintf(stderr, "[rt] xmem: no room in 256..384 GiB for 0x%zx bytes (type 0x%lx, error %lu); "
                                 "placing it anywhere\n", static_cast<size_t>(size), type, GetLastError());
    }
    return p;
}

// A new region of `size` bytes (a multiple of `alignment`) whose base is a multiple of `alignment`, which is larger than
// the host's 64 KiB allocation granularity. Without VirtualAlloc2, or when it refuses the alignment parameter, reserve
// `size + alignment` to find a free range, release it and reserve the aligned part of it; another thread can take
// that range in between, so try again a bounded number of times (the method of xbox-emulator's reserve_aligned in
// crates/compat/xmem/src/sys.rs). Each region is a single host allocation, so VirtualFree(base, 0, MEM_RELEASE) and
// VirtualQuery see exactly what was returned.
void* reserve_aligned(SIZE_T size, SIZE_T alignment, DWORD host_type, DWORD protect) {
    if (void* p = alloc_below_console_limit(size, alignment, host_type | MEM_RESERVE, protect)) return p;
    if (const VirtualAlloc2Fn alloc2 = virtual_alloc2()) {
        MEM_ADDRESS_REQUIREMENTS requirements{};
        requirements.Alignment = alignment;
        MEM_EXTENDED_PARAMETER parameter{};
        parameter.Type = MemExtendedParameterAddressRequirements;
        parameter.Pointer = &requirements;
        if (void* p = alloc2(GetCurrentProcess(), nullptr, size, host_type | MEM_RESERVE, protect, &parameter, 1)) {
            return p;
        }
        // Only a refused parameter can mean an older host without alignment support; anything else is final.
        if (GetLastError() != ERROR_INVALID_PARAMETER) return nullptr;
    }

    if (size > (std::numeric_limits<SIZE_T>::max)() - alignment) {
        SetLastError(ERROR_NOT_ENOUGH_MEMORY);
        return nullptr;
    }
    const SIZE_T probe_size = size + alignment;
    for (int attempt = 0; attempt < 64; ++attempt) {
        void* const probe = VirtualAlloc(nullptr, probe_size, MEM_RESERVE | (host_type & MEM_TOP_DOWN), PAGE_NOACCESS);
        if (!probe) return nullptr;
        const uintptr_t start = reinterpret_cast<uintptr_t>(probe);
        uintptr_t aligned = (start + alignment - 1) & ~(static_cast<uintptr_t>(alignment) - 1);
        // Top-down: take the highest aligned base inside the probe, as the host would have.
        if (host_type & MEM_TOP_DOWN) aligned = (start + alignment) & ~(static_cast<uintptr_t>(alignment) - 1);
        VirtualFree(probe, 0, MEM_RELEASE);
        if (void* p = VirtualAlloc(reinterpret_cast<void*>(aligned), size, host_type | MEM_RESERVE, protect)) return p;
        const DWORD error = GetLastError();
        if (error != ERROR_INVALID_ADDRESS) return nullptr;  // anything but losing the race is final
    }
    SetLastError(ERROR_NOT_ENOUGH_MEMORY);
    return nullptr;
}

// XMemVirtualAlloc's and a title's VirtualAlloc's common part. `default_operation`: no MEM_RESERVE/MEM_COMMIT/MEM_RESET
// bit means reserve and commit (XMemVirtualAlloc); a title's VirtualAlloc requires an operation, as on Win32.
// `protect` is already in host form (host_protection).
void* console_virtual_alloc(void* address, SIZE_T size, DWORD allocation_type, DWORD protect, bool default_operation) {
    if (size == 0) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return nullptr;
    }
    allocation_type &= ~kConsoleAllocationTags;
    if ((allocation_type & kConsoleReserveHint) && (allocation_type & MEM_RESERVE) &&
        ((allocation_type & kXmemPageModeMask) || !(allocation_type & MEM_COMMIT))) {
        allocation_type &= ~kConsoleReserveHint;
    }
    SIZE_T guest_page = 0;
    if (!guest_page_size(allocation_type, guest_page)) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return nullptr;
    }

    const DWORD unsupported = allocation_type & ~(kXmemHostAllocationTypeMask | kXmemPageModeMask);
    if (unsupported != 0) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return nullptr;
    }

    DWORD host_type = allocation_type & kXmemHostAllocationTypeMask;
    if ((host_type & kVirtualAllocOperations) == 0) {
        if (!default_operation) {
            SetLastError(ERROR_INVALID_PARAMETER);
            return nullptr;
        }
        host_type |= MEM_RESERVE | MEM_COMMIT;
    }

    SYSTEM_INFO system_info{};
    GetSystemInfo(&system_info);
    const SIZE_T page_granularity = guest_page ? guest_page : system_info.dwPageSize;
    const SIZE_T base_granularity =
        guest_page ? guest_page
                   : ((host_type & MEM_RESERVE) ? system_info.dwAllocationGranularity : system_info.dwPageSize);
    if (page_granularity == 0 || (page_granularity & (page_granularity - 1)) != 0 || base_granularity == 0 ||
        (base_granularity & (base_granularity - 1)) != 0) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return nullptr;
    }

    if (address != nullptr) {
        // Round the range out to whole guest pages: a commit inside a 2 MiB reservation commits that whole page. The
        // page size comes from this call's bits; nothing remembers the page size a region was reserved with.
        const uintptr_t requested = reinterpret_cast<uintptr_t>(address);
        const uintptr_t max = (std::numeric_limits<uintptr_t>::max)();
        if (size > max - requested) {
            SetLastError(ERROR_INVALID_PARAMETER);
            return nullptr;
        }
        const uintptr_t requested_end = requested + size;
        const uintptr_t base = requested & ~(static_cast<uintptr_t>(base_granularity) - 1);
        if (requested_end > max - (static_cast<uintptr_t>(page_granularity) - 1)) {
            SetLastError(ERROR_INVALID_PARAMETER);
            return nullptr;
        }
        const uintptr_t end = (requested_end + static_cast<uintptr_t>(page_granularity) - 1) &
                              ~(static_cast<uintptr_t>(page_granularity) - 1);
        address = reinterpret_cast<void*>(base);
        size = static_cast<SIZE_T>(end - base);
    } else if (guest_page != 0 && !round_up_size(size, page_granularity, size)) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return nullptr;
    }

    // A new region with pages coarser than the host's 64 KiB allocation granularity needs an aligned reservation.
    // (MEM_COMMIT without MEM_RESERVE and no address also makes a new region on Win32.) MEM_RESET with no address is
    // left to the host to refuse.
    if (address == nullptr && guest_page > system_info.dwAllocationGranularity &&
        (host_type & (MEM_RESERVE | MEM_COMMIT))) {
        return reserve_aligned(size, guest_page, host_type, protect);
    }
    if (address == nullptr && (host_type & (MEM_RESERVE | MEM_COMMIT))) {
        const DWORD type = (host_type & MEM_COMMIT) ? (host_type | MEM_RESERVE) : host_type;
        if (void* p = alloc_below_console_limit(size, 0, type, protect)) return p;
    }
    // PROJECTL6_IMPORT_REGIONS: a MEM_RESET (or MEM_RESET_UNDO) reaching the host inside the title's GPU window range, which
    // host-pointer imports may cover (the pages stay mapped and committed; their contents may be dropped and
    // re-zeroed when the pager wants them), counted and logged at each power of two, so a run shows whether this path
    // is taken at all.
    if ((host_type & (MEM_RESET | MEM_RESET_UNDO)) && address) {
        const auto lo = reinterpret_cast<std::uintptr_t>(address);
        if (lo < rt::xmem::kPageGenHi && lo + size > rt::xmem::kPageGenLo) {
            static std::atomic<unsigned> resets{0};
            const unsigned n = resets.fetch_add(1, std::memory_order_relaxed) + 1;
            if ((n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] xmem: PROJECTL6_IMPORT_REGIONS: %u MEM_RESET%s call(s) on the GPU window range, "
                             "the last on %p + 0x%zx (the host may drop those pages' contents)\n", n,
                             (host_type & MEM_RESET_UNDO) ? "_UNDO" : "", address, static_cast<size_t>(size));
        }
    }
    return VirtualAlloc(address, size, host_type, protect);
}

// projectl6rt --trace FILE / stderr: the first XMemVirtualAlloc for each distinct (attributes, type, protect) word, so a
// run records what the shim was asked for without logging every call.
void note_virtual_alloc(ULONGLONG attributes, DWORD allocation_type, DWORD protect, SIZE_T size, const void* caller) {
    static std::mutex mutex;
    static std::set<std::tuple<ULONGLONG, DWORD, DWORD>> seen;
    {
        const std::lock_guard lock(mutex);
        if (!seen.insert({attributes, allocation_type, protect}).second) return;
    }
    std::fprintf(stderr, "[rt] xmem: XMemVirtualAlloc attributes 0x%llx type 0x%lx protect 0x%lx (%zu bytes)\n",
                 static_cast<unsigned long long>(attributes), static_cast<unsigned long>(allocation_type),
                 static_cast<unsigned long>(protect), static_cast<size_t>(size));
    if (!rt::startup_trace::enabled()) return;
    rt::startup_trace::event(
        "xmem_attributes",
        std::string("\"api\":\"XMemVirtualAlloc\",\"attributes\":") +
            rt::startup_trace::quote(rt::startup_trace::hex(attributes)) +
            ",\"type\":" + rt::startup_trace::quote(rt::startup_trace::hex(allocation_type)) +
            ",\"protect\":" + rt::startup_trace::quote(rt::startup_trace::hex(protect)) +
            ",\"size\":" + std::to_string(static_cast<uint64_t>(size)) + ",\"caller\":" +
            rt::startup_trace::quote(rt::startup_trace::where(reinterpret_cast<uint64_t>(caller))));
}

namespace physical {
void* reserve_placeholder(void* address, SIZE_T size, DWORD allocation_type);
bool inside_placeholder(uintptr_t va, SIZE_T size);
}  // namespace physical

void* xmem_virtual_alloc(void* address, SIZE_T size, DWORD allocation_type, ULONGLONG attributes, DWORD protect);

// PROJECTL6_HEAP_SYNC_TRACK: the GPU half of each XMemVirtualAlloc'd range's console protection, so the D3D12 layer can tell
// title memory the GPU may write (PAGE_GRAPHICS_READWRITE 0x2000, PAGE_GRAPHICS_EXECUTE_READWRITE 0x10000) from memory
// it may only read: CPU write tracking cannot see GPU writes. A newer range replaces what it overlaps. Leaf lock.
namespace gpu_access {
std::mutex mutex;
std::map<uintptr_t, std::pair<uintptr_t, bool>> ranges;  // base -> (end, GPU may write)

void note(const void* base, SIZE_T size, DWORD protect) {
    if (!base || !size) return;
    const auto lo = reinterpret_cast<uintptr_t>(base), hi = lo + size;
    const bool gpu_write = (protect & (0x2000u | 0x10000u)) != 0;
    const std::lock_guard lock(mutex);
    auto it = ranges.upper_bound(lo);
    if (it != ranges.begin()) --it;
    while (it != ranges.end() && it->first < hi) {
        const uintptr_t b = it->first, e = it->second.first;
        const bool w = it->second.second;
        if (e <= lo) {
            ++it;
            continue;
        }
        it = ranges.erase(it);
        if (b < lo) ranges.emplace(b, std::make_pair(lo, w));
        if (e > hi) ranges.emplace(hi, std::make_pair(e, w));
    }
    ranges.emplace(lo, std::make_pair(hi, gpu_write));
    rt::xmem::gpu_access_gen.fetch_add(1, std::memory_order_acq_rel);  // after the records changed (under the lock)
}

// 1: part of [va, va + bytes) may be written by the GPU; 0: all of it is recorded GPU read-only or no-access;
// -1: part of it has no record.
int query(std::uintptr_t va, std::size_t bytes) {
    const std::lock_guard lock(mutex);
    uintptr_t at = va;
    const uintptr_t end = va + bytes;
    auto it = ranges.upper_bound(va);
    if (it != ranges.begin()) --it;
    for (; at < end; ++it) {
        if (it == ranges.end() || it->first > at) return -1;
        if (it->second.first <= at) continue;
        if (it->second.second) return 1;
        at = it->second.first;
    }
    return 0;
}
}  // namespace gpu_access

// Every reservation of 64 MiB or more is logged with its address (the first 64), so a title address can be placed in
// the region it belongs to (Series runs 30-35: kind-5 page releases with addresses outside the GPU page window).
void* WINAPI XMemVirtualAlloc(void* address, SIZE_T size, DWORD allocation_type, ULONGLONG attributes, DWORD protect) {
    void* const result = xmem_virtual_alloc(address, size, allocation_type, attributes, protect);
    gpu_access::note(result, size, protect);  // PROJECTL6_HEAP_SYNC_TRACK
    if (result && attributes == 0x183 && size >= (SIZE_T(1) << 30)) {  // PROJECTL6_POOL_WATCH: the first such heap
        std::uintptr_t none = 0;
        rt::xmem::g_first_pool_heap.compare_exchange_strong(none, reinterpret_cast<std::uintptr_t>(result));
    }
    if (size >= (SIZE_T(64) << 20)) {
        static std::atomic<unsigned> shown{0};
        if (shown.fetch_add(1, std::memory_order_relaxed) < 64)
            std::fprintf(stderr, "[rt] xmem: XMemVirtualAlloc(%p, 0x%zx, type 0x%lx, attributes 0x%llx, protect 0x%lx) "
                                 "-> %p .. %p\n", address, static_cast<size_t>(size),
                         static_cast<unsigned long>(allocation_type), static_cast<unsigned long long>(attributes),
                         static_cast<unsigned long>(protect), result,
                         result ? static_cast<void*>(static_cast<char*>(result) + size) : nullptr);
    }
    return result;
}

void* xmem_virtual_alloc(void* address, SIZE_T size, DWORD allocation_type, ULONGLONG attributes, DWORD protect) {
    // Host-backed support covers ordinary, 64 KiB, 2 MiB and 4 MiB guest pages (#4531). The attribute word (memory
    // type, GPU access; measured 0x3, 0x21, 0x23, 0x27, 0x181, 0x183, 0x283) has no host meaning: the host has one
    // memory pool, so it is recorded once per value and not otherwise used. #6709 accepted only its two reserve-only
    // pairs; the retail executable's static initializers also commit 2 MiB pools with the other words (#6824).
    if (size == 0) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return nullptr;
    }
    note_virtual_alloc(attributes, allocation_type, protect, size, _ReturnAddress());
    const DWORD operation = allocation_type & ~(kConsoleAllocationTags | kXmemPageModeMask);
    if ((operation & MEM_RESERVE_PLACEHOLDER) && (operation & MEM_RESERVE) && !(operation & MEM_COMMIT)) {
        return physical::reserve_placeholder(address, size, allocation_type);
    }
    if ((operation & MEM_REPLACE_PLACEHOLDER) && (operation & MEM_RESERVE) && !(operation & MEM_COMMIT) && address &&
        physical::inside_placeholder(reinterpret_cast<uintptr_t>(address), size)) {
        // A reservation that replaces (part of) a placeholder: the range stays a placeholder, which is what the
        // physical-page views are mapped over.
        return address;
    }
    void* p = console_virtual_alloc(address, size, allocation_type, host_protection(protect), true);
    if (!p) note_alloc_failure("XMemVirtualAlloc", size, attributes, allocation_type, protect, _ReturnAddress());
    return p;
}

UINT WINAPI XMemGetWriteWatch(DWORD flags, void* base_address, SIZE_T region_size, void** addresses, ULONG_PTR* count,
                              ULONG* granularity) {
    return GetWriteWatch(flags, base_address, region_size, addresses, count, granularity);
}

UINT WINAPI XMemResetWriteWatch(void* base_address, SIZE_T region_size) {
    return ResetWriteWatch(base_address, region_size);
}

// BOOL XMemTransferMemory(XMEM_TRANSFER_TYPE type, SIZE_T size). Its reference page and the XMEM_TRANSFER_TYPE enum
// page (gaming/gdk/docs/reference/system/xmem/{functions/xmemtransfermemory,enums/xmem_transfer_type}) are NDA
// topics on Microsoft Learn, so the shape comes from public code built against the GDK's xmem.h: Microsoft's
// XBOX-MonoGame-NetRumble sample (console/NetRumble.Bootstrap/Main.cpp) and FNA-XNA/NativeAOT-Xbox (Bootstrap/Main.cpp)
// both call `if (!XMemTransferMemory(XMemTransferTitleToSystem, additionalKernelPoolMemory))` with a `const size_t`,
// commented "Transfer additional memory to kernel pool" and "Must be multiples of 2MB sizes". So: two arguments, the
// enum (32 bits) in ECX and the size in RDX, and a zero return is failure. The public XLaunchNewGame page adds that
// "Memory transferred to the system using XMemTransferMemory (NDA topic) is persisted", and the game-save debugging
// page suggests it for E_OUTOFMEMORY "to transfer some memory to the system partition".
//
// On the console it moves budget between the title's partition and the system's. A PC has one pool and no budget
// split, so there is nothing to move: every direction and size returns TRUE and nothing is allocated or reserved. Not
// known (the pages are NDA): the numeric XMEM_TRANSFER_TYPE values, and whether the console refuses or rounds a size
// that is not a multiple of 2 MiB. Refusing would stop a title at startup (both samples return -1), while succeeding
// changes nothing here. TRUE is 1 in EAX, so it also reads as true if the real return type is a one-byte bool.
//
// projectl6rt --trace FILE: the first call for each distinct (type, size) pair goes to the startup trace as an
// "xmem_transfer" event with the caller as module+RVA, so a run with the executable records the values it passes.
BOOL WINAPI XMemTransferMemory(uint32_t type, SIZE_T size) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[rt] xmem: XMemTransferMemory(type %u, %zu bytes): a PC has no title/system memory partition; "
                     "returning TRUE without moving anything (logged once)\n",
                     type, static_cast<size_t>(size));
    }
    if (rt::startup_trace::enabled()) {
        static std::mutex mutex;
        static std::set<std::pair<uint32_t, uint64_t>> seen;
        bool first = false;
        {
            const std::lock_guard lock(mutex);
            first = seen.insert({type, static_cast<uint64_t>(size)}).second;
        }
        if (first) {
            rt::startup_trace::event(
                "xmem_transfer",
                "\"api\":\"XMemTransferMemory\",\"type\":" + std::to_string(type) +
                    ",\"size\":" + std::to_string(static_cast<uint64_t>(size)) + ",\"caller\":" +
                    rt::startup_trace::quote(
                        rt::startup_trace::where(reinterpret_cast<uint64_t>(_ReturnAddress()))));
        }
    }
    return TRUE;
}

// ---- Physical pages ---------------------------------------------------------------------------------------------
//
// The retail executable (build A) imports four physical-page exports. Their shapes, read from the call sites (static
// look; nothing executed), are those of Win32's AWE functions with 64 KiB pages and no process handle:
//
//   BOOL  XMemAllocatePhysicalPages(ULONG64 attributes, ULONG_PTR* count, ULONG_PTR* pages)
//         ECX 0x180, 0x280 or 0x380 (the same family of words XMemVirtualAlloc gets); RDX points at the page count
//         (a size >> 16); R8 at an array of `count` ULONG_PTRs. Every caller requires EAX == 1 and the count unchanged,
//         and breaks (int3) otherwise (RVAs 0x1e6c22d, 0x1e866e4, 0x2216493, 0x5eb27a7).
//   PVOID XMemMapPhysicalPages(PVOID address, ULONG_PTR count, const ULONG_PTR* pages)
//         maps `count` pages at `address`, a range reserved by XMemVirtualAlloc just before (attributes 0x23 / 0x27,
//         protection 0x2004); a null `pages` unmaps (RVA 0x24730e9 and the two after it). The callers test RAX for
//         non-null (RVAs 0x1e6c295, 0x1e86738, ...).
//   BOOL  XMemMapPhysicalPagesScatter(PVOID* addresses, ULONG_PTR count, const ULONG_PTR* pages)
//         one address per page; a null `pages` unmaps them all (RVA 0xb18dde). Callers test EAX for nonzero.
//   BOOL  XMemFreePhysicalPages(ULONG_PTR count, const ULONG_PTR* pages)
//         count by value, unlike Win32's FreeUserPhysicalPages (RVAs 0x1e6c32d, 0x1e868e2, 0x2473133). The return
//         value is not tested.
//
// Host model: a physical page is a 64 KiB slice of a pagefile-backed section (one section per allocation call, so
// the pages of one call are contiguous in it), and its page number is an index into a table of those slices. Mapping
// a page puts a view of its slice at the title's address. Win32 can only map a view into a placeholder, and the
// title reserves the range with an ordinary XMemVirtualAlloc, so the first map into a reserve-only region releases it
// and reserves the same range again as one placeholder; each page then splits a 64 KiB placeholder off and replaces
// it with a view. A page can be mapped at several addresses at once, as on the console. Unmapping restores the
// placeholder.
//
// ASSUMPTIONS: the attribute word (cacheability, GPU access) has no host meaning and is ignored; page numbers are
// frame numbers (below; GPU physical addresses are not modelled); pages are
// zeroed when allocated, as AllocateUserPhysicalPages does; a mapping is always PAGE_READWRITE for the CPU. Not done:
// releasing a region that holds views (VirtualFree on it fails while views remain) and committing ordinary pages into
// a region that was converted to placeholders.
namespace physical {

constexpr SIZE_T kPage = kXmemPageSize64k;
constexpr ULONG_PTR kFirstPageNumber = 0x100;  // so that 0 is never a valid page

// A page number is the 4 KiB frame number of the page's first byte (its physical address >> 12), so a 64 KiB page's
// number is a multiple of 16. Measured (build A, RVA 0xf2cbe5..0xf2cbef): before XMemMapPhysicalPagesScatter the
// title rebuilds each number from a 21-bit table entry as (entry << 4) & 0x1fffff0, having stored number >> 4. With
// consecutive numbers, 16 pages collapsed into one there and 16 addresses shared one page: the shader staging copies
// of the effect loader (RVA 0x247f590) were overwritten through the other 15 (null programs, crash at 0xb5a5f8).
constexpr ULONG_PTR kFramesPerPage = kPage / 0x1000;
constexpr ULONG_PTR page_number(ULONG_PTR index) { return (kFirstPageNumber + index) * kFramesPerPage; }
// The frames index of a page number, or SIZE_MAX for a number no page has.
constexpr ULONG_PTR page_index(ULONG_PTR page) {
    if (page % kFramesPerPage != 0 || page / kFramesPerPage < kFirstPageNumber) return static_cast<ULONG_PTR>(-1);
    return page / kFramesPerPage - kFirstPageNumber;
}

struct Frame {
    HANDLE section = nullptr;
    ULONG64 offset = 0;
    uint32_t mappings = 0;  // views of this page that are currently mapped
    uintptr_t watch_va = 0;  // PROJECTL6_HEAP_SYNC_TRACK: the watched address it is mapped at (watch_range), or 0
    bool allocated = false;
};

struct State {
    pl6::OwnedMutex mutex{"xmem"};  // its owner is named in hang dumps (describe_lock); PROJECTL6_LOCK_HOLDS
    ULONGLONG unmap_hook_ms = 0;  // PROJECTL6_XMEM_SCATTER_RUNS: time in page_unmap_hook from unmap_page (lock held)
    std::vector<Frame> frames;                   // page_index(page number)
    std::vector<ULONG_PTR> free_pages;           // freed pages with no mapping, reused (zeroed) first
    std::map<uintptr_t, uintptr_t> regions;      // placeholder regions: base -> end
    std::unordered_map<uintptr_t, ULONG_PTR> views;  // mapped address -> page number
    // Pages with new bytes since take_touched_pages last ran: addresses a page was mapped at, and pages written
    // through write_physical (resolved to their addresses there). Capped; `touched_overflow` says it overflowed.
    std::vector<uintptr_t> touched_addresses;
    std::vector<ULONG_PTR> touched_pages;
    bool touched_overflow = false;
    // The last page mapped at each address, kept after it is unmapped: a GPU page map (alias_pages) names a pool
    // page by its address in the pool's CPU range, which the title may have unmapped meanwhile.
    std::unordered_map<uintptr_t, ULONG_PTR> last_view;
    // GPU pages alias_pages mapped, and the page it put there: its unmaps touch only these (see alias_pages).
    std::unordered_map<uintptr_t, ULONG_PTR> gpu_aliases;
    // Host views: base -> (end, section, section offset of base). A view covers one or more consecutive pages of
    // one section mapped at consecutive addresses (merge_views).
    struct Span {
        uintptr_t end = 0;
        HANDLE section = nullptr;
        ULONG64 offset = 0;
    };
    std::map<uintptr_t, Span> spans;
    // PROJECTL6_HEAP_SYNC_TRACK: address ranges watched for writes that bypass their CPU mapping (watch_range).
    std::vector<std::pair<uintptr_t, uintptr_t>> watched;
};

bool merge_range(uintptr_t va, std::size_t bytes);

State& state() {
    static State s;
    static const bool published = [] {  // for the D3D12 layer (shims.h); xmem is in use once there is state
        rt::xmem::merge_range = [](std::uintptr_t va, std::size_t bytes) { return merge_range(va, bytes); };
        return true;
    }();
    (void)published;
    return s;
}

Frame* frame(State& s, ULONG_PTR page) {
    const ULONG_PTR index = page_index(page);
    if (index >= s.frames.size()) return nullptr;
    Frame& f = s.frames[index];
    return f.allocated ? &f : nullptr;
}

// Zeroes a reused page through a view of its whole section mapped once and kept (address space only; it commits
// nothing the section has not), instead of a map and unmap per page under the global lock.
bool zero_frame(const Frame& f) {
    static std::unordered_map<HANDLE, std::uint8_t*> whole;  // guarded by State::mutex (the callers hold it)
    std::uint8_t*& view = whole[f.section];
    if (!view) view = static_cast<std::uint8_t*>(MapViewOfFile(f.section, FILE_MAP_WRITE, 0, 0, 0));
    if (!view) {
        void* one = MapViewOfFile(f.section, FILE_MAP_WRITE, static_cast<DWORD>(f.offset >> 32),
                                  static_cast<DWORD>(f.offset), kPage);
        if (!one) return false;
        std::memset(one, 0, kPage);
        UnmapViewOfFile(one);
        return true;
    }
    std::memset(view + f.offset, 0, kPage);
    return true;
}

// The placeholder region holding [va, va + kPage), converting the ordinary reservation there on first use.
bool ensure_placeholder(State& s, uintptr_t va) {
    auto it = s.regions.upper_bound(va);
    if (it != s.regions.begin()) {
        --it;
        if (va >= it->first && va + kPage <= it->second) return true;
    }
    const VirtualAlloc2Fn alloc2 = placeholder_alloc2();
    if (!alloc2 || !map_view_of_file3() || !unmap_view_of_file2()) {
        SetLastError(ERROR_NOT_SUPPORTED);
        return false;
    }
    MEMORY_BASIC_INFORMATION info{};
    if (!VirtualQuery(reinterpret_cast<void*>(va), &info, sizeof(info)) || info.State != MEM_RESERVE) {
        // Free address space, or committed pages that a release would destroy.
        SetLastError(ERROR_INVALID_ADDRESS);
        return false;
    }
    // Walk the whole host allocation: every part must be reserve-only.
    const uintptr_t base = reinterpret_cast<uintptr_t>(info.AllocationBase);
    uintptr_t end = base;
    for (;;) {
        MEMORY_BASIC_INFORMATION part{};
        if (!VirtualQuery(reinterpret_cast<void*>(end), &part, sizeof(part)) || part.AllocationBase != info.AllocationBase) {
            break;
        }
        if (part.State != MEM_RESERVE) {
            SetLastError(ERROR_INVALID_ADDRESS);
            return false;
        }
        end = reinterpret_cast<uintptr_t>(part.BaseAddress) + part.RegionSize;
    }
    // No allocation in the console range may land in the hole between the release and the re-reserve.
    AcquireSRWLockExclusive(&console_range_lock);
    if (!VirtualFree(reinterpret_cast<void*>(base), 0, MEM_RELEASE)) {
        ReleaseSRWLockExclusive(&console_range_lock);
        return false;
    }
    void* const p = alloc2(GetCurrentProcess(), reinterpret_cast<void*>(base), end - base,
                           MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, nullptr, 0);
    ReleaseSRWLockExclusive(&console_range_lock);
    if (p != reinterpret_cast<void*>(base)) {
        // Another thread took the range in the gap; nothing can be done about it here.
        std::fprintf(stderr, "[rt] xmem: could not re-reserve 0x%llx..0x%llx as a placeholder (error %lu)\n",
                     static_cast<unsigned long long>(base), static_cast<unsigned long long>(end), GetLastError());
        if (p) VirtualFree(p, 0, MEM_RELEASE);
        SetLastError(ERROR_INVALID_ADDRESS);
        return false;
    }
    s.regions[base] = end;
    return true;
}

// Merged views. The title maps its physical pages one 64 KiB page per call (the xmem log's "count 1"), and each
// page used to be a host view of its own; the GPU driver imports a host range (VK_EXT_external_memory_host) only
// inside one view, so a title-placed buffer over two pages could not be imported (slot 133: "own import failed
// (hr 0x8007000e); title-window slice failed too", VK_ERROR_OUT_OF_DEVICE_MEMORY with VRAM to spare) and became an
// ordinary buffer the title's writes never reached; the load after Confirm stopped there. A page mapped right after
// the page of the same section that precedes it in the address space now joins that page's view: the old views are
// unmapped, their placeholders coalesced and one view mapped over all of them. Pages of the old views are unmapped
// for that moment: a thread touching them faults, and the handler below waits for the remap and retries the access.
// Unmapping or replacing a page inside a merged view splits the view the same way. PROJECTL6_XMEM_MERGE=0 turns
// merging off; views stop growing at kMaxMergedPages.
constexpr ULONG_PTR kMaxMergedPages = 1024;  // 64 MiB

bool log_maps();

// The view being remapped, and the last ones remapped. A thread that touches a page of it while it is unmapped faults;
// the handler waits for the remap to end and runs the access again. A fault that arrives after the remap ended
// (the handler read the range too late: the access faulted in the window, the handler ran after it) is found in
// the ring of recent remaps and retried too, while the page is mapped now. Every fault the handler takes is logged
// (the first 32, then every 1024th), so a crash in the title near a remap can be told from one that is not.
std::atomic<uintptr_t> g_remap_lo{0}, g_remap_hi{0};
struct RecentRemap {
    std::atomic<uintptr_t> lo{0}, hi{0};
};
constexpr unsigned kRecentRemaps = 64;
RecentRemap g_recent[kRecentRemaps];
std::atomic<unsigned> g_recent_next{0};
std::atomic<unsigned> g_remap_faults{0};

bool in_recent_remap(uintptr_t at) {
    for (const RecentRemap& r : g_recent)
        if (at >= r.lo.load(std::memory_order_acquire) && at < r.hi.load(std::memory_order_acquire)) return true;
    return false;
}

bool page_accessible(uintptr_t at) {
    MEMORY_BASIC_INFORMATION info{};
    return VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof(info)) == sizeof(info) &&
           info.State == MEM_COMMIT && (info.Protect & (PAGE_READWRITE | PAGE_READONLY | PAGE_EXECUTE_READWRITE));
}

void note_remap_fault(const EXCEPTION_RECORD* r, const char* what) {
    const unsigned n = g_remap_faults.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 32 || n % 1024 == 0)
        std::fprintf(stderr, "[rt] xmem: fault #%u during a view remap: %s at 0x%llx by %s (%s)\n", n,
                     r->ExceptionInformation[0] == 1 ? "write" : r->ExceptionInformation[0] == 8 ? "execute" : "read",
                     static_cast<unsigned long long>(r->ExceptionInformation[1]),
                     rt::startup_trace::where(reinterpret_cast<uint64_t>(r->ExceptionAddress)).c_str(), what);
}

LONG CALLBACK remap_fault_handler(EXCEPTION_POINTERS* info) {
    const EXCEPTION_RECORD* r = info->ExceptionRecord;
    if (r->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r->NumberParameters < 2) return EXCEPTION_CONTINUE_SEARCH;
    const uintptr_t at = static_cast<uintptr_t>(r->ExceptionInformation[1]);
    if (at < 0x10000) return EXCEPTION_CONTINUE_SEARCH;
    const auto in_current = [at] {
        return at >= g_remap_lo.load(std::memory_order_acquire) && at < g_remap_hi.load(std::memory_order_acquire);
    };
    if (!in_current()) {
        // Too late for the window, or not a remap at all.
        if (!in_recent_remap(at)) return EXCEPTION_CONTINUE_SEARCH;
        static thread_local uintptr_t last_at = 0;
        static thread_local unsigned retries = 0;
        retries = at == last_at ? retries + 1 : 0;
        last_at = at;
        if (retries > 64 || !page_accessible(at)) {
            note_remap_fault(r, "not mapped after the remap: passed on");
            return EXCEPTION_CONTINUE_SEARCH;
        }
        note_remap_fault(r, "remap already done: retried");
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    note_remap_fault(r, "waited for the remap");
    for (int spins = 0; in_current(); ++spins) {
        if (spins > 20000000) {  // never ends: let the fault be a fault
            note_remap_fault(r, "remap never ended: passed on");
            return EXCEPTION_CONTINUE_SEARCH;
        }
        SwitchToThread();
    }
    return EXCEPTION_CONTINUE_EXECUTION;
}

// PROJECTL6_XMEM_MERGE: 0 never merges views; 1 (the default) merges only on request (rt::xmem::merge_range, from
// the D3D12 layer before it imports a title-placed buffer that spans several views); 2 merges every page with its
// left neighbour as it is mapped (the first form: 131072 remaps in a boot, views up to 36 MiB remapped over and
// over, and a title crash at the time; kept to compare). A run of consecutive pages mapped in one call is one view
// whenever merging is on.
int merge_mode() {
    static const int mode = [] {
        char v[4] = {};
        std::size_t len = 0;
        if (pl6_env::getenv_s(&len, v, "PROJECTL6_XMEM_MERGE") == 0 && (v[0] == '0' || v[0] == '2')) return v[0] - '0';
        return 1;
    }();
    return mode;
}

bool merging_enabled() {
    static const bool on = [] {
        if (merge_mode() == 0) return false;
        AddVectoredExceptionHandler(1, &remap_fault_handler);
        return true;
    }();
    return on;
}

struct RemapGuard {
    uintptr_t lo_, hi_;
    RemapGuard(uintptr_t lo, uintptr_t hi) : lo_(lo), hi_(hi) {
        g_remap_hi.store(hi, std::memory_order_release);
        g_remap_lo.store(lo, std::memory_order_release);
    }
    ~RemapGuard() {
        // Into the ring before the window closes, so a late fault is always found in one or the other.
        RecentRemap& r = g_recent[g_recent_next.fetch_add(1, std::memory_order_relaxed) % kRecentRemaps];
        r.lo.store(0, std::memory_order_release);
        r.hi.store(hi_, std::memory_order_release);
        r.lo.store(lo_, std::memory_order_release);
        g_remap_lo.store(0, std::memory_order_release);
        g_remap_hi.store(0, std::memory_order_release);
    }
};

// Maps [lo, hi) of `section` from `offset` over the placeholders there, coalescing them first when there are
// several. False with nothing mapped when the host refuses.
bool map_span(State& s, uintptr_t lo, uintptr_t hi, HANDLE section, ULONG64 offset, bool coalesce) {
    if (coalesce && !VirtualFree(reinterpret_cast<void*>(lo), hi - lo, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS))
        return false;
    void* const view = map_view_of_file3()(section, GetCurrentProcess(), reinterpret_cast<void*>(lo), offset, hi - lo,
                                           MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, nullptr, 0);
    if (view != reinterpret_cast<void*>(lo)) {
        if (view) UnmapViewOfFile(view);
        return false;
    }
    s.spans[lo] = State::Span{hi, section, offset};
    return true;
}

// Maps every page of [lo, hi) as a view of its own again (the state before a merge), from the page table.
void map_pages_alone(State& s, uintptr_t lo, uintptr_t hi, HANDLE section, ULONG64 offset) {
    for (uintptr_t va = lo; va < hi; va += kPage) {
        if (va + kPage < hi) VirtualFree(reinterpret_cast<void*>(va), kPage, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
        if (!map_span(s, va, va + kPage, section, offset + (va - lo), false))
            std::fprintf(stderr, "[rt] xmem: could not map 0x%llx again after a failed merge or split (error %lu)\n",
                         static_cast<unsigned long long>(va), GetLastError());
    }
}

// The view holding `va`, or spans.end().
std::map<uintptr_t, State::Span>::iterator span_at(State& s, uintptr_t va) {
    auto it = s.spans.upper_bound(va);
    if (it == s.spans.begin()) return s.spans.end();
    --it;
    return va < it->second.end ? it : s.spans.end();
}

// Takes the page at `va` out of its view: a view of that page alone is unmapped; a merged view is unmapped and
// the pages around `va` mapped again as views of their own (split), leaving a placeholder of one page at `va`.
bool unmap_view_page(State& s, uintptr_t va) {
    const auto it = span_at(s, va);
    if (it == s.spans.end()) return true;
    const uintptr_t lo = it->first;
    const State::Span span = it->second;
    if (span.end - lo == kPage) {
        if (!unmap_view_of_file2()(GetCurrentProcess(), reinterpret_cast<void*>(va), MEM_PRESERVE_PLACEHOLDER))
            return false;
        s.spans.erase(it);
        return true;
    }
    // The other pages keep their physical pages, but their views are remapped: GPU imports over them are dropped
    // too rather than trusted to survive the remap.
    const rt::xmem::PageChange change(lo, span.end, GetTickCount64());  // PROJECTL6_IMPORT_GEN: before the hook
    if (rt::xmem::page_unmap_hook) rt::xmem::page_unmap_hook(lo, span.end - lo);
    RemapGuard guard(lo, span.end);
    if (!unmap_view_of_file2()(GetCurrentProcess(), reinterpret_cast<void*>(lo), MEM_PRESERVE_PLACEHOLDER))
        return false;
    s.spans.erase(it);
    // Split the placeholder at va and va + kPage, then map the parts on either side again.
    if (va > lo) VirtualFree(reinterpret_cast<void*>(lo), va - lo, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
    if (va + kPage < span.end)
        VirtualFree(reinterpret_cast<void*>(va), kPage, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
    if (va > lo && !map_span(s, lo, va, span.section, span.offset, false))
        map_pages_alone(s, lo, va, span.section, span.offset);
    if (va + kPage < span.end) {
        const ULONG64 right = span.offset + (va + kPage - lo);
        if (!map_span(s, va + kPage, span.end, span.section, right, false))
            map_pages_alone(s, va + kPage, span.end, span.section, right);
    }
    return true;
}

// After `va` was mapped as a view of its own: joins it with the view ending at `va` when that view continues the
// same section at the offset before this page's.
void merge_views(State& s, uintptr_t va) {
    if (!merging_enabled()) return;
    const auto self = s.spans.find(va);
    if (self == s.spans.end() || va < kPage) return;
    const auto left = span_at(s, va - 1);
    if (left == s.spans.end() || left->second.end != va || left->second.section != self->second.section) return;
    const uintptr_t lo = left->first;
    const ULONG64 offset = left->second.offset;
    if (offset + (va - lo) != self->second.offset || (self->second.end - lo) / kPage > kMaxMergedPages) return;
    const HANDLE section = self->second.section;
    const uintptr_t hi = self->second.end;  // one page, or a run map_run mapped at once
    const rt::xmem::PageChange change(lo, hi, GetTickCount64());  // PROJECTL6_IMPORT_GEN: before the hook
    if (rt::xmem::page_unmap_hook) rt::xmem::page_unmap_hook(lo, hi - lo);  // see unmap_view_page
    RemapGuard guard(lo, hi);
    if (!unmap_view_of_file2()(GetCurrentProcess(), reinterpret_cast<void*>(lo), MEM_PRESERVE_PLACEHOLDER)) return;
    s.spans.erase(left);
    if (!unmap_view_of_file2()(GetCurrentProcess(), reinterpret_cast<void*>(va), MEM_PRESERVE_PLACEHOLDER)) {
        map_pages_alone(s, lo, va, section, offset);  // the left view back; this view is still mapped
        return;
    }
    s.spans.erase(va);
    if (map_span(s, lo, hi, section, offset, true)) {
        static std::atomic<unsigned> merges{0};
        const unsigned n = merges.fetch_add(1, std::memory_order_relaxed) + 1;
        if (log_maps() && (n <= 4 || (n & (n - 1)) == 0))
            std::fprintf(stderr, "[rt] xmem: merged view 0x%llx + 0x%llx (merge #%u)\n",
                         static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi - lo), n);
        return;
    }
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true))
        std::fprintf(stderr, "[rt] xmem: could not merge the views at 0x%llx + 0x%llx (error %lu); pages stay views "
                             "of their own\n",
                     static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi - lo),
                     GetLastError());
    map_pages_alone(s, lo, hi, section, offset);
}

bool unmap_page(State& s, uintptr_t va) {
    auto it = s.views.find(va);
    if (it == s.views.end()) return true;
    const rt::xmem::PageChange change(va, va + kPage, GetTickCount64());  // PROJECTL6_IMPORT_GEN: before the hook
    if (rt::xmem::page_unmap_hook) {
        const ULONGLONG hook_from = GetTickCount64();
        rt::xmem::page_unmap_hook(va, kPage);
        s.unmap_hook_ms += GetTickCount64() - hook_from;
    }
    if (rt::xmem::page_gone_hook) rt::xmem::page_gone_hook(va, kPage);
    if (!unmap_view_page(s, va)) return false;
    const ULONG_PTR index = page_index(it->second);
    if (index < s.frames.size()) {
        Frame& f = s.frames[index];
        if (f.mappings) --f.mappings;
        if (f.watch_va == va) f.watch_va = 0;  // PROJECTL6_HEAP_SYNC_TRACK
        // A page freed while it was mapped becomes reusable when its last view goes.
        if (!f.allocated && f.mappings == 0 && f.section) s.free_pages.push_back(it->second);
    }
    s.views.erase(it);
    return true;
}

// Maps `page` at `va` (or unmaps `va` when `page` is 0). The caller holds the lock.
constexpr std::size_t kMaxTouched = 1u << 16;
void note_touched_address(State& s, uintptr_t va) {
    if (s.touched_addresses.size() < kMaxTouched) s.touched_addresses.push_back(va);
    else s.touched_overflow = true;
}

// PROJECTL6_HEAP_SYNC_TRACK (d3d12/vk/device_vk.cpp, vk/heap_track.h): a watched range's pages are tracked by their CPU
// protection, which writes through another mapping of the same physical page do not meet. After `f` was mapped at
// `va` (the caller holds the lock): a page mapped inside a watched range is watched there; one that is mapped at a
// watched address and somewhere else as well is reported as aliased (that 64 KiB of the range is compared at every
// sync from then on).
bool in_watched(const State& s, uintptr_t va) {
    for (const auto& [lo, hi] : s.watched)
        if (va + kPage > lo && va < hi) return true;
    return false;
}
void note_watch_map(State& s, uintptr_t va, Frame& f) {
    if (s.watched.empty() && !f.watch_va) return;
    const auto alias = [](uintptr_t at) {
        if (rt::xmem::watched_page_hook) rt::xmem::watched_page_hook(at, kPage, true);
    };
    if (in_watched(s, va)) {
        if (f.watch_va && f.watch_va != va) alias(f.watch_va);
        f.watch_va = va;
        if (f.mappings > 1) alias(va);
    } else if (f.watch_va && f.watch_va != va) {
        alias(f.watch_va);
    }
}

// PROJECTL6_XMEM_VERIFY=1 (default off; 0 or unset = no check, today's behaviour): after each map_page, map_run and
// merge_range (the caller holds the lock) every 64 KiB page of the changed range and one page either side that lies
// in a placeholder region is checked against our tables: a page in `views` must be a committed MEM_MAPPED view whose
// span (`spans`) maps that frame's section at that frame's offset; a page not in `views` must not be committed. The
// first 32 mismatches (then every 1024th) are logged with this thread's id and the id of the thread whose operation
// last touched that page. A page outside every placeholder region (ordinary VirtualAlloc memory, such as the title
// heaps) is never changed by these paths and is not checked.
bool xmem_verify_on() {
    static const bool on = [] {
        char v[4] = {};
        const bool set = pl6_env::GetA("PROJECTL6_XMEM_VERIFY", v, sizeof v) && v[0] == '1';
        if (set) std::fprintf(stderr, "[rt] xmem: PROJECTL6_XMEM_VERIFY on: every view change is checked with VirtualQuery\n");
        return set;
    }();
    return on;
}

bool in_placeholder_region(const State& s, uintptr_t va) {
    auto it = s.regions.upper_bound(va);
    if (it == s.regions.begin()) return false;
    --it;
    return va >= it->first && va + kPage <= it->second;
}

void verify_pages(State& s, uintptr_t lo, uintptr_t hi, const char* op) {
    static std::unordered_map<uintptr_t, DWORD> last_thread;  // page -> thread of the last operation (s.mutex)
    static std::atomic<unsigned> mismatches{0};
    static std::atomic<unsigned long long> checked{0};
    const DWORD me = GetCurrentThreadId();
    const uintptr_t from = lo >= kPage ? lo - kPage : lo;
    for (uintptr_t at = from; at < hi + kPage; at += kPage) {
        if (!in_placeholder_region(s, at)) continue;
        checked.fetch_add(1, std::memory_order_relaxed);
        MEMORY_BASIC_INFORMATION info{};
        const bool queried = VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof info) == sizeof info;
        const auto view = s.views.find(at);
        const char* wrong = nullptr;
        if (!queried) {
            wrong = "VirtualQuery failed";
        } else if (view != s.views.end()) {
            const ULONG_PTR index = page_index(view->second);
            const Frame* f = index < s.frames.size() ? &s.frames[index] : nullptr;
            const auto span = span_at(s, at);
            if (info.State != MEM_COMMIT || info.Type != MEM_MAPPED) wrong = "a view in our tables is not mapped";
            else if (!f || !f->section) wrong = "a view of a page with no frame";
            else if (span == s.spans.end()) wrong = "a view with no span";
            else if (span->second.section != f->section || span->second.offset + (at - span->first) != f->offset)
                wrong = "the span maps another physical page there";
        } else if (info.State == MEM_COMMIT) {
            wrong = "a page with no view in our tables is mapped";
        }
        DWORD& last = last_thread[at];
        const DWORD before = last;
        if (at >= lo && at < hi) last = me;
        if (!wrong) continue;
        const unsigned n = mismatches.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 32 || n % 1024 == 0)
            std::fprintf(stderr, "[rt] xmem: PROJECTL6_XMEM_VERIFY mismatch #%u after %s 0x%llx..0x%llx: page 0x%llx: %s "
                         "(state 0x%lx type 0x%lx protect 0x%lx; our page %llu; thread %lu now, %lu before; %llu pages "
                         "checked)\n", n, op, static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi),
                         static_cast<unsigned long long>(at), wrong, info.State, info.Type, info.Protect,
                         static_cast<unsigned long long>(view != s.views.end() ? view->second : 0),
                         static_cast<unsigned long>(me), static_cast<unsigned long>(before),
                         checked.load(std::memory_order_relaxed));
    }
    if (last_thread.size() > (std::size_t(1) << 20)) last_thread.clear();
}

struct VerifyOnExit {
    State& s;
    uintptr_t lo, hi;
    const char* op;
    ~VerifyOnExit() {
        if (xmem_verify_on()) verify_pages(s, lo, hi, op);
    }
};

bool map_page(State& s, uintptr_t va, ULONG_PTR page) {
    if (va == 0 || (va & (kPage - 1)) != 0) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }
    const VerifyOnExit verify{s, va, va + kPage, page ? "map_page" : "unmap_page"};  // PROJECTL6_XMEM_VERIFY
    Frame* f = nullptr;
    if (page != 0) {
        f = frame(s, page);
        if (!f) {
            SetLastError(ERROR_INVALID_PARAMETER);
            return false;
        }
    }
    // PROJECTL6_IMPORT_GEN: the page's mapping changes from here until the new view is in (shims.h).
    const rt::xmem::PageChange change(va, va + kPage, GetTickCount64());
    if (!ensure_placeholder(s, va)) return false;
    if (!unmap_page(s, va)) return false;
    if (!f) return true;

    // Split this page off its placeholder. It fails when the placeholder is exactly this page, which is fine.
    VirtualFree(reinterpret_cast<void*>(va), kPage, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
    if (!map_span(s, va, va + kPage, f->section, f->offset, false)) return false;
    ++f->mappings;
    s.views[va] = page;
    s.last_view[va] = page;
    note_touched_address(s, va);
    note_watch_map(s, va, *f);
    if (merge_mode() == 2) merge_views(s, va);
    return true;
}

// Maps `count` pages that follow each other in one section (pages[0]'s frame first) at va, va + kPage, ... as one
// view: XMemMapPhysicalPages with a run of pages used to make a view per page and (with merging) remap a growing view
// once per page. False when a page or the host refuses; then nothing of the run is left mapped by this call.
bool map_run(State& s, uintptr_t va, const ULONG_PTR* pages, ULONG_PTR count) {
    Frame* const first = frame(s, pages[0]);
    if (!first) return false;
    const uintptr_t hi = va + count * kPage;
    const VerifyOnExit verify{s, va, hi, "map_run"};  // PROJECTL6_XMEM_VERIFY
    const rt::xmem::PageChange change(va, hi, GetTickCount64());  // PROJECTL6_IMPORT_GEN, as in map_page
    for (uintptr_t at = va; at < hi; at += kPage) {
        if (!ensure_placeholder(s, at) || !unmap_page(s, at)) return false;
        VirtualFree(reinterpret_cast<void*>(at), kPage, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);  // one per page
    }
    VirtualFree(reinterpret_cast<void*>(va), hi - va, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS);
    if (!map_span(s, va, hi, first->section, first->offset, false)) {
        // One view per page instead (map_pages_alone splits the placeholder again).
        map_pages_alone(s, va, hi, first->section, first->offset);
        if (span_at(s, va) == s.spans.end()) return false;
    }
    for (ULONG_PTR i = 0; i < count; ++i) {
        Frame* f = frame(s, pages[i]);
        ++f->mappings;
        s.views[va + i * kPage] = pages[i];
        s.last_view[va + i * kPage] = pages[i];
        note_touched_address(s, va + i * kPage);
        note_watch_map(s, va + i * kPage, *f);
    }
    if (merge_mode() == 2) merge_views(s, va);
    return true;
}

// How many of pages[0..count) continue pages[0] in its section (each the next 64 KiB of it), up to kMaxMergedPages.
ULONG_PTR run_length(State& s, const ULONG_PTR* pages, ULONG_PTR count) {
    const Frame* first = frame(s, pages[0]);
    if (!first || !merging_enabled()) return 1;
    ULONG_PTR n = 1;
    while (n < count && n < kMaxMergedPages) {
        const Frame* f = frame(s, pages[n]);
        if (!f || f->section != first->section || f->offset != first->offset + n * kPage) break;
        ++n;
    }
    return n;
}

// Makes [va, va + bytes) one view when its pages are mapped, consecutive in one section, and no more than
// kMaxMergedPages: the views over it are unmapped and one view mapped over their coalesced placeholders. True when
// the range is (now) inside one view. GPU imports over the old views are dropped first (page_unmap_hook).
bool merge_range(uintptr_t va, std::size_t bytes) {
    if (!merging_enabled() || !bytes) return false;
    State& s = state();
    const std::lock_guard lock(s.mutex);
    const uintptr_t want_lo = va & ~(kPage - 1), want_hi = (va + bytes + kPage - 1) & ~(kPage - 1);
    const VerifyOnExit verify{s, want_lo, want_hi, "merge_range"};  // PROJECTL6_XMEM_VERIFY
    auto it = span_at(s, want_lo);
    if (it == s.spans.end()) return false;
    if (it->second.end >= want_hi) return true;  // one view already
    std::vector<std::pair<uintptr_t, State::Span>> parts;
    const uintptr_t lo = it->first;
    const HANDLE section = it->second.section;
    const ULONG64 offset = it->second.offset;
    uintptr_t at = lo;
    while (at < want_hi) {
        if (it == s.spans.end() || it->first != at || it->second.section != section ||
            it->second.offset != offset + (at - lo))
            return false;
        parts.emplace_back(it->first, it->second);
        at = it->second.end;
        ++it;
    }
    const uintptr_t hi = at;
    if ((hi - lo) / kPage > kMaxMergedPages) return false;
    const rt::xmem::PageChange change(lo, hi, GetTickCount64());  // PROJECTL6_IMPORT_GEN: before the hook
    if (rt::xmem::page_unmap_hook) rt::xmem::page_unmap_hook(lo, hi - lo);
    RemapGuard guard(lo, hi);
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (!unmap_view_of_file2()(GetCurrentProcess(), reinterpret_cast<void*>(parts[i].first),
                                   MEM_PRESERVE_PLACEHOLDER)) {
            for (std::size_t k = 0; k < i; ++k)  // the views unmapped so far back, as they were
                if (!map_span(s, parts[k].first, parts[k].second.end, section, parts[k].second.offset, false))
                    map_pages_alone(s, parts[k].first, parts[k].second.end, section, parts[k].second.offset);
            return false;
        }
        s.spans.erase(parts[i].first);
    }
    if (map_span(s, lo, hi, section, offset, true)) {
        static std::atomic<unsigned> merges{0};
        const unsigned n = merges.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] xmem: merged %zu views at 0x%llx + 0x%llx for a GPU import (merge #%u)\n",
                         parts.size(), static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi - lo),
                         n);
        return true;
    }
    std::fprintf(stderr, "[rt] xmem: could not merge the views at 0x%llx + 0x%llx (error %lu)\n",
                 static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi - lo), GetLastError());
    map_pages_alone(s, lo, hi, section, offset);
    return false;
}

void note_physical(const char* api, ULONG64 attributes, ULONG_PTR count, const void* caller) {
    static std::mutex mutex;
    static std::set<std::pair<std::string, ULONG64>> seen;
    {
        const std::lock_guard lock(mutex);
        if (!seen.insert({api, attributes}).second) return;
    }
    std::fprintf(stderr, "[rt] xmem: %s attributes 0x%llx, %llu pages (logged once per value)\n", api,
                 static_cast<unsigned long long>(attributes), static_cast<unsigned long long>(count));
    if (!rt::startup_trace::enabled()) return;
    rt::startup_trace::event(
        "xmem_physical",
        std::string("\"api\":\"") + api + "\",\"attributes\":" +
            rt::startup_trace::quote(rt::startup_trace::hex(attributes)) +
            ",\"count\":" + std::to_string(static_cast<uint64_t>(count)) + ",\"caller\":" +
            rt::startup_trace::quote(rt::startup_trace::where(reinterpret_cast<uint64_t>(caller))));
}

// XMemVirtualAlloc(MEM_RESERVE | MEM_RESERVE_PLACEHOLDER): a real placeholder, aligned to 64 KiB (the host's
// allocation granularity), recorded as a region so mapping into it needs no conversion.
void* reserve_placeholder(void* address, SIZE_T size, DWORD allocation_type) {
    const VirtualAlloc2Fn alloc2 = placeholder_alloc2();
    if (!alloc2 || !map_view_of_file3() || !unmap_view_of_file2()) {
        SetLastError(ERROR_NOT_SUPPORTED);
        return nullptr;
    }
    if ((reinterpret_cast<uintptr_t>(address) & (kPage - 1)) != 0) {
        SetLastError(ERROR_INVALID_ADDRESS);
        return nullptr;
    }
    const SIZE_T rounded = (size + kPage - 1) & ~(kPage - 1);
    const ULONG top_down = (allocation_type & MEM_TOP_DOWN) ? MEM_TOP_DOWN : 0;
    void* p = address ? nullptr
                      : alloc_below_console_limit(rounded, 0, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER | top_down,
                                                  PAGE_NOACCESS);
    if (!p)
        p = alloc2(GetCurrentProcess(), address, rounded, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER | top_down,
                   PAGE_NOACCESS, nullptr, 0);
    if (!p) return nullptr;
    State& s = state();
    const std::lock_guard lock(s.mutex);
    s.regions[reinterpret_cast<uintptr_t>(p)] = reinterpret_cast<uintptr_t>(p) + rounded;
    return p;
}

bool inside_placeholder(uintptr_t va, SIZE_T size) {
    State& s = state();
    const std::lock_guard lock(s.mutex);
    auto it = s.regions.upper_bound(va);
    if (it == s.regions.begin()) return false;
    --it;
    return va >= it->first && va + size <= it->second;
}

// Diagnostic: PROJECTL6_XMEM_LOG=1 lists every physical-page map call (address, count, pages, caller) on stderr.
bool log_maps() {
    static const bool on = [] {
        char v[4] = {};
        std::size_t len = 0;
        return pl6_env::getenv_s(&len, v, "PROJECTL6_XMEM_LOG") == 0 && v[0] == '1';
    }();
    return on;
}

// Diagnostic hook for startup_trace (PROJECTL6_WATCH_BINK=1): the addresses the page mapped at `va` is mapped at.
std::vector<std::uint64_t> aliases_of(std::uint64_t va) {
    State& s = state();
    const std::lock_guard lock(s.mutex);
    std::vector<std::uint64_t> out;
    const auto it = s.views.find(static_cast<uintptr_t>(va));
    if (it == s.views.end()) return out;
    for (const auto& [at, page] : s.views)
        if (page == it->second) out.push_back(at);
    return out;
}
const bool alias_hook = (rt::startup_trace::detail::alias_query = &aliases_of, true);

}  // namespace physical

BOOL WINAPI XMemAllocatePhysicalPages(ULONG64 attributes, ULONG_PTR* count, ULONG_PTR* pages) {
    if (!count || (*count != 0 && !pages)) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    const ULONG_PTR wanted = *count;
    physical::note_physical("XMemAllocatePhysicalPages", attributes, wanted, _ReturnAddress());
    if (wanted == 0) return TRUE;

    physical::State& s = physical::state();
    const std::lock_guard lock(s.mutex);
    ULONG_PTR got = 0;
    // Freed pages first, zeroed as fresh ones are.
    while (got < wanted && !s.free_pages.empty()) {
        const ULONG_PTR page = s.free_pages.back();
        s.free_pages.pop_back();
        physical::Frame& f = s.frames[physical::page_index(page)];
        if (f.allocated || f.mappings) continue;
        if (!physical::zero_frame(f)) continue;
        f.allocated = true;
        pages[got++] = page;
    }
    const ULONG_PTR rest = wanted - got;
    if (rest != 0) {
        if (rest > (std::numeric_limits<ULONG64>::max)() / physical::kPage) {
            *count = got;
            SetLastError(ERROR_NOT_ENOUGH_MEMORY);
            return got != 0;
        }
        if (physical::log_maps())
            std::fprintf(stderr, "[rt] xmem: allocate %llu pages attributes 0x%llx -> first %llu caller %s\n",
                         static_cast<unsigned long long>(wanted), static_cast<unsigned long long>(attributes),
                         static_cast<unsigned long long>(physical::page_number(s.frames.size())),
                         rt::startup_trace::where(reinterpret_cast<uint64_t>(_ReturnAddress())).c_str());
        const ULONG64 bytes = static_cast<ULONG64>(rest) * physical::kPage;
        HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE | SEC_COMMIT,
                                            static_cast<DWORD>(bytes >> 32), static_cast<DWORD>(bytes), nullptr);
        if (!section) {
            std::fprintf(stderr, "[rt] xmem: XMemAllocatePhysicalPages: no section for %llu pages (error %lu)\n",
                         static_cast<unsigned long long>(rest), GetLastError());
            *count = got;
            SetLastError(ERROR_NOT_ENOUGH_MEMORY);
            return got != 0;
        }
        // The section stays open for the life of the process: its pages are reused after XMemFreePhysicalPages.
        for (ULONG_PTR i = 0; i < rest; ++i) {
            physical::Frame f;
            f.section = section;
            f.offset = static_cast<ULONG64>(i) * physical::kPage;
            f.allocated = true;
            s.frames.push_back(f);
            pages[got++] = physical::page_number(s.frames.size() - 1);
        }
    }
    *count = got;
    return TRUE;
}

BOOL WINAPI XMemFreePhysicalPages(ULONG_PTR count, const ULONG_PTR* pages) {
    if (count != 0 && !pages) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    physical::State& s = physical::state();
    const std::lock_guard lock(s.mutex);
    BOOL ok = TRUE;
    for (ULONG_PTR i = 0; i < count; ++i) {
        physical::Frame* f = physical::frame(s, pages[i]);
        if (!f) {
            ok = FALSE;
            continue;
        }
        f->allocated = false;
        if (f->mappings == 0) s.free_pages.push_back(pages[i]);
    }
    if (!ok) SetLastError(ERROR_INVALID_PARAMETER);
    return ok;
}

PVOID WINAPI XMemMapPhysicalPages(PVOID address, ULONG_PTR count, const ULONG_PTR* pages) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(address);
    if (!address || count > ((std::numeric_limits<uintptr_t>::max)() - base) / physical::kPage) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return nullptr;
    }
    physical::State& s = physical::state();
    if (physical::log_maps()) {  // before the lock: the formatting and the write need no state
        std::string list;
        for (ULONG_PTR i = 0; pages && i < count && i < 20; ++i) list += std::to_string(pages[i]) + " ";
        std::fprintf(stderr, "[rt] xmem: map 0x%llx count %llu pages %s caller %s\n", static_cast<unsigned long long>(base),
                     static_cast<unsigned long long>(count), pages ? list.c_str() : "(unmap)",
                     rt::startup_trace::where(reinterpret_cast<uint64_t>(_ReturnAddress())).c_str());
    }
    const std::lock_guard lock(s.mutex);
    for (ULONG_PTR i = 0; i < count; ++i) {
        // A run of pages that follow each other in one section goes in as one view.
        if (pages && count - i > 1) {
            const ULONG_PTR run = physical::run_length(s, pages + i, count - i);
            if (run > 1 && physical::map_run(s, base + i * physical::kPage, pages + i, run)) {
                i += run - 1;
                continue;
            }
        }
        if (!physical::map_page(s, base + i * physical::kPage, pages ? pages[i] : 0)) {
            const DWORD error = GetLastError();
            std::fprintf(stderr, "[rt] xmem: XMemMapPhysicalPages(0x%llx, %llu): page %llu failed (error %lu)\n",
                         static_cast<unsigned long long>(base), static_cast<unsigned long long>(count),
                         static_cast<unsigned long long>(i), error);
            SetLastError(error);
            return nullptr;
        }
    }
    return address;
}

BOOL WINAPI XMemMapPhysicalPagesScatter(PVOID* addresses, ULONG_PTR count, const ULONG_PTR* pages) {
    if (count != 0 && !addresses) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    physical::State& s = physical::state();
    if (physical::log_maps()) {  // before the lock, as XMemMapPhysicalPages
        std::string list;
        for (ULONG_PTR i = 0; i < count && i < 20; ++i) {
            char one[64];
            std::snprintf(one, sizeof one, "0x%llx=%llu ", static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(addresses[i])),
                          static_cast<unsigned long long>(pages ? pages[i] : 0));
            list += one;
        }
        std::fprintf(stderr, "[rt] xmem: scatter count %llu %s caller %s\n", static_cast<unsigned long long>(count),
                     list.c_str(), rt::startup_trace::where(reinterpret_cast<uint64_t>(_ReturnAddress())).c_str());
    }
    // PROJECTL6_XMEM_SCATTER_RUNS (default on; =0 maps page by page, as before): pages at consecutive addresses that follow
    // each other in one section go in as one view (map_run), as XMemMapPhysicalPages does with its runs, instead of
    // one view, one unmap hook and one title-window invalidation per page under the lock (run 259: this lock held
    // up to 3.7 s here, the title's other threads waiting behind it). The same pages end up at the same addresses.
    // A call of 100 ms or more is logged with its pages and runs (the first 32, then at powers of two).
    static const bool scatter_runs = [] {
        char v[4] = {};
        std::size_t len = 0;
        return !(pl6_env::getenv_s(&len, v, "PROJECTL6_XMEM_SCATTER_RUNS") == 0 && v[0] == '0');
    }();
    ULONG_PTR runs = 0, run_pages = 0;
    const std::lock_guard lock(s.mutex);
    const ULONGLONG started = GetTickCount64(), hook_before = s.unmap_hook_ms;
    for (ULONG_PTR i = 0; i < count; ++i) {
        const uintptr_t va = reinterpret_cast<uintptr_t>(addresses[i]);
        if (scatter_runs && pages && count - i > 1 && va && (va & (physical::kPage - 1)) == 0) {
            ULONG_PTR along = 1;  // the addresses that follow this one page by page
            while (i + along < count &&
                   reinterpret_cast<uintptr_t>(addresses[i + along]) == va + along * physical::kPage)
                ++along;
            const ULONG_PTR run = along > 1 ? physical::run_length(s, pages + i, along) : 1;
            if (run > 1 && physical::map_run(s, va, pages + i, run)) {
                ++runs;
                run_pages += run;
                i += run - 1;
                continue;
            }
        }
        if (!physical::map_page(s, va, pages ? pages[i] : 0)) {
            const DWORD error = GetLastError();
            std::fprintf(stderr, "[rt] xmem: XMemMapPhysicalPagesScatter: page %llu at 0x%llx failed (error %lu)\n",
                         static_cast<unsigned long long>(i),
                         static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(addresses[i])), error);
            SetLastError(error);
            return FALSE;
        }
    }
    const ULONGLONG took = GetTickCount64() - started;
    if (took >= 100) {
        static std::atomic<unsigned> slow{0};
        const unsigned n = slow.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 32 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] xmem: XMemMapPhysicalPagesScatter of %llu pages (%s) took %llu ms under the "
                         "lock (#%u): %llu runs of %llu pages in all as one view each; %llu ms in the unmap hook "
                         "(the title-window invalidation)\n",
                         static_cast<unsigned long long>(count), pages ? "map" : "unmap",
                         static_cast<unsigned long long>(took), n, static_cast<unsigned long long>(runs),
                         static_cast<unsigned long long>(run_pages),
                         static_cast<unsigned long long>(s.unmap_hook_ms - hook_before));
    }
    return TRUE;
}

// kernel32!VirtualAlloc as a title calls it. The console's allocation type has two bits of its own, MEM_GRAPHICS
// (0x10000000, memory the GPU reads) and MEM_TITLE (0x40000000, the title's own heap). On a PC the host rejects both
// with ERROR_INVALID_PARAMETER (measured on Windows 11 26200: VirtualAlloc(NULL, 64 KiB, MEM_COMMIT | MEM_RESERVE |
// 0x10000000, PAGE_READWRITE) returns NULL; so does 0x40000000), so an engine allocating its heaps this way gets
// NULL at boot. Both are hints about where the memory lives; the host has no such split, so they are dropped and
// the rest is passed through, as are the console protection tag (0x04000000) and the PAGE_GRAPHICS_* half of the
// protection. A page-size request (MEM_LARGE_PAGES or MEM_4MB_PAGES, see above) is the console's, not the host's
// MEM_LARGE_PAGES, which needs SeLockMemoryPrivilege: it goes through XMemVirtualAlloc's page handling, keeping
// Win32's rule that an operation is required. MEM_PHYSICAL without MEM_LARGE_PAGES is passed through. Not done:
// whether graphics memory has to come from an arena the D3D12 layer can see (#313).
LPVOID WINAPI TitleVirtualAlloc(LPVOID address, SIZE_T size, DWORD allocation_type, DWORD protect) {
    // Who holds the title's big private regions (the hang dump's memory report lists them by base only): the
    // first 64 new regions of 256 MiB or more are logged with the caller.
    if (!address && size >= (SIZE_T(256) << 20)) {
        static std::atomic<int> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 64)
            std::fprintf(stderr, "[rt] xmem: title VirtualAlloc of %zu MiB, type 0x%lx protect 0x%lx, caller %p\n",
                         static_cast<size_t>(size >> 20), static_cast<unsigned long>(allocation_type),
                         static_cast<unsigned long>(protect), _ReturnAddress());
    }
    allocation_type &= ~kConsoleAllocationTags;
    protect = host_protection(protect);
    if (allocation_type & (kXmemLargePages | kXmem4MbPages)) {
        return console_virtual_alloc(address, size, allocation_type, protect, false);
    }
    return VirtualAlloc(address, size, allocation_type, protect);
}

// kernel32!VirtualFree as a title calls it. A decommit is kept committed: the D3D12 layer imports the title's pages
// into Vulkan (host-pointer imports of placed buffers, the title address window), and a GPU read of a page the title
// decommitted while a draw still names it lost the device ~30 s after the language screen (VK_EXT_device_fault: read
// of a reserved page, the bound pipeline a UI vertex/pixel pair). The console keeps such pages mapped to the GPU
// until it is idle; here they just stay committed (a later commit of them succeeds and keeps the old bytes).
// PROJECTL6_KEEP_DECOMMIT=0 passes decommits through. A release is passed through.
BOOL WINAPI TitleVirtualFree(LPVOID address, SIZE_T size, DWORD free_type) {
    static const bool keep = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_KEEP_DECOMMIT", v, sizeof v) && v[0] == '0');
    }();
    if (keep && (free_type & MEM_DECOMMIT) && !(free_type & MEM_RELEASE) && address) {
        static std::atomic<unsigned> kept{0};
        const unsigned n = kept.fetch_add(1) + 1;
        if (n <= 8 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] xmem: title decommit of %p + 0x%zx kept committed (#%u)\n", address,
                         static_cast<std::size_t>(size), n);
        return TRUE;
    }
    // PROJECTL6_IMPORT_GEN: a release takes the pages away from under any GPU import of them; the imports over the region
    // are dropped first (page_unmap_hook) and the pages' generations bumped, as for a remap. The region is the
    // allocation's committed and reserved parts from `address` (a release frees the whole allocation).
    static const bool release_hook = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_IMPORT_GEN", v, sizeof v) && v[0] == '0');
    }();
    if (release_hook && (free_type & MEM_RELEASE) && address && rt::xmem::page_unmap_hook) {
        MEMORY_BASIC_INFORMATION q{};
        uintptr_t lo = reinterpret_cast<uintptr_t>(address), hi = lo;
        if (VirtualQuery(address, &q, sizeof q) && q.AllocationBase == address) {
            for (uintptr_t p = lo;;) {
                MEMORY_BASIC_INFORMATION r{};
                if (!VirtualQuery(reinterpret_cast<void*>(p), &r, sizeof r) || r.AllocationBase != address ||
                    !r.RegionSize)
                    break;
                p = reinterpret_cast<uintptr_t>(r.BaseAddress) + r.RegionSize;
                hi = p;
            }
        }
        // Only the title's memory range (where the GPU imports title pages); elsewhere nothing is imported.
        if (hi > lo && lo < rt::xmem::kPageGenHi && hi > rt::xmem::kPageGenLo) {
            const rt::xmem::PageChange change(lo, hi, GetTickCount64());
            rt::xmem::page_unmap_hook(lo, hi - lo);
            return VirtualFree(address, size, free_type);
        }
    }
    return VirtualFree(address, size, free_type);
}

// kernel32!GlobalMemoryStatusEx as a title calls it: the console's title memory as the physical total
// (console_memory.h), and what of it this process has not committed as the available part. The host's figures sized
// the title's own pools for a 96 GB PC (58 GiB committed before the first load ended).
BOOL WINAPI TitleGlobalMemoryStatusEx(LPMEMORYSTATUSEX status) {
    if (!GlobalMemoryStatusEx(status)) return FALSE;
    const uint64_t limit = rt::console_memory::title_limit();
    if (status->ullTotalPhys <= limit) return TRUE;
    PROCESS_MEMORY_COUNTERS pmc{};
    const uint64_t used = GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc) ? pmc.PagefileUsage : 0;
    uint64_t available = used < limit ? limit - used : 0;
    if (available > status->ullAvailPhys) available = status->ullAvailPhys;
    status->ullTotalPhys = limit;
    status->ullAvailPhys = available;
    status->dwMemoryLoad = static_cast<DWORD>(100 - available * 100 / limit);
    if (status->ullTotalPageFile > limit) status->ullTotalPageFile = limit;
    if (status->ullAvailPageFile > available) status->ullAvailPageFile = available;
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true))
        std::fprintf(stderr, "[rt] xmem: GlobalMemoryStatusEx reports %llu MiB to the title (the console's title "
                             "memory; PROJECTL6_APP_MEMORY_MB overrides)\n",
                     static_cast<unsigned long long>(limit >> 20));
    return TRUE;
}

// kernel32!GetLogicalProcessorInformation as a title calls it: the console's game cores, seven with two hardware
// threads each (logical processors 0-13), one package and one NUMA node. The title counts the core entries and their
// mask bits (RVA 0x1f67680) to size its job system and pins threads with SetThreadGroupAffinity; the host's answer
// (22 logical processors on a hybrid laptop CPU, efficiency cores included) gave it a worker layout the console never
// has. ASSUMPTION: seven cores with SMT, as the console gives a title. PROJECTL6_CONSOLE_CPUS=0 passes the host's.
bool console_cpus() {
    static const bool on = [] {
        char v[4] = {};
        const bool yes = !(pl6_env::GetA("PROJECTL6_CONSOLE_CPUS", v, sizeof v) && v[0] == '0');
        SYSTEM_INFO host{};
        GetSystemInfo(&host);
        const bool fits = host.dwNumberOfProcessors >= 14;  // the masks name host processors 0-13
        std::fprintf(stderr, "[rt] xmem: GetLogicalProcessorInformation: %s (host has %lu logical processors; "
                             "PROJECTL6_CONSOLE_CPUS=0 passes the host's)\n",
                     yes && fits ? "7 console cores, 14 hardware threads" : "the host's",
                     host.dwNumberOfProcessors);
        return yes && fits;
    }();
    return on;
}

BOOL WINAPI TitleGetLogicalProcessorInformation(PSYSTEM_LOGICAL_PROCESSOR_INFORMATION buffer, PDWORD length) {
    if (!console_cpus()) return GetLogicalProcessorInformation(buffer, length);
    if (!length) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    constexpr DWORD kCores = 7, kEntries = kCores + 2;
    const DWORD need = kEntries * sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION);
    if (!buffer || *length < need) {
        *length = need;
        SetLastError(ERROR_INSUFFICIENT_BUFFER);
        return FALSE;
    }
    std::memset(buffer, 0, need);
    for (DWORD i = 0; i < kCores; ++i) {
        buffer[i].ProcessorMask = ULONG_PTR(3) << (2 * i);
        buffer[i].Relationship = RelationProcessorCore;
        buffer[i].ProcessorCore.Flags = 1;  // the two logical processors share the core
    }
    buffer[kCores].ProcessorMask = (ULONG_PTR(1) << (2 * kCores)) - 1;
    buffer[kCores].Relationship = RelationProcessorPackage;
    buffer[kCores + 1].ProcessorMask = buffer[kCores].ProcessorMask;
    buffer[kCores + 1].Relationship = RelationNumaNode;
    *length = need;
    return TRUE;
}

}  // namespace

#define TITLE_VIRTUAL_ALLOC(dll) {dll, "VirtualAlloc", reinterpret_cast<void*>(&TitleVirtualAlloc)},                                  {dll, "VirtualFree", reinterpret_cast<void*>(&TitleVirtualFree)}

// The classic libraries and the memory api sets a title's imports name.
SHIM_TABLE(title_memory,
    TITLE_VIRTUAL_ALLOC("kernel32.dll"),
    TITLE_VIRTUAL_ALLOC("kernelbase.dll"),
    TITLE_VIRTUAL_ALLOC("api-ms-win-core-memory-l1-1-0.dll"),
    TITLE_VIRTUAL_ALLOC("api-ms-win-core-memory-l1-1-1.dll"),
    TITLE_VIRTUAL_ALLOC("api-ms-win-core-memory-l1-1-2.dll"),
    TITLE_VIRTUAL_ALLOC("api-ms-win-core-memory-l1-1-3.dll"),
    TITLE_VIRTUAL_ALLOC("api-ms-win-core-memory-l1-1-4.dll"),
    TITLE_VIRTUAL_ALLOC("api-ms-win-core-memory-l1-1-5.dll"),
    TITLE_VIRTUAL_ALLOC("api-ms-win-core-memory-l1-1-6.dll"),
    {"kernel32.dll", "GlobalMemoryStatusEx", reinterpret_cast<void*>(&TitleGlobalMemoryStatusEx)},
    {"kernelbase.dll", "GlobalMemoryStatusEx", reinterpret_cast<void*>(&TitleGlobalMemoryStatusEx)},
    {"api-ms-win-core-sysinfo-l1-1-0.dll", "GlobalMemoryStatusEx", reinterpret_cast<void*>(&TitleGlobalMemoryStatusEx)},
    {"api-ms-win-core-sysinfo-l1-2-0.dll", "GlobalMemoryStatusEx", reinterpret_cast<void*>(&TitleGlobalMemoryStatusEx)},
    {"kernel32.dll", "GetLogicalProcessorInformation", reinterpret_cast<void*>(&TitleGetLogicalProcessorInformation)},
    {"kernelbase.dll", "GetLogicalProcessorInformation", reinterpret_cast<void*>(&TitleGetLogicalProcessorInformation)},
    {"api-ms-win-core-sysinfo-l1-1-0.dll", "GetLogicalProcessorInformation",
     reinterpret_cast<void*>(&TitleGetLogicalProcessorInformation)},
);

SHIM_TABLE(xmem,
    {"xmem.dll", "XMemAlloc", reinterpret_cast<void*>(&XMemAlloc)},
    {"xmem.dll", "XMemFree", reinterpret_cast<void*>(&XMemFree)},
    {"xmem.dll", "XMemAllocDefault", reinterpret_cast<void*>(&XMemAllocDefault)},
    {"xmem.dll", "XMemFreeDefault", reinterpret_cast<void*>(&XMemFreeDefault)},
    {"xmem.dll", "XMemVirtualQuery", reinterpret_cast<void*>(&XMemVirtualQuery)},
    {"xmem.dll", "XMemGetWorkingSetStatistics", reinterpret_cast<void*>(&XMemGetWorkingSetStatistics)},
    {"xmem.dll", "XMemVirtualAlloc", reinterpret_cast<void*>(&XMemVirtualAlloc)},
    {"xmem.dll", "XMemGetWriteWatch", reinterpret_cast<void*>(&XMemGetWriteWatch)},
    {"xmem.dll", "XMemResetWriteWatch", reinterpret_cast<void*>(&XMemResetWriteWatch)},
    {"xmem.dll", "XMemTransferMemory", reinterpret_cast<void*>(&XMemTransferMemory)},
    {"xmem.dll", "XMemAllocatePhysicalPages", reinterpret_cast<void*>(&XMemAllocatePhysicalPages)},
    {"xmem.dll", "XMemFreePhysicalPages", reinterpret_cast<void*>(&XMemFreePhysicalPages)},
    {"xmem.dll", "XMemMapPhysicalPages", reinterpret_cast<void*>(&XMemMapPhysicalPages)},
    {"xmem.dll", "XMemMapPhysicalPagesScatter", reinterpret_cast<void*>(&XMemMapPhysicalPagesScatter)},
);

namespace rt::xmem {

// DirectStorage destinations given as physical pages (DestinationIsPhysicalPages): `frame` is a page number as
// XMemAllocatePhysicalPages hands them out (a 4 KiB frame number; a 64 KiB page's is a multiple of 16), and the
// bytes land `offset` bytes past that frame through a temporary view of the page's section, so they show in every
// mapping of the page. False for a number no allocated page has, or a write that runs past its 64 KiB page.
bool write_physical(std::uintptr_t frame, std::size_t offset, const void* data, std::size_t size) {
    physical::State& s = physical::state();
    const std::lock_guard lock(s.mutex);
    const ULONG_PTR first = frame & ~(physical::kFramesPerPage - 1);
    const std::size_t inner = std::size_t(frame - first) * 0x1000 + offset;
    const physical::Frame* f = physical::frame(s, first);
    if (!f || inner + size > physical::kPage) return false;
    void* view = MapViewOfFile(f->section, FILE_MAP_WRITE, static_cast<DWORD>(f->offset >> 32),
                               static_cast<DWORD>(f->offset), physical::kPage);
    if (!view) return false;
    std::memcpy(static_cast<std::uint8_t*>(view) + inner, data, size);
    UnmapViewOfFile(view);
    // PROJECTL6_HEAP_SYNC_TRACK: the watched mapping of this page did not see the write (its CPU protection was bypassed).
    if (f->watch_va && rt::xmem::watched_page_hook) rt::xmem::watched_page_hook(f->watch_va + inner, size, false);
    if (s.touched_pages.empty() || s.touched_pages.back() != first) {
        if (s.touched_pages.size() < physical::kMaxTouched) s.touched_pages.push_back(first);
        else s.touched_overflow = true;
    }
    return true;
}

// GPU page mappings (the console queue's slot 31, d3d12/xs/xs_memory.cpp): maps the `count` 64 KiB pages at `va` to the
// physical pages mapped at [source, source + count * 64 KiB), or unmaps them when `source` is 0. The console maps
// them for the GPU only; here a host view of the same pages goes there, so the CPU side (slot-133 textures read
// from the title's memory, GPU imports of that range) sees what the GPU would. A source page with nothing mapped
// unmaps its destination page. Returns how many pages were mapped or unmapped.
// PROJECTL6_XMEM_ALIAS_RUNS (default on; =0 one page at a time as before): GPU pages whose pool pages follow each
// other in one section are mapped as one view (physical::map_run), not a split and a MapViewOfFile3 per 64 KiB page.
// Run 110: the title's main thread sat seconds in queue slot 31 (alias_pages -> map_page -> kernel), one page each.
static bool alias_runs() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_XMEM_ALIAS_RUNS", v, sizeof v) && v[0] == '0');
    }();
    return on;
}

// The pool page `from` maps to now (its CPU view, else the physical page last mapped there while it stays
// allocated); 0 when none. `remembered`: from the last view.
static ULONG_PTR alias_source_page(physical::State& s, std::uintptr_t from, bool& remembered) {
    remembered = false;
    if (const auto it = s.views.find(from); it != s.views.end()) return it->second;
    if (const auto last = s.last_view.find(from); last != s.last_view.end()) {
        const physical::Frame* f = physical::frame(s, last->second);
        if (f && f->allocated) {
            remembered = true;
            return last->second;
        }
    }
    return 0;
}

std::size_t alias_pages(std::uintptr_t va, std::uintptr_t source, std::size_t count) {
    physical::State& s = physical::state();
    pl6::frame_times::lock_timed(s.mutex, pl6::frame_times::kLockAliasPages);  // PROJECTL6_FRAME_TIMES
    const std::lock_guard lock(s.mutex, std::adopt_lock);
    std::size_t done = 0;
    std::vector<std::uint8_t> skip;  // pages mapped by a run
    if (source && count > 1 && alias_runs()) {
        // Runs first: pages that need a new mapping, with consecutive frames of one section. What is left (single
        // pages, pages with no source, pages already mapped right) goes through the per-page loop below.
        std::vector<ULONG_PTR> pages(count);
        std::vector<std::uint8_t> handled(count, 0);
        for (std::size_t i = 0; i < count; ++i) {
            bool remembered = false;
            pages[i] = alias_source_page(s, source + i * physical::kPage, remembered);
            const std::uintptr_t at = va + i * physical::kPage;
            if (pages[i])
                if (const auto it = s.views.find(at); it != s.views.end() && it->second == pages[i]) pages[i] = 0;
        }
        for (std::size_t i = 0; i < count;) {
            if (!pages[i]) {
                ++i;
                continue;
            }
            std::size_t n = 1;
            while (i + n < count && pages[i + n]) ++n;
            ULONG_PTR run = physical::run_length(s, pages.data() + i, ULONG_PTR(n));
            if (run > 1 && physical::map_run(s, va + i * physical::kPage, pages.data() + i, run)) {
                for (ULONG_PTR k = 0; k < run; ++k) {
                    s.gpu_aliases[va + (i + k) * physical::kPage] = pages[i + k];
                    handled[i + k] = 1;
                }
                done += run;
                i += run;
            } else {
                ++i;
            }
        }
        // The rest one page at a time: the loop below skips the handled ones.
        skip.swap(handled);
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (!skip.empty() && skip[i]) continue;
        const std::uintptr_t at = va + i * physical::kPage;
        if (!source) {
            // An unmap touches only a page this function mapped and that still holds what it put there. A page
            // the title mapped itself (XMemMapPhysicalPages into the GPU range) keeps its view: on the console the
            // GPU unmap leaves the CPU's mapping alone, and here the two are one view. Series S runs 8-9: the
            // title unmaps GPU pages no slot-31 op mapped.
            const auto alias = s.gpu_aliases.find(at);
            const auto view = s.views.find(at);
            if (alias != s.gpu_aliases.end()) {
                const bool ours = view != s.views.end() && view->second == alias->second;
                // PROJECTL6_SLOT31_LAZY_UNMAP (default on; =0 unmaps at the call as before): the console applies a GPU
                // page unmap on the queue's timeline, after the work submitted before it; here it happened at the
                // call, while the GPU (seconds behind at 0.2 fps) still had that work to run: the window imports
                // over the page were dropped (that work read the scratch page) and the host view under a pinned
                // import was unmapped (H2: runs 142 and 143 lost the device right after slot-31 calls unmapping
                // 340 and 155 pages). The view and its imports now stay until slot 31 or the title maps another
                // page there (map_page replaces it then, with the usual import drop); textures placed there are
                // let go as before (page_gone_hook). New work reads the old page's bytes there instead of the
                // scratch page; the console's GPU would fault, so the title does not do that.
                static const bool lazy = [] {
                    char v[4] = {};
                    return !(pl6_env::GetA("PROJECTL6_SLOT31_LAZY_UNMAP", v, sizeof v) && v[0] == '0');
                }();
                if (ours && lazy) {
                    if (rt::xmem::page_gone_hook) rt::xmem::page_gone_hook(at, physical::kPage);
                    static std::atomic<unsigned long long> kept_views{0};
                    const unsigned long long n = kept_views.fetch_add(1, std::memory_order_relaxed) + 1;
                    if ((n & (n - 1)) == 0)
                        std::fprintf(stderr, "[rt] xmem: PROJECTL6_SLOT31_LAZY_UNMAP: %llu GPU page unmap(s) left mapped "
                                     "until the page is mapped again (latest 0x%llx)\n", n,
                                     static_cast<unsigned long long>(at));
                    ++done;  // the alias stays: a later unmap is the same no-op, a map replaces the view
                    continue;
                }
                s.gpu_aliases.erase(alias);
                if (ours && physical::map_page(s, at, 0)) ++done;
                else if (!ours) ++done;  // remapped by the title since: left as it is
                continue;
            }
            if (view != s.views.end()) {
                static std::atomic<unsigned> kept{0};
                const unsigned n = kept.fetch_add(1, std::memory_order_relaxed) + 1;
                if (n <= 16 || (n & (n - 1)) == 0)
                    std::fprintf(stderr, "[rt] xmem: GPU page unmap #%u at 0x%llx: the page is the title's own "
                                 "mapping (not a GPU page map); left mapped\n", n,
                                 static_cast<unsigned long long>(at));
            }
            ++done;
            continue;
        }
        const std::uintptr_t from = source + i * physical::kPage;
        ULONG_PTR page = 0;
        bool remembered = false;
        if (const auto it = s.views.find(from); it != s.views.end()) {
            page = it->second;
        } else if (const auto last = s.last_view.find(from); last != s.last_view.end()) {
            // The pool page's CPU view is gone; its physical page is still the one last mapped there, while it
            // stays allocated.
            const physical::Frame* f = physical::frame(s, last->second);
            if (f && f->allocated) {
                page = last->second;
                remembered = true;
            }
        }
        if (!page) {
            // Nothing known for the pool page: the GPU page is left unmapped (it reads the window's scratch page).
            static std::atomic<unsigned> no_view{0};
            const unsigned n = no_view.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 32 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] xmem: GPU page map #%u: pool page at 0x%llx has no CPU view; GPU page 0x%llx "
                             "left unmapped\n", n, static_cast<unsigned long long>(from),
                             static_cast<unsigned long long>(at));
            if (physical::map_page(s, at, 0)) ++done;
            s.gpu_aliases.erase(at);
            continue;
        }
        if (remembered) {
            static std::atomic<unsigned> shown{0};
            const unsigned n = shown.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 16 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] xmem: GPU page map #%u: pool page at 0x%llx has no CPU view now; its last "
                             "physical page %llu goes to GPU page 0x%llx\n", n, static_cast<unsigned long long>(from),
                             static_cast<unsigned long long>(page), static_cast<unsigned long long>(at));
        }
        if (const auto it = s.views.find(at); it != s.views.end() && it->second == page) {  // already this page
            s.gpu_aliases[at] = page;
            ++done;
            continue;
        }
        if (physical::map_page(s, at, page)) {
            s.gpu_aliases[at] = page;
            ++done;
        }
    }
    return done;
}

}  // namespace rt::xmem

namespace rt::xmem {
bool take_touched(std::vector<std::uintptr_t>& addresses) {
    addresses.clear();
    physical::State& s = physical::state();
    const std::lock_guard lock(s.mutex);
    addresses.swap(s.touched_addresses);
    if (!s.touched_pages.empty()) {
        // Pages DirectStorage wrote: every address they are mapped at (one pass over the views).
        std::vector<ULONG_PTR> pages = std::move(s.touched_pages);
        s.touched_pages.clear();
        std::sort(pages.begin(), pages.end());
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
        for (const auto& [at, page] : s.views)
            if (std::binary_search(pages.begin(), pages.end(), page)) addresses.push_back(at);
    }
    const bool overflow = s.touched_overflow;
    s.touched_overflow = false;
    std::sort(addresses.begin(), addresses.end());
    addresses.erase(std::unique(addresses.begin(), addresses.end()), addresses.end());
    return overflow;
}

// PROJECTL6_HEAP_SYNC_TRACK: starts (on) or ends watching [va, va + bytes) (see note_watch_map). Starting reports the pages
// there that are mapped elsewhere as well at once, through watched_page_hook (under the lock).
void watch_range(std::uintptr_t va, std::size_t bytes, bool on) {
    physical::State& s = physical::state();
    const std::lock_guard lock(s.mutex);
    const std::uintptr_t lo = va & ~std::uintptr_t(physical::kPage - 1), hi = va + bytes;
    if (on) {
        s.watched.emplace_back(va, hi);
    } else {
        std::erase_if(s.watched, [&](const auto& r) { return r.first == va && r.second == hi; });
    }
    for (std::uintptr_t at = lo; at < hi; at += physical::kPage) {
        const auto it = s.views.find(at);
        if (it == s.views.end()) continue;
        physical::Frame* f = physical::frame(s, it->second);
        if (!f) continue;
        if (!on) {
            if (f->watch_va == at && !physical::in_watched(s, at)) f->watch_va = 0;
            continue;
        }
        f->watch_va = at;
        if (f->mappings > 1 && rt::xmem::watched_page_hook) rt::xmem::watched_page_hook(at, physical::kPage, true);
    }
}

// PROJECTL6_ZERO_TEXTURES (rt::xmem::page_census_hook): the state of each 64 KiB page of [va, va + bytes).
void page_census(std::uintptr_t va, std::size_t bytes, PageCensus& out) {
    out = {};
    physical::State& s = physical::state();
    const std::lock_guard lock(s.mutex);
    for (std::uintptr_t p = va & ~std::uintptr_t(physical::kPage - 1); p < va + bytes; p += physical::kPage) {
        ++out.pages;
        if (const std::uint32_t t = rt::dstorage_dest::va_written(p)) {
            ++out.dstorage_va;
            out.last_dstorage = std::max(out.last_dstorage, t);
        }
        if (const auto v = s.views.find(p); v != s.views.end()) {
            ++out.mapped;
            if (!out.first_page_number) out.first_page_number = v->second;
            if (s.gpu_aliases.count(p)) ++out.gpu_alias;
            if (const std::uint32_t t = rt::dstorage_dest::page_written(v->second)) {
                ++out.dstorage_page;
                out.last_dstorage = std::max(out.last_dstorage, t);
            }
            continue;
        }
        const auto r = s.regions.upper_bound(p);
        if (r != s.regions.begin() && p < std::prev(r)->second)
            ++out.placeholder;
        else
            ++out.other;
    }
}
}  // namespace rt::xmem

namespace {
const bool page_census_installed = (rt::xmem::page_census_hook = &rt::xmem::page_census, true);
const bool take_touched_installed = (rt::xmem::take_touched_pages = &rt::xmem::take_touched, true);
const bool describe_lock_installed =
    (rt::xmem::describe_lock = [] { return physical::state().mutex.describe("xmem lock"); }, true);
const bool write_physical_installed = (rt::xmem::write_physical_hook = &rt::xmem::write_physical, true);
const bool alias_pages_installed = (rt::xmem::alias_pages_hook = &rt::xmem::alias_pages, true);
const bool watch_range_installed = (rt::xmem::watch_range_hook = &rt::xmem::watch_range, true);
const bool gpu_write_installed = (rt::xmem::gpu_write_hook = &gpu_access::query, true);
void* commit_title_memory(std::size_t bytes) {
    if (void* p = alloc_below_console_limit(bytes, 0x10000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)) return p;
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}
const bool commit_title_memory_installed = (rt::xmem::commit_title_memory_hook = &commit_title_memory, true);
}
