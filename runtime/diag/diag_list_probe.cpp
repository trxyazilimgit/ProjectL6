// Xbox-ABI device proxy (split from d3d12_xs_device.cpp): the console command-list probe.
//
// See xs_proxies.cpp for how the proxy forwards and xs_internal.h for what the files share.
#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include "../d3d12/xs/d3d12_xs_device.h"
#include "../diag/d3d12_trace.h"
#include "../diag/page_trace.h"
#include "../loader/shims.h"  // rt::xmem::page_gone_hook
#include "../d3d12/pso/shader_library.h"  // pl6::fspx_payload_from_parts for slot 67
#include "../d3d12/model/command_list.h"  // pl6::console_signature_types (slot 41)

#include <windows.h>
#include <dxgi1_4.h>

#include "../d3d12/dxgi/frame_pacer.h"
#include "../diag/frame_times.h"  // PROJECTL6_FRAME_TIMES
#include "../d3d12/xs/d3d12_xs_alloc_size.h"
#include "../d3d12/xs/xg_xs.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <intrin.h>
#include <iterator>
#include <new>
#include <memory>
#include <array>
#include <mutex>
#include <thread>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <utility>
#include <vector>
#include "../d3d12/xs/xs_internal.h"

namespace rt::d3d12_xs {
inline namespace xs_impl {  // shared by xs_proxies/xs_memory/xs_pipeline/xs_resources.cpp and diag/diag_*.cpp

// ---- Console command-list probe (measurement only) -------------------------------------------------------------
//
// Device slot 73 with IID {c3827890-4024-474c-98cf-645b51dc4874} creates the console's command list (retail
// executable, RVA 0x2478b71: RDX = a 16-byte description, R8 = the slot 9 allocator, R9 = 0, then riid and the output
// on the stack). Its vtable is wider than any PC list (the first call after creation is slot 132) and its order past
// slot 26 is not the PC one (docs/d3d12_command_objects.md section 3.5a), so no slot is forwarded on a guess. Until
// the slots are mapped, slot 73 hands out this probe: every slot is a thunk that records the slot, the argument words
// and the caller, and returns 0 (S_OK for an HRESULT, nothing for void). That makes the title's recording run on with
// nothing drawn, which is what the measurement needs; a slot whose result the title uses (a pointer, a count) will
// still stop it, at a place the log names.
//
//   PROJECTL6_LIST_PROBE=stop   end the process (exit code 0x4C495354, "LIST") at the first call of a slot not seen
//                             before past IUnknown, after logging it: one new slot per run.
//   PROJECTL6_LIST_PROBE=off    slot 73 goes to the PC method as before.
// Logged per slot: the first 4 calls, then the 10th, 100th, 1000th, ... A summary of every slot's count is printed
// at process exit and every 4096 probe calls. Queue slot 10 (ExecuteCommandLists) drops probes from its array and
// logs them; with only probes in it, nothing reaches the real queue.
namespace list_probe {

// Console list slot -> PC ID3D12GraphicsCommandList7 slot, or kNoSlot. Read from the retail executable (build A)
// and docs/d3d12_command_objects.md section 3.5a:
//   3..26   the PC order (measured there up to ResourceBarrier; 9 Close follows creation at RVA 0x17f6d48, 12 is
//           DrawInstanced(3, 1, 0, 0) at RVA 0xbff06, 20..25 the IA/RS/OM setters in the PC order from RVA 0x325c0)
//   32..55  four past the PC (SetDescriptorHeaps .. DiscardResource; 34 SetGraphicsRootSignature, 36
//           SetGraphicsRootDescriptorTable(0, GPU handle), 44 SetGraphicsRootShaderResourceView, 47 IASetIndexBuffer,
//           48 IASetVertexBuffers(0, 1, views), 50 OMSetRenderTargets(1, handles, 0, null), 52 ClearRenderTargetView)
//   61      ExecuteIndirect (PC 59)
//   70      OMSetDepthBounds(min, max) (PC 62): two floats in XMM1/XMM2, cached at +0x123f0 by the caller (RVA 0x33382)
//   85      CopyTextureRegion(dst, x, y, z, src, box) (PC 16), console_copy_texture_region
//   139     Reset(allocator, null): the first call of every recording (RVA 0x2474cce), its HRESULT tested
//   146     Barrier(1, groups) (PC 80, ID3D12GraphicsCommandList7)
// 71/72 (value and timestamp writes) and 74 (a wait on memory): forward_list_write. Not forwarded (logged once,
// return 0): 75 (a bool state), 126, 131/132 (at creation), 142 (a 64-bit mask), and every slot not listed.
constexpr unsigned kNoSlot = ~0u;
constexpr unsigned pc_list_slot(unsigned slot) {
    if (slot >= 3 && slot <= 26) return slot;
    if (slot >= 32 && slot <= 55) return slot - 4;
    if (slot == 61) return 59;
    if (slot == 139) return 10;
    if (slot == 146) return 80;
    return kNoSlot;
}

bool forward_enabled() {
    static const bool on = [] {
        char v[4] = {};
        return pl6_env::GetA("PROJECTL6_LIST_FORWARD", v, sizeof v) && v[0] == '1';
    }();
    return on;
}

void note_unmapped(unsigned slot) {
    static std::atomic<bool> seen[512];
    if (slot < 512 && !seen[slot].exchange(true))
        std::fprintf(stderr, "[rt] console-list: slot %u is not forwarded (no PC method known); ignored\n", slot);
}

// Console list slots 71/72/74 (measured in the retail executable, build A):
//   71 (+0x238) (address, UINT32 value, 0, 0), RVA 0x4ed4670: a 32-bit value written when the GPU reaches it; the
//      address is a per-frame block of fence words (base + frame * 72 + index * 4, RVA 0x4ed46d0).
//   72 (+0x240) (address, 0, 0, 1), RVA 0x2482ae0: a 64-bit timestamp into a query heap (base + index * 8).
//   74 (+0x250) (address, 7 = D3D12_COMPARISON_FUNC_GREATER_EQUAL, value, 1), RVA 0x2484ad0: the GPU waits until
//      the word at address >= value.
// 71 and 72 become WriteBufferImmediate(MARKER_OUT) on the PC list: in order with the list's work, after every
// earlier command finished, into the title's own memory (resolved through the title address window, so the CPU
// reads the value at the same address). 72's value is the recording moment's QueryPerformanceCounter, not a GPU
// clock (a 64-bit value written as two words). 74 cannot be expressed in Vulkan (no wait on memory): it is counted
// and dropped, as before. PROJECTL6_LIST_WRITES=0 drops 71 and 72 too (the old behaviour).
bool list_writes_enabled() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_LIST_WRITES", v, sizeof v) && v[0] == '0');
    }();
    return on;
}

bool forward_list_write(unsigned slot, Probe* self, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3) {
    static std::atomic<std::uint64_t> written[3], dropped_waits{0};
    static std::atomic<int> shown{0};
    if (slot == 74) {
        // PROJECTL6_MEMORY_WAITS (d3d12/com/d3d12_com.cpp): the wait goes into the PC list, which ExecuteCommandLists cuts there
        // when the value comes from a write already submitted (or about to be) on some queue.
        if (self->real && list_memory_op_hook &&
            list_memory_op_hook(self->real, true, a1, static_cast<std::uint32_t>(a3), static_cast<std::uint32_t>(a2)))
            return true;
        const std::uint64_t n = dropped_waits.fetch_add(1) + 1;
        if (n == 1 || n == 1000 || n % 100000 == 0)
            std::fprintf(stderr, "[rt] console-list: GPU wait on memory (slot 74: [0x%llx] func %llu value 0x%llx) "
                         "not honoured (no Vulkan equivalent); %llu so far\n", static_cast<unsigned long long>(a1),
                         static_cast<unsigned long long>(a2), static_cast<unsigned long long>(a3),
                         static_cast<unsigned long long>(n));
        return true;
    }
    if (!list_writes_enabled() || !self->real || !self->has7 || !a1 || (a1 & 3)) return false;
    auto* list = reinterpret_cast<ID3D12GraphicsCommandList2*>(self->real);  // GCL7 derives from GCL2
    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER params[2]{};
    D3D12_WRITEBUFFERIMMEDIATE_MODE modes[2] = {D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT,
                                                D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT};
    UINT count = 1;
    if (slot == 71) {
        params[0] = {a1, static_cast<UINT>(a2)};
    } else {
        LARGE_INTEGER now{};
        QueryPerformanceCounter(&now);
        const auto t = static_cast<std::uint64_t>(now.QuadPart);
        params[0] = {a1, static_cast<UINT>(t)};
        params[1] = {a1 + 4, static_cast<UINT>(t >> 32)};
        count = 2;
    }
    list->WriteBufferImmediate(count, params, modes);
    if (slot == 71 && list_memory_op_hook)
        list_memory_op_hook(self->real, false, a1, static_cast<std::uint32_t>(a2), 0);
    written[slot == 71 ? 0 : 1].fetch_add(1);
    if (shown.fetch_add(1) < 4)
        std::fprintf(stderr, "[rt] console-list: list %u slot %u writes 0x%llx at the GPU's bottom of pipe "
                     "(WriteBufferImmediate, %u word%s; PROJECTL6_LIST_WRITES=0 drops them)\n", self->id, slot,
                     static_cast<unsigned long long>(a1), count, count > 1 ? "s" : "");
    return true;
}

// Console list slot 148 (+0x4a0): upload memory from the list, (bytes, alignment) -> a pointer the CPU writes and the
// GPU reads at the same address. Measured in XboxBvhBuilder.dll (the BVH builder the title loads): at +0x20ea0 it
// asks for count * 40 bytes aligned to 16, throws E_FAIL ("D3D12 XDXR Error: Failed to allocate upload buffer",
// +0x2106f) on a null result, else writes the pointer into the command stream as a root SRV address (inline at +0x18,
// or through slot 43 = SetComputeRootShaderResourceView(0, address)) and dispatches; its caller (+0xee8a) then fills
// the records (40 bytes each) through that pointer. Other calls: +0x114a2 (n * 0x38, 8), +0x14af1 (n * 0x30, 16),
// +0x1ce97 (n * 0x38, 16). Run 46 ended at the first call (the probe returned 0).
// Here a ring of committed read-write memory in the title address window (xmem's commit_title_memory_hook), bump-
// allocated and wrapping at its end; PROJECTL6_LIST_UPLOAD_MB sizes it (default 32). The GPU reads it in place through
// the window import. A wrap reuses memory a list still in flight may read: wraps are logged so the size can be
// checked against the rate.
std::uint64_t list_upload_alloc(const Probe* self, std::uint64_t bytes, std::uint64_t alignment) {
    static const std::uint64_t ring_bytes = [] {
        char v[16] = {};
        unsigned long mb = 32;
        if (pl6_env::GetA("PROJECTL6_LIST_UPLOAD_MB", v, sizeof v)) mb = std::strtoul(v, nullptr, 10);
        mb = std::clamp<unsigned long>(mb, 1, 1024);
        return std::uint64_t(mb) << 20;
    }();
    static std::uint8_t* const ring = [] {
        void* p = rt::xmem::commit_title_memory_hook ? rt::xmem::commit_title_memory_hook(std::size_t(ring_bytes))
                                                    : VirtualAlloc(nullptr, std::size_t(ring_bytes),
                                                                   MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        std::fprintf(stderr, "[rt] console-list: upload ring (slot 148) %llu MiB at %p%s\n",
                     static_cast<unsigned long long>(ring_bytes >> 20), p,
                     p ? "" : " FAILED: upload allocations return null");
        return static_cast<std::uint8_t*>(p);
    }();
    static std::atomic<std::uint64_t> head{0}, wraps{0}, calls{0}, total{0};
    if (alignment == 0 || (alignment & (alignment - 1)) || alignment > 0x10000) alignment = 16;
    const std::uint64_t n = calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (!ring || bytes > ring_bytes / 4) {
        std::fprintf(stderr, "[rt] console-list: list %u upload allocation of 0x%llx bytes (align 0x%llx) refused%s\n",
                     self->id, static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(alignment),
                     ring ? ": over a quarter of the ring (PROJECTL6_LIST_UPLOAD_MB)" : ": no ring");
        return 0;
    }
    const std::uint64_t want = std::max<std::uint64_t>(bytes, 1);
    std::uint64_t old = head.load(std::memory_order_relaxed), at = 0, next = 0;
    bool wrapped = false;
    do {
        at = (old + alignment - 1) & ~(alignment - 1);
        wrapped = at + want > ring_bytes;
        if (wrapped) at = 0;
        next = at + want;
    } while (!head.compare_exchange_weak(old, next, std::memory_order_relaxed));
    total.fetch_add(want, std::memory_order_relaxed);
    if (wrapped) {
        const std::uint64_t w = wraps.fetch_add(1, std::memory_order_relaxed) + 1;
        if (w <= 4 || (w & (w - 1)) == 0)
            std::fprintf(stderr, "[rt] console-list: upload ring wrap %llu after %llu allocations (%llu MiB in all)\n",
                         static_cast<unsigned long long>(w), static_cast<unsigned long long>(n),
                         static_cast<unsigned long long>(total.load(std::memory_order_relaxed) >> 20));
    }
    if (n <= 4 || (n & (n - 1)) == 0)
        std::fprintf(stderr, "[rt] console-list: list %u upload allocation %llu: 0x%llx bytes align 0x%llx -> %p\n",
                     self->id, static_cast<unsigned long long>(n), static_cast<unsigned long long>(bytes),
                     static_cast<unsigned long long>(alignment), static_cast<void*>(ring + at));
    return reinterpret_cast<std::uint64_t>(ring + at);
}

Mode mode() {
    static const Mode m = [] {
        char value[16] = {};
        const DWORD n = pl6_env::GetA("PROJECTL6_LIST_PROBE", value, sizeof(value));
        if (n == 0 || n >= sizeof(value)) return Mode::log;
        if (_stricmp(value, "stop") == 0) return Mode::stop;
        if (_stricmp(value, "off") == 0) return Mode::off;
        return Mode::log;
    }();
    return m;
}

std::atomic<std::uint64_t> g_hits[kSlots];
std::atomic<std::uint64_t> g_total{0};
std::atomic<unsigned> g_next_id{0};

void** get_vtable();

bool is_probe(const void* object) {
    return object && *reinterpret_cast<void* const*>(object) == reinterpret_cast<void*>(get_vtable());
}

// "base+0xRVA" for an address inside a mapped image (the loader maps each image as one allocation), else the address.
void format_caller(const void* address, char* out, std::size_t size) {
    MEMORY_BASIC_INFORMATION info{};
    if (address && VirtualQuery(address, &info, sizeof(info)) == sizeof(info) && info.AllocationBase) {
        std::snprintf(out, size, "%p+0x%llx", info.AllocationBase,
                      static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(address) -
                                                      reinterpret_cast<std::uintptr_t>(info.AllocationBase)));
    } else {
        std::snprintf(out, size, "%p", address);
    }
}

void print_summary(const char* when) {
    std::string line;
    char item[40];
    for (unsigned s = 0; s < kSlots; ++s) {
        const std::uint64_t n = g_hits[s].load(std::memory_order_relaxed);
        if (!n) continue;
        std::snprintf(item, sizeof(item), " %u:%llu", s, static_cast<unsigned long long>(n));
        line += item;
    }
    std::fprintf(stderr, "[rt] list-probe summary (%s, %llu calls, %u lists): slot:count%s\n", when,
                 static_cast<unsigned long long>(g_total.load(std::memory_order_relaxed)),
                 g_next_id.load(std::memory_order_relaxed), line.c_str());
    std::fflush(stderr);
}

bool should_log(std::uint64_t n) {
    if (n <= 4) return true;
    while (n % 10 == 0) n /= 10;
    return n == 1;
}

void record(unsigned slot, const Probe* self, const std::uint64_t (&a)[8], const void* caller) {
    const std::uint64_t n = g_hits[slot].fetch_add(1, std::memory_order_relaxed) + 1;
    const std::uint64_t total = g_total.fetch_add(1, std::memory_order_relaxed) + 1;
    if (should_log(n)) {
        char where[48];
        format_caller(caller, where, sizeof(where));
        std::fprintf(stderr,
                     "[rt] list-probe: list %u slot %u (+0x%x) call %llu from %s args 0x%llx 0x%llx 0x%llx "
                     "| stack 0x%llx 0x%llx 0x%llx 0x%llx 0x%llx\n",
                     is_probe(self) ? self->id : ~0u, slot, slot * 8u, static_cast<unsigned long long>(n), where,
                     static_cast<unsigned long long>(a[0]), static_cast<unsigned long long>(a[1]),
                     static_cast<unsigned long long>(a[2]), static_cast<unsigned long long>(a[3]),
                     static_cast<unsigned long long>(a[4]), static_cast<unsigned long long>(a[5]),
                     static_cast<unsigned long long>(a[6]), static_cast<unsigned long long>(a[7]));
    }
    if (total % 4096 == 0) print_summary("periodic");
    {  // Diagnostic: PROJECTL6_LIST_SEQUENCE=1 logs the first 1500 calls of every list in order, with the caller.
        static const bool sequence = [] {
            char v[4] = {};
            return pl6_env::GetA("PROJECTL6_LIST_SEQUENCE", v, sizeof v) && v[0] == '1';
        }();
        static std::atomic<int> left{1500};
        if (sequence && slot > 2 && left.fetch_sub(1, std::memory_order_relaxed) > 0) {
            char where[48];
            format_caller(caller, where, sizeof(where));
            std::fprintf(stderr, "[rt] list-seq: list %u slot %u from %s args 0x%llx 0x%llx 0x%llx 0x%llx\n",
                         is_probe(self) ? self->id : ~0u, slot, where, static_cast<unsigned long long>(a[0]),
                         static_cast<unsigned long long>(a[1]), static_cast<unsigned long long>(a[2]),
                         static_cast<unsigned long long>(a[3]));
        }
    }
    if (n == 1 && slot > 2 && mode() == Mode::stop) {
        print_summary("stop at a new slot");
        TerminateProcess(GetCurrentProcess(), kStopExitCode);
    }
}

template <unsigned Slot>
std::uint64_t WINAPI probe_slot(Probe* self, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
                                std::uint64_t a4, std::uint64_t a5, std::uint64_t a6, std::uint64_t a7,
                                std::uint64_t a8, std::uint64_t a9, std::uint64_t a10, std::uint64_t a11,
                                std::uint64_t a12, std::uint64_t a13, std::uint64_t a14) {
    // a4.. are the caller's stack words; they are read only (never written), whatever the method's real arity.
    record(Slot, self, {a1, a2, a3, a4, a5, a6, a7, a8}, _ReturnAddress());
    (void)a9, (void)a10, (void)a11, (void)a12, (void)a13, (void)a14;
    if constexpr (Slot == 0) {
        const auto* riid = reinterpret_cast<const IID*>(a1);
        auto** out = reinterpret_cast<void**>(a2);
        if (!out) return hr_to_u64(E_POINTER);
        if (riid && (*riid == kConsoleListIid || *riid == self->iid || *riid == __uuidof(IUnknown))) {
            self->refs.fetch_add(1, std::memory_order_relaxed);
            *out = self;
            return hr_to_u64(S_OK);
        }
        *out = nullptr;
        return hr_to_u64(E_NOINTERFACE);
    } else if constexpr (Slot == 1) {
        return self->refs.fetch_add(1, std::memory_order_relaxed) + 1;
    } else if constexpr (Slot == 2) {
        const unsigned long left = self->refs.fetch_sub(1, std::memory_order_acq_rel) - 1;
        return left;  // probes are never freed: a stale pointer must still find the vtable
    } else {
        if constexpr (Slot == 148) return list_upload_alloc(self, a1, a2);  // a pointer, also for a probe alone
        if (!self->real) return 0;
        constexpr unsigned pc = pc_list_slot(Slot);
        if constexpr (Slot == 71 || Slot == 72 || Slot == 74) {
            if (forward_list_write(Slot, self, a1, a2, a3)) return 0;
        }
        if constexpr (pc == kNoSlot) {
            note_unmapped(Slot);
            return 0;
        } else {
            if (pc == 80 && !self->has7) {
                note_unmapped(Slot);
                return 0;
            }
            if constexpr (Slot == 12 || Slot == 13 || Slot == 14 || Slot == 61) {
                // Diagnostic bisection: PROJECTL6_LIST_SKIP holds letters for the work not forwarded: d draws (12, 13),
                // c dispatches (14), i ExecuteIndirect (61).
                static const unsigned skip = [] {
                    char v[16] = {};
                    pl6_env::GetA("PROJECTL6_LIST_SKIP", v, sizeof v);
                    unsigned m = 0;
                    // A digit n skips the n-th draw after each Reset (1-9).
                    for (const char* p = v; *p; ++p)
                        m |= *p == 'd' ? 1u : *p == 'c' ? 2u : *p == 'i' ? 4u
                           : (*p >= '1' && *p <= '9') ? 1u << (7 + (*p - '0')) : 0u;
                    return m;
                }();
                constexpr unsigned kind = Slot == 14 ? 2u : Slot == 61 ? 4u : 1u;
                if (skip & kind) return 0;
                if constexpr (Slot == 12 || Slot == 13) {
                    const unsigned n = ++self->draws;
                    if (n <= 9 && (skip & (1u << (7 + n)))) return 0;
                }
            }
            if constexpr (Slot == 139) {
                a1 = unwrap_object(a1);  // Reset(allocator, initial pipeline)
                self->draws = 0;
            }
            // GPU addresses (root views, vertex and index buffers) are forwarded as the title's own: the layer finds
            // buffers on the title's pages by them and the shaders reach them through the title address window.
            if constexpr (Slot == 52 || Slot == 50 || Slot == 12 || Slot == 25) {
                static std::atomic<int> shown{0};
                if (shown.fetch_add(1) < 24) {
                    if (Slot == 52 && a2) {
                        const auto* c = reinterpret_cast<const float*>(a2);
                        std::fprintf(stderr, "[rt] console-list: list %u clear rtv 0x%llx colour %g %g %g %g\n",
                                     self->id, static_cast<unsigned long long>(a1), c[0], c[1], c[2], c[3]);
                    } else if (Slot == 50 && a2) {
                        std::fprintf(stderr, "[rt] console-list: list %u render targets %u first 0x%llx\n", self->id,
                                     unsigned(a1), static_cast<unsigned long long>(*reinterpret_cast<const std::uint64_t*>(a2)));
                    } else if (Slot == 25) {
                        std::fprintf(stderr, "[rt] console-list: list %u pipeline %p\n", self->id, reinterpret_cast<void*>(a1));
                    } else if (Slot == 12) {
                        std::fprintf(stderr, "[rt] console-list: list %u draw %llu x %llu\n", self->id,
                                     static_cast<unsigned long long>(a1), static_cast<unsigned long long>(a2));
                    }
                }
            }
            // Diagnostic: PROJECTL6_DEBUG_CLEAR=1 clears every render target to magenta, which tells a draw that writes
            // black from one that writes nothing.
            static const float magenta[4] = {1.0f, 0.0f, 1.0f, 1.0f};
            if constexpr (Slot == 21 || Slot == 22) {
                static std::atomic<int> shown{0};
                if (a2 && shown.fetch_add(1) < 12) {
                    const auto* f = reinterpret_cast<const float*>(a2);
                    const auto* i = reinterpret_cast<const std::int32_t*>(a2);
                    std::fprintf(stderr, "[rt] console-list: list %u slot %d count %llu floats %g %g %g %g %g %g ints %d %d %d %d\n",
                                 self->id, Slot, static_cast<unsigned long long>(a1), f[0], f[1], f[2], f[3], f[4], f[5],
                                 i[0], i[1], i[2], i[3]);
                }
            }
            if constexpr (Slot == 52) {
                static const bool debug_clear = [] {
                    char v[4] = {};
                    return pl6_env::GetA("PROJECTL6_DEBUG_CLEAR", v, sizeof v) && v[0] == '1';
                }();
                if (debug_clear) a2 = reinterpret_cast<std::uint64_t>(magenta);
            }
            std::uint64_t heaps[8];
            if constexpr (Slot == 32) {  // SetDescriptorHeaps(count, heaps): device-proxy heaps -> real heaps
                const auto n = static_cast<std::uint32_t>(a1);
                if (a2 && n <= std::size(heaps)) {
                    const auto* in = reinterpret_cast<const std::uint64_t*>(a2);
                    for (std::uint32_t i = 0; i < n; ++i) heaps[i] = unwrap_object(in[i]);
                    a2 = reinterpret_cast<std::uint64_t>(heaps);
                }
            }
            using ForwardFn = std::uint64_t(WINAPI*)(void*, std::uint64_t, std::uint64_t, std::uint64_t,
                                                     std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                                     std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                                     std::uint64_t, std::uint64_t, std::uint64_t);
            void** vt = *reinterpret_cast<void***>(self->real);
            return reinterpret_cast<ForwardFn>(vt[pc])(self->real, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11,
                                                       a12, a13, a14);
        }
    }
}

// Console slots whose PC method takes floats in XMM registers, which the generic thunk does not carry.
void WINAPI console_clear_dsv(Probe* self, D3D12_CPU_DESCRIPTOR_HANDLE dsv, D3D12_CLEAR_FLAGS flags, FLOAT depth,
                              UINT8 stencil, UINT rects, const D3D12_RECT* rect) {
    record(51, self, {dsv.ptr, std::uint64_t(flags), 0, 0, 0, 0, 0, 0}, _ReturnAddress());
    if (self->real) self->real->ClearDepthStencilView(dsv, flags, depth, stencil, rects, rect);
}
void WINAPI console_depth_bounds(Probe* self, FLOAT min, FLOAT max) {
    record(70, self, {0, 0, 0, 0, 0, 0, 0, 0}, _ReturnAddress());
    // The bounds the title sets (the probe log has no XMM arguments): the first 24 calls.
    static std::atomic<unsigned> seen{0};
    if (seen.fetch_add(1, std::memory_order_relaxed) < 24)
        std::fprintf(stderr, "[rt] d3d12_xs: console OMSetDepthBounds(%.6f, %.6f) on list %u\n", min, max, self->id);
    if (!self->real) return;
    ID3D12GraphicsCommandList1* l1 = nullptr;
    if (SUCCEEDED(self->real->QueryInterface(IID_PPV_ARGS(&l1)))) {
        l1->OMSetDepthBounds(min, max);
        l1->Release();
    }
}

// Console slot 85 (+0x2a8): CopyTextureRegion(dst, x, y, z, src, box), the PC method (slot 16) with its six
// arguments (docs/d3d12_command_objects.md section 3.5a: the FSR DLL's calls at 0x7147 and 0x7191, footprint to
// texture and texture to texture). The retail executable first calls it after "Confirm" on the start screen (RVA
// 0x4f49be, (&dst, 0, 0 | 0, &src, null): the two locations 0x40 apart on its stack), right before the 25.11 device
// loss; it was dropped then. Each location is checked (a resource and a type of 0 or 1) before it is forwarded, and
// the first calls are logged with both locations.
void WINAPI console_copy_texture_region(Probe* self, const D3D12_TEXTURE_COPY_LOCATION* dst, UINT x, UINT y, UINT z,
                                        const D3D12_TEXTURE_COPY_LOCATION* src, const D3D12_BOX* box) {
    record(85, self,
           {reinterpret_cast<std::uint64_t>(dst), x, y, z, reinterpret_cast<std::uint64_t>(src),
            reinterpret_cast<std::uint64_t>(box), 0, 0},
           _ReturnAddress());
    if (!self->real) return;
    const auto valid = [](const D3D12_TEXTURE_COPY_LOCATION* l) {
        return l && l->pResource &&
               (l->Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX || l->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT);
    };
    static std::atomic<int> shown{0};
    const bool show = shown.fetch_add(1, std::memory_order_relaxed) < 12;
    if (show || !valid(dst) || !valid(src)) {
        const auto describe = [](const D3D12_TEXTURE_COPY_LOCATION* l, char* out, std::size_t size) {
            if (!l) {
                std::snprintf(out, size, "null");
            } else if (l->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT) {
                const auto& f = l->PlacedFootprint;
                std::snprintf(out, size, "resource %p footprint offset 0x%llx format %d %ux%ux%u pitch %u",
                              static_cast<void*>(l->pResource), static_cast<unsigned long long>(f.Offset),
                              int(f.Footprint.Format), f.Footprint.Width, f.Footprint.Height, f.Footprint.Depth,
                              f.Footprint.RowPitch);
            } else {
                std::snprintf(out, size, "resource %p type %d subresource %u", static_cast<void*>(l->pResource),
                              int(l->Type), l->SubresourceIndex);
            }
        };
        char d[160], s[160];
        describe(dst, d, sizeof d);
        describe(src, s, sizeof s);
        std::fprintf(stderr, "[rt] console-list: list %u CopyTextureRegion (slot 85) to (%u, %u, %u) of [%s] from [%s]%s%s\n",
                     self->id, x, y, z, d, s, box ? " with a box" : "",
                     valid(dst) && valid(src) ? "" : "; not a valid copy, dropped");
    }
    if (!valid(dst) || !valid(src)) return;
    self->real->CopyTextureRegion(dst, x, y, z, src, box);
}

template <std::size_t... I>
void fill(void** vtable, std::index_sequence<I...>) {
    ((vtable[I] = reinterpret_cast<void*>(&probe_slot<static_cast<unsigned>(I)>)), ...);
}

void** get_vtable() {
    static void** vtable = [] {
        static void* storage[kSlots];
        fill(storage, std::make_index_sequence<kSlots>{});
        storage[51] = reinterpret_cast<void*>(&console_clear_dsv);
        storage[70] = reinterpret_cast<void*>(&console_depth_bounds);
        storage[85] = reinterpret_cast<void*>(&console_copy_texture_region);
        return storage;
    }();
    return vtable;
}

HRESULT create(const std::uint32_t* desc, REFIID iid, void** out, ID3D12Device* device,
               std::uint64_t allocator) {
    if (!out) return E_POINTER;
    auto* probe = new (std::nothrow) Probe{get_vtable(), {}, {1}, 0, {}, iid};
    if (!probe) return E_OUTOFMEMORY;
    probe->id = g_next_id.fetch_add(1, std::memory_order_relaxed);
    if (desc) std::memcpy(probe->desc, desc, sizeof(probe->desc));
    if (device && forward_enabled()) {
        // desc word 0 is the list type (0 direct, 2 compute, as for the allocators). The PC list is created open, as
        // the console's is: the title closes it right away (RVA 0x17f6d48).
        const auto type = static_cast<D3D12_COMMAND_LIST_TYPE>(desc ? desc[0] : 0);
        auto* real_alloc = reinterpret_cast<ID3D12CommandAllocator*>(unwrap_object(allocator));
        ID3D12GraphicsCommandList* list = nullptr;
        const HRESULT hr = device->CreateCommandList(0, type, real_alloc, nullptr, IID_PPV_ARGS(&list));
        if (SUCCEEDED(hr) && list) {
            ID3D12GraphicsCommandList7* l7 = nullptr;
            if (SUCCEEDED(list->QueryInterface(IID_PPV_ARGS(&l7))) && l7) {
                list->Release();
                list = l7;
                probe->has7 = true;
            }
            probe->real = list;
        } else {
            static std::atomic<int> warned{0};
            if (warned.fetch_add(1) < 4)
                std::fprintf(stderr, "[rt] console-list: PC CreateCommandList(type %u) failed 0x%08lx; list %u is a "
                             "probe\n", unsigned(type), static_cast<unsigned long>(hr), probe->id);
        }
    }
    static std::atomic<bool> registered{false};
    if (!registered.exchange(true)) std::atexit([] { print_summary("exit"); });
    std::fprintf(stderr, "[rt] list-probe: device slot 73 -> probe list %u (%s, desc %08x %08x %08x %08x)\n",
                 probe->id, iid == kConsoleListIid ? "console list IID" : "IID_ID3D12GraphicsCommandList",
                 probe->desc[0], probe->desc[1], probe->desc[2], probe->desc[3]);
    *out = probe;
    return S_OK;
}

}  // namespace list_probe

}  // namespace xs_impl
}  // namespace rt::d3d12_xs
