// What xs_proxies.cpp, xs_memory.cpp, xs_pipeline.cpp, xs_resources.cpp and diag/diag_list_probe.cpp,
// diag/diag_placed_textures.cpp share: the Xbox-ABI device proxy, once one file (d3d12_xs_device.cpp). Its
// entities were in that file's unnamed namespace; they are in the inline namespace xs_impl now, internal to these files.
#pragma once

#include "../../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include "../../d3d12/xs/d3d12_xs_device.h"
#include "../../diag/d3d12_trace.h"
#include "../../diag/page_trace.h"
#include "../../loader/shims.h"  // rt::xmem::page_gone_hook
#include "../../d3d12/pso/shader_library.h"  // pl6::fspx_payload_from_parts for slot 67
#include "../../d3d12/model/command_list.h"  // pl6::console_signature_types (slot 41)

#include <windows.h>
#include <dxgi1_4.h>

#include "../../d3d12/dxgi/frame_pacer.h"
#include "../../diag/frame_times.h"  // PROJECTL6_FRAME_TIMES
#include "../../d3d12/xs/d3d12_xs_alloc_size.h"
#include "../../d3d12/xs/xg_xs.h"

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

namespace rt::d3d12_xs {
inline namespace xs_impl {

// The retail title calls device slots well past ID3D12Device14 (slot 133 at least); every slot past the PC device's
// vtable goes through the generic thunk and is refused with E_NOTIMPL, so the table must outlast the highest one.
constexpr unsigned kMaxSlots = 192;
static_assert(kMaxSlots > 133, "the proxy table must cover the slots the retail title calls (up to 133)");
static_assert(kMaxSlots > 83, "the proxy table must cover ID3D12Device14 (83 slots)");
static_assert(sizeof(void*) == 8, "the Xbox-ABI proxy is x64-only");
static_assert(sizeof(D3D12_CPU_DESCRIPTOR_HANDLE) == 8,
              "the Xbox handle ABI is an 8-byte value in RAX; the heap thunk converts the PC hidden-pointer form");
static_assert(sizeof(D3D12_RESOURCE_DESC) == 56, "the measured Xbox description prefix is 56 bytes");

struct DeviceProxy {
    void** vtable;          // offset 0: the caller's ID3D12Device* points here
    ID3D12Device* real;     // offset 8: the PC device every thunk forwards to
    void** real_vtable;
    unsigned slot_count;    // number of valid entries in real_vtable
    std::atomic<unsigned long> refs;
    // The device's IDXGIDevice1 (see "IDXGIDevice1 on the device" below): a title's IDXGIDevice1* points here.
    void** dxgi_vtable;
    DxgiAdapterProvider adapter_provider;
    std::atomic<int> gpu_thread_priority;
    std::atomic<unsigned> max_frame_latency;
    // The first-frame subset of SetFrameIntervalX/ScheduleFrameEventX/WaitFrameEventX. Tokens were never measured;
    // they start at 1 and only have to be fresh and non-zero for the boot sequence. Waiting returns at once: there is
    // no vblank source until a presenter exists, and a bounded zero wait cannot stall the first frame.
    std::atomic<std::uint32_t> frame_interval_us{0};
    std::atomic<std::uint32_t> frame_latency{1};
    std::atomic<bool> frame_event_scheduled{false};
    std::atomic<std::uint64_t> frame_next_token{1};
};

constexpr unsigned kHeapSlots = 11;  // IUnknown + ID3D12Object + DeviceChild + Pageable + GetDesc + 2 handles

struct HeapProxy {
    void** vtable;          // offset 0: the caller's ID3D12DescriptorHeap* points here
    ID3D12DescriptorHeap* real;
    DeviceProxy* device;    // keeps the Xbox-ABI device alive; GetDevice returns it
    void** real_vtable;
    std::atomic<unsigned long> refs;
};

// Title VA ranges made by slot 133 and the layer resource that stands for each (held: the title may release its
// reference, the range stays valid for views made from addresses in it).
struct PlacedRange {
    std::uint64_t base;
    std::uint64_t size;
    ID3D12Resource* resource;
    std::uint64_t bytes = 0;  // textures: a lower bound of their bytes (PROJECTL6_TEXTURE_VALIDITY's overlap test)
    bool view_made = false;   // textures: made by slot 70 for a view by address (create_at_view_address)
};

// Slot-133 buffers by base address (a lookup was a scan of every buffer placed). Several may start at one address:
// the earliest placed of those containing an address wins, as with the list this replaced.
struct PlacedBuffer {
    std::uint64_t size;
    ID3D12Resource* resource;
    std::uint64_t order;
};

// Reads `n` bytes at `p` into `out`; false when the memory is gone. No C++ objects: __try needs no unwinding.
inline bool guarded_read(const void* p, void* out, std::size_t n) {
    __try {
        std::memcpy(out, p, n);
        return true;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER
                                                                 : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
}

inline void element_shape(DXGI_FORMAT f, std::uint32_t& bytes, std::uint32_t& dim) {
    const unsigned v = unsigned(f);
    dim = 1;
    if (v >= 1 && v <= 4) bytes = 16;
    else if (v >= 5 && v <= 8) bytes = 12;
    else if (v >= 9 && v <= 22) bytes = 8;
    else if (v >= 48 && v <= 59) bytes = 2;
    else if (v >= 60 && v <= 66) bytes = 1;
    else if ((v >= 70 && v <= 72) || (v >= 79 && v <= 81)) bytes = 8, dim = 4;
    else if ((v >= 73 && v <= 78) || (v >= 82 && v <= 84) || (v >= 94 && v <= 99)) bytes = 16, dim = 4;
    else if (v == 85 || v == 86 || v == 115) bytes = 2;
    else bytes = 4;
}

// Queue slot 31: the console's GPU page mappings, (count, ranges, pool base, pool pages, 0). Measured on the retail
// executable (build A) at RVA 0xf2c470..0xf2cc7f, the streaming texture pool's commit: the title takes 64 KiB pages
// of the page pool it registered with device slot 74 (base and page count: the third and fourth arguments, the same
// globals), maps them for the CPU at one 24 GiB range (XMemMapPhysicalPagesScatter) and for the GPU at another with
// this call, as `count` ranges of 24 bytes { u64 va; u32 op count; u32 pad; const PageOp* ops }; each 12-byte op
// { u32 kind; u32 pool page; u32 pages } maps (kind 1, one pool page per op there) or unmaps (kind 2, pool page 0)
// `pages` consecutive pages from the range's va on. Slot-133 textures (the language list's rows, the UI images) are
// placed in the GPU range, so without this their pages stayed unmapped: "a title texture's pages can no longer be
// read". The GPU range gets host views of the same physical pages (xmem's alias_pages). ASSUMPTIONS: the console
// applies the mappings on the queue's timeline; here they happen at the call. Other kinds are skipped (logged).
// PROJECTL6_GPU_PAGE_MAPS=0 turns it off (E_NOTIMPL, as before).
struct GpuPageOp {
    std::uint32_t kind;
    std::uint32_t page;
    std::uint32_t pages;
};

struct GpuPageRange {
    std::uint64_t va;
    std::uint32_t ops;
    std::uint32_t pad;
    const GpuPageOp* op;
};

static_assert(sizeof(GpuPageOp) == 12 && sizeof(GpuPageRange) == 24);

// Device slot 74: (base VA, page count, out). Measured at the retail executable's RVA 0x1e6c2bb: the title allocates
// 99,776 physical pages (XMemAllocatePhysicalPages attributes 0x380), reserves a large-page range for them
// (XMemVirtualAlloc 0x20402000), maps them (XMemMapPhysicalPages) and passes the range here with the page count and a
// global that nothing else reads; a failure stops the title (int3 at 0x1e6c2c5).
// ASSUMPTION: it registers the mapped range as a pool the GPU may take pages from (as a page pool for tiled
// resources). The pages are already mapped on the host, so the range is recorded and an opaque 8-byte cookie (the
// base address) is written. Unmeasured: what the console writes there and the page size of the count.
struct PagePool {
    std::uint64_t va;
    std::uint64_t pages;
};

// The console command-list probe (diag/diag_list_probe.cpp).
namespace list_probe {

// {c3827890-4024-474c-98cf-645b51dc4874}
constexpr GUID kConsoleListIid = {0xc3827890, 0x4024, 0x474c, {0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74}};
constexpr unsigned kSlots = 512;
constexpr DWORD kStopExitCode = 0x4C495354;

struct Probe {
    void** vtable;
    // The console list is wider than its vtable: callers write commands inline at a cursor (+0x18) while it is below
    // its limits (+0x28 dispatch, +0x30 root arguments) and read state bytes at +0x140..+0x143, +0x344 and +0x544
    // (docs/d3d12_command_objects.md section 3.5a). Zeroed, the cursor is at its limits and every command goes
    // through the vtable (measured in the retail executable at RVA 0xbfe47: `cmp [list+0x18], [list+0x28]; jb inline`).
    std::uint8_t console_fields[0x600 - sizeof(void*)];
    std::atomic<unsigned long> refs;
    unsigned id;
    std::uint32_t desc[4];
    IID iid;  // the interface slot 73 was asked for; QueryInterface answers it too
    // PROJECTL6_LIST_FORWARD=1: the PC list the console slots below are forwarded to (ID3D12GraphicsCommandList7 when
    // the device has it), or null for a measurement-only probe.
    ID3D12GraphicsCommandList* real = nullptr;
    bool has7 = false;
    unsigned draws = 0;  // draws since the last Reset (PROJECTL6_LIST_SKIP digits)
};

enum class Mode { log, stop, off };

// ---- end of list_probe definitions

Mode mode();
void** get_vtable();
bool is_probe(const void* object);
void format_caller(const void* address, char* out, std::size_t size);
HRESULT create(const std::uint32_t* desc, REFIID iid, void** out, ID3D12Device* device = nullptr,
               std::uint64_t allocator = 0);
}  // namespace list_probe

// ---- end of moved definitions

// ---- Declared here, defined in one of the files ----------------------------------------------------------------

// xs_proxies.cpp
void note_slot(unsigned slot);
std::uint64_t hr_to_u64(HRESULT hr);
std::uint64_t unwrap_object(std::uint64_t object);
extern std::atomic<void* (*)(std::size_t, std::uint64_t)> g_title_xmem_alloc;

// xs_memory.cpp
extern std::mutex g_placed_ranges_mutex;
extern std::multimap<std::uint64_t, PlacedBuffer> g_placed_ranges;
extern std::uint64_t g_placed_order;
extern std::uint64_t g_placed_largest;
extern std::uint64_t g_prune_cursor;
extern std::vector<PlacedRange> g_placed_textures;
extern std::unordered_map<std::uint64_t, ID3D12Resource*> g_texture_at;
extern std::vector<ID3D12Resource*> g_textures_gone;
extern std::unordered_map<std::uint64_t, ID3D12Resource*> g_gone_at;
extern std::vector<std::uint64_t> g_gone_order;
extern std::atomic<unsigned> g_placed_insertions;
extern std::atomic<std::uint64_t> g_placed_pruned;
extern std::size_t g_texture_sweep_at;
bool pl6_texture_replace();
void keep_gone_texture_locked(std::uint64_t base, ID3D12Resource* resource);
ID3D12Resource* take_gone_texture_locked(std::uint64_t base);
void install_texture_page_hook();
void prune_textures_locked(std::vector<ID3D12Resource*>& dropped);
void prune_buffers_some_locked(std::vector<ID3D12Resource*>& dropped, unsigned count);
void release_pruned(std::vector<ID3D12Resource*>& dropped);
bool pl6_texture_used_sweep();
bool pl6_texture_validity();
void sweep_textures_locked(std::size_t keep_max, std::vector<ID3D12Resource*>& out);
ID3D12Resource* find_placed_texture(std::uint64_t va);
bool find_placed_range(std::uint64_t va, PlacedRange& out);


// xs_proxies.cpp (cont.)
void** get_vtable();

// xs_memory.cpp (cont.)
extern std::mutex g_gpu_history_mutex;
extern std::unordered_map<std::uint64_t, std::int64_t> g_gpu_history;
extern std::mutex g_page_pools_mutex;
extern std::vector<PagePool> g_page_pools;
HRESULT queue_gpu_page_mappings(std::uint64_t count, const GpuPageRange* ranges, std::uint64_t pool_va,
                                std::uint64_t pool_pages);
HRESULT proxy_register_page_pool(DeviceProxy* /*self*/, std::uint64_t va, std::uint64_t pages, std::uint64_t* out);

// xs_pipeline.cpp
HRESULT proxy_create_compute_pipeline_state(DeviceProxy* self, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
                                            std::uint64_t w2, std::uint64_t w3, const IID* riid, void** out);
HRESULT proxy_create_compute_pipeline_from_native_code(DeviceProxy* self, const void* desc,
                                                       const IID* riid, void** out);
HRESULT proxy_create_pipeline_55(DeviceProxy* /*self*/, const std::uint64_t* object, std::uint32_t count,
                                 const std::uint32_t* array, const IID* /*riid*/, void** out);
HRESULT proxy_create_pipeline_state_stream(DeviceProxy* self, const D3D12_PIPELINE_STATE_STREAM_DESC* desc,
                                           const IID* riid, void** out);
HRESULT proxy_create_library_graphics_pipeline(DeviceProxy* self, const std::uint64_t* desc, const IID* riid,
                                               void** out);
HRESULT proxy_create_command_signature(DeviceProxy* self, const D3D12_COMMAND_SIGNATURE_DESC* desc,
                                       ID3D12RootSignature* root, const IID* riid, void** out);

// xs_resources.cpp
extern std::atomic<PlacedAtVaHandler> g_placed_at_va;
HRESULT proxy_create_resource(DeviceProxy* self, const D3D12_HEAP_PROPERTIES* heap_properties,
                              D3D12_HEAP_FLAGS heap_flags, const D3D12_RESOURCE_DESC* xbox_desc,
                              D3D12_RESOURCE_STATES initial_state, const D3D12_CLEAR_VALUE* clear_value,
                              const IID* riid, void** out);
HRESULT proxy_create_placed_resource_x(DeviceProxy* self, void* va, const D3D12_RESOURCE_DESC* xbox_desc,
                                       std::uint32_t state, const IID* riid, void** out);
void proxy_buffer_view_at_address(DeviceProxy* self, const D3D12_RESOURCE_DESC* resource_desc,
                                  const std::uint8_t* view, std::uint64_t handle);
HRESULT proxy_create_sampler_x(DeviceProxy* self, const std::uint8_t* x, D3D12_CPU_DESCRIPTOR_HANDLE handle);
HRESULT proxy_create_committed_resource3(DeviceProxy* self, const D3D12_HEAP_PROPERTIES* heap,
                                         std::uint32_t heap_flags, const D3D12_RESOURCE_DESC* xbox_desc,
                                         std::uint32_t layout, const D3D12_CLEAR_VALUE* clear, std::uint64_t session,
                                         std::uint32_t castable_count, const DXGI_FORMAT* castable, const IID* riid,
                                         void** out);
bool console_xg_size(UINT count, const D3D12_RESOURCE_DESC* xbox_descs, D3D12_RESOURCE_ALLOCATION_INFO& info);

// diag/diag_placed_textures.cpp
void placed_texture_report_impl(std::FILE* out);
std::string texture_content_impl(ID3D12Resource* resource, std::uint64_t title_va);
std::string title_memory_text(std::uint64_t va);

}  // namespace xs_impl
}  // namespace rt::d3d12_xs
