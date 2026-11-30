// A Vulkan-backed ID3D12Device (PC ABI) for the Xbox-ABI device proxy (d3d12/xs/xs_proxies.cpp) to forward to.
// Implemented: queues, allocators, command lists, fences, descriptor heaps, render-target and depth-stencil views,
// committed buffers and textures (1D, 1D arrays, 2D, multisampled 2D, 3D) and their 1/2/3 variants, allocation
// info, CPU texture copies (WriteToSubresource/ReadFromSubresource), query heaps, a few feature queries. Everything else is a
// generated stub that reports itself once. See docs/d3d12_vulkan.md section 4.1/4.2 for what each answer means and
// what is still open.
#include "device_vk_includes.h"
#include "vk_tu.h"

// Phase 2a: functions split out into their own translation units live in rt::d3d12::vk_tu; the anonymous namespace
// below takes them in, so unqualified lookup finds them as it found them when they were defined in it.
namespace rt::d3d12 {
namespace {
using namespace rt::d3d12::vk_tu;
}  // namespace
}  // namespace rt::d3d12

namespace rt::d3d12 {
namespace hang_dump {
void start_main_profile();  // below: the periodic main-thread profile (PROJECTL6_MAIN_PROFILE)
}
void start_hang_dump_watch();  // below, after the device classes
bool startup_frame_lit_now();   // below: the title has presented a lit frame

// Title threads creating resources or device memory now. The PSO warm-up starts no build while it is not 0: in runs
// 53a/53b a title thread in vkAllocateMemory and the warm-up's workers in vkCreateGraphicsPipelines all waited on
// one lock of the driver and the boot hung.
std::atomic<int> g_allocations_in_flight{0};
// The pipeline-creation-cache-control feature is on (the PSO warm-up asks the cache alone first).
std::atomic<bool> g_pipeline_cache_control{false};
// When the title last asked for a pipeline (DeviceState::obtain_pipeline), for PROJECTL6_PSO_WARMUP_IDLE.
std::atomic<ULONGLONG> g_last_title_pipeline_ms{0};
// Threads in an allocation path now and since when (a hang dump names them); 16 slots, a 17th is not shown.
struct AllocationSlot {
    std::atomic<unsigned long> tid{0};
    std::atomic<std::uint64_t> since_ms{0};
};
AllocationSlot g_allocation_slots[16];
void replay_draw_outcome(const pl6::Draw& draw, const char* dropped, int line);  // pl6::replay_draw_outcome_hook
struct AllocationScope {
    AllocationScope() {
        g_allocations_in_flight.fetch_add(1, std::memory_order_relaxed);
        for (AllocationSlot& s : g_allocation_slots) {
            unsigned long none = 0;
            if (s.tid.compare_exchange_strong(none, GetCurrentThreadId())) {
                s.since_ms.store(GetTickCount64(), std::memory_order_relaxed);
                slot = &s;
                break;
            }
        }
    }
    ~AllocationScope() {
        // An allocation path over a second (vkAllocateMemory and friends inside): named with its thread.
        const ULONGLONG ms = GetTickCount64() - started;
        if (ms > 1000)
            std::fprintf(stderr, "[rt] d3d12: a resource/memory allocation took %llu ms on tid %lu (vkAllocateMemory "
                                 "or a bind inside)\n",
                         static_cast<unsigned long long>(ms), GetCurrentThreadId());
        if (slot) slot->tid.store(0);
        g_allocations_in_flight.fetch_sub(1, std::memory_order_relaxed);
    }
    AllocationSlot* slot = nullptr;
    ULONGLONG started = GetTickCount64();
    AllocationScope(const AllocationScope&) = delete;
    AllocationScope& operator=(const AllocationScope&) = delete;
};

// PROJECT L6 phase 1 split: the rest of this translation unit lives in fragments, included in the original order
// (the anonymous namespace, the classes and the order of static initialisation are unchanged).
#include "helpers_early.inc"
#include "pipeline_cache.inc"
#include "formats.inc"
#include "shader_library_load.inc"
#include "pipeline_notes.inc"
#include "texture_registry_early.inc"
#include "../../diag/diag_va_history.inc"
#include "table_switches.inc"
#include "device_state.members_a_core.inc"
#include "device_state.members_b_window.inc"
#include "device_state.members_c_tables.inc"
#include "formats_device.inc"
#include "device_precompile.inc"
#include "heap_descriptor.inc"
#include "resource.members_a_create.inc"
#include "resource.members_b_title.inc"
#include "heap_rootsig.inc"
#include "pipeline_stream.inc"
#include "pipeline_state.inc"
#include "pipeline_cache_shader.inc"
#include "descriptors.inc"
#include "query_heap.inc"
#include "compute_preload.inc"
#include "upscale.inc"
#include "device.members_a_create.inc"
#include "device.members_b_api_queue_pso.inc"
#include "device.members_c_api_resources.inc"
#include "device_precompile_monitor.inc"
#include "console_bridge_a.inc"
#include "../../diag/diag_watch_capture.inc"
#include "vram_mirror.inc"
#include "library_targets.inc"
#include "../../diag/diag_hang_dump.inc"
#include "console_bridge_b.inc"
#include "vram_mirror_compute.inc"
#include "resident_heap.inc"
#include "vram_sync_census.inc"
#include "table_scan.inc"
#include "e5_target.inc"
#include "texture_registry.inc"
#include "console_bridge_c.inc"
#include "heap_sync.inc"
#include "presenter_bindless.inc"
#include "../../diag/diag_fault_scan.inc"
#include "standalone.inc"
