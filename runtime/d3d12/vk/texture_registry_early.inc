// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 1241-1320):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: the mirror upload, memory priority and table-seen globals, forget_table_pages; image owners and released images are their own translation unit texture_registry_early.cpp since phase 2a.
// Preceded by: d3d12/vk/pipeline_notes.inc.

static std::atomic<VkSemaphore> g_mirror_upload_semaphore{VK_NULL_HANDLE};
static std::atomic<std::uint64_t> g_mirror_upload_value{0};
// VK_EXT_memory_priority / VK_EXT_pageable_device_local_memory, enabled at device creation where the driver has them
// (PROJECTL6_PAGEABLE_VRAM=0 turns them off). With pageable VRAM the OS (WDDM) pages the device's allocations between
// VRAM and system memory itself, least recently used and lowest priority first, as it does for a D3D12 game: the
// budget steering, which put everything made after the budget was reached in system memory for good, is then off
// (PROJECTL6_VRAM_BUDGET=1 keeps it). Render targets, depth and UAV resources get priority 1.0, the rest 0.5, readback
// memory 0.2.
static std::atomic<bool> g_memory_priority{false};
static std::atomic<bool> g_pageable_vram{false};

// What a device's children need from it, kept apart from the COM class so children can hold a plain pointer.
// console_import_table_buffers: the 2 MiB pages of the title's memory whose buffers it imported (or found not to be
// title memory). Entries go when the title unmaps pages there (DeviceState::invalidate_window_pages: the imports went
// too, and a later table names the new pages), and the set starts over past 65536 pages (128 GiB of addresses):
// it used to keep every page for the run, and a page whose import was dropped was never imported again.
std::mutex g_table_seen_mutex;
std::set<std::uint64_t> g_table_seen;
constexpr std::uint64_t kTableSeenStep = std::uint64_t(2) << 20;
std::atomic<std::uint64_t> g_table_seen_generation{0};  // bumped when g_table_seen loses entries
void forget_table_pages(std::uint64_t va, std::uint64_t bytes) {
    std::lock_guard lock(g_table_seen_mutex);
    if (g_table_seen.empty() || !bytes) return;
    g_table_seen.erase(g_table_seen.lower_bound(va & ~(kTableSeenStep - 1)), g_table_seen.lower_bound(va + bytes));
    g_table_seen_generation.fetch_add(1, std::memory_order_relaxed);
}

