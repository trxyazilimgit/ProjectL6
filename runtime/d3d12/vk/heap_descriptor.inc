// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 8767-8922):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: PlacedHeap, heap sync switches and tracker hooks, DescriptorHeap.
// Preceded by: d3d12/vk/device_precompile.inc.
// Title-placed shader-visible heaps (set_descriptor_heap_placement): CPU bytes in title memory, mirrored to the arena.
struct PlacedHeap {
    const std::uint8_t* cpu;
    std::uint8_t* arena;
    std::size_t bytes;
    // PROJECTL6_HEAP_SYNC_DIRTY: what the mirror holds, in host memory (the arena is write-combined: never read back), so
    // a sync compares title pages with it and writes only the pages that differ. Null: the full copy as before.
    // Owned by the DescriptorHeap; freed after its entry left g_placed_heaps.
    std::uint8_t* shadow;
    DeviceState* device;
    // PROJECTL6_HEAP_SYNC_TRACK: which pages the CPU wrote since the last sync (page protection). Null: every page is
    // compared. Owned by the DescriptorHeap like the shadow.
    pl6::heap_track::Tracker* track = nullptr;
};
std::atomic<DescriptorHeapPlacement> g_heap_placement{nullptr};
std::mutex g_placed_heaps_mutex;
std::vector<PlacedHeap> g_placed_heaps;

// PROJECTL6_HEAP_SYNC_DIRTY (default on; =0 the full memcpy of every placed heap at every ExecuteCommandLists).
bool pl6_heap_sync_dirty() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_HEAP_SYNC_DIRTY", v, sizeof v) && v[0] == '0');
    }();
    return on;
}

// PROJECTL6_HEAP_SYNC_TRACK (default on; =0 every sync compares every page of every placed heap, as before): a placed heap
// of at least PROJECTL6_HEAP_SYNC_TRACK_MIN_KB (default 64) KiB keeps its pages read-only between syncs, and a sync
// compares only the pages the CPU wrote since the last one (vk/heap_track.h). Needs PROJECTL6_HEAP_SYNC_DIRTY (the shadow).
bool pl6_heap_sync_track() {
    static const bool on = [] {
        char v[4] = {};
        return pl6_heap_sync_dirty() && !(pl6_env::GetA("PROJECTL6_HEAP_SYNC_TRACK", v, sizeof v) && v[0] == '0');
    }();
    return on;
}

// The tracker's hooks into xmem (once): the mapping generation of a 64 KiB block of title memory (0 elsewhere: xmem
// does not remap host memory), the watch, and xmem's reports of writes and aliases.
void heap_track_hooks() {
    static const bool done = [] {
        pl6::heap_track::g_gen = [](std::uintptr_t va) -> std::uint64_t {
            return rt::xmem::page_gen_exact(va) ? rt::xmem::page_gen_word(va).load(std::memory_order_seq_cst) : 0;
        };
        pl6::heap_track::g_watch = rt::xmem::watch_range_hook;
        // The GPU may write a block when the title's console protection there allows it, or when nothing records that
        // protection and the block lies in the title address window (translated shaders reach it through the window).
        pl6::heap_track::g_gpu_write = [](std::uintptr_t va, std::size_t bytes) -> bool {
            const int known = rt::xmem::gpu_write_hook ? rt::xmem::gpu_write_hook(va, bytes) : -1;
            if (known >= 0) return known == 1;
            const DeviceState* d = DeviceState::console.load();
            if (!d || !d->title_window.size) return true;
            return va + bytes > d->title_window.base && va < d->title_window.base + d->title_window.size;
        };
        rt::xmem::watched_page_hook = &pl6::heap_track::Tracker::note_external;
        return true;
    }();
    (void)done;
}

class DescriptorHeap final
    : public Child<DescriptorHeap, ID3D12DescriptorHeapStubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable,
                   ID3D12DescriptorHeap> {
public:
    // {4a7d2c90-5e1b-4f63-8c0a-91d3b6e2f417}
    static constexpr GUID kTag{0x4a7d2c90, 0x5e1b, 0x4f63, {0x8c, 0x0a, 0x91, 0xd3, 0xb6, 0xe2, 0xf4, 0x17}};

    // A shader-visible heap lives in the GPU address arena: its CPU handles point at the arena's host mapping and
    // its GPU handle is the console VA, so the bytes the game or Create*View writes are what shaders load. Other
    // heaps (RTV, DSV, non-visible staging heaps) stay in host memory.
    // A shader-visible heap that the arena cannot hold is not created (ok() is false, E_OUTOFMEMORY), as a
    // default-heap buffer is not: in host memory its GPU handle would be 0, and every table would read VA 0.
    DescriptorHeap(DeviceState& device, const D3D12_DESCRIPTOR_HEAP_DESC& desc) : device_(device), desc_(desc) {
        const VkDeviceSize bytes = VkDeviceSize(desc.NumDescriptors) * kDescriptorSize;
        if ((desc.Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) && device.arena.mapped) {
            if (!device.arena_allocate(bytes, 256, arena_offset_, DeviceState::arena_descriptor_heap)) {
                log_once("GPU address arena full (raise PROJECTL6_ARENA_MB); shader-visible heap size in KiB:",
                         int(std::min<VkDeviceSize>(bytes / 1024, INT_MAX)));
                return;
            }
            in_arena_ = true;
            cpu_ = device.arena.mapped + arena_offset_;
            std::memset(cpu_, 0, std::size_t(bytes));
            if (const DescriptorHeapPlacement place = g_heap_placement.load(std::memory_order_acquire)) {
                if (auto* title = static_cast<std::uint8_t*>(place(std::size_t(bytes)))) {
                    placed_ = true;
                    cpu_ = title;
                    // The mirror range was zeroed above: so is its shadow.
                    if (pl6_heap_sync_dirty()) shadow_.reset(new (std::nothrow) std::uint8_t[std::size_t(bytes)]());
                    // PROJECTL6_HEAP_SYNC_TRACK: before the heap is listed, so its first sync already uses it (every page dirty).
                    static const unsigned min_kb = [] {
                        char v[16] = {};
                        return pl6_env::GetA("PROJECTL6_HEAP_SYNC_TRACK_MIN_KB", v, sizeof v) ? unsigned(std::strtoul(v, nullptr, 10)) : 64u;
                    }();
                    if (shadow_ && pl6_heap_sync_track() && bytes >= VkDeviceSize(min_kb) * 1024) {
                        heap_track_hooks();
                        track_.reset(new (std::nothrow) pl6::heap_track::Tracker);
                        if (track_ && !track_->init(title, std::size_t(bytes))) track_.reset();
                        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_HEAP_SYNC_TRACK: placed heap %p + %llu KiB: %s; GPU-writable "
                                     "per the title's protection (compared every sync): %llu KiB\n",
                                     static_cast<void*>(title), static_cast<unsigned long long>(bytes / 1024),
                                     track_ ? "pages tracked by write protection" : "not tracked (compared every sync)",
                                     static_cast<unsigned long long>(track_ ? track_->gpu_bytes() / 1024 : 0));
                    }
                    std::lock_guard lock(g_placed_heaps_mutex);
                    g_placed_heaps.push_back(
                        {title, device.arena.mapped + arena_offset_, std::size_t(bytes), shadow_.get(), &device, track_.get()});
                }
            }
        } else {
            storage_.reset(new std::byte[std::size_t(bytes)]());
            cpu_ = reinterpret_cast<std::uint8_t*>(storage_.get());
        }
    }

    ~DescriptorHeap() override {
        if (placed_) {
            std::lock_guard lock(g_placed_heaps_mutex);
            std::erase_if(g_placed_heaps, [this](const PlacedHeap& h) { return h.cpu == cpu_; });
        }
        if (in_arena_) device_.arena_release(arena_offset_, VkDeviceSize(desc_.NumDescriptors) * kDescriptorSize,
                                            DeviceState::arena_descriptor_heap);
    }

    bool ok() const { return cpu_ != nullptr; }

    // A node mask of 0 reads back as the one node of a single adapter, as on the PC runtime (d3d12_node_mask_test).
    D3D12_DESCRIPTOR_HEAP_DESC STDMETHODCALLTYPE GetDesc() override {
        D3D12_DESCRIPTOR_HEAP_DESC desc = desc_;
        if (!desc.NodeMask) desc.NodeMask = 1;
        return desc;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE STDMETHODCALLTYPE GetCPUDescriptorHandleForHeapStart() override {
        return {reinterpret_cast<SIZE_T>(cpu_)};
    }
    D3D12_GPU_DESCRIPTOR_HANDLE STDMETHODCALLTYPE GetGPUDescriptorHandleForHeapStart() override {
        if (!(desc_.Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)) return {0};
        if (!in_arena_) log_once("shader-visible heap without a GPU address arena; flags", int(desc_.Flags));
        return {in_arena_ ? UINT64(arena_offset_) : 0};
    }

private:
    DeviceState& device_;
    D3D12_DESCRIPTOR_HEAP_DESC desc_;
    std::unique_ptr<std::byte[]> storage_;
    std::uint8_t* cpu_ = nullptr;
    VkDeviceSize arena_offset_ = 0;
    bool in_arena_ = false;
    bool placed_ = false;  // cpu_ is title memory (set_descriptor_heap_placement), mirrored to the arena range
    std::unique_ptr<std::uint8_t[]> shadow_;  // PROJECTL6_HEAP_SYNC_DIRTY: the mirror's bytes in host memory
    // PROJECTL6_HEAP_SYNC_TRACK. Destroyed after the heap left g_placed_heaps (the destructor's body); gives the pages
    // their protection back.
    std::unique_ptr<pl6::heap_track::Tracker> track_;
};

