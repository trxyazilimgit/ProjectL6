// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 2031-4033):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: struct DeviceState: its head and first members.
// Preceded by: d3d12/vk/table_switches.inc.
struct DeviceState {
    // PROJECTL6_DEPTH_UAV: the thread creating a fmt118 depth-stencil texture with unordered access right now
    // (create_at_host_address), whose image texture_format stores as D16_UNORM (0: none).
    std::atomic<DWORD> depth_uav_creating{0};
    VulkanDeviceInfo info;
    std::vector<std::uint32_t> families;

    template<typename CreateInfo>
    void share(CreateInfo& create) const {
        if (families.size() < 2) return;
        create.sharingMode = VK_SHARING_MODE_CONCURRENT;
        create.queueFamilyIndexCount = std::uint32_t(families.size());
        create.pQueueFamilyIndices = families.data();
    }
    std::unique_ptr<pl6::VulkanContext> context;
    VkPhysicalDeviceMemoryProperties memory{};
    // D3D-96: upload-heap buffers prefer DEVICE_LOCAL | HOST_VISIBLE memory, so the GPU reads them from VRAM. Only
    // with Resizable BAR (pl6::resizable_bar); PROJECTL6_UPLOAD_SYSMEM=1 keeps them in system memory to compare.
    bool upload_in_vram = false;
    // D3D-299: the first texture or default-heap buffer that lands outside device-local memory is logged, once.
    mutable std::once_flag spill_logged;
    // VK_EXT_memory_budget (supported by the physical device): what the OS lets this process keep in each heap.
    // allocate() sends a texture or buffer that only prefers VRAM to system memory once a device-local heap is near
    // its budget, so the runtime's own VRAM-only allocations (descriptor tables, scratch) keep room, and the driver
    // is not pushed into overcommit (on Windows, WDDM demotion and stalls, or VK_ERROR_OUT_OF_DEVICE_MEMORY).
    // PROJECTL6_VRAM_RESERVE_MB sets the headroom kept free (default 1536: run 58 hung with heap 0 at 6.22 of a
    // 6.67 GiB budget that had dropped from 7.02, the driver paging while it grew its shader heap).
    PFN_vkGetPhysicalDeviceMemoryProperties2 memory_properties2 = nullptr;
    bool memory_budget = false;
    // The pipeline LRU (pipeline_lru_round): the deferred compute PSOs whose pipeline may be destroyed while unused
    // and made again at their next dispatch. A PSO leaves the set first thing in its destructor.
    std::mutex lru_mutex;
    std::set<PipelineState*> lru_pipelines;
    VkDeviceSize vram_reserve = VkDeviceSize(1536) << 20;

    // True when a device-local heap uses over 90% of its budget (false without VK_EXT_memory_budget).
    bool vram_pressure() const {
        if (!memory_budget || !memory_properties2) return false;
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &budget};
        memory_properties2(info.physical, &properties);
        for (std::uint32_t i = 0; i < properties.memoryProperties.memoryHeapCount; ++i)
            if ((properties.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
                budget.heapBudget[i] && budget.heapUsage[i] * 10 > budget.heapBudget[i] * 9)
                return true;
        return false;
    }

    // A background (not needed now) compute pipeline build may start: the GPU has finished what was submitted
    // (waited for up to 200 ms) and VRAM is not under pressure. Run 58: a lazy prebuild in vkCreateComputePipelines
    // -> NtGdiDdDDIUpdateGpuVirtualAddress while queue 0's last 8 submissions never completed (a WDDM paging cycle
    // suspected: the shader heap growing, paging behind queue 0's work, that work behind the paging).
    bool background_build_allowed() const {
        if (vram_pressure()) return false;
        return context && context->wait_queues_idle(200);
    }
    mutable std::once_flag budget_logged;

    // True when `bytes` more in `heap` would pass its budget less the reserve and `extra` (false without the
    // extension).
    bool over_budget(std::uint32_t heap, VkDeviceSize bytes, VkDeviceSize extra = 0) const {
        if (!memory_budget || !memory_properties2 || heap >= VK_MAX_MEMORY_HEAPS) return false;
        // The query asks the kernel (WDDM) each time: it is made at most every 100 ms, not on every allocation.
        std::lock_guard lock(budget_mutex);
        const ULONGLONG now = GetTickCount64();
        if (!budget_read_at || now - budget_read_at >= 100) {
            budget_cache = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
            VkPhysicalDeviceMemoryProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                                                         &budget_cache};
            memory_properties2(info.physical, &properties);
            budget_cache.pNext = nullptr;
            budget_read_at = now;
        }
        const VkDeviceSize limit = budget_cache.heapBudget[heap];
        if (!limit) return false;
        // The driver's own share (heap usage less what the runtime allocated: its shader/ISA heap and the like) is in
        // heapUsage already, but it keeps growing after textures were placed (run 79: 247 -> 2145 MiB in 60 s of
        // compute builds, then a GPU stall at 6.55 of 6.88 GiB). So half of it more is kept free as well
        // (PROJECTL6_VRAM_DRIVER_HEADROOM_PCT, default 50, capped at 2 GiB): textures and buffers spill earlier while
        // the shader heap grows.
        static const VkDeviceSize driver_pct = [] {
            char t[8] = {};
            return pl6_env::GetA("PROJECTL6_VRAM_DRIVER_HEADROOM_PCT", t, sizeof t)
                       ? VkDeviceSize(std::strtoul(t, nullptr, 10))
                       : VkDeviceSize(50);
        }();
        const VkDeviceSize used = budget_cache.heapUsage[heap];
        const VkDeviceSize counted = pl6::driver_calls::counted_local.load(std::memory_order_relaxed);
        const VkDeviceSize driver_own = used > counted ? used - counted : 0;
        const VkDeviceSize driver_headroom = std::min(driver_own * driver_pct / 100, VkDeviceSize(2) << 30);
        const VkDeviceSize reserve = std::min(vram_reserve, limit / 4) + extra + driver_headroom;
        return budget_cache.heapUsage[heap] + bytes + reserve > limit;
    }
    mutable std::atomic<std::uint64_t> budget_steered_bytes{0};
    mutable std::mutex budget_mutex;
    mutable VkPhysicalDeviceMemoryBudgetPropertiesEXT budget_cache{};
    mutable ULONGLONG budget_read_at = 0;

    // What D3D12_OPTIONS1 answers with: the physical device's own subgroup facts, read on first use.
    struct SubgroupFacts {
        UINT lane_min = 0;
        UINT lane_max = 0;
        bool wave_ops = false;
    };
    SubgroupFacts subgroups;
    std::once_flag subgroups_once;
    // VkPhysicalDeviceMeshShaderPropertiesEXT, read on first use by a mesh PSO; zeros when it cannot be asked.
    VkPhysicalDeviceMeshShaderPropertiesEXT mesh_properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
    bool mesh_properties_read = false;
    std::mutex mesh_properties_mutex;
    PFN_vkGetPhysicalDeviceFormatProperties format_properties = nullptr;
    PFN_vkGetPhysicalDeviceImageFormatProperties image_format_properties = nullptr;
    PFN_vkGetPhysicalDeviceImageFormatProperties2 image_format_properties2 = nullptr;
    PFN_vkGetDeviceImageMemoryRequirements image_requirements = nullptr;  // Vulkan 1.3 or VK_KHR_maintenance4
    LUID luid{};       // VkPhysicalDeviceIDProperties::deviceLUID; zero when the driver reports none
    pl6::cached_pso::Identity pso_identity;  // what GetCachedBlob records and CachedPSO is checked against
    std::once_flag pipeline_cache_once;
    VkPipelineCache pipeline_cache_handle = VK_NULL_HANDLE;
    VkPipelineCache dictionary_primer_handle = VK_NULL_HANDLE;  // the blob's compression dictionary, registered before any compile
    std::uint32_t dictionary_id = 0;  // its zstd dictionary id; 0: none was registered

    VkPipelineCache pipeline_cache() {
        std::call_once(pipeline_cache_once, [this] {
            const auto& vk = context->vk;
            if (!vk.vkCreatePipelineCache || !vk.vkDestroyPipelineCache) return;
            pipeline_cache_handle = create_seeded_pipeline_cache(vk.vkCreatePipelineCache, info.device, pso_identity,
                                                                 last_saved_bytes);
            if (pipeline_cache_handle) return;
            const VkPipelineCacheCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
            if (vk.vkCreatePipelineCache(info.device, &create, nullptr, &pipeline_cache_handle) != VK_SUCCESS)
                pipeline_cache_handle = VK_NULL_HANDLE;
        });
        // Without EXTERNALLY_SYNCHRONIZED_BIT the driver synchronizes concurrent pipeline creation using this cache.
        return pipeline_cache_handle;
    }

    // PROJECTL6_PIPELINE_SIDE_CACHE (default on with pipelineCreationCacheControl): pipelines go to the main cache
    // only as a lookup (VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT); a miss is looked up in, and
    // compiled into, a second cache of this machine's game-run compiles, pipeline_cache.bin.run, saved on a
    // pipeline worker 10 s after new pipelines through a temporary file and a rename. Run 109: 552 graphics
    // compiles (310 s, single mesh-shader ones 12-34 s, the title waiting for them) grew the 2.05 GB main cache by
    // 5 MB, so they were compiled again every run; whether the driver stops adding to a cache near 2 GiB is not
    // known (suspected). The small cache also keeps the 2 GB vkGetPipelineCacheData off the run.
    static bool side_cache_on() {
        static const bool on = [] {
            char v[4] = {};
            if (pl6_env::GetA("PROJECTL6_PIPELINE_SIDE_CACHE", v, sizeof v) && v[0] == '0') return false;
            return pipeline_cache_persistent() && g_pipeline_cache_control.load();
        }();
        return on;
    }
    // A miss in both caches is compiled into a third, empty cache of this run's compiles (fresh_cache_handle); a save
    // writes the side cache with them merged in. Why (scratch probe 2026-11-30; runs 282/283 "side_grew=0"): an
    // NVIDIA cache that already holds an entry under a pipeline's 16-byte key that the driver will not use (the
    // lookup misses although the key is the same) does not take the new compile either: the entry is neither
    // replaced nor added (the saved blob is byte for byte the old one), and vkMergePipelineCaches does not replace
    // it. Such a pipeline was compiled again in every run. The save drops from the side cache's blob every entry
    // whose key this run compiled, then merges this run's compiles in, so the next run finds them.
    // The unusable entries are the ones compressed with a compression dictionary the process did not register first
    // (the driver has one per process; see prime_pipeline_dictionary); with that dictionary registered before any
    // compile they no longer arise, and blob_keep_dictionary removes those an older run left in the side cache.
    std::once_flag side_once;
    VkPipelineCache side_cache_handle = VK_NULL_HANDLE;
    VkPipelineCache fresh_cache_handle = VK_NULL_HANDLE;  // this run's compiles (empty at start)
    std::size_t fresh_saved_bytes = 0;                    // its size at the last save (side_save_mutex)
    std::mutex side_save_mutex;
    std::size_t side_saved_bytes = 0;
    // The NVIDIA cache blob: the 32-byte Vulkan header, a u32 entry count, then entries of a 60-byte header (the
    // 16-byte key first, the payload size at +16) and the payload. The compression dictionary is an entry too (key
    // ends in "_NVDICT_"); it is never dropped. Another layout: false / -1, nothing changed.
    static bool blob_keys(const std::vector<std::uint8_t>& d, std::vector<std::array<std::uint8_t, 16>>& keys) {
        if (d.size() < 36) return false;
        std::uint32_t n = 0;
        std::memcpy(&n, d.data() + 32, 4);
        std::size_t off = 36;
        for (std::uint32_t i = 0; i < n; ++i) {
            if (off + 60 > d.size()) return false;
            std::uint32_t size = 0;
            std::memcpy(&size, d.data() + off + 16, 4);
            if (off + 60 + std::size_t(size) > d.size()) return false;
            if (std::memcmp(d.data() + off + 8, "_NVDICT_", 8) != 0) {
                std::array<std::uint8_t, 16> k;
                std::memcpy(k.data(), d.data() + off, 16);
                keys.push_back(k);
            }
            off += 60 + std::size_t(size);
        }
        return true;
    }
    // Removes, in place, the entries of `d` whose key is in `drop` (sorted); the number removed, -1: not parsed.
    static long blob_drop(std::vector<std::uint8_t>& d, const std::vector<std::array<std::uint8_t, 16>>& drop) {
        if (d.size() < 36) return -1;
        std::uint32_t n = 0, kept = 0;
        std::memcpy(&n, d.data() + 32, 4);
        std::size_t off = 36, out = 36;
        long dropped = 0;
        for (std::uint32_t i = 0; i < n; ++i) {
            if (off + 60 > d.size()) return -1;
            std::uint32_t size = 0;
            std::memcpy(&size, d.data() + off + 16, 4);
            const std::size_t whole = 60 + std::size_t(size);
            if (off + whole > d.size()) return -1;
            std::array<std::uint8_t, 16> k;
            std::memcpy(k.data(), d.data() + off, 16);
            if (std::binary_search(drop.begin(), drop.end(), k)) {
                ++dropped;
            } else {
                if (out != off) std::memmove(d.data() + out, d.data() + off, whole);
                out += whole;
                ++kept;
            }
            off += whole;
        }
        d.resize(out);
        std::memcpy(d.data() + 32, &kept, 4);
        return dropped;
    }
    // The dictionary id a blob entry's payload (u32 size, then a zstd frame) was compressed with; 0: none, or not
    // a zstd frame.
    static std::uint32_t entry_dictionary_id(const std::uint8_t* payload, std::size_t size) {
        if (size < 10 || payload[4] != 0x28 || payload[5] != 0xB5 || payload[6] != 0x2F || payload[7] != 0xFD) return 0;
        const std::uint8_t descriptor = payload[8];
        static constexpr std::size_t id_bytes[4] = {0, 1, 2, 4};
        const std::size_t width = id_bytes[descriptor & 3];
        const std::size_t at = 9 + ((descriptor & 0x20) ? 0 : 1);  // after the window byte unless single segment
        if (!width || at + width > size) return 0;
        std::uint32_t id = 0;
        std::memcpy(&id, payload + at, width);
        return id;
    }
    // NVIDIA uses one compression dictionary per process (prime_pipeline_dictionary registers the main cache's):
    // an entry compressed with another one is never used, and while it sits under its key a new compile of that
    // pipeline is not stored. Removes, in place, the entries of `d` compressed with a dictionary other than `keep`,
    // and the dictionary entries of another id; the number removed, -1: not parsed (nothing changed).
    static long blob_keep_dictionary(std::vector<std::uint8_t>& d, std::uint32_t keep) {
        if (d.size() < 36 || !keep) return -1;
        std::uint32_t n = 0, kept = 0;
        std::memcpy(&n, d.data() + 32, 4);
        std::size_t off = 36, out = 36;
        long dropped = 0;
        for (std::uint32_t i = 0; i < n; ++i) {
            if (off + 60 > d.size()) return -1;
            std::uint32_t size = 0;
            std::memcpy(&size, d.data() + off + 16, 4);
            const std::size_t whole = 60 + std::size_t(size);
            if (off + whole > d.size()) return -1;
            std::uint32_t id = 0;
            if (!std::memcmp(d.data() + off + 8, "_NVDICT_", 8)) {
                if (size >= 8) std::memcpy(&id, d.data() + off + 60 + 4, 4);  // after the zstd dictionary magic
                if (!id) id = keep;
            } else {
                id = entry_dictionary_id(d.data() + off + 60, size);
            }
            if (id && id != keep) {
                ++dropped;
            } else {
                if (out != off) std::memmove(d.data() + out, d.data() + off, whole);
                out += whole;
                ++kept;
            }
            off += whole;
        }
        d.resize(out);
        std::memcpy(d.data() + 32, &kept, 4);
        return dropped;
    }
    std::atomic<unsigned> side_new{0};
    std::atomic<ULONGLONG> side_last_save{0};
    std::atomic<bool> side_save_queued{false};
    std::atomic<unsigned> side_hits{0}, main_hits{0}, side_compiles{0};
    static std::filesystem::path side_cache_path() {
        std::filesystem::path p = pipeline_cache_path();
        if (!p.empty()) p += L".run";
        return p;
    }
    VkPipelineCache side_cache() {
        std::call_once(side_once, [this] {
            const auto& vk = context->vk;
            std::vector<std::uint8_t> data;
            const std::filesystem::path path = side_cache_path();
            if (!path.empty())
                if (std::FILE* f = _wfopen(path.c_str(), L"rb")) {
                    std::fseek(f, 0, SEEK_END);
                    const long n = std::ftell(f);
                    std::fseek(f, 0, SEEK_SET);
                    if (n > 0) {
                        data.resize(std::size_t(n));
                        if (std::fread(data.data(), 1, data.size(), f) != data.size()) data.clear();
                    }
                    std::fclose(f);
                }
            if (!data.empty() && !pl6::pso_journal::cache_header_matches(data.data(), data.size(), pso_identity.vendor,
                                                                             pso_identity.device, pso_identity.cache_uuid))
                data.clear();
            if (!data.empty() && dictionary_id) {  // the one dictionary of this process: see blob_keep_dictionary
                const long other = blob_keep_dictionary(data, dictionary_id);
                if (other < 0) data.clear();  // not parsed: possibly half moved
                else if (other)
                    std::fprintf(stderr, "[rt] d3d12: pipeline side cache: %ld entries compressed with another "
                                 "dictionary than the main cache's (%08x) left out; they are compiled again\n",
                                 other, dictionary_id);
            }
            VkPipelineCacheCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
            create.initialDataSize = data.size();
            create.pInitialData = data.empty() ? nullptr : data.data();
            if (vk.vkCreatePipelineCache(info.device, &create, nullptr, &side_cache_handle) != VK_SUCCESS) {
                create.initialDataSize = 0;
                create.pInitialData = nullptr;
                if (vk.vkCreatePipelineCache(info.device, &create, nullptr, &side_cache_handle) != VK_SUCCESS)
                    side_cache_handle = VK_NULL_HANDLE;
                data.clear();
            }
            side_saved_bytes = data.size();
            if (side_cache_handle && vk.vkMergePipelineCaches) {
                const VkPipelineCacheCreateInfo empty{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
                if (vk.vkCreatePipelineCache(info.device, &empty, nullptr, &fresh_cache_handle) != VK_SUCCESS)
                    fresh_cache_handle = VK_NULL_HANDLE;
            }
            std::fprintf(stderr, "[rt] d3d12: pipeline side cache: loaded %zu bytes from %s (this run's compiles: %s)\n",
                         data.size(), reinterpret_cast<const char*>(path.u8string().c_str()),
                         fresh_cache_handle ? "own cache, merged in at save" : "into the side cache");
        });
        return side_cache_handle;
    }
    void save_side_cache() {
        if (!side_cache_handle || !side_new.load(std::memory_order_relaxed)) return;
        std::unique_lock lock(side_save_mutex, std::try_to_lock);
        if (!lock.owns_lock()) return;
        side_new.store(0, std::memory_order_relaxed);
        side_last_save.store(GetTickCount64(), std::memory_order_relaxed);
        auto& vk = context->vk;
        std::vector<std::uint8_t> data;
        long replaced = 0;
        std::size_t fresh_bytes = 0;
        if (fresh_cache_handle) {
            if (vk.vkGetPipelineCacheData(info.device, fresh_cache_handle, &fresh_bytes, nullptr) != VK_SUCCESS ||
                fresh_bytes <= 36 || fresh_bytes == fresh_saved_bytes)
                return;
            std::vector<std::array<std::uint8_t, 16>> keys;
            bool parsed = false;
            {
                std::vector<std::uint8_t> fresh(fresh_bytes);
                if (vk.vkGetPipelineCacheData(info.device, fresh_cache_handle, &fresh_bytes, fresh.data()) != VK_SUCCESS)
                    return;
                fresh.resize(fresh_bytes);
                parsed = blob_keys(fresh, keys);
            }
            std::sort(keys.begin(), keys.end());
            std::size_t side_bytes = 0;
            if (vk.vkGetPipelineCacheData(info.device, side_cache_handle, &side_bytes, nullptr) != VK_SUCCESS) return;
            data.resize(side_bytes);
            if (side_bytes &&
                vk.vkGetPipelineCacheData(info.device, side_cache_handle, &side_bytes, data.data()) != VK_SUCCESS)
                return;
            data.resize(side_bytes);
            replaced = parsed && !data.empty() ? blob_drop(data, keys) : -1;
            VkPipelineCacheCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
            create.initialDataSize = data.size();
            create.pInitialData = data.empty() ? nullptr : data.data();
            VkPipelineCache merged = VK_NULL_HANDLE;
            if (vk.vkCreatePipelineCache(info.device, &create, nullptr, &merged) != VK_SUCCESS) return;
            data = {};
            std::size_t merged_bytes = 0;
            if (vk.vkMergePipelineCaches(info.device, merged, 1, &fresh_cache_handle) == VK_SUCCESS &&
                vk.vkGetPipelineCacheData(info.device, merged, &merged_bytes, nullptr) == VK_SUCCESS && merged_bytes) {
                data.resize(merged_bytes);
                if (vk.vkGetPipelineCacheData(info.device, merged, &merged_bytes, data.data()) == VK_SUCCESS)
                    data.resize(merged_bytes);
                else
                    data.clear();
            }
            vk.vkDestroyPipelineCache(info.device, merged, nullptr);
            if (data.empty()) return;
        } else {
            std::size_t side_bytes = 0;
            if (vk.vkGetPipelineCacheData(info.device, side_cache_handle, &side_bytes, nullptr) != VK_SUCCESS ||
                !side_bytes || side_bytes == side_saved_bytes)
                return;
            data.resize(side_bytes);
            if (vk.vkGetPipelineCacheData(info.device, side_cache_handle, &side_bytes, data.data()) != VK_SUCCESS) return;
            data.resize(side_bytes);
        }
        const std::size_t size = data.size();
        const std::filesystem::path path = side_cache_path();
        if (path.empty()) return;
        std::filesystem::path temporary = path;
        temporary += L".tmp";
        bool written = false;
        if (std::FILE* f = _wfopen(temporary.c_str(), L"wb")) {
            written = std::fwrite(data.data(), 1, size, f) == size;
            written = (std::fclose(f) == 0) && written;
        }
        if (written && MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            side_saved_bytes = size;
            if (fresh_cache_handle) fresh_saved_bytes = fresh_bytes;
            std::fprintf(stderr, "[rt] d3d12: pipeline side cache: wrote %zu bytes (this run: %u compiled into it, %ld "
                         "unusable old entries under their keys replaced, %u found in it, %u in the main cache)\n", size,
                         side_compiles.load(), replaced, side_hits.load(), main_hits.load());
        } else {
            DeleteFileW(temporary.c_str());
        }
    }
    // A save on a pipeline worker, at most every 10 s.
    void queue_side_save();
    // The main cache as a lookup, then the side cache (above). `create(cache, extra_flags)` makes the pipeline.
    // `lookup_only` (PROJECTL6_PIPELINE_PRELOAD): only the lookups; VK_PIPELINE_COMPILE_REQUIRED when neither cache has it
    // (or when a lookup cannot be asked: no cache control, no cache), nothing compiled.
    // `compiled` (optional): set true when neither cache had it and the driver compiled it into the side cache (the
    // PSO store's in-game list, PROJECTL6_PRECOMPILE_INGAME_LIST); left as it is otherwise (unknown without the side cache).
    template <class Create>
    VkResult create_two_caches(VkPipelineCache main, const Create& create, bool lookup_only = false,
                               bool* compiled = nullptr) {
        if (lookup_only) {
            if (!main || !g_pipeline_cache_control.load()) return VK_PIPELINE_COMPILE_REQUIRED;
            VkResult r = create(main, VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
            if (r == VK_SUCCESS) {
                main_hits.fetch_add(1, std::memory_order_relaxed);
                return r;
            }
            if (side_cache_on() && side_cache()) {
                r = create(side_cache_handle, VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
                if (r == VK_SUCCESS) {
                    side_hits.fetch_add(1, std::memory_order_relaxed);
                    return r;
                }
                if (r == VK_PIPELINE_COMPILE_REQUIRED && fresh_cache_handle) {
                    r = create(fresh_cache_handle, VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
                    if (r == VK_SUCCESS) {
                        side_hits.fetch_add(1, std::memory_order_relaxed);
                        return r;
                    }
                }
            }
            return r;  // VK_PIPELINE_COMPILE_REQUIRED: a miss; another error: the driver refused the lookup
        }
        if (!side_cache_on() || !main || !side_cache()) {
            static std::atomic<bool> told{false};
            if (!told.exchange(true))
                std::fprintf(stderr, "[rt] d3d12: pipeline side cache not used (on %d, main cache %d, side cache %d)\n",
                             int(side_cache_on()), int(main != VK_NULL_HANDLE), int(side_cache() != VK_NULL_HANDLE));
            return create(main, VkPipelineCreateFlags(0));
        }
        const auto t0 = std::chrono::steady_clock::now();
        const char* how = "main-cache hit";
        VkResult r = create(main, VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
        if (r == VK_SUCCESS) {
            main_hits.fetch_add(1, std::memory_order_relaxed);
        } else if (r != VK_PIPELINE_COMPILE_REQUIRED) {
            how = "main cache (lookup refused)";
            r = create(main, VkPipelineCreateFlags(0));
        } else {
            r = create(side_cache_handle, VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
            if (r == VK_PIPELINE_COMPILE_REQUIRED && fresh_cache_handle)  // compiled earlier in this run
                r = create(fresh_cache_handle, VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
            if (r == VK_SUCCESS) {
                how = "side-cache hit";
                side_hits.fetch_add(1, std::memory_order_relaxed);
            } else {
                how = "compiled into the side cache";
                r = create(fresh_cache_handle ? fresh_cache_handle : side_cache_handle, VkPipelineCreateFlags(0));
                if (r == VK_SUCCESS) {
                    side_compiles.fetch_add(1, std::memory_order_relaxed);
                    side_new.fetch_add(1, std::memory_order_relaxed);
                    if (compiled) *compiled = true;
                    queue_side_save();
                }
            }
        }
        // Which way slow creations went (run 110: 1.6 s ones and no side-cache save: hits or compiles?), and the
        // counts every 10 s.
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ms > 300.0)
            std::fprintf(stderr, "[rt] d3d12: pipeline creation %.0f ms: %s (result %d)\n", ms, how, int(r));
        static std::atomic<ULONGLONG> last{0};
        const ULONGLONG now = GetTickCount64();
        ULONGLONG was = last.load(std::memory_order_relaxed);
        if (now - was >= 10000 && last.compare_exchange_strong(was, now))
            std::fprintf(stderr, "[rt] d3d12: pipeline caches: %u main-cache hits, %u side-cache hits, %u compiled "
                         "into the side cache\n", main_hits.load(), side_hits.load(), side_compiles.load());
        return r;
    }

    // What the driver compiles in a run is written to pipeline_cache_path() (through a temporary file and a
    // rename, so a crash leaves the old cache whole): every minute when pipelines were made since (the PSO store's
    // thread; every 5 minutes once the cache passes 256 MiB), from pipeline workers on the same terms, and when
    // the device goes. PROJECTL6_PIPELINE_CACHE_SAVE=0 or PROJECTL6_PIPELINE_CACHE=0 turns it off;
    // PROJECTL6_PIPELINE_CACHE_SAVE_SECONDS sets the period.
    std::atomic<unsigned> pipelines_since_save{0};
    std::atomic<ULONGLONG> last_cache_save{GetTickCount64()};
    std::size_t last_saved_bytes = 0;  // loaded or last written; guarded by cache_save_mutex after creation
    std::mutex cache_save_mutex;

    // --precompile: the driver keeps memory per pipeline compiled into a cache (run 52's precompile: ~39 GB working
    // set after ~230 compiles with one under way). Saves the cache, destroys it and makes it again from the file.
    // The caller makes sure no pipeline is being created with it.
    void recreate_pipeline_cache() {
        auto& vk = context->vk;
        save_pipeline_cache(true);
        std::lock_guard lock(cache_save_mutex);
        if (!pipeline_cache_handle) return;
        vk.vkDestroyPipelineCache(info.device, pipeline_cache_handle, nullptr);
        pipeline_cache_handle =
            create_seeded_pipeline_cache(vk.vkCreatePipelineCache, info.device, pso_identity, last_saved_bytes);
        if (pipeline_cache_handle) return;
        const VkPipelineCacheCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        if (vk.vkCreatePipelineCache(info.device, &create, nullptr, &pipeline_cache_handle) != VK_SUCCESS)
            pipeline_cache_handle = VK_NULL_HANDLE;
    }
    static unsigned cache_save_seconds() {
        static const unsigned seconds =
            std::max(5u, pl6::pso_store::env_unsigned("PROJECTL6_PIPELINE_CACHE_SAVE_SECONDS", 60));
        return seconds;
    }
    void save_pipeline_cache(bool force) {
        static const bool on = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_PIPELINE_CACHE_SAVE", v, sizeof v) && v[0] == '0');
        }();
        if (on && pipeline_cache_persistent() && info.graphics_pipeline_library) save_gpl_cache(force);
        if (on && side_cache_on()) save_side_cache();
        if (!on || !pipeline_cache_persistent() || !pipeline_cache_handle || !context ||
            !context->vk.vkGetPipelineCacheData)
            return;
        if (!pipelines_since_save.load(std::memory_order_relaxed)) return;  // nothing new since the last save
        std::unique_lock lock(cache_save_mutex, std::try_to_lock);
        if (!lock.owns_lock()) return;
        const ULONGLONG period =
            ULONGLONG(cache_save_seconds()) * (last_saved_bytes > (std::size_t(256) << 20) ? 5 : 1) * 1000;
        if (!force && GetTickCount64() - last_cache_save.load(std::memory_order_relaxed) + 500 < period) return;
        const auto started = std::chrono::steady_clock::now();
        pipelines_since_save.store(0, std::memory_order_relaxed);
        last_cache_save.store(GetTickCount64(), std::memory_order_relaxed);
        std::size_t size = 0;
        auto& vk = context->vk;
        if (vk.vkGetPipelineCacheData(info.device, pipeline_cache_handle, &size, nullptr) != VK_SUCCESS || !size) return;
        if (size == last_saved_bytes) return;  // the driver kept nothing new
        // The cache grows between the size query and the read while other threads compile into it: the read then
        // answers VK_INCOMPLETE (with 16 compiles running the save was skipped every time, silently, and the cache
        // reached the disk only at the end of a precompile). Read into a buffer with room to spare, query again on
        // VK_INCOMPLETE, and say so when it still fails.
        std::vector<std::uint8_t> data;
        VkResult got = VK_INCOMPLETE;
        for (int attempt = 0; attempt < 4 && got == VK_INCOMPLETE; ++attempt) {
            if (attempt) {
                std::size_t again = 0;
                if (vk.vkGetPipelineCacheData(info.device, pipeline_cache_handle, &again, nullptr) != VK_SUCCESS) break;
                size = std::max(size, again);
            }
            data.resize(size + size / 32 + (std::size_t(16) << 20));
            std::size_t room = data.size();
            got = vk.vkGetPipelineCacheData(info.device, pipeline_cache_handle, &room, data.data());
            if (got == VK_SUCCESS) size = room;
            else size = std::max(size, room);
        }
        if (got != VK_SUCCESS) {
            pipelines_since_save.fetch_add(1, std::memory_order_relaxed);  // try again at the next save
            std::fprintf(stderr, "[rt] d3d12: pipeline cache: not saved: vkGetPipelineCacheData answered %d (%zu "
                                 "bytes)\n", int(got), size);
            return;
        }
        const std::filesystem::path path = pipeline_cache_path();
        if (path.empty()) return;
        std::filesystem::path temporary = path;
        temporary += L".tmp";
        bool written = false;
        if (std::FILE* f = _wfopen(temporary.c_str(), L"wb")) {
            written = std::fwrite(data.data(), 1, size, f) == size;
            written = (std::fclose(f) == 0) && written;
        }
        if (written && MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            last_saved_bytes = size;
            std::fprintf(stderr, "[rt] d3d12: pipeline cache: wrote %zu bytes to %s in %.2f s\n", size,
                         reinterpret_cast<const char*>(path.u8string().c_str()),
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        } else {
            const DWORD error = GetLastError();
            DeleteFileW(temporary.c_str());
            pipelines_since_save.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "[rt] d3d12: pipeline cache: not saved: %s failed (error %lu)\n",
                         written ? "replacing the file" : "writing the temporary file", error);
        }
    }

    // Every pipeline the layer compiles goes through here: the PSO store (d3d12/pso/pso_store.h) hands out the warm one
    // or journals the new one. Without a store (or a key): `create` as before.
    std::unique_ptr<pl6::pso_store::Store> pso_store;
    VkPipeline obtain_pipeline(const std::optional<pl6::pso_journal::Key>& key,
                               std::span<const pl6::pso_journal::ModuleRecord> modules,
                               const std::function<VkPipeline()>& create, const bool* compiled = nullptr) {
        g_last_title_pipeline_ms.store(GetTickCount64(), std::memory_order_relaxed);  // PROJECTL6_PSO_WARMUP_IDLE
        if (pso_store) return pso_store->obtain(key, modules, create, compiled);
        const VkPipeline made = create();
        if (made) pipelines_since_save.fetch_add(1, std::memory_order_relaxed);
        return made;
    }
    bool pso_keys() const { return pso_store != nullptr; }

    // ---- PROJECTL6_GPL=1 (info.graphics_pipeline_library) ---------------------------------------------------------
    // The parts' pipeline cache (gpl_pipeline_cache_path()): loaded on first use, saved with the main one.
    std::once_flag gpl_cache_once;
    VkPipelineCache gpl_cache_handle = VK_NULL_HANDLE;
    std::mutex gpl_save_mutex;
    std::size_t gpl_saved_bytes = 0;  // loaded or last written; guarded by gpl_save_mutex after creation
    std::atomic<ULONGLONG> gpl_last_save{GetTickCount64()};
    std::atomic<unsigned> gpl_since_save{0};
    std::atomic<std::uint64_t> gpl_linked{0}, gpl_monolithic{0};
    std::atomic<std::uint64_t> gpl_parts_us{0}, gpl_link_us{0};
    // The device the warm-up's create hook (gpl_create_hook) builds for: the one that enabled GPL.
    inline static std::atomic<DeviceState*> gpl_owner{nullptr};

    VkPipelineCache gpl_cache() {
        std::call_once(gpl_cache_once, [this] {
            const auto& vk = context->vk;
            if (!vk.vkCreatePipelineCache) return;
            const std::filesystem::path path = gpl_pipeline_cache_path();
            const auto shown = path.u8string();
            const char* name = reinterpret_cast<const char*>(shown.c_str());
            if (pipeline_cache_persistent()) {
                const PipelineCacheSeed seed(path);
                if (seed.data() && !seed.compatible(pso_identity)) {
                    std::fprintf(stderr, "[rt] gpl: %s is for another Vulkan device or driver: discarded\n", name);
                } else if (seed.data()) {
                    const VkPipelineCacheCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0,
                                                           seed.size(), seed.data()};
                    if (vk.vkCreatePipelineCache(info.device, &create, nullptr, &gpl_cache_handle) == VK_SUCCESS) {
                        gpl_saved_bytes = seed.size();
                        std::fprintf(stderr, "[rt] gpl: parts cache: loaded %zu bytes from %s\n", seed.size(), name);
                        return;
                    }
                    gpl_cache_handle = VK_NULL_HANDLE;
                    std::fprintf(stderr, "[rt] gpl: Vulkan declined the parts cache %s\n", name);
                }
            }
            const VkPipelineCacheCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
            if (vk.vkCreatePipelineCache(info.device, &create, nullptr, &gpl_cache_handle) != VK_SUCCESS)
                gpl_cache_handle = VK_NULL_HANDLE;
            std::fprintf(stderr, "[rt] gpl: parts cache: none to load; starting empty (saved to %s)\n", name);
        });
        return gpl_cache_handle;
    }

    // As save_pipeline_cache, for the parts' cache (its own file, period and mutex).
    void save_gpl_cache(bool force) {
        if (!gpl_cache_handle || !context || !context->vk.vkGetPipelineCacheData) return;
        if (!gpl_since_save.load(std::memory_order_relaxed)) return;
        std::unique_lock lock(gpl_save_mutex, std::try_to_lock);
        if (!lock.owns_lock()) return;
        const ULONGLONG period =
            ULONGLONG(cache_save_seconds()) * (gpl_saved_bytes > (std::size_t(256) << 20) ? 5 : 1) * 1000;
        if (!force && GetTickCount64() - gpl_last_save.load(std::memory_order_relaxed) + 500 < period) return;
        const auto started = std::chrono::steady_clock::now();
        gpl_since_save.store(0, std::memory_order_relaxed);
        gpl_last_save.store(GetTickCount64(), std::memory_order_relaxed);
        auto& vk = context->vk;
        std::size_t size = 0;
        if (vk.vkGetPipelineCacheData(info.device, gpl_cache_handle, &size, nullptr) != VK_SUCCESS || !size) return;
        if (size == gpl_saved_bytes) return;
        std::vector<std::uint8_t> data(size);
        if (vk.vkGetPipelineCacheData(info.device, gpl_cache_handle, &size, data.data()) != VK_SUCCESS) return;
        const std::filesystem::path path = gpl_pipeline_cache_path();
        std::filesystem::path temporary = path;
        temporary += L".tmp";
        bool written = false;
        if (std::FILE* f = _wfopen(temporary.c_str(), L"wb")) {
            written = std::fwrite(data.data(), 1, size, f) == size;
            written = (std::fclose(f) == 0) && written;
        }
        if (written && MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            gpl_saved_bytes = size;
            std::fprintf(stderr, "[rt] gpl: parts cache: wrote %zu bytes to %s in %.2f s\n", size,
                         reinterpret_cast<const char*>(path.u8string().c_str()),
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        } else {
            DeleteFileW(temporary.c_str());
        }
    }

    // A graphics pipeline with GPL on: linked from its parts (pl6::gpl::create_linked, the parts through
    // gpl_cache()), or made whole through `whole_cache` when it cannot be split or a part fails. The linked pipeline
    // is the monolithic one's equal: the same create info, its state read by exactly one part each.
    VkResult create_graphics_gpl(const VkGraphicsPipelineCreateInfo& create, VkPipelineCache whole_cache,
                                 VkPipeline& out) {
        auto& vk = context->vk;
        out = VK_NULL_HANDLE;
        const VkPipelineCache parts_cache = gpl_cache();
        if (pl6::gpl::splittable(create)) {
            pl6::gpl::LinkTimes times;
            const VkResult r = pl6::gpl::create_linked({vk.vkCreateGraphicsPipelines, vk.vkDestroyPipeline},
                                                           info.device, parts_cache, create, out, &times);
            if (r == VK_SUCCESS) {
                gpl_since_save.fetch_add(1, std::memory_order_relaxed);
                const std::uint64_t n = gpl_linked.fetch_add(1, std::memory_order_relaxed) + 1;
                gpl_parts_us.fetch_add(std::uint64_t(times.parts_ms * 1000.0), std::memory_order_relaxed);
                gpl_link_us.fetch_add(std::uint64_t(times.link_ms * 1000.0), std::memory_order_relaxed);
                // The first ones, then each power of two, and every one whose parts were compiled (over 1 s).
                if (n <= 8 || (n & (n - 1)) == 0 || times.parts_ms >= 1000.0)
                    std::fprintf(stderr, "[rt] gpl: pipeline %llu linked: parts %.0f ms, link %.2f ms (%llu linked, "
                                         "%llu whole so far; parts %.0f s, links %.2f s in all)\n",
                                 (unsigned long long)n, times.parts_ms, times.link_ms, (unsigned long long)n,
                                 (unsigned long long)gpl_monolithic.load(std::memory_order_relaxed),
                                 gpl_parts_us.load(std::memory_order_relaxed) / 1e6,
                                 gpl_link_us.load(std::memory_order_relaxed) / 1e6);
                return VK_SUCCESS;
            }
            static std::atomic<unsigned> failed{0};
            if (failed.fetch_add(1, std::memory_order_relaxed) < 16)
                std::fprintf(stderr, "[rt] gpl: a pipeline's parts or link failed (%d): made whole\n", int(r));
        }
        gpl_monolithic.fetch_add(1, std::memory_order_relaxed);
        return vk.vkCreateGraphicsPipelines(info.device, whole_cache, 1, &create, nullptr, &out);
    }

    // vkCreateGraphicsPipelines for the PSO store's warm-up (Hooks::create_graphics) with GPL on.
    static VKAPI_ATTR VkResult VKAPI_CALL gpl_create_hook(VkDevice device, VkPipelineCache cache, std::uint32_t count,
                                                          const VkGraphicsPipelineCreateInfo* infos,
                                                          const VkAllocationCallbacks* allocator, VkPipeline* out) {
        DeviceState* self = gpl_owner.load(std::memory_order_acquire);
        if (!self || self->info.device != device || allocator)
            return self ? self->context->vk.vkCreateGraphicsPipelines(device, cache, count, infos, allocator, out)
                        : VK_ERROR_INITIALIZATION_FAILED;
        VkResult result = VK_SUCCESS;
        for (std::uint32_t i = 0; i < count; ++i) {
            const VkResult r = self->create_graphics_gpl(infos[i], cache, out[i]);
            if (r != VK_SUCCESS && result == VK_SUCCESS) result = r;
        }
        return result;
    }

    QueueClock clock;  // what every queue's GetClockCalibration uses
    PFN_vkGetPhysicalDeviceFormatProperties2 format_properties2 = nullptr;
    // True when VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 lacks native STORAGE_IMAGE but mutable R32_UINT+{R32_UINT,E5B9G9R9}
    // is supported, so R9G9B9E5_SHAREDEXP UAV textures are backed by R32_UINT with separate storage/sampled views.
    bool r9g9b9e5_uav_emulated = false;

    // Cached physical-device no-attachment sample counts for D3D12_OPTIONS19.
    UINT no_output_sample_counts = 0;
    float max_sampler_lod_bias = 0;
    D3D12_CONSERVATIVE_RASTERIZATION_TIER conservative_raster_tier = D3D12_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED;
    bool conservative_post_depth_coverage = false;
    // VkPhysicalDeviceDepthStencilResolveProperties: the modes a depth or stencil ResolveSubresourceRegion can use.
    VkResolveModeFlags depth_resolve_modes = 0;
    VkResolveModeFlags stencil_resolve_modes = 0;

    // VK_EXT_host_image_copy; null unless the device enabled it and its copies accept GENERAL.
    PFN_vkCopyMemoryToImageEXT copy_memory_to_image = nullptr;
    PFN_vkCopyImageToMemoryEXT copy_image_to_memory = nullptr;
    PFN_vkTransitionImageLayoutEXT transition_image_layout = nullptr;
    // VK_EXT_external_memory_host; null unless info.host_pointer_alignment is set and the entry point loaded.
    PFN_vkGetMemoryHostPointerPropertiesEXT get_host_pointer_properties = nullptr;

    // WriteToSubresource/ReadFromSubresource without host image copy: one staging copy at a time, submitted to
    // the device's VkQueue and waited for. Created on first use.
    pl6::OwnedMutex staging_mutex{"staging"};  // its owner is named in hang dumps; PROJECTL6_LOCK_HOLDS
    std::unique_ptr<pl6::VulkanQueue> staging_queue;
    // A staging copy's completion: a timeline value signalled after it and waited for outside every lock. Before,
    // the copy waited with VulkanQueue::idle(), vkQueueWaitIdle under the context-wide submit mutex: every queue's
    // submissions (the title's ExecuteCommandLists, the mirror uploads) stood still until the whole GPU queue
    // drained (40-170 ms each; Series S run 7: "mirror uploads 60 ms ... submit 60" for 0 bytes).
    // PROJECTL6_STAGING_IDLE=1 restores the old wait.
    std::unique_ptr<pl6::VulkanFence> staging_fence;
    std::uint64_t staging_value = 0;
    // PROJECTL6_STAGING_DIRECT: staging writes not waited for, their buffers freed once the fence passes their value.
    // staging_mutex held.
    struct StagingRetire {
        std::uint64_t value;
        VkBuffer buffer;
        VkDeviceMemory memory;
        void* mapped = nullptr;     // PROJECTL6_STAGING_POOL: a pooled block (kept mapped), given back instead of freed
        std::uint64_t size = 0;     // its size class; 0: not pooled
    };
    std::vector<StagingRetire> staging_retire;

    // PROJECTL6_STAGING_POOL (default on; =0: every staging write creates, allocates, maps and frees its own buffer, as
    // before): staging WRITE buffers of up to 16 MiB come from power-of-two size classes (64 KiB..16 MiB) kept
    // mapped, given back once their copy is done. At most PROJECTL6_STAGING_POOL_MB (default 64) are kept free; a block
    // over that is freed. Run 184/188/189 make 200-1300 staging copies a second (title textures, PROJECTL6_TEXTURE_MATCH
    // re-creations), each one vkCreateBuffer + vkAllocateMemory + vkMapMemory + vkFreeMemory + vkDestroyBuffer.
    // Reads keep their own HOST_CACHED buffer. staging_pool_mutex is a leaf.
    struct StagingBlock {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        void* mapped = nullptr;
        std::uint64_t size = 0;
    };
    static constexpr unsigned kStagingMinShift = 16, kStagingClasses = 9;  // 64 KiB .. 16 MiB
    std::mutex staging_pool_mutex;
    std::vector<StagingBlock> staging_pool[kStagingClasses];
    std::uint64_t staging_pool_bytes = 0;
    std::atomic<std::uint64_t> staging_pool_hits{0}, staging_pool_misses{0}, staging_pool_freed{0},
        staging_pool_bypass{0};
    static bool staging_pool_on() {
        static const bool on = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_STAGING_POOL", v, sizeof v) && v[0] == '0');
        }();
        return on;
    }
    static std::uint64_t staging_pool_cap() {
        static const std::uint64_t cap = [] {
            char v[16] = {};
            if (pl6_env::GetA("PROJECTL6_STAGING_POOL_MB", v, sizeof v)) {
                const unsigned long mb = std::strtoul(v, nullptr, 10);
                if (mb <= 1024) return std::uint64_t(mb) << 20;
            }
            return std::uint64_t(64) << 20;
        }();
        return cap;
    }
    // The size class of `bytes`; kStagingClasses when it is too large for the pool.
    static unsigned staging_class(std::uint64_t bytes) {
        unsigned c = 0;
        while (c < kStagingClasses && (std::uint64_t(1) << (kStagingMinShift + c)) < bytes) ++c;
        return c;
    }
    // A free block of the class, or false (the caller makes one of the class's size).
    bool staging_pool_take(unsigned c, StagingBlock& out) {
        std::lock_guard lock(staging_pool_mutex);
        auto& list = staging_pool[c];
        if (list.empty()) return false;
        out = list.back();
        list.pop_back();
        staging_pool_bytes -= out.size;
        return true;
    }
    // Its copy is done: kept for the next one, or freed when the pool is full.
    void staging_pool_give(const StagingBlock& b) {
        const unsigned c = staging_class(b.size);
        {
            std::lock_guard lock(staging_pool_mutex);
            if (c < kStagingClasses && staging_pool_bytes + b.size <= staging_pool_cap()) {
                staging_pool[c].push_back(b);
                staging_pool_bytes += b.size;
                return;
            }
        }
        staging_pool_freed.fetch_add(1, std::memory_order_relaxed);
        auto& vk = context->vk;
        vk.vkFreeMemory(info.device, b.memory, nullptr);  // unmaps it
        vk.vkDestroyBuffer(info.device, b.buffer, nullptr);
    }
    void staging_pool_clear() {
        if (!context) return;
        std::lock_guard lock(staging_pool_mutex);
        auto& vk = context->vk;
        for (auto& list : staging_pool) {
            for (const StagingBlock& b : list) {
                vk.vkFreeMemory(info.device, b.memory, nullptr);
                vk.vkDestroyBuffer(info.device, b.buffer, nullptr);
            }
            list.clear();
        }
        staging_pool_bytes = 0;
    }

    void retire_staging(bool all) {
        if (staging_retire.empty() || !staging_fence) return;
        const std::uint64_t done = all ? UINT64_MAX : staging_fence->completed();
        auto& vk = context->vk;
        std::erase_if(staging_retire, [&](const StagingRetire& r) {
            if (r.value > done) return false;
            if (r.size) {  // PROJECTL6_STAGING_POOL
                staging_pool_give({r.buffer, r.memory, r.mapped, r.size});
                return true;
            }
            if (destroyed_on()) {  // PROJECTL6_DESTROYED
                file_destroy_reason(reinterpret_cast<std::uint64_t>(r.buffer), {DestroyReason::staging_retire});
                record_destroy(pl6::DeferredDeletionQueue::Kind::buffer, reinterpret_cast<std::uint64_t>(r.buffer), ~0u);
                if (r.memory) {
                    file_destroy_reason(reinterpret_cast<std::uint64_t>(r.memory), {DestroyReason::staging_retire});
                    record_destroy(pl6::DeferredDeletionQueue::Kind::device_memory,
                                   reinterpret_cast<std::uint64_t>(r.memory), ~0u);
                }
            }
            if (r.memory) vk.vkFreeMemory(info.device, r.memory, nullptr);
            vk.vkDestroyBuffer(info.device, r.buffer, nullptr);
            return true;
        });
    }

    // The mapped-texture upload ring (Resource::upload_dirty_mirrors): one persistent, mapped, host-visible buffer
    // in kChunks chunks. Each pass of mirror uploads (the Bink video planes: a 3840x2160 and two 1920x1080 R8 planes a
    // frame) packs every dirty mirror into one chunk, copies them all in one submission on the staging queue and
    // signals `fence`; the next ExecuteCommandLists of every queue waits for that value on the GPU
    // (console_upload_fence). Before, each plane allocated its own staging buffer, was submitted alone and waited for
    // with vkQueueWaitIdle, stalling the title's thread on the whole GPU queue three times a video frame. A chunk is
    // reused once the fence passed its last value. Idea from VIctory (Marvisak, GPL-3: "texture staging buffers come
    // from a small shared pool"; "a submission's texture uploads become readable in one barrier batch"), no code.
    // Guarded by Resource's shadow registry mutex (the only user).
    struct UploadRing {
        static constexpr std::uint32_t kChunks = 4;
        static constexpr VkDeviceSize kChunk = VkDeviceSize(32) << 20;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::byte* mapped = nullptr;
        pl6::ResourceBinding binding{};  // registered with the context; its address is the resource ID
        std::unique_ptr<pl6::VulkanFence> fence;
        std::uint64_t chunk_value[kChunks] = {};
        std::uint32_t next = 0;
        std::uint64_t value = 0;
        bool tried = false;  // creation attempted (failed: mapped stays null and the old path is used)
        std::atomic<std::uint64_t> last_signal{0};
    } upload_ring;

    // The GPU address arena (docs/d3d12_vulkan.md section 3.3): one host-visible, device-addressable VkBuffer that
    // stands in for the console's GPU address space. A console VA is an offset in it, and heap_base (push-constant
    // dwords 32-33) is its device address. It is at most 4 GiB, so every VA fits the 32-bit descriptor-table
    // pointers some shaders use, and no larger than the device's maxBufferSize and maxMemoryAllocationSize
    // (vk/arena_size.h). The first 64 KiB are never handed out, so no resource has VA 0.
    struct Arena {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::uint8_t* mapped = nullptr;
        VkDeviceAddress address = 0;
        VkDeviceSize size = 0;
        std::uint32_t memory_type = 0;
        std::mutex mutex;
        std::map<VkDeviceSize, VkDeviceSize> free;  // offset -> size

        // The high-water mark (D3D-55, open question 5): the arena's size is a guess until a run measures it.
        // `peak_end` is the highest end offset ever handed out, the size the arena must have; `peak_in_use` is the
        // most bytes live at once, which differs from it by fragmentation.
        bool log = false;  // PROJECTL6_ARENA_LOG=1: one line per VA handed out
        VkDeviceSize in_use = 0, peak_in_use = 0, peak_end = 0;
        VkDeviceSize use_in_use[4] = {}, use_peak[4] = {};
        std::uint64_t allocations = 0, failures = 0;
    } arena;

    std::uint32_t sparse_buffer_memory_types = 0;
    bool sparse_image_tiles = false;

    bool tiles_share_arena() const { return (sparse_buffer_memory_types & (1u << arena.memory_type)) != 0; }

    VkBufferCreateInfo sparse_buffer_info(VkDeviceSize bytes) const {
        VkBufferCreateInfo result{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        result.size = bytes;
        result.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
                       VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
        result.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                       VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                       VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                       VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (info.conditional_rendering) result.usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
        // D3D12 reserved buffers are visible to DIRECT, COPY and COMPUTE queues without exposing Vulkan
        // queue-family ownership. Their tile bindings and accesses may use distinct families, so match the
        // CONCURRENT sharing policy used for ordinary buffers and the GPU address arena.
        share(result);
        return result;
    }

    // What an arena range holds, for the high-water report (D3D-55).
    enum ArenaUse { arena_buffer, arena_descriptor_heap, arena_shader, arena_heap };
    static constexpr const char* kArenaUseNames[4] = {"buffer", "descriptor heap", "shader", "heap"};

    // A zero-size range is refused: it would share its offset with the next range, and its release would collide
    // with that range's free entry. The fit test cannot wrap: free blocks lie inside the arena (below 4 GiB).
    bool arena_allocate(VkDeviceSize bytes, VkDeviceSize alignment, VkDeviceSize& out, ArenaUse use) {
        if (!bytes || bytes > arena.size) return false;
        std::lock_guard lock(arena.mutex);
        for (auto it = arena.free.begin(); it != arena.free.end(); ++it) {
            const VkDeviceSize start = (it->first + alignment - 1) / alignment * alignment;
            const VkDeviceSize end = it->first + it->second;
            if (start >= end || bytes > end - start) continue;
            const VkDeviceSize block = it->first;
            arena.free.erase(it);
            if (start > block) arena.free[block] = start - block;
            if (start + bytes < end) arena.free[start + bytes] = end - (start + bytes);
            out = start;
            ++arena.allocations;
            arena.in_use += bytes;
            arena.peak_in_use = std::max(arena.peak_in_use, arena.in_use);
            arena.peak_end = std::max(arena.peak_end, start + bytes);
            arena.use_in_use[use] += bytes;
            arena.use_peak[use] = std::max(arena.use_peak[use], arena.use_in_use[use]);
            if (arena.log)
                std::fprintf(stderr, "[rt] d3d12: arena %s VA 0x%llx + 0x%llx\n", kArenaUseNames[use],
                             (unsigned long long)start, (unsigned long long)bytes);
            return true;
        }
        ++arena.failures;
        if (arena.log)
            std::fprintf(stderr, "[rt] d3d12: arena %s: no room for 0x%llx bytes\n", kArenaUseNames[use],
                         (unsigned long long)bytes);
        return false;
    }

    // A console VA the runtime hands out outside the arena (an upload, readback or sparse buffer: its device address
    // minus heap_base). The translated shaders' clamp (shader-recompiler host_addr, "out_of_arena_header") sends a
    // VA past the arena to the scratch page only below the lowest of these, kept as a u32 in 64 KiB units at
    // kTitleWindowHeader + 28 (offset 0xFFFC; 0 = none yet). Without it the upload buffers holding FidelityFX's
    // constants read the scratch page and its upscaler loops never end (runs 158/159, GPU timeout). It only goes
    // down, and a buffer exists before any command naming it is submitted. The VA is taken as the shaders see it,
    // the 48 bits of a V# base: a buffer below the arena (system-memory upload buffers, device address below
    // heap_base) has VA 2^64 - d, which a V# holds as 2^48 - d (run 164: recorded as "past 2^48", that left
    // 0xFFFD.... clamped and xbox_17 still hung).
    //
    // PROJECTL6_OUTSIDE_VA selects what goes into that word:
    //   unset / 1 (default): the marker, the lowest such VA ever handed out, as (VA mod 2^48) >> 16. Runs 168-172
    //     showed its cost (every VA above the lowest upload buffer reaches the GPU unclamped: wild reads at VA
    //     0x1c56fe000, 0x1de1f3000, 0x253c0e000, 0x2883f5000), but the strict clamp is wrong for title shaders that
    //     use such buffers: run 173 lost the device on a write of lib_cs_01903 into one that the clamp had sent to
    //     the scratch page (read and written by every clamped access then; clamped stores and atomics now go to
    //     the write sink, PROJECTL6_WRITE_SINK).
    //   strict: 0xffffffff (everything from the arena's end up is clamped), for experiments.
    //   0: nothing is ever written (the word stays 0: an out_of_arena_header module then does not clamp at all).
    // PROJECTL6_VA_BAND (default on; =0 nothing written): the bands those VAs occupy, for a future translator that clamps
    // everything outside [arena) and the bands instead of everything above the marker (no shader reads them yet).
    // In the reserved page just below the window header (free: the shaders read only 0xFFE0..0xFFFF), four u32 in
    // 64 KiB units of (VA mod 2^48), 0 = none yet:
    //   0xFFD0 first page and 0xFFD4 end page (exclusive: the band's upper bound) of the VAs below 2^47 (device
    //     address above heap_base: VRAM / BAR upload buffers, sparse buffers);
    //   0xFFD8 first page and 0xFFDC end page (exclusive, 0xffffffff when it reaches 2^48) of the VAs at or above
    //     2^47 (device address below heap_base: system-memory upload and readback buffers).
    // Both only grow; a line "PROJECTL6_VA_BAND" is logged when they do (first 8, then at powers of two), and the device
    // fault report says where the faulting address lies relative to them (report_outside_va).
    static constexpr VkDeviceSize kOutsideBandHeader = kTitleWindowHeader - 16;  // 0xFFD0
    struct OutsideVa {
        std::mutex mutex;  // leaf
        std::uint32_t marker = 0;  // what the shaders' word 7 says (mode marker)
        std::uint32_t band[4] = {};  // low first, low end, high first, high end (pages)
        std::uint64_t buffers = 0, changes = 0, faults = 0, faults_outside = 0;
    } outside_va;
    static int outside_va_mode() {  // 1 marker, 2 strict, 0 none
        static const int mode = [] {
            char v[16] = {};
            const DWORD n = pl6_env::GetA("PROJECTL6_OUTSIDE_VA", v, sizeof v);
            const int m = !n || n >= sizeof v ? 1 : v[0] == '0' ? 0 : (v[0] == 's' || v[0] == 'S') ? 2 : 1;
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_OUTSIDE_VA: %s\n",
                         m == 1   ? "marker (the lowest outside-arena VA handed out, header dword 7; =strict clamps "
                                    "everything past the arena, =0 writes nothing)"
                         : m == 2 ? "strict (header dword 7 = 0xffffffff: every VA past the arena is clamped)"
                                  : "0 (header dword 7 is never written: no out-of-arena clamp)");
            return m;
        }();
        return mode;
    }
    // PROJECTL6_VA_PAGE_MAP (default on; =0: nothing published, the shaders keep the band rule): which 64 KiB pages of
    // the bands are backed by a live buffer, for the translator's page test (shader-recompiler host_addr
    // page_map_test, "va_page_map_header"): a band VA past the arena whose bit is clear reads the scratch page /
    // writes the sink like a VA outside the bands (runs 168-179: wild VAs INSIDE the band envelope, where nothing
    // was bound, lost the device). One bit per page of (VA mod 2^48) >> 16, little-endian u32 words in a
    // host-visible buffer (`bits`): the low band's map (pages [org[0], org[0] + count[0])) first, the high band's
    // from word count[0] / 32. Each band's origin is chosen at its first buffer (a quarter of the map below it).
    // Header (reserved page, below the write sink): 0xFFB0 / 0xFFB4 the map's device address (0: no map),
    // 0xFFB8 / 0xFFBC low origin / count, 0xFFC0 / 0xFFC4 high origin / count (count 0 until that band's first
    // buffer: the band rule there). A page outside a band's map counts as backed (logged once per band).
    // Set at buffer creation (note_outside_va), before the title can name the buffer; cleared when the buffer is
    // destroyed after every queue and the grace period (VulkanContext page-unmap hook, PROJECTL6_BUFFER_LIFETIME), with a
    // per-page reference count (buffers may share a page). Sparse buffers are never cleared. Plain writes: a shader
    // may see a bit a few ms late, which only matters for a clear (a late clear keeps the band rule a little longer).
    // PROJECTL6_VA_PAGE_MAP_PAGES: pages per band map (default 1048576 = 64 GiB of VA, 128 KiB; a power of two).
    static constexpr VkDeviceSize kPageMapHeader = kTitleWindowHeader - 48;  // 0xFFB0
    // PROJECTL6_WITNESS (default on; =0 none published): the ring the translated shaders' clamped accesses append to
    // (shader-recompiler gen/memory.rs witness_call, "witness_ring_header"), its device address at 0xFFA8 / 0xFFAC.
    // u32 words: [0] records appended this period, [1] capacity, [2] 'PL6W', [3] 0; records of 4 words from word 4
    // (module id = FNV-1a 32 of the program name, site word = pc | base SGPR << 22 | page-not-backed << 30 | write
    // << 31, VA lo, VA hi); from word kWitnessBucketsAt one hit counter per bucket (the shader appends only a
    // bucket's first hit per period and stops counting at 4096). Read every PROJECTL6_WITNESS_PERIOD_MS (2000) from the
    // after-execute hook and at a device fault, then zeroed.
    static constexpr VkDeviceSize kWitnessHeader = kTitleWindowHeader - 56;  // 0xFFA8
    static constexpr std::uint32_t kWitnessRecords = 256, kWitnessBucketsAt = 4 + 4 * 256, kWitnessBuckets = 1024;
    static constexpr std::uint32_t kWitnessBucketCap = 4096;
    struct PageMap {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::uint32_t* bits = nullptr;
        std::uint64_t address = 0;
        std::uint32_t count = 0;        // pages per band map
        std::uint32_t org[2] = {};       // under outside_va.mutex
        bool started[2] = {};
        std::unordered_map<std::uint64_t, std::uint32_t> refs;  // band << 32 | page -> buffers on it
        std::uint64_t pages_set = 0, pages_cleared = 0, buffers_mapped = 0, buffers_unmapped = 0;
        std::uint64_t beyond[2] = {};    // buffers with pages outside the band's map
        std::uint64_t stats_at = 0;      // pages_set + pages_cleared at the last stats line
        std::uint64_t band_logged = 0;   // PROJECTL6_VA_BAND: the band change last printed (outside_va.changes)
    } page_map;
    struct Witness {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::uint32_t* words = nullptr;
        std::uint64_t address = 0;
        std::mutex mutex;  // leaf except for logging; held by witness_poll
        ULONGLONG last = 0;
        struct Site {
            std::uint64_t hits = 0, periods = 0, page_clear = 0, outside = 0, last_va = 0;
            ULONGLONG first = 0;
        };
        std::map<std::pair<std::uint32_t, std::uint32_t>, Site> sites;  // (module id, site word w/o bit 30)
        std::unordered_map<std::uint32_t, std::string> names;            // module id -> library name
        bool names_built = false;
        std::uint64_t records = 0, overflows = 0;
    } witness;
    // PROJECTL6_LOOP_PROBE (default on; =0 off): the trip counts of the native loops of modules translated with
    // RC_LOOP_PROBE=1|2 (shader-recompiler gen/loop_probe.rs, which has the layout): a table whose device address is
    // at heap offset 0xFFA0 / 0xFFA4. Words: [0] slots, [1] reports that found no slot; slot j at 4 + 8 j: key,
    // module id, site word (header pc | 1 << 29), max trips, exits, total trips, last trips, 0. Read and zeroed
    // with the witness ring (PROJECTL6_WITNESS_PERIOD_MS) and at a device fault. Modules without the probe never touch it.
    static constexpr VkDeviceSize kLoopProbeHeader = kTitleWindowHeader - 64;  // 0xFFA0
    static constexpr std::uint32_t kLoopProbeSlots = 256;
    // PROJECTL6_LOOP_CAPTURE (with PROJECTL6_LOOP_PROBE; default on; =0 none): the capture area after the slots, for modules
    // translated with RC_LOOP_CAPTURE (gen/loop_probe.rs `Capture`, which has the layout): table word [2] = its word
    // offset A; [A] records written, [A+1] capacity; records of kLoopCaptureWords from A + 4.
    static constexpr std::uint32_t kLoopCaptureRecords = 64, kLoopCaptureWords = 68, kLoopCaptureRegs = 24;
    struct LoopProbe {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::uint32_t* words = nullptr;
        std::uint64_t address = 0;
        ULONGLONG last = 0;
        struct Site {
            std::uint64_t exits = 0, trips = 0, periods = 0;
            std::uint32_t max = 0;
        };
        std::map<std::pair<std::uint32_t, std::uint32_t>, Site> sites;  // (module id, site word)
        std::uint64_t lost = 0;
        std::unordered_map<std::uint32_t, std::string> names;  // module id -> library name
        bool names_built = false;
        std::mutex mutex;  // leaf; try-locked by loop_probe_poll
    } loop_probe;

    void setup_pl6_page_map() {
        if (!arena.mapped || !context) return;
        constexpr VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        auto& vk = context->vk;
        if (pl6_on("PROJECTL6_VA_PAGE_MAP")) {
            std::uint32_t count = 1u << 20;
            char v[16] = {};
            if (pl6_env::GetA("PROJECTL6_VA_PAGE_MAP_PAGES", v, sizeof v)) {
                const unsigned long n = std::strtoul(v, nullptr, 10);
                count = 32;
                while (count < n && count < (1u << 24)) count <<= 1;
            }
            const VkDeviceSize bytes = VkDeviceSize(count / 32) * 4 * 2;
            void* mapped = nullptr;
            if ((make_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host,
                             page_map.buffer, page_map.memory) ||
                 make_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, page_map.buffer, page_map.memory)) &&
                vk.vkMapMemory(info.device, page_map.memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS) {
                std::memset(mapped, 0, std::size_t(bytes));
                page_map.bits = static_cast<std::uint32_t*>(mapped);
                page_map.count = count;
                page_map.address = device_address(page_map.buffer);
                const std::uint32_t words[6] = {std::uint32_t(page_map.address), std::uint32_t(page_map.address >> 32),
                                                0, 0, 0, 0};  // band counts 0 until each band's first buffer
                std::memcpy(arena.mapped + kPageMapHeader, words, sizeof words);
                context->set_page_unmap_hook(&DeviceState::page_unmap_thunk, this);
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VA_PAGE_MAP: on, %u pages (%u GiB of VA) per band, %llu KiB at "
                             "device 0x%llx (heap offset 0xFFB0); band VAs on pages no live buffer backs are clamped "
                             "by translated modules with va_page_map_header\n", count, count >> 14,
                             static_cast<unsigned long long>(bytes >> 10),
                             static_cast<unsigned long long>(page_map.address));
            } else {
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VA_PAGE_MAP: no buffer could be made: band rule only\n");
            }
        } else {
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VA_PAGE_MAP=0: no page map published (band rule only)\n");
        }
        if (pl6_on("PROJECTL6_WITNESS")) {
            const VkDeviceSize bytes = VkDeviceSize(kWitnessBucketsAt + kWitnessBuckets) * 4;
            void* mapped = nullptr;
            if ((make_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                             witness.buffer, witness.memory) ||
                 make_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, witness.buffer, witness.memory)) &&
                vk.vkMapMemory(info.device, witness.memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS) {
                std::memset(mapped, 0, std::size_t(bytes));
                witness.words = static_cast<std::uint32_t*>(mapped);
                witness.words[1] = kWitnessRecords;
                witness.words[2] = 0x5736'4c50u;  // "PL6W"
                witness.address = device_address(witness.buffer);
                const std::uint64_t at = witness.address;
                std::memcpy(arena.mapped + kWitnessHeader, &at, sizeof at);
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_WITNESS: on, ring of %u records at device 0x%llx (heap offset "
                             "0xFFA8), read every %u ms and at a device fault\n", kWitnessRecords,
                             static_cast<unsigned long long>(at), witness_period_ms());
            } else {
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_WITNESS: no ring could be made\n");
            }
        } else {
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_WITNESS=0: no witness ring published\n");
        }
        if (pl6_on("PROJECTL6_LOOP_PROBE")) {
            // PROJECTL6_LOOP_CAPTURE: the capture area follows the slots.
            const bool capture = pl6_on("PROJECTL6_LOOP_CAPTURE");
            const std::uint32_t area = 4 + 8 * kLoopProbeSlots;
            const VkDeviceSize bytes =
                VkDeviceSize(area + (capture ? 4 + kLoopCaptureRecords * kLoopCaptureWords : 0)) * 4;
            void* mapped = nullptr;
            if ((make_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                             loop_probe.buffer, loop_probe.memory) ||
                 make_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, loop_probe.buffer, loop_probe.memory)) &&
                vk.vkMapMemory(info.device, loop_probe.memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS) {
                std::memset(mapped, 0, std::size_t(bytes));
                loop_probe.words = static_cast<std::uint32_t*>(mapped);
                loop_probe.words[0] = kLoopProbeSlots;
                if (capture) {
                    loop_probe.words[2] = area;
                    loop_probe.words[area + 1] = kLoopCaptureRecords;
                }
                loop_probe.address = device_address(loop_probe.buffer);
                const std::uint64_t at = loop_probe.address;
                std::memcpy(arena.mapped + kLoopProbeHeader, &at, sizeof at);
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_LOOP_PROBE: on, %u slots at device 0x%llx (heap offset 0xFFA0); "
                             "modules translated with RC_LOOP_PROBE=1|2 report loop trips\n", kLoopProbeSlots,
                             static_cast<unsigned long long>(at));
            } else {
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_LOOP_PROBE: no table could be made\n");
            }
        }
    }
    static unsigned witness_period_ms() {
        static const unsigned ms = [] {
            char v[16] = {};
            if (!pl6_env::GetA("PROJECTL6_WITNESS_PERIOD_MS", v, sizeof v)) return 2000u;
            const unsigned long n = std::strtoul(v, nullptr, 10);
            return unsigned(std::max(100ul, n));
        }();
        return ms;
    }

    // The page map's word and bit of `page` (VA48 >> 16) in band `b`, or false outside the band's map. Under
    // outside_va.mutex; starts the band's map at its first page.
    bool page_map_slot(int b, std::uint32_t page, std::uint32_t& word, std::uint32_t& bit) {
        PageMap& m = page_map;
        if (!m.started[b]) {
            const std::uint64_t q = m.count / 4;
            std::uint64_t org = page >= q ? page - q : 0;
            if (org + m.count > (std::uint64_t(1) << 32)) org = (std::uint64_t(1) << 32) - m.count;
            m.org[b] = std::uint32_t(org);
            m.started[b] = true;
            // Origin first, then the count: a shader that sees the count sees the origin.
            std::memcpy(arena.mapped + kPageMapHeader + 8 + 8 * b, &m.org[b], 4);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            std::memcpy(arena.mapped + kPageMapHeader + 12 + 8 * b, &m.count, 4);
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VA_PAGE_MAP: %s band map covers pages [0x%x, 0x%llx)\n",
                         b ? "high" : "low", m.org[b], static_cast<unsigned long long>(org + m.count));
        }
        const std::uint32_t rel = page - m.org[b];
        if (rel >= m.count) return false;
        word = (b ? m.count / 32 : 0) + rel / 32;
        bit = 1u << (rel & 31);
        return true;
    }
    // Sets (`add`) or releases the pages of [va48, va48 + bytes). Under outside_va.mutex. Returns whether a page
    // lay beyond its band's map.
    bool page_map_range(std::uint64_t va48, std::uint64_t bytes, bool add) {
        PageMap& m = page_map;
        if (!m.bits) return false;
        const int b = va48 >= (std::uint64_t(1) << 47) ? 1 : 0;
        const std::uint64_t first = va48 >> 16;
        const std::uint64_t end = std::min<std::uint64_t>((va48 + std::max<std::uint64_t>(bytes, 1) + 0xffff) >> 16,
                                                          std::uint64_t(1) << 32);
        bool beyond = false;
        for (std::uint64_t p = first; p < end; ++p) {
            std::uint32_t word = 0, bit = 0;
            if (!page_map_slot(b, std::uint32_t(p), word, bit)) {
                beyond = true;
                continue;
            }
            const std::uint64_t key = (std::uint64_t(b) << 32) | p;
            if (add) {
                if (m.refs[key]++ == 0) {
                    m.bits[word] |= bit;
                    ++m.pages_set;
                }
            } else if (const auto it = m.refs.find(key); it != m.refs.end() && --it->second == 0) {
                m.refs.erase(it);
                m.bits[word] &= ~bit;
                ++m.pages_cleared;
            }
        }
        return beyond;
    }
    static void page_unmap_thunk(void* user, std::uint64_t va, std::uint64_t bytes) {
        static_cast<DeviceState*>(user)->unnote_outside_va(va, bytes);
    }
    // A buffer whose pages note_outside_va set is gone (after every queue and the grace period).
    void unnote_outside_va(std::uint64_t va, std::uint64_t bytes) {
        if (!page_map.bits) return;
        std::lock_guard lock(outside_va.mutex);
        page_map_range(va & ((std::uint64_t(1) << 48) - 1), bytes, false);
        ++page_map.buffers_unmapped;
    }

    // Returns whether the buffer's pages went into the page map (the caller then marks its release page_mapped).
    bool note_outside_va(std::uint64_t va, std::uint64_t bytes = 0) {
        if (!arena.mapped) return false;
        static const bool band_on = pl6_on("PROJECTL6_VA_BAND");
        const int mode = outside_va_mode();
        constexpr std::uint64_t mask48 = (std::uint64_t(1) << 48) - 1;
        const std::uint64_t va48 = va & mask48;
        const std::uint32_t page = std::uint32_t(va48 >> 16);
        const std::uint64_t end_page = (va48 + std::max<std::uint64_t>(bytes, 1) + 0xffff) >> 16;
        const std::uint32_t end = std::uint32_t(std::min<std::uint64_t>(end_page, 0xffffffffu));
        bool changed = false;
        std::uint32_t band[4] = {};
        std::uint64_t changes = 0, buffers = 0;
        std::uint32_t marker = 0;
        bool mapped = false, beyond_first = false;
        {
            std::lock_guard lock(outside_va.mutex);
            ++outside_va.buffers;
            // The page bits first: a band that grows over this buffer below must find its pages backed.
            if (page_map.bits) {
                const int b = va48 >= (std::uint64_t(1) << 47) ? 1 : 0;
                if (page_map_range(va48, bytes, true) && page_map.beyond[b]++ == 0) beyond_first = true;
                ++page_map.buffers_mapped;
                mapped = true;
            }
            if (mode == 2) {
                const std::uint32_t all = 0xffffffffu;
                std::memcpy(arena.mapped + kTitleWindowHeader + 28, &all, sizeof all);
                outside_va.marker = all;
            } else if (mode == 1 && (outside_va.marker == 0 || page < outside_va.marker)) {
                outside_va.marker = page;
                std::memcpy(arena.mapped + kTitleWindowHeader + 28, &page, sizeof page);
            }
            std::uint32_t* b = outside_va.band + (va48 >= (std::uint64_t(1) << 47) ? 2 : 0);
            if (!b[0] || page < b[0]) b[0] = page, changed = true;
            if (end > b[1]) b[1] = end, changed = true;
            if (changed) {
                changes = ++outside_va.changes;
                if (changes <= 8 || (changes & (changes - 1)) == 0) page_map.band_logged = changes;
                if (band_on) std::memcpy(arena.mapped + kOutsideBandHeader, outside_va.band, sizeof outside_va.band);
            }
            std::memcpy(band, outside_va.band, sizeof band);
            buffers = outside_va.buffers;
            marker = outside_va.marker;
        }
        if (changed && (changes <= 8 || (changes & (changes - 1)) == 0))
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VA_BAND: outside-arena VAs (x 64 KiB, of VA mod 2^48) low band "
                         "[0x%x, 0x%x), high band [0x%x, 0x%x) after %llu buffers (change #%llu; marker 0x%x; last VA "
                         "0x%llx + 0x%llx)%s\n", band[0], band[1], band[2], band[3],
                         static_cast<unsigned long long>(buffers), static_cast<unsigned long long>(changes), marker,
                         static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes),
                         band_on ? "" : " (PROJECTL6_VA_BAND=0: not written to the header)");
        if (beyond_first)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VA_PAGE_MAP: VA 0x%llx + 0x%llx has pages beyond its band's map: "
                         "they count as backed (band rule; raise PROJECTL6_VA_PAGE_MAP_PAGES). Logged once per band\n",
                         static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes));
        return mapped;
    }

    // The page map's stats line (when it changed since the last one; from witness_poll).
    void page_map_stats() {
        if (!page_map.bits) return;
        std::uint64_t set = 0, cleared = 0, live = 0, mapped = 0, unmapped = 0, beyond0 = 0, beyond1 = 0;
        std::uint32_t org0 = 0, org1 = 0;
        bool s0 = false, s1 = false;
        {
            std::lock_guard lock(outside_va.mutex);
            // PROJECTL6_VA_BAND: the band as it is now when its last change was not printed (note_outside_va prints
            // changes 1..8 and powers of two only; run 183's band after change #8 was never seen).
            if (outside_va.changes != page_map.band_logged) {
                page_map.band_logged = outside_va.changes;
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VA_BAND: bands now low [0x%x, 0x%x), high [0x%x, 0x%x) after "
                             "%llu buffers (change #%llu, the latest; marker 0x%x)\n", outside_va.band[0],
                             outside_va.band[1], outside_va.band[2], outside_va.band[3],
                             static_cast<unsigned long long>(outside_va.buffers),
                             static_cast<unsigned long long>(outside_va.changes), outside_va.marker);
            }
            set = page_map.pages_set;
            cleared = page_map.pages_cleared;
            if (set + cleared == page_map.stats_at) return;
            page_map.stats_at = set + cleared;
            live = page_map.refs.size();
            mapped = page_map.buffers_mapped;
            unmapped = page_map.buffers_unmapped;
            beyond0 = page_map.beyond[0];
            beyond1 = page_map.beyond[1];
            org0 = page_map.org[0], org1 = page_map.org[1];
            s0 = page_map.started[0], s1 = page_map.started[1];
        }
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VA_PAGE_MAP: %llu pages backed now (%llu set, %llu cleared in all); "
                     "%llu buffers mapped, %llu unmapped; low map %s0x%x, high map %s0x%x (+0x%x pages each); "
                     "buffers with pages beyond the map: low %llu, high %llu\n",
                     static_cast<unsigned long long>(live), static_cast<unsigned long long>(set),
                     static_cast<unsigned long long>(cleared), static_cast<unsigned long long>(mapped),
                     static_cast<unsigned long long>(unmapped), s0 ? "" : "(unused) ", org0, s1 ? "" : "(unused) ",
                     org1, page_map.count, static_cast<unsigned long long>(beyond0),
                     static_cast<unsigned long long>(beyond1));
    }

    // The witness ring's library name for a module id (FNV-1a 32 of the entry name after its last '/').
    static std::uint32_t witness_fnv(std::string_view s) {
        std::uint32_t h = 0x811c9dc5u;
        for (const char c : s) h = (h ^ std::uint8_t(c)) * 0x01000193u;
        return h ? h : 1;
    }
    // The line of <library dir>/<entry name>.sites.txt for site pc `pc` (shader-recompiler retranslate --out writes
    // it), or empty.
    // PROJECTL6_WITNESS_SITES_DIR: a folder of sidecars in the library's layout (shader-recompiler retranslate
    // --sites-only <dir>), looked at first.
    std::string witness_site_text(const std::string& entry, std::uint32_t pc) {
        if (entry.empty()) return {};
        static const std::string side = [] {
            char v[MAX_PATH] = {};
            const DWORD n = pl6_env::GetA("PROJECTL6_WITNESS_SITES_DIR", v, sizeof v);
            return n && n < sizeof v ? std::string(v) : std::string();
        }();
        std::FILE* f = nullptr;
        for (const std::string& dir : {side, shader_dir.empty() ? std::string() : shader_dir.string()}) {
            if (dir.empty()) continue;
            const std::string path = dir + "/" + entry + ".sites.txt";
            if (fopen_s(&f, path.c_str(), "rb") == 0 && f) break;
            f = nullptr;
        }
        if (!f) return {};
        char want[24];
        std::snprintf(want, sizeof want, "0x%x ", pc);
        char line[1024];
        std::string out;
        while (std::fgets(line, sizeof line, f))
            if (std::strncmp(line, want, std::strlen(want)) == 0) {
                out = line;
                while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
                break;
            }
        std::fclose(f);
        return out;
    }

    // PROJECTL6_WITNESS: reads the ring (every witness_period_ms, or now at a device fault), prints each (module, site)
    // the first time and at powers of two of its periods, and at a fault every one seen; then zeroes the ring.
    // PROJECTL6_LOOP_PROBE: every period (and at a fault) the slots the modules filled, one line per loop: this period's
    // exits, max and mean trips, and the run's. Zeroed after reading (a report landing meanwhile may be lost).
    void loop_probe_poll(bool at_fault) {
        if (!loop_probe.words) return;
        std::unique_lock lock(loop_probe.mutex, std::try_to_lock);
        if (!lock.owns_lock()) return;  // another thread is reading it
        const ULONGLONG now = GetTickCount64();
        if (!at_fault && now - loop_probe.last < witness_period_ms()) return;
        loop_probe.last = now;
        if (!loop_probe.names_built && !at_fault) {
            loop_probe.names_built = true;
            if (const pl6::ShaderLibrary* lib = library())
                lib->for_each_entry([&](const pl6::ShaderEntry& e) {
                    const std::size_t slash = e.name.find_last_of('/');
                    const std::string_view base =
                        slash == std::string::npos ? std::string_view(e.name) : std::string_view(e.name).substr(slash + 1);
                    loop_probe.names.emplace(witness_fnv(base), e.name);
                });
        }
        std::uint32_t* w = loop_probe.words;
        if (const std::uint32_t lost = std::atomic_ref<std::uint32_t>(w[1]).exchange(0)) loop_probe.lost += lost;
        unsigned printed = 0;
        for (std::uint32_t j = 0; j < kLoopProbeSlots; ++j) {
            std::uint32_t* s = w + 4 + 8 * j;
            if (!std::atomic_ref<std::uint32_t>(s[0]).load(std::memory_order_acquire)) continue;
            const std::uint32_t mid = s[1], site = s[2], max = s[3], exits = s[4], total = s[5], last = s[6];
            std::memset(s, 0, 8 * 4);
            if (!exits) continue;
            LoopProbe::Site& r = loop_probe.sites[{mid, site}];
            r.exits += exits;
            r.trips += total;
            r.max = std::max(r.max, max);
            ++r.periods;
            if (printed++ >= 48) continue;
            const auto it = loop_probe.names.find(mid);
            const std::string name = it != loop_probe.names.end() ? it->second : std::string();
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_LOOP_PROBE: %s (module 0x%08x) loop at #pc 0x%x%s: %u exits, max %u "
                         "trips, mean %.1f, last %u this period | run: %llu exits, max %u, mean %.1f\n",
                         name.empty() ? "<unknown module>" : name.c_str(), mid, site & 0x3fffffu,
                         at_fault ? " (at the fault)" : "", exits, max, double(total) / exits, last,
                         static_cast<unsigned long long>(r.exits), r.max,
                         r.exits ? double(r.trips) / double(r.exits) : 0.0);
        }
        if (printed > 48 || loop_probe.lost)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_LOOP_PROBE: %u loops reported this period (48 printed), %llu reports "
                         "found no slot in the run\n", printed, static_cast<unsigned long long>(loop_probe.lost));
        loop_capture_poll(at_fault);
    }
    // PROJECTL6_LOOP_CAPTURE: the records of this period (at most 32 printed), one line each: module, loop, trips, the
    // invocation (local id, workgroup), then per register its value at trip 1 and at the capture trip (hex and as a
    // float). The count is zeroed after reading (a record landing meanwhile may be overwritten).
    void loop_capture_poll(bool at_fault) {
        std::uint32_t* w = loop_probe.words;
        const std::uint32_t area = w[2];
        if (!area) return;
        std::uint32_t* a = w + area;
        const std::uint32_t written = std::atomic_ref<std::uint32_t>(a[0]).exchange(0, std::memory_order_acq_rel);
        if (!written) return;
        const std::uint32_t n = std::min(written, a[1]);
        auto as_float = [](std::uint32_t u) {
            float f;
            std::memcpy(&f, &u, sizeof f);
            return double(f);
        };
        for (std::uint32_t r = 0; r < n && r < 32; ++r) {
            const std::uint32_t* q = a + 4 + r * kLoopCaptureWords;
            const auto it = loop_probe.names.find(q[0]);
            const std::string name = it != loop_probe.names.end() ? it->second : std::string("<unknown module>");
            std::string line;
            char buf[160];
            std::snprintf(buf, sizeof buf, "[rt] d3d12: PROJECTL6_LOOP_CAPTURE: %s loop at #pc 0x%x%s trip %u local %u,%u,%u "
                          "group %u,%u:", name.c_str(), q[1] & 0x3fffffu, at_fault ? " (at the fault)" : "", q[2],
                          q[3] & 0xff, (q[3] >> 8) & 0xff, q[3] >> 16, q[4], q[5]);
            line = buf;
            const std::uint32_t regs = std::min(q[6], kLoopCaptureRegs);
            for (std::uint32_t i = 0; i < regs; ++i) {
                const std::uint32_t id = (q[8 + i / 2] >> (16 * (i % 2))) & 0xffff;
                const std::uint32_t e = q[20 + i], v = q[20 + kLoopCaptureRegs + i];
                std::snprintf(buf, sizeof buf, " %c%u %08x(%g) -> %08x(%g)", (id & 0x100) ? 's' : 'v', id & 0xff, e,
                              as_float(e), v, as_float(v));
                line += buf;
            }
            std::fprintf(stderr, "%s\n", line.c_str());
        }
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_LOOP_CAPTURE: %u records this period (%u kept, %u printed)\n", written, n,
                     std::min(n, 32u));
    }
    void witness_poll(bool at_fault) {
        loop_probe_poll(at_fault);
        if (!witness.words) return;
        const ULONGLONG now = GetTickCount64();
        if (!at_fault && now - witness.last < witness_period_ms()) return;
        std::unique_lock lock(witness.mutex, std::defer_lock);
        if (at_fault) {
            for (int k = 0; k < 200 && !lock.try_lock(); ++k) Sleep(10);
            if (!lock.owns_lock()) return;
        } else if (!lock.try_lock()) {
            return;  // another thread is reading it
        }
        witness.last = now;
        if (!at_fault) page_map_stats();
        std::uint32_t* w = witness.words;
        const std::uint32_t appended = std::atomic_ref<std::uint32_t>(w[0]).load(std::memory_order_acquire);
        if (!appended && !at_fault) return;
        if (!witness.names_built && !at_fault) {
            witness.names_built = true;
            if (const pl6::ShaderLibrary* lib = library())
                lib->for_each_entry([&](const pl6::ShaderEntry& e) {
                    const std::size_t slash = e.name.find_last_of('/');
                    const std::string_view base =
                        slash == std::string::npos ? std::string_view(e.name) : std::string_view(e.name).substr(slash + 1);
                    witness.names.emplace(witness_fnv(base), e.name);
                });
        }
        const std::uint32_t n = std::min(appended, kWitnessRecords);
        if (appended > kWitnessRecords) witness.overflows += appended - kWitnessRecords;
        struct Fresh {
            std::pair<std::uint32_t, std::uint32_t> key;
            std::uint64_t va;
            bool clear;
            std::uint32_t hits;
        };
        Fresh fresh[kWitnessRecords];
        std::uint32_t nf = 0;
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::uint32_t* r = w + 4 + 4 * i;
            const std::uint32_t mid = r[0], site = r[1];
            if (!mid) continue;  // appended, not written yet
            const std::uint32_t plain = site & ~(1u << 30);
            const std::uint32_t bucket = ((plain * 0x9e3779b1u) ^ mid) >> 22;
            const std::uint32_t hits = std::max(1u, w[kWitnessBucketsAt + bucket]);
            fresh[nf++] = {{mid, plain}, std::uint64_t(r[2]) | (std::uint64_t(r[3]) << 32), (site >> 30 & 1) != 0,
                           hits};
        }
        // Zero for the next period: records, buckets, then the count (a shader appending meanwhile may lose one).
        std::memset(w + 4, 0, std::size_t(kWitnessRecords + kWitnessBuckets) * 4);
        std::atomic_ref<std::uint32_t>(w[0]).store(0, std::memory_order_release);
        witness.records += nf;
        for (std::uint32_t i = 0; i < nf; ++i) {
            Witness::Site& s = witness.sites[fresh[i].key];
            const bool first = s.periods == 0;
            s.hits += fresh[i].hits;
            ++s.periods;
            (fresh[i].clear ? s.page_clear : s.outside) += fresh[i].hits;
            s.last_va = fresh[i].va;
            if (first) s.first = now;
            if (first || (s.periods & (s.periods - 1)) == 0 || at_fault)
                witness_print(fresh[i].key, s, fresh[i].va, fresh[i].clear, fresh[i].hits, at_fault ? "at the fault" : "");
        }
        if (at_fault) {
            std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_WITNESS at the fault: %u records in the ring now, %zu (module, site) "
                         "pairs seen in the run, %llu records in all, %llu lost to a full ring\n", nf,
                         witness.sites.size(), static_cast<unsigned long long>(witness.records),
                         static_cast<unsigned long long>(witness.overflows));
            std::uint32_t k = 0;
            for (const auto& [key, s] : witness.sites)
                if (k++ < 64) witness_print(key, s, s.last_va, s.page_clear >= s.outside, 0, "seen in the run");
        }
    }
    void witness_print(std::pair<std::uint32_t, std::uint32_t> key, const Witness::Site& s, std::uint64_t va,
                       bool clear, std::uint32_t hits, const char* when) {
        const std::uint32_t mid = key.first, site = key.second;
        const auto it = witness.names.find(mid);
        const std::string name = it != witness.names.end() ? it->second : std::string();
        const std::uint32_t pc = site & 0x3fffffu, base = (site >> 22) & 0x7fu;
        const bool write = (site >> 31) != 0;
        char where[64];
        if (base == 0x7f) std::snprintf(where, sizeof where, "base register unknown");
        else std::snprintf(where, sizeof where, "base from s%u", base);
        const std::string text = witness_site_text(name, pc);
        const std::uint64_t va48 = va & ((std::uint64_t(1) << 48) - 1);
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_WITNESS: %s%s%s (module 0x%08x) site #pc 0x%x (%s) %s VA 0x%llx (VA48 "
                     "0x%llx, page 0x%llx): redirected (%s); %u hits this period%s, %llu hits over %llu periods (%llu page "
                     "not backed, %llu outside the bands)%s%s%s%s\n",
                     name.empty() ? "<unknown module>" : name.c_str(), *when ? " " : "", when, mid, pc, where,
                     write ? "write" : "read", static_cast<unsigned long long>(va),
                     static_cast<unsigned long long>(va48), static_cast<unsigned long long>(va48 >> 16),
                     clear ? "page not backed" : "outside the arena, window and bands", hits,
                     hits >= kWitnessBucketCap ? " (capped)" : "", static_cast<unsigned long long>(s.hits),
                     static_cast<unsigned long long>(s.periods), static_cast<unsigned long long>(s.page_clear),
                     static_cast<unsigned long long>(s.outside), text.empty() ? "" : " | ", text.c_str(),
                     text.empty() && !name.empty() ? " | sites: shader-recompiler retranslate --dry-run --out <dir> --only "
                                                   : "",
                     text.empty() && !name.empty() ? name.c_str() : "");
    }

    // PROJECTL6_FAULT_TABLES: a console VA's state for the shaders' out-of-arena rule and page test. outside_va.mutex held.
    const char* va_state_locked(std::uint64_t va) {
        const std::uint64_t va48 = va & ((std::uint64_t(1) << 48) - 1);
        if (va48 < arena.size) return "arena";
        if (va48 - title_window.base < title_window.size) return "title window";
        const std::uint64_t page = va48 >> 16;
        const bool in_low = outside_va.band[1] && page >= outside_va.band[0] && page < outside_va.band[1];
        const bool in_high = outside_va.band[3] && page >= outside_va.band[2] && page < outside_va.band[3];
        if (!in_low && !in_high) return "outside both bands (clamped)";
        if (!page_map.bits) return "in a band, no page map";
        const int b = in_high ? 1 : 0;
        if (!page_map.started[b]) return "in a band, its map not started";
        const std::uint32_t rel = std::uint32_t(page) - page_map.org[b];
        if (rel >= page_map.count) return "in a band, beyond its map (counts as backed)";
        return (page_map.bits[(b ? page_map.count / 32 : 0) + rel / 32] >> (rel & 31) & 1u) ? "BACKED" : "NOT BACKED";
    }
    // PROJECTL6_FAULT_TABLES: the V#s of a command's root tables (each user-data word that is an arena offset: its first 256
    // 16-byte units; T#s are skipped, units that cannot be V#s are dropped: DST_SEL 2/3, no records), with the page
    // state of their first and last byte; with `faults` (VA48s of fault addresses) whether [base, base + size)
    // covers each, as is or after a 34-bit or 32-bit truncation of the base or of the fault VA.
    std::string fault_tables_vsharps(const std::uint32_t* ud, const std::vector<std::uint64_t>& faults, bool at_fault) {
        std::unique_lock lock(outside_va.mutex, std::defer_lock);
        if (at_fault) {
            for (int k = 0; k < 200 && !lock.try_lock(); ++k) Sleep(10);
        } else {
            lock.lock();
        }
        const bool locked = lock.owns_lock();
        std::string out;
        char t[512];
        std::uint32_t seen_tables[32] = {};
        unsigned tables = 0, total = 0;
        const auto sel_ok = [](std::uint32_t d3) {
            for (int s = 0; s < 4; ++s) {
                const unsigned v = (d3 >> (3 * s)) & 7;
                if (v == 2 || v == 3) return false;
            }
            return true;
        };
        for (unsigned k = 0; k < 32; ++k) {
            const std::uint32_t table = ud[k];
            if (table < 0x10000 || table >= arena.size || (table & 3)) continue;
            bool again = false;
            for (unsigned i = 0; i < tables; ++i) again |= seen_tables[i] == table;
            if (again) continue;
            seen_tables[tables++] = table;
            unsigned listed = 0;
            for (unsigned u = 0; u < 256 && listed < 48 && total < 160; ++u) {
                std::uint32_t d[4] = {};
                if (!console_arena_peek(std::uint64_t(table) + 16 * u, d, sizeof d)) break;
                if ((d[3] >> 28) >= 8) {  // a T# (TYPE 8..15): its second half is no V#
                    ++u;
                    continue;
                }
                if ((d[3] >> 30) || !(d[0] | d[1]) || !d[2] || !sel_ok(d[3])) continue;
                const std::uint64_t base = d[0] | (std::uint64_t(d[1] & 0xffff) << 32);
                const std::uint32_t stride = (d[1] >> 16) & 0x3fff;
                const std::uint64_t size = std::uint64_t(d[2]) * std::max<std::uint32_t>(stride, 1);
                const std::uint64_t last = base + (size ? size - 1 : 0);
                std::snprintf(t, sizeof t, "\n[rt] vulkan:     s%u+0x%x V# %08x %08x %08x %08x base 0x%llx stride %u "
                              "records %u size 0x%llx; base %s, last byte %s", k, 16 * u, d[0], d[1], d[2], d[3],
                              static_cast<unsigned long long>(base), stride, d[2], static_cast<unsigned long long>(size),
                              locked ? va_state_locked(base) : "?", locked ? va_state_locked(last) : "?");
                out += t;
                const std::uint64_t end = base + size;
                const auto in = [&](std::uint64_t v) { return v >= base && v < end; };
                for (const std::uint64_t f : faults) {
                    std::string hit;
                    if (in(f)) hit += " COVERS IT";
                    if (in((f & 0x3ffffffffull) | (base & ~0x3ffffffffull))) hit += " | covers it with the base's bits above 34";
                    if (in((f & 0xffffffffull) | (base & ~0xffffffffull))) hit += " | covers it with the base's bits above 32";
                    const std::uint64_t b34 = base & 0x3ffffffffull, b32 = base & 0xffffffffull;
                    if (f >= b34 && f - b34 < size) {
                        std::snprintf(t, sizeof t, " | its 34-bit truncated base 0x%llx reaches it at +0x%llx",
                                      static_cast<unsigned long long>(b34), static_cast<unsigned long long>(f - b34));
                        hit += t;
                    }
                    if (f >= b32 && f - b32 < size) {
                        std::snprintf(t, sizeof t, " | its 32-bit truncated base 0x%llx reaches it at +0x%llx",
                                      static_cast<unsigned long long>(b32), static_cast<unsigned long long>(f - b32));
                        hit += t;
                    }
                    // A read running on past the buffer (a runaway loop or index) faults at the first unbound
                    // device page after it: how far past its end the fault is.
                    if (f >= end && f - end < (std::uint64_t(1) << 30)) {
                        std::snprintf(t, sizeof t, " | the fault is 0x%llx past its end",
                                      static_cast<unsigned long long>(f - end));
                        hit += t;
                    }
                    if (!hit.empty()) {
                        std::snprintf(t, sizeof t, " << fault VA 0x%llx:", static_cast<unsigned long long>(f));
                        out += t + hit;
                    }
                }
                ++listed;
                ++total;
            }
        }
        if (!locked) out += "\n[rt] vulkan:     (the band lock was busy: page states not read)";
        return out.empty() ? std::string("\n[rt] vulkan:     no V#s in the root tables") : out;
    }
    // Device fault: the faulting device address as a console VA (heap_base + VA) against the arena, the marker's
    // clamp and the bands.
    void report_outside_va(std::uint64_t at) {
        if (!arena.address) return;
        const std::uint64_t va48 = (at - arena.address) & ((std::uint64_t(1) << 48) - 1);
        const std::uint64_t page = va48 >> 16;
        std::uint32_t band[4] = {}, marker = 0;
        std::uint64_t faults = 0, outside = 0;
        bool locked = false;
        for (int k = 0; k < 200 && !(locked = outside_va.mutex.try_lock()); ++k) Sleep(10);
        if (!locked) return;
        std::memcpy(band, outside_va.band, sizeof band);
        marker = outside_va.marker;
        const bool in_arena = va48 < arena.size;
        const bool in_low = band[1] && page >= band[0] && page < band[1];
        const bool in_high = band[3] && page >= band[2] && page < band[3];
        faults = ++outside_va.faults;
        if (!in_arena && !in_low && !in_high) ++outside_va.faults_outside;
        outside = outside_va.faults_outside;
        // PROJECTL6_VA_PAGE_MAP: the page's bit (read only: no band map is started here).
        const char* map_state = !page_map.bits ? "no page map" : !(in_low || in_high) ? "not a band page" : nullptr;
        if (!map_state) {
            const int b = in_high ? 1 : 0;
            const std::uint32_t rel = std::uint32_t(page) - page_map.org[b];
            map_state = !page_map.started[b]   ? "its band's map is not started"
                        : rel >= page_map.count ? "beyond its band's map (counts as backed)"
                        : (page_map.bits[(b ? page_map.count / 32 : 0) + rel / 32] >> (rel & 31) & 1u)
                            ? "BACKED in the page map (a live buffer holds the page)"
                            : "NOT backed in the page map: a va_page_map_header module clamps it, so the access came "
                              "from a module without the page test (or before the bit was cleared)";
        }
        outside_va.mutex.unlock();
        std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_VA_PAGE_MAP: fault page 0x%llx: %s\n",
                     static_cast<unsigned long long>(page), map_state);
        const bool in_window = va48 - title_window.base < title_window.size;
        std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_VA_BAND: 0x%llx as heap_base + VA: VA48 0x%llx (page 0x%llx) is %s; "
                     "bands low [0x%x, 0x%x) high [0x%x, 0x%x), marker 0x%x: %s (%llu of %llu fault addresses so far "
                     "outside the arena and both bands)\n", static_cast<unsigned long long>(at),
                     static_cast<unsigned long long>(va48), static_cast<unsigned long long>(page),
                     in_arena ? "inside the arena" : in_low ? "INSIDE the low band" : in_high ? "INSIDE the high band"
                     : in_window ? "a title-window VA" : "OUTSIDE the arena and both bands",
                     band[0], band[1], band[2], band[3], marker,
                     // The translator's rule (assemble.rs title_window_entry, %tw_span): with a band published every
                     // VA outside the window, the arena and both bands is clamped; the marker rule only without bands.
                     in_arena || in_window      ? "no out-of-arena clamp applies"
                     : in_low || in_high        ? "a band VA: heap_base + VA is kept (page map aside)"
                     : (band[1] || band[3])     ? "bands published: a module with the band clamp sends it to the "
                                                  "scratch page / write sink, so this access did not come through "
                                                  "host_addr (an image or descriptor access, or a module without "
                                                  "the clamp)"
                     : !marker                  ? "no out-of-arena clamp applies"
                     : page < marker            ? "below the marker: a clamped module sends it to the scratch page"
                                                : "at or above the marker, no bands: not clamped",
                     static_cast<unsigned long long>(outside), static_cast<unsigned long long>(faults));
    }

    // A console VA outside the arena (an upload or readback buffer: its device address minus heap_base).
    void log_va(const char* what, std::uint64_t va, VkDeviceSize bytes) {
        if (arena.log)
            std::fprintf(stderr, "[rt] d3d12: %s VA 0x%llx + 0x%llx (outside the arena)\n", what,
                         (unsigned long long)va, (unsigned long long)bytes);
    }

    // The title's address window (docs/d3d12_vulkan.md section 3.3, the single address space). On the console the GPU
    // uses the CPU's addresses, and the title writes them into memory the GPU reads (the V#s its vertex programs load
    // behind a root SRV hold its own page addresses). Here the title's pages are not at those device addresses, so a
    // page table translates them: a 256 GiB window of the title's address space around the first range slot 133
    // places, one u64 per 64 KiB page, the delta (device address - VA) of an import of that page, 0 when the page is
    // not imported. Each range is imported whole (VK_EXT_external_memory_host, its 64 KiB pages) into a buffer of its
    // own, so the CPU's writes are what the GPU reads, with no copy. (A sparse buffer would make one delta enough,
    // but an RTX 4060 binds only device-local memory to one.) The translated shaders read the window from the
    // arena's reserved page (kTitleWindowHeader: base, size, page table device address) and take table[(VA - base)
    // >> 16] + VA for an address inside it whose entry is not 0, heap_base + VA otherwise (tools/rdna2spirv.py).
    struct TitleWindow {
        pl6::OwnedMutex mutex{"title_window"};  // PROJECTL6_FRAME_TIMES logs long waits behind it, PROJECTL6_LOCK_HOLDS holds
        bool tried = false;
        VkBuffer table = VK_NULL_HANDLE;
        VkDeviceMemory table_memory = VK_NULL_HANDLE;
        std::uint64_t* entries = nullptr;  // host mapping of the table
        VkBuffer scratch = VK_NULL_HANDLE;  // what pages not imported yet read and write (bind_title_range)
        VkDeviceMemory scratch_memory = VK_NULL_HANDLE;
        std::uint32_t* scratch_mapped = nullptr;  // host mapping of the scratch pages, when host-visible
        std::uint64_t base = 0;
        std::uint64_t size = 0;
        // The imports, by id. Each owns the table entries of the pages it was last imported for (`owner`); an
        // import that owns no page and serves no resource (`users`, window-slice buffers) is destroyed once the GPU
        // is past it (defer_destroy). A page the title unmaps or maps another physical page at drops every import
        // over it (invalidate_window_pages, from xmem's page_unmap_hook): their pages read the scratch page until
        // imported again. They used to stay forever, pinning stale pages (~1.5 GiB before every import failed).
        struct Import {
            std::uint64_t lo = 0, hi = 0;
            VkBuffer buffer = VK_NULL_HANDLE;
            VkDeviceMemory memory = VK_NULL_HANDLE;
            std::uint64_t pages = 0;  // pages whose entry is this import's
            unsigned users = 0;
            std::uint64_t device = 0;  // device address of lo
            std::uint64_t hits = 0;    // lookups that named it (untracked_buffer_at), PROJECTL6_WINDOW_HOT_LOG
            ULONGLONG last_use = 0;    // GetTickCount64 of its import or last lookup (evict_cold_imports)
            ULONGLONG created = 0;     // GetTickCount64 of its import (the device-fault report)
            // PROJECTL6_IMPORT_PUBLISH_AFTER_SUBMIT: pages whose entry holds its delta (`published`; it is not destroyed
            // while any does), and whether a touch command buffer that reads it is still pending.
            std::uint64_t ppages = 0;
            bool touch_pending = false;
            // PROJECTL6_RESIDENT_HEAP: its device-local twin (resident_sync owns it): the window entries the import
            // publishes and the lookups that hand it out take the twin at the same offset. Null: not resident.
            VkBuffer twin = VK_NULL_HANDLE;
            std::uint64_t twin_device = 0;
        };
        // The last 4096 imports released (their device ranges), for the report of a GPU page fault: a read through a
        // stale delta lands in a range freed here.
        struct Released {
            std::uint64_t lo = 0, hi = 0, device = 0;
            ULONGLONG at = 0;
        };
        Released released_ring[4096] = {};
        std::uint64_t released_next = 0;
        std::unordered_map<std::uint32_t, Import> imports;
        std::multimap<std::uint64_t, std::uint32_t> by_start;  // lo -> id, for the imports over an address
        std::uint64_t longest = 0;                              // the largest hi - lo, bounding that search
        std::vector<std::uint32_t> owner;                       // per 64 KiB page: the import in its entry, or 0
        // PROJECTL6_WINDOW_STATE_LOCKFREE: owner sized and base/size set (released once, at the table's creation). Every
        // write of an owner word is an atomic_ref store under the mutex, so window_page_state reads one without it.
        std::atomic<bool> owner_ready{false};
        std::uint32_t next_id = 1;
        std::uint64_t scratch_address = 0;
        // PROJECTL6_VRAM_MIRROR: the entries set_entry_locked has ever pointed at an import ([span_first, span_end)), and
        // where it also writes them for the GPU (the mirror's host-visible control words, set once it exists).
        std::uint64_t span_first = ~std::uint64_t(0), span_end = 0;
        std::atomic<volatile std::uint64_t*> span_out{nullptr};
        // PROJECTL6_VRAM_RO_MIRROR: page index -> pool slot of the pages whose entry points at their VRAM copy, and the
        // slots set_entry_locked took back (a new entry for the page) since the mirror's last sync.
        std::unordered_map<std::uint32_t, std::uint32_t> ro_slot;
        std::vector<std::uint32_t> ro_dropped;
        // PROJECTL6_RESIDENT_HEAP: imports released while resident (their twins go at the next resident_sync).
        std::vector<std::uint32_t> resident_gone;
        // PROJECTL6_VRAM_MIRROR_COMPUTE: page index -> pool slot and guard tracker of the pages whose entry points at their
        // VRAM copy while the title's page is PAGE_NOACCESS (the GPU reads and writes the copy); the VA bounds of
        // those pages (never shrunk: a cheap test for untracked_buffer_at); the pages given back to their import since
        // the mirror's last sync, with the retire ticket after which the GPU no longer writes their copy.
        struct GuardPage {
            std::uint32_t slot = 0;
            pl6::heap_track::Tracker* track = nullptr;
        };
        std::unordered_map<std::uint32_t, GuardPage> ro_guard;
        std::uint64_t ro_guard_lo = ~std::uint64_t(0), ro_guard_hi = 0;
        struct GuardReturn {
            std::uint32_t slot = 0;
            std::uint64_t va = 0, ticket = 0;
            std::uint8_t cause = 0;
        };
        std::vector<GuardReturn> ro_guard_returned;
        // PROJECTL6_WRITE_SINK: where the translator's clamped stores and atomics go (never read; device lifetime).
        VkBuffer sink = VK_NULL_HANDLE;
        VkDeviceMemory sink_memory = VK_NULL_HANDLE;
        std::uint64_t sink_address = 0;
        std::uint64_t dropped = 0, released = 0;
        std::unordered_set<std::uint64_t> misses;  // 64 KiB pages VirtualQuery found not committed
        ULONGLONG misses_since = 0;
        // Negative cache: a range whose import failed (keyed by its first page and end) is not tried again for 5 s;
        // it used to be retried by every submit (28k failures in one boot, one range 386 times).
        std::unordered_map<std::uint64_t, ULONGLONG> failed;
        // Set when the title maps GPU pages (queue slot 31, gpu_pages_mapped): the failed ranges are tried again at
        // their next lookup instead of after their back-off. Read and cleared under `mutex`.
        std::atomic<bool> pages_mapped{false};
        // PROJECTL6_SLOT31_IMPORT: 64 KiB pages of the slot-31 GPU range (0x44.. - 0x48..) a draw or dispatch named that
        // could not be imported (not mapped yet), or whose import a remap dropped, with the end of what was wanted
        // and where the name came from. Imported when slot 31 maps them (import_pending_pages). Under `mutex`.
        struct Pending {
            std::uint64_t want_end = 0;
            const char* what = "";
            ULONGLONG since = 0;
        };
        std::map<std::uint64_t, Pending> pending;
        std::uint32_t max_allocations = 0;  // VkPhysicalDeviceLimits::maxMemoryAllocationCount
        std::uint64_t chunk = std::uint64_t(16) << 20;  // import granularity (PROJECTL6_WINDOW_CHUNK_MB)
        std::uint64_t imported_bytes = 0;
        unsigned failures = 0;
        // PROJECTL6_IMPORT_OUTSIDE_LOCK: the ranges bind_title_range imports without `mutex` held ([first, end) as asked);
        // a bind of an overlapping range waits on inflight_cv. Waits, imports dropped at the re-check (a page's
        // mapping changed meanwhile) and ranges another import covered by then. Under `mutex`.
        std::vector<std::pair<std::uint64_t, std::uint64_t>> inflight;
        std::condition_variable_any inflight_cv;
        std::uint64_t inflight_waits = 0, inflight_stale = 0, inflight_covered = 0, inflight_binds = 0;
        // PROJECTL6_IMPORT_PUBLISH_AFTER_SUBMIT: per 64 KiB page, the import whose delta its entry holds (0: the scratch
        // page). It differs from `owner` only while the owner is an import not published yet (`unpublished`).
        std::vector<std::uint32_t> published;
        struct Unpublished {
            std::uint32_t id = 0;
            std::uint64_t need = 0;  // the touch value whose completion publishes it (0: no touch submitted yet)
            std::chrono::steady_clock::time_point since;
            // PROJECTL6_IMPORT_PUBLISH_MODE=drain: the retire ticket of the latest submission made before the import; it is
            // published once completed_retire_ticket() reaches it.
            std::uint64_t drain = 0;
        };
        std::deque<Unpublished> unpublished;
        std::atomic<std::size_t> unpublished_count{0};
    } title_window;

    // Live VkDeviceMemory objects made through make_buffer and the title window's imports, compared with
    // maxMemoryAllocationCount when an import fails (NVIDIA on Windows: 4096).
    std::atomic<std::uint32_t> live_allocations{0};
    // The NVIDIA driver (scratchpad hostimport/poison.cpp) fails every vkAllocateMemory of the device -- imports
    // and plain allocations alike, with VK_ERROR_OUT_OF_DEVICE_MEMORY -- after one host import of a range it
    // cannot pin (a reserved page, a placeholder, READONLY), until some allocation of the device is freed. It
    // looks like a budget (runs 105/106: "import failed" at 2.4-3.7 GiB, then the texture spill grows) but 12
    // GiB of imports plus 6 GiB of host-visible memory pass in a test process. PROJECTL6_IMPORT_FAIL_RESET
    // (default on): a 64 KiB allocation kept for that, freed and made again after a failed import.
    std::mutex sacrificial_mutex;
    VkDeviceMemory sacrificial = VK_NULL_HANDLE;
    std::atomic<std::uint32_t> sacrificial_resets{0};
    static bool import_fail_reset_on() {
        static const bool on = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_IMPORT_FAIL_RESET", v, sizeof v) && v[0] == '0');
        }();
        return on;
    }
    // PROJECTL6_IMPORT_PRECHECK (default on): a range with a page that is not committed read-write is not handed to
    // the driver at all (it would fail and stop every later allocation, above).
    static bool import_precheck_on() {
        static const bool on = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_IMPORT_PRECHECK", v, sizeof v) && v[0] == '0');
        }();
        return on;
    }
    void make_sacrificial() {  // sacrificial_mutex held
        if (sacrificial) return;
        VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocate.allocationSize = 64 * 1024;
        allocate.memoryTypeIndex = 0;
        for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i)
            if (memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
                allocate.memoryTypeIndex = i;
                break;
            }
        if (context->vk.vkAllocateMemory(info.device, &allocate, nullptr, &sacrificial) != VK_SUCCESS)
            sacrificial = VK_NULL_HANDLE;
    }
    // After a failed import: frees the kept allocation (which clears the driver's failed state) and makes it again.
    void reset_after_failed_import() {
        if (!import_fail_reset_on()) return;
        std::lock_guard lock(sacrificial_mutex);
        if (sacrificial) {
            context->vk.vkFreeMemory(info.device, sacrificial, nullptr);
            sacrificial = VK_NULL_HANDLE;
        }
        make_sacrificial();
        const unsigned n = sacrificial_resets.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: title address window: failed import #%u: the driver's failed-allocation "
                         "state cleared by freeing the kept allocation (made again: %s)\n", n,
                         sacrificial ? "yes" : "no");
    }

    // Shader modules shared by content. Every pipeline state used to make its own VkShaderModule from its stages'
    // words, and the NVIDIA driver keeps each module's SPIR-V in its own heaps: on the way to the first load the
    // process held ~30 GiB in nvoglv64.dll's private 1-8 GiB arenas, nearly all of it SPIR-V (a live read of those
    // regions: OpDecorate runs and the SPIR-V magic throughout), while pipeline states share most of their vertex and
    // pixel shaders. Modules with the same words are now made once and counted; PROJECTL6_SHARE_MODULES=0 turns it off.
    struct SharedModule {
        VkShaderModule module = VK_NULL_HANDLE;
        unsigned refs = 0;
    };
    // The key: two independent 64-bit hashes of the words, their count, and the first and last eight words (the
    // header and the end of the function bodies) compared exactly.
    using ModuleKey = std::array<std::uint64_t, 11>;
    std::mutex module_mutex;
    std::map<ModuleKey, SharedModule> shared_modules;
    std::unordered_map<VkShaderModule, ModuleKey> shared_module_keys;
    std::uint64_t shared_module_hits = 0;

    static ModuleKey module_key(const std::uint32_t* words, std::size_t count) {
        std::uint64_t a = 0xcbf29ce484222325ull, b = 0x9e3779b97f4a7c15ull;
        for (std::size_t i = 0; i < count; ++i) {
            a = (a ^ words[i]) * 0x100000001b3ull;
            b ^= words[i] + 0x9e3779b97f4a7c15ull + (b << 6) + (b >> 2);
        }
        ModuleKey key{a, b, count};
        for (std::size_t i = 0; i < 4; ++i) {
            const auto at = [&](std::size_t k) { return k < count ? std::uint64_t(words[k]) : 0; };
            key[3 + i] = at(2 * i) | at(2 * i + 1) << 32;
            const std::size_t tail = count > 8 ? count - 8 : 0;
            key[7 + i] = at(tail + 2 * i) | at(tail + 2 * i + 1) << 32;
        }
        return key;
    }

    // Modules shared by content (see above). vkCreateShaderModule runs outside module_mutex; when another thread
    // made the same module meanwhile, that one is adopted and this one destroyed.
    VkResult create_module(const std::uint32_t* words, std::size_t count, VkShaderModule& out) {
        static const bool share_modules = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_SHARE_MODULES", v, sizeof v) && v[0] == '0');
        }();
        auto& vk = context->vk;
        VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module_info.codeSize = count * 4;
        module_info.pCode = words;
        pl6::startup::note_module();
        if (!share_modules) {
            pl6::startup::Scope timing(pl6::startup::shader_module);
            return vk.vkCreateShaderModule(info.device, &module_info, nullptr, &out);
        }
        const ModuleKey key = module_key(words, count);
        const auto adopt = [&](SharedModule& shared) {
            ++shared.refs;
            out = shared.module;
            const std::uint64_t hits = ++shared_module_hits;
            if ((hits & (hits - 1)) == 0 && hits >= 64)
                std::fprintf(stderr, "[rt] d3d12: shader modules: %llu reused, %zu distinct\n",
                             static_cast<unsigned long long>(hits), shared_modules.size());
        };
        {
            std::lock_guard lock(module_mutex);
            if (auto it = shared_modules.find(key); it != shared_modules.end()) {
                adopt(it->second);
                return VK_SUCCESS;
            }
        }
        VkShaderModule made = VK_NULL_HANDLE;
        const VkResult result = [&] {
            pl6::startup::Scope timing(pl6::startup::shader_module);
            return vk.vkCreateShaderModule(info.device, &module_info, nullptr, &made);
        }();
        if (result != VK_SUCCESS) return result;
        {
            std::lock_guard lock(module_mutex);
            if (auto it = shared_modules.find(key); it == shared_modules.end()) {
                shared_modules[key] = {made, 1};
                shared_module_keys[made] = key;
                out = made;
                return VK_SUCCESS;
            } else {
                adopt(it->second);
            }
        }
        vk.vkDestroyShaderModule(info.device, made, nullptr);  // another thread made the same module first
        return VK_SUCCESS;
    }

    void release_module(VkShaderModule module) {
        if (!module) return;
        {
            std::lock_guard lock(module_mutex);
            if (auto k = shared_module_keys.find(module); k != shared_module_keys.end()) {
                auto it = shared_modules.find(k->second);
                if (it != shared_modules.end() && --it->second.refs) return;
                if (it != shared_modules.end()) shared_modules.erase(it);
                shared_module_keys.erase(k);
            }
        }
        pl6::gpu_checkpoints::forget_module(module);
        context->vk.vkDestroyShaderModule(info.device, module, nullptr);
    }

