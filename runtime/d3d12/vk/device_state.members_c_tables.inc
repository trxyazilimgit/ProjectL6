// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 6236-8030):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: struct DeviceState members (inside the class body) to its end: vertex / spill tables and the rest.
// Preceded by: d3d12/vk/device_state.members_b_window.inc.
    // Vertex-buffer V# tables for the console graphics layout (console_vertex_table in d3d12_com.h): a ring of
    // kVertexTables tables of kVertexTableSlots V#s in the arena, written when the draw is recorded. A table is
    // reused only after the ring wraps, so it must not be more than kVertexTables draws behind the GPU. The last
    // table is handed out again while the views do not change.
    static constexpr std::uint32_t kVertexTables = 64 * 1024;
    static constexpr std::uint32_t kVertexTableSlots = 16;
    struct VertexRing {
        std::mutex mutex;
        bool tried = false;
        VkDeviceSize offset = 0;  // in the arena; 0: none
        std::uint32_t next = 0;
        std::uint64_t last = 0;   // the table handed out last
        std::array<pl6::gfx10::BufferWords, kVertexTableSlots> last_words{};
    } vertex_ring;
    static inline std::atomic<DeviceState*> console{nullptr};  // the device console_vertex_table writes through

    // PROJECTL6_COMPUTE_SPILL: compute root-argument spill arrays (console_spill_table), kSpillTables of up to 64
    // dwords in a ring in the arena, written when the dispatch is recorded; reused once the ring wraps.
    static constexpr std::uint32_t kSpillTables = 32 * 1024;
    struct SpillRing {
        std::mutex mutex;
        bool tried = false;
        VkDeviceSize offset = 0;
        std::uint32_t next = 0;
    } spill_ring;
    std::uint64_t spill_table(const std::uint32_t* dwords, std::size_t count) {
        std::lock_guard lock(spill_ring.mutex);
        SpillRing& r = spill_ring;
        if (!r.tried) {
            r.tried = true;
            VkDeviceSize offset = 0;
            if (arena.mapped && arena_allocate(VkDeviceSize(kSpillTables) * 256, 256, offset, arena_descriptor_heap))
                r.offset = offset;
            std::fprintf(stderr, "[rt] d3d12: compute root spill tables %s (%u of 64 dwords)\n",
                         r.offset ? "in the arena" : "not allocated", kSpillTables);
        }
        if (!r.offset || !count) return 0;
        const VkDeviceSize at = r.offset + VkDeviceSize(r.next) * 256;
        r.next = (r.next + 1) % kSpillTables;
        std::memcpy(arena.mapped + at, dwords, std::min<std::size_t>(count, 64) * 4);
        return at;
    }

    std::uint64_t vertex_table(const pl6::VertexBufferView* views, std::size_t count) {
        std::lock_guard lock(vertex_ring.mutex);
        VertexRing& r = vertex_ring;
        if (!r.tried) {
            r.tried = true;
            VkDeviceSize offset = 0;
            if (arena.mapped && arena_allocate(VkDeviceSize(kVertexTables) * kVertexTableSlots * 16, 256, offset,
                                               arena_descriptor_heap))
                r.offset = offset;
            std::fprintf(stderr, "[rt] d3d12: console vertex tables %s (%u of %u V#s)\n",
                         r.offset ? "in the arena" : "not allocated", kVertexTables, kVertexTableSlots);
        }
        if (!r.offset) return 0;
        std::array<pl6::gfx10::BufferWords, kVertexTableSlots> words{};
        for (std::size_t i = 0; i < count && i < kVertexTableSlots; ++i) {
            const pl6::VertexBufferView& v = views[i];
            if (!v.va) continue;
            pl6::gfx10::Buffer b;
            b.address = v.va;
            b.stride = v.stride;
            b.num_records = v.stride ? v.size / v.stride : v.size;
            b.oob_select = v.stride ? pl6::gfx10::OobSelect::structured : pl6::gfx10::OobSelect::raw;
            // A valid FORMAT: an INVALID (0) one marks the V# unbound, so every typed fetch through it (tbuffer_load_*,
            // e.g. the UI vertex colours of lib_vs_00251) reads 0. 32_FLOAT, as a D3D vertex buffer view's raw dwords.
            b.format = 22;  // GFX10_FORMAT_32_FLOAT
            words[i] = pl6::gfx10::encode(b);
        }
        if (r.last && words == r.last_words) return r.last;
        const VkDeviceSize at = r.offset + VkDeviceSize(r.next) * kVertexTableSlots * 16;
        r.next = (r.next + 1) % kVertexTables;
        std::memcpy(arena.mapped + at, words.data(), sizeof words);
        r.last = at;
        r.last_words = words;
        return at;
    }

    // Printed once at device release, so a run reports the size the arena needs.
    void report_arena() {
        std::lock_guard lock(arena.mutex);
        if (!arena.size) return;
        const double mib = 1.0 / (1 << 20);
        std::fprintf(stderr,
                     "[rt] d3d12: GPU address arena: peak end %.1f of %.1f MiB (%.1f%%), peak live %.1f MiB "
                     "(buffers %.1f, descriptor heaps %.1f, shaders %.1f, heaps %.1f), %llu allocations, %llu refused\n",
                     arena.peak_end * mib, arena.size * mib, 100.0 * double(arena.peak_end) / double(arena.size),
                     arena.peak_in_use * mib, arena.use_peak[arena_buffer] * mib,
                     arena.use_peak[arena_descriptor_heap] * mib, arena.use_peak[arena_shader] * mib,
                     arena.use_peak[arena_heap] * mib,
                     (unsigned long long)arena.allocations, (unsigned long long)arena.failures);
    }

    void arena_release(VkDeviceSize offset, VkDeviceSize bytes, ArenaUse use) {
        if (!bytes) return;
        std::lock_guard lock(arena.mutex);
        arena.in_use -= bytes;
        arena.use_in_use[use] -= bytes;
        auto it = arena.free.emplace(offset, bytes).first;
        if (auto next = std::next(it); next != arena.free.end() && it->first + it->second == next->first) {
            it->second += next->second;
            arena.free.erase(next);
        }
        if (it != arena.free.begin()) {
            if (auto previous = std::prev(it); previous->first + previous->second == it->first) {
                previous->second += it->second;
                arena.free.erase(it);
            }
        }
    }

    // The translator's output, loaded on first use.
    std::mutex library_mutex;
    bool library_tried = false;
    pl6::ShaderLibrary shader_library;                // used only when the process-wide load is another folder's
    const pl6::ShaderLibrary* library_ptr = nullptr;  // what library() hands out (guarded by library_mutex)
    std::filesystem::path shader_dir;  // where shader_library was loaded from (dump_missing_shader writes beside it)

    // A shader with no translation: dumped for offline translation (dump_missing_shader).
    void dump_missing(const MissingShaderDump& d) {
        std::filesystem::path dir;
        {
            std::lock_guard lock(library_mutex);
            dir = shader_dir;
        }
        dump_missing_shader(dir, d);
    }

    const pl6::ShaderLibrary* library() {
        std::lock_guard lock(library_mutex);
        if (!library_tried) {
            library_tried = true;
            std::filesystem::path dir;
            try {
                dir = info.shader_dir.empty() ? configured_shader_directory() : std::filesystem::path(info.shader_dir);
            } catch (const std::filesystem::filesystem_error& e) {
                std::fprintf(stderr, "[rt] d3d12: invalid translated shader path: %s\n", e.what());
                return nullptr;
            }
            std::string error;
            shader_dir = dir;
            if (dir.empty()) {
                std::fprintf(stderr, "[rt] d3d12: no translated shaders: set PROJECTL6_SHADERS to <work>/shaders/spirv\n");
            } else {
                // The process-wide load (prefetch_shader_library): started here if nothing started it, waited for
                // when it is for this folder. Another folder (a second device with its own shader_dir) loads its own.
                LibraryLoad& load = library_load();
                if (claim_library_load(dir)) run_library_load(dir);
                bool shared = false;
                {
                    std::unique_lock wait(load.mutex);
                    if (load.dir == dir) {
                        load.changed.wait(wait, [&] { return load.done; });
                        shared = true;
                        if (load.ok) library_ptr = &load.library;
                        else std::fprintf(stderr, "[rt] d3d12: %s\n", load.error.c_str());
                    }
                }
                if (!shared) {
                    shader_library.remember_stamps(true);
                    if (!shader_library.load(dir, &error)) {
                        std::fprintf(stderr, "[rt] d3d12: %s\n", error.c_str());
                    } else {
                        const auto path = dir.u8string();
                        std::fprintf(stderr, "[rt] d3d12: %zu translated shaders from %s\n", shader_library.size(),
                                     reinterpret_cast<const char*>(path.c_str()));
                        library_ptr = &shader_library;
                    }
                }
            }
        }
        return library_ptr && library_ptr->loaded() ? library_ptr : nullptr;
    }

    bool depth_usable(VkFormat format) const {
        VkFormatProperties properties{};
        format_properties(info.physical, format, &properties);
        return properties.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
    }

    bool color_attachment_usable(VkFormat format) const {
        VkFormatProperties properties{};
        format_properties(info.physical, format, &properties);
        return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0;
    }

    bool storage_usable(VkFormat format) const {
        VkFormatProperties properties{};
        format_properties(info.physical, format, &properties);
        return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
    }

    bool sampled_usable(VkFormat format) const {
        VkFormatProperties properties{};
        format_properties(info.physical, format, &properties);
        return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
    }

    // Whether the GPU needs and supports backing R9G9B9E5_SHAREDEXP UAV textures with a mutable R32_UINT image.
    bool probe_r9g9b9e5_uav_emulation() const {
        if (storage_usable(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32)) return false;
        if (!image_format_properties2 || !storage_usable(VK_FORMAT_R32_UINT) ||
            !sampled_usable(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32))
            return false;
        constexpr VkFormat view_formats[2] = {VK_FORMAT_R32_UINT, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32};
        VkImageFormatListCreateInfo list{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
        list.viewFormatCount = 2;
        list.pViewFormats = view_formats;
        VkPhysicalDeviceImageFormatInfo2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2, &list};
        query.format = VK_FORMAT_R32_UINT;
        query.type = VK_IMAGE_TYPE_2D;
        query.tiling = VK_IMAGE_TILING_OPTIMAL;
        query.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        query.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        VkImageFormatProperties2 props{VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
        return image_format_properties2(info.physical, &query, &props) == VK_SUCCESS;
    }

    // The limits apply to this exact combination of format, type, tiling, usage, create flags and pNext format list.
    HRESULT check_image_support(const VkImageCreateInfo& create) const {
        VkImageFormatProperties limits{};
        VkResult result = VK_ERROR_FORMAT_NOT_SUPPORTED;
        if (image_format_properties2) {
            VkPhysicalDeviceImageFormatInfo2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2};
            query.pNext = create.pNext;
            query.format = create.format;
            query.type = create.imageType;
            query.tiling = create.tiling;
            query.usage = create.usage;
            query.flags = create.flags;
            VkImageFormatProperties2 props{VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
            result = image_format_properties2(info.physical, &query, &props);
            limits = props.imageFormatProperties;
        } else {
            result = image_format_properties(info.physical, create.format, create.imageType, create.tiling,
                                             create.usage, create.flags, &limits);
        }
        if (result == VK_ERROR_FORMAT_NOT_SUPPORTED) return E_INVALIDARG;
        if (result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_OUT_OF_DEVICE_MEMORY) return E_OUTOFMEMORY;
        if (result != VK_SUCCESS) return E_FAIL;
        if (create.extent.width > limits.maxExtent.width || create.extent.height > limits.maxExtent.height ||
            create.extent.depth > limits.maxExtent.depth || create.mipLevels > limits.maxMipLevels ||
            create.arrayLayers > limits.maxArrayLayers || !(limits.sampleCounts & create.samples))
            return E_INVALIDARG;
        return S_OK;
    }

    // D3D12_OPTIONS1's wave facts, from the physical device: which subgroup operations exist and what wave sizes it
    // can run. Zeros and false when the device cannot be asked, which the query then reports as unsupported.
    // Read once: std::call_once makes a concurrent first caller wait until the facts are complete.
    const SubgroupFacts& subgroup_facts() {
        std::call_once(subgroups_once, [this] { read_subgroup_facts(); });
        return subgroups;
    }
    void read_subgroup_facts() {
        const auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            info.get_instance_proc
                ? info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties2")
                : nullptr);
        if (!properties2 || !info.physical) return;
        VkPhysicalDeviceSubgroupSizeControlProperties size_control{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
        VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                                                   &size_control};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &subgroup};
        properties2(info.physical, &properties);
        // Every group the wave intrinsics map to, because D3D12 promises them all behind the one bool.
        constexpr VkSubgroupFeatureFlags kD3D12WaveOps =
            VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        subgroups.wave_ops = (subgroup.supportedOperations & kD3D12WaveOps) == kD3D12WaveOps;
        subgroups.lane_min = size_control.minSubgroupSize ? size_control.minSubgroupSize : subgroup.subgroupSize;
        subgroups.lane_max = size_control.maxSubgroupSize ? size_control.maxSubgroupSize : subgroups.lane_min;
        if (subgroups.lane_max < subgroups.lane_min) subgroups.lane_max = subgroups.lane_min;
        // D3D-121: Intel's D3D12 driver answers a fixed 16..16 on its older integrated GPUs, where Vulkan reports
        // the compiler's whole 8..32 choice. Measured on Xe-LP: UHD 770 (32.0.101.6129), Raptor Lake-S Mobile
        // (101.7092) and Tiger Lake 0x9a78 (101.7088). Discrete Arc is not measured yet (TEST-57), so it keeps the
        // Vulkan range. D3D-280: from Xe-LPG on the driver answers what Vulkan reports (Meteor Lake 0x7d55,
        // 32.0.101.6127: 8..32 on both sides), so there is no fixed answer to mirror and those lines keep the
        // Vulkan range too.
        constexpr uint32_t kIntelVendorId = 0x8086;
        constexpr UINT kIntelD3D12Lanes = 16;
        const uint32_t intel_device_id = properties.properties.deviceID;
        // The Xe-core integrated lines from Xe-LPG on. Device IDs are not generation-ordered (Tiger Lake's 0x9a78
        // sorts above Meteor Lake's), so the ranges are listed out, not compared as a cutoff.
        const bool intel_xe_lpg_or_later =
            (intel_device_id >= 0x7d40 && intel_device_id <= 0x7dc5) ||  // Meteor Lake, Arrow Lake
            (intel_device_id >= 0x64a0 && intel_device_id <= 0x64b6);    // Lunar Lake
        if (properties.properties.vendorID == kIntelVendorId &&
            properties.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU && !intel_xe_lpg_or_later &&
            subgroups.lane_min <= kIntelD3D12Lanes && kIntelD3D12Lanes <= subgroups.lane_max)
            subgroups.lane_min = subgroups.lane_max = kIntelD3D12Lanes;
    }

    // The device's mesh-shader limits (output vertices and primitives, workgroup size), for mesh PSO creation.
    const VkPhysicalDeviceMeshShaderPropertiesEXT& mesh_limits() {
        std::lock_guard lock(mesh_properties_mutex);
        if (mesh_properties_read) return mesh_properties;
        mesh_properties_read = true;
        const auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            info.get_instance_proc ? info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties2") : nullptr);
        if (!properties2 || !info.physical || !info.mesh_shader) return mesh_properties;
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &mesh_properties};
        properties2(info.physical, &properties);
        mesh_properties.pNext = nullptr;
        return mesh_properties;
    }

    // Integer sampled images need not support multisampling. Pick a supported count for the
    // zero image in the corresponding set-0 bindings; one means that class is unavailable.
    VkSampleCountFlagBits ms_fallback_samples(VkFormat format) const {
        VkImageFormatProperties props{};
        constexpr VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (image_format_properties(info.physical, format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                                    usage, 0, &props) == VK_SUCCESS) {
            for (UINT count = D3D12_MAX_MULTISAMPLE_SAMPLE_COUNT; count > 1; count >>= 1)
                if (props.sampleCounts & count) return VkSampleCountFlagBits(count);
        }
        return VK_SAMPLE_COUNT_1_BIT;
    }

    // The format a texture description is created with, D24S8 and R9G9B9E5 UAV fallbacks included.
    Format texture_format(const D3D12_RESOURCE_DESC& desc) const {
        if (!xr_bias_compatible(desc)) return {};
        if (desc.Format == DXGI_FORMAT_A8_UNORM) {
            // The console title makes A8_UNORM textures the PC runtime would refuse (the retail executable's RVA
            // 0x34413f asks for one and stops when the size is refused). They are stored as R8_UNORM like the 2D
            // shader-resource ones; a depth-stencil or multisampled one is still refused.
            if (desc.SampleDesc.Count != 1 || (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) return {};
            if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
                (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)))
                log_once("A8_UNORM beyond a 2D shader resource is stored as R8_UNORM; a render target or UAV write "
                         "of alpha lands in R only where the view swizzles; resource flags",
                         int(desc.Flags));
        }
        if (desc.Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP) {
            if ((desc.SampleDesc.Count != 1 && (!(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) ||
                                               (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))) ||
                (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)))
                return {};
            if ((desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) &&
                (!color_attachment_usable(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) ||
                 ((desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) &&
                  !storage_usable(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32)))) {
                // The Series S title makes a 1920x1080 R9G9B9E5 render target with unordered access (RVA 0x34413f,
                // then 0xabfdda); NVIDIA has no E5B9G9R9 attachment or storage, and a refused size stops the title
                // (int3 0x344196, then the null texture read at 0x1647238). It is made as the UAV emulation's
                // R32_UINT image: compute writes and sampling work. PROJECTL6_E5_RENDER_TARGET (default on): its
                // render-target views are R32_UINT views and the draws into them pack RGB9E5 in the pixel shader
                // (vk/spirv/e5_target_fragment.h); off, the views are null and those draws are lost (CreateRenderTargetView).
                if (desc.SampleDesc.Count != 1 || !r9g9b9e5_uav_emulated) return {};
                log_once(pl6_e5_render_target()
                             ? "R9G9B9E5_SHAREDEXP render target without E5B9G9R9 attachments: stored as mutable "
                               "R32_UINT, draws pack RGB9E5 into it (PROJECTL6_E5_RENDER_TARGET); flags"
                             : "R9G9B9E5_SHAREDEXP render target without E5B9G9R9 attachments: stored as mutable "
                               "R32_UINT, its render-target views are null; flags",
                         int(desc.Flags));
                return {VK_FORMAT_R32_UINT, VK_IMAGE_ASPECT_COLOR_BIT, false, false, false, true};
            }
            if ((desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) && r9g9b9e5_uav_emulated) {
                log_once("R9G9B9E5_SHAREDEXP UAV unavailable natively, using mutable R32_UINT; format", desc.Format);
                return {VK_FORMAT_R32_UINT, VK_IMAGE_ASPECT_COLOR_BIT, false, false, false, true};
            }
        }
        if (rgb96_refused(desc)) {
            if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
                log_once("96-bit (R32G32B32) render targets not supported; format", desc.Format);
            return {};
        }
        // The host runtime refuses typed B8G8R8X8 with unordered access (its typeless family is accepted): the
        // BGRA8 image could take storage writes, but D3D12 has no typed UAV for these formats.
        if (alpha_unused(desc.Format) && desc.Format != DXGI_FORMAT_B8G8R8X8_TYPELESS &&
            (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
            log_once("B8G8R8X8 textures cannot allow unordered access; format", desc.Format);
            return {};
        }
        Format format = texture_storage_format(desc.Format, desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        if (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D && (format.aspects & VK_IMAGE_ASPECT_DEPTH_BIT))
            return {};
        format.d24 = format.format == VK_FORMAT_D24_UNORM_S8_UINT;  // native or not: clears are quantised
        if (format.format == VK_FORMAT_D24_UNORM_S8_UINT && !depth_usable(format.format)) {
            log_once("D24_UNORM_S8_UINT unavailable, using D32_SFLOAT_S8_UINT; format", desc.Format);
            format.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
            format.d24_as_float = true;
        }
        // No 4444 format is a colour attachment on some devices (NVIDIA): a B4G4R4A4 render target is stored as
        // RGBA8 (GPU-only bytes; its views and pipelines take RGBA8 too, rgba4_view_format).
        if (format.format == VK_FORMAT_A4R4G4B4_UNORM_PACK16 && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) &&
            !color_attachment_usable(format.format)) {
            log_once("B4G4R4A4 render targets unavailable, stored as R8G8B8A8_UNORM; format", desc.Format);
            format.format = VK_FORMAT_R8G8B8A8_UNORM;
        }
        // PROJECTL6_DEPTH_UAV (PROJECTL6_DEPTH_UAV_D16=0: D32_SFLOAT_S8_UINT as before): the fmt118 texture compute writes the
        // variant mask into is D16_UNORM without stencil. Exactness of the Z-EQUAL test: compute stores k/65535
        // through the R16_UNORM shadow (stored as round(v * 65535) = k), the copy moves the 16-bit words unchanged
        // (D16_UNORM <-> R16_UNORM is a same-family copy), and the rasterizer converts the VS's z = k/65535 to
        // D16 by the same round(z * 65535) = k, whatever the last bit of the float: both sides hold the integer k.
        // With D32_SFLOAT the stored float (the compute shader's) and the VS's float must match bit for bit, which
        // two separately compiled divisions do not promise. The lighting draws keep the stencil test off
        // ("stencil0" in the frame dump), so the missing stencil plane changes no test; stencil-plane views and
        // UAVs share the R8_UINT shadow.
        if (format.format == VK_FORMAT_D16_UNORM_S8_UINT && int(desc.Format) == 118 &&
            depth_uav_creating.load(std::memory_order_relaxed) == GetCurrentThreadId() &&
            depth_usable(VK_FORMAT_D16_UNORM)) {
            static const bool d16 = [] {
                char v[4] = {};
                return !(pl6_env::GetA("PROJECTL6_DEPTH_UAV_D16", v, sizeof v) && v[0] == '0');
            }();
            if (d16) {
                log_once("PROJECTL6_DEPTH_UAV: a compute-written depth-stencil texture is stored as D16_UNORM (exact Z-EQUAL "
                         "against its R16_UNORM shadow; no stencil plane); format",
                         desc.Format);
                format.format = VK_FORMAT_D16_UNORM;
                format.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
                return format;
            }
        }
        if (format.format == VK_FORMAT_D16_UNORM_S8_UINT && !depth_usable(format.format)) {
            log_once("D16_UNORM_S8_UINT unavailable, using D32_SFLOAT_S8_UINT; format", desc.Format);
            format.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
        }
        return format;
    }

    // The memory an image made from `create` needs, or false if the device can't make that image.
    bool memory_requirements(const VkImageCreateInfo& create, VkMemoryRequirements& out) const {
        if (FAILED(check_image_support(create))) return false;
        if (image_requirements) {
            VkDeviceImageMemoryRequirements query{VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS};
            query.pCreateInfo = &create;
            VkMemoryRequirements2 result{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
            image_requirements(info.device, &query, &result);
            out = result.memoryRequirements;
            return true;
        }
        auto& vk = context->vk;  // without the query, a throwaway image
        VkImage image = VK_NULL_HANDLE;
        VkImageCreateInfo shared = create;
        share(shared);
        if (vk.vkCreateImage(info.device, &shared, nullptr, &image) != VK_SUCCESS) return false;
        vk.vkGetImageMemoryRequirements(info.device, image, &out);
        vk.vkDestroyImage(info.device, image, nullptr);
        return true;
    }

    // Set 0 of the translated shaders (vulkan_bindless.h, docs section 3.4) and what has been put in it. A shader
    // finds a T# or S# by its bytes (the descriptor hash table), so one entry serves every heap slot that holds
    // those bytes: a copied descriptor needs nothing more. An image's entries live until its texture is
    // destroyed, samplers until the device is.
    struct ImageEntry {
        pl6::ImageDimension dimension;
        std::uint32_t index;
        VkImageView sampled;
        VkImageView storage;  // the same range without a component mapping, for the storage bindings; or null
        std::uint64_t address;
        VkImage image = VK_NULL_HANDLE;  // whose view this is (PROJECTL6_TEXTURE_REPLACE: forget_image_of)
    };
    std::unique_ptr<pl6::BindlessSet> bindless;
    std::mutex descriptor_mutex;  // the set and the containers below
    // vkDeviceWaitIdle calls made for the bindless set (none, unless PROJECTL6_BINDLESS_IDLE_WAIT restores the old wait).
    std::atomic<std::uint64_t> bindless_idle_waits{0};
    bool bindless_legacy_idle = false;
    std::atomic<bool> bindless_cap_logged{false};
    std::atomic<bool> bindless_oom_logged{false};        // a flush that could not allocate a new generation
    std::atomic<bool> bindless_oom_fatal_logged{false};  // ... nor rewrite the current one in place
    std::map<pl6::DescriptorKey, ImageEntry> image_entries;
    std::multimap<std::uint64_t, pl6::DescriptorKey> image_keys;  // by the texture's address
    std::vector<ImageEntry> replaced_images;  // kept until their texture goes: work in flight may still use them
    std::map<pl6::DescriptorKey, VkSampler> sampler_entries;
    struct CustomBorderColor {
        bool is_int = false;
        VkClearColorValue value{};
        bool operator==(const CustomBorderColor& o) const {
            return is_int == o.is_int && std::memcmp(&value, &o.value, sizeof(value)) == 0;
        }
    };
    std::vector<CustomBorderColor> border_color_table;

    std::uint32_t register_border_color(bool is_int, const void* components) {
        std::lock_guard lock(descriptor_mutex);
        CustomBorderColor entry{};
        entry.is_int = is_int;
        std::memcpy(&entry.value, components, sizeof(entry.value));
        for (std::size_t i = 0; i < border_color_table.size(); ++i) {
            if (border_color_table[i] == entry) return std::uint32_t(i);
        }
        if (border_color_table.size() >= 4000) {
            log_once("custom sampler border colour table is full (4000 entries); clamping index",
                     int(border_color_table.size()));
            return 3999;
        }
        const std::uint32_t idx = std::uint32_t(border_color_table.size());
        border_color_table.push_back(entry);
        return idx;
    }
    // A T# names a texture by an address of its own: above 4 GiB, which the GPU address arena for buffers (docs
    // section 3.3) stays below, and 256 bytes apart (the T# keeps addresses in 256-byte units). Nothing
    // dereferences it.
    std::atomic<std::uint64_t> next_image_address{std::uint64_t(1) << 32};

    // 0 float, 1 unsigned integer, 2 signed integer: which of the three storage-image arrays a view belongs in.
    static int numeric_class(VkFormat format) {
        switch (format) {
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_A2B10G10R10_UINT_PACK32: return 1;
        case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32B32A32_SINT: return 2;
        default: return 0;
        }
    }

    void release(const ImageEntry& entry) {  // descriptor_mutex held
        const std::uint64_t slot_handle =
            (static_cast<std::uint64_t>(entry.dimension) << 32) | static_cast<std::uint64_t>(entry.index);
        context->defer_destroy(pl6::DeferredDeletionQueue::Kind::bindless_slot, slot_handle);
        count_entry_locked(entry, false);  // PROJECTL6_DESTROYED: the entry leaves; its views stay live until their flush
        // PROJECTL6_BINDLESS_VIEW_AFTER_FLUSH (default on; =0 the views go with the slot, as before): the slot's release
        // (remove_image, when the deletion queue reaches it) only queues the fallback descriptor; it reaches set 0 at
        // the next bindless flush. Destroying the views in the same drain left set 0 naming destroyed views until
        // then, and a probe of a stale key on another queue (whose table copy the in-place vkCmdUpdateBuffer of
        // the erase does not order) could reach one (K2 gap B). Now the views wait in slot_views until the slot is
        // released, then in views_after_flush until a flush has written the fallback, and are destroyed after that
        // flush's submission and everything before it (defer_destroy from inside the flush's ExecuteCommandLists).
        // The image (and its memory) waits for its views (release_image_after_views): a view names the image's
        // memory, so the descriptor would name freed memory just the same.
        if (view_after_flush()) {
            auto& views = slot_views[slot_handle];
            for (const VkImageView view : {entry.sampled, entry.storage}) {
                if (!view) continue;
                views.push_back({view, entry.image});
                if (entry.image) ++image_views_waiting[entry.image];
            }
            return;
        }
        for (const VkImageView view : {entry.sampled, entry.storage}) {
            if (!view) continue;
            live_views.erase(view);
            file_destroy_reason(reinterpret_cast<std::uint64_t>(view), {DestroyReason::view_released});
        }
        context->defer_destroy(pl6::DeferredDeletionQueue::Kind::image_view, entry.sampled);
        if (entry.storage) context->defer_destroy(pl6::DeferredDeletionQueue::Kind::image_view, entry.storage);
    }
    static bool view_after_flush() {
        static const bool on = pl6_on("PROJECTL6_BINDLESS_VIEW_AFTER_FLUSH");
        return on;
    }
    // PROJECTL6_BINDLESS_VIEW_AFTER_FLUSH (descriptor_mutex): the views of released slots, by slot handle; those whose
    // slot is released and whose fallback descriptor waits for the next flush; per image, how many of its views
    // still wait, and the images (with their memory) whose resource went while some did.
    struct SlotView {
        VkImageView view;
        VkImage image;
    };
    std::unordered_map<std::uint64_t, std::vector<SlotView>> slot_views;
    std::vector<SlotView> views_after_flush;
    std::unordered_map<VkImage, std::uint32_t> image_views_waiting;
    std::unordered_map<VkImage, VkDeviceMemory> images_waiting;
    // PROJECTL6_DESTROYED / PROJECTL6_BINDLESS_STALE (descriptor_mutex): per image, how many set-0 entries (T#s) name a view of
    // it now (bind_image .. release), and the views set 0 names now (bind_image .. the flush that writes their
    // fallback, or release without PROJECTL6_BINDLESS_VIEW_AFTER_FLUSH).
    std::unordered_map<VkImage, std::uint32_t> image_entry_count;
    std::unordered_set<VkImageView> live_views;
    void count_entry_locked(const ImageEntry& entry, bool add) {
        if (entry.image) {
            if (add) ++image_entry_count[entry.image];
            else if (const auto it = image_entry_count.find(entry.image); it != image_entry_count.end() && !--it->second)
                image_entry_count.erase(it);
        }
        for (const VkImageView view : {entry.sampled, entry.storage})
            if (view && add) live_views.insert(view);
    }
    // How many set-0 references `handle` (an image or a view) has now. descriptor_mutex held.
    std::uint32_t bindless_refs_locked(pl6::DeferredDeletionQueue::Kind kind, std::uint64_t handle) const {
        using K = pl6::DeferredDeletionQueue::Kind;
        if (kind == K::image_view) return live_views.count(reinterpret_cast<VkImageView>(handle)) ? 1u : 0u;
        if (kind != K::image && kind != K::sparse_resource) return 0;
        const auto image = reinterpret_cast<VkImage>(handle);
        std::uint32_t n = 0;
        if (const auto it = image_entry_count.find(image); it != image_entry_count.end()) n += it->second;
        if (const auto it = image_views_waiting.find(image); it != image_views_waiting.end()) n += it->second;
        return n;
    }

    // PROJECTL6_DESTROYED (default on with PROJECTL6_VA_HISTORY; =0 off): the last 65536 objects the runtime destroyed (reaper:
    // image views, images, sparse resources, buffers, memory; staging retire), with the device range their last bind
    // reported, what they were and why they went, and how many set-0 references they still had (PROJECTL6_BINDLESS_STALE).
    // The device-fault report names the entries whose range holds a faulting address. Record only: nothing is kept.
    enum class DestroyReason : std::uint8_t {
        deferred,           // the reaper, no path filed a reason
        resource_released,  // ~Resource: the title or the slot-133 registry dropped its last reference
        view_after_flush,   // a set-0 view whose fallback a flush wrote (PROJECTL6_BINDLESS_VIEW_AFTER_FLUSH)
        view_released,      // a set-0 view released with its slot (PROJECTL6_BINDLESS_VIEW_AFTER_FLUSH=0)
        sparse_resource,    // a reserved (sparse) resource's image or buffer
        staging_retire,     // a staging copy's buffer and memory after its fence
        linger_budget,      // PROJECTL6_TEXTURE_LINGER: a released texture kept, freed by the budget (the oldest)
        linger_reuse,       // PROJECTL6_TEXTURE_LINGER: kept, freed when the title placed a resource over its range
        linger_pages_gone,  // PROJECTL6_TEXTURE_LINGER: kept, freed when the title unmapped its pages
    };
    static const char* destroy_reason_name(DestroyReason r) {
        switch (r) {
        case DestroyReason::resource_released: return "resource released (last reference: title or slot-133 registry)";
        case DestroyReason::view_after_flush: return "set-0 view after its fallback flush";
        case DestroyReason::view_released: return "set-0 view released with its slot";
        case DestroyReason::sparse_resource: return "sparse resource";
        case DestroyReason::staging_retire: return "staging copy retired";
        case DestroyReason::linger_budget:
            return "resource released, kept by PROJECTL6_TEXTURE_LINGER, freed by its budget (PROJECTL6_TEXTURE_LINGER_MB)";
        case DestroyReason::linger_reuse:
            return "resource released, kept by PROJECTL6_TEXTURE_LINGER, freed when the title placed a resource over its range";
        case DestroyReason::linger_pages_gone:
            return "resource released, kept by PROJECTL6_TEXTURE_LINGER, freed when the title unmapped its pages";
        default: return "deferred destroy (no reason filed)";
        }
    }
    struct DestroyInfo {
        DestroyReason reason = DestroyReason::deferred;
        std::uint32_t width = 0, height = 0, depth = 0, format = 0, mips = 0;
    };
    struct Destroyed {
        ULONGLONG tick = 0;
        std::uint64_t handle = 0, base = 0, size = 0;
        DestroyInfo info;
        std::uint32_t refs = 0;  // set-0 references at the destroy
        std::uint8_t kind = 0;
        std::uint8_t kept = 0;  // PROJECTL6_BINDLESS_SAFE kept it at that moment (not destroyed then)
    };
    static constexpr std::size_t kDestroyed = std::size_t(1) << 16;  // run 187: 138115 destroys, 8192 spanned seconds
    struct DestroyedRing {
        std::mutex mutex;  // leaf
        std::vector<Destroyed> ring = std::vector<Destroyed>(kDestroyed);
        std::uint64_t count = 0;
        std::unordered_map<std::uint64_t, DestroyInfo> pending;  // handle -> why, filed before the reaper gets it
        std::uint64_t stale = 0, stale_by[6] = {}, stale_reported = 0;
        ULONGLONG stale_line_at = 0, started = 0;
    } destroyed;
    static bool destroyed_on() {
        static const bool on = pl6_on("PROJECTL6_DESTROYED");
        return on;
    }
    void file_destroy_reason(std::uint64_t handle, const DestroyInfo& why) {
        if (!handle || !destroyed_on()) return;
        std::lock_guard lock(destroyed.mutex);
        destroyed.pending[handle] = why;
    }
    static const char* destroyed_kind_name(std::uint8_t kind) {
        using K = pl6::DeferredDeletionQueue::Kind;
        switch (K(kind)) {
        case K::image_view: return "VkImageView";
        case K::image: return "VkImage";
        case K::sparse_resource: return "sparse VkImage/VkBuffer";
        case K::buffer: return "VkBuffer";
        case K::device_memory: return "VkDeviceMemory";
        default: return "object";
        }
    }
    // `refs`: set-0 references now (~0u: not looked up). Any thread; takes destroyed.mutex only.
    void record_destroy(pl6::DeferredDeletionQueue::Kind kind, std::uint64_t handle, std::uint32_t refs,
                        bool kept = false) {
        if (!handle || !destroyed_on()) return;
        Destroyed d;
        d.tick = GetTickCount64();
        d.handle = handle;
        d.kind = std::uint8_t(kind);
        d.refs = refs == ~0u ? 0 : refs;
        d.kept = kept ? 1 : 0;
        pl6_range_of(handle, d.base, d.size);
        std::lock_guard lock(destroyed.mutex);
        if (!destroyed.started) destroyed.started = d.tick;
        if (const auto it = destroyed.pending.find(handle); it != destroyed.pending.end()) {
            d.info = it->second;
            if (!kept) destroyed.pending.erase(it);  // a kept object's final destroy names the reason again
        }
        destroyed.ring[std::size_t(destroyed.count++ % kDestroyed)] = d;
        if (refs == ~0u || !refs) return;
        // PROJECTL6_BINDLESS_STALE: an object set 0 still names went.
        const std::uint64_t n = ++destroyed.stale;
        ++destroyed.stale_by[std::min<std::size_t>(std::size_t(d.info.reason), 5)];
        if (n <= 16 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_BINDLESS_STALE #%llu: %s 0x%llx (device 0x%llx + 0x%llx, %ux%ux%u "
                         "format %u, %u mips) %s by %s while %u set-0 reference(s) still name it\n",
                         static_cast<unsigned long long>(n), destroyed_kind_name(d.kind),
                         static_cast<unsigned long long>(handle), static_cast<unsigned long long>(d.base),
                         static_cast<unsigned long long>(d.size), d.info.width, d.info.height, d.info.depth,
                         d.info.format, d.info.mips,
                         kept ? "released (KEPT by PROJECTL6_BINDLESS_SAFE until set 0 lets go)" : "destroyed",
                         destroy_reason_name(d.info.reason), refs);
        if (d.tick - destroyed.stale_line_at >= 10000 && destroyed.stale != destroyed.stale_reported) {
            destroyed.stale_line_at = d.tick;
            destroyed.stale_reported = destroyed.stale;
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_BINDLESS_STALE over %.1f s: %llu destroys of objects still named "
                         "by set 0 (by reason: deferred %llu, resource released %llu, view after flush %llu, view "
                         "released %llu, sparse %llu, staging %llu)\n", double(d.tick - destroyed.started) / 1000.0,
                         static_cast<unsigned long long>(destroyed.stale),
                         static_cast<unsigned long long>(destroyed.stale_by[0]),
                         static_cast<unsigned long long>(destroyed.stale_by[1]),
                         static_cast<unsigned long long>(destroyed.stale_by[2]),
                         static_cast<unsigned long long>(destroyed.stale_by[3]),
                         static_cast<unsigned long long>(destroyed.stale_by[4]),
                         static_cast<unsigned long long>(destroyed.stale_by[5]));
        }
    }
    // The reaper's note (DeferredDeletionQueue::set_destroy_note): no queue lock held, so descriptor_mutex may be
    // taken (the bindless release callback of the same drain takes it too).
    static int destroy_note_thunk(void* user, pl6::DeferredDeletionQueue::Kind kind, std::uint64_t handle,
                                  std::uint64_t& retry_ticket, bool everything) {
        auto* self = static_cast<DeviceState*>(user);
        using K = pl6::DeferredDeletionQueue::Kind;
        const bool safe = bindless_safe() && !everything && self->context;
        if (!destroyed_on() && !safe) return 0;
        // The image whose set-0 references decide (a sparse resource's own image).
        std::uint64_t image = kind == K::image ? handle : 0;
        const pl6::SparseResource* sparse = nullptr;
        if (kind == K::sparse_resource) {
            const auto* holder = reinterpret_cast<const std::shared_ptr<pl6::SparseResource>*>(handle);
            sparse = holder && *holder ? holder->get() : nullptr;
            if (sparse) image = reinterpret_cast<std::uint64_t>(sparse->image);
        }
        std::uint32_t refs = ~0u;
        if (kind == K::image_view || image) {
            std::lock_guard lock(self->descriptor_mutex);
            refs = self->bindless_refs_locked(kind == K::image_view ? K::image_view : K::image,
                                              kind == K::image_view ? handle : image);
        }
        int verdict = 0;
        bool first_keep = false;
        if (safe) verdict = self->safe_verdict(kind, handle, image, refs, sparse, retry_ticket, first_keep);
        // PROJECTL6_BINDLESS_STALE hears of a kept object once, at its first keep (the ring marks it kept, not destroyed).
        if ((verdict == 1 && first_keep) || (verdict == 2 && kind == K::image_view))
            self->record_destroy(sparse ? K::sparse_resource : kind, image ? image : handle, refs, true);
        if (verdict == 0 || verdict == 2) {
            if (sparse) {
                if (sparse->image) self->record_destroy(K::sparse_resource, image, verdict == 2 ? 0 : refs);
                if (sparse->buffer) self->record_destroy(K::buffer, reinterpret_cast<std::uint64_t>(sparse->buffer), 0);
            } else if (verdict == 0) {
                self->record_destroy(kind, handle, refs);
            }
        }
        return verdict;
    }

    // PROJECTL6_BINDLESS_SAFE (default off; =1 on. Off: objects go when their ticket completes, as before): an image (or a sparse
    // resource's image) that set 0 still names when the reaper reaches it stays, put back on the deletion queue, until
    // no set-0 entry or unflushed view names it; then it waits once more for the ticket after the latest submission
    // (the flush that wrote the fallback, and every submission that could have read the old slot, are at or below
    // it), and goes. Its memory waits for it. A view set 0 still names is left to the path that will destroy it after
    // its fallback flush (no double destroy). release_image_after_views forgets the T# entries still naming an image
    // whose resource went (they would otherwise never be released), so its views reach their fallback flush.
    // PROJECTL6_BINDLESS_SAFE_MAX_MB (default 1024): above that much held, an image is repointed (its entries forgotten) and
    // released after one more ticket instead (logged once).
    static bool bindless_safe() {
        // Default OFF since run 187 (0 PROJECTL6_BINDLESS_STALE: no evidence set 0 read a destroyed image); =1 on.
        static const bool on = [] {
            char v[4] = {};
            return pl6_env::GetA("PROJECTL6_BINDLESS_SAFE", v, sizeof v) && v[0] == '1';
        }();
        return on;
    }
    static std::uint64_t bindless_safe_cap() {
        static const std::uint64_t cap = [] {
            char v[16] = {};
            std::uint64_t mb = 1024;
            if (pl6_env::GetA("PROJECTL6_BINDLESS_SAFE_MAX_MB", v, sizeof v)) mb = std::strtoull(v, nullptr, 10);
            return std::max<std::uint64_t>(mb, 16) << 20;
        }();
        return cap;
    }
    struct SafeKept {
        std::uint64_t bytes = 0;
        bool last_wait = false;  // unreferenced now: one more ticket, then it goes
    };
    struct SafeState {
        std::mutex mutex;  // leaf
        std::unordered_map<std::uint64_t, SafeKept> kept;               // deletion-queue handle -> state
        std::unordered_map<std::uint64_t, std::uint64_t> image_memory;  // image -> its own memory
        std::unordered_map<std::uint64_t, std::uint64_t> memory_image;  // memory -> its image
        std::uint64_t held = 0, peak = 0, kept_total = 0, released_after = 0, views_left = 0, memory_waits = 0;
        std::uint64_t cap_fallbacks = 0, repaired_images = 0, repaired_entries = 0;
        ULONGLONG started = 0, line_at = 0;
        std::uint64_t line_sum = 0;
    } safe_state;
    int safe_verdict(pl6::DeferredDeletionQueue::Kind kind, std::uint64_t handle, std::uint64_t image,
                     std::uint32_t refs, const pl6::SparseResource* sparse, std::uint64_t& retry_ticket,
                     bool& first_keep) {
        first_keep = false;
        using K = pl6::DeferredDeletionQueue::Kind;
        const std::uint64_t next = context->submitted_retire_ticket() + 1;
        SafeState& s = safe_state;
        if (kind == K::image_view) {
            if (refs == ~0u || !refs) return 0;
            std::lock_guard lock(s.mutex);
            ++s.views_left;
            safe_line_locked();
            return 2;
        }
        if (kind == K::device_memory) {
            std::lock_guard lock(s.mutex);
            if (!s.memory_image.count(handle)) return 0;
            ++s.memory_waits;
            retry_ticket = next;
            return 1;  // its image has not gone yet
        }
        if (kind != K::image && kind != K::sparse_resource) return 0;
        const bool referenced = refs != ~0u && refs > 0;
        std::uint64_t bytes = 0;
        if (referenced) {
            if (sparse) {
                bytes = sparse->tile_count * pl6::tile_size_in_bytes;
            } else if (image) {
                VkMemoryRequirements req{};
                context->vk.vkGetImageMemoryRequirements(info.device, reinterpret_cast<VkImage>(image), &req);
                bytes = req.size;
            }
        }
        bool repoint = false;
        int verdict = 0;
        {
            std::lock_guard lock(s.mutex);
            if (!s.started) s.started = GetTickCount64();
            auto it = s.kept.find(handle);
            if (referenced) {
                if (it == s.kept.end()) {
                    if (s.held + bytes > bindless_safe_cap()) {
                        // Over the cap: the fallback goes into its slots now; the image waits one more ticket only.
                        if (!s.cap_fallbacks++)
                            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_BINDLESS_SAFE: %.1f MiB held already (cap %llu MiB, "
                                         "PROJECTL6_BINDLESS_SAFE_MAX_MB): an image set 0 still names is repointed to the "
                                         "fallback and released after one more ticket (later ones counted)\n",
                                         double(s.held) / 1048576.0,
                                         static_cast<unsigned long long>(bindless_safe_cap() >> 20));
                        s.kept[handle] = {0, true};
                        repoint = true;
                        first_keep = true;
                    } else {
                        first_keep = true;
                        s.kept[handle] = {bytes, false};
                        s.held += bytes;
                        s.peak = std::max(s.peak, s.held);
                        ++s.kept_total;
                    }
                } else if (it->second.last_wait && !it->second.bytes) {
                    // Repointed at the cap one ticket ago: it goes now, named or not (the bounded fallback).
                    s.kept.erase(it);
                    it = s.kept.end();
                    verdict = -1;
                } else {
                    it->second.last_wait = false;  // named again (a T# filed anew): wait for that one too
                }
                if (verdict != -1) {
                    retry_ticket = next;
                    verdict = 1;
                } else {
                    verdict = 0;
                }
            } else if (it != s.kept.end()) {
                if (!it->second.last_wait) {
                    it->second.last_wait = true;  // the flush that dropped its last reference is at or below `next`
                    retry_ticket = next;
                    verdict = 1;
                } else {
                    s.held -= std::min(s.held, it->second.bytes);
                    s.kept.erase(it);
                    ++s.released_after;
                    verdict = 0;
                }
            }
            if (verdict == 0 && image) {
                if (const auto m = s.image_memory.find(image); m != s.image_memory.end()) {
                    s.memory_image.erase(m->second);
                    s.image_memory.erase(m);
                }
            }
            safe_line_locked();
        }
        if (repoint && image) {
            std::lock_guard lock(descriptor_mutex);
            forget_entries_of_image_locked(reinterpret_cast<VkImage>(image));
        }
        return verdict;
    }
    // safe_state.mutex held: the summary, at most every 10 s, when something changed.
    void safe_line_locked() {
        SafeState& s = safe_state;
        const std::uint64_t sum = s.kept_total + s.views_left + s.cap_fallbacks + s.repaired_images + s.memory_waits;
        const ULONGLONG now = GetTickCount64();
        if (sum == s.line_sum || now - s.line_at < 10000) return;
        s.line_at = now;
        s.line_sum = sum;
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_BINDLESS_SAFE over %.1f s: %llu objects kept for set 0 (%zu now, %.1f "
                     "MiB held, peak %.1f MiB), %llu released after their last reference, %llu memory waits, %llu views "
                     "left to their flush, %llu images repaired at release (%llu T# entries forgotten), %llu cap "
                     "fallbacks (repointed)\n", double(now - (s.started ? s.started : now)) / 1000.0,
                     static_cast<unsigned long long>(s.kept_total), s.kept.size(), double(s.held) / 1048576.0,
                     double(s.peak) / 1048576.0, static_cast<unsigned long long>(s.released_after),
                     static_cast<unsigned long long>(s.memory_waits), static_cast<unsigned long long>(s.views_left),
                     static_cast<unsigned long long>(s.repaired_images),
                     static_cast<unsigned long long>(s.repaired_entries),
                     static_cast<unsigned long long>(s.cap_fallbacks));
    }
    // PROJECTL6_BINDLESS_SAFE, descriptor_mutex held: the resource of `image` went while T# entries still name it (they were
    // filed under an address its ~Resource does not forget): they leave set 0 now, so its views reach their fallback
    // flush and the image waits for them (image_views_waiting) instead of going with set 0 naming it.
    void repair_entries_locked(VkImage image) {
        if (!bindless_safe() || !image) return;
        const auto count = image_entry_count.find(image);
        if (count == image_entry_count.end() || !count->second) return;
        const std::uint32_t named = count->second;
        const std::uint32_t forgotten = forget_entries_of_image_locked(image);
        std::lock_guard lock(safe_state.mutex);
        const std::uint64_t n = ++safe_state.repaired_images;
        safe_state.repaired_entries += forgotten;
        if (n <= 16 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_BINDLESS_SAFE #%llu: VkImage 0x%llx's resource went while %u T# "
                         "entr%s still named it: %u forgotten (fallback at the next flush; the image waits for its "
                         "views)\n", static_cast<unsigned long long>(n),
                         static_cast<unsigned long long>(reinterpret_cast<std::uint64_t>(image)), named,
                         named == 1 ? "y" : "ies", forgotten);
        safe_line_locked();
    }
    // descriptor_mutex held: every T# entry (and replaced entry) that names a view of `image` leaves set 0 through
    // release() (its slot to the fallback, its views after the flush). Returns how many.
    std::uint32_t forget_entries_of_image_locked(VkImage image) {
        if (!bindless || !image) return 0;
        std::uint32_t n = 0;
        for (auto it = image_entries.begin(); it != image_entries.end();) {
            if (it->second.image != image) {
                ++it;
                continue;
            }
            const auto [first, last] = image_keys.equal_range(it->second.address);
            for (auto k = first; k != last; ++k)
                if (k->second == it->first) {
                    image_keys.erase(k);
                    break;
                }
            bindless->erase_key(it->first);
            release(it->second);
            it = image_entries.erase(it);
            ++n;
        }
        std::erase_if(replaced_images, [&](const ImageEntry& entry) {
            if (entry.image != image) return false;
            release(entry);
            ++n;
            return true;
        });
        return n;
    }
    // Fault report: the destroyed objects whose range held `at` (newest first, at most 6), with their set-0
    // references now.
    void report_destroyed(std::uint64_t at) {
        if (!destroyed_on()) return;
        std::vector<Destroyed> hits;
        std::uint64_t count = 0;
        {
            std::unique_lock lock(destroyed.mutex, std::try_to_lock);
            for (int i = 0; i < 200 && !lock.owns_lock(); ++i) {
                Sleep(10);
                (void)lock.try_lock();
            }
            if (!lock.owns_lock()) {
                std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_DESTROYED: the ring's lock was not free for 2 s\n");
                return;
            }
            count = destroyed.count;
            const std::uint64_t kept = std::min<std::uint64_t>(count, kDestroyed);
            for (std::uint64_t k = 0; k < kept && hits.size() < 6; ++k) {
                const Destroyed& d = destroyed.ring[std::size_t((count - 1 - k) % kDestroyed)];
                if (d.size && at >= d.base && at - d.base < d.size) hits.push_back(d);
            }
        }
        const ULONGLONG now = GetTickCount64();
        if (hits.empty()) {
            std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_DESTROYED: 0x%llx is inside none of the last %llu objects the "
                         "runtime destroyed (%llu in all)\n", static_cast<unsigned long long>(at),
                         static_cast<unsigned long long>(std::min<std::uint64_t>(count, kDestroyed)),
                         static_cast<unsigned long long>(count));
            return;
        }
        std::unique_lock dlock(descriptor_mutex, std::try_to_lock);
        for (int i = 0; i < 100 && !dlock.owns_lock(); ++i) {
            Sleep(10);
            (void)dlock.try_lock();
        }
        for (const Destroyed& d : hits) {
            char now_refs[48] = "unknown (descriptor lock busy)";
            if (dlock.owns_lock())
                std::snprintf(now_refs, sizeof now_refs, "%u",
                              bindless_refs_locked(pl6::DeferredDeletionQueue::Kind(d.kind), d.handle));
            std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_DESTROYED at the fault: 0x%llx is inside %s 0x%llx (device 0x%llx "
                         "+ 0x%llx, at +0x%llx; %ux%ux%u format %u, %u mips) %s %llu ms ago by %s; set-0 "
                         "references then %u, now %s\n", static_cast<unsigned long long>(at),
                         destroyed_kind_name(d.kind), static_cast<unsigned long long>(d.handle),
                         static_cast<unsigned long long>(d.base), static_cast<unsigned long long>(d.size),
                         static_cast<unsigned long long>(at - d.base), d.info.width, d.info.height, d.info.depth,
                         d.info.format, d.info.mips, d.kept ? "KEPT (PROJECTL6_BINDLESS_SAFE) when released" : "destroyed",
                         static_cast<unsigned long long>(now - d.tick), destroy_reason_name(d.info.reason), d.refs,
                         now_refs);
        }
    }
    // ~Resource: the image and its own memory (or null) go once every view of it that set 0 may still name is gone.
    // PROJECTL6_TEXTURE_LINGER (default on; =0: released at once as before): a sampled texture the title released keeps its
    // VkImage and its own VkDeviceMemory bound (its descriptors and T# entries go as before: no new view finds it)
    // until the title places something over its title range, unmaps those pages, or the budget
    // (PROJECTL6_TEXTURE_LINGER_MB, default 768) frees the oldest. On the console a released texture's memory stays
    // readable until it is reused; runs 211, 212, 214 and 217 lost the device on a GPU read inside the memory of a BC7
    // texture (format 98/99) released 2.5-69 s before (PROJECTL6_DESTROYED; the page map says not backed, so not a clamped
    // buffer address: a texture read through what still named it). Render targets, depth and UAV textures are not
    // kept. A lingered texture freed later files its reason (PROJECTL6_DESTROYED: "kept ..., freed by ...").
    struct LingerTexture {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::uint64_t bytes = 0, lo = 0, hi = 0;  // title range [lo, hi) (0: none known)
        std::uint64_t image_address = 0;          // the runtime image address its T#s named (PROJECTL6_VRAM_CENSUS)
        ULONGLONG at = 0;
        DestroyInfo info;
    };
    struct LingerState {
        std::mutex mutex;  // leaf
        std::deque<LingerTexture> held;
        std::vector<LingerTexture> gone;  // freed on page gone: released at the next keep or reuse (not under xmem's hook)
        std::uint64_t bytes = 0, kept = 0, freed_reuse = 0, freed_gone = 0, freed_budget = 0;
        ULONGLONG last_log = 0, budget_age = 0;
        // Set-0 entries (T# views) of a held texture taken out of set 0 (fallback at the next flush): at its release,
        // at its free (all reasons, and the budget frees among them); T# lookups in scanned tables that still named a
        // held texture (stamp_table_textures); budget frees that found only referenced or recently named textures.
        std::uint64_t repaired_release = 0, repaired_free = 0, repaired_budget = 0, named = 0, forced = 0;
        unsigned named_shown = 0;
        struct Named {
            ULONGLONG at = 0;
            std::uintptr_t pipeline = 0;  // the compute pipeline whose scan named it, 0: a draw's
        };
        std::unordered_map<std::uint64_t, Named> named_at;  // runtime image address -> last T# naming it (no owner)
    } linger;
    static bool linger_on() {
        static const bool on = pl6_on("PROJECTL6_TEXTURE_LINGER");
        return on;
    }
    // PROJECTL6_TEXTURE_LINGER_VIEWS (default on; =0: a held texture's T# entries go at its release, as before): a held
    // texture keeps the T# entries filed under its own address until it is freed (free_lingered forgets them), so a
    // descriptor the title still has samples the texture's last content, as the console reads the released memory
    // until it is reused, instead of the zeroed fallback. Not for a texture whose address was handed over or which
    // took over others' (PROJECTL6_TEXTURE_REPLACE): those go as before.
    static bool linger_views_on() {
        static const bool on = linger_on() && pl6_on("PROJECTL6_TEXTURE_LINGER_VIEWS");
        return on;
    }
    static std::uint64_t linger_budget() {
        static const std::uint64_t b = [] {
            char v[32] = {};
            const DWORD n = pl6_env::GetA("PROJECTL6_TEXTURE_LINGER_MB", v, sizeof v);
            const std::uint64_t mb = n && n < sizeof v ? std::strtoull(v, nullptr, 10) : 768;
            return std::min<std::uint64_t>(mb, 16384) << 20;
        }();
        return b;
    }
    // linger.mutex held.
    void linger_line_locked(ULONGLONG now, bool force) {
        if (!force && now - linger.last_log < 10000) return;
        linger.last_log = now;
        const double oldest = linger.held.empty() ? 0.0 : double(now - linger.held.front().at) / 1000.0;
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TEXTURE_LINGER: %zu released textures held (%.1f MiB of %llu), %llu "
                     "freed on reuse of their range, %llu freed on page gone, %llu freed by budget (oldest age %.1f s; "
                     "the last freed by budget was %.1f s old); %llu kept in all; references repaired: %llu at "
                     "release, %llu at free (%llu at budget frees); %llu T# lookups named a released texture's "
                     "address; %llu budget "
                     "frees had to take a referenced or recently named one\n",
                     linger.held.size(), double(linger.bytes) / 1048576.0,
                     static_cast<unsigned long long>(linger_budget() >> 20),
                     static_cast<unsigned long long>(linger.freed_reuse), static_cast<unsigned long long>(linger.freed_gone),
                     static_cast<unsigned long long>(linger.freed_budget), oldest, double(linger.budget_age) / 1000.0,
                     static_cast<unsigned long long>(linger.kept),
                     static_cast<unsigned long long>(linger.repaired_release),
                     static_cast<unsigned long long>(linger.repaired_free),
                     static_cast<unsigned long long>(linger.repaired_budget), static_cast<unsigned long long>(linger.named),
                     static_cast<unsigned long long>(linger.forced));
    }
    void free_lingered(const LingerTexture& l, DestroyReason reason) {
        if (destroyed_on()) {
            DestroyInfo why = l.info;
            why.reason = reason;
            file_destroy_reason(reinterpret_cast<std::uint64_t>(l.image), why);
            file_destroy_reason(reinterpret_cast<std::uint64_t>(l.memory), why);
        }
        // Set-0 entries that name it now leave set 0 first (none should: no view is made of a released texture), so
        // the image and its memory wait for the flush that writes their fallback (release_image_after_views).
        std::uint32_t repaired = 0;
        {
            std::lock_guard lock(descriptor_mutex);
            if (const auto c = image_entry_count.find(l.image); c != image_entry_count.end() && c->second)
                repaired = forget_entries_of_image_locked(l.image);
        }
        if (repaired) {
            std::lock_guard lock(linger.mutex);
            linger.repaired_free += repaired;
            if (reason == DestroyReason::linger_budget) linger.repaired_budget += repaired;
        }
        release_image_after_views(l.image, l.memory);
    }
    // ~Resource: keep this released texture (true) or let it go as before (false). Its set-0 entries leave now.
    bool linger_texture(VkImage image, VkDeviceMemory own_memory, std::uint64_t title_lo, std::uint64_t title_bytes,
                        const DestroyInfo& why, std::uint64_t image_address = 0, bool keep_views = false) {
        if (!linger_on() || !image || !own_memory || !linger_budget()) return false;
        VkMemoryRequirements req{};
        context->vk.vkGetImageMemoryRequirements(info.device, image, &req);
        if (!req.size || req.size > linger_budget()) return false;
        std::vector<LingerTexture> out, gone;
        {
            // descriptor_mutex -> linger.mutex: the budget asks set 0 which held textures it still names. The T#
            // entries of the image leave set 0 now (forget_image went by address; this takes any filed under another
            // address too), whether PROJECTL6_BINDLESS_SAFE is on or not (repair_entries_locked needs it).
            std::lock_guard dlock(descriptor_mutex);
            const auto named_now = image_entry_count.find(image);
            // PROJECTL6_TEXTURE_LINGER_VIEWS: its own entries stay (keep_views; free_lingered forgets them).
            const std::uint32_t repaired = !keep_views && named_now != image_entry_count.end() && named_now->second
                                               ? forget_entries_of_image_locked(image) : 0;
            std::lock_guard lock(linger.mutex);
            linger.repaired_release += repaired;
            const ULONGLONG now = GetTickCount64();
            linger.held.push_back({image, own_memory, req.size, title_lo,
                                   title_lo ? title_lo + std::max<std::uint64_t>(title_bytes, 1) : 0, image_address, now,
                                   why});
            linger.bytes += req.size;
            ++linger.kept;
            // Over the budget: first the oldest textures nothing names (no set-0 entry, no view waiting for its flush,
            // no scanned T# naming it in the last 30 s), then the oldest of the rest; never the one just kept.
            for (int pass = 0; pass < 2 && linger.bytes > linger_budget(); ++pass)
                for (auto it = linger.held.begin();
                     it != linger.held.end() && linger.bytes > linger_budget() && linger.held.size() > 1;) {
                    const auto na = it->image_address ? linger.named_at.find(it->image_address) : linger.named_at.end();
                    const bool named = na != linger.named_at.end() && now - na->second.at < 30000;
                    if (it->image == image ||
                        (pass == 0 && (named || bindless_refs_locked(pl6::DeferredDeletionQueue::Kind::image,
                                                                     reinterpret_cast<std::uint64_t>(it->image))))) {
                        ++it;
                        continue;
                    }
                    if (pass == 1) ++linger.forced;
                    out.push_back(*it);
                    linger.bytes -= it->bytes;
                    linger.budget_age = now - it->at;
                    it = linger.held.erase(it);
                    ++linger.freed_budget;
                }
            linger_line_locked(now, linger.kept == 1);
            gone.swap(linger.gone);
        }
        for (const LingerTexture& l : out) free_lingered(l, DestroyReason::linger_budget);
        for (const LingerTexture& l : gone) free_lingered(l, DestroyReason::linger_pages_gone);
        return true;
    }
    // PROJECTL6_VRAM_CENSUS: the textures held now (runtime image address, title range, age, size and format).
    struct LingerSeen {
        std::uint64_t image_address = 0, lo = 0, hi = 0;
        ULONGLONG at = 0;
        std::uint32_t width = 0, height = 0, format = 0;
    };
    void linger_snapshot(std::vector<LingerSeen>& out) {
        out.clear();
        if (!linger_on()) return;
        std::lock_guard lock(linger.mutex);
        out.reserve(linger.held.size());
        for (const LingerTexture& l : linger.held)
            out.push_back({l.image_address, l.lo, l.hi, l.at, l.info.width, l.info.height, l.info.format});
    }
    // PROJECTL6_TEXTURE_USED's T# pass found `address` (a runtime image address with no live owner) in table + offset: a
    // held texture of that address counts as still named for 30 s (the budget frees it last); the first 16 finds of a
    // held one are logged with the table and the pipeline that scanned it (0: a draw).
    void linger_named(std::uint64_t address, ULONGLONG now, std::uint64_t table, std::uint32_t offset,
                      std::uintptr_t pipeline) {
        if (!linger_on() || !address) return;
        bool show = false;
        LingerTexture seen;
        std::uint64_t n = 0;
        {
            std::lock_guard lock(linger.mutex);
            if (linger.named_at.size() > 65536) linger.named_at.clear();
            linger.named_at[address] = {now, pipeline};
            n = ++linger.named;
            if (linger.named_shown < 16)  // the held texture of that address, for the line (a walk: 16 times only)
                for (const LingerTexture& l : linger.held)
                    if (l.image_address == address) {
                        show = true;
                        ++linger.named_shown;
                        seen = l;
                        break;
                    }
        }
        if (!show) return;
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TEXTURE_LINGER: #%llu: table 0x%llx +0x%x (scanned for %s) still names "
                     "released texture 0x%llx (%ux%u format %u, %u mips, title 0x%llx, released %.1f s ago, held)\n",
                     static_cast<unsigned long long>(n), static_cast<unsigned long long>(table), offset,
                     pipeline ? console_compute_name(pipeline).c_str() : "a draw",
                     static_cast<unsigned long long>(address), seen.info.width, seen.info.height, seen.info.format,
                     seen.info.mips, static_cast<unsigned long long>(seen.lo), double(now - seen.at) / 1000.0);
    }
    // The title placed a resource over [va, va + bytes) (reuse) or unmapped those pages (gone): the textures kept
    // there go now.
    void linger_range_ended(std::uint64_t va, std::uint64_t bytes, bool reuse) {
        if (!linger_on() || !va || !bytes) return;
        std::vector<LingerTexture> out;
        std::vector<LingerTexture> gone;
        {
            std::lock_guard lock(linger.mutex);
            if (reuse) gone.swap(linger.gone);
            if (linger.held.empty() && gone.empty()) return;
            for (auto it = linger.held.begin(); it != linger.held.end();) {
                if (it->lo && it->lo < va + bytes && it->hi > va) {
                    (reuse ? out : linger.gone).push_back(*it);
                    linger.bytes -= it->bytes;
                    ++(reuse ? linger.freed_reuse : linger.freed_gone);
                    it = linger.held.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (const LingerTexture& l : gone) free_lingered(l, DestroyReason::linger_pages_gone);
        // xmem's page_unmap_hook calls with `reuse` false: those wait in linger.gone (no descriptor lock under it).
        for (const LingerTexture& l : out) free_lingered(l, DestroyReason::linger_reuse);
    }
    void release_image_after_views(VkImage image, VkDeviceMemory memory) {
        if (bindless_safe() && memory) {  // PROJECTL6_BINDLESS_SAFE: the memory waits for its image
            std::lock_guard lock(safe_state.mutex);
            safe_state.image_memory[reinterpret_cast<std::uint64_t>(image)] = reinterpret_cast<std::uint64_t>(memory);
            safe_state.memory_image[reinterpret_cast<std::uint64_t>(memory)] = reinterpret_cast<std::uint64_t>(image);
        }
        {
            std::lock_guard lock(descriptor_mutex);
            repair_entries_locked(image);
            if (view_after_flush() && image_views_waiting.count(image)) {
                images_waiting[image] = memory;
                return;
            }
        }
        context->defer_destroy(pl6::DeferredDeletionQueue::Kind::image, image);
        if (memory) context->defer_destroy(pl6::DeferredDeletionQueue::Kind::device_memory, memory);
    }
    // descriptor_mutex held: the views whose fallback a flush just wrote go after this ExecuteCommandLists, and
    // with the last view of an image whose resource already went, the image and its memory.
    void views_flushed() {
        for (const SlotView& sv : views_after_flush) {
            live_views.erase(sv.view);  // PROJECTL6_DESTROYED: set 0 names its fallback now
            file_destroy_reason(reinterpret_cast<std::uint64_t>(sv.view), {DestroyReason::view_after_flush});
            context->defer_destroy(pl6::DeferredDeletionQueue::Kind::image_view, sv.view);
            if (!sv.image) continue;
            const auto count = image_views_waiting.find(sv.image);
            if (count == image_views_waiting.end() || --count->second) continue;
            image_views_waiting.erase(count);
            const auto waiting = images_waiting.find(sv.image);
            if (waiting == images_waiting.end()) continue;
            context->defer_destroy(pl6::DeferredDeletionQueue::Kind::image, sv.image);
            if (waiting->second) context->defer_destroy(pl6::DeferredDeletionQueue::Kind::device_memory, waiting->second);
            images_waiting.erase(waiting);
        }
        views_after_flush.clear();
    }

    // Gives the T# `words` a view in set 0 and an entry in the hash table, unless it has them. `storage`: shaders
    // write through it too (an unordered-access view), so it also goes into the storage arrays, which are
    // shorter. False when set 0 cannot show the image; the descriptor then finds the fallback at index 0.
    bool bind_image(const pl6::gfx10::ImageWords& words, const pl6::gfx10::Image& image, VkImage vk_image,
                    VkFormat image_format, VkImageAspectFlags aspects, bool storage,
                    bool allow_channel_cast = false, bool r9g9b9e5_as_r32_uint = false, bool e5_views = false) {
        namespace g = pl6::gfx10;
        std::lock_guard lock(descriptor_mutex);
        if (!bindless) return false;
        const auto existing = image_entries.find(words);
        if (existing != image_entries.end() && (existing->second.storage || !storage)) return true;

        pl6::ImageDimension dimension;
        switch (image.type) {
        case g::ImageType::image_2d: dimension = pl6::ImageDimension::dim_2d; break;
        case g::ImageType::image_2d_array:
        case g::ImageType::cube: dimension = pl6::ImageDimension::dim_2d_array; break;
        case g::ImageType::image_3d: dimension = pl6::ImageDimension::dim_3d; break;
        case g::ImageType::image_1d: dimension = pl6::ImageDimension::dim_1d; break;
        case g::ImageType::image_2d_msaa: dimension = pl6::ImageDimension::dim_2d_ms; break;
        case g::ImageType::image_2d_msaa_array: dimension = pl6::ImageDimension::dim_2d_ms_array; break;
        default:
            log_once("set 0 has no array for this image type:", int(image.type));
            return false;
        }
        const bool depth_or_stencil = (aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;
        if (storage && depth_or_stencil) {
            log_once("storage view not supported for depth-stencil image format:", int(image_format));
            return false;
        }
        // A T# of 8_UINT on a depth-stencil image is a view of its stencil plane (image_descriptor, D3D-75). Vulkan
        // views it in the image's own format with the stencil aspect, and returns the value in R, as a T# whose
        // format is 8_UINT reads it from X.
        const bool stencil = (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) && image.format == g::stencil_format;
        const VkFormat logical_format = r9g9b9e5_as_r32_uint ? VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 : image_format;
        VkFormat view_format =
            stencil ? image_format : g::vulkan_view_format(logical_format, image.format, allow_channel_cast);
        VkFormat channels_format = view_format;  // whose channels the T#'s swizzle selects from
        // PROJECTL6_R32_E5_VIEWS: a 5_9_9_9 T# of an R32 image made for such views reads it as E5B9G9R9 (sampled only).
        const bool e5_of_r32 = view_format == VK_FORMAT_UNDEFINED && e5_views && !storage && !stencil &&
                               image.format == g::format_from_vulkan(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32);
        if (e5_of_r32) view_format = channels_format = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
        if (view_format == VK_FORMAT_UNDEFINED) {  // a 96-bit texture's T# names RGB32; its image is RGBA32
            view_format = rgb96_view_format(image_format, image.format);
            channels_format = rgb96_named_format(view_format);
        }
        if (view_format == VK_FORMAT_UNDEFINED && image_format == VK_FORMAT_R8G8B8A8_UNORM &&
            pl6::gfx10::format_from_vulkan(VK_FORMAT_A4R4G4B4_UNORM_PACK16) == image.format) {
            // A 4_4_4_4 T# of a B4G4R4A4 render target stored as RGBA8 (texture_format): the same channels, wider.
            view_format = VK_FORMAT_R8G8B8A8_UNORM;
            channels_format = VK_FORMAT_A4R4G4B4_UNORM_PACK16;
        }
        if (view_format == VK_FORMAT_UNDEFINED ||
            (depth_or_stencil && !g::is_depth_stencil_format(view_format))) {
            log_once("no Vulkan view format for the GFX10 format of a view:", int(image.format));
            return false;
        }
        const unsigned sampled_class = g::multisampled(image.type) ? numeric_class(view_format) : 0;
        if (g::multisampled(image.type) && !bindless->supports_ms_class(sampled_class)) {
            log_once("set 0 has no multisample binding for this numeric class:", int(sampled_class));
            return false;
        }
        auto& vk = context->vk;
        VkImageViewCreateInfo view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view_info.image = vk_image;
        view_info.viewType = g::vulkan_view_type(image.type);
        view_info.format = view_format;
        VkImageViewUsageCreateInfo sampled_usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        if (r9g9b9e5_as_r32_uint || e5_of_r32) {
            sampled_usage.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
            view_info.pNext = &sampled_usage;
        }
        auto swizzle = image.swizzle;
        VkImageViewMinLodCreateInfoEXT clamp{VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT};
        const bool supports_lod_clamp = image.type == g::ImageType::image_1d || image.type == g::ImageType::image_2d ||
                                        image.type == g::ImageType::image_2d_array || image.type == g::ImageType::cube ||
                                        image.type == g::ImageType::image_3d;
        if (!storage && supports_lod_clamp && (aspects & VK_IMAGE_ASPECT_COLOR_BIT)) {
            // Use the clamp in the T# itself: views with identical keys must sample identically.
            clamp.minLod = g::image_min_lod(words);
            if (clamp.minLod > float(image.first_mip + image.mip_count - 1)) {
                // The accessible mip set is empty. Keep the dimensions and constant/missing channels.
                for (auto& channel : swizzle)
                    if (channel != g::select_one) channel = g::select_zero;
            } else if (clamp.minLod > float(image.first_mip)) {
                if (!info.image_view_min_lod) {
                    log_once("SRV requires VK_EXT_image_view_min_lod; first mip", int(image.first_mip));
                    return false;
                }
                clamp.pNext = view_info.pNext;
                view_info.pNext = &clamp;
            }
        }
        view_info.components = g::vulkan_swizzle(swizzle, channels_format);
        // The cast: MSVC's enums are ints, and it rejects int to VkImageAspectFlags in braces as narrowing.
        view_info.subresourceRange = {
            VkImageAspectFlags(stencil                                   ? VK_IMAGE_ASPECT_STENCIL_BIT
                               : (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                                       : VK_IMAGE_ASPECT_COLOR_BIT),
            image.first_mip, image.mip_count, image.first_layer, image.layer_count};
        // PROJECTL6_VIEW_PAST_IMAGE (with PROJECTL6_IMAGE_BIND_SHORT): a view whose mips or layers reach past what the image has,
        // a 2D view of a 3D image or a cube view the image was not made for, or a format whose block size or bytes
        // differ from the image's without BLOCK_TEXEL_VIEW_COMPATIBLE: each would let the sampler address past the
        // image's memory (run 187: a read 0x3a000 past a live 0x30000-byte image). Logged (first 16, then powers of
        // two); PROJECTL6_VIEW_CLAMP (default on; =0 off) clamps the mip and layer range to the image's.
        if (Pl6ImageInfo made; pl6_image_of(reinterpret_cast<std::uint64_t>(vk_image), made)) {
            auto& r = view_info.subresourceRange;
            const bool three_d = made.type == VK_IMAGE_TYPE_3D;
            const std::uint32_t layers = three_d ? 1u : made.layers;
            const bool mips_past = made.mips && (r.baseMipLevel >= made.mips || r.levelCount > made.mips - r.baseMipLevel);
            const bool layers_past = layers && (r.baseArrayLayer >= layers || r.layerCount > layers - r.baseArrayLayer);
            const bool slice_view = three_d && view_info.viewType != VK_IMAGE_VIEW_TYPE_3D &&
                                    !(made.flags & VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT);
            const bool cube_view = (view_info.viewType == VK_IMAGE_VIEW_TYPE_CUBE ||
                                    view_info.viewType == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) &&
                                   !(made.flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
            const VkImageAspectFlags block_aspect = r.aspectMask;
            const pl6::BlockFormat own = pl6::block_format(VkFormat(made.format), block_aspect);
            const pl6::BlockFormat seen = pl6::block_format(view_info.format, block_aspect);
            const bool block_past = own.bytes && seen.bytes && (own.block != seen.block || own.bytes != seen.bytes) &&
                                    !(made.flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT);
            if (mips_past || layers_past || slice_view || cube_view || block_past) {
                const std::uint64_t n = pl6_images().view_past.fetch_add(1, std::memory_order_relaxed) + 1;
                if (n <= 16 || (n & (n - 1)) == 0)
                    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VIEW_PAST_IMAGE #%llu: T# at 0x%llx view type %d VkFormat %d "
                                 "(block %u, %u bytes) mips %u+%u layers %u+%u of VkImage 0x%llx %ux%ux%u VkFormat %u "
                                 "(block %u, %u bytes) %u mips %u layers flags 0x%x requirements.size 0x%llx (%s); the T# says %ux%ux%u "
                                 "GFX10 format %u, mips %u+%u of %u, layers %u+%u:%s%s%s%s%s%s\n",
                                 static_cast<unsigned long long>(n), static_cast<unsigned long long>(image.address),
                                 int(view_info.viewType), int(view_info.format), seen.block, seen.bytes, r.baseMipLevel,
                                 r.levelCount, r.baseArrayLayer, r.layerCount,
                                 static_cast<unsigned long long>(made.handle), made.width, made.height, made.depth,
                                 made.format, own.block, own.bytes, made.mips, made.layers, made.flags,
                                 static_cast<unsigned long long>(made.req_size), made.path,
                                 image.width, image.height, image.depth, image.format, image.first_mip, image.mip_count,
                                 image.resource_mips, image.first_layer, image.layer_count,
                                 mips_past ? " MIPS PAST THE IMAGE" : "", layers_past ? " LAYERS PAST THE IMAGE" : "",
                                 slice_view ? " 2D VIEW OF A 3D IMAGE (no 2D_ARRAY_COMPATIBLE)" : "",
                                 cube_view ? " CUBE VIEW (no CUBE_COMPATIBLE)" : "",
                                 block_past ? " BLOCK SIZE DIFFERS (no BLOCK_TEXEL_VIEW_COMPATIBLE)" : "",
                                 block_past ? "; REFUSED: the T# finds the fallback" : "");
                // A guaranteed read past the image's memory: never made, whatever PROJECTL6_TEXTURE_MATCH did upstream.
                if (block_past) return false;
                static const bool clamp_range = pl6_on("PROJECTL6_VIEW_CLAMP");
                if (clamp_range && mips_past && made.mips) {
                    if (r.baseMipLevel >= made.mips) r.baseMipLevel = 0;
                    r.levelCount = std::max(1u, std::min(r.levelCount, made.mips - r.baseMipLevel));
                }
                if (clamp_range && layers_past && layers) {
                    if (r.baseArrayLayer >= layers) r.baseArrayLayer = 0;
                    r.layerCount = std::max(1u, std::min(r.layerCount, layers - r.baseArrayLayer));
                }
            }
        }
        ImageEntry entry{dimension, 0, VK_NULL_HANDLE, VK_NULL_HANDLE, image.address, vk_image};
        if (vk.vkCreateImageView(info.device, &view_info, nullptr, &entry.sampled) != VK_SUCCESS) return false;
        pl6::StorageViews views{};
        if (storage) {
            VkImageViewCreateInfo storage_info = view_info;
            storage_info.components = {};
            VkImageViewUsageCreateInfo storage_usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
            const VkFormat storage_format = r9g9b9e5_as_r32_uint ? VK_FORMAT_R32_UINT : view_format;
            if (r9g9b9e5_as_r32_uint) {
                storage_info.format = storage_format;
                storage_usage.usage = VK_IMAGE_USAGE_STORAGE_BIT;
                storage_info.pNext = &storage_usage;
            }
            if (vk.vkCreateImageView(info.device, &storage_info, nullptr, &entry.storage) != VK_SUCCESS) {
                vk.vkDestroyImageView(info.device, entry.sampled, nullptr);
                return false;
            }
            const int numeric = numeric_class(storage_format);
            (numeric == 1 ? views.as_uint : numeric == 2 ? views.as_sint : views.as_float) = entry.storage;
            if (storage_format == VK_FORMAT_R32_UINT) views.r32ui = entry.storage;
        }
        // Every state a shader can read or write the texture in is GENERAL (ResourceBinding::sampled_in_general).
        entry.index = bindless->add_image(dimension, entry.sampled, VK_IMAGE_LAYOUT_GENERAL, views, sampled_class);
        if (!entry.index) {
            log_once("a bindless image array is full; dimension", int(dimension));
            vk.vkDestroyImageView(info.device, entry.sampled, nullptr);
            if (entry.storage) vk.vkDestroyImageView(info.device, entry.storage, nullptr);
            return false;
        }
        // PROJECTL6_E5_STORAGE: the T# of an R9G9B9E5 UAV whose image is R32_UINT: its R32_UINT view sits at the uint
        // storage binding (and r32ui), the float storage binding keeps the fallback. A store through the float
        // binding (what a 5_9_9_9 T# selects in today's modules) is lost; the translator packs RGB9E5 and stores
        // through the uint binding instead (the "E5 storage contract", agents/X2_page_map.md).
        if (storage && r9g9b9e5_as_r32_uint && pl6_e5_storage())
            console_e5_storage_note(words.data(), image.address, image.format, entry.index, int(dimension));
        if (existing != image_entries.end()) {
            replaced_images.push_back(existing->second);  // the read-only entry of the same bytes
            existing->second = entry;
        } else {
            image_entries.emplace(words, entry);
            image_keys.emplace(image.address, words);
        }
        bindless->insert_key(words, entry.index);
        count_entry_locked(entry, true);  // PROJECTL6_DESTROYED / PROJECTL6_BINDLESS_STALE
        return true;
    }

    // The texture at `address` is gone: its views leave set 0 and its T#s the hash table.
    void forget_image(std::uint64_t address) {
        std::lock_guard lock(descriptor_mutex);
        if (!bindless) return;
        const auto [first, last] = image_keys.equal_range(address);
        for (auto it = first; it != last; ++it) {
            const auto entry = image_entries.find(it->second);
            bindless->erase_key(it->second);
            release(entry->second);
            image_entries.erase(entry);
        }
        image_keys.erase(first, last);
        std::erase_if(replaced_images, [&](const ImageEntry& entry) {
            if (entry.address != address) return false;
            release(entry);
            return true;
        });
    }

    // PROJECTL6_TEXTURE_REPLACE: `vk_image` is gone; the views of it filed under `address` leave set 0 and their T#s the
    // hash table. Views of another image filed under the same address (a newer texture at the same title address
    // that took the address over, refile_image) stay.
    void forget_image_of(std::uint64_t address, VkImage vk_image) {
        std::lock_guard lock(descriptor_mutex);
        if (!bindless) return;
        const auto [first, last] = image_keys.equal_range(address);
        for (auto it = first; it != last;) {
            const auto entry = image_entries.find(it->second);
            if (entry != image_entries.end() && entry->second.image != vk_image) {
                ++it;
                continue;
            }
            if (entry != image_entries.end()) {
                bindless->erase_key(it->second);
                release(entry->second);
                image_entries.erase(entry);
            }
            it = image_keys.erase(it);
        }
        std::erase_if(replaced_images, [&](const ImageEntry& entry) {
            if (entry.address != address || entry.image != vk_image) return false;
            release(entry);
            return true;
        });
    }

    // PROJECTL6_TEXTURE_REPLACE: the T#s filed under `address` (the runtime address of an older texture the title placed
    // at the same title address) are filed again for `vk_image`, the newer texture there, so the title's existing
    // descriptors (which on the console name the title address and need no new view) sample it instead of the
    // fallback. The T# keeps its key; its view is made anew on the new image: the size may differ (a view has no
    // extent), the mip and layer range is clamped to the new image's, and a format the new image cannot be viewed
    // in becomes the new image's own. A T# whose type the new image cannot take (3D against 2D, cube, MSAA) is
    // dropped as before. Returns how many T#s were filed again, and adds the dropped ones to `failed`.
    unsigned refile_image(std::uint64_t address, VkImage vk_image, VkFormat image_format, VkImageAspectFlags aspects,
                          std::uint32_t mips, std::uint32_t layers, bool volume, bool allow_channel_cast,
                          bool r9g9b9e5_as_r32_uint, unsigned& failed) {
        namespace g = pl6::gfx10;
        std::vector<std::pair<pl6::DescriptorKey, bool>> keys;  // the T# and whether it had a storage view
        {
            std::lock_guard lock(descriptor_mutex);
            if (!bindless) return 0;
            const auto [first, last] = image_keys.equal_range(address);
            for (auto it = first; it != last; ++it) {
                const auto entry = image_entries.find(it->second);
                if (entry == image_entries.end()) continue;
                keys.emplace_back(it->second, entry->second.storage != VK_NULL_HANDLE);
                bindless->erase_key(it->second);
                release(entry->second);
                image_entries.erase(entry);
            }
            image_keys.erase(first, last);
            std::erase_if(replaced_images, [&](const ImageEntry& entry) {
                if (entry.address != address) return false;
                release(entry);
                return true;
            });
        }
        unsigned done = 0;
        const VkFormat logical_format = r9g9b9e5_as_r32_uint ? VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 : image_format;
        for (const auto& [words, storage] : keys) {
            g::Image image{};
            const bool depth_or_stencil = (aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;
            if (!g::decode(words, image) || g::multisampled(image.type) || image.type == g::ImageType::cube ||
                (image.type == g::ImageType::image_3d) != volume || !mips || !layers) {
                ++failed;
                continue;
            }
            if (image.first_mip >= mips) image.first_mip = 0;
            image.mip_count = std::max(1u, std::min(image.mip_count, mips - image.first_mip));
            if (volume) {
                image.first_layer = 0;
                image.layer_count = 1;
            } else {
                if (image.first_layer >= layers) image.first_layer = 0;
                image.layer_count = std::max(1u, std::min(image.layer_count, layers - image.first_layer));
            }
            if (!depth_or_stencil && g::vulkan_view_format(logical_format, image.format, allow_channel_cast) ==
                                         VK_FORMAT_UNDEFINED) {
                const std::uint32_t own = g::format_from_vulkan(image_format);
                if (!own) {
                    ++failed;
                    continue;
                }
                image.format = own;
            }
            if (bind_image(words, image, vk_image, image_format, aspects, storage, allow_channel_cast,
                           r9g9b9e5_as_r32_uint))
                ++done;
            else
                ++failed;
        }
        return done;
    }

    // Gives the S# `words` a sampler in set 0 and an entry in the hash table, unless it has them.
    bool bind_sampler(const pl6::gfx10::SamplerWords& words) {
        namespace g = pl6::gfx10;
        std::lock_guard lock(descriptor_mutex);
        if (!bindless) return false;
        const pl6::DescriptorKey key = pl6::make_ssharp_key(words.data());
        if (sampler_entries.count(key)) return true;
        const g::Sampler sampler = g::decode(words);
        VkSamplerCreateInfo sampler_info = g::vulkan_sampler(sampler, max_sampler_lod_bias);
        // What vulkan_sampler leaves to its caller, and features this device may not have enabled.
        if (sampler_info.anisotropyEnable && !info.sampler_anisotropy) {
            log_once("anisotropic sampler without samplerAnisotropy; anisotropy", int(sampler.max_anisotropy));
            sampler_info.anisotropyEnable = VK_FALSE;
        }
        for (VkSamplerAddressMode* mode :
             {&sampler_info.addressModeU, &sampler_info.addressModeV, &sampler_info.addressModeW}) {
            if (*mode != VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE || info.sampler_mirror_clamp_to_edge) continue;
            log_once("mirror-once sampler without samplerMirrorClampToEdge; clamped instead, mode", int(*mode));
            *mode = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        }
        VkSamplerReductionModeCreateInfo reduction{VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO};
        if (sampler.filter_mode != g::FilterMode::blend) {
            if (info.sampler_filter_minmax && !sampler_info.compareEnable) {
                reduction.reductionMode = g::vulkan_reduction_mode(sampler.filter_mode);
                reduction.pNext = sampler_info.pNext;
                sampler_info.pNext = &reduction;
            } else {
                log_once("minimum/maximum filter sampler without samplerFilterMinmax; blended instead, mode",
                         int(sampler.filter_mode));
            }
        }
        VkSamplerCustomBorderColorCreateInfoEXT custom_border{
            VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
        if (sampler.border_color == g::BorderColor::table) {
            const bool is_int = sampler.border_color_index < border_color_table.size() &&
                                border_color_table[sampler.border_color_index].is_int;
            if (info.custom_border_color && info.custom_border_color_without_format &&
                sampler.border_color_index < border_color_table.size()) {
                const auto& entry = border_color_table[sampler.border_color_index];
                custom_border.customBorderColor = entry.value;
                custom_border.format = VK_FORMAT_UNDEFINED;
                sampler_info.borderColor =
                    entry.is_int ? VK_BORDER_COLOR_INT_CUSTOM_EXT : VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
                custom_border.pNext = sampler_info.pNext;
                sampler_info.pNext = &custom_border;
            } else {
                sampler_info.borderColor =
                    is_int ? VK_BORDER_COLOR_INT_TRANSPARENT_BLACK : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
                log_once("custom sampler border colours without VK_EXT_custom_border_color; transparent black instead, index",
                         int(sampler.border_color_index));
            }
        }
        VkSampler vk_sampler = VK_NULL_HANDLE;
        if (!context->vk.vkCreateSampler ||
            context->vk.vkCreateSampler(info.device, &sampler_info, nullptr, &vk_sampler) != VK_SUCCESS)
            return false;
        const std::uint32_t index = bindless->add_sampler(vk_sampler);
        if (!index) {
            log_once("the bindless sampler array is full; samplers", int(sampler_entries.size()));
            context->vk.vkDestroySampler(info.device, vk_sampler, nullptr);
            return false;
        }
        sampler_entries.emplace(key, vk_sampler);
        bindless->insert_key(key, index);
        return true;
    }

    // An optimal-tiling image of this format can take VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT.
    bool host_transfer_format(VkFormat format) const {
        if (!copy_memory_to_image || !format_properties2) return false;
        VkFormatProperties3 properties3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
        VkFormatProperties2 properties{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, &properties3};
        format_properties2(info.physical, format, &properties);
        return properties3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT;
    }

    // A memory type with `required`, preferring one that also has `preferred`, in a heap large enough for the
    // allocation (pl6::memory_type_order). `chosen`, when given, receives the property flags of the type the
    // memory came from.
    VkDeviceMemory allocate(const VkMemoryRequirements& requirements, VkMemoryPropertyFlags required,
                            VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags* chosen = nullptr,
                            bool device_address = false, std::uint32_t* chosen_type = nullptr,
                            float priority = 0.5f) const {
        const AllocationScope allocating;
        VkMemoryAllocateFlagsInfo flags_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryPriorityAllocateInfoEXT priority_info{VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT};
        priority_info.priority = priority;
        const bool prioritized = g_memory_priority.load(std::memory_order_relaxed);
        if (prioritized && device_address) priority_info.pNext = &flags_info;
        // VRAM BUDGET ENFORCEMENT (the game must fit an 8 GB card, ~6.9-7.0 GiB device-local budget): run 78 used
        // 10.35 GiB of a 6.88 GiB budget, and its GPU-wide stall came while WDDM paged; the boot stalls of runs
        // 57-72 may be the same mechanism. So what only prefers VRAM goes to system memory before the budget is
        // reached, also with pageable VRAM (it used to be off then: the OS was left to page, and it oversubscribed).
        // A VRAM requirement is left to the driver, and a hot allocation (priority 0.75 and up: render targets,
        // depth, UAVs) always stays in VRAM. The others spill in this order, each class with more headroom kept
        // than the next (PROJECTL6_VRAM_RESERVE_MB is the base headroom, default 1536 MiB):
        //   textures and buffers (priority 0.5, under 64 MiB):     at the reserve + 1024 MiB;
        //   staging, upload and readback (host-visible, or 0.25-): at the reserve + 512 MiB;
        //   large buffers and textures (64 MiB and up):            at the reserve.
        // Slower (the GPU reads them over PCIe), never a stall. PROJECTL6_VRAM_BUDGET=0 turns the steering off;
        // PROJECTL6_VRAM_BUDGET_PAGEABLE=0 restores the old rule (no steering when VRAM is pageable).
        static const bool steer_pageable = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_VRAM_BUDGET_PAGEABLE", v, sizeof v) && v[0] == '0');
        }();
        const bool budgeted = (preferred & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                              !(required & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && memory_budget &&
                              priority < 0.75f &&
                              (steer_pageable || !g_pageable_vram.load(std::memory_order_relaxed));
        const bool transfer = (required & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) || priority <= 0.25f;
        const bool large = requirements.size >= (VkDeviceSize(64) << 20);
        // PROJECTL6_VRAM_SPILL_EXTRA_MB: the extra headroom of the small-texture class (default 1024; the staging class
        // keeps half of it). Run 100 spilled 7 GiB of textures with only 4.6 of 7.0 GiB used.
        static const VkDeviceSize class_extra = [] {
            char t[12] = {};
            return pl6_env::GetA("PROJECTL6_VRAM_SPILL_EXTRA_MB", t, sizeof t)
                       ? VkDeviceSize(std::strtoull(t, nullptr, 10)) << 20
                       : VkDeviceSize(1024) << 20;
        }();
        const VkDeviceSize spill_extra = transfer ? class_extra / 2 : large ? VkDeviceSize(0) : class_extra;
        // The VRAM breakdown's category for this allocation (driver_calls::vram_report).
        const char* const category =
            priority >= 0.75f ? "title render targets / depth / UAV"
            : transfer        ? "title staging / upload / readback"
            : large           ? "title large textures / buffers (64 MiB+)"
                              : "title textures / buffers";
        const auto order =
            pl6::memory_type_order(memory, requirements.memoryTypeBits, required, preferred, requirements.size);
        bool steered = false;    // a device-local type was skipped for the budget
        bool has_other = false;  // a type outside device-local memory to fall back to
        for (const std::uint32_t i : order)
            has_other |= !(memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        for (const std::uint32_t i : order) {
            if (budgeted && has_other && (memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                over_budget(memory.memoryTypes[i].heapIndex, requirements.size, spill_extra)) {
                std::call_once(budget_logged, [&] {
                    std::fprintf(stderr, "[rt] d3d12: device-local heap %u is near its VK_EXT_memory_budget limit; "
                                         "textures and buffers go to system memory from here (later ones are not "
                                         "logged)\n",
                                 memory.memoryTypes[i].heapIndex);
                });
                steered = true;
                continue;
            }
            VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            if (device_address) allocate.pNext = &flags_info;
            if (prioritized) allocate.pNext = &priority_info;
            allocate.allocationSize = requirements.size;
            allocate.memoryTypeIndex = i;
            VkDeviceMemory out = VK_NULL_HANDLE;
            if (context->vk.vkAllocateMemory(info.device, &allocate, nullptr, &out) == VK_SUCCESS) {
                // The system memory the budget sent here, which counts in this process's commit (and working set,
                // once touched): logged at every further GiB (never decremented: frees are not tracked).
                if (steered) {
                    const std::uint64_t total = budget_steered_bytes.fetch_add(requirements.size) + requirements.size;
                    if ((total >> 30) != ((total - requirements.size) >> 30))
                        std::fprintf(stderr, "[rt] d3d12: %llu GiB allocated in system memory because VRAM was near "
                                             "its budget (PROJECTL6_VRAM_BUDGET=0 turns this off)\n",
                                     static_cast<unsigned long long>(total >> 30));
                }
                pl6::driver_calls::tag(out, category);
                if (chosen) *chosen = memory.memoryTypes[i].propertyFlags;
                if (chosen_type) *chosen_type = i;
                if (pl6::spilled_to_host(required, preferred, memory.memoryTypes[i].propertyFlags))
                    std::call_once(spill_logged, [&] {
                        const std::uint32_t heap = memory.memoryTypes[i].heapIndex;
                        std::fprintf(stderr,
                                     "[rt] d3d12: a %llu-byte allocation did not fit in device-local memory and went "
                                     "to memory type %u (heap %u, %llu MiB); later ones are not logged\n",
                                     static_cast<unsigned long long>(requirements.size), i, heap,
                                     static_cast<unsigned long long>(memory.memoryHeaps[heap].size >> 20));
                    });
                return out;
            }
        }
        // System memory refused it too (or the type list had none that took it): the device-local types the budget
        // skipped are tried after all, so an over-budget allocation goes to the driver (which can evict) instead of
        // failing. Without this, 4K render targets made after the budget was reached failed with E_OUTOFMEMORY and
        // the title stopped at an int3 after Confirm (hang_f10, slot 133 failed 0x8007000e).
        if (steered) {
            for (const std::uint32_t i : order) {
                if (!(memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) continue;
                VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                if (device_address) allocate.pNext = &flags_info;
                allocate.allocationSize = requirements.size;
                allocate.memoryTypeIndex = i;
                VkDeviceMemory out = VK_NULL_HANDLE;
                if (context->vk.vkAllocateMemory(info.device, &allocate, nullptr, &out) == VK_SUCCESS) {
                    pl6::driver_calls::tag(out, category);
                    if (chosen) *chosen = memory.memoryTypes[i].propertyFlags;
                    if (chosen_type) *chosen_type = i;
                    return out;
                }
            }
        }
        static std::atomic<int> failed_logged{0};
        if (failed_logged.fetch_add(1, std::memory_order_relaxed) < 16)
            std::fprintf(stderr, "[rt] d3d12: a %llu-byte allocation failed in every memory type (types 0x%x, "
                                 "required 0x%x, preferred 0x%x)\n",
                         static_cast<unsigned long long>(requirements.size), requirements.memoryTypeBits,
                         unsigned(required), unsigned(preferred));
        return VK_NULL_HANDLE;
    }
};

