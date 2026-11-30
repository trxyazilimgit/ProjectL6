// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 20108-22185):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: class Device members (inside the class body) to its end: resources and heaps; closes the anonymous namespace; create_vulkan_device.
// Preceded by: d3d12/vk/device.members_b_api_queue_pso.inc.
    // Device4. Protected sessions are not supported.
    HRESULT STDMETHODCALLTYPE CreateReservedResource1(const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                                      const D3D12_CLEAR_VALUE* clear,
                                                      ID3D12ProtectedResourceSession* session, REFIID riid,
                                                      void** out) override {
        constexpr auto method = "ID3D12Device4::CreateReservedResource1";
        if (out) *out = nullptr;
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        if (session) return d3d12_trace::result(method, refuse_protected_session("CreateReservedResource1"));
        return create_reserved(method, desc, state, clear, 0, nullptr, riid, out);
    }

    // Device10: an initial layout instead of a state (resources start in their first use's layout here anyway), and a
    // castable-format list forwarded to the backing texture.
    HRESULT STDMETHODCALLTYPE CreateReservedResource2(const D3D12_RESOURCE_DESC* desc, D3D12_BARRIER_LAYOUT layout,
                                                      const D3D12_CLEAR_VALUE* clear,
                                                      ID3D12ProtectedResourceSession* session,
                                                      UINT32 castable_formats, const DXGI_FORMAT* castable, REFIID riid,
                                                      void** out) override {
        constexpr auto method = "ID3D12Device10::CreateReservedResource2";
        if (out) *out = nullptr;
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        if (session) return d3d12_trace::result(method, refuse_protected_session("CreateReservedResource2"));
        if (const char* why = barrier_layout_refusal(*desc, layout)) {
            log_once((std::string(method) + " refused (" + why + "), layout").c_str(), int(layout));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        return create_reserved(method, desc, D3D12_RESOURCE_STATE_COMMON, clear, castable_formats, castable, riid, out);
    }

    // Tiling of a reserved resource or a tiled (64KB_UNDEFINED_SWIZZLE) texture (d3d12/model/resource_tiling.h). Anything
    // else, as on the PC runtime, has no tiles: every output is zero and no subresource tiling is written.
    void STDMETHODCALLTYPE GetResourceTiling(ID3D12Resource* resource, UINT* total, D3D12_PACKED_MIP_INFO* packed,
                                             D3D12_TILE_SHAPE* shape, UINT* count, UINT first,
                                             D3D12_SUBRESOURCE_TILING* tilings) override {
        pl6::ResourceTiling tiling;
        Resource* r = Resource::from<Resource>(resource);
        const bool ok = r && (r->reserved() || is_tiled_layout(r->GetDesc().Layout)) &&
                        resource_tiling(r->GetDesc(), tiling);
        if (total) *total = ok ? tiling.total_tiles : 0;
        if (packed)
            *packed = ok ? D3D12_PACKED_MIP_INFO{UINT8(tiling.standard_mips), UINT8(tiling.packed_mips),
                                                 tiling.packed_tiles, tiling.packed_start}
                         : D3D12_PACKED_MIP_INFO{};
        if (shape)
            *shape = ok ? D3D12_TILE_SHAPE{tiling.shape.width, tiling.shape.height, tiling.shape.depth}
                        : D3D12_TILE_SHAPE{};
        if (!count) return;
        const UINT available = ok && first < tiling.subresources.size() ? UINT(tiling.subresources.size() - first) : 0;
        const UINT n = tilings ? std::min(*count, available) : 0;
        for (UINT i = 0; i < n; ++i) {
            const pl6::SubresourceTiling& s = tiling.subresources[first + i];
            tilings[i] = {s.width, UINT16(s.height), UINT16(s.depth), s.start};
        }
        *count = n;
    }

    // The 1/2/3 variants (D3D-28) are the same calls with newer arguments, answered as the PC runtime answers them
    // (probed on an RTX 4090; docs/d3d12_vulkan.md section 3.2 has the table). The initial state or layout is not
    // used: new textures are tracked as UNDEFINED and moved on first use, and buffers have no layout.
    HRESULT STDMETHODCALLTYPE CreateCommittedResource1(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                                                       const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                                       const D3D12_CLEAR_VALUE* clear,
                                                       ID3D12ProtectedResourceSession* session, REFIID riid,
                                                       void** out) override {
        if (out) *out = nullptr;
        if (session) return refuse_protected_session("CreateCommittedResource1");
        return CreateCommittedResource(heap, heap_flags, desc, state, clear, riid, out);
    }

    HRESULT STDMETHODCALLTYPE CreateCommittedResource2(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                                                       const D3D12_RESOURCE_DESC1* desc, D3D12_RESOURCE_STATES state,
                                                       const D3D12_CLEAR_VALUE* clear,
                                                       ID3D12ProtectedResourceSession* session, REFIID riid,
                                                       void** out) override {
        if (out) *out = nullptr;
        if (!desc) return E_INVALIDARG;
        if (session) return refuse_protected_session("CreateCommittedResource2");
        if (texture_mip_region(*desc)) return E_INVALIDARG;
        const D3D12_RESOURCE_DESC base = resource_desc(*desc);
        return CreateCommittedResource(heap, heap_flags, &base, state, clear, riid, out);
    }

    HRESULT STDMETHODCALLTYPE CreateCommittedResource3(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                                                       const D3D12_RESOURCE_DESC1* desc, D3D12_BARRIER_LAYOUT layout,
                                                       const D3D12_CLEAR_VALUE* clear,
                                                       ID3D12ProtectedResourceSession* session, UINT32 castable_count,
                                                       const DXGI_FORMAT* castable, REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device10::CreateCommittedResource3";
        if (out) *out = nullptr;
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        if (session) return d3d12_trace::result(method, refuse_protected_session("CreateCommittedResource3"));
        if (texture_mip_region(*desc)) return d3d12_trace::result(method, E_INVALIDARG);
        // A count with a null array is no list (as on the PC runtime). The layer reports relaxed format casting, so
        // a real list is passed through; only buffers are refused.
        const D3D12_RESOURCE_DESC base = resource_desc(*desc);
        if (const char* why = barrier_layout_refusal(base, layout)) {
            log_once((std::string(method) + " refused (" + why + "), layout").c_str(), int(layout));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        // D3D12_BARRIER_LAYOUT has no acceleration-structure value; an AS buffer's state comes through the
        // legacy CreateCommittedResource path. Buffers here start COMMON, as before.
        return create_committed_validated(method, heap, heap_flags, &base, D3D12_RESOURCE_STATE_COMMON, clear,
                                          castable_count, castable, riid, out);
    }

    // Device9. The creator ID only groups queues for tools; one creator is as good as another here.
    HRESULT STDMETHODCALLTYPE CreateCommandQueue1(const D3D12_COMMAND_QUEUE_DESC* desc, REFIID, REFIID riid,
                                                  void** out) override {
        return CreateCommandQueue(desc, riid, out);
    }

    // Device8. A texture with a mip region gets the failure answer (every output all ones), as on the PC runtime;
    // a buffer's mip region is ignored.
    void STDMETHODCALLTYPE GetCopyableFootprints1(const D3D12_RESOURCE_DESC1* desc, UINT first, UINT count,
                                                  UINT64 base, D3D12_PLACED_SUBRESOURCE_FOOTPRINT* layouts, UINT* rows,
                                                  UINT64* row_sizes, UINT64* total) override {
        const D3D12_RESOURCE_DESC base_desc = desc ? resource_desc(*desc) : D3D12_RESOURCE_DESC{};
        const bool usable = desc && !texture_mip_region(*desc);
        GetCopyableFootprints(usable ? &base_desc : nullptr, first, count, base, layouts, rows, row_sizes, total);
    }

    // Heaps and placed resources (section 3.3). A heap reserves its size in the arena, so a buffer placed at a
    // 64 KiB-aligned offset is simply that offset into the arena, and its console VA is the heap's place plus it.
    // Existing-memory heaps and lifetime trackers. The host refuses a null address, a file mapping that is not a
    // handle and a null lifetime owner with E_INVALIDARG on WARP, NVIDIA and Intel (d3d12_existing_heap_test). Docs:
    // https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device3-openexistingheapfromaddress
    //
    // OpenExistingHeapFromAddress answers as the host runtime does on an RTX 4090 and WARP (d3d12_existing_heap_test
    // open_cases): the address must be the base of a VirtualAlloc allocation that is committed read-write over its
    // whole size; an address inside it, a partly committed or reserved-only allocation, a read-only one and an
    // uncached one are E_INVALIDARG. The heap is the allocation's size, 64 KiB aligned, CUSTOM / L0 with WRITE_BACK
    // (WRITE_COMBINE for a PAGE_WRITECOMBINE range), flags SHARED |
    // SHARED_CROSS_ADAPTER | ALLOW_SHADER_ATOMICS. Its backing is that memory itself, imported with
    // VK_EXT_external_memory_host, so the GPU sees the caller's writes. Without the extension, or when the range is
    // not aligned to minImportedHostPointerAlignment or no memory type takes it, the call stays E_NOTIMPL, and
    // CheckFeatureSupport(EXISTING_HEAPS) reports the extension's absence. The console title opens the 64 KiB
    // graphics region it has just committed with XMemVirtualAlloc this way, right after its first queue and fence.
    HRESULT STDMETHODCALLTYPE OpenExistingHeapFromAddress(const void* address, REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device3::OpenExistingHeapFromAddress";
        if (out) *out = nullptr;
        if (!address || !out) return d3d12_trace::result(method, E_INVALIDARG);
        SIZE_T size = 0;
        DWORD protect = 0;
        if (!existing_allocation_size(address, size, protect)) return d3d12_trace::result(method, E_INVALIDARG);
        if (!state_.get_host_pointer_properties) {
            log_once("OpenExistingHeapFromAddress (no VK_EXT_external_memory_host; existing heaps are not supported)", 0);
            return d3d12_trace::result(method, E_NOTIMPL);
        }
        const VkDeviceSize alignment = state_.info.host_pointer_alignment;
        if ((reinterpret_cast<std::uintptr_t>(address) | size) & (alignment - 1)) {
            log_once("OpenExistingHeapFromAddress: range not aligned to minImportedHostPointerAlignment; alignment",
                     int(alignment));
            return d3d12_trace::result(method, E_NOTIMPL);
        }
        VkMemoryHostPointerPropertiesEXT host{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        if (state_.get_host_pointer_properties(state_.info.device,
                                               VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, address,
                                               &host) != VK_SUCCESS ||
            !host.memoryTypeBits) {
            log_once("OpenExistingHeapFromAddress: no memory type imports this host range", 0);
            return d3d12_trace::result(method, E_NOTIMPL);
        }
        VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        import.pHostPointer = const_cast<void*>(address);
        const pl6::heap_track::ForeignAccess heap_pages_writable(address, std::size_t(size));  // PROJECTL6_HEAP_SYNC_TRACK
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &import};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::uint32_t memory_type = 0;
        // Host-visible and coherent first, as the caller's pages are; then any type the driver offers.
        for (const VkMemoryPropertyFlags want :
             {VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
              VkMemoryPropertyFlags(0)}) {
            for (std::uint32_t i = 0; i < state_.memory.memoryTypeCount && !memory; ++i) {
                if (!(host.memoryTypeBits & (1u << i)) ||
                    (state_.memory.memoryTypes[i].propertyFlags & want) != want)
                    continue;
                VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
                allocate.allocationSize = size;
                allocate.memoryTypeIndex = i;
                if (state_.context->vk.vkAllocateMemory(state_.info.device, &allocate, nullptr, &memory) ==
                    VK_SUCCESS)
                    memory_type = i;
                else
                    memory = VK_NULL_HANDLE;
            }
            if (memory) break;
        }
        if (!memory) {
            log_once("OpenExistingHeapFromAddress: importing the host range failed; size in KiB", int(size / 1024));
            return d3d12_trace::result(method, E_OUTOFMEMORY);
        }
        D3D12_HEAP_DESC desc{};
        desc.SizeInBytes = size;
        desc.Properties.Type = D3D12_HEAP_TYPE_CUSTOM;
        desc.Properties.CPUPageProperty = (protect & PAGE_WRITECOMBINE) ? D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE
                                                                        : D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
        desc.Properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        desc.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
        desc.Flags = D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER |
                     D3D12_HEAP_FLAG_ALLOW_SHADER_ATOMICS;
        auto* heap = new Heap(state_, desc, memory, memory_type, address);
        heap->attach_device(identity());
        return d3d12_trace::result(method, hand_out(heap, riid, out));
    }

    // The size of the VirtualAlloc allocation `address` starts, and its protection, when the whole of it is committed
    // PAGE_READWRITE, or PAGE_READWRITE | PAGE_WRITECOMBINE: what the host runtime accepts (a write-combined range
    // opens as a WRITE_COMBINE heap). False for an address inside an allocation, a reserved or free page, another
    // protection (read-only, PAGE_NOCACHE), or two protections in one allocation.
    static bool existing_allocation_size(const void* address, SIZE_T& size, DWORD& protect) {
        MEMORY_BASIC_INFORMATION region{};
        if (!VirtualQuery(address, &region, sizeof(region)) || region.AllocationBase != address) return false;
        protect = region.Protect;
        if (protect != PAGE_READWRITE && protect != (PAGE_READWRITE | PAGE_WRITECOMBINE)) return false;
        size = 0;
        const char* at = static_cast<const char*>(address);
        while (VirtualQuery(at + size, &region, sizeof(region)) && region.AllocationBase == address) {
            if (region.State != MEM_COMMIT || region.Protect != protect) return false;
            size += region.RegionSize;
        }
        return size != 0;
    }

    // PROJECTL6_DS_UAV_SHADOW (default off since run 112; =1 on): a depth-stencil texture the title made with unordered access (run
    // 109/110: the 1280x720 fmt118 D16_UNORM_S8_UINT target of the cutscene's tile-classified lighting, xbox flags
    // 0x80300006) gets colour planes compute can write: depth as R32_FLOAT (the image is D32_SFLOAT_S8_UINT; R16_UNORM
    // on a D16 one) and stencil as R8_UINT. Its UAVs and depth / stencil plane views (formats 119 and 120) bind to
    // them; GraphicsCommandList::sync_ds_shadow copies between the planes and the real image at the title's
    // transitions (UNORDERED_ACCESS -> DEPTH_*: shadow to real; DEPTH_WRITE -> UNORDERED_ACCESS or a shader
    // resource: real to shadow). Without it the UAV was dropped and compute never wrote the depth mask.
    // PROJECTL6_DEPTH_UAV (default on since run 193; =0, or PROJECTL6_DS_UAV_SHADOW=0, off): the shadows are kept in step
    // with the real image by the replay (VulkanContext::patch_depth_shadows), not by the title's transitions, which
    // it does not issue for this texture.
    static bool ds_uav_shadow_on() {
        static const bool on = [] {
            char v[4] = {};
            if (pl6_env::GetA("PROJECTL6_DS_UAV_SHADOW", v, sizeof v) && v[0] == '0') return false;
            return pl6::VulkanContext::depth_uav_on();
        }();
        return on;
    }
    void make_ds_shadow(Resource& r) {
        // Only the Xbox D16_UNORM_S8_UINT (118) family: run 112 gave 312 D16 shadow maps (format 53) and the fmt19
        // target shadows too, with no transition ever copying into them, so their format-56 SRVs read planes no one
        // filled. Their UAVs are dropped as before.
        // PROJECTL6_UAV_SHADOW_DEPTH19=1 (default off) adds the fmt19 D32_FLOAT_S8X24_UINT G-buffer depth (run 193 drops its
        // UAV too): exact (D32F as on the console, plane copies bit for bit) but it is the depth of most passes, so
        // the replay would copy it at every draw/dispatch alternation.
        static const bool depth19 = [] {
            char v[4] = {};
            return pl6_env::GetA("PROJECTL6_UAV_SHADOW_DEPTH19", v, sizeof v) && v[0] == '1';
        }();
        const int dxgi = int(r.desc().Format);
        if (!ds_uav_shadow_on() || r.desc().Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
            r.desc().SampleDesc.Count > 1 || !(dxgi == 118 || (depth19 && dxgi == 19)))
            return;
        DXGI_FORMAT depth_format = DXGI_FORMAT_UNKNOWN;
        switch (r.format()) {
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT: depth_format = DXGI_FORMAT_R32_FLOAT; break;
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D16_UNORM_S8_UINT: depth_format = DXGI_FORMAT_R16_UNORM; break;
        default: break;
        }
        // D24 is stored as float with a conversion on copies: no shadow.
        if (r.desc().Format == DXGI_FORMAT_D24_UNORM_S8_UINT || r.desc().Format == DXGI_FORMAT_R24G8_TYPELESS)
            depth_format = DXGI_FORMAT_UNKNOWN;
        if (depth_format == DXGI_FORMAT_UNKNOWN) {
            log_once("ds-shadow: no compute-writable shadow for this depth format; format", int(r.desc().Format));
            return;
        }
        const D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
        for (unsigned plane = 0; plane < 2; ++plane) {
            // PROJECTL6_DEPTH_UAV: the stencil shadow even when the image has no stencil plane (fmt118 stored as D16_UNORM,
            // depth_uav_creating): the title's stencil-plane UAVs and 120 views then share it among themselves.
            if (plane == 1 && !(r.aspects() & VK_IMAGE_ASPECT_STENCIL_BIT) && int(r.desc().Format) != 118) break;
            D3D12_RESOURCE_DESC d = r.desc();
            d.Format = plane ? DXGI_FORMAT_R8_UINT : depth_format;
            // Plane 1 also a render target: a stencil clear of the real image becomes a colour clear of it (run 194).
            d.Flags = plane ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                            : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            void* made = nullptr;
            const HRESULT hr = create_committed(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                                0, nullptr, __uuidof(ID3D12Resource), &made);
            if (FAILED(hr) || !made) {
                std::fprintf(stderr, "[rt] ds-shadow: plane %u shadow (format %d) not made: 0x%08lx\n", plane,
                             int(d.Format), static_cast<unsigned long>(hr));
                return;
            }
            r.set_ds_shadow(plane, static_cast<ID3D12Resource*>(made));
        }
        {
            const Resource* depth = Resource::from<Resource>(r.ds_shadow(0));
            const Resource* stencil = Resource::from<Resource>(r.ds_shadow(1));
            const bool exact = r.format() == VK_FORMAT_D16_UNORM || r.format() == VK_FORMAT_D16_UNORM_S8_UINT;
            if (depth)
                state_.context->register_depth_shadow(r.id(), depth->id(), stencil ? stencil->id() : 0,
                                                      (r.aspects() & VK_IMAGE_ASPECT_STENCIL_BIT) != 0, exact,
                                                      std::uint32_t(std::max<UINT16>(1, r.desc().MipLevels)) *
                                                          std::max<UINT16>(1, r.desc().DepthOrArraySize));
        }
        std::fprintf(stderr, "[rt] ds-shadow: texture 0x%llx (format %d %llux%u, image format %d) has compute-writable "
                     "planes: depth 0x%llx (format %d), stencil 0x%llx\n",
                     static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(static_cast<ID3D12Resource*>(&r))),
                     int(r.desc().Format), static_cast<unsigned long long>(r.desc().Width), r.desc().Height,
                     int(r.format()), static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(r.ds_shadow(0))),
                     int(depth_format), static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(r.ds_shadow(1))));
    }

    // create_buffer_at_host_address (Xbox device slot 133). The heap the resource reports is CUSTOM / WRITE_BACK / L0,
    // what OpenExistingHeapFromAddress gives the same pages, since the CPU keeps writing them.
    HRESULT create_at_host_address(void* address, const D3D12_RESOURCE_DESC& desc, REFIID riid, void** out) {
        const AllocationScope allocating;
        constexpr auto method = "Xbox CreatePlacedResourceX (device slot 133)";
        if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
            // A texture cannot take the title's pages as its memory: the title writes them in its own layout (through
            // xg_xs, linear here) and an image's memory is in the driver's. It is an ordinary DEFAULT texture of the
            // same description; the title's writes at `address` do not reach it yet (an upload from that layout is
            // still to do).
            log_once("a title-placed texture (device slot 133) is an ordinary texture the title's writes do not "
                     "reach yet; dimension",
                     int(desc.Dimension));
            const D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
            // PROJECTL6_DEPTH_UAV: the fmt118 depth-stencil texture compute writes is stored as D16_UNORM (texture_format).
            struct DepthUavMark {
                DeviceState& state;
                bool on;
                ~DepthUavMark() {
                    if (on) state.depth_uav_creating.store(0, std::memory_order_relaxed);
                }
            } depth_uav_mark{state_, ds_uav_shadow_on() && int(desc.Format) == 118 &&
                                         (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) &&
                                         (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)};
            if (depth_uav_mark.on) state_.depth_uav_creating.store(GetCurrentThreadId(), std::memory_order_relaxed);
            HRESULT hr = create_committed(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, 0, nullptr,
                                          riid, out);
            if (hr == E_INVALIDARG && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
                // The console allows unordered access on formats the PC refuses it for (an sRGB render target with
                // a UAV, measured on the retail boot): the texture is made without it, as slots 25 and 108 size it.
                D3D12_RESOURCE_DESC without = desc;
                without.Flags &= ~D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                log_once("a title-placed texture's unordered access is dropped for a format the PC refuses it for; "
                         "format",
                         int(desc.Format));
                hr = create_committed(&heap, D3D12_HEAP_FLAG_NONE, &without, D3D12_RESOURCE_STATE_COMMON, 0, nullptr,
                                      riid, out);
            }
            // The title's CPU writes at `address` reach shader-resource-only textures this way (attach_title_pages).
            if (SUCCEEDED(hr) && out && *out)
                if (Resource* r = Resource::from<Resource>(static_cast<IUnknown*>(*out))) {
                    r->attach_title_pages(address);
                    r->tag_title_placed();
                    if ((desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) &&
                        (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
                        make_ds_shadow(*r);
                }
            return d3d12_trace::result(method, hr);
        }
        // PROJECTL6_AS_DEVICE_LOCAL: a buffer the title flags as an acceleration structure is noted (logged, and a mirror
        // candidate with that switch).
        if (desc.Flags & D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE)
            as_note_range(reinterpret_cast<std::uintptr_t>(address), desc.Width);
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_CUSTOM;
        heap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
        heap.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        // The title address window's import first (create_window_buffer): it is usually there already, for the
        // draws that named these pages, or one 16 MiB chunk serves many buffers. Each buffer's own import pinned the
        // same title pages again in a VkDeviceMemory of its own, which the GPU-visible system memory budget counts
        // once more; with thousands of placed buffers that budget ran out (VK_ERROR_OUT_OF_DEVICE_MEMORY on every
        // import after the language screen). PROJECTL6_SLOT133_OWN_IMPORT=1 restores the own import first.
        static const bool own_first = [] {
            char v[4] = {};
            return pl6_env::GetA("PROJECTL6_SLOT133_OWN_IMPORT", v, sizeof v) && v[0] == '1';
        }();
        // A slice of the window's import, or (pages split over imports) of one import of exactly these pages made
        // now (merge_title_range): never a private copy while the pages can be imported at all.
        auto window_slice = [&]() -> Resource* {
            for (int attempt = 0; attempt < 2; ++attempt) {
                if (attempt == 1 && !state_.merge_title_range(reinterpret_cast<std::uintptr_t>(address), desc.Width))
                    break;
                auto* window = new Resource(state_, desc, heap, D3D12_HEAP_FLAG_NONE);
                window->attach_device(identity());
                if (SUCCEEDED(window->create_window_buffer(address))) return window;
                window->Release();
            }
            return nullptr;
        };
        if (!own_first)
            if (Resource* window = window_slice()) return d3d12_trace::result(method, hand_out(window, riid, out));
        auto* resource = new Resource(state_, desc, heap, D3D12_HEAP_FLAG_NONE);
        resource->attach_device(identity());
        const HRESULT hr = resource->create_host_buffer(address);
        if (hr == E_INVALIDARG) {
            resource->Release();
            return d3d12_trace::result(method, hr);
        }
        if (FAILED(hr)) {
            // The driver would not import these pages: RADV refuses a view of a pagefile-backed section, the form
            // xmem's physical pages take (found in review on an RX 9070 XT under Wine), and a device without
            // VK_EXT_external_memory_host has no import at all. The boot goes on with an ordinary DEFAULT buffer
            // of the same description, as #6915's stand-in did: the title gets a resource, but its writes at
            // `address` do not reach it.
            resource->Release();
            // First the title address window's import of the same pages (create_window_buffer): the writes still
            // reach the buffer both ways.
            Resource* window = window_slice();
            const HRESULT window_hr = window ? S_OK : E_NOTIMPL;
            {
                static std::atomic<unsigned> failures{0};
                const unsigned n = failures.fetch_add(1, std::memory_order_relaxed) + 1;
                if (n <= 8 || (n & (n - 1)) == 0)
                    std::fprintf(stderr,
                                 "[rt] d3d12: title-placed buffer #%u (device slot 133) at %p + 0x%llx: own import "
                                 "failed (hr 0x%08lx); title-window slice %s (hr 0x%08lx)\n",
                                 n, address, static_cast<unsigned long long>(desc.Width),
                                 static_cast<unsigned long>(hr), SUCCEEDED(window_hr) ? "used" : "failed too",
                                 static_cast<unsigned long>(window_hr));
            }
            if (window) return d3d12_trace::result(method, hand_out(window, riid, out));
            log_once("a title-placed buffer (device slot 133) could not import its pages, so it is an ordinary buffer "
                     "the title's writes do not reach; HRESULT",
                     int(hr));
            // The last resort: a private buffer. The title's V#s still name its own pages (read through the window,
            // page by page), but copies and indirect arguments through this resource see the private copy. Every
            // one is logged and noted for PROJECTL6_CS_CAPTURE's backing column.
            const D3D12_HEAP_PROPERTIES fallback{D3D12_HEAP_TYPE_DEFAULT};
            const HRESULT fallback_hr = create_committed(&fallback, D3D12_HEAP_FLAG_NONE, &desc,
                                                         D3D12_RESOURCE_STATE_COMMON, 0, nullptr, riid, out);
            if (SUCCEEDED(fallback_hr) && out && *out)
                if (Resource* r = Resource::from<Resource>(static_cast<IUnknown*>(*out))) {
                    const std::uint64_t gpu = r->GetGPUVirtualAddress();
                    console_note_fallback_buffer(gpu, reinterpret_cast<std::uint64_t>(address), desc.Width);
                    std::fprintf(stderr, "[rt] d3d12: title-placed buffer at %p + 0x%llx is a PRIVATE copy (GPU VA "
                                 "0x%llx): its pages could not be imported, not even merged\n", address,
                                 static_cast<unsigned long long>(desc.Width), static_cast<unsigned long long>(gpu));
                }
            return d3d12_trace::result(method, fallback_hr);
        }
        return d3d12_trace::result(method, hand_out(resource, riid, out));
    }

    HRESULT STDMETHODCALLTYPE OpenExistingHeapFromFileMapping(HANDLE file_mapping, REFIID, void** out) override {
        constexpr auto method = "ID3D12Device3::OpenExistingHeapFromFileMapping";
        if (out) *out = nullptr;
        DWORD flags = 0;
        if (!file_mapping || !out || !GetHandleInformation(file_mapping, &flags))
            return d3d12_trace::result(method, E_INVALIDARG);
        log_once("OpenExistingHeapFromFileMapping (existing heaps are not supported)", 0);
        return d3d12_trace::result(method, E_NOTIMPL);
    }

    HRESULT STDMETHODCALLTYPE CreateLifetimeTracker(ID3D12LifetimeOwner* owner, REFIID, void** out) override {
        constexpr auto method = "ID3D12Device5::CreateLifetimeTracker";
        if (out) *out = nullptr;
        if (!owner || !out) return d3d12_trace::result(method, E_INVALIDARG);
        log_once("CreateLifetimeTracker (not supported)", 0);
        return d3d12_trace::result(method, E_NOTIMPL);
    }

    HRESULT STDMETHODCALLTYPE CreateHeap(const D3D12_HEAP_DESC* desc, REFIID riid, void** out) override {
        if (out) *out = nullptr;
        if (!desc) return E_INVALIDARG;
        if (const char* why = heap_desc_refusal(*desc)) {
            log_once((std::string("CreateHeap refused (") + why + "), heap type").c_str(), int(desc->Properties.Type));
            return E_INVALIDARG;
        }
        if (!state_.arena.mapped) {
            log_once("heaps need the GPU address arena (bufferDeviceAddress); heap size in KiB:",
                     int(desc->SizeInBytes / 1024));
            return E_NOTIMPL;
        }
        auto* heap = new Heap(state_, *desc);
        heap->attach_device(identity());
        if (!heap->reserved()) {
            log_once("GPU address arena full (raise PROJECTL6_ARENA_MB); heap size in KiB:", int(desc->SizeInBytes / 1024));
            heap->Release();
            return E_OUTOFMEMORY;
        }
        if (!out) {
            heap->Release();
            return S_FALSE;
        }
        return hand_out(heap, riid, out);
    }

    HRESULT STDMETHODCALLTYPE CreatePlacedResource(ID3D12Heap* heap_interface, UINT64 heap_offset,
                                                   const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                                   const D3D12_CLEAR_VALUE* clear, REFIID riid, void** out) override {
        return create_placed("ID3D12Device::CreatePlacedResource", heap_interface, heap_offset, desc, state, clear, 0,
                             nullptr, riid, out);
    }

    // Device8: the DESC1 placed variant without a castable list. A texture with a mip region gets the failure
    // answer, as on the PC runtime; a buffer's mip region is ignored.
    HRESULT STDMETHODCALLTYPE CreatePlacedResource1(ID3D12Heap* heap_interface, UINT64 heap_offset,
                                                    const D3D12_RESOURCE_DESC1* desc, D3D12_RESOURCE_STATES state,
                                                    const D3D12_CLEAR_VALUE* clear, REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device8::CreatePlacedResource1";
        if (out) *out = nullptr;
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        if (texture_mip_region(*desc)) return d3d12_trace::result(method, E_INVALIDARG);
        const D3D12_RESOURCE_DESC base = resource_desc(*desc);
        return create_placed(method, heap_interface, heap_offset, &base, state, clear, 0, nullptr, riid, out);
    }

    // Device10: an initial layout instead of a state, and the castable-format list, which the placed texture's
    // Vulkan image takes exactly as the committed path's does. A count with a null array is no list (as on the
    // PC runtime); the layer reports RelaxedFormatCastingSupported, so a real list is passed through.
    HRESULT STDMETHODCALLTYPE CreatePlacedResource2(ID3D12Heap* heap_interface, UINT64 heap_offset,
                                                    const D3D12_RESOURCE_DESC1* desc, D3D12_BARRIER_LAYOUT layout,
                                                    const D3D12_CLEAR_VALUE* clear, UINT32 castable_count,
                                                    const DXGI_FORMAT* castable, REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device10::CreatePlacedResource2";
        if (out) *out = nullptr;
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        if (texture_mip_region(*desc)) return d3d12_trace::result(method, E_INVALIDARG);
        const D3D12_RESOURCE_DESC base = resource_desc(*desc);
        if (const char* why = barrier_layout_refusal(base, layout)) {
            log_once((std::string(method) + " refused (" + why + "), layout").c_str(), int(layout));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        // An initial layout replaces the state, so the state rules are not this call's.
        return create_placed(method, heap_interface, heap_offset, &base, D3D12_RESOURCE_STATE_COMMON, clear,
                             castable_count, castable, riid, out);
    }

    // The placed path every CreatePlacedResource variant shares. A castable-format list reaches the placed
    // texture's Vulkan image as the committed path's does (create_committed): a buffer with a list is
    // E_INVALIDARG, and so is a format with no Vulkan mapping.
    // The arguments are answered as the host runtime answers them (d3d12_vulkan_device_test's
    // compare_placed_reserved, RTX 3060 / 610.88): the description, initial state and clear value rules
    // CreateCommittedResource has, then the placement: a buffer at a 64 KiB-aligned offset, a texture at a
    // multiple of its GetResourceAllocationInfo alignment (4 KiB for a small texture), in a heap aligned at least
    // as much, and the whole resource inside the heap. Only then is a null output E_UNEXPECTED, with nothing made.
    HRESULT create_placed(const char* method, ID3D12Heap* heap_interface, UINT64 heap_offset,
                          const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state, const D3D12_CLEAR_VALUE* clear,
                          UINT32 castable_count, const DXGI_FORMAT* castable, REFIID riid, void** out) {
        const AllocationScope allocating;
        const pl6::frame_times::OutsideScope pl6_outside{pl6::frame_times::kOutsideCreateResource};  // PROJECTL6_FRAME_TIMES
        if (out) *out = nullptr;
        auto* heap = Heap::from<Heap>(heap_interface);
        if (!heap || !desc) return d3d12_trace::result(method, E_INVALIDARG);
        if (heap->host_address()) {
            // An existing heap is not an arena range, and the placed path addresses resources by arena offset.
            log_once("a placed resource in an existing heap (OpenExistingHeapFromAddress) is not supported yet; "
                     "dimension",
                     int(desc->Dimension));
            return d3d12_trace::result(method, E_NOTIMPL);
        }
        if (castable_count && castable && desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            log_once("castable formats on a placed buffer are invalid; count", int(castable_count));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        // The description, state and clear value rules of a committed resource, but on a default heap: the heap's
        // DENY flags are checked against the resource below, and the host takes any initial state for a buffer in
        // an upload or readback heap (COPY_DEST in an upload heap, GENERIC_READ in a readback heap), where a
        // committed buffer must start in GENERIC_READ or COPY_DEST. UAV access is refused there all the same.
        const D3D12_HEAP_PROPERTIES default_heap{D3D12_HEAP_TYPE_DEFAULT};
        const char* why = committed_resource_refusal(default_heap, D3D12_HEAP_FLAG_NONE, *desc, state, clear,
                                                     acceleration_structures());
        const D3D12_HEAP_TYPE heap_type = heap->properties().Type;
        if (!why && (heap_type == D3D12_HEAP_TYPE_UPLOAD || heap_type == D3D12_HEAP_TYPE_READBACK) &&
            (desc->Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
            why = "UAV access in an upload or readback heap";
        if (why) {
            log_once((std::string(method) + " refused (" + why + "), dimension").c_str(), int(desc->Dimension));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        const bool tiled = is_tiled_layout(desc->Layout);
        const bool msaa = desc->SampleDesc.Count > 1;
        if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            if (heap->flags() & D3D12_HEAP_FLAG_DENY_BUFFERS) return d3d12_trace::result(method, E_INVALIDARG);
            if (heap_offset % D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT) {
                log_once("placed buffer offset not 64 KiB aligned:", int(heap_offset));
                return d3d12_trace::result(method, E_INVALIDARG);
            }
            if (desc->Width > heap->bytes() || heap_offset > heap->bytes() - desc->Width)
                return d3d12_trace::result(method, E_INVALIDARG);
        } else {
            if (heap->properties().Type == D3D12_HEAP_TYPE_UPLOAD ||
                heap->properties().Type == D3D12_HEAP_TYPE_READBACK)
                return d3d12_trace::result(method, E_INVALIDARG);
            const bool rt_ds = (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                              D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
            if (rt_ds && (heap->flags() & D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES))
                return d3d12_trace::result(method, E_INVALIDARG);
            if (!rt_ds && (heap->flags() & D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES))
                return d3d12_trace::result(method, E_INVALIDARG);
            if (tiled && desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
                desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D)
                return d3d12_trace::result(method, E_INVALIDARG);
            if (msaa && desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D)
                return d3d12_trace::result(method, E_INVALIDARG);
            // Extents, mips, samples, layout and alignment, as GetResourceAllocationInfo answers them (the sample
            // quality is the description rules' above, as in CreateCommittedResource).
            D3D12_RESOURCE_DESC checked = *desc;
            checked.SampleDesc.Quality = 0;
            // With console-sized answers (console_sized) the title places by those: their size and alignment.
            const D3D12_RESOURCE_ALLOCATION_INFO alloc = console_sized(checked, allocation(checked));
            if (alloc.SizeInBytes == UINT64_MAX || heap->alignment() < alloc.Alignment ||
                heap_offset % alloc.Alignment) {
                log_once("placed texture refused (size, alignment or room in the heap), dimension",
                         int(desc->Dimension));
                return d3d12_trace::result(method, E_INVALIDARG);
            }
            const UINT64 fit_bytes =
                (tiled || msaa || console_texture_sizes())
                    ? alloc.SizeInBytes
                    : min_placed_texture_bytes(checked, state_.texture_format(checked), alloc.Alignment,
                                               alloc.SizeInBytes);
            if (fit_bytes > heap->bytes() || heap_offset > heap->bytes() - fit_bytes) {
                log_once("placed texture refused (size, alignment or room in the heap), dimension",
                         int(desc->Dimension));
                return d3d12_trace::result(method, E_INVALIDARG);
            }
            if (tiled && static_cast<UINT>(desc->Layout) == kXboxTiledLayout) {
                log_once("placed resource with the Xbox tiled layout, as 64KB_UNDEFINED_SWIZZLE; dimension",
                         int(desc->Dimension));
            }
        }
        if (!out) return d3d12_trace::result(method, E_UNEXPECTED);
        const bool buffer = desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
        if (buffer && !heap->use_as_placed_resource(true)) {
            log_once("placed buffer refused: heap uses a separate allocation for sparse tiles", 1);
            return d3d12_trace::result(method, E_NOTIMPL);
        }
        // Only buffers are addressable, as in D3D12: a placed texture keeps a null VA and its own Vulkan image, which
        // create_texture makes for 1D, 2D and 3D alike (arrays and mips included), as for a committed texture.
        const VkDeviceSize placed_va = desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? heap->offset() + heap_offset : 0;
        auto* resource = new Resource(state_, *desc, heap->properties(), heap->flags(), placed_va);
        resource->attach_device(identity());
        HRESULT hr = E_NOTIMPL;
        if (buffer) {
            hr = resource->create_placed_buffer();
        } else {
            hr = S_OK;
            const Format format = state_.texture_format(*desc);
            if (format.format == VK_FORMAT_UNDEFINED) {
                hr = E_INVALIDARG;
            } else {
                std::vector<VkFormat> cast_formats;
                UINT cast_count = castable_count;
                const DXGI_FORMAT* cast_list = castable;
                console_srgb_pair(*desc, cast_count, cast_list);
                hr = castable_view_formats(format, cast_count, cast_list, cast_formats);
                if (SUCCEEDED(hr)) hr = resource->create_texture(format, cast_formats);
                if (SUCCEEDED(hr)) resource->keep_castable_formats(cast_count, cast_list);
            }
        }
        if (SUCCEEDED(hr) && !buffer && !heap->use_as_placed_resource(false)) {
            log_once("placed resource refused: heap uses a separate allocation for sparse tiles", 1);
            hr = E_NOTIMPL;
        }
        if (FAILED(hr)) {
            resource->Release();
            return d3d12_trace::result(method, hr);
        }
        return d3d12_trace::result(method, hand_out(resource, riid, out));
    }

    // Footprints for copies through a buffer: rows padded to D3D12_TEXTURE_DATA_PITCH_ALIGNMENT (512 for planar
    // depth-stencil), subresources placed at D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, block-compressed sizes rounded up to whole blocks, depth-stencil
    // formats as two planes. d3d12_vulkan_device_test compares every output with the PC runtime's.
    void STDMETHODCALLTYPE GetCopyableFootprints(const D3D12_RESOURCE_DESC* desc, UINT first, UINT count, UINT64 base,
                                                 D3D12_PLACED_SUBRESOURCE_FOOTPRINT* layouts, UINT* rows,
                                                 UINT64* row_sizes, UINT64* total) override {
        const auto fail = [&] {
            for (UINT i = 0; i < count; ++i) {
                if (layouts) std::memset(&layouts[i], 0xff, sizeof(layouts[i]));
                if (rows) rows[i] = ~0u;
                if (row_sizes) row_sizes[i] = ~0ull;
            }
            if (total) *total = ~0ull;
        };
        if (!desc || !xr_bias_compatible(*desc) || rgb96_refused(*desc)) return fail();
        const auto align = [](UINT64 value, UINT64 to) { return (value + to - 1) / to * to; };
        if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            // The PC runtime refuses any buffer field that isn't its one valid value (all measured on WARP, Width,
            // Height, Format, MipLevels 0, Layout and Count 0 also on an NVIDIA GPU). It doesn't look at Flags, so a
            // buffer with the render-target flag still gets its footprint (D3D-122).
            if (first != 0 || count != 1 || !desc->Width || desc->Height != 1 || desc->DepthOrArraySize != 1 ||
                desc->MipLevels != 1 || desc->Format != DXGI_FORMAT_UNKNOWN ||
                desc->Layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR || desc->SampleDesc.Count != 1 ||
                desc->SampleDesc.Quality != 0 ||
                (desc->Alignment && desc->Alignment != D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT))
                return fail();
            if (layouts) layouts[0] = {base, {DXGI_FORMAT_UNKNOWN, UINT(desc->Width), 1, 1,
                                              UINT(align(desc->Width, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT))}};
            if (rows) rows[0] = 1;
            if (row_sizes) row_sizes[0] = desc->Width;
            if (total) *total = desc->Width;
            return;
        }
        const bool volume = desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        const bool one_d = desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        if (!volume && !one_d && desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) {
            log_once("GetCopyableFootprints dimension not supported:", desc->Dimension);
            return fail();
        }
        if (one_d && desc->Height != 1) return fail();
        // Structural checks only, as measured on the PC runtime (D3D-122). Not allocation()'s: the footprint path
        // accepts extra mips, 2D ROW_MAJOR and Quality > 0 at one sample, and extent limits, alignment and
        // multisample quality differ between adapters, so those stay unchecked.
        const UINT samples = desc->SampleDesc.Count;
        const bool multisample_ok = desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc->MipLevels == 1 &&
                                    desc->Layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR && !(samples & (samples - 1)) &&
                                    (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                                    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL));
        if (!desc->Width || !desc->Height || !desc->DepthOrArraySize || !samples || (samples > 1 && !multisample_ok))
            return fail();
        const Format format = texture_storage_format(desc->Format, true);  // typeless depth families are planar either way
        UINT mips = desc->MipLevels;
        const UINT depth = volume ? desc->DepthOrArraySize : 1;
        if (!mips)
            for (UINT64 size = std::max<UINT64>({desc->Width, desc->Height, depth}); size; size >>= 1) ++mips;
        const UINT planes = (format.aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ? 2 : 1;
        const UINT per_plane = mips * (volume ? 1 : desc->DepthOrArraySize);
        if (!format.format || UINT64(first) + count > UINT64(per_plane) * planes) return fail();

        UINT64 offset = base, end = base;
        for (UINT i = 0; i < count; ++i) {
            const UINT index = first + i, plane = index / per_plane, mip = index % mips;
            const VkImageAspectFlags aspect =
                planes == 2 ? (plane ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT) : format.aspects;
            const pl6::BlockFormat block = footprint_block(format, aspect);
            if (!block.bytes) return fail();
            // D3D12 takes any MipLevels, and the PC runtime's own shifts wrap past the type's width: a 16x16 texture
            // with 40 mips reports subresource 32 as 1x16 and 33 as 1x8, a volume's depth likewise (measured on an
            // RTX 5060 Ti, compare_footprints). The masks give the same answers without shifting a 32-bit (or the
            // 64-bit Width) value by its width or more, which C++ leaves undefined.
            const UINT width = std::max<UINT>(1, UINT(desc->Width >> (mip & 63)));
            const UINT height = one_d ? 1 : std::max<UINT>(1, desc->Height >> (mip & 31));
            const UINT blocks_wide = (width + block.block - 1) / block.block;
            const UINT blocks_high = (height + block.block - 1) / block.block;
            const UINT64 row_size = UINT64(blocks_wide) * block.bytes;
            // Measured against the PC runtime (d3d12_vulkan_device_test): planar depth-stencil rows are padded to
            // 512 bytes, every other format's to D3D12_TEXTURE_DATA_PITCH_ALIGNMENT (256).
            const UINT pitch = UINT(align(row_size, planes == 2 ? 2 * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
                                                                : D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
            offset = align(offset, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
            DXGI_FORMAT footprint_format = desc->Format;
            if (planes == 2) footprint_format = plane ? DXGI_FORMAT_R8_TYPELESS : DXGI_FORMAT_R32_TYPELESS;
            const UINT slices = std::max(1u, depth >> (mip & 31));
            if (layouts)
                layouts[i] = {offset, {footprint_format, blocks_wide * block.block, blocks_high * block.block, slices, pitch}};
            if (rows) rows[i] = blocks_high;
            if (row_sizes) row_sizes[i] = row_size;
            const UINT64 total_rows = UINT64(blocks_high) * slices;
            end = offset + (total_rows - 1) * pitch + row_size;
            offset += total_rows * pitch;
        }
        if (total) *total = end - base;
    }

    // How much heap memory resources need and how to align them, for applications that suballocate heaps (section
    // 4.1). Buffers follow D3D12's fixed rule. A texture's size is what the Vulkan image it becomes needs, rounded up
    // to D3D12's alignment for it; the alignment itself is D3D12's, since placed textures bind their own memory
    // (section 4.2). Several resources are laid out one after another, each at its own alignment. An invalid
    // description gives SizeInBytes = UINT64_MAX, as on D3D12. d3d12_vulkan_device_test compares with the PC runtime.
    // A visible mask above 1 names a node the single-node adapter lacks: the same invalid answer, also for no
    // resources at all, and the per-resource array is left untouched (host runtime and WARP, measured).
    D3D12_RESOURCE_ALLOCATION_INFO STDMETHODCALLTYPE GetResourceAllocationInfo(
        UINT visible_mask, UINT count, const D3D12_RESOURCE_DESC* descs) override {
        if (visible_mask > 1) return kInvalidAllocation;
        return place(count, descs, [&](UINT i) { return descs[i]; }, nullptr);
    }
    D3D12_RESOURCE_ALLOCATION_INFO STDMETHODCALLTYPE GetResourceAllocationInfo1(
        UINT visible_mask, UINT count, const D3D12_RESOURCE_DESC* descs,
        D3D12_RESOURCE_ALLOCATION_INFO1* each) override {
        if (visible_mask > 1) return kInvalidAllocation;
        return place(count, descs, [&](UINT i) { return descs[i]; }, each);
    }
    D3D12_RESOURCE_ALLOCATION_INFO STDMETHODCALLTYPE GetResourceAllocationInfo2(
        UINT visible_mask, UINT count, const D3D12_RESOURCE_DESC1* descs,
        D3D12_RESOURCE_ALLOCATION_INFO1* each) override {
        if (visible_mask > 1) return kInvalidAllocation;
        return place(count, descs, [&](UINT i) {
            const D3D12_RESOURCE_DESC1& d = descs[i];
            if (d.SamplerFeedbackMipRegion.Width || d.SamplerFeedbackMipRegion.Height ||
                d.SamplerFeedbackMipRegion.Depth) {
                log_once("GetResourceAllocationInfo2 sampler feedback not supported, format", d.Format);
                return D3D12_RESOURCE_DESC{};  // an unknown dimension: invalid
            }
            return D3D12_RESOURCE_DESC{d.Dimension, d.Alignment, d.Width, d.Height, d.DepthOrArraySize,
                                       d.MipLevels, d.Format, d.SampleDesc, d.Layout, d.Flags};
        }, each);
    }

    template <typename FeatureData>
    static HRESULT write_supported_feature(const char* method, void* data, UINT size, BOOL supported) {
        if (size != sizeof(FeatureData)) return d3d12_trace::result(method, E_INVALIDARG);
        static_cast<FeatureData*>(data)->Supported = supported;
        return d3d12_trace::result(method, S_OK);
    }

    HRESULT STDMETHODCALLTYPE CheckFeatureSupport(D3D12_FEATURE feature, void* data, UINT size) override {
        constexpr auto method = "ID3D12Device::CheckFeatureSupport";
        log_once("CheckFeatureSupport feature", feature);
        if (!data) return d3d12_trace::result(method, E_INVALIDARG);
        constexpr VkSampleCountFlags d3d12_multisample_sample_counts =
            VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT | VK_SAMPLE_COUNT_8_BIT |
            VK_SAMPLE_COUNT_16_BIT | VK_SAMPLE_COUNT_32_BIT;
        switch (feature) {
        case D3D12_FEATURE_FEATURE_LEVELS: {
            if (size != sizeof(D3D12_FEATURE_DATA_FEATURE_LEVELS)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* levels = static_cast<D3D12_FEATURE_DATA_FEATURE_LEVELS*>(data);
            // The host (hardware and WARP) refuses an empty or missing list before reading it.
            if (!levels->NumFeatureLevels || !levels->pFeatureLevelsRequested)
                return d3d12_trace::result(method, E_INVALIDARG);
            D3D_FEATURE_LEVEL best = D3D_FEATURE_LEVEL(0);
            for (UINT i = 0; i < levels->NumFeatureLevels; ++i)
                if (levels->pFeatureLevelsRequested[i] <= D3D_FEATURE_LEVEL_12_1)
                    best = std::max(best, levels->pFeatureLevelsRequested[i]);
            levels->MaxSupportedFeatureLevel = best;  // 0 with DXGI_ERROR_UNSUPPORTED, as the host writes it
            if (!best) return d3d12_trace::result(method, DXGI_ERROR_UNSUPPORTED);
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_ARCHITECTURE:
        case D3D12_FEATURE_ARCHITECTURE1: {
            const bool v1 = feature == D3D12_FEATURE_ARCHITECTURE1;
            if (size != (v1 ? sizeof(D3D12_FEATURE_DATA_ARCHITECTURE1) : sizeof(D3D12_FEATURE_DATA_ARCHITECTURE)))
                return d3d12_trace::result(method, E_INVALIDARG);
            auto* arch = static_cast<D3D12_FEATURE_DATA_ARCHITECTURE1*>(data);
            const UINT node = arch->NodeIndex;
            if (node != 0) return d3d12_trace::result(method, E_INVALIDARG);
            // A discrete desktop GPU: not tile-based, no UMA. The console is UMA (question 11); the layer keeps
            // upload heaps host-visible, so the game's upload path still works.
            arch->TileBasedRenderer = FALSE;
            arch->UMA = FALSE;
            arch->CacheCoherentUMA = FALSE;
            if (v1) arch->IsolatedMMU = TRUE;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS: {
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS*>(data);
            *opts = {};
            opts->DoublePrecisionFloatShaderOps = TRUE;
            opts->OutputMergerLogicOp = TRUE;
            opts->MinPrecisionSupport = D3D12_SHADER_MIN_PRECISION_SUPPORT_NONE;
            opts->TiledResourcesTier = D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED;
            opts->ResourceBindingTier = D3D12_RESOURCE_BINDING_TIER_3;  // Bindless descriptor indexing supported
            opts->PSSpecifiedStencilRefSupported = TRUE;
            opts->TypedUAVLoadAdditionalFormats = TRUE;
            opts->ROVsSupported = TRUE;
            opts->ConservativeRasterizationTier = state_.conservative_raster_tier;
            opts->MaxGPUVirtualAddressBitsPerResource = 40;
            opts->StandardSwizzle64KBSupported = FALSE;
            opts->CrossNodeSharingTier = D3D12_CROSS_NODE_SHARING_TIER_NOT_SUPPORTED;
            opts->CrossAdapterRowMajorTextureSupported = FALSE;
            opts->VPAndRTArrayIndexFromAnyShaderFeedingRasterizerSupportedWithoutGSEmulation = TRUE;
            opts->ResourceHeapTier = D3D12_RESOURCE_HEAP_TIER_1;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS1: {
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS1)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS1*>(data);
            const DeviceState::SubgroupFacts& facts = state_.subgroup_facts();
            *opts = {};
            opts->WaveOps = facts.wave_ops;
            opts->WaveLaneCountMin = facts.lane_min;
            opts->WaveLaneCountMax = facts.lane_max;
            // D3D12 counts every lane of the device here, and Vulkan has no such number. This is one full wave
            // (section 4.1): a game that sizes work from it plans for less parallelism than the GPU has, not more.
            opts->TotalLaneCount = facts.lane_max;
            opts->ExpandedComputeResourceStates = TRUE;  // Vulkan has no resource states to expand
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS8: {
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS8)) return d3d12_trace::result(method, E_INVALIDARG);
            // Vulkan BC image extents are in texels; only the transfer footprints round up to blocks.
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS8*>(data);
            opts->UnalignedBlockTexturesSupported = state_.info.texture_compression_bc;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS2: {
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS2)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS2*>(data);
            *opts = {};
            opts->DepthBoundsTestSupported = FALSE;
            opts->ProgrammableSamplePositionsTier = D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_NOT_SUPPORTED;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS3: {
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS3)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS3*>(data);
            *opts = {};
            opts->CopyQueueTimestampQueriesSupported = FALSE;
            // Only typeless resources set VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT.
            opts->CastingFullyTypedFormatSupported = FALSE;
            opts->WriteBufferImmediateSupportFlags = D3D12_COMMAND_LIST_SUPPORT_FLAG_NONE;
            opts->ViewInstancingTier = D3D12_VIEW_INSTANCING_TIER_NOT_SUPPORTED;
            opts->BarycentricsSupported = FALSE;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS4: {
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS4)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS4*>(data);
            *opts = {};
            // GetResourceAllocationInfo implements D3D12_SMALL_MSAA_RESOURCE_PLACEMENT_ALIGNMENT (64 KiB).
            opts->MSAA64KBAlignedTextureSupported = TRUE;
            opts->SharedResourceCompatibilityTier = D3D12_SHARED_RESOURCE_COMPATIBILITY_TIER_0;
            opts->Native16BitShaderOpsSupported = FALSE;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS5: {
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS5)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS5*>(data);
            *opts = {};
            opts->SRVOnlyTiledResourceTier3 = FALSE;
            opts->RenderPassesTier = D3D12_RENDER_PASS_TIER_0;
            opts->RaytracingTier = D3D12_RAYTRACING_TIER_NOT_SUPPORTED;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS7: {
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS7)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS7*>(data);
            *opts = {};
            // Tier 1 is mesh PSOs and DispatchMesh, on VK_EXT_mesh_shader. Amplification shaders are part of the tier
            // but refused at PSO creation (the game has none); OPTIONS9's mesh statistics and full-range render
            // target array index stay FALSE.
            opts->MeshShaderTier =
                state_.info.mesh_shader ? D3D12_MESH_SHADER_TIER_1 : D3D12_MESH_SHADER_TIER_NOT_SUPPORTED;
            opts->SamplerFeedbackTier = D3D12_SAMPLER_FEEDBACK_TIER_NOT_SUPPORTED;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS9: {
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS9)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS9*>(data);
            *opts = {};
            opts->MeshShaderPipelineStatsSupported = FALSE;
            opts->MeshShaderSupportsFullRangeRenderTargetArrayIndex = FALSE;
            opts->AtomicInt64OnTypedResourceSupported = FALSE;
            opts->AtomicInt64OnGroupSharedSupported = FALSE;
            opts->DerivativesInMeshAndAmplificationShadersSupported = FALSE;
            opts->WaveMMATier = D3D12_WAVE_MMA_TIER_NOT_SUPPORTED;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS11: {
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS11)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS11*>(data);
            *opts = {};
            opts->AtomicInt64OnDescriptorHeapResourceSupported = FALSE;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS13: {
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS13)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS13*>(data);
            *opts = {};
            opts->UnrestrictedBufferTextureCopyPitchSupported = FALSE;
            opts->UnrestrictedVertexElementAlignmentSupported = FALSE;
            opts->InvertedViewportHeightFlipsYSupported = FALSE;
            opts->InvertedViewportDepthFlipsZSupported = FALSE;
            opts->TextureCopyBetweenDimensionsSupported = FALSE;
            opts->AlphaBlendFactorSupported = FALSE;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS14: {
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS14)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS14*>(data);
            *opts = {};
            opts->AdvancedTextureOpsSupported = FALSE;
            opts->WriteableMSAATexturesSupported = FALSE;
            opts->IndependentFrontAndBackStencilRefMaskSupported = FALSE;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS15: {
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS15)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS15*>(data);
            *opts = {};
            opts->TriangleFanSupported = FALSE;
            opts->DynamicIndexBufferStripCutSupported = FALSE;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS16: {
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS16)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS16*>(data);
            *opts = {};
            opts->DynamicDepthBiasSupported = FALSE;
            opts->GPUUploadHeapSupported = FALSE;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS12: {
            // Vulkan 1.3's VkImageFormatListCreateInfo gives a mutable image the same relaxed format casting that
            // D3D12's castable-format lists describe. The layer also implements enhanced barriers (Barrier).
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS12)) return E_INVALIDARG;
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS12*>(data);
            *opts = {};
            opts->MSPrimitivesPipelineStatisticIncludesCulledPrimitives = D3D12_TRI_STATE_UNKNOWN;
            opts->EnhancedBarriersSupported = TRUE;
            opts->RelaxedFormatCastingSupported = TRUE;
            return S_OK;
        }
        case D3D12_FEATURE_D3D12_OPTIONS17: {
            // Non-normalized samplers are core Vulkan (unnormalizedCoordinates), with the restrictions
            // CreateSampler2 checks. No manual write tracking, as the RTX 4090 answers too.
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS17)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS17*>(data);
            *opts = {};
            opts->NonNormalizedCoordinateSamplersSupported = TRUE;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS18: {
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS18)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS18*>(data);
            *opts = {};
            opts->RenderPassesValid = FALSE;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_D3D12_OPTIONS19: {
            if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS19)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS19*>(data);
            *opts = {};
            opts->MismatchingOutputDimensionsSupported = FALSE;
            opts->SupportedSampleCountsWithNoOutputs = state_.no_output_sample_counts;
            opts->PointSamplingAddressesNeverRoundUp = FALSE;
            opts->RasterizerDesc2Supported = FALSE;
            opts->NarrowQuadrilateralLinesSupported = FALSE;
            opts->AnisoFilterWithPointMipSupported = state_.info.sampler_anisotropy ? TRUE : FALSE;
            opts->MaxSamplerDescriptorHeapSize = D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE;
            opts->MaxSamplerDescriptorHeapSizeWithStaticSamplers = D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE;
            opts->MaxViewDescriptorHeapSize = D3D12_MAX_SHADER_VISIBLE_DESCRIPTOR_HEAP_SIZE_TIER_2;
            opts->ComputeOnlyCustomHeapSupported = FALSE;
            return d3d12_trace::result(method, S_OK);
        }
        case compat::kFeatureOptions20: {
            if (size != sizeof(compat::FeatureDataOptions20)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<compat::FeatureDataOptions20*>(data);
            *opts = {};
            opts->ComputeOnlyWriteWatchSupported = FALSE;
            opts->RecreateAtTier = compat::kRecreateAtTierNotSupported;
            return d3d12_trace::result(method, S_OK);
        }
        case compat::kFeatureOptions21: {
            if (size != sizeof(compat::FeatureDataOptions21)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* opts = static_cast<compat::FeatureDataOptions21*>(data);
            *opts = {};
            opts->WorkGraphsTier = compat::kWorkGraphsTierNotSupported;
            opts->ExecuteIndirectTier = compat::kExecuteIndirectTier1_0;
            opts->SampleCmpGradientAndBiasSupported = FALSE;
            opts->ExtendedCommandInfoSupported = FALSE;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT: {
            if (size != sizeof(D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* va = static_cast<D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT*>(data);
            // The console and PC BDA support 48-bit GPU virtual addresses (section 4.1).
            va->MaxGPUVirtualAddressBitsPerResource = 40;
            va->MaxGPUVirtualAddressBitsPerProcess = 48;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_FORMAT_INFO: {
            if (size != sizeof(D3D12_FEATURE_DATA_FORMAT_INFO)) return E_INVALIDARG;
            auto* info = static_cast<D3D12_FEATURE_DATA_FORMAT_INFO*>(data);
            // Plane count describes the DXGI layout even when the backend cannot create the texture.
            switch (info->Format) {
            case DXGI_FORMAT_R32G8X24_TYPELESS:
            case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
            case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
            case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
            case DXGI_FORMAT_R24G8_TYPELESS:
            case DXGI_FORMAT_D24_UNORM_S8_UINT:
            case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
            case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
            case DXGI_FORMAT_NV12:
            case DXGI_FORMAT_P010:
            case DXGI_FORMAT_P016:
            case DXGI_FORMAT_NV11:
                info->PlaneCount = 2;
                break;
            case DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE:
            case DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE:
            case DXGI_FORMAT_A4B4G4R4_UNORM:
                info->PlaneCount = 1;
                break;
            default:
                // Native D3D12 accepts UNKNOWN but rejects R1_UNORM and the gaps in the enum.
                if (UINT(info->Format) > DXGI_FORMAT_B4G4R4A4_UNORM || info->Format == DXGI_FORMAT_R1_UNORM)
                    return E_INVALIDARG;
                info->PlaneCount = 1;
            }
            return S_OK;
        }
        case D3D12_FEATURE_FORMAT_SUPPORT: {
            if (size != sizeof(D3D12_FEATURE_DATA_FORMAT_SUPPORT)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* fs = static_cast<D3D12_FEATURE_DATA_FORMAT_SUPPORT*>(data);
            fs->Support1 = D3D12_FORMAT_SUPPORT1_NONE;
            fs->Support2 = D3D12_FORMAT_SUPPORT2_NONE;
            // The host runtime's format table (compare_invalid_arguments, "format support:"): a value it has no entry
            // for is E_FAIL, not unsupported: past B4G4R4A4_UNORM (115) up to 188, which includes the planar video
            // formats P208/V208/V408 (130-132), and from 192 up; 189-191 are the sampler-feedback formats and
            // A4B4G4R4. UNKNOWN is a buffer format (raw and structured buffers).
            const UINT format_value = static_cast<UINT>(fs->Format);
            if (format_value > static_cast<UINT>(DXGI_FORMAT_B4G4R4A4_UNORM) &&
                (format_value < 189 || format_value > 191))
                return d3d12_trace::result(method, E_FAIL);
            if (fs->Format == DXGI_FORMAT_UNKNOWN) {
                fs->Support1 = D3D12_FORMAT_SUPPORT1_BUFFER;
                return d3d12_trace::result(method, S_OK);
            }
            const Format fmt = texture_storage_format(fs->Format, false);
            const Format depth_fmt = vulkan_format(fs->Format, true);
            VkFormat vk_fmt = fmt.format != VK_FORMAT_UNDEFINED ? fmt.format : depth_fmt.format;
            // Report what creation makes: a D24 texture on a GPU without Vulkan D24 (AMD) is a D32_SFLOAT_S8_UINT
            // image (texture_format), so its features are D32S8's. Asking D24 itself gave Support1 = 0 there,
            // although CreateCommittedResource(ALLOW_DEPTH_STENCIL) succeeds.
            if (vk_fmt == VK_FORMAT_D24_UNORM_S8_UINT && !state_.depth_usable(vk_fmt))
                vk_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
            if (vk_fmt == VK_FORMAT_UNDEFINED || !state_.format_properties) {
                return d3d12_trace::result(method, DXGI_ERROR_UNSUPPORTED);
            }
            if (fs->Format == DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM) {
                // The host reports this display format as 2D, display, cast-within-bit-layout, back-buffer-cast and
                // video-processor output, and no shader reads. The layer has the 2D resource and the bit-compatible
                // view cast; it has no display scan-out or video processor, so it reports only what it provides.
                fs->Support1 = D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT;
                return S_OK;
            }
            VkFormatProperties props{};
            state_.format_properties(state_.info.physical, vk_fmt, &props);
            VkFormatFeatureFlags optimal = props.optimalTilingFeatures;
            VkFormatFeatureFlags buffer = props.bufferFeatures;
            if (fmt.rgb96) {
                // Textures are RGBA32 images that are sampled and copied, nothing else yet (no render target,
                // no unordered access: creation refuses them). Buffers hold the real 12-byte format; the PC
                // runtime (WARP) has no typed unordered access of these formats, in buffers either.
                optimal &= VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
                VkFormatProperties narrow{};
                state_.format_properties(state_.info.physical, rgb96_named_format(vk_fmt), &narrow);
                buffer = narrow.bufferFeatures &
                         ~VkFormatFeatureFlags(VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT |
                                               VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT);
            }

            D3D12_FORMAT_SUPPORT1 s1 = D3D12_FORMAT_SUPPORT1_NONE;
            D3D12_FORMAT_SUPPORT2 s2 = D3D12_FORMAT_SUPPORT2_NONE;

            if (fs->Format == DXGI_FORMAT_A8_UNORM) {
                if (optimal & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) {
                    fs->Support1 = D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_TEXTURECUBE |
                                   D3D12_FORMAT_SUPPORT1_SHADER_LOAD;
                    if (optimal & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)
                        fs->Support1 |= D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE | D3D12_FORMAT_SUPPORT1_SHADER_GATHER;
                    VkImageFormatProperties limits{};
                    const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                    if (state_.image_format_properties &&
                        state_.image_format_properties(state_.info.physical, vk_fmt, VK_IMAGE_TYPE_2D,
                                                       VK_IMAGE_TILING_OPTIMAL, usage, 0, &limits) == VK_SUCCESS &&
                        limits.maxMipLevels > 1)
                        fs->Support1 |= D3D12_FORMAT_SUPPORT1_MIP;
                }
                return d3d12_trace::result(method, S_OK);
            }

            // D3D12 disallows typed buffer views for the RGBA8 and BGRA8 sRGB formats (including BGRX8).
            // Vulkan can still advertise buffer features for their backing formats.
            if (buffer != 0 && vk_fmt != VK_FORMAT_R8G8B8A8_SRGB && vk_fmt != VK_FORMAT_B8G8R8A8_SRGB)
                s1 |= D3D12_FORMAT_SUPPORT1_BUFFER;
            // Only what CreateGraphicsPipelineState's input layouts accept (vertex_format): R8/R16 SNORM and SINT
            // have Vulkan vertex support but no input-layout mapping yet.
            VkFormat vertex_vk = VK_FORMAT_UNDEFINED;
            UINT vertex_bytes = 0;
            if ((buffer & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT) && vertex_format(fs->Format, vertex_vk, vertex_bytes))
                s1 |= D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER;
            if (fs->Format == DXGI_FORMAT_R16_UINT || fs->Format == DXGI_FORMAT_R32_UINT)
                s1 |= D3D12_FORMAT_SUPPORT1_IA_INDEX_BUFFER;

            if (optimal & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) {
                s1 |= D3D12_FORMAT_SUPPORT1_TEXTURE1D | D3D12_FORMAT_SUPPORT1_TEXTURE2D |
                      D3D12_FORMAT_SUPPORT1_TEXTURE3D | D3D12_FORMAT_SUPPORT1_TEXTURECUBE |
                      D3D12_FORMAT_SUPPORT1_SHADER_LOAD;
            }
            if (buffer & VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT) {
                s1 |= D3D12_FORMAT_SUPPORT1_SHADER_LOAD;
            }
            if (optimal & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) {
                s1 |= D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE;
            }
            if (optimal & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) {
                s1 |= D3D12_FORMAT_SUPPORT1_RENDER_TARGET;
                // A D3D12 multisample resolve needs the same image usages as texture_create_info(): colour
                // attachment plus transfer source/destination (and the ordinary sampled usage).
                VkImageFormatProperties image_properties{};
                const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                const VkImageCreateFlags flags = fmt.typeless ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
                if (state_.image_format_properties &&
                    state_.image_format_properties(state_.info.physical, vk_fmt, VK_IMAGE_TYPE_2D,
                                                   VK_IMAGE_TILING_OPTIMAL, usage, flags, &image_properties) == VK_SUCCESS &&
                    (image_properties.sampleCounts & d3d12_multisample_sample_counts)) {
                    s1 |= D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET |
                          D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE;
                    if ((optimal & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) && !fmt.typeless &&
                        fmt.aspects == VK_IMAGE_ASPECT_COLOR_BIT && pl6::gfx10::format_from_vulkan(vk_fmt) &&
                        state_.bindless && state_.bindless->supports_ms_class(DeviceState::numeric_class(vk_fmt)))
                        s1 |= D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD;
                }
            }
            if (optimal & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT) {
                s1 |= D3D12_FORMAT_SUPPORT1_BLENDABLE;
            }
            if (optimal & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
                s1 |= D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL;
            }
            // B8G8R8X8 has no typed UAV in D3D12 (texture_format refuses it), whatever the BGRA8 image could do.
            if (!alpha_unused(fs->Format) && ((optimal & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) ||
                                              (buffer & VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT))) {
                s1 |= D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
                // A typed UAV texture read is not a storage-image read: the translator reads it through the
                // texture's sampled binding with the T#'s numeric type (rdna2spirv.py image_read_typed), so a
                // format that can be stored can be read. Typed buffer UAVs share the store side's limits: the layer
                // creates no buffer UAV views yet, and rdna2spirv.py FORMATS decodes only some buffer formats.
                s2 |= D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE | D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD;
                // Image atomics go through the r32ui storage view, which an R32_UINT UAV view gets
                // (StorageViews::r32ui). Today that is 2D UAVs only: the translator's image atomics cover 2D and 3D,
                // the bindless set has r32ui slots for those two, and the layer creates no 3D UAV views yet. There
                // is no image_atomic_swap, so no exchange.
                if (vk_fmt == VK_FORMAT_R32_UINT && (optimal & VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT)) {
                    s2 |= D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS |
                          D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE |
                          D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_SIGNED_MIN_OR_MAX |
                          D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX;
                }
            }
            {
                // D3D12's per-format rules, as native D3D12 reports them (RX 9070 XT, AMD 26.11.2, and WARP):
                // the Vulkan feature bits above say what the image can do, not what D3D12 lets the format do.
                const Format& chosen = fmt.format != VK_FORMAT_UNDEFINED ? fmt : depth_fmt;
                const bool depth = (chosen.aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;
                const bool block_compressed = vk_fmt >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && vk_fmt <= VK_FORMAT_BC7_SRGB_BLOCK;
                // Gathers read the sampled view like a sample does (OpImageGather); the host reports one with the other.
                if (s1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE) s1 |= D3D12_FORMAT_SUPPORT1_SHADER_GATHER;
                // A mip chain where the image can have one (asked with its sampled or depth-stencil usage).
                if (s1 & (D3D12_FORMAT_SUPPORT1_TEXTURE1D | D3D12_FORMAT_SUPPORT1_TEXTURE2D |
                          D3D12_FORMAT_SUPPORT1_TEXTURE3D | D3D12_FORMAT_SUPPORT1_TEXTURECUBE |
                          D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL)) {
                    const VkImageUsageFlags usage = depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                                          : VK_IMAGE_USAGE_SAMPLED_BIT;
                    VkImageFormatProperties limits{};
                    if (state_.image_format_properties &&
                        state_.image_format_properties(state_.info.physical, vk_fmt, VK_IMAGE_TYPE_2D,
                                                       VK_IMAGE_TILING_OPTIMAL, usage,
                                                       chosen.typeless ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0,
                                                       &limits) == VK_SUCCESS &&
                        limits.maxMipLevels > 1)
                        s1 |= D3D12_FORMAT_SUPPORT1_MIP;
                    // Depth formats multisample as depth-stencil targets; the colour-attachment check above never
                    // sees them. Same usages as MULTISAMPLE_QUALITY_LEVELS and resource creation ask for.
                    if (depth && !chosen.typeless && (s1 & D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL) &&
                        state_.image_format_properties &&
                        state_.image_format_properties(state_.info.physical, vk_fmt, VK_IMAGE_TYPE_2D,
                                                       VK_IMAGE_TILING_OPTIMAL,
                                                       VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                                           VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                                       0, &limits) == VK_SUCCESS &&
                        (limits.sampleCounts & d3d12_multisample_sample_counts))
                        s1 |= D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET;
                }
                // No resolve of integer formats (ResolveSubresource takes float, UNORM and SNORM only).
                if (DeviceState::numeric_class(vk_fmt) != 0) s1 &= ~D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE;
                // Block-compressed textures are 2D, 3D or cubes: 1D has no 4x4 blocks.
                if (block_compressed) s1 &= ~D3D12_FORMAT_SUPPORT1_TEXTURE1D;
                // Depth formats are 2D and cube resources whose shaders read and write them through a colour view
                // (R32_FLOAT, R24_UNORM_X8_TYPELESS, ...): not 3D, not shader resources or UAVs themselves (NVIDIA
                // gives D32_SFLOAT and D16_UNORM STORAGE_IMAGE). Native D3D12 also allows 1D, but the layer refuses
                // 1D depth-stencil resources (CreateCommittedResource).
                if (depth) {
                    s1 &= ~(D3D12_FORMAT_SUPPORT1_TEXTURE1D | D3D12_FORMAT_SUPPORT1_TEXTURE3D | D3D12_FORMAT_SUPPORT1_SHADER_LOAD |
                            D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE | D3D12_FORMAT_SUPPORT1_SHADER_GATHER |
                            D3D12_FORMAT_SUPPORT1_BUFFER | D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER |
                            D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW);
                    s2 = D3D12_FORMAT_SUPPORT2_NONE;
                }
                // A TYPELESS format is only storage: views give it a type, so it is a texture with mips and
                // nothing a view would do (no buffer, shader, render-target or UAV use of its own).
                if (chosen.typeless) {
                    s1 &= D3D12_FORMAT_SUPPORT1_TEXTURE1D | D3D12_FORMAT_SUPPORT1_TEXTURE2D |
                          D3D12_FORMAT_SUPPORT1_TEXTURE3D | D3D12_FORMAT_SUPPORT1_TEXTURECUBE |
                          D3D12_FORMAT_SUPPORT1_MIP;
                    s2 = D3D12_FORMAT_SUPPORT2_NONE;
                }
            }
            if (fs->Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP && state_.r9g9b9e5_uav_emulated) {
                s1 |= D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
                // Reads go through the sampled E5B9G9R9 view, like every typed UAV read (see above).
                s2 |= D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE | D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD;
            }
            if (fs->Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP) {
                // Keep the native attachment and resolve bits. Blending and shader multisample loads remain masked.
                s1 &= ~(D3D12_FORMAT_SUPPORT1_BLENDABLE | D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL |
                        D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD);
            }
            fs->Support1 = s1;
            fs->Support2 = s2;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS: {
            if (size != sizeof(D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* levels = static_cast<D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS*>(data);
            // RTX 5070 / 621.14/621.24: a format outside the runtime's table (and R1_UNORM) fails with the caller's
            // output untouched; a known format clears it before the sample count is checked.
            const UINT format_id = UINT(levels->Format);
            if (levels->Format == DXGI_FORMAT_R1_UNORM ||
                !(format_id <= DXGI_FORMAT_B4G4R4A4_UNORM ||
                  (format_id >= DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE &&
                   format_id <= DXGI_FORMAT_A4B4G4R4_UNORM)))
                return d3d12_trace::result(method, E_FAIL);
            levels->NumQualityLevels = 0;
            // TILED_RESOURCE asks about tiled (reserved, 64KB_UNDEFINED_SWIZZLE) textures. Measured natively on an
            // RX 7800 XT, a Radeon iGPU and WARP: 1x and 4x keep the plain answer, every other count has none, and a
            // format without a tile shape (96-bit) has none at any count. That is GetResourceAllocationInfo's rule
            // here (tiled MSAA is 4x only). 128-bit formats at 4x: the AMD drivers answer 0, WARP and the RTX 5070 Ti
            // allocate them; this follows the latter, as the allocation path does.
            // RTX 5070 / 621.14: undefined flag bits are ignored; bad counts fail, known formats have 1x.
            const bool tiled = (levels->Flags & D3D12_MULTISAMPLE_QUALITY_LEVELS_FLAG_TILED_RESOURCE) != 0;
            if (levels->SampleCount == 0 || levels->SampleCount > D3D12_MAX_MULTISAMPLE_SAMPLE_COUNT)
                return d3d12_trace::result(method, E_FAIL);
            Format format = texture_storage_format(levels->Format, false);
            if (levels->SampleCount == 1) {
                levels->NumQualityLevels = tiled && format.rgb96 ? 0 : 1;
                return d3d12_trace::result(method, S_OK);
            }
            if ((levels->SampleCount & (levels->SampleCount - 1)) != 0)
                return d3d12_trace::result(method, S_OK);
            const bool alpha_only = levels->Format == DXGI_FORMAT_A8_UNORM;
            if (alpha_only && levels->SampleCount != 1) return d3d12_trace::result(method, S_OK);
            if (levels->Format == DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM && levels->SampleCount != 1)
                return d3d12_trace::result(method, S_OK);  // single-sample 2D only; no quality levels
            if (format.aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
                D3D12_RESOURCE_DESC depth_desc{};
                depth_desc.Format = levels->Format;
                depth_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
                format = state_.texture_format(depth_desc);  // includes the D24-to-D32 fallback used by creation
            }
            if (format.format == VK_FORMAT_UNDEFINED || !state_.image_format_properties)
                return d3d12_trace::result(method, S_OK);
            if (format.rgb96) return d3d12_trace::result(method, S_OK);  // no 96-bit render targets yet

            // Vulkan exposes one standard sample pattern per supported count, so each supported count maps to
            // one D3D12 quality level (quality index 0). Query the matching colour or depth/stencil attachment
            // usage, plus the transfer and sampled usages used by the resource implementation.
            VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                      VK_IMAGE_USAGE_SAMPLED_BIT;
            if (format.aspects & VK_IMAGE_ASPECT_COLOR_BIT) {
                if (!alpha_only) usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            } else if (format.aspects & VK_IMAGE_ASPECT_DEPTH_BIT)
                usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            else
                return d3d12_trace::result(method, DXGI_ERROR_UNSUPPORTED);
            const VkImageCreateFlags flags = format.typeless ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
            VkImageFormatProperties image_properties{};
            const VkResult result = state_.image_format_properties(state_.info.physical, format.format,
                                                                   VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                                                                   usage, flags, &image_properties);
            const VkSampleCountFlagBits samples = VkSampleCountFlagBits(levels->SampleCount);
            if (result == VK_SUCCESS && (image_properties.sampleCounts & samples))
                levels->NumQualityLevels = 1;
            if (tiled && levels->SampleCount != 1 && levels->SampleCount != 4) levels->NumQualityLevels = 0;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_SHADER_MODEL: {
            if (size != sizeof(D3D12_FEATURE_DATA_SHADER_MODEL)) return E_INVALIDARG;
            auto* model = static_cast<D3D12_FEATURE_DATA_SHADER_MODEL*>(data);
            // Measured against the host PC runtime: a request above the supported model is clamped down to it, 5.1
            // is echoed because it is D3D12's own baseline (WARP and the RTX 5070 both answer it with S_OK), and a
            // value below it is refused with E_INVALIDARG (0x5f crashed the host, so the test does not probe it).
            // Refuse the same way instead of echoing an unrepresentable value back: below 5.1, and between 5.1 and
            // 6.0, where no runtime defines a model (0x52-0x5f; E_INVALIDARG on the host runtime of an RTX 5070).
            const UINT requested = static_cast<UINT>(model->HighestShaderModel);
            if (requested < D3D_SHADER_MODEL_5_1 ||
                (requested > D3D_SHADER_MODEL_5_1 && requested < D3D_SHADER_MODEL_6_0))
                return E_INVALIDARG;
            if (model->HighestShaderModel > kHighestShaderModel) model->HighestShaderModel = kHighestShaderModel;
            return S_OK;
        }
        case D3D12_FEATURE_ROOT_SIGNATURE: {
            if (size != sizeof(D3D12_FEATURE_DATA_ROOT_SIGNATURE)) return E_INVALIDARG;
            auto* root = static_cast<D3D12_FEATURE_DATA_ROOT_SIGNATURE*>(data);
            // 1.0 to 1.2 are defined (1.2 by number: not every SDK names it). The host refuses anything else and leaves
            // the value alone (RTX 4070 Laptop 621.24 and WARP), so only 1.2 is clamped.
            const UINT requested = static_cast<UINT>(root->HighestVersion);
            if (requested < static_cast<UINT>(D3D_ROOT_SIGNATURE_VERSION_1_0) || requested > 0x3) return E_INVALIDARG;
            if (root->HighestVersion > kHighestRootSignatureVersion)
                root->HighestVersion = kHighestRootSignatureVersion;
            return S_OK;
        }
        case D3D12_FEATURE_PROTECTED_RESOURCE_SESSION_SUPPORT: {
            if (size != sizeof(D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_SUPPORT))
                return d3d12_trace::result(method, E_INVALIDARG);
            auto* prot = static_cast<D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_SUPPORT*>(data);
            prot->Support = D3D12_PROTECTED_RESOURCE_SESSION_SUPPORT_FLAG_NONE;
            if (prot->NodeIndex != 0) return d3d12_trace::result(method, E_INVALIDARG);
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_PROTECTED_RESOURCE_SESSION_TYPE_COUNT: {
            if (size != sizeof(D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_TYPE_COUNT))
                return d3d12_trace::result(method, E_INVALIDARG);
            auto* prot_count = static_cast<D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_TYPE_COUNT*>(data);
            if (prot_count->NodeIndex != 0) return d3d12_trace::result(method, E_INVALIDARG);
            prot_count->Count = 0;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_PROTECTED_RESOURCE_SESSION_TYPES: {
            if (size != sizeof(D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_TYPES))
                return d3d12_trace::result(method, E_INVALIDARG);
            const auto* prot_types = static_cast<const D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_TYPES*>(data);
            // Zero protected resource session types exist, so only Count == 0 on node 0 matches TYPE_COUNT.
            if (prot_types->NodeIndex != 0 || prot_types->Count != 0)
                return d3d12_trace::result(method, E_INVALIDARG);
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_SHADER_CACHE: {
            if (size != sizeof(D3D12_FEATURE_DATA_SHADER_CACHE)) return d3d12_trace::result(method, E_INVALIDARG);
            static_cast<D3D12_FEATURE_DATA_SHADER_CACHE*>(data)->SupportFlags = D3D12_SHADER_CACHE_SUPPORT_NONE;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_COMMAND_QUEUE_PRIORITY: {
            if (size != sizeof(D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY))
                return d3d12_trace::result(method, E_INVALIDARG);
            auto* prio = static_cast<D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY*>(data);
            prio->PriorityForTypeIsSupported = FALSE;
            if (UINT(prio->CommandListType) > D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE ||
                (prio->Priority != D3D12_COMMAND_QUEUE_PRIORITY_NORMAL &&
                 prio->Priority != D3D12_COMMAND_QUEUE_PRIORITY_HIGH &&
                 prio->Priority != D3D12_COMMAND_QUEUE_PRIORITY_GLOBAL_REALTIME))
                return d3d12_trace::result(method, E_INVALIDARG);
            // DIRECT/COMPUTE/COPY report NORMAL only: all VkQueues share priority 1.0f (HIGH has no distinct scheduling)
            // and GLOBAL_REALTIME is refused in CreateCommandQueue.
            const bool supported_type = prio->CommandListType == D3D12_COMMAND_LIST_TYPE_DIRECT ||
                                        prio->CommandListType == D3D12_COMMAND_LIST_TYPE_COMPUTE ||
                                        prio->CommandListType == D3D12_COMMAND_LIST_TYPE_COPY;
            const bool supported_priority = prio->Priority == D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
            prio->PriorityForTypeIsSupported = (supported_type && supported_priority) ? TRUE : FALSE;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_EXISTING_HEAPS:
            return write_supported_feature<D3D12_FEATURE_DATA_EXISTING_HEAPS>(
                method, data, size, state_.get_host_pointer_properties ? TRUE : FALSE);
        case D3D12_FEATURE_SERIALIZATION: {
            if (size != sizeof(D3D12_FEATURE_DATA_SERIALIZATION)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* ser = static_cast<D3D12_FEATURE_DATA_SERIALIZATION*>(data);
            ser->HeapSerializationTier = D3D12_HEAP_SERIALIZATION_TIER_0;
            if (ser->NodeIndex != 0) return d3d12_trace::result(method, E_INVALIDARG);
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_CROSS_NODE: {
            if (size != sizeof(D3D12_FEATURE_DATA_CROSS_NODE)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* cross = static_cast<D3D12_FEATURE_DATA_CROSS_NODE*>(data);
            cross->SharingTier = D3D12_CROSS_NODE_SHARING_TIER_NOT_SUPPORTED;
            cross->AtomicShaderInstructions = FALSE;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_DISPLAYABLE: {
            if (size != sizeof(D3D12_FEATURE_DATA_DISPLAYABLE)) return d3d12_trace::result(method, E_INVALIDARG);
            auto* disp = static_cast<D3D12_FEATURE_DATA_DISPLAYABLE*>(data);
            disp->DisplayableTexture = FALSE;
            disp->SharedResourceCompatibilityTier = D3D12_SHARED_RESOURCE_COMPATIBILITY_TIER_0;
            return d3d12_trace::result(method, S_OK);
        }
        case D3D12_FEATURE_QUERY_META_COMMAND:
            // EnumerateMetaCommands reports 0 meta-commands, so any query is rejected (as on host D3D12).
            return d3d12_trace::result(method, E_INVALIDARG);
        case compat::kFeaturePredication:
            return write_supported_feature<compat::FeatureSupportFlag>(
                method, data, size, state_.info.conditional_rendering ? TRUE : FALSE);
        case compat::kFeatureApplicationSpecificDriverState:
            return write_supported_feature<compat::FeatureSupportFlag>(method, data, size, FALSE);
        case compat::kFeatureBytecodeBypassHashSupported:
            return write_supported_feature<compat::FeatureSupportFlag>(method, data, size, FALSE);
        default:
            // Not answered yet. The log above lists every query; answers are added as the trace asks for them.
            return d3d12_trace::result(method, E_INVALIDARG);
        }
    }

private:
    IUnknown* identity() { return outer_ ? outer_ : static_cast<ID3D12Device*>(this); }

    static constexpr D3D12_RESOURCE_ALLOCATION_INFO kInvalidAllocation{UINT64_MAX,
                                                                       D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT};
    // Saturates at the last multiple of `to` instead of wrapping, as the PC runtime's totals do.
    static UINT64 align_up(UINT64 value, UINT64 to) {
        return value > UINT64_MAX - (to - 1) ? UINT64_MAX / to * to : (value + to - 1) / to * to;
    }

    // Lays `count` resources out one after another; `each` (optional) gets every resource's offset, size and
    // alignment. As on the PC runtime, the total is rounded up to the largest alignment (1 for no resources) and
    // saturates near 2^64 rather than wrapping.
    template<class Desc, class Get>
    D3D12_RESOURCE_ALLOCATION_INFO place(UINT count, const Desc* descs, Get get,
                                         D3D12_RESOURCE_ALLOCATION_INFO1* each) {
        D3D12_RESOURCE_ALLOCATION_INFO total{0, 1};
        bool failed = count && !descs;
        for (UINT i = 0; i < count; ++i) {
            const D3D12_RESOURCE_ALLOCATION_INFO one =
                failed ? kInvalidAllocation : console_sized(get(i), allocation(get(i)));
            failed = failed || one.SizeInBytes == UINT64_MAX;
            if (failed) {
                if (each) each[i] = {UINT64_MAX, one.Alignment, UINT64_MAX};
                continue;
            }
            const UINT64 offset = align_up(total.SizeInBytes, one.Alignment);
            if (each) each[i] = {offset, one.Alignment, one.SizeInBytes};
            total = {one.SizeInBytes > UINT64_MAX - offset ? UINT64_MAX : offset + one.SizeInBytes,
                     std::max(total.Alignment, one.Alignment)};
        }
        return failed ? kInvalidAllocation
                      : D3D12_RESOURCE_ALLOCATION_INFO{align_up(total.SizeInBytes, total.Alignment), total.Alignment};
    }

    // Console-sized texture answers (PROJECTL6_CONSOLE_TEXTURE_SIZES=1, on by default for Series S,
    // PROJECTL6_DEVICE_TYPE=6): GetResourceAllocationInfo answers a non-tiled texture with its texel payload (the
    // footprint min_placed_texture_bytes sums) at 64 KiB alignment, MSAA included, instead of the Vulkan driver's size
    // (compression and padding) and D3D12's 4 MiB MSAA alignment. The Series S title sums these answers for the peak
    // of its render graph's transient textures, every one rounded up to the largest alignment (RVA 0x1a0da90), and
    // asks 320 MiB (80 x 4 MiB) of a 297 MiB pool (int3 at RVA 0x2473e88); the pool then runs dry and a texture create
    // returns null (the crash at RVA 0x1647238, a 384x384 "waterfogatlas"). A placed texture has its own Vulkan image,
    // so the heap only needs the payload (CreatePlacedResource checks that much), at 64 KiB offsets in this mode.
    static bool console_texture_sizes() {
        static const bool on = [] {
            char v[8] = {}, t[8] = {};
            if (pl6_env::GetA("PROJECTL6_CONSOLE_TEXTURE_SIZES", v, sizeof v)) return v[0] == '1';
            return pl6_env::GetA("PROJECTL6_DEVICE_TYPE", t, sizeof t) && std::atoi(t) == 6;
        }();
        return on;
    }

    D3D12_RESOURCE_ALLOCATION_INFO console_sized(const D3D12_RESOURCE_DESC& desc,
                                                 D3D12_RESOURCE_ALLOCATION_INFO pc) const {
        if (!console_texture_sizes() || pc.SizeInBytes == UINT64_MAX ||
            desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER || is_tiled_layout(desc.Layout))
            return pc;
        constexpr UINT64 align_64k = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
        const Format format = state_.texture_format(desc);
        if (!format.format) return pc;
        const UINT samples = std::max<UINT>(1, desc.SampleDesc.Count);
        D3D12_RESOURCE_DESC one = desc;
        one.SampleDesc.Count = 1;
        UINT64 payload = min_placed_texture_bytes(one, format, align_64k, UINT64_MAX);
        if (payload == UINT64_MAX || payload > UINT64_MAX / samples) return pc;
        payload = align_up(payload * samples, align_64k);
        const UINT64 alignment = std::min<UINT64>(pc.Alignment, align_64k);
        if (payload >= pc.SizeInBytes && alignment == pc.Alignment) return pc;
        const D3D12_RESOURCE_ALLOCATION_INFO console{std::min(payload, pc.SizeInBytes), alignment};
        static std::atomic<unsigned> shown{0};
        const unsigned n = shown.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 12 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: console texture size #%u: %llux%ux%u mips %u format %d samples %u flags 0x%x: "
                         "%llu KiB at %llu KiB alignment instead of %llu KiB at %llu KiB\n", n,
                         static_cast<unsigned long long>(desc.Width), desc.Height, unsigned(desc.DepthOrArraySize),
                         unsigned(desc.MipLevels), int(desc.Format), samples, unsigned(desc.Flags),
                         static_cast<unsigned long long>(console.SizeInBytes >> 10),
                         static_cast<unsigned long long>(console.Alignment >> 10),
                         static_cast<unsigned long long>(pc.SizeInBytes >> 10),
                         static_cast<unsigned long long>(pc.Alignment >> 10));
        return console;
    }

    // One resource's size and alignment, or kInvalidAllocation for a description D3D12 (or this device) rejects.
    D3D12_RESOURCE_ALLOCATION_INFO allocation(const D3D12_RESOURCE_DESC& desc) const {
        constexpr UINT64 align_4k = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT,
                         align_64k = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
                         align_msaa_64k = D3D12_SMALL_MSAA_RESOURCE_PLACEMENT_ALIGNMENT,
                         align_msaa_4m = D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT;
        constexpr D3D12_RESOURCE_FLAGS attachment =
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            // Host D3D12 accepts ALLOW_RENDER_TARGET, ALLOW_CROSS_ADAPTER, UAV, DENY_SHADER_RESOURCE,
            // RAYTRACING_ACCELERATION_STRUCTURE and 0x400 on buffers; refuses ALLOW_DEPTH_STENCIL,
            // ALLOW_SIMULTANEOUS_ACCESS, VIDEO_DECODE_REFERENCE_ONLY and other flags (D3D-467).
            constexpr UINT buffer_flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS |
                                          D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE |
                                          D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER |
                                          D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE | 0x400;
            if (!desc.Width || desc.Width > UINT64_MAX - align_64k || desc.Height != 1 || desc.DepthOrArraySize != 1 ||
                desc.MipLevels != 1 || desc.Format != DXGI_FORMAT_UNKNOWN || desc.SampleDesc.Count != 1 ||
                desc.SampleDesc.Quality != 0 || desc.Layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR ||
                (desc.Alignment && desc.Alignment != align_64k) || (UINT(desc.Flags) & ~buffer_flags))
                return kInvalidAllocation;
            return {align_up(desc.Width, align_64k), align_64k};
        }
        const bool volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        const bool one_d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        if (!volume && !one_d && desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) {
            if (desc.Dimension != D3D12_RESOURCE_DIMENSION_UNKNOWN)
                log_once("GetResourceAllocationInfo dimension not supported:", desc.Dimension);
            return kInvalidAllocation;
        }
        if (one_d && desc.Height != 1) return kInvalidAllocation;
        const UINT samples = desc.SampleDesc.Count, depth = volume ? desc.DepthOrArraySize : 1;
        const UINT64 max_extent =
            volume ? D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION : D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION;
        const UINT max_layers =
            volume ? D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION : D3D12_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION;
        if (!desc.Width || !desc.Height || !desc.DepthOrArraySize || desc.Width > max_extent ||
            desc.Height > max_extent || desc.DepthOrArraySize > max_layers || !samples || samples > D3D12_MAX_MULTISAMPLE_SAMPLE_COUNT ||
            (samples & (samples - 1)) || (samples > 1 && desc.SampleDesc.Quality != 0) ||
            desc.Layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR)
            return kInvalidAllocation;
        const UINT16 full = full_mips(desc.Width, desc.Height, depth);
        D3D12_RESOURCE_DESC resolved = desc;
        if (!resolved.MipLevels) resolved.MipLevels = full;
        if (resolved.MipLevels > full) return kInvalidAllocation;
        const bool depth_stencil = desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        if ((desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) && !depth_stencil)
            return kInvalidAllocation;
        if (samples > 1 && (volume || one_d || resolved.MipLevels != 1 || !(desc.Flags & attachment) ||
                            (desc.Flags & attachment) == attachment ||
                            (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)))
            return kInvalidAllocation;
        // The PC runtime: simultaneous access only single-sampled and without depth-stencil, and no volume depth.
        if (((desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS) && (depth_stencil || samples > 1)) ||
            (volume && depth_stencil))
            return kInvalidAllocation;
        const bool tiled = is_tiled_layout(desc.Layout);
        if (tiled) {
            if (one_d || (samples > 1 && samples != 4)) return kInvalidAllocation;
            if (desc.Alignment && desc.Alignment != align_64k) return kInvalidAllocation;
        } else if (desc.Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN) {
            log_once("GetResourceAllocationInfo layout as UNKNOWN:", desc.Layout);
        }

        const Format format = state_.texture_format(desc);
        if (!format.format) {
            log_once("GetResourceAllocationInfo format not supported yet:", desc.Format);
            return kInvalidAllocation;
        }
        VkMemoryRequirements need{};
        const TextureCreateInfo create(resolved, format, state_.color_attachment_usable(format.format));
        if (!state_.memory_requirements(create.info, need)) return kInvalidAllocation;
        if (tiled) {
            pl6::ResourceTiling tiling;
            if (!resource_tiling(resolved, tiling)) return kInvalidAllocation;
            return {UINT64(tiling.total_tiles) * pl6::tile_size_in_bytes, align_64k};
        }

        // D3D12's alignment: 64 KiB, or 4 MiB with MSAA, unless the description asks for a small one (4 KiB, 64 KiB
        // with MSAA). 4 KiB needs the top mip of one array slice to fit in 16 tiles of 4 KiB and the resource not to
        // be a render target or depth buffer; mips and array slices don't count. If it doesn't qualify, the PC
        // runtime calls the description invalid rather than answering with 64 KiB. The MSAA 64 KiB alignment has no
        // size limit there. Both measured in d3d12_vulkan_device_test.
        UINT64 alignment = 0;
        if (samples > 1) {
            if (desc.Alignment && desc.Alignment != align_msaa_64k && desc.Alignment != align_msaa_4m)
                return kInvalidAllocation;
            alignment = desc.Alignment ? desc.Alignment : align_msaa_4m;
        } else {
            if (desc.Alignment && desc.Alignment != align_4k && desc.Alignment != align_64k) return kInvalidAllocation;
            if (desc.Alignment == align_4k && ((desc.Flags & attachment) || !small_tiles_fit(desc, format, need.size)))
                return kInvalidAllocation;
            alignment = desc.Alignment ? desc.Alignment : align_64k;
        }
        return {align_up(need.size, alignment), alignment};
    }

    // Whether 16 tiles of 4 KiB (pl6::small_tile_shape; 4096 bytes of a row for 1D) cover the top mip of one
    // array slice, the PC runtime's test for D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT.
    static bool small_tiles_fit(const D3D12_RESOURCE_DESC& desc, const Format& format, VkDeviceSize vulkan_size) {
        const pl6::BlockFormat block = pl6::block_format(format.format, VK_IMAGE_ASPECT_COLOR_BIT);
        const bool volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        pl6::TileShape shape = pl6::small_tile_shape(volume, block.bytes);
        if (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && shape.width) shape = {4096 / block.bytes, 1, 1};
        // shortcut: untileable element sizes (3- and 12-byte formats) keep the whole-resource 64 KiB test; measure
        // them on the PC runtime if a game asks for one.
        if (!shape.width) return vulkan_size <= D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
        const auto tiles = [](UINT64 texels, UINT64 per_block, UINT64 per_tile) {
            return ((texels + per_block - 1) / per_block + per_tile - 1) / per_tile;
        };
        return tiles(desc.Width, block.block, shape.width) * tiles(desc.Height, block.block, shape.height) *
                   tiles(volume ? desc.DepthOrArraySize : 1, 1, shape.depth) <= 16;
    }

    // Strict lower bound on the heap bytes a non-tiled single-sample texture needs: sums uncompressed texel/block
    // payload across subresources and rounds to `alignment`, capped at `fallback` (Vulkan allocation size). Avoids
    // rejecting host-valid placed textures when Vulkan driver padding exceeds D3D12's GetResourceAllocationInfo.
    static UINT64 min_placed_texture_bytes(const D3D12_RESOURCE_DESC& desc, const Format& format, UINT64 alignment,
                                           UINT64 fallback) {
        const VkImageAspectFlags aspect =
            (format.aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? VK_IMAGE_ASPECT_DEPTH_BIT : format.aspects;
        const pl6::BlockFormat block = footprint_block(format, aspect);
        if (!block.bytes || !alignment) return fallback;
        const bool volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        const bool one_d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        const UINT depth = volume ? desc.DepthOrArraySize : 1;
        const UINT slices = volume ? 1 : desc.DepthOrArraySize;
        const UINT mips = desc.MipLevels ? desc.MipLevels : full_mips(desc.Width, desc.Height, depth);
        UINT64 per_slice = 0;
        for (UINT m = 0; m < mips; ++m) {
            const UINT64 w = std::max<UINT64>(1, desc.Width >> m);
            const UINT64 h = one_d ? 1 : std::max<UINT64>(1, desc.Height >> m);
            const UINT64 d = volume ? std::max<UINT64>(1, depth >> m) : 1;
            const UINT64 bw = (w + block.block - 1) / block.block;
            const UINT64 bh = (h + block.block - 1) / block.block;
            if (bw > UINT64_MAX / bh) return fallback;
            const UINT64 blocks = bw * bh;
            if (blocks > UINT64_MAX / d) return fallback;
            const UINT64 count = blocks * d;
            if (count > UINT64_MAX / block.bytes) return fallback;
            const UINT64 mip_bytes = count * block.bytes;
            if (per_slice > UINT64_MAX - mip_bytes) return fallback;
            per_slice += mip_bytes;
        }
        if (slices && per_slice > UINT64_MAX / slices) return fallback;
        const UINT64 total = per_slice * slices;
        if (total > UINT64_MAX - (alignment - 1)) return fallback;
        return std::min(fallback, align_up(total, alignment));
    }

    // Writes the view's T# into the slot and makes sure set 0 and the hash table know it. A view that cannot be
    // shown leaves the slot a null descriptor.
    void write_image_descriptor(const Resource& resource, const TextureView& view,
                                D3D12_CPU_DESCRIPTOR_HANDLE destination, bool storage) {
        pl6::gfx10::Image image{};
        if (!image_descriptor(resource, view, image)) return;
        const pl6::gfx10::ImageWords words = pl6::gfx10::encode(image);
        resource.note_filed();
        const bool registered = state_.bind_image(words, image, resource.image(), resource.format(),
                                                  resource.aspects(), storage, resource.has_view_format_list(),
                                                  resource.r9g9b9e5_as_r32_uint(), resource.e5_views());
        if (registered && resource.sparse_image()) state_.context->note_shader_image(resource.id());
        if (pl6::gfx10::multisampled(image.type) && !registered) return;
        std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
    }

    // Validation shared by CreateCommittedResource and CreateCommittedResource3; internal callers pass null `method`
    // to skip trace recording.
    HRESULT create_committed_validated(const char* method, const D3D12_HEAP_PROPERTIES* heap,
                                       D3D12_HEAP_FLAGS heap_flags, const D3D12_RESOURCE_DESC* desc,
                                       D3D12_RESOURCE_STATES state, const D3D12_CLEAR_VALUE* clear,
                                       UINT32 castable_count, const DXGI_FORMAT* castable, REFIID riid, void** out) {
        const auto finish = [&](HRESULT hr) { return method ? d3d12_trace::result(method, hr) : hr; };
        const pl6::frame_times::OutsideScope pl6_outside{pl6::frame_times::kOutsideCreateResource, method != nullptr};  // PROJECTL6_FRAME_TIMES (nested in create_reserved: not top)
        if (out) *out = nullptr;
        if (!heap || !desc) return finish(E_INVALIDARG);
        if (const char* why = committed_resource_refusal(*heap, heap_flags, *desc, state, clear,
                                                         acceleration_structures())) {
            log_once((std::string(method ? method : "CreateCommittedResource") + " refused (" + why + "), dimension")
                         .c_str(),
                     int(desc->Dimension));
            return finish(E_INVALIDARG);
        }
        // The sample quality is checked above as the host does it here: CreateCommittedResource accepts a quality on a
        // 1x texture while GetResourceAllocationInfo requires 0; the other texture checks stay shared with allocation.
        D3D12_RESOURCE_DESC checked = *desc;
        if (checked.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) checked.SampleDesc.Quality = 0;
        if (desc->Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && allocation(checked).SizeInBytes == UINT64_MAX) {
            log_once((std::string(method ? method : "CreateCommittedResource") +
                      " refused (texture size, mips, samples or alignment), dimension")
                         .c_str(),
                     int(desc->Dimension));
            return finish(E_INVALIDARG);
        }
        return finish(create_committed(heap, heap_flags, desc, state, castable_count, castable, riid, out));
    }

    // Shared by CreateCommittedResource, CreateCommittedResource3 and CreateReservedResource*. A castable-format list
    // is only meaningful on textures; the layer reports RelaxedFormatCastingSupported, so each format is mapped and
    // handed to Vulkan as a VkImageFormatListCreateInfo. A nonzero count with a null list is no list, as on the PC
    // runtime.
    HRESULT create_committed(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                             const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES initial_state,
                             UINT32 castable_count, const DXGI_FORMAT* castable, REFIID riid, void** out) {
        const AllocationScope allocating;
        if (out) *out = nullptr;
        if (!heap || !desc) return E_INVALIDARG;
        if (castable_count && castable && desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            log_once("castable formats on a buffer are invalid; count", int(castable_count));
            return E_INVALIDARG;
        }
        auto* resource = new Resource(state_, *desc, *heap, heap_flags);
        resource->attach_device(identity());
        HRESULT hr = E_NOTIMPL;
        if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            hr = desc->SampleDesc.Count == 1 && desc->SampleDesc.Quality == 0
                     ? resource->create_buffer(initial_state)
                     : E_INVALIDARG;
        } else if (desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE1D &&
                   desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
                   desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D) {
            log_once("committed resource dimension not supported:", desc->Dimension);
        } else if (desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && desc->Height != 1) {
            log_once("1D texture height must be 1:", int(desc->Height));
            hr = E_INVALIDARG;
        } else if (desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D &&
                   (desc->Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) {
            log_once("volume depth-stencil resources not supported, flags:", int(desc->Flags));
        } else if (heap->Type == D3D12_HEAP_TYPE_UPLOAD || heap->Type == D3D12_HEAP_TYPE_READBACK) {
            hr = E_INVALIDARG;  // D3D12 places textures on default heaps unless they are row-major
        } else if (const UINT samples = desc->SampleDesc.Count;
                   !samples || samples > D3D12_MAX_MULTISAMPLE_SAMPLE_COUNT ||
                   (samples > 1 && desc->SampleDesc.Quality &&
                    desc->SampleDesc.Quality != DXGI_STANDARD_MULTISAMPLE_QUALITY_PATTERN &&
                    desc->SampleDesc.Quality != DXGI_CENTER_MULTISAMPLE_QUALITY_PATTERN) ||
                   (samples > 1 && ((samples & (samples - 1)) || desc->MipLevels != 1 ||
                                    desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
                                    !(desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                                     D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))))) {
            hr = E_INVALIDARG;  // D3D12: nonzero power-of-two sample count up to 32; MSAA needs a single-mip 2D attachment
        } else {
            hr = S_OK;
            const Format format = state_.texture_format(*desc);
            if (format.format == VK_FORMAT_UNDEFINED) {
                log_once("texture format not supported yet:", desc->Format);
                hr = E_INVALIDARG;
            } else {
                std::vector<VkFormat> cast_formats;
                UINT cast_count = castable_count;
                const DXGI_FORMAT* cast_list = castable;
                console_srgb_pair(*desc, cast_count, cast_list);
                hr = castable_view_formats(format, cast_count, cast_list, cast_formats);
                if (SUCCEEDED(hr)) hr = resource->create_texture(format, cast_formats);
                if (SUCCEEDED(hr)) resource->keep_castable_formats(cast_count, cast_list);
            }
        }
        if (FAILED(hr)) {
            resource->Release();
            return hr;
        }
        if (!out) {  // a capability check: D3D12 allows a null output
            resource->Release();
            return S_FALSE;
        }
        return hand_out(resource, riid, out);
    }

    // GetAdapterLuid's answer, and how queues read the clocks: calibrated timestamps when the caller enabled the
    // extension and the GPU calibrates its DEVICE domain against QueryPerformanceCounter, else the queue family's
    // timestamp queries.
    void query_luid_and_clock(PFN_vkGetDeviceProcAddr get_device) {
        const VulkanDeviceInfo& info = state_.info;
        const auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties2"));
        if (properties2) {
            VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
            VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
            properties2(info.physical, &properties);
            static_assert(sizeof(LUID) == VK_LUID_SIZE);
            if (id.deviceLUIDValid) std::memcpy(&state_.luid, id.deviceLUID, sizeof(LUID));
        }
        if (!state_.luid.LowPart && !state_.luid.HighPart) log_once("the Vulkan driver reports no device LUID;", 0);

        state_.clock.get_device_proc = get_device;
        const auto families_of = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            info.get_instance_proc(info.instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
        if (families_of) {
            std::uint32_t count = 0;
            families_of(info.physical, &count, nullptr);
            std::vector<VkQueueFamilyProperties> families(count);
            families_of(info.physical, &count, families.data());
            if (info.queue_family < count)
                state_.clock.timestamp_valid_bits = families[info.queue_family].timestampValidBits;
        }
        if (!info.calibrated_timestamps) return;
        // The KHR names first; the EXT ones are aliases with the same signatures.
        auto domains_of = reinterpret_cast<PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR>(
            info.get_instance_proc(info.instance, "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR"));
        auto calibrated = reinterpret_cast<PFN_vkGetCalibratedTimestampsKHR>(
            get_device(info.device, "vkGetCalibratedTimestampsKHR"));
        if (!domains_of || !calibrated) {
            domains_of = reinterpret_cast<PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR>(
                info.get_instance_proc(info.instance, "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT"));
            calibrated = reinterpret_cast<PFN_vkGetCalibratedTimestampsKHR>(
                get_device(info.device, "vkGetCalibratedTimestampsEXT"));
        }
        if (!domains_of || !calibrated) return;
        std::uint32_t count = 0;
        domains_of(info.physical, &count, nullptr);
        std::vector<VkTimeDomainKHR> domains(count);
        domains_of(info.physical, &count, domains.data());
        const auto has = [&](VkTimeDomainKHR domain) {
            return std::find(domains.begin(), domains.end(), domain) != domains.end();
        };
        if (has(VK_TIME_DOMAIN_DEVICE_KHR) && has(VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR))
            state_.clock.calibrated = calibrated;
        else
            log_once("calibrated timestamps lack the DEVICE or QueryPerformanceCounter domain; domains:", int(count));
    }

    // D3D12's layout rules for reserved resources. Use sparse backing for buffers and compatible color textures.
    // The arguments are answered as the host runtime answers them (d3d12_vulkan_device_test's
    // compare_placed_reserved, RTX 3060 / 610.88): the description, initial state and clear value rules of a
    // committed resource on a default heap, the reserved layouts below, and only then E_UNEXPECTED for a null
    // output, with nothing made.
    HRESULT create_reserved(const char* method, const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                            const D3D12_CLEAR_VALUE* clear, UINT32 castable_count, const DXGI_FORMAT* castable,
                            REFIID riid, void** out) {
        const pl6::frame_times::OutsideScope pl6_outside{pl6::frame_times::kOutsideCreateResource};  // PROJECTL6_FRAME_TIMES
        if (out) *out = nullptr;
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        if (castable_count && castable && desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            log_once("castable formats on a reserved buffer are invalid; count", int(castable_count));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        D3D12_RESOURCE_DESC backing = *desc;
        const D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
        if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            if (desc->Layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR) return d3d12_trace::result(method, E_INVALIDARG);
        } else {
            if (static_cast<UINT>(desc->Layout) == kXboxTiledLayout) {
                log_once("reserved resource with the Xbox tiled layout, as 64KB_UNDEFINED_SWIZZLE; dimension",
                         desc->Dimension);
            } else if (desc->Layout != D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE) {
                return d3d12_trace::result(method, E_INVALIDARG);  // 64KB_STANDARD_SWIZZLE too: CheckFeatureSupport reports it unsupported
            }
            backing.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
            pl6::ResourceTiling tiling;
            backing.MipLevels = std::max<UINT16>(desc->MipLevels, 1);  // any count: only the format is checked here
            if (!resource_tiling(backing, tiling)) {
                log_once("reserved texture format has no tile shape:", desc->Format);
                return d3d12_trace::result(method, E_INVALIDARG);
            }
            backing.MipLevels = desc->MipLevels;
        }
        if (const char* why = committed_resource_refusal(heap, D3D12_HEAP_FLAG_NONE, backing, state, clear,
                                                         acceleration_structures())) {
            log_once((std::string(method) + " refused (" + why + "), dimension").c_str(), int(desc->Dimension));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        if (desc->Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
            // Extents, mips and samples, as the committed backing below checks them (GetResourceAllocationInfo).
            D3D12_RESOURCE_DESC checked = backing;
            checked.SampleDesc.Quality = 0;
            if (allocation(checked).SizeInBytes == UINT64_MAX) return d3d12_trace::result(method, E_INVALIDARG);
        }
        if (!out) return d3d12_trace::result(method, E_UNEXPECTED);
        ID3D12Resource* resource = nullptr;
        HRESULT hr = S_OK;
        if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && state_.sparse_buffer_memory_types) {
            auto* sparse = new Resource(state_, backing, heap, D3D12_HEAP_FLAG_NONE);
            sparse->attach_device(identity());
            hr = sparse->create_sparse_buffer();
            if (FAILED(hr)) {
                sparse->Release();
                return d3d12_trace::result(method, hr);
            }
            resource = sparse;
        } else if (state_.sparse_image_tiles && backing.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
                   backing.Format == DXGI_FORMAT_R8G8B8A8_UNORM && backing.Width && backing.Width <= UINT32_MAX &&
                   backing.Height && backing.DepthOrArraySize == 1 && backing.MipLevels == 1 &&
                   backing.SampleDesc.Count == 1 && !backing.SampleDesc.Quality &&
                   backing.Flags == D3D12_RESOURCE_FLAG_NONE && !clear && !castable_count) {
            auto* sparse = new Resource(state_, backing, heap, D3D12_HEAP_FLAG_NONE);
            sparse->attach_device(identity());
            hr = sparse->create_sparse_image();
            if (SUCCEEDED(hr)) resource = sparse;
            else {
                sparse->Release();
                if (hr != E_NOTIMPL) return d3d12_trace::result(method, hr);
            }
        }
        if (!resource) {
            hr = create_committed_validated(nullptr, &heap, D3D12_HEAP_FLAG_NONE, &backing, D3D12_RESOURCE_STATE_COMMON,
                                            clear, castable_count, castable, IID_PPV_ARGS(&resource));
        }
        if (FAILED(hr)) return d3d12_trace::result(method, hr);
        Resource::from<Resource>(resource)->make_reserved(desc->Layout);
        hr = resource->QueryInterface(riid, out);
        resource->Release();
        return d3d12_trace::result(method, hr);
    }

    // The tiling of a reserved resource's description; false for formats without a tile shape (three- and
    // twelve-byte texels, two-plane depth-stencil).
    static bool resource_tiling(const D3D12_RESOURCE_DESC& desc, pl6::ResourceTiling& out) {
        pl6::TilingDesc tiling{};
        tiling.width = desc.Width;
        tiling.height = desc.Height;
        tiling.depth_or_layers = desc.DepthOrArraySize;
        tiling.mips = desc.MipLevels;
        if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            tiling.kind = pl6::TiledKind::buffer;
            return pl6::resource_tiling(tiling, out);
        }
        if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D)
            return false;
        tiling.kind = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? pl6::TiledKind::texture3d
                                                                           : pl6::TiledKind::texture2d;
        const Format format = vulkan_format(desc.Format, false);
        if (!format.format || (format.aspects & VK_IMAGE_ASPECT_STENCIL_BIT)) return false;
        if (format.rgb96) return false;  // the tile shape of a 12-byte texel is not measured
        const pl6::BlockFormat block = pl6::block_format(format.format, format.aspects);
        tiling.element_bytes = block.bytes;
        tiling.block = block.block;
        tiling.samples = desc.SampleDesc.Count;
        return pl6::resource_tiling(tiling, out);
    }

    // Host image copies are used only on images in GENERAL (D3D12's COMMON), so GENERAL must be a layout the
    // device copies from and to on the host. Vulkan requires it to be; check rather than assume.
    void load_host_image_copy(PFN_vkGetDeviceProcAddr get_device) {
        const VkDevice dev = state_.info.device;
        const auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            state_.info.get_instance_proc(state_.info.instance, "vkGetPhysicalDeviceProperties2"));
        state_.format_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties2>(
            state_.info.get_instance_proc(state_.info.instance, "vkGetPhysicalDeviceFormatProperties2"));
        const auto to_image = reinterpret_cast<PFN_vkCopyMemoryToImageEXT>(get_device(dev, "vkCopyMemoryToImageEXT"));
        const auto to_memory = reinterpret_cast<PFN_vkCopyImageToMemoryEXT>(get_device(dev, "vkCopyImageToMemoryEXT"));
        const auto transition =
            reinterpret_cast<PFN_vkTransitionImageLayoutEXT>(get_device(dev, "vkTransitionImageLayoutEXT"));
        if (!properties2 || !state_.format_properties2 || !to_image || !to_memory || !transition) {
            std::fprintf(stderr, "[rt] d3d12: VK_EXT_host_image_copy entry points missing; using staging copies\n");
            return;
        }
        VkPhysicalDeviceHostImageCopyPropertiesEXT host{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &host};
        properties2(state_.info.physical, &properties);
        std::vector<VkImageLayout> src(host.copySrcLayoutCount), dst(host.copyDstLayoutCount);
        host.pCopySrcLayouts = src.data();
        host.pCopyDstLayouts = dst.data();
        properties2(state_.info.physical, &properties);
        const auto general = [](const std::vector<VkImageLayout>& layouts) {
            return std::find(layouts.begin(), layouts.end(), VK_IMAGE_LAYOUT_GENERAL) != layouts.end();
        };
        if (!general(src) || !general(dst)) {
            std::fprintf(stderr, "[rt] d3d12: host image copies do not accept GENERAL; using staging copies\n");
            return;
        }
        state_.copy_memory_to_image = to_image;
        state_.copy_image_to_memory = to_memory;
        state_.transition_image_layout = transition;
    }

    // The layer reports no protected-session support, so a session is refused, as D3D12 refuses one on a device
    // without D3D12_FEATURE_PROTECTED_RESOURCE_SESSION_SUPPORT.
    static HRESULT refuse_protected_session(const char* method) {
        log_once((std::string("protected resource session refused (not supported) by ") + method + ':').c_str(), 1);
        return E_INVALIDARG;
    }

    // D3D12_RESOURCE_DESC1 is D3D12_RESOURCE_DESC plus SamplerFeedbackMipRegion.
    static D3D12_RESOURCE_DESC resource_desc(const D3D12_RESOURCE_DESC1& desc) {
        return {desc.Dimension, desc.Alignment, desc.Width,      desc.Height, desc.DepthOrArraySize,
                desc.MipLevels, desc.Format,    desc.SampleDesc, desc.Layout, desc.Flags};
    }

    // A sampler-feedback mip region on a texture, which needs a DXGI_FORMAT_SAMPLER_FEEDBACK_* resource the layer
    // does not have. The PC runtime ignores the region on a buffer.
    static bool texture_mip_region(const D3D12_RESOURCE_DESC1& desc) {
        const D3D12_MIP_REGION& region = desc.SamplerFeedbackMipRegion;
        return desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && (region.Width || region.Height || region.Depth);
    }

    std::mutex queue_mutex_;
    // Live D3D12 queues per VkQueue of info.command_queues, compute_queues and copy_queues (pick_queue_slot).
    std::vector<std::uint32_t> queue_users_;
    std::vector<std::uint32_t> compute_users_;
    std::vector<std::uint32_t> copy_users_;
    DeviceState state_;
    // Reads the translated shader index (26k entries in the retail corpus) and pipeline_cache.bin off the title's
    // thread: done on the first pipeline instead, a cold read can outlast the retail watchdog (about 30 s).
    std::thread library_preload_;
    std::atomic<bool> removed_{false};
    OwnedRuntime owned_;
    IUnknown* outer_ = nullptr;  // the Xbox-ABI proxy, which owns a reference to this device
};

}  // namespace

HRESULT create_vulkan_device(const VulkanDeviceInfo& info, REFIID riid, void** out) {
    if (!out) return E_POINTER;
    *out = nullptr;
    auto* device = new Device(info);
    if (!device->ok()) {
        device->Release();
        return E_FAIL;
    }
    return hand_out(device, riid, out);
}

void start_stack_sampler();

