// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 28917-29109):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: console bridge: arena peek, tables, Vulkan handles, device caps.
// Preceded by: d3d12/vk/texture_registry.inc.
// Debugging: `bytes` at arena offset `offset` (a console VA below the title window), false when outside the arena.
bool console_arena_peek(std::uint64_t offset, void* out, std::size_t bytes) {
    DeviceState* device = DeviceState::console.load();
    if (!device || !device->arena.mapped) return false;
    if (bytes != 0xFFFF'FFFF && offset + bytes > device->arena.size) return false;
    if (bytes == 0xFFFF'FFFF) {  // debugging: `out` is a T#; log whether the table knows it, and its address's keys
        const auto* t = static_cast<const std::uint32_t*>(out);
        pl6::DescriptorKey key{};
        std::memcpy(key.data(), t, 32);
        const std::uint64_t address = (std::uint64_t(t[0]) | (std::uint64_t(t[1] & 0xff) << 32)) << 8;
        std::lock_guard lock(device->descriptor_mutex);
        std::fprintf(stderr, "[rt] d3d12: T# lookup: address 0x%llx exact %s, %zu image(s) total\n",
                     static_cast<unsigned long long>(address), device->image_entries.count(key) ? "FOUND" : "missing",
                     device->image_entries.size());
        const auto [first, last] = device->image_keys.equal_range(address);
        for (auto it = first; it != last; ++it) {
            const auto& w = it->second;
            std::fprintf(stderr, "[rt] d3d12:   registered: %08x %08x %08x %08x %08x %08x %08x %08x\n", w[0], w[1],
                         w[2], w[3], w[4], w[5], w[6], w[7]);
        }
        return true;
    }
    const std::uint8_t* at = device->arena.mapped + offset;
    {
        // A title-placed heap: its bytes reach the arena at the next submission; read the title's own.
        std::lock_guard lock(g_placed_heaps_mutex);
        for (const PlacedHeap& h : g_placed_heaps)
            if (at >= h.arena && at + bytes <= h.arena + h.bytes) {
                at = h.cpu + (at - h.arena);
                break;
            }
    }
    std::memcpy(out, at, bytes);
    return true;
}

std::uint64_t console_spill_table(const std::uint32_t* dwords, std::size_t count) {
    DeviceState* device = DeviceState::console.load();
    return device ? device->spill_table(dwords, count) : 0;
}

std::uint64_t console_vertex_table(const pl6::VertexBufferView* views, std::size_t count) {
    DeviceState* device = DeviceState::console.load();
    return device ? device->vertex_table(views, count) : 0;
}

const std::vector<pl6::SubgroupRequest>* pipeline_subgroup_requests(ID3D12PipelineState* pipeline) {
    const PipelineState* p = PipelineState::from<PipelineState>(pipeline);
    return p && (p->compute() || p->graphics()) ? &p->subgroup_requests() : nullptr;
}

VkImage vulkan_image(ID3D12Resource* resource) {
    const Resource* r = Resource::from<Resource>(resource);
    return r ? r->image() : VK_NULL_HANDLE;
}

VkMemoryPropertyFlags vulkan_memory_flags(ID3D12Resource* resource) {
    const Resource* r = Resource::from<Resource>(resource);
    return r ? r->memory_flags() : 0;
}

VkBuffer vulkan_buffer(ID3D12Resource* resource) {
    const Resource* r = Resource::from<Resource>(resource);
    return r ? r->buffer() : VK_NULL_HANDLE;
}

const VulkanDeviceInfo* vulkan_device_info(ID3D12Device* device) {
    if (!device) return nullptr;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (auto* d = Device::from<Device>(real ? real : device)) return &d->state().info;
    return nullptr;
}

HRESULT create_buffer_at_host_address(ID3D12Device* device, void* address, const D3D12_RESOURCE_DESC& desc,
                                      REFIID riid, void** out) {
    if (out) *out = nullptr;
    if (!device || !out) return E_POINTER;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    auto* d = Device::from<Device>(real ? real : device);
    if (!d) return E_NOTIMPL;
    return d->create_at_host_address(address, desc, riid, out);
}

bool device_supports_ray_tracing(ID3D12Device* device) {
    if (!device) return false;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (auto* d = Device::from<Device>(real ? real : device)) return d->context().ray_tracing_supported();
    return false;
}

VkAccelerationStructureKHR vulkan_acceleration_structure(ID3D12Device* device, D3D12_GPU_VIRTUAL_ADDRESS va) {
    if (!device || !va) return VK_NULL_HANDLE;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (auto* d = Device::from<Device>(real ? real : device))
        return d->context().resolve_acceleration_structure(va);
    return VK_NULL_HANDLE;
}

bool color_resolve_format_is_integer(DXGI_FORMAT format) {
    return DeviceState::numeric_class(vulkan_format(format, false).format) != 0;
}

bool color_resolve_format_matches(DXGI_FORMAT format, ID3D12Resource* dst, ID3D12Resource* src) {
    if (!dst || !src) return false;
    const Format requested = vulkan_format(format, false);
    if (requested.typeless || requested.rgb96 || requested.aspects != VK_IMAGE_ASPECT_COLOR_BIT) return false;
    if (DeviceState::numeric_class(requested.format) != 0) return false;  // D3D12 resolves no integer format
    const auto matches = [&](ID3D12Resource* resource) {
        const D3D12_RESOURCE_DESC desc = resource->GetDesc();
        return vulkan_format(desc.Format, desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL).format ==
               requested.format;
    };
    return matches(dst) && matches(src);
}

bool depth_stencil_resolve_supported(DXGI_FORMAT format, ID3D12Resource* dst, UINT dst_subresource, UINT x, UINT y,
                                     ID3D12Resource* src, UINT src_subresource, const D3D12_RECT* rect,
                                     D3D12_RESOLVE_MODE mode) {
    const Resource* d = Resource::from<Resource>(dst);
    const Resource* s = Resource::from<Resource>(src);
    if (!d || !s) return false;
    // The format names the depth format, or one plane by its shader-resource format. Measured on the PC runtime
    // (RTX 5070 and WARP): Close fails for AVERAGE with the depth format or a stencil plane; the depth plane's
    // own format (R32_FLOAT, R24_UNORM_X8_TYPELESS) takes AVERAGE as well as MIN and MAX.
    DXGI_FORMAT family = format;
    int named_plane = -1;  // -1: any plane of the depth format
    switch (format) {
    case DXGI_FORMAT_R32_FLOAT: family = DXGI_FORMAT_D32_FLOAT, named_plane = 0; break;
    case DXGI_FORMAT_R24_UNORM_X8_TYPELESS: family = DXGI_FORMAT_D24_UNORM_S8_UINT, named_plane = 0; break;
    case DXGI_FORMAT_X24_TYPELESS_G8_UINT: family = DXGI_FORMAT_D24_UNORM_S8_UINT, named_plane = 1; break;
    case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: family = DXGI_FORMAT_D32_FLOAT_S8X24_UINT, named_plane = 0; break;
    case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT: family = DXGI_FORMAT_D32_FLOAT_S8X24_UINT, named_plane = 1; break;
    default: break;
    }
    const Format requested = vulkan_format(family, true);
    if (requested.typeless || !(requested.aspects & VK_IMAGE_ASPECT_DEPTH_BIT)) return false;
    // The plane a subresource index names (0 depth, 1 stencil), or -1.
    const auto plane = [&](const Resource* r, UINT subresource) {
        const D3D12_RESOURCE_DESC& desc = r->desc();
        if (!(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ||
            vulkan_format(desc.Format, true).format != requested.format)
            return -1;
        const UINT planes = (requested.aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ? 2 : 1;
        const UINT per_plane = UINT(desc.MipLevels) * desc.DepthOrArraySize;
        return per_plane && subresource / per_plane < planes ? int(subresource / per_plane) : -1;
    };
    const int resolved = plane(d, dst_subresource);
    if (resolved < 0 || resolved != plane(s, src_subresource) || (named_plane >= 0 && resolved != named_plane) ||
        s->desc().SampleDesc.Count <= 1 || d->desc().SampleDesc.Count != 1)
        return false;
    VkResolveModeFlagBits wanted = VK_RESOLVE_MODE_MIN_BIT;
    if (mode == D3D12_RESOLVE_MODE_MAX) wanted = VK_RESOLVE_MODE_MAX_BIT;
    else if (mode == D3D12_RESOLVE_MODE_AVERAGE && named_plane == 0) wanted = VK_RESOLVE_MODE_AVERAGE_BIT;
    else if (mode != D3D12_RESOLVE_MODE_MIN) return false;
    // The rendering scope that replays it resolves pixels in place (vulkan_replay.h).
    if (rect ? (LONG(x) != rect->left || LONG(y) != rect->top) : (x || y)) return false;
    const DeviceState& state = d->device_state();
    return (resolved ? state.stencil_resolve_modes : state.depth_resolve_modes) & wanted;
}

std::uint32_t device_max_push_constants_size(ID3D12Device* device) {
    if (!device) return 0;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (!real) real = device;
    if (auto* d = Device::from<Device>(real)) return d->info().max_push_constants_size;
    return 0;
}

bool device_push_constants_need_fallback(ID3D12Device* device) {
    if (!device) return false;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (!real) real = device;
    if (auto* d = Device::from<Device>(real)) return d->info().push_constants_need_fallback;
    return false;
}

bool device_upload_in_vram(ID3D12Device* device) {
    if (!device) return false;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (!real) real = device;
    if (auto* d = Device::from<Device>(real)) return d->upload_in_vram();
    return false;
}

bool device_sparse_buffer_tiles(ID3D12Device* device) {
    const Device* d = Device::from<Device>(device);
    return d && d->state().sparse_buffer_memory_types != 0;
}

void set_descriptor_heap_placement(DescriptorHeapPlacement placement) {
    g_heap_placement.store(placement, std::memory_order_release);
}

