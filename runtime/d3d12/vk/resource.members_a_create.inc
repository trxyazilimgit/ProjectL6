// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 8923-10346):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: class Resource: its head and creation members.
// Preceded by: d3d12/vk/heap_descriptor.inc.
class Resource final
    : public Child<Resource, ID3D12ResourceStubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable, ID3D12Resource> {
public:
    // {9b3e5f12-7c48-4d0e-a6b1-2f8d4c7e9a35}
    static constexpr GUID kTag{0x9b3e5f12, 0x7c48, 0x4d0e, {0xa6, 0xb1, 0x2f, 0x8d, 0x4c, 0x7e, 0x9a, 0x35}};

    Resource(DeviceState& device, const D3D12_RESOURCE_DESC& desc, const D3D12_HEAP_PROPERTIES& heap,
             D3D12_HEAP_FLAGS heap_flags)
        : device_(device), desc_(desc), heap_(heap), heap_flags_(heap_flags) {}

    // A placed resource lives inside a heap's arena range: the heap owns the range, so only the console VA is kept
    // here and nothing goes back to the arena when this object dies.
    Resource(DeviceState& device, const D3D12_RESOURCE_DESC& desc, const D3D12_HEAP_PROPERTIES& heap,
             D3D12_HEAP_FLAGS heap_flags, VkDeviceSize placed_va)
        : device_(device), desc_(desc), heap_(heap), heap_flags_(heap_flags), placed_(true), va_(placed_va) {}

    // PROJECTL6_DS_UAV_SHADOW: the compute-writable planes of a depth-stencil texture the title made with unordered
    // access (0: depth as R32_FLOAT or R16_UNORM, 1: stencil as R8_UINT). UAVs and plane views bind to them.
    void set_ds_shadow(unsigned plane, ID3D12Resource* shadow) {
        if (plane < 2 && !ds_shadow_[plane] && shadow) {
            ds_shadow_[plane] = shadow;  // the reference the creation returned
            g_ds_shadow_count.fetch_add(1, std::memory_order_relaxed);
        }
    }
    ID3D12Resource* ds_shadow(unsigned plane) const { return plane < 2 ? ds_shadow_[plane] : nullptr; }

    ~Resource() override {
        pl6::texture_wb::forget(id());  // PROJECTL6_TEXTURE_WB_DIAG
        if (ds_shadow_[0] && device_.context) device_.context->forget_depth_shadow(id());  // PROJECTL6_DEPTH_UAV
        for (ID3D12Resource*& s : ds_shadow_)
            if (s) {
                s->Release();
                s = nullptr;
                g_ds_shadow_count.fetch_sub(1, std::memory_order_relaxed);
            }
        if (mem_stats_va_) pl6::mem_stats::Stats::get().forget_resource(mem_stats_va_);
        if (title_block_ && rt::d3d12_xs::title_xmem_free)
            rt::d3d12_xs::title_xmem_free(title_block_, title_block_attributes_);
        if (window_import_) device_.window_unhold(window_import_);
        std::vector<std::uint64_t> inherited;  // PROJECTL6_TEXTURE_REPLACE: older textures' addresses this image took over
        bool handed_off = false;
        if (image_address_) {
            std::lock_guard lock(image_owner_mutex());
            const auto it = image_owners().find(image_address_);
            if (it != image_owners().end() && it->second == static_cast<ID3D12Resource*>(this))
                image_owners().erase(it);
            for (const std::uint64_t a : inherited_addresses_) {
                const auto at = image_owners().find(a);
                if (at != image_owners().end() && at->second == static_cast<ID3D12Resource*>(this))
                    image_owners().erase(at);
            }
            inherited.swap(inherited_addresses_);
            handed_off = address_handed_off_;
        }
        {
            std::lock_guard registry(shadow_registry_mutex());
            mirror_registry().erase(this);
            title_registry().erase(this);
            layout_registry().erase(this);
            layout_known().erase(this);
        }
        for (Mirror& m : mirrors_)
            if (m.bytes) VirtualFree(m.bytes, 0, MEM_RELEASE);
        if (shadow_) {
            std::lock_guard registry(shadow_registry_mutex());
            shadow_registry().erase(this);
            VirtualFree(shadow_, 0, MEM_RELEASE);
        }
        if (accel_) {
            device_.context->unregister_acceleration_structure(gpu_va_);
            if (buffer_va_ && buffer_va_ != gpu_va_) device_.context->unregister_acceleration_structure(buffer_va_);
            device_.context->defer_destroy(pl6::DeferredDeletionQueue::Kind::acceleration_structure, accel_);
        }
        if (image_address_ && image_address_ < (std::uint64_t(1) << 32) + 64 * 256)  // agent S3
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_EARLY_IMAGE destroyed 0x%llx: %llux%u format %d handed off %d inherited %zu title %p\n",
                         static_cast<unsigned long long>(image_address_), static_cast<unsigned long long>(desc_.Width),
                         desc_.Height, int(desc_.Format), int(handed_off), inherited.size(), static_cast<const void*>(title_address_));
        // PROJECTL6_TEXTURE_LINGER: a sampled texture with its own memory may be held below (linger_texture).
        const bool lingerable = image_ && !sparse_image_ && !buffer_ && memory_ &&
                                !(desc_.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                                 D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                                 D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
        // PROJECTL6_TEXTURE_LINGER_VIEWS: a texture held below keeps the T# entries of its own address (free_lingered
        // forgets them); otherwise they go here, as before.
        const bool keep_views = image_address_ && lingerable && DeviceState::linger_views_on() && !handed_off &&
                                inherited.empty();
        if (image_address_ && !keep_views) {
            if (handed_off || !inherited.empty()) {
                // Only this image's views go: a newer texture at the same title address keeps the T#s it took over.
                device_.forget_image_of(image_address_, image_);
                for (const std::uint64_t a : inherited) device_.forget_image_of(a, image_);
            } else {
                device_.forget_image(image_address_);
            }
        }
        if (image_ && sparse_image_) {
            // PROJECTL6_BINDLESS_SAFE: a sparse image's entries leave set 0 before remove_resource defers its SparseResource,
            // which the reaper then keeps while their views wait for the fallback flush.
            std::lock_guard lock(device_.descriptor_mutex);
            device_.repair_entries_locked(image_);
        }
        device_.context->remove_resource(id());
        if (in_arena_) device_.arena_release(arena_offset_, desc_.Width, DeviceState::arena_buffer);
        // PROJECTL6_BINDLESS_VIEW_AFTER_FLUSH: the image and its own memory (a committed texture's) wait for the views of
        // it that set 0 may still name (DeviceState::release(), views_flushed); otherwise they go as before.
        VkDeviceMemory image_memory = VK_NULL_HANDLE;
        const DeviceState::DestroyInfo why{sparse_image_ ? DeviceState::DestroyReason::sparse_resource
                                                         : DeviceState::DestroyReason::resource_released,
                                           std::uint32_t(desc_.Width), desc_.Height, desc_.DepthOrArraySize,
                                           std::uint32_t(desc_.Format), desc_.MipLevels};
        // PROJECTL6_TEXTURE_LINGER: a sampled texture with its own memory stays bound (DeviceState::linger_texture); its
        // T#s and set-0 entries went above, so no view made from now on names it.
        const bool lingered =
            lingerable &&
            device_.linger_texture(image_, memory_, reinterpret_cast<std::uint64_t>(title_address_),
                                   title_address_ ? title_pages_bytes_for_stats() : 0, why, image_address_, keep_views);
        // PROJECTL6_TEXTURE_LINGER_VIEWS: not held after all: its views go now.
        if (keep_views && !lingered) device_.forget_image(image_address_);
        if (image_ && image_address_ && pl6_texture_lookup_period()) {  // PROJECTL6_TEXTURE_LOOKUP: what went, for its T#s
            ReleasedImage gone{image_address_, GetTickCount64(), std::uint32_t(desc_.Width), desc_.Height,
                               desc_.MipLevels, std::uint32_t(desc_.Format), title_address_ || layout_address_,
                               lingered, handed_off};
            note_released_image(gone);
            for (const std::uint64_t a : inherited) {
                gone.address = a;
                note_released_image(gone);
            }
        }
        if (image_ && DeviceState::destroyed_on() && !lingered) {  // PROJECTL6_DESTROYED: what went and why
            device_.file_destroy_reason(reinterpret_cast<std::uint64_t>(image_), why);
            if (!sparse_image_ && !buffer_ && memory_)
                device_.file_destroy_reason(reinterpret_cast<std::uint64_t>(memory_), why);
        }
        if (image_ && !sparse_image_) {
            image_memory = buffer_ ? VK_NULL_HANDLE : memory_;
            if (!lingered) device_.release_image_after_views(image_, image_memory);
        }
        // PROJECTL6_HOST_BUFFER_KEEP: a buffer on the title's own pages (create_host_buffer) is a view of title memory, as
        // on the console, not memory of its own: the title releases the object while GPU work it recorded (or
        // device addresses taken from it) still reads those pages. Run 149: such a 12-byte buffer's 64 KiB import
        // of title page 0x4890890000 was destroyed 1.3 s after it was made (the slot-133 registry prunes buffers only
        // it holds) and the GPU read +0xa000 of it 19.7 s later (PROJECTL6_VA_HISTORY: "UNBOUND last", with
        // PROJECTL6_WINDOW_KEEP_RELEASED=1, which covers window imports only). The import is kept until the title
        // unmaps or remaps those pages (invalidate_window_pages), then destroyed after the GPU is past it.
        // The device address of the import's first page (the buffer is bound at the title address's offset in it).
        const std::uint64_t host_import_device =
            host_import_hi_ && buffer_va_ ? buffer_va_ - (va_ - host_import_lo_) : 0;
        const bool kept = host_import_hi_ && buffer_ && memory_ &&
                          device_.keep_host_import(host_import_lo_, host_import_hi_, buffer_, memory_,
                                                   host_import_device);
        if (!kept && buffer_ && !image_) {
            // PROJECTL6_BUFFER_LIFETIME: a GPU-visible buffer (its memory, when it owns one, goes with it): destroyed after
            // every queue is past it; one whose console VA lies outside the arena (an upload or readback buffer:
            // device address - heap_base) gets the grace period too, as the title may have written that VA into
            // data a later frame reads (VulkanContext::release_gpu_buffer).
            pl6::VulkanContext::GpuBufferRelease r;
            r.kind = host_import_hi_                          ? "slot-133 host import"
                     : heap_.Type == D3D12_HEAP_TYPE_UPLOAD   ? "upload buffer"
                     : heap_.Type == D3D12_HEAP_TYPE_READBACK ? "readback buffer"
                     : heap_.Type == D3D12_HEAP_TYPE_CUSTOM   ? "custom-heap buffer"
                                                              : "buffer";
            r.buffer = buffer_;
            r.memory = memory_;
            r.va = va_;
            r.device = host_import_hi_ ? host_import_device : buffer_va_;
            r.bytes = host_import_hi_ ? host_import_hi_ - host_import_lo_ : desc_.Width;
            r.grace = memory_ && va_ && !in_arena_ && !host_import_hi_ && device_.arena.address;
            r.page_mapped = va_page_mapped_;  // PROJECTL6_VA_PAGE_MAP: its pages are cleared once it is destroyed
            device_.context->release_gpu_buffer(r);
        } else {
            if (!kept && buffer_) device_.context->defer_destroy(pl6::DeferredDeletionQueue::Kind::buffer, buffer_);
            if (!kept && memory_ && memory_ != image_memory)
                device_.context->defer_destroy(pl6::DeferredDeletionQueue::Kind::device_memory, memory_);
        }
    }

    pl6::ResourceId id() const { return resource_id(this); }
    VkImage image() const { return image_; }
    bool sparse_image() const { return sparse_image_; }
    VkBuffer buffer() const { return buffer_; }
    const D3D12_RESOURCE_DESC& desc() const { return desc_; }
    VkFormat format() const { return format_; }                  // of the image
    bool has_view_format_list() const { return !view_formats_.empty(); }
    bool allows_view_format(VkFormat format) const {
        return view_formats_.empty() || format == format_ ||
               std::find(view_formats_.begin(), view_formats_.end(), format) != view_formats_.end();
    }
    // The castable-format list in DXGI formats, which the Vulkan list can't tell apart where two families share a
    // VkFormat: B8G8R8X8 and B8G8R8A8 are both BGRA8 images.
    void keep_castable_formats(UINT32 count, const DXGI_FORMAT* formats) {
        if (count && formats) castable_formats_.assign(formats, formats + count);
    }
    bool lists_castable_format(DXGI_FORMAT format) const {
        return std::find(castable_formats_.begin(), castable_formats_.end(), format) != castable_formats_.end();
    }
    bool has_castable_formats() const { return !castable_formats_.empty(); }
    bool r9g9b9e5_as_r32_uint() const { return r9g9b9e5_as_r32_uint_; }
    bool e5_views() const { return e5_views_; }  // PROJECTL6_R32_E5_VIEWS
    VkImageAspectFlags aspects() const { return aspects_; }
    bool rgb96() const { return rgb96_; }                        // a 96-bit texture in an RGBA32 image
    // What a T# names the texture by. An image made by neither image path above had none: its views were filed in
    // the hash table under address 0, which no release ever named, so they stayed for the run. It gets one on
    // first use now, and the destructor forgets its views (forget_image) as for the others.
    std::uint64_t image_address() const {
        std::atomic_ref<std::uint64_t> address(image_address_);
        std::uint64_t current = address.load(std::memory_order_acquire);
        if (current || !image_) return current;
        const std::uint64_t fresh = device_.next_image_address.fetch_add(256);
        if (!address.compare_exchange_strong(current, fresh, std::memory_order_acq_rel)) return current;
        // Its owner is filed too (it was not: such a live texture read as "a runtime image address with no live
        // texture" in console_texture_probe).
        std::lock_guard lock(image_owner_mutex());
        image_owners()[fresh] = const_cast<ID3D12Resource*>(static_cast<const ID3D12Resource*>(this));
        return fresh;
    }
    void note_image_owner() {
        std::lock_guard lock(image_owner_mutex());
        image_owners()[image_address_] = static_cast<ID3D12Resource*>(this);
    }
    VkMemoryPropertyFlags memory_flags() const { return memory_flags_; }  // of the memory type behind it
    const DeviceState& device_state() const { return device_; }

    // Default-heap buffers are ranges of the GPU address arena: console VA = offset, zeroed through the arena's host
    // mapping. Upload and readback buffers keep their own host memory; with buffer device addresses their console
    // VA is their device address minus heap_base, so a shader's heap_base + VA still lands on them (section 3.3).
    HRESULT create_buffer(D3D12_RESOURCE_STATES initial_state = D3D12_RESOURCE_STATE_COMMON) {
        auto& vk = device_.context->vk;
        // A buffer has at least one byte, and its size must survive alignment to 64 KiB without wrapping.
        if (!desc_.Width || desc_.Width > ~UINT64(0) - D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT) return E_INVALIDARG;
        const bool host = cpu_visible();
        pl6::ResourceBinding binding{};  // a buffer: no image
        binding.size = desc_.Width;
        if (!host && device_.arena.mapped) {
            if (!device_.arena_allocate(desc_.Width, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, arena_offset_,
                                        DeviceState::arena_buffer)) {
                log_once("GPU address arena full (raise PROJECTL6_ARENA_MB); buffer size in KiB:",
                         int(desc_.Width / 1024));
                return E_OUTOFMEMORY;
            }
            in_arena_ = true;
            std::memset(device_.arena.mapped + arena_offset_, 0, std::size_t(desc_.Width));
            va_ = arena_offset_;
            binding.va = va_;
            binding.buffer = device_.arena.buffer;
            binding.buffer_offset = arena_offset_;
            // No host pointer: this is DEFAULT-heap arena memory the GPU may write, so its mapped bytes can be
            // stale. host_at() must not treat it as a CPU-written instance pointer list.
            // A default-heap AS resource is one of these ranges: a GENERIC acceleration structure covers it where
            // it sits. It is named by its real device address (heap base + offset), as instance descriptors and
            // BuildRaytracingAccelerationStructure hand that address to the driver, not a console VA.
            if (device_.info.ray_tracing &&
                initial_state == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE &&
                vk.vkCreateAccelerationStructureKHR) {
                VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
                asci.buffer = device_.arena.buffer;
                asci.offset = arena_offset_;
                asci.size = desc_.Width;
                asci.type = VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR;
                if (vk.vkCreateAccelerationStructureKHR(device_.info.device, &asci, nullptr, &accel_) == VK_SUCCESS) {
                    gpu_va_ = device_.arena.address + va_;
                    device_.context->register_acceleration_structure(gpu_va_, accel_);
                }
            }
            device_.context->add_resource(id(), binding);
            return S_OK;
        }
        const bool addressable = device_.arena.buffer != VK_NULL_HANDLE;
        const bool need_bda = device_.info.buffer_device_address || device_.info.ray_tracing;
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = desc_.Width;
        info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                     VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        if (device_.info.conditional_rendering) info.usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
        if (addressable || need_bda) info.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (device_.info.ray_tracing) {
            info.usage |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        }
        device_.share(info);
        if (vk.vkCreateBuffer(device_.info.device, &info, nullptr, &buffer_) != VK_SUCCESS) return E_OUTOFMEMORY;
        VkMemoryRequirements requirements{};
        vk.vkGetBufferMemoryRequirements(device_.info.device, buffer_, &requirements);
        // Readback buffers prefer cached memory, which the CPU reads quickly. Upload buffers prefer VRAM the CPU
        // writes through Resizable BAR, where the GPU reads them quickly (D3D-96); without it, system memory.
        VkMemoryPropertyFlags host_preferred = 0;
        if (heap_.Type == D3D12_HEAP_TYPE_READBACK) host_preferred = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        if (heap_.Type == D3D12_HEAP_TYPE_UPLOAD && device_.upload_in_vram)
            host_preferred = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        memory_ = host ? device_.allocate(requirements,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                          host_preferred, &memory_flags_, addressable || need_bda, nullptr,
                                          heap_.Type == D3D12_HEAP_TYPE_READBACK ? 0.2f : 0.5f)
                       : device_.allocate(requirements, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &memory_flags_,
                                          addressable || need_bda, nullptr,
                                          (desc_.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ? 1.0f : 0.5f);
        if (!memory_ || vk.vkBindBufferMemory(device_.info.device, buffer_, memory_, 0) != VK_SUCCESS)
            return E_OUTOFMEMORY;
        if (addressable) {
            VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            address.buffer = buffer_;
            va_ = vk.vkGetBufferDeviceAddress(device_.info.device, &address) - device_.arena.address;
            device_.log_va(heap_.Type == D3D12_HEAP_TYPE_READBACK ? "readback buffer" : "upload buffer", va_,
                           desc_.Width);
            va_page_mapped_ = device_.note_outside_va(va_, desc_.Width);
        }
        if (host) {
            if (vk.vkMapMemory(device_.info.device, memory_, 0, VK_WHOLE_SIZE, 0, &mapped_) != VK_SUCCESS)
                return E_OUTOFMEMORY;
            std::memset(mapped_, 0, std::size_t(desc_.Width));  // committed resources start zeroed
        }
        if (need_bda && vk.vkGetBufferDeviceAddress) {
            VkBufferDeviceAddressInfo bda{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            bda.buffer = buffer_;
            buffer_va_ = vk.vkGetBufferDeviceAddress(device_.info.device, &bda);
            gpu_va_ = buffer_va_;
        }
        if (device_.info.ray_tracing && initial_state == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE &&
            vk.vkCreateAccelerationStructureKHR && vk.vkGetAccelerationStructureDeviceAddressKHR) {
            VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            asci.buffer = buffer_;
            asci.offset = 0;
            asci.size = desc_.Width;
            asci.type = VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR;
            if (vk.vkCreateAccelerationStructureKHR(device_.info.device, &asci, nullptr, &accel_) == VK_SUCCESS) {
                VkAccelerationStructureDeviceAddressInfoKHR dai{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
                dai.accelerationStructure = accel_;
                const std::uint64_t as_va = vk.vkGetAccelerationStructureDeviceAddressKHR(device_.info.device, &dai);
                if (as_va) gpu_va_ = as_va;
                device_.context->register_acceleration_structure(gpu_va_, accel_);
                if (buffer_va_ && buffer_va_ != gpu_va_)
                    device_.context->register_acceleration_structure(buffer_va_, accel_);
            }
        }
        binding.buffer = buffer_;
        binding.size = desc_.Width;
        binding.host = cpu_writable() ? static_cast<const std::uint8_t*>(mapped_) : nullptr;
        binding.host_readable = (heap_.Type == D3D12_HEAP_TYPE_READBACK ||
                                 (heap_.Type == D3D12_HEAP_TYPE_CUSTOM &&
                                  heap_.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK));
        binding.va = va_;
        device_.context->add_resource(id(), binding);
        // Committed resources start zeroed unless the heap says otherwise; the host cannot reach device-local memory,
        // so the next submission fills it (D3D-71).
        if (!host && !(heap_flags_ & D3D12_HEAP_FLAG_CREATE_NOT_ZEROED))
            device_.context->zero_on_next_submit(id(), buffer_);
        return S_OK;
    }

    // A buffer on the caller's own pages (Xbox device slot 133, create_buffer_at_host_address): `address` is imported
    // with VK_EXT_external_memory_host and the buffer bound to it at offset 0, so the CPU's writes there are the GPU's
    // reads with no copy. Its console VA is `address` itself, the VA the title chose, so vertex, index and immediate
    // writes the title names by that VA find this buffer (VulkanContext::buffer_at). A shader that adds heap_base to
    // that VA does not reach it: the title's own V#s into these pages need the single address space of
    // docs/d3d12_vulkan.md section 3.3, which this does not decide. The pages stay the caller's: nothing is zeroed.
    HRESULT create_host_buffer(void* address) {
        auto& vk = device_.context->vk;
        const VkDeviceSize alignment = device_.info.host_pointer_alignment;
        if (!device_.get_host_pointer_properties || !alignment) return E_NOTIMPL;
        const auto start = reinterpret_cast<std::uintptr_t>(address);
        if (!address || !desc_.Width || desc_.Width > UINT64_MAX - 2 * alignment) return E_INVALIDARG;
        // The console title places small buffers anywhere inside its pages (a 16-byte UAV at an address ending in
        // 0xfc0, measured on the retail executable): the import covers the aligned pages around the buffer, and the
        // buffer is bound at its offset in them when the driver's buffer alignment allows it.
        const std::uintptr_t base = start & ~static_cast<std::uintptr_t>(alignment - 1);
        const VkDeviceSize offset = start - base;
        void* const import_address = reinterpret_cast<void*>(base);
        const VkDeviceSize bytes = (offset + desc_.Width + alignment - 1) & ~(alignment - 1);
        // The driver imports only inside one host view, and xmem maps the title's physical pages a view per call:
        // a buffer over several pages has them made one view first (no lock of ours is held here).
        const pl6::heap_track::ForeignAccess heap_pages_writable(import_address, std::size_t(bytes));  // PROJECTL6_HEAP_SYNC_TRACK
        if (rt::xmem::merge_range) rt::xmem::merge_range(base, std::size_t(bytes));
        const bool need_bda = device_.info.buffer_device_address || device_.arena.buffer != VK_NULL_HANDLE;
        VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
        info.size = desc_.Width;
        info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                     VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        if (device_.info.conditional_rendering) info.usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
        if (need_bda) info.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        device_.share(info);
        if (vk.vkCreateBuffer(device_.info.device, &info, nullptr, &buffer_) != VK_SUCCESS) return E_OUTOFMEMORY;
        VkMemoryRequirements requirements{};
        vk.vkGetBufferMemoryRequirements(device_.info.device, buffer_, &requirements);
        VkMemoryHostPointerPropertiesEXT host{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        if (offset % (requirements.alignment ? requirements.alignment : 1)) return E_NOTIMPL;
        if (device_.get_host_pointer_properties(device_.info.device,
                                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, import_address,
                                                &host) != VK_SUCCESS)
            return E_INVALIDARG;
        const std::uint32_t types = host.memoryTypeBits & requirements.memoryTypeBits;
        if (!types || bytes < offset + requirements.size) return E_NOTIMPL;
        VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        import.pHostPointer = import_address;
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &import};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        // Host-visible and coherent first, as the caller's pages are; then any type both the import and the
        // buffer take.
        for (const VkMemoryPropertyFlags want :
             {VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
              VkMemoryPropertyFlags(0)}) {
            for (std::uint32_t i = 0; i < device_.memory.memoryTypeCount && !memory_; ++i) {
                if (!(types & (1u << i)) || (device_.memory.memoryTypes[i].propertyFlags & want) != want) continue;
                VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                              need_bda ? static_cast<const void*>(&flags) : &import};
                allocate.allocationSize = bytes;
                allocate.memoryTypeIndex = i;
                if (vk.vkAllocateMemory(device_.info.device, &allocate, nullptr, &memory_) == VK_SUCCESS)
                    memory_flags_ = device_.memory.memoryTypes[i].propertyFlags;
                else
                    memory_ = VK_NULL_HANDLE;
            }
            if (memory_) break;
        }
        if (!memory_) return E_OUTOFMEMORY;
        if (vk.vkBindBufferMemory(device_.info.device, buffer_, memory_, offset) != VK_SUCCESS) return E_OUTOFMEMORY;
        host_import_lo_ = base;
        host_import_hi_ = base + bytes;
        mapped_ = address;
        va_ = start;
        if (need_bda && vk.vkGetBufferDeviceAddress) {
            VkBufferDeviceAddressInfo bda{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            bda.buffer = buffer_;
            buffer_va_ = vk.vkGetBufferDeviceAddress(device_.info.device, &bda);
            gpu_va_ = buffer_va_;
        }
        device_.log_va("title-placed buffer", va_, desc_.Width);
        device_.bind_title_range(start, desc_.Width);  // the title's addresses in these pages, for its own V#s
        note_mem_stats("buffer");
        pl6::ResourceBinding binding{};
        binding.buffer = buffer_;
        binding.size = desc_.Width;
        binding.host = static_cast<const std::uint8_t*>(address);
        binding.host_readable = true;
        binding.va = va_;
        device_.context->add_resource(id(), binding);
        return S_OK;
    }

    // create_host_buffer's fallback (Xbox device slot 133): when the buffer's own import of the title's pages fails
    // (E_OUTOFMEMORY from vkAllocateMemory once the process held ~45 GB and VRAM was at its budget; E_NOTIMPL for a
    // buffer whose offset in its pages the driver's buffer alignment refuses), the buffer is a slice of the title
    // address window's import of the same pages (bind_title_range: whole 64 KiB pages, usually already imported for
    // the draws that named them, so no new import). The title's CPU writes are still the GPU's reads and the GPU's
    // writes still land in the title's pages, where an ordinary DEFAULT buffer would have cut both ways. The resource
    // does not own the window's buffer (buffer_ stays null, as for arena buffers).
    HRESULT create_window_buffer(void* address) {
        const auto start = reinterpret_cast<std::uintptr_t>(address);
        if (!address || !desc_.Width) return E_INVALIDARG;
        if (!device_.bind_title_range(start, desc_.Width)) return E_OUTOFMEMORY;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        std::uint64_t size = desc_.Width;
        std::uint32_t import_id = 0;
        if (!device_.untracked_buffer_at(start, size, buffer, offset, &import_id) || size < desc_.Width || !buffer)
            return E_NOTIMPL;  // the pages are split over imports that do not cover the buffer in one piece
        if (import_id) {
            device_.window_hold(import_id);
            window_import_ = import_id;
        }
        mapped_ = address;
        va_ = start;
        note_mem_stats("buffer (window slice)");
        buffer_va_ = device_.device_address(buffer) + offset;  // as create_host_buffer's own buffer has
        gpu_va_ = buffer_va_;
        pl6::ResourceBinding binding{};
        binding.buffer = buffer;
        binding.buffer_offset = offset;
        binding.size = desc_.Width;
        binding.host = static_cast<const std::uint8_t*>(address);
        binding.host_readable = true;
        binding.va = va_;
        device_.context->add_resource(id(), binding);
        return S_OK;
    }

    HRESULT create_sparse_buffer() {
        constexpr std::uint64_t tile_bytes = pl6::tile_size_in_bytes;
        if (!desc_.Width || desc_.Width > UINT64_MAX - tile_bytes ||
            desc_.SampleDesc.Count != 1 || desc_.SampleDesc.Quality != 0) return E_INVALIDARG;
        auto& vk = device_.context->vk;
        auto sparse = std::make_shared<pl6::SparseResource>(device_.info.device, vk);
        sparse->tile_count = (desc_.Width + tile_bytes - 1) / tile_bytes;
        const auto info = device_.sparse_buffer_info(sparse->tile_count * tile_bytes);
        if (vk.vkCreateBuffer(device_.info.device, &info, nullptr, &sparse->buffer) != VK_SUCCESS)
            return E_OUTOFMEMORY;
        VkMemoryRequirements requirements{};
        vk.vkGetBufferMemoryRequirements(device_.info.device, sparse->buffer, &requirements);
        sparse->memory_types = requirements.memoryTypeBits;
        if (tile_bytes % requirements.alignment ||
            !(sparse->memory_types & device_.sparse_buffer_memory_types)) return E_NOTIMPL;
        VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        address.buffer = sparse->buffer;
        va_ = vk.vkGetBufferDeviceAddress(device_.info.device, &address) - device_.arena.address;
        device_.note_outside_va(va_, desc_.Width);
        pl6::ResourceBinding binding{};
        binding.buffer = sparse->buffer;
        binding.size = desc_.Width;
        binding.va = va_;
        binding.sparse_buffer = true;
        device_.context->add_sparse_resource(id(), binding, std::move(sparse));
        return S_OK;
    }

    HRESULT create_sparse_image() {
        auto& vk = device_.context->vk;
        const auto format = device_.texture_format(desc_);
        TextureCreateInfo create(desc_, format, false);
        create.info.flags |= VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                             VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
        HRESULT support = device_.check_image_support(create.info);
        if (FAILED(support)) return support == E_INVALIDARG ? E_NOTIMPL : support;
        device_.share(create.info);
        auto sparse = std::make_shared<pl6::SparseResource>(device_.info.device, vk);
        const auto result = vk.vkCreateImage(device_.info.device, &create.info, nullptr, &sparse->image);
        if (result == VK_ERROR_FORMAT_NOT_SUPPORTED) return E_NOTIMPL;
        if (result != VK_SUCCESS) return E_OUTOFMEMORY;

        VkMemoryRequirements requirements{};
        vk.vkGetImageMemoryRequirements(device_.info.device, sparse->image, &requirements);
        if (requirements.alignment != pl6::tile_size_in_bytes ||
            pl6::memory_type_order(device_.memory, requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                       0, pl6::tile_size_in_bytes).empty())
            return E_NOTIMPL;
        std::uint32_t count = 0;
        vk.vkGetImageSparseMemoryRequirements(device_.info.device, sparse->image, &count, nullptr);
        if (count != 1) return E_NOTIMPL;  // exactly one color aspect, with no separately bound metadata
        VkSparseImageMemoryRequirements image_requirements{};
        vk.vkGetImageSparseMemoryRequirements(device_.info.device, sparse->image, &count, &image_requirements);
        constexpr auto shape = pl6::element_tile_shape(false, 4);
        const auto& properties = image_requirements.formatProperties;
        const auto granularity = properties.imageGranularity;
        if (properties.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT || granularity.width != shape.width ||
            granularity.height != shape.height || granularity.depth != 1 ||
            !image_requirements.imageMipTailFirstLod || image_requirements.imageMipTailSize)
            return E_NOTIMPL;

        sparse->image_extent = {create.info.extent.width, create.info.extent.height};
        sparse->tile_count = (1 + (sparse->image_extent.width - 1) / shape.width) *
                             std::uint64_t(1 + (sparse->image_extent.height - 1) / shape.height);
        pl6_note_image_bind(sparse->image, create.info, requirements, VK_NULL_HANDLE, requirements.size, 0,
                            "create_sparse_image: reserved texture, tiles bound by vkQueueBindSparse");
        sparse->memory_types = requirements.memoryTypeBits;
        image_ = sparse->image;
        sparse_image_ = true;
        format_ = format.format;
        aspects_ = format.aspects;
        image_address_ = device_.next_image_address.fetch_add(256);
        note_image_owner();
        binding_.image = image_;
        binding_.format = format_;
        binding_.aspects = aspects_;
        binding_.width = sparse->image_extent.width;
        binding_.height = sparse->image_extent.height;
        // An unbound tile reads as zero. Keep the layout stable once the image can share memory with an alias.
        binding_.not_zeroed = true;
        binding_.simultaneous_access = true;
        binding_.sampled_in_general = true;
        device_.context->add_sparse_resource(id(), binding_, std::move(sparse));
        return S_OK;
    }

    // A placed buffer is a range of the heap's arena memory: it has no VkBuffer of its own and its console VA is
    // where it sits in the arena. The arena is host-visible, so an upload or readback place maps that same range.
    HRESULT create_placed_buffer() {
        if (!device_.arena.mapped) return E_OUTOFMEMORY;
        if (cpu_visible()) mapped_ = device_.arena.mapped + va_;
        std::memset(device_.arena.mapped + va_, 0, std::size_t(desc_.Width));  // a fresh place reads as zeroed
        pl6::ResourceBinding binding{};
        binding.size = desc_.Width;
        binding.buffer = device_.arena.buffer;
        binding.buffer_offset = va_;
        binding.va = va_;
        binding.host = cpu_writable() ? device_.arena.mapped + va_ : nullptr;
        binding.host_readable = (heap_.Type == D3D12_HEAP_TYPE_READBACK ||
                                 (heap_.Type == D3D12_HEAP_TYPE_CUSTOM &&
                                  heap_.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK));
        device_.context->add_resource(id(), binding);
        return S_OK;
    }

    HRESULT create_texture(const Format& format, const std::vector<VkFormat>& castable = {}) {
        auto& vk = device_.context->vk;
        const bool volume = desc_.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        const UINT depth = volume ? desc_.DepthOrArraySize : 1;
        const bool one_d = desc_.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        if (desc_.MipLevels == 0) desc_.MipLevels = full_mips(desc_.Width, desc_.Height, depth);
        TextureCreateInfo create(desc_, format, device_.color_attachment_usable(format.format));
        VkImageCreateInfo& info = create.info;
        if (!castable.empty()) {
            // D3D12 always allows a view in the resource's own format, whether or not the castable list names
            // it. Vulkan requires every view format to be in the image's format list, so add it when missing.
            view_formats_ = castable;
            if (std::find(view_formats_.begin(), view_formats_.end(), format.format) == view_formats_.end())
                view_formats_.push_back(format.format);
            if (create.e5_views &&  // PROJECTL6_R32_E5_VIEWS
                std::find(view_formats_.begin(), view_formats_.end(), VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) ==
                    view_formats_.end())
                view_formats_.push_back(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32);
            if (format.r9g9b9e5_as_r32_uint) {
                // The R9G9B9E5 emulation needs its E5B9G9R9 views whatever the list names (TextureCreateInfo).
                for (VkFormat pair : {VK_FORMAT_R32_UINT, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32})
                    if (std::find(view_formats_.begin(), view_formats_.end(), pair) == view_formats_.end())
                        view_formats_.push_back(pair);
            }
            info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            create.format_list.viewFormatCount = std::uint32_t(view_formats_.size());
            create.format_list.pViewFormats = view_formats_.data();
            create.format_list.pNext = info.pNext == &create.format_list ? create.format_list.pNext : info.pNext;
            info.pNext = &create.format_list;
        }
        const std::uint32_t samples = info.samples;
        // Textures the CPU reads and writes (WriteToSubresource/ReadFromSubresource) copy on the host when they can.
        // (A D24 texture stored as D32 goes through the staged copy: the host copy would not convert. Nor would it
        // repack a 96-bit texture's 12-byte texels.)
        host_transfer_ = cpu_visible() && samples == 1 && !format.d24_as_float && !format.rgb96 &&
                         device_.host_transfer_format(format.format);
        rgb96_ = format.rgb96;
        e5_views_ = create.e5_views;
        if (host_transfer_) info.usage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;
        HRESULT support = device_.check_image_support(info);
        if (support == E_INVALIDARG && host_transfer_) {
            host_transfer_ = false;  // staging copies do not require host-transfer usage
            info.usage &= ~VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;
            support = device_.check_image_support(info);
        }
        if (FAILED(support)) return support;
        device_.share(info);
        const VkResult created = vk.vkCreateImage(device_.info.device, &info, nullptr, &image_);
        if (created != VK_SUCCESS) {
            if (created == VK_ERROR_OUT_OF_HOST_MEMORY || created == VK_ERROR_OUT_OF_DEVICE_MEMORY)
                return E_OUTOFMEMORY;
            if (!view_formats_.empty()) {
                log_once("castable format list refused by Vulkan; count", int(view_formats_.size()));
                return E_INVALIDARG;
            }
            return E_OUTOFMEMORY;
        }
        VkMemoryRequirements requirements{};
        vk.vkGetImageMemoryRequirements(device_.info.device, image_, &requirements);
        const bool hot = (desc_.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                         D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) != 0;
        memory_ = device_.allocate(requirements, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &memory_flags_, false, nullptr,
                                   hot ? 1.0f : 0.5f);
        if (!memory_ || vk.vkBindImageMemory(device_.info.device, image_, memory_, 0) != VK_SUCCESS)
            return E_OUTOFMEMORY;
        // PROJECTL6_IMAGE_BIND_SHORT: DeviceState::allocate gives exactly requirements.size, dedicated, bound at 0.
        pl6_note_image_bind(image_, info, requirements, memory_, requirements.size, 0,
                            "create_texture: committed or placed texture, own VkDeviceMemory");

        pl6::ResourceBinding binding{};
        binding.image = image_;
        binding.typeless = format.typeless && format.aspects == VK_IMAGE_ASPECT_COLOR_BIT;  // views name their format
        binding.castable_view_formats = !view_formats_.empty();  // a castable list made the image mutable
        binding.rgb96 = format.rgb96;
        binding.depth24_as_float = format.d24_as_float;
        binding.depth24 = format.d24;
        binding.format = format.format;
        binding.aspects = format.aspects;
        binding.width = std::uint32_t(desc_.Width);
        binding.height = one_d ? 1u : desc_.Height;
        binding.mip_levels = desc_.MipLevels;
        binding.array_layers = info.arrayLayers;
        binding.depth = depth;
        binding.volume = volume;
        binding.line = one_d;
        binding.samples = samples;
        binding.color_attachment = (info.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0;
        binding.sampled = (info.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0;
        binding.simultaneous_access = (desc_.Flags & D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS) != 0;
        binding.not_zeroed = (heap_flags_ & D3D12_HEAP_FLAG_CREATE_NOT_ZEROED) != 0;
        // With the bindless set, a view's descriptor has one layout for as long as it lives (bind_image).
        binding.sampled_in_general = device_.bindless != nullptr;
        format_ = format.format;
        r9g9b9e5_as_r32_uint_ = format.r9g9b9e5_as_r32_uint;
        aspects_ = format.aspects;
        image_address_ = device_.next_image_address.fetch_add(256);
        note_image_owner();
        binding_ = binding;
        // Agent S3: the first 64 runtime image addresses, made and destroyed (the lighting PS samples a 1x1
        // T# at 0x100000800 that names "a runtime image address with no live texture").
        if (image_address_ < (std::uint64_t(1) << 32) + 64 * 256)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_EARLY_IMAGE made 0x%llx: dim %d %llux%u mips %u format %d flags 0x%x placed %d\n",
                         static_cast<unsigned long long>(image_address_), int(desc_.Dimension),
                         static_cast<unsigned long long>(desc_.Width), desc_.Height, desc_.MipLevels, int(desc_.Format),
                         unsigned(desc_.Flags), int(placed_));
        if (static std::atomic<int> shown{0}; pl6_env::getenv("PROJECTL6_CONSOLE_DRAW_DUMP") && shown.fetch_add(1) < 8192)
            std::fprintf(stderr, "[rt] d3d12: image 0x%llx (resource 0x%llx): %llux%u mips %u format %d flags 0x%x placed %d layout %d\n",
                         static_cast<unsigned long long>(image_address_), static_cast<unsigned long long>(id()),
                         static_cast<unsigned long long>(desc_.Width), desc_.Height, desc_.MipLevels,
                         int(desc_.Format), unsigned(desc_.Flags), int(placed_), int(desc_.Layout));
        if (host_transfer_) {
            // Moved to GENERAL and zero-filled on the host now, so the CPU can copy into it before any command
            // list has touched it (a first GPU use would otherwise zero-fill over what the CPU wrote).
            if (!host_initialize()) return E_OUTOFMEMORY;
            device_.context->add_resource(id(), binding, VK_IMAGE_LAYOUT_GENERAL);
            return S_OK;
        }
        // Never used yet: the first command that touches a part zero-fills it and moves it to the layout of the
        // state that command expects (vulkan_replay.h, initialize), so no submission is needed here.
        device_.context->add_resource(id(), binding, VK_IMAGE_LAYOUT_UNDEFINED);
        return S_OK;
    }

    // D3D12 reports the placement alignment of a description that left it 0: 64 KiB, or 4 MiB for a multisampled
    // texture. One the description asked for is kept. Measured on the PC runtime and WARP (d3d12_resource_desc_test).
    D3D12_RESOURCE_DESC STDMETHODCALLTYPE GetDesc() override {
        D3D12_RESOURCE_DESC desc = desc_;
        if (!desc.Alignment) {
            desc.Alignment = (desc.SampleDesc.Count > 1 && !is_tiled_layout(desc.Layout))
                                 ? D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT
                                 : D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
        }
        return desc;
    }

    // Both sparse resources and the committed fallback report the reserved layout and have no heap of their own.
    void make_reserved(D3D12_TEXTURE_LAYOUT layout) {
        reserved_ = true;
        desc_.Layout = layout;
    }
    bool reserved() const { return reserved_; }
    // A committed resource: neither placed in a heap nor reserved. It owns its memory, like a heap does.
    bool committed() const { return !placed_ && !reserved_; }

    // D3D12 answers only for committed and placed resources (E_INVALIDARG for reserved ones, measured on the PC
    // runtime).
    // Buffers only, as on D3D12; textures have no GPU VA (images are reached through descriptors). An acceleration
    // structure reports its real device address (instance descriptors and builds hand it to the driver); other
    // buffers report their console VA into the GPU address arena.
    D3D12_GPU_VIRTUAL_ADDRESS STDMETHODCALLTYPE GetGPUVirtualAddress() override {
        if (accel_) return gpu_va_;
        // A title-placed texture (device slot 133) is at the address the title placed it, as on the console: the
        // title computes its page-pool pages from that address and releases them later (kind-5 page ops). Host
        // pages standing in there (texture_cpu_shadow) put those releases outside the title's GPU page window
        // (int3 at 0xf7c5c, FAILED unmaps, Series S run 36, Series X run 35).
        if (!va_ && desc_.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && title_address_)
            return reinterpret_cast<D3D12_GPU_VIRTUAL_ADDRESS>(title_address_);
        if (!va_ && desc_.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && texture_cpu_shadow()) return shadow_address();
        return va_;
    }

    // Diagnostic stand-in (PROJECTL6_TEXTURE_SHADOW=1): the console title takes a texture's GPU address as its CPU
    // address (unified memory) and writes texels there; the PC runtime gives textures no GPU address (0), which the
    // title then writes through. Such a texture gets host pages of its size instead, so the writes land; they do not
    // reach the image yet (an upload from the title's layout is still to do).
    static bool texture_cpu_shadow() {
        static const bool on = [] {
            char v[8] = {};
            return pl6_env::GetA("PROJECTL6_TEXTURE_SHADOW", v, sizeof v) && v[0] == '1';
        }();
        return on;
    }
    static std::mutex& shadow_registry_mutex() {
        static std::mutex m;
        return m;
    }
    static std::set<Resource*>& shadow_registry() {
        static std::set<Resource*> s;
        return s;
    }
    static std::set<Resource*>& mirror_registry() {  // textures mapped with a pointer (guarded by the same mutex)
        static std::set<Resource*> s;
        return s;
    }
    // The resources of a registry, each with a reference, taken under shadow_registry_mutex() and worked on after it
    // is released: the passes used to hold it for their whole scan (a mirror pass of 1039 ms for 0.1 MiB, an
    // ExecuteCommandLists of 3 s spent in uploads), blocking every Map, Unmap and resource release meanwhile. A
    // resource whose last reference is already gone (its destructor waits for the lock) is skipped.
    struct Held {
        std::vector<Resource*> list;
        Held() = default;
        Held(const Held&) = delete;
        Held& operator=(const Held&) = delete;
        ~Held() {
            for (Resource* r : list) r->Release();
        }
    };
    static void hold(const std::set<Resource*>& registry, Held& out) {
        out.list.reserve(registry.size());
        for (Resource* r : registry)
            if (r->try_add_ref()) out.list.push_back(r);
    }

public:
    // The hang dump's memory section: host bytes the runtime keeps beside the textures' images.
    struct HostCopies {
        std::uint64_t mirror_bytes = 0, mirrors = 0, shadow_bytes = 0, shadows = 0, snapshot_bytes = 0, snapshots = 0;
    };
    static HostCopies host_copies() {
        HostCopies h;
        std::lock_guard registry(shadow_registry_mutex());  // a diagnostic: counts only, no copies under it
        for (Resource* r : mirror_registry()) {
            std::lock_guard lock(r->mirror_mutex_);
            for (const Mirror& m : r->mirrors_)
                if (m.bytes) {
                    h.mirror_bytes += m.size;
                    ++h.mirrors;
                }
        }
        for (Resource* r : shadow_registry())
            if (r->shadow_) {
                h.shadow_bytes += r->shadow_bytes_;
                ++h.shadows;
            }
        for (Resource* r : title_registry()) {
            std::lock_guard lock(r->mirror_mutex_);
            if (!r->title_snapshot_.empty()) {
                h.snapshot_bytes += r->title_snapshot_.capacity();
                ++h.snapshots;
            }
        }
        return h;
    }


    // A texture the title maps once and keeps writing through the pointer (Bink's frame buffers, registered with
    // BinkRegisterFrameBuffers, take a new video frame every few presents and are never unmapped) would show its
    // first contents forever if the mirror only went up at Unmap. Every submission therefore uploads the mirrors
    // whose pages were written since the last one (Windows write watch). PROJECTL6_MIRROR_UPLOAD=0 turns it off.
    // force: from Bink's frame-ready point (bink_trace::frame_ready_hook), which skips the 15 ms throttle.
    static void upload_dirty_mirrors(bool force = false) {
        static const bool on = [] {
            char v[8] = {};
            return !(pl6_env::GetA("PROJECTL6_MIRROR_UPLOAD", v, sizeof v) && v[0] == '0');
        }();
        if (!on) return;
        // The console's ordering: what the CPU wrote before ExecuteCommandLists is what that submission's GPU work
        // reads (unified memory). Bink decodes a frame into one of its three buffers on its own threads and submits
        // the draw that shows it after the decode; a pass that runs while a decode is still going uploads only the
        // rows written so far, so the submission that shows the frame must find and upload the rest. Before 25.11 a
        // pass ran at most every 15 ms and a submission that came sooner, or while another thread's pass was still
        // packing, went on without one: the frame was shown with its top from this decode and its bottom from three
        // frames ago (the video "flickers as if cut"). Now:
        //  - a pass that found written rows is followed by a pass at the very next submission (the decode may still
        //    have been running); only after a pass that found nothing is the next one throttled to 15 ms;
        //  - a submission waits for another thread's pass instead of skipping it, and then makes its own, so the
        //    upload value it waits for on the GPU (console_upload_fence) covers every CPU write before its call.
        static std::mutex pass_mutex;
        static std::atomic<bool> last_found{true};
        static std::atomic<ULONGLONG> last{0};
        std::lock_guard pass(pass_mutex);
        const ULONGLONG now = GetTickCount64();
        if (!force && !last_found.load(std::memory_order_relaxed) && now - last.load(std::memory_order_relaxed) < 15)
            return;
        last.store(now, std::memory_order_relaxed);
        static const bool timed = pl6_env::GetA("PROJECTL6_TIME_EXECUTE", nullptr, 0) > 0;
        LARGE_INTEGER t0{}, t1{}, t2{}, t3{};
        if (timed) QueryPerformanceCounter(&t0);
        Held held;  // released after the batch is submitted: its jobs point into these resources' mirrors
        {
            std::lock_guard registry(shadow_registry_mutex());
            hold(mirror_registry(), held);
        }
        if (held.list.empty()) return;
        MirrorBatch batch(held.list.front()->device_);
        for (Resource* r : held.list)
            r->upload_written_mirrors(&r->device_ == &batch.device ? &batch : nullptr);
        last_found.store(!batch.jobs.empty() || batch.fallbacks != 0, std::memory_order_relaxed);
        if (timed) QueryPerformanceCounter(&t1);
        batch.copy();
        if (timed) QueryPerformanceCounter(&t2);
        batch.submit();
        if (timed) {
            QueryPerformanceCounter(&t3);
            LARGE_INTEGER f{};
            QueryPerformanceFrequency(&f);
            const auto ms = [&](const LARGE_INTEGER& a, const LARGE_INTEGER& b) {
                return double(b.QuadPart - a.QuadPart) * 1000.0 / double(f.QuadPart);
            };
            static std::atomic<int> shown{0};
            if ((ms(t0, t3) >= 2.0 && shown.fetch_add(1, std::memory_order_relaxed) < 400) || ms(t0, t3) >= 50.0)
                std::fprintf(stderr, "[rt] d3d12: mirror uploads %.1f ms: scan %.1f (incl. %u unbatched copies %.1f), "
                             "pack %.1f, submit %.1f; %u batched planes, %.1f MiB, %u rows skipped as unwritten\n",
                             ms(t0, t3), ms(t0, t1), batch.fallbacks, batch.fallback_ms, ms(t1, t2), ms(t2, t3),
                             unsigned(batch.jobs.size()), double(batch.bytes) / 1048576.0, batch.rows_skipped);
        }
    }

    // One pass of mirror uploads packed into a chunk of the device's UploadRing (see there).
    struct MirrorBatch {
        struct Job {
            Resource* resource;
            UINT subresource;
            const std::byte* source;  // the first dirty row in the mirror
            std::uint64_t offset;     // in the ring
            std::uint64_t bytes;
            std::uint32_t first_row, rows, width, pitch;
        };
        DeviceState& device;
        std::vector<Job> jobs;
        std::uint32_t chunk = UINT32_MAX;
        std::uint64_t used = 0, bytes = 0;
        unsigned fallbacks = 0, rows_skipped = 0;
        double fallback_ms = 0;

        explicit MirrorBatch(DeviceState& d) : device(d) {}

        bool ring_ready() {
            auto& ring = device.upload_ring;
            if (ring.tried) return ring.mapped != nullptr;
            ring.tried = true;
            auto& vk = device.context->vk;
            const VkDevice dev = device.info.device;
            VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            info.size = ring.kChunk * ring.kChunks;
            info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            device.share(info);
            if (vk.vkCreateBuffer(dev, &info, nullptr, &ring.buffer) != VK_SUCCESS) return false;
            VkMemoryRequirements requirements{};
            vk.vkGetBufferMemoryRequirements(dev, ring.buffer, &requirements);
            void* mapped = nullptr;
            ring.memory = device.allocate(requirements,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
            ring.fence = std::make_unique<pl6::VulkanFence>(*device.context, 0);
            if (!ring.memory || vk.vkBindBufferMemory(dev, ring.buffer, ring.memory, 0) != VK_SUCCESS ||
                vk.vkMapMemory(dev, ring.memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS ||
                !ring.fence->semaphore()) {
                if (ring.memory) vk.vkFreeMemory(dev, ring.memory, nullptr);
                vk.vkDestroyBuffer(dev, ring.buffer, nullptr);
                ring.buffer = VK_NULL_HANDLE;
                ring.memory = VK_NULL_HANDLE;
                std::fputs("[rt] d3d12: the mapped-texture upload ring could not be made; uploads stay one by one\n",
                           stderr);
                return false;
            }
            ring.mapped = static_cast<std::byte*>(mapped);
            ring.binding.buffer = ring.buffer;
            ring.binding.size = info.size;
            device.context->add_resource(reinterpret_cast<pl6::ResourceId>(&ring.binding), ring.binding);
            std::fprintf(stderr, "[rt] d3d12: mapped-texture upload ring: %u x %llu MiB, one submission per pass\n",
                         ring.kChunks, static_cast<unsigned long long>(ring.kChunk >> 20));
            return true;
        }

        // Room for `size` bytes in this pass's chunk (taken, and waited free, on first use); false: not batched.
        bool reserve(std::uint64_t size, std::uint64_t& offset) {
            auto& ring = device.upload_ring;
            if (!ring_ready()) return false;
            if (chunk == UINT32_MAX) {
                chunk = ring.next;
                ring.next = (ring.next + 1) % ring.kChunks;
                if (ring.chunk_value[chunk] && ring.fence->completed() < ring.chunk_value[chunk])
                    ring.fence->wait(ring.chunk_value[chunk], UINT64_MAX);
            }
            const std::uint64_t at = (used + 4095) & ~std::uint64_t(4095);
            if (at + size > ring.kChunk) return false;
            used = at + size;
            offset = chunk * ring.kChunk + at;
            return true;
        }

        // The packing: rows are copied as they are (the mirror's pitch is already the footprint's, 256-aligned), the
        // planes of a pass in parallel when there is more than one.
        void copy() {
            if (jobs.empty()) return;
            std::byte* base = device.upload_ring.mapped;
            const auto one = [base](const Job& j) { std::memcpy(base + j.offset, j.source, std::size_t(j.bytes)); };
            std::vector<std::future<void>> rest;
            for (std::size_t i = 1; i < jobs.size(); ++i)
                rest.push_back(std::async(std::launch::async, one, std::cref(jobs[i])));
            one(jobs[0]);
            for (auto& f : rest) f.get();
        }

        void submit() {
            if (jobs.empty()) return;
            auto& ring = device.upload_ring;
            const auto ring_id = reinterpret_cast<pl6::ResourceId>(&ring.binding);
            pl6::CommandList list;
            bool recorded = true;
            for (const Job& j : jobs) {
                const pl6::CopyLocation texture{j.resource->id(), false, j.subresource, 0, 0, 0, 0, 0};
                const pl6::CopyLocation placed{ring_id, true, 0, j.offset, j.width, j.rows, 1, j.pitch};
                recorded = recorded && list.copy_texture({texture, 0, j.first_row, 0, placed, false, {}});
            }
            pl6::ReplayResult result = pl6::ReplayResult::unsupported;
            if (recorded && list.close()) {
                std::lock_guard lock(device.staging_mutex);
                if (!device.staging_queue)
                    device.staging_queue = std::make_unique<pl6::VulkanQueue>(*device.context, device.info.queue,
                                                                                  device.info.queue_family);
                if (device.staging_queue->ok()) {
                    const pl6::CommandList* lists[] = {&list};
                    // The copies and the fence's signal in one submit (PROJECTL6_STAGING_ONE_SUBMIT).
                    const std::uint64_t value = ring.value + 1;
                    bool signalled = false;
                    result = device.staging_queue->execute_signal(lists, ring.fence->semaphore(), value, signalled);
                    if (result == pl6::ReplayResult::success) {
                        ring.value = value;
                        if (signalled) {
                            ring.chunk_value[chunk] = value;
                            ring.last_signal.store(value, std::memory_order_release);
                            g_mirror_upload_semaphore.store(ring.fence->semaphore(), std::memory_order_release);
                            g_mirror_upload_value.store(value, std::memory_order_release);
                        } else {
                            // Not signalled: wait for the queue, so the chunk and the planes are safe as before.
                            device.staging_queue->idle();
                        }
                    }
                }
            }
            if (result == pl6::ReplayResult::success) return;
            log_once("a batched mirror upload failed; the planes go one by one this time. Replay result", int(result));
            for (const Job& j : jobs) {
                D3D12_BOX box{0, j.first_row, 0, j.width, j.first_row + j.rows, 1};
                j.resource->cpu_copy(true, j.subresource, &box, const_cast<std::byte*>(j.source), j.pitch,
                                     j.pitch * j.rows);
            }
        }
    };

    // Title-placed textures fed from the title's pages (attach_title_pages), guarded by shadow_registry_mutex().
    static std::set<Resource*>& title_registry() {
        static std::set<Resource*> s;
        return s;
    }

    // PROJECTL6_TITLE_PAGES: which title-placed textures (device slot 133) take their texels from the title's pages.
    // Default "1": A8_UNORM ones, the UI's glyph caches (2048x2048 and 1024x1024, xbox layout 0x100, no RT/UAV
    // flags). "all": every one-byte shader-resource-only texture. "0": none, as before.
    static int title_pages_mode() {
        static const int mode = [] {
            // Off by default: the Series X run of 25.11 showed the title never writing a non-zero byte at the glyph
            // caches' pages (264 s), while comparing them cost ~110 ms per ExecuteCommandLists (about 4 fps): the
            // pages are the console's write-combined memory (xmem keeps PAGE_WRITECOMBINE, protection words 0x2404),
            // where every CPU read is uncached, and 5 MiB were read on every pass. "1" or "all" turn it on for the
            // experiment; the pages are then compared at Unmap and at most once a second.
            char v[8] = {};
            if (!pl6_env::GetA("PROJECTL6_TITLE_PAGES", v, sizeof v) || v[0] == '0') return 0;
            return std::strcmp(v, "all") == 0 ? 2 : 1;
        }();
        return mode;
    }

    // On the console a texture's memory is the title's: the UI's glyph rasterizer writes the A8 glyph cache straight
    // into the pages it placed the texture on (device slot 133), possibly through another VA of the same physical
    // pages (xmem maps them as views of one section, so every alias shows the same bytes; idea from VIctory,
    // Marvisak, GPL-3: "writes into physical pages are reported where the pages show"). The PC texture is an image in
    // the driver's memory those writes never reached: the glyph caches stayed zero (the mirror Map gave was written
    // with nothing: "0/4207 sampled bytes non-zero" up to upload #1024). Such a texture remembers the pages, Map
    // returns them (as the console's Map does), and every submission uploads mip 0 when the bytes there changed.
    // Only shader-resource-only textures: a render target or UAV is GPU-written, and its stale pages must not win.
    // Its own row in the VRAM breakdown (a slot-133 texture: the title placed it in its memory; with the flags
    // that keep it in VRAM, or one only sampled, the class the budget spills).
    void tag_title_placed() {
        const bool hot = (desc_.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                         D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) != 0;
        pl6::driver_calls::tag(memory_, hot ? "slot-133 textures: RT / depth / UAV" : "slot-133 textures: sampled");
    }

    void attach_title_pages(void* address) {
        title_address_ = static_cast<const std::uint8_t*>(address);  // for PROJECTL6_DUMP_GLYPHS, whatever the mode
        // PROJECTL6_TEXTURE_LINGER: a released texture kept over this range is reused now.
        if (address) device_.linger_range_ended(reinterpret_cast<std::uint64_t>(address), title_pages_bytes_for_stats(), true);
        if (pl6::mem_stats::on() && address && !mem_stats_va_) {
            mem_stats_va_ = reinterpret_cast<std::uint64_t>(address);
            pl6::mem_stats::Stats::get().note_resource(mem_stats_va_, title_pages_bytes_for_stats(),
                                                           image_ ? "texture" : "resource", gpu_writable_for_stats());
        }
        const int mode = title_pages_mode();
        if (!mode || !address || !image_ || desc_.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
            desc_.DepthOrArraySize != 1 || binding_.samples > 1 ||
            (desc_.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS |
                            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)))
            return;
        const bool a8 = desc_.Format == DXGI_FORMAT_A8_UNORM;
        const bool one_byte = a8 || desc_.Format == DXGI_FORMAT_R8_UNORM;
        if (!(a8 || (mode == 2 && one_byte))) return;
        {
            std::lock_guard<std::mutex> lock(mirror_mutex_);
            title_pages_ = static_cast<const std::uint8_t*>(address);
        }
        std::lock_guard registry(shadow_registry_mutex());
        title_registry().insert(this);
        static std::atomic<unsigned> logged{0};
        MEMORY_BASIC_INFORMATION page{};
        const DWORD protect = VirtualQuery(address, &page, sizeof page) ? page.Protect : 0;
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8)
            std::fprintf(stderr, "[rt] d3d12: title-placed texture %llux%u format %d (%p) is fed from the title's pages "
                         "at %p (mip 0, linear, rows 256-byte aligned; page protection 0x%lx%s)\n",
                         static_cast<unsigned long long>(desc_.Width), desc_.Height, int(desc_.Format),
                         static_cast<void*>(this), address, static_cast<unsigned long>(protect),
                         (protect & (PAGE_WRITECOMBINE | PAGE_NOCACHE)) ? ", uncached: slow to read" : "");
    }

    // 1 when `pages` differ from `snapshot` (now copied into it), 0 when they are the same, -1 when the pages cannot
    // be read any more (the title unmapped them). No C++ objects here: __try needs a frame without unwinding.
    static int refresh_title_snapshot(const std::uint8_t* pages, std::uint8_t* snapshot, std::size_t bytes) {
        __try {
            if (std::memcmp(pages, snapshot, bytes) == 0) return 0;
            std::memcpy(snapshot, pages, bytes);
            return 1;
        } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER
                                                                     : EXCEPTION_CONTINUE_SEARCH) {
            return -1;
        }
    }

    static void upload_title_textures() {
        if (!title_pages_mode()) return;
        static std::atomic<ULONGLONG> last{0};  // once a second: the pages are slow to read (title_pages_mode)
        const ULONGLONG now = GetTickCount64();
        ULONGLONG before = last.load(std::memory_order_relaxed);
        if (now - before < 1000 || !last.compare_exchange_strong(before, now)) return;
        Held held;
        {
            std::lock_guard registry(shadow_registry_mutex());
            hold(title_registry(), held);
        }
        for (Resource* r : held.list) r->upload_title_pages();
    }

    void upload_title_pages() {
        std::lock_guard<std::mutex> lock(mirror_mutex_);
        upload_title_pages_locked();
    }

    // Title textures in their console layout. A texture the title loads from disk (the language list's row bitmaps,
    // 960x128 BC3; UI images) is written into the pages device slot 133 placed it on, in the swizzle mode it was
    // baked in (the Layout word: 0x100 | mode; 0x105 SW_4KB_S, 0x102 SW_256B_D, 0x10a SW_64KB_D, 0x100 linear), and
    // the PC image never saw those bytes: it stayed zero. Such a texture is watched: every 250 ms (at most 32 MiB
    // read per pass, the pages being write-combined) its bytes are read; once they are non-zero and differ from the
    // last upload they are detiled (gfx10_swizzle.h) and written to every mip and slice. A texture whose bytes stayed
    // the same for 16 passes (4 s) is no longer watched. Shader-resource-only 2D textures and 2D arrays, any number
    // of mips (in the GFX10 mip chain, its mip tail included); a render target or UAV is the GPU's. Most of these
    // live in the streaming pool's GPU range, mapped by d3d12_xs queue slot 31 after the texture is made: pages not
    // mapped yet are waited for. PROJECTL6_TITLE_LAYOUTS=0 turns it off.
    static std::set<Resource*>& layout_registry() {  // guarded by shadow_registry_mutex()
        static std::set<Resource*> s;
        return s;
    }

    // d3d12_xs: a texture the proxy made, with its Xbox description. With PROJECTL6_XG_TILED, xg_xs gives the title a
    // GFX10 tiled layout for a 2D texture whose Layout word names a swizzle mode (0: the suggested one), and the title
    // writes it in that layout (through Map, CopyIntoSubresource, element offsets): the texture remembers the mode, so
    // its Map mirror is detiled on upload. Modes with a pipe/bank XOR (render targets, depth) are the GPU's.
    static void note_xbox_desc(ID3D12Resource* texture, const D3D12_RESOURCE_DESC& xbox_desc) {
        if (!rt::xg::tiled_layouts() || !rt::xg::console_texture_size(xbox_desc)) return;
        Resource* r = texture ? Resource::from<Resource>(static_cast<IUnknown*>(texture)) : nullptr;
        if (!r || !r->image_ || r->binding_.samples > 1) return;
        const auto word = static_cast<std::uint32_t>(xbox_desc.Layout);
        const std::uint32_t mode =
            word == 0 ? pl6::xg_tiled::suggested_mode(std::uint32_t(xbox_desc.Dimension), std::uint32_t(xbox_desc.Flags))
                      : word & 0xff;
        if (!pl6::xg_tiled::addressable(mode)) return;
        std::lock_guard<std::mutex> lock(r->mirror_mutex_);
        r->xg_mode_ = mode;
    }

    // The GFX10 mip chain of one array slice of this texture in swizzle `mode` (not linear), as xg_xs lays it out.
    bool console_chain(std::uint32_t mode, pl6::gfx10_swizzle::Chain& chain) {
        namespace sw = pl6::gfx10_swizzle;
        Region r{};
        if (!region(0, nullptr, r) || !r.rows || r.slices != 1) return false;
        const std::uint32_t k = std::max(1u, r.block.block);
        const std::uint32_t mips = std::max<std::uint32_t>(1, desc_.MipLevels);
        if (mips == 1) {
            chain = sw::Chain{};
            sw::Surface& one = chain.mip[0];
            if (!sw::describe(mode, r.block.bytes, (binding_.width + k - 1) / k, (binding_.height + k - 1) / k, one)) {
                log_once("a title texture's element size has no GFX10 swizzle; bytes", int(r.block.bytes));
                return false;
            }
            chain.mips = 1;
            chain.first_tail = 1;
            chain.slice_size = one.size;
            chain.valid = true;
            return true;
        }
        if (!sw::describe_chain(mode, r.block.bytes, k, binding_.width, binding_.height, mips, chain)) {
            log_once("a title texture's mip chain has no GFX10 layout here; mips", int(mips));
            return false;
        }
        return true;
    }

    // Detiles every mip of every array slice from `tiled` (chain.slice_size bytes per slice) into the image.
    HRESULT upload_console_layout(const pl6::gfx10_swizzle::Chain& chain, const std::uint8_t* tiled) {
        namespace sw = pl6::gfx10_swizzle;
        const std::uint32_t mips = std::max<std::uint32_t>(1, desc_.MipLevels);
        const std::uint32_t slices = std::max<std::uint32_t>(1, desc_.DepthOrArraySize);
        HRESULT hr = S_OK;
        // PROJECTL6_STAGING_BATCH (default on): every subresource in one staged copy, unless the image takes host
        // copies (cpu_copy then copies on the CPU, no submission).
        static const bool batch = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_STAGING_BATCH", v, sizeof v) && v[0] == '0');
        }();
        if (batch && image_ && !host_transfer_ && mips * slices > 1) {
            std::vector<std::vector<std::uint8_t>> detiled;
            std::vector<StagedPiece> pieces;
            detiled.reserve(std::size_t(mips) * slices);
            pieces.reserve(std::size_t(mips) * slices);
            for (std::uint32_t slice = 0; slice < slices; ++slice)
                for (std::uint32_t mip = 0; mip < mips; ++mip) {
                    const sw::Surface& s = chain.mip[mip];
                    const std::size_t row_pitch = std::size_t(s.width) * s.element_bytes;
                    std::vector<std::uint8_t>& rows = detiled.emplace_back(row_pitch * s.height, std::uint8_t(0));
                    sw::detile_mip(chain, mip, tiled + slice * chain.slice_size, rows.data(), row_pitch);
                    Region r{};
                    if (!region(mip + slice * mips, nullptr, r)) return E_INVALIDARG;
                    if (!r.rows || !r.slices) continue;
                    const std::byte* bytes = reinterpret_cast<const std::byte*>(rows.data());
                    const std::uint64_t depth_pitch = rows.size();
                    pieces.push_back({mip + slice * mips, r,
                                      [r, bytes, row_pitch, depth_pitch](std::byte* to, std::uint64_t pitch) {
                                          for (std::uint32_t z = 0; z < r.slices; ++z)
                                              for (std::uint32_t y = 0; y < r.rows; ++y)
                                                  std::memcpy(to + (std::uint64_t(z) * r.rows + y) * pitch,
                                                              bytes + z * depth_pitch + y * row_pitch, r.row_bytes);
                                      },
                                      [](const std::byte*, std::uint64_t) {}});
                }
            if (pieces.empty()) return S_OK;
            return staged_copies(true, pieces.data(), pieces.size());
        }
        std::vector<std::uint8_t> rows;
        for (std::uint32_t slice = 0; slice < slices; ++slice)
            for (std::uint32_t mip = 0; mip < mips; ++mip) {
                const sw::Surface& s = chain.mip[mip];
                const std::size_t row_pitch = std::size_t(s.width) * s.element_bytes;
                rows.assign(row_pitch * s.height, 0);
                sw::detile_mip(chain, mip, tiled + slice * chain.slice_size, rows.data(), row_pitch);
                const HRESULT one = cpu_copy(true, mip + slice * mips, nullptr, rows.data(), UINT(row_pitch),
                                             UINT(rows.size()));
                if (FAILED(one)) hr = one;
            }
        return hr;
    }

    // A tiled Map mirror (Mirror::tiled) uploaded: every subresource detiled from it.
    HRESULT upload_tiled_mirror(const void* bytes, std::size_t size) {
        const auto chain = std::make_unique<pl6::gfx10_swizzle::Chain>();
        if (!console_chain(xg_mode_, *chain) ||
            chain->slice_size * std::max<std::uint32_t>(1, desc_.DepthOrArraySize) > size)
            return E_FAIL;
        const HRESULT hr = upload_console_layout(*chain, static_cast<const std::uint8_t*>(bytes));
        static std::atomic<unsigned> shown{0};
        const unsigned n = shown.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: mapped texture %llux%u format %d upload #%u detiled from XG mode %u "
                         "(hr 0x%08lx)\n", static_cast<unsigned long long>(desc_.Width), desc_.Height,
                         int(desc_.Format), n, xg_mode_, static_cast<unsigned long>(hr));
        return hr;
    }

    // rt::d3d12_xs::committed_block_hook: a committed resource's memory from the title's XMemAlloc hook. A texture
    // reports it as its GPU address (it has none of its own: its image is in the driver's memory).
    static void adopt_title_block(ID3D12Resource* resource, void* block, std::uint64_t attributes, bool gpu_address) {
        Resource* r = Resource::from<Resource>(resource);
        if (!r || r->title_block_) return;
        r->title_block_ = block;
        r->title_block_attributes_ = attributes;
        if (gpu_address && !r->title_address_) r->title_address_ = static_cast<const std::uint8_t*>(block);
        if (block) r->device_.linger_range_ended(reinterpret_cast<std::uint64_t>(block), r->title_pages_bytes_for_stats(), true);
    }

    // PROJECTL6_TEXTURE_REPLACE (default on; =0 off): the title placed `new_texture` at the title address `old_texture`
    // was placed at (slot 133; or the old one's first page was unmapped or replaced before). On the console a T#
    // names the title address, so the title's existing descriptors keep sampling whatever texture is there and need
    // no new view; here they name the old texture's runtime image address, which ~Resource erased (forget_image),
    // and sampled the fallback (fd147: all 1215 loading-screen slideshow quads, 13 T#s, "hash table MISSING"). The
    // new texture takes the old one's address (and those the old one took over): the owner entry, and every T# filed
    // under it gets a view of the new image (DeviceState::refile_image). The old texture's destructor then forgets
    // only its own image's views (forget_image_of).
    static void texture_replaced(ID3D12Resource* old_texture, ID3D12Resource* new_texture) {
        static const bool on = pl6_on("PROJECTL6_TEXTURE_REPLACE");
        if (!on) return;
        Resource* o = old_texture ? Resource::from<Resource>(static_cast<IUnknown*>(old_texture)) : nullptr;
        Resource* n = new_texture ? Resource::from<Resource>(static_cast<IUnknown*>(new_texture)) : nullptr;
        if (!o || !n || o == n || !n->image_ || !o->image_ || n->sparse_image_ || n->binding_.samples > 1) return;
        if (!n->image_address()) return;
        std::vector<std::uint64_t> addresses;
        {
            std::lock_guard lock(image_owner_mutex());
            if (o->image_address_ && !o->address_handed_off_ && o->image_address_ != n->image_address_)
                addresses.push_back(o->image_address_);
            for (const std::uint64_t a : o->inherited_addresses_)
                if (a != n->image_address_) addresses.push_back(a);
            o->inherited_addresses_.clear();
            o->address_handed_off_ = true;
            for (const std::uint64_t a : addresses) {
                image_owners()[a] = static_cast<ID3D12Resource*>(n);
                n->inherited_addresses_.push_back(a);
            }
        }
        if (addresses.empty()) return;
        n->note_filed();  // PROJECTL6_TEXTURE_VALIDITY: it now carries the older texture's T#s
        const auto& d = n->desc_;
        const bool volume = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        const std::uint32_t mips = std::max<std::uint32_t>(1, d.MipLevels);
        const std::uint32_t layers = volume ? 1u : std::max<std::uint32_t>(1, d.DepthOrArraySize);
        unsigned refiled = 0, failed = 0;
        for (const std::uint64_t a : addresses)
            refiled += n->device_.refile_image(a, n->image_, n->format_, n->aspects_, mips, layers, volume,
                                               n->has_view_format_list(), n->r9g9b9e5_as_r32_uint_, failed);
        static std::atomic<std::uint64_t> replaced{0}, kept{0}, lost{0};
        const std::uint64_t count = replaced.fetch_add(1, std::memory_order_relaxed) + 1;
        const std::uint64_t k = kept.fetch_add(refiled, std::memory_order_relaxed) + refiled;
        const std::uint64_t l = lost.fetch_add(failed, std::memory_order_relaxed) + failed;
        if ((count & (count - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TEXTURE_REPLACE: %llu textures re-placed at a live title address, "
                                 "descriptors kept (%llu T#s filed again for the newer texture, %llu could not be: a "
                                 "type it cannot take); last %ux%u Vulkan format %d, %zu older address(es) "
                                 "(PROJECTL6_TEXTURE_REPLACE=0 off)\n",
                         static_cast<unsigned long long>(count), static_cast<unsigned long long>(k),
                         static_cast<unsigned long long>(l), unsigned(d.Width), unsigned(d.Height), int(n->format_),
                         addresses.size());
    }
    // PROJECTL6_TEXTURE_CARRY (default off; =1 on): PROJECTL6_TEXTURE_MATCH re-created the texture at a title address from
    // another description (`new_texture`); until the title-layout pass first uploads it from the title's memory, its
    // image is empty and every T# of it samples zeros. The older texture's mips whose extent the new one has too
    // (same Vulkan format, same dimension, one sample) are copied into the new image, slice by slice, on the staging
    // queue (the one VkQueue every queue shares: the copy runs before any later upload of the new texture, which
    // then overwrites it with the title's bytes). A stand-in for the gap only: the first upload replaces it.
    static bool carry_on() {
        static const bool on = [] {
            char v[4] = {};
            const bool enabled = pl6_env::GetA("PROJECTL6_TEXTURE_CARRY", v, sizeof v) && v[0] == '1';
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TEXTURE_CARRY: %s\n",
                         enabled ? "on (a re-created texture gets the older one's matching mips until its upload)"
                                 : "off (a re-created texture is empty until its upload)");
            return enabled;
        }();
        return on;
    }
    static void texture_carry(ID3D12Resource* old_texture, ID3D12Resource* new_texture) {
        static std::atomic<std::uint64_t> carried{0}, refused{0}, regions_in_all{0};
        Resource* o = old_texture ? Resource::from<Resource>(static_cast<IUnknown*>(old_texture)) : nullptr;
        Resource* n = new_texture ? Resource::from<Resource>(static_cast<IUnknown*>(new_texture)) : nullptr;
        const auto refuse = [&](const char* why) {
            const std::uint64_t k = refused.fetch_add(1, std::memory_order_relaxed) + 1;
            if ((k & (k - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TEXTURE_CARRY: %llu re-created textures not carried (last: %s)\n",
                             static_cast<unsigned long long>(k), why);
        };
        if (!o || !n || o == n || !o->image_ || !n->image_) return refuse("no image");
        if (o->sparse_image_ || n->sparse_image_ || o->binding_.samples > 1 || n->binding_.samples > 1)
            return refuse("sparse or multisampled");
        const auto& od = o->desc_;
        const auto& nd = n->desc_;
        constexpr auto kDepth = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        if (o->format_ != n->format_ || od.Dimension != nd.Dimension || (od.Flags & kDepth) || (nd.Flags & kDepth))
            return refuse("another Vulkan format or dimension, or depth");
        const bool volume = nd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        if (nd.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D && !volume) return refuse("not 2D or 3D");
        const std::uint32_t om = std::max<std::uint32_t>(1, od.MipLevels);
        const std::uint32_t nm = std::max<std::uint32_t>(1, nd.MipLevels);
        const std::uint32_t slices =
            volume ? 1u : std::min<std::uint32_t>(std::max<std::uint32_t>(1, od.DepthOrArraySize),
                                                  std::max<std::uint32_t>(1, nd.DepthOrArraySize));
        const auto extent = [volume](const D3D12_RESOURCE_DESC& d, std::uint32_t mip) {
            const std::uint64_t depth =
                volume ? std::max<std::uint64_t>(1, std::uint64_t(d.DepthOrArraySize) >> mip) : 1;
            return std::array<std::uint64_t, 3>{std::max<std::uint64_t>(1, d.Width >> mip),
                                                std::max<std::uint64_t>(1, std::uint64_t(d.Height) >> mip), depth};
        };
        pl6::CommandList list;
        unsigned regions = 0;
        for (std::uint32_t m = 0; m < nm; ++m) {
            const auto want = extent(nd, m);
            for (std::uint32_t k = 0; k < om; ++k) {
                if (extent(od, k) != want) continue;
                for (std::uint32_t s = 0; s < slices; ++s) {
                    const pl6::CopyLocation dst{n->id(), false, m + s * nm, 0, 0, 0, 0, 0};
                    const pl6::CopyLocation src{o->id(), false, k + s * om, 0, 0, 0, 0, 0};
                    if (list.copy_texture(pl6::CopyTexture{dst, 0, 0, 0, src, false, {}})) ++regions;
                }
                break;
            }
        }
        if (!regions) return refuse("no mip of the same extent");
        if (!list.close()) return refuse("the copy list did not close");
        DeviceState& device = n->device_;
        std::unique_lock lock(device.staging_mutex);
        device.retire_staging(false);
        if (!device.staging_queue || !device.staging_queue->ok() || !device.staging_fence)
            return refuse("no staging queue yet");
        std::uint64_t room = 0;
        if (!device.staging_queue->has_room(room)) return refuse("the staging queue is full");
        const pl6::CommandList* lists[] = {&list};
        bool signalled = false;
        const pl6::ReplayResult result = device.staging_queue->execute_signal(
            lists, device.staging_fence->semaphore(), device.staging_value + 1, signalled);
        if (result != pl6::ReplayResult::success) return refuse("the copy was refused");
        if (signalled) ++device.staging_value;
        const std::uint64_t c = carried.fetch_add(1, std::memory_order_relaxed) + 1;
        const std::uint64_t r = regions_in_all.fetch_add(regions, std::memory_order_relaxed) + regions;
        if ((c & (c - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TEXTURE_CARRY: %llu re-created textures got the older one's matching "
                         "mips (%llu subresources); last %llux%u mips %u from %llux%u mips %u\n",
                         static_cast<unsigned long long>(c), static_cast<unsigned long long>(r),
                         static_cast<unsigned long long>(nd.Width), nd.Height, nm,
                         static_cast<unsigned long long>(od.Width), od.Height, om);
    }
    // PROJECTL6_TEXTURE_REPLACE: whether `address` (a T#'s) is one this texture took over from an older one.
    bool took_over_address(std::uint64_t address) const {
        std::lock_guard lock(image_owner_mutex());
        return std::find(inherited_addresses_.begin(), inherited_addresses_.end(), address) !=
               inherited_addresses_.end();
    }
    // PROJECTL6_TEXTURE_VALIDITY: a view of this texture filed its T# now (write_image_descriptor); the slot-133 registry
    // does not drop a texture filed in the last seconds (texture_filed_hook).
    void note_filed() const { filed_ms_.store(GetTickCount64(), std::memory_order_relaxed); }
    static std::uint64_t filed_tick(ID3D12Resource* texture) {
        Resource* r = texture ? Resource::from<Resource>(static_cast<IUnknown*>(texture)) : nullptr;
        return r ? r->filed_ms_.load(std::memory_order_relaxed) : 0;
    }
    // PROJECTL6_TEXTURE_USED: the table scan of an issued draw/dispatch met a T# naming this image at `tick`
    // (stamp_table_textures, image_owner_mutex held); the registry does not drop a texture used recently.
    void note_used(std::uint64_t tick) const { used_ms_.store(tick, std::memory_order_relaxed); }
    static std::uint64_t used_tick(ID3D12Resource* texture) {
        Resource* r = texture ? Resource::from<Resource>(static_cast<IUnknown*>(texture)) : nullptr;
        return r ? r->used_ms_.load(std::memory_order_relaxed) : 0;
    }

