// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 12262-12461):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: Heap, literal samplers, entry picking, RootSignature, CachedBlob.
// Preceded by: d3d12/vk/resource.members_b_title.inc (pipeline_state_helpers is its own translation unit since phase 2a).
// A heap (section 3.3): a range of the GPU address arena, as large as the game asked for, so a placed buffer can
// name any 64 KiB-aligned offset in it. Textures placed in it still get their own VkDeviceMemory; the offset is only
// their key, which keeps optimal-tiling images out of the arena's memory type.
class Heap final
    : public Child<Heap, ID3D12HeapStubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable, ID3D12Heap> {
public:
    // {5d20c7a4-8e13-4b6d-9f27-3a1c94e0b7d8}
    static constexpr GUID kTag{0x5d20c7a4, 0x8e13, 0x4b6d, {0x9f, 0x27, 0x3a, 0x1c, 0x94, 0xe0, 0xb7, 0xd8}};

    Heap(DeviceState& device, const D3D12_HEAP_DESC& desc) : device_(device), desc_(desc) {
        VkDeviceSize offset = 0;
        if (device_.arena.mapped &&
            device_.arena_allocate(desc_.SizeInBytes, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, offset,
                                   DeviceState::arena_heap)) {
            allocation_ = std::shared_ptr<const pl6::TileHeapAllocation>(
                new pl6::TileHeapAllocation{device_.arena.memory, offset, desc_.SizeInBytes,
                                                device_.arena.memory_type},
                [&device](const pl6::TileHeapAllocation* allocation) {
                    device.arena_release(allocation->offset, allocation->size, DeviceState::arena_heap);
                    delete allocation;
                });
        }
    }

    // An existing heap (OpenExistingHeapFromAddress): `memory` is the caller's committed range imported with
    // VK_EXT_external_memory_host, and the heap owns that VkDeviceMemory, not the range. Not in the arena.
    Heap(DeviceState& device, const D3D12_HEAP_DESC& desc, VkDeviceMemory memory, std::uint32_t memory_type,
         const void* address)
        : device_(device), desc_(desc), host_address_(address) {
        allocation_ = std::shared_ptr<const pl6::TileHeapAllocation>(
            new pl6::TileHeapAllocation{memory, 0, desc_.SizeInBytes, memory_type},
            [device = device_.info.device, free = device_.context->vk.vkFreeMemory]
            (const pl6::TileHeapAllocation* allocation) {
                free(device, allocation->memory, nullptr);
                delete allocation;
            });
    }

    // As the host reports it (measured against the PC runtime, d3d12_vulkan_device_test compare_heap_descs): the
    // alignment the heap was placed with (64 KiB for an Alignment of 0) and the one node for a node mask of 0, as the
    // layer's resources, descriptor heaps and queues already answer.
    D3D12_HEAP_DESC STDMETHODCALLTYPE GetDesc() override {
        D3D12_HEAP_DESC desc = desc_;
        desc.Alignment = alignment();
        desc.Properties.CreationNodeMask = 1;
        desc.Properties.VisibleNodeMask = 1;
        return desc;
    }

    bool reserved() const { return bool(allocation_); }
    // An existing heap: the caller's memory, not an arena range, so offset() is not a place in the arena.
    const void* host_address() const { return host_address_; }
    VkDeviceSize offset() const { return allocation_->offset; }
    UINT64 bytes() const { return desc_.SizeInBytes; }
    UINT64 alignment() const { return desc_.Alignment ? desc_.Alignment : D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT; }
    const D3D12_HEAP_PROPERTIES& properties() const { return desc_.Properties; }
    D3D12_HEAP_FLAGS flags() const { return desc_.Flags; }
    std::shared_ptr<const pl6::TileHeapAllocation> tiles(const pl6::VulkanContext& context, bool image,
                                                           std::uint32_t memory_types) {
        const auto denied = image ? D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES : D3D12_HEAP_FLAG_DENY_BUFFERS;
        if (device_.context.get() != &context || desc_.Properties.Type != D3D12_HEAP_TYPE_DEFAULT ||
            (desc_.Flags & denied) || host_address_) return {};
        std::lock_guard lock(backing_mutex_);
        if (!image && device_.tiles_share_arena()) {
            if (tile_allocation_) return {};
            arena_tiles_ = true;
            return allocation_;
        }
        // Vulkan only guarantees sparse aliasing between compatible images. A texture tile heap has its own
        // backing, so a heap already used for buffer tiles or placed buffers cannot also map texture tiles.
        if (arena_tiles_ || (tile_allocation_ && image_tiles_ != image)) return {};
        if (placed_buffer_ || (image && placed_image_)) return {};
        if (!tile_allocation_) {
            std::uint32_t memory_type = 0;
            if (!image) memory_types = device_.sparse_buffer_memory_types;
            const VkMemoryRequirements requirements{desc_.SizeInBytes, pl6::tile_size_in_bytes,
                                                    memory_types};
            const auto memory = device_.allocate(requirements, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                                                  nullptr, !image, &memory_type);
            if (!memory) return {};
            image_tiles_ = image;
            tile_allocation_ = std::shared_ptr<const pl6::TileHeapAllocation>(
                new pl6::TileHeapAllocation{memory, 0, desc_.SizeInBytes, memory_type},
                [device = device_.info.device, free = device_.context->vk.vkFreeMemory]
                (const pl6::TileHeapAllocation* allocation) {
                    free(device, allocation->memory, nullptr);
                    delete allocation;
                });
        }
        return tile_allocation_;
    }

    bool use_as_placed_resource(bool buffer) {
        std::lock_guard lock(backing_mutex_);
        // A placed resource cannot alias the separate sparse memory allocation.
        if (tile_allocation_ && (buffer || image_tiles_)) return false;
        (buffer ? placed_buffer_ : placed_image_) = true;
        return true;
    }

private:
    DeviceState& device_;
    D3D12_HEAP_DESC desc_;
    const void* host_address_ = nullptr;
    std::shared_ptr<const pl6::TileHeapAllocation> allocation_;
    std::mutex backing_mutex_;
    std::shared_ptr<const pl6::TileHeapAllocation> tile_allocation_;
    bool placed_buffer_ = false;
    bool placed_image_ = false;
    bool arena_tiles_ = false;
    bool image_tiles_ = false;
};

// The S#s a shader builds from immediates (literal_samplers in its index entry) are named by no heap slot, so
// nothing else gives them a sampler and a hash-table key: without this their lookup finds the fallback sampler
// (index 0) and the shader samples with the wrong filter and address modes (docs/design.md, Literal samplers).
// Registering is idempotent and also runs when the pipeline is created again.
void register_literal_samplers(DeviceState& device, const pl6::ShaderEntry& entry) {
    for (const pl6::gfx10::SamplerWords& words : entry.literal_samplers)
        if (!device.bind_sampler(words))
            log_once("a shader's literal S# got no sampler (no bindless set, or its sampler array is full); "
                     "literal S#s in that shader:",
                     int(entry.literal_samplers.size()));
}

// Among index entries for one program (containers with the same FSSM program; 789 groups in the 26,503-shader
// corpus), the one to build: the first that `fits` and declares no set-0 bindings (the cheaper pipeline); else the
// first that fits; else the first without bindings; else the first. Null when there is none.
template<typename Fits>
const pl6::ShaderEntry* pick_entry(const std::vector<const pl6::ShaderEntry*>& candidates, Fits&& fits) {
    const pl6::ShaderEntry* fitting = nullptr;
    const pl6::ShaderEntry* unbound = nullptr;
    for (const pl6::ShaderEntry* e : candidates) {
        const bool fit = fits(*e);
        if (fit && !e->binding_count) return e;
        if (fit && !fitting) fitting = e;
        if (!e->binding_count && !unbound) unbound = e;
    }
    if (fitting) return fitting;
    if (unbound) return unbound;
    return candidates.empty() ? nullptr : candidates.front();
}

// Whether the input layout has an element for every ordinary (non-system-value) input of the vertex shader.
bool layout_feeds(const pl6::ShaderEntry& vs, const D3D12_INPUT_LAYOUT_DESC& layout) {
    for (const auto& input : vs.input_signature) {
        if (input.system_value) continue;
        bool fed = false;
        for (UINT i = 0; i < layout.NumElements && !fed; ++i)
            fed = layout.pInputElementDescs[i].SemanticIndex == input.semantic_index &&
                  equal_semantic(input.semantic, layout.pInputElementDescs[i].SemanticName);
        if (!fed) return false;
    }
    return true;
}

class RootSignature final
    : public Child<RootSignature, ID3D12RootSignatureStubs, ID3D12Object, ID3D12DeviceChild, ID3D12RootSignature> {
public:
    // {3e9b4a61-2d7c-4f18-b5a0-c71e8d92f036}
    static constexpr GUID kTag{0x3e9b4a61, 0x2d7c, 0x4f18, {0xb5, 0xa0, 0xc7, 0x1e, 0x8d, 0x92, 0xf0, 0x36}};
    RootSignature(RootArgumentLayout layout, std::string content)
        : layout_(std::move(layout)), content_(std::move(content)) {}
    const RootArgumentLayout& layout() const { return layout_; }
    // SHA-256 of the serialized root signature: a cached PSO matches root signatures with the same content.
    const std::string& content() const { return content_; }

private:
    RootArgumentLayout layout_;
    std::string content_;
};

// The ID3DBlob GetCachedBlob returns.
class CachedBlob final : public ID3DBlob {
public:
    explicit CachedBlob(std::vector<std::uint8_t> bytes) : bytes_(std::move(bytes)) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override {
        if (!out) return E_POINTER;
        if (riid == __uuidof(IUnknown) || riid == __uuidof(ID3D10Blob)) {
            AddRef();
            *out = static_cast<ID3DBlob*>(this);
            return S_OK;
        }
        *out = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG left = --refs_;
        if (!left) delete this;
        return left;
    }
    LPVOID STDMETHODCALLTYPE GetBufferPointer() override { return bytes_.data(); }
    SIZE_T STDMETHODCALLTYPE GetBufferSize() override { return bytes_.size(); }

private:
    std::vector<std::uint8_t> bytes_;
    std::atomic<ULONG> refs_{1};
};

