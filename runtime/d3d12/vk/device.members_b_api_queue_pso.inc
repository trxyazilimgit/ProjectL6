// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 18466-20107):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: class Device members (inside the class body): destructor, queues, lists, fences, signatures, pipelines.
// Preceded by: d3d12/vk/device.members_a_create.inc.
    ~Device() override {
        if (library_preload_.joinable()) library_preload_.join();
        // First: the warm-up's workers use the device, the bindless layout and the pipeline cache.
        if (state_.pso_store) state_.pso_store->stop();
        if (state_.context) {
            {
                std::lock_guard lock(state_.context->submit_mutex());
                state_.context->vk.vkDeviceWaitIdle(state_.info.device);
            }
            state_.context->stop_reaper();
            state_.context->drain_deleted_resources(UINT64_MAX);
            state_.context->set_bindless_release(nullptr, nullptr);
            state_.context->set_destroy_note(nullptr, nullptr);
            state_.context->set_bindless_current(nullptr);  // the retired generations go with state_.bindless below
            // PROJECTL6_BINDLESS_VIEW_AFTER_FLUSH: views no flush came for (the device is idle).
            std::lock_guard lock(state_.descriptor_mutex);
            auto& vk = state_.context->vk;
            for (const auto& [slot, views] : state_.slot_views)
                for (const auto& sv : views) vk.vkDestroyImageView(state_.info.device, sv.view, nullptr);
            for (const auto& sv : state_.views_after_flush) vk.vkDestroyImageView(state_.info.device, sv.view, nullptr);
            for (const auto& [image, memory] : state_.images_waiting) {
                vk.vkDestroyImage(state_.info.device, image, nullptr);
                if (memory) vk.vkFreeMemory(state_.info.device, memory, nullptr);
            }
            state_.slot_views.clear();
            state_.views_after_flush.clear();
            state_.image_views_waiting.clear();
            state_.images_waiting.clear();
        }
        if (state_.staging_queue) {
            state_.staging_queue->idle();
            std::lock_guard lock(state_.staging_mutex);
            state_.retire_staging(true);
        }
        state_.staging_pool_clear();  // PROJECTL6_STAGING_POOL: the queue is idle
        state_.staging_queue.reset();  // it uses the context
        if (state_.context && state_.bindless) {
            // Every texture is gone by now (each held this device), and its views with it; samplers remain.
            std::lock_guard lock(state_.descriptor_mutex);
            for (const auto& [key, sampler] : state_.sampler_entries)
                state_.context->vk.vkDestroySampler(state_.info.device, sampler, nullptr);
            state_.sampler_entries.clear();
            state_.bindless.reset();
        }
        state_.report_arena();
        if (state_.context && state_.arena.buffer) {
            auto& vk = state_.context->vk;
            vk.vkDestroyBuffer(state_.info.device, state_.arena.buffer, nullptr);
            if (state_.arena.memory) vk.vkFreeMemory(state_.info.device, state_.arena.memory, nullptr);
        }
        state_.save_pipeline_cache(true);
        state_.pso_store.reset();
        if (state_.pipeline_cache_handle)
            state_.context->vk.vkDestroyPipelineCache(state_.info.device, state_.pipeline_cache_handle, nullptr);
        if (state_.side_cache_handle)  // saved with the main cache above
            state_.context->vk.vkDestroyPipelineCache(state_.info.device, state_.side_cache_handle, nullptr);
        if (state_.fresh_cache_handle)  // merged into the side cache file above
            state_.context->vk.vkDestroyPipelineCache(state_.info.device, state_.fresh_cache_handle, nullptr);
        if (state_.dictionary_primer_handle)  // registered the dictionary first (prime_pipeline_dictionary)
            state_.context->vk.vkDestroyPipelineCache(state_.info.device, state_.dictionary_primer_handle, nullptr);
        if (state_.gpl_cache_handle)  // PROJECTL6_GPL=1: saved with the main cache above
            state_.context->vk.vkDestroyPipelineCache(state_.info.device, state_.gpl_cache_handle, nullptr);
        if (DeviceState::gpl_owner.load() == &state_) DeviceState::gpl_owner.store(nullptr);
        state_.context.reset();
        if (owned_.device) owned_.destroy_device(owned_.device, nullptr);
        if (owned_.instance) owned_.destroy_instance(owned_.instance, nullptr);
    }

    bool ok() const { return state_.context && state_.context->loaded(); }
    const VulkanDeviceInfo& info() const { return state_.info; }
    // Acceleration-structure resources work: KHR builds, or the XDXR records (which need the GPU address arena).
    bool acceleration_structures() const {
        return state_.info.ray_tracing || (state_.info.xdxr_acceleration_structures && state_.info.buffer_device_address);
    }
    bool upload_in_vram() const { return state_.upload_in_vram; }
    pl6::VulkanContext& context() { return *state_.context; }
    const pl6::BindlessSet* bindless() const { return state_.bindless.get(); }
    const DeviceState& state() const { return state_; }
    IUnknown* holder() { return identity(); }
    bool bind_sampler(const pl6::gfx10::SamplerWords& words) { return state_.bind_sampler(words); }
    void own(const OwnedRuntime& owned) { owned_ = owned; }
    void set_outer(IUnknown* outer) { outer_ = outer; }

    UINT STDMETHODCALLTYPE GetNodeCount() override { return 1; }

    // The Vulkan physical device's LUID, which is the DXGI adapter's on Windows. Zero (logged) when the driver has
    // none to report (deviceLUIDValid false).
    LUID STDMETHODCALLTYPE GetAdapterLuid() override { return state_.luid; }

    // The CUSTOM equivalent of a standard heap type, from the D3D12 documentation's table for a NUMA adapter
    // (D3D12_FEATURE_ARCHITECTURE answers UMA = FALSE): DEFAULT is GPU-only memory in L1, UPLOAD write-combined
    // and READBACK write-back system memory in L0, GPU_UPLOAD write-combined L1. CUSTOM and unknown types have
    // no equivalent and get an all-zero answer (D3D12 reports them through the debug layer), with node 0 in both node
    // masks as the host runtime gives it (d3d12_fence_timing_test compares CUSTOM, an unknown type and node mask 2).
    D3D12_HEAP_PROPERTIES STDMETHODCALLTYPE GetCustomHeapProperties(UINT node_mask, D3D12_HEAP_TYPE type) override {
        D3D12_HEAP_PROPERTIES properties{};
        properties.CreationNodeMask = properties.VisibleNodeMask = 1;
        if (node_mask > 1) {
            log_once("GetCustomHeapProperties node mask", int(node_mask));
            return properties;
        }
        switch (type) {
        case D3D12_HEAP_TYPE_DEFAULT:
            properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE;
            properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L1;
            break;
        case D3D12_HEAP_TYPE_UPLOAD:
            properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE;
            properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
            break;
        case D3D12_HEAP_TYPE_READBACK:
            properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
            properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
            break;
        case D3D12_HEAP_TYPE_GPU_UPLOAD:
            properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE;
            properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L1;
            break;
        default:
            log_once("GetCustomHeapProperties heap type without a custom equivalent:", int(type));
            return properties;
        }
        properties.Type = D3D12_HEAP_TYPE_CUSTOM;
        return properties;
    }

    HRESULT STDMETHODCALLTYPE SetEventOnMultipleFenceCompletion(ID3D12Fence* const* fences, const UINT64* values,
                                                                UINT count, D3D12_MULTIPLE_FENCE_WAIT_FLAGS flags,
                                                                HANDLE event) override {
        return set_event_on_multiple_fence_completion(*state_.context, fences, values, count, flags, event);
    }
    HRESULT STDMETHODCALLTYPE GetDeviceRemovedReason() override {
        if (removed_.load(std::memory_order_acquire)) return DXGI_ERROR_DEVICE_REMOVED;
        return (state_.context && state_.context->is_device_lost()) ? DXGI_ERROR_DEVICE_REMOVED : S_OK;
    }

    // Residency and power (D3D-33, docs/d3d12_vulkan.md section 4.1). Vulkan has no residency API: memory from
    // vkAllocateMemory stays usable by the device until vkFreeMemory, and paging under pressure is the kernel
    // driver's job (WDDM on Windows), invisible to the application. So every pageable object of this device is
    // always resident, MakeResident has nothing to do and Evict, which D3D12 documents as a hint the runtime may
    // defer, can be dropped. Only the arguments are checked; the objects themselves are not touched.
    HRESULT STDMETHODCALLTYPE MakeResident(UINT count, ID3D12Pageable* const* objects) override {
        return count && !objects ? E_INVALIDARG : S_OK;
    }

    HRESULT STDMETHODCALLTYPE Evict(UINT count, ID3D12Pageable* const* objects) override {
        return count && !objects ? E_INVALIDARG : S_OK;
    }

    // Device1: priorities only order what the OS evicts first under memory pressure. VK_EXT_pageable_device_local_memory
    // could pass them on, but it is optional and changes no result, so they are accepted and dropped. Any UINT is a
    // valid priority (the D3D12_RESIDENCY_PRIORITY values are named points, the low 24 bits a refinement). As on the
    // host runtime (d3d12_residency_test, RTX 3060 / 610.88), only objects that own their memory take one: committed
    // resources and heaps. A placed resource (a reserved one too, by the same rule; not measured), a descriptor heap, a query heap or a fence is E_INVALIDARG.
    // The host also removes its device then (DXGI_ERROR_INVALID_CALL); the layer doesn't, since a console title that
    // sets priorities on its placed resources would lose its device over a hint.
    HRESULT STDMETHODCALLTYPE SetResidencyPriority(UINT count, ID3D12Pageable* const* objects,
                                                   const D3D12_RESIDENCY_PRIORITY* priorities) override {
        if (count && (!objects || !priorities)) return E_INVALIDARG;
        for (UINT i = 0; i < count; ++i) {
            if (from<Heap>(objects[i])) continue;
            const Resource* resource = from<Resource>(objects[i]);
            if (!resource || !resource->committed()) return E_INVALIDARG;
        }
        return S_OK;
    }

    // Device3: the asynchronous MakeResident. The objects are already resident, so the work is complete at once
    // and the fence is signalled from the CPU now. The caller's queue Wait on it must not hang, which is why the
    // signal is kept although the residency part is a no-op. DENY_OVERBUDGET cannot fail: nothing is paged in. A
    // null fence is accepted, as the host runtime does: there is nothing to signal.
    HRESULT STDMETHODCALLTYPE EnqueueMakeResident(D3D12_RESIDENCY_FLAGS flags, UINT count,
                                                  ID3D12Pageable* const* objects, ID3D12Fence* fence,
                                                  UINT64 value) override {
        if ((count && !objects) || (flags & ~D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET)) return E_INVALIDARG;
        return fence ? fence->Signal(value) : S_OK;
    }

    // Stable power state pins GPU clocks for profiling, a developer-mode feature on Windows. Vulkan has no clock
    // control (vendor tools do it outside the API), and the game's frame does not depend on the clocks, so the
    // request is accepted. Success is what D3D12 returns on a machine where the call is allowed.
    HRESULT STDMETHODCALLTYPE SetStablePowerState(BOOL) override { return S_OK; }

    // Device6: lets the driver run background shader recompilation and profiling-guided optimisation. Vulkan
    // drivers do that, if at all, without an API to steer it, so there is nothing to start or stop. The completion
    // event is set at once, since no measurement is running, and no further measurements are wanted.
    HRESULT STDMETHODCALLTYPE SetBackgroundProcessingMode(D3D12_BACKGROUND_PROCESSING_MODE mode,
                                                          D3D12_MEASUREMENTS_ACTION action, HANDLE event,
                                                          BOOL* further_measurements) override {
        if (unsigned(mode) > unsigned(D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_PROFILING_BY_SYSTEM) ||
            unsigned(action) > unsigned(D3D12_MEASUREMENTS_ACTION_DISCARD_PREVIOUS))
            return E_INVALIDARG;
        if (further_measurements) *further_measurements = FALSE;
        if (event) SetEvent(event);
        return S_OK;
    }

    // STUB
    HRESULT STDMETHODCALLTYPE EnumerateMetaCommands(UINT* count, D3D12_META_COMMAND_DESC*) override {
        if (!count) return E_INVALIDARG;
        *count = 0;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE EnumerateMetaCommandParameters(REFGUID, D3D12_META_COMMAND_PARAMETER_STAGE, UINT*,
                                                             UINT*, D3D12_META_COMMAND_PARAMETER_DESC*) override {
        return E_INVALIDARG;
    }

    HRESULT STDMETHODCALLTYPE CreateMetaCommand(REFGUID, UINT, const void*, SIZE_T, REFIID, void** out) override {
        if (out) *out = nullptr;
        return E_INVALIDARG;
    }

    // STUB
    D3D12_DRIVER_MATCHING_IDENTIFIER_STATUS STDMETHODCALLTYPE CheckDriverMatchingIdentifier(
        D3D12_SERIALIZED_DATA_TYPE type, const D3D12_SERIALIZED_DATA_DRIVER_MATCHING_IDENTIFIER*) override {
        return type == D3D12_SERIALIZED_DATA_RAYTRACING_ACCELERATION_STRUCTURE
                   ? D3D12_DRIVER_MATCHING_IDENTIFIER_UNRECOGNIZED
                   : D3D12_DRIVER_MATCHING_IDENTIFIER_UNSUPPORTED_TYPE;
    }

    // STUB
    void STDMETHODCALLTYPE RemoveDevice() override { removed_.store(true, std::memory_order_release); }

    HRESULT STDMETHODCALLTYPE CreateCommandQueue(const D3D12_COMMAND_QUEUE_DESC* desc, REFIID riid,
                                                 void** out) override {
        constexpr auto method = "ID3D12Device::CreateCommandQueue";
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        // As the host runtime: no bundle queues, the three D3D12 priorities (realtime refused, below), one flag and
        // one node. A valid description without an output is E_UNEXPECTED there, not a capability check.
        if (desc->Type == D3D12_COMMAND_LIST_TYPE_BUNDLE || UINT(desc->Type) > D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE ||
            (desc->Priority != D3D12_COMMAND_QUEUE_PRIORITY_NORMAL &&
             desc->Priority != D3D12_COMMAND_QUEUE_PRIORITY_HIGH &&
             desc->Priority != D3D12_COMMAND_QUEUE_PRIORITY_GLOBAL_REALTIME) ||
            (desc->Flags & ~D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT) || desc->NodeMask > 1) {
            log_once("CreateCommandQueue refused (type, priority, flags or node mask), type", desc->Type);
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        // Global realtime priority needs SeIncreaseBasePriorityPrivilege enabled in the effective token, as on the
        // Windows D3D12 runtime; without it, this answer. Vulkan queue priorities (and VK_KHR_global_priority) are
        // fixed at vkCreateDevice time before CreateCommandQueue is called, so a privileged request leases from the
        // device's pre-created VkQueue pool like D3D12_COMMAND_QUEUE_PRIORITY_HIGH and logs the approximation once.
        if (desc->Priority == D3D12_COMMAND_QUEUE_PRIORITY_GLOBAL_REALTIME && !has_global_realtime_privilege()) {
            log_once("CreateCommandQueue refused (global realtime priority), type", desc->Type);
            return d3d12_trace::result(method, DXGI_ERROR_ACCESS_DENIED);
        }
        if (!out) return d3d12_trace::result(method, E_UNEXPECTED);
        *out = nullptr;
        if (desc->Type != D3D12_COMMAND_LIST_TYPE_DIRECT && desc->Type != D3D12_COMMAND_LIST_TYPE_COMPUTE &&
            desc->Type != D3D12_COMMAND_LIST_TYPE_COPY) return d3d12_trace::result(method, E_INVALIDARG);
        if (desc->Priority == D3D12_COMMAND_QUEUE_PRIORITY_GLOBAL_REALTIME)
            log_once("CreateCommandQueue: global realtime priority runs on a standard-priority Vulkan queue, type",
                     desc->Type);
        // Caller-owned devices that only provide the legacy queue cannot acquire more handles from their VkDevice.
        if (state_.info.command_queues.empty())
            return d3d12_trace::result(method, create_command_queue(*state_.context, state_.info.queue,
                                                                     state_.info.queue_family, *desc, riid, out,
                                                                     identity(), state_.clock));
        // A VkQueue of the type's own family first, then the graphics family; shared when every one is in use.
        const bool compute = desc->Type == D3D12_COMMAND_LIST_TYPE_COMPUTE;
        const bool copy = desc->Type == D3D12_COMMAND_LIST_TYPE_COPY;
        auto& own_users = compute ? compute_users_ : copy_users_;
        const auto& own_queues = compute ? state_.info.compute_queues : state_.info.copy_queues;
        const std::uint32_t own_family = compute ? state_.info.compute_family : state_.info.copy_family;
        const std::span<const std::uint32_t> own =
            compute || copy ? std::span<const std::uint32_t>(own_users) : std::span<const std::uint32_t>();
        std::vector<std::uint32_t>* users = nullptr;
        std::size_t slot = 0;
        std::uint32_t sharing = 0;  // other D3D12 queues already on the chosen VkQueue
        {
            std::lock_guard lock(queue_mutex_);
            const auto chosen = pl6::pick_queue_slot({own, queue_users_});
            if (chosen.pool == SIZE_MAX) return d3d12_trace::result(method, E_OUTOFMEMORY);  // no VkQueue at all
            users = chosen.pool == 0 ? &own_users : &queue_users_;
            slot = chosen.index;
            sharing = (*users)[slot]++;
        }
        const bool own_pool = users != &queue_users_;
        if (sharing)
            log_once("CreateCommandQueue: every Vulkan queue of the family is in use; this D3D12 queue shares one with "
                     "the others on it (their batches run in submission order), type", desc->Type);
        // Child holds a device reference until after the lease has been released.
        std::shared_ptr<void> lease(nullptr, [this, users, slot](void*) {
            std::lock_guard lock(queue_mutex_);
            --(*users)[slot];
        });
        const VkQueue queue = own_pool ? own_queues[slot] : state_.info.command_queues[slot];
        const std::uint32_t family = own_pool ? own_family : state_.info.queue_family;
        return d3d12_trace::result(method, create_command_queue(*state_.context, queue, family, *desc, riid, out,
                                                                 identity(), state_.clock, std::move(lease)));
    }

    HRESULT STDMETHODCALLTYPE CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE type, REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device::CreateCommandAllocator";
        return d3d12_trace::result(method, create_command_allocator(type, riid, out, identity()));
    }

    HRESULT STDMETHODCALLTYPE CreateCommandList(UINT node_mask, D3D12_COMMAND_LIST_TYPE type,
                                                ID3D12CommandAllocator* allocator, ID3D12PipelineState* state,
                                                REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device::CreateCommandList";
        if (out) *out = nullptr;
        if (node_mask & ~1u) return d3d12_trace::result(method, E_INVALIDARG);  // one node, as the host answers
        // The initial pipeline state is set as SetPipelineState would set it (a bundle's is its first deferred call).
        HRESULT hr = create_command_list(type, allocator, riid, out, identity(), state);
        return d3d12_trace::result(method, hr);
    }

    // Device4: a list created closed, without an allocator.
    HRESULT STDMETHODCALLTYPE CreateCommandList1(UINT node_mask, D3D12_COMMAND_LIST_TYPE type,
                                                 D3D12_COMMAND_LIST_FLAGS, REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device4::CreateCommandList1";
        // The host runtime's order ("command list1:" cases): one node and a type up to VIDEO_ENCODE, then a null
        // output is E_UNEXPECTED.
        if (out) *out = nullptr;
        if ((node_mask & ~1u) || UINT(type) > UINT(D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE))
            return d3d12_trace::result(method, E_INVALIDARG);
        if (!out) return d3d12_trace::result(method, E_UNEXPECTED);
        ID3D12CommandAllocator* allocator = nullptr;
        HRESULT hr = create_command_allocator(type, IID_PPV_ARGS(&allocator), identity());
        if (FAILED(hr)) return d3d12_trace::result(method, hr);
        ID3D12GraphicsCommandList* list = nullptr;
        hr = create_command_list(type, allocator, IID_PPV_ARGS(&list), identity());
        allocator->Release();
        if (FAILED(hr)) return d3d12_trace::result(method, hr);
        list->Close();
        hr = list->QueryInterface(riid, out);
        list->Release();
        return d3d12_trace::result(method, hr);
    }

    HRESULT STDMETHODCALLTYPE CreateFence(UINT64 initial, D3D12_FENCE_FLAGS flags, REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device::CreateFence";
        // As the host runtime: known flags only, cross-adapter only when shared, and no non-monitored fences
        // (refused there even with both sharing flags). A null output is a capability check.
        constexpr UINT known = D3D12_FENCE_FLAG_SHARED | D3D12_FENCE_FLAG_SHARED_CROSS_ADAPTER |
                               D3D12_FENCE_FLAG_NON_MONITORED;
        if ((UINT(flags) & ~known) || (flags & D3D12_FENCE_FLAG_NON_MONITORED) ||
            ((flags & D3D12_FENCE_FLAG_SHARED_CROSS_ADAPTER) && !(flags & D3D12_FENCE_FLAG_SHARED))) {
            log_once("CreateFence refused, flags", int(flags));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        if (!out) return d3d12_trace::result(method, S_FALSE);
        return d3d12_trace::result(method, create_fence(*state_.context, initial, flags, riid, out,
                                                        identity()));
    }

    HRESULT STDMETHODCALLTYPE CreateCommandSignature(const D3D12_COMMAND_SIGNATURE_DESC* desc,
                                                     ID3D12RootSignature* root_signature, REFIID riid,
                                                     void** out) override {
        if (out) *out = nullptr;
        // The host refuses these with E_INVALIDARG (compare_invalid_arguments, "command signature:"): one node, a
        // known type per argument, exactly one draw or dispatch and it comes last, a root signature for root
        // arguments, and a stride that is a multiple of 4 and holds every argument.
        if (!desc || desc->NumArgumentDescs == 0 || !desc->pArgumentDescs || (desc->NodeMask & ~1u))
            return E_INVALIDARG;
        UINT64 size = 0;  // 64-bit: a large Num32BitValuesToSet must not wrap past ByteStride
        for (UINT i = 0; i < desc->NumArgumentDescs; ++i) {
            const D3D12_INDIRECT_ARGUMENT_DESC& arg = desc->pArgumentDescs[i];
            switch (arg.Type) {
            case D3D12_INDIRECT_ARGUMENT_TYPE_DRAW: size += sizeof(D3D12_DRAW_ARGUMENTS); break;
            case D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED: size += sizeof(D3D12_DRAW_INDEXED_ARGUMENTS); break;
            case D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH: size += sizeof(D3D12_DISPATCH_ARGUMENTS); break;
            case D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS: size += sizeof(D3D12_DISPATCH_RAYS_DESC); break;
            case D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH: size += sizeof(D3D12_DISPATCH_MESH_ARGUMENTS); break;
            case D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW: size += sizeof(D3D12_VERTEX_BUFFER_VIEW); break;
            case D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW: size += sizeof(D3D12_INDEX_BUFFER_VIEW); break;
            case D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT: size += UINT64{4} * arg.Constant.Num32BitValuesToSet; break;
            case compat::kIndirectArgumentIncrementingConstant: size += 4; break;
            case D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW:
            case D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW:
            case D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW: size += sizeof(D3D12_GPU_VIRTUAL_ADDRESS); break;
            default: return E_INVALIDARG;
            }
            const bool draw = arg.Type <= D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH ||
                              arg.Type == D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS ||
                              arg.Type == D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH;
            const bool root_argument = !draw && arg.Type != D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW &&
                                       arg.Type != D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW;
            if (draw != (i + 1 == desc->NumArgumentDescs) || (root_argument && !root_signature)) return E_INVALIDARG;
        }
        if (desc->ByteStride % 4 || desc->ByteStride < size) return E_INVALIDARG;
        if (!out) return E_UNEXPECTED;  // the host's answer for a valid description and no output
        pl6::IndirectKind kind;
        switch (desc->pArgumentDescs[desc->NumArgumentDescs - 1].Type) {
        case D3D12_INDIRECT_ARGUMENT_TYPE_DRAW: kind = pl6::IndirectKind::draw; break;
        case D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED: kind = pl6::IndirectKind::draw_indexed; break;
        case D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH: kind = pl6::IndirectKind::dispatch; break;
        // Replayed with vkCmdDrawMeshTasksIndirect(Count)EXT; without VK_EXT_mesh_shader the replay reports it
        // unsupported, as a direct DispatchMesh is.
        case D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH: kind = pl6::IndirectKind::dispatch_mesh; break;
        default: return E_NOTIMPL;
        }
        return create_command_signature(kind, desc->ByteStride, riid, out, identity());
    }

    void STDMETHODCALLTYPE GetRaytracingAccelerationStructurePrebuildInfo(
        const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS* desc,
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO* out) override {
        if (!out) return;
        *out = {};
        if (!desc) return;
        if (desc->Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL &&
            desc->Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL)
            return;
        if (desc->DescsLayout != D3D12_ELEMENTS_LAYOUT_ARRAY &&
            desc->DescsLayout != D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS)
            return;
        const bool is_tlas = (desc->Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL);
        if (!is_tlas && desc->NumDescs > 0) {
            if (desc->DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY) {
                if (!desc->pGeometryDescs) return;
            } else {
                if (!desc->ppGeometryDescs) return;
                for (UINT i = 0; i < desc->NumDescs; ++i)
                    if (!desc->ppGeometryDescs[i]) return;
            }
        }
        auto& vk = state_.context->vk;
        if (state_.context->xdxr_acceleration_structures()) {
            // XDXR records: the layout depends only on the triangle or instance count and on whether the nodes are
            // BOX16 (MINIMIZE_MEMORY, bottom level; xdxr_build.h). Its size has room for the most nodes a tree of
            // that many elements can have; a build's own size, in its header, is what COMPACTED_SIZE reports. An
            // update refits (no sort); the build's scratch size covers it.
            pl6::BuildAccelerationStructure build{};
            build.is_tlas = is_tlas;
            if (desc->Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY)
                build.build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR;
            if (build.is_tlas) {
                build.instance_count = desc->NumDescs;
            } else {
                for (UINT i = 0; i < desc->NumDescs; ++i) {
                    const D3D12_RAYTRACING_GEOMETRY_DESC* gd =
                        (desc->DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS)
                            ? desc->ppGeometryDescs[i]
                            : &desc->pGeometryDescs[i];
                    if (gd->Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES) continue;
                    pl6::RtTriangleGeometry t{};
                    t.vertex_count = gd->Triangles.VertexCount;
                    t.index_count = gd->Triangles.IndexCount;
                    t.index_type = gd->Triangles.IndexFormat == DXGI_FORMAT_UNKNOWN ? 0u : 1u;
                    build.triangles.push_back(t);
                }
            }
            pl6::XdxrLayout layout;
            if (!layout.compute(pl6::VulkanContext::xdxr_elements(build), build.is_tlas,
                                pl6::VulkanContext::xdxr_box16(build)))
                return;
            out->ResultDataMaxSizeInBytes = layout.size;
            out->ScratchDataSizeInBytes = layout.scratch;
            out->UpdateScratchDataSizeInBytes = layout.scratch;
            return;
        }
        if (!state_.info.ray_tracing || !vk.vkGetAccelerationStructureBuildSizesKHR) return;

        std::vector<VkAccelerationStructureGeometryKHR> geoms;
        std::vector<std::uint32_t> max_prims;
        if (is_tlas) {
            VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            g.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
            g.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
            g.geometry.instances.arrayOfPointers =
                desc->DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS ? VK_TRUE : VK_FALSE;
            geoms.push_back(g);
            max_prims.push_back(desc->NumDescs);
        } else {
            for (UINT i = 0; i < desc->NumDescs; ++i) {
                const D3D12_RAYTRACING_GEOMETRY_DESC* gd =
                    (desc->DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS)
                        ? (desc->ppGeometryDescs ? desc->ppGeometryDescs[i] : nullptr)
                        : (desc->pGeometryDescs ? &desc->pGeometryDescs[i] : nullptr);
                if (!gd || gd->Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES) continue;
                VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
                g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                g.flags = (gd->Flags & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE) ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0u;
                auto& tr = g.geometry.triangles;
                tr.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                tr.vertexFormat = (gd->Triangles.VertexFormat == DXGI_FORMAT_R32G32_FLOAT) ? VK_FORMAT_R32G32_SFLOAT
                                                                                           : VK_FORMAT_R32G32B32_SFLOAT;
                tr.vertexStride = gd->Triangles.VertexBuffer.StrideInBytes;
                tr.maxVertex = gd->Triangles.VertexCount ? (gd->Triangles.VertexCount - 1u) : 0u;
                tr.indexType = (gd->Triangles.IndexFormat == DXGI_FORMAT_R16_UINT)
                                   ? VK_INDEX_TYPE_UINT16
                                   : ((gd->Triangles.IndexFormat == DXGI_FORMAT_R32_UINT) ? VK_INDEX_TYPE_UINT32
                                                                                          : VK_INDEX_TYPE_NONE_KHR);
                geoms.push_back(g);
                const std::uint32_t prims =
                    (gd->Triangles.IndexFormat != DXGI_FORMAT_UNKNOWN && gd->Triangles.IndexCount >= 3)
                        ? (gd->Triangles.IndexCount / 3u)
                        : (gd->Triangles.VertexCount / 3u);
                max_prims.push_back(prims);
            }
        }
        if (geoms.empty()) return;

        VkAccelerationStructureBuildGeometryInfoKHR bgi{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        bgi.type = is_tlas ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                           : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        if (desc->Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE)
            bgi.flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        if (desc->Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE)
            bgi.flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        if (desc->Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD)
            bgi.flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
        if (desc->Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY)   // as the build gets it
            bgi.flags |= VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR;
        bgi.geometryCount = static_cast<std::uint32_t>(geoms.size());
        bgi.pGeometries = geoms.data();

        VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        vk.vkGetAccelerationStructureBuildSizesKHR(state_.info.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                   &bgi, max_prims.data(), &sizes);
        out->ResultDataMaxSizeInBytes = sizes.accelerationStructureSize;
        out->ScratchDataSizeInBytes = sizes.buildScratchSize;
        out->UpdateScratchDataSizeInBytes = sizes.updateScratchSize;
    }

    HRESULT STDMETHODCALLTYPE CreateDescriptorHeap(const D3D12_DESCRIPTOR_HEAP_DESC* desc, REFIID riid,
                                                   void** out) override {
        constexpr auto method = "ID3D12Device::CreateDescriptorHeap";
        if (out) *out = nullptr;
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        // As the host runtime: a null output is a capability check, answered before the rules below (S_FALSE even
        // for a shader-visible RTV heap). Zero descriptors are allowed, RTV and DSV heaps are never shader-visible,
        // one flag and one node.
        if (!out) return d3d12_trace::result(method, S_FALSE);
        if ((desc->Flags & ~D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) || desc->NodeMask > 1 ||
            ((desc->Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) &&
             (desc->Type == D3D12_DESCRIPTOR_HEAP_TYPE_RTV || desc->Type == D3D12_DESCRIPTOR_HEAP_TYPE_DSV))) {
            log_once("CreateDescriptorHeap refused (flags or node mask), type", desc->Type);
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        auto* heap = new DescriptorHeap(state_, *desc);
        heap->attach_device(identity());
        if (!heap->ok()) {
            heap->Release();
            return d3d12_trace::result(method, E_OUTOFMEMORY);
        }
        return d3d12_trace::result(method, hand_out(heap, riid, out));
    }

    HRESULT STDMETHODCALLTYPE CreateQueryHeap(const D3D12_QUERY_HEAP_DESC* desc, REFIID riid, void** out) override {
        if (out) *out = nullptr;
        // The host runtime's order (compare_invalid_arguments, "query heap:"): the description first, refused with
        // E_INVALIDARG for no queries, a node other than node 0 or a type past PIPELINE_STATISTICS1 (7; 6 has no
        // name in the SDK but the host takes it), then E_UNEXPECTED for a null output. A known type this layer
        // can't create stays E_NOTIMPL.
        if (!desc || !desc->Count || desc->NodeMask > 1 ||
            UINT(desc->Type) > UINT(D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1))
            return E_INVALIDARG;
        if (!out) return E_UNEXPECTED;
        auto* heap = new QueryHeap(state_);
        heap->attach_device(identity());
        if (const HRESULT hr = heap->create(*desc); FAILED(hr)) {
            heap->Release();
            return hr;
        }
        return hand_out(heap, riid, out);
    }

    HRESULT STDMETHODCALLTYPE CreateRootSignature(UINT node_mask, const void* blob, SIZE_T size, REFIID riid,
                                                  void** out) override {
        // The host runtime answers a null output with S_FALSE before it looks at the blob or the node mask
        // (compare_invalid_arguments, "root signature:"). Otherwise it refuses a node other than node 0, and a DXBC
        // container whose own size (the dword at +24) is not the size passed.
        if (!out) return S_FALSE;
        *out = nullptr;
        if (!blob || !size || (node_mask & ~1u)) return E_INVALIDARG;
        const auto* bytes = static_cast<const std::uint8_t*>(blob);
        if (size >= 28 && std::memcmp(bytes, "DXBC", 4) == 0) {
            std::uint32_t container_size = 0;
            std::memcpy(&container_size, bytes + 24, sizeof(container_size));
            if (container_size != size) return E_INVALIDARG;
        }
        // The repository's root-signature model (runtime/d3d12/model/root_signature.h): parse the RTS0 blob, then pack
        // the parameters into the 32 user-data dwords. pack() refuses what it cannot place (more than 32 dwords:
        // the console spills those to memory, in a layout that is still open), and so does this.
        const rt::rootsig::DecodeResult parsed = rt::rootsig::parse_rts0(bytes, size);
        if (!parsed.ok) {
            std::fprintf(stderr, "[rt] d3d12: root signature not understood: %s\n", parsed.error.c_str());
            return E_INVALIDARG;
        }
        // Two layouts, one per bind point (RootArgumentLayout): graphics keeps pack(), compute takes the console
        // layout pack_stage() measured (D3D-448). The signature is refused only when neither can place it.
        const rt::rootsig::PackResult packed = rt::rootsig::pack(parsed.sig);
        const rt::rootsig::StagePackResult compute_packed =
            rt::rootsig::pack_stage(parsed.sig, rt::rootsig::Stage::Compute);
        // PROJECTL6_COMPUTE_SPILL (default on; =0 refuses the compute layout as before): a signature whose compute
        // layout runs past s31 takes the console's spill array behind s[0:1] (pack_stage_spill). Before, such a
        // signature had no compute layout at all, and every root argument of its dispatches was dropped (runs
        // 99-104: the bvh/* builders at the cutscene ran with zero user data).
        static const bool compute_spill = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_COMPUTE_SPILL", v, sizeof v) && v[0] == '0');
        }();
        std::uint32_t spill_dwords = 0;
        const rt::rootsig::StagePackResult compute =
            compute_packed.ok || !compute_spill
                ? compute_packed
                : rt::rootsig::pack_stage_spill(parsed.sig, rt::rootsig::Stage::Compute, spill_dwords);
        const rt::rootsig::StagePackResult vertex = rt::rootsig::pack_stage(parsed.sig, rt::rootsig::Stage::Vertex);
        if (!packed.ok && !compute.ok) {
            std::fprintf(stderr, "[rt] d3d12: root signature refused: %s (compute: %s)\n", packed.error.c_str(),
                         compute.error.c_str());
            return E_INVALIDARG;
        }
        if (!packed.ok)
            std::fprintf(stderr, "[rt] d3d12: root signature usable for compute only: %s\n", packed.error.c_str());
        if (!compute.ok)
            std::fprintf(stderr, "[rt] d3d12: root signature usable for graphics only: %s\n", compute.error.c_str());
        else if (spill_dwords)
            std::fprintf(stderr, "[rt] d3d12: root signature's compute layout spills %u dwords to the array behind "
                         "s[0:1] (%s; PROJECTL6_COMPUTE_SPILL)\n", spill_dwords, compute_packed.error.c_str());
        RootArgumentLayout layout;
        layout.graphics_ok = packed.ok;
        layout.compute_ok = compute.ok;
        layout.compute_spill_dwords = compute.ok ? spill_dwords : 0;
        layout.console_ok = vertex.ok;
        if (console_graphics_layout()) layout.graphics_ok = vertex.ok;
        for (std::size_t i = 0; i < parsed.sig.params.size(); ++i) {
            std::uint32_t first = UINT32_MAX;
            for (std::uint32_t d = 0; packed.ok && d < packed.dword_count; ++d)
                if (packed.provenance[d].param_index == i) {
                    first = d;
                    break;
                }
            layout.parameters.push_back({parsed.sig.params[i].type, first, parsed.sig.params[i].num_values,
                                         compute.ok ? compute.first_sgpr[i] : rt::rootsig::kNoSgpr,
                                         vertex.ok ? vertex.first_sgpr[i] : rt::rootsig::kNoSgpr});
        }
        register_static_samplers(parsed.sig);
        auto* signature = new RootSignature(
            std::move(layout), pl6::sha256_hex({static_cast<const std::uint8_t*>(blob), size}));
        signature->attach_device(identity());
        return hand_out(signature, riid, out);
    }

    // PC slot 11; the Xbox ABI reaches it through device slots 62 and 67 (the proxy forwards).
    HRESULT STDMETHODCALLTYPE CreateComputePipelineState(const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid,
                                                         void** out) override {
        const pl6::frame_times::OutsideScope pl6_outside{pl6::frame_times::kOutsideCreatePipeline};  // PROJECTL6_FRAME_TIMES
        if (!out) return E_POINTER;
        *out = nullptr;
        if (!desc) return E_INVALIDARG;
        pl6::cached_pso::Key key = pipeline_key(*desc);
        if (const HRESULT hr = check_cached_pso(state_.pso_identity, key, desc->CachedPSO); FAILED(hr)) return hr;
        auto* pipeline = new PipelineState(state_);
        pipeline->attach_device(identity());
        if (const HRESULT hr = pipeline->create_compute(*desc); FAILED(hr)) {
            pipeline->Release();
            return hr;
        }
        pipeline->set_cache_key(std::move(key));
        return hand_out(pipeline, riid, out);
    }

    HRESULT STDMETHODCALLTYPE CreateGraphicsPipelineState(const D3D12_GRAPHICS_PIPELINE_STATE_DESC* desc, REFIID riid,
                                                          void** out) override {
        const pl6::frame_times::OutsideScope pl6_outside{pl6::frame_times::kOutsideCreatePipeline};  // PROJECTL6_FRAME_TIMES
        if (!out) return E_POINTER;
        *out = nullptr;
        if (!desc) return E_INVALIDARG;
        pl6::cached_pso::Key key = pipeline_key(*desc);
        if (const HRESULT hr = check_cached_pso(state_.pso_identity, key, desc->CachedPSO); FAILED(hr)) return hr;
        auto* pipeline = new PipelineState(state_);
        pipeline->attach_device(identity());
        if (const HRESULT hr = pipeline->create_graphics(*desc); FAILED(hr)) {
            pipeline->Release();
            return hr;
        }
        pipeline->set_cache_key(std::move(key));
        return hand_out(pipeline, riid, out);
    }

    // Device1: in-memory pipeline library (docs/d3d12_vulkan.md sections 3.6 and 4).
    HRESULT STDMETHODCALLTYPE CreatePipelineLibrary(const void* blob, SIZE_T size, REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device1::CreatePipelineLibrary";
        // A refused blob leaves *out as it was, as the host runtime does; a wrong interface nulls it (hand_out).
        if (size > 0) {
            const HRESULT checked = PipelineLibrary::check_blob(blob, size);
            if (FAILED(checked)) return d3d12_trace::result(method, checked);
        }
        if (!out) return d3d12_trace::result(method, S_FALSE);
        *out = nullptr;
        auto* lib = new PipelineLibrary();
        lib->attach_device(identity());
        return d3d12_trace::result(method, hand_out(lib, riid, out));
    }

    // Device9: process-wide shader cache sessions (in-memory and disk-backed) and control (D3D-34).
    HRESULT STDMETHODCALLTYPE CreateShaderCacheSession(const D3D12_SHADER_CACHE_SESSION_DESC* desc, REFIID riid,
                                                       void** out) override {
        constexpr auto method = "ID3D12Device9::CreateShaderCacheSession";
        if (out) *out = nullptr;
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        const GUID zero_guid{};
        if (std::memcmp(&desc->Identifier, &zero_guid, sizeof(GUID)) == 0)
            return d3d12_trace::result(method, E_INVALIDARG);
        if (desc->Mode != D3D12_SHADER_CACHE_MODE_MEMORY && desc->Mode != D3D12_SHADER_CACHE_MODE_DISK)
            return d3d12_trace::result(method, E_INVALIDARG);
        constexpr UINT kKnownFlags = D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED | D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR;
        if (UINT(desc->Flags) & ~kKnownFlags) return d3d12_trace::result(method, E_INVALIDARG);
        if (!out) return d3d12_trace::result(method, S_FALSE);
        std::wstring disk_path;
        if (desc->Mode == D3D12_SHADER_CACHE_MODE_DISK) {
            VkPhysicalDeviceProperties props{};
            if (state_.info.get_instance_proc && state_.info.instance && state_.info.physical) {
                if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                        state_.info.get_instance_proc(state_.info.instance, "vkGetPhysicalDeviceProperties")))
                    get_props(state_.info.physical, &props);
            }
            const auto path = shader_cache_disk_path(*desc, props);
            if (path.empty()) return d3d12_trace::result(method, E_FAIL);
            disk_path = path.wstring();
        }
        const ShaderCacheKey key{desc->Identifier, desc->Mode, std::move(disk_path)};
        auto& registry = process_shader_cache_registry();
        const UINT max_file_bytes = desc->MaximumValueFileSizeBytes ? desc->MaximumValueFileSizeBytes
                                                                    : ShaderCacheStore::kDefaultMaxValueFileBytes;
        std::shared_ptr<ShaderCacheStore> store;
        if (const HRESULT hr = registry.acquire(key, desc->Version, max_file_bytes, store); FAILED(hr))
            return d3d12_trace::result(method, hr);
        auto* session = new ShaderCacheSession(*desc, key, registry, std::move(store));
        session->attach_device(identity());
        return d3d12_trace::result(method, hand_out(session, riid, out));
    }

    HRESULT STDMETHODCALLTYPE ShaderCacheControl(D3D12_SHADER_CACHE_KIND_FLAGS kinds,
                                                 D3D12_SHADER_CACHE_CONTROL_FLAGS control) override {
        constexpr auto method = "ID3D12Device9::ShaderCacheControl";
        constexpr UINT kKnownKinds = D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CACHE_FOR_DRIVER |
                                     D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CONVERSIONS |
                                     D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_DRIVER_MANAGED |
                                     D3D12_SHADER_CACHE_KIND_FLAG_APPLICATION_MANAGED;
        constexpr UINT kKnownControls = D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE |
                                        D3D12_SHADER_CACHE_CONTROL_FLAG_ENABLE | D3D12_SHADER_CACHE_CONTROL_FLAG_CLEAR;
        if (!kinds || (UINT(kinds) & ~kKnownKinds) || !control || (UINT(control) & ~kKnownControls))
            return d3d12_trace::result(method, E_INVALIDARG);
        if ((control & D3D12_SHADER_CACHE_CONTROL_FLAG_ENABLE) && (control & D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE))
            return d3d12_trace::result(method, E_INVALIDARG);
        auto& registry = process_shader_cache_registry();
        if (kinds & D3D12_SHADER_CACHE_KIND_FLAG_APPLICATION_MANAGED) {
            if (control & D3D12_SHADER_CACHE_CONTROL_FLAG_CLEAR) registry.clear_all();
            if (control & D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE)
                registry.disabled.store(true, std::memory_order_relaxed);
            if (control & D3D12_SHADER_CACHE_CONTROL_FLAG_ENABLE)
                registry.disabled.store(false, std::memory_order_relaxed);
        }
        return d3d12_trace::result(method, S_OK);
    }

    // ID3D12Device2: a PSO from a pipeline state stream. A CS makes a compute PSO, an MS a mesh PSO, a VS the same
    // graphics PSO CreateGraphicsPipelineState makes (parse_pipeline_stream).
    HRESULT STDMETHODCALLTYPE CreatePipelineState(const D3D12_PIPELINE_STATE_STREAM_DESC* desc, REFIID riid,
                                                  void** out) override {
        const pl6::frame_times::OutsideScope pl6_outside{pl6::frame_times::kOutsideCreatePipeline};  // PROJECTL6_FRAME_TIMES
        constexpr const char* method = "ID3D12Device2::CreatePipelineState";
        if (!out) return d3d12_trace::result(method, E_POINTER);
        *out = nullptr;
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        PipelineStream stream;
        if (const HRESULT hr = parse_pipeline_stream(*desc, stream); FAILED(hr)) return d3d12_trace::result(method, hr);
        // The console's streams (device slot 86, forwarded here) carry their mesh shader as subobject type 24, the
        // PC's AS: with no VS and no PC MS (25) in the stream, a type-24 program is the mesh shader (measured by
        // sh1shu1 and lines9686-rgb, ProjectL6 #8815: read as MS the title runs on; the census of its carved sizes
        // matches mesh containers). The game has no amplification shaders.
        if (!stream.has_cs && stream.as.pShaderBytecode && stream.as.BytecodeLength &&
            !(stream.ms.pShaderBytecode && stream.ms.BytecodeLength) &&
            !(stream.graphics.VS.pShaderBytecode && stream.graphics.VS.BytecodeLength)) {
            stream.ms = stream.as;
            stream.as = {};
        }
        auto* pipeline = new PipelineState(state_);
        pipeline->attach_device(identity());
        pipeline->request_depth_bounds(stream.depth_bounds && !stream.has_cs);
        const HRESULT hr = stream.has_cs ? pipeline->create_compute(stream.compute)
                                         : pipeline->create_graphics(stream.graphics, &stream.ms, &stream.as);
        if (FAILED(hr)) {
            pipeline->Release();
            return d3d12_trace::result(method, hr);
        }
        return d3d12_trace::result(method, hand_out(pipeline, riid, out));
    }

    UINT STDMETHODCALLTYPE GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE) override {
        return kDescriptorSize;
    }

    void STDMETHODCALLTYPE CreateRenderTargetView(ID3D12Resource* resource, const D3D12_RENDER_TARGET_VIEW_DESC* desc,
                                                  D3D12_CPU_DESCRIPTOR_HANDLE destination) override {
        d3d12_trace::record("ID3D12Device::CreateRenderTargetView");
        {
            static std::atomic<int> shown{0};
            if (shown.fetch_add(1) < 40)
                std::fprintf(stderr, "[rt] d3d12: CreateRenderTargetView resource %p format %d -> handle 0x%llx\n",
                             static_cast<void*>(resource), desc ? int(desc->Format) : -1,
                             static_cast<unsigned long long>(destination.ptr));
        }
        if (!destination.ptr) return;
        pl6::TargetView view{};
        pl6::ResourceId rid = 0;
        D3D12_RESOURCE_DESC rd{};
        const Resource* r = Resource::from<Resource>(resource);
        if (r) {
            rid = r->id();
            rd = const_cast<Resource*>(r)->GetDesc();
        } else if (resource && state_.context->has_resource(resource_id(resource))) {
            rid = resource_id(resource);
            rd = resource->GetDesc();
        }
        if (rid) {
            view = {rid, 0, 0, rd.DepthOrArraySize};
            if (rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D) {
                view = volume_rtv(rid, rd, desc);
            } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE1D) {
                view = line_target_view(rid, rd, desc->Texture1D.MipSlice, 0, 1);
            } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE1DARRAY) {
                view = line_target_view(rid, rd, desc->Texture1DArray.MipSlice,
                                        desc->Texture1DArray.FirstArraySlice, desc->Texture1DArray.ArraySize);
            } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2D) {
                view = {rid, desc->Texture2D.MipSlice, 0, 1};
            } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DMS) {
                view = {rid, 0, 0, 1};
            } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DARRAY) {
                view = {rid, desc->Texture2DArray.MipSlice, desc->Texture2DArray.FirstArraySlice,
                        view_slices(rd, desc->Texture2DArray.FirstArraySlice, desc->Texture2DArray.ArraySize)};
            } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY) {
                // Multisample textures have one mip, so only the slice range is chosen (as for the DSV).
                view = {rid, 0, desc->Texture2DMSArray.FirstArraySlice,
                        view_slices(rd, desc->Texture2DMSArray.FirstArraySlice, desc->Texture2DMSArray.ArraySize)};
            } else if (desc) {
                log_once("render-target view dimension not supported:", desc->ViewDimension);
                view = {};
            }
            // A TYPELESS color texture of any family takes RTVs in its family's formats (D3D-275; RGBA8 only before).
            const bool typeless_color = vulkan_format(rd.Format, false).typeless &&
                                        !(rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
            const bool typed_rgba8 = rd.Format == DXGI_FORMAT_R8G8B8A8_UNORM ||
                rd.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || rd.Format == DXGI_FORMAT_R8G8B8A8_UINT;
            // An RGBA8 or BGRA8 texture whose castable list names the RTV's format in the other channel order, or
            // across B8G8R8X8 and B8G8R8A8, gets an RTV in that format.
            const DXGI_FORMAT asked = desc && desc->Format != DXGI_FORMAT_UNKNOWN ? desc->Format : rd.Format;
            const bool cast_listed = r && asked != rd.Format && rgba8_any_order(rd.Format) && rgba8_any_order(asked) &&
                                     r->lists_castable_format(asked);
            // A typed BGRA8 or B8G8R8X8 texture with a castable list refuses an RTV in another format the list
            // doesn't name, as a typed RGBA8 texture does. Without a list it keeps the image's format, as before.
            const bool typed_bgra8_listed = r && !typed_rgba8 && rgba8_any_order(rd.Format) &&
                                            r->has_castable_formats();
            if (rd.Format == DXGI_FORMAT_A8_UNORM || (desc && desc->Format == DXGI_FORMAT_A8_UNORM)) {
                // An A8_UNORM target is its R8_UNORM image, viewed as it is: the PSO side already maps an A8 target
                // to R8 and its A write bit to R (CreateGraphicsPipelineState). The retail UI makes a 3840x2160 A8
                // render target (flags 0x1) that was refused here, so every draw into it was lost. Only an A8 view of
                // an A8 render-target texture; a cast to or from A8 is still refused.
                const bool a8_target = rd.Format == DXGI_FORMAT_A8_UNORM &&
                                       (!desc || desc->Format == DXGI_FORMAT_A8_UNORM ||
                                        desc->Format == DXGI_FORMAT_UNKNOWN) &&
                                       (rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) &&
                                       rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && view.resource &&
                                       view.mip < rd.MipLevels && view.layer_count &&
                                       view.first_layer < rd.DepthOrArraySize &&
                                       view.layer_count <= rd.DepthOrArraySize - view.first_layer;
                if (a8_target) {
                    view.format = pl6::ColorViewFormat::resource;
                    Resource::note_a8_target(const_cast<Resource*>(r));
                    log_once("A8_UNORM render-target view made on its R8_UNORM image; the shader's .w goes in R "
                             "(a8_target_patch_fragment), clears take the alpha; resource flags",
                             int(rd.Flags));
                } else {
                    // Diagnostic: an A8 view refused here (e.g. on a glyph cache made without the render-target
                    // flag) would lose every draw into it.
                    static std::atomic<int> refused{0};
                    if (refused.fetch_add(1, std::memory_order_relaxed) < 16)
                        std::fprintf(stderr, "[rt] d3d12: A8 render-target view refused on %p %llux%u format %d "
                                     "flags 0x%x (view format %d)\n", static_cast<const void*>(r),
                                     static_cast<unsigned long long>(rd.Width), rd.Height, int(rd.Format),
                                     unsigned(rd.Flags), desc ? int(desc->Format) : -1);
                    view = {};
                }
            } else if (rd.Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP ||
                       (desc && desc->Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP)) {
                // PROJECTL6_E5_RENDER_TARGET: a target stored as R32_UINT keeps its view (an R32_UINT attachment of the
                // image's own format); the PSOs that draw into an R9G9B9E5 location pack RGB9E5 there.
                const bool packed = r && r->r9g9b9e5_as_r32_uint() && pl6_e5_render_target();
                if (rd.Format != DXGI_FORMAT_R9G9B9E5_SHAREDEXP || !(rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) ||
                    (desc && desc->Format != DXGI_FORMAT_UNKNOWN && desc->Format != rd.Format) ||
                    (r && r->r9g9b9e5_as_r32_uint() && !packed))
                    view = {};
                if (packed && view.resource)
                    console_e5_target_note(std::uintptr_t(view.resource), unsigned(rd.Width), rd.Height);
            } else if (typeless_color || typed_rgba8 || cast_listed || typed_bgra8_listed) {
                const DXGI_FORMAT requested = asked;
                // A typed UNORM RGBA8 resource with a castable list may be viewed in a listed family format
                // (D3D-85's committed path, D3D-90's placed one): its image is mutable and lists the view
                // format, so the reinterpretation is the typeless path's. Only a UNORM image is advertised,
                // as that is what the clear path reinterprets.
                const bool listed = requested == rd.Format ||
                                    (r && r->has_view_format_list() &&
                                     r->allows_view_format(vulkan_format(requested, false).format));
                if (typeless_color || cast_listed ||
                    (requested != rd.Format && listed && rd.Format == DXGI_FORMAT_R8G8B8A8_UNORM)) {
                    const bool msaa = rd.SampleDesc.Count > 1;
                    const bool plain_1d = !msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE1D;
                    const bool array_1d = !msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE1DARRAY;
                    const bool plain_2d = !msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2D;
                    const bool array_2d = !msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                    const bool ms = msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DMS;
                    const bool ms_array = msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY;
                    const UINT plane = plain_2d ? desc->Texture2D.PlaneSlice :
                        array_2d ? desc->Texture2DArray.PlaneSlice : 0;
                    const bool dim_ok = ((plain_1d || array_1d) && rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D) ||
                                        ((plain_2d || array_2d || ms || ms_array) &&
                                         rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D);
                    // Subtraction keeps malformed layer ranges from overflowing during validation.
                    if (!dim_ok || plane || !view.resource || view.mip >= rd.MipLevels ||
                        !view.layer_count || view.first_layer >= rd.DepthOrArraySize ||
                        view.layer_count > rd.DepthOrArraySize - view.first_layer ||
                        !(rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)) {
                        view = {};
                    } else {
                        // The view's own format, of the resource's family (B8G8R8X8 and B8G8R8A8 are two families
                        // that share Vulkan formats) or named by its castable list; the clear and the attachment
                        // view reinterpret the image in it.
                        const Format named = vulkan_format(requested, false);
                        const int family = pl6::detail::typeless_view_family(named.format);
                        const bool same_family =
                            alpha_unused(requested) == alpha_unused(rd.Format) &&
                            family == pl6::detail::typeless_view_family(vulkan_format(rd.Format, false).format);
                        if (named.typeless || named.rgb96 || !family || !(same_family || cast_listed))
                            view = {};
                        else
                            view.format = static_cast<pl6::ColorViewFormat>(named.format);
                        if (view.resource) {
                            const auto format = vulkan_format(requested, false);
                            VkFormatProperties properties{};
                            state_.format_properties(state_.info.physical, format.format, &properties);
                            if (!(properties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) view = {};
                        }
                    }
                } else if (requested != rd.Format) {
                    view = {}; // No typed-resource format casting is advertised by this backend.
                }
                if (!view.resource) log_once("unsupported typeless or RGBA8 RTV format/subresource:", int(requested));
            }
        } else if (resource) {
            stub("ID3D12Device::CreateRenderTargetView(resource from another device)");
        }
        if (resource && !view.resource) {  // diagnostic: every refused RTV, with what the resource is
            static std::atomic<int> refused{0};
            if (refused.fetch_add(1, std::memory_order_relaxed) < 40)
                std::fprintf(stderr, "[rt] d3d12: RTV refused: resource %p (known %d) %llux%u format %d flags 0x%x mips %u "
                             "array %u dim %d; view format %d dimension %d\n",
                             static_cast<void*>(resource), rid ? 1 : 0, static_cast<unsigned long long>(rd.Width),
                             rd.Height, int(rd.Format), unsigned(rd.Flags), unsigned(rd.MipLevels),
                             unsigned(rd.DepthOrArraySize), int(rd.Dimension), desc ? int(desc->Format) : -1,
                             desc ? int(desc->ViewDimension) : -1);
        }
        std::memcpy(reinterpret_cast<void*>(destination.ptr), &view, sizeof(view));
    }

    void STDMETHODCALLTYPE CreateDepthStencilView(ID3D12Resource* resource, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc,
                                                  D3D12_CPU_DESCRIPTOR_HANDLE destination) override {
        d3d12_trace::record("ID3D12Device::CreateDepthStencilView");
        if (!destination.ptr) return;
        pl6::TargetView view{};
        if (const Resource* r = Resource::from<Resource>(resource)) {
            const D3D12_RESOURCE_DESC rd = const_cast<Resource*>(r)->GetDesc();
            view = {r->id(), 0, 0, rd.DepthOrArraySize};
            if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE1D) {
                view = line_target_view(r->id(), rd, desc->Texture1D.MipSlice, 0, 1);
            } else if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE1DARRAY) {
                view = line_target_view(r->id(), rd, desc->Texture1DArray.MipSlice,
                                        desc->Texture1DArray.FirstArraySlice, desc->Texture1DArray.ArraySize);
            } else if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2D) {
                view = {r->id(), desc->Texture2D.MipSlice, 0, 1};
            } else if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2DMS) {
                view = {r->id(), 0, 0, 1};
            } else if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2DARRAY) {
                view = {r->id(), desc->Texture2DArray.MipSlice, desc->Texture2DArray.FirstArraySlice,
                        view_slices(rd, desc->Texture2DArray.FirstArraySlice, desc->Texture2DArray.ArraySize)};
            } else if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY) {
                // Multisample textures have one mip, so only the slice range is chosen.
                view = {r->id(), 0, desc->Texture2DMSArray.FirstArraySlice,
                        view_slices(rd, desc->Texture2DMSArray.FirstArraySlice, desc->Texture2DMSArray.ArraySize)};
            } else if (desc) {
                log_once("depth-stencil view dimension not supported:", desc->ViewDimension);
                view = {};
            }
            if (r->desc().Format == DXGI_FORMAT_A8_UNORM || (desc && desc->Format == DXGI_FORMAT_A8_UNORM)) view = {};
        } else if (resource) {
            stub("ID3D12Device::CreateDepthStencilView(resource from another device)");
        }
        std::memcpy(reinterpret_cast<void*>(destination.ptr), &view, sizeof(view));
    }

    // A descriptor is its slot's bytes (a TargetView in RTV and DSV heaps, otherwise what the shader loads), so a
    // copy is a byte copy. D3D12 walks the destination and source ranges together, one descriptor at a time; a
    // null size array means every range holds one descriptor. Whichever side runs out first ends the copy.
    void STDMETHODCALLTYPE CopyDescriptors(UINT destination_ranges, const D3D12_CPU_DESCRIPTOR_HANDLE* destinations,
                                           const UINT* destination_sizes, UINT source_ranges,
                                           const D3D12_CPU_DESCRIPTOR_HANDLE* sources, const UINT* source_sizes,
                                           D3D12_DESCRIPTOR_HEAP_TYPE) override {
        if (!destinations || !sources) return;
        UINT d = 0, s = 0, d_at = 0, s_at = 0;  // the range on each side, and the position in it
        while (d < destination_ranges && s < source_ranges) {
            if (d_at >= (destination_sizes ? destination_sizes[d] : 1) || !destinations[d].ptr) {
                ++d;
                d_at = 0;
            } else if (s_at >= (source_sizes ? source_sizes[s] : 1) || !sources[s].ptr) {
                ++s;
                s_at = 0;
            } else {
                std::memmove(reinterpret_cast<std::uint8_t*>(destinations[d].ptr) + std::size_t(d_at++) * kDescriptorSize,
                             reinterpret_cast<const std::uint8_t*>(sources[s].ptr) + std::size_t(s_at++) * kDescriptorSize,
                             kDescriptorSize);
            }
        }
    }

    void STDMETHODCALLTYPE CopyDescriptorsSimple(UINT count, D3D12_CPU_DESCRIPTOR_HANDLE destination,
                                                 D3D12_CPU_DESCRIPTOR_HANDLE source,
                                                 D3D12_DESCRIPTOR_HEAP_TYPE) override {
        if (!destination.ptr || !source.ptr) return;
        std::memmove(reinterpret_cast<void*>(destination.ptr), reinterpret_cast<const void*>(source.ptr),
                     std::size_t(count) * kDescriptorSize);
    }

    // A constant-buffer view is a 16-byte GFX10 raw buffer V# in the first half of the slot (zeros in the rest).
    // A null description, zero address, or zero size leaves the whole slot zeroed (null V#: reads return 0).
    void STDMETHODCALLTYPE CreateConstantBufferView(const D3D12_CONSTANT_BUFFER_VIEW_DESC* desc,
                                                    D3D12_CPU_DESCRIPTOR_HANDLE destination) override {
        d3d12_trace::record("ID3D12Device::CreateConstantBufferView");
        if (!destination.ptr) return;
        std::memset(reinterpret_cast<void*>(destination.ptr), 0, kDescriptorSize);
        if (!desc || !desc->BufferLocation || !desc->SizeInBytes) return;
        pl6::gfx10::Buffer buffer{};
        buffer.address = desc->BufferLocation;
        buffer.stride = 0;
        buffer.num_records = desc->SizeInBytes;
        buffer.format = pl6::gfx10::format_from_vulkan(VK_FORMAT_R32_UINT);
        buffer.oob_select = pl6::gfx10::OobSelect::raw;
        const pl6::gfx10::BufferWords words = pl6::gfx10::encode(buffer);
        std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
    }

    // A shader-resource view of a texture is a T# in the slot (docs section 3.4): the shader loads those eight
    // dwords through its descriptor table and finds the image by them. A buffer SRV writes a 16-byte GFX10 V# in the
    // first half of the slot (raw, structured, or typed). A slot left as zeros is a null descriptor.
    void STDMETHODCALLTYPE CreateShaderResourceView(ID3D12Resource* resource,
                                                    const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
                                                    D3D12_CPU_DESCRIPTOR_HANDLE destination) override {
        d3d12_trace::record("ID3D12Device::CreateShaderResourceView");
        using pl6::gfx10::ImageType;
        if (!destination.ptr) return;
        std::memset(reinterpret_cast<void*>(destination.ptr), 0, kDescriptorSize);
        const Resource* r = Resource::from<Resource>(resource);
        if (!r) {
            if (resource) stub("ID3D12Device::CreateShaderResourceView(resource from another device)");
            return;
        }
        if (r->desc().Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) {
            log_once("shader-resource view denied by resource flags; format", int(r->desc().Format));
            return;
        }
        if (g_rt_watch_count.load(std::memory_order_relaxed) && rt_watched(reinterpret_cast<std::uintptr_t>(resource)))
            console_rt_watch_srv(reinterpret_cast<std::uintptr_t>(resource));
        if (desc && r->ds_shadow(0) &&
            (desc->ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D ||
             desc->ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2DARRAY)) {
            // PROJECTL6_DS_UAV_SHADOW: a plane view (119 R16_UNORM_X8_TYPELESS depth, 120 X16_TYPELESS_G8_UINT stencil,
            // or any view of plane 1) reads the plane's shadow, which compute writes. A stencil plane view returns
            // the stencil in G; the R8_UINT shadow has it in R, so the mapping's G (and R, typeless) is remapped.
            const unsigned plane_slice = desc->ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D
                                             ? desc->Texture2D.PlaneSlice : desc->Texture2DArray.PlaneSlice;
            const int f = int(desc->Format);
            // Only the console plane formats: any other view reads the real image.
            const bool stencil_view = f == 120;
            const bool depth_view = f == 119;
            (void)plane_slice;
            if (stencil_view || depth_view)
                if (ID3D12Resource* shadow = r->ds_shadow(stencil_view ? 1 : 0)) {
                    D3D12_SHADER_RESOURCE_VIEW_DESC d = *desc;
                    d.Format = shadow->GetDesc().Format;
                    if (d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D) d.Texture2D.PlaneSlice = 0;
                    else d.Texture2DArray.PlaneSlice = 0;
                    if (stencil_view) {
                        UINT mapping = 0;
                        for (UINT c = 0; c < 4; ++c) {
                            UINT s = D3D12_DECODE_SHADER_4_COMPONENT_MAPPING(c, desc->Shader4ComponentMapping);
                            if (s == 1) s = 0;  // G: the stencil
                            else if (s == 0 || s == 2) s = D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0;
                            else if (s == 3) s = D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_1;
                            mapping |= (s & 7) << (3 * c);
                        }
                        d.Shader4ComponentMapping =
                            mapping | D3D12_SHADER_COMPONENT_MAPPING_ALWAYS_SET_BIT_AVOIDING_ZEROMEM_MISTAKES;
                    }
                    static std::atomic<unsigned> shown{0};
                    if (shown.fetch_add(1, std::memory_order_relaxed) < 8)
                        std::fprintf(stderr, "[rt] ds-shadow: SRV format %d (plane %u) of 0x%llx -> %s shadow 0x%llx\n",
                                     f, plane_slice,
                                     static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(resource)),
                                     stencil_view ? "stencil" : "depth",
                                     static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(shadow)));
                    return CreateShaderResourceView(shadow, &d, destination);
                }
        }
        if (!r->image()) {
            // Every return below leaves the slot a null V# (the shader reads zeros): logged once per reason with the
            // view, then counted (at powers of two).
            const auto null_view = [&](const char* why) {
                static std::mutex mutex;
                static std::map<std::string, unsigned long long> counts;
                unsigned long long n = 0;
                {
                    std::lock_guard lock(mutex);
                    n = ++counts[why];
                }
                if ((n & (n - 1)) == 0)
                    std::fprintf(stderr, "[rt] d3d12: buffer SRV written NULL (%s) #%llu: resource VA 0x%llx width %llu, "
                                 "format %d, first element %llu, %u elements, stride %u, flags 0x%x\n", why, n,
                                 static_cast<unsigned long long>(const_cast<Resource*>(r)->GetGPUVirtualAddress()),
                                 static_cast<unsigned long long>(r->desc().Width), desc ? int(desc->Format) : -1,
                                 desc ? static_cast<unsigned long long>(desc->Buffer.FirstElement) : 0ull,
                                 desc ? desc->Buffer.NumElements : 0u, desc ? desc->Buffer.StructureByteStride : 0u,
                                 desc ? unsigned(desc->Buffer.Flags) : 0u);
            };
            if (!desc) {
                log_once("buffer SRV requires a description; width", int(r->desc().Width));
                return;
            }
            if (desc->ViewDimension != D3D12_SRV_DIMENSION_BUFFER) {
                log_once("shader-resource view dimension not supported for buffer:", desc->ViewDimension);
                return;
            }
            const UINT64 base_va = const_cast<Resource*>(r)->GetGPUVirtualAddress();
            const UINT64 width = r->desc().Width;
            if (!base_va) return null_view("resource without a VA");
            if (!desc->Buffer.NumElements) return null_view("0 elements");
            if (desc->Buffer.Flags & ~D3D12_BUFFER_SRV_FLAG_RAW) return null_view("unknown flags");
            pl6::gfx10::Buffer buffer{};
            if (desc->Buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW) {
                if (desc->Format != DXGI_FORMAT_R32_TYPELESS || desc->Buffer.StructureByteStride != 0)
                    return null_view("raw view not R32_TYPELESS or with a stride");
                if (desc->Buffer.FirstElement > width / 4) return null_view("raw: first element past the end");
                const UINT64 byte_off = desc->Buffer.FirstElement * 4;
                const UINT64 byte_size = UINT64(desc->Buffer.NumElements) * 4;
                if (byte_size > width - byte_off || byte_size > UINT32_MAX) return null_view("raw: elements past the end");
                buffer.address = base_va + byte_off;
                buffer.stride = 0;
                buffer.num_records = std::uint32_t(byte_size);
                buffer.format = pl6::gfx10::format_from_vulkan(VK_FORMAT_R32_UINT);
                buffer.oob_select = pl6::gfx10::OobSelect::raw;
            } else if (desc->Buffer.StructureByteStride != 0) {
                if (desc->Format != DXGI_FORMAT_UNKNOWN || desc->Buffer.StructureByteStride > 16383)
                    return null_view("structured: format not UNKNOWN or stride > 16383");
                const UINT64 stride = desc->Buffer.StructureByteStride;
                if (desc->Buffer.FirstElement > width / stride) return null_view("first element past the end");
                const UINT64 byte_off = desc->Buffer.FirstElement * stride;
                const UINT64 byte_size = UINT64(desc->Buffer.NumElements) * stride;
                if (byte_size > width - byte_off) return null_view("elements past the end of the resource");
                buffer.address = base_va + byte_off;
                buffer.stride = std::uint32_t(stride);
                buffer.num_records = desc->Buffer.NumElements;
                buffer.format = pl6::gfx10::format_from_vulkan(VK_FORMAT_R32_UINT);
                buffer.oob_select = pl6::gfx10::OobSelect::structured;
            } else {
                const Format fmt = vulkan_format(desc->Format, false);
                if (fmt.format == VK_FORMAT_UNDEFINED || fmt.typeless || !(fmt.aspects & VK_IMAGE_ASPECT_COLOR_BIT)) {
                    log_once("buffer SRV format not supported:", int(desc->Format));
                    return;
                }
                const VkFormat named = fmt.rgb96 ? rgb96_named_format(fmt.format) : fmt.format;
                const std::uint32_t code = pl6::gfx10::format_from_vulkan(named);
                const pl6::BlockFormat bf = footprint_block(fmt, VK_IMAGE_ASPECT_COLOR_BIT);
                if (!code || bf.block != 1 || !bf.bytes || bf.bytes > 16383) {
                    log_once("buffer SRV format not supported:", int(desc->Format));
                    return;
                }
                const UINT64 stride = bf.bytes;
                if (desc->Buffer.FirstElement > width / stride) return null_view("first element past the end");
                const UINT64 byte_off = desc->Buffer.FirstElement * stride;
                const UINT64 byte_size = UINT64(desc->Buffer.NumElements) * stride;
                if (byte_size > width - byte_off) return null_view("elements past the end of the resource");
                buffer.address = base_va + byte_off;
                buffer.stride = std::uint32_t(stride);
                buffer.num_records = desc->Buffer.NumElements;
                buffer.format = code;
                const pl6::gfx10::Swizzle channels = pl6::gfx10::format_swizzle(named);
                for (unsigned i = 0; i < 4; ++i) {
                    const UINT from = D3D12_DECODE_SHADER_4_COMPONENT_MAPPING(i, desc->Shader4ComponentMapping);
                    buffer.swizzle[i] = from < 4 ? channels[from]
                                        : from == D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0
                                            ? pl6::gfx10::select_zero
                                            : pl6::gfx10::select_one;
                }
                buffer.oob_select = pl6::gfx10::OobSelect::structured;
            }
            const pl6::gfx10::BufferWords words = pl6::gfx10::encode(buffer);
            std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
            return;
        }
        TextureView view{};
        if (!desc) {
            const bool array = r->desc().DepthOrArraySize > 1;
            if (r->desc().Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && !array) {
                view.type = ImageType::image_1d;
                view.layer_count = 1;
            } else if (r->desc().Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D)
                view.type = ImageType::image_3d;
            else if (r->desc().SampleDesc.Count > 1)
                view.type = array ? ImageType::image_2d_msaa_array : ImageType::image_2d_msaa;
            else if (array)
                view.type = ImageType::image_2d_array;
        } else {
            view.format = desc->Format;
            view.mapping = desc->Shader4ComponentMapping;
            switch (desc->ViewDimension) {
            case D3D12_SRV_DIMENSION_TEXTURE1D:
                view.type = ImageType::image_1d;
                view.first_mip = desc->Texture1D.MostDetailedMip;
                view.mip_count = desc->Texture1D.MipLevels;
                view.layer_count = 1;
                view.min_lod = desc->Texture1D.ResourceMinLODClamp;
                break;
            case D3D12_SRV_DIMENSION_TEXTURE3D:
                view.type = pl6::gfx10::ImageType::image_3d;
                view.first_mip = desc->Texture3D.MostDetailedMip;
                view.mip_count = desc->Texture3D.MipLevels;
                view.min_lod = desc->Texture3D.ResourceMinLODClamp;
                break;
            case D3D12_SRV_DIMENSION_TEXTURE2DMS:
                view.type = ImageType::image_2d_msaa;
                view.layer_count = 1;
                break;
            case D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY:
                view.type = ImageType::image_2d_msaa_array;
                view.first_layer = desc->Texture2DMSArray.FirstArraySlice;
                view.layer_count = desc->Texture2DMSArray.ArraySize;
                break;
            case D3D12_SRV_DIMENSION_TEXTURE2D:
                view.first_mip = desc->Texture2D.MostDetailedMip;
                view.mip_count = desc->Texture2D.MipLevels;
                view.layer_count = 1;
                view.plane = desc->Texture2D.PlaneSlice;
                view.min_lod = desc->Texture2D.ResourceMinLODClamp;
                break;
            case D3D12_SRV_DIMENSION_TEXTURE2DARRAY:
                view.type = ImageType::image_2d_array;
                view.first_mip = desc->Texture2DArray.MostDetailedMip;
                view.mip_count = desc->Texture2DArray.MipLevels;
                view.first_layer = desc->Texture2DArray.FirstArraySlice;
                view.layer_count = desc->Texture2DArray.ArraySize;
                view.plane = desc->Texture2DArray.PlaneSlice;
                view.min_lod = desc->Texture2DArray.ResourceMinLODClamp;
                break;
            case D3D12_SRV_DIMENSION_TEXTURECUBE:
                view.type = ImageType::cube;
                view.first_mip = desc->TextureCube.MostDetailedMip;
                view.mip_count = desc->TextureCube.MipLevels;
                view.layer_count = 6;
                view.min_lod = desc->TextureCube.ResourceMinLODClamp;
                break;
            case D3D12_SRV_DIMENSION_TEXTURECUBEARRAY:
                view.type = ImageType::cube;
                view.first_mip = desc->TextureCubeArray.MostDetailedMip;
                view.mip_count = desc->TextureCubeArray.MipLevels;
                view.first_layer = desc->TextureCubeArray.First2DArrayFace;
                view.layer_count = desc->TextureCubeArray.NumCubes < ~0u / 6 ? desc->TextureCubeArray.NumCubes * 6 : ~0u;
                view.min_lod = desc->TextureCubeArray.ResourceMinLODClamp;
                break;
            default:
                log_once("shader-resource view dimension not supported:", desc->ViewDimension);
                return;
            }
        }
        write_image_descriptor(*r, view, destination, false);
    }

    // An unordered-access view of a buffer is a V# in the slot (docs section 3.4): the shader loads those four dwords
    // through its descriptor table and reaches the bytes by the console VA in them. A structured view (format
    // UNKNOWN and a stride) is `stride` and a record count, a raw one (R32_TYPELESS with the RAW flag) is a byte count,
    // a typed one (any other format) is the format's GFX10_FORMAT code with the element size as the stride and an
    // element count: the V# a buffer_load_format / buffer_store_format / buffer_atomic reads (OOB_SELECT 1, so the
    // index is checked against NUM_RECORDS, docs/buffer_bounds.md). A slot left as zeros is a null descriptor.
    // A UAV counter (docs section 3.4, "UAV counters") is a second, raw V# of 4 bytes in the slot's upper 16 bytes: the
    // counter resource's address plus CounterOffsetInBytes. Append and consume are atomics a shader does on it.
    void write_buffer_uav(ID3D12Resource* resource, ID3D12Resource* counter, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
                          D3D12_CPU_DESCRIPTOR_HANDLE destination) {
        namespace g = pl6::gfx10;
        const D3D12_RESOURCE_DESC& rd = Resource::from<Resource>(resource)->desc();
        if (!(rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
            log_once("unordered-access view of a buffer created without ALLOW_UNORDERED_ACCESS; flags", int(rd.Flags));
            return;
        }
        if (!desc || desc->ViewDimension != D3D12_UAV_DIMENSION_BUFFER) {
            log_once("unordered-access view of a buffer needs a buffer view description; dimension",
                     desc ? int(desc->ViewDimension) : -1);
            return;
        }
        const D3D12_BUFFER_UAV& view = desc->Buffer;
        const bool structured = desc->Format == DXGI_FORMAT_UNKNOWN;
        const bool raw = desc->Format == DXGI_FORMAT_R32_TYPELESS && (view.Flags & D3D12_BUFFER_UAV_FLAG_RAW);
        const bool typed = !structured && !raw;
        std::uint32_t format_code = 0, element_bytes = 0;
        g::Swizzle channels = g::identity_swizzle;
        if (typed) {
            // D3D12: a typed view has no RAW flag; its format is one of the typed-UAV formats the layer can name.
            const Format mapped = vulkan_format(desc->Format, false);
            const auto* layout = mapped.format != VK_FORMAT_UNDEFINED && !mapped.typeless && !mapped.rgb96 &&
                                         !(view.Flags & D3D12_BUFFER_UAV_FLAG_RAW)
                                     ? pl6::uav_clear::layout(mapped.format)
                                     : nullptr;
            format_code = layout ? g::format_from_vulkan(mapped.format) : 0;
            if (!format_code || format_code >= 128) {  // the V#'s FORMAT is 7 bits
                log_once("typed buffer unordered-access view format not supported; format", int(desc->Format));
                return;
            }
            element_bytes = layout->bytes;
            channels = g::format_swizzle(mapped.format);
        }
        const UINT64 unit = structured ? view.StructureByteStride : typed ? element_bytes : 4;
        if (!unit || unit > 0x3fff || view.FirstElement > rd.Width / unit ||
            (UINT64(view.FirstElement) + view.NumElements) > rd.Width / unit ||
            UINT64(view.NumElements) * (structured || typed ? 1 : 4) > ~0u) {
            log_once("unordered-access view of a buffer outside the resource or with a bad stride; elements",
                     int(view.NumElements));
            return;
        }
        // D3D12: a counter belongs to a structured view and sits in a buffer that allows unordered access, 4096-byte
        // aligned with room for its 4 bytes; with no counter resource the offset is 0.
        if (counter || view.CounterOffsetInBytes) {
            const Resource* c = counter ? Resource::from<Resource>(counter) : nullptr;
            const bool valid = c && !c->image() && structured &&
                               (c->desc().Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) &&
                               !(view.CounterOffsetInBytes % D3D12_UAV_COUNTER_PLACEMENT_ALIGNMENT) &&
                               UINT64(view.CounterOffsetInBytes) + 4 <= c->desc().Width;
            if (!valid) {
                log_once("unordered-access view counter refused (a structured view, a buffer that allows unordered "
                         "access, a 4096-aligned offset inside it); offset",
                         int(view.CounterOffsetInBytes));
                return;
            }
        }
        const UINT64 va = resource->GetGPUVirtualAddress();
        const UINT64 counter_va = counter ? counter->GetGPUVirtualAddress() : 0;
        if (!va || (counter && !counter_va)) return;
        g::Buffer buffer{};
        buffer.address = va + view.FirstElement * unit;
        buffer.stride = structured || typed ? std::uint32_t(unit) : 0;
        buffer.num_records = std::uint32_t(structured || typed ? view.NumElements : UINT64(view.NumElements) * 4);
        buffer.format = format_code;
        buffer.swizzle = channels;
        buffer.oob_select = typed ? g::OobSelect::structured
                                  : structured ? g::OobSelect::structured_with_offset : g::OobSelect::raw;
        const g::BufferWords words = g::encode(buffer);
        std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
        if (counter) {
            g::Buffer counter_buffer{};
            counter_buffer.address = counter_va + view.CounterOffsetInBytes;
            counter_buffer.num_records = 4;
            counter_buffer.oob_select = g::OobSelect::raw;
            const g::BufferWords counter_words = g::encode(counter_buffer);
            std::memcpy(reinterpret_cast<char*>(destination.ptr) + sizeof(words), counter_words.data(),
                        sizeof(counter_words));
        }
    }

    // An unordered-access view of a texture is a T# too, of one mip; set 0 also holds it as a storage image.
    void STDMETHODCALLTYPE CreateUnorderedAccessView(ID3D12Resource* resource, ID3D12Resource* counter,
                                                     const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
                                                     D3D12_CPU_DESCRIPTOR_HANDLE destination) override {
        d3d12_trace::record("ID3D12Device::CreateUnorderedAccessView");
        if (!destination.ptr) return;
        std::memset(reinterpret_cast<void*>(destination.ptr), 0, kDescriptorSize);
        const Resource* r = Resource::from<Resource>(resource);
        if (!r) {
            if (resource) stub("ID3D12Device::CreateUnorderedAccessView(resource from another device)");
            return;
        }
        if (!r->image()) return write_buffer_uav(resource, counter, desc, destination);
        if (counter) {
            log_once("unordered-access view of a texture with a counter resource; dimension", int(r->desc().Dimension));
            return;
        }
        if (r->ds_shadow(0)) {
            // PROJECTL6_DS_UAV_SHADOW: the view of the plane's colour shadow, in the shadow's format.
            const unsigned plane = !desc ? 0
                : desc->ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D ? desc->Texture2D.PlaneSlice
                : desc->ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY ? desc->Texture2DArray.PlaneSlice : 0;
            if (ID3D12Resource* shadow = r->ds_shadow(plane)) {
                D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
                if (desc) d = *desc;
                else d.ViewDimension = r->desc().DepthOrArraySize > 1 ? D3D12_UAV_DIMENSION_TEXTURE2DARRAY
                                                                     : D3D12_UAV_DIMENSION_TEXTURE2D;
                if (!desc && d.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY)
                    d.Texture2DArray.ArraySize = r->desc().DepthOrArraySize;
                d.Format = shadow->GetDesc().Format;
                if (d.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D) d.Texture2D.PlaneSlice = 0;
                if (d.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY) d.Texture2DArray.PlaneSlice = 0;
                static std::atomic<unsigned> shown{0};
                if (shown.fetch_add(1, std::memory_order_relaxed) < 8)
                    std::fprintf(stderr, "[rt] ds-shadow: UAV of plane %u (format %d) of 0x%llx -> shadow 0x%llx\n",
                                 plane, desc ? int(desc->Format) : 0,
                                 static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(resource)),
                                 static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(shadow)));
                return CreateUnorderedAccessView(shadow, nullptr, &d, destination);
            }
        }
        if (!(r->desc().Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
            log_once("unordered-access view of a texture created without ALLOW_UNORDERED_ACCESS; flags",
                     int(r->desc().Flags));
            return;
        }
        TextureView view{};
        view.mip_count = 1;
        if (!desc) {
            const bool array = r->desc().DepthOrArraySize > 1;
            if (r->desc().Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D) {
                // PROJECTL6_UAV_VOLUME: a null-description UAV of a volume is its mip 0, every W slice.
                static const bool volume_uav = pl6_on("PROJECTL6_UAV_VOLUME");
                if (!volume_uav) return;
                view.type = pl6::gfx10::ImageType::image_3d;
            } else if (r->desc().Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && !array) {
                view.type = pl6::gfx10::ImageType::image_1d;
                view.layer_count = 1;
            } else if (array)
                view.type = pl6::gfx10::ImageType::image_2d_array;
        } else {
            view.format = desc->Format;
            switch (desc->ViewDimension) {
            case D3D12_UAV_DIMENSION_TEXTURE1D:
                view.type = pl6::gfx10::ImageType::image_1d;
                view.first_mip = desc->Texture1D.MipSlice;
                view.layer_count = 1;
                break;
            case D3D12_UAV_DIMENSION_TEXTURE2D:
                view.first_mip = desc->Texture2D.MipSlice;
                view.layer_count = 1;
                view.plane = desc->Texture2D.PlaneSlice;
                break;
            case D3D12_UAV_DIMENSION_TEXTURE2DARRAY:
                view.type = pl6::gfx10::ImageType::image_2d_array;
                view.first_mip = desc->Texture2DArray.MipSlice;
                view.first_layer = desc->Texture2DArray.FirstArraySlice;
                view.layer_count = desc->Texture2DArray.ArraySize;
                view.plane = desc->Texture2DArray.PlaneSlice;
                break;
            case D3D12_UAV_DIMENSION_TEXTURE3D: {
                // PROJECTL6_UAV_VOLUME (default on; =0 off, the old refusal): a volume UAV. Before it the descriptor stayed
                // zero (run 213: "dimension not supported: 8"), so every compute store into a 3D texture was dropped:
                // the fog froxel volumes (slot-133 R16 30x17x512 at 0x49CF5B0000/0x49CF6B0000, xbox flags 0x300004)
                // stayed empty and lib_cs_01903's march ran to its 10000-step cap. A Vulkan 3D storage view covers
                // every W slice of its mip, so it is exact only for a view of all of them (FirstWSlice 0, WSize -1 or
                // the mip's depth); PROJECTL6_UAV_VOLUME_PARTIAL=1 also binds the whole mip for a partial W range (the
                // shader then addresses from slice 0: approximate), else that view is refused as before.
                static const bool volume_uav = pl6_on("PROJECTL6_UAV_VOLUME");
                if (!volume_uav) {
                    log_once("unordered-access view dimension not supported:", desc->ViewDimension);
                    return;
                }
                const D3D12_TEX3D_UAV& w = desc->Texture3D;
                const UINT depth = w.MipSlice < r->desc().MipLevels
                                       ? std::max(1u, UINT(r->desc().DepthOrArraySize) >> w.MipSlice) : 0u;
                const bool whole = w.FirstWSlice == 0 && (w.WSize == UINT_MAX || w.WSize == depth);
                static const bool partial = [] {
                    char v[4] = {};
                    return pl6_env::GetA("PROJECTL6_UAV_VOLUME_PARTIAL", v, sizeof v) && v[0] == '1';
                }();
                static std::atomic<unsigned> shown{0};
                if (shown.fetch_add(1, std::memory_order_relaxed) < 8 || !whole)
                    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_UAV_VOLUME: UAV of volume 0x%llx %llux%ux%u DXGI %d view "
                                 "DXGI %d mip %u W %u+%u (%s)\n",
                                 static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(resource)),
                                 static_cast<unsigned long long>(r->desc().Width), r->desc().Height, depth,
                                 int(r->desc().Format), int(desc->Format), w.MipSlice, w.FirstWSlice, w.WSize,
                                 whole ? "every slice: exact" : partial ? "partial W range: whole mip bound"
                                                                        : "partial W range: refused");
                if (!depth || (!whole && !partial)) return;
                view.type = pl6::gfx10::ImageType::image_3d;
                view.first_mip = w.MipSlice;
                break;
            }
            default:
                log_once("unordered-access view dimension not supported:", desc->ViewDimension);
                return;
            }
        }
        // B8G8R8X8 has no typed UAV, so no format of its family gives an unordered-access view.
        if (alpha_unused(r->desc().Format) || alpha_unused(view.format)) {
            log_once("unordered-access view of a B8G8R8X8 format; format", int(view.format));
            return;
        }
        write_image_descriptor(*r, view, destination, true);
        state_.context->note_shader_image(r->id());
    }

    // A sampler is an S# in the first 16 bytes of the slot; the shader finds the sampler by those four dwords.
    void STDMETHODCALLTYPE CreateSampler(const D3D12_SAMPLER_DESC* desc,
                                         D3D12_CPU_DESCRIPTOR_HANDLE destination) override {
        d3d12_trace::record("ID3D12Device::CreateSampler");
        if (!destination.ptr) return;
        std::memset(reinterpret_cast<void*>(destination.ptr), 0, kDescriptorSize);
        if (!desc) return;
        const pl6::gfx10::SamplerWords words = pl6::gfx10::encode(sampler_descriptor(*desc, &state_));
        std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
        state_.bind_sampler(words);
    }

    // CreateSampler with a UINT border colour and non-normalized coordinates (D3D-28). A description the PC runtime
    // refuses leaves the slot as it was, as the runtime itself does (without the debug layer) on an RTX 4090 and
    // on WARP: docs/d3d12_vulkan.md section 3.2.
    void STDMETHODCALLTYPE CreateSampler2(const D3D12_SAMPLER_DESC2* desc,
                                          D3D12_CPU_DESCRIPTOR_HANDLE destination) override {
        d3d12_trace::record("ID3D12Device11::CreateSampler2");
        if (!destination.ptr || !desc) return;
        const char* refusal = sampler2_refusal(*desc);
        if (refusal) {
            log_once(refusal, desc->Flags);
            return;
        }
        const pl6::gfx10::SamplerWords words = sampler2_words(*desc);
        std::memset(reinterpret_cast<void*>(destination.ptr), 0, kDescriptorSize);
        std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
        state_.bind_sampler(words);
    }

    // The S# of a D3D12_SAMPLER_DESC2 that sampler2_refusal accepts.
    pl6::gfx10::SamplerWords sampler2_words(const D3D12_SAMPLER_DESC2& desc) {
        const bool uint_border = desc.Flags & D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR;
        D3D12_SAMPLER_DESC base{desc.Filter,     desc.AddressU,      desc.AddressV,       desc.AddressW,
                                desc.MipLODBias, desc.MaxAnisotropy, desc.ComparisonFunc, {},
                                desc.MinLOD,     desc.MaxLOD};
        if (!uint_border) std::memcpy(base.BorderColor, desc.FloatBorderColor, sizeof(base.BorderColor));
        pl6::gfx10::Sampler sampler = sampler_descriptor(base, uint_border ? nullptr : &state_);
        if (uint_border) {
            // The S#'s border types are the float ones', plus the layer's integer mark (kIntegerBorderPtr), which
            // gives the integer border its own key and VK_BORDER_COLOR_INT_* in Vulkan.
            namespace g = pl6::gfx10;
            const UINT* c = desc.UintBorderColor;
            const bool black = c[0] == 0 && c[1] == 0 && c[2] == 0;
            if (black && c[3] == 0) {
                sampler.border_color = g::BorderColor::transparent_black;
            } else if (black && c[3] == 1) {
                sampler.border_color = g::BorderColor::opaque_black;
            } else if (c[0] == 1 && c[1] == 1 && c[2] == 1 && c[3] == 1) {
                sampler.border_color = g::BorderColor::opaque_white;
            } else {
                sampler.border_color = g::BorderColor::table;
                sampler.border_color_index = state_.register_border_color(true, c);
            }
            sampler.integer_border = true;
        }
        sampler.unnormalized = desc.Flags & D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES;
        return pl6::gfx10::encode(sampler);
    }

    // A root signature's static samplers take no root argument: a shader that uses one holds its S# by value
    // (docs/d3d12_vulkan.md section 3.5). So each gets a sampler in set 0 and a key in the hash table here, as
    // CreateSampler gives a heap slot's S#; without them the shader's lookup misses and it samples through the
    // fallback sampler. A static sampler is a D3D12_SAMPLER_DESC2 whose border colour is one of five named ones
    // (D3D12_STATIC_BORDER_COLOR; the two UINT ones can be in a blob of any version, the flags only in 1.2).
    void register_static_samplers(const rt::rootsig::RootSignature& signature) {
        for (const rt::rootsig::StaticSampler& s : signature.static_samplers) {
            D3D12_SAMPLER_DESC2 desc{};
            desc.Filter = D3D12_FILTER(s.filter);
            desc.AddressU = D3D12_TEXTURE_ADDRESS_MODE(s.address_u);
            desc.AddressV = D3D12_TEXTURE_ADDRESS_MODE(s.address_v);
            desc.AddressW = D3D12_TEXTURE_ADDRESS_MODE(s.address_w);
            desc.MipLODBias = s.mip_lod_bias;
            desc.MaxAnisotropy = s.max_anisotropy;
            desc.ComparisonFunc = D3D12_COMPARISON_FUNC(s.comparison_func);
            desc.MinLOD = s.min_lod;
            desc.MaxLOD = s.max_lod;
            desc.Flags = D3D12_SAMPLER_FLAGS(s.flags);
            const bool white = s.border_color == D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE ||
                               s.border_color == D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE_UINT;
            if (s.border_color == D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK_UINT ||
                s.border_color == D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE_UINT) {
                desc.Flags |= D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR;
                desc.UintBorderColor[0] = desc.UintBorderColor[1] = desc.UintBorderColor[2] = white ? 1u : 0u;
                desc.UintBorderColor[3] = 1;
            } else if (s.border_color > D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE_UINT ||
                       (desc.Flags & D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR)) {
                // A value past the enum, or the UINT flag with a float border: not a sampler D3D12 defines.
                log_once("static sampler not registered: border colour and flags do not go together; border colour",
                         int(s.border_color));
                continue;
            } else {
                desc.FloatBorderColor[0] = desc.FloatBorderColor[1] = desc.FloatBorderColor[2] = white ? 1.0f : 0.0f;
                desc.FloatBorderColor[3] =
                    s.border_color == D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK ? 0.0f : 1.0f;
            }
            if (sampler2_refusal(desc)) {
                log_once("static sampler not registered: a sampler CreateSampler2 refuses; flags", int(desc.Flags));
                continue;
            }
            if (!state_.bind_sampler(sampler2_words(desc)))
                log_once("static sampler not registered: no room in the bindless set; register",
                         int(s.shader_register));
        }
    }

    // Why the PC runtime refuses a D3D12_SAMPLER_DESC2, or null. The non-normalized rules are its debug layer's
    // messages, which match Vulkan's for unnormalizedCoordinates; AddressW is free in both.
    static const char* sampler2_refusal(const D3D12_SAMPLER_DESC2& desc) {
        if (desc.Flags & ~UINT(D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR | D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES))
            return "CreateSampler2 refused: unknown sampler flags; flags";
        if (!(desc.Flags & D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES)) return nullptr;
        if (D3D12_DECODE_MIN_FILTER(desc.Filter) != D3D12_DECODE_MAG_FILTER(desc.Filter) ||
            D3D12_DECODE_MIP_FILTER(desc.Filter) != D3D12_FILTER_TYPE_POINT ||
            D3D12_DECODE_IS_ANISOTROPIC_FILTER(desc.Filter) ||
            D3D12_DECODE_FILTER_REDUCTION(desc.Filter) == D3D12_FILTER_REDUCTION_TYPE_COMPARISON)
            return "CreateSampler2 refused: non-normalized sampler filter; flags";
        const auto clamps = [](D3D12_TEXTURE_ADDRESS_MODE m) {
            return m == D3D12_TEXTURE_ADDRESS_MODE_CLAMP || m == D3D12_TEXTURE_ADDRESS_MODE_BORDER;
        };
        if (!clamps(desc.AddressU) || !clamps(desc.AddressV))
            return "CreateSampler2 refused: non-normalized sampler address mode; flags";
        if (desc.MinLOD != 0 || desc.MaxLOD != 0 || desc.MipLODBias != 0)
            return "CreateSampler2 refused: non-normalized sampler LOD; flags";
        return nullptr;
    }

    HRESULT STDMETHODCALLTYPE CreateCommittedResource(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                                                      const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                                      const D3D12_CLEAR_VALUE* clear, REFIID riid,
                                                      void** out) override {
        return create_committed_validated("ID3D12Device::CreateCommittedResource", heap, heap_flags, desc, state, clear,
                                          0, nullptr, riid, out);
    }

    // Reserved buffers use sparse binding where available. Textures and fallback buffers are fully backed.
    // The description rules are D3D12's: buffers are ROW_MAJOR, textures 64KB_UNDEFINED_SWIZZLE with a tile shape
    // (64KB_STANDARD_SWIZZLE needs StandardSwizzle64KBSupported, which CheckFeatureSupport reports as FALSE). The
    // Xbox tiled layout word 0x101 (slot 76, section 4.2) is accepted as 64KB_UNDEFINED_SWIZZLE; that the console
    // uses it for reserved resources too is an assumption.
    HRESULT STDMETHODCALLTYPE CreateReservedResource(const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                                     const D3D12_CLEAR_VALUE* clear, REFIID riid,
                                                     void** out) override {
        return create_reserved("ID3D12Device::CreateReservedResource", desc, state, clear, 0, nullptr, riid, out);
    }

