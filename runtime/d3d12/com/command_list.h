#pragma once
// Part of the d3d12_com translation unit: included once, by d3d12/com/d3d12_com.cpp (a pure move out of the
// former shims/d3d12_com.cpp; it relies on the includes and declarations before it there).

namespace rt::d3d12 {
namespace {

class GraphicsCommandList final
    : public Child<GraphicsCommandList, ID3D12GraphicsCommandList8Stubs, ID3D12Object, ID3D12DeviceChild,
                    ID3D12CommandList, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList1,
                    ID3D12GraphicsCommandList2, ID3D12GraphicsCommandList3, ID3D12GraphicsCommandList4,
                    ID3D12GraphicsCommandList5, ID3D12GraphicsCommandList6, ID3D12GraphicsCommandList7,
                    ID3D12GraphicsCommandList8> {
public:
    // {2f8a7c33-91d4-4b6e-8e05-6d3f1a9b2c47}
    static constexpr GUID kTag{0x2f8a7c33, 0x91d4, 0x4b6e, {0x8e, 0x05, 0x6d, 0x3f, 0x1a, 0x9b, 0x2c, 0x47}};
    explicit GraphicsCommandList(D3D12_COMMAND_LIST_TYPE type) : type_(type) {}
    ~GraphicsCommandList() override {
        stop_recording();
        release_held();
    }

    // While open, the list holds a reference to the allocator it records into and marks it busy.
    void record_into(CommandAllocator* allocator) {
        allocator->AddRef();
        allocator->set_recording(this);
        allocator_ = allocator;
    }

    const pl6::CommandList& commands() const { return list_; }
    // A console memory command (slots 71 and 74, memory_waits) at the recording's current end.
    bool memory_op(const pl6::MemoryOp& op) { return list_.memory_op(op); }
    // The pipeline states and root signatures the recording names (it holds a reference to each until Reset).
    const std::vector<IUnknown*>& pinned() const { return held_; }
    UINT front_stencil_ref() const { return front_stencil_ref_; }
    UINT back_stencil_ref() const { return back_stencil_ref_; }

    D3D12_COMMAND_LIST_TYPE STDMETHODCALLTYPE GetType() override {
        d3d12_trace::record("ID3D12CommandList::GetType");
        return type_;
    }
    D3D12_COMMAND_LIST_TYPE type() const { return type_; }

    // E_INVALIDARG when a call during recording was invalid, or a query was begun and not ended, as D3D12's Close
    // reports it.
    HRESULT STDMETHODCALLTYPE Close() override {
        constexpr auto method = "ID3D12GraphicsCommandList::Close";
        if (list_.queries_open()) invalid_ = true;
        if (!list_.close()) return d3d12_trace::result(method, E_FAIL);
        stop_recording();
        return d3d12_trace::result(method, invalid_ ? E_INVALIDARG : S_OK);
    }

    HRESULT STDMETHODCALLTYPE Reset(ID3D12CommandAllocator* allocator, ID3D12PipelineState* state) override {
        constexpr auto method = "ID3D12GraphicsCommandList::Reset";
        CommandAllocator* command_allocator = CommandAllocator::from(allocator);
        if (!command_allocator || command_allocator->type() != type_)
            return d3d12_trace::result(method, E_INVALIDARG);
        // Another list recording into the allocator: E_INVALIDARG, as on the PC runtime (D3D-51).
        if (command_allocator->recording() && command_allocator->recording() != this)
            return d3d12_trace::result(method, E_INVALIDARG);
        if (!list_.reset()) return d3d12_trace::result(method, E_FAIL);  // D3D12 resets only closed lists
        record_into(command_allocator);
        invalid_ = false;
        calls_.clear();
        release_held();  // what the old recording used: it was replayed at ExecuteCommandLists
        frame_dump::ms_capture_drop(this);
        reset_state(state);  // Reset returns every list state to its default
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) set_initial_pipeline(state);  // reset_state holds it
        return d3d12_trace::result(method, S_OK);
    }

    // CreateCommandList's pipeline state. As SetPipelineState on a direct list; on a bundle it is the first deferred
    // call, which the application did not make, so it is not traced.
    void set_initial_pipeline(ID3D12PipelineState* state) {
        if (!state) return;
        if (type_ != D3D12_COMMAND_LIST_TYPE_BUNDLE) return SetPipelineState(state);
        defer([=](GraphicsCommandList& l) { l.set_pipeline(state); });
        hold(state);
    }

    void STDMETHODCALLTYPE ExecuteBundle(ID3D12GraphicsCommandList* command_list) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::ExecuteBundle");
        if (type_ != D3D12_COMMAND_LIST_TYPE_DIRECT) return check(false);
        GraphicsCommandList* bundle = from(command_list);
        if (!bundle || bundle->type_ != D3D12_COMMAND_LIST_TYPE_BUNDLE || bundle->invalid_ ||
            !bundle->list_.closed())
            return check(false);
        // The bundle's state calls and draws play on this list through the members the application would have
        // called, so a draw sees this list's state plus what the bundle set, and what the bundle set stays here
        // afterwards (measured on the PC runtime, docs/d3d12_vulkan.md section 3.2). Commands that need no state
        // were recorded in the bundle's own list and are copied between them, in order.
        std::size_t copied = 0;
        for (const BundleCall& call : bundle->calls_) {
            if (!list_.execute_bundle(bundle->list_, copied, call.commands)) return check(false);
            copied = call.commands;
            call.run(*this);
        }
        check(list_.execute_bundle(bundle->list_, copied));
    }

    // Root signatures, pipeline state and root arguments. The arguments are packed into the 32 user-data dwords
    // the translated shaders read (root_signature.h; docs section 3.5); a draw or dispatch records a copy.
    void STDMETHODCALLTYPE SetComputeRootSignature(ID3D12RootSignature* signature) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::SetComputeRootSignature");
        bind_root(compute_, signature);
    }
    void STDMETHODCALLTYPE SetGraphicsRootSignature(ID3D12RootSignature* signature) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::SetGraphicsRootSignature");
        bind_root(graphics_, signature);
    }

    void STDMETHODCALLTYPE SetPipelineState(ID3D12PipelineState* state) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::SetPipelineState");
        if (defer([=](GraphicsCommandList& l) { l.set_pipeline(state); })) return hold(state);
        set_pipeline(state);
    }

    // Direct heap indexing (agent H, all 7498 ms / 9992 ps / 1276 cs libgfx programs): the shaders read the bound
    // shader-visible heaps' VAs from the two user SGPRs right after the root arguments (heap_slot). Recorded here and
    // written into both bind points' user data (apply_heaps). The VA is the heap's GPU handle: its arena offset, the
    // address space the root tables live in too (a placed heap's title memory is mirrored there), not its CPU pointer.
    // A bundle inherits the executing list's heaps (D3D12 allows only the same heaps in it), so it records nothing.
    void STDMETHODCALLTYPE SetDescriptorHeaps(UINT count, ID3D12DescriptorHeap* const* heaps) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::SetDescriptorHeaps");
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE || !heaps) return;
        std::array<std::uint32_t, 2> bases = heap_bases_;
        std::array<std::uint64_t, 2> full{};
        std::array<UINT, 2> sizes{};
        for (UINT i = 0; i < count && i < 2; ++i) {
            ID3D12DescriptorHeap* heap = heaps[i];
            if (!heap) continue;
            const D3D12_DESCRIPTOR_HEAP_DESC desc = heap->GetDesc();
            if (!(desc.Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)) continue;
            const int k = desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV ? 0
                          : desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER   ? 1
                                                                              : -1;
            if (k < 0) continue;
            full[k] = heap->GetGPUDescriptorHandleForHeapStart().ptr;
            sizes[k] = desc.NumDescriptors;
            bases[k] = std::uint32_t(full[k]);
        }
        if (bases != heap_bases_) {
            static std::atomic<unsigned> shown{0};
            const unsigned n = shown.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 16 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: SetDescriptorHeaps #%u: CBV_SRV_UAV heap VA 0x%llx (%u descriptors), "
                             "sampler heap VA 0x%llx (%u descriptors) (GPU handles = arena offsets, as the root tables; "
                             "%s)\n", n, static_cast<unsigned long long>(full[0]), sizes[0],
                             static_cast<unsigned long long>(full[1]), sizes[1],
                             heap_bases_on() ? "written after the root arguments, PROJECTL6_HEAP_BASES"
                                             : "not written: PROJECTL6_HEAP_BASES=0");
            if ((full[0] >> 32) || (full[1] >> 32))
                std::fprintf(stderr, "[rt] d3d12: WARNING a heap VA above 4 GiB: the shaders get its low 32 bits\n");
        }
        heap_bases_ = bases;
        if (sizes[0]) heap_bytes_ = std::uint64_t(sizes[0]) * 32;
        apply_heaps(graphics_);
        apply_heaps(compute_);
    }

    void STDMETHODCALLTYPE SetComputeRoot32BitConstant(UINT index, UINT value, UINT offset) override {
        constants(compute_, index, 1, &value, offset);
    }
    void STDMETHODCALLTYPE SetComputeRoot32BitConstants(UINT index, UINT count, const void* data, UINT offset) override {
        constants(compute_, index, count, data, offset);
    }
    void STDMETHODCALLTYPE SetComputeRootConstantBufferView(UINT index, D3D12_GPU_VIRTUAL_ADDRESS va) override {
        address(compute_, index, va, rt::rootsig::ParamType::Descriptor);
    }
    void STDMETHODCALLTYPE SetComputeRootShaderResourceView(UINT index, D3D12_GPU_VIRTUAL_ADDRESS va) override {
        address(compute_, index, va, rt::rootsig::ParamType::Descriptor);
    }
    void STDMETHODCALLTYPE SetComputeRootUnorderedAccessView(UINT index, D3D12_GPU_VIRTUAL_ADDRESS va) override {
        address(compute_, index, va, rt::rootsig::ParamType::Descriptor);
    }
    void STDMETHODCALLTYPE SetComputeRootDescriptorTable(UINT index, D3D12_GPU_DESCRIPTOR_HANDLE table) override {
        address(compute_, index, table.ptr, rt::rootsig::ParamType::Table);
    }
    void STDMETHODCALLTYPE SetGraphicsRoot32BitConstant(UINT index, UINT value, UINT offset) override {
        constants(graphics_, index, 1, &value, offset);
    }
    void STDMETHODCALLTYPE SetGraphicsRoot32BitConstants(UINT index, UINT count, const void* data, UINT offset) override {
        constants(graphics_, index, count, data, offset);
    }
    void STDMETHODCALLTYPE SetGraphicsRootConstantBufferView(UINT index, D3D12_GPU_VIRTUAL_ADDRESS va) override {
        address(graphics_, index, va, rt::rootsig::ParamType::Descriptor);
    }
    void STDMETHODCALLTYPE SetGraphicsRootShaderResourceView(UINT index, D3D12_GPU_VIRTUAL_ADDRESS va) override {
        address(graphics_, index, va, rt::rootsig::ParamType::Descriptor);
    }
    void STDMETHODCALLTYPE SetGraphicsRootUnorderedAccessView(UINT index, D3D12_GPU_VIRTUAL_ADDRESS va) override {
        address(graphics_, index, va, rt::rootsig::ParamType::Descriptor);
    }
    void STDMETHODCALLTYPE SetGraphicsRootDescriptorTable(UINT index, D3D12_GPU_DESCRIPTOR_HANDLE table) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::SetGraphicsRootDescriptorTable");
        address(graphics_, index, table.ptr, rt::rootsig::ParamType::Table);
    }

    void STDMETHODCALLTYPE Dispatch(UINT x, UINT y, UINT z) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::Dispatch");
        const pl6::frame_times::SplitScope pl6_api{pl6::frame_times::kRecordApi,
                                                       pl6::frame_times::kRecordApiPresent};  // PROJECTL6_COST_SPLIT
        if (defer([=](GraphicsCommandList& l) { l.record_dispatch(x, y, z); }, true)) return;
        record_dispatch(x, y, z);
    }

    // ClearState returns every piece of list state to its default, as Reset does (stencil references included).
    void STDMETHODCALLTYPE ClearState(ID3D12PipelineState* state) override {
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        reset_state(state);
    }

    // Graphics state. Draws record a copy of it (command_list.h, Draw).
    void STDMETHODCALLTYPE IASetPrimitiveTopology(D3D12_PRIMITIVE_TOPOLOGY topology) override {
        if (defer([=](GraphicsCommandList& l) { l.topology_ = u(topology); })) return;
        topology_ = u(topology);
    }

    void STDMETHODCALLTYPE IASetVertexBuffers(UINT start, UINT count, const D3D12_VERTEX_BUFFER_VIEW* views) override {
        if (std::uint64_t(start) + count > vertex_buffers_.size()) return check(false);
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) {
            std::vector<D3D12_VERTEX_BUFFER_VIEW> copy;
            if (views) copy.assign(views, views + count);
            defer([=, copy = std::move(copy), bound = views != nullptr](GraphicsCommandList& l) {
                l.set_vertex_buffers(start, count, bound ? copy.data() : nullptr);
            });
            return;
        }
        set_vertex_buffers(start, count, views);
    }

    void STDMETHODCALLTYPE IASetIndexBuffer(const D3D12_INDEX_BUFFER_VIEW* view) override {
        const std::optional<D3D12_INDEX_BUFFER_VIEW> copy = view ? std::optional(*view) : std::nullopt;
        if (defer([=](GraphicsCommandList& l) { l.set_index_buffer(copy ? &*copy : nullptr); })) return;
        set_index_buffer(view);
    }

    // A count of 0 unbinds the viewports; draws then rasterize nothing (record_draw).
    void STDMETHODCALLTYPE RSSetViewports(UINT count, const D3D12_VIEWPORT* viewports) override {
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        if (!count) {
            viewport_ = {};
            return;
        }
        if (!viewports || count > D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE) return check(false);
        if (count > 1) stub("ID3D12GraphicsCommandList::RSSetViewports (more than one viewport; the first is used)");
        const D3D12_VIEWPORT& v = viewports[0];
        viewport_ = {v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth};
    }

    void STDMETHODCALLTYPE RSSetScissorRects(UINT count, const D3D12_RECT* rects) override {
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        // A zero-count call disables all previously bound rectangles; it is not a no-op.
        // With no scissor bound, the rasterizer clips every fragment, as on native D3D12.
        if (!count) {
            scissor_ = {};
            return;
        }
        if (!rects) return;
        if (count > 1) stub("ID3D12GraphicsCommandList::RSSetScissorRects (more than one rectangle; the first is used)");
        scissor_ = {rects[0].left, rects[0].top, rects[0].right, rects[0].bottom};
    }

    // D3D12 reads render-target and depth descriptors here, so their views are copied now.
    void STDMETHODCALLTYPE OMSetRenderTargets(UINT count, const D3D12_CPU_DESCRIPTOR_HANDLE* targets, BOOL single_range,
                                              const D3D12_CPU_DESCRIPTOR_HANDLE* depth) override {
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        if (count > D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT) return check(false);
        if (trace_targets()) {  // diagnostic: which views are drawn to
            static std::atomic<unsigned> n{0};
            if (const unsigned i = n.fetch_add(1); i < 64 || i % 1000 == 0)
                std::fprintf(stderr, "[rt] targets: set #%u count %u first 0x%llx depth 0x%llx\n", i, count,
                             static_cast<unsigned long long>(count && targets ? targets[0].ptr : 0),
                             static_cast<unsigned long long>(depth ? depth->ptr : 0));
        }
        render_targets_.fill({});
        render_target_count_ = count;
        draw_views_stale_ = true;
        for (UINT i = 0; i < count && targets; ++i) {
            const SIZE_T handle = single_range ? targets[0].ptr + SIZE_T(i) * descriptor_size : targets[i].ptr;
            if (handle) render_targets_[i] = *reinterpret_cast<const pl6::TargetView*>(handle);
        }
        e5_slot_ = -1;
        for (UINT i = 0; i < count && e5_slot_ < 0; ++i)
            if (render_targets_[i].resource) e5_slot_ = console_e5_target_slot(std::uintptr_t(render_targets_[i].resource));
        depth_ = depth && depth->ptr ? *reinterpret_cast<const pl6::TargetView*>(depth->ptr) : pl6::TargetView{};
    }

    void STDMETHODCALLTYPE OMSetBlendFactor(const FLOAT factor[4]) override {
        const std::array<float, 4> value = factor ? std::array<float, 4>{factor[0], factor[1], factor[2], factor[3]}
                                                  : std::array<float, 4>{1, 1, 1, 1};  // null means { 1, 1, 1, 1 }
        if (defer([=](GraphicsCommandList& l) { l.blend_factor_ = value; })) return;
        blend_factor_ = value;
    }

    // GCL1. Kept per list and recorded with each draw (Draw::depth_bounds_min/max); a pipeline with a depth-bounds
    // test (PROJECTL6_DEPTH_BOUNDS) applies them with vkCmdSetDepthBounds.
    void STDMETHODCALLTYPE OMSetDepthBounds(FLOAT min, FLOAT max) override {
        if (defer([=](GraphicsCommandList& l) {
                l.depth_bounds_min_ = min;
                l.depth_bounds_max_ = max;
            }))
            return;
        depth_bounds_min_ = min;
        depth_bounds_max_ = max;
    }

    void STDMETHODCALLTYPE OMSetStencilRef(UINT reference) override {
        if (defer([=](GraphicsCommandList& l) { l.front_stencil_ref_ = l.back_stencil_ref_ = reference; })) return;
        front_stencil_ref_ = back_stencil_ref_ = reference;
    }

    void STDMETHODCALLTYPE DrawInstanced(UINT vertices, UINT instances, UINT first_vertex, UINT first_instance) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::DrawInstanced");
        const pl6::frame_times::SplitScope pl6_api{pl6::frame_times::kRecordApi,
                                                       pl6::frame_times::kRecordApiPresent};  // PROJECTL6_COST_SPLIT
        if (defer([=](GraphicsCommandList& l) { l.record_draw(false, vertices, instances, first_vertex, 0, first_instance); },
                  true))
            return;
        record_draw(false, vertices, instances, first_vertex, 0, first_instance);
    }

    void STDMETHODCALLTYPE DrawIndexedInstanced(UINT indices, UINT instances, UINT first_index, INT base_vertex,
                                                UINT first_instance) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::DrawIndexedInstanced");
        const pl6::frame_times::SplitScope pl6_api{pl6::frame_times::kRecordApi,
                                                       pl6::frame_times::kRecordApiPresent};  // PROJECTL6_COST_SPLIT
        if (defer([=](GraphicsCommandList& l) {
                l.record_draw(true, indices, instances, first_index, base_vertex, first_instance);
            }, true))
            return;
        record_draw(true, indices, instances, first_index, base_vertex, first_instance);
    }

    // ID3D12GraphicsCommandList6: a mesh draw. The bound graphics pipeline must have a mesh shader (checked at
    // execution, where the pipeline is resolved). D3D12 caps each count at 65535 and their product at 2^22
    // (D3D12_MS_DISPATCH_MAX_THREAD_GROUPS_PER_GRID); a larger grid is a recording error.
    void STDMETHODCALLTYPE DispatchMesh(UINT x, UINT y, UINT z) override {
        d3d12_trace::record("ID3D12GraphicsCommandList6::DispatchMesh");
        const pl6::frame_times::SplitScope pl6_api{pl6::frame_times::kRecordApi,
                                                       pl6::frame_times::kRecordApiPresent};  // PROJECTL6_COST_SPLIT
        if (x > 65535 || y > 65535 || z > 65535 || std::uint64_t(x) * y * z > (1u << 22)) return check(false);
        if (!graphics_pipeline_ || !graphics_.layout) return check(false);
        if (!(viewport_.width > 0) || !(viewport_.height > 0)) return;  // as record_draw: nothing is rasterized
        auto mesh_data = graphics_.data;
        if (console_graphics_layout()) mesh_root_base(mesh_data);
        // The root tables' V#s, as record_draw imports them (DispatchMesh imported none).
        if (console_graphics_layout() && import_tables_enabled()) {
            import_graphics_tables(mesh_data);
            diagnose_draw_views(mesh_data, "DispatchMesh");
        }
        pl6::Draw draw{graphics_pipeline_, mesh_data, draw_views(), depth_, {}, 0, viewport_,
                           scissor_, blend_factor_, front_stencil_ref_, back_stencil_ref_, false, x, y, z, 0, 0};
        draw.mesh = true;
        draw.heap_sgpr = heap_bases_on() ? graphics_.heap_at : 0;
        draw.heap_bases = heap_bases_;
        check_heap_abi(graphics_pipeline_, graphics_, false);
        if (mesh_draw_filter(draw)) return;
        check(list_.draw(std::move(draw)));
    }

    void STDMETHODCALLTYPE ResourceBarrier(UINT count, const D3D12_RESOURCE_BARRIER* barriers) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::ResourceBarrier");
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        for (UINT i = 0; i < count; ++i) {
            const auto& b = barriers[i];
            switch (b.Type) {
            case D3D12_RESOURCE_BARRIER_TYPE_TRANSITION:
                check(list_.transition({resource_id(b.Transition.pResource), b.Transition.Subresource,
                                        static_cast<std::uint32_t>(b.Transition.StateBefore),
                                        static_cast<std::uint32_t>(b.Transition.StateAfter)},
                                       static_cast<std::uint32_t>(b.Flags)));
                if (g_ds_shadow_count.load(std::memory_order_relaxed) &&
                    !(b.Flags & D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY))
                    sync_ds_shadow(b.Transition);
                break;
            case D3D12_RESOURCE_BARRIER_TYPE_ALIASING:
                check(!b.Flags && list_.aliasing_barrier({resource_id(b.Aliasing.pResourceBefore),
                                                          resource_id(b.Aliasing.pResourceAfter)}));
                break;
            case D3D12_RESOURCE_BARRIER_TYPE_UAV:
                check(!b.Flags && list_.uav_barrier({resource_id(b.UAV.pResource)}));
                break;
            default:
                check(false);
            }
        }
    }

    // PROJECTL6_DS_UAV_SHADOW: a depth-stencil texture whose UAVs and plane views write and read colour shadows
    // (d3d12/vk/device_vk.cpp make_ds_shadow). After the title's transition of the real texture, the planes it
    // names are copied: UNORDERED_ACCESS -> DEPTH_WRITE / DEPTH_READ: shadow into the real image (compute wrote
    // it); DEPTH_WRITE -> UNORDERED_ACCESS or a shader-resource state: the real image into the shadow (draws wrote
    // it). The shadows rest in UNORDERED_ACCESS; each copy brackets both sides with transitions, as D3D12 needs.
    void sync_ds_shadow(const D3D12_RESOURCE_TRANSITION_BARRIER& t) {
        if (!t.pResource) return;
        // PROJECTL6_DEPTH_UAV: the replay keeps the shadows in step (VulkanContext::patch_depth_shadows);
        // PROJECTL6_DEPTH_UAV_TRANSITIONS=1 also copies at the title's transitions, as before.
        static const bool at_transitions = [] {
            const char* v = pl6_env::getenv("PROJECTL6_DEPTH_UAV_TRANSITIONS");
            return (v && v[0] == '1') || !pl6::VulkanContext::depth_uav_on();
        }();
        if (!at_transitions) return;
        ID3D12Resource* const depth_shadow = console_ds_shadow(t.pResource, 0);
        if (!depth_shadow) return;
        constexpr std::uint32_t ua = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        constexpr std::uint32_t depth = D3D12_RESOURCE_STATE_DEPTH_WRITE | D3D12_RESOURCE_STATE_DEPTH_READ;
        constexpr std::uint32_t read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE |
                                       D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        const std::uint32_t before = std::uint32_t(t.StateBefore), after = std::uint32_t(t.StateAfter);
        const bool to_real = (before & ua) && (after & depth);
        const bool to_shadow = (before & D3D12_RESOURCE_STATE_DEPTH_WRITE) && (after & (ua | read)) && !(after & depth);
        {
            static std::atomic<unsigned> shown{0};
            if (shown.fetch_add(1, std::memory_order_relaxed) < 64)
                std::fprintf(stderr, "[rt] ds-shadow: transition of 0x%llx sub 0x%x 0x%x -> 0x%x: %s\n",
                             static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(t.pResource)),
                             t.Subresource, before, after,
                             to_real ? "shadow -> real" : to_shadow ? "real -> shadow" : "no copy");
        }
        if (!to_real && !to_shadow) return;
        const D3D12_RESOURCE_DESC desc = t.pResource->GetDesc();
        const std::uint32_t mips = std::max<std::uint32_t>(1, desc.MipLevels);
        const std::uint32_t layers = std::max<std::uint32_t>(1, desc.DepthOrArraySize);
        const std::uint32_t per_plane = mips * layers;
        const auto copy_one = [&](unsigned plane, std::uint32_t sub) {  // sub: within the plane
            ID3D12Resource* shadow = console_ds_shadow(t.pResource, plane);
            if (!shadow) return;
            const pl6::ResourceId real_id = resource_id(t.pResource), shadow_id = resource_id(shadow);
            const std::uint32_t real_sub = sub + plane * per_plane;
            constexpr std::uint32_t dst_state = D3D12_RESOURCE_STATE_COPY_DEST, src_state = D3D12_RESOURCE_STATE_COPY_SOURCE;
            const pl6::CopyLocation real_at{real_id, false, real_sub, 0, 0, 0, 0, 0};
            const pl6::CopyLocation shadow_at{shadow_id, false, sub, 0, 0, 0, 0, 0};
            if (to_real) {
                check(list_.transition({shadow_id, sub, ua, src_state}));
                check(list_.transition({real_id, real_sub, after, dst_state}));
                check(list_.copy_texture({real_at, 0, 0, 0, shadow_at, false, {}}));
                check(list_.transition({real_id, real_sub, dst_state, after}));
                check(list_.transition({shadow_id, sub, src_state, ua}));
            } else {
                check(list_.transition({real_id, real_sub, after, src_state}));
                check(list_.transition({shadow_id, sub, ua, dst_state}));
                check(list_.copy_texture({shadow_at, 0, 0, 0, real_at, false, {}}));
                check(list_.transition({shadow_id, sub, dst_state, ua}));
                check(list_.transition({real_id, real_sub, src_state, after}));
            }
        };
        if (t.Subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES) {
            for (unsigned plane = 0; plane < 2; ++plane)
                for (std::uint32_t sub = 0; sub < per_plane; ++sub) copy_one(plane, sub);
        } else {
            copy_one(t.Subresource / per_plane, t.Subresource % per_plane);
        }
    }

    void STDMETHODCALLTYPE Barrier(UINT32 groups, const D3D12_BARRIER_GROUP* group) override {
        d3d12_trace::record("ID3D12GraphicsCommandList7::Barrier");
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        for (UINT32 g = 0; g < groups; ++g) {
            for (UINT32 i = 0; i < group[g].NumBarriers; ++i) {
                switch (group[g].Type) {
                case D3D12_BARRIER_TYPE_GLOBAL: {
                    const auto& b = group[g].pGlobalBarriers[i];
                    check(list_.barrier(pl6::GlobalBarrier{u(b.SyncBefore), u(b.SyncAfter), u(b.AccessBefore),
                                                               u(b.AccessAfter)}));
                    break;
                }
                case D3D12_BARRIER_TYPE_BUFFER: {
                    const auto& b = group[g].pBufferBarriers[i];
                    check(list_.barrier(pl6::BufferBarrier{u(b.SyncBefore), u(b.SyncAfter), u(b.AccessBefore),
                                                               u(b.AccessAfter), resource_id(b.pResource)}));
                    break;
                }
                case D3D12_BARRIER_TYPE_TEXTURE: {
                    const auto& b = group[g].pTextureBarriers[i];
                    const auto& r = b.Subresources;
                    check(list_.barrier(pl6::TextureBarrier{
                        u(b.SyncBefore), u(b.SyncAfter), u(b.AccessBefore), u(b.AccessAfter), u(b.LayoutBefore),
                        u(b.LayoutAfter), resource_id(b.pResource),
                        {r.IndexOrFirstMipLevel, r.NumMipLevels, r.FirstArraySlice, r.NumArraySlices, r.FirstPlane,
                         r.NumPlanes},
                        u(b.Flags)}));
                    break;
                }
                default:
                    check(false);
                }
            }
        }
    }

    void STDMETHODCALLTYPE CopyBufferRegion(ID3D12Resource* dst, UINT64 dst_offset, ID3D12Resource* src,
                                            UINT64 src_offset, UINT64 bytes) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::CopyBufferRegion");
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        check(list_.copy_buffer({resource_id(dst), dst_offset, resource_id(src), src_offset, bytes}));
    }

    void STDMETHODCALLTYPE CopyTiles(ID3D12Resource* tiled, const D3D12_TILED_RESOURCE_COORDINATE* start,
                                     const D3D12_TILE_REGION_SIZE* size, ID3D12Resource* linear,
                                     UINT64 linear_offset, D3D12_TILE_COPY_FLAGS flags) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::CopyTiles");
        const auto direction = flags & ~D3D12_TILE_COPY_FLAG_NO_HAZARD;
        const bool to_linear = direction == D3D12_TILE_COPY_FLAG_SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER;
        const auto grid = tile_grid(tiled);
        std::vector<pl6::TileRegion> regions;
        if (!start || !size || !linear || linear == tiled ||
            !append_tile_regions(start, size, grid, regions) ||
            (!to_linear && direction != D3D12_TILE_COPY_FLAG_LINEAR_BUFFER_TO_SWIZZLED_TILED_RESOURCE))
            return check(false);
        const auto tiled_id = resource_id(tiled), linear_id = resource_id(linear);
        if (is_sparse_image(tiled)) {
            const auto buffer = linear->GetDesc();
            const auto desc = tiled->GetDesc();
            const auto count = size->UseBox ? std::uint64_t(size->Width) * size->Height : size->NumTiles;
            if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE || buffer.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER ||
                linear_offset > buffer.Width || count > (buffer.Width - linear_offset) / pl6::tile_size_in_bytes)
                return check(false);
            constexpr auto shape = pl6::element_tile_shape(false, 4);
            const pl6::CopyLocation image{tiled_id, false, 0, 0, 0, 0, 0, 0};
            for (const auto& region : regions) {
                for (std::uint64_t tile = region.first; tile < region.first + region.count; ++tile) {
                    const auto x = std::uint32_t(tile % grid.columns) * shape.width;
                    const auto y = std::uint32_t(tile / grid.columns) * shape.height;
                    const auto width = std::min(shape.width, std::uint32_t(desc.Width) - x);
                    const auto height = std::min(shape.height, desc.Height - y);
                    const pl6::CopyLocation footprint{
                        linear_id, true, 0, linear_offset, shape.width, shape.height, 1, shape.width * 4};
                    auto copy = to_linear
                        ? pl6::CopyTexture{footprint, 0, 0, 0, image, true, {x, y, 0, x + width, y + height, 1}}
                        : pl6::CopyTexture{image, x, y, 0, footprint, true, {0, 0, 0, width, height, 1}};
                    copy.tile_footprint = true;
                    check(list_.copy_texture(copy));
                    linear_offset += pl6::tile_size_in_bytes;
                }
            }
            return;
        }
        const auto& region = regions.front();
        const auto tiled_offset = region.first * pl6::tile_size_in_bytes;
        const auto bytes = region.count * pl6::tile_size_in_bytes;
        check(list_.copy_buffer(to_linear
            ? pl6::CopyBuffer{linear_id, linear_offset, tiled_id, tiled_offset, bytes, tiled_id}
            : pl6::CopyBuffer{tiled_id, tiled_offset, linear_id, linear_offset, bytes, tiled_id}));
    }

    void STDMETHODCALLTYPE CopyTextureRegion(const D3D12_TEXTURE_COPY_LOCATION* dst, UINT x, UINT y, UINT z,
                                             const D3D12_TEXTURE_COPY_LOCATION* src, const D3D12_BOX* box) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::CopyTextureRegion");
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        if (!dst || !src) return check(false);
        // Diagnostic (font bug): copies into an A8_UNORM texture (the UI's glyph caches, whose pages the title never
        // writes on the CPU), with where they come from. The first 32.
        if (dst->pResource && dst->pResource->GetDesc().Format == DXGI_FORMAT_A8_UNORM) {
            static std::atomic<int> shown{0};
            if (shown.fetch_add(1, std::memory_order_relaxed) < 32) {
                const D3D12_RESOURCE_DESC from = src->pResource ? src->pResource->GetDesc() : D3D12_RESOURCE_DESC{};
                std::fprintf(stderr, "[rt] d3d12: copy into A8 texture %p at %u,%u from %p (dimension %d format %d, "
                             "%s, footprint format %d %ux%u pitch %u offset %llu)\n",
                             static_cast<void*>(dst->pResource), x, y, static_cast<void*>(src->pResource),
                             int(from.Dimension), int(from.Format),
                             src->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT ? "footprint" : "subresource",
                             int(src->PlacedFootprint.Footprint.Format), src->PlacedFootprint.Footprint.Width,
                             src->PlacedFootprint.Footprint.Height, src->PlacedFootprint.Footprint.RowPitch,
                             static_cast<unsigned long long>(src->PlacedFootprint.Offset));
            }
        }
        if (dst->pResource && g_rt_watch_count.load(std::memory_order_relaxed) &&
            rt_watched(reinterpret_cast<std::uintptr_t>(dst->pResource)))
            console_rt_watch_event(reinterpret_cast<std::uintptr_t>(dst->pResource), "CopyTextureRegion into it",
                                   src->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT ? "from a footprint" : "from a texture");
        pl6::texture_wb::note_write(resource_id(dst->pResource), pl6::texture_wb::kCopyRegion);  // PROJECTL6_TEXTURE_WB_DIAG
        note_copy_dest(dst->pResource);  // PROJECTL6_ZERO_TEXTURES
        pl6::CopyTexture copy{location(*dst), x, y, z, location(*src), box != nullptr, {}};
        if (box) copy.box = {box->left, box->top, box->front, box->right, box->bottom, box->back};
        check(list_.copy_texture(copy));
    }

    void STDMETHODCALLTYPE CopyResource(ID3D12Resource* dst, ID3D12Resource* src) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::CopyResource");
        note_copy_dest(dst);  // PROJECTL6_ZERO_TEXTURES
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        pl6::texture_wb::note_write(resource_id(dst), pl6::texture_wb::kCopyResource);  // PROJECTL6_TEXTURE_WB_DIAG
        if (dst && dst == src) {
            // A self-copy on a DEFAULT heap is a no-op, but an UPLOAD/READBACK resource still cannot
            // be both source and destination: native D3D12 rejects it at Close. Check this before
            // the no-op is omitted from the recorded command list.
            D3D12_HEAP_PROPERTIES properties{};
            if (FAILED(dst->GetHeapProperties(&properties, nullptr)) ||
                properties.Type != D3D12_HEAP_TYPE_DEFAULT) return check(false);
        }
        if (dst && dst->GetDesc().Format == DXGI_FORMAT_A8_UNORM) {  // diagnostic: whole-resource copies into A8
            static std::atomic<int> shown{0};
            if (shown.fetch_add(1, std::memory_order_relaxed) < 32) {
                const D3D12_RESOURCE_DESC d = dst->GetDesc();
                std::fprintf(stderr, "[rt] d3d12: CopyResource into A8 texture %p (%llux%u) from %p format %d\n",
                             static_cast<void*>(dst), static_cast<unsigned long long>(d.Width), d.Height,
                             static_cast<void*>(src), src ? int(src->GetDesc().Format) : -1);
            }
        }
        if (dst && g_rt_watch_count.load(std::memory_order_relaxed) && rt_watched(reinterpret_cast<std::uintptr_t>(dst)))
            console_rt_watch_event(reinterpret_cast<std::uintptr_t>(dst), "CopyResource into it", "");
        check(list_.copy_resource({resource_id(dst), resource_id(src)}));
    }

    // The format picks the member of a typeless family to resolve as; the textures' own format is used.
    void STDMETHODCALLTYPE ResolveSubresource(ID3D12Resource* dst, UINT dst_subresource, ID3D12Resource* src,
                                              UINT src_subresource, DXGI_FORMAT format) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::ResolveSubresource");
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        pl6::texture_wb::note_write(resource_id(dst), pl6::texture_wb::kResolve);  // PROJECTL6_TEXTURE_WB_DIAG
        const auto integer_color = [](ID3D12Resource* resource) {
            if (!resource) return false;
            const auto desc = resource->GetDesc();
            return !(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) &&
                   color_resolve_format_is_integer(desc.Format);
        };
        if (color_resolve_format_is_integer(format) || integer_color(dst) || integer_color(src)) {
            note_once("ResolveSubresource refused: integer colour formats cannot be resolved");
            return check(false);
        }
        check(list_.resolve_subresource({resource_id(dst), dst_subresource, resource_id(src), src_subresource}));
    }

    void STDMETHODCALLTYPE ResolveSubresourceRegion(ID3D12Resource* dst, UINT dst_subresource, UINT x, UINT y,
                                                     ID3D12Resource* src, UINT src_subresource, D3D12_RECT* rect,
                                                     DXGI_FORMAT format, D3D12_RESOLVE_MODE mode) override {
        d3d12_trace::record("ID3D12GraphicsCommandList1::ResolveSubresourceRegion");
        if (type_ != D3D12_COMMAND_LIST_TYPE_DIRECT) return check(false);
        pl6::ResolveRegion region{x, y, std::nullopt};
        if (mode != D3D12_RESOLVE_MODE_AVERAGE || !color_resolve_format_matches(format, dst, src)) {
            if (!depth_stencil_resolve_supported(format, dst, dst_subresource, x, y, src, src_subresource, rect,
                                                 mode)) {
                note_once("ResolveSubresourceRegion refused: neither an average colour resolve nor a depth or "
                          "stencil one the device can replay");
                return check(false);
            }
            region.mode = mode == D3D12_RESOLVE_MODE_MIN   ? pl6::d3d12_resolve_mode::minimum
                        : mode == D3D12_RESOLVE_MODE_MAX   ? pl6::d3d12_resolve_mode::maximum
                                                           : pl6::d3d12_resolve_mode::average;
        }
        if (rect) region.src_rect = pl6::Rect{rect->left, rect->top, rect->right, rect->bottom};
        check(list_.resolve_subresource({resource_id(dst), dst_subresource, resource_id(src), src_subresource, region}));
    }

    // A null buffer turns predication off (docs/d3d12_vulkan.md section 4.7). Bundles may not set it.
    void STDMETHODCALLTYPE SetPredication(ID3D12Resource* buffer, UINT64 offset, D3D12_PREDICATION_OP op) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::SetPredication");
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE || type_ == D3D12_COMMAND_LIST_TYPE_COPY) return check(false);
        check(list_.set_predication({resource_id(buffer), offset, u(op)}));
    }

    void STDMETHODCALLTYPE ClearRenderTargetView(D3D12_CPU_DESCRIPTOR_HANDLE view, const FLOAT color[4], UINT count,
                                                 const D3D12_RECT* rects) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::ClearRenderTargetView");
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        if (!view.ptr || !color) return check(false);
        if (trace_targets()) {  // diagnostic: which views are cleared, to what
            static std::atomic<unsigned> n{0};
            if (const unsigned i = n.fetch_add(1); i < 48 || i % 1000 == 0)
                std::fprintf(stderr, "[rt] targets: clear #%u view 0x%llx colour %g %g %g %g\n", i,
                             static_cast<unsigned long long>(view.ptr), color[0], color[1], color[2], color[3]);
        }
        // Diagnostic: PROJECTL6_DEBUG_CLEAR2=1 clears the presented resources green and every other target magenta,
        // to tell a composite that writes nothing (green) from one that samples a target nothing was drawn into.
        static const bool debug_clear2 = pl6_env::GetA("PROJECTL6_DEBUG_CLEAR2", nullptr, 0) > 0;
        const auto& target = *reinterpret_cast<const pl6::TargetView*>(view.ptr);
        pl6::texture_wb::note_write(target.resource, pl6::texture_wb::kClearRtv);  // PROJECTL6_TEXTURE_WB_DIAG
        if (debug_clear2) {
            const bool presented = pl6::replay_is_presented(target.resource);
            check(list_.clear_render_target(target, {presented ? 0.0f : 1.0f, presented ? 1.0f : 0.0f,
                                                     presented ? 0.0f : 1.0f, 1.0f},
                                            to_rects(count, rects)));
            return;
        }
        // An A8_UNORM target is an R8_UNORM image: D3D clears it to the colour's alpha, which goes in R here.
        // ResourceId is the ID3D12Resource pointer (resource_id), alive while a view of it is used.
        if (target.resource && g_rt_watch_count.load(std::memory_order_relaxed) && rt_watched(target.resource)) {
            char text[96];
            std::snprintf(text, sizeof text, "colour %g %g %g %g", color[0], color[1], color[2], color[3]);
            console_rt_watch_event(target.resource, "ClearRenderTargetView", text);
        }
        float first = color[0];
        bool rgb9e5 = false;
        std::uint32_t rgb9e5_bits = 0;
        if (target.resource) {
            const DXGI_FORMAT format = reinterpret_cast<ID3D12Resource*>(target.resource)->GetDesc().Format;
            if (format == DXGI_FORMAT_A8_UNORM) first = color[3];
            // PROJECTL6_E5_RENDER_TARGET: an R9G9B9E5 target stored as R32_UINT clears to the packed colour (the replay
            // uses the bits only when the cleared view is R32_UINT; a native E5B9G9R9 image takes the floats).
            if (format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP && pl6_e5_render_target()) {
                rgb9e5 = true;
                rgb9e5_bits = pl6::rgb9e5_pack(color[0], color[1], color[2]);
                static std::atomic<int> shown{0};
                if (shown.fetch_add(1, std::memory_order_relaxed) < 8)
                    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_RENDER_TARGET: clear of resource %p to %g %g %g packs "
                                 "0x%08x (%u rects)\n", reinterpret_cast<void*>(target.resource), color[0], color[1],
                                 color[2], rgb9e5_bits, count);
            }
        }
        check(list_.clear_render_target(target, {first, color[1], color[2], color[3]}, to_rects(count, rects), rgb9e5,
                                        rgb9e5_bits));
    }

    void STDMETHODCALLTYPE ClearDepthStencilView(D3D12_CPU_DESCRIPTOR_HANDLE view, D3D12_CLEAR_FLAGS flags,
                                                 FLOAT depth, UINT8 stencil, UINT count,
                                                 const D3D12_RECT* rects) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::ClearDepthStencilView");
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        if (!view.ptr) return check(false);
        pl6::texture_wb::note_write(reinterpret_cast<const pl6::TargetView*>(view.ptr)->resource,
                                        pl6::texture_wb::kClearDsv);  // PROJECTL6_TEXTURE_WB_DIAG
        check(list_.clear_depth_stencil(*reinterpret_cast<const pl6::TargetView*>(view.ptr), u(flags), depth,
                                        stencil, to_rects(count, rects)));
    }

    // A null region discards the whole resource. Not allowed in a bundle.
    void STDMETHODCALLTYPE DiscardResource(ID3D12Resource* resource, const D3D12_DISCARD_REGION* region) override {
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        if (!region) return check(list_.discard({resource_id(resource), 0, 0, false, true}));
        if (region->NumRects && !region->pRects) return check(false);
        check(list_.discard({resource_id(resource), region->FirstSubresource, region->NumSubresources,
                             region->NumRects != 0}));
    }

    // GCL2. A null pModes means DEFAULT for every write. The address is resolved when the list is executed.
    // Allowed in a bundle (the API restrictions table of "Recording command lists and bundles").
    void STDMETHODCALLTYPE WriteBufferImmediate(UINT count, const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER* params,
                                                const D3D12_WRITEBUFFERIMMEDIATE_MODE* modes) override {
        if (count && !params) return check(false);
        for (UINT i = 0; i < count; ++i)
            check(list_.write_immediate({params[i].Dest, params[i].Value, modes ? u(modes[i]) : 0}));
    }

    // GCL1. Not allowed in a bundle, as no copy is.
    void STDMETHODCALLTYPE AtomicCopyBufferUINT(ID3D12Resource* dst, UINT64 dst_offset, ID3D12Resource* src,
                                                UINT64 src_offset, UINT count, ID3D12Resource* const* resources,
                                                const D3D12_SUBRESOURCE_RANGE_UINT64* ranges) override {
        atomic_copy(4, dst, dst_offset, src, src_offset, count, resources, ranges);
    }
    void STDMETHODCALLTYPE AtomicCopyBufferUINT64(ID3D12Resource* dst, UINT64 dst_offset, ID3D12Resource* src,
                                                  UINT64 src_offset, UINT count, ID3D12Resource* const* resources,
                                                  const D3D12_SUBRESOURCE_RANGE_UINT64* ranges) override {
        atomic_copy(8, dst, dst_offset, src, src_offset, count, resources, ranges);
    }

    // The CPU handle's slot holds the view as the GFX10 descriptor a shader would load (docs/d3d12_vulkan.md
    // section 3.4): a T# for a texture, a V# for a buffer. It is read now, because the slot may be rewritten before
    // the list runs. The GPU handle names the same view in a shader-visible heap and is not needed.
    void STDMETHODCALLTYPE ClearUnorderedAccessViewUint(D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE view,
                                                        ID3D12Resource* resource, const UINT values[4], UINT count,
                                                        const D3D12_RECT* rects) override {
        if (!values) return check(false);
        clear_unordered_access(view, resource, false, {values[0], values[1], values[2], values[3]}, count, rects);
    }

    void STDMETHODCALLTYPE ClearUnorderedAccessViewFloat(D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE view,
                                                         ID3D12Resource* resource, const FLOAT values[4], UINT count,
                                                         const D3D12_RECT* rects) override {
        if (!values) return check(false);
        clear_unordered_access(view, resource, true,
                               {std::bit_cast<std::uint32_t>(values[0]), std::bit_cast<std::uint32_t>(values[1]),
                                std::bit_cast<std::uint32_t>(values[2]), std::bit_cast<std::uint32_t>(values[3])},
                               count, rects);
    }

    // As the host's Close reports it: compute and copy lists hold timestamps only (not even pipeline statistics on
    // compute), and bundles no queries at all.
    bool query_allowed(D3D12_QUERY_TYPE type) const {
        if (type_ == D3D12_COMMAND_LIST_TYPE_DIRECT) return true;
        return type_ != D3D12_COMMAND_LIST_TYPE_BUNDLE && type == D3D12_QUERY_TYPE_TIMESTAMP;
    }

    // Queries (docs/d3d12_vulkan.md section 4.6). Heap types, index ranges and the destination buffer are checked
    // at ExecuteCommandLists, when the heap and the buffer are known.
    void STDMETHODCALLTYPE BeginQuery(ID3D12QueryHeap* heap, D3D12_QUERY_TYPE type, UINT index) override {
        if (!query_allowed(type)) return check(false);
        check(list_.begin_query({query_heap_id(heap), u(type), index}));
    }

    void STDMETHODCALLTYPE EndQuery(ID3D12QueryHeap* heap, D3D12_QUERY_TYPE type, UINT index) override {
        if (!query_allowed(type)) return check(false);
        check(list_.end_query({query_heap_id(heap), u(type), index}));
    }

    void STDMETHODCALLTYPE ResolveQueryData(ID3D12QueryHeap* heap, D3D12_QUERY_TYPE type, UINT first, UINT count,
                                            ID3D12Resource* dst, UINT64 offset) override {
        if (!query_allowed(type)) return check(false);
        check(list_.resolve_queries({query_heap_id(heap), u(type), first, count, resource_id(dst), offset}));
    }

    // GCL8. Each draw applies the two faces with vkCmdSetStencilReference(VK_STENCIL_FACE_FRONT_BIT / BACK_BIT).
    void STDMETHODCALLTYPE OMSetFrontAndBackStencilRef(UINT front, UINT back) override {
        d3d12_trace::record("ID3D12GraphicsCommandList8::OMSetFrontAndBackStencilRef");
        if (list_.closed()) return check(false);
        if (defer([=](GraphicsCommandList& l) {
                l.front_stencil_ref_ = front;
                l.back_stencil_ref_ = back;
            }))
            return;
        front_stencil_ref_ = front;
        back_stencil_ref_ = back;
    }

    // Debug markers, recorded in order with the other commands and replayed as VK_EXT_debug_utils labels. The trace
    // names the call only, never the label.
    void STDMETHODCALLTYPE SetMarker(UINT metadata, const void* data, UINT size) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::SetMarker");
        check(list_.marker(pl6::DebugMarker::Kind::set, event_label(metadata, data, size)));
    }
    void STDMETHODCALLTYPE BeginEvent(UINT metadata, const void* data, UINT size) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::BeginEvent");
        check(list_.marker(pl6::DebugMarker::Kind::begin, event_label(metadata, data, size)));
    }
    void STDMETHODCALLTYPE EndEvent() override {
        d3d12_trace::record("ID3D12GraphicsCommandList::EndEvent");
        check(list_.marker(pl6::DebugMarker::Kind::end));
    }

    void STDMETHODCALLTYPE ExecuteIndirect(ID3D12CommandSignature* signature, UINT max_command_count,
                                           ID3D12Resource* argument_buffer, UINT64 argument_buffer_offset,
                                           ID3D12Resource* count_buffer, UINT64 count_buffer_offset) override {
        const pl6::frame_times::SplitScope pl6_api{pl6::frame_times::kRecordApi,
                                                       pl6::frame_times::kRecordApiPresent};  // PROJECTL6_COST_SPLIT
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        const MirrorAfterScope mirror_scope{this};  // PROJECTL6_VRAM_MIRROR: after the capture's after copy
        const CaptureAfterScope capture_scope{this};  // PROJECTL6_CS_CAPTURE_AFTER: after the dispatch is recorded
        pl6::IndirectKind kind = pl6::IndirectKind::draw;
        UINT stride = 0;
        if (!command_signature_info(signature, kind, stride) || !argument_buffer)
            return check(false);
        const auto arg_desc = argument_buffer->GetDesc();
        if (arg_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || argument_buffer_offset % 4 != 0)
            return check(false);
        if (count_buffer) {
            const auto count_desc = count_buffer->GetDesc();
            if (count_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || count_buffer_offset % 4 != 0 ||
                count_desc.Width < sizeof(UINT) || count_buffer_offset > count_desc.Width - sizeof(UINT))
                return check(false);
        } else if (count_buffer_offset != 0) {
            return check(false);
        }
        if (max_command_count) {
            const UINT64 record_size =
                kind == pl6::IndirectKind::draw ? sizeof(D3D12_DRAW_ARGUMENTS)
                : kind == pl6::IndirectKind::draw_indexed ? sizeof(D3D12_DRAW_INDEXED_ARGUMENTS)
                : kind == pl6::IndirectKind::dispatch ? sizeof(D3D12_DISPATCH_ARGUMENTS)
                : kind == pl6::IndirectKind::dispatch_mesh ? sizeof(D3D12_DISPATCH_MESH_ARGUMENTS)
                : 0;
            if (!record_size || stride < record_size || stride % 4 != 0)
                return check(false);
            const UINT64 required = UINT64(max_command_count - 1) * stride + record_size;
            if (argument_buffer_offset > arg_desc.Width || arg_desc.Width - argument_buffer_offset < required)
                return check(false);
        }
        // Each dispatch record is one vkCmdDispatchIndirect in the replay: an absurd maximum (a garbage argument from a
        // console path not mapped right) would record millions of them. Clamped, loudly.
        constexpr UINT kMaxIndirectRecords = 1u << 16;
        if (max_command_count > kMaxIndirectRecords) {
            static std::atomic<int> warned{0};
            if (warned.fetch_add(1, std::memory_order_relaxed) < 16)
                std::fprintf(stderr, "[rt] d3d12: ExecuteIndirect MaxCommandCount %u is absurd; clamped to %u (kind %d "
                             "stride %u)\n", max_command_count, kMaxIndirectRecords, int(kind), stride);
            max_command_count = kMaxIndirectRecords;
        }
        {
            // ExecuteIndirect is rare in this title (its first call came right before a device loss): the first 32
            // are logged with the argument records as the CPU sees them at record time (stale when a GPU pass
            // writes them later, which the log line cannot tell).
            static std::atomic<int> shown{0};
            if (shown.fetch_add(1, std::memory_order_relaxed) < 32) {
                static const char* kinds[] = {"draw", "draw_indexed", "dispatch", "dispatch_mesh"};
                const D3D12_GPU_VIRTUAL_ADDRESS va = argument_buffer->GetGPUVirtualAddress() + argument_buffer_offset;
                char words[160] = "unreadable";
                MEMORY_BASIC_INFORMATION mbi{};
                const auto* at = reinterpret_cast<const std::uint32_t*>(va);
                if (va && VirtualQuery(at, &mbi, sizeof mbi) && mbi.State == MEM_COMMIT &&
                    (mbi.Protect & (PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ |
                                    PAGE_EXECUTE_READWRITE)) &&
                    !(mbi.Protect & PAGE_GUARD) &&
                    reinterpret_cast<std::uintptr_t>(at) + 20 <=
                        reinterpret_cast<std::uintptr_t>(mbi.BaseAddress) + mbi.RegionSize)
                    std::snprintf(words, sizeof words, "%u %u %u %u %u", at[0], at[1], at[2], at[3], at[4]);
                std::fprintf(stderr, "[rt] d3d12: ExecuteIndirect #%d: %s stride %u max %u, arguments VA 0x%llx "
                             "(+0x%llx) first words [%s], count buffer %s+0x%llx, pipeline %s\n",
                             shown.load(std::memory_order_relaxed), int(kind) < 4 ? kinds[int(kind)] : "?", stride,
                             max_command_count, static_cast<unsigned long long>(va),
                             static_cast<unsigned long long>(argument_buffer_offset), words,
                             count_buffer ? "yes" : "none", static_cast<unsigned long long>(count_buffer_offset),
                             kind == pl6::IndirectKind::dispatch ? (compute_pipeline_ ? "bound" : "none") : "-");
            }
        }
        pl6::ExecuteIndirect cmd{};
        cmd.kind = kind;
        cmd.stride = stride;
        cmd.console_type = pl6::console_signature_type(signature);
        cmd.argument_va = argument_buffer->GetGPUVirtualAddress() + argument_buffer_offset;
        cmd.max_count = max_command_count;
        cmd.argument_buffer = resource_id(argument_buffer);
        cmd.argument_offset = argument_buffer_offset;
        cmd.count_buffer = count_buffer ? resource_id(count_buffer) : 0;
        cmd.count_offset = count_buffer ? count_buffer_offset : 0;
        if (kind == pl6::IndirectKind::dispatch && max_command_count) {  // the pipeline and root arguments a Dispatch would record
            if (!compute_pipeline_ || !compute_.layout) return check(false);
            if (skip_unfit_compute()) return;
            if (bvh_dispatch(0, 0, 0, true)) return;
            import_compute_tables();
            cmd.pipeline = compute_pipeline_;
            cmd.user_data = compute_.data;
            if (cmd.console_type) note_args_writers(cmd.argument_va, cmd.user_data);
            note_recent_dispatch();
            mirror_before();
            capture_before(0, 0, 0, argument_buffer->GetGPUVirtualAddress() + argument_buffer_offset,
                           std::uint64_t(stride) * max_command_count);
            note_hang_inputs(3, 0, 0, 0, argument_buffer->GetGPUVirtualAddress() + argument_buffer_offset);
            // PROJECTL6_CS_GUARD_COPY=1: lib_cs_03146's single record goes through the GPU guard (cs_guard.comp kind 3),
            // which copies the title's group counts into a slot, or 0 groups when a block copy would not end in the
            // heap buffer, and the dispatch runs from that slot.
            CsGuardSlot slot;
            if (console_pipeline_loop_kind(compute_pipeline_) == 3 && max_command_count == 1 && !count_buffer &&
                console_cs_guard_slot(slot)) {
                const std::uint64_t args_va = argument_buffer->GetGPUVirtualAddress() + argument_buffer_offset;
                auto data = compute_.data;
                data[24] = std::uint32_t(args_va);
                data[25] = std::uint32_t(args_va >> 32);
                data[26] = 0;
                data[27] = 3;
                data[28] = std::uint32_t(slot.slot_address);
                data[29] = std::uint32_t(slot.slot_address >> 32);
                data[30] = std::uint32_t(slot.counter_address);
                data[31] = std::uint32_t(slot.counter_address >> 32);
                const pl6::GlobalBarrier before{
                    pl6::d3d12_sync::all, pl6::d3d12_sync::compute_shading, pl6::d3d12_access::unordered_access,
                    pl6::d3d12_access::unordered_access};
                bool ok = list_.barrier(before);
                ok = ok && list_.dispatch({slot.pipeline, data, 1, 1, 1});
                ok = ok && list_.barrier(pl6::GlobalBarrier{
                               pl6::d3d12_sync::compute_shading,
                               pl6::d3d12_sync::execute_indirect | pl6::d3d12_sync::compute_shading,
                               pl6::d3d12_access::unordered_access,
                               pl6::d3d12_access::indirect_argument | pl6::d3d12_access::unordered_access});
                cmd.stride = 12;
                cmd.argument_buffer = slot.args;
                cmd.argument_offset = slot.offset;
                static std::atomic<unsigned> guarded{0};
                const unsigned n = guarded.fetch_add(1, std::memory_order_relaxed) + 1;
                if (n <= 8 || (n & (n - 1)) == 0)
                    std::fprintf(stderr, "[rt] d3d12: CS guard: lib_cs_03146 ExecuteIndirect #%u guarded on the GPU "
                                 "(arguments VA 0x%llx)\n", n, static_cast<unsigned long long>(args_va));
                check(ok && list_.execute_indirect(cmd));
                return;
            }
        } else if (max_command_count) {
            // An indirect draw is a draw: the graphics state in effect (pipeline, root arguments, render targets,
            // vertex and index buffers, viewport) is captured as record_draw captures it, and the replay runs the
            // records inside that draw's rendering scope. Recorded as a bare ExecuteIndirect it ran with whatever the
            // command buffer had bound, outside any rendering scope and without push constants (run 49: the device
            // was lost on a GPU write to address 0 in such a draw).
            if (!graphics_pipeline_ || !graphics_.layout) {
                static std::atomic<unsigned> dropped{0};
                const unsigned n = dropped.fetch_add(1, std::memory_order_relaxed) + 1;
                if (n <= 8 || (n & (n - 1)) == 0)
                    std::fprintf(stderr, "[rt] d3d12: ExecuteIndirect %s with no graphics pipeline bound: dropped "
                                 "(#%u)\n", kind == pl6::IndirectKind::dispatch_mesh ? "dispatch_mesh" : "draw", n);
                return;
            }
            // The console's base-vertex and first-instance SGPRs (s2, s3) are in the GPU's argument records, which
            // the CPU cannot read when recording: they are 0 here (logged once).
            static std::atomic<bool> noted{false};
            if (console_graphics_layout() && !noted.exchange(true))
                std::fprintf(stderr, "[rt] d3d12: ExecuteIndirect draws run as draws of the bound pipeline; their s2/s3 "
                                     "(base vertex, first instance) are 0\n");
            note_args_writers(cmd.argument_va, graphics_.data,
                              kind == pl6::IndirectKind::dispatch_mesh ? "dispatch_mesh"
                              : kind == pl6::IndirectKind::draw_indexed ? "draw_indexed"
                                                                             : "draw");
            record_draw(kind == pl6::IndirectKind::draw_indexed, 1, 1, 0, 0, 0,
                        std::make_shared<const pl6::ExecuteIndirect>(cmd),
                        kind == pl6::IndirectKind::dispatch_mesh);
            return;
        }
        check(list_.execute_indirect(cmd));
    }

    void STDMETHODCALLTYPE BuildRaytracingAccelerationStructure(
        const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC* desc, UINT postbuild_count,
        const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC* postbuild) override {
        pl6::replay_as.build_calls.fetch_add(1, std::memory_order_relaxed);  // PROJECTL6_AS
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE || !desc) return check(false);
        if (postbuild_count && !postbuild) return check(false);
        for (UINT i = 0; i < postbuild_count; ++i) {
            if (!valid_postbuild_info_type(postbuild[i].InfoType)) return check(false);
        }
        const auto& in = desc->Inputs;
        if (in.Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL &&
            in.Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL)
            return check(false);
        if (in.DescsLayout != D3D12_ELEMENTS_LAYOUT_ARRAY &&
            in.DescsLayout != D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS)
            return check(false);
        pl6::BuildAccelerationStructure cmd{};
        cmd.is_tlas = (in.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL);
        cmd.update = (in.Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE) != 0;
        if (in.Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE)
            cmd.build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        if (in.Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION)
            cmd.build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
        if (in.Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE)
            cmd.build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        if (in.Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD)
            cmd.build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
        if (in.Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY)
            cmd.build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR;   // XDXR: BOX16 nodes (BLAS)
        cmd.dst_va = desc->DestAccelerationStructureData;
        cmd.src_va = desc->SourceAccelerationStructureData;
        cmd.scratch_va = desc->ScratchAccelerationStructureData;
        if (cmd.is_tlas) {
            cmd.instances_va = in.InstanceDescs;
            cmd.instance_count = in.NumDescs;
            cmd.instance_pointers = in.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS;
        } else {
            for (UINT i = 0; i < in.NumDescs; ++i) {
                const D3D12_RAYTRACING_GEOMETRY_DESC* gd =
                    (in.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS)
                        ? (in.ppGeometryDescs ? in.ppGeometryDescs[i] : nullptr)
                        : (in.pGeometryDescs ? &in.pGeometryDescs[i] : nullptr);
                if (!gd || gd->Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES) return check(false);
                pl6::RtTriangleGeometry t{};
                t.vertex_va = gd->Triangles.VertexBuffer.StartAddress;
                t.vertex_count = gd->Triangles.VertexCount;
                t.vertex_stride = static_cast<std::uint32_t>(gd->Triangles.VertexBuffer.StrideInBytes);
                // The vertex formats D3D12 allows for BLAS builds; any other stays VK_FORMAT_UNDEFINED and the
                // build is refused at replay instead of reading the wrong layout.
                switch (gd->Triangles.VertexFormat) {
                case DXGI_FORMAT_R32G32B32_FLOAT: t.vertex_format = VK_FORMAT_R32G32B32_SFLOAT; break;
                case DXGI_FORMAT_R32G32_FLOAT: t.vertex_format = VK_FORMAT_R32G32_SFLOAT; break;
                case DXGI_FORMAT_R16G16B16A16_FLOAT: t.vertex_format = VK_FORMAT_R16G16B16A16_SFLOAT; break;
                case DXGI_FORMAT_R16G16_FLOAT: t.vertex_format = VK_FORMAT_R16G16_SFLOAT; break;
                case DXGI_FORMAT_R16G16B16A16_SNORM: t.vertex_format = VK_FORMAT_R16G16B16A16_SNORM; break;
                case DXGI_FORMAT_R16G16_SNORM: t.vertex_format = VK_FORMAT_R16G16_SNORM; break;
                default: t.vertex_format = VK_FORMAT_UNDEFINED; break;
                }
                t.index_va = gd->Triangles.IndexBuffer;
                t.index_count = gd->Triangles.IndexCount;
                if (gd->Triangles.IndexFormat == DXGI_FORMAT_R16_UINT)
                    t.index_type = 1;
                else if (gd->Triangles.IndexFormat == DXGI_FORMAT_R32_UINT)
                    t.index_type = 2;
                t.transform_va = gd->Triangles.Transform3x4;
                t.opaque = (gd->Flags & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE) != 0;
                t.flags = static_cast<std::uint32_t>(gd->Flags);
                cmd.triangles.push_back(t);
            }
        }
        const std::uint64_t built = cmd.dst_va;
        const bool recorded = list_.build_acceleration_structure(std::move(cmd));
        check(recorded);
        if (!recorded) return;
        // The postbuild values of the structure just built, after it (D3D12 orders them after the build).
        for (UINT i = 0; postbuild && i < postbuild_count; ++i) {
            pl6::AccelerationStructurePostbuild info{};
            info.dest_va = postbuild[i].DestBuffer;
            info.type = static_cast<std::uint32_t>(postbuild[i].InfoType);
            info.sources = {built};
            const bool ok = list_.acceleration_structure_postbuild(std::move(info));
            check(ok);
            if (!ok) return;
        }
    }

    void STDMETHODCALLTYPE EmitRaytracingAccelerationStructurePostbuildInfo(
        const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC* desc, UINT count,
        const D3D12_GPU_VIRTUAL_ADDRESS* sources) override {
        pl6::replay_as.postbuild_calls.fetch_add(1, std::memory_order_relaxed);  // PROJECTL6_AS
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE || !desc || !count || !sources) return check(false);
        if (!valid_postbuild_info_type(desc->InfoType)) return check(false);
        pl6::AccelerationStructurePostbuild info{};
        info.dest_va = desc->DestBuffer;
        info.type = static_cast<std::uint32_t>(desc->InfoType);
        info.sources.assign(sources, sources + count);
        check(list_.acceleration_structure_postbuild(std::move(info)));
    }

    void STDMETHODCALLTYPE CopyRaytracingAccelerationStructure(D3D12_GPU_VIRTUAL_ADDRESS dest,
                                                               D3D12_GPU_VIRTUAL_ADDRESS source,
                                                               D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE mode) override {
        pl6::replay_as.copy_calls.fetch_add(1, std::memory_order_relaxed);  // PROJECTL6_AS
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        if (!valid_copy_mode(mode)) return check(false);
        check(list_.copy_acceleration_structure({dest, source, static_cast<std::uint32_t>(mode)}));
    }

    // PROJECTL6_UPSCALE_STANDIN: the stand-in's pass in place of the title's FidelityFX upscale dispatch (ffx_hook.h).
    // 0 recorded, 2 a bundle, 3 closed, 4 the pass is invalid (record_upscale_blit).
    int upscale_blit(const pl6::UpscaleBlit& blit) {
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return 2;
        if (list_.closed()) return 3;
        return list_.upscale_blit(blit) ? 0 : 4;
    }

    static GraphicsCommandList* from(IUnknown* object) { return Child::from<GraphicsCommandList>(object); }

private:
    static bool valid_postbuild_info_type(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE type) {
        switch (type) {
        case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE:
        case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TOOLS_VISUALIZATION:
        case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION:
        case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_CURRENT_SIZE:
            return true;
        default:
            return false;
        }
    }

    static bool valid_copy_mode(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE mode) {
        switch (mode) {
        case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE:
        case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT:
        case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_VISUALIZATION_DECODE_FOR_TOOLS:
        case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_SERIALIZE:
        case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_DESERIALIZE:
            return true;
        default:
            return false;
        }
    }
    template<class E>
    static std::uint32_t u(E value) {
        return static_cast<std::uint32_t>(value);
    }

    static pl6::CopyLocation location(const D3D12_TEXTURE_COPY_LOCATION& l) {
        if (l.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT) {
            const auto& f = l.PlacedFootprint;
            return {resource_id(l.pResource), true, 0, f.Offset, f.Footprint.Width, f.Footprint.Height,
                    f.Footprint.Depth, f.Footprint.RowPitch};
        }
        return {resource_id(l.pResource), false, l.SubresourceIndex, 0, 0, 0, 0, 0};
    }

    static std::vector<pl6::Rect> to_rects(UINT count, const D3D12_RECT* rects) {
        std::vector<pl6::Rect> out;
        for (UINT i = 0; rects && i < count; ++i)
            out.push_back({rects[i].left, rects[i].top, rects[i].right, rects[i].bottom});
        return out;
    }

    void check(bool ok) {
        if (!ok) invalid_ = true;
    }

    void stop_recording() {
        if (!allocator_) return;
        if (allocator_->recording() == this) allocator_->set_recording(nullptr);
        allocator_->Release();
        allocator_ = nullptr;
    }

    void atomic_copy(std::uint32_t bytes, ID3D12Resource* dst, UINT64 dst_offset, ID3D12Resource* src,
                     UINT64 src_offset, UINT count, ID3D12Resource* const* resources,
                     const D3D12_SUBRESOURCE_RANGE_UINT64* ranges) {
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE || (count && (!resources || !ranges))) return check(false);
        pl6::AtomicCopyBuffer copy{resource_id(dst), dst_offset, resource_id(src), src_offset, bytes, {}};
        for (UINT i = 0; i < count; ++i)
            copy.dependencies.push_back(
                {resource_id(resources[i]), ranges[i].Subresource, ranges[i].Range.Begin, ranges[i].Range.End});
        check(list_.atomic_copy(copy));
    }

    void clear_unordered_access(D3D12_CPU_DESCRIPTOR_HANDLE view, ID3D12Resource* resource, bool is_float,
                                const std::array<std::uint32_t, 4>& values, UINT count, const D3D12_RECT* rects) {
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);  // no clear is allowed in a bundle
        pl6::UavView target{};
        if (!view.ptr || !resource || !unordered_access_view(view, resource, target)) return check(false);
        pl6::texture_wb::note_write(resource_id(resource), pl6::texture_wb::kClearUav);  // PROJECTL6_TEXTURE_WB_DIAG
        check(list_.clear_unordered_access(target, is_float, values, to_rects(count, rects)));
    }

    // The Vulkan format a descriptor's FORMAT and DST_SEL name: a UAV has no component mapping of its own, so its
    // DST_SEL is the one its format reads R, G, B, A with (gfx10::format_swizzle), which tells B8G8R8A8 from
    // R8G8B8A8. VK_FORMAT_UNDEFINED: not a format the table has.
    static VkFormat descriptor_format(std::uint32_t code, const pl6::gfx10::Swizzle& swizzle) {
        for (const auto& row : pl6::gfx10::format_table)
            if (row.gfx10 == code && row.channels == swizzle) return row.vulkan;
        return pl6::gfx10::vulkan_format(code);
    }

    // A V#: stride 0 and no format is a raw buffer of NUM_RECORDS bytes, a stride without a format a structured one
    // of NUM_RECORDS records, and a format a typed one of NUM_RECORDS elements. Its address is a GPU VA, so the
    // view starts at that minus the resource's own.
    static bool unordered_access_view(D3D12_CPU_DESCRIPTOR_HANDLE handle, ID3D12Resource* resource,
                                      pl6::UavView& out) {
        namespace g = pl6::gfx10;
        g::ImageWords words{};
        std::memcpy(words.data(), reinterpret_cast<const void*>(handle.ptr), sizeof(words));
        out.resource = resource_id(resource);
        if (g::is_image(words)) {
            g::Image image{};
            if (!g::decode(words, image)) return false;
            const bool volume = image.type == g::ImageType::image_3d;
            out.buffer = false;
            out.format = std::uint32_t(descriptor_format(image.format, image.swizzle));
            out.mip = image.first_mip;
            out.first_layer = volume ? 0 : image.first_layer;  // a 3D view clears every slice of its mip
            out.layer_count = volume ? 1 : image.layer_count;
            return out.format != VK_FORMAT_UNDEFINED;
        }
        g::BufferWords buffer_words{};
        std::memcpy(buffer_words.data(), words.data(), sizeof(buffer_words));
        g::Buffer buffer{};
        if (!g::decode(buffer_words, buffer)) return false;
        const UINT64 base = resource->GetGPUVirtualAddress();
        if (buffer.address < base) return false;
        out.buffer = true;
        out.offset = buffer.address - base;
        if (buffer.format) {
            const VkFormat format = descriptor_format(buffer.format, buffer.swizzle);
            const auto* layout = pl6::uav_clear::layout(format);
            if (!layout) return false;  // not a typed-UAV format
            out.format = std::uint32_t(format);
            out.element_size = layout->bytes;
            out.size = std::uint64_t(buffer.num_records) * layout->bytes;
        } else if (buffer.stride) {
            out.element_size = buffer.stride;
            out.size = std::uint64_t(buffer.num_records) * buffer.stride;
        } else {
            out.element_size = 4;
            out.size = buffer.num_records;
        }
        return true;
    }

    struct RootState {
        const RootArgumentLayout* layout = nullptr;
        std::array<std::uint32_t, rt::rootsig::kMaxUserSgprs> data{};
        // PROJECTL6_COMPUTE_SPILL: the compute spill array (layout->compute_spill_dwords of it), copied to GPU memory
        // at the next dispatch after a change (flush_compute_spill), its address in s[0:1].
        std::array<std::uint32_t, 64> spill{};
        bool spill_dirty = true;
        std::uint64_t spill_va = 0;
        // PROJECTL6_HEAP_BASES: the first user SGPR after the bound signature's root arguments (heap_slot); 0: none.
        std::uint32_t heap_at = 0;
    };

    // D3D12 leaves root arguments undefined after a root-signature change; they start at zero here. Setting the
    // signature that is already bound changes nothing: "existing root signature bindings do not become stale"
    // (D3D12, "Using a Root Signature"), and engines rebind routinely.
    void bind_root(RootState& state, ID3D12RootSignature* signature) {
        if (defer([=, compute = &state == &compute_](GraphicsCommandList& l) {
                l.bind_root(compute ? l.compute_ : l.graphics_, signature);
            }))
            return hold(signature);  // the bundle keeps it for as long as it can be executed
        const RootArgumentLayout* layout = root_signature_layout(signature);
        if (layout && layout == state.layout) return;
        hold(signature);  // state.layout points into it
        state.layout = layout;
        state.data = {};
        state.spill = {};
        state.spill_dirty = true;
        state.spill_va = 0;
        state.heap_at = heap_slot(state);
        apply_heaps(state);
        if (signature && !state.layout) stub("ID3D12GraphicsCommandList::Set*RootSignature(foreign root signature)");
        // CreateRootSignature accepted it for the other bind point only (its log line says why).
        if (layout && !(is_compute(state) ? layout->compute_ok : layout->graphics_ok)) {
            stub(is_compute(state) ? "SetComputeRootSignature(signature that does not fit the compute layout)"
                                   : "SetGraphicsRootSignature(signature that does not fit the graphics layout)");
            check(false);
        }
    }

    bool is_compute(const RootState& state) const { return &state == &compute_; }

    // PROJECTL6_HEAP_BASES (default on; =0 leaves both SGPRs 0 as before).
    static bool heap_bases_on() {
        static const bool on = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_HEAP_BASES", v, sizeof v) && v[0] == '0');
        }();
        return on;
    }

    // The SGPR after the last user-data dword the bound signature places (graphics from s8 in the console layout,
    // compute from s4): the shaders take the CBV_SRV_UAV heap's VA there and the sampler heap's in the next (H,
    // agents\H_mesh.md; index census: 5347 ps with both heap flags read s15/s16 after 7 root dwords, 696 cs s10/s11
    // after 6). 0 when there is none: no layout, the non-console graphics layout, or no room below s31. A compute
    // signature with spilled dwords places its in-register ones only; what the console does then is not known.
    std::uint32_t heap_slot(const RootState& state) const {
        if (!state.layout) return 0;
        const bool compute = is_compute(state);
        if (!compute && !console_graphics_layout()) return 0;
        const std::uint32_t base = rt::rootsig::stage_base(compute ? rt::rootsig::Stage::Compute
                                                                   : rt::rootsig::Stage::Vertex);
        std::uint32_t end = base;
        for (const RootArgumentLayout::Parameter& p : state.layout->parameters) {
            const std::uint32_t at = first_dword(state, p);
            if (at == rt::rootsig::kNoSgpr || at >= rt::rootsig::kMaxUserSgprs) continue;
            const std::uint32_t dwords = p.type == rt::rootsig::ParamType::Constants  ? p.constant_count
                                         : p.type == rt::rootsig::ParamType::Descriptor ? 2u
                                                                                        : 1u;
            end = std::max(end, at + dwords);
        }
        constexpr std::uint32_t limit = rt::rootsig::kMaxUserSgprs;
        // Once per bind point and span: what was chosen.
        static std::mutex mutex;
        static std::set<std::pair<bool, std::uint32_t>> logged;
        bool fresh = false;
        {
            std::lock_guard lock(mutex);
            fresh = logged.insert({compute, end - base}).second;
        }
        if (fresh)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_HEAP_BASES: %s signature of %u root dwords from s%u%s: CBV_SRV_UAV "
                         "heap VA -> s%u, sampler heap VA -> s%u%s%s\n", compute ? "compute" : "graphics", end - base,
                         base, compute && state.layout->compute_spill_dwords ? " (+ spilled dwords)" : "", end, end + 1,
                         compute ? "" : " (a mesh stage reads them at s+8)",
                         end + 1 >= limit ? " -- NOT written: past the user SGPRs" : "");
        return end + 1 < limit ? end : 0;
    }

    void apply_heaps(RootState& state) {
        if (!heap_bases_on() || !state.heap_at) return;
        state.data[state.heap_at] = heap_bases_[0];
        state.data[state.heap_at + 1] = heap_bases_[1];
    }

    // Once per pipeline (PROJECTL6_HEAP_BASES): does each program with a heap flag read its heap SGPRs where they were
    // written (index user_sgpr_reads)? Mismatches are logged (the first 32, then at powers of two), matches counted.
    void check_heap_abi(std::uintptr_t pipeline, const RootState& state, bool compute) {
        if (!heap_bases_on() || !pipeline) return;
        std::uintptr_t& last = compute ? heap_checked_compute_ : heap_checked_graphics_;
        if (last == pipeline) return;
        last = pipeline;
        static std::mutex mutex;
        static std::unordered_set<std::uintptr_t> checked;
        {
            std::lock_guard lock(mutex);
            if (checked.size() > 200000) checked.clear();
            if (!checked.insert(pipeline).second) return;
        }
        const ConsolePipelineAbi abi = console_pipeline_abi(pipeline);
        if (!abi.known) return;
        static std::atomic<unsigned> good{0}, bad{0};
        for (int k = 0; k < 2; ++k) {
            if (!abi.resource_heap[k] && !abi.sampler_heap[k]) continue;
            const std::uint32_t at = state.heap_at ? state.heap_at + (k == 0 && abi.mesh ? 8u : 0u) : 0u;
            const std::uint64_t m = abi.sgprs[k];
            const auto reads = [&](std::uint32_t g) { return g < 64 && ((m >> g) & 1); };
            const bool ok = at && (!abi.resource_heap[k] || reads(at)) && (!abi.sampler_heap[k] || reads(at + 1));
            if (ok) {
                const unsigned n = good.fetch_add(1, std::memory_order_relaxed) + 1;
                if ((n & (n - 1)) == 0)
                    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_HEAP_BASES: %u programs read their heap VAs where they "
                                 "are written (%u not)\n", n, bad.load(std::memory_order_relaxed));
                continue;
            }
            const unsigned n = bad.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n > 32 && (n & (n - 1)) != 0) continue;
            std::string read;
            for (std::uint32_t g = 0; g < 64; ++g)
                if ((m >> g) & 1) read += " s" + std::to_string(g);
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_HEAP_BASES: MISMATCH #%u %s (%s heap%s%s): written at s%u/s%u, "
                         "the program reads%s\n", n, abi.names[k].c_str(), compute ? "compute" : k ? "pixel" : abi.mesh ? "mesh" : "vertex",
                         abi.resource_heap[k] ? " resource" : "", abi.sampler_heap[k] ? " sampler" : "", at, at + 1,
                         read.empty() ? " nothing" : read.c_str());
        }
    }

    // Diagnostics for mesh draws, at record time. Returns true when the draw is dropped.
    //   PROJECTL6_MESH_SKIP=<name part>[,...]: drops the draws of the mesh pipelines whose names contain one (counted
    //   per name part, logged at powers of two).
    //   PROJECTL6_MESH_GROUP_CAP=<n> (default off): an indirect mesh draw runs as a direct one of n x 1 x 1 groups
    //   instead of its records (whatever they hold, even 0): tells "hangs with any real meshlet" (n = 1) from
    //   "hangs with a huge count". Its record is not read.
    //   PROJECTL6_MS_CAPTURE (pre mode): the draw's inputs are written before it is issued (with PROJECTL6_MS_CAPTURE_SKIP=1 the
    //   draws of a captured pipeline are dropped, the captured one too).
    //   PROJECTL6_MESH_SKIP_FILE (frame_dump::mesh_skip_file_refresh): PROJECTL6_MESH_SKIP from a file, reloaded at run time.
    //   PROJECTL6_MESH_GROUP_BUDGET=<n> (default 0: off): a DIRECT mesh draw (DispatchMesh) of more than n groups
    //   (x*y*z) runs only its first n (x cut first, then y, then z): a diagnostic that drops geometry. A real slice
    //   (the rest as further draws, or further submits) is not possible: the mesh program's group id starts at 0 in
    //   each vkCmdDrawMeshTasks and the translated shaders take no base offset. Indirect mesh draws are not touched:
    //   their counts are written by the GPU (PROJECTL6_MESH_GROUP_CAP replaces them, unread).
    bool mesh_draw_filter(pl6::Draw& draw) {
        static const std::vector<std::string> skip = frame_dump::name_list("PROJECTL6_MESH_SKIP", "0");
        static const std::uint64_t cap = frame_dump::env_u64("PROJECTL6_MESH_GROUP_CAP", 0);
        static const bool capture = !frame_dump::name_list("PROJECTL6_MS_CAPTURE", "0").empty();
        static const std::uint64_t group_budget = frame_dump::env_u64("PROJECTL6_MESH_GROUP_BUDGET", 0);
        const bool skip_file = frame_dump::mesh_skip_file_refresh();
        if (group_budget && !draw.indirect) {
            const std::uint64_t groups = std::uint64_t(draw.count) * draw.instances * draw.first;
            if (groups > group_budget) {
                std::uint64_t x = draw.count, y = draw.instances, z = draw.first;
                while (x * y * z > group_budget && x > 1) x = (std::max<std::uint64_t>)(1, group_budget / (y * z));
                while (x * y * z > group_budget && y > 1) y = (std::max<std::uint64_t>)(1, group_budget / (x * z));
                while (x * y * z > group_budget && z > 1) z = (std::max<std::uint64_t>)(1, group_budget / (x * y));
                static std::atomic<unsigned long long> cut{0};
                const unsigned long long n = cut.fetch_add(1, std::memory_order_relaxed) + 1;
                if ((n & (n - 1)) == 0)
                    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_MESH_GROUP_BUDGET: %llu direct mesh draws cut to %llu groups "
                                 "(last %u x %u x %u -> %llu x %llu x %llu)\n", n,
                                 static_cast<unsigned long long>(group_budget), draw.count, draw.instances, draw.first,
                                 static_cast<unsigned long long>(x), static_cast<unsigned long long>(y),
                                 static_cast<unsigned long long>(z));
                draw.count = std::uint32_t(x);
                draw.instances = std::uint32_t(y);
                draw.first = std::uint32_t(z);
            }
        }
        if (skip.empty() && !cap && !capture && !skip_file) return false;
        const std::string info = console_pipeline_info(draw.pipeline);
        if (skip_file && frame_dump::mesh_skip_file_drops(info)) return true;
        for (std::size_t i = 0; i < skip.size() && i < 16; ++i) {
            if (info.find(skip[i]) == std::string::npos) continue;
            static std::atomic<unsigned long long> skipped[16];
            const unsigned long long n = skipped[i].fetch_add(1, std::memory_order_relaxed) + 1;
            if ((n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_MESH_SKIP: %llu draws of *%s* dropped (%s)\n", n,
                             skip[i].c_str(), info.c_str());
            return true;
        }
        if (capture && frame_dump::ms_capture_record(draw, info, this)) return true;  // PROJECTL6_MS_CAPTURE_SKIP
        if (cap && draw.indirect) {
            static std::atomic<unsigned long long> capped{0};
            const unsigned long long n = capped.fetch_add(1, std::memory_order_relaxed) + 1;
            if ((n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_MESH_GROUP_CAP: %llu indirect mesh draws run as direct "
                             "draws of %llu x 1 x 1 groups\n", n, static_cast<unsigned long long>(cap));
            draw.indirect.reset();
            draw.count = std::uint32_t(std::min<std::uint64_t>(cap, 65535));
            draw.instances = 1;
            draw.first = 1;
        }
        return false;
    }

    // PROJECTL6_MESH_ROOT_BASE (default on; =0 keeps the vertex layout only): a mesh program takes its root arguments
    // from s16 (rt::rootsig::stage_base(Stage::Mesh); all 7498 libgfx ms entries read their user SGPRs from s16 up),
    // the pixel program of the same pipeline from s8. Both read one push block, so for a mesh draw the arguments,
    // laid out from s8 for the pixel stage, are copied to s16 + k as well. A signature wider than 8 dwords overlaps:
    // the pixel stage's s16 and up are then the mesh copy (logged once with the span). Visibility is not modelled
    // (every parameter in every stage), as for vertex and pixel.
    void mesh_root_base(std::array<std::uint32_t, 32>& data) {
        static const bool on = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_MESH_ROOT_BASE", v, sizeof v) && v[0] == '0');
        }();
        if (!on || !graphics_.layout) return;
        // A mesh module built with mesh_user_data_shift 8 (translator 929b8962c) reads SGPR 16 + k from push dword
        // 8 + k: the pixel layout serves it as it is, heap VAs included, and the copy would only overwrite the pixel
        // stage's s16 and up (its sampler heap, the prim mask).
        if (graphics_pipeline_ != shift_pipeline_) {
            shift_pipeline_ = graphics_pipeline_;
            const ConsolePipelineAbi abi = console_pipeline_abi(graphics_pipeline_);
            shift_ = abi.mesh && abi.mesh_user_data_shift == 8;
        }
        if (shift_) {
            static std::atomic<unsigned long long> skipped{0};
            const unsigned long long n = skipped.fetch_add(1, std::memory_order_relaxed) + 1;
            if ((n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_MESH_ROOT_BASE: %llu mesh draws of modules with "
                             "mesh_user_data_shift 8: no s8 -> s16 copy\n", n);
            return;
        }
        constexpr std::uint32_t from = rt::rootsig::stage_base(rt::rootsig::Stage::Vertex);
        constexpr std::uint32_t to = rt::rootsig::stage_base(rt::rootsig::Stage::Mesh);
        std::uint32_t end = from;  // one past the last dword the s8 layout places
        for (const RootArgumentLayout::Parameter& p : graphics_.layout->parameters) {
            if (p.console_offset == rt::rootsig::kNoSgpr) continue;
            const std::uint32_t dwords = p.type == rt::rootsig::ParamType::Constants ? p.constant_count
                                         : p.type == rt::rootsig::ParamType::Descriptor ? 2u
                                                                                        : 1u;
            end = std::max(end, p.console_offset + dwords);
        }
        const std::uint32_t span = end - from;
        static std::atomic<bool> noted{false}, overlap{false};
        if (!noted.exchange(true))
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_MESH_ROOT_BASE: mesh draws get their root arguments at s%u too "
                                 "(first signature: %u dwords from s%u)\n", to, span, from);
        if (span > to - from && !overlap.exchange(true))
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_MESH_ROOT_BASE: a mesh draw's signature spans %u dwords: the "
                                 "pixel stage's s%u and up are overwritten by the mesh copy\n", span, to);
        std::array<std::uint32_t, 32> copy = data;
        for (std::uint32_t k = 0; k < span && to + k < 32; ++k) data[to + k] = copy[from + k];
        // An old mesh module reads the heap VAs after its copied roots too (lib_ms_08058 / 17240: s23, s24).
        if (heap_bases_on() && graphics_.heap_at && to + span + 1 < 32) {
            data[to + span] = heap_bases_[0];
            data[to + span + 1] = heap_bases_[1];
        }
    }
    std::uintptr_t shift_pipeline_ = ~std::uintptr_t(0);
    bool shift_ = false;

    // The parameter's first user-data dword at this bind point (RootArgumentLayout).
    std::uint32_t first_dword(const RootState& state, const RootArgumentLayout::Parameter& p) const {
        if (is_compute(state)) return p.compute_offset;
        return console_graphics_layout() ? p.console_offset : p.user_offset;
    }

    // The parameter, if it exists and has the expected type; null after recording an invalid call.
    const RootArgumentLayout::Parameter* parameter(RootState& state, UINT index, rt::rootsig::ParamType type) {
        if (!state.layout || index >= state.layout->parameters.size() ||
            state.layout->parameters[index].type != type) {
            check(false);
            return nullptr;
        }
        return &state.layout->parameters[index];
    }

    // Dwords beyond the 32 user registers are what the console spills to memory; that layout is still open.
    void write(RootState& state, std::uint32_t dword, std::uint32_t value) {
        if (dword < rt::rootsig::kMaxUserSgprs) {
            state.data[dword] = value;
        } else if (rt::rootsig::is_spill_dword(dword) && state.layout &&
                   dword - rt::rootsig::kSpillSgpr < std::min<std::uint32_t>(state.layout->compute_spill_dwords, 64)) {
            std::uint32_t& slot = state.spill[dword - rt::rootsig::kSpillSgpr];
            state.spill_dirty |= slot != value;
            slot = value;
        } else {
            stub("root arguments beyond 32 user-data dwords (spill not modelled)");
        }
    }

    // PROJECTL6_COMPUTE_SPILL: the spill array's copy for the next compute dispatch, its 40-bit address in s[0:1].
    void flush_compute_spill() {
        RootState& state = compute_;
        if (!state.layout || !state.layout->compute_spill_dwords) return;
        if (state.spill_dirty || !state.spill_va) {
            state.spill_va = console_spill_table(state.spill.data(),
                                                 std::min<std::uint32_t>(state.layout->compute_spill_dwords, 64));
            state.spill_dirty = false;
            static std::atomic<unsigned> shown{0};
            if (shown.fetch_add(1, std::memory_order_relaxed) < 4)
                std::fprintf(stderr, "[rt] d3d12: compute dispatch with %u spilled root dwords: array at 0x%llx in "
                             "s[0:1] (PROJECTL6_COMPUTE_SPILL)\n", state.layout->compute_spill_dwords,
                             static_cast<unsigned long long>(state.spill_va));
        }
        state.data[0] = std::uint32_t(state.spill_va);
        state.data[1] = std::uint32_t(state.spill_va >> 32);
    }

    // PROJECTL6_SKIP_UNFIT_COMPUTE=1 (default off): a dispatch whose bound root signature has no compute layout is
    // dropped instead of running with zero root arguments. Counted; logged at powers of two.
    bool skip_unfit_compute() {
        static const bool on = [] {
            char v[4] = {};
            return pl6_env::GetA("PROJECTL6_SKIP_UNFIT_COMPUTE", v, sizeof v) && v[0] == '1';
        }();
        if (!compute_.layout || compute_.layout->compute_ok) return false;
        static std::atomic<unsigned long long> seen{0};
        const unsigned long long n = seen.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: %llu compute dispatches under a root signature with no compute layout "
                         "(%s; PROJECTL6_SKIP_UNFIT_COMPUTE=1 drops them)\n", n, on ? "dropped" : "run with zero "
                         "root arguments");
        return on;
    }

    void constants(RootState& state, UINT index, UINT count, const void* data, UINT offset) {
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) {
            // The layout is the executing list's, so the range is checked when it runs; no signature takes more
            // than D3D12_MAX_ROOT_COST dwords, which bounds what is copied from the caller's memory.
            if (count > D3D12_MAX_ROOT_COST) return check(false);
            const auto* words = static_cast<const std::uint32_t*>(data);
            std::vector<std::uint32_t> copy;
            if (data) copy.assign(words, words + count);
            // A count of 0 with a non-null pointer is a valid call; an empty vector's data() may be null.
            static constexpr std::uint32_t none = 0;
            defer([=, compute = &state == &compute_, copy = std::move(copy),
                   given = data != nullptr](GraphicsCommandList& l) {
                l.constants(compute ? l.compute_ : l.graphics_, index, count,
                            !given ? nullptr : copy.empty() ? &none : copy.data(), offset);
            });
            return;
        }
        const RootArgumentLayout::Parameter* p = parameter(state, index, rt::rootsig::ParamType::Constants);
        if (!p) return;
        if (!data || std::uint64_t(offset) + count > p->constant_count) return check(false);
        const auto* values = static_cast<const std::uint32_t*>(data);
        const std::uint32_t first = first_dword(state, *p);
        if (first == rt::rootsig::kNoSgpr) return stub("root constants of a parameter this layout does not place");
        for (UINT i = 0; i < count; ++i) write(state, first + offset + i, values[i]);
    }

    void address(RootState& state, UINT index, std::uint64_t va, rt::rootsig::ParamType type) {
        if (defer([=, compute = &state == &compute_](GraphicsCommandList& l) {
                l.address(compute ? l.compute_ : l.graphics_, index, va, type);
            }))
            return;
        const RootArgumentLayout::Parameter* p = parameter(state, index, type);
        if (!p) return;
        const std::uint32_t first = first_dword(state, *p);
        // kNoSgpr + 1 wraps to s0: an unplaced parameter's high half used to land there.
        if (first == rt::rootsig::kNoSgpr) return stub("root address of a parameter this layout does not place");
        write(state, first, std::uint32_t(va));
        // In the compute layout a descriptor table is one dword, the 32-bit VA of its first descriptor (the heaps
        // live below 4 GiB); a root view keeps both halves. The graphics layout gives every address two dwords.
        // The console graphics layout (console_graphics_layout) takes the compute layout's one-dword tables.
        const bool one_dword = is_compute(state) || console_graphics_layout();
        if (!(one_dword && type == rt::rootsig::ParamType::Table)) write(state, first + 1, std::uint32_t(va >> 32));
    }

    D3D12_COMMAND_LIST_TYPE type_;
    CommandAllocator* allocator_ = nullptr;  // referenced while the list is open
    pl6::CommandList list_;
    bool invalid_ = false;
    UINT front_stencil_ref_ = 0;
    UINT back_stencil_ref_ = 0;
    float depth_bounds_min_ = 0.0f;
    float depth_bounds_max_ = 1.0f;
    RootState compute_;
    RootState graphics_;
    std::array<std::uint32_t, 2> heap_bases_{};  // SetDescriptorHeaps: CBV_SRV_UAV, sampler (32-bit VAs)
    std::uint64_t heap_bytes_ = 0;               // the CBV_SRV_UAV heap's size
    std::uintptr_t heap_checked_graphics_ = 0, heap_checked_compute_ = 0;  // check_heap_abi's last pipeline
    std::uintptr_t compute_pipeline_ = 0;
    unsigned compute_flags_ = 0;  // console_compute_flags of compute_pipeline_
    std::uintptr_t graphics_pipeline_ = 0;
    std::uint32_t topology_ = 0;  // D3D_PRIMITIVE_TOPOLOGY_UNDEFINED
    std::array<pl6::VertexBufferView, D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT> vertex_buffers_{};
    pl6::IndexBufferView index_{};
    pl6::Viewport viewport_{};
    pl6::Rect scissor_{};
    std::array<pl6::TargetView, D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT> render_targets_{};
    UINT render_target_count_ = 0;
    int e5_slot_ = -1;  // PROJECTL6_E5_RENDER_TARGET: the noted R9G9B9E5 target bound (console_e5_target_slot), or -1
    // One block shared by every draw that keeps the same targets and buffers, rebuilt when either changes, so a
    // run of draws does not allocate per draw.
    std::shared_ptr<const pl6::DrawViews> draw_views_;
    bool draw_views_stale_ = true;
    pl6::TargetView depth_{};
    std::array<float, 4> blend_factor_{1, 1, 1, 1};

    // The root signatures and pipeline states this recording uses. D3D12 lets an application release them right
    // after Set*RootSignature / SetPipelineState; the list keeps them until Reset or its own release, so the root
    // layout it reads and the pipeline ExecuteCommandLists looks up still exist. (Keeping them alive while the GPU
    // runs the submission stays the application's job, as in D3D12.)
    std::vector<IUnknown*> held_;

    // A bundle keeps its state calls and draws instead of applying them: it has no render targets, viewport or root
    // signature of its own to resolve them against, and what it sets belongs to the list that executes it.
    // `commands` is how much of the bundle's own list was recorded before the call, so ExecuteBundle can replay the
    // calls and copy the state-free commands (markers, immediate writes) in their original order. Returns whether the
    // call was kept; on any other list it is false and the caller does the work.
    struct BundleCall {
        std::size_t commands;
        std::function<void(GraphicsCommandList&)> run;
    };
    std::vector<BundleCall> calls_;

    // Every deferred call replays through a private member that does not trace: the trace line is written once, when
    // the application makes the call, and not again at each ExecuteBundle. After Close nothing is appended, since
    // another list may be executing the bundle: a state call is ignored, and a draw or dispatch (`command`) makes
    // the list invalid.
    bool defer(std::function<void(GraphicsCommandList&)> run, bool command = false) {
        if (type_ != D3D12_COMMAND_LIST_TYPE_BUNDLE) return false;
        if (list_.closed()) {
            if (command) check(false);
            return true;
        }
        calls_.push_back({list_.commands().size(), std::move(run)});
        return true;
    }

    void hold(IUnknown* object) {
        if (!object || std::find(held_.begin(), held_.end(), object) != held_.end()) return;
        object->AddRef();
        held_.push_back(object);
    }

    void release_held() {
        for (IUnknown* object : held_) object->Release();
        held_.clear();
    }

    void set_pipeline(ID3D12PipelineState* state) {
        hold(state);
        compute_pipeline_ = compute_pipeline_id(state);
        compute_flags_ = console_compute_flags(compute_pipeline_);
        graphics_pipeline_ = graphics_pipeline_id(state);
        if (compute_pipeline_ || graphics_pipeline_) note_pipeline_use(state);
        if (state && !compute_pipeline_ && !graphics_pipeline_)
            stub("ID3D12GraphicsCommandList::SetPipelineState(pipeline from another device)");
    }

    void reset_state(ID3D12PipelineState* state) {
        front_stencil_ref_ = back_stencil_ref_ = 0;
        depth_bounds_min_ = 0.0f;
        depth_bounds_max_ = 1.0f;
        compute_ = {};
        graphics_ = {};
        heap_bases_ = {};
        heap_bytes_ = 0;
        gfx_scanned_.clear();
        gfx_extra_logged_ = views_checked_ = 0;
        topology_ = 0;
        vertex_buffers_ = {};
        index_ = {};
        viewport_ = {};
        scissor_ = {};
        render_targets_.fill({});
        render_target_count_ = 0;
        draw_views_stale_ = true;
        depth_ = {};
        e5_slot_ = -1;
        blend_factor_ = {1, 1, 1, 1};
        set_pipeline(state);
    }

    void set_vertex_buffers(UINT start, UINT count, const D3D12_VERTEX_BUFFER_VIEW* views) {
        if (count) draw_views_stale_ = true;
        for (UINT i = 0; i < count; ++i)
            vertex_buffers_[start + i] = views ? pl6::VertexBufferView{views[i].BufferLocation, views[i].SizeInBytes,
                                                                          views[i].StrideInBytes}
                                               : pl6::VertexBufferView{};
    }

    void set_index_buffer(const D3D12_INDEX_BUFFER_VIEW* view) {
        index_ = view ? pl6::IndexBufferView{view->BufferLocation, view->SizeInBytes, u(view->Format)}
                      : pl6::IndexBufferView{};
    }

    // As for draws (record_draw): the buffers a dispatch's descriptor tables and root descriptors name may be the
    // title's own pages, which the GPU reaches only once they are imported into the title address window. Without
    // this a compute pass read an unimported page and the device was lost (VK_EXT_device_fault: "read invalid" at a
    // title heap address) right after the language screen. For Dispatch and for ExecuteIndirect's dispatches: the
    // title's first ExecuteIndirect (lib_cs_03146, run 20, the first cutscene frame) skipped this and the device was
    // lost on that dispatch.
    static bool import_tables_enabled() {  // PROJECTL6_IMPORT_TABLE_BUFFERS=0 turns the imports off
        static const bool on = [] {
            const char* v = pl6_env::getenv("PROJECTL6_IMPORT_TABLE_BUFFERS");
            return !v || v[0] != '0';
        }();
        return on;
    }
    // PROJECTL6_INDIRECT_ARGS_TRACE (diagnosis): for the first ExecuteIndirects through a console-type (0x69) signature,
    // which earlier command of this list can write the argument record: every buffer V# in a 16-V# table at any
    // user-data word of an earlier dispatch (or of this one) whose range covers the record's VA. "#i" is the
    // command's index in the list, as the hang dump's "last work" numbers them. Also the record's words as the CPU
    // sees them now (record time) and 8 bytes before it.
    static bool args_writers_on() {
        static const bool on = [] {
            const char* v = pl6_env::getenv("PROJECTL6_INDIRECT_ARGS_TRACE");
            return v && *v && !(v[0] == '0' && !v[1]);
        }();
        return on;
    }
    // With PROJECTL6_INDIRECT_ARGS_TRACE: the last 2048 compute dispatches recorded in any list (recording order, not
    // submission order), for writers of an argument record outside the reader's own list.
    struct RecentDispatch {
        std::uint64_t serial = 0;
        std::uintptr_t pipeline = 0;
        std::array<std::uint32_t, 32> data{};
    };
    static std::mutex& recent_mutex() {
        static std::mutex m;
        return m;
    }
    static std::vector<RecentDispatch>& recent_dispatches() {
        static std::vector<RecentDispatch> v(2048);
        return v;
    }
    static std::uint64_t& recent_next() {
        static std::uint64_t n = 0;
        return n;
    }
    void note_recent_dispatch() {
        if (!args_writers_on()) return;
        std::lock_guard lock(recent_mutex());
        const std::uint64_t n = ++recent_next();
        recent_dispatches()[n % 2048] = {n, compute_pipeline_, compute_.data};
    }
    // kind_name: "console type 0x69", "dispatch_mesh", "draw", "draw_indexed".
    void note_args_writers(std::uint64_t args_va, const std::array<std::uint32_t, 32>& own,
                           const char* kind_name = "console type 0x69") {
        static std::atomic<unsigned> shown{0};
        if (!args_writers_on() || shown.fetch_add(1, std::memory_order_relaxed) >= 96) return;
        std::uint32_t cpu[8] = {};
        bool cpu_ok = args_va >= 8;
        for (int k = 0; k < 8 && cpu_ok; ++k) cpu_ok = read_dword_guarded(args_va - 8 + 4 * k, cpu[k]);
        char words[128] = "unreadable";
        if (cpu_ok)
            std::snprintf(words, sizeof words, "%08x %08x [%08x %08x %08x] %08x %08x %08x", cpu[0], cpu[1], cpu[2],
                          cpu[3], cpu[4], cpu[5], cpu[6], cpu[7]);
        const auto commands = list_.commands();
        std::fprintf(stderr, "[rt] d3d12: args writers: ExecuteIndirect (%s) #%zu, args VA 0x%llx; CPU "
                             "words from -8: %s\n",
                     kind_name, commands.size(), static_cast<unsigned long long>(args_va), words);
        unsigned found = 0;
        const bool own_is_compute = std::strcmp(kind_name, "console type 0x69") == 0;
        const auto scan = [&](std::size_t index, const char* what, std::uintptr_t pipeline,
                              const std::array<std::uint32_t, 32>& data) {
            for (std::size_t j = 0; j < data.size(); ++j) {
                const std::uint64_t table = data[j];
                if (table < 0x10000 || (table & 15)) continue;
                std::uint32_t t[64];
                if (!console_arena_peek(table, t, sizeof t)) continue;
                for (unsigned v = 0; v < 16; ++v) {
                    const std::uint32_t* d = t + 4 * v;
                    if (!d[2] || (d[3] >> 30) || !(d[3] & 0xfffu)) continue;  // not a buffer V#
                    const std::uint64_t base = d[0] | (std::uint64_t(d[1] & 0xffff) << 32);
                    const std::uint64_t stride = (d[1] >> 16) & 0x3fff;
                    const std::uint64_t bytes = std::uint64_t(d[2]) * (stride ? stride : 1);
                    // Floats and other data read as a V# (run 118: bases 0x3f800000, 0x0, sizes of terabytes) are
                    // not buffers: a base in the title's 64-bit window and at most 1 GiB.
                    if (base < (std::uint64_t(1) << 32) || bytes > (std::uint64_t(1) << 30)) continue;
                    if (base > args_va || args_va - base >= bytes) continue;
                    if (found++ >= 24) return;
                    std::fprintf(stderr, "[rt] d3d12:   args writers: #%zu %s pipeline 0x%llx [%s] user_data[%zu] table "
                                         "0x%llx +0x%x: V# %08x %08x %08x %08x (base 0x%llx, stride %llu, %llu "
                                         "bytes; the record at +0x%llx)\n",
                                 index, what, static_cast<unsigned long long>(pipeline),
                                 console_pipeline_info(pipeline).c_str(), j,
                                 static_cast<unsigned long long>(table), v * 16, d[0], d[1], d[2], d[3],
                                 static_cast<unsigned long long>(base), static_cast<unsigned long long>(stride),
                                 static_cast<unsigned long long>(bytes),
                                 static_cast<unsigned long long>(args_va - base));
                }
            }
            // Root descriptors: a 64-bit VA in two user-data words (a root UAV) at most 1 MiB below the record.
            for (std::size_t j = 0; j + 1 < data.size(); ++j) {
                const std::uint64_t va = data[j] | (std::uint64_t(data[j + 1]) << 32);
                if (va < (std::uint64_t(1) << 32) || va > args_va || args_va - va >= (1u << 20)) continue;
                if (found++ >= 24) return;
                std::fprintf(stderr, "[rt] d3d12:   args writers: #%zu %s pipeline 0x%llx [%s] user_data[%zu..%zu] = "
                                     "VA 0x%llx (a root descriptor? the record at +0x%llx)\n",
                             index, what, static_cast<unsigned long long>(pipeline),
                             console_pipeline_info(pipeline).c_str(), j, j + 1, static_cast<unsigned long long>(va),
                             static_cast<unsigned long long>(args_va - va));
            }
        };
        for (std::size_t i = 0; i < commands.size(); ++i) {
            if (const auto* d = std::get_if<pl6::Dispatch>(&commands[i])) scan(i, "dispatch", d->pipeline, d->user_data);
            else if (const auto* e = std::get_if<pl6::ExecuteIndirect>(&commands[i]);
                     e && e->kind == pl6::IndirectKind::dispatch)
                scan(i, "ExecuteIndirect", e->pipeline, e->user_data);
            else if (const auto* c = std::get_if<pl6::CopyBuffer>(&commands[i]); c && c->dst) {
                // A copy into the record's buffer (CopyBufferRegion / CopyResource).
                const std::uint64_t base = reinterpret_cast<ID3D12Resource*>(c->dst)->GetGPUVirtualAddress();
                if (base && base + c->dst_offset <= args_va && args_va - (base + c->dst_offset) < c->size) {
                    ++found;
                    std::fprintf(stderr, "[rt] d3d12:   args writers: #%zu copy of 0x%llx bytes into VA 0x%llx (the "
                                         "record at +0x%llx)\n",
                                 i, static_cast<unsigned long long>(c->size),
                                 static_cast<unsigned long long>(base + c->dst_offset),
                                 static_cast<unsigned long long>(args_va - base - c->dst_offset));
                }
            }
        }
        if (own_is_compute) scan(commands.size(), "(this one)", compute_pipeline_, own);
        const unsigned in_list = found;
        if (!found) std::fprintf(stderr, "[rt] d3d12:   args writers: no V# of this list covers it\n");
        // Any list: the recent dispatches (index = how many dispatches back, in recording order).
        std::vector<RecentDispatch> recent;
        std::uint64_t last = 0;
        {
            std::lock_guard lock(recent_mutex());
            recent = recent_dispatches();
            last = recent_next();
        }
        std::sort(recent.begin(), recent.end(),
                  [](const RecentDispatch& a, const RecentDispatch& b) { return a.serial > b.serial; });
        for (const RecentDispatch& d : recent)
            if (d.serial && found < 24) scan(std::size_t(last - d.serial), "dispatches back (any list)", d.pipeline, d.data);
        if (found == in_list)
            std::fprintf(stderr, "[rt] d3d12:   args writers: none of the last %llu recorded dispatches (any list) "
                                 "covers it either\n",
                         static_cast<unsigned long long>(std::min<std::uint64_t>(last, 2048)));
    }

    // PROJECTL6_TABLE_SCAN_DWORDS (default 1024, at least 64): how much of each compute root table is scanned for V#s
    // to import. 64 (16 V#s, 32-byte slots 0..7) missed most of what lib_cs_01903 reads (s4 table up to +3248, slot
    // 101 its constant buffer; agent R). Bounded by the bound CBV_SRV_UAV heap's end when the table lies in it.
    // PROJECTL6_TABLE_SCAN_DWORDS_GFX (default 2048, 8 KiB: lib_ps_17239 reads its s8 table up to +0x1fb0, its cascade
    // count through the V# at +0x600 and its lights through +0x9c0; lib_ms_17240 its s16 table up to +0xb20): the
    // same for the graphics tables of the bound signature, scanned when a list first draws with a table VA
    // (import_graphics_tables). =64 restores the old per-draw scan of the first 16 V#s of s8..s15.
    static std::size_t table_scan_dwords(bool compute) {
        static const std::size_t cs = std::max<std::size_t>(64, frame_dump::env_u64("PROJECTL6_TABLE_SCAN_DWORDS", 1024));
        static const std::size_t gfx = std::max<std::size_t>(64, frame_dump::env_u64("PROJECTL6_TABLE_SCAN_DWORDS_GFX", 2048));
        return std::min<std::size_t>(compute ? cs : gfx, 1u << 16);
    }

    // PROJECTL6_TABLE_SCAN_STATS=<seconds> (default 10, 0 off): one line per interval with what the root-table import
    // scans of draws and dispatches did (tables skipped by the list cache, by an unchanged table, by a table of the
    // same bytes; tables scanned; narrow 64-dword scans) and the time spent in them per second of the interval.
    struct ScanStats {
        std::atomic<unsigned long long> calls[2]{};      // graphics draws, compute dispatches
        std::atomic<unsigned long long> tables[2][5]{};  // list cache, same VA+bytes, same bytes, scanned, narrow
        std::atomic<long long> ticks[2]{};
        std::atomic<long long> last{0};
    };
    static ScanStats& scan_stats() {
        static ScanStats s;
        return s;
    }
    static void note_scan(bool compute, long long ticks, const unsigned (&n)[5]) {
        static const unsigned long long interval = frame_dump::env_u64("PROJECTL6_TABLE_SCAN_STATS", 10);
        if (!interval) return;
        static const long long freq = [] {
            LARGE_INTEGER f{};
            QueryPerformanceFrequency(&f);
            return f.QuadPart;
        }();
        ScanStats& s = scan_stats();
        const int b = compute ? 1 : 0;
        s.calls[b].fetch_add(1, std::memory_order_relaxed);
        for (int i = 0; i < 5; ++i)
            if (n[i]) s.tables[b][i].fetch_add(n[i], std::memory_order_relaxed);
        s.ticks[b].fetch_add(ticks, std::memory_order_relaxed);
        LARGE_INTEGER now{};
        QueryPerformanceCounter(&now);
        long long prev = s.last.load(std::memory_order_relaxed);
        if (!prev) {
            s.last.compare_exchange_strong(prev, now.QuadPart);
            return;
        }
        if (now.QuadPart - prev < (long long)interval * freq) return;
        if (!s.last.compare_exchange_strong(prev, now.QuadPart)) return;
        const double seconds = double(now.QuadPart - prev) / double(freq);
        char part[2][320];
        for (int k = 0; k < 2; ++k) {
            unsigned long long t[5];
            for (int i = 0; i < 5; ++i) t[i] = s.tables[k][i].exchange(0, std::memory_order_relaxed);
            const unsigned long long c = s.calls[k].exchange(0, std::memory_order_relaxed);
            const double ms = double(s.ticks[k].exchange(0, std::memory_order_relaxed)) * 1000.0 / double(freq);
            std::snprintf(part[k], sizeof part[k], "%s %llu %s, tables: %llu list-cached, %llu unchanged, %llu same "
                          "bytes as another, %llu scanned, %llu narrow; %.2f ms in the scans per second (%zu dwords)",
                          k ? "compute" : "graphics", c, k ? "dispatches" : "draws", t[0], t[1], t[2], t[3], t[4],
                          ms / seconds, table_scan_dwords(k != 0));
        }
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TABLE_SCAN_STATS over %.1f s: %s | %s\n", seconds, part[0], part[1]);
    }

    // The V#s in the graphics root tables may point at the title's own heap pages: imported here for each draw (direct,
    // indirect and DispatchMesh). Each table of the bound signature is scanned table_scan_extent dwords wide (bounded
    // by the heap it lies in) when this list first draws with that table VA since the import scan's seen set last
    // changed (PROJECTL6_TABLE_SCAN_LIST_CACHE=0: per draw, the device then skips it only by its bytes); the s8..s15
    // words that are not tables of the signature get the old 64-dword scan. PROJECTL6_TABLE_SCAN_DWORDS_GFX=64: the
    // old per-draw 64-dword scan of every non-zero s8..s15 word.
    void import_graphics_tables(const std::array<std::uint32_t, 32>& data) {
        if (!graphics_.layout) return;
        console_note_program(graphics_pipeline_, true);  // PROJECTL6_RESIDENT_HEAP step 3 (measurement)
        const pl6::frame_times::SplitScope pl6_scan{pl6::frame_times::kScanGfx,
                                                        pl6::frame_times::kScanPresent};  // PROJECTL6_COST_SPLIT
        LARGE_INTEGER t0{}, t1{};
        QueryPerformanceCounter(&t0);
        unsigned n[5] = {};
        std::size_t extra = 0;
        if (table_scan_dwords(false) <= 64) {
            for (int k = 8; k < 16; ++k)
                if (data[k]) {
                    console_import_table_buffers(data[k], table_scan_extent(data[k], false));
                    ++n[4];
                }
        } else {
            static const bool list_cache = [] {
                char v[4] = {};
                return !(pl6_env::GetA("PROJECTL6_TABLE_SCAN_LIST_CACHE", v, sizeof v) && v[0] == '0');
            }();
            const std::uint64_t gen = console_table_scan_generation();
            std::uint32_t done[32];
            unsigned done_count = 0;
            bool table_slot[32] = {};
            for (const RootArgumentLayout::Parameter& p : graphics_.layout->parameters) {
                if (p.type != rt::rootsig::ParamType::Table) continue;
                const std::uint32_t at = first_dword(graphics_, p);
                if (at >= 32) continue;
                table_slot[at] = true;
                const std::uint32_t va = data[at];
                if (!va || std::find(done, done + done_count, va) != done + done_count) continue;
                done[done_count++] = va;
                if (list_cache) {
                    const auto it = gfx_scanned_.find(va);
                    if (it != gfx_scanned_.end() && it->second.gen == gen) {
                        extra += it->second.extra;
                        ++n[0];
                        continue;
                    }
                }
                int outcome = 0;
                const std::size_t e = console_import_table_buffers(va, table_scan_extent(va, false), 0, &outcome);
                ++n[outcome == 1 ? 1 : outcome == 2 ? 2 : outcome == 3 || outcome == 4 ? 3 : 4];
                // Outcome 4 (PROJECTL6_TABLE_RETRY): a V# was left unimported; the next draw with this table asks again.
                if (list_cache && outcome != 4) {
                    if (gfx_scanned_.size() > 16384) gfx_scanned_.clear();
                    gfx_scanned_[va] = {gen, e};
                }
                extra += e;
            }
            const std::uint32_t heap = graphics_.heap_at;
            for (std::uint32_t k = 8; k < 16; ++k) {
                if (!data[k] || table_slot[k] || (heap && (k == heap || k == heap + 1))) continue;
                if (std::find(done, done + done_count, data[k]) != done + done_count) continue;
                console_import_table_buffers(data[k], std::min<std::size_t>(64, table_scan_extent(data[k], false)));
                ++n[4];
            }
        }
        // PROJECTL6_ROOT_VIEW_IMPORT: the root views (root SRV / CBV / UAV addresses) were never imported for draws, only
        // for dispatches. A mesh program's geometry buffer is one: lib_ms_19100 / 10481 / 07719 build the raw V#
        // {s19, s20, -1, ...} from the root view the s8 layout places at s11:s12 (H2, fd142 0014-0016: 0x458c3dddf0,
        // a slot-31 GPU page, read the scratch page, so the draws had zero vertices; 0013's 0x448b318c00 was imported
        // only because a table V# had named that range).
        for (const RootArgumentLayout::Parameter& p : graphics_.layout->parameters) {
            if (p.type != rt::rootsig::ParamType::Descriptor) continue;
            const std::uint32_t at = first_dword(graphics_, p);
            if (at == rt::rootsig::kNoSgpr || at + 1 >= data.size()) continue;
            const std::uint64_t va = data[at] | (std::uint64_t(data[at + 1]) << 32);
            if (va >= (std::uint64_t(1) << 32)) console_import_root_view(va, 0, "a graphics root view");
        }
        QueryPerformanceCounter(&t1);
        note_scan(false, t1.QuadPart - t0.QuadPart, n);
        if (extra && graphics_pipeline_ != gfx_extra_logged_) {
            gfx_extra_logged_ = graphics_pipeline_;
            static std::mutex mutex;
            static std::unordered_set<std::uintptr_t> logged;
            bool fresh = false;
            {
                std::lock_guard lock(mutex);
                fresh = logged.size() < 4096 && logged.insert(graphics_pipeline_).second;
            }
            if (fresh) {
                const ConsolePipelineAbi abi = console_pipeline_abi(graphics_pipeline_);
                std::fprintf(stderr, "[rt] d3d12: %s + %s: %zu V#s past slot 7 of its graphics root tables found and "
                             "imported (PROJECTL6_TABLE_SCAN_DWORDS_GFX %zu); logged once per pipeline\n",
                             abi.known ? abi.names[0].c_str() : console_pipeline_info(graphics_pipeline_).c_str(),
                             abi.known ? abi.names[1].c_str() : "?", extra, table_scan_dwords(false));
            }
        }
    }

    // At the first draw of a mesh pipeline whose pixel shader is lib_ps_17239 or lib_ps_11455 (agent U: a cascade
    // count of 0 read through an unbacked V# makes its loop bound 0xFFFFFFFF, a GPU hang), or of any pipeline one of
    // whose programs' names contains a part of PROJECTL6_DRAW_VIEWS=<name part>[,...]: the V#s at s8 table +0x600 and
    // +0x9c0, what backs their first and last bytes, and the cascade-count dword at (the +0x600 V#'s base) + 0x72c.
    void diagnose_draw_views(const std::array<std::uint32_t, 32>& data, const char* kind) {
        if (graphics_pipeline_ == views_checked_) return;
        views_checked_ = graphics_pipeline_;
        static const std::vector<std::string> parts = [] {
            std::vector<std::string> out;
            char v[512] = {};
            if (!pl6_env::GetA("PROJECTL6_DRAW_VIEWS", v, sizeof v)) return out;
            std::string s = v;
            for (std::size_t at = 0; at <= s.size();) {
                const std::size_t comma = std::min(s.find(',', at), s.size());
                if (comma > at) out.push_back(s.substr(at, comma - at));
                at = comma + 1;
            }
            return out;
        }();
        static std::mutex mutex;
        static std::unordered_set<std::uintptr_t> checked;
        {
            std::lock_guard lock(mutex);
            if (checked.size() > 200000) return;
            if (!checked.insert(graphics_pipeline_).second) return;
        }
        const ConsolePipelineAbi abi = console_pipeline_abi(graphics_pipeline_);
        if (!abi.known) return;
        bool match = abi.mesh && (abi.names[1].find("lib_ps_17239") != std::string::npos ||
                                  abi.names[1].find("lib_ps_11455") != std::string::npos);
        for (const std::string& p : parts)
            match |= abi.names[0].find(p) != std::string::npos || abi.names[1].find(p) != std::string::npos;
        if (!match) return;
        std::string out;
        char line[512];
        const std::uint32_t table = data[8];
        std::uint64_t base600 = 0;
        for (const std::uint32_t off : {0x600u, 0x9c0u}) {
            std::uint32_t v[4] = {};
            const bool ok = table && console_arena_peek(std::uint64_t(table) + off, v, sizeof v);
            const std::uint64_t base = std::uint64_t(v[0]) | (std::uint64_t(v[1] & 0xffff) << 32);
            const std::uint32_t stride = (v[1] >> 16) & 0x3fff;
            const std::uint64_t bytes = std::uint64_t(v[2]) * std::max<std::uint32_t>(stride, 1);
            if (off == 0x600) base600 = base;
            std::snprintf(line, sizeof line, "\n[rt] d3d12:   s8 table 0x%x +0x%x: %s%08x %08x %08x %08x base 0x%llx stride "
                          "%u records %u (%llu bytes): first byte -> %s; last byte -> %s", table, off,
                          ok ? "" : "(unreadable) ", v[0], v[1], v[2], v[3], static_cast<unsigned long long>(base),
                          stride, v[2], static_cast<unsigned long long>(bytes),
                          base ? console_va_backing(base).c_str() : "null",
                          base && bytes > 1 ? console_va_backing(base + bytes - 1).c_str() : "-");
            out += line;
        }
        if (base600) {
            std::uint32_t count = 0;
            SIZE_T got = 0;
            const bool read = ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(base600 + 0x72c),
                                                &count, sizeof count, &got) && got == sizeof count;
            std::snprintf(line, sizeof line, "\n[rt] d3d12:   cascade count at V#(+0x600) base + 0x72c = 0x%llx: %s0x%08x "
                          "(%u) in title memory; the GPU reads it through %s%s", static_cast<unsigned long long>(base600 + 0x72c),
                          read ? "" : "(unreadable) ", count, count, console_va_backing(base600 + 0x72c).c_str(),
                          read && !count ? " -- ZERO: the loop bound becomes 0xFFFFFFFF (a hang)" : "");
            out += line;
            // Where that buffer lives: the allocation (MEM_PRIVATE host memory, MEM_MAPPED view) and its state.
            MEMORY_BASIC_INFORMATION m{};
            if (VirtualQuery(reinterpret_cast<const void*>(base600), &m, sizeof m)) {
                std::snprintf(line, sizeof line, "\n[rt] d3d12:   V#(+0x600) base: allocation 0x%llx region 0x%llx + "
                              "0x%llx type %s; ", static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(m.AllocationBase)),
                              static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(m.BaseAddress)),
                              static_cast<unsigned long long>(m.RegionSize),
                              m.Type == MEM_PRIVATE ? "private" : m.Type == MEM_MAPPED ? "mapped" : m.Type == MEM_IMAGE ? "image" : "?");
                out += line;
            }
            out += rt::d3d12_xs::title_memory(base600);
        }
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_DRAW_VIEWS: first %s draw of %s + %s (s8..s15 %x %x %x %x %x %x %x %x, "
                     "scan %zu dwords):%s\n", kind, abi.names[0].c_str(), abi.names[1].c_str(), data[8], data[9],
                     data[10], data[11], data[12], data[13], data[14], data[15], table_scan_dwords(false), out.c_str());
    }
    struct GfxScan {
        std::uint64_t gen;
        std::size_t extra;
    };
    std::unordered_map<std::uint32_t, GfxScan> gfx_scanned_;  // import_graphics_tables: table VAs this list scanned
    std::uintptr_t gfx_extra_logged_ = 0, views_checked_ = 0;
    std::size_t table_scan_extent(std::uint32_t table, bool compute) const {
        std::size_t n = table_scan_dwords(compute);
        if (heap_bytes_ && table >= heap_bases_[0] && table < std::uint64_t(heap_bases_[0]) + heap_bytes_)
            n = std::min<std::size_t>(n, std::size_t((std::uint64_t(heap_bases_[0]) + heap_bytes_ - table) / 4));
        return std::max<std::size_t>(n, 4);
    }

    // Once, at the first lib_cs_01903 dispatch (agent R): its V#s at s4 slots 8/9/11/99/100/101 and s5 slots
    // 0/1/2/19/20 and what backs their bases.
    void diagnose_01903() {
        static std::atomic<bool> done{false};
        if (done.load(std::memory_order_relaxed) || compute_pipeline_ == diag_pipeline_) return;
        diag_pipeline_ = compute_pipeline_;
        if (console_compute_name(compute_pipeline_).find("lib_cs_01903") == std::string::npos) return;
        if (done.exchange(true)) return;
        std::string out;
        char line[256];
        const auto show = [&](unsigned reg, std::initializer_list<unsigned> slots) {
            const std::uint32_t table = compute_.data[reg];
            for (unsigned slot : slots) {
                std::uint32_t v[4] = {};
                const bool ok = table && console_arena_peek(std::uint64_t(table) + slot * 32ull, v, sizeof v);
                const std::uint64_t base = std::uint64_t(v[0]) | (std::uint64_t(v[1] & 0xffff) << 32);
                std::snprintf(line, sizeof line, "\n[rt] d3d12:   s%u table 0x%x slot %u: %s %08x %08x %08x %08x base 0x%llx "
                              "stride %u records %u -> %s", reg, table, slot, ok ? "" : "(unreadable)", v[0], v[1], v[2],
                              v[3], static_cast<unsigned long long>(base), (v[1] >> 16) & 0x3fff, v[2],
                              base ? console_va_backing(base).c_str() : "null");
                out += line;
            }
        };
        show(4, {8, 9, 11, 99, 100, 101});
        show(5, {0, 1, 2, 19, 20});
        std::fprintf(stderr, "[rt] d3d12: lib_cs_01903 first dispatch, its V#s (scan %zu dwords per table):%s\n",
                     table_scan_dwords(true), out.c_str());
    }

    void import_compute_tables() {
        flush_compute_spill();
        if (!console_graphics_layout() || !compute_.layout || !import_tables_enabled()) return;
        console_note_program(compute_pipeline_, false);  // PROJECTL6_RESIDENT_HEAP step 3 (measurement)
        const pl6::frame_times::SplitScope pl6_scan{pl6::frame_times::kScanCs,
                                                        pl6::frame_times::kScanPresent};  // PROJECTL6_COST_SPLIT
        diagnose_01903();
        std::size_t extra = 0;
        LARGE_INTEGER t0{}, t1{};
        QueryPerformanceCounter(&t0);
        unsigned n[5] = {};
        for (const auto& p : compute_.layout->parameters) {
            const std::uint32_t at = p.compute_offset;
            if (at == rt::rootsig::kNoSgpr || at >= compute_.data.size()) continue;
            if (p.type == rt::rootsig::ParamType::Table) {
                if (compute_.data[at]) {
                    int outcome = 0;
                    extra += console_import_table_buffers(compute_.data[at], table_scan_extent(compute_.data[at], true),
                                                          compute_pipeline_, &outcome);
                    ++n[outcome == 1 ? 1 : outcome == 2 ? 2 : outcome == 3 || outcome == 4 ? 3 : 4];
                }
            } else if (p.type == rt::rootsig::ParamType::Descriptor && at + 1 < compute_.data.size()) {
                const std::uint64_t va = compute_.data[at] | (std::uint64_t(compute_.data[at + 1]) << 32);
                if (va >= 0x10000) {
                    // PROJECTL6_ROOT_VIEW_IMPORT: remembered for slot 31 when not importable yet (else as before).
                    if (!console_import_root_view(va, 256, "a compute root view")) console_import_title_va(va, 256);
                    console_note_dispatch_base(compute_pipeline_, va, 4, "root descriptor");
                }
            }
        }
        e5_storage_scan();  // PROJECTL6_E5_STORAGE
        QueryPerformanceCounter(&t1);
        note_scan(true, t1.QuadPart - t0.QuadPart, n);
        if (extra) {
            static std::mutex mutex;
            static std::unordered_set<std::uintptr_t> logged;
            bool fresh = false;
            {
                std::lock_guard lock(mutex);
                fresh = logged.size() < 4096 && logged.insert(compute_pipeline_).second;
            }
            if (fresh)
                std::fprintf(stderr, "[rt] d3d12: %s: %zu V#s past slot 7 of its root tables found and imported "
                             "(PROJECTL6_TABLE_SCAN_DWORDS %zu); logged once per pipeline\n",
                             console_compute_name(compute_pipeline_).c_str(), extra, table_scan_dwords(true));
        }
    }
    std::uintptr_t diag_pipeline_ = 0;

    // PROJECTL6_E5_STORAGE: once per compute pipeline (its first dispatch after the E5 UAV's T# is bound), its root tables
    // are searched for that T#: the dispatches that store into the R9G9B9E5 image (or read it: an SRV T# of the same
    // image matches the address only) are named. Reads the arena copy (console_arena_peek), nothing else.
    void e5_storage_scan() {
        if (!pl6_e5_storage() || !compute_pipeline_ || !compute_.layout) return;
        std::uint32_t uav[8];
        if (!console_e5_storage_words(uav)) return;
        {
            static std::mutex mutex;
            static std::unordered_set<std::uintptr_t> scanned;
            std::lock_guard lock(mutex);
            if (scanned.size() >= 65536 || !scanned.insert(compute_pipeline_).second) return;
        }
        std::vector<std::uint32_t> table;  // once per pipeline, not per dispatch
        for (const auto& p : compute_.layout->parameters) {
            const std::uint32_t at = p.compute_offset;
            if (at == rt::rootsig::kNoSgpr || at >= compute_.data.size() || p.type != rt::rootsig::ParamType::Table)
                continue;
            const std::uint32_t base = compute_.data[at];
            if (!base) continue;
            const std::size_t dwords = std::min<std::size_t>(table_scan_extent(base, true), std::size_t(1) << 16);
            table.assign(dwords, 0);
            std::size_t got = 0;  // 1 KiB pieces, stopping at the first unreadable one
            while (got < dwords) {
                const std::size_t piece = std::min<std::size_t>(256, dwords - got);
                if (!console_arena_peek(std::uint64_t(base) + got * 4, table.data() + got, piece * 4)) break;
                got += piece;
            }
            for (std::size_t k = 0; k + 8 <= got; k += 4) {
                if (table[k] != uav[0] || (table[k + 1] & 0xff) != (uav[1] & 0xff)) continue;  // the image address
                const bool same = std::memcmp(&table[k], uav, sizeof uav) == 0;
                static std::atomic<int> shown{0};
                if (shown.fetch_add(1, std::memory_order_relaxed) < 64)
                    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_STORAGE: compute %s names the E5 target %s (s%u table 0x%x "
                                 "+0x%zx: %08x %08x %08x %08x %08x %08x %08x %08x)\n",
                                 console_compute_name(compute_pipeline_).c_str(),
                                 same ? "as its UAV (the bound storage T#)" : "by address (another T# of it: an SRV?)",
                                 at, base, k * 4, table[k], table[k + 1], table[k + 2], table[k + 3], table[k + 4],
                                 table[k + 5], table[k + 6], table[k + 7]);
            }
        }
    }

    // The BVH builder's dispatches (console_compute_flags): PROJECTL6_BVH_GATE, and the compaction steps' sizes in
    // the log (the title reads the compacted sizes a frame or two late; their root arguments show what was asked).
    bool bvh_dispatch(UINT x, UINT y, UINT z, bool indirect) {
        if (!(compute_flags_ & 1)) return false;
        if (console_bvh_gate_closed()) return true;
        if (compute_flags_ & 2) {
            static std::atomic<unsigned> shown{0};
            const unsigned n = shown.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 64 || (n & (n - 1)) == 0) {
                const auto& d = compute_.data;
                std::fprintf(stderr, "[rt] d3d12: bvh compaction #%u %s %s %ux%ux%u s4..s15 %08x %08x %08x %08x "
                             "%08x %08x %08x %08x %08x %08x %08x %08x spill %08x %08x %08x %08x\n", n,
                             console_compute_name(compute_pipeline_).c_str(), indirect ? "indirect" : "dispatch", x,
                             y, z, d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15],
                             compute_.spill[0], compute_.spill[1], compute_.spill[2], compute_.spill[3]);
            }
        }
        return false;
    }

    void record_dispatch(UINT x, UINT y, UINT z) {
        console_fault_tables_note(compute_pipeline_, compute_.data.data(), x, y, z);  // PROJECTL6_FAULT_TABLES
        if (!compute_pipeline_ || !compute_.layout) return check(false);
        if (skip_unfit_compute()) return;
        if (bvh_dispatch(x, y, z, false)) return;
        import_compute_tables();
        const MirrorAfterScope mirror_scope{this};
        mirror_before();
        const CaptureAfterScope capture_scope{this};
        capture_before(x, y, z, 0);
        if (const int kind = console_pipeline_loop_kind(compute_pipeline_); kind == 1 || kind == 2) {
            note_hang_inputs(kind, x, y, z, 0);
            if (kind == 1) warn_cbuffer_loop(x, y, z);
            if (kind == 2 && skip_heap_compaction()) return;
            if (loop_guard_skips(kind, x, y, z)) return;
            // The GPU-side guard: a check that reads the loop's inputs when the GPU gets there (the record-time
            // check above sees CPU-visible values only), writes this dispatch's group counts or zero groups into a
            // slot, and the dispatch then runs indirectly from that slot.
            CsGuardSlot slot;
            if (console_cs_guard_slot(slot)) {
                auto data = compute_.data;
                data[24] = x;
                data[25] = y;
                data[26] = z;
                data[27] = std::uint32_t(kind);
                data[28] = std::uint32_t(slot.slot_address);
                data[29] = std::uint32_t(slot.slot_address >> 32);
                data[30] = std::uint32_t(slot.counter_address);
                data[31] = std::uint32_t(slot.counter_address >> 32);
                bool ok = list_.dispatch({slot.pipeline, data, 1, 1, 1});
                ok = ok && list_.barrier(pl6::GlobalBarrier{
                               pl6::d3d12_sync::compute_shading,
                               pl6::d3d12_sync::execute_indirect | pl6::d3d12_sync::compute_shading,
                               pl6::d3d12_access::unordered_access,
                               pl6::d3d12_access::indirect_argument | pl6::d3d12_access::unordered_access});
                pl6::ExecuteIndirect cmd{};
                cmd.kind = pl6::IndirectKind::dispatch;
                cmd.stride = 12;
                cmd.max_count = 1;
                cmd.argument_buffer = slot.args;
                cmd.argument_offset = slot.offset;
                cmd.pipeline = compute_pipeline_;
                cmd.user_data = compute_.data;
                console_table_drift_record(this, compute_pipeline_, compute_.data.data(), true);  // PROJECTL6_TABLE_DRIFT
                check(ok && list_.execute_indirect(cmd));
                return;
            }
        }
        note_recent_dispatch();
        check_heap_abi(compute_pipeline_, compute_, true);
        const std::uint32_t record = console_table_drift_record(this, compute_pipeline_, compute_.data.data(), true);
        pl6::Dispatch dispatch{compute_pipeline_, compute_.data, x, y, z};
        dispatch.pl6_record = record;  // PROJECTL6_DRAW_RECORD (and PROJECTL6_TABLE_DRIFT)
        dispatch.heap_sgpr = heap_bases_on() ? compute_.heap_at : 0;
        dispatch.heap_bases = heap_bases_;
        check(list_.dispatch(std::move(dispatch)));
    }

    // PROJECTL6_DRAW_PROBE (default sga_dr): a probed pipeline's draws (the first 48, then every 1000th) log their
    // vertex and index buffers and the first four V#s of each root table (s8..s11), each with what backs its first
    // and last byte for the GPU. A range whose ends sit in different imports (or one in the scratch page) is the
    // device fault of run 11: the shaders resolve a V#'s base once and read on linearly.
    template <typename Data>
    void probe_draw(bool indexed, UINT count, UINT instances, UINT first, INT base_vertex, const Data& data) {
        static std::atomic<unsigned> seen{0};
        const std::string name = console_pipeline_probe_name(graphics_pipeline_);
        if (name.empty()) return;
        const unsigned n = seen.fetch_add(1, std::memory_order_relaxed);
        if (n >= 48 && n % 1000 != 0) return;
        auto span = [](std::uint64_t va, std::uint64_t bytes) {
            if (!va) return std::string("null");
            const std::string a = console_va_backing(va), b = console_va_backing(va + std::max<std::uint64_t>(bytes, 1) - 1);
            char t[96];
            std::snprintf(t, sizeof t, "0x%llx + 0x%llx: ", static_cast<unsigned long long>(va),
                          static_cast<unsigned long long>(bytes));
            return std::string(t) + a + (a == b ? std::string(" (whole range)") : " .. LAST BYTE " + b + " [SPLIT]");
        };
        std::fprintf(stderr, "[rt] d3d12: draw probe #%u %s: %s %u x %u first %u base %d\n", n, name.c_str(),
                     indexed ? "indexed" : "direct", count, instances, first, base_vertex);
        for (std::size_t k = 0; k < vertex_buffers_.size() && k < 4; ++k)
            if (vertex_buffers_[k].va)
                std::fprintf(stderr, "[rt] d3d12:   vb%zu stride %u %s\n", k, vertex_buffers_[k].stride,
                             span(vertex_buffers_[k].va, vertex_buffers_[k].size).c_str());
        if (indexed && index_.va)
            std::fprintf(stderr, "[rt] d3d12:   ib format %u %s\n", index_.format, span(index_.va, index_.size).c_str());
        for (int s = 8; s < 12; ++s) {
            if (!data[s]) continue;
            std::uint32_t t[16] = {};
            if (!console_arena_peek(data[s], t, sizeof t)) continue;
            for (int v = 0; v < 4; ++v) {
                const std::uint32_t* d = t + 4 * v;
                if (!d[0] && !d[1]) continue;
                const std::uint64_t base = d[0] | (std::uint64_t(d[1] & 0xffff) << 32);
                const std::uint32_t stride = (d[1] >> 16) & 0x3fff;
                const std::uint64_t bytes = std::uint64_t(d[2]) * std::max<std::uint32_t>(stride, 1);
                // An image descriptor (T#, TYPE in the top bits of dword 3): its 256-byte aligned base is dword 0 and
                // the low byte of dword 1 (GFX10 BASE_ADDRESS[39:8]), shown with what backs it.
                const std::uint64_t image_base = (std::uint64_t(d[0]) | (std::uint64_t(d[1] & 0xff) << 32)) << 8;
                std::fprintf(stderr, "[rt] d3d12:   s%d table 0x%x V#%d %08x %08x %08x %08x: %s%s\n", s, data[s], v, d[0],
                             d[1], d[2], d[3], (d[3] >> 30) ? "image (T#) base " : "",
                             (d[3] >> 30) ? span(image_base, 1).c_str() : span(base, bytes).c_str());
            }
        }
    }

    // PROJECTL6_CS_CAPTURE (console_cs_capture_slot, vk/shaders/cs_capture.comp): before one of a listed pipeline's
    // first dispatches, two capture dispatches (the copy, then after a barrier the slot's done mark) and a barrier,
    // so the dispatch's writes come after the copy. They follow the title's own barriers before this dispatch.
    void capture_before(UINT x, UINT y, UINT z, std::uint64_t args_va, std::uint64_t args_bytes = 0) {
        const pl6::frame_times::OutsideScope pl6_capture{pl6::frame_times::kCapture};  // PROJECTL6_FRAME_TIMES
        CsCaptureSlot slot;
        // The merged format (format 2): the plan's ranges copied by cs_capture_ranges.comp, one workgroup a range.
        if (console_cs_capture_merged_armed(compute_pipeline_)) {
            CsMergedPlan plan;
            frame_dump::cs_merged_plan(compute_.data.data(), x, y, z, args_va, args_bytes, plan);
            if (!console_cs_capture_merged(compute_pipeline_, std::move(plan), slot)) return;
            auto data = compute_.data;
            data[24] = std::uint32_t(slot.slot_address);
            data[25] = std::uint32_t(slot.slot_address >> 32);
            data[26] = slot.arena_size;
            data[29] = 0;
            const pl6::GlobalBarrier after{
                pl6::d3d12_sync::compute_shading,
                pl6::d3d12_sync::execute_indirect | pl6::d3d12_sync::compute_shading,
                pl6::d3d12_access::unordered_access,
                pl6::d3d12_access::indirect_argument | pl6::d3d12_access::unordered_access};
            const UINT groups = std::max<UINT>(1, slot.cap_words);
            bool ok = capture_gpu_images(slot.gpu_images, false);  // PROJECTL6_CS_CAPTURE_GPU_IMAGE_MB
            ok = ok && list_.dispatch({slot.pipeline, data, groups, 1, 1});
            ok = ok && list_.barrier(after);
            if (slot.after) {
                capture_after_pipeline_ = slot.pipeline;
                capture_after_data_ = data;
                capture_after_groups_ = groups;
                capture_after_images_ = std::move(slot.gpu_images);
                capture_after_pending_ = true;
                check(ok);
                return;
            }
            release_gpu_images(slot.gpu_images);
            data[29] = 1;
            ok = ok && list_.dispatch({slot.pipeline, data, 1, 1, 1});
            ok = ok && list_.barrier(after);
            check(ok);
            return;
        }
        if (!console_cs_capture_slot(compute_pipeline_, compute_.data.data(), x, y, z, args_va, slot)) return;
        auto data = compute_.data;
        data[24] = std::uint32_t(slot.slot_address);
        data[25] = std::uint32_t(slot.slot_address >> 32);
        data[26] = slot.arena_size;
        data[27] = std::uint32_t(args_va);
        data[28] = std::uint32_t(args_va >> 32);
        data[29] = 0;
        data[30] = slot.table_va;
        data[31] = slot.cap_words;
        const pl6::GlobalBarrier after{
            pl6::d3d12_sync::compute_shading,
            pl6::d3d12_sync::execute_indirect | pl6::d3d12_sync::compute_shading,
            pl6::d3d12_access::unordered_access,
            pl6::d3d12_access::indirect_argument | pl6::d3d12_access::unordered_access};
        bool ok = list_.dispatch({slot.pipeline, data, 17, 1, 1});
        ok = ok && list_.barrier(after);
        if (slot.after) {  // the copy after the dispatch and the done mark come in capture_after
            capture_after_pipeline_ = slot.pipeline;
            capture_after_data_ = data;
            capture_after_groups_ = 17;
            capture_after_pending_ = true;
            check(ok);
            return;
        }
        data[29] = 1;
        ok = ok && list_.dispatch({slot.pipeline, data, 1, 1, 1});
        ok = ok && list_.barrier(after);
        check(ok);
    }
    // PROJECTL6_CS_CAPTURE_AFTER: right after the captured dispatch (a barrier first), the V#s again, then the mark.
    void capture_after() {
        if (!capture_after_pending_) return;
        capture_after_pending_ = false;
        const pl6::GlobalBarrier barrier{
            pl6::d3d12_sync::all, pl6::d3d12_sync::compute_shading, pl6::d3d12_access::unordered_access,
            pl6::d3d12_access::unordered_access};
        auto data = capture_after_data_;
        data[29] = 2;
        bool ok = capture_gpu_images(capture_after_images_, true);  // before the mark
        release_gpu_images(capture_after_images_);
        ok = ok && list_.barrier(barrier);
        ok = ok && list_.dispatch({capture_after_pipeline_, data, capture_after_groups_, 1, 1});
        ok = ok && list_.barrier(barrier);
        data[29] = 1;
        ok = ok && list_.dispatch({capture_after_pipeline_, data, 1, 1, 1});
        ok = ok && list_.barrier(barrier);
        check(ok);
    }
    // PROJECTL6_CS_CAPTURE_GPU_IMAGE_MB: each image copied into the capture image buffer (mip 0, tight footprint of
    // GetCopyableFootprints), between two full barriers so every earlier write is in and later work waits. The copy
    // gives the image back its layouts (keep_layout), so the dispatch sees it as without the capture.
    bool capture_gpu_images(const std::vector<CsGpuImageCopy>& images, bool after) {
        if (images.empty()) return true;
        const pl6::GlobalBarrier full{pl6::d3d12_sync::all, pl6::d3d12_sync::all,
                                          pl6::d3d12_access::common, pl6::d3d12_access::common};
        bool ok = list_.barrier(full);
        for (const CsGpuImageCopy& g : images) {
            pl6::CopyTexture copy{};
            copy.dst = {static_cast<pl6::ResourceId>(g.buffer), true, 0, after ? g.after : g.before, g.width,
                        g.height, g.depth, g.row_pitch};
            copy.src = {resource_id(g.owner), false, 0, 0, 0, 0, 0, 0};
            copy.has_box = false;
            copy.keep_layout = true;
            ok = ok && list_.copy_texture(copy);
        }
        return ok && list_.barrier(full);
    }
    static void release_gpu_images(std::vector<CsGpuImageCopy>& images) {
        for (CsGpuImageCopy& g : images)
            if (g.owner) g.owner->Release();
        images.clear();
    }
    struct CaptureAfterScope {
        GraphicsCommandList* list;
        ~CaptureAfterScope() { list->capture_after(); }
    };
    // PROJECTL6_VRAM_MIRROR (console_vram_mirror_slot, vk/shaders/cs_vram_mirror.comp): before a listed program's
    // dispatch (after the title's barriers and the import of its tables), the variant page table refreshed (mode 1),
    // the V# pages copied into VRAM and the window header pointed at the variant (mode 2); after it (MirrorAfterScope,
    // once the capture's after copy is recorded) the header back, the changed dwords written back (mode 4).
    void mirror_before() {
        if (mirror_pending_ || type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE || !console_vram_mirror_wanted(compute_pipeline_))
            return;
        std::vector<std::uint64_t> pages;
        std::uint64_t vsharps = 0, skipped = 0;
        frame_dump::vram_mirror_plan(compute_.data.data(), pages, vsharps, skipped);
        VramMirrorSlot slot;
        if (!console_vram_mirror_slot(compute_pipeline_, std::move(pages), vsharps, skipped, slot)) return;
        auto data = compute_.data;
        data[24] = std::uint32_t(slot.slot_address);
        data[25] = std::uint32_t(slot.slot_address >> 32);
        data[26] = 1;
        data[27] = slot.full_table ? 1 : 0;
        const pl6::GlobalBarrier before{pl6::d3d12_sync::all, pl6::d3d12_sync::compute_shading,
                                            pl6::d3d12_access::unordered_access,
                                            pl6::d3d12_access::unordered_access};
        const pl6::GlobalBarrier into{
            pl6::d3d12_sync::compute_shading, pl6::d3d12_sync::all, pl6::d3d12_access::unordered_access,
            pl6::d3d12_access::indirect_argument | pl6::d3d12_access::unordered_access |
                pl6::d3d12_access::constant_buffer | pl6::d3d12_access::shader_resource};
        bool ok = list_.barrier(before);
        ok = ok && list_.dispatch({slot.pipeline, data, 1024, 1, 1});
        ok = ok && list_.barrier(before);
        data[26] = 2;
        ok = ok && list_.dispatch({slot.pipeline, data, slot.pages, 1, 1});
        ok = ok && list_.barrier(into);
        mirror_data_ = data;
        mirror_pipeline_ = slot.pipeline;
        mirror_groups_ = slot.pages;
        mirror_pending_ = ok;
        check(ok);
    }
    void mirror_after() {
        if (!mirror_pending_) return;
        mirror_pending_ = false;
        const pl6::GlobalBarrier from{pl6::d3d12_sync::all, pl6::d3d12_sync::compute_shading,
                                          pl6::d3d12_access::unordered_access,
                                          pl6::d3d12_access::unordered_access};
        const pl6::GlobalBarrier out{
            pl6::d3d12_sync::compute_shading, pl6::d3d12_sync::all, pl6::d3d12_access::unordered_access,
            pl6::d3d12_access::indirect_argument | pl6::d3d12_access::unordered_access |
                pl6::d3d12_access::constant_buffer | pl6::d3d12_access::shader_resource |
                pl6::d3d12_access::copy_source | pl6::d3d12_access::vertex_buffer |
                pl6::d3d12_access::index_buffer};
        auto data = mirror_data_;
        data[26] = 4;
        bool ok = list_.barrier(from);
        ok = ok && list_.dispatch({mirror_pipeline_, data, mirror_groups_, 1, 1});
        ok = ok && list_.barrier(out);
        check(ok);
    }
    struct MirrorAfterScope {
        GraphicsCommandList* list;
        ~MirrorAfterScope() { list->mirror_after(); }
    };
    bool mirror_pending_ = false;
    std::uintptr_t mirror_pipeline_ = 0;
    UINT mirror_groups_ = 0;
    decltype(compute_.data) mirror_data_{};
    bool capture_after_pending_ = false;
    std::uintptr_t capture_after_pipeline_ = 0;
    UINT capture_after_groups_ = 17;  // the legacy copy: 17; the merged one: a workgroup a range
    std::vector<CsGpuImageCopy> capture_after_images_;  // PROJECTL6_CS_CAPTURE_GPU_IMAGE_MB: copied again after it
    decltype(compute_.data) capture_after_data_{};

    // lib_cs_03138 loops s_ff1_i32_b32(cb[+0x24]) rounds: a null root constant buffer or a 0 dword there is ~4
    // billion rounds with a barrier each, a TDR. Each root descriptor's dword +0x24 is read (guarded) and the
    // dispatch warned about when it is 0 or the address null (first 16 cases, then powers of two).
    static bool read_dword_guarded(std::uint64_t va, std::uint32_t& out) {
        __try {
            out = *reinterpret_cast<const volatile std::uint32_t*>(va);
            return true;
        } __except (EXCEPTION_EXECUTE_HANDLER) {
            return false;
        }
    }
    // The GPU-hang guard for lib_cs_03138 / lib_cs_03141 (PROJECTL6_CS_GUARD=0 turns it off). Their only input is
    // user_data[5], a 32-bit VA of a table of 16-byte V#s (from the shader recompiler's reading of the shaders):
    // 03138: +0x00 heap (GPU r/w), +0x20 bucket heads, +0x40 constant buffer with the bucket count at +0x24 and the
    // bucket size at +0x28; 03141: the constant buffer at +0x60, headers in the heap at +0x00. A zero count makes
    // 03138 loop ~4 billion barrier rounds (s_ff1 of 0); a zero header makes 03141 loop forever: a TDR, the device
    // lost (Series S/X). At record time the dispatch is skipped when what the CPU can see already says it would
    // hang: a null table, a zero count or size (03138), or a heap whose first page cannot be imported for the GPU
    // (it would read the window's scratch page, zeros). 03141's heap headers are GPU-written, so the CPU's copy
    // is not checked (a stale zero would skip every frame). A heuristic: GPU-written values may change before the
    // dispatch runs. Logged (first 32, then powers of two), with the counts of checked and skipped dispatches.
    static bool v_sharp_base(std::uint64_t table, unsigned offset, std::uint64_t& base) {
        std::uint32_t w[2] = {};
        if (!console_arena_peek(table + offset, w, sizeof w)) return false;
        base = w[0] | (std::uint64_t(w[1] & 0xffff) << 32);
        return true;
    }
    static bool read_console_dword(std::uint64_t va, std::uint32_t& out) {
        if (va < (std::uint64_t(1) << 32) && console_arena_peek(va, &out, sizeof out)) return true;
        return va >= 0x10000 && read_dword_guarded(va, out);
    }
    // Hang inputs (always on, Series S runs 36-38: the device is lost right after the first lib_cs_03138 / 03141 /
    // 03146 chain, guards on or off). Each such dispatch's table and the words its loops read are kept: the first 8
    // are printed at record time, and the last 8 again when the device is lost (as the CPU sees them then), so a
    // zero count, size or heap header the GPU looped on shows, with whether the heap's page is imported for the GPU.
    struct HangInputs {
        int kind = 0;  // 1: 03138, 2: 03141, 3: 03146 (ExecuteIndirect)
        UINT x = 0, y = 0, z = 0;
        std::uint64_t table = 0, heap = 0, cb = 0, args = 0;
    };
    static std::mutex& hang_mutex() {
        static std::mutex m;
        return m;
    }
    static std::vector<HangInputs>& hang_ring() {
        static std::vector<HangInputs> v;
        return v;
    }
    static std::string hang_words(std::uint64_t va, unsigned count) {
        std::string s;
        char w[16];
        for (unsigned i = 0; i < count; ++i) {
            std::uint32_t v = 0;
            if (read_console_dword(va + 4 * i, v)) std::snprintf(w, sizeof w, " %08x", v);
            else std::snprintf(w, sizeof w, " ????????");
            s += w;
        }
        return s;
    }
    static void print_hang_inputs(const HangInputs& h, const char* when) {
        const bool imported = h.heap >= (std::uint64_t(1) << 32) ? console_import_title_va(h.heap, 256) : true;
        std::fprintf(stderr, "[rt] d3d12: hang inputs (%s): lib_cs_%s %ux%ux%u table 0x%llx heap 0x%llx (GPU import %s) "
                     "cbuffer 0x%llx args 0x%llx; heap +0:%s; cbuffer +0x20:%s; args:%s\n", when,
                     h.kind == 1 ? "03138" : h.kind == 2 ? "03141" : "(ExecuteIndirect)", h.x, h.y, h.z,
                     static_cast<unsigned long long>(h.table), static_cast<unsigned long long>(h.heap),
                     imported ? "ok" : "FAILED", static_cast<unsigned long long>(h.cb),
                     static_cast<unsigned long long>(h.args), hang_words(h.heap, 8).c_str(),
                     h.cb ? hang_words(h.cb + 0x20, 4).c_str() : " -", h.args ? hang_words(h.args, 3).c_str() : " -");
        if (h.kind == 2 && h.cb) {
            // 03141's walk (cs_heap_compact.comp): +0x0c shift, +0x10 extra, +0x14 tag size H, +0x18 first block FS,
            // +0x1c last footer FE, +0x20 cap; and the heap words at FS and FE, where its two walks start.
            std::uint32_t fs = 0, fe = 0;
            const bool known = read_console_dword(h.cb + 0x18, fs) && read_console_dword(h.cb + 0x1c, fe);
            std::fprintf(stderr, "[rt] d3d12: hang inputs (%s): lib_cs_03141 cbuffer +0x0c (shift extra H FS FE cap):%s; "
                         "heap at FS:%s; heap at FE:%s\n", when, hang_words(h.cb + 0x0c, 6).c_str(),
                         known ? hang_words(h.heap + (fs & ~3u), 2).c_str() : " -",
                         known ? hang_words(h.heap + (fe & ~3u), 2).c_str() : " -");
        }
    }
    void note_hang_inputs(int kind, UINT x, UINT y, UINT z, std::uint64_t args) {
        if (compute_.data.size() <= 5) return;
        HangInputs h;
        h.kind = kind;
        h.x = x, h.y = y, h.z = z;
        h.table = compute_.data[5];
        h.args = args;
        if (h.table) {
            v_sharp_base(h.table, 0x00, h.heap);
            v_sharp_base(h.table, kind == 1 ? 0x40 : 0x60, h.cb);
        }
        static std::atomic<unsigned> shown{0};
        if (shown.fetch_add(1, std::memory_order_relaxed) < 8) print_hang_inputs(h, "recorded");
        static const bool installed = [] {
            pl6::VulkanContext::device_lost_inputs = [] {
                std::vector<HangInputs> copy;
                {
                    std::lock_guard lock(hang_mutex());
                    copy = hang_ring();
                }
                for (const HangInputs& k : copy) print_hang_inputs(k, "at the loss");
            };
            return true;
        }();
        (void)installed;
        std::lock_guard lock(hang_mutex());
        auto& ring = hang_ring();
        if (ring.size() >= 8) ring.erase(ring.begin());
        ring.push_back(h);
    }

    // PROJECTL6_CS_03141_NATIVE=skip (the default): lib_cs_03141 / 03093, the heap compaction's planning pass, is not
    // recorded, as PROJECTL6_SKIP_CS=lib_cs_03141 did in run 40 (no device loss there). Its arguments for the copy pass
    // (lib_cs_03146, ExecuteIndirect) stay what the title put there, 0 groups: the heap is not compacted, a plan the
    // console can also make. Runs 42-44 lost the device inside this dispatch with the native module, a 100 ms time
    // guard in it included (run 44); the translated module lost it in runs 36-39. =1: the native module
    // (cs_heap_compact.comp), =0: the translated one.
    static bool skip_heap_compaction() {
        static const bool skip = [] {
            char v[8] = {};
            const bool set = pl6_env::GetA("PROJECTL6_CS_03141_NATIVE", v, sizeof v) != 0;
            const bool yes = !set || (v[0] != '0' && v[0] != '1');
            std::fprintf(stderr, "[rt] d3d12: lib_cs_03141 (heap compaction plan) %s\n",
                         yes ? "dispatches are skipped (PROJECTL6_CS_03141_NATIVE=skip, the default; =1 native module, "
                               "=0 translation)"
                             : v[0] == '1' ? "runs as the native module (PROJECTL6_CS_03141_NATIVE=1)"
                                           : "runs translated (PROJECTL6_CS_03141_NATIVE=0)");
            return yes;
        }();
        if (skip) {
            static std::atomic<unsigned> n{0};
            const unsigned k = n.fetch_add(1, std::memory_order_relaxed) + 1;
            if (k <= 4 || (k & (k - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: lib_cs_03141 dispatch #%u skipped (no heap compaction)\n", k);
        }
        return skip;
    }

    bool loop_guard_skips(int kind, UINT x, UINT y, UINT z) {
        static const bool on = [] {
            const char* v = pl6_env::getenv("PROJECTL6_CS_GUARD");
            return !v || v[0] != '0';
        }();
        if (!on || compute_.data.size() <= 5) return false;
        static std::atomic<unsigned> checked{0}, skipped{0};
        const unsigned c = checked.fetch_add(1, std::memory_order_relaxed) + 1;
        const bool report = c <= 4 || (c & (c - 1)) == 0;  // the periodic "checked" line below
        const std::uint64_t table = compute_.data[5];
        const char* why = nullptr;
        std::uint64_t heap = 0, cb = 0;
        std::uint32_t count = 0, size = 0, header = 0;
        if (!table) {
            why = "a null descriptor table";
        } else if (!v_sharp_base(table, 0x00, heap) || !v_sharp_base(table, kind == 1 ? 0x40 : 0x60, cb)) {
            why = "an unreadable descriptor table";
        } else if (kind == 1 && read_console_dword(cb + 0x24, count) && count == 0) {
            why = "a zero bucket count (constant buffer +0x24)";
        } else if (kind == 1 && read_console_dword(cb + 0x28, size) && size == 0) {
            why = "a zero bucket size (constant buffer +0x28)";
        } else if (heap >= (std::uint64_t(1) << 32) && !console_import_title_va(heap, 256)) {
            why = "a heap the GPU cannot reach (its page is not imported: it would read zeros)";
        }
        if (!why) {
            if (report)
                std::fprintf(stderr, "[rt] d3d12: CS guard: lib_cs_%s dispatch %ux%ux%u passed (%u checked, %u skipped): "
                             "table 0x%llx heap 0x%llx cbuffer 0x%llx count %u size %u\n",
                             kind == 1 ? "03138" : "03141", x, y, z, c, skipped.load(std::memory_order_relaxed),
                             static_cast<unsigned long long>(table), static_cast<unsigned long long>(heap),
                             static_cast<unsigned long long>(cb), count, size);
            return false;
        }
        const unsigned n = skipped.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 32 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: CS guard: lib_cs_%s dispatch %ux%ux%u skipped (#%u of %u checked): %s; "
                         "table 0x%llx heap 0x%llx cbuffer 0x%llx count %u size %u header 0x%x\n",
                         kind == 1 ? "03138" : "03141", x, y, z, n, checked.load(std::memory_order_relaxed), why,
                         static_cast<unsigned long long>(table), static_cast<unsigned long long>(heap),
                         static_cast<unsigned long long>(cb), count, size, header);
        return true;
    }

    void warn_cbuffer_loop(UINT x, UINT y, UINT z) {
        static std::atomic<unsigned> checked{0}, bad{0};
        const unsigned n = checked.fetch_add(1, std::memory_order_relaxed) + 1;
        bool zero = false;
        std::string what;
        char line[160];
        for (const auto& p : compute_.layout->parameters) {
            const std::uint32_t at = p.compute_offset;
            if (p.type != rt::rootsig::ParamType::Descriptor || at == rt::rootsig::kNoSgpr ||
                at + 1 >= compute_.data.size())
                continue;
            const std::uint64_t va = compute_.data[at] | (std::uint64_t(compute_.data[at + 1]) << 32);
            std::uint32_t v = 0;
            const bool read = va >= 0x10000 && read_dword_guarded(va + 0x24, v);
            if (!va || (read && v == 0)) zero = true;
            std::snprintf(line, sizeof line, " [sgpr %u: 0x%llx, +0x24 %s0x%x]", at, static_cast<unsigned long long>(va),
                          read ? "" : "unreadable ", v);
            what += line;
        }
        if (what.empty()) what = " (no root descriptor: the constant buffer comes through a table, not checked)";
        if (zero) {
            const unsigned b = bad.fetch_add(1, std::memory_order_relaxed) + 1;
            if (b <= 16 || (b & (b - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: WARNING lib_cs_03138 dispatch %ux%ux%u with a null or zero constant "
                                     "buffer (s_ff1 of 0 loops ~4 billion rounds, a TDR); case #%u:%s\n",
                             x, y, z, b, what.c_str());
        } else if (n <= 4) {
            std::fprintf(stderr, "[rt] d3d12: lib_cs_03138 dispatch %ux%ux%u, constant buffers:%s\n", x, y, z,
                         what.c_str());
        }
    }

    // The views block a draw records. Rebuilt only when the render targets or the bound vertex buffers change.
    const std::shared_ptr<const pl6::DrawViews>& draw_views() {
        if (draw_views_stale_ || !draw_views_) {
            auto views = std::make_shared<pl6::DrawViews>();
            views->render_targets = render_targets_;
            views->vertex_buffers = vertex_buffers_;
            views->render_target_count = render_target_count_;
            draw_views_ = std::move(views);
            draw_views_stale_ = false;
        }
        return draw_views_;
    }

    // A draw needs a graphics pipeline, a graphics root signature and a topology.
    void record_draw(bool indexed, UINT count, UINT instances, UINT first, INT base_vertex, UINT first_instance,
                     std::shared_ptr<const pl6::ExecuteIndirect> indirect = {}, bool mesh = false) {
        if (graphics_pipeline_ && console_pipeline_tagged(graphics_pipeline_)) {
            static std::atomic<int> seen{0};
            if (const int n = seen.fetch_add(1); n < 40 || n % 100 == 0)
                std::fprintf(stderr, "[rt] d3d12: tagged pipeline draw %d (%s): layout %d topology %u viewport %gx%g rts %u rt0 %p\n",
                             n, console_pipeline_tag_name(graphics_pipeline_), graphics_.layout ? 1 : 0, unsigned(topology_), viewport_.width, viewport_.height,
                             render_target_count_, reinterpret_cast<void*>(render_targets_[0].resource));
        }
        if (!graphics_pipeline_ || !graphics_.layout || (!topology_ && !mesh)) return check(false);
        // No viewport (never set, or unbound with RSSetViewports(0)) or an empty one: D3D12 rasterizes nothing,
        // and Vulkan forbids a 0x0 viewport, so the draw is not recorded.
        if (!(viewport_.width > 0) || !(viewport_.height > 0)) return;
        if (e5_slot_ >= 0) console_e5_target_draw(e5_slot_, graphics_pipeline_);  // PROJECTL6_E5_RENDER_TARGET
        auto data = graphics_.data;
        if (mesh && console_graphics_layout()) mesh_root_base(data);
        if (console_graphics_layout()) {
            // The system SGPRs below the root arguments (console_graphics_layout): s[0:1] the vertex-buffer V#
            // table, s2 the base vertex (the first vertex of a draw without indices), s3 the first instance. The
            // translated VS's v0 is zero-based (VertexIndex - BaseVertex), as the hardware's, so the program adds s2.
            const std::uint64_t table = console_vertex_table(vertex_buffers_.data(), vertex_buffers_.size());
            data[0] = std::uint32_t(table);
            data[1] = std::uint32_t(table >> 32);
            data[2] = indexed ? std::uint32_t(base_vertex) : first;
            data[3] = first_instance;
            // The V#s in the root tables (one dword each from s8) may point at the title's own heap pages.
            static const bool import_tables = [] {
                const char* v = pl6_env::getenv("PROJECTL6_IMPORT_TABLE_BUFFERS");
                return !v || v[0] != '0';
            }();
            if (import_tables) {
                import_graphics_tables(data);
                diagnose_draw_views(data, indirect ? "indirect" : mesh ? "mesh" : "direct");
                // The vertex buffers are read through their V#s (the vertex table), so through the window too.
                static std::uint64_t last_va[4] = {};
                for (std::size_t k = 0; k < vertex_buffers_.size() && k < 4; ++k) {
                    const auto& vb = vertex_buffers_[k];
                    if (!vb.va || vb.va == last_va[k]) continue;
                    last_va[k] = vb.va;
                    const bool ok = console_import_title_va(vb.va, vb.size);
                    static std::atomic<int> failed{0};
                    if (!ok && failed.fetch_add(1) < 16)
                        std::fprintf(stderr, "[rt] d3d12: vertex buffer 0x%llx (%u bytes) not imported into the window\n",
                                     static_cast<unsigned long long>(vb.va), vb.size);
                }
            }
            probe_draw(indexed, count, instances, first, base_vertex, data);
            if (render_target_count_ && render_targets_[0].resource && console_pipeline_tagged(graphics_pipeline_)) {
                pl6::debug_present_override.store(render_targets_[0].resource);
                static std::atomic<int> tagged_dumps{0};
                if (const int n = tagged_dumps.fetch_add(1); n < 8 || n % 500 == 0) {
                    std::uint32_t t[8] = {};
                    console_arena_peek(data[8], t, sizeof t);
                    const std::uint64_t base = std::uint64_t(t[0]) | (std::uint64_t(t[1] & 0xffff) << 32);
                    float m[16] = {};
                    SIZE_T got = 0;
                    if (base) ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(base), m, sizeof m, &got);
                    std::fprintf(stderr,
                                 "[rt] d3d12: tagged draw %d (%u x %u, rt 0x%llx, vp %gx%g at %g,%g): s8..s11 %x %x %x %x, "
                                 "table %08x %08x %08x %08x, V# data %g %g %g %g | %g %g %g %g | %g %g %g %g | %g %g %g %g\n",
                                 n, count, instances, static_cast<unsigned long long>(render_targets_[0].resource),
                                 viewport_.width, viewport_.height, viewport_.x, viewport_.y, data[8], data[9], data[10],
                                 data[11], t[0], t[1], t[2], t[3], m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8],
                                 m[9], m[10], m[11], m[12], m[13], m[14], m[15]);
                    const auto& vb = vertex_buffers_[0];
                    std::uint32_t v[12] = {};
                    if (vb.va)
                        ReadProcessMemory(GetCurrentProcess(),
                                          reinterpret_cast<const void*>(vb.va + std::uint64_t(indexed ? base_vertex : first) * vb.stride),
                                          v, sizeof v, &got);
                    float vf[12];
                    std::memcpy(vf, v, sizeof v);
                    std::fprintf(stderr,
                                 "[rt] d3d12:   vb0 0x%llx size %u stride %u (vertex table 0x%llx): %08x %08x %08x(%g) "
                                 "%08x(%g) | %08x %08x %08x(%g) %08x(%g) | index %s 0x%llx\n",
                                 static_cast<unsigned long long>(vb.va), vb.size, vb.stride,
                                 static_cast<unsigned long long>(table), v[0], v[1], v[2], vf[2], v[3], vf[3], v[4], v[5],
                                 v[6], vf[6], v[7], vf[7], indexed ? "yes" : "no",
                                 static_cast<unsigned long long>(index_.va));
                    if (indexed && index_.va) {
                        std::uint32_t ix[8] = {};
                        const unsigned isize = index_.format == 42 ? 4 : 2;
                        ReadProcessMemory(GetCurrentProcess(),
                                          reinterpret_cast<const void*>(index_.va + std::uint64_t(first) * isize), ix,
                                          sizeof ix, &got);
                        const auto* h = reinterpret_cast<const std::uint16_t*>(ix);
                        std::fprintf(stderr,
                                     "[rt] d3d12:   ib size %u format %u first %u base_vertex %d: u16 %u %u %u %u %u %u "
                                     "| u32 %u %u %u | scissor %d,%d..%d,%d depth 0x%llx rts %u\n",
                                     index_.size, index_.format, first, base_vertex, h[0], h[1], h[2], h[3], h[4], h[5],
                                     ix[0], ix[1], ix[2], scissor_.left, scissor_.top, scissor_.right, scissor_.bottom,
                                     static_cast<unsigned long long>(depth_.resource), render_target_count_);
                    }
                }
            }
            static std::atomic<int> shown{0};
            if (const int n = shown.fetch_add(1); n < 8 || n % 2000 < 2)
                std::fprintf(stderr,
                             "[rt] d3d12: console draw (%u x %u): table 0x%llx vb0 0x%llx size %u stride %u, s2 %u, s8..s11 "
                             "0x%x 0x%x 0x%x 0x%x\n",
                             count, instances, static_cast<unsigned long long>(table),
                             static_cast<unsigned long long>(vertex_buffers_[0].va), vertex_buffers_[0].size,
                             vertex_buffers_[0].stride, data[2], data[8], data[9], data[10], data[11]);
            // PROJECTL6_CONSOLE_DRAW_DUMP: the first vertices and the table's first descriptors, as the GPU will read them.
            static const bool dump = pl6_env::getenv("PROJECTL6_CONSOLE_DRAW_DUMP") != nullptr;
            if (dump && shown.load() <= 8) {
                std::uint32_t v[18] = {};
                SIZE_T got = 0;
                const auto& vb = vertex_buffers_[0];
                if (vb.va && ReadProcessMemory(GetCurrentProcess(),
                                               reinterpret_cast<const void*>(vb.va + std::uint64_t(first) * vb.stride),
                                               v, sizeof v, &got)) {
                    std::string line;
                    char item[48];
                    for (int k = 0; k < 18; ++k) {
                        float f;
                        std::memcpy(&f, &v[k], 4);
                        std::snprintf(item, sizeof item, " %08x(%g)", v[k], f);
                        line += item;
                    }
                    std::fprintf(stderr, "[rt] d3d12: console draw vb0[first..]:%s\n", line.c_str());
                }
                std::uint32_t t[16] = {};
                if (data[9] == 0 && console_arena_peek(data[8], t, sizeof t))
                    std::fprintf(stderr,
                                 "[rt] d3d12: console draw table@s8: %08x %08x %08x %08x %08x %08x %08x %08x | %08x "
                                 "%08x %08x %08x %08x %08x %08x %08x\n",
                                 t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10], t[11], t[12],
                                 t[13], t[14], t[15]);
                if (data[9] == 0 && console_arena_peek(data[8] + 0x20, t, 32))
                    std::fprintf(stderr, "[rt] d3d12: console draw table@s8+0x20: %08x %08x %08x %08x %08x %08x %08x %08x\n",
                                 t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
                if (data[9] == 0 && console_arena_peek(data[8] + 0x20, t, 32))
                    console_arena_peek(0, t, 0xFFFF'FFFF);  // the image table's view of that T#
            }
            // The same for the draws into a presented resource (the final composite), the first few.
            static std::atomic<int> composite_dumps{0};
            if (dump && render_target_count_ && pl6::replay_is_presented(render_targets_[0].resource) &&
                [] { const int n = composite_dumps.fetch_add(1); return n < 6 || n % 200 == 0; }()) {
                std::uint32_t t[8] = {};
                if (console_arena_peek(data[8] + 0x20, t, 32)) {
                    std::fprintf(stderr, "[rt] d3d12: composite draw s8 0x%x T#@+0x20: %08x %08x %08x %08x %08x %08x %08x %08x\n",
                                 data[8], t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
                    console_arena_peek(0, t, 0xFFFF'FFFF);
                } else {
                    std::fprintf(stderr, "[rt] d3d12: composite draw s8 0x%x: table outside the arena\n", data[8]);
                }
            }
        }
        if (pl6::texture_wb::g_count.load(std::memory_order_relaxed)) {  // PROJECTL6_TEXTURE_WB_DIAG
            for (UINT k = 0; k < render_target_count_ && k < 8; ++k)
                pl6::texture_wb::note_write(render_targets_[k].resource, pl6::texture_wb::kDrawTarget,
                                                graphics_pipeline_);
            pl6::texture_wb::note_write(depth_.resource, pl6::texture_wb::kDrawDepth, graphics_pipeline_);
        }
        if (g_rt_watch_count.load(std::memory_order_relaxed))
            for (UINT k = 0; k < render_target_count_ && k < 8; ++k)
                if (render_targets_[k].resource && rt_watched(render_targets_[k].resource))
                    console_rt_watch_event(render_targets_[k].resource, "draw into it recorded (replay outcome logged separately)",
                                           "rt" + std::to_string(k) + " [" + console_pipeline_info(graphics_pipeline_) + "]");
        if (pl6::debug_view::on())  // PROJECTL6_DEBUG_VIEW: which targets this frame draws into
            pl6::debug_view::note_draw(render_targets_.data(), render_target_count_, depth_.resource);
        pl6::Draw draw{graphics_pipeline_, data, draw_views(), depth_, mesh ? pl6::IndexBufferView{} : index_,
                           mesh ? 0u : topology_, viewport_, scissor_, blend_factor_, front_stencil_ref_,
                           back_stencil_ref_, indexed, count, instances, first, base_vertex, first_instance};
        draw.mesh = mesh;
        draw.depth_bounds_min = depth_bounds_min_;
        draw.depth_bounds_max = depth_bounds_max_;
        draw.indirect = std::move(indirect);
        draw.heap_sgpr = heap_bases_on() ? graphics_.heap_at : 0;
        draw.heap_bases = heap_bases_;
        check_heap_abi(graphics_pipeline_, graphics_, false);
        if (mesh && mesh_draw_filter(draw)) return;
        draw.pl6_record = console_table_drift_record(this, graphics_pipeline_, data.data(), false, mesh);  // PROJECTL6_DRAW_RECORD
        check(list_.draw(std::move(draw)));
    }
};

}  // namespace
}  // namespace rt::d3d12
