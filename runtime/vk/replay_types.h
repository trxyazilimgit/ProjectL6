#pragma once

#include "replay_sync.h"

namespace pl6 {

// PROJECTL6_QUERY_POOL_REUSE (default on; =0 creates and destroys the segment query pools of every submission, as before):
// a submission's segment pools come from this shelf and go back to it when the last holder lets go, which is when
// they would have been destroyed (the slot that used them finished, no heap result names them). Each segment is reset
// in the command buffer before its query begins, so a reused pool records exactly what a new one would. Capacities
// are powers of two (64 at least) so pools fit later submissions; at most kMaxFree wait on the shelf.
struct QueryPoolShelf {
    struct Entry {
        VkQueryType type = VK_QUERY_TYPE_OCCLUSION;
        VkQueryPipelineStatisticFlags flags = 0;
        std::uint32_t capacity = 0;
        VkQueryPool pool = VK_NULL_HANDLE;
    };
    static constexpr std::size_t kMaxFree = 64;
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkCreateQueryPool create = nullptr;
    PFN_vkDestroyQueryPool destroy = nullptr;
    std::mutex mutex;
    std::vector<Entry> shelved;

    static bool on() {
        static const bool enabled = [] {
            const char* v = pl6_env::getenv("PROJECTL6_QUERY_POOL_REUSE");
            return !(v && v[0] == '0');
        }();
        return enabled;
    }
    // A pool of `count` queries or more: the smallest that fits from the shelf, else a new one.
    bool take(VkQueryType type, VkQueryPipelineStatisticFlags flags, std::uint32_t count, Entry& out) {
        {
            std::lock_guard lock(mutex);
            std::size_t best = shelved.size();
            for (std::size_t i = 0; i < shelved.size(); ++i)
                if (shelved[i].type == type && shelved[i].flags == flags && shelved[i].capacity >= count &&
                    (best == shelved.size() || shelved[i].capacity < shelved[best].capacity))
                    best = i;
            if (best != shelved.size()) {
                out = shelved[best];
                shelved[best] = shelved.back();
                shelved.pop_back();
                return true;
            }
        }
        std::uint32_t capacity = 64;
        while (capacity < count && capacity < 0x80000000u) capacity <<= 1;
        if (capacity < count) capacity = count;
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = type;
        info.queryCount = capacity;
        info.pipelineStatistics = flags;
        out = {type, flags, capacity, VK_NULL_HANDLE};
        return create(device, &info, nullptr, &out.pool) == VK_SUCCESS;
    }
    void give(const Entry& entry) {
        if (!entry.pool) return;
        {
            std::lock_guard lock(mutex);
            if (shelved.size() < kMaxFree) {
                shelved.push_back(entry);
                return;
            }
        }
        destroy(device, entry.pool, nullptr);
    }
    QueryPoolShelf() = default;
    QueryPoolShelf(const QueryPoolShelf&) = delete;
    QueryPoolShelf& operator=(const QueryPoolShelf&) = delete;
    ~QueryPoolShelf() {
        for (const auto& entry : shelved) destroy(device, entry.pool, nullptr);
    }
};

// Each physical slot records one non-overlapping interval. Logical queries can share slots.
struct OcclusionSegmentPool {
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkDestroyQueryPool destroy = nullptr;
    VkQueryPool pool = VK_NULL_HANDLE;
    // Pipeline-statistics segments only: a second pool with the counters a mesh draw allows (D3D-291), and for each
    // segment index whether it runs there. Empty when no segment of the submission holds a mesh draw.
    VkQueryPool mesh_pool = VK_NULL_HANDLE;
    std::vector<std::uint8_t> mesh;
    // PROJECTL6_QUERY_POOL_REUSE: the shelf the pools go back to (null: they are destroyed), and what they are.
    std::shared_ptr<QueryPoolShelf> shelf;
    QueryPoolShelf::Entry pool_entry, mesh_entry;

    OcclusionSegmentPool() = default;
    OcclusionSegmentPool(const OcclusionSegmentPool&) = delete;
    OcclusionSegmentPool& operator=(const OcclusionSegmentPool&) = delete;
    ~OcclusionSegmentPool() {
        if (shelf) {
            if (pool) shelf->give(pool_entry);
            if (mesh_pool) shelf->give(mesh_entry);
            return;
        }
        if (pool) destroy(device, pool, nullptr);
        if (mesh_pool) destroy(device, mesh_pool, nullptr);
    }
};

struct OcclusionResult {
    std::shared_ptr<const OcclusionSegmentPool> segments;
    std::uint32_t first = 0;
    std::uint32_t count = 0;
};

// A D3D12 query heap on Vulkan. The host tracks which queries hold a result. A resolve of a query that
// was never ended writes zeros instead of waiting on it.
struct QueryPool {
    // Null for a stream-output statistics heap: the layer has no stream output (PSOs with StreamOutput entries are
    // refused), so every SO_STATISTICS_STREAMn query counts 0 written and 0 needed, and a resolve fills zeros.
    VkQueryPool pool = VK_NULL_HANDLE;
    std::uint32_t heap_type = 0;  // d3d12_query_heap
    std::uint32_t count = 0;
    bool precise = false;         // occlusionQueryPrecise: D3D12_QUERY_TYPE_OCCLUSION counts exact samples
    std::vector<bool> ended;
    std::unordered_map<std::uint32_t, OcclusionResult> occlusion;
};

// A compute pipeline as replay needs it. code_base is the console VA of the shader's FSSM blob (push-constant
// dwords 34-35), 0 when the shader does not read it.
struct ComputePipeline {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::uint64_t code_base = 0;
    VkDescriptorSet bindless_set = VK_NULL_HANDLE;  // set 0 of the layout, bound at every dispatch; null: none
    // A pipeline whose driver compile is deferred to its first dispatch (PROJECTL6_LAZY_PIPELINES): null `pipeline`,
    // and this builds it (once; the owner keeps and destroys what it returns).
    std::function<VkPipeline()> build;
    // A deferred pipeline's name (the PSO's, it lives as long as the PSO), for the wait and skip lines; may be null.
    const std::string* name = nullptr;
    // PROJECTL6_COMPUTE_WAIT_BUDGET_MS: the deferred pipeline if it is built, without waiting; with true, its build is
    // started in the background first (once; the PSO stays alive for it). Null when there is no such path.
    std::function<VkPipeline(bool start)> poll;
    // The pipeline LRU (PROJECTL6_DRIVER_CODE_CAP_MB): when a replay last resolved it (submit_log::now_ms, as bits of
    // a double), shared with the owner, which may evict a deferred pipeline that has not been used for a while.
    std::shared_ptr<std::atomic<std::uint64_t>> last_use;
    // PROJECTL6_PIPELINE_PRELOAD (d3d12/vk/device_vk.cpp, ComputePreload): what the preload did with this deferred
    // pipeline (PreloadState), shared with the owner; null when the preload does not know it. Read for the wait lines.
    std::shared_ptr<std::atomic<std::uint8_t>> preload;
};

// The states of ComputePipeline::preload.
enum PreloadState : std::uint8_t {
    preload_none = 0,      // not in used_order.txt, or the preload is off
    preload_queued = 1,    // waiting for its turn (window, caps, a title wait)
    preload_building = 2,  // a preload worker builds it now (a submission that needs it waits for that same build)
    preload_built = 3,     // built ahead of its first use
    preload_left = 4,      // left to its first use: not in the cache (PROJECTL6_PIPELINE_PRELOAD_COMPILE=0), a cap, expired
};

// PROJECTL6_COMPUTE_WAIT_BUDGET_MS (default 0: off): how long a submission waits for the deferred compute pipelines it
// needs now. Those not built by then keep building in the background, and this submission skips the dispatches
// that use them (see prepare). 0 waits for every one, as before.
// PROJECTL6_PIPELINE_WAIT_BUDGET_MS (default 0: wait as before): the same for graphics pipeline variants (the D3D12 layer's
// PipelineState::variant_within_budget): a draw whose variant is still compiling after the budget is skipped this
// frame (prepare). Compute dispatches are never skipped by it unless PROJECTL6_PIPELINE_WAIT_BUDGET_COMPUTE=1, which makes it
// PROJECTL6_COMPUTE_WAIT_BUDGET_MS's value when that is not set.
inline unsigned pipeline_wait_budget_ms() {
    static const unsigned ms = [] {
        const char* v = pl6_env::getenv("PROJECTL6_PIPELINE_WAIT_BUDGET_MS");
        return v ? unsigned(std::strtoul(v, nullptr, 10)) : 0u;
    }();
    return ms;
}
inline unsigned compute_wait_budget_ms() {
    static const unsigned ms = [] {
        if (const char* v = pl6_env::getenv("PROJECTL6_COMPUTE_WAIT_BUDGET_MS")) return unsigned(std::strtoul(v, nullptr, 10));
        const char* c = pl6_env::getenv("PROJECTL6_PIPELINE_WAIT_BUDGET_COMPUTE");
        return c && c[0] == '1' ? pipeline_wait_budget_ms() : 0u;
    }();
    return ms;
}

// A dispatch skipped because its deferred pipeline was not ready within the budget: each pipeline is logged once.
inline void note_skipped_compute(const ComputePipeline& pipeline, bool indirect) {
    static std::mutex mutex;
    static std::set<const void*> seen;
    static std::atomic<std::uint64_t> skipped{0};
    const std::uint64_t n = skipped.fetch_add(1, std::memory_order_relaxed) + 1;
    std::lock_guard lock(mutex);
    if (seen.insert(pipeline.name ? static_cast<const void*>(pipeline.name) : &pipeline).second)
        std::fprintf(stderr, "[rt] replay: %s %s skipped: its deferred pipeline is still building "
                             "(PROJECTL6_COMPUTE_WAIT_BUDGET_MS; %llu skipped so far)\n",
                     indirect ? "ExecuteIndirect dispatch" : "dispatch", pipeline.name ? pipeline.name->c_str() : "?",
                     static_cast<unsigned long long>(n));
}

// A graphics pipeline as replay needs it: the formats its attachments must have and which vertex-input slots it
// reads. code_base: as for compute (one per pipeline; two stages that both read theirs are refused, question 14).
struct GraphicsPipeline {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkShaderStageFlags push_stages = 0;   // the layout's push-constant range; vkCmdPushConstants must name the same
    std::uint64_t code_base = 0;
    VkDescriptorSet bindless_set = VK_NULL_HANDLE;  // set 0 of the layout, bound at every draw; null: none
    std::vector<VkFormat> color_formats;  // by render-target slot
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags depth_aspects = 0;
    std::uint32_t vertex_slots = 0;       // bit per input slot the input layout uses
    std::uint32_t zero_step_slots = 0;    // per-instance slots with InstanceDataStepRate 0: stride 0 at draw time
    std::uint32_t strip_cut = 0;          // D3D12_INDEX_BUFFER_STRIP_CUT_VALUE (0: off, 1: 0xFFFF, 2: 0xFFFFFFFF)
    bool mesh = false;                    // a mesh shader instead of a vertex shader: drawn by DispatchMesh only
    // The same pipeline with some attachment formats VK_FORMAT_UNDEFINED, for a draw that leaves those slots
    // unbound (D3D12 allows it; dynamic rendering needs the formats to agree). Bit i: colour slot i, bit 8: depth
    // and stencil. Null when it cannot be built.
    static constexpr std::uint32_t unbound_depth = 1u << 8;
    std::function<VkPipeline(std::uint32_t unbound)> variant;
    // A console pipeline-library PSO (device slot 57) names no attachment formats: on AMD hardware the formats belong
    // to the bound targets, not the PSO. Such a pipeline is drawn with the formats of the targets bound at the draw,
    // through format_variant (colour formats by slot, VK_FORMAT_UNDEFINED where unbound; the depth format or
    // VK_FORMAT_UNDEFINED).
    bool formats_from_targets = false;
    std::function<VkPipeline(const std::vector<VkFormat>& colors, VkFormat depth, bool rect_list)> format_variant;
    // Optional: start building that variant (format_variant's or variant's) on the pipeline workers and return at
    // once; nothing when it is built or being built. VulkanContext::prebuild_graphics posts every variant a
    // submission needs before it waits for any, outside the replay's locks.
    std::function<void(const std::vector<VkFormat>& colors, VkFormat depth, bool rect_list)> format_variant_post;
    std::function<void(std::uint32_t unbound)> variant_post;
    // The console's rectangle lists (topology 0x11, vk/spirv/rect_list_gs.h): a variant with a geometry stage that emits
    // each three-vertex rectangle whole. Set when the vertex shader's outputs allow one; `variant` takes the bit
    // with the unbound slots, `format_variant` its own flag.
    // The PSO's depth-bounds test is on (PROJECTL6_DEPTH_BOUNDS): the bounds are dynamic state, set per draw.
    bool depth_bounds = false;
    static constexpr std::uint32_t console_rect_list = 0x11;
    static constexpr std::uint32_t rect_list_bit = 1u << 30;
    bool rect_list = false;
    // Built on first draw (variant(0)) instead of at creation (PROJECTL6_LAZY_PIPELINES): the title creates tens of
    // thousands of graphics PSOs while it boots, precompiled on the console, and compiling each there holds it.
    bool lazy = false;
    std::uint32_t samples = 1;  // rasterizationSamples; every bound attachment must have this count
    const std::string* name = nullptr;  // "vs=<shader> ps=<shader>" (the PSO's, it lives as long as the PSO); may be null
};

// The 144-byte push-constant block every translated shader declares: s0..s31, heap base, code base.
struct ShaderUserData {
    std::uint32_t s[32];
    std::uint64_t heap_base;
    std::uint64_t code_base;
};
static_assert(sizeof(ShaderUserData) == 144);

// A host read of a small CPU-written input either succeeds, names no VA, or names GPU-written memory. The last is a
// capability limit, not bad contents: DEFAULT and READBACK bytes may still be stale while replay prepares a command.
enum class HostReadStatus { ok, absent, not_cpu_written };

// Diagnostic: the command prepare() last started on (its variant index in Command and its position in the list),
// read by the D3D12 queue when a list is refused, to name the command that failed.
inline std::atomic<int> replay_last_kind{-1};
inline std::atomic<std::size_t> replay_last_index{0};
inline std::atomic<int> replay_draw_fail_line{0};
inline std::atomic<const char*> replay_draw_fail_reason{""};  // prepare_draw's unresolved_resource cause
struct Draw;
// Diagnostic (set by the D3D12 device): each prepared draw's outcome, nullptr for replayed, else why it was dropped
// (replay_draw_fail_reason) with the prepare_draw line. For the dropped-draw log and the rt-watch lines.
inline void (*replay_draw_outcome_hook)(const Draw& draw, const char* dropped, int line) = nullptr;
// What a graphics pipeline's variant callbacks return while the variant is compiled in the background: the draw is
// skipped as one with an unresolved resource (PROJECTL6_SKIP_UNRESOLVED_DRAWS) until it exists. Never bound.
inline const VkPipeline kPipelinePending = reinterpret_cast<VkPipeline>(std::uintptr_t(1));
inline std::atomic<std::uint64_t> replay_pending_pipeline_draws{0};
// Diagnostic: the resources the title last presented (xbox_present.cpp), so the draws into them can be logged.
inline std::atomic<std::uintptr_t> replay_presented[4] = {};
// Diagnostic (PROJECTL6_DEBUG_PRESENT_PS): a resource presented in place of the title's first plane, 0 for none.
inline std::atomic<std::uintptr_t> debug_present_override{0};
inline bool replay_is_presented(std::uintptr_t id) {
    for (const auto& p : replay_presented)
        if (id && p.load(std::memory_order_relaxed) == id) return true;
    return false;
}  // the prepare_draw check that refused the last draw

enum class ReplayResult {
    success,
    list_open,
    unresolved_resource,
    invalid_subresource,
    invalid_clear,
    invalid_copy,
    invalid_predication,
    invalid_query,
    invalid_indirect_arguments,
    invalid_draw,  // DispatchMesh with a pipeline that has no mesh shader, or a vertex draw with one that has
    unsupported
};

struct ReplayFunctions {
    // Set 0 for the pipelines that declare one (their own `bindless_set` is only the marker): the device's current
    // generation of it, which a flush may have replaced since the pipeline was made. Null: the pipeline's.
    VkDescriptorSet bindless_set = VK_NULL_HANDLE;
    PFN_vkCmdPipelineBarrier pipeline_barrier = nullptr;
    PFN_vkCmdClearColorImage clear_color_image = nullptr;
    PFN_vkCmdClearDepthStencilImage clear_depth_stencil_image = nullptr;
    // Optional; a list that needs a missing one is rejected with ReplayResult::unsupported.
    PFN_vkCmdPipelineBarrier2 pipeline_barrier2 = nullptr;  // enhanced barriers
    VkPipelineStageFlags2 queue_stages = 0;
    PFN_vkCmdBeginRendering begin_rendering = nullptr;      // rectangle clears
    PFN_vkCmdEndRendering end_rendering = nullptr;
    PFN_vkCmdClearAttachments clear_attachments = nullptr;
    PFN_vkCmdCopyBuffer copy_buffer = nullptr;                  // copies
    PFN_vkCmdCopyBufferToImage copy_buffer_to_image = nullptr;
    PFN_vkCmdCopyImageToBuffer copy_image_to_buffer = nullptr;
    PFN_vkCmdCopyImage copy_image = nullptr;
    PFN_vkCmdResolveImage resolve_image = nullptr;              // resolves
    PFN_vkCmdFillBuffer fill_buffer = nullptr;                  // unordered-access buffer clears, with copy_buffer
    PFN_vkCmdUpdateBuffer update_buffer = nullptr;              // WriteBufferImmediate, unordered-access clears
    // VK_EXT_conditional_rendering: SetPredication. The predicate buffer must have been created with
    // VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT.
    PFN_vkCmdBeginConditionalRenderingEXT begin_conditional_rendering = nullptr;
    PFN_vkCmdEndConditionalRenderingEXT end_conditional_rendering = nullptr;
    PFN_vkCmdResetQueryPool reset_query_pool = nullptr;  // queries, with fill_buffer for unavailable results
    PFN_vkCmdBeginQuery begin_query = nullptr;
    PFN_vkCmdEndQuery end_query = nullptr;
    PFN_vkCmdWriteTimestamp write_timestamp = nullptr;
    PFN_vkCmdCopyQueryPoolResults copy_query_pool_results = nullptr;
    // Set only where a copy of timestamp results is not ordered after the timestamps written before it (MoltenVK on
    // Apple GPUs, docs/d3d12_vulkan.md section 4.6): records what orders them, before each timestamp resolve.
    std::function<void(VkCommandBuffer)> order_timestamp_copy;
    // PROJECTL6_SUBMIT_SPLIT (VulkanQueue::execute_now): asked between two commands of emit (no rendering scope open there);
    // returns the command buffer to go on in: the same one, or a new one after the first was ended and submitted.
    std::function<VkCommandBuffer(VkCommandBuffer)> split_point;
    std::function<void(VkCommandBuffer, VkQueryPool, std::uint32_t, std::uint32_t, VkBuffer, VkDeviceSize)>
        sum_occlusion;
    // Creates a query pool of `count` queries of that type for the single-list replay()'s occlusion and
    // pipeline-statistics segments (D3D-399); the batched path creates its own. Unset, or with any sum helper unset,
    // replay() refuses a list whose queries overlap, as before.
    std::function<std::shared_ptr<const OcclusionSegmentPool>(VkQueryType, std::uint32_t count)> create_segment_pool;
    PFN_vkCmdBindPipeline bind_pipeline = nullptr;              // dispatches
    PFN_vkCmdPushConstants push_constants = nullptr;
    PFN_vkCmdBindDescriptorSets bind_descriptor_sets = nullptr;  // set 0 of pipelines that declare bindings
    PFN_vkCmdDispatch dispatch = nullptr;
    std::function<const ComputePipeline*(std::uintptr_t)> compute_pipeline;
    PFN_vkCmdBindVertexBuffers2 bind_vertex_buffers2 = nullptr;  // draws
    PFN_vkCmdBindIndexBuffer bind_index_buffer = nullptr;
    PFN_vkCmdSetViewport set_viewport = nullptr;
    PFN_vkCmdSetScissor set_scissor = nullptr;
    PFN_vkCmdSetPrimitiveTopology set_primitive_topology = nullptr;
    PFN_vkCmdSetPrimitiveRestartEnable set_primitive_restart_enable = nullptr;
    PFN_vkCmdSetStencilReference set_stencil_reference = nullptr;
    PFN_vkCmdSetDepthBounds set_depth_bounds = nullptr;  // for pipelines with GraphicsPipeline::depth_bounds
    PFN_vkCmdSetBlendConstants set_blend_constants = nullptr;
    PFN_vkCmdDraw draw = nullptr;
    PFN_vkCmdDrawMeshTasksEXT draw_mesh_tasks = nullptr;  // VK_EXT_mesh_shader; null: mesh draws are unsupported
    PFN_vkCmdDrawMeshTasksIndirectEXT draw_mesh_tasks_indirect = nullptr;  // null: indirect mesh draws unsupported
    PFN_vkCmdDrawMeshTasksIndirectCountEXT draw_mesh_tasks_indirect_count = nullptr;
    PFN_vkCmdDrawIndexed draw_indexed = nullptr;
    std::function<const GraphicsPipeline*(std::uintptr_t)> graphics_pipeline;
    // The buffer and offset a console VA range starts in (from ResourceBinding::va), false when none does. `size` is
    // cut to what the buffer holds from there: vertex and index views use what fits, WriteBufferImmediate needs all
    // of it.
    std::function<bool(std::uint64_t va, std::uint64_t& size, VkBuffer&, VkDeviceSize&)> buffer_at;
    // Host bytes for a whole console VA range; `not_cpu_written` when it names GPU-writable memory. For small
    // CPU-written inputs, such as the pointer list of an ARRAY_OF_POINTERS TLAS build.
    std::function<HostReadStatus(std::uint64_t va, std::uint64_t bytes, const std::uint8_t*&)> host_at;
    // Zeroed memory that unbound vertex-buffer slots and an unbound index buffer read (D3D12 reads zeros there).
    VkBuffer zero_buffer = VK_NULL_HANDLE;
    VkDeviceSize zero_offset = 0;
    VkDeviceSize zero_size = 0;
    std::uint64_t heap_base = 0;  // device address of the GPU address arena (push-constant dwords 32-33)
    // Resolves available binary-occlusion queries to 64-bit 0/1 values, outside conditional rendering.
    std::function<void(VkCommandBuffer, VkQueryPool, std::uint32_t first, std::uint32_t count,
                       VkBuffer dst, VkDeviceSize offset)> resolve_binary_occlusion;
    // Adds `count` pipeline-statistics results into one D3D12_QUERY_DATA_PIPELINE_STATISTICS, outside conditional
    // rendering: the segments of a statistics query split around resolves (D3D-162) and mesh draws (D3D-291).
    // Segment i is in the second pool when mesh[i] is set (mesh may be null: none is).
    std::function<void(VkCommandBuffer, VkQueryPool, VkQueryPool mesh_pool, const std::uint8_t* mesh,
                       std::uint32_t first, std::uint32_t count, VkBuffer dst, VkDeviceSize offset)>
        sum_statistics;
    // Sums `count` binary-occlusion segments and normalizes the total to a 64-bit 0 or 1, outside conditional
    // rendering: a binary query split over physical segments because it overlaps other occlusion queries (D3D-252).
    std::function<void(VkCommandBuffer, VkQueryPool, std::uint32_t first, std::uint32_t count,
                       VkBuffer dst, VkDeviceSize offset)> sum_binary_occlusion;
    // VK_EXT_debug_utils, set only when the instance enabled it; debug markers are skipped without them.
    PFN_vkCmdInsertDebugUtilsLabelEXT insert_label = nullptr;
    PFN_vkCmdBeginDebugUtilsLabelEXT begin_label = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT end_label = nullptr;
    // ExecuteIndirect (Vulkan 1.0/1.2 core).
    PFN_vkCmdDrawIndirect draw_indirect = nullptr;
    PFN_vkCmdDrawIndexedIndirect draw_indexed_indirect = nullptr;
    PFN_vkCmdDrawIndirectCount draw_indirect_count = nullptr;
    PFN_vkCmdDrawIndexedIndirectCount draw_indexed_indirect_count = nullptr;
    PFN_vkCmdDispatchIndirect dispatch_indirect = nullptr;
    // A DISPATCH-only ExecuteIndirect signature with a GPU count buffer needs a compute prepass to clamp
    // the number of commands. The resulting scratch buffer is owned by the queue's timeline-retained batch.
    std::function<bool(VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, std::uint32_t, std::uint32_t,
                       CountedDispatch&)> prepare_counted_dispatch;
    std::function<void(VkCommandBuffer, const CountedDispatch&)> emit_counted_dispatch;
    // Optional VK_KHR_acceleration_structure: BuildRaytracingAccelerationStructure.
    PFN_vkCmdBuildAccelerationStructuresKHR build_acceleration_structures = nullptr;
    // A KHR TLAS built from D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS needs a pointer array whose entries are Vulkan
    // device addresses, not console VAs. This stages one that stays alive until the submission completes and returns
    // its device address. A GPU-written list is refused as unsupported; a bad entry is invalid_copy.
    std::function<ReplayResult(const BuildAccelerationStructure&, VkDeviceAddress&)> prepare_khr_instances;
    // XDXR BVH4 builds (xdxr_build.h), used instead of the KHR ones when set: `xdxr_check` refuses inputs the builder
    // cannot read while the list is prepared, `xdxr_record` records the build.
    std::function<bool(const BuildAccelerationStructure&)> xdxr_check;
    std::function<void(VkCommandBuffer, const BuildAccelerationStructure&)> xdxr_record;
    // CopyRaytracingAccelerationStructure (CLONE, COMPACT) of XDXR structures: `bytes` is the room the destination
    // resource has; and one postbuild value (COMPACTED_SIZE, CURRENT_SIZE) of the structure at `src` to `dest`.
    std::function<void(VkCommandBuffer, std::uint64_t src_va, std::uint64_t dst_va, std::uint64_t bytes)> xdxr_copy;
    std::function<void(VkCommandBuffer, std::uint64_t src_va, std::uint64_t dest_va)> xdxr_postbuild;
    std::function<VkAccelerationStructureKHR(std::uint64_t)> resolve_acceleration_structure;
    // Preparation only allocates a slot; capture records the GPU snapshot at the SetPredication command.
    std::function<bool(VkBuffer, VkDeviceSize, PredicateCapture&)> prepare_predicate;
    std::function<void(VkCommandBuffer, const PredicateCapture&)> capture_predicate;
    std::function<bool(VkBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, VkDeviceSize,
                       std::vector<PredicatedCopyDispatch>&)> prepare_predicated_copy;
    std::function<void(VkCommandBuffer, const std::vector<PredicatedCopyDispatch>&)> emit_predicated_copy;
    // Returns a 2D-array view of the range (caller-owned, alive until execution completes); rectangle clears.
    std::function<VkImageView(const ResourceBinding&, const VkImageSubresourceRange&)> image_view;
    // Optional. The framebuffer, and through the last argument the render pass, that resolve the depth of the
    // source's one-layer view into the destination's (both from image_view, each image in the layout after its
    // view); alive until execution completes. Null: not available. For the resolves prepare names (D3D-417).
    std::function<VkFramebuffer(const ResourceBinding&, VkImageView, VkImageLayout, const ResourceBinding&, VkImageView,
                                VkImageLayout, VkResolveModeFlagBits, VkExtent2D, VkRenderPass&)>
        depth_resolve_framebuffer;
    PFN_vkCmdBeginRenderPass begin_render_pass = nullptr;
    PFN_vkCmdEndRenderPass end_render_pass = nullptr;
    // Optional format check for color-attachment reinterpretation on mutable UAV clears; unset assumes every format
    // except E5B9G9R9_UFLOAT_PACK32 supports COLOR_ATTACHMENT.
    std::function<bool(VkFormat)> color_attachment_format;
    // Footprint copies of a depth24_as_float texture (depth24.h): `depth24_prepare` makes the scratch and descriptors
    // for a job while the list is checked, `depth24_run` records its dispatch. Without them such a copy is unsupported.
    std::function<bool(Depth24Job&, std::vector<Depth24Job>&)> depth24_prepare;  // whole copy in, dispatches out
    std::function<void(VkCommandBuffer, const Depth24Job&)> depth24_run;
    // PROJECTL6_UPSCALE_STANDIN (vulkan_upscale_blit.h): the descriptor set of an UpscaleBlit (colour image, its view
    // format, output image), made while the list is checked, and its dispatch. Without them the command is skipped.
    std::function<VkDescriptorSet(VkImage, VkFormat, VkImage)> upscale_set;
    std::function<void(VkCommandBuffer, VkDescriptorSet, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t)>
        upscale_run;
    // PROJECTL6_DLSS (vulkan_dlss.h): views and scratch for a job while the list is checked, and the evaluation (false: the
    // caller runs the bilinear pass instead). Without them a DLSS UpscaleBlit runs the bilinear pass.
    std::function<bool(DlssJob&)> dlss_prepare;
    std::function<bool(VkCommandBuffer, const DlssJob&)> dlss_run;
    // `bytes` of transfer scratch that stays alive until the submission completes (vulkan_scratch.h): depth <-> colour
    // copies go through it, image to buffer to image. Without it such a copy is unsupported.
    std::function<bool(VkDeviceSize bytes, VkBuffer&, VkDeviceSize&)> copy_scratch;
    // Returns the query heap with that ID, or nullptr; it stays valid while the lists that use it run.
    std::function<QueryPool*(QueryHeapId)> query_pool;
    bool separate_depth_stencil_layouts = false;  // must match the LayoutTracker, if one is used
};

} // namespace pl6
