#pragma once

#include "deferred_deletion.h"

namespace pl6 {

// A range of a D3D12 heap allocation. Mappings and in-flight unbinds keep the arena range alive.
struct TileHeapAllocation {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    std::uint32_t memory_type = 0;
};

struct TileMapping {
    std::shared_ptr<const TileHeapAllocation> heap;
    VkDeviceSize offset = 0;
    bool operator==(const TileMapping&) const = default;
};

struct SparseResource {
    SparseResource(VkDevice device, const VulkanDeviceFunctions& vk) : device(device), vk(vk) {}
    SparseResource(const SparseResource&) = delete;
    SparseResource& operator=(const SparseResource&) = delete;
    ~SparseResource() {
        if (image) vk.vkDestroyImage(device, image, nullptr);
        if (buffer) vk.vkDestroyBuffer(device, buffer, nullptr);
    }

    VkDevice device;
    const VulkanDeviceFunctions& vk;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkImage image = VK_NULL_HANDLE;
    VkExtent2D image_extent{};
    std::uint64_t tile_count = 0;
    std::uint32_t memory_types = 0;
    std::map<std::uint64_t, TileMapping> mapped;
};

struct TileRegion {
    std::uint64_t first = 0;
    std::uint64_t count = 0;
};

enum class TileRangeMode { sequential, unmap, skip, reuse };

struct TileRange {
    TileRangeMode mode;
    std::uint64_t first;
    std::uint64_t count;
};

// Per device: what the queues share. Resources are registered by their stable ID (the COM resource pointer).
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)  // intentional alignas(64) cache-line padding to prevent false sharing
#endif
class VulkanQueue;

class VulkanContext {
public:
    // conditional_rendering: VK_EXT_conditional_rendering is enabled on `device` (SetPredication).
    // ray_tracing: VK_KHR_acceleration_structure + VK_KHR_ray_query are enabled on `device`.
    // xdxr: acceleration-structure builds write XDXR BVH4 records (xdxr_build.h) instead; needs bufferDeviceAddress.
    VulkanContext(PFN_vkGetDeviceProcAddr get, VkDevice device, bool separate_depth_stencil_layouts,
                  bool conditional_rendering = false, bool ray_tracing = false, bool xdxr = false)
        : device_(device), tracker_(separate_depth_stencil_layouts), ray_tracing_(ray_tracing) {
        loaded_ = vk.load(get, device);
        driver_calls::install(vk);
        driver_calls::install_attrib(vk);
        replay_.pipeline_barrier = vk.vkCmdPipelineBarrier;
        replay_.clear_color_image = vk.vkCmdClearColorImage;
        replay_.clear_depth_stencil_image = vk.vkCmdClearDepthStencilImage;
        replay_.pipeline_barrier2 = vk.vkCmdPipelineBarrier2;
        replay_.begin_rendering = vk.vkCmdBeginRendering;
        replay_.end_rendering = vk.vkCmdEndRendering;
        replay_.clear_attachments = vk.vkCmdClearAttachments;
        replay_.copy_buffer = vk.vkCmdCopyBuffer;
        replay_.copy_buffer_to_image = vk.vkCmdCopyBufferToImage;
        replay_.copy_image_to_buffer = vk.vkCmdCopyImageToBuffer;
        replay_.copy_image = vk.vkCmdCopyImage;
        replay_.resolve_image = vk.vkCmdResolveImage;
        replay_.fill_buffer = vk.vkCmdFillBuffer;
        replay_.update_buffer = vk.vkCmdUpdateBuffer;
        replay_.draw_indirect = vk.vkCmdDrawIndirect;
        replay_.draw_indexed_indirect = vk.vkCmdDrawIndexedIndirect;
        replay_.draw_indirect_count = vk.vkCmdDrawIndirectCount;
        replay_.draw_indexed_indirect_count = vk.vkCmdDrawIndexedIndirectCount;
        replay_.dispatch_indirect = vk.vkCmdDispatchIndirect;
        if (conditional_rendering) {  // a driver may hand out these pointers even when the extension is off
            replay_.begin_conditional_rendering = vk.vkCmdBeginConditionalRenderingEXT;
            replay_.end_conditional_rendering = vk.vkCmdEndConditionalRenderingEXT;
        }
        replay_.reset_query_pool = vk.vkCmdResetQueryPool;
        replay_.begin_query = vk.vkCmdBeginQuery;
        replay_.end_query = vk.vkCmdEndQuery;
        replay_.write_timestamp = vk.vkCmdWriteTimestamp;
        replay_.copy_query_pool_results = vk.vkCmdCopyQueryPoolResults;
        replay_.bind_pipeline = vk.vkCmdBindPipeline;
        replay_.push_constants = vk.vkCmdPushConstants;
        replay_.bind_descriptor_sets = vk.vkCmdBindDescriptorSets;
        replay_.dispatch = vk.vkCmdDispatch;
        // Replay runs under resource_mutex_ held shared, so several queues can be here at once: a deferred
        // pipeline's handle is stored atomically (build() itself builds once and returns the same handle after).
        // VulkanQueue::execute_now builds deferred pipelines its lists use before it takes the lock
        // (prebuild_compute), so this build is only a fallback.
        replay_.compute_pipeline = [this](std::uintptr_t id) -> const ComputePipeline* {
            const auto it = pipelines_.find(id);
            if (it == pipelines_.end()) return nullptr;
            if (it->second.last_use) {
                const double now = submit_log::now_ms();
                std::uint64_t bits;
                std::memcpy(&bits, &now, sizeof bits);
                it->second.last_use->store(bits, std::memory_order_relaxed);
            }
            std::atomic_ref<VkPipeline> handle(it->second.pipeline);
            // With PROJECTL6_COMPUTE_WAIT_BUDGET_MS a pipeline still building stays null: replay skips its dispatches.
            if (!handle.load(std::memory_order_acquire) && it->second.build &&
                !(compute_wait_budget_ms() && it->second.poll))
                handle.store(it->second.build(), std::memory_order_release);
            return &it->second;
        };
        replay_.bind_vertex_buffers2 = vk.vkCmdBindVertexBuffers2;
        replay_.bind_index_buffer = vk.vkCmdBindIndexBuffer;
        replay_.set_viewport = vk.vkCmdSetViewport;
        replay_.set_scissor = vk.vkCmdSetScissor;
        replay_.set_primitive_topology = vk.vkCmdSetPrimitiveTopology;
        replay_.set_primitive_restart_enable = vk.vkCmdSetPrimitiveRestartEnable;
        replay_.set_stencil_reference = vk.vkCmdSetStencilReference;
        replay_.set_depth_bounds = vk.vkCmdSetDepthBounds;
        replay_.set_blend_constants = vk.vkCmdSetBlendConstants;
        replay_.draw = vk.vkCmdDraw;
        replay_.draw_mesh_tasks = vk.vkCmdDrawMeshTasksEXT;  // null unless VK_EXT_mesh_shader is enabled
        replay_.draw_mesh_tasks_indirect = vk.vkCmdDrawMeshTasksIndirectEXT;
        replay_.draw_mesh_tasks_indirect_count = vk.vkCmdDrawMeshTasksIndirectCountEXT;
        replay_.draw_indexed = vk.vkCmdDrawIndexed;
        gpu_checkpoints::install(replay_);  // PROJECTL6_DEVICE_FAULT with VK_NV_device_diagnostic_checkpoints
        replay_.graphics_pipeline = [this](std::uintptr_t id) -> const GraphicsPipeline* {
            const auto it = graphics_pipelines_.find(id);
            return it == graphics_pipelines_.end() ? nullptr : &it->second;
        };
        // Called with resource_mutex_ held. A binary search of the buffers' VA ranges (buffer_va_index.h), kept in step
        // with resources_ by set_resource_locked and remove_resource.
        // A range that runs past its buffer is cut at the buffer's end (`size` is updated): D3D12 reads past a view's
        // buffer as out of bounds, which is no reason to drop the submission.
        replay_.buffer_at = [this](std::uint64_t va, std::uint64_t& size, VkBuffer& buffer, VkDeviceSize& offset) {
            BufferVaIndex<ResourceId>::Hit hit{};
            if (!buffer_vas_.find(va, hit, size))  // prefers an aliasing buffer that holds all of it
                // Memory the title hands the GPU without a resource (a console title can point a vertex buffer at
                // any of its pages): the device imports those pages, when it can.
                return untracked_buffer_at_ && untracked_buffer_at_(va, size, buffer, offset);
            const ResourceBinding* b = resolve_quiet(hit.id);
            if (!b) return false;
            buffer = b->buffer;
            offset = b->buffer_offset + (va - b->va);
            size = std::min<std::uint64_t>(size, b->size - (va - b->va));
            guard_use(va, size);  // PROJECTL6_VRAM_MIRROR_COVERED: only the bytes this use reaches
            return true;
        };
        // Host reads of small CPU-written inputs. Unlike buffer_at, the whole range must be in one CPU-writable
        // mapping: a partial read would see bytes the application has not written through the D3D12 API. The
        // binding's host pointer is null on DEFAULT and READBACK heaps, whose mapped bytes the GPU can write.
        replay_.host_at = [this](std::uint64_t va, std::uint64_t bytes, const std::uint8_t*& host) {
            BufferVaIndex<ResourceId>::Hit hit{};
            if (!buffer_vas_.find(va, hit)) return HostReadStatus::absent;
            const ResourceBinding* b = resolve_quiet(hit.id);  // a host read: a guarded page faults and resolves
            if (!b) return HostReadStatus::absent;
            if (!b->host) return HostReadStatus::not_cpu_written;
            const std::uint64_t offset = va - b->va;
            if (offset > b->size || bytes > b->size - offset) return HostReadStatus::absent;
            host = b->host + offset;
            return HostReadStatus::ok;
        };
        if (xdxr && loaded_) {
            xdxr_ = std::make_unique<XdxrBuilder>(get, device);
            if (xdxr_->loaded()) {
                replay_.xdxr_check = [](const BuildAccelerationStructure& b) {
                    XdxrLayout layout;
                    // An update needs ALLOW_UPDATE (D3D12 requires it on the build and the update): a structure
                    // built without it may have paired leaves, which a refit would rewrite as wrong geometry.
                    return xdxr_inputs(b, nullptr, 0) && layout.compute(xdxr_elements(b), b.is_tlas, xdxr_box16(b)) &&
                           b.dst_va && b.scratch_va && (!b.is_tlas || !b.instance_count || b.instances_va) &&
                           (!b.update || (b.build_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) != 0);
                };
                replay_.xdxr_record = [this](VkCommandBuffer cb, const BuildAccelerationStructure& b) {
                    // Every address is a console VA in the GPU address arena: the device address is heap_base + VA,
                    // and the BLAS addresses in instance descs get the same bias.
                    const std::uint64_t base = replay_.heap_base;
                    XdxrLayout layout;
                    layout.compute(xdxr_elements(b), b.is_tlas, xdxr_box16(b));
                    // PERFORM_UPDATE refits the source (the destination itself when no source is given, as D3D12
                    // allows for an in-place update); a full build otherwise.
                    const std::uint64_t from = b.update ? base + (b.src_va ? b.src_va : b.dst_va) : 0;
                    if (b.is_tlas) {
                        xdxr_->record_tlas(cb, layout, b.instances_va ? base + b.instances_va : 0, base + b.dst_va,
                                           base + b.scratch_va, base, from);
                    } else {
                        std::vector<XdxrTriangles> geometries;
                        xdxr_inputs(b, &geometries, base);
                        xdxr_->record_blas(cb, layout, geometries, base + b.dst_va, base + b.scratch_va, from,
                                           xdxr_pair(b));
                    }
                };
                replay_.xdxr_copy = [this](VkCommandBuffer cb, std::uint64_t src, std::uint64_t dst, std::uint64_t bytes) {
                    const std::uint64_t base = replay_.heap_base;
                    xdxr_->record_copy(cb, base + src, base + dst, bytes);
                };
                replay_.xdxr_postbuild = [this](VkCommandBuffer cb, std::uint64_t src, std::uint64_t dest) {
                    const std::uint64_t base = replay_.heap_base;
                    xdxr_->record_postbuild(cb, base + src, base + dest);
                };
            } else {
                xdxr_.reset();
            }
        }
        if (!xdxr_ && ray_tracing_ && vk.vkCmdBuildAccelerationStructuresKHR) {
            replay_.build_acceleration_structures = vk.vkCmdBuildAccelerationStructuresKHR;
            replay_.resolve_acceleration_structure = [this](std::uint64_t va) {
                const auto it = acceleration_structures_.find(va);
                return it == acceleration_structures_.end() ? VK_NULL_HANDLE : it->second;
            };
        }
        replay_.image_view = [this](const ResourceBinding& r, const VkImageSubresourceRange& range) {
            return view(r, range);
        };
        if (vk.vkCreateRenderPass2 && vk.vkDestroyRenderPass && vk.vkCreateFramebuffer && vk.vkDestroyFramebuffer &&
            vk.vkCmdBeginRenderPass && vk.vkCmdEndRenderPass) {
            replay_.begin_render_pass = vk.vkCmdBeginRenderPass;
            replay_.end_render_pass = vk.vkCmdEndRenderPass;
            replay_.depth_resolve_framebuffer = [this](const ResourceBinding& source, VkImageView from,
                                                       VkImageLayout from_layout, const ResourceBinding& target,
                                                       VkImageView to, VkImageLayout to_layout,
                                                       VkResolveModeFlagBits mode, VkExtent2D extent,
                                                       VkRenderPass& pass) {
                return depth_resolve_framebuffer(source, from, from_layout, target, to, to_layout, mode, extent, pass);
            };
        }
        replay_.query_pool = [this](QueryHeapId id) -> QueryPool* {  // called with resource_mutex_ held
            const auto it = query_pools_.find(id);
            return it == query_pools_.end() ? nullptr : &it->second;
        };
        replay_.separate_depth_stencil_layouts = separate_depth_stencil_layouts;
        deletion_queue_.set_gpu_buffer_release(&VulkanContext::gpu_buffer_done_thunk, this);
        if (loaded_) {
            fence_dispatcher_ = std::make_unique<FenceWaitDispatcher>(device_, vk, device_lost_);
        }
    }

    ~VulkanContext() {
        stop_reaper();
        fence_dispatcher_.reset();
        drain_deleted_resources(UINT64_MAX);  // everything: parked objects and buffers in grace too
        if (pool_sizer_) vk.vkDestroyPipeline(device_, pool_sizer_, nullptr);
        if (pool_sizer_layout_) vk.vkDestroyPipelineLayout(device_, pool_sizer_layout_, nullptr);
        for (const auto& [key, framebuffer] : resolve_framebuffers_)
            vk.vkDestroyFramebuffer(device_, framebuffer, nullptr);
        for (const auto& [key, pass] : resolve_passes_) vk.vkDestroyRenderPass(device_, pass, nullptr);
        for (const auto& [key, view] : views_) vk.vkDestroyImageView(device_, view, nullptr);
    }

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    bool loaded() const { return loaded_; }

    // Sizes the driver's per-thread local memory pool once, before any work (local_memory_pool.h: why), with a
    // compute pipeline needing `bytes` per thread, kept until the context goes. Needs shaderInt64 and
    // bufferDeviceAddress (the sizer's never-taken store). Returns false when the pipeline could not be made.
    bool presize_local_memory(std::uint32_t bytes) {
        if (!loaded_ || pool_sizer_ || !bytes) return false;
        std::uint32_t code[local_memory_pool::word_count];
        local_memory_pool::sized_words(bytes, code);
        VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mci.codeSize = sizeof code;
        mci.pCode = code;
        VkShaderModule module = VK_NULL_HANDLE;
        if (vk.vkCreateShaderModule(device_, &mci, nullptr, &module) != VK_SUCCESS) return false;
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        lci.pushConstantRangeCount = 1;
        lci.pPushConstantRanges = &push;
        if (vk.vkCreatePipelineLayout(device_, &lci, nullptr, &pool_sizer_layout_) != VK_SUCCESS) {
            vk.vkDestroyShaderModule(device_, module, nullptr);
            return false;
        }
        VkComputePipelineCreateInfo cci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cci.stage.module = module;
        cci.stage.pName = "main";
        cci.layout = pool_sizer_layout_;
        const VkResult r = vk.vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cci, nullptr, &pool_sizer_);
        vk.vkDestroyShaderModule(device_, module, nullptr);
        if (r != VK_SUCCESS) pool_sizer_ = VK_NULL_HANDLE;
        return r == VK_SUCCESS;
    }
    void configure_predication(PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceMemoryProperties& memory,
                               VkDeviceSize max_range, std::uint32_t family) {
        std::unique_lock lock(resource_mutex_);
        predicate_family_ = family;
        predicate_reducer_ = std::make_unique<PredicateReducer>(
            driver_calls::timed_get(get, device_), device_, memory, max_range);
    }
    // Configure before submitting work, only when storageBuffer8BitAccess is enabled on the device.
    void configure_predicated_copy(PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits) {
        std::unique_lock lock(resource_mutex_);
        predicated_copier_ = std::make_unique<PredicatedBufferCopier>(
            driver_calls::timed_get(get, device_), device_, limits);
    }
    // Counts for DISPATCH-only ExecuteIndirect are read by a helper compute shader from GPU memory.
    // Requires Vulkan bufferDeviceAddress, already enabled for the D3D12 address arena.
    void configure_counted_dispatch(PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceMemoryProperties& memory,
                                    const VkPhysicalDeviceLimits& limits) {
        std::unique_lock lock(resource_mutex_);
        counted_dispatch_ = std::make_unique<IndirectDispatchCounter>(
            driver_calls::timed_get(get, device_), device_, memory, limits);
    }
    VkDevice device() const { return device_; }

    // Debug markers become labels from here on; call before any queue or list uses the context. Incomplete sets
    // are ignored, so markers stay no-ops.
    void enable_debug_labels(const DebugLabelFunctions& labels) {
        if (!labels.complete()) return;
        labels_ = labels;
        replay_.insert_label = labels.cmd_insert;
        replay_.begin_label = labels.cmd_begin;
        replay_.end_label = labels.cmd_end;
    }
    bool debug_labels() const { return labels_.complete(); }

    // Registers a resource in its D3D12 initial state (a legacy state; images get the matching layout).
    // The image must already be in that layout, e.g. transitioned from UNDEFINED at creation.
    void add_resource(ResourceId id, const ResourceBinding& binding) {
        std::unique_lock lock(resource_mutex_);
        set_resource_locked(id, binding);
    }
    void add_resource(ResourceId id, const ResourceBinding& binding, VkImageLayout current_layout) {
        std::unique_lock rlock(resource_mutex_);
        set_resource_locked(id, binding);
        if (binding.image) {
            std::lock_guard tlock(tracker_mutex_);
            tracker_.track(id, binding, current_layout);
        }
    }

    // A shader can access a storage image or an initially unbound sparse image before any command names it.
    // The first shader submission moves it to GENERAL, the descriptor's layout, ahead of its lists.
    void note_shader_image(ResourceId id) {
        std::lock_guard lock(storage_mutex_);
        storage_pending_.insert(id);
    }

    // A device-local buffer D3D12 says starts zeroed (D3D-71): the host cannot write it, so the next submission on
    // any queue fills it with zeros ahead of its lists. That submission publishes the same initialisation semaphore as
    // the storage images above, so a list on another queue that uses the buffer first waits for the fill.
    void zero_on_next_submit(ResourceId id, VkBuffer buffer) {
        std::lock_guard lock(storage_mutex_);
        zero_pending_.push_back({id, buffer});
    }

    void add_sparse_resource(ResourceId id, const ResourceBinding& binding, std::shared_ptr<SparseResource> sparse) {
        std::unique_lock lock(resource_mutex_);
        set_resource_locked(id, binding);
        sparse_resources_.emplace(id, std::move(sparse));
        if (binding.image) {
            std::lock_guard tlock(tracker_mutex_);
            tracker_.track(id, binding, VK_IMAGE_LAYOUT_UNDEFINED);
        }
    }

    void remove_resource(ResourceId id) {
        VkImage img = VK_NULL_HANDLE;
        std::shared_ptr<SparseResource> sparse_resource;
        {
            std::unique_lock rlock(resource_mutex_);
            const auto it = resources_.find(id);
            if (it == resources_.end()) return;
            img = it->second.image;
            unindex_buffer(id, it->second);
            resources_.erase(it);
            redirected_.erase(id);  // PROJECTL6_RESIDENT_HEAP
            if (auto sparse = sparse_resources_.find(id); sparse != sparse_resources_.end()) {
                sparse_resource = std::move(sparse->second);
                sparse_resources_.erase(sparse);
            }
        }
        {
            std::lock_guard lock(storage_mutex_);  // a buffer destroyed before any submission is not filled
            std::erase_if(zero_pending_, [id](const PendingZero& zero) { return zero.id == id; });
        }
        if (img) {
            std::lock_guard vlock(views_mutex_);
            view_cache_forget(img);  // PROJECTL6_VIEW_CACHE: before its views are erased and their destroys deferred
            for (auto f = resolve_framebuffers_.begin(); f != resolve_framebuffers_.end();) {
                if (std::get<0>(f->first) == img || std::get<1>(f->first) == img) {
                    defer_destroy(DeferredDeletionQueue::Kind::framebuffer, f->second);
                    f = resolve_framebuffers_.erase(f);
                } else {
                    ++f;
                }
            }
            if (upscale_)  // PROJECTL6_UPSCALE_STANDIN: the pass's own views of the image
                upscale_->forget(img, [this](VkImageView v) { defer_destroy(DeferredDeletionQueue::Kind::image_view, v); });
#ifdef _WIN32
            if (dlss_)  // PROJECTL6_DLSS: its views of the image
                dlss_->forget(img, [this](VkImageView v) { defer_destroy(DeferredDeletionQueue::Kind::image_view, v); });
#endif
            for (auto v = views_.begin(); v != views_.end();) {
                if (std::get<0>(v->first) == img) {
                    defer_destroy(DeferredDeletionQueue::Kind::image_view, v->second);
                    v = views_.erase(v);
                } else {
                    ++v;
                }
            }
        }
        if (sparse_resource)
            defer_destroy(DeferredDeletionQueue::Kind::sparse_resource,
                          new std::shared_ptr<SparseResource>(std::move(sparse_resource)));
        std::lock_guard tlock(tracker_mutex_);
        tracker_.forget(id);
    }

    // A query heap, by its stable ID (the COM query heap pointer). The pool stays the caller's to destroy, after
    // remove_query_pool.
    void add_query_pool(QueryHeapId id, const QueryPool& pool) {
        std::unique_lock lock(resource_mutex_);
        query_pools_[id] = pool;
    }
    void remove_query_pool(QueryHeapId id) {
        // Lock hierarchy: resource_mutex_ -> tracker_mutex_. Holding tracker_mutex_ before erasing keeps the
        // QueryPool node alive until any in-flight execute() that unlocked resource_mutex_ finishes QueryReplay::commit().
        std::unique_lock lock(resource_mutex_);
        std::lock_guard tlock(tracker_mutex_);
        query_pools_.erase(id);
    }
    // The heap's d3d12_query_heap type, or ~0u for a heap that is not registered.
    std::uint32_t query_heap_type(QueryHeapId id) {
        std::shared_lock lock(resource_mutex_);   // query_pools_ is guarded by resource_mutex_, like add/remove
        const auto it = query_pools_.find(id);
        return it == query_pools_.end() ? ~0u : it->second.heap_type;
    }

    // VkPhysicalDeviceLimits::timestampPeriod (nanoseconds per tick), or 0 when the queue writes no timestamps
    // (timestampValidBits 0). Set by the device before any queue uses it.
    double timestamp_period() const { return timestamp_period_; }
    void set_timestamp_period(double period) { timestamp_period_ = period; }
    // True where a timestamp resolve must be ordered explicitly after the timestamps it copies (MoltenVK on Apple
    // GPUs, docs/d3d12_vulkan.md section 4.6). Set by the device before any queue uses it.
    bool order_timestamp_copies() const { return order_timestamp_copies_; }
    void set_order_timestamp_copies(bool order) { order_timestamp_copies_ = order; }

    // The device address of the GPU address arena: console VAs are offsets from it (docs section 3.3).
    // execute() copies replay_ under a shared resource_mutex_, so writers hold it uniquely.
    void set_heap_base(std::uint64_t heap_base) {
        std::unique_lock lock(resource_mutex_);
        replay_.heap_base = heap_base;
    }

    // Zeroed memory for unbound vertex and index buffers to read (ReplayFunctions::zero_buffer).
    void set_zero_page(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size) {
        std::unique_lock lock(resource_mutex_);
        replay_.zero_buffer = buffer;
        replay_.zero_offset = offset;
        replay_.zero_size = size;
    }

    // PROJECTL6_RESIDENT_HEAP: buffer resources whose binding names `from` (a title-window import) are recorded with `to`
    // (its twin) from the next replay on; `to` null takes that back. Returns the resources redirected or restored.
    // Not with title_window.mutex held (buffer_at takes it under resource_mutex_).
    std::size_t set_buffer_twin(VkBuffer from, VkBuffer to) {
        std::unique_lock lock(resource_mutex_);
        if (to) buffer_twins_.insert_or_assign(from, to);
        else if (!buffer_twins_.erase(from)) return 0;
        std::size_t n = 0;
        for (const auto& [id, b] : resources_)
            if (!b.image && b.buffer == from) {
                redirect_resource_locked(id, b);
                ++n;
            }
        return n;
    }

    // The fallback of buffer_at for an address in no resource's buffer (called with resource_mutex_ held).
    void set_untracked_buffer_at(
        std::function<bool(std::uint64_t, std::uint64_t&, VkBuffer&, VkDeviceSize&)> fallback) {
        std::unique_lock lock(resource_mutex_);
        untracked_buffer_at_ = std::move(fallback);
    }

    // Physical-device COLOR_ATTACHMENT format check for reinterpreted UAV clears.
    void set_color_attachment_format(std::function<bool(VkFormat)> check) {
        std::unique_lock lock(resource_mutex_);
        replay_.color_attachment_format = std::move(check);
    }
    std::uint64_t heap_base() {
        std::shared_lock lock(resource_mutex_);
        return replay_.heap_base;
    }

    // Deferred compute pipelines (PROJECTL6_LAZY_PIPELINES) the lists dispatch, built before replay takes
    // resource_mutex_: a driver compile of a large translated program takes seconds (run 40: 10.5 s and 12.9 s),
    // and under the shared lock it held up every writer (resource creation, window imports, staging writes; those
    // then held up the other queues and DirectStorage destination writes). The build functions are copied under a
    // short shared lock and run without it (each builds once, under its pipeline's own mutex); the handles are then
    // stored under the exclusive lock, briefly.
    // The calling thread's id as the logs show it (MSVC prints the Windows thread id).
    static std::string this_thread_id() {
        std::ostringstream out;
        out << std::this_thread::get_id();
        return out.str();
    }

    // PROJECTL6_PREBUILD_GRAPHICS (default on): before a submission takes any lock, the graphics pipeline variants its
    // draws need (the target-format and unbound-slot variants prepare_draw would ask for) are posted to the
    // pipeline workers all at once, then waited for, so a cutscene's first frame compiles them in parallel instead
    // of one by one on the replaying thread under tracker_mutex_ (run 116: two waits of 109 and 113 s each, the
    // locks held). A variant computed differently here than in prepare_draw is only built early or not at all:
    // prepare_draw still builds or waits for what it needs.
    void prebuild_graphics(std::span<const CommandList* const> lists) {
        static const bool on = [] {
            const char* v = pl6_env::getenv("PROJECTL6_PREBUILD_GRAPHICS");
            return !(v && v[0] == '0');
        }();
        if (!on) return;
        struct Wait {
            std::function<VkPipeline(const std::vector<VkFormat>&, VkFormat, bool)> format_variant;
            std::function<VkPipeline(std::uint32_t)> variant;
            std::vector<VkFormat> colors;
            VkFormat depth = VK_FORMAT_UNDEFINED;
            bool rect = false;
            std::uint32_t unbound = 0;
        };
        std::vector<Wait> waits;
        {
            std::shared_lock lock(resource_mutex_);
            std::set<std::tuple<std::uintptr_t, std::vector<VkFormat>, VkFormat, bool, std::uint32_t>> seen;
            for (const auto* list : lists)
                for (const auto& command : list->commands()) {
                    const auto* draw = std::get_if<Draw>(&command);
                    if (!draw) continue;
                    const auto it = graphics_pipelines_.find(draw->pipeline);
                    if (it == graphics_pipelines_.end()) continue;
                    const GraphicsPipeline& gp = it->second;
                    if (gp.mesh != draw->mesh) continue;
                    const bool rect = draw->topology == GraphicsPipeline::console_rect_list && gp.rect_list && !draw->mesh;
                    const std::uint32_t targets = draw->views ? draw->views->render_target_count : 0;
                    Wait w;
                    if (gp.formats_from_targets) {
                        if (!gp.format_variant_post || !gp.format_variant) continue;
                        w.colors.assign(gp.color_formats.size(), VK_FORMAT_UNDEFINED);
                        for (std::size_t slot = 0; slot < targets && slot < w.colors.size(); ++slot)
                            if (const ResourceId id = draw->views->render_targets[slot].resource)
                                if (const ResourceBinding* b = resolve(id)) w.colors[slot] = target_variant_format(*b, id);
                        if (draw->depth.resource)
                            if (const ResourceBinding* b = resolve(draw->depth.resource)) w.depth = b->format;
                        w.rect = rect;
                        if (!seen.insert({draw->pipeline, w.colors, w.depth, w.rect, ~0u}).second) continue;
                        gp.format_variant_post(w.colors, w.depth, w.rect);
                        w.format_variant = gp.format_variant;
                    } else {
                        if (!gp.variant_post || !gp.variant) continue;
                        std::uint32_t unbound = rect ? GraphicsPipeline::rect_list_bit : 0;
                        for (std::size_t slot = 0; slot < gp.color_formats.size(); ++slot) {
                            const bool bound = slot < targets && draw->views->render_targets[slot].resource;
                            if (gp.color_formats[slot] != VK_FORMAT_UNDEFINED && !bound) unbound |= 1u << slot;
                        }
                        if (gp.depth_format != VK_FORMAT_UNDEFINED && !draw->depth.resource)
                            unbound |= GraphicsPipeline::unbound_depth;
                        if (!unbound && gp.pipeline) continue;
                        if (!seen.insert({draw->pipeline, {}, VK_FORMAT_UNDEFINED, false, unbound}).second) continue;
                        gp.variant_post(unbound);
                        w.unbound = unbound;
                        w.variant = gp.variant;
                    }
                    waits.push_back(std::move(w));
                }
        }
        if (waits.empty()) return;
        // The lists' PSOs stay alive for the submission (the D3D12 layer pins them), so their callbacks may run
        // without resource_mutex_. Each returns at once when built; else it waits for the background build.
        // A title wait for pipelines (PROJECTL6_WAIT_HOLD, PROJECTL6_PIPELINE_PRELOAD pauses meanwhile).
        const wait_hold::Scope title_wait("graphics pipeline variants");
        const auto started = std::chrono::steady_clock::now();
        for (const Wait& w : waits) {
            if (w.format_variant) (void)w.format_variant(w.colors, w.depth, w.rect);
            else (void)w.variant(w.unbound);
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        if (ms >= 100.0) {
            static std::atomic<unsigned> shown{0};
            const unsigned n = shown.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 64 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] vulkan: a submission waited %.0f ms (no lock held) for its %zu graphics "
                             "pipeline variants, built in parallel on the pipeline workers (#%u)\n", ms, waits.size(), n);
        }
    }

    void prebuild_compute(std::span<const CommandList* const> lists) {
        struct Todo {
            std::uintptr_t id;
            std::function<VkPipeline()> build;
            std::function<VkPipeline(bool)> poll;
            std::string name;
            std::uint8_t preload = preload_none;  // PROJECTL6_PIPELINE_PRELOAD's state when the submission looked
        };
        std::vector<Todo> todo;
        {
            std::shared_lock lock(resource_mutex_);
            const auto want = [&](std::uintptr_t id) {
                if (!id) return;
                const auto it = pipelines_.find(id);
                if (it == pipelines_.end() || !it->second.build) return;
                if (std::atomic_ref<VkPipeline>(it->second.pipeline).load(std::memory_order_acquire)) return;
                for (const Todo& seen : todo)
                    if (seen.id == id) return;
                todo.push_back({id, it->second.build, it->second.poll,
                                it->second.name ? *it->second.name : std::string("?"),
                                it->second.preload ? it->second.preload->load(std::memory_order_relaxed)
                                                   : std::uint8_t(preload_none)});
            };
            for (const auto* list : lists)
                for (const auto& command : list->commands()) {
                    if (const auto* d = std::get_if<Dispatch>(&command)) want(d->pipeline);
                    else if (const auto* e = std::get_if<ExecuteIndirect>(&command)) want(e->pipeline);
                }
        }
        if (todo.empty()) return;
        // PROJECTL6_PIPELINE_PRELOAD: of what this submission needs, how much the preload had built (their build() returns
        // at once), was building (the same build is waited for), had queued, or left to first use.
        std::size_t by_state[5] = {};
        for (const Todo& t : todo) ++by_state[t.preload < 5 ? t.preload : 0];
        const auto preload_note = [&] {
            char text[192];
            std::snprintf(text, sizeof text,
                          "; PROJECTL6_PIPELINE_PRELOAD: %zu of them preloaded ahead, %zu being preloaded, %zu queued for "
                          "it, %zu left to first use, %zu not known to it",
                          by_state[preload_built], by_state[preload_building], by_state[preload_queued],
                          by_state[preload_left], by_state[preload_none]);
            return std::string(text);
        };
        // A title wait for pipelines (PROJECTL6_WAIT_HOLD holds audio and the title clock past PROJECTL6_WAIT_HOLD_MS; the preload
        // pauses meanwhile).
        const wait_hold::Scope title_wait("deferred compute pipelines");
        const auto started = std::chrono::steady_clock::now();
        // A pipeline the LRU evicted meanwhile may come back from a build that had already found it built: its
        // handle is not stored then (the replay builds it again, as for any pipeline left null).
        const std::uint64_t evictions = pipeline_evictions_.load(std::memory_order_acquire);
        const auto store = [&](std::span<const std::pair<std::uintptr_t, VkPipeline>> built) {
            std::unique_lock lock(resource_mutex_);
            if (pipeline_evictions_.load(std::memory_order_acquire) != evictions) return;
            for (const auto& [id, handle] : built) {
                const auto it = pipelines_.find(id);  // the PSO may have gone meanwhile
                if (it != pipelines_.end() && handle)
                    std::atomic_ref<VkPipeline>(it->second.pipeline).store(handle, std::memory_order_release);
            }
        };
        // PROJECTL6_COMPUTE_WAIT_BUDGET_MS: the builds start in the background and this waits at most the budget;
        // what is not built by then is skipped in this submission (replay) and keeps building.
        if (const unsigned budget = compute_wait_budget_ms()) {
            bool all_poll = true;
            for (const Todo& t : todo) all_poll = all_poll && t.poll;
            if (all_poll) {
                std::vector<std::pair<std::uintptr_t, VkPipeline>> built;
                std::vector<bool> done(todo.size());
                for (const Todo& t : todo) t.poll(true);
                const auto deadline = started + std::chrono::milliseconds(budget);
                for (;;) {
                    for (std::size_t i = 0; i < todo.size(); ++i)
                        if (!done[i])
                            if (const VkPipeline h = todo[i].poll(false)) done[i] = true, built.emplace_back(todo[i].id, h);
                    if (built.size() == todo.size() || std::chrono::steady_clock::now() >= deadline) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
                if (built.size() != todo.size()) {
                    static std::atomic<unsigned> told{0};
                    if (told.fetch_add(1, std::memory_order_relaxed) < 64) {
                        std::string late;
                        for (std::size_t i = 0; i < todo.size(); ++i)
                            if (!done[i]) late += (late.empty() ? "" : ", ") + todo[i].name;
                        std::fprintf(stderr, "[rt] vulkan: compute wait budget %u ms: %zu of %zu deferred pipelines "
                                             "not built after %.0f ms on tid %s, their dispatches are skipped this "
                                             "submission: %s\n",
                                     budget, todo.size() - built.size(), todo.size(), ms, this_thread_id().c_str(),
                                     late.c_str());
                    }
                }
                store(built);
                return;
            }
        }
        // In parallel (run 50: one submission waited ~25 min on deferred libgfx shaders of a million words, 110-160 s
        // each, built one after another). Each build reserves its memory (d3d12/pso/compile_memory.h, as needed now, so
        // before the background prebuilds), which bounds how many run at once. PROJECTL6_PREBUILD_THREADS: at most
        // this many (default half the hardware threads, at most 8; 1 builds them in turn on this thread).
        static const unsigned max_threads = [] {
            unsigned n = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u);
            const char* v = pl6_env::getenv("PROJECTL6_PREBUILD_THREADS");
            if (v && std::strtoul(v, nullptr, 10)) n = std::clamp(unsigned(std::strtoul(v, nullptr, 10)), 1u, 16u);
            return n;
        }();
        std::vector<std::pair<std::uintptr_t, VkPipeline>> built(todo.size());
        std::vector<double> took(todo.size());
        std::atomic<std::size_t> next{0};
        compile_memory::pending().fetch_add(int(todo.size()), std::memory_order_relaxed);
        const auto work = [&] {
            for (std::size_t i; (i = next.fetch_add(1)) < todo.size();) {
                const auto from = std::chrono::steady_clock::now();
                built[i] = {todo[i].id, todo[i].build()};
                took[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
                compile_memory::pending().fetch_sub(1, std::memory_order_relaxed);
            }
        };
        const unsigned threads = unsigned(std::min<std::size_t>(max_threads, todo.size()));
        // PROJECTL6_PREBUILD_NAMES (default on; =0: the old 16 unnamed lines): up to 256 lines, each naming the first
        // pipelines, also for a single one. Run 262 stalled 100+ s in such a build (hang dumps #17-#22: the
        // submitting thread in thread::join here, three builds in nvgpucomp64) and the 16 lines were used up by then.
        static const bool names = [] {
            const char* v = pl6_env::getenv("PROJECTL6_PREBUILD_NAMES");
            return !(v && v[0] == '0');
        }();
        if (threads > 1 || names) {
            static std::atomic<int> told{0};
            if (told.fetch_add(1, std::memory_order_relaxed) < (names ? 256 : 16)) {
                std::string listed;
                for (std::size_t i = 0; names && i < todo.size() && i < 8; ++i)
                    listed += (i ? ", " : "; first: ") + todo[i].name;
                std::fprintf(stderr, "[rt] vulkan: a submission needs %zu deferred compute pipelines not built yet: "
                                     "building them on %u threads%s%s\n",
                             todo.size(), threads, preload_note().c_str(), listed.c_str());
            }
        }
        std::vector<std::thread> pool;
        for (unsigned t = 1; t < threads; ++t) pool.emplace_back(work);
        work();
        for (std::thread& t : pool) t.join();
        // A submission held up by the compiles: how long, on which thread, and the slowest one.
        const double waited =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        if (waited > 100.0) {
            const std::size_t slowest = std::size_t(std::max_element(took.begin(), took.end()) - took.begin());
            std::fprintf(stderr, "[rt] vulkan: submission waited %.0f ms on tid %s for %zu deferred compute "
                                 "pipelines needed now; slowest %s (%.0f ms)%s\n",
                         waited, this_thread_id().c_str(), todo.size(), todo[slowest].name.c_str(), took[slowest],
                         preload_note().c_str());
        }
        store(built);
    }

    // Pipelines are registered by an opaque id (the PSO object) for as long as the PSO lives.
    void add_pipeline(std::uintptr_t id, const ComputePipeline& pipeline) {
        std::unique_lock lock(resource_mutex_);
        pipelines_[id] = pipeline;
    }
    // The pipeline LRU (PROJECTL6_DRIVER_CODE_CAP_MB, the D3D12 layer's DeviceState::pipeline_lru_round): takes the
    // deferred compute pipeline `id` out of the replay when its handle is still `expected` and `reset_owner` (which
    // clears the owner's copy, so its next build makes it again) agrees, and destroys it through the deletion queue
    // once the GPU has passed every submission made so far. With resource_mutex_ held exclusively and
    // tracker_mutex_, no replay is preparing and every replay that resolved the handle has been submitted (a
    // replay keeps tracker_mutex_ through its vkQueueSubmit), so those submissions are all covered by the ticket.
    // Only tries the lock: the caller holds the owner's build lock, which a replay waits for under resource_mutex_.
    bool evict_compute_pipeline(std::uintptr_t id, VkPipeline expected, const std::function<bool()>& reset_owner) {
        std::unique_lock lock(resource_mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return false;
        std::unique_lock tlock(tracker_mutex_, std::try_to_lock);
        if (!tlock.owns_lock()) return false;
        const auto it = pipelines_.find(id);
        if (it == pipelines_.end() || !it->second.build) return false;
        std::atomic_ref<VkPipeline> handle(it->second.pipeline);
        if (handle.load(std::memory_order_acquire) != expected || !expected) return false;
        if (!reset_owner()) return false;
        handle.store(VK_NULL_HANDLE, std::memory_order_release);
        pipeline_evictions_.fetch_add(1, std::memory_order_acq_rel);
        defer_destroy(DeferredDeletionQueue::Kind::pipeline, expected);
        return true;
    }

    // PROJECTL6_PIPELINE_PRELOAD: destroys a deferred compute pipeline built ahead of its first use and never resolved into
    // the replay (its handle here still null) once it was kept unused too long. `reset_owner` clears the owner's
    // copy and returns it. Counted as an eviction: a submission that took the owner's handle before this does not
    // store it (prebuild_compute's store), so its replay builds again. No replay is preparing (resource_mutex_
    // exclusive, tracker_mutex_), and no submission used the handle (never stored here); the destroy still goes
    // through the deletion queue. Only tries the locks (the caller holds the owner's build lock, as for the LRU).
    // 1: destroyed; 0: a lock was busy; -1: resolved or gone (the LRU's from now on).
    int expire_unresolved_compute_pipeline(std::uintptr_t id, const std::function<VkPipeline()>& reset_owner) {
        std::unique_lock lock(resource_mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return 0;
        std::unique_lock tlock(tracker_mutex_, std::try_to_lock);
        if (!tlock.owns_lock()) return 0;
        const auto it = pipelines_.find(id);
        if (it == pipelines_.end() || !it->second.build) return -1;
        if (std::atomic_ref<VkPipeline>(it->second.pipeline).load(std::memory_order_acquire)) return -1;
        const VkPipeline owned = reset_owner();
        if (!owned) return -1;
        pipeline_evictions_.fetch_add(1, std::memory_order_acq_rel);
        defer_destroy(DeferredDeletionQueue::Kind::pipeline, owned);
        return 1;
    }

    void remove_pipeline(std::uintptr_t id) {
        std::unique_lock lock(resource_mutex_);
        pipelines_.erase(id);
        graphics_pipelines_.erase(id);
    }
    void add_graphics_pipeline(std::uintptr_t id, const GraphicsPipeline& pipeline) {
        std::unique_lock lock(resource_mutex_);
        graphics_pipelines_[id] = pipeline;
    }
    // Configure before queue creation, when the selected queue family supports compute.
    void set_occlusion_resolve_memory(const VkPhysicalDeviceMemoryProperties& memory) {
        occlusion_resolve_memory_ = memory;
    }

    // For tests and traces.
    VkImageLayout layout(ResourceId id, std::uint32_t subresource) {
        std::lock_guard lock(tracker_mutex_);
        return tracker_.layout(id, subresource);
    }

    bool has_resource(ResourceId id) {
        std::shared_lock lock(resource_mutex_);
        return resources_.find(id) != resources_.end();
    }

    bool ray_tracing_supported() const { return ray_tracing_ && vk.vkCmdBuildAccelerationStructuresKHR != nullptr; }
    bool xdxr_acceleration_structures() const { return xdxr_ != nullptr; }

    // Whether a build's inner nodes are BOX16 (64 bytes, half boxes rounded outward) instead of BOX32: bottom-level
    // builds with MINIMIZE_MEMORY (VK LOW_MEMORY). A top-level build keeps BOX32: it is in world space, where half
    // precision would make boxes metres too large a few kilometres from the origin. The flags of an update must match
    // its build's (D3D12), so prebuild info, the build and its refits agree. WARNING: an update that breaks that rule
    // (MINIMIZE_MEMORY on one and not the other) is refitted with the wrong layout and writes past the structure; it
    // cannot be detected when the command is recorded.
    static bool xdxr_box16(const BuildAccelerationStructure& b) {
        return !b.is_tlas && (b.build_flags & VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR) != 0;
    }
    // Whether a bottom-level build pairs sibling triangles into TRI0/TRI1 leaves: not when the structure may be
    // updated (ALLOW_UPDATE), since a refit rewrites the leaves one triangle each and would leave every TRI1 child
    // reading wrong vertices. xdxr_check refuses an update without ALLOW_UPDATE for that reason. Pairing changes
    // neither the layout nor the tree, so prebuild info does not depend on it.
    static bool xdxr_pair(const BuildAccelerationStructure& b) {
        return !b.is_tlas && !b.update && (b.build_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) == 0;
    }
    // Triangles (BLAS) or instances (TLAS) a build has: what XdxrLayout is computed from, for the build and for
    // GetRaytracingAccelerationStructurePrebuildInfo.
    static std::uint32_t xdxr_elements(const BuildAccelerationStructure& b) {
        if (b.is_tlas) return b.instance_count;
        std::uint64_t n = 0;
        for (const auto& t : b.triangles) n += (t.index_type ? t.index_count : t.vertex_count) / 3;
        return n > 0xffffffffu ? 0xffffffffu : std::uint32_t(n);
    }
    // The geometries as the builder reads them, with `base` added to their VAs; false for an input it cannot read
    // (a vertex format other than R32G32B32_FLOAT or R32G32_FLOAT, an index type other than none/R16/R32).
    static bool xdxr_inputs(const BuildAccelerationStructure& b, std::vector<XdxrTriangles>* out, std::uint64_t base) {
        if (b.is_tlas) return true;
        for (const auto& t : b.triangles) {
            if (t.vertex_format != VK_FORMAT_R32G32B32_SFLOAT && t.vertex_format != VK_FORMAT_R32G32_SFLOAT) return false;
            if (t.index_type > 2) return false;
            const std::uint32_t count = (t.index_type ? t.index_count : t.vertex_count) / 3;
            if (count && !t.vertex_va) return false;
            if (count && t.index_type && !t.index_va) return false;
            if (!out) continue;
            XdxrTriangles g;
            g.vertices = t.vertex_va ? base + t.vertex_va : 0;
            g.vertex_stride = t.vertex_stride;
            g.xy_only = t.vertex_format == VK_FORMAT_R32G32_SFLOAT;
            g.indices = t.index_type && t.index_va ? base + t.index_va : 0;
            g.index_type = t.index_type;
            g.triangle_count = count;
            g.transform = t.transform_va ? base + t.transform_va : 0;
            g.flags = t.flags | (t.opaque ? 1u : 0u);
            out->push_back(g);
        }
        return true;
    }

    void register_acceleration_structure(std::uint64_t va, VkAccelerationStructureKHR as) {
        if (!va || !as) return;
        std::unique_lock lock(resource_mutex_);
        acceleration_structures_[va] = as;
    }

    void unregister_acceleration_structure(std::uint64_t va) {
        if (!va) return;
        std::unique_lock lock(resource_mutex_);
        acceleration_structures_.erase(va);
    }

    VkAccelerationStructureKHR resolve_acceleration_structure(std::uint64_t va) {
        std::shared_lock lock(resource_mutex_);
        const auto it = acceleration_structures_.find(va);
        return it == acceleration_structures_.end() ? VK_NULL_HANDLE : it->second;
    }

    // `prepare` is called at the start of the command buffer of every ExecuteCommandLists, before the lists are
    // written: the device brings the bindless set 0 of the translated shaders up to date there (vulkan_bindless.h)
    // and records what the set needs first. When it fails, nothing of that call is executed.
    void set_transfer_only_family(std::uint32_t family) { transfer_only_family_ = family; }

    void set_bindless_prepare(std::function<bool(VkCommandBuffer)> prepare) {
        std::unique_lock lock(resource_mutex_);
        bindless_prepare_ = std::move(prepare);
    }

    // D24_UNORM_S8_UINT stored as D32: copies of its depth plane run a compute pass (vulkan_depth24.h). `allocate`
    // gives the scratch buffers device-local memory. Without this such a copy is refused as unsupported.
    void enable_depth24(PFN_vkGetDeviceProcAddr get, Depth24Converter::Allocate allocate,
                       std::uint64_t max_storage_range = 1u << 27) {
        std::unique_lock lock(resource_mutex_);
        depth24_ = std::make_unique<Depth24Converter>(get, device_, std::move(allocate), max_storage_range);
        if (!depth24_->loaded()) {
            depth24_.reset();
            return;
        }
        replay_.depth24_prepare = [this](Depth24Job& job, std::vector<Depth24Job>& parts) { return depth24_->prepare(job, parts); };
        replay_.depth24_run = [this](VkCommandBuffer command_buffer, const Depth24Job& job) {
            depth24_->run(command_buffer, job);
        };
    }

    // PROJECTL6_UPSCALE_STANDIN: the pass behind UpscaleBlit commands (vulkan_upscale_blit.h). Without it such a command is
    // skipped with a line.
    void enable_upscale_blit(PFN_vkGetDeviceProcAddr get) {
        std::unique_lock lock(resource_mutex_);
        upscale_ = std::make_unique<UpscaleBlitter>(get, device_);
        if (!upscale_->loaded()) {
            upscale_.reset();
            return;
        }
        replay_.upscale_set = [this](VkImage src, VkFormat format, VkImage dst) {
            return upscale_->set_for(src, format, dst);
        };
        replay_.upscale_run = [this](VkCommandBuffer command_buffer, VkDescriptorSet set, std::uint32_t src_w,
                                     std::uint32_t src_h, std::uint32_t dst_w, std::uint32_t dst_h) {
            upscale_->run(command_buffer, set, src_w, src_h, dst_w, dst_h);
        };
    }

#ifdef _WIN32
    // PROJECTL6_DLSS: DLSS behind DLSS UpscaleBlit commands (vulkan_dlss.h), after enable_upscale_blit (its pack pass and
    // fallback). `allocate` gives the scratch image device-local memory. False when NGX cannot run (logged).
    bool enable_dlss(PFN_vkGetDeviceProcAddr get, VkInstance instance, VkPhysicalDevice physical,
                     PFN_vkGetInstanceProcAddr gipa, DlssUpscaler::Allocate allocate) {
        std::unique_lock lock(resource_mutex_);
        if (!upscale_) return false;
        dlss_ = std::make_unique<DlssUpscaler>(get, device_, std::move(allocate));
        if (!dlss_->init(instance, physical, gipa, get)) {
            dlss_.reset();
            return false;
        }
        replay_.dlss_prepare = [this](DlssJob& job) { return dlss_->prepare(job); };
        replay_.dlss_run = [this](VkCommandBuffer command_buffer, const DlssJob& job) {
            return dlss_->run(command_buffer, job);
        };
        return true;
    }
#endif

    // Copies the replay stages through a buffer (depth <-> colour, vulkan_replay.h) take device-local scratch from
    // `allocate`. Without this such a copy is refused as unsupported.
    void enable_copy_scratch(PFN_vkGetDeviceProcAddr get, ScratchBuffers::Allocate allocate) {
        std::unique_lock lock(resource_mutex_);
        scratch_ = std::make_unique<ScratchBuffers>(get, device_, std::move(allocate));
        if (!scratch_->loaded()) scratch_.reset();
    }

    // Called after that command buffer's submit: true when it was accepted, false when vkQueueSubmit failed. The
    // set keeps its upload pending in the second case, because the copy never reached the GPU.
    void set_bindless_commit(std::function<void(bool)> commit) {
        std::unique_lock lock(resource_mutex_);
        bindless_commit_ = std::move(commit);
    }

    // The set 0 the commands of this ExecuteCommandLists bind, read after `prepare` succeeded and under the same
    // locks (a flush may have made a new set). Without it the pipelines' own set is bound.
    void set_bindless_current(std::function<VkDescriptorSet()> current) {
        std::unique_lock lock(resource_mutex_);
        bindless_current_ = std::move(current);
    }

    void set_bindless_release(DeferredDeletionQueue::BindlessReleaseFn fn, void* user) {
        deletion_queue_.set_bindless_release(fn, user);
    }
    void set_destroy_note(DeferredDeletionQueue::DestroyNoteFn fn, void* user) {
        deletion_queue_.set_destroy_note(fn, user);
    }

    // The ticket of the latest submission: everything submitted so far is at or below it, and a resource that any
    // of that work may use can be freed once completed_retire_ticket() has reached it. Tickets run over all queues,
    // each recorded with its queue's timeline value, so this waits for every queue's timeline to pass what was
    // submitted to it, and never makes a queue wait.
    std::uint64_t submitted_retire_ticket() const { return submitted_ticket_.load(std::memory_order_acquire); }

    // PROJECTL6_VRAM_MIRROR_COMPUTE: true when a registered buffer resource (its own import of title pages, a window slice,
    // ...) holds a byte of [va, va + bytes): its Vulkan descriptors and copies reach those bytes without the window.
    bool buffer_overlaps(std::uint64_t va, std::uint64_t bytes) {
        std::shared_lock lock(resource_mutex_);
        return buffer_vas_.overlaps(va, bytes);
    }

    // A released object is destroyed once the GPU has passed every submission that could use it: the retire ticket
    // runs over all queues (compute and copy included), and the object waits for the ticket after the latest one
    // submitted. Work a queue still HOLDS (queue_holds.h: waiting for a Signal) has no ticket yet: an object released
    // then waits until every operation held at that moment has been submitted, and takes its ticket only then
    // (after_held_). Run 78: a burst of vkDestroyImage/vkFreeMemory 3 ms before every compute queue stopped.
    //
    // PROJECTL6_DESTROY_ALL_QUEUES (default on; =0 the old rule): an ExecuteCommandLists resolves buffers, imports and views
    // into its command buffer from the start of execute_now (prepare, untracked_buffer_at, the bindless flush) until
    // its submit takes a ticket in record_submit_locked. The old rule ("the ticket after the latest submitted") was
    // wrong for such work when another queue submitted first: that queue took ticket S+1, completed, and the object
    // went while the prepared work (ticket S+2) still had to run (K2 gap A; window_release_if_unused runs under the
    // window lock only, so it can drop an import a prepare just handed out). Now every execute is counted from its
    // start to its submission (begin_execute / end_execute, a leaf lock), and an object released while any is in
    // flight is parked (after_exec_) until every execute that was in flight then has submitted; only then does it
    // take its ticket. Tickets are global and retire as a contiguous prefix over all queues (retire_tickets.h), so
    // "completed >= T" is exactly "every queue's timeline has passed everything it was given up to ticket T": the
    // per-queue counters the check needs are the (semaphore, value) pairs recorded with each ticket.
    template<typename VkHandle>
    void defer_destroy(DeferredDeletionQueue::Kind kind, VkHandle handle) {
        const auto raw = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(handle));
        if (!raw) return;
        defer_destroy(kind, raw);
    }

    void defer_destroy(DeferredDeletionQueue::Kind kind, std::uint64_t raw_handle) {
        if (!raw_handle && kind != DeferredDeletionQueue::Kind::bindless_slot) return;
        if (holds_.oldest_outstanding()) {
            const std::uint64_t seq = holds_.current_seq();
            {
                std::lock_guard lock(after_held_mutex_);
                after_held_.push_back({seq, kind, raw_handle});
            }
            static std::atomic<unsigned> logged_kinds{0};
            const unsigned bit = 1u << unsigned(kind);
            if (!(logged_kinds.fetch_or(bit) & bit))
                std::fprintf(stderr, "[rt] vulkan: a released object (kind %u) waits for the work queues hold to be "
                             "submitted before its retire ticket is taken (logged once per kind)\n", unsigned(kind));
            return;
        }
        if (park_after_executes(kind, raw_handle)) return;
        std::lock_guard lock(submit_mutex_);
        // The +1 stays: submissions that resolve objects outside execute_now (the presenter's blit, sparse layout
        // initialization) are not counted as in flight, and the next submission still comes first for them.
        const std::uint64_t safe_ticket = submitted_ticket_.load(std::memory_order_acquire) + 1;
        deletion_queue_.push(safe_ticket, kind, raw_handle);
    }

    static bool destroy_all_queues() {
        static const bool on = [] {
            const char* v = pl6_env::getenv("PROJECTL6_DESTROY_ALL_QUEUES");
            const bool enabled = !(v && v[0] == '0');
            std::fprintf(stderr, "[rt] vulkan: PROJECTL6_DESTROY_ALL_QUEUES: %s\n",
                         enabled ? "on (a released object waits until every ExecuteCommandLists in flight at its "
                                   "release has submitted, then for every queue)"
                                 : "off (=0: the ticket after the latest submitted, as before)");
            return enabled;
        }();
        return on;
    }

    // An ExecuteCommandLists from its start (before anything is resolved) to its submission (record_submit_locked
    // inside submit()) or its failure: the sequence number for end_execute, 0 when PROJECTL6_DESTROY_ALL_QUEUES is off.
    // exec_mutex_ is a leaf: nothing else is locked while it is held.
    std::uint64_t begin_execute() {
        if (!destroy_all_queues()) return 0;
        std::lock_guard lock(exec_mutex_);
        const std::uint64_t seq = ++exec_seq_;
        exec_live_.push_back(seq);
        return seq;
    }
    void end_execute(std::uint64_t seq) {
        if (!seq) return;
        std::lock_guard lock(exec_mutex_);
        for (std::size_t i = 0; i < exec_live_.size(); ++i)
            if (exec_live_[i] == seq) {
                exec_live_[i] = exec_live_.back();
                exec_live_.pop_back();
                break;
            }
    }
    // Parks the object while any execute is in flight: it waits for every execute that started up to now. False
    // when none is in flight (or the switch is off): the caller takes the ticket at once.
    bool park_after_executes(DeferredDeletionQueue::Kind kind, std::uint64_t handle) {
        if (!destroy_all_queues()) return false;
        std::uint64_t parked = 0;
        {
            std::lock_guard lock(exec_mutex_);
            if (exec_live_.empty()) return false;
            after_exec_.push_back({exec_seq_, kind, handle});
            parked = ++exec_parked_;
        }
        if ((parked & (parked - 1)) == 0)
            std::fprintf(stderr, "[rt] vulkan: PROJECTL6_DESTROY_ALL_QUEUES: %llu released objects parked until the "
                         "ExecuteCommandLists in flight at their release had submitted (last kind %u)\n",
                         static_cast<unsigned long long>(parked), unsigned(kind));
        return true;
    }
    // Objects whose in-flight executes have all submitted take the ticket after the latest submitted: their
    // record_submit_locked ran before their end_execute, which this sees through exec_mutex_. `everything`
    // (teardown, after the device is idle): all of them, ticket 0.
    void promote_after_exec(bool everything = false) {
        std::vector<AfterExec> ready;
        {
            std::lock_guard lock(exec_mutex_);
            if (after_exec_.empty()) return;
            std::uint64_t oldest = 0;
            for (const std::uint64_t seq : exec_live_) oldest = oldest ? std::min(oldest, seq) : seq;
            // Barriers only grow (exec_seq_ does), so the ready ones are a prefix.
            while (!after_exec_.empty() && (everything || !oldest || after_exec_.front().barrier < oldest)) {
                ready.push_back(after_exec_.front());
                after_exec_.pop_front();
            }
        }
        if (ready.empty()) return;
        const std::uint64_t safe_ticket = everything ? 0 : submitted_ticket_.load(std::memory_order_acquire) + 1;
        for (const AfterExec& item : ready) deletion_queue_.push(safe_ticket, item.kind, item.handle);
    }

    // Moves the objects whose held work has all been submitted into the deletion queue, with the ticket after the
    // latest submitted (which covers that work). Takes no queue lock: the oldest held operation comes from a leaf lock.
    // PROJECTL6_DESTROY_ALL_QUEUES: an execute may be in flight right now (another queue's prepare that resolved the
    // object before its release, or the held batch's own run); such objects are parked behind it first.
    void promote_after_held(bool everything = false) {
        std::vector<AfterHeld> ready;
        {
            std::lock_guard lock(after_held_mutex_);
            if (after_held_.empty()) return;
            const std::uint64_t oldest = holds_.oldest_outstanding();
            while (!after_held_.empty() && (everything || !oldest || after_held_.front().seq < oldest)) {
                ready.push_back(after_held_.front());
                after_held_.pop_front();
            }
        }
        if (ready.empty()) return;
        // The +1: a submission being recorded under submit_mutex_ right now may still take the current ticket.
        const std::uint64_t safe_ticket = everything ? 0 : submitted_ticket_.load(std::memory_order_acquire) + 1;
        for (const AfterHeld& item : ready)
            if (everything || !park_after_executes(item.kind, item.handle))
                deletion_queue_.push(safe_ticket, item.kind, item.handle);
    }

    // ---- PROJECTL6_DEPTH_UAV (default on; =0: no shadow, the UAV is dropped as before) ----
    // A depth-stencil texture the title writes with compute (run 193: the 1280x720 fmt118 variant mask of the
    // tile-classified deferred lighting, written by lib_cs_02016/02017 through a UAV and then the DEPTH target of
    // 180 Z-EQUAL rect-list draws) has colour shadows the shim makes (make_ds_shadow): its UAVs and plane views
    // (119/120) bind to them. The real image and the depth shadow are kept as one logical image here, in replay
    // order: execute_now walks the lists before anything is resolved and inserts, as recorded commands,
    //  - shadow -> real before a draw that has the real image as its depth target, a copy from it, or a resolve
    //    of it, when a dispatch (any: its tables may reach the UAV) ran since the last sync;
    //  - real -> shadow before a dispatch, a UAV clear or a draw that does not target it (it may sample the 119
    //    view), when a draw targeted it, it was cleared, or a copy wrote it since the last sync.
    // Each copy is bracketed by full memory barriers (the title issues none for this pair: run 112 logged no
    // transition of it); layouts follow the replay's tracker. The title's transitions no longer copy
    // (d3d12/com/d3d12_com.cpp sync_ds_shadow, PROJECTL6_DEPTH_UAV_TRANSITIONS=1 restores that). depth_shadow_mutex_ is a leaf.
    struct DepthShadowPair {
        ResourceId real = 0, depth = 0, stencil = 0;
        bool sync_stencil = false;  // the real image has a stencil plane the stencil shadow mirrors
        bool exact = false;         // D16_UNORM <-> R16_UNORM: the EQUAL test sees the compute-written value
        std::uint32_t per_plane = 1;  // subresources per plane (mips x layers): plane 1 starts here
        std::uint64_t plane1_copies = 0, stencil_clears = 0;  // run 194: title stencil-plane uses redirected
        bool shadow_newer = false, real_newer = false;
        std::uint64_t to_real = 0, to_shadow = 0;
        const char* last = "none yet";  // what last fed the real image (frame dump)
    };
    static bool depth_uav_on() {
        static const bool on = [] {
            const char* v = pl6_env::getenv("PROJECTL6_DEPTH_UAV");
            return !(v && v[0] == '0');
        }();
        return on;
    }
    void register_depth_shadow(ResourceId real, ResourceId depth, ResourceId stencil, bool sync_stencil, bool exact,
                               std::uint32_t per_plane = 1) {
        if (!real || !depth) return;
        std::lock_guard lock(depth_shadow_mutex_);
        for (const DepthShadowPair& p : depth_shadows_)
            if (p.real == real) return;
        DepthShadowPair p;
        p.real = real;
        p.depth = depth;
        p.stencil = stencil;
        p.sync_stencil = sync_stencil && stencil;
        p.exact = exact;
        p.per_plane = per_plane ? per_plane : 1;
        depth_shadows_.push_back(p);
        depth_shadow_count_.store(depth_shadows_.size(), std::memory_order_relaxed);
        if (!depth_shadow_started_) depth_shadow_started_ = lifetime_now_ms();
    }
    void forget_depth_shadow(ResourceId real) {
        if (!depth_shadow_count_.load(std::memory_order_relaxed)) return;
        std::lock_guard lock(depth_shadow_mutex_);
        std::erase_if(depth_shadows_, [&](const DepthShadowPair& p) { return p.real == real; });
        depth_shadow_count_.store(depth_shadows_.size(), std::memory_order_relaxed);
    }
    // For the frame dump: what last fed `real`'s depth (null: not a shadowed texture).
    const char* depth_shadow_feed(ResourceId real, std::uint64_t& to_real, std::uint64_t& to_shadow) {
        if (!depth_shadow_count_.load(std::memory_order_relaxed)) return nullptr;
        std::lock_guard lock(depth_shadow_mutex_);
        for (const DepthShadowPair& p : depth_shadows_)
            if (p.real == real) {
                to_real = p.to_real;
                to_shadow = p.to_shadow;
                return p.last;
            }
        return nullptr;
    }
    // Fills `out` with the lists to replay (patched copies in `storage`) and returns true when any was patched.
    bool patch_depth_shadows(std::span<const CommandList* const> lists, std::vector<CommandList>& storage,
                             std::vector<const CommandList*>& out) {
        if (!depth_shadow_count_.load(std::memory_order_relaxed)) return false;
        std::lock_guard lock(depth_shadow_mutex_);
        if (depth_shadows_.empty()) return false;
        namespace y = d3d12_sync;
        const Command full_barrier = GlobalBarrier{y::all, y::all, d3d12_access::common, d3d12_access::common};
        const auto copy = [](ResourceId dst, ResourceId src, std::uint32_t dst_sub, std::uint32_t src_sub) -> Command {
            return CopyTexture{CopyLocation{dst, false, dst_sub, 0, 0, 0, 0, 0}, 0, 0, 0,
                               CopyLocation{src, false, src_sub, 0, 0, 0, 0, 0}, false, {}};
        };
        bool any = false;
        storage.reserve(lists.size());
        out.reserve(lists.size());
        std::vector<std::pair<std::size_t, Command>> inserts, replace;
        for (const CommandList* list : lists) {
            inserts.clear();
            replace.clear();
            const auto commands = list->commands();
            const auto sync = [&](std::size_t at, DepthShadowPair& p, bool to_real) {
                inserts.emplace_back(at, full_barrier);
                if (to_real) {
                    inserts.emplace_back(at, copy(p.real, p.depth, 0, 0));
                    if (p.sync_stencil) inserts.emplace_back(at, copy(p.real, p.stencil, 1, 0));
                    p.shadow_newer = false;
                    ++p.to_real;
                    p.last = p.exact ? "shadow->depth copy (D16<-R16_UNORM, exact)"
                                     : "shadow->depth copy (D32F<-R32F, not bit-exact for EQUAL)";
                } else {
                    inserts.emplace_back(at, copy(p.depth, p.real, 0, 0));
                    if (p.sync_stencil) inserts.emplace_back(at, copy(p.stencil, p.real, 0, 1));
                    p.real_newer = false;
                    ++p.to_shadow;
                }
                inserts.emplace_back(at, full_barrier);
            };
            for (std::size_t i = 0; i < commands.size(); ++i) {
                const Command& c = commands[i];
                const bool compute = std::holds_alternative<Dispatch>(c) || std::holds_alternative<ClearUnorderedAccess>(c) ||
                                     std::holds_alternative<ExecuteIndirect>(c);
                const Draw* draw = std::get_if<Draw>(&c);
                const ClearDepthStencil* clear = std::get_if<ClearDepthStencil>(&c);
                ResourceId copy_dst = 0, copy_src = 0;
                if (const auto* t = std::get_if<CopyTexture>(&c)) {
                    copy_dst = t->dst.resource;
                    copy_src = t->src.resource;
                } else if (const auto* r = std::get_if<CopyResource>(&c)) {
                    copy_dst = r->dst;
                    copy_src = r->src;
                } else if (const auto* s = std::get_if<ResolveSubresource>(&c)) {
                    copy_dst = s->dst;
                    copy_src = s->src;
                }
                if (!compute && !draw && !clear && !copy_dst && !copy_src) continue;
                // Run 194: the fmt118 image stored as D16_UNORM has no plane 1, but the title still copies its stencil
                // plane (subresource >= per_plane) and clears it: those go to the stencil shadow (R8_UINT, its plane-1
                // UAVs and 120 views already bind there), instead of failing the whole list as an invalid subresource.
                if (const auto* t = std::get_if<CopyTexture>(&c)) {
                    CopyTexture moved = *t;
                    bool changed = false;
                    for (DepthShadowPair& p : depth_shadows_) {
                        if (p.sync_stencil || !p.stencil) continue;
                        for (CopyLocation* at : {&moved.dst, &moved.src})
                            if (at->resource == p.real && !at->footprint && at->subresource >= p.per_plane) {
                                at->resource = p.stencil;
                                at->subresource -= p.per_plane;
                                changed = true;
                                ++p.plane1_copies;
                            }
                    }
                    if (changed) {
                        replace.emplace_back(i, Command{std::move(moved)});
                        copy_dst = std::get<CopyTexture>(replace.back().second).dst.resource;
                        copy_src = std::get<CopyTexture>(replace.back().second).src.resource;
                    }
                }
                if (clear && (clear->flags & clear_stencil)) {
                    for (DepthShadowPair& p : depth_shadows_) {
                        if (p.sync_stencil || !p.stencil || clear->target.resource != p.real) continue;
                        // The stencil value as R8_UINT (the colour clear converts it numerically).
                        ClearRenderTarget s{TargetView{p.stencil, clear->target.mip, clear->target.first_layer,
                                                       clear->target.layer_count},
                                            ClearColor{float(clear->stencil), 0.0f, 0.0f, 0.0f}, clear->rects};
                        inserts.emplace_back(i + 1, full_barrier);
                        inserts.emplace_back(i + 1, Command{std::move(s)});
                        inserts.emplace_back(i + 1, full_barrier);
                        ++p.stencil_clears;
                    }
                }
                for (DepthShadowPair& p : depth_shadows_) {
                    const bool targets = draw && draw->depth.resource == p.real;
                    if (compute) {
                        if (p.real_newer) sync(i, p, false);
                        p.shadow_newer = true;  // conservative: any dispatch may write the UAV
                    } else if (draw) {
                        if (targets) {
                            if (p.shadow_newer) sync(i, p, true);
                            p.real_newer = true;  // conservative: its pipeline may write depth
                        } else if (p.real_newer) {
                            sync(i, p, false);
                        }
                    } else if (clear && clear->target.resource == p.real) {
                        p.shadow_newer = false;
                        p.real_newer = true;
                        p.last = "a depth clear";
                    } else {
                        if (copy_src == p.real && p.shadow_newer) sync(i, p, true);
                        if (copy_dst == p.real) {
                            p.shadow_newer = false;
                            p.real_newer = true;
                            p.last = "a copy into it";
                        }
                    }
                }
            }
            if (inserts.empty() && replace.empty()) {
                out.push_back(list);
                continue;
            }
            std::stable_sort(inserts.begin(), inserts.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
            storage.push_back(list->with_inserted(inserts, replace));
            out.push_back(&storage.back());
            any = true;
        }
        const std::uint64_t now = lifetime_now_ms();
        if (now - depth_shadow_line_at_ >= 10000) {
            depth_shadow_line_at_ = now;
            std::uint64_t to_real = 0, to_shadow = 0, exact = 0, plane1 = 0, sclears = 0;
            for (const DepthShadowPair& p : depth_shadows_) {
                to_real += p.to_real;
                to_shadow += p.to_shadow;
                exact += p.exact ? 1 : 0;
                plane1 += p.plane1_copies;
                sclears += p.stencil_clears;
            }
            std::fprintf(stderr, "[rt] vulkan: PROJECTL6_DEPTH_UAV over %.1f s: %llu shadow->depth copies, %llu "
                         "depth->shadow, textures %zu (%llu exact D16/R16_UNORM); stencil-plane copies %llu and stencil clears "
                         "%llu went to the stencil shadow\n",
                         double(now - depth_shadow_started_) / 1000.0, static_cast<unsigned long long>(to_real),
                         static_cast<unsigned long long>(to_shadow), depth_shadows_.size(),
                         static_cast<unsigned long long>(exact), static_cast<unsigned long long>(plane1),
                         static_cast<unsigned long long>(sclears));
        }
        return any;
    }
    // ---- PROJECTL6_BUFFER_LIFETIME (default on; =0: buffer and memory go to defer_destroy as before, no records) ----
    // Every GPU-visible buffer the runtime destroys for the title (upload/readback/default buffers with their own
    // memory, slot-133 host imports, title-window imports) goes through release_gpu_buffer: the same all-queues
    // rule as defer_destroy (it is a defer_destroy of kind gpu_buffer), then, for a title buffer whose console VA
    // lies outside the arena (`grace`), a grace period: the title may release a buffer whose VA it already wrote into
    // data a LATER frame's shaders read (on the console that memory just stays valid until it is reused).
    // PROJECTL6_BUFFER_GRACE_MS (default 2000; 0 none) after every queue is past it, at most PROJECTL6_BUFFER_GRACE_MB (default
    // 512) in grace, the oldest released first. The last 4096 destroys stay in a ring (kind, VA, device range,
    // release / GPU-done / destroy times, the tickets) for the device-fault report (report_gpu_buffer_lifetime).
    // lifetime_.mutex is a leaf; the Vulkan destroys run outside it.
    struct GpuBufferRelease {
        const char* kind = "";  // a string literal
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::uint64_t va = 0;      // the console VA the title had for it (0: none)
        std::uint64_t device = 0;  // its device address (0: unknown)
        std::uint64_t bytes = 0;
        bool grace = false;
        // PROJECTL6_VA_PAGE_MAP: its VA's pages were set in the runtime's page map (DeviceState::note_outside_va); they
        // are cleared through the page-unmap hook once it is destroyed (after the queues and the grace).
        bool page_mapped = false;
    };
    // PROJECTL6_VA_PAGE_MAP: called for every destroyed record with page_mapped, outside lifetime_.mutex, after the
    // buffer and memory are gone.
    using PageUnmapFn = void (*)(void* user, std::uint64_t va, std::uint64_t bytes);
    void set_page_unmap_hook(PageUnmapFn fn, void* user) {
        page_unmap_user_ = user;
        page_unmap_fn_ = fn;
    }
    struct LifetimeEntry {
        GpuBufferRelease r;
        std::uint64_t release_ms = 0, done_ms = 0, destroy_ms = 0;  // lifetime_now_ms(); 0: not yet
        std::uint64_t submitted_at_release = 0;  // the latest submitted ticket at the release
        std::uint64_t ticket = 0;     // the retire ticket it waited for (after any parking)
        std::uint64_t completed = 0;  // the completed prefix (every queue) when it was reached
        bool cut = false;             // its grace was cut short by the byte cap
    };
    struct LifetimeState {
        static constexpr std::size_t kRing = 4096;
        std::mutex mutex;  // leaf
        std::uint64_t next_id = 0;
        std::unordered_map<std::uint64_t, LifetimeEntry> pending;  // released, waiting for the queues
        std::deque<LifetimeEntry> grace;                           // every queue is past them; oldest first
        std::uint64_t grace_bytes = 0, grace_entered = 0, grace_cut = 0;
        std::vector<LifetimeEntry> ring;  // the last kRing destroys (allocated at the first)
        std::uint64_t ring_next = 0, released = 0, destroyed = 0;
    };
    static bool buffer_lifetime_on() {
        static const bool on = [] {
            const char* v = pl6_env::getenv("PROJECTL6_BUFFER_LIFETIME");
            return !(v && v[0] == '0');
        }();
        return on;
    }
    static std::uint64_t lifetime_env(const char* name, std::uint64_t fallback) {
        const char* v = pl6_env::getenv(name);
        if (!v || !*v) return fallback;
        char* end = nullptr;
        const unsigned long long n = std::strtoull(v, &end, 10);
        return end && end != v ? std::uint64_t(n) : fallback;
    }
    static std::uint64_t lifetime_now_ms() {
        static const auto epoch = std::chrono::steady_clock::now();
        return std::uint64_t(
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - epoch).count());
    }

    void release_gpu_buffer(const GpuBufferRelease& r) {
        if (!r.buffer && !r.memory) return;
        if (!buffer_lifetime_on()) {
            defer_destroy(DeferredDeletionQueue::Kind::buffer, r.buffer);
            defer_destroy(DeferredDeletionQueue::Kind::device_memory, r.memory);
            return;
        }
        std::uint64_t id = 0;
        {
            std::lock_guard lock(lifetime_.mutex);
            id = ++lifetime_.next_id;
            LifetimeEntry& e = lifetime_.pending[id];
            e.r = r;
            e.release_ms = lifetime_now_ms();
            e.submitted_at_release = submitted_ticket_.load(std::memory_order_acquire);
            ++lifetime_.released;
        }
        defer_destroy(DeferredDeletionQueue::Kind::gpu_buffer, id);
    }

    // The deletion queue reached a gpu_buffer item: every queue is past what could use it.
    static void gpu_buffer_done_thunk(void* user, std::uint64_t id, std::uint64_t ticket, std::uint64_t completed) {
        static_cast<VulkanContext*>(user)->gpu_buffer_done(id, ticket, completed);
    }
    void gpu_buffer_done(std::uint64_t id, std::uint64_t ticket, std::uint64_t completed) {
        static const std::uint64_t grace_ms = lifetime_env("PROJECTL6_BUFFER_GRACE_MS", 2000);
        static const std::uint64_t grace_cap = lifetime_env("PROJECTL6_BUFFER_GRACE_MB", 512) << 20;
        std::vector<LifetimeEntry> now_out;
        std::uint64_t entered = 0, in_grace = 0, grace_bytes = 0, cut = 0;
        {
            std::lock_guard lock(lifetime_.mutex);
            const auto it = lifetime_.pending.find(id);
            if (it == lifetime_.pending.end()) return;
            LifetimeEntry e = it->second;
            lifetime_.pending.erase(it);
            e.done_ms = lifetime_now_ms();
            e.ticket = ticket;
            e.completed = completed;
            // completed == UINT64_MAX: teardown (the device is idle), nothing is kept.
            if (e.r.grace && grace_ms && completed != UINT64_MAX) {
                lifetime_.grace.push_back(e);
                lifetime_.grace_bytes += e.r.bytes;
                entered = ++lifetime_.grace_entered;
                while (lifetime_.grace_bytes > grace_cap && !lifetime_.grace.empty()) {
                    LifetimeEntry& oldest = lifetime_.grace.front();
                    lifetime_.grace_bytes -= oldest.r.bytes;
                    oldest.cut = true;
                    now_out.push_back(oldest);
                    lifetime_.grace.pop_front();
                    cut = ++lifetime_.grace_cut;
                }
                in_grace = lifetime_.grace.size();
                grace_bytes = lifetime_.grace_bytes;
            } else {
                now_out.push_back(e);
            }
        }
        if (entered && (entered & (entered - 1)) == 0)
            std::fprintf(stderr, "[rt] vulkan: PROJECTL6_BUFFER_GRACE: %llu released title buffers with a VA outside the "
                         "arena kept %llu ms past every queue; in grace now: %llu buffers, %.1f MiB (cap %llu MiB, "
                         "%llu cut short by it; PROJECTL6_BUFFER_GRACE_MS / PROJECTL6_BUFFER_GRACE_MB)\n",
                         static_cast<unsigned long long>(entered), static_cast<unsigned long long>(grace_ms),
                         static_cast<unsigned long long>(in_grace), grace_bytes / 1048576.0,
                         static_cast<unsigned long long>(grace_cap >> 20), static_cast<unsigned long long>(cut));
        destroy_lifetime_entries(now_out);
    }

    // The grace period of the oldest ones ran out (or `everything`: teardown).
    void expire_buffer_grace(bool everything = false) {
        static const std::uint64_t grace_ms = lifetime_env("PROJECTL6_BUFFER_GRACE_MS", 2000);
        std::vector<LifetimeEntry> out;
        {
            std::lock_guard lock(lifetime_.mutex);
            if (lifetime_.grace.empty()) return;
            const std::uint64_t now = lifetime_now_ms();
            while (!lifetime_.grace.empty() && (everything || now - lifetime_.grace.front().done_ms >= grace_ms)) {
                lifetime_.grace_bytes -= lifetime_.grace.front().r.bytes;
                out.push_back(lifetime_.grace.front());
                lifetime_.grace.pop_front();
            }
        }
        destroy_lifetime_entries(out);
    }

    void destroy_lifetime_entries(std::vector<LifetimeEntry>& out) {
        if (out.empty()) return;
        for (const LifetimeEntry& e : out) {
            if (e.r.buffer) vk.vkDestroyBuffer(device_, e.r.buffer, nullptr);
            if (e.r.memory) vk.vkFreeMemory(device_, e.r.memory, nullptr);
        }
        if (const PageUnmapFn unmap = page_unmap_fn_)
            for (const LifetimeEntry& e : out)
                if (e.r.page_mapped) unmap(page_unmap_user_, e.r.va, e.r.bytes);
        const std::uint64_t now = lifetime_now_ms();
        std::uint64_t destroyed = 0;
        {
            std::lock_guard lock(lifetime_.mutex);
            if (lifetime_.ring.empty()) lifetime_.ring.resize(LifetimeState::kRing);
            for (LifetimeEntry& e : out) {
                e.destroy_ms = now;
                lifetime_.ring[lifetime_.ring_next++ % LifetimeState::kRing] = e;
            }
            const std::uint64_t before = lifetime_.destroyed;
            lifetime_.destroyed += out.size();
            // Logged when the count passes a power of two.
            for (std::uint64_t p = 1; p && p <= lifetime_.destroyed; p <<= 1)
                if (p > before) destroyed = lifetime_.destroyed;
        }
        if (destroyed)
            std::fprintf(stderr, "[rt] vulkan: PROJECTL6_BUFFER_LIFETIME: %llu GPU-visible buffers destroyed after every "
                         "queue was past them (last: %s, VA 0x%llx, device 0x%llx + 0x%llx)\n",
                         static_cast<unsigned long long>(destroyed), out.back().r.kind,
                         static_cast<unsigned long long>(out.back().r.va),
                         static_cast<unsigned long long>(out.back().r.device),
                         static_cast<unsigned long long>(out.back().r.bytes));
    }

    // Device fault: whether `at` (a device address) lies in a buffer released through release_gpu_buffer that is
    // waiting for the queues, is in grace, or was destroyed (the last 4096), or up to 64 KiB past one. The lock is
    // tried for 2 s only (the thread that lost the device may hold it).
    void report_gpu_buffer_lifetime(std::uint64_t at) {
        if (!buffer_lifetime_on()) {
            std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_BUFFER_LIFETIME is off: no record of released buffers\n");
            return;
        }
        std::vector<LifetimeEntry> pending, grace, ring;
        std::uint64_t released = 0, destroyed = 0, ring_next = 0;
        bool locked = false;
        for (int k = 0; k < 200 && !(locked = lifetime_.mutex.try_lock()); ++k)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (!locked) {
            std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_BUFFER_LIFETIME: the record lock stayed busy for 2 s\n");
            return;
        }
        for (const auto& [id, e] : lifetime_.pending) pending.push_back(e);
        grace.assign(lifetime_.grace.begin(), lifetime_.grace.end());
        ring = lifetime_.ring;
        released = lifetime_.released;
        destroyed = lifetime_.destroyed;
        ring_next = lifetime_.ring_next;
        lifetime_.mutex.unlock();
        const std::uint64_t now = lifetime_now_ms();
        const auto ago = [&](std::uint64_t ms) { return ms ? static_cast<long long>(now - ms) : -1ll; };
        const auto print = [&](const char* state, const LifetimeEntry& e) {
            const bool inside = at >= e.r.device && at - e.r.device < e.r.bytes;
            std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_BUFFER_LIFETIME: %s %s, %s: VA 0x%llx, device 0x%llx..0x%llx "
                         "(fault at +0x%llx), released %lld ms ago (submitted ticket then %llu), every queue past it "
                         "%lld ms ago (its ticket %llu, completed %llu), destroyed %lld ms ago%s\n",
                         inside ? "INSIDE" : "just past", state, e.r.kind, static_cast<unsigned long long>(e.r.va),
                         static_cast<unsigned long long>(e.r.device),
                         static_cast<unsigned long long>(e.r.device + e.r.bytes),
                         static_cast<unsigned long long>(at - e.r.device), ago(e.release_ms),
                         static_cast<unsigned long long>(e.submitted_at_release), ago(e.done_ms),
                         static_cast<unsigned long long>(e.ticket), static_cast<unsigned long long>(e.completed),
                         ago(e.destroy_ms),
                         e.cut ? " (its grace was cut short by PROJECTL6_BUFFER_GRACE_MB)" : e.r.grace ? " (had grace)" : "");
        };
        const auto close_to = [&](const LifetimeEntry& e) {
            return e.r.device && at >= e.r.device && at - e.r.device < e.r.bytes + 0x10000;
        };
        unsigned hits = 0;
        for (const auto& e : pending)
            if (close_to(e)) ++hits, print("a released buffer still waiting for the queues (alive)", e);
        for (const auto& e : grace)
            if (close_to(e)) ++hits, print("a released buffer IN GRACE (alive)", e);
        const std::size_t kept = ring.empty() ? 0 : std::size_t(std::min<std::uint64_t>(ring_next, ring.size()));
        for (std::size_t i = 0; i < kept; ++i) {
            const LifetimeEntry& e = ring[(ring_next - 1 - i) % ring.size()];
            if (close_to(e)) ++hits, print("a buffer DESTROYED through PROJECTL6_BUFFER_LIFETIME", e);
        }
        std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_BUFFER_LIFETIME: 0x%llx: %u record(s) hold it or end up to 64 KiB "
                     "below it (%llu buffers released, %llu destroyed so far; %zu waiting for the queues, %zu in "
                     "grace, the last %zu destroys searched)\n", static_cast<unsigned long long>(at), hits,
                     static_cast<unsigned long long>(released), static_cast<unsigned long long>(destroyed),
                     pending.size(), grace.size(), kept);
    }

    // Waits (not for the device: for the queues' timelines) until every submission up to `ticket` is done, then
    // returns the completed ticket. For a caller whose list of retired objects has grown past what it will hold.
    std::uint64_t wait_retire_ticket(std::uint64_t ticket) {
        std::vector<std::pair<VkSemaphore, std::uint64_t>> pending;
        {
            std::lock_guard lock(submit_mutex_);
            if (is_device_lost()) return 0;
            pending = retire_tickets_.pending_through(ticket);
        }
        if (!pending.empty()) {
            std::vector<VkSemaphore> semaphores;
            std::vector<std::uint64_t> values;
            for (const auto& [semaphore, value] : pending) {
                semaphores.push_back(semaphore);
                values.push_back(value);
            }
            VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wait.semaphoreCount = std::uint32_t(semaphores.size());
            wait.pSemaphores = semaphores.data();
            wait.pValues = values.data();
            vk.vkWaitSemaphores(device_, &wait, UINT64_MAX);  // outside submit_mutex_: a signal may need it
        }
        return completed_retire_ticket();
    }

    // As wait_retire_ticket, at most `timeout_ns`: true once every submission up to `ticket` is done (or the device is
    // lost: nothing will run any more), false on the timeout. PROJECTL6_HEAP_SYNC_WAIT (d3d12/vk/device_vk.cpp).
    bool wait_retire_ticket_for(std::uint64_t ticket, std::uint64_t timeout_ns) {
        std::vector<std::pair<VkSemaphore, std::uint64_t>> pending;
        {
            std::lock_guard lock(submit_mutex_);
            if (is_device_lost()) return true;
            pending = retire_tickets_.pending_through(ticket);
        }
        if (pending.empty()) return true;
        std::vector<VkSemaphore> semaphores;
        std::vector<std::uint64_t> values;
        semaphores.reserve(pending.size());
        values.reserve(pending.size());
        for (const auto& [semaphore, value] : pending) {
            semaphores.push_back(semaphore);
            values.push_back(value);
        }
        VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wait.semaphoreCount = std::uint32_t(semaphores.size());
        wait.pSemaphores = semaphores.data();
        wait.pValues = values.data();
        const VkResult result = vk.vkWaitSemaphores(device_, &wait, timeout_ns);  // outside submit_mutex_
        if (result == VK_ERROR_DEVICE_LOST) {
            mark_device_lost();
            return true;
        }
        return result == VK_SUCCESS;
    }

    // The bindless flush of this ExecuteCommandLists started a new set generation, whose table upload is in its
    // command buffer: called from the `prepare` callback (tracker_mutex_ held), so execute() makes every other
    // queue's next submission wait for this one, which binds the new set.
    void note_bindless_upload() { bindless_upload_pending_ = true; }

    std::uint64_t completed_retire_ticket() {
        std::lock_guard lock(submit_mutex_);
        if (is_device_lost()) return 0;
        return retire_tickets_.completed([this](VkSemaphore semaphore, std::uint64_t value) {
            std::uint64_t done = 0;
            return vk.vkGetSemaphoreCounterValue(device_, semaphore, &done) == VK_SUCCESS && done >= value;
        });
    }

    // UINT64_MAX (teardown, the device idle): everything goes, parked objects and buffers in grace included.
    void drain_deleted_resources(std::uint64_t current_ticket) {
        const bool everything = current_ticket == UINT64_MAX;
        promote_after_held(everything);
        promote_after_exec(everything);
        deletion_queue_.drain(current_ticket, device_, vk);
        expire_buffer_grace(everything);
    }

    // PROJECTL6_FREE_OUTSIDE_LOCK (default on; =0 drains in acquire() as before): deferred destroys run on a reaper
    // thread of their own. Before, VulkanQueue::acquire drained them inside execute_now with resource_mutex_ held
    // shared, so a slow vkFreeMemory (run 107: 5 s in NtGdiDdDDIDestroyAllocation2; run 104: 1.7 s a call) kept
    // every add_resource (the title's CreateCommittedResource) waiting. Tickets still decide what may go.
    static bool free_outside_lock() {
        static const bool on = [] {
            const char* v = pl6_env::getenv("PROJECTL6_FREE_OUTSIDE_LOCK");
            return !(v && v[0] == '0');
        }();
        return on;
    }
    void wake_reaper() {
        {
            std::lock_guard lock(reaper_mutex_);
            if (reaper_stop_) return;
            reaper_wake_ = true;
            if (!reaper_.joinable()) reaper_ = std::thread([this] { reaper_loop(); });
        }
        reaper_cv_.notify_one();
    }
    void stop_reaper() {
        {
            std::lock_guard lock(reaper_mutex_);
            reaper_stop_ = true;
        }
        reaper_cv_.notify_one();
        if (reaper_.joinable()) reaper_.join();
    }
    void reaper_loop() {
        auto last_log = std::chrono::steady_clock::now();
        for (;;) {
            {
                std::unique_lock lock(reaper_mutex_);
                reaper_cv_.wait_for(lock, std::chrono::milliseconds(20), [&] { return reaper_stop_ || reaper_wake_; });
                if (reaper_stop_) return;
                reaper_wake_ = false;
            }
            if (!is_device_lost()) drain_deleted_resources(completed_retire_ticket());
            const auto now = std::chrono::steady_clock::now();
            if (now - last_log >= std::chrono::seconds(5)) {
                std::uint64_t frees = 0;
                double total = 0, longest = 0;
                deletion_queue_.take_free_stats(frees, total, longest);
                if (frees)
                    std::fprintf(stderr, "[rt] vulkan: reaper in %.1f s: %llu deferred destroys, %.1f ms in all, "
                                 "longest %.1f ms, %zu pending (%llu pushed out of ticket order so far)\n",
                                 std::chrono::duration<double>(now - last_log).count(),
                                 static_cast<unsigned long long>(frees), total, longest, deletion_queue_.pending(),
                                 static_cast<unsigned long long>(deletion_queue_.unordered_pushes()));
                last_log = now;
            }
        }
    }

    // Both methods are called with submit_mutex_ held. A queue's own progress timeline is
    // monotonic even when another queue completes first; global tickets are retired in order.
    void record_submit_locked(VkSemaphore progress, std::uint64_t value) {
        const auto ticket = submitted_ticket_.fetch_add(1, std::memory_order_acq_rel) + 1;
        retire_tickets_.record(ticket, progress, value);
    }
    void retire_queue_idle_locked(VkSemaphore progress) {
        retire_tickets_.queue_idle(progress);
    }

    VulkanDeviceFunctions vk;
    VkPipeline pool_sizer_ = VK_NULL_HANDLE;  // presize_local_memory
    VkPipelineLayout pool_sizer_layout_ = VK_NULL_HANDLE;

    // Vulkan requires external synchronisation of a VkQueue; every D3D12 queue of the device may share one.
    OwnedMutex& submit_mutex() { return submit_mutex_; }

    // Hang dump: the owners of the context's locks, and every queue's state (submitted, done, held work and the
    // waits of the first held operation). Defined after VulkanQueue.
    std::string debug_locks() const {
        return submit_mutex_.describe("submit_mutex") + tracker_mutex_.describe("tracker_mutex");
    }
    std::string debug_queues();
    // Each live direct queue's progress semaphore and the value it has submitted up to: a present on its own VkQueue
    // waits for these, as a D3D12 present follows the work submitted before it. Defined after VulkanQueue.
    void direct_queue_points(std::vector<VkSemaphore>& semaphores, std::vector<std::uint64_t>& values);
    // The presenter's timeline after a blit (`value`): every queue's next ExecuteCommandLists waits for it, so the
    // title does not write or transition what the blit still reads (it used to share the presenter's VkQueue).
    void publish_present(VkSemaphore semaphore, std::uint64_t value) {
        std::lock_guard lock(storage_mutex_);
        present_semaphore_ = semaphore;
        present_value_ = value;
        ++present_version_;
    }
    void forget_present(VkSemaphore semaphore) {
        std::lock_guard lock(storage_mutex_);
        if (present_semaphore_ == semaphore) present_semaphore_ = VK_NULL_HANDLE;
    }
    // Waits up to `timeout_ms` for every queue's GPU work submitted so far to complete; false when some is still
    // running then (or the device is lost). Defined after VulkanQueue.
    bool wait_queues_idle(std::uint64_t timeout_ms);

    // Set by the D3D12 layer when VK_EXT_device_fault is on (by default where the driver has it; PROJECTL6_DEVICE_FAULT=0
    // turns it off): prints what the driver says faulted. Called once, on the first loss.
    static inline void (*device_fault_report)() = nullptr;
    // Set by the D3D12 layer: prints the inputs of the last dispatches that can hang (lib_cs_03138/03141/03146) as the
    // CPU sees them now. Called once, on the first loss.
    static inline void (*device_lost_inputs)() = nullptr;

    void mark_device_lost() noexcept {
        if (!device_lost_.exchange(true, std::memory_order_acq_rel)) {
            std::fputs("[rt] vulkan: VK_ERROR_DEVICE_LOST: the GPU device was lost; fences now read UINT64_MAX\n", stderr);
            gpu_times::report_lost();  // PROJECTL6_GPU_TIMES first (quick): the spans of the unfinished command buffers
            if (device_fault_report) device_fault_report();
            else
                std::fputs("[rt] vulkan: no VK_EXT_device_fault report (the driver lacks it, or PROJECTL6_DEVICE_FAULT=0)\n",
                           stderr);
            gpu_checkpoints::report_trail();
            if (device_lost_inputs) device_lost_inputs();
            std::fflush(stderr);
            wait_hold::release_for_good("device lost");  // PROJECTL6_WAIT_HOLD: audio and the title clock run again
        }
        if (fence_dispatcher_) {
            try {
                fence_dispatcher_->notify_device_lost();
            } catch (...) {
            }
        }
    }
    bool is_device_lost() const noexcept { return device_lost_.load(std::memory_order_acquire); }

    void set_signal_event_fn(FenceWaitDispatcher::SignalEventFn fn) {
        if (fence_dispatcher_) fence_dispatcher_->set_signal_event_fn(fn);
    }
    void enqueue_fence_wait(VkSemaphore sem, std::uint64_t value, void* event_handle) {
        if (fence_dispatcher_) fence_dispatcher_->enqueue(sem, value, event_handle);
    }
    void enqueue_fence_callback(VkSemaphore sem, std::uint64_t value, std::function<void()> cb) {
        if (fence_dispatcher_) fence_dispatcher_->enqueue_callback(sem, value, std::move(cb));
    }
    void cancel_fence_waits(VkSemaphore sem) {
        if (fence_dispatcher_) fence_dispatcher_->cancel(sem);
    }
    std::string debug_fence_waits() { return fence_dispatcher_ ? fence_dispatcher_->debug_pending() : std::string(); }

    // Cross-queue Wait-before-Signal: per fence, the highest value a Signal was submitted for, and the queues that
    // hold batches until one is (queue_holds.h).
    QueueHolds<VkSemaphore>& holds() { return holds_; }

private:
    friend class VulkanQueue;
    friend class VulkanPresenter;

    // buffer_at finds a buffer by VA: one with no image, a VkBuffer, a VA and bytes (what the linear search it replaced
    // accepted). Both are called with resource_mutex_ held uniquely.
    static bool addressable(const ResourceBinding& b) { return !b.image && b.buffer && b.va && b.size; }
    void unindex_buffer(ResourceId id, const ResourceBinding& b) {
        if (addressable(b)) buffer_vas_.erase(b.va, id);
    }
    // resources_[id] = binding, with the VA index kept in step (a re-registered ID drops its old range first).
    void set_resource_locked(ResourceId id, const ResourceBinding& binding) {
        auto [it, inserted] = resources_.try_emplace(id, binding);
        if (!inserted) {
            unindex_buffer(id, it->second);
            it->second = binding;
        }
        if (addressable(binding)) buffer_vas_.insert(binding.va, binding.size, id);
        if (!buffer_twins_.empty()) redirect_resource_locked(id, it->second);  // PROJECTL6_RESIDENT_HEAP
    }
    // PROJECTL6_RESIDENT_HEAP: the redirect copy of a buffer resource whose VkBuffer has a twin (or none).
    void redirect_resource_locked(ResourceId id, const ResourceBinding& binding) {
        const auto t = binding.image ? buffer_twins_.end() : buffer_twins_.find(binding.buffer);
        if (t == buffer_twins_.end()) {
            redirected_.erase(id);
            return;
        }
        ResourceBinding copy = binding;
        copy.buffer = t->second;
        redirected_.insert_or_assign(id, copy);
    }

    // PROJECTL6_RESIDENT_HEAP: a resource over a resident import reads as its redirect copy (the twin, same offset); the
    // original binding in resources_ stays as created (remove_resource, the destroy path).
    const ResourceBinding* resolve_quiet(ResourceId id) const {
        if (!redirected_.empty()) {
            const auto r = redirected_.find(id);
            if (r != redirected_.end()) return &r->second;
        }
        const auto it = resources_.find(id);
        return it == resources_.end() ? nullptr : &it->second;
    }
    // A binding for recording: a buffer resource over pages PROJECTL6_VRAM_MIRROR_COVERED guarded gives them back first
    // (its VkBuffer reaches its import, not the window).
    const ResourceBinding* resolve(ResourceId id) const {
        const ResourceBinding* b = resolve_quiet(id);
        if (b && b->buffer && addressable(*b)) guard_use(b->va, b->size);
        return b;
    }
public:
    // PROJECTL6_VRAM_MIRROR_COVERED: the device's hook and the range of pages it guards ([lo, hi): a cheap test first).
    using GuardUseHook = void (*)(std::uint64_t va, std::uint64_t bytes);
    void set_guard_use_hook(GuardUseHook hook) { guard_use_hook_.store(hook, std::memory_order_release); }
    void set_guard_use_range(std::uint64_t lo, std::uint64_t hi) {
        guard_use_hi_.store(hi, std::memory_order_release);
        guard_use_lo_.store(lo, std::memory_order_release);
    }
    void guard_use(std::uint64_t va, std::uint64_t bytes) const {
        if (!bytes || va + bytes <= guard_use_lo_.load(std::memory_order_acquire) ||
            va >= guard_use_hi_.load(std::memory_order_acquire))
            return;
        if (const GuardUseHook hook = guard_use_hook_.load(std::memory_order_acquire)) hook(va, bytes);
    }

private:

    // Called from prepare; protected by views_mutex_ so concurrent shared_lock readers are safe.
    VkImageView view(const ResourceBinding& r, const VkImageSubresourceRange& range) {
        const ViewKey packed = view_key(r, range);
        if (const VkImageView hit = view_cache_find(packed)) return hit;  // PROJECTL6_VIEW_CACHE
        std::lock_guard lock(views_mutex_);
        const auto key = std::make_tuple(r.image, range.aspectMask, range.baseMipLevel, range.baseArrayLayer,
                                         range.layerCount, r.format);
        if (const auto it = views_.find(key); it != views_.end()) {
            view_cache_put(packed, it->second);
            return it->second;
        }
        VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        info.image = r.image;
        info.viewType = r.line ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_2D_ARRAY;  // 1D images take no 2D view
        info.format = r.format;
        info.subresourceRange = range;
        // Attachment views need only color-attachment usage. Inheriting STORAGE usage from a mutable/extended
        // resource (typeless views such as RGBA8 sRGB, or R32_UINT-backed R9G9B9E5 UAV images) would require unrelated usages.
        VkImageViewUsageCreateInfo usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        usage.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (r.typeless || (range.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT && r.color_attachment))
            info.pNext = &usage;
        VkImageView view = VK_NULL_HANDLE;
        if (vk.vkCreateImageView(device_, &info, nullptr, &view) != VK_SUCCESS) return VK_NULL_HANDLE;
        views_[key] = view;
        view_cache_put(packed, view);
        return view;
    }

    // PROJECTL6_VIEW_CACHE (default on; =0 off): view() is called for every attachment of every draw (and clears, resolves)
    // and took views_mutex_ (shared by every queue's prepare) for a std::map search on a 6-field tuple. A direct-mapped
    // table of kViewSlots entries in front of it is read without the lock, each entry a seqlock (an odd `seq` while it
    // is written; a reader that sees `seq` change misses). Entries are written only under views_mutex_ with what
    // views_ holds for the key, and remove_resource clears an image's entries under views_mutex_ when it erases its
    // views, before the destroys are deferred: a hit is a view views_ holds for the same key at the hit's read, as a
    // views_ lookup at that moment would return. A miss (empty slot, other key, a write in progress) takes the old
    // path.
    struct ViewKey {
        std::uint64_t image, a, b, c;  // VkImage; aspect | base mip << 32; base layer | layer count << 32; format
    };
    struct ViewSlot {
        std::atomic<std::uint64_t> seq{0}, image{0}, a{0}, b{0}, c{0}, view{0};
    };
    static constexpr std::size_t kViewSlots = 1024;
    static bool view_cache_on() {
        static const bool on = [] {
            const char* v = pl6_env::getenv("PROJECTL6_VIEW_CACHE");
            return !(v && v[0] == '0');
        }();
        return on;
    }
    static ViewKey view_key(const ResourceBinding& r, const VkImageSubresourceRange& range) {
        return {reinterpret_cast<std::uint64_t>(r.image),
                std::uint64_t(range.aspectMask) | (std::uint64_t(range.baseMipLevel) << 32),
                std::uint64_t(range.baseArrayLayer) | (std::uint64_t(range.layerCount) << 32), std::uint64_t(r.format)};
    }
    ViewSlot& view_slot(const ViewKey& k) {
        std::uint64_t h = k.image * 0x9E3779B97F4A7C15ull;
        h ^= (k.a + 0x632BE59BD9B4E019ull) * 0xC2B2AE3D27D4EB4Full;
        h ^= (k.b + 0x165667B19E3779F9ull) * 0x85EBCA77C2B2AE63ull;
        h ^= k.c * 0x27D4EB2F165667C5ull;
        return view_slots_[(h ^ (h >> 29)) & (kViewSlots - 1)];
    }
    VkImageView view_cache_find(const ViewKey& k) {
        if (!view_cache_on() || !k.image) return VK_NULL_HANDLE;
        ViewSlot& s = view_slot(k);
        const std::uint64_t seq = s.seq.load(std::memory_order_acquire);
        if (!seq || (seq & 1)) return VK_NULL_HANDLE;
        const std::uint64_t image = s.image.load(std::memory_order_relaxed), a = s.a.load(std::memory_order_relaxed),
                            b = s.b.load(std::memory_order_relaxed), c = s.c.load(std::memory_order_relaxed),
                            v = s.view.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (s.seq.load(std::memory_order_relaxed) != seq) return VK_NULL_HANDLE;
        if (image != k.image || a != k.a || b != k.b || c != k.c) return VK_NULL_HANDLE;
        return reinterpret_cast<VkImageView>(v);
    }
    // views_mutex_ held (the only writer).
    static void view_slot_write(ViewSlot& s, const ViewKey& k, std::uint64_t view) {
        const std::uint64_t seq = s.seq.load(std::memory_order_relaxed);
        s.seq.store(seq + 1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        s.image.store(k.image, std::memory_order_relaxed);
        s.a.store(k.a, std::memory_order_relaxed);
        s.b.store(k.b, std::memory_order_relaxed);
        s.c.store(k.c, std::memory_order_relaxed);
        s.view.store(view, std::memory_order_relaxed);
        s.seq.store(seq + 2, std::memory_order_release);
    }
    void view_cache_put(const ViewKey& k, VkImageView view) {
        if (!view_cache_on() || !k.image || !view) return;
        view_slot_write(view_slot(k), k, reinterpret_cast<std::uint64_t>(view));
    }
    // remove_resource, views_mutex_ held: every entry of `image` emptied.
    void view_cache_forget(VkImage image) {
        if (!view_cache_on() || !image) return;
        const std::uint64_t key = reinterpret_cast<std::uint64_t>(image);
        for (std::size_t i = 0; i < kViewSlots; ++i)
            if (view_slots_[i].image.load(std::memory_order_relaxed) == key) view_slot_write(view_slots_[i], {}, 0);
    }

    // The render pass and framebuffer that resolve one layer of a depth-only multisampled image into one layer of
    // another: views `from` and `to` (from view()), in the layouts given. Used where the dynamic-rendering resolve
    // reads the wrong source layer (D3D-417; vulkan_replay.h says when). Both objects are cached: a pass by what it
    // describes, a framebuffer by its images and views, until remove_resource retires either image.
    VkFramebuffer depth_resolve_framebuffer(const ResourceBinding& source, VkImageView from, VkImageLayout from_layout,
                                            const ResourceBinding& target, VkImageView to, VkImageLayout to_layout,
                                            VkResolveModeFlagBits mode, VkExtent2D extent, VkRenderPass& pass) {
        std::lock_guard lock(views_mutex_);
        const auto pass_key = std::make_tuple(source.format, source.samples, from_layout, to_layout, mode);
        if (const auto it = resolve_passes_.find(pass_key); it != resolve_passes_.end()) {
            pass = it->second;
        } else {
            VkAttachmentDescription2 attachments[2]{};
            for (auto& attachment : attachments) {
                attachment.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
                attachment.format = source.format;
                attachment.samples = VK_SAMPLE_COUNT_1_BIT;
                attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;      // the source is read; the destination keeps
                attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;   // what is outside the render area
                attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;  // depth-only formats
                attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            }
            attachments[0].samples = static_cast<VkSampleCountFlagBits>(source.samples);
            attachments[0].initialLayout = attachments[0].finalLayout = from_layout;
            attachments[1].initialLayout = attachments[1].finalLayout = to_layout;
            const VkAttachmentReference2 from_reference{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, 0,
                                                        from_layout, VK_IMAGE_ASPECT_DEPTH_BIT};
            const VkAttachmentReference2 to_reference{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, 1, to_layout,
                                                      VK_IMAGE_ASPECT_DEPTH_BIT};
            VkSubpassDescriptionDepthStencilResolve resolve{
                VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE};
            resolve.depthResolveMode = mode;
            resolve.stencilResolveMode = VK_RESOLVE_MODE_NONE;
            resolve.pDepthStencilResolveAttachment = &to_reference;
            VkSubpassDescription2 subpass{VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2};
            subpass.pNext = &resolve;
            subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            subpass.pDepthStencilAttachment = &from_reference;
            VkRenderPassCreateInfo2 info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2};
            info.attachmentCount = 2;
            info.pAttachments = attachments;
            info.subpassCount = 1;
            info.pSubpasses = &subpass;
            if (vk.vkCreateRenderPass2(device_, &info, nullptr, &pass) != VK_SUCCESS) return VK_NULL_HANDLE;
            resolve_passes_[pass_key] = pass;
        }
        const auto key = std::make_tuple(source.image, target.image, from, to, pass);
        if (const auto it = resolve_framebuffers_.find(key); it != resolve_framebuffers_.end()) return it->second;
        const VkImageView views[] = {from, to};
        VkFramebufferCreateInfo info{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        info.renderPass = pass;
        info.attachmentCount = 2;
        info.pAttachments = views;
        info.width = extent.width;
        info.height = extent.height;
        info.layers = 1;
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
        if (vk.vkCreateFramebuffer(device_, &info, nullptr, &framebuffer) != VK_SUCCESS) return VK_NULL_HANDLE;
        resolve_framebuffers_[key] = framebuffer;
        return framebuffer;
    }

    VkDevice device_;
    bool loaded_ = false;
    bool ray_tracing_ = false;
    std::unique_ptr<XdxrBuilder> xdxr_;   // set: acceleration structures are XDXR BVH4 records
    std::atomic<bool> device_lost_{false};
    // shared for prepare lookups, unique for add/remove; PROJECTL6_LOCK_HOLDS logs long holds and waits with their sites
    alignas(64) WatchedSharedMutex resource_mutex_{"resource"};
    alignas(64) OwnedMutex tracker_mutex_;
    alignas(64) std::mutex views_mutex_;
    alignas(64) OwnedMutex submit_mutex_;
    std::mutex queues_mutex_;
    std::vector<VulkanQueue*> queues_;  // live queues, for debug_queues()
    RetireTickets<VkSemaphore> retire_tickets_;
    std::atomic<std::uint64_t> submitted_ticket_{0};
    std::atomic<std::uint64_t> pipeline_evictions_{0};  // evict_compute_pipeline calls that took a pipeline out
    DeferredDeletionQueue deletion_queue_;
    std::mutex reaper_mutex_;
    std::condition_variable reaper_cv_;
    std::thread reaper_;
    bool reaper_wake_ = false;
    bool reaper_stop_ = false;
    struct AfterHeld {
        std::uint64_t seq;  // QueueHolds::current_seq() at the release: held operations up to it come first
        DeferredDeletionQueue::Kind kind;
        std::uint64_t handle;
    };
    std::mutex after_held_mutex_;  // leaf
    std::deque<AfterHeld> after_held_;
    // PROJECTL6_DESTROY_ALL_QUEUES (defer_destroy): the executes between their start and their submission, and the objects
    // released meanwhile. Lock order: exec_mutex_ is a leaf. It may be taken with any other lock held (resource_mutex_,
    // tracker_mutex_, state_mutex_, the D3D12 layer's descriptor_mutex and title_window.mutex), and nothing is locked
    // while it is held (the deletion-queue pushes and log lines come after it is released; promote_after_held parks
    // only after releasing after_held_mutex_).
    struct AfterExec {
        std::uint64_t barrier;  // exec_seq_ at the release: every execute in flight then has a sequence number <= it
        DeferredDeletionQueue::Kind kind;
        std::uint64_t handle;
    };
    std::mutex exec_mutex_;
    std::vector<std::uint64_t> exec_live_;  // a handful at most (one per queue thread); erased by swap
    std::uint64_t exec_seq_ = 0;
    std::uint64_t exec_parked_ = 0;
    std::deque<AfterExec> after_exec_;
    LifetimeState lifetime_;  // PROJECTL6_BUFFER_LIFETIME (release_gpu_buffer)
    std::mutex depth_shadow_mutex_;  // PROJECTL6_DEPTH_UAV (patch_depth_shadows), a leaf
    std::vector<DepthShadowPair> depth_shadows_;
    std::atomic<std::size_t> depth_shadow_count_{0};
    std::uint64_t depth_shadow_started_ = 0, depth_shadow_line_at_ = 0;  // lifetime_now_ms
    std::atomic<PageUnmapFn> page_unmap_fn_{nullptr};  // PROJECTL6_VA_PAGE_MAP (set_page_unmap_hook)
    void* page_unmap_user_ = nullptr;
    std::unique_ptr<FenceWaitDispatcher> fence_dispatcher_;
    QueueHolds<VkSemaphore> holds_;
    std::unordered_map<ResourceId, ResourceBinding> resources_;
    BufferVaIndex<ResourceId> buffer_vas_;  // the addressable buffers of resources_, by VA range (buffer_at)
    // PROJECTL6_RESIDENT_HEAP (set_buffer_twin): import VkBuffer -> its device-local twin, and the redirect copies of the
    // buffer resources over one (resolve_quiet). Under resource_mutex_.
    std::unordered_map<VkBuffer, VkBuffer> buffer_twins_;
    std::unordered_map<ResourceId, ResourceBinding> redirected_;
    std::unordered_map<ResourceId, std::shared_ptr<SparseResource>> sparse_resources_;
    std::unordered_map<std::uintptr_t, ComputePipeline> pipelines_;
    std::unordered_map<std::uintptr_t, GraphicsPipeline> graphics_pipelines_;
    std::unordered_map<std::uint64_t, VkAccelerationStructureKHR> acceleration_structures_;
    LayoutTracker tracker_;
    std::mutex storage_mutex_;  // a leaf lock: guards storage_pending_ and zero_pending_ only
    std::unordered_set<ResourceId> storage_pending_;
    struct PendingZero {
        ResourceId id;
        VkBuffer buffer;
    };
    std::vector<PendingZero> zero_pending_;  // zero_on_next_submit
    // The last submission that initialized storage images (its queue's progress semaphore and ticket) and a counter
    // that says which one: every other queue's next submission waits for it, so no queue uses such an image before
    // the zero-fill that put it in GENERAL has run.
    VkSemaphore storage_init_semaphore_ = VK_NULL_HANDLE;
    std::uint64_t storage_init_value_ = 0;
    std::uint64_t storage_init_version_ = 0;
    VkSemaphore present_semaphore_ = VK_NULL_HANDLE;  // publish_present (storage_mutex_)
    std::uint64_t present_value_ = 0;
    std::uint64_t present_version_ = 0;
    std::map<std::tuple<VkImage, VkImageAspectFlags, std::uint32_t, std::uint32_t, std::uint32_t, VkFormat>, VkImageView> views_;
    ViewSlot view_slots_[kViewSlots];  // PROJECTL6_VIEW_CACHE (view())
    // depth_resolve_framebuffer's caches, under views_mutex_ like views_.
    std::map<std::tuple<VkFormat, std::uint32_t, VkImageLayout, VkImageLayout, VkResolveModeFlagBits>, VkRenderPass>
        resolve_passes_;
    std::map<std::tuple<VkImage, VkImage, VkImageView, VkImageView, VkRenderPass>, VkFramebuffer> resolve_framebuffers_;
    std::function<bool(std::uint64_t, std::uint64_t&, VkBuffer&, VkDeviceSize&)> untracked_buffer_at_;
    std::atomic<GuardUseHook> guard_use_hook_{nullptr};  // PROJECTL6_VRAM_MIRROR_COVERED
    std::atomic<std::uint64_t> guard_use_lo_{~std::uint64_t(0)}, guard_use_hi_{0};
    std::function<bool(VkCommandBuffer)> bindless_prepare_;
    std::function<VkDescriptorSet()> bindless_current_;
    bool bindless_upload_pending_ = false;  // tracker_mutex_
    // The last submission that carried a new generation's table upload (its queue's progress semaphore and value), and
    // a counter that says which one: every other queue's next submission waits for it (storage_mutex_).
    VkSemaphore bindless_upload_semaphore_ = VK_NULL_HANDLE;
    std::uint64_t bindless_upload_value_ = 0;
    std::uint64_t bindless_upload_version_ = 0;
    std::unique_ptr<Depth24Converter> depth24_;
    std::unique_ptr<UpscaleBlitter> upscale_;  // PROJECTL6_UPSCALE_STANDIN
#ifdef _WIN32
    std::unique_ptr<DlssUpscaler> dlss_;  // PROJECTL6_DLSS (destroyed before upscale_: declared after it)
#endif
    std::unique_ptr<ScratchBuffers> scratch_;  // copies staged through a buffer (depth <-> colour)
    std::function<void(bool)> bindless_commit_;
    std::unordered_map<QueryHeapId, QueryPool> query_pools_;  // element pointers stay valid across inserts
    double timestamp_period_ = 0;
    bool order_timestamp_copies_ = false;
    VkPhysicalDeviceMemoryProperties occlusion_resolve_memory_{};
    ReplayFunctions replay_;
    std::unique_ptr<PredicateReducer> predicate_reducer_;
    std::unique_ptr<PredicatedBufferCopier> predicated_copier_;
    std::unique_ptr<IndirectDispatchCounter> counted_dispatch_;
    std::uint32_t predicate_family_ = UINT32_MAX;
    std::uint32_t transfer_only_family_ = UINT32_MAX;
    DebugLabelFunctions labels_;
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

} // namespace pl6
