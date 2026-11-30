#pragma once

#include "vulkan_context.h"

namespace pl6 {

// A Vulkan timeline semaphore with D3D12 fence semantics for the host side.
class VulkanFence {
public:
    VulkanFence(VulkanContext& context, std::uint64_t initial) : context_(context) {
        VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        type.initialValue = initial;
        VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
        if (context.vk.vkCreateSemaphore(context.device(), &info, nullptr, &semaphore_) != VK_SUCCESS)
            semaphore_ = VK_NULL_HANDLE;
        if (semaphore_) context.holds().add_fence(semaphore_, initial);
    }
    ~VulkanFence() {
        if (!semaphore_) return;
        context_.holds().remove_fence(semaphore_);  // batches held on it can never run: dropped and reported
        submit_log::forget(semaphore_);
        context_.vk.vkDestroySemaphore(context_.device(), semaphore_, nullptr);
    }
    VulkanFence(const VulkanFence&) = delete;
    VulkanFence& operator=(const VulkanFence&) = delete;

    VkSemaphore semaphore() const { return semaphore_; }

    std::uint64_t completed() const {
        if (context_.is_device_lost()) return UINT64_MAX;
        std::uint64_t value = 0;
        const VkResult result = context_.vk.vkGetSemaphoreCounterValue(context_.device(), semaphore_, &value);
        if (result == VK_ERROR_DEVICE_LOST) {
            context_.mark_device_lost();
            return UINT64_MAX;
        }
        if (result != VK_SUCCESS) return 0;
        return value;
    }

    // ID3D12Fence::Signal from the CPU. Vulkan timelines only increase: a value at or below the current one is
    // ignored (D3D12 would set it), and the caller is told.
    bool signal(std::uint64_t value) {
        // The dispatcher may be testing a failed counter query. Do not call completed() here:
        // it marks the context lost on a query error and prevents the dispatcher from waking.
        if (context_.is_device_lost()) return false;
        std::uint64_t current = 0;
        if (context_.vk.vkGetSemaphoreCounterValue(context_.device(), semaphore_, &current) == VK_SUCCESS &&
            value <= current)
            return false;
        VkSemaphoreSignalInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
        info.semaphore = semaphore_;
        info.value = value;
        const VkResult result = context_.vk.vkSignalSemaphore(context_.device(), &info);
        if (result == VK_ERROR_DEVICE_LOST) context_.mark_device_lost();
        if (result != VK_SUCCESS) return false;
        context_.holds().signaled(semaphore_, value);  // queues that held a batch for this value run it now
        context_.holds().pump_ready();
        return true;
    }

    // true when the value was reached within the timeout.
    bool wait(std::uint64_t value, std::uint64_t timeout_ns) const {
        VkSemaphoreWaitInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        info.semaphoreCount = 1;
        info.pSemaphores = &semaphore_;
        info.pValues = &value;
        const VkResult result = context_.vk.vkWaitSemaphores(context_.device(), &info, timeout_ns);
        if (result == VK_ERROR_DEVICE_LOST) context_.mark_device_lost();
        return result == VK_SUCCESS;
    }

private:
    VulkanContext& context_;
    VkSemaphore semaphore_ = VK_NULL_HANDLE;
};

// One D3D12 command queue on one VkQueue. D3D12 lets one thread use a queue at a time per call and the COM wrapper
// serialises its calls; state_mutex_ additionally serialises them against the thread that releases a held batch
// (Wait-before-Signal, queue_holds.h), the only other thread that touches a queue.
//
// A Wait on a fence value no Signal has been submitted for yet holds the next batch (ExecuteCommandLists or Signal)
// on the CPU, with everything the queue is asked to do after it, instead of replaying it against layouts from before
// the work it waits for: Vulkan itself would accept the wait (timeline semaphores allow wait-before-signal), but the
// layout tracker follows replay order. Holding on the CPU also keeps a Wait and the Signal that satisfies it from
// landing on one VkQueue in the wrong order, which would never make progress on the GPU.
class VulkanQueue : private QueueHolds<VkSemaphore>::Holder {
public:
    friend class VulkanContext;  // wait_queues_idle reads submitted_seen_ and progress_
    enum class QueueKind : std::uint8_t { direct, compute, copy };

    // The most command buffers a queue holds at once. At that many, a caller that outruns the GPU waits for the oldest
    // submitted one to finish (before taking any context lock, see wait_for_room) instead of allocating without bound. The
    // cap holds while the GPU is slow too: a wait that times out is retried, in kQueuedWaitNs slices so a device lost
    // meanwhile ends it, and a device lost makes execute() submit nothing.
    static constexpr std::size_t kMaxQueuedCommandBuffers = 64;
    static constexpr std::uint64_t kQueuedWaitNs = 5'000'000'000;

    static constexpr VkPipelineStageFlags2 queue_supported_stages(QueueKind kind) noexcept {
        switch (kind) {
        case QueueKind::copy:
            return VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        case QueueKind::compute:
            return VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        case QueueKind::direct:
        default:
            return VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
        }
    }

    VulkanQueue(VulkanContext& context, VkQueue queue, std::uint32_t family, QueueKind kind = QueueKind::direct)
        : context_(context), queue_(queue), kind_(kind), family_(family) {
        auto& vk = context.vk;
        VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool.queueFamilyIndex = family;
        ok_ = vk.vkCreateCommandPool(context.device(), &pool, nullptr, &pool_) == VK_SUCCESS;
        VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
        ok_ = ok_ && vk.vkCreateSemaphore(context.device(), &info, nullptr, &progress_) == VK_SUCCESS;
        submit_log::counter_fn.store(vk.vkGetSemaphoreCounterValue, std::memory_order_relaxed);
        submit_log::counter_device.store(context.device(), std::memory_order_relaxed);
        context_.holds().attach(this);
        std::lock_guard lock(context_.queues_mutex_);
        context_.queues_.push_back(this);
    }

    ~VulkanQueue() {
        auto& vk = context_.vk;
        {
            std::lock_guard lock(context_.queues_mutex_);
            std::erase(context_.queues_, this);
        }
        context_.holds().detach(this);  // no thread releases into this queue from here on
        report_held_at_teardown();
        context_.holds().pump_ready();  // presents queued behind what was just dropped can run
        if (queue_) {
            std::lock_guard lock(context_.submit_mutex());
            for (; open_labels_; --open_labels_) context_.labels_.queue_end(queue_);
            const VkResult idle_result = vk.vkQueueWaitIdle(queue_);
            if (idle_result == VK_SUCCESS) {
                if (progress_) context_.retire_queue_idle_locked(progress_);
            } else {
                context_.mark_device_lost();
            }
        }
        if (progress_) {
            std::lock_guard lock(context_.tracker_mutex_);
            if (context_.depth24_) context_.depth24_->forget(progress_);  // its scratch is idle now
            if (context_.scratch_) context_.scratch_->forget(progress_);
        }
        if (progress_) {
            // This queue is idle, so whatever initialisation it published (storage images, zero-filled buffers) has
            // finished: the next submission on another queue must not wait on a semaphore that is about to go.
            std::lock_guard lock(context_.storage_mutex_);
            if (context_.storage_init_semaphore_ == progress_) context_.storage_init_semaphore_ = VK_NULL_HANDLE;
        }
        stop_resetter();  // PROJECTL6_SLOT_RESET_AHEAD: before the pools it resets go
        for (auto& slot : buffers_)
            if (slot.own_pool) vk.vkDestroyCommandPool(context_.device(), slot.own_pool, nullptr);
        if (pool_) vk.vkDestroyCommandPool(context_.device(), pool_, nullptr);
        submit_log::forget(progress_);
        if (progress_) vk.vkDestroySemaphore(context_.device(), progress_, nullptr);
        destroy_khr_stages(khr_stage_pool_);
        for (auto& slot : buffers_) {
            destroy_khr_stages(slot.khr_instances);
            free_events_.insert(free_events_.end(), slot.events.begin(), slot.events.end());
        }
        for (VkEvent event : free_events_) vk.vkDestroyEvent(context_.device(), event, nullptr);
    }

    VulkanQueue(const VulkanQueue&) = delete;
    VulkanQueue& operator=(const VulkanQueue&) = delete;

    bool ok() const { return ok_; }

    // For a caller that serializes its executes with a lock of its own (the staging queue): true when an execute
    // now would not wait for room (wait_for_room); else the progress value to wait for, outside that lock, with
    // wait_progress. Call with that lock held.
    bool has_room(std::uint64_t& wait_value) {
        wait_value = 0;
        if (buffers_.size() < kMaxQueuedCommandBuffers) return true;
        const auto done = completed();
        std::uint64_t oldest = UINT64_MAX;
        for (const auto& slot : buffers_) {
            if (slot.ticket <= done) return true;
            oldest = std::min(oldest, slot.ticket);
        }
        if (oldest == UINT64_MAX) return true;  // all being recorded: nothing to wait for
        wait_value = oldest;
        return false;
    }
    // Waits up to `ns` for the queue's progress to reach `value`; any lock may be released meanwhile.
    bool wait_progress(std::uint64_t value, std::uint64_t ns) {
        VkSemaphoreWaitInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        info.semaphoreCount = 1;
        info.pSemaphores = &progress_;
        info.pValues = &value;
        const VkResult r = context_.vk.vkWaitSemaphores(context_.device(), &info, ns);
        if (r == VK_ERROR_DEVICE_LOST) context_.mark_device_lost();
        return r == VK_SUCCESS;
    }

    // For a hang dump. state_mutex_ is tried for up to 50 ms: a queue whose lock is held says by whom instead.
    std::string debug_state() {
        std::string out;
        char line[320];
        std::uint64_t done = 0;
        if (!context_.is_device_lost())
            context_.vk.vkGetSemaphoreCounterValue(context_.device(), progress_, &done);
        std::snprintf(line, sizeof line, "queue %p (kind %d, family %u, VkQueue %p): progress %llu\n",
                      static_cast<void*>(this), int(kind_), family_, static_cast<void*>(queue_),
                      static_cast<unsigned long long>(done));
        out += line;
        std::unique_lock lock(state_mutex_, std::defer_lock);
        for (int i = 0; i < 50 && !lock.try_lock(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (!lock.owns_lock()) return out + "  " + state_mutex_.describe("state_mutex") + "  (submitted/held not read)\n";
        std::snprintf(line, sizeof line, "  submitted %llu, %zu held, %zu waits pending for the next submission\n",
                      static_cast<unsigned long long>(submitted_), held_.size(), waits_.size());
        out += line;
        const auto describe_waits = [&](const std::vector<VkSemaphore>& sems, const std::vector<std::uint64_t>& values,
                                        const char* what) {
            for (std::size_t i = 0; i < sems.size() && i < 16; ++i) {
                bool known = false;
                const std::uint64_t signaled = context_.holds().submitted_value(sems[i], known);
                std::uint64_t now = 0;
                if (!context_.is_device_lost())
                    context_.vk.vkGetSemaphoreCounterValue(context_.device(), sems[i], &now);
                std::snprintf(line, sizeof line,
                              "  %s wait: semaphore %p wants %llu, Signal submitted up to %s%llu, GPU value %llu\n",
                              what, static_cast<void*>(sems[i]), static_cast<unsigned long long>(values[i]),
                              known ? "" : "(untracked) ", static_cast<unsigned long long>(signaled),
                              static_cast<unsigned long long>(now));
                out += line;
            }
        };
        describe_waits(waits_, wait_values_, "next");
        for (std::uint64_t t = done + 1; t <= submitted_ && t + inflight_.size() > submitted_; ++t) {
            const Inflight& record = inflight_[t % inflight_.size()];
            if (record.ticket != t) continue;
            std::snprintf(line, sizeof line, "  in flight: ticket %llu, %zu waits%s\n", static_cast<unsigned long long>(t),
                          record.waits.size(), record.fence ? ", signals a fence" : "");
            out += line;
            if (!record.summary.empty()) out += "    " + record.summary + "\n";
            if (record.fence) {
                std::uint64_t now = 0;
                if (!context_.is_device_lost())
                    context_.vk.vkGetSemaphoreCounterValue(context_.device(), record.fence, &now);
                std::snprintf(line, sizeof line, "    signals semaphore %p to %llu (GPU value %llu)\n",
                              static_cast<void*>(record.fence), static_cast<unsigned long long>(record.value),
                              static_cast<unsigned long long>(now));
                out += line;
            }
            describe_waits(record.waits, record.values, "  ticket");
        }
        if (!held_.empty()) {
            const Deferred& front = held_.front();
            std::snprintf(line, sizeof line, "  first held: kind %d, %zu lists, seq %llu\n", int(front.kind),
                          front.lists.size(), static_cast<unsigned long long>(front.seq));
            out += line;
            describe_waits(front.waits, front.wait_values, "held");
        }
        return out;
    }

    // Entries kept between executions. Execute only uses the first lists.size(); a larger count is retained storage,
    // not work the next submission will replay (vk_queue_test checks both halves of that contract).
    std::size_t prepared_entries() const { return prepared_.size(); }

    template<typename GetHeap>
    bool update_tiles(ResourceId id, std::span<const TileRegion> regions,
                      std::span<const TileRange> ranges, GetHeap&& get_heap) {
        std::lock_guard state(state_mutex_);  // outermost: held batches are released from other threads
        std::unique_lock lock(context_.resource_mutex_);
        const auto it = context_.sparse_resources_.find(id);
        if (it == context_.sparse_resources_.end()) return false;
        const auto& sparse = it->second;
        for (const auto& region : regions)
            if (!valid_tiles(*sparse, region)) return false;
        const auto heap = get_heap(sparse->image != VK_NULL_HANDLE, sparse->memory_types);

        std::map<std::uint64_t, TileMapping> changes;
        std::size_t region_index = 0;
        std::uint64_t consumed = 0;
        for (const auto& range : ranges) {
            const bool backed = range.mode == TileRangeMode::sequential || range.mode == TileRangeMode::reuse;
            const std::uint64_t heap_count = heap ? heap->size / tile_size_in_bytes : 0;
            const std::uint64_t required = range.mode == TileRangeMode::reuse ? 1 : range.count;
            if (backed && (!heap || range.first > heap_count || required > heap_count - range.first)) return false;
            for (std::uint64_t i = 0; i < range.count;) {
                if (region_index == regions.size()) return false;
                const auto& region = regions[region_index];
                const auto count = std::min(range.count - i, region.count - consumed);
                const auto first = region.first + consumed;
                if (range.mode == TileRangeMode::unmap) {
                    const auto end = first + count;
                    for (auto old = sparse->mapped.lower_bound(first); old != sparse->mapped.end() && old->first < end; ++old)
                        changes[old->first] = {};
                    for (auto change = changes.lower_bound(first); change != changes.end() && change->first < end; ++change)
                        change->second = {};
                } else if (backed) {
                    for (std::uint64_t j = 0; j < count; ++j) {
                        const auto page = range.first + (range.mode == TileRangeMode::sequential ? i + j : 0);
                        changes[first + j] = {heap, heap->offset + page * tile_size_in_bytes};
                    }
                }
                i += count;
                consumed += count;
                if (consumed == region.count) {
                    ++region_index;
                    consumed = 0;
                }
            }
        }
        return region_index == regions.size() && bind_or_hold_tiles(id, sparse, changes);
    }

    // UpdateTileMappings/CopyTileMappings run in queue order like ExecuteCommandLists and Signal: behind held work,
    // or behind a Wait whose Signal is not submitted yet, the bind is held too (it used to go out at once, ahead of
    // the work D3D12 orders it after). state_mutex_ and resource_mutex_ held.
    bool bind_or_hold_tiles(ResourceId id, const std::shared_ptr<SparseResource>& resource,
                            std::map<std::uint64_t, TileMapping>& changes) {
        if (!must_hold()) return bind_tiles(id, resource, changes);
        if (context_.is_device_lost()) return false;
        Deferred op;
        op.kind = Deferred::Kind::tiles;
        op.tiles_id = id;
        op.sparse = resource;
        op.tiles = std::move(changes);
        hold(std::move(op));
        static std::atomic<unsigned> told{0};
        if (told.fetch_add(1, std::memory_order_relaxed) < 8)
            std::fprintf(stderr, "[rt] d3d12: a tile mapping update is held behind the queue's held work or a "
                                 "pending Wait, as a batch would be\n");
        return true;
    }

    bool copy_tile_mappings(ResourceId dst, std::span<const TileRegion> dst_regions, ResourceId src,
                            std::span<const TileRegion> src_regions) {
        std::lock_guard state(state_mutex_);
        std::unique_lock lock(context_.resource_mutex_);
        const auto source = context_.sparse_resources_.find(src), target = context_.sparse_resources_.find(dst);
        if (source == context_.sparse_resources_.end() || target == context_.sparse_resources_.end() ||
            bool(source->second->image) != bool(target->second->image) || src_regions.size() != dst_regions.size())
            return false;
        // Read the complete source mapping before changing any destination slot, including copies within one resource.
        std::map<std::uint64_t, TileMapping> changes;
        for (std::size_t row = 0; row < src_regions.size(); ++row) {
            const auto from = src_regions[row], to = dst_regions[row];
            if (!valid_tiles(*source->second, from) || !valid_tiles(*target->second, to) || from.count != to.count)
                return false;
            for (std::uint64_t i = 0; i < from.count; ++i) {
                const auto page = source->second->mapped.find(from.first + i);
                changes.emplace(to.first + i, page == source->second->mapped.end() ? TileMapping{} : page->second);
            }
        }
        return bind_or_hold_tiles(dst, target->second, changes);
    }

    // ExecuteCommandLists: every list is checked before any is written, so a failure submits nothing and leaves
    // the layout tracker as it was. Pending Wait()s are attached to this submission. When one of them (or an
    // earlier held operation) waits for a fence value no Signal has been submitted for, the lists are copied and
    // held instead, and the call succeeds: the batch is replayed by the thread that submits the Signal (or the CPU
    // Signal), which is also where its errors are reported (stderr, and take_held_failure()).
    //
    // `pin`, called only when the batch is held, returns what has to stay alive until the batch has run: the COM layer
    // passes the pipeline states and root signatures the lists named (the application may release them and Reset
    // the lists as soon as the call returns).
    using PinFn = std::function<std::shared_ptr<void>()>;

    ReplayResult execute(std::span<const CommandList* const> lists, const PinFn& pin = {}) {
        {
            const frame_times::Scope timed{frame_times::kPrebuildGfx};  // PROJECTL6_FRAME_TIMES
            context_.prebuild_graphics(lists);  // before any lock (PROJECTL6_PREBUILD_GRAPHICS)
        }
        ReplayResult result = ReplayResult::success;
        bool held = false;
        std::vector<std::shared_ptr<void>> retired;  // destroyed after state_mutex_ is released
        {
            std::lock_guard state(state_mutex_);
            if (!must_hold()) {
                result = execute_now(lists);
            } else if (context_.is_device_lost()) {
                result = ReplayResult::unsupported;
            } else {
                Deferred op;
                op.kind = Deferred::Kind::batch;
                op.lists.reserve(lists.size());
                for (const CommandList* list : lists) op.lists.push_back(*list);
                if (pin) op.pins.push_back(pin());
                hold(std::move(op));
                held = true;
            }
            drain_pins(retired);
        }
        retired.clear();
        if (held) context_.holds().pump_ready();  // a Signal may have been submitted since the check
        return result;
    }

    // execute(lists) then signal(fence, value), in one vkQueueSubmit when nothing is held (PROJECTL6_STAGING_ONE_SUBMIT,
    // default on; =0 is the two calls, as before). For the runtime's own copies (staging, the upload ring), which
    // signalled their fence in a submit of its own each time: runs 184/188 had 1000-1300 staging copies a second in
    // the title-card and city periods, so half of all submits were those signals. `signalled` is what signal()
    // would have returned (false: not signalled, the caller falls back as it did when signal() failed).
    ReplayResult execute_signal(std::span<const CommandList* const> lists, VkSemaphore fence, std::uint64_t value,
                                bool& signalled) {
        static const bool fused = [] {
            const char* v = pl6_env::getenv("PROJECTL6_STAGING_ONE_SUBMIT");
            return !(v && v[0] == '0');
        }();
        signalled = false;
        if (!fused || !fence) {
            const ReplayResult result = execute(lists);
            if (result == ReplayResult::success && fence) signalled = signal(fence, value);
            return result;
        }
        {
            const frame_times::Scope timed{frame_times::kPrebuildGfx};  // PROJECTL6_FRAME_TIMES
            context_.prebuild_graphics(lists);  // before any lock (PROJECTL6_PREBUILD_GRAPHICS)
        }
        ReplayResult result = ReplayResult::success;
        bool attempted = false;
        std::vector<std::shared_ptr<void>> retired;  // destroyed after state_mutex_ is released
        {
            std::lock_guard state(state_mutex_);
            if (!must_hold() && !context_.is_device_lost()) {
                attempted = true;
                exec_signal_fence_ = fence;
                exec_signal_value_ = value;
                exec_signalled_ = false;
                result = execute_now(lists);
                signalled = exec_signalled_;
                exec_signal_fence_ = VK_NULL_HANDLE;
                exec_signal_value_ = 0;
                exec_signalled_ = false;
            }
            drain_pins(retired);
        }
        retired.clear();
        if (!attempted) {  // held (or lost): the two calls, as before
            result = execute(lists);
            if (result == ReplayResult::success) signalled = signal(fence, value);
            return result;
        }
        if (signalled) {
            frame_times::count(frame_times::kFusedSignals);  // PROJECTL6_FRAME_TIMES
            context_.holds().pump_ready();  // as signal() does: the Signal may have made a held batch ready
        } else if (result == ReplayResult::success) {
            signalled = signal(fence, value);  // executed by a path that did not carry the Signal
        }
        return result;
    }

    // ID3D12CommandQueue::Signal: the fence reaches `value` after all work submitted so far. Held behind earlier
    // held operations, so the fence does not run ahead of the work it follows. `pin` (called only when the Signal is
    // held) keeps the fence object alive until it has been submitted, as D3D12 does.
    bool signal(VkSemaphore fence, std::uint64_t value, const PinFn& pin = {}) {
        bool ok = true;
        std::vector<std::shared_ptr<void>> retired;
        {
            std::lock_guard state(state_mutex_);
            if (must_hold()) {
                Deferred op;
                op.kind = Deferred::Kind::signal;
                op.fence = fence;
                op.value = value;
                if (pin) op.pins.push_back(pin());
                hold(std::move(op));
            } else {
                ok = submit(VK_NULL_HANDLE, fence, value);
                if (!ok) ok = signal_after_failed_submit(fence, value);
            }
            drain_pins(retired);
        }
        retired.clear();
        context_.holds().pump_ready();  // this Signal, or the hold above, may have made a held batch ready
        return ok;
    }

    // ID3D12CommandQueue::Wait: later submissions wait for the fence. A wait in a Vulkan batch only holds back that
    // batch, so it is kept and attached to the next submission (held on the CPU if no Signal reaches it yet).
    // `pin` returns what keeps the fence object alive until then (a D3D12 queue holds its fences).
    void wait(VkSemaphore fence, std::uint64_t value, const PinFn& pin = {}) {
        std::vector<std::shared_ptr<void>> retired;  // fences whose submission has completed: released unlocked
        {
            std::lock_guard state(state_mutex_);
            waits_.push_back(fence);
            wait_values_.push_back(value);
            if (pin) wait_pins_.push_back(pin());
            drain_pins(retired);
        }
    }

    // The first failure of a held ExecuteCommandLists since the last call (what the call would have returned had it
    // not been held), or success. A Signal behind a failed batch still signals, as when the failure is not held: the
    // work did not run, the application is told here and on stderr, and nothing waits forever.
    ReplayResult take_held_failure() {
        return static_cast<ReplayResult>(held_failure_.exchange(static_cast<int>(ReplayResult::success)));
    }

    // ID3D12CommandQueue::SetMarker/BeginEvent/EndEvent: queue labels, between the submissions around them. An end
    // with no begin open on this queue is dropped, as Vulkan requires a matching begin. No-ops without the extension.
    void marker(DebugMarker::Kind kind, const char* label) {
        std::vector<std::shared_ptr<void>> retired;
        std::lock_guard state(state_mutex_);
        drain_pins(retired);  // destroyed after the lock (reverse declaration order)
        if (!held_.empty()) {  // behind the held work, so behind it in the queue's labels too
            Deferred op;
            op.kind = Deferred::Kind::marker;
            op.marker_kind = kind;
            op.label = label ? label : "";
            hold(std::move(op));
            return;
        }
        marker_now(kind, label);
    }

    bool idle() {
        std::lock_guard lock(context_.submit_mutex());
        return context_.vk.vkQueueWaitIdle(queue_) == VK_SUCCESS;
    }

private:
    // A Signal whose vkQueueSubmit failed with the device still there (VK_ERROR_OUT_OF_DEVICE_MEMORY or
    // OUT_OF_HOST_MEMORY under VRAM exhaustion). A D3D12 queue always reaches its Signal; one dropped here leaves
    // the title waiting on the fence forever (a hang, not an error it sees). So: wait for this queue to drain (which
    // also frees what its finished work held), submit again, and if that fails too, signal the fence from the host:
    // this queue then has nothing pending, so the value is above everything it submitted. Logged once. Called with
    // state_mutex_ held, as submit() is.
    bool signal_after_failed_submit(VkSemaphore fence, std::uint64_t value) {
        if (context_.is_device_lost() || !fence) return false;
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true))
            std::fputs("[rt] vulkan: A FENCE SIGNAL COULD NOT BE SUBMITTED (out of memory); waiting for the queue and "
                       "retrying, then signalling it from the CPU so the title does not wait forever. Later ones are "
                       "not logged\n",
                       stderr);
        {
            std::lock_guard lock(context_.submit_mutex());
            if (context_.vk.vkQueueWaitIdle(queue_) == VK_ERROR_DEVICE_LOST) {
                context_.mark_device_lost();
                return false;
            }
        }
        if (submit(VK_NULL_HANDLE, fence, value)) return true;
        if (context_.is_device_lost() || !context_.vk.vkSignalSemaphore) return false;
        std::lock_guard lock(context_.submit_mutex());
        std::uint64_t now = 0;
        if (context_.vk.vkGetSemaphoreCounterValue(context_.device(), fence, &now) != VK_SUCCESS) return false;
        if (now < value) {
            VkSemaphoreSignalInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
            info.semaphore = fence;
            info.value = value;
            if (context_.vk.vkSignalSemaphore(context_.device(), &info) != VK_SUCCESS) return false;
        }
        if (context_.holds().would_signal(fence, value)) context_.holds().signaled(fence, value);
        return true;
    }

    // Completed stages, reused by later ARRAY_OF_POINTERS builds. Only execute_now() touches the pool, and it holds
    // state_mutex_ (including the deferred/held release paths), so no extra lock is needed.
    std::vector<KhrInstanceStage> khr_stage_pool_;

    void destroy_khr_stages(std::vector<KhrInstanceStage>& stages) {
        for (const auto& stage : stages) {
            if (stage.memory) context_.vk.vkFreeMemory(context_.device(), stage.memory, nullptr);
            if (stage.buffer) context_.vk.vkDestroyBuffer(context_.device(), stage.buffer, nullptr);
        }
        stages.clear();
    }

    // A stage returns to the pool only after its submission has completed, so rewriting it cannot race the GPU.
    void recycle_khr_stages(std::vector<KhrInstanceStage>& stages) {
        for (auto& stage : stages) khr_stage_pool_.push_back(std::move(stage));
        stages.clear();
    }

    // A KHR TLAS built with D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS holds console VAs in its pointer list; Vulkan
    // reads those 8-byte entries as device addresses. Stage a translated copy in our own host-visible buffer instead
    // of editing the guest's input. The caller keeps the stage until the submission that builds with it completes.
    ReplayResult stage_khr_instances(const ReplayFunctions& vk, const BuildAccelerationStructure& build,
                                     std::vector<KhrInstanceStage>& stages, VkDeviceAddress& address) {
        const auto& funcs = context_.vk;
        if (!funcs.vkCreateBuffer || !funcs.vkDestroyBuffer || !funcs.vkGetBufferMemoryRequirements ||
            !funcs.vkAllocateMemory || !funcs.vkFreeMemory || !funcs.vkBindBufferMemory || !funcs.vkMapMemory ||
            !funcs.vkUnmapMemory || !funcs.vkGetBufferDeviceAddress || !vk.host_at || !vk.buffer_at ||
            !build.instance_count)
            return ReplayResult::unsupported;
        const std::uint64_t bytes = 8ull * build.instance_count;
        const std::uint8_t* guest = nullptr;
        const HostReadStatus status = vk.host_at(build.instances_va, bytes, guest);
        if (status == HostReadStatus::not_cpu_written) return ReplayResult::unsupported;
        if (status != HostReadStatus::ok) return ReplayResult::invalid_copy;

        KhrInstanceStage stage{};
        const auto discard = [&] {
            if (stage.memory) funcs.vkFreeMemory(context_.device(), stage.memory, nullptr);
            if (stage.buffer) funcs.vkDestroyBuffer(context_.device(), stage.buffer, nullptr);
        };
        // Reuse a completed stage that is already large enough. A per-frame TLAS rebuild then reuses the same buffer
        // and memory instead of making a new vkAllocateMemory call every frame.
        for (auto it = khr_stage_pool_.begin(); it != khr_stage_pool_.end(); ++it) {
            if (it->size >= bytes) {
                stage = std::move(*it);
                khr_stage_pool_.erase(it);
                break;
            }
        }
        if (!stage.buffer) {
            VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            info.size = bytes;
            info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
            if (funcs.vkCreateBuffer(context_.device(), &info, nullptr, &stage.buffer) != VK_SUCCESS)
                return ReplayResult::unsupported;
            VkMemoryRequirements requirements{};
            funcs.vkGetBufferMemoryRequirements(context_.device(), stage.buffer, &requirements);
            const auto& memory = context_.occlusion_resolve_memory_;
            constexpr VkMemoryPropertyFlags host_flags =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            std::uint32_t type = memory.memoryTypeCount;
            for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
                if (!(requirements.memoryTypeBits & (1u << i))) continue;
                if ((memory.memoryTypes[i].propertyFlags & host_flags) == host_flags) {
                    type = i;
                    break;
                }
            }
            if (type == memory.memoryTypeCount) {
                discard();
                return ReplayResult::unsupported;
            }
            VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
            flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
            allocation.allocationSize = requirements.size;
            allocation.memoryTypeIndex = type;
            if (funcs.vkAllocateMemory(context_.device(), &allocation, nullptr, &stage.memory) != VK_SUCCESS ||
                funcs.vkBindBufferMemory(context_.device(), stage.buffer, stage.memory, 0) != VK_SUCCESS) {
                discard();
                return ReplayResult::unsupported;
            }
            stage.size = bytes;
        }

        void* mapped = nullptr;
        if (funcs.vkMapMemory(context_.device(), stage.memory, 0, bytes, 0, &mapped) != VK_SUCCESS) {
            discard();
            return ReplayResult::unsupported;
        }
        // Validate and translate in one pass straight into the staging buffer; no second vector of addresses.
        for (std::uint32_t i = 0; i < build.instance_count; ++i) {
            std::uint64_t va = 0;
            std::memcpy(&va, guest + 8ull * i, sizeof(va));
            VkBuffer buffer = VK_NULL_HANDLE;
            VkDeviceSize offset = 0;
            std::uint64_t room = 64;  // one D3D12_RAYTRACING_INSTANCE_DESC
            if (!va || !vk.buffer_at(va, room, buffer, offset) || room < 64 || va > UINT64_MAX - vk.heap_base) {
                funcs.vkUnmapMemory(context_.device(), stage.memory);
                discard();
                return ReplayResult::invalid_copy;
            }
            const std::uint64_t device_address = vk.heap_base + va;
            std::memcpy(static_cast<std::uint8_t*>(mapped) + 8ull * i, &device_address, sizeof(device_address));
        }
        funcs.vkUnmapMemory(context_.device(), stage.memory);
        VkBufferDeviceAddressInfo device_address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        device_address.buffer = stage.buffer;
        stage.address = funcs.vkGetBufferDeviceAddress(context_.device(), &device_address);
        if (!stage.address) {
            discard();
            return ReplayResult::unsupported;
        }
        stages.push_back(std::move(stage));
        address = stages.back().address;
        return ReplayResult::success;
    }

    ReplayResult execute_now(std::span<const CommandList* const> lists) {
        // A slow wait before the replay is named (a call of 11 s in a Series S run 20 was all "replay"): the wait for a
        // free command buffer (the GPU behind by kMaxQueuedCommandBuffers) and for resource_mutex_ (a writer:
        // a resource created, destroyed or staged meanwhile).
        const auto waited_from = std::chrono::steady_clock::now();
        if (context_.is_device_lost() || !wait_for_room()) return ReplayResult::unsupported;
        // PROJECTL6_SLOT_BEFORE_LOCKS (default on; =0 takes the slot after the query plan, as before): the command buffer
        // this execute records into is taken (and reset, in acquire) here, before resource_mutex_ and the tracker
        // lock, not inside both. Run 259: that reset took 200-850 ms a frame (tracker_gap_reset) while the execute
        // held the resource lock shared and the tracker lock, so the title's CreateCommittedResource / Release
        // (add_resource, remove_resource: PROJECTL6_LOCK_HOLDS "resource exclusive wait" 200-675 ms) and every other
        // queue waited behind a driver call that needs neither lock. acquire() touches only this queue's slots (one
        // execute at a time on a queue). Kept by index (buffers_ may grow); an execute that ends before using it
        // gives it back unused (free, and already reset).
        static const bool slot_before_locks = [] {
            const char* v = pl6_env::getenv("PROJECTL6_SLOT_BEFORE_LOCKS");
            return !(v && v[0] == '0');
        }();
        std::size_t early_slot = SIZE_MAX;
        if (slot_before_locks) {
            const auto asked = std::chrono::steady_clock::now();
            CommandSlot* taken = acquire();
            if (!taken) return ReplayResult::unsupported;
            early_slot = std::size_t(taken - buffers_.data());
            frame_times::add_extra(frame_times::kSlotBeforeLocks, asked, std::chrono::steady_clock::now());
        }
        struct EarlySlot {
            VulkanQueue& queue;
            std::size_t& index;
            ~EarlySlot() {
                if (index == SIZE_MAX || index >= queue.buffers_.size()) return;
                CommandSlot& unused = queue.buffers_[index];
                unused.ticket = 0;  // free again, never begun
                if (slot_reset_ahead()) unused.ready = true;
            }
        } early_slot_guard{*this, early_slot};
        // PROJECTL6_DESTROY_ALL_QUEUES: counted as in flight from here (before anything is resolved: the room wait above
        // resolves nothing) until this function returns, after its submit took a ticket (VulkanContext::defer_destroy).
        struct ExecInFlight {
            VulkanContext& context;
            std::uint64_t seq;
            ~ExecInFlight() { context.end_execute(seq); }
        } exec_in_flight{context_, context_.begin_execute()};
        // PROJECTL6_DEPTH_UAV: shadow <-> depth copies inserted where the replay order needs them (patch_depth_shadows).
        std::vector<CommandList> depth_patched;
        std::vector<const CommandList*> depth_lists;
        if (context_.patch_depth_shadows(lists, depth_patched, depth_lists)) lists = depth_lists;
        const auto room_at = std::chrono::steady_clock::now();
        if (kind_ != QueueKind::direct)
            for (const auto* list : lists)
                for (const auto& command : list->commands())
                    if (std::holds_alternative<ClearRenderTarget>(command) ||
                        std::holds_alternative<ClearDepthStencil>(command))
                        return ReplayResult::unsupported;
        context_.prebuild_compute(lists);  // compiles outside resource_mutex_
        const auto built_at = std::chrono::steady_clock::now();  // PROJECTL6_FRAME_TIMES
        VkCommandBuffer command_buffer = VK_NULL_HANDLE;
        struct KhrGuard {
            VulkanQueue* queue;
            std::vector<KhrInstanceStage> stages;
            ~KhrGuard() { queue->recycle_khr_stages(stages); }
        } khr_guard{this};
        std::function<void(bool)> bindless_commit;
        // Lock hierarchy: resource_mutex_ -> tracker_mutex_ -> submit_mutex_.
        // Shared read-lock allows concurrent prepare() across queues; tracker_mutex_ is acquired lazily during
        // prepare() only if a list actually converts a depth24_as_float copy, and otherwise right before
        // bindless_prepare_/emit() through submit() so bindless flushes, layout emits, and submissions stay in order.
        std::shared_lock resource_lock(context_.resource_mutex_);
        // PROJECTL6_FRAME_TIMES: prepare_resource_wait
        frame_times::add_extra(frame_times::kPrepareResourceWait, built_at, std::chrono::steady_clock::now());
        pending_summary_ = summarize(lists);  // kept with the submission's ticket (a hang dump names its last work)
        {
            const auto locked_at = std::chrono::steady_clock::now();
            const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            const double room = ms(waited_from, room_at), lock = ms(room_at, locked_at);
            static std::atomic<unsigned> slow{0};
            if (room + lock >= 50.0) {
                const unsigned n = slow.fetch_add(1, std::memory_order_relaxed) + 1;
                if (n <= 32 || (n & (n - 1)) == 0)
                    std::fprintf(stderr, "[rt] vulkan: execute waited %.1f ms before its replay (#%u): %.1f for a free "
                                 "command buffer (%zu held), %.1f for the resource lock\n", room + lock, n, room,
                                 buffers_.size(), lock);
            }
        }
        std::unique_lock tracker_lock(context_.tracker_mutex_, std::defer_lock);
        // PROJECTL6_FRAME_TIMES: when this execute took the tracker lock (tracker_hold*), and its waits for it on the thread in
        // ExecuteCommandLists (tracker_wait_in_ecl). Every site that takes it lazily goes through take_tracker.
        std::chrono::steady_clock::time_point tracker_locked_at{};
        unsigned long tracker_was_held_by = 0;  // the owner when this execute had to wait (0: it did not)
        const auto take_tracker = [&] {
            if (tracker_lock.owns_lock()) return;
            const bool timed = frame_times::on();
            if (timed && !context_.tracker_mutex_.try_lock()) {
                tracker_was_held_by = context_.tracker_mutex_.owner();
                const auto asked = std::chrono::steady_clock::now();
                tracker_lock.lock();
                tracker_locked_at = std::chrono::steady_clock::now();
                const bool ecl = frame_times::in_ecl();
                if (ecl) frame_times::add_extra(frame_times::kTrackerWaitInEcl, asked, tracker_locked_at);
                const double waited = std::chrono::duration<double, std::milli>(tracker_locked_at - asked).count();
                static std::atomic<unsigned> long_waits{0};
                if (waited >= 200.0) {
                    const unsigned n = long_waits.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (n <= 32 || (n & (n - 1)) == 0)
                        std::fprintf(stderr, "[rt] vulkan: PROJECTL6_FRAME_TIMES: tid %lu (%s) waited %.1f ms (#%u) for the "
                                     "tracker lock held by tid %lu\n", pl6::current_thread_id(),
                                     ecl ? "in ExecuteCommandLists" : "another thread", waited, n, tracker_was_held_by);
                }
                return;
            }
            if (timed) {
                // try_lock took it: hand it to the unique_lock.
                tracker_lock = std::unique_lock(context_.tracker_mutex_, std::adopt_lock);
                tracker_locked_at = std::chrono::steady_clock::now();
                return;
            }
            tracker_lock.lock();
        };
        // Declared after tracker_lock so any early return after depth24_->prepare() retires uncommitted scratch/pools
        // with ticket 0 while tracker_lock is still held.
        struct Depth24Guard {
            Depth24Converter* d24 = nullptr;
            VkSemaphore progress = VK_NULL_HANDLE;
            bool active = false;
            ~Depth24Guard() {
                if (active && d24) d24->retire(progress, 0);
            }
        } depth24_guard{context_.depth24_.get(), progress_, false};
        struct ScratchGuard {  // the same for the copy scratch
            ScratchBuffers* scratch = nullptr;
            VkSemaphore progress = VK_NULL_HANDLE;
            bool active = false;
            ~ScratchGuard() {
                if (active && scratch) scratch->retire(progress, 0);
            }
        } scratch_guard{context_.scratch_.get(), progress_, false};
        const bool transfer_only = family_ == context_.transfer_only_family_;
        if (!transfer_only) bindless_commit = context_.bindless_commit_;
        // Kept between executions: prepare refills each list's entries in the storage the last execution left, where
        // making them fresh for every command was about half the layer's CPU cost per command (replay_cpu_bench).
        auto& prepared = prepared_;
        // Keep the storage from a larger batch. resize() down would destroy the unused entries and their vectors, so
        // a queue that sees 8 lists and then 1 in every frame would rebuild them on each execution. The loops below
        // use only the first lists.size() entries, so stale entries are never prepared, queried or emitted.
        if (prepared.size() < lists.size()) prepared.resize(lists.size());
        ReplayFunctions replay = context_.replay_;
        replay.queue_stages = kind_ == QueueKind::copy      ? detail::queue_stages_copy
                              : kind_ == QueueKind::compute ? detail::queue_stages_compute
                                                            : 0;
        replay.prepare_khr_instances = [this, &replay, &khr_guard](const BuildAccelerationStructure& build,
                                                                   VkDeviceAddress& address) {
            return stage_khr_instances(replay, build, khr_guard.stages, address);
        };
        std::uint64_t captures = 0;
        for (const auto* list : lists)
            for (const auto& command : list->commands())
                if (const auto* p = std::get_if<Predication>(&command); p && p->buffer) ++captures;
        std::unique_ptr<PredicateReducer::Batch> batch;
        std::unique_ptr<PredicatedBufferCopier::Batch> copy_batch;
        std::unique_ptr<IndirectDispatchCounter::Batch> counted_batch;
        if (captures) {
            if (kind_ == QueueKind::copy || !context_.predicate_reducer_ || family_ != context_.predicate_family_)
                return ReplayResult::unsupported;
            // The helper's lazy pipeline is shared by queues. Serialize preparation with the tracker lock,
            // retaining main's resource -> tracker -> submit lock order through emit and submission.
            take_tracker();
            {
                const frame_times::ExtraScope made{frame_times::kHelperMake};  // PROJECTL6_VK_MEMORY_TIMES
                batch = context_.predicate_reducer_->batch(captures);
            }
            if (!batch) return ReplayResult::unsupported;
            replay.prepare_predicate = [&](VkBuffer buffer, VkDeviceSize offset, PredicateCapture& out) {
                return batch->prepare(buffer, offset, out);
            };
            replay.capture_predicate = [&](VkCommandBuffer cb, const PredicateCapture& p) {
                context_.predicate_reducer_->capture(cb, p);
            };
            if (context_.predicated_copier_) {
                copy_batch = context_.predicated_copier_->batch();
                replay.prepare_predicated_copy = [&](VkBuffer source, VkBuffer destination, VkDeviceSize src,
                                                     VkDeviceSize dst, VkDeviceSize size,
                                                     std::vector<PredicatedCopyDispatch>& out) {
                    return copy_batch->prepare(source, destination, src, dst, size, out);
                };
                replay.emit_predicated_copy = [&](VkCommandBuffer cb, const std::vector<PredicatedCopyDispatch>& jobs) {
                    context_.predicated_copier_->emit(cb, jobs);
                };
            }
        }
        if (context_.scratch_) {
            replay.copy_scratch = [this, &take_tracker, &scratch_guard](VkDeviceSize bytes, VkBuffer& buffer,
                                                                        VkDeviceSize& offset) {
                take_tracker();
                if (!scratch_guard.active) {
                    context_.scratch_->collect();
                    scratch_guard.active = true;
                }
                return context_.scratch_->get(bytes, buffer, offset);
            };
        }
        if (kind_ != QueueKind::copy && context_.counted_dispatch_) {
            replay.prepare_counted_dispatch = [this, &take_tracker, &counted_batch](
                VkBuffer args, VkDeviceSize args_offset, VkBuffer count, VkDeviceSize count_offset,
                std::uint32_t stride, std::uint32_t maximum, CountedDispatch& out) {
                // Pipeline creation is lazy and shared across queues; serialize it with other replay preparation.
                take_tracker();
                const frame_times::ExtraScope made{frame_times::kHelperMake};  // PROJECTL6_VK_MEMORY_TIMES
                if (!counted_batch) counted_batch = context_.counted_dispatch_->batch();
                return counted_batch->prepare(args, args_offset, count, count_offset, stride, maximum, out);
            };
            replay.emit_counted_dispatch = [this](VkCommandBuffer cb, const CountedDispatch& job) {
                context_.counted_dispatch_->emit(cb, job);
            };
        }
        if (context_.depth24_ && !transfer_only) {
            replay.depth24_prepare = [this, &take_tracker, &depth24_guard](Depth24Job& job,
                                                                           std::vector<Depth24Job>& parts) {
                take_tracker();
                if (!depth24_guard.active) {
                    context_.depth24_->collect();
                    depth24_guard.active = true;
                }
                return context_.depth24_->prepare(job, parts);
            };
        }
        const auto& occlusion_memory = context_.occlusion_resolve_memory_;
        const bool can_resolve_occlusion = occlusion_memory.memoryTypeCount != 0;
        if (can_resolve_occlusion) {
            replay.sum_occlusion = [this](VkCommandBuffer cb, VkQueryPool pool, std::uint32_t first,
                                          std::uint32_t count, VkBuffer dst, VkDeviceSize offset) {
                occlusion_resolve_->sum(cb, pool, first, count, dst, offset);
            };
            replay.resolve_binary_occlusion = [this](VkCommandBuffer cb, VkQueryPool pool, std::uint32_t first,
                                                      std::uint32_t count, VkBuffer dst, VkDeviceSize offset) {
                occlusion_resolve_->normalize(cb, pool, first, count, dst, offset);
            };
            replay.sum_statistics = [this](VkCommandBuffer cb, VkQueryPool pool, VkQueryPool mesh_pool,
                                           const std::uint8_t* mesh, std::uint32_t first, std::uint32_t count,
                                           VkBuffer dst, VkDeviceSize offset) {
                occlusion_resolve_->sum_statistics(cb, pool, mesh_pool, mesh, first, count, dst, offset);
            };
            replay.sum_binary_occlusion = [this](VkCommandBuffer cb, VkQueryPool pool, std::uint32_t first,
                                                 std::uint32_t count, VkBuffer dst, VkDeviceSize offset) {
                occlusion_resolve_->sum_binary(cb, pool, first, count, dst, offset);
            };
        }
        const auto resolve = [this](ResourceId id) { return context_.resolve(id); };
        // The parts of a slow execution (500 ms or more, from the start of the wait for room), logged at its end:
        // prepare (pipelines, descriptors, resources resolved), the tracker lock, recording, submission.
        struct Phases {
            std::chrono::steady_clock::time_point start, prepared, tracked, recorded, submitted, room, built;
            ~Phases() {
                const auto end = std::chrono::steady_clock::now();
                // PROJECTL6_FRAME_TIMES: every execute's parts (a part not reached adds nothing).
                frame_times::add(frame_times::kRoom, start, room);
                frame_times::add(frame_times::kPrebuildCs, room, built);
                frame_times::add(frame_times::kPrepare, built, prepared);
                frame_times::add(frame_times::kTracker, prepared, tracked);
                frame_times::add(frame_times::kRecord, tracked, recorded);
                frame_times::add(frame_times::kSubmit, recorded, submitted);
                const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                const double total = ms(start, end);
                if (total < 500.0) return;
                static std::atomic<unsigned> shown{0};
                const unsigned n = shown.fetch_add(1, std::memory_order_relaxed) + 1;
                if (n > 32 && (n & (n - 1)) != 0) return;
                const auto at = [&](std::chrono::steady_clock::time_point t, std::chrono::steady_clock::time_point from) {
                    return t.time_since_epoch().count() && from.time_since_epoch().count() ? ms(from, t) : -1.0;
                };
                std::fprintf(stderr, "[rt] vulkan: slow execute %.1f ms (#%u): to prepared %.1f, tracker lock %.1f, "
                             "recorded %.1f, submitted %.1f (-1: not reached)\n", total, n, at(prepared, start),
                             at(tracked, prepared), at(recorded, tracked), at(submitted, recorded));
            }
        } phases{waited_from, {}, {}, {}, {}, room_at, built_at};
        // PROJECTL6_FRAME_TIMES: the tracker lock held from take_tracker to here (tracker_hold), the part of it before the
        // lists were prepared (tracker_hold_in_prepare), and holds by the thread in ExecuteCommandLists. A hold of
        // 200 ms or more is logged with where it went (the first 32, then at powers of two). `gap`: the parts between
        // prepared and tracked (tracker_gap_*), each the time it was reached.
        struct {
            std::chrono::steady_clock::time_point pools, plan, recycled, slot;
        } gap;
        const auto release_tracker = [&] {
            if (frame_times::on() && tracker_locked_at.time_since_epoch().count()) {
                const auto now = std::chrono::steady_clock::now();
                const bool ecl = frame_times::in_ecl();
                frame_times::add_extra(frame_times::kTrackerHold, tracker_locked_at, now);
                if (ecl) frame_times::add_extra(frame_times::kTrackerHoldInEcl, tracker_locked_at, now);
                const auto prepared_at = phases.prepared.time_since_epoch().count() ? phases.prepared : now;
                frame_times::add_extra(frame_times::kTrackerHoldPrepare, tracker_locked_at, prepared_at);
                if (phases.submitted.time_since_epoch().count())
                    frame_times::add_extra(frame_times::kAfterSubmit, phases.submitted, now);
                const auto ms = [](auto a, auto b) {
                    return a.time_since_epoch().count() && b.time_since_epoch().count() && b >= a
                               ? std::chrono::duration<double, std::milli>(b - a).count() : 0.0;
                };
                const double held = ms(tracker_locked_at, now);
                static std::atomic<unsigned> long_holds{0};
                if (held >= 200.0) {
                    const unsigned n = long_holds.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (n <= 32 || (n & (n - 1)) == 0)
                        std::fprintf(stderr, "[rt] vulkan: PROJECTL6_FRAME_TIMES: tracker lock held %.1f ms (#%u) by tid %lu "
                                     "(%s, %zu lists, %s queue): taken %.1f ms after the execute began, then %.1f ms "
                                     "preparing, %.1f query pools, %.1f query plan, %.1f recycling slots, %.1f "
                                     "resetting the command buffer, %.1f beginning it, %.1f recording, %.1f "
                                     "submitting, %.1f after\n", held, n,
                                     pl6::current_thread_id(), ecl ? "in ExecuteCommandLists" : "another thread",
                                     lists.size(), kind_ == QueueKind::copy ? "copy"
                                                   : kind_ == QueueKind::compute ? "compute" : "direct",
                                     ms(phases.start, tracker_locked_at), ms(tracker_locked_at, prepared_at),
                                     ms(phases.prepared, gap.pools), ms(gap.pools, gap.plan), ms(gap.plan, gap.recycled),
                                     ms(gap.recycled, gap.slot), ms(gap.slot, phases.tracked),
                                     ms((std::max)(tracker_locked_at, phases.tracked), phases.recorded),
                                     ms(phases.recorded, phases.submitted.time_since_epoch().count() ? phases.submitted
                                                                                                      : now),
                                     ms(phases.submitted, now));
                }
            }
            tracker_lock.unlock();
        };
        std::uint32_t segments = 0, statistics_segments = 0;
        bool has_queries = false;
        for (std::size_t i = 0; i < lists.size(); ++i) {
            const auto result = prepare(*lists[i], resolve, replay, prepared[i], can_resolve_occlusion);
            if (result != ReplayResult::success) {
                // Which list, command and kind (the global last-command atomics may come from another queue).
                static std::atomic<unsigned> told{0};
                if (told.fetch_add(1, std::memory_order_relaxed) < 64) {
                    const auto commands = lists[i]->commands();
                    const std::size_t at = prepared[i].last_command;
                    std::fprintf(stderr, "[rt] vulkan: prepare failed (result %d) in list %zu of %zu, command %zu of "
                                         "%zu (kind %d), draw fail line %d; the submission is refused\n",
                                 int(result), i, lists.size(), at, commands.size(),
                                 at < commands.size() ? int(commands[at].index()) : -1, replay_draw_fail_line.load());
                }
                return result;
            }
            if (prepared[i].segment_count > UINT32_MAX - segments ||
                prepared[i].statistics_segment_count > UINT32_MAX - statistics_segments)
                return ReplayResult::unsupported;
            segments += prepared[i].segment_count;
            statistics_segments += prepared[i].statistics_segment_count;
            has_queries = has_queries || !prepared[i].queries.empty();
        }
        const auto segment_pool = [this](VkQueryType type, std::uint32_t count,
                                         std::shared_ptr<OcclusionSegmentPool>& out) {
            const auto& vk = context_.vk;
            if (!vk.vkCreateQueryPool || !vk.vkDestroyQueryPool) return false;
            out = std::make_shared<OcclusionSegmentPool>();
            out->device = context_.device();
            out->destroy = vk.vkDestroyQueryPool;
            if (const auto& shelf = query_shelf()) {  // PROJECTL6_QUERY_POOL_REUSE
                out->shelf = shelf;
                if (!shelf->take(type, type == VK_QUERY_TYPE_PIPELINE_STATISTICS ? 0x7ff : 0, count, out->pool_entry))
                    return false;
                out->pool = out->pool_entry.pool;
                return true;
            }
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = type;
            info.queryCount = count;
            // The counters of a D3D12 pipeline-statistics heap, in D3D12_QUERY_DATA_PIPELINE_STATISTICS order.
            if (type == VK_QUERY_TYPE_PIPELINE_STATISTICS) info.pipelineStatistics = 0x7ff;
            return vk.vkCreateQueryPool(out->device, &info, nullptr, &out->pool) == VK_SUCCESS;
        };
        std::shared_ptr<OcclusionSegmentPool> physical, statistics;
        phases.prepared = std::chrono::steady_clock::now();
        if (segments && !segment_pool(VK_QUERY_TYPE_OCCLUSION, segments, physical)) return ReplayResult::unsupported;
        // Without the compute helper a split query could not be summed: leave statistics queries whole, as before
        // (QueryReplay::plan refuses a list whose statistics query holds a mesh draw then).
        if (statistics_segments && can_resolve_occlusion) {
            if (!segment_pool(VK_QUERY_TYPE_PIPELINE_STATISTICS, statistics_segments, statistics))
                return ReplayResult::unsupported;
            for (const auto& list : prepared)
                statistics->mesh.insert(statistics->mesh.end(), list.statistics_mesh.begin(),
                                        list.statistics_mesh.end());
            if (std::find(statistics->mesh.begin(), statistics->mesh.end(), 1) == statistics->mesh.end()) {
                statistics->mesh.clear();
            } else {
                // The counters a mesh draw allows (VUID-vkCmdDrawMeshTasksEXT-pipelineStatistics-07076): clipping
                // invocations and primitives, fragment and compute invocations (D3D-291).
                VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
                info.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
                info.queryCount = statistics_segments;
                info.pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
                                          VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT |
                                          VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT |
                                          VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
                if (statistics->shelf) {  // PROJECTL6_QUERY_POOL_REUSE
                    if (!statistics->shelf->take(info.queryType, info.pipelineStatistics, statistics_segments,
                                                 statistics->mesh_entry))
                        return ReplayResult::unsupported;
                    statistics->mesh_pool = statistics->mesh_entry.pool;
                } else if (context_.vk.vkCreateQueryPool(statistics->device, &info, nullptr,
                                                         &statistics->mesh_pool) != VK_SUCCESS) {
                    return ReplayResult::unsupported;
                }
            }
        }
        gap.pools = std::chrono::steady_clock::now();
        // QueryReplay::plan() reads QueryPool::ended / occlusion and QueryReplay::commit() writes them after
        // resource_lock is unlocked. Hold tracker_mutex_ across plan -> emit -> submit -> commit so concurrent queues
        // see submission-order query state and remove_query_pool() waits until commit finishes.
        if (has_queries) take_tracker();
        QueryReplay queries;
        std::uint32_t base = 0, statistics_base = 0;
        for (std::size_t i = 0; i < lists.size(); ++i) {
            auto& list = prepared[i];
            const auto result = queries.plan(list, physical, base, can_resolve_occlusion, statistics, statistics_base);
            if (result != ReplayResult::success) return result;
            base += list.segment_count;
            statistics_base += list.statistics_segment_count;
        }
        if (queries.needs_sum || queries.needs_binary || queries.needs_statistics_sum || queries.needs_sum_binary) {
            if (!occlusion_resolve_) {
                auto helper = std::make_unique<OcclusionResolve>(context_.vk, context_.device());
                if (!helper->initialize(occlusion_memory)) return ReplayResult::unsupported;
                occlusion_resolve_ = std::move(helper);
            }
            if (!occlusion_resolve_->prepare(queries.needs_sum, queries.needs_binary, queries.needs_statistics_sum,
                                             queries.needs_sum_binary))
                return ReplayResult::unsupported;
        }

        gap.plan = std::chrono::steady_clock::now();
        CommandSlot* slot = nullptr;
        if (early_slot != SIZE_MAX) {  // PROJECTL6_SLOT_BEFORE_LOCKS
            slot = &buffers_[early_slot];
            early_slot = SIZE_MAX;
        } else {
            slot = acquire(&gap.recycled);
        }
        gap.slot = std::chrono::steady_clock::now();
        if (!gap.recycled.time_since_epoch().count()) gap.recycled = gap.slot;
        if (!slot) return ReplayResult::unsupported;
        slot->khr_instances = std::move(khr_guard.stages);  // freed when this slot is reused
        khr_guard.stages.clear();
        command_buffer = slot->buffer;
        // MoltenVK writes a timestamp at the end of a Metal encoder and resolves it with a blit that nothing orders
        // after that write, so a copy in the same or the next command buffer reads the old value (docs section 4.6).
        // An event set and waited for in this command buffer orders it after this submission's timestamps; a wait for
        // this queue's previous submission orders it after earlier ones still running.
        bool ordered_timestamps = false;
        const auto& events = context_.vk;
        if (context_.order_timestamp_copies() && events.vkCreateEvent && events.vkDestroyEvent && events.vkResetEvent &&
            events.vkCmdSetEvent && events.vkCmdWaitEvents)
            replay.order_timestamp_copy = [this, slot, &ordered_timestamps](VkCommandBuffer cb) {
                const VkEvent event = take_event();
                if (!event) return;
                slot->events.push_back(event);
                const auto& vk = context_.vk;
                vk.vkCmdSetEvent(cb, event, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                vk.vkCmdWaitEvents(cb, 1, &event, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, nullptr, 0, nullptr, 0, nullptr);
                ordered_timestamps = true;
            };
        const auto discard = [&] {
            if (slot->times) gpu_times::abandon(command_buffer);  // its timestamps never ran
            slot->times = false;
            if (context_.vk.vkResetCommandBuffer(command_buffer, 0) == VK_SUCCESS) slot->ticket = 0;
        };
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (context_.vk.vkBeginCommandBuffer(command_buffer, &begin) != VK_SUCCESS) {
            discard();
            return ReplayResult::unsupported;
        }
        // PROJECTL6_DEVICE_FAULT=1: where the GPU is in this command buffer, from its first command on.
        {
            const std::uint32_t begin_crumb = gpu_checkpoints::crumb_tagged(
                command_buffer, "command buffer begin", std::uint32_t(submitted_ + 1), std::uint32_t(lists.size()));
            gpu_checkpoints::crumb_after(command_buffer, begin_crumb);
            slot->times = gpu_times::begin(command_buffer, family_, begin_crumb);  // PROJECTL6_GPU_TIMES, PROJECTL6_SUBMIT_SPLIT
        }
        take_tracker();
        phases.tracked = std::chrono::steady_clock::now();
        if (frame_times::on()) {  // PROJECTL6_FRAME_TIMES: tracker_gap_*
            frame_times::add_extra(frame_times::kGapPools, phases.prepared, gap.pools);
            frame_times::add_extra(frame_times::kGapPlan, gap.pools, gap.plan);
            frame_times::add_extra(frame_times::kGapRecycle, gap.plan, gap.recycled);
            frame_times::add_extra(frame_times::kGapReset, gap.recycled, gap.slot);
            frame_times::add_extra(frame_times::kGapBegin, gap.slot, phases.tracked);
        }
        if (!transfer_only && context_.bindless_prepare_ && !context_.bindless_prepare_(command_buffer)) {
            if (slot->times) gpu_times::end(command_buffer, 0);
            const bool ended = context_.vk.vkEndCommandBuffer(command_buffer) == VK_SUCCESS;
            resource_lock.unlock();
            const bool submitted = ended && submit(command_buffer, VK_NULL_HANDLE, 0);
            if (!submitted) discard();
            if (depth24_guard.active) {
                context_.depth24_->retire(progress_, 0);
                depth24_guard.active = false;
            }
            if (scratch_guard.active) {
                context_.scratch_->retire(progress_, 0);
                scratch_guard.active = false;
            }
            if (bindless_commit) bindless_commit(submitted);
            release_tracker();
            return ReplayResult::unsupported;
        }
        replay.bindless_set = context_.bindless_current_ ? context_.bindless_current_() : VK_NULL_HANDLE;
        const bool bindless_uploaded = std::exchange(context_.bindless_upload_pending_, false);
        // PROJECTL6_TRACKER_OVERLAY (default on; =0 copies the whole tracker as before): the changes only.
        static const bool tracker_overlay = [] {
            const char* v = pl6_env::getenv("PROJECTL6_TRACKER_OVERLAY");
            return !(v && v[0] == '0');
        }();
        auto next_tracker = tracker_overlay ? LayoutTracker::overlay_of(context_.tracker_) : context_.tracker_;
        // Bindless images that may already be visible to shaders are initialized on a submission that runs shaders.
        // initialize() zeroes committed storage images and only transitions sparse images.
        bool runs_shaders = false;
        for (const CommandList* list : lists)
            for (const auto& command : list->commands())
                runs_shaders |= std::holds_alternative<Dispatch>(command) || std::holds_alternative<Draw>(command) ||
                                std::holds_alternative<ExecuteIndirect>(command);
        std::vector<ResourceId> storage_images;
        std::vector<VulkanContext::PendingZero> zero_buffers;
        {
            std::lock_guard lock(context_.storage_mutex_);
            if (context_.storage_init_semaphore_ && context_.storage_init_semaphore_ != progress_ &&
                context_.storage_init_version_ != storage_init_seen_) {
                waits_.push_back(context_.storage_init_semaphore_);
                wait_values_.push_back(context_.storage_init_value_);
                storage_init_seen_ = context_.storage_init_version_;
            }
            if (context_.present_semaphore_ && context_.present_version_ != present_seen_) {
                waits_.push_back(context_.present_semaphore_);
                wait_values_.push_back(context_.present_value_);
            }
            present_seen_ = context_.present_version_;
            // The set this submission binds may be a new generation whose table another queue's submission uploads:
            // wait for that one, as for the storage images (the table's buffers are used by one queue family only:
            // every D3D12 queue of the device is made in info.queue_family).
            if (context_.bindless_upload_semaphore_ && context_.bindless_upload_semaphore_ != progress_ &&
                context_.bindless_upload_version_ != bindless_upload_seen_) {
                waits_.push_back(context_.bindless_upload_semaphore_);
                wait_values_.push_back(context_.bindless_upload_value_);
            }
            bindless_upload_seen_ = context_.bindless_upload_version_;
            if (kind_ != QueueKind::copy && runs_shaders)
                storage_images.assign(context_.storage_pending_.begin(), context_.storage_pending_.end());
            if (!storage_images.empty()) context_.storage_pending_.clear();
            zero_buffers.swap(context_.zero_pending_);  // any queue can fill a buffer
        }
        // Through the replay's pointers, so breadcrumbs (PROJECTL6_DEVICE_FAULT=1) cover them too.
        for (const auto& zero : zero_buffers) {
            const ResourceBinding* bound = context_.resolve(zero.id);
            if (bound && bound->buffer != zero.buffer) bound = nullptr;
            if (gpu_trail_summary())
                pending_summary_ += "\n[rt] vulkan:   zero fill: resource " + std::to_string(std::uint64_t(zero.id)) +
                                    " buffer " + std::to_string(reinterpret_cast<std::uintptr_t>(zero.buffer)) + " " +
                                    (bound ? std::to_string(bound->size) + " bytes at VA 0x" + hex(bound->va)
                                           : std::string("(not the resource's buffer now)"));
            replay.fill_buffer(command_buffer, zero.buffer, 0, VK_WHOLE_SIZE, 0);
        }
        if (!zero_buffers.empty()) {
            VkMemoryBarrier filled{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            filled.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            filled.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            replay.pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                    1, &filled, 0, nullptr, 0, nullptr);
        }
        for (const ResourceId id : storage_images) {
            const ResourceBinding* image = context_.resolve(id);
            if (!image || !image->image) continue;
            const VkImageSubresourceRange range{image->aspects, 0, image->mip_levels, 0, image->array_layers};
            auto pieces = detail::current(&next_tracker, id, range, VK_IMAGE_LAYOUT_UNDEFINED);
            detail::initialize(replay, command_buffer, *image, id, pieces, VK_IMAGE_LAYOUT_GENERAL, &next_tracker);
        }
        bool wrote_readback = false;
        VkPipelineStageFlags2 readback_stages = 0;
        std::uint32_t open_labels = 0;  // events may span the lists of one ExecuteCommandLists
        // PROJECTL6_SUBMIT_SPLIT (gpu_times.h): before a draw or dispatch (outside any rendering scope, with no query or
        // conditional rendering open: gpu_times::split_due), this command buffer is ended and submitted on its own
        // (a separate vkQueueSubmit: the boundary every driver can preempt at, R3) and the rest of the batch goes to
        // a new one, in order on this queue. The first part takes the waits (submit clears them), each part its own
        // retire ticket; what the batch keeps alive (KHR staging here, predicate / copy / segment batches at the end)
        // stays with the last part, which completes last. The debug labels open so far are closed in the part that
        // opened them (later EndEvents with none open are dropped, as emit does). Not with order_timestamp_copies
        // (MoltenVK: the event ordering is per command buffer).
        if (gpu_times::split_on() && !context_.order_timestamp_copies())
            replay.split_point = [&](VkCommandBuffer cb) -> VkCommandBuffer {
                if (cb != command_buffer || !gpu_times::split_due(cb)) return cb;
                if (buffers_.size() >= 2 * kMaxQueuedCommandBuffers) {  // the GPU is far behind: no more slots
                    gpu_times::note_split(false);
                    return cb;
                }
                const std::size_t old_index = std::size_t(slot - buffers_.data());
                CommandSlot* next = acquire();  // may grow buffers_: slot is found again by its index
                slot = &buffers_[old_index];
                if (!next) {
                    gpu_times::note_split(false);
                    return cb;
                }
                const std::size_t next_index = std::size_t(next - buffers_.data());
                VkCommandBufferBeginInfo next_begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                next_begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                if (context_.vk.vkBeginCommandBuffer(next->buffer, &next_begin) != VK_SUCCESS) {
                    next->ticket = 0;  // free again (reset when reused)
                    gpu_times::note_split(false);
                    return cb;
                }
                close_labels(cb, replay, open_labels);
                const std::uint32_t end_crumb = gpu_checkpoints::crumb_tagged(
                    cb, "command buffer end (PROJECTL6_SUBMIT_SPLIT)", std::uint32_t(submitted_ + 1), std::uint32_t(lists.size()));
                gpu_checkpoints::crumb_after(cb, end_crumb);
                if (slot->times) gpu_times::end(cb, end_crumb);
                const bool part_ok = context_.vk.vkEndCommandBuffer(cb) == VK_SUCCESS && submit(cb, VK_NULL_HANDLE, 0);
                if (!part_ok) discard();  // its commands are lost (a lost device, most likely)
                next = &buffers_[next_index];
                next->khr_instances = std::move(slot->khr_instances);
                slot->khr_instances.clear();
                slot = next;
                command_buffer = next->buffer;
                const std::uint32_t begin_crumb = gpu_checkpoints::crumb_tagged(
                    command_buffer, "command buffer begin (PROJECTL6_SUBMIT_SPLIT)", std::uint32_t(submitted_ + 1),
                    std::uint32_t(lists.size()));
                gpu_checkpoints::crumb_after(command_buffer, begin_crumb);
                slot->times = gpu_times::begin(command_buffer, family_, begin_crumb);
                gpu_times::note_split(part_ok);
                return command_buffer;
            };
        for (std::size_t i = 0; i < lists.size(); ++i) {
            const auto& list = prepared[i];
            emit(list, command_buffer, replay, &next_tracker, &open_labels);
            wrote_readback |= list.wrote_readback;
            readback_stages |= list.readback_src_stages;
        }
        close_labels(command_buffer, replay, open_labels);
        // Only flush GPU writes to the host domain when this batch actually wrote to a readback buffer.
        if (wrote_readback) {
            const VkPipelineStageFlags2 allowed = queue_supported_stages(kind_);
            VkPipelineStageFlags2 src_stages = readback_stages & allowed;
            if (!src_stages) src_stages = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            const bool copy_only =
                (src_stages & ~(VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT)) == 0;
            const VkAccessFlags2 src_access =
                copy_only ? VK_ACCESS_2_TRANSFER_WRITE_BIT : VK_ACCESS_2_MEMORY_WRITE_BIT;

            if (context_.vk.vkCmdPipelineBarrier2) {
                VkMemoryBarrier2 host{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                host.srcStageMask = src_stages;
                host.srcAccessMask = src_access;
                host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
                host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers = &host;
                context_.vk.vkCmdPipelineBarrier2(command_buffer, &dep);
            } else {
                const VkPipelineStageFlags legacy_src =
                    copy_only ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                host.srcAccessMask = copy_only ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_MEMORY_WRITE_BIT;
                host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                context_.vk.vkCmdPipelineBarrier(command_buffer, legacy_src, VK_PIPELINE_STAGE_HOST_BIT,
                                                 0, 1, &host, 0, nullptr, 0, nullptr);
            }
        }
        {
            const std::uint32_t end_crumb = gpu_checkpoints::crumb_tagged(
                command_buffer, "command buffer end", std::uint32_t(submitted_ + 1), std::uint32_t(lists.size()));
            gpu_checkpoints::crumb_after(command_buffer, end_crumb);
            if (slot->times) gpu_times::end(command_buffer, end_crumb);  // PROJECTL6_GPU_TIMES: the last timestamp
        }
        const bool ended = context_.vk.vkEndCommandBuffer(command_buffer) == VK_SUCCESS;
        resource_lock.unlock();  // release resource_mutex_ before vkQueueSubmit while keeping tracker_lock held
        phases.recorded = std::chrono::steady_clock::now();
        const bool wait_previous = ordered_timestamps && submitted_;
        if (wait_previous) {
            waits_.push_back(progress_);
            wait_values_.push_back(submitted_);
        }
        // execute_signal (PROJECTL6_STAGING_ONE_SUBMIT): the Signal goes with this, the last submit of the batch.
        const bool submitted = ended && submit(command_buffer, exec_signal_fence_, exec_signal_value_);
        if (submitted && exec_signal_fence_) exec_signalled_ = true;
        phases.submitted = std::chrono::steady_clock::now();
        if (!submitted && (!storage_images.empty() || !zero_buffers.empty())) {
            // not initialized after all: try again with the next submission
            std::lock_guard lock(context_.storage_mutex_);
            context_.storage_pending_.insert(storage_images.begin(), storage_images.end());
            context_.zero_pending_.insert(context_.zero_pending_.end(), zero_buffers.begin(), zero_buffers.end());
        }
        if (submitted && (!storage_images.empty() || !zero_buffers.empty())) {
            std::lock_guard lock(context_.storage_mutex_);
            context_.storage_init_semaphore_ = progress_;
            context_.storage_init_value_ = submitted_;
            ++context_.storage_init_version_;
            storage_init_seen_ = context_.storage_init_version_;
        }
        if (submitted && bindless_uploaded) {
            std::lock_guard lock(context_.storage_mutex_);
            context_.bindless_upload_semaphore_ = progress_;
            context_.bindless_upload_value_ = submitted_;
            ++context_.bindless_upload_version_;
            bindless_upload_seen_ = context_.bindless_upload_version_;
        }
        if (wait_previous && !submitted && !waits_.empty()) {  // a failed submit keeps the waits for the next one
            waits_.pop_back();
            wait_values_.pop_back();
        }
        if (submitted) {
            if (tracker_overlay) next_tracker.commit_into(context_.tracker_);
            else context_.tracker_ = std::move(next_tracker);
            slot->predicate = std::move(batch);
            slot->predicated_copy = std::move(copy_batch);
            slot->counted_dispatch = std::move(counted_batch);
            queries.commit();
            slot->segments = std::move(queries.retained);
        } else {
            discard();
        }
        if (depth24_guard.active) {
            context_.depth24_->retire(progress_, submitted ? submitted_ : 0);
            depth24_guard.active = false;
        }
        if (scratch_guard.active) {
            context_.scratch_->retire(progress_, submitted ? submitted_ : 0);
            scratch_guard.active = false;
        }
        // Under tracker_mutex_, so no other flush comes between this submit and the set's note of whether it reached
        // the queue (it keeps a single upload obligation).
        if (bindless_commit) bindless_commit(submitted);
        release_tracker();
        return submitted ? ReplayResult::success : ReplayResult::unsupported;
    }

    void marker_now(DebugMarker::Kind kind, const char* label) {
        const DebugLabelFunctions& f = context_.labels_;
        if (!f.complete()) return;
        if (kind == DebugMarker::Kind::end && !open_labels_) return;
        VkDebugUtilsLabelEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
        info.pLabelName = label ? label : "";
        std::lock_guard lock(context_.submit_mutex());
        if (kind == DebugMarker::Kind::set) {
            f.queue_insert(queue_, &info);
        } else if (kind == DebugMarker::Kind::begin) {
            f.queue_begin(queue_, &info);
            ++open_labels_;
        } else {
            f.queue_end(queue_);
            --open_labels_;
        }
    }

    // ---- Wait-before-Signal: operations held on the CPU (queue_holds.h) ----

    // One held operation, with the waits that were pending when it was asked for.
    struct Deferred {
        enum class Kind : std::uint8_t { batch, signal, marker, tiles };
        Kind kind = Kind::batch;
        std::uint64_t seq = 0;  // QueueHolds::next_seq(): the order operations were held in, across queues
        std::vector<VkSemaphore> waits;
        std::vector<std::uint64_t> wait_values;
        std::vector<CommandList> lists;  // batch: copies, so the application may Reset its lists after the call
        VkSemaphore fence = VK_NULL_HANDLE;  // signal
        std::uint64_t value = 0;
        DebugMarker::Kind marker_kind = DebugMarker::Kind::set;  // marker
        std::string label;
        ResourceId tiles_id{};  // tiles: the sparse resource and the mapping changes (bind_tiles)
        std::shared_ptr<SparseResource> sparse;
        std::map<std::uint64_t, TileMapping> tiles;
        // Alive until the operation has run: the fences it waits on and signals, the pipeline states and root
        // signatures of the lists (the application may release them right after the call).
        std::vector<std::shared_ptr<void>> pins;
        std::vector<std::shared_ptr<void>> wait_pins;  // the fences of `waits`
    };

    bool waits_pending(const std::vector<VkSemaphore>& semaphores, const std::vector<std::uint64_t>& values) const {
        for (std::size_t i = 0; i < semaphores.size(); ++i)
            if (context_.holds().pending(semaphores[i], values[i])) return true;
        return false;
    }

    // The next batch or Signal has to be held: something is held ahead of it (queue order), or a Wait it carries
    // has no submitted Signal yet. Called with state_mutex_ held.
    bool must_hold() const { return !held_.empty() || waits_pending(waits_, wait_values_); }

    // The waits are consumed: submitted as `ticket` (0: dropped on device loss). What the application may release
    // (the fences they named) is kept until that submission has completed on the GPU, as a D3D12 queue does:
    // destroying a semaphore a pending submission uses is a validation error. Retired pins are destroyed by the
    // caller after state_mutex_ is released (drain_pins): the last release of a fence waits for a running release,
    // which must not be waiting for this lock.
    void clear_waits(std::uint64_t ticket = 0) {
        waits_.clear();
        wait_values_.clear();
        retire_pins(wait_pins_, ticket);
    }

    void retire_pins(std::vector<std::shared_ptr<void>>& pins, std::uint64_t ticket) {
        for (auto& pin : pins) {
            if (ticket) pin_queue_.push_back({ticket, std::move(pin)});
            else retired_pins_.push_back(std::move(pin));
        }
        pins.clear();
    }

    // Moves the pins whose submission has completed (and the ones retired outright) to `out`. state_mutex_ held.
    void drain_pins(std::vector<std::shared_ptr<void>>& out) {
        out.swap(retired_pins_);
        if (pin_queue_.empty()) return;
        const std::uint64_t done = completed();
        while (!pin_queue_.empty() && pin_queue_.front().ticket <= done) {
            out.push_back(std::move(pin_queue_.front().pin));
            pin_queue_.pop_front();
        }
    }

    // Appends `op`, which takes the pending waits with it (a marker has none). Called with state_mutex_ held.
    void hold(Deferred&& op) {
        op.seq = context_.holds().next_seq();
        if (op.kind != Deferred::Kind::marker) {
            op.waits = std::move(waits_);
            op.wait_values = std::move(wait_values_);
            op.wait_pins = std::move(wait_pins_);
            waits_.clear();
            wait_values_.clear();
            wait_pins_.clear();
        }
        context_.holds().note_held(op.seq);
        held_.push_back(std::move(op));
        context_.holds().held_changed(1);
    }

    // Runs one held operation as the call would have, with its own waits and none of the ones queued since.
    // A submission that fails leaves its waits for the next one, as when the call is not held (a transient
    // vkQueueSubmit failure is retried by the application's next call), ahead of the waits asked for since.
    void run(Deferred& op) {
        auto later_waits = std::move(waits_);
        auto later_values = std::move(wait_values_);
        auto later_pins = std::move(wait_pins_);
        waits_ = std::move(op.waits);
        wait_values_ = std::move(op.wait_values);
        wait_pins_ = std::move(op.wait_pins);  // the fences stay alive until the submission has consumed their waits
        switch (op.kind) {
        case Deferred::Kind::batch: {
            std::vector<const CommandList*> lists;
            for (const CommandList& list : op.lists) lists.push_back(&list);
            // The pipeline states and root signatures of the lists are in op.pins (see execute()): they live until
            // the batch has been recorded and then, with the fences, until its submission has completed (below).
            const ReplayResult result = execute_now(lists);
            if (result != ReplayResult::success) {
                int none = static_cast<int>(ReplayResult::success);
                held_failure_.compare_exchange_strong(none, static_cast<int>(result));
                std::fprintf(stderr, "[rt] d3d12: a held ExecuteCommandLists failed when it was released (result %d); "
                                     "nothing was submitted for it, and a Signal behind it still signals\n",
                             static_cast<int>(result));
            }
            break;
        }
        case Deferred::Kind::signal:
            if (!submit(VK_NULL_HANDLE, op.fence, op.value))
                std::fprintf(stderr, "[rt] d3d12: a held Signal failed when it was released\n");
            break;
        case Deferred::Kind::marker:
            marker_now(op.marker_kind, op.label.c_str());
            break;
        case Deferred::Kind::tiles: {
            std::unique_lock lock(context_.resource_mutex_);  // as update_tiles holds it (after state_mutex_)
            if (!bind_tiles(op.tiles_id, op.sparse, op.tiles))
                std::fprintf(stderr, "[rt] d3d12: a held tile mapping update failed when it was released\n");
            break;
        }
        }
        retire_pins(op.pins, submitted_);  // the fence it signals, the pipeline states: until its submission is done
        waits_.insert(waits_.end(), later_waits.begin(), later_waits.end());
        wait_values_.insert(wait_values_.end(), later_values.begin(), later_values.end());
        for (auto& pin : later_pins) wait_pins_.push_back(std::move(pin));
    }

    bool ready(const Deferred& op) const { return !waits_pending(op.waits, op.wait_values); }

    // Holder: called by the thread whose Signal made a held operation ready (never with a queue lock held).
    bool release_ready() override {
        std::vector<std::shared_ptr<void>> retired;
        bool released = false;
        {
            std::lock_guard state(state_mutex_);
            while (!held_.empty() && (context_.is_device_lost() || ready(held_.front()))) {
                Deferred op = std::move(held_.front());
                held_.pop_front();
                context_.holds().held_changed(-1);
                if (!context_.is_device_lost()) run(op);
                context_.holds().note_released(op.seq);  // after run(): its submission has a retire ticket now
                released = true;
            }
            drain_pins(retired);
        }
        return released;
    }

    // Holder: the fence is released, so what waits on it can never run.
    void discard_waiting_on(VkSemaphore semaphore) override {
        std::vector<Deferred> dropped;
        {
            std::lock_guard state(state_mutex_);
            for (auto it = held_.begin(); it != held_.end();) {
                if (std::find(it->waits.begin(), it->waits.end(), semaphore) == it->waits.end() &&
                    !(it->kind == Deferred::Kind::signal && it->fence == semaphore)) {
                    ++it;
                    continue;
                }
                std::fprintf(stderr, "[rt] d3d12: a fence was released while a queue still held work that names it; "
                                     "that work is dropped\n");
                context_.holds().note_released(it->seq);
                dropped.push_back(std::move(*it));
                it = held_.erase(it);
                context_.holds().held_changed(-1);
            }
        }
    }

    // Holder: the sequence number of the oldest held operation.
    std::uint64_t oldest_held_seq() override {
        std::lock_guard state(state_mutex_);
        return held_.empty() ? 0 : held_.front().seq;
    }

    // A queue destroyed with held work. Reported, not waited for: nothing was submitted for it, so the VkQueue is
    // idle and the destructor goes on. The fences of held Signals will never reach their values, so what is waiting
    // for them on the CPU (SetEventOnCompletion, as a released fence completes them) is woken, and the batches
    // that wait for them on other queues stay held (and are reported when those queues are destroyed).
    void report_held_at_teardown() {
        std::deque<Deferred> dropped;
        {
            std::lock_guard state(state_mutex_);
            if (held_.empty()) return;
            std::uint64_t value = 0;
            for (const Deferred& op : held_)
                for (std::size_t i = 0; i < op.waits.size() && !value; ++i)
                    if (context_.holds().pending(op.waits[i], op.wait_values[i])) value = op.wait_values[i];
            std::size_t signals = 0;
            for (const Deferred& op : held_) signals += op.kind == Deferred::Kind::signal;
            std::fprintf(stderr, "[rt] d3d12: queue destroyed with %zu held operation(s) never submitted: waits for a "
                                 "fence value (%llu) that no Signal reached; the fence was never signaled%s\n",
                         held_.size(), static_cast<unsigned long long>(value),
                         signals ? "; CPU waits on the fences of its held Signals are completed" : "");
            for (const Deferred& op : held_)
                if (op.kind == Deferred::Kind::signal) context_.cancel_fence_waits(op.fence);
            context_.holds().held_changed(-static_cast<std::int64_t>(held_.size()));
            for (const Deferred& op : held_) context_.holds().note_released(op.seq);
            dropped.swap(held_);
        }
        // The pins (fences, pipeline states) are released here, outside the lock.
    }

    struct CommandSlot {
        VkCommandBuffer buffer;
        std::uint64_t ticket;
        std::vector<std::shared_ptr<const OcclusionSegmentPool>> segments;
        std::vector<VkEvent> events;  // order_timestamp_copy's, reset and reused once the slot completes
        std::unique_ptr<PredicatedBufferCopier::Batch> predicated_copy;
        std::unique_ptr<IndirectDispatchCounter::Batch> counted_dispatch;
        std::unique_ptr<PredicateReducer::Batch> predicate; // retained until this slot completes
        std::vector<KhrInstanceStage> khr_instances;  // KHR ARRAY_OF_POINTERS staging, same lifetime
        bool times = false;  // PROJECTL6_GPU_TIMES follows it (gpu_times::begin): retired or abandoned once
        // PROJECTL6_SLOT_RESET_AHEAD: the slot's own command pool, and whether its buffer was reset by the reset thread
        // (ready: used without a reset) or is there now (resetting: not touched until it is back).
        VkCommandPool own_pool = VK_NULL_HANDLE;
        bool ready = false;
        bool resetting = false;
    };

    struct PendingBindings {
        std::uint64_t ticket = 0;
        // Vulkan needs the resource until the bind completes and the previous allocation until it is unmapped.
        std::vector<std::shared_ptr<const TileHeapAllocation>> old_heaps;
        std::shared_ptr<SparseResource> resource;
    };

    static bool valid_tiles(const SparseResource& resource, TileRegion region) {
        return region.count && region.first < resource.tile_count && region.count <= resource.tile_count - region.first;
    }

    bool initialize_sparse_image_layout(ResourceId id) {
        std::lock_guard lock(context_.tracker_mutex_);
        if (context_.tracker_.layout(id, 0) != VK_IMAGE_LAYOUT_UNDEFINED) return true;
        auto* slot = acquire();
        if (!slot) return false;
        const VkCommandBuffer command_buffer = slot->buffer;
        auto& vk = context_.vk;
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vk.vkBeginCommandBuffer(command_buffer, &begin) != VK_SUCCESS) {
            slot->ticket = 0;
            return false;
        }
        // Transition while the image is still unbound. Doing this after binding could discard another image's
        // contents in an aliased page. Subsequent uses keep the image in GENERAL.
        constexpr VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        detail::image_barrier(context_.replay_, command_buffer, context_.resources_.at(id), range,
                              VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                              VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                              VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        if (vk.vkEndCommandBuffer(command_buffer) != VK_SUCCESS || !submit(command_buffer, VK_NULL_HANDLE, 0)) {
            slot->ticket = 0;
            return false;
        }
        context_.tracker_.set(id, range, VK_IMAGE_LAYOUT_GENERAL);
        return true;
    }

    bool bind_tiles(ResourceId id, const std::shared_ptr<SparseResource>& resource,
                    std::map<std::uint64_t, TileMapping>& changes) {
        auto& vk = context_.vk;
        if (!vk.vkQueueBindSparse || context_.is_device_lost()) return false;
        PendingBindings pending{0, {}, resource};
        std::vector<VkSparseMemoryBind> binds;
        std::vector<VkSparseImageMemoryBind> image_binds;
        for (const auto& [index, page] : changes) {
            const auto old = resource->mapped.find(index);
            if (old != resource->mapped.end()) {
                if (old->second == page) continue;
                pending.old_heaps.push_back(old->second.heap);
            } else if (!page.heap) {
                continue;
            }
            if (page.heap && !(resource->memory_types & (1u << page.heap->memory_type))) return false;
            const VkDeviceMemory memory = page.heap ? page.heap->memory : VK_NULL_HANDLE;
            if (resource->image) {
                constexpr auto shape = element_tile_shape(false, 4);
                const auto extent = resource->image_extent;
                const auto columns = 1 + (extent.width - 1) / shape.width;
                const auto x = std::uint32_t(index % columns) * shape.width;
                const auto y = std::uint32_t(index / columns) * shape.height;
                image_binds.push_back({
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0}, {std::int32_t(x), std::int32_t(y), 0},
                    {std::min(shape.width, extent.width - x), std::min(shape.height, extent.height - y), 1},
                    memory, page.offset, 0});
                continue;
            }
            const VkDeviceSize resource_offset = index * tile_size_in_bytes;
            if (!binds.empty()) {
                auto& previous = binds.back();
                if (previous.resourceOffset + previous.size == resource_offset && previous.memory == memory &&
                    (!memory || previous.memoryOffset + previous.size == page.offset)) {
                    previous.size += tile_size_in_bytes;
                    continue;
                }
            }
            binds.push_back({resource_offset, tile_size_in_bytes, memory, page.offset, 0});
        }
        if (binds.empty() && image_binds.empty()) return true;
        if (!image_binds.empty() && !initialize_sparse_image_layout(id)) return false;
        const auto ticket = submitted_ + 1;
        pending.ticket = ticket;
        collect_bindings(completed());
        auto semaphores = waits_;
        auto values = wait_values_;
        // Sparse binds are not ordered against work on the same Vulkan queue by submission order alone.
        if (submitted_) {
            semaphores.push_back(progress_);
            values.push_back(submitted_);
        }
        // PROJECTL6_SPARSE_DRAIN=1: what the bind waits for is waited for on the CPU first (up to 2 s), and the bind
        // goes to the queue with no waits, so it can never sit in the VkQueue ahead of later work.
        static const bool drain = [] {
            const char* v = pl6_env::getenv("PROJECTL6_SPARSE_DRAIN");
            return v && *v == '1';
        }();
        if (drain && !semaphores.empty()) {
            VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wait.semaphoreCount = std::uint32_t(semaphores.size());
            wait.pSemaphores = semaphores.data();
            wait.pValues = values.data();
            const auto from = std::chrono::steady_clock::now();
            const VkResult drained = vk.vkWaitSemaphores(context_.device(), &wait, 2'000'000'000ull);
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
            static std::atomic<unsigned> logged{0};
            const unsigned n = logged.fetch_add(1, std::memory_order_relaxed) + 1;
            if (drained != VK_SUCCESS || ms >= 50.0 || n <= 8)
                std::fprintf(stderr, "[rt] vulkan: sparse drain (PROJECTL6_SPARSE_DRAIN) #%u: %zu waits %s after %.1f ms%s\n",
                             n, semaphores.size(), drained == VK_SUCCESS ? "reached" : "NOT reached", ms,
                             drained == VK_SUCCESS ? "; bound with no waits" : "; bound waiting on them");
            if (drained == VK_SUCCESS) {
                semaphores.clear();
                values.clear();
            }
        }
        VkTimelineSemaphoreSubmitInfo tickets{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        tickets.waitSemaphoreValueCount = std::uint32_t(values.size());
        tickets.pWaitSemaphoreValues = values.data();
        tickets.signalSemaphoreValueCount = 1;
        tickets.pSignalSemaphoreValues = &ticket;
        const VkSparseBufferMemoryBindInfo buffer_bind{resource->buffer, std::uint32_t(binds.size()), binds.data()};
        const VkSparseImageMemoryBindInfo image_bind{
            resource->image, std::uint32_t(image_binds.size()), image_binds.data()};
        VkBindSparseInfo info{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, &tickets};
        info.waitSemaphoreCount = std::uint32_t(semaphores.size());
        info.pWaitSemaphores = semaphores.data();
        if (!binds.empty()) {
            info.bufferBindCount = 1;
            info.pBufferBinds = &buffer_bind;
        }
        if (!image_binds.empty()) {
            info.imageBindCount = 1;
            info.pImageBinds = &image_bind;
        }
        info.signalSemaphoreCount = 1;
        info.pSignalSemaphores = &progress_;
        pending_bindings_.push_back(std::move(pending));
        {
            std::lock_guard lock(context_.submit_mutex());
            const auto result = vk.vkQueueBindSparse(queue_, 1, &info, VK_NULL_HANDLE);
            submit_log::record(queue_, "bind sparse", result, semaphores, values.data(), {&progress_, 1}, &ticket);
            if (result != VK_SUCCESS) {
                if (result == VK_ERROR_DEVICE_LOST) context_.mark_device_lost();
                pending_bindings_.pop_back();
                return false;
            }
            context_.record_submit_locked(progress_, ticket);
        }
        submitted_ = last_sparse_ = ticket;
        submitted_seen_.store(ticket, std::memory_order_release);
        clear_waits(ticket);
        for (auto it = changes.begin(); it != changes.end();) {
            resource->mapped.erase(it->first);
            if (it->second.heap) ++it;
            else it = changes.erase(it);
        }
        resource->mapped.merge(changes);
        return true;
    }

    std::uint64_t completed() const {
        if (context_.is_device_lost()) return 0;
        std::uint64_t done = 0;
        const VkResult result = context_.vk.vkGetSemaphoreCounterValue(context_.device(), progress_, &done);
        if (result == VK_ERROR_DEVICE_LOST) context_.mark_device_lost();
        // A failed timeline query cannot be used as a resource-retirement or command-buffer reuse ticket.
        return result == VK_SUCCESS ? done : 0;
    }

    void collect_bindings(std::uint64_t done) {
        while (!pending_bindings_.empty() && pending_bindings_.front().ticket <= done)
            pending_bindings_.pop_front();
        if (last_sparse_ <= done) last_sparse_ = 0;
    }

    // Releases what every finished command buffer holds; the first of them, or null when none has finished.
    CommandSlot* recycle_finished() {
        const auto done = completed();
        if (context_.is_device_lost()) return nullptr;
        collect_bindings(done);
        CommandSlot* reuse = nullptr;
        for (auto& slot : buffers_) {
            if (slot.ticket > done) continue;
            if (slot.times) {  // PROJECTL6_GPU_TIMES: its timestamps, read without waiting (the work is done)
                gpu_times::retire(slot.buffer);
                slot.times = false;
            }
            slot.segments.clear();
            recycle_khr_stages(slot.khr_instances);
            for (VkEvent event : slot.events)
                if (context_.vk.vkResetEvent(context_.device(), event) == VK_SUCCESS) free_events_.push_back(event);
                else context_.vk.vkDestroyEvent(context_.device(), event, nullptr);
            slot.events.clear();
            if (!reuse) reuse = &slot;
        }
        return reuse;
    }

    // A queue at the cap with nothing finished waits here for its oldest submission. execute_now() calls it before it
    // takes resource_mutex_ or tracker_mutex_: the submission waited for may itself wait on another queue's work, and
    // that queue needs those locks to submit it. One execute runs at a time on a queue, so buffers_ is this caller's.
    // A timeout only means the GPU is slow: wait again rather than allocate past the cap. False when the device is lost
    // (now or while waiting), so the caller submits nothing.
    bool wait_for_room() {
        for (;;) {
            if (context_.is_device_lost()) return false;
            if (buffers_.size() < kMaxQueuedCommandBuffers) return true;
            const auto done = completed();
            for (const auto& slot : buffers_)
                if (slot.ticket <= done) return true;
            switch (wait_oldest_submitted()) {
            case VK_SUCCESS:
                return true;
            case VK_TIMEOUT:
                continue;
            case VK_ERROR_DEVICE_LOST:
                context_.mark_device_lost();
                return false;
            default:
                return true;  // nothing submitted to wait for (or a host error): no wait can make room, allocate
            }
        }
    }

    // Waits up to kQueuedWaitNs for the oldest submitted command buffer. VK_INCOMPLETE when none is submitted yet.
    VkResult wait_oldest_submitted() {
        std::uint64_t oldest = UINT64_MAX;
        for (const auto& slot : buffers_)
            if (slot.ticket < oldest) oldest = slot.ticket;
        if (oldest == UINT64_MAX) return VK_INCOMPLETE;  // all still being recorded
        VkSemaphoreWaitInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        info.semaphoreCount = 1;
        info.pSemaphores = &progress_;
        info.pValues = &oldest;
        return context_.vk.vkWaitSemaphores(context_.device(), &info, kQueuedWaitNs);
    }

    // A finished slot's helper batches (predicate, predicated copy, counted dispatch) go when the slot is reused. Their
    // vkFreeMemory calls are kernel calls (PROJECTL6_BATCH_RECYCLE keeps the buffers instead); a slow release (50 ms or
    // more) is logged, the first 32 and then at powers of two, to tell it from the command buffer reset beside it.
    static void release_batches(CommandSlot& slot) {
        if (!slot.predicate && !slot.predicated_copy && !slot.counted_dispatch) return;
        const auto from = std::chrono::steady_clock::now();
        slot.predicate.reset();
        slot.predicated_copy.reset();
        slot.counted_dispatch.reset();
        const auto to = std::chrono::steady_clock::now();
        frame_times::add_extra(frame_times::kHelperRelease, from, to);  // PROJECTL6_VK_MEMORY_TIMES (helper_batch_release)
        const double ms = std::chrono::duration<double, std::milli>(to - from).count();
        if (ms < 50.0) return;
        static std::atomic<unsigned> slow{0};
        const unsigned n = slow.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 32 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] vulkan: releasing a finished slot's helper batches took %.1f ms (#%u; "
                         "PROJECTL6_BATCH_RECYCLE=%d)\n", ms, n, batch_recycle() ? 1 : 0);
    }

    // `recycled` (PROJECTL6_FRAME_TIMES): when the finished slots were released, before the reset or allocation.
    CommandSlot* acquire(std::chrono::steady_clock::time_point* recycled = nullptr) {
        if (context_.is_device_lost()) return nullptr;
        if (VulkanContext::free_outside_lock()) context_.wake_reaper();
        else context_.drain_deleted_resources(context_.completed_retire_ticket());
        CommandSlot* reuse = recycle_finished();
        if (recycled) *recycled = std::chrono::steady_clock::now();
        if (slot_reset_ahead()) return acquire_ahead();
        if (reuse) {
            if (context_.vk.vkResetCommandBuffer(reuse->buffer, 0) != VK_SUCCESS) return nullptr;
            release_batches(*reuse);
            reuse->ticket = UINT64_MAX;  // in use until submitted
            return reuse;
        }
        VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        info.commandPool = pool_;
        info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        info.commandBufferCount = 1;
        VkCommandBuffer command_buffer = VK_NULL_HANDLE;
        if (context_.vk.vkAllocateCommandBuffers(context_.device(), &info, &command_buffer) != VK_SUCCESS)
            return nullptr;
        buffers_.push_back({command_buffer, UINT64_MAX});
        return &buffers_.back();
    }

    // PROJECTL6_SLOT_RESET_AHEAD (default off; =1 on): finished command buffers are reset on a thread of this queue's
    // own, so the execute that reuses one does not reset it (vkResetCommandBuffer, a driver call, inside the tracker
    // lock). Each slot then has a command pool of its own (Vulkan requires a pool's external synchronisation: the
    // reset thread resets only pools whose buffer is finished and handed to it, never one being recorded) and is
    // reset with vkResetCommandPool, which for a pool of one buffer is the same reset. With no reset slot ready a new
    // one is made (below 2 * kMaxQueuedCommandBuffers: the slots with the thread run nothing), else the execute waits
    // for the thread. Only the reset moves. Slow resets and slow acquires (50 ms or more) are logged.
    static bool slot_reset_ahead() {
        static const bool on = [] {
            const char* v = pl6_env::getenv("PROJECTL6_SLOT_RESET_AHEAD");
            return v && v[0] == '1';
        }();
        return on;
    }
    CommandSlot* acquire_ahead() {
        auto& vk = context_.vk;
        if (!vk.vkResetCommandPool) return nullptr;
        take_reset_done();
        const auto done = completed();
        if (context_.is_device_lost()) return nullptr;
        CommandSlot* ready = nullptr;
        bool waiting = false;
        for (std::size_t i = 0; i < buffers_.size(); ++i) {
            CommandSlot& slot = buffers_[i];
            if (slot.ticket > done) continue;  // in flight, or being recorded (UINT64_MAX)
            if (slot.resetting) {
                waiting = true;
                continue;
            }
            if (slot.ready) {
                if (!ready) ready = &slot;
                continue;
            }
            if (!slot.own_pool) continue;
            release_batches(slot);  // the slot finished: what it kept goes now, as when it is reused
            slot.resetting = true;
            waiting = true;
            post_reset(i, slot.own_pool);
        }
        const auto take = [](CommandSlot* slot) {
            slot->ready = false;
            slot->ticket = UINT64_MAX;  // in use until submitted
            return slot;
        };
        if (ready) return take(ready);
        // A slow acquire is logged (the first 32, then at powers of two): which way it went and how long.
        const auto asked = std::chrono::steady_clock::now();
        const auto note_slow = [&](const char* how) {
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - asked).count();
            if (ms < 50.0) return;
            static std::atomic<unsigned> slow{0};
            const unsigned n = slow.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 32 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] vulkan: PROJECTL6_SLOT_RESET_AHEAD: no reset slot ready, %s took %.1f ms (#%u; "
                             "%zu slots)\n", how, ms, n, buffers_.size());
        };
        if (!waiting || buffers_.size() < 2 * kMaxQueuedCommandBuffers) {  // the resetting ones hold no GPU work
            VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;  // discard() resets the buffer itself
            pool.queueFamilyIndex = family_;
            VkCommandPool own = VK_NULL_HANDLE;
            if (vk.vkCreateCommandPool(context_.device(), &pool, nullptr, &own) != VK_SUCCESS) return nullptr;
            VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            info.commandPool = own;
            info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            info.commandBufferCount = 1;
            VkCommandBuffer command_buffer = VK_NULL_HANDLE;
            if (vk.vkAllocateCommandBuffers(context_.device(), &info, &command_buffer) != VK_SUCCESS) {
                vk.vkDestroyCommandPool(context_.device(), own, nullptr);
                return nullptr;
            }
            buffers_.push_back({command_buffer, UINT64_MAX});
            buffers_.back().own_pool = own;
            note_slow("making a new slot (vkCreateCommandPool, vkAllocateCommandBuffers)");
            return &buffers_.back();
        }
        for (;;) {  // every finished slot is with the reset thread
            {
                std::unique_lock lock(reset_mutex_);
                reset_done_cv_.wait(lock, [&] { return !reset_done_.empty(); });
            }
            take_reset_done();
            for (auto& slot : buffers_)
                if (slot.ready && slot.ticket <= done) {
                    note_slow("waiting for the reset thread");
                    return take(&slot);
                }
            bool any = false;
            for (const auto& slot : buffers_) any = any || slot.resetting;
            if (!any) return nullptr;  // every reset failed
        }
    }
    void post_reset(std::size_t index, VkCommandPool pool) {
        std::lock_guard lock(reset_mutex_);
        if (!resetter_.joinable()) {
            resetter_ = std::thread([this] { reset_loop(); });
            static std::atomic<bool> told{false};
            if (!told.exchange(true))
                std::fprintf(stderr, "[rt] vulkan: PROJECTL6_SLOT_RESET_AHEAD: on (command buffers reset on a thread of "
                             "their queue's own)\n");
        }
        reset_jobs_.push_back({index, pool});
        reset_cv_.notify_one();
    }
    void take_reset_done() {
        std::vector<std::pair<std::size_t, bool>> finished;
        {
            std::lock_guard lock(reset_mutex_);
            finished.swap(reset_done_);
        }
        for (const auto& [index, ok] : finished) {
            if (index >= buffers_.size()) continue;
            buffers_[index].resetting = false;
            buffers_[index].ready = ok;  // a failed reset is tried again by the next acquire
        }
    }
    void reset_loop() {
        const auto reset = context_.vk.vkResetCommandPool;
        std::unique_lock lock(reset_mutex_);
        for (;;) {
            reset_cv_.wait(lock, [&] { return reset_stop_ || !reset_jobs_.empty(); });
            if (reset_jobs_.empty()) return;  // stopping
            const auto job = reset_jobs_.front();
            reset_jobs_.erase(reset_jobs_.begin());
            lock.unlock();
            const auto from = std::chrono::steady_clock::now();
            const bool ok = reset(context_.device(), job.second, 0) == VK_SUCCESS;
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
            if (ms >= 50.0) {  // a slow vkResetCommandPool (the first 32, then at powers of two)
                static std::atomic<unsigned> slow{0};
                const unsigned n = slow.fetch_add(1, std::memory_order_relaxed) + 1;
                if (n <= 32 || (n & (n - 1)) == 0)
                    std::fprintf(stderr, "[rt] vulkan: PROJECTL6_SLOT_RESET_AHEAD: vkResetCommandPool took %.1f ms on the "
                                 "reset thread (#%u)\n", ms, n);
            }
            lock.lock();
            reset_done_.push_back({job.first, ok});
            reset_done_cv_.notify_all();
        }
    }
    void stop_resetter() {
        {
            std::lock_guard lock(reset_mutex_);
            reset_stop_ = true;
        }
        reset_cv_.notify_all();
        if (resetter_.joinable()) resetter_.join();
    }

    // PROJECTL6_QUERY_POOL_REUSE: this queue's shelf of segment query pools (null when off). Only execute() calls it, one
    // at a time on a queue; the pools hold the shelf, so it outlives the queue while one is still in use.
    const std::shared_ptr<QueryPoolShelf>& query_shelf() {
        if (!query_shelf_ && QueryPoolShelf::on()) {
            auto shelf = std::make_shared<QueryPoolShelf>();
            shelf->device = context_.device();
            shelf->create = context_.vk.vkCreateQueryPool;
            shelf->destroy = context_.vk.vkDestroyQueryPool;
            query_shelf_ = std::move(shelf);
        }
        return query_shelf_;
    }

    // An unsignaled event for order_timestamp_copy, or null. MoltenVK decides when the command buffer is submitted
    // whether a set or wait does anything, from the event's state then, so each use gets an event of its own.
    VkEvent take_event() {
        if (!free_events_.empty()) {
            const VkEvent event = free_events_.back();
            free_events_.pop_back();
            return event;
        }
        VkEventCreateInfo info{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
        VkEvent event = VK_NULL_HANDLE;
        if (context_.vk.vkCreateEvent(context_.device(), &info, nullptr, &event) != VK_SUCCESS) return VK_NULL_HANDLE;
        return event;
    }

    bool submit(VkCommandBuffer command_buffer, VkSemaphore fence, std::uint64_t value) {
        if (context_.is_device_lost()) return false;
        const std::uint64_t ticket = submitted_ + 1;
        if (last_sparse_) {
            collect_bindings(completed());
            if (context_.is_device_lost()) return false;
        }
        std::span<const VkSemaphore> semaphores = waits_;
        std::span<const std::uint64_t> values = wait_values_;
        std::vector<VkSemaphore> sparse_waits;
        std::vector<std::uint64_t> sparse_values;
        if (last_sparse_) {
            sparse_waits = waits_;
            sparse_values = wait_values_;
            sparse_waits.push_back(progress_);
            sparse_values.push_back(last_sparse_);
            semaphores = sparse_waits;
            values = sparse_values;
        }
        // PROJECTL6_SUBMIT_STACK_STAGES (default on; =0 allocates the vector every submit, as before): the wait stage masks
        // in a stack array when there are at most 32 waits.
        static const bool stack_stages = [] {
            const char* v = pl6_env::getenv("PROJECTL6_SUBMIT_STACK_STAGES");
            return !(v && v[0] == '0');
        }();
        std::array<VkPipelineStageFlags, 32> stage_array;
        std::vector<VkPipelineStageFlags> stage_vector;
        const VkPipelineStageFlags* stages = nullptr;
        if (stack_stages && semaphores.size() <= stage_array.size()) {
            std::fill_n(stage_array.begin(), semaphores.size(), VkPipelineStageFlags(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT));
            stages = stage_array.data();
        } else {
            stage_vector.assign(semaphores.size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            stages = stage_vector.data();
        }
        frame_times::count(frame_times::kSubmits);  // PROJECTL6_FRAME_TIMES
        if (!command_buffer) frame_times::count(frame_times::kSignalSubmits);
        VkResult res = VK_SUCCESS;
        {
            const auto lock_from =
                frame_times::on() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            std::lock_guard lock(context_.submit_mutex());
            if (frame_times::on())
                frame_times::add_extra(frame_times::kSubmitLock, lock_from, std::chrono::steady_clock::now());
            VkSemaphore signals[2]{progress_, VK_NULL_HANDLE};
            std::uint64_t signal_values[2]{ticket, 0};
            std::uint32_t signal_count = 1;
            // Decided under the submit lock, so the order of the checks is the order of the submissions. A Signal
            // that is not above what was already submitted for this fence (a held Signal(F, 2) released after an
            // unheld Signal(F, 3)) leaves the Vulkan signal out: the timeline cannot go down, and waits for 2 pass.
            // The value counts as submitted only after the submit succeeded (below).
            const bool signals_fence = fence && context_.holds().would_signal(fence, value);
            if (signals_fence) {
                signals[signal_count] = fence;
                signal_values[signal_count] = value;
                ++signal_count;
            }
            VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
            timeline.waitSemaphoreValueCount = std::uint32_t(values.size());
            timeline.pWaitSemaphoreValues = values.data();
            timeline.signalSemaphoreValueCount = signal_count;
            timeline.pSignalSemaphoreValues = signal_values;
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, &timeline};
            submit.waitSemaphoreCount = std::uint32_t(semaphores.size());
            submit.pWaitSemaphores = semaphores.data();
            submit.pWaitDstStageMask = stages;
            submit.commandBufferCount = command_buffer ? 1 : 0;
            submit.pCommandBuffers = &command_buffer;
            submit.signalSemaphoreCount = signal_count;
            submit.pSignalSemaphores = signals;
            {
                const frame_times::ExtraScope timed{frame_times::kQueueSubmit};  // PROJECTL6_FRAME_TIMES
                res = context_.vk.vkQueueSubmit(queue_, 1, &submit, VK_NULL_HANDLE);
            }
            submit_log::record(queue_, kind_ == QueueKind::direct ? "queue submit (direct)"
                                       : kind_ == QueueKind::compute ? "queue submit (compute)" : "queue submit (copy)",
                               res, semaphores, values.data(), {signals, signal_count}, signal_values,
                               command_buffer ? 1u : 0u);
            if (res == VK_SUCCESS) {
                context_.record_submit_locked(progress_, ticket);
                if (signals_fence) context_.holds().signaled(fence, value);
            }
        }
        if (res == VK_ERROR_DEVICE_LOST) {
            context_.mark_device_lost();
            clear_waits();
            return false;
        }
        const bool ok = (res == VK_SUCCESS);
        if (ok) {
            Inflight& record = inflight_[ticket % inflight_.size()];
            record.ticket = ticket;
            record.waits.assign(semaphores.begin(), semaphores.end());
            record.values.assign(values.begin(), values.end());
            record.fence = fence;
            record.value = value;
            record.summary = command_buffer ? std::move(pending_summary_) : std::string();
            pending_summary_.clear();
            submitted_ = ticket;
            submitted_seen_.store(ticket, std::memory_order_release);
            clear_waits(ticket);
            for (auto& slot : buffers_)
                if (slot.buffer == command_buffer) slot.ticket = ticket;
        }
        return ok;
    }

    VulkanContext& context_;
    VkQueue queue_;
    QueueKind kind_ = QueueKind::direct;
    std::uint32_t family_;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkSemaphore progress_ = VK_NULL_HANDLE;  // our own timeline: which command buffers are done
    std::uint64_t submitted_ = 0;
    std::atomic<std::uint64_t> submitted_seen_{0};  // submitted_, readable without state_mutex_ (wait_queues_idle)
    // The last 16 submissions' waits (state_mutex_): a hang dump shows what the ones still running wait for.
    struct Inflight {
        std::uint64_t ticket = 0;
        std::vector<VkSemaphore> waits;
        std::vector<std::uint64_t> values;
        VkSemaphore fence = VK_NULL_HANDLE;  // the D3D12 fence it signals, if any
        std::uint64_t value = 0;
        std::string summary;  // its lists and last dispatches and draws (summarize)
    };
    std::string pending_summary_;  // execute_now -> submit (state_mutex_)
    // execute_signal -> execute_now's last submit (state_mutex_): the Signal it carries, and whether it did.
    VkSemaphore exec_signal_fence_ = VK_NULL_HANDLE;
    std::uint64_t exec_signal_value_ = 0;
    bool exec_signalled_ = false;

    // The lists' count and commands, and their last 8 dispatches, ExecuteIndirects and draws with the pipelines'
    // shader names and group counts. resource_mutex_ held (shared).
    static bool gpu_trail_summary() {
        static const bool trail = [] {
            const char* v = pl6_env::getenv("PROJECTL6_GPU_TRAIL");
            return v && *v && *v != '0';
        }();
        return trail;
    }
    static std::string hex(std::uint64_t v) {
        char buf[24];
        std::snprintf(buf, sizeof buf, "%llx", static_cast<unsigned long long>(v));
        return buf;
    }
    // A copy location for a hang dump: the resource as the context knows it now. resource_mutex_ held (shared).
    std::string describe_location(const CopyLocation& at) const {
        std::string out = "res " + std::to_string(at.resource);
        const ResourceBinding* b = context_.resolve(at.resource);
        char buf[200];
        if (!b) {
            out += " (unknown)";
        } else if (b->image) {
            std::snprintf(buf, sizeof buf, " image %p fmt %d %ux%ux%u mips %u layers %u%s", static_cast<void*>(b->image),
                          int(b->format), b->width, b->height, b->depth, b->mip_levels, b->array_layers,
                          b->sparse_buffer ? " sparse" : "");
            out += buf;
        } else {
            std::snprintf(buf, sizeof buf, " buffer %p+0x%llx size 0x%llx VA 0x%llx%s%s",
                          static_cast<void*>(b->buffer), static_cast<unsigned long long>(b->buffer_offset),
                          static_cast<unsigned long long>(b->size), static_cast<unsigned long long>(b->va),
                          b->host ? " host-mapped" : "", b->sparse_buffer ? " sparse" : "");
            out += buf;
        }
        if (at.footprint)
            std::snprintf(buf, sizeof buf, " footprint off 0x%llx %ux%ux%u pitch %u",
                          static_cast<unsigned long long>(at.offset), at.width, at.height, at.depth, at.row_pitch);
        else
            std::snprintf(buf, sizeof buf, " subresource %u", at.subresource);
        return out + buf;
    }

    std::string summarize(std::span<const CommandList* const> lists) const {
        std::size_t commands = 0;
        for (const CommandList* list : lists) commands += list->commands().size();
        char line[400];
        std::snprintf(line, sizeof line, "%zu lists, %zu commands; last work:", lists.size(), commands);
        std::string out = line;
        std::vector<std::string> last;
        const auto compute_name = [&](std::uintptr_t id) -> std::string {
            const auto it = context_.pipelines_.find(id);
            return it != context_.pipelines_.end() && it->second.name ? *it->second.name : std::string("?");
        };
        const auto graphics_name = [&](std::uintptr_t id) -> std::string {
            const auto it = context_.graphics_pipelines_.find(id);
            return it != context_.graphics_pipelines_.end() && it->second.name ? *it->second.name : std::string("?");
        };
        for (std::size_t l = lists.size(); l-- > 0 && last.size() < 8;) {
            const auto cmds = lists[l]->commands();
            for (std::size_t i = cmds.size(); i-- > 0 && last.size() < 8;) {
                if (const auto* d = std::get_if<Dispatch>(&cmds[i])) {
                    std::snprintf(line, sizeof line, " [list %zu #%zu dispatch %ux%ux%u %s]", l, i, d->x, d->y, d->z,
                                  compute_name(d->pipeline).c_str());
                    last.push_back(line);
                } else if (const auto* e = std::get_if<ExecuteIndirect>(&cmds[i])) {
                    std::snprintf(line, sizeof line, " [list %zu #%zu ExecuteIndirect kind %d%s max %u%s args 0x%llx %s]", l, i,
                                  int(e->kind), e->console_type == 0x69 ? " (console type 0x69)" : "", e->max_count,
                                  e->count_buffer ? " counted" : "", static_cast<unsigned long long>(e->argument_va),
                                  e->kind == IndirectKind::dispatch ? compute_name(e->pipeline).c_str() : "");
                    last.push_back(line);
                } else if (const auto* g = std::get_if<Draw>(&cmds[i])) {
                    std::snprintf(line, sizeof line, " [list %zu #%zu %sdraw %s]", l, i,
                                  g->indirect ? "indirect " : g->mesh ? "mesh " : "", graphics_name(g->pipeline).c_str());
                    last.push_back(line);
                }
            }
        }
        for (std::size_t k = last.size(); k-- > 0;) out += last[k];  // oldest first
        // PROJECTL6_GPU_TRAIL=1: every command, in order (barriers, copies, clears, queries, predication, writes...).
        if (!gpu_trail_summary()) return out;
        static constexpr const char* kNames[] = {
            "TransitionBarrier", "UavBarrier", "AliasingBarrier", "GlobalBarrier", "BufferBarrier",
            "TextureBarrier", "ClearRenderTarget", "ClearDepthStencil", "CopyBuffer", "CopyTexture",
            "CopyResource", "ResolveSubresource", "Predication", "ClearUnorderedAccess", "DiscardResource",
            "WriteImmediate", "AtomicCopyBuffer", "BeginQuery", "EndQuery", "ResolveQueries", "DebugMarker",
            "ExecuteIndirect", "BuildAccelerationStructure", "Dispatch", "Draw", "CopyAccelerationStructure",
            "AccelerationStructurePostbuild", "UpscaleBlit"};
        static_assert(std::size(kNames) == std::variant_size_v<Command>);
        out += "\n[rt] vulkan:   all commands:";
        std::size_t shown = 0;
        for (std::size_t l = 0; l < lists.size(); ++l) {
            const auto cmds = lists[l]->commands();
            out += "\n[rt] vulkan:     list " + std::to_string(l) + ":";
            for (std::size_t i = 0; i < cmds.size(); ++i) {
                if (++shown > 4000) return out + " ...";
                out += i % 8 ? " " : "\n[rt] vulkan:      ";
                if (const auto* d = std::get_if<Dispatch>(&cmds[i])) {
                    std::snprintf(line, sizeof line, "#%zu Dispatch %ux%ux%u %s;", i, d->x, d->y, d->z,
                                  compute_name(d->pipeline).c_str());
                } else if (const auto* e = std::get_if<ExecuteIndirect>(&cmds[i])) {
                    std::snprintf(line, sizeof line, "#%zu EI kind %d max %u%s %s;", i, int(e->kind), e->max_count,
                                  e->count_buffer ? " counted" : "",
                                  e->kind == IndirectKind::dispatch ? compute_name(e->pipeline).c_str() : "");
                } else if (const auto* g = std::get_if<Draw>(&cmds[i])) {
                    std::snprintf(line, sizeof line, "#%zu %sDraw %s;", i,
                                  g->indirect ? "indirect " : g->mesh ? "mesh " : "", graphics_name(g->pipeline).c_str());
                } else if (const auto* t = std::get_if<CopyTexture>(&cmds[i])) {
                    out += "#" + std::to_string(i) + " CopyTexture to " + describe_location(t->dst) + " at " +
                           std::to_string(t->x) + "," + std::to_string(t->y) + "," + std::to_string(t->z) + " from " +
                           describe_location(t->src);
                    if (t->has_box)
                        out += " box " + std::to_string(t->box.left) + "," + std::to_string(t->box.top) + "," +
                               std::to_string(t->box.front) + ".." + std::to_string(t->box.right) + "," +
                               std::to_string(t->box.bottom) + "," + std::to_string(t->box.back);
                    if (t->tile_footprint) out += " tile-footprint";
                    out += ";\n[rt] vulkan:      ";
                    continue;
                } else {
                    std::snprintf(line, sizeof line, "#%zu %s;", i, kNames[cmds[i].index()]);
                }
                out += line;
            }
        }
        return out;
    }
    std::array<Inflight, 16> inflight_{};
    std::vector<CommandSlot> buffers_;
    std::vector<VkEvent> free_events_;  // unsignaled, for order_timestamp_copy
    std::shared_ptr<QueryPoolShelf> query_shelf_;  // PROJECTL6_QUERY_POOL_REUSE, made on first use
    // PROJECTL6_SLOT_RESET_AHEAD: the reset thread, its jobs (slot index, pool) and the slots it reset (index, ok).
    std::mutex reset_mutex_;
    std::condition_variable reset_cv_, reset_done_cv_;
    std::vector<std::pair<std::size_t, VkCommandPool>> reset_jobs_;
    std::vector<std::pair<std::size_t, bool>> reset_done_;
    bool reset_stop_ = false;
    std::thread resetter_;
    std::unique_ptr<OcclusionResolve> occlusion_resolve_;
    std::uint64_t storage_init_seen_ = 0;  // the storage_init_version_ this queue has waited for
    std::uint64_t bindless_upload_seen_ = 0;  // the bindless_upload_version_ this queue has waited for
    std::uint64_t present_seen_ = 0;  // the present_version_ this queue has waited for
    std::uint64_t last_sparse_ = 0;
    std::deque<PendingBindings> pending_bindings_;
    std::vector<VkSemaphore> waits_;
    std::vector<std::uint64_t> wait_values_;
    // execute's working storage. Per queue like buffers_: one execute at a time on a queue, as acquire() and
    // submit() already assume; other queues prepare concurrently with their own.
    std::vector<PreparedList> prepared_;
    std::uint32_t open_labels_ = 0;  // queue labels begun and not ended
    bool ok_ = false;
    // Wait-before-Signal. state_mutex_ is outermost (before resource_mutex_ -> tracker_mutex_ -> submit_mutex_) and
    // guards the members above that execute, signal, wait and marker touch.
    OwnedMutex state_mutex_;
    std::deque<Deferred> held_;
    std::vector<std::shared_ptr<void>> wait_pins_;     // keep the fences of waits_ alive
    std::vector<std::shared_ptr<void>> retired_pins_;  // released by the caller once state_mutex_ is dropped
    struct TicketedPin {
        std::uint64_t ticket;
        std::shared_ptr<void> pin;
    };
    std::deque<TicketedPin> pin_queue_;  // released once progress_ reaches the ticket
    std::atomic<int> held_failure_{0};                 // a ReplayResult: the first held batch that failed
};

inline bool VulkanContext::wait_queues_idle(std::uint64_t timeout_ms) {
    if (is_device_lost() || !vk.vkWaitSemaphores) return false;
    std::vector<VkSemaphore> semaphores;
    std::vector<std::uint64_t> values;
    {
        std::lock_guard lock(queues_mutex_);
        for (VulkanQueue* queue : queues_) {
            const std::uint64_t submitted = queue->submitted_seen_.load(std::memory_order_acquire);
            if (!submitted || !queue->progress_) continue;
            semaphores.push_back(queue->progress_);
            values.push_back(submitted);
        }
    }
    if (semaphores.empty()) return true;
    VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wait.semaphoreCount = std::uint32_t(semaphores.size());
    wait.pSemaphores = semaphores.data();
    wait.pValues = values.data();
    return vk.vkWaitSemaphores(device(), &wait, timeout_ms * 1000000ull) == VK_SUCCESS;
}

inline void VulkanContext::direct_queue_points(std::vector<VkSemaphore>& semaphores,
                                               std::vector<std::uint64_t>& values) {
    std::lock_guard lock(queues_mutex_);
    for (VulkanQueue* queue : queues_) {
        if (queue->kind_ != VulkanQueue::QueueKind::direct || !queue->progress_) continue;
        const std::uint64_t submitted = queue->submitted_seen_.load(std::memory_order_acquire);
        if (!submitted) continue;
        semaphores.push_back(queue->progress_);
        values.push_back(submitted);
    }
}

inline std::string VulkanContext::debug_queues() {
    std::vector<VulkanQueue*> queues;
    {
        std::lock_guard lock(queues_mutex_);
        queues = queues_;
    }
    std::string out;
    for (VulkanQueue* queue : queues) out += queue->debug_state();
    out += submit_log::report(is_device_lost() ? nullptr : vk.vkGetSemaphoreCounterValue, device_);
    out += driver_calls::report(submit_log::last_stall_ms);
    return out;
}

} // namespace pl6
