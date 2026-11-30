#pragma once
// Part of the d3d12_com translation unit: included once, by d3d12/com/d3d12_com.cpp (a pure move out of the
// former shims/d3d12_com.cpp; it relies on the includes and declarations before it there).

namespace rt::d3d12 {
namespace {

class Fence final
    : public Child<Fence, ID3D12Fence1Stubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable, ID3D12Fence,
                    ID3D12Fence1> {
public:
    // {b4c39e02-6f71-4d8a-b25e-3e9d0f6c1a88}
    static constexpr GUID kTag{0xb4c39e02, 0x6f71, 0x4d8a, {0xb2, 0x5e, 0x3e, 0x9d, 0x0f, 0x6c, 0x1a, 0x88}};

    Fence(pl6::VulkanContext& context, UINT64 initial, D3D12_FENCE_FLAGS flags)
        : context_(context), fence_(context, initial), flags_(flags), highest_(initial) {}

    // As in D3D12, releasing the fence completes the waits still pending on it (ALL counts it as one fence).
    ~Fence() override { context_.cancel_fence_waits(fence_.semaphore()); }

    bool ok() const { return fence_.semaphore() != VK_NULL_HANDLE; }
    VkSemaphore semaphore() const { return fence_.semaphore(); }

    // A Vulkan timeline only increases; D3D12 allows setting a fence lower. Such a signal is reported and dropped.
    // A queue's claim also records the value as one the GPU will signal, which a later CPU signal must not overtake.
    bool claim(UINT64 value, bool queue = false) {
        std::lock_guard lock(claim_mutex_);
        return claim_locked(value, queue);
    }

    UINT64 STDMETHODCALLTYPE GetCompletedValue() override {
        return context_.is_device_lost() ? UINT64_MAX : fence_.completed();
    }
    D3D12_FENCE_FLAGS STDMETHODCALLTYPE GetCreationFlags() override { return flags_; }

    // vkSignalSemaphore must stay below every signal still pending on the GPU
    // (VUID-VkSemaphoreSignalInfo-value-03259). A CPU signal above a queue signal the GPU has not reached yet, or
    // made while an earlier one is held, is held: the fence dispatcher applies it once the GPU passes that queue
    // value, in the order the signals were made. Until then GetCompletedValue reads the GPU's progress, where D3D12
    // would already read `value`.
    HRESULT STDMETHODCALLTYPE Signal(UINT64 value) override {
        std::lock_guard lock(claim_mutex_);
        if (!claim_locked(value, false)) return S_OK;
        const UINT64 queued = queued_;
        if (held_->load() == 0 && fence_.completed() >= queued) return fence_.signal(value) ? S_OK : E_FAIL;
        held_->fetch_add(1);
        // The callback must not touch the fence, which may be released first. Released (cancel) or device lost,
        // the queue value may not be reached, and signalling then would break the same rule: the signal is dropped.
        pl6::VulkanContext* context = &context_;
        const VkSemaphore semaphore = fence_.semaphore();
        context_.enqueue_fence_callback(semaphore, queued, [context, semaphore, queued, value, held = held_] {
            std::uint64_t now = 0;
            bool signaled = false;
            if (context->vk.vkGetSemaphoreCounterValue(context->device(), semaphore, &now) == VK_SUCCESS &&
                now >= queued && now < value) {
                VkSemaphoreSignalInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
                info.semaphore = semaphore;
                info.value = value;
                signaled = context->vk.vkSignalSemaphore(context->device(), &info) == VK_SUCCESS;
            }
            held->fetch_sub(1);
            if (signaled) {
                context->holds().signaled(semaphore, value);
                context->holds().pump_ready();
            }
        });
        return S_OK;
    }

    // A null event blocks until the value is reached, as D3D12 does.
    HRESULT STDMETHODCALLTYPE SetEventOnCompletion(UINT64 value, HANDLE event) override {
        if (context_.is_device_lost() || fence_.completed() >= value) {
            if (event) SetEvent(event);
            return S_OK;
        }
        if (!event) {
            // In 10 s slices, so a wait that does not end is reported (once per wait) instead of going silent. It
            // still waits: a value the GPU has not reached may guard memory it still writes.
            constexpr std::uint64_t kSliceNs = 10'000'000'000ull;
            const pl6::frame_times::OutsideScope pl6_outside{pl6::frame_times::kOutsideFenceWait};  // PROJECTL6_FRAME_TIMES
            for (unsigned slice = 1;; ++slice) {
                if (fence_.wait(value, kSliceNs)) return S_OK;
                if (context_.is_device_lost()) return S_OK;
                const UINT64 now = fence_.completed();
                if (now >= value) return S_OK;
                if (slice == 1) {
                    UINT64 highest = 0, queued = 0;
                    {
                        std::lock_guard lock(claim_mutex_);
                        highest = highest_;
                        queued = queued_;
                    }
                    std::fprintf(stderr,
                                 "[rt] d3d12: STUCK blocking fence wait (SetEventOnCompletion without an event, 10 s): "
                                 "fence %p value %llu, now %llu, highest signal %llu, queue signal %llu, held CPU "
                                 "signals %d\n",
                                 static_cast<void*>(this), static_cast<unsigned long long>(value),
                                 static_cast<unsigned long long>(now), static_cast<unsigned long long>(highest),
                                 static_cast<unsigned long long>(queued), held_->load());
                }
            }
        }
        context_.enqueue_fence_wait(fence_.semaphore(), value, event);
        return S_OK;
    }

    // Counts `waiter` down once this fence reaches `value`: now if it has, else via the centralized dispatcher.
    void notify(UINT64 value, std::shared_ptr<FenceWaiter> waiter) {
        if (context_.is_device_lost() || fence_.completed() >= value) {
            waiter->hit();
            return;
        }
        context_.enqueue_fence_callback(fence_.semaphore(), value, [w = std::move(waiter)] { w->hit(); });
    }

    static Fence* from(IUnknown* object) { return Child::from<Fence>(object); }

private:
    bool claim_locked(UINT64 value, bool queue) {
        if (value <= highest_) {
            std::fprintf(stderr, "[rt] d3d12: fence signal %llu is not above %llu; Vulkan timelines cannot go back\n",
                         static_cast<unsigned long long>(value), static_cast<unsigned long long>(highest_));
            return false;
        }
        highest_ = value;
        if (queue) queued_ = value;
        return true;
    }

    pl6::VulkanContext& context_;
    pl6::VulkanFence fence_;
    D3D12_FENCE_FLAGS flags_;
    std::mutex claim_mutex_;
    UINT64 highest_;     // the highest value claimed, from either side
    UINT64 queued_ = 0;  // the highest value a queue will signal
    std::shared_ptr<std::atomic<int>> held_ = std::make_shared<std::atomic<int>>(0);  // CPU signals not applied yet
};

}  // namespace
}  // namespace rt::d3d12
