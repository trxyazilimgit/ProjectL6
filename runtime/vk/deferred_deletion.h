#pragma once

#include "occlusion_resolve.h"

namespace pl6 {

struct SparseResource;

// Zero-allocation O(1) Ring Buffer deferred deletion queue tied to the device timeline semaphore.
class DeferredDeletionQueue {
public:
    enum class Kind : std::uint8_t {
        bindless_slot,
        image_view,
        image,
        sparse_resource,
        buffer,
        device_memory,
        acceleration_structure,
        framebuffer,
        pipeline,  // a compute pipeline the LRU evicted (VulkanContext::evict_compute_pipeline)
        // PROJECTL6_BUFFER_LIFETIME: a GPU-visible buffer + memory pair (VulkanContext::release_gpu_buffer); the handle is
        // the id of its record. Its "destroy" hands it back to the context (grace, the destroy ring).
        gpu_buffer,
    };

    struct Item {
        std::uint64_t ticket = 0;
        std::uint64_t handle = 0;  // for bindless_slot: (uint64_t(dimension) << 32) | index
        Kind kind = Kind::image_view;
    };

    using BindlessReleaseFn = void (*)(void* user, std::uint32_t dimension, std::uint32_t index);
    // `ticket`: the item's retire ticket; `completed`: the completed prefix the drain ran with.
    using GpuBufferFn = void (*)(void* user, std::uint64_t id, std::uint64_t ticket, std::uint64_t completed);

    explicit DeferredDeletionQueue(std::size_t initial_capacity = 256) : pending_(next_pow2(initial_capacity)) {}

    void set_bindless_release(BindlessReleaseFn fn, void* user) {
        std::lock_guard lock(mutex_);
        bindless_release_fn_ = fn;
        bindless_release_user_ = user;
    }
    void set_gpu_buffer_release(GpuBufferFn fn, void* user) {
        std::lock_guard lock(mutex_);
        gpu_buffer_fn_ = fn;
        gpu_buffer_user_ = user;
    }
    // PROJECTL6_DESTROYED / PROJECTL6_BINDLESS_SAFE: told right before the reaper destroys an image view, image, sparse resource,
    // buffer or device memory (no queue lock held). Returns 0 to destroy it, 1 to put it back on the queue with
    // `retry_ticket` (an object set 0 still names), 2 to drop the item (another path destroys the object later).
    // `everything`: a teardown drain, which destroys whatever the answer.
    using DestroyNoteFn = int (*)(void* user, Kind kind, std::uint64_t handle, std::uint64_t& retry_ticket,
                                  bool everything);
    void set_destroy_note(DestroyNoteFn fn, void* user) {
        std::lock_guard lock(mutex_);
        destroy_note_fn_ = fn;
        destroy_note_user_ = user;
    }

    void push(std::uint64_t retire_ticket, Kind kind, std::uint64_t handle) {
        if (!handle && kind != Kind::bindless_slot) return;
        std::lock_guard lock(mutex_);
        if (count_ == pending_.size()) {
            const std::size_t old_cap = pending_.size();
            std::vector<Item> grown(old_cap * 2);
            const std::size_t first = old_cap - head_;
            std::memcpy(grown.data(), pending_.data() + head_, first * sizeof(Item));
            if (head_ > 0) std::memcpy(grown.data() + first, pending_.data(), head_ * sizeof(Item));
            pending_ = std::move(grown);
            head_ = 0;
            tail_ = count_;
        }
        pending_[tail_] = {retire_ticket, handle, kind};
        tail_ = (tail_ + 1) & (pending_.size() - 1);
        ++count_;
        if (retire_ticket < max_pushed_) {
            unordered_ = true;
            ++unordered_pushes_;
        }
        max_pushed_ = std::max(max_pushed_, retire_ticket);
    }
    std::uint64_t unordered_pushes() const { return unordered_pushes_; }

    // Drains all items with ticket <= current_ticket in O(k), invoking vkDestroy* outside the lock.
    // Uses a stack-local batch vector so concurrent drain() calls from multiple queues never race.
    void drain(std::uint64_t current_ticket, VkDevice device, const VulkanDeviceFunctions& vk) {
        BindlessReleaseFn release_fn = nullptr;
        void* release_user = nullptr;
        GpuBufferFn gpu_fn = nullptr;
        void* gpu_user = nullptr;
        DestroyNoteFn note_fn = nullptr;
        void* note_user = nullptr;
        std::vector<Item> to_destroy;
        {
            std::lock_guard lock(mutex_);
            if (count_ == 0 || pending_[head_].ticket > current_ticket) return;
            release_fn = bindless_release_fn_;
            release_user = bindless_release_user_;
            gpu_fn = gpu_buffer_fn_;
            gpu_user = gpu_buffer_user_;
            note_fn = destroy_note_fn_;
            note_user = destroy_note_user_;
            const std::size_t mask = pending_.size() - 1;
            while (count_ > 0 && pending_[head_].ticket <= current_ticket) {
                to_destroy.push_back(pending_[head_]);
                head_ = (head_ + 1) & mask;
                --count_;
            }
            // Pushed out of ticket order: the front drain stops at the first far ticket and leaves due items behind
            // it (head of line). PROJECTL6_DEFERRED_SCAN (default on): then the whole ring is swept and compacted.
            static const bool scan = [] {
                const char* v = pl6_env::getenv("PROJECTL6_DEFERRED_SCAN");
                return !(v && v[0] == '0');
            }();
            if (scan && unordered_ && count_ > 0) {
                std::size_t kept = 0;
                bool ordered = true;
                std::uint64_t last = 0;
                std::vector<Item> rest(pending_.size());
                for (std::size_t i = 0; i < count_; ++i) {
                    const Item& item = pending_[(head_ + i) & mask];
                    if (item.ticket <= current_ticket) {
                        to_destroy.push_back(item);
                        continue;
                    }
                    ordered = ordered && item.ticket >= last;
                    last = item.ticket;
                    rest[kept++] = item;
                }
                pending_ = std::move(rest);
                head_ = 0;
                count_ = kept;
                tail_ = kept & mask;
                unordered_ = !ordered;
            }
            if (count_ == 0) {
                unordered_ = false;
                head_ = 0;
                tail_ = 0;
            }
        }

        for (const Item& item : to_destroy) {
            const auto t0 = std::chrono::steady_clock::now();
            if (item.kind == Kind::gpu_buffer) {
                if (gpu_fn) gpu_fn(gpu_user, item.handle, item.ticket, current_ticket);
            } else {
                int verdict = 0;
                std::uint64_t retry = 0;
                const bool everything = current_ticket == UINT64_MAX;
                if (note_fn && (item.kind == Kind::image_view || item.kind == Kind::image ||
                                item.kind == Kind::sparse_resource || item.kind == Kind::buffer ||
                                item.kind == Kind::device_memory))
                    verdict = note_fn(note_user, item.kind, item.handle, retry, everything);
                if (verdict == 1 && !everything) {  // PROJECTL6_BINDLESS_SAFE: kept for set 0, asked again later
                    push(std::max(retry, item.ticket + 1), item.kind, item.handle);
                    continue;
                }
                if (verdict == 2 && !everything) continue;
                destroy_one(item, release_fn, release_user, device, vk);
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            freed_.fetch_add(1, std::memory_order_relaxed);
            free_us_.fetch_add(std::uint64_t(ms * 1000.0), std::memory_order_relaxed);
            for (std::uint64_t us = std::uint64_t(ms * 1000.0), old = longest_us_.load(std::memory_order_relaxed);
                 us > old && !longest_us_.compare_exchange_weak(old, us, std::memory_order_relaxed);) {
            }
        }
    }

    // Frees since the last call, their total and longest time (ms); the counters restart.
    void take_free_stats(std::uint64_t& frees, double& total_ms, double& longest_ms) {
        frees = freed_.exchange(0, std::memory_order_relaxed);
        total_ms = double(free_us_.exchange(0, std::memory_order_relaxed)) / 1000.0;
        longest_ms = double(longest_us_.exchange(0, std::memory_order_relaxed)) / 1000.0;
    }
    std::size_t pending() {
        std::lock_guard lock(mutex_);
        return count_;
    }

private:
    std::atomic<std::uint64_t> freed_{0}, free_us_{0}, longest_us_{0};

    static void destroy_one(const Item& item, BindlessReleaseFn release_fn, void* release_user, VkDevice device,
                            const VulkanDeviceFunctions& vk) {
        {
            switch (item.kind) {
            case Kind::bindless_slot:
                if (release_fn) {
                    release_fn(release_user, static_cast<std::uint32_t>(item.handle >> 32),
                               static_cast<std::uint32_t>(item.handle & 0xFFFFFFFFu));
                }
                break;
            case Kind::image_view:
                vk.vkDestroyImageView(device, reinterpret_cast<VkImageView>(item.handle), nullptr);
                break;
            case Kind::image:
                vk.vkDestroyImage(device, reinterpret_cast<VkImage>(item.handle), nullptr);
                break;
            case Kind::sparse_resource:
                // Releases the resource and its page backing together after outstanding submissions.
                delete reinterpret_cast<std::shared_ptr<SparseResource>*>(item.handle);
                break;
            case Kind::buffer:
                vk.vkDestroyBuffer(device, reinterpret_cast<VkBuffer>(item.handle), nullptr);
                break;
            case Kind::device_memory:
                vk.vkFreeMemory(device, reinterpret_cast<VkDeviceMemory>(item.handle), nullptr);
                break;
            case Kind::acceleration_structure:
                if (vk.vkDestroyAccelerationStructureKHR)
                    vk.vkDestroyAccelerationStructureKHR(
                        device, reinterpret_cast<VkAccelerationStructureKHR>(item.handle), nullptr);
                break;
            case Kind::framebuffer:
                vk.vkDestroyFramebuffer(device, reinterpret_cast<VkFramebuffer>(item.handle), nullptr);
                break;
            case Kind::pipeline:
                vk.vkDestroyPipeline(device, reinterpret_cast<VkPipeline>(item.handle), nullptr);
                break;
            case Kind::gpu_buffer:  // handed to the context in drain()
                break;
            }
        }
    }

private:
    static std::size_t next_pow2(std::size_t n) {
        std::size_t p = 16;
        while (p < n) p <<= 1;
        return p;
    }

    std::mutex mutex_;
    std::vector<Item> pending_;
    std::size_t head_ = 0;
    std::size_t tail_ = 0;
    std::size_t count_ = 0;
    std::uint64_t max_pushed_ = 0;
    bool unordered_ = false;  // an item behind a later ticket
    std::uint64_t unordered_pushes_ = 0;
    BindlessReleaseFn bindless_release_fn_ = nullptr;
    void* bindless_release_user_ = nullptr;
    GpuBufferFn gpu_buffer_fn_ = nullptr;
    void* gpu_buffer_user_ = nullptr;
    DestroyNoteFn destroy_note_fn_ = nullptr;
    void* destroy_note_user_ = nullptr;
};

// Centralized single-thread fence dispatcher using Vulkan 1.2 vkWaitSemaphores(VK_SEMAPHORE_WAIT_ANY_BIT).
// Eliminates per-fence OS threads and 10ms polling: a synthetic timeline semaphore (wakeup_sem_) at index 0
// wakes vkWaitSemaphores immediately whenever a new wait, a released fence, or shutdown arrives while waiting_ == true.
class FenceWaitDispatcher {
public:
    struct Entry {
        VkSemaphore semaphore = VK_NULL_HANDLE;
        std::uint64_t value = 0;
        void* event_handle = nullptr;
        std::function<void()> callback;
        std::chrono::steady_clock::time_point since{};  // when it was enqueued (report_stuck_locked)
        bool reported = false;
    };

    // A dispatch runs outside mutex_. Each entry in a ready batch gets its own slot: a callback may re-entrantly
    // call cancel() for a later entry in the same batch, which marks that entry cancelled so it is skipped before
    // it can use the semaphore. A callback running on another thread must still be waited for.
    // A cancelled entry still in pending_ is dispatched by cancel() itself (callback and bookkeeping both run);
    // one already in a ready batch is skipped and only its event is signalled. The held Signal op's count is
    // therefore not decremented for a skipped batch entry. That is safe because only ~Fence cancels a wait, but
    // keep it in mind if cancel() gains other callers.
    struct DispatchSlot {
        VkSemaphore semaphore = VK_NULL_HANDLE;
        std::thread::id owner;
        bool active = false;     // guarded by mutex_
        bool cancelled = false;  // guarded by mutex_
    };

    using SignalEventFn = void (*)(void* event_handle);

    // Longest single vkWaitSemaphores call in run(): bounds how long the thread can sit in an uninterruptible wait.
    static constexpr std::uint64_t kWaitSliceNs = 100'000'000;  // 100 ms

    FenceWaitDispatcher(VkDevice device, const VulkanDeviceFunctions& vk, std::atomic<bool>& device_lost)
        : device_(device), vk_(vk), device_lost_(device_lost) {
        VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        type.initialValue = 0;
        VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
        if (vk_.vkCreateSemaphore(device_, &info, nullptr, &wakeup_sem_) != VK_SUCCESS)
            wakeup_sem_ = VK_NULL_HANDLE;
        semaphores_.reserve(64);
        values_.reserve(64);
    }

    ~FenceWaitDispatcher() {
        stop();
        if (wakeup_sem_) vk_.vkDestroySemaphore(device_, wakeup_sem_, nullptr);
    }

    FenceWaitDispatcher(const FenceWaitDispatcher&) = delete;
    FenceWaitDispatcher& operator=(const FenceWaitDispatcher&) = delete;

    void set_signal_event_fn(SignalEventFn fn) {
        std::lock_guard lock(mutex_);
        signal_event_ = fn;
    }

    void enqueue(VkSemaphore sem, std::uint64_t value, void* event_handle) {
        if (!sem || !event_handle) return;
        SignalEventFn immediate_fn = nullptr;
        {
            std::lock_guard lock(mutex_);
            if (stop_ || device_lost_.load(std::memory_order_acquire)) {
                immediate_fn = signal_event_;
            } else {
                pending_.push_back({sem, value, event_handle, {}, std::chrono::steady_clock::now()});
                if (!thread_.joinable() && wakeup_sem_) thread_ = std::thread([this] { run(); });
                signal_wakeup_locked();
            }
        }
        if (immediate_fn) {
            immediate_fn(event_handle);
            return;
        }
        cv_.notify_one();
    }

    void enqueue_callback(VkSemaphore sem, std::uint64_t value, std::function<void()> cb) {
        if (!sem || !cb) return;
        std::function<void()> immediate_cb;
        {
            std::lock_guard lock(mutex_);
            if (stop_ || device_lost_.load(std::memory_order_acquire)) {
                immediate_cb = std::move(cb);
            } else {
                pending_.push_back({sem, value, nullptr, std::move(cb), std::chrono::steady_clock::now()});
                if (!thread_.joinable() && wakeup_sem_) thread_ = std::thread([this] { run(); });
                signal_wakeup_locked();
            }
        }
        if (immediate_cb) {
            immediate_cb();
            return;
        }
        cv_.notify_one();
    }

    // Wakes run() when another path marks the device lost so pending waits complete and stop()/cancel() never hang.
    void notify_device_lost() {
        {
            std::lock_guard lock(mutex_);
            signal_wakeup_locked();
        }
        cv_.notify_all();
    }

    // Completes the pending waits for `sem` (a released D3D12 fence counts as reached, as on the PC runtime) and
    // blocks until both a vkWaitSemaphores on `sem` and any callback already dispatched for it have finished, before
    // the caller destroys the VkSemaphore.
    void cancel(VkSemaphore sem) {
        if (!sem) return;
        std::vector<Entry> cancelled;
        SignalEventFn fn = nullptr;
        {
            std::unique_lock lock(mutex_);
            fn = signal_event_;
            std::size_t write = 0;
            for (std::size_t i = 0; i < pending_.size(); ++i) {
                if (pending_[i].semaphore == sem) {
                    cancelled.push_back(std::move(pending_[i]));
                } else {
                    if (write != i) pending_[write] = std::move(pending_[i]);
                    ++write;
                }
            }
            pending_.resize(write);
            // Entries already taken out of pending_ but not yet started belong to a live ready batch. Mark them
            // cancelled so dispatch skips them; this is how a re-entrant cancel() from another callback in the
            // same batch is completed without waiting on the callback that is already on this thread's stack.
            for (const auto& slot : dispatching_) {
                if (slot->semaphore == sem && !slot->active) slot->cancelled = true;
            }
            if (thread_.joinable() && (waiting_ || callback_on_other_thread(sem))) {
                const std::uint64_t target_epoch = epoch_ + 1;
                signal_wakeup_locked();
                epoch_cv_.wait(lock, [this, sem, target_epoch] {
                    return (!waiting_ || epoch_ >= target_epoch) && !callback_on_other_thread(sem);
                });
            }
        }
        dispatch_entries(cancelled, fn);
    }

    // The hang dump: every pending fence wait, its age and its semaphore's value now (the event a title thread
    // may be blocked on is `event`).
    std::string debug_pending() {
        std::lock_guard lock(mutex_);
        std::string out;
        char line[256];
        const auto now = std::chrono::steady_clock::now();
        for (const Entry& e : pending_) {
            std::uint64_t done = 0;
            vk_.vkGetSemaphoreCounterValue(device_, e.semaphore, &done);
            std::snprintf(line, sizeof line, "  fence wait: semaphore %p value %llu, now %llu, %lld ms, %s %p\n",
                          static_cast<void*>(e.semaphore), static_cast<unsigned long long>(e.value),
                          static_cast<unsigned long long>(done),
                          static_cast<long long>(
                              std::chrono::duration_cast<std::chrono::milliseconds>(now - e.since).count()),
                          e.callback ? "callback" : "event", e.event_handle);
            out += line;
        }
        if (out.empty()) out = "  no pending fence waits\n";
        return out;
    }

    void stop() {
        {
            std::lock_guard lock(mutex_);
            if (stop_) return;
            stop_ = true;
            signal_wakeup_locked();
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

private:
    static void dispatch_entries(std::vector<Entry>& entries, SignalEventFn signal_event) {
        for (Entry& e : entries) {
            if (e.callback) e.callback();
            else if (signal_event && e.event_handle) signal_event(e.event_handle);
        }
    }

    // True only for a callback already running on another thread. A slot that has not started yet is cancelled by
    // cancel() and skipped, so it never uses a destroyed semaphore and must not hold up the cancelling caller.
    bool callback_on_other_thread(VkSemaphore sem) const {
        const std::thread::id me = std::this_thread::get_id();
        return std::any_of(dispatching_.begin(), dispatching_.end(), [&](const auto& d) {
            return d->semaphore == sem && d->active && d->owner != me;
        });
    }

    // mutex_ is held on entry and again on return. Recording every entry before unlocking closes the window where
    // run() has taken them out of pending_ but has not started the callback, yet cancel() can return and let the
    // caller destroy the semaphore. Each entry has its own slot so a cancel() for a later entry in the same batch
    // skips that entry instead of being mistaken for the callback already on the cancelling thread's stack.
    // `woke` (PROJECTL6_FRAME_TIMES): when the wait that found these ready returned. fence_dispatch_delay_ms sums, per
    // entry, the time from there to its event or callback (the callbacks before it in the batch included);
    // fence_callbacks_ms the callbacks (held CPU Signals, their pumps); fence_event_wait_ms, per event, the time from
    // SetEventOnCompletion to its SetEvent (how long the title's event waits can last, all threads). A delay or a
    // callback of 50 ms or more is logged (the first 32, then at powers of two).
    void dispatch_outside_lock(std::unique_lock<std::mutex>& lock, std::vector<Entry>& entries, SignalEventFn fn,
                               std::chrono::steady_clock::time_point woke = {}) {
        const std::thread::id me = std::this_thread::get_id();
        std::vector<std::shared_ptr<DispatchSlot>> slots;
        slots.reserve(entries.size());
        for (const Entry& e : entries) {
            auto slot = std::make_shared<DispatchSlot>();
            slot->semaphore = e.semaphore;
            slot->owner = me;
            slots.push_back(slot);
            dispatching_.push_back(slot);
        }
        lock.unlock();
        for (std::size_t i = 0; i < entries.size(); ++i) {
            Entry& e = entries[i];
            DispatchSlot& slot = *slots[i];
            bool skip = false;
            {
                std::lock_guard guard(mutex_);
                skip = slot.cancelled;
                if (!skip) slot.active = true;
            }
            if (skip) {
                // A re-entrant cancel() removed this wait; still complete its event so no waiter is left behind.
                if (fn && e.event_handle) fn(e.event_handle);
                continue;
            }
            const bool timed = frame_times::on() && woke.time_since_epoch().count();
            const auto started = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (e.callback) e.callback();
            else if (fn && e.event_handle) fn(e.event_handle);
            if (timed) {
                const auto ended = std::chrono::steady_clock::now();
                frame_times::add_extra(frame_times::kFenceDispatchDelay, woke, started);
                if (e.callback) frame_times::add_extra(frame_times::kFenceCallbacks, started, ended);
                else frame_times::add_extra(frame_times::kFenceEventWait, e.since, ended);
                const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                const double delay = ms(woke, started), took = ms(started, ended);
                if (delay >= 50.0 || took >= 50.0) {
                    static std::atomic<unsigned> slow{0};
                    const unsigned n = slow.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (n <= 32 || (n & (n - 1)) == 0)
                        std::fprintf(stderr, "[rt] vulkan: PROJECTL6_FRAME_TIMES: fence %s (#%u) for semaphore %p value "
                                     "%llu: "
                                     "%.1f ms after the wait returned, %.1f ms long, %.1f ms after it was asked for\n",
                                     e.callback ? "callback" : "event", n, static_cast<void*>(e.semaphore),
                                     static_cast<unsigned long long>(e.value), delay, took, ms(e.since, ended));
                }
            }
            {
                std::lock_guard guard(mutex_);
                slot.active = false;
                const auto it = std::find(dispatching_.begin(), dispatching_.end(), slots[i]);
                if (it != dispatching_.end()) dispatching_.erase(it);
            }
            epoch_cv_.notify_all();
        }
        lock.lock();
        for (const auto& slot : slots) {
            const auto it = std::find(dispatching_.begin(), dispatching_.end(), slot);
            if (it != dispatching_.end()) dispatching_.erase(it);
        }
        epoch_cv_.notify_all();
    }

    // Only signals wakeup_sem_ when run() is actively waiting (waiting_ == true) on wakeup_val_ + 1,
    // eliminating any lost-wakeup race between snapshot construction and vkWaitSemaphores. Keep signaling even if
    // device_lost_ is already set so a blocked vkWaitSemaphores wakes cleanly for cancel()/stop().
    void signal_wakeup_locked() {
        if (!waiting_ || !wakeup_sem_) return;
        const std::uint64_t next = ++wakeup_val_;
        VkSemaphoreSignalInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
        si.semaphore = wakeup_sem_;
        si.value = next;
        vk_.vkSignalSemaphore(device_, &si);
    }

    void run() {
        std::unique_lock lock(mutex_);
        while (true) {
            cv_.wait(lock, [this] { return stop_ || !pending_.empty() || device_lost_.load(std::memory_order_acquire); });
            if (device_lost_.load(std::memory_order_acquire)) {
                std::vector<Entry> drained = std::move(pending_);
                pending_.clear();
                dispatch_outside_lock(lock, drained, signal_event_);
                return;
            }
            if (stop_) return;

            semaphores_.clear();
            values_.clear();
            semaphores_.push_back(wakeup_sem_);
            values_.push_back(wakeup_val_ + 1);
            for (const Entry& e : pending_) {
                semaphores_.push_back(e.semaphore);
                values_.push_back(e.value);
            }

            waiting_ = true;
            lock.unlock();

            VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wi.flags = VK_SEMAPHORE_WAIT_ANY_BIT;
            wi.semaphoreCount = static_cast<std::uint32_t>(semaphores_.size());
            wi.pSemaphores = semaphores_.data();
            wi.pValues = values_.data();
            // A bounded slice, not UINT64_MAX. Under GPU paravirtualization (measured in Windows Sandbox on an
            // RTX 5060 Ti) this wait is a kernel wait the OS cannot interrupt: a process that exits while a wait
            // is pending (d3d12_queue_wait_timeout's _Exit, or quitting with a fence outstanding) never finishes
            // exiting, and TerminateProcess cannot end it either. A timeout returns here and the loop re-arms the
            // same wait; completions still wake it at once through the ANY wait.
            const VkResult res = vk_.vkWaitSemaphores(device_, &wi, kWaitSliceNs);
            const auto woke = std::chrono::steady_clock::now();  // PROJECTL6_FRAME_TIMES: fence_dispatch_delay

            lock.lock();
            waiting_ = false;
            ++epoch_;
            epoch_cv_.notify_all();

            if (res == VK_ERROR_DEVICE_LOST || device_lost_.load(std::memory_order_acquire)) {
                device_lost_.store(true, std::memory_order_release);
                std::vector<Entry> drained = std::move(pending_);
                pending_.clear();
                dispatch_outside_lock(lock, drained, signal_event_);
                return;
            }
            if (stop_) return;

            std::vector<Entry> ready;
            bool lost = false;
            std::size_t write = 0;
            for (std::size_t i = 0; i < pending_.size(); ++i) {
                std::uint64_t done = 0;
                const VkResult cr = vk_.vkGetSemaphoreCounterValue(device_, pending_[i].semaphore, &done);
                if (cr == VK_ERROR_DEVICE_LOST) {
                    lost = true;
                    for (std::size_t j = i; j < pending_.size(); ++j) ready.push_back(std::move(pending_[j]));
                    break;
                }
                if (cr == VK_SUCCESS && done >= pending_[i].value) {
                    ready.push_back(std::move(pending_[i]));
                } else {
                    if (write != i) pending_[write] = std::move(pending_[i]);
                    ++write;
                }
            }
            if (lost) {
                pending_.resize(write);
                for (Entry& e : pending_) ready.push_back(std::move(e));
                pending_.clear();
                device_lost_.store(true, std::memory_order_release);
                dispatch_outside_lock(lock, ready, signal_event_);
                return;
            }
            pending_.resize(write);
            report_stuck_locked();
            if (!ready.empty()) {
                dispatch_outside_lock(lock, ready, signal_event_, woke);
                if (stop_) return;
            }
        }
    }

    // A fence wait (SetEventOnCompletion with an event, a held CPU Signal, a multi-fence wait) still pending after
    // 10 s is reported once, with the fence's value now: a title that stops drawing behind such a wait (the world
    // load of 25.11 went silent for 22 s) shows which fence and value it waits for. Nothing is completed early: a
    // value the GPU has not reached may guard memory it still writes. At most 32 reports per process.
    void report_stuck_locked() {
        static std::atomic<unsigned> reports{0};
        if (reports.load(std::memory_order_relaxed) >= 32 || pending_.empty()) return;
        const auto now = std::chrono::steady_clock::now();
        for (Entry& e : pending_) {
            if (e.reported || now - e.since < std::chrono::seconds(10)) continue;
            e.reported = true;
            if (reports.fetch_add(1, std::memory_order_relaxed) >= 32) return;
            std::uint64_t done = 0;
            vk_.vkGetSemaphoreCounterValue(device_, e.semaphore, &done);
            std::fprintf(stderr,
                         "[rt] d3d12: STUCK fence wait: %lld s on semaphore %p for value %llu, now %llu (%s; %zu waits "
                         "pending)\n",
                         static_cast<long long>(std::chrono::duration_cast<std::chrono::seconds>(now - e.since).count()),
                         static_cast<void*>(e.semaphore), static_cast<unsigned long long>(e.value),
                         static_cast<unsigned long long>(done), e.callback ? "callback: held signal or multi-wait" : "event",
                         pending_.size());
        }
    }

    VkDevice device_;
    const VulkanDeviceFunctions& vk_;
    std::atomic<bool>& device_lost_;
    SignalEventFn signal_event_ = nullptr;
    VkSemaphore wakeup_sem_ = VK_NULL_HANDLE;
    std::uint64_t wakeup_val_ = 0;

    std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable epoch_cv_;
    std::vector<Entry> pending_;
    std::vector<std::shared_ptr<DispatchSlot>> dispatching_;  // ready-batch callbacks outside mutex_
    std::vector<VkSemaphore> semaphores_;
    std::vector<std::uint64_t> values_;
    std::uint64_t epoch_ = 0;
    bool waiting_ = false;
    bool stop_ = false;
    std::thread thread_;
};

} // namespace pl6
