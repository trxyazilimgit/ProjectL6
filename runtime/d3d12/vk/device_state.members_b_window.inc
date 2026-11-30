// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 4034-6235):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: struct DeviceState members (inside the class body): modules, buffers, the title address window and imports.
// Preceded by: d3d12/vk/device_state.members_a_core.inc.
    // PROJECTL6_PSO_CREATE_TRACE: everything of a compute create info the driver can see, as text, so two runs' lines
    // for the same journal key (or module) can be compared field by field. "pad" is the padding after sType (raw
    // bytes 4..7); the module is named by its shared-module key (the words' two hashes and count).
    std::string describe_compute_info(const VkComputePipelineCreateInfo& ci) {
        const auto fnv = [](const void* p, std::size_t n, std::uint64_t h) {
            for (std::size_t i = 0; i < n; ++i) h = (h ^ static_cast<const std::uint8_t*>(p)[i]) * 0x100000001b3ull;
            return h;
        };
        const auto pad = [](const void* p) {
            std::uint32_t v;
            std::memcpy(&v, static_cast<const std::uint8_t*>(p) + 4, 4);
            return v;
        };
        const auto chain = [](const void* next) {
            std::string s;
            for (auto* b = static_cast<const VkBaseInStructure*>(next); b; b = b->pNext) {
                char one[64];
                if (b->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO)
                    std::snprintf(one, sizeof one, "%s%d:%u", s.empty() ? "" : ",", int(b->sType),
                                  reinterpret_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(b)
                                      ->requiredSubgroupSize);
                else
                    std::snprintf(one, sizeof one, "%s%d", s.empty() ? "" : ",", int(b->sType));
                s += one;
            }
            return s.empty() ? std::string("-") : s;
        };
        const VkPipelineShaderStageCreateInfo& st = ci.stage;
        std::string spec = "-";
        if (const VkSpecializationInfo* sp = st.pSpecializationInfo) {
            char t[96];
            const std::uint64_t h = fnv(sp->pData, sp->dataSize,
                                        fnv(sp->pMapEntries, sizeof(VkSpecializationMapEntry) * sp->mapEntryCount,
                                            0xcbf29ce484222325ull));
            std::snprintf(t, sizeof t, "%u/%zu/%016llx", sp->mapEntryCount, sp->dataSize,
                          static_cast<unsigned long long>(h));
            spec = t;
        }
        std::string module = "unshared";
        {
            std::lock_guard lock(module_mutex);
            if (auto k = shared_module_keys.find(st.module); k != shared_module_keys.end()) {
                char t[80];
                std::snprintf(t, sizeof t, "%016llx:%016llx:%llu", static_cast<unsigned long long>(k->second[0]),
                              static_cast<unsigned long long>(k->second[1]),
                              static_cast<unsigned long long>(k->second[2]));
                module = t;
            }
        }
        char out[512];
        std::snprintf(out, sizeof out,
                      "info pad=%08x flags=%x pnext=%s base=%d/%d | stage pad=%08x flags=%x stage=%x pnext=%s "
                      "name=%s spec=%s module=%s",
                      pad(&ci), unsigned(ci.flags), chain(ci.pNext).c_str(), ci.basePipelineHandle ? 1 : 0,
                      ci.basePipelineIndex, pad(&st), unsigned(st.flags), unsigned(st.stage), chain(st.pNext).c_str(),
                      st.pName ? st.pName : "(null)", spec.c_str(), module.c_str());
        return out;
    }
    // The same line for the PSO store's (warm-up, --precompile) compute pipelines: hooks.create_compute.
    static inline std::atomic<DeviceState*> trace_owner{nullptr};
    static inline PFN_vkCreateComputePipelines trace_real_compute = nullptr;
    static VKAPI_ATTR VkResult VKAPI_CALL trace_compute_hook(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                             const VkComputePipelineCreateInfo* infos,
                                                             const VkAllocationCallbacks* allocator,
                                                             VkPipeline* pipelines) {
        // First a lookup-only call per pipeline (FAIL_ON_PIPELINE_COMPILE_REQUIRED): whether the cache serves it.
        std::vector<int> looked(count, 1);
        for (uint32_t i = 0; cache && i < count; ++i) {
            VkComputePipelineCreateInfo one = infos[i];
            one.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
            VkPipeline p = VK_NULL_HANDLE;
            looked[i] = int(trace_real_compute(device, cache, 1, &one, allocator, &p));
            if (p) if (DeviceState* self = trace_owner.load()) self->context->vk.vkDestroyPipeline(device, p, nullptr);
        }
        const VkResult r = trace_real_compute(device, cache, count, infos, allocator, pipelines);
        if (DeviceState* self = trace_owner.load(std::memory_order_acquire))
            for (uint32_t i = 0; i < count; ++i)
                std::fprintf(stderr, "[rt] pso-create-store: lookup=%d result=%d | %s\n", looked[i], int(r),
                             self->describe_compute_info(infos[i]).c_str());
        return r;
    }

    static constexpr VkDeviceSize kWindowBytes = VkDeviceSize(1) << 38;  // 256 GiB
    static constexpr VkDeviceSize kWindowPage = 64 * 1024;

    // A buffer with its own memory of a type with `want`, device-addressable; false when none could be made.
    bool make_buffer(VkDeviceSize bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags want, VkBuffer& buffer,
                     VkDeviceMemory& memory, const void* buffer_next = nullptr, const void* allocate_next = nullptr,
                     std::uint32_t allowed_types = ~0u) {
        auto& vk = context->vk;
        VkBufferCreateInfo create{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, buffer_next};
        create.size = bytes;
        create.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        share(create);
        if (vk.vkCreateBuffer(info.device, &create, nullptr, &buffer) != VK_SUCCESS) {
            buffer = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryRequirements requirements{};
        vk.vkGetBufferMemoryRequirements(info.device, buffer, &requirements);
        const std::uint32_t types = requirements.memoryTypeBits & allowed_types;
        memory = VK_NULL_HANDLE;
        for (std::uint32_t i = 0; i < this->memory.memoryTypeCount && !memory; ++i) {
            if (!(types & (1u << i)) || (this->memory.memoryTypes[i].propertyFlags & want) != want) continue;
            VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, allocate_next};
            flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
            allocate.allocationSize = std::max(bytes, requirements.size);
            allocate.memoryTypeIndex = i;
            if (vk.vkAllocateMemory(info.device, &allocate, nullptr, &memory) != VK_SUCCESS) memory = VK_NULL_HANDLE;
        }
        if (memory) live_allocations.fetch_add(1, std::memory_order_relaxed);
        if (!memory || vk.vkBindBufferMemory(info.device, buffer, memory, 0) != VK_SUCCESS) {
            if (memory) {
                vk.vkFreeMemory(info.device, memory, nullptr);
                live_allocations.fetch_sub(1, std::memory_order_relaxed);
            }
            vk.vkDestroyBuffer(info.device, buffer, nullptr);
            buffer = VK_NULL_HANDLE;
            memory = VK_NULL_HANDLE;
            return false;
        }
        return true;
    }

    // buffer_at's fallback: a vertex, index or other buffer address the title points at its own committed pages
    // without a resource (the UI's dynamic vertex ring is plain heap memory). The pages around it are imported into
    // the title address window (bind_title_range: in 2 MiB steps, inside the committed region that holds `va`) and
    // their import serves the draw. False when `va` is not committed or the import fails.
    // The import whose entry the page of `va` holds, or null. title_window.mutex held.
    TitleWindow::Import* window_import_at(std::uint64_t va, std::uint32_t* id = nullptr) {
        TitleWindow& w = title_window;
        if (w.owner.empty() || va < w.base || va - w.base >= w.size) return nullptr;
        const std::uint32_t at = w.owner[std::size_t((va - w.base) / kWindowPage)];
        if (!at) return nullptr;
        const auto it = w.imports.find(at);
        if (it == w.imports.end()) return nullptr;
        if (id) *id = at;
        return &it->second;
    }

    // Where `va` lands in the title address window: 0 outside it, 1 a page an import serves, 2 a page with no import
    // (its entry is the scratch page's, or zero).
    int window_page_state(std::uint64_t va) {
        // PROJECTL6_WINDOW_STATE_LOCKFREE (default on; =0 under title_window.mutex as before): the record-time table scans
        // ask this for every V# they find (PROJECTL6_TABLE_RETRY), and waited for the mutex while bind_title_range held it
        // for an import (run 260: lock_window_page_ms about 1000 per frame, all threads). The owner word is read
        // with one atomic load: the value the locked read would have returned had it taken the mutex at that moment
        // (owner words change only under the mutex, one store each); the caller acts on it after the unlock either way.
        static const bool lockfree = pl6_on("PROJECTL6_WINDOW_STATE_LOCKFREE");
        if (lockfree) {
            TitleWindow& w = title_window;
            if (!w.owner_ready.load(std::memory_order_acquire) || va < w.base || va - w.base >= w.size) return 0;
            return std::atomic_ref<std::uint32_t>(w.owner[std::size_t((va - w.base) / kWindowPage)])
                           .load(std::memory_order_acquire)
                       ? 1
                       : 2;
        }
        pl6::frame_times::lock_timed(title_window.mutex, pl6::frame_times::kLockWindowPage);  // PROJECTL6_FRAME_TIMES
        std::lock_guard lock(title_window.mutex, std::adopt_lock);
        TitleWindow& w = title_window;
        if (w.owner.empty() || va < w.base || va - w.base >= w.size) return 0;
        return w.owner[std::size_t((va - w.base) / kWindowPage)] ? 1 : 2;
    }

    // PROJECTL6_IMPORT_PUBLISH_AFTER_SUBMIT (default on; =0 the entries are written at once, as before): run 189 lost the
    // device reading 0x627000 into a live 80 MiB title-window import (#2794: committed, resident, current, the window
    // entry right) made 0.4 s before the stuck draw began, while slot 31 remapped and re-imported ranges. On WDDM the
    // GPU virtual-address mapping and pinning of a new allocation is paging work that the driver orders before LATER
    // submissions only; work already queued or running that reads a window entry published at once can reach the
    // new range before it is mapped. So a new import's entries are written only after a touch: a submission made
    // after the import (on a copy queue, else compute, else graphics) that copies 4 bytes from its first and last
    // page has completed.
    // Run 192 (c2ce39412) still lost the device: 0x240000 into import #2841, made 2.1 s before the report and bound
    // 85 ms before the stuck command buffer began, while its touches had stopped: in the last 11 s before the loss 4
    // touches timed out and 272 imports were published WITHOUT one (a touch that timed out blocked the next ones:
    // the touch queue is shared with the title's queues, whose submissions can wait on its fences). Now an entry is
    // never written before a touch that followed the import has completed:
    // - touches come from a ring of kTouchSlots command buffers on one timeline (a pending one no longer blocks the
    //   next); a new import waits for its own touch up to PROJECTL6_IMPORT_PUBLISH_WAIT_MS (default 50) and is published
    //   then;
    // - else it is DEFERRED: it owns its pages at once (lookups hand out its VkBuffer: a submission made after the
    //   import is ordered after its mapping), but the entries keep what they held (the scratch page, or the older
    //   import, which stays alive while any entry holds its delta: Import::ppages) until its touch completes
    //   (flush_unpublished_locked, from every lookup and import; a deferred import with no free touch slot gets its
    //   touch there). The import is not destroyed while its touch is pending (Import::touch_pending).
    // Lock order: title_window.mutex -> import_publish.mutex -> submit_mutex. Counted every 10 s.
    static constexpr unsigned kTouchSlots = 16;
    struct ImportPublish {
        std::mutex mutex;
        bool tried = false, ready = false;
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cb[kTouchSlots] = {};
        std::uint64_t slot_value[kTouchSlots] = {};  // the value the slot's last touch signals (0: never used)
        VkSemaphore timeline = VK_NULL_HANDLE;
        std::uint64_t signaled = 0;  // the last value a touch signals
        VkQueue queue = VK_NULL_HANDLE;
        VkBuffer dst = VK_NULL_HANDLE;
        VkDeviceMemory dst_memory = VK_NULL_HANDLE;
        std::uint64_t published = 0, untouched = 0, replaced = 0;
        std::uint64_t deferred = 0, deferred_done = 0, slots_full = 0, max_unpublished = 0;
        double total_ms = 0, max_ms = 0, replaced_ms = 0, deferred_ms = 0, deferred_max_ms = 0;
        std::uint64_t line_published = 0;
        ULONGLONG started = 0, line_at = 0;
        // Lookups (untracked_buffer_at) that named a page owned by an import not published yet: its table entry, which
        // the translated shaders read through, still holds the scratch page (`to_scratch`) or an older import of the
        // same pages (`to_older`). Under title_window.mutex; totals since the start.
        std::uint64_t to_scratch = 0, to_older = 0;
    } import_publish;
    // PROJECTL6_RESIDENT_HEAP: lookups (untracked_buffer_at) that handed out a twin instead of its import.
    std::atomic<std::uint64_t> resident_redirects{0};
    static bool import_publish_on() {
        static const bool on = pl6_on("PROJECTL6_IMPORT_PUBLISH_AFTER_SUBMIT");
        return on;
    }
    // PROJECTL6_IMPORT_PUBLISH_MODE (with PROJECTL6_IMPORT_PUBLISH_AFTER_SUBMIT): `touch` (default) as above; `drain`: no touch.
    // A new import's entries are written once every submission made before it (every D3D12 queue, compute and copy
    // included: the retire tickets of record_submit_locked) has completed. What the touch protected against is
    // work queued BEFORE the import reaching the new range through an entry written at once, ahead of the WDDM
    // paging operation that maps it (the driver orders that operation before LATER submissions only). Once all
    // earlier work has completed, only later submissions can read the entry, and those are ordered after the
    // mapping; with no later submission nothing reads it at all, so no marker submission is needed. Work recorded
    // before the import but submitted after it is a later submission (its ticket is taken at submit), as is held
    // work (queue_holds.h: no ticket until it is submitted). The touch only showed when the mapping was done; it
    // waited its turn on a graphics engine busy for seconds (runs 268/269: deferred 10 s mean, 43 s max), while the
    // drain waits for the work already queued at the import, nothing else. Bounded by the longest of that work.
    static bool import_publish_drain() {
        static const bool drain = [] {
            char v[16] = {};
            const bool on = pl6_env::GetA("PROJECTL6_IMPORT_PUBLISH_MODE", v, sizeof v) && !std::strcmp(v, "drain");
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_IMPORT_PUBLISH_MODE: %s\n",
                         on ? "drain (entries written once every submission made before the import has completed; "
                              "no touch)"
                            : "touch (entries written once a touch submitted after the import has completed)");
            return on;
        }();
        return drain;
    }
    static std::uint64_t import_publish_wait_ns() {
        static const std::uint64_t ns = [] {
            char v[16] = {};
            std::uint64_t ms = 50;
            if (pl6_env::GetA("PROJECTL6_IMPORT_PUBLISH_WAIT_MS", v, sizeof v)) ms = std::strtoull(v, nullptr, 10);
            return std::max<std::uint64_t>(ms, 1) * 1000000ull;
        }();
        return ns;
    }
    bool import_publish_init_locked() {  // import_publish.mutex held
        ImportPublish& p = import_publish;
        if (p.tried) return p.ready;
        p.tried = true;
        auto& vk = context->vk;
        std::uint32_t family = info.queue_family;
        if (!info.copy_queues.empty()) {
            p.queue = info.copy_queues.back();
            family = info.copy_family != UINT32_MAX ? info.copy_family : info.compute_family;
        } else if (!info.compute_queues.empty()) {
            p.queue = info.compute_queues.back();
            family = info.compute_family;
        } else if (!info.command_queues.empty()) {
            p.queue = info.command_queues.back();
        }
        VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool.queueFamilyIndex = family;
        VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = kTouchSlots;
        p.ready = p.queue && family != UINT32_MAX &&
                  vk.vkCreateCommandPool(info.device, &pool, nullptr, &p.pool) == VK_SUCCESS &&
                  (allocate.commandPool = p.pool, vk.vkAllocateCommandBuffers(info.device, &allocate, p.cb) == VK_SUCCESS) &&
                  vk.vkCreateSemaphore(info.device, &semaphore, nullptr, &p.timeline) == VK_SUCCESS &&
                  make_buffer(256, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0, p.dst, p.dst_memory);
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_IMPORT_PUBLISH_AFTER_SUBMIT: %s (touch queue family %u, %u touch slots, "
                     "wait up to %llu ms, then the entries are deferred until the touch completes)\n",
                     p.ready ? "on" : "OFF: no queue, pool, semaphore or buffer for the touch", family, kTouchSlots,
                     static_cast<unsigned long long>(import_publish_wait_ns() / 1000000ull));
        return p.ready;
    }
    // The touch timeline's completed value (0 when unknown). import_publish.mutex held.
    std::uint64_t touch_completed_locked() {
        ImportPublish& p = import_publish;
        std::uint64_t value = 0;
        if (!p.timeline || context->vk.vkGetSemaphoreCounterValue(info.device, p.timeline, &value) != VK_SUCCESS)
            return 0;
        return value;
    }
    // Submits one touch reading 4 bytes at the first and last page of each buffer: its timeline value, or 0 when
    // none could be submitted (no free slot, or a failure). import_publish.mutex held.
    std::uint64_t submit_touch_locked(std::span<const std::pair<VkBuffer, std::uint64_t>> buffers) {
        ImportPublish& p = import_publish;
        auto& vk = context->vk;
        if (!import_publish_init_locked() || buffers.empty() || context->is_device_lost()) return 0;
        const std::uint64_t completed = touch_completed_locked();
        unsigned slot = kTouchSlots;
        for (unsigned i = 0; i < kTouchSlots && slot == kTouchSlots; ++i)
            if (p.slot_value[i] <= completed) slot = i;
        if (slot == kTouchSlots) {
            ++p.slots_full;
            return 0;
        }
        VkCommandBuffer cb = p.cb[slot];
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vk.vkResetCommandBuffer(cb, 0) != VK_SUCCESS || vk.vkBeginCommandBuffer(cb, &begin) != VK_SUCCESS) return 0;
        unsigned recorded = 0;
        for (const auto& [buffer, bytes] : buffers) {
            if (!buffer || bytes < 4) continue;
            const VkDeviceSize to = VkDeviceSize(8 * (recorded % 32));  // 256-byte destination
            const VkBufferCopy regions[2] = {{0, to, 4}, {(bytes - 4) & ~VkDeviceSize(3), to + 4, 4}};
            vk.vkCmdCopyBuffer(cb, buffer, p.dst, bytes >= 8 ? 2u : 1u, regions);
            ++recorded;
        }
        if (vk.vkEndCommandBuffer(cb) != VK_SUCCESS || !recorded) return 0;
        const std::uint64_t signal = p.signaled + 1;
        VkTimelineSemaphoreSubmitInfo values{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        values.signalSemaphoreValueCount = 1;
        values.pSignalSemaphoreValues = &signal;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, &values};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cb;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &p.timeline;
        VkResult result = VK_SUCCESS;
        {
            std::lock_guard submit_lock(context->submit_mutex());
            result = vk.vkQueueSubmit(p.queue, 1, &submit, VK_NULL_HANDLE);
        }
        if (result != VK_SUCCESS) return 0;
        p.signaled = signal;
        p.slot_value[slot] = signal;
        return signal;
    }
    // The touch of a new import (see above), waited for up to PROJECTL6_IMPORT_PUBLISH_WAIT_MS: true when it completed;
    // `value` is its timeline value (0: none submitted). title_window.mutex held.
    bool touch_import(VkBuffer buffer, std::uint64_t bytes, double& ms, std::uint64_t& value) {
        ImportPublish& p = import_publish;
        ms = 0;
        value = 0;
        std::lock_guard lock(p.mutex);
        const auto from = std::chrono::steady_clock::now();
        const std::pair<VkBuffer, std::uint64_t> one[1] = {{buffer, bytes}};
        value = submit_touch_locked(one);
        if (!value) return false;
        VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wait.semaphoreCount = 1;
        wait.pSemaphores = &p.timeline;
        wait.pValues = &value;
        const VkResult result = context->vk.vkWaitSemaphores(info.device, &wait, import_publish_wait_ns());
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        return result == VK_SUCCESS;
    }
    void note_import_publish(bool touched, bool deferred, double ms, bool replaced) {
        ImportPublish& p = import_publish;
        std::lock_guard lock(p.mutex);
        const ULONGLONG now = GetTickCount64();
        if (!p.started) p.started = now;
        ++p.published;
        if (deferred) ++p.deferred;
        else if (!touched) ++p.untouched;
        p.max_unpublished = std::max<std::uint64_t>(p.max_unpublished, title_window.unpublished.size());
        p.total_ms += ms;
        p.max_ms = std::max(p.max_ms, ms);
        if (replaced) {
            ++p.replaced;
            p.replaced_ms += ms;
        }
        if (now - p.line_at < 10000 || p.published == p.line_published) return;
        p.line_at = now;
        p.line_published = p.published;
        // What waits now: imports, 64 KiB pages and the oldest one's age.
        std::uint64_t waiting_pages = 0;
        double oldest_ms = 0;
        for (const auto& u : title_window.unpublished)
            if (const auto it = title_window.imports.find(u.id); it != title_window.imports.end())
                waiting_pages += (it->second.hi - it->second.lo + kWindowPage - 1) / kWindowPage;
        if (!title_window.unpublished.empty())
            oldest_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                  title_window.unpublished.front().since)
                            .count();
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_IMPORT_PUBLISH over %.1f s: %llu imports, touched in %.2f ms mean / "
                     "%.2f max; %llu re-imports kept the older mapping for %.2f ms mean; %llu DEFERRED past the wait "
                     "(%llu published after their touch, %.1f ms mean / %.1f max after the import; %zu waiting now, "
                     "%llu at most; touch slots full %llu times); %llu published without a touch (no touch queue or "
                     "device lost); unpublished now %llu pages (oldest %.0f ms); lookups that named a page whose table "
                     "entry was still the scratch page %llu, an older import %llu (the shaders' table path reads that "
                     "meanwhile)\n",
                     double(now - p.started) / 1000.0, static_cast<unsigned long long>(p.published),
                     p.published ? p.total_ms / double(p.published) : 0.0, p.max_ms,
                     static_cast<unsigned long long>(p.replaced), p.replaced ? p.replaced_ms / double(p.replaced) : 0.0,
                     static_cast<unsigned long long>(p.deferred), static_cast<unsigned long long>(p.deferred_done),
                     p.deferred_done ? p.deferred_ms / double(p.deferred_done) : 0.0, p.deferred_max_ms,
                     title_window.unpublished.size(), static_cast<unsigned long long>(p.max_unpublished),
                     static_cast<unsigned long long>(p.slots_full), static_cast<unsigned long long>(p.untouched),
                     static_cast<unsigned long long>(waiting_pages), oldest_ms,
                     static_cast<unsigned long long>(p.to_scratch), static_cast<unsigned long long>(p.to_older));
    }

    // Writes page i's entry: the delta of import `id` (0: the scratch page), keeping `published` and the imports'
    // ppages; an import whose last published entry this was is added to `freed` (the caller releases it, if
    // unused). title_window.mutex held.
    void set_entry_locked(std::size_t i, std::uint64_t page, std::uint32_t id, std::vector<std::uint32_t>& freed) {
        TitleWindow& w = title_window;
        std::uint64_t entry = w.scratch_address ? w.scratch_address - page : 0;
        if (id) {
            const auto it = w.imports.find(id);
            if (it == w.imports.end()) {
                id = 0;
            } else {
                // PROJECTL6_RESIDENT_HEAP: a resident import publishes its twin.
                entry = (it->second.twin ? it->second.twin_device : it->second.device) - it->second.lo;
                ++it->second.ppages;
                if (i < w.span_first || i + 1 > w.span_end) {
                    w.span_first = std::min<std::uint64_t>(w.span_first, i);
                    w.span_end = std::max<std::uint64_t>(w.span_end, i + 1);
                    if (volatile std::uint64_t* out = w.span_out.load(std::memory_order_acquire)) {
                        out[0] = w.span_first;
                        out[1] = w.span_end;
                    }
                }
            }
        }
        if (!w.published.empty()) {
            if (const std::uint32_t was = w.published[i]; was) {
                const auto it = w.imports.find(was);
                if (it != w.imports.end() && it->second.ppages && --it->second.ppages == 0) freed.push_back(was);
            }
            w.published[i] = id;
        }
        if (!w.ro_slot.empty()) {  // PROJECTL6_VRAM_RO_MIRROR: a new entry for a mirrored page ends its redirect
            const auto it = w.ro_slot.find(std::uint32_t(i));
            if (it != w.ro_slot.end()) {
                w.ro_dropped.push_back(it->second);
                w.ro_slot.erase(it);
            }
        }
        // PROJECTL6_VRAM_MIRROR_COMPUTE: the title gets the copy's bytes now (page_unmap_hook runs before the unmap or
        // remap, so they reach the physical page), then the new entry replaces the redirect.
        if (!w.ro_guard.empty()) ro_guard_drop_locked(i, pl6::heap_track::Tracker::kCauseDrop);
        w.entries[i] = entry;
    }

    // PROJECTL6_VRAM_MIRROR_COMPUTE: page i (guarded, redirected to pool slot) goes back to the title now: its bytes to the
    // title (Tracker::resolve_block; nothing when a fault resolved it already), its entry to the import that owns the
    // page now (recomputed, never a saved one: a released import's device address cannot come back), and the slot
    // waits for the retire ticket of what was submitted so far (in-flight work still writes the copy; the mirror's
    // sync merges those writes after it). title_window.mutex held.
    void ro_guard_drop_locked(std::size_t i, std::uint8_t cause) {
        TitleWindow& w = title_window;
        const auto it = w.ro_guard.find(std::uint32_t(i));
        if (it == w.ro_guard.end()) return;
        const std::uint64_t va = w.base + std::uint64_t(i) * kWindowPage;
        if (it->second.track) it->second.track->resolve_block(std::uintptr_t(va), cause);
        std::uint64_t entry = w.scratch_address ? w.scratch_address - va : 0;
        const std::uint32_t id = w.published.empty() ? (i < w.owner.size() ? w.owner[i] : 0) : w.published[i];
        if (id) {
            const auto imp = w.imports.find(id);
            if (imp != w.imports.end()) entry = imp->second.device - imp->second.lo;
        }
        w.entries[i] = entry;
        w.ro_guard_returned.push_back({it->second.slot, va, context->submitted_retire_ticket(), cause});
        w.ro_guard.erase(it);
    }
    // ro_guard_drop_locked for every guarded page in [va, end) (a VkBuffer access of the import there: its bytes
    // must be the title's from this submission on). title_window.mutex held.
    void ro_guard_drop_range_locked(std::uint64_t va, std::uint64_t end) {
        TitleWindow& w = title_window;
        if (w.ro_guard.empty() || end <= w.ro_guard_lo || va >= w.ro_guard_hi + kWindowPage || va < w.base) return;
        const std::uint64_t lo = std::max(va, w.ro_guard_lo) & ~(kWindowPage - 1);
        const std::uint64_t hi = std::min(end, w.ro_guard_hi + kWindowPage);
        std::vector<std::uint32_t> hit;  // allocates only when a guarded page is hit
        if ((hi - lo) / kWindowPage <= w.ro_guard.size()) {
            for (std::uint64_t p = lo; p < hi; p += kWindowPage)
                if (w.ro_guard.count(std::uint32_t((p - w.base) / kWindowPage)))
                    hit.push_back(std::uint32_t((p - w.base) / kWindowPage));
        } else {
            for (const auto& [i, g] : w.ro_guard) {
                const std::uint64_t p = w.base + std::uint64_t(i) * kWindowPage;
                if (p + kWindowPage > va && p < end) hit.push_back(i);
            }
        }
        if (hit.empty()) return;
        ro_guard_drain_locked();
        for (const std::uint32_t i : hit) ro_guard_drop_locked(i, pl6::heap_track::Tracker::kCauseDrop);
    }
    // PROJECTL6_VRAM_MIRROR_EXACT_RETURN=1: before guarded pages go back to their import while the GPU is busy, every
    // submission so far finishes (at most 250 ms). Work already submitted may write the VRAM copy through the window
    // and later work may read the page through the import: without the wait a later submission could read the
    // import before those writes reach the title (the merge after the retire ticket comes too late for it). After
    // the wait the resolve sees the copy's final bytes. title_window.mutex held (touch_import waits under it too).
    struct GuardDrain {
        std::atomic<std::uint64_t> drains{0}, timeouts{0}, idle{0}, ticks{0};
    };
    static GuardDrain& guard_drain_stats() {
        static GuardDrain s;
        return s;
    }
    void ro_guard_drain_locked() {
        static const bool on = [] {
            char v[4] = {};
            return pl6_env::GetA("PROJECTL6_VRAM_MIRROR_EXACT_RETURN", v, sizeof v) && v[0] == '1';
        }();
        if (!on) return;
        GuardDrain& s = guard_drain_stats();
        const std::uint64_t t = context->submitted_retire_ticket();
        if (context->completed_retire_ticket() >= t) {
            s.idle.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        LARGE_INTEGER q0{}, q1{};
        QueryPerformanceCounter(&q0);
        const bool ok = context->wait_retire_ticket_for(t, 250ull * 1000 * 1000);
        QueryPerformanceCounter(&q1);
        s.drains.fetch_add(1, std::memory_order_relaxed);
        if (!ok) s.timeouts.fetch_add(1, std::memory_order_relaxed);
        s.ticks.fetch_add(std::uint64_t(q1.QuadPart - q0.QuadPart), std::memory_order_relaxed);
    }
    // Writes the entries of every page `id` owns. title_window.mutex held.
    void publish_import_locked(std::uint32_t id, std::vector<std::uint32_t>& freed) {
        TitleWindow& w = title_window;
        const auto it = w.imports.find(id);
        if (it == w.imports.end()) return;
        const std::uint64_t lo = it->second.lo, hi = it->second.hi;
        for (std::uint64_t page = lo; page < hi; page += kWindowPage) {
            const std::size_t i = std::size_t((page - w.base) / kWindowPage);
            if (w.owner[i] == id) set_entry_locked(i, page, id, freed);
        }
    }
    // The deferred imports whose touch completed are published; those without a touch get one. Cheap when none
    // waits. title_window.mutex held.
    void flush_unpublished_locked() {
        TitleWindow& w = title_window;
        if (w.unpublished.empty()) return;
        ImportPublish& p = import_publish;
        std::vector<std::uint32_t> freed;
        {
            std::lock_guard lock(p.mutex);
            const bool lost = context->is_device_lost();
            // One touch for every deferred import that has none yet (up to 32 buffers in it).
            const bool drain = import_publish_drain();
            std::vector<std::pair<VkBuffer, std::uint64_t>> want;
            for (const auto& u : w.unpublished)
                if (!u.need && want.size() < 32 && !drain)
                    if (const auto it = w.imports.find(u.id); it != w.imports.end())
                        want.emplace_back(it->second.buffer, it->second.hi - it->second.lo);
            if (!want.empty() && !lost)
                if (const std::uint64_t value = submit_touch_locked(want)) {
                    unsigned given = 0;
                    for (auto& u : w.unpublished)
                        if (!u.need && given < want.size())
                            if (const auto it = w.imports.find(u.id); it != w.imports.end()) {
                                u.need = value;
                                it->second.touch_pending = true;
                                ++given;
                            }
                }
            const std::uint64_t completed = touch_completed_locked();
            // PROJECTL6_IMPORT_PUBLISH_MODE=drain: the retire ticket every queue has completed (0 when unknown).
            const std::uint64_t retired = drain ? context->completed_retire_ticket() : 0;
            const auto now = std::chrono::steady_clock::now();
            for (auto u = w.unpublished.begin(); u != w.unpublished.end();) {
                const auto it = w.imports.find(u->id);
                if (it == w.imports.end()) {  // released meanwhile (it had no pending touch)
                    u = w.unpublished.erase(u);
                    continue;
                }
                const bool done = drain ? (!u->drain || (retired && retired >= u->drain)) : (u->need && completed >= u->need);
                if (!lost && !done) {
                    ++u;
                    continue;
                }
                it->second.touch_pending = false;
                if (!lost) {
                    publish_import_locked(u->id, freed);
                    const double ms = std::chrono::duration<double, std::milli>(now - u->since).count();
                    ++p.deferred_done;
                    p.deferred_ms += ms;
                    p.deferred_max_ms = std::max(p.deferred_max_ms, ms);
                }
                freed.push_back(u->id);  // dropped while it waited: released now
                u = w.unpublished.erase(u);
            }
        }
        w.unpublished_count.store(w.unpublished.size(), std::memory_order_relaxed);
        for (const std::uint32_t id : freed) window_release_if_unused(id);
    }

    // Registers an import of [lo, hi) and points every page of it at it. title_window.mutex held.
    std::uint32_t window_add(std::uint64_t lo, std::uint64_t hi, VkBuffer buffer, VkDeviceMemory memory) {
        TitleWindow& w = title_window;
        flush_unpublished_locked();
        const std::uint32_t id = w.next_id++;
        TitleWindow::Import& imp = w.imports[id];
        imp.lo = lo;
        imp.hi = hi;
        imp.buffer = buffer;
        imp.memory = memory;
        imp.last_use = GetTickCount64();
        imp.created = imp.last_use;
        w.by_start.emplace(lo, id);
        w.longest = std::max(w.longest, hi - lo);
        w.imported_bytes += hi - lo;
        imp.device = device_address(buffer);
        // PROJECTL6_IMPORT_PUBLISH_AFTER_SUBMIT: the entries are written only once a touch submitted after the import has
        // completed (the older mapping, scratch or an older import, stays published until then).
        bool publish_now = true;
        if (import_publish_on()) {
            bool replaced = false;
            for (std::uint64_t page = lo; page < hi && !replaced; page += kWindowPage)
                replaced = w.owner[std::size_t((page - w.base) / kWindowPage)] != 0;
            double ms = 0;
            std::uint64_t value = 0, ticket = 0;
            bool touched = false, ready = false;
            if (import_publish_drain()) {
                // The latest submission made so far: the import (its memory and buffer) exists already.
                ticket = context->submitted_retire_ticket();
                const std::uint64_t retired = context->completed_retire_ticket();
                touched = !ticket || (retired && retired >= ticket);  // nothing queued before it still runs
                ready = true;
            } else {
                touched = touch_import(buffer, hi - lo, ms, value);
                std::lock_guard lock(import_publish.mutex);
                ready = import_publish.ready;
            }
            // Deferred unless it completed, or no touch can ever run (no queue: the old behaviour).
            const bool deferred = !touched && ready && !context->is_device_lost();
            if (deferred) {
                publish_now = false;
                imp.touch_pending = value != 0;
                w.unpublished.push_back({id, value, std::chrono::steady_clock::now(), ticket});
                w.unpublished_count.store(w.unpublished.size(), std::memory_order_relaxed);
            }
            note_import_publish(touched, deferred, ms, replaced);
        }
        std::vector<std::uint32_t> emptied;
        for (std::uint64_t page = lo; page < hi; page += kWindowPage) {
            const std::size_t i = std::size_t((page - w.base) / kWindowPage);
            if (const std::uint32_t old = w.owner[i]; old && old != id) {
                auto it = w.imports.find(old);
                if (it != w.imports.end() && --it->second.pages == 0) emptied.push_back(old);
            }
            std::atomic_ref<std::uint32_t>(w.owner[i]).store(id, std::memory_order_release);  // see owner_ready
            if (publish_now) set_entry_locked(i, page, id, emptied);
            ++imp.pages;
        }
        for (const std::uint32_t old : emptied) window_release_if_unused(old);
        return id;
    }

    // PROJECTL6_WINDOW_IMPORT_LRU (default on; =0 off): when an import fails (the driver's host-import budget: run
    // 105 failed from ~3.4 GiB pinned on, VK_ERROR_OUT_OF_DEVICE_MEMORY, and the pages then read the scratch page:
    // bvh/LoadTriangles at 0x4606c90080 built from zeros), the imports no lookup named for 10 s and no resource
    // holds are dropped, oldest first, until `want` bytes are free, and the import is tried again. A dropped page
    // reads the scratch page until it is named and imported again; a list recorded more than 10 s before it runs
    // could still name a dropped buffer (as with invalidate_window_pages). title_window.mutex held.
    std::uint64_t evict_cold_imports(std::uint64_t want, std::uint64_t keep_lo, std::uint64_t keep_hi) {
        static const bool on = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_WINDOW_IMPORT_LRU", v, sizeof v) && v[0] == '0');
        }();
        TitleWindow& w = title_window;
        if (!on || w.owner.empty()) return 0;
        const ULONGLONG now = GetTickCount64();
        std::vector<std::pair<ULONGLONG, std::uint32_t>> cold;
        for (const auto& [id, imp] : w.imports)
            if (!imp.users && now - imp.last_use >= 10000 && (imp.hi <= keep_lo || imp.lo >= keep_hi))
                cold.emplace_back(imp.last_use, id);
        std::sort(cold.begin(), cold.end());
        std::uint64_t freed = 0;
        unsigned dropped = 0;
        std::vector<std::uint32_t> unpublished_freed;  // imports whose last published entry went (set_entry_locked)
        for (const auto& [when, id] : cold) {
            if (freed >= want) break;
            auto it = w.imports.find(id);
            if (it == w.imports.end()) continue;
            TitleWindow::Import& imp = it->second;
            freed += imp.hi - imp.lo;
            for (std::uint64_t page = imp.lo; page < imp.hi; page += kWindowPage) {
                const std::size_t i = std::size_t((page - w.base) / kWindowPage);
                if (w.owner[i] != id) continue;
                std::atomic_ref<std::uint32_t>(w.owner[i]).store(0, std::memory_order_release);  // see owner_ready
                set_entry_locked(i, page, 0, unpublished_freed);
            }
            imp.pages = 0;
            ++dropped;
            window_release_if_unused(id);
        }
        for (const std::uint32_t old : unpublished_freed) window_release_if_unused(old);
        if (dropped) {
            w.failed.clear();
            static std::atomic<unsigned> shown{0};
            const unsigned n = shown.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 16 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: title address window: import budget: %u cold imports dropped "
                             "(%.1f MiB, unused for 10 s or more) for one that failed (#%u, PROJECTL6_WINDOW_IMPORT_LRU); "
                             "%zu live, %llu MiB\n", dropped, freed / 1048576.0, n, w.imports.size(),
                             static_cast<unsigned long long>(w.imported_bytes >> 20));
        }
        return freed;
    }

    // Destroys an import (after the GPU is past it) when no page and no resource uses it. title_window.mutex held.
    void window_release_if_unused(std::uint32_t id) {
        TitleWindow& w = title_window;
        auto it = w.imports.find(id);
        // PROJECTL6_IMPORT_PUBLISH_AFTER_SUBMIT: nor while an entry holds its delta or a touch that reads it is pending.
        if (it == w.imports.end() || it->second.pages || it->second.users || it->second.ppages ||
            it->second.touch_pending)
            return;
        const TitleWindow::Import imp = it->second;
        w.imports.erase(it);
        if (imp.twin) w.resident_gone.push_back(id);  // PROJECTL6_RESIDENT_HEAP: its twin goes at the next resident_sync
        for (auto [b, e] = w.by_start.equal_range(imp.lo); b != e; ++b)
            if (b->second == id) {
                w.by_start.erase(b);
                break;
            }
        w.imported_bytes -= imp.hi - imp.lo;
        w.released_ring[w.released_next++ % std::size(w.released_ring)] = {imp.lo, imp.hi, imp.device, GetTickCount64()};
        ++w.released;
        // PROJECTL6_WINDOW_KEEP_RELEASED=1 (diagnostic): never destroy a released import, so a GPU read through a
        // device address taken from it before the drop still lands in its memory (leaks; a test of whether a
        // device fault is a use after free of a dropped import).
        static const bool keep = [] {
            const char* v = pl6_env::getenv("PROJECTL6_WINDOW_KEEP_RELEASED");
            const bool on = v && *v && *v != '0';
            if (on) std::fprintf(stderr, "[rt] d3d12: PROJECTL6_WINDOW_KEEP_RELEASED: released title-window imports are "
                                         "kept alive (never destroyed)\n");
            return on;
        }();
        if (!keep) {
            // PROJECTL6_BUFFER_LIFETIME / PROJECTL6_DESTROY_ALL_QUEUES: after every queue is past it and after every
            // ExecuteCommandLists that was resolving buffers when it was dropped (this runs under the window lock
            // only, so a prepare may just have been handed this import by untracked_buffer_at). No grace: its pages
            // read the scratch page through the table from now on, and no title VA names its device range.
            pl6::VulkanContext::GpuBufferRelease r;
            r.kind = "title-window import";
            r.buffer = imp.buffer;
            r.memory = imp.memory;
            r.va = imp.lo;
            r.device = imp.device;
            r.bytes = imp.hi - imp.lo;
            context->release_gpu_buffer(r);
        }
        live_allocations.fetch_sub(1, std::memory_order_relaxed);
    }

    // A window-slice resource keeps its import alive (create_window_buffer / ~Resource).
    void window_hold(std::uint32_t id) {
        std::lock_guard lock(title_window.mutex);
        if (auto it = title_window.imports.find(id); it != title_window.imports.end()) ++it->second.users;
    }
    void window_unhold(std::uint32_t id) {
        std::lock_guard lock(title_window.mutex);
        auto it = title_window.imports.find(id);
        if (it == title_window.imports.end() || !it->second.users) return;
        --it->second.users;
        window_release_if_unused(id);
    }

    // PROJECTL6_HOST_BUFFER_KEEP (default on; =0 off): imports of title pages that slot-133 buffers made for themselves
    // (create_host_buffer), kept after their resource went (~Resource), by the first title page. They go when the
    // title unmaps or remaps those pages (release_kept_imports, from invalidate_window_pages) or, past 4096 kept,
    // oldest first; then after the GPU is past them (defer_destroy). A leaf lock.
    struct KeptImport {
        std::uint64_t lo = 0, hi = 0;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::uint64_t order = 0;
        std::uint64_t device = 0;  // the device address of `lo` (0: unknown)
    };
    std::mutex kept_mutex;
    std::multimap<std::uint64_t, KeptImport> kept_imports;
    std::uint64_t kept_longest = 0, kept_order = 0, kept_total = 0, kept_released = 0;
    void release_kept_import(const KeptImport& k) {  // PROJECTL6_BUFFER_LIFETIME: after every queue is past it
        pl6::VulkanContext::GpuBufferRelease r;
        r.kind = "kept slot-133 host import";
        r.buffer = k.buffer;
        r.memory = k.memory;
        r.va = k.lo;
        r.device = k.device;
        r.bytes = k.hi - k.lo;
        context->release_gpu_buffer(r);
    }
    bool keep_host_import(std::uint64_t lo, std::uint64_t hi, VkBuffer buffer, VkDeviceMemory memory,
                          std::uint64_t device = 0) {
        static const bool on = pl6_on("PROJECTL6_HOST_BUFFER_KEEP");
        if (!on || hi <= lo || !buffer || !memory) return false;
        // Pages the title already unmapped: nothing of the title's can name them any more, so the import goes now.
        MEMORY_BASIC_INFORMATION q{};
        if (!VirtualQuery(reinterpret_cast<const void*>(lo), &q, sizeof q) || q.State != MEM_COMMIT) return false;
        std::vector<KeptImport> out;
        std::uint64_t total = 0, held = 0;
        {
            std::lock_guard lock(kept_mutex);
            kept_imports.emplace(lo, KeptImport{lo, hi, buffer, memory, kept_order++, device});
            kept_longest = std::max(kept_longest, hi - lo);
            total = ++kept_total;
            while (kept_imports.size() > 4096) {  // the oldest goes
                auto oldest = kept_imports.begin();
                for (auto it = kept_imports.begin(); it != kept_imports.end(); ++it)
                    if (it->second.order < oldest->second.order) oldest = it;
                out.push_back(oldest->second);
                kept_imports.erase(oldest);
            }
            held = kept_imports.size();
        }
        for (const KeptImport& k : out) release_kept_import(k);
        if ((total & (total - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_HOST_BUFFER_KEEP: %llu slot-133 buffer imports of title pages kept past "
                                 "their resource (until the title unmaps the pages; %llu held now, last 0x%llx + 0x%llx; "
                                 "PROJECTL6_HOST_BUFFER_KEEP=0 off)\n",
                         static_cast<unsigned long long>(total), static_cast<unsigned long long>(held),
                         static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi - lo));
        return true;
    }
    // The title unmapped or remapped [va, va + bytes): the kept imports over those pages go (after the GPU).
    void release_kept_imports(std::uint64_t va, std::uint64_t bytes) {
        if (!bytes) return;
        std::vector<KeptImport> out;
        std::uint64_t released = 0;
        {
            std::lock_guard lock(kept_mutex);
            if (kept_imports.empty()) return;
            const std::uint64_t end = va + bytes;
            const std::uint64_t from = va > kept_longest ? va - kept_longest : 0;
            for (auto it = kept_imports.lower_bound(from); it != kept_imports.end() && it->first < end;) {
                if (it->second.hi > va) {
                    out.push_back(it->second);
                    it = kept_imports.erase(it);
                } else {
                    ++it;
                }
            }
            kept_released += out.size();
            released = kept_released;
        }
        for (const KeptImport& k : out) release_kept_import(k);
        if (!out.empty() && (released & (released - 1)) < out.size())
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_HOST_BUFFER_KEEP: %llu kept imports released so far (their title "
                                 "pages were unmapped or remapped)\n", static_cast<unsigned long long>(released));
    }

    // The title unmapped [va, va + bytes) or mapped other physical pages there (xmem's page_unmap_hook): every import
    // over those pages pins what was there before, so each is dropped: its pages read the scratch page again and
    // are imported anew when named.
    void invalidate_window_pages(std::uint64_t va, std::uint64_t bytes) {
        linger_range_ended(va, bytes, false);  // PROJECTL6_TEXTURE_LINGER: textures kept over those pages go
        release_kept_imports(va, bytes);
        forget_table_pages(va, bytes);
        std::lock_guard lock(title_window.mutex);
        TitleWindow& w = title_window;
        if (w.owner.empty() || !bytes) return;
        const std::uint64_t end = va + bytes;
        const std::uint64_t from = va > w.longest ? va - w.longest : 0;
        std::vector<std::uint32_t> hit;
        for (auto it = w.by_start.lower_bound(from); it != w.by_start.end() && it->first < end; ++it) {
            const auto imp = w.imports.find(it->second);
            if (imp != w.imports.end() && imp->second.hi > va) hit.push_back(it->second);
        }
        std::vector<std::uint32_t> unpublished_freed;  // imports whose last published entry went (set_entry_locked)
        const ULONGLONG now = GetTickCount64();
        for (const std::uint32_t id : hit) {
            auto it = w.imports.find(id);
            if (it == w.imports.end()) continue;
            TitleWindow::Import& imp = it->second;
            // PROJECTL6_SLOT31_REIMPORT: the pages of a dropped import that a draw or dispatch used in the last 10 s are
            // wanted again: lists recorded with them named run after the remap, and the import's pages beside the
            // remapped ones still hold the same data. They are imported at the next slot-31 call
            // (import_pending_pages; not here, under xmem's lock); before, they read the scratch page until a new
            // scan named them.
            const bool reimport = pl6_slot31_reimport() && now - imp.last_use < 10000 && w.pending.size() < 65536;
            for (std::uint64_t page = imp.lo; page < imp.hi; page += kWindowPage) {
                const std::size_t i = std::size_t((page - w.base) / kWindowPage);
                if (w.owner[i] != id) continue;
                std::atomic_ref<std::uint32_t>(w.owner[i]).store(0, std::memory_order_release);  // see owner_ready
                set_entry_locked(i, page, 0, unpublished_freed);
                if (reimport)
                    w.pending.emplace(page, TitleWindow::Pending{page + kWindowPage,
                                                                 page >= va && page < end
                                                                     ? "an import a remap dropped (a remapped page)"
                                                                     : "an import a remap dropped (a page beside it)",
                                                                 now});
            }
            imp.pages = 0;
            ++w.dropped;
            // Not served again: a lookup goes by the page owner, which is no longer this import.
            window_release_if_unused(id);
        }
        for (const std::uint32_t old : unpublished_freed) window_release_if_unused(old);
        if (!hit.empty()) {
            w.failed.clear();  // what failed before may import now
            const std::uint64_t n = w.dropped;
            if ((n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: title address window: %llu imports dropped for pages the title "
                                     "mapped again, %llu destroyed; %zu live, %llu MiB\n",
                             static_cast<unsigned long long>(n), static_cast<unsigned long long>(w.released),
                             w.imports.size(), static_cast<unsigned long long>(w.imported_bytes >> 20));
        }
    }

    bool untracked_buffer_at(std::uint64_t va, std::uint64_t& size, VkBuffer& buffer, VkDeviceSize& offset,
                             std::uint32_t* import_id = nullptr) {
        // Fast path: an address inside a range imported earlier needs no VirtualQuery. The query is a system call
        // walking the process's whole address map, and the replay asks for every buffer of every draw: profiled,
        // it was ~30% of the process's busy time and most of the submit thread's (ExecuteCommandLists ~110 ms).
        {
            std::lock_guard lock(title_window.mutex);
            // PROJECTL6_IMPORT_PUBLISH_AFTER_SUBMIT: deferred imports whose touch completed are published.
            if (title_window.unpublished_count.load(std::memory_order_relaxed)) flush_unpublished_locked();
            const std::uint64_t want_end = va + std::max<std::uint64_t>(size, 1);
            // O(1): the import in the page table entry of `va` (it used to be a scan of every import per buffer).
            std::uint32_t id = 0;
            if (const TitleWindow::Import* imp = window_import_at(va, &id); imp && want_end <= imp->hi) {
                if (pl6::mem_stats::on()) pl6::mem_stats::Stats::get().note_gpu_use(va);
                ++const_cast<TitleWindow::Import*>(imp)->hits;
                const_cast<TitleWindow::Import*>(imp)->last_use = GetTickCount64();
                if (!title_window.published.empty()) {
                    // PROJECTL6_IMPORT_PUBLISH_AFTER_SUBMIT: the lookup gets the new import, the shaders' table path not yet.
                    const std::uint32_t entry = title_window.published[std::size_t((va - title_window.base) / kWindowPage)];
                    if (entry != id) ++(entry ? import_publish.to_older : import_publish.to_scratch);
                }
                buffer = imp->twin ? imp->twin : imp->buffer;  // PROJECTL6_RESIDENT_HEAP: the twin, same offset
                if (imp->twin) resident_redirects.fetch_add(1, std::memory_order_relaxed);
                offset = va - imp->lo;
                size = std::min<std::uint64_t>(size, imp->hi - va);
                if (import_id) *import_id = id;
                ro_guard_drop_range_locked(va, va + std::max<std::uint64_t>(size, 1));  // PROJECTL6_VRAM_MIRROR_COMPUTE
                return true;
            }
            // A 64 KiB page found not committed is not asked about again for half a second (the title commits
            // memory far less often than it draws).
            const ULONGLONG now = GetTickCount64();
            if (now - title_window.misses_since > 500) {
                title_window.misses.clear();
                title_window.misses_since = now;
            }
            if (title_window.misses.count(va >> 16)) return false;
        }
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(reinterpret_cast<const void*>(va), &mbi, sizeof mbi) || mbi.State != MEM_COMMIT) {
            std::lock_guard lock(title_window.mutex);
            title_window.misses.insert(va >> 16);
            return false;
        }
        const std::uint64_t region = reinterpret_cast<std::uint64_t>(mbi.BaseAddress);
        const std::uint64_t region_end = region + mbi.RegionSize;
        constexpr std::uint64_t step = std::uint64_t(2) << 20;
        const std::uint64_t first = std::max(va & ~(step - 1), region);
        const std::uint64_t end = std::min((va + std::max<std::uint64_t>(size, 1) + step - 1) & ~(step - 1), region_end);
        if (!bind_title_range(std::uintptr_t(first), end - first)) return false;
        // A range that runs past the import its first page got (the import is clipped to the host region of `va`,
        // or the pages came page by page) is read past that import's end: the translated shaders resolve a V#'s
        // base once and read on linearly from there, so the next page is not the window's but whatever device
        // memory follows (a device fault). The whole range is imported again as one piece where the driver can.
        {
            bool split = false;
            {
                std::lock_guard lock(title_window.mutex);
                const TitleWindow::Import* imp = window_import_at(va);
                split = imp && want_end_of(va, size) > imp->hi;
            }
            if (split) merge_title_range(std::uintptr_t(va), want_end_of(va, size) - va);
        }
        std::lock_guard lock(title_window.mutex);
        std::uint32_t id = 0;
        const TitleWindow::Import* imp = window_import_at(va, &id);
        if (!imp) return false;
        buffer = imp->twin ? imp->twin : imp->buffer;  // PROJECTL6_RESIDENT_HEAP: the twin, same offset
        if (imp->twin) resident_redirects.fetch_add(1, std::memory_order_relaxed);
        offset = va - imp->lo;
        size = std::min<std::uint64_t>(size, imp->hi - va);
        if (import_id) *import_id = id;
        ro_guard_drop_range_locked(va, va + std::max<std::uint64_t>(size, 1));  // PROJECTL6_VRAM_MIRROR_COMPUTE
        return true;
    }

    static std::uint64_t want_end_of(std::uint64_t va, std::uint64_t size) {
        return va + std::max<std::uint64_t>(size, 1);
    }

    VkDeviceAddress device_address(VkBuffer buffer) {
        VkBufferDeviceAddressInfo bda{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bda.buffer = buffer;
        return context->vk.vkGetBufferDeviceAddress(info.device, &bda);
    }

    // Makes the title's pages [start, start + bytes) reachable at their own addresses (the window above, created
    // around the first range). False (and logged) when the device cannot: the range then stays reachable only
    // through its own buffer.
    // One import of exactly the pages under [start, start + bytes), made even when they are imported already (in
    // pieces: page by page, or chunks that end inside the range), and pointed at by all of them: a title-placed
    // buffer then is one slice of it (create_window_buffer) instead of a private copy the GPU's and the title's
    // writes do not reach. False when the driver will not import the pages in one piece (they span xmem views).
    bool merge_title_range(std::uintptr_t start, VkDeviceSize bytes) {
        if (!bind_title_range(start, bytes)) {
            // Not even page by page: nothing to merge. (The pages that did import are in the window.)
        }
        std::lock_guard lock(title_window.mutex);
        TitleWindow& w = title_window;
        if (!w.entries) return false;
        const std::uint64_t first = start & ~std::uint64_t(kWindowPage - 1);
        const std::uint64_t end = (start + bytes + kWindowPage - 1) & ~std::uint64_t(kWindowPage - 1);
        if (first < w.base || end - w.base > w.size) return false;
        if (const TitleWindow::Import* imp = window_import_at(first); imp && end <= imp->hi) return true;
        // Not tried again for 5 s after a failure (a draw names the same range every frame).
        const ULONGLONG now = GetTickCount64();
        const std::uint64_t key = (((first >> 16) * 0x9E3779B97F4A7C15ull) ^ end) ^ 0x6d657267652d6b65ull;
        if (auto it = w.failed.find(key); it != w.failed.end()) {
            if (now - it->second < 5000) return false;
            w.failed.erase(it);
        }
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        const char* failed_call = nullptr;
        VkResult result = VK_SUCCESS;
        std::uint32_t host_types = 0;
        const bool ok = import_host_range(first, end - first, buffer, memory, failed_call, result, host_types);
        if (ok) window_add(first, end, buffer, memory);
        else w.failed[key] = now;
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 16)
            std::fprintf(stderr, "[rt] d3d12: title address window: 0x%llx + 0x%llx merged into one import: %s%s%s\n",
                         static_cast<unsigned long long>(first), static_cast<unsigned long long>(end - first),
                         ok ? "done" : "failed in ", ok ? "" : (failed_call ? failed_call : "?"),
                         ok ? "" : " (the pages span views the driver imports apart)");
        return ok;
    }

    // PROJECTL6_IMPORT_OUTSIDE_LOCK=1 (default off; needs PROJECTL6_IMPORT_GEN, else the locked path): bind_title_range with the
    // VirtualQuery walks and the driver's imports outside title_window.mutex. Runs 259/260 (PROJECTL6_LOCK_HOLDS): the lock
    // was held up to 1146 ms here, and xmem's page_unmap_hook (invalidate_window_pages, under xmem's lock: a scatter
    // map held it 3672 ms) and the title's lookups queued behind it.
    //   1. Under the lock: the window made (the first call takes the locked path), the range checked, "already
    //      imported", the failure back-off; a bind of an overlapping range in flight is waited for (inflight_cv: it
    //      usually leaves the range imported); [first, end) registered in `inflight`; which of its pages have an
    //      owner (the page-by-page loop's skips and run ends).
    //   2. Without it: the chunk walk, the imports (chunk, range alone, runs, pages). Nothing is registered: no table
    //      entry, no buffer handed out. import_host_range's own generation check (before / after the driver call)
    //      still drops an import a remap overlapped, and hands back the generations it saw.
    //   3. Under the lock again: a range another import covers by now drops what was imported (inflight_covered);
    //      else each import's pages must still have the generations step 2 saw (none being changed), else it is
    //      dropped (inflight_stale; the range is tried again in 250 ms). xmem marks a change in the page's word
    //      before it calls page_unmap_hook: a change that began before this check is seen here, one that begins
    //      after it waits in invalidate_window_pages for this lock and then finds the import registered and drops
    //      it. That replaces "the lock is held from import_host_range to window_add". Then window_add (publish
    //      order unchanged: title_window -> import_publish -> submit_mutex), the failure path as before (it imports
    //      under the lock: rare), `inflight` cleared and waiters woken; dropped imports are destroyed after the lock.
    struct OutsideImport {
        std::uint64_t lo = 0, hi = 0;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::vector<std::uint32_t> gens;
    };
    static bool import_outside_lock() {
        static const bool on = [] {
            char v[4] = {};
            return pl6_env::GetA("PROJECTL6_IMPORT_OUTSIDE_LOCK", v, sizeof v) && v[0] == '1';
        }();
        return on;
    }
    bool bind_title_range(std::uintptr_t start, VkDeviceSize bytes) {
        if (!import_outside_lock() || !pl6_import_gen()) return bind_title_range_locked(start, bytes);
        {
            // PROJECTL6_IMPORT_GEN: at most once a second, the live imports a remap left stale are found and dropped.
            static std::atomic<ULONGLONG> last_audit{0};
            const ULONGLONG t = GetTickCount64();
            ULONGLONG last = last_audit.load(std::memory_order_relaxed);
            if (t - last >= 1000 && last_audit.compare_exchange_strong(last, t, std::memory_order_relaxed))
                audit_window_imports(true, "audit");
        }
        TitleWindow& w = title_window;
        const std::uint64_t first = start & ~std::uint64_t(kWindowPage - 1);
        const std::uint64_t end = (start + bytes + kWindowPage - 1) & ~std::uint64_t(kWindowPage - 1);
        std::uint64_t key = 0, chunk = 0, wbase = 0, wsize = 0;
        ULONGLONG now = 0;
        unsigned failures = 0;
        std::vector<std::uint8_t> owned;  // per page of [first, end): an import owned it at step 1
        // ---- 1 ----
        {
            std::unique_lock lock(w.mutex);
            if (!w.tried || !w.entries || first < w.base || end - w.base > w.size) {
                lock.unlock();
                return bind_title_range_locked(start, bytes);  // makes the window, or logs and refuses the range
            }
            for (;;) {
                if (const TitleWindow::Import* imp = window_import_at(first); imp && end <= imp->hi) return true;
                bool busy = false;
                for (const auto& [lo, hi] : w.inflight) busy |= first < hi && lo < end;
                if (!busy) break;
                ++w.inflight_waits;
                w.inflight_cv.wait(lock);  // the other bind's step 3 wakes it
            }
            now = GetTickCount64();
            key = ((first >> 16) * 0x9E3779B97F4A7C15ull) ^ end;
            if (w.pages_mapped.exchange(false, std::memory_order_relaxed)) w.failed.clear();
            if (auto it = w.failed.find(key); it != w.failed.end()) {
                if (now - it->second < 5000) return false;
                w.failed.erase(it);
            }
            if (w.inflight.capacity() < 16) w.inflight.reserve(16);
            w.inflight.push_back({first, end});
            ++w.inflight_binds;
            owned.resize(std::size_t((end - first) / kWindowPage));
            for (std::size_t k = 0; k < owned.size(); ++k)
                owned[k] = w.owner[std::size_t((first - w.base) / kWindowPage) + k] != 0;
            chunk = w.chunk;
            wbase = w.base;
            wsize = w.size;
            failures = w.failures;
        }
        // ---- 2 ---- (no runtime lock of ours held)
        auto committed = [](const MEMORY_BASIC_INFORMATION& m) {
            return m.State == MEM_COMMIT && m.Protect != 0 && !(m.Protect & (PAGE_NOACCESS | PAGE_GUARD));
        };
        static const bool one_allocation = pl6_on("PROJECTL6_IMPORT_REGIONS");
        std::uint64_t lo = std::max<std::uint64_t>(first & ~(chunk - 1), wbase);
        std::uint64_t hi = std::min<std::uint64_t>((end + chunk - 1) & ~(chunk - 1), wbase + wsize);
        {
            MEMORY_BASIC_INFORMATION m{};
            if (VirtualQuery(reinterpret_cast<const void*>(first), &m, sizeof m) && committed(m)) {
                std::uint64_t down = reinterpret_cast<std::uint64_t>(m.BaseAddress);
                if (down > lo) {  // the forward walk of bind_title_range_locked (PROJECTL6_WINDOW_WALK_DOWN not here)
                    const std::uint64_t at = down;
                    std::uint64_t p = lo, run = at;
                    bool in_run = false, walked = true;
                    while (p < at) {
                        MEMORY_BASIC_INFORMATION q{};
                        if (!VirtualQuery(reinterpret_cast<const void*>(p), &q, sizeof q) || q.RegionSize == 0) {
                            walked = false;
                            break;
                        }
                        const std::uint64_t qb = reinterpret_cast<std::uint64_t>(q.BaseAddress);
                        if (committed(q) && (!one_allocation || q.AllocationBase == m.AllocationBase)) {
                            if (!in_run) run = qb;
                            in_run = true;
                        } else {
                            in_run = false;
                        }
                        p = qb + q.RegionSize;
                    }
                    down = walked && in_run ? run : at;
                }
                std::uint64_t up = reinterpret_cast<std::uint64_t>(m.BaseAddress) + m.RegionSize;
                while (up < hi) {
                    MEMORY_BASIC_INFORMATION q{};
                    if (!VirtualQuery(reinterpret_cast<const void*>(up), &q, sizeof q) || !committed(q)) break;
                    if (one_allocation && q.AllocationBase != m.AllocationBase) break;
                    up = reinterpret_cast<std::uint64_t>(q.BaseAddress) + q.RegionSize;
                }
                lo = (std::max(lo, down) + kWindowPage - 1) & ~std::uint64_t(kWindowPage - 1);
                hi = std::min(hi, up) & ~std::uint64_t(kWindowPage - 1);
            }
            if (lo > first || hi < end) {
                lo = first;
                hi = end;
            }
        }
        std::vector<OutsideImport> got;
        const char* failed_call = nullptr;
        VkResult result = VK_SUCCESS;
        std::uint32_t host_types = 0;
        OutsideImport one;
        bool ok = import_host_range(lo, hi - lo, one.buffer, one.memory, failed_call, result, host_types, &one.gens);
        if (!ok && (lo != first || hi != end)) {
            const char* chunk_call = failed_call;
            const VkResult chunk_result = result;
            ok = import_host_range(first, end - first, one.buffer, one.memory, failed_call, result, host_types,
                                   &one.gens);
            if (failures < 16)
                std::fprintf(stderr, "[rt] d3d12: title address window: chunk 0x%llx + 0x%llx failed in %s "
                                     "(VkResult %d); the range alone %s\n",
                             static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi - lo),
                             chunk_call ? chunk_call : "?", int(chunk_result), ok ? "imported" : "failed too");
            if (ok) {
                lo = first;
                hi = end;
            }
        }
        if (ok) {
            one.lo = lo;
            one.hi = hi;
            got.push_back(std::move(one));
        }
        bool all = false;
        unsigned driver_failures = 0;
        if (!ok && end - first > kWindowPage) {
            all = true;
            static const bool runs = [] {
                char v[4] = {};
                return !(pl6_env::GetA("PROJECTL6_WINDOW_RUNS", v, sizeof v) && v[0] == '0');
            }();
            const auto owned_at = [&](std::uint64_t p) { return owned[std::size_t((p - first) / kWindowPage)] != 0; };
            for (std::uint64_t page = first; page < end; page += kWindowPage) {
                if (owned_at(page)) continue;
                OutsideImport rec;
                if (runs) {
                    MEMORY_BASIC_INFORMATION q{};
                    if (VirtualQuery(reinterpret_cast<const void*>(page), &q, sizeof q) && q.State == MEM_COMMIT &&
                        (q.Protect & 0xff) == PAGE_READWRITE && !(q.Protect & PAGE_GUARD)) {
                        std::uint64_t run_end = std::min<std::uint64_t>(
                            (reinterpret_cast<std::uint64_t>(q.BaseAddress) + q.RegionSize) &
                                ~std::uint64_t(kWindowPage - 1), end);
                        for (std::uint64_t p = page + kWindowPage; p < run_end; p += kWindowPage)
                            if (owned_at(p)) {
                                run_end = p;
                                break;
                            }
                        if (run_end > page + kWindowPage &&
                            import_host_range(page, run_end - page, rec.buffer, rec.memory, failed_call, result,
                                              host_types, &rec.gens)) {
                            rec.lo = page;
                            rec.hi = run_end;
                            got.push_back(std::move(rec));
                            page = run_end - kWindowPage;
                            continue;
                        }
                        rec = OutsideImport{};
                    }
                }
                if (!import_host_range(page, kWindowPage, rec.buffer, rec.memory, failed_call, result, host_types,
                                       &rec.gens)) {
                    all = false;
                    if (!refused_by_range_check(failed_call)) ++driver_failures;
                    else note_refused_page(page);
                    static std::atomic<unsigned> page_failures{0};
                    const unsigned n = page_failures.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (n <= 16 || (n & (n - 1)) == 0) {
                        MEMORY_BASIC_INFORMATION q{};
                        VirtualQuery(reinterpret_cast<const void*>(page), &q, sizeof q);
                        std::fprintf(stderr, "[rt] d3d12: title address window: page 0x%llx failed in %s (VkResult %d; "
                                             "state 0x%lx protect 0x%lx type 0x%lx); it reads the scratch page, the "
                                             "range's other pages are still imported (#%u)\n",
                                     static_cast<unsigned long long>(page), failed_call ? failed_call : "?",
                                     int(result), q.State, q.Protect, q.Type, n);
                    }
                    continue;
                }
                rec.lo = page;
                rec.hi = page + kWindowPage;
                got.push_back(std::move(rec));
            }
            static std::atomic<int> per_page_logged{0};
            if (per_page_logged.fetch_add(1, std::memory_order_relaxed) < 8)
                std::fprintf(stderr, "[rt] d3d12: title address window: 0x%llx + 0x%llx imported page by page: %s\n",
                             static_cast<unsigned long long>(first), static_cast<unsigned long long>(end - first),
                             all ? "every page" : "a page failed too");
        }
        // ---- 3 ----
        std::vector<OutsideImport> drop;
        bool done = false;
        {
            std::unique_lock lock(w.mutex);
            const TitleWindow::Import* cover = window_import_at(first);
            const bool covered = cover && end <= cover->hi;
            unsigned stale = 0;
            std::vector<std::uint32_t> gens;
            for (OutsideImport& g : got) {
                if (covered || !page_generations(g.lo, g.hi - g.lo, gens) || gens != g.gens) {
                    if (!covered) ++stale;
                    drop.push_back(std::move(g));
                    continue;
                }
                window_add(g.lo, g.hi, g.buffer, g.memory);
            }
            if (covered) {
                ++w.inflight_covered;
                done = true;
            } else if (stale) {
                // A page's mapping changed while it was imported outside the lock: what it kept is registered, the
                // range is tried again in 250 ms (as a range refused for uncommitted pages).
                w.inflight_stale += stale;
                if (w.failed.size() > 65536) w.failed.clear();
                w.failed[key] = now - 4750;
                static std::atomic<unsigned> logged{0};
                const unsigned n = logged.fetch_add(1, std::memory_order_relaxed) + 1;
                if (n <= 16 || (n & (n - 1)) == 0)
                    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_IMPORT_OUTSIDE_LOCK: 0x%llx + 0x%llx: %u import(s) dropped, "
                                 "a page was remapped while it was imported outside the lock; tried again in 250 ms "
                                 "(#%u)\n", static_cast<unsigned long long>(first),
                                 static_cast<unsigned long long>(end - first), stale, n);
                done = false;
            } else if (ok || all) {
                done = true;
                static std::atomic<int> logged{0};
                if (ok && logged.fetch_add(1, std::memory_order_relaxed) < 8)
                    std::fprintf(stderr, "[rt] d3d12: title address window: 0x%llx + 0x%llx imported for 0x%llx + "
                                         "0x%llx outside the lock (PROJECTL6_IMPORT_OUTSIDE_LOCK)\n",
                                 static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi - lo),
                                 static_cast<unsigned long long>(first), static_cast<unsigned long long>(end - first));
            } else {
                page_driver_failures = driver_failures;
                done = bind_failure_tail_locked(first, end, key, now, failed_call, result, host_types);
            }
            for (auto it = w.inflight.begin(); it != w.inflight.end(); ++it)
                if (it->first == first && it->second == end) {
                    w.inflight.erase(it);
                    break;
                }
        }
        w.inflight_cv.notify_all();
        auto& vk = context->vk;
        for (const OutsideImport& g : drop) {
            vk.vkDestroyBuffer(info.device, g.buffer, nullptr);
            vk.vkFreeMemory(info.device, g.memory, nullptr);
            live_allocations.fetch_sub(1, std::memory_order_relaxed);
        }
        return done;
    }

    // bind_title_range's failure path (no import of the range or of all its pages took): a range refused only for
    // uncommitted pages is tried again in 250 ms; else memory is made (PROJECTL6_IMPORT_PRIORITY, cold imports
    // evicted) and the range imported again, under the lock; else the back-off and the failure lines. The same steps
    // as bind_title_range_locked's tail. title_window.mutex held.
    bool bind_failure_tail_locked(std::uint64_t first, std::uint64_t end, std::uint64_t key, ULONGLONG now,
                                  const char* failed_call, VkResult result, std::uint32_t host_types) {
        TitleWindow& w = title_window;
        static const bool import_priority = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_IMPORT_PRIORITY", v, sizeof v) && v[0] == '0');
        }();
        const bool refused_only = end - first > kWindowPage ? page_driver_failures == 0
                                                            : refused_by_range_check(failed_call);
        if (refused_only) {
            if (w.failed.size() > 65536) w.failed.clear();
            w.failed[key] = now - 4750;
            static std::atomic<unsigned> refused{0};
            const unsigned n = refused.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 16 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: title address window: 0x%llx + 0x%llx: every committed page imported, "
                             "the rest are not committed read-write (they read the scratch page; tried again in 250 ms "
                             "or when GPU pages are mapped; #%u)\n", static_cast<unsigned long long>(first),
                             static_cast<unsigned long long>(end - first), n);
            return false;
        }
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        bool ok = false;
        if (import_priority && title_import_pressure_hook &&
            title_import_pressure_hook(std::max<std::uint64_t>(4 * (end - first), std::uint64_t(256) << 20)))
            ok = import_host_range(first, end - first, buffer, memory, failed_call, result, host_types);
        if (!ok && evict_cold_imports(std::max<std::uint64_t>(4 * (end - first), std::uint64_t(256) << 20), first, end))
            ok = import_host_range(first, end - first, buffer, memory, failed_call, result, host_types);
        if (ok) {
            window_add(first, end, buffer, memory);
            return true;
        }
        if (w.failed.size() > 65536) w.failed.clear();
        w.failed[key] = now;
        const unsigned n = ++w.failures;
        if (n <= 16 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: title address window: import of 0x%llx + 0x%llx failed in %s "
                                 "(VkResult %d, host types 0x%x); failure #%u; window: %zu imports, %llu MiB; "
                                 "device: %u live allocations, maxMemoryAllocationCount %u; not retried for 5 s\n",
                         static_cast<unsigned long long>(first), static_cast<unsigned long long>(end - first),
                         failed_call ? failed_call : "?", int(result), host_types, n, w.imports.size(),
                         static_cast<unsigned long long>(w.imported_bytes >> 20),
                         live_allocations.load(std::memory_order_relaxed), w.max_allocations);
        return false;
    }

    bool bind_title_range_locked(std::uintptr_t start, VkDeviceSize bytes) {
        auto& vk = context->vk;
        {
            // PROJECTL6_IMPORT_GEN: at most once a second, the live imports a remap left stale are found and dropped.
            static std::atomic<ULONGLONG> last_audit{0};
            const ULONGLONG now = GetTickCount64();
            ULONGLONG last = last_audit.load(std::memory_order_relaxed);
            if (now - last >= 1000 && last_audit.compare_exchange_strong(last, now, std::memory_order_relaxed))
                audit_window_imports(true, "audit");
        }
        std::lock_guard lock(title_window.mutex);
        TitleWindow& w = title_window;
        if (!w.tried) {
            w.tried = true;
            if (!arena.mapped || !get_host_pointer_properties || !vk.vkGetBufferDeviceAddress || !vk.vkMapMemory) {
                std::fprintf(stderr, "[rt] d3d12: title address window: needs host-pointer import and buffer device "
                                     "addresses; not created\n");
                return false;
            }
            const std::uint64_t half = kWindowBytes / 2;
            w.base = start > half ? (start - half) & ~std::uint64_t(kWindowPage - 1) : 0;
            w.size = kWindowBytes;
            const VkDeviceSize table_bytes = (kWindowBytes / kWindowPage) * sizeof(std::uint64_t);
            // PROJECTL6_WINDOW_TABLE_VRAM=1: the page table (read by every translated title-window address, before the
            // access itself) and the scratch pages in VRAM, the table written through Resizable BAR, instead of
            // system memory, where each translation is one more read over PCIe. 32 MiB + 128 KiB of VRAM. Falls back
            // to the old types when no DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT type takes the table.
            static const bool table_vram = [] {
                char v[4] = {};
                return pl6_env::GetA("PROJECTL6_WINDOW_TABLE_VRAM", v, sizeof v) && v[0] == '1';
            }();
            const VkMemoryPropertyFlags host_flags =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            const bool table_in_vram =
                table_vram &&
                make_buffer(table_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                            host_flags | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, w.table, w.table_memory);
            if (table_vram)
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_WINDOW_TABLE_VRAM: title-window page table in %s\n",
                             table_in_vram ? "VRAM (Resizable BAR)" : "system memory (no BAR type took it)");
            if (!table_in_vram && !make_buffer(table_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_flags, w.table,
                                               w.table_memory)) {
                std::fprintf(stderr, "[rt] d3d12: title address window: no %llu MiB page table\n",
                             static_cast<unsigned long long>(table_bytes >> 20));
                return false;
            }
            void* mapped = nullptr;
            if (vk.vkMapMemory(info.device, w.table_memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) return false;
            w.entries = static_cast<std::uint64_t*>(mapped);
            std::memset(w.entries, 0, std::size_t(table_bytes));
            // Pages not imported yet point at one shared scratch page instead of having no entry: a zero entry makes
            // the shader read heap_base + VA, far past the arena, and a title page that no draw or dispatch named
            // (an address the title wrote into memory a shader loads) lost the device (VK_EXT_device_fault: "read
            // invalid" at a title heap address, after the language screen). Such a read now sees scratch data and a
            // write lands there. Two pages, as an access can start anywhere in its 64 KiB page.
            // PROJECTL6_WINDOW_SCRATCH=0 keeps the old zero entries.
            {
                char v[4] = {};
                const bool scratch = !(pl6_env::GetA("PROJECTL6_WINDOW_SCRATCH", v, sizeof v) && v[0] == '0');
                // Host-visible when it can be (PROJECTL6_WINDOW_SCRATCH_ZERO clears it from the CPU, and a device
                // loss dumps it): in VRAM through the BAR with the table there, else system memory.
                // PROJECTL6_WINDOW_SCRATCH_HOST=1 keeps it in system memory.
                constexpr VkMemoryPropertyFlags host =
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                char hv[4] = {};
                const bool scratch_host = pl6_env::GetA("PROJECTL6_WINDOW_SCRATCH_HOST", hv, sizeof hv) &&
                                          hv[0] == '1';
                bool mappable = false;
                const auto make_scratch = [&](VkMemoryPropertyFlags want) {
                    if (!make_buffer(2 * kWindowPage, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, want, w.scratch,
                                     w.scratch_memory))
                        return false;
                    mappable = (want & host) == host;
                    return true;
                };
                if (scratch &&
                    ((table_vram && !scratch_host && make_scratch(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host)) ||
                     make_scratch(host) ||
                     (table_vram && make_scratch(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) || make_scratch(0))) {
                    void* sm = nullptr;
                    if (mappable && vk.vkMapMemory(info.device, w.scratch_memory, 0, VK_WHOLE_SIZE, 0, &sm) == VK_SUCCESS) {
                        std::memset(sm, 0, std::size_t(2 * kWindowPage));
                        w.scratch_mapped = static_cast<std::uint32_t*>(sm);
                    }
                    const std::uint64_t at = device_address(w.scratch);
                    w.scratch_address = at;
                    const std::uint64_t pages = kWindowBytes / kWindowPage;
                    for (std::uint64_t i = 0; i < pages; ++i) w.entries[i] = at - (w.base + i * kWindowPage);
                    std::fprintf(stderr, "[rt] d3d12: title address window: pages not imported read a scratch page "
                                         "at 0x%llx (%s)\n", static_cast<unsigned long long>(at),
                                 w.scratch_mapped ? "host-mapped" : "not host-visible: PROJECTL6_WINDOW_SCRATCH_ZERO off");
                }
            }
            // PROJECTL6_WRITE_SINK (default on; =0 nothing written): a second buffer of the scratch's kind and size that
            // nothing reads, for the stores and atomics the translated shaders clamp (translator c1d489c19: they used
            // to land on the scratch page, which pages not imported yet read). Its device address goes as a
            // little-endian u64 into the reserved page at kTitleWindowHeader - 24 (heap offset 0xFFC8 lo, 0xFFCC hi;
            // 0 = none: the translator then writes to the scratch page as before), with the window header, before
            // any submission that reads the window. Device-local preferred; lives as long as the device.
            {
                char v[4] = {};
                const bool sink = !(pl6_env::GetA("PROJECTL6_WRITE_SINK", v, sizeof v) && v[0] == '0');
                if (sink && (make_buffer(2 * kWindowPage, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, w.sink, w.sink_memory) ||
                             make_buffer(2 * kWindowPage, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0, w.sink,
                                         w.sink_memory))) {
                    w.sink_address = device_address(w.sink);
                    const std::uint64_t at = w.sink_address;
                    std::memcpy(arena.mapped + kTitleWindowHeader - 24, &at, sizeof at);
                    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_WRITE_SINK: clamped stores and atomics go to a write sink "
                                         "of %llu KiB at device 0x%llx (published at heap offset 0xFFC8)\n",
                                 static_cast<unsigned long long>((2 * kWindowPage) >> 10),
                                 static_cast<unsigned long long>(at));
                } else {
                    const std::uint64_t none = 0;
                    std::memcpy(arena.mapped + kTitleWindowHeader - 24, &none, sizeof none);
                    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_WRITE_SINK: %s: clamped stores go to the scratch page\n",
                                 sink ? "no buffer could be made" : "off (PROJECTL6_WRITE_SINK=0)");
                }
            }
            w.owner.assign(std::size_t(kWindowBytes / kWindowPage), 0);
            w.published.assign(std::size_t(kWindowBytes / kWindowPage), 0);
            w.owner_ready.store(true, std::memory_order_release);  // PROJECTL6_WINDOW_STATE_LOCKFREE
            if (const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                    info.get_instance_proc ? info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties")
                                           : nullptr);
                properties && info.physical) {
                VkPhysicalDeviceProperties p{};
                properties(info.physical, &p);
                w.max_allocations = p.limits.maxMemoryAllocationCount;
            }
            {
                char v[16] = {};
                if (pl6_env::GetA("PROJECTL6_WINDOW_CHUNK_MB", v, sizeof v)) {
                    const unsigned long mb = std::strtoul(v, nullptr, 10);
                    std::uint64_t c = kWindowPage;  // a power of two, 64 KiB .. 1 GiB
                    while (c < (std::uint64_t(mb) << 20) && c < (std::uint64_t(1) << 30)) c <<= 1;
                    w.chunk = c;
                }
            }
            std::fprintf(stderr, "[rt] d3d12: title address window: imports in %llu KiB chunks; "
                                 "maxMemoryAllocationCount %u\n",
                         static_cast<unsigned long long>(w.chunk >> 10), w.max_allocations);
            const std::uint64_t header[3] = {w.base, w.size, device_address(w.table)};
            std::memcpy(arena.mapped + kTitleWindowHeader, header, sizeof header);
            std::fprintf(stderr, "[rt] d3d12: title address window 0x%llx + %llu GiB, page table at 0x%llx\n",
                         static_cast<unsigned long long>(w.base), static_cast<unsigned long long>(w.size >> 30),
                         static_cast<unsigned long long>(header[2]));
        }
        if (!w.entries) return false;
        // Whole 64 KiB pages: the title's physical pages are 64 KiB, the table's granularity.
        const std::uint64_t first = start & ~std::uint64_t(kWindowPage - 1);
        const std::uint64_t end = (start + bytes + kWindowPage - 1) & ~std::uint64_t(kWindowPage - 1);
        if (first < w.base || end - w.base > w.size) {
            std::fprintf(stderr, "[rt] d3d12: title address window: range 0x%llx + 0x%llx is outside it\n",
                         static_cast<unsigned long long>(start), static_cast<unsigned long long>(bytes));
            return false;
        }
        if (const TitleWindow::Import* imp = window_import_at(first); imp && end <= imp->hi)
            return true;  // already imported (a buffer placed inside an earlier range)
        const ULONGLONG now = GetTickCount64();
        const std::uint64_t key = ((first >> 16) * 0x9E3779B97F4A7C15ull) ^ end;
        if (w.pages_mapped.exchange(false, std::memory_order_relaxed)) w.failed.clear();
        if (auto it = w.failed.find(key); it != w.failed.end()) {
            // A driver failure is not retried for 5 s; a range refused only for pages the title has not committed
            // yet (stored 4.75 s in the past) after 250 ms, or at once when GPU pages are mapped.
            if (now - it->second < 5000) return false;
            w.failed.erase(it);
        }
        // One import per chunk instead of per 64 KiB page. Every import is a VkDeviceMemory of its own, and after
        // a few thousand page imports every later one failed (play.log: 28k "import ... failed", slot 133's own
        // imports with them), the driver's maxMemoryAllocationCount (4096 on NVIDIA under Windows) or pinning
        // limit being the suspects. The chunk is the aligned `chunk` around the range, clipped to the title's
        // committed, accessible pages that touch it (VirtualQuery, walked over neighbouring regions), so all of
        // their table entries are filled at once and later ranges inside it need no import.
        auto committed = [](const MEMORY_BASIC_INFORMATION& m) {
            return m.State == MEM_COMMIT && m.Protect != 0 && !(m.Protect & (PAGE_NOACCESS | PAGE_GUARD));
        };
        // PROJECTL6_IMPORT_REGIONS: the chunk stays inside the host allocation holding `first` (import_host_range refuses a
        // range over two; the title's XMemVirtualAlloc regions lie back to back, so the walk used to cross them).
        static const bool one_allocation = pl6_on("PROJECTL6_IMPORT_REGIONS");
        std::uint64_t lo = std::max<std::uint64_t>(first & ~(w.chunk - 1), w.base);
        std::uint64_t hi = std::min<std::uint64_t>((end + w.chunk - 1) & ~(w.chunk - 1), w.base + w.size);
        {
            MEMORY_BASIC_INFORMATION m{};
            if (VirtualQuery(reinterpret_cast<const void*>(first), &m, sizeof m) && committed(m)) {
                std::uint64_t down = reinterpret_cast<std::uint64_t>(m.BaseAddress);
                // VirtualQuery's BaseAddress is the queried address's own 4 KiB page, and the kernel finds
                // RegionSize by scanning the page table forward from there to the next change of attributes. So
                // the old walk down (query `down - 1`, step to its BaseAddress) went back 4 KiB per call, and each
                // call rescanned the whole committed run ahead of it: up to 4096 calls per 16 MiB chunk, each one
                // scanning a run that can be GiBs (the title's 4 GiB heap). Hang dumps (runs 89-91) caught a title
                // thread at line "VirtualQuery(down - 1)" for 3-9 s, 100% running, holding title_window.mutex,
                // with ExecuteCommandLists, staging copies and resource creation queued behind it.
                // The start of the committed run is found walking forward from `lo` instead, one call per region
                // (each call's RegionSize carries it to the next change). PROJECTL6_WINDOW_WALK_DOWN=1 keeps the old walk.
                static const bool walk_down = [] {
                    char v[4] = {};
                    return pl6_env::GetA("PROJECTL6_WINDOW_WALK_DOWN", v, sizeof v) && v[0] == '1';
                }();
                if (walk_down) {
                    while (down > lo) {
                        MEMORY_BASIC_INFORMATION q{};
                        if (!VirtualQuery(reinterpret_cast<const void*>(down - 1), &q, sizeof q) || !committed(q)) break;
                        down = reinterpret_cast<std::uint64_t>(q.BaseAddress);
                    }
                } else if (down > lo) {
                    const std::uint64_t at = down;
                    std::uint64_t p = lo, run = at;
                    bool in_run = false, walked = true;
                    while (p < at) {
                        MEMORY_BASIC_INFORMATION q{};
                        if (!VirtualQuery(reinterpret_cast<const void*>(p), &q, sizeof q) || q.RegionSize == 0) {
                            walked = false;
                            break;
                        }
                        const std::uint64_t qb = reinterpret_cast<std::uint64_t>(q.BaseAddress);
                        if (committed(q) && (!one_allocation || q.AllocationBase == m.AllocationBase)) {
                            if (!in_run) run = qb;
                            in_run = true;
                        } else {
                            in_run = false;
                        }
                        p = qb + q.RegionSize;
                    }
                    // The regions from `lo` are contiguous and the one holding `at` is committed, so the run open
                    // when the walk reaches `at` is the run that holds it; none open: it starts at `at`.
                    down = walked && in_run ? run : at;
                }
                std::uint64_t up = reinterpret_cast<std::uint64_t>(m.BaseAddress) + m.RegionSize;
                while (up < hi) {
                    MEMORY_BASIC_INFORMATION q{};
                    if (!VirtualQuery(reinterpret_cast<const void*>(up), &q, sizeof q) || !committed(q)) break;
                    if (one_allocation && q.AllocationBase != m.AllocationBase) break;  // PROJECTL6_IMPORT_REGIONS
                    up = reinterpret_cast<std::uint64_t>(q.BaseAddress) + q.RegionSize;
                }
                lo = (std::max(lo, down) + kWindowPage - 1) & ~std::uint64_t(kWindowPage - 1);
                hi = std::min(hi, up) & ~std::uint64_t(kWindowPage - 1);
            }
            if (lo > first || hi < end) {  // the range is not committed in one run: the range alone, as before
                lo = first;
                hi = end;
            }
        }
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        const char* failed_call = nullptr;
        VkResult result = VK_SUCCESS;
        std::uint32_t host_types = 0;
        bool ok = import_host_range(lo, hi - lo, buffer, memory, failed_call, result, host_types);
        if (!ok && (lo != first || hi != end)) {
            const char* chunk_call = failed_call;
            const VkResult chunk_result = result;
            ok = import_host_range(first, end - first, buffer, memory, failed_call, result, host_types);
            if (w.failures < 16)
                std::fprintf(stderr, "[rt] d3d12: title address window: chunk 0x%llx + 0x%llx failed in %s "
                                     "(VkResult %d); the range alone %s\n",
                             static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi - lo),
                             chunk_call ? chunk_call : "?", int(chunk_result), ok ? "imported" : "failed too");
            if (ok) {
                lo = first;
                hi = end;
            }
        }
        if (!ok && end - first > kWindowPage) {
            // The title maps its physical pages one 64 KiB view at a time (XMemMapPhysicalPages, "count 1" in the
            // xmem log), and the driver imports a host range only inside one view: a range over two views failed
            // with VK_ERROR_OUT_OF_DEVICE_MEMORY while each page alone imports. The window's table is per page, so
            // each page not imported yet is imported on its own.
            // A page that fails does not stop the others: they used to be left on the scratch page with it, so a
            // buffer over one bad page read zeros (or lost its writes) on every page after it.
            bool all = true;
            unsigned failed_pages = 0;
            page_driver_failures = 0;
            for (std::uint64_t page = first; page < end; page += kWindowPage) {
                const std::size_t i = std::size_t((page - w.base) / kWindowPage);
                if (w.owner[i]) continue;
                VkBuffer page_buffer = VK_NULL_HANDLE;
                VkDeviceMemory page_memory = VK_NULL_HANDLE;
                // PROJECTL6_WINDOW_RUNS (default on): the committed read-write run from this page inside one host
                // region (one view or one allocation), up to the next imported page, as one import: a 64 MiB range
                // with a few reserved pages was ~1000 page imports (VkDeviceMemory objects) before.
                static const bool runs = [] {
                    char v[4] = {};
                    return !(pl6_env::GetA("PROJECTL6_WINDOW_RUNS", v, sizeof v) && v[0] == '0');
                }();
                if (runs) {
                    MEMORY_BASIC_INFORMATION q{};
                    if (VirtualQuery(reinterpret_cast<const void*>(page), &q, sizeof q) && q.State == MEM_COMMIT &&
                        (q.Protect & 0xff) == PAGE_READWRITE && !(q.Protect & PAGE_GUARD)) {
                        std::uint64_t run_end = std::min<std::uint64_t>(
                            (reinterpret_cast<std::uint64_t>(q.BaseAddress) + q.RegionSize) &
                                ~std::uint64_t(kWindowPage - 1), end);
                        for (std::uint64_t p = page + kWindowPage; p < run_end; p += kWindowPage)
                            if (w.owner[std::size_t((p - w.base) / kWindowPage)]) {
                                run_end = p;
                                break;
                            }
                        if (run_end > page + kWindowPage &&
                            import_host_range(page, run_end - page, page_buffer, page_memory, failed_call, result,
                                              host_types)) {
                            window_add(page, run_end, page_buffer, page_memory);
                            page = run_end - kWindowPage;  // the loop steps to run_end
                            continue;
                        }
                        page_buffer = VK_NULL_HANDLE;
                        page_memory = VK_NULL_HANDLE;
                    }
                }
                if (!import_host_range(page, kWindowPage, page_buffer, page_memory, failed_call, result, host_types)) {
                    all = false;
                    if (!refused_by_range_check(failed_call)) ++page_driver_failures;
                    else note_refused_page(page);
                    static std::atomic<unsigned> page_failures{0};
                    const unsigned n = page_failures.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (n <= 16 || (n & (n - 1)) == 0) {
                        MEMORY_BASIC_INFORMATION q{};
                        VirtualQuery(reinterpret_cast<const void*>(page), &q, sizeof q);
                        std::fprintf(stderr, "[rt] d3d12: title address window: page 0x%llx failed in %s (VkResult %d; "
                                             "state 0x%lx protect 0x%lx type 0x%lx); it reads the scratch page, the "
                                             "range's other pages are still imported (#%u)\n",
                                     static_cast<unsigned long long>(page), failed_call ? failed_call : "?",
                                     int(result), q.State, q.Protect, q.Type, n);
                    }
                    ++failed_pages;
                    continue;
                }
                window_add(page, page + kWindowPage, page_buffer, page_memory);
            }
            (void)failed_pages;
            static std::atomic<int> per_page_logged{0};
            if (per_page_logged.fetch_add(1, std::memory_order_relaxed) < 8)
                std::fprintf(stderr, "[rt] d3d12: title address window: 0x%llx + 0x%llx imported page by page: %s\n",
                             static_cast<unsigned long long>(first), static_cast<unsigned long long>(end - first),
                             all ? "every page" : "a page failed too");
            if (all) return true;
        }
        static const bool import_priority = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_IMPORT_PRIORITY", v, sizeof v) && v[0] == '0');
        }();
        // Only a failure the driver returned can be helped by freeing memory: a range refused by the host range
        // check (pages the title has not committed) is not, and dropping hundreds of cold imports for it queued
        // their vkFreeMemory calls (run 107: "327 cold imports dropped" for such ranges, then a 5 s stall).
        const bool refused_only = !ok && (end - first > kWindowPage ? page_driver_failures == 0
                                                                    : refused_by_range_check(failed_call));
        if (!ok && refused_only) {
            if (w.failed.size() > 65536) w.failed.clear();
            w.failed[key] = now - 4750;  // tried again in 250 ms
            static std::atomic<unsigned> refused{0};
            const unsigned n = refused.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 16 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: title address window: 0x%llx + 0x%llx: every committed page imported, "
                             "the rest are not committed read-write (they read the scratch page; tried again in 250 ms "
                             "or when GPU pages are mapped; #%u)\n", static_cast<unsigned long long>(first),
                             static_cast<unsigned long long>(end - first), n);
            return false;
        }
        if (!ok && import_priority && title_import_pressure_hook &&
            title_import_pressure_hook(std::max<std::uint64_t>(4 * (end - first), std::uint64_t(256) << 20))) {
            ok = import_host_range(first, end - first, buffer, memory, failed_call, result, host_types);
            if (ok) {
                lo = first;
                hi = end;
            }
        }
        if (!ok && evict_cold_imports(std::max<std::uint64_t>(4 * (end - first), std::uint64_t(256) << 20), first,
                                      end)) {
            ok = import_host_range(first, end - first, buffer, memory, failed_call, result, host_types);
            if (ok) {
                lo = first;
                hi = end;
            }
        }
        if (!ok) {
            if (w.failed.size() > 65536) w.failed.clear();
            w.failed[key] = now;
            const unsigned n = ++w.failures;
            if (n <= 16 || (n & (n - 1)) == 0) {
                // What the host says the range is: an import of a range with a reserved page (an unmapped
                // placeholder), or one that is not read-write, fails with VK_ERROR_OUT_OF_DEVICE_MEMORY as a
                // budget would (scratchpad hostimport/dup.cpp: placeholder, NOACCESS and READONLY all give -2,
                // while 12 GiB of plain imports pass in a test process).
                std::uint64_t rw = 0, other = 0, reserved = 0, unknown = 0, odd_at = 0;
                unsigned long odd_state = 0, odd_protect = 0;
                for (std::uint64_t p = first; p < end;) {
                    MEMORY_BASIC_INFORMATION q{};
                    if (!VirtualQuery(reinterpret_cast<const void*>(p), &q, sizeof q) || !q.RegionSize) {
                        unknown += end - p;
                        break;
                    }
                    const std::uint64_t qe = std::min<std::uint64_t>(
                        reinterpret_cast<std::uint64_t>(q.BaseAddress) + q.RegionSize, end);
                    const std::uint64_t bytes = qe - p;
                    const bool good = q.State == MEM_COMMIT && (q.Protect & 0xff) == PAGE_READWRITE;
                    if (good) rw += bytes;
                    else if (q.State == MEM_COMMIT) other += bytes;
                    else reserved += bytes;
                    if (!good && !odd_at) {
                        odd_at = p;
                        odd_state = q.State;
                        odd_protect = q.Protect;
                    }
                    p = qe;
                }
                std::fprintf(stderr, "[rt] d3d12: title address window: the failed range now: %.1f MiB committed "
                             "read-write, %.1f MiB committed with another protection, %.1f MiB reserved or free, %.1f "
                             "MiB unknown; first other page 0x%llx (state 0x%lx protect 0x%lx)\n", rw / 1048576.0,
                             other / 1048576.0, reserved / 1048576.0, unknown / 1048576.0,
                             static_cast<unsigned long long>(odd_at), odd_state, odd_protect);
                std::fprintf(stderr, "[rt] d3d12: title address window: import of 0x%llx + 0x%llx failed in %s "
                                     "(VkResult %d, host types 0x%x); failure #%u; window: %zu imports, %llu MiB; "
                                     "device: %u live allocations, maxMemoryAllocationCount %u; not retried for 5 s\n",
                             static_cast<unsigned long long>(first), static_cast<unsigned long long>(end - first),
                             failed_call ? failed_call : "?", int(result), host_types, n, w.imports.size(),
                             static_cast<unsigned long long>(w.imported_bytes >> 20),
                             live_allocations.load(std::memory_order_relaxed), w.max_allocations);
            }
            return false;
        }
        // Every page of the range points at this import from now on; earlier imports that are left with no page
        // (and no resource) are destroyed once the GPU is past them.
        const std::uint64_t delta = device_address(buffer) - lo;
        window_add(lo, hi, buffer, memory);
        static std::atomic<int> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8)
            std::fprintf(stderr, "[rt] d3d12: title address window: 0x%llx + 0x%llx imported for 0x%llx + 0x%llx "
                                 "(device address 0x%llx)\n",
                         static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi - lo),
                         static_cast<unsigned long long>(first), static_cast<unsigned long long>(end - first),
                         static_cast<unsigned long long>(lo + delta));
        return true;
    }

    // Imports the title's pages [at, at + bytes) (VK_EXT_external_memory_host) into a buffer of their own. On
    // failure `call` names the step that failed and `result` holds its VkResult.
    unsigned page_driver_failures = 0;  // the last page-by-page import's driver failures; title_window.mutex held
    static bool refused_by_range_check(const char* call) {
        return call && std::strncmp(call, "host range check", 16) == 0;
    }
    // What a page the range check refused is, logged by kind (the first 4 of each, then powers of two): reserved,
    // no-access, read-only, guard, free; in the 16 GiB GPU range the title maps with queue slot 31 (0x44..0x48) or
    // elsewhere in the title's memory.
    static void note_refused_page(std::uint64_t page) {
        MEMORY_BASIC_INFORMATION q{};
        VirtualQuery(reinterpret_cast<const void*>(page), &q, sizeof q);
        int kind = 4;  // other
        const char* names[] = {"reserved (not committed)", "no-access", "read-only", "guard", "other"};
        if (q.State == MEM_RESERVE) kind = 0;
        else if (q.State == MEM_FREE) kind = 4;
        else if (q.Protect & PAGE_GUARD) kind = 3;
        else if ((q.Protect & 0xff) == PAGE_NOACCESS) kind = 1;
        else if ((q.Protect & 0xff) == PAGE_READONLY || (q.Protect & 0xff) == PAGE_EXECUTE_READ) kind = 2;
        const bool gpu_range = page >= 0x4400000000ull && page < 0x4800000000ull;
        static std::atomic<unsigned> counts[5][2]{};
        const unsigned n = counts[kind][gpu_range].fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 4 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: title address window: refused page 0x%llx is %s (state 0x%lx protect 0x%lx "
                         "type 0x%lx, allocation 0x%llx), %s, %s; #%u of this kind\n", static_cast<unsigned long long>(page),
                         names[kind], q.State, q.Protect, q.Type,
                         static_cast<unsigned long long>(reinterpret_cast<std::uint64_t>(q.AllocationBase)),
                         gpu_range ? "in the slot-31 GPU page range" : "outside the slot-31 GPU range",
                         rt::d3d12_xs::gpu_page_history(page).c_str(), n);
    }
    void window_pages_mapped() { title_window.pages_mapped.store(true, std::memory_order_relaxed); }

    // PL6: [va, va + bytes) was named by a draw or dispatch (`what`) and its first page has no import: remembered
    // for import_pending_pages when it is in the slot-31 GPU range (PROJECTL6_SLOT31_IMPORT).
    void note_pending(std::uint64_t va, std::uint64_t bytes, const char* what) {
        if (!pl6_slot31_import() || !in_slot31_range(va)) return;
        std::lock_guard lock(title_window.mutex);
        TitleWindow& w = title_window;
        if (w.owner.empty() || va < w.base || va - w.base >= w.size) return;
        const std::uint64_t page = va & ~std::uint64_t(kWindowPage - 1);
        if (w.owner[std::size_t((page - w.base) / kWindowPage)]) return;
        if (w.pending.size() >= 65536) return;
        const std::uint64_t want_end = std::min<std::uint64_t>(va + std::max<std::uint64_t>(bytes, 1), w.base + w.size);
        auto [it, fresh] = w.pending.emplace(page, TitleWindow::Pending{want_end, what, GetTickCount64()});
        if (!fresh) it->second.want_end = std::max(it->second.want_end, want_end);
    }

    // PL6: one line per 2 MiB region (the first 512 regions) when a PL6 path imported a page that read the scratch
    // page before: the proof in the log that the region is imported now.
    void pl6_log_imported(const char* how, const char* what, std::uint64_t va, std::uint64_t bytes) {
        static std::mutex m;
        static std::unordered_set<std::uint64_t> regions;
        {
            std::lock_guard lock(m);
            if (regions.size() >= 512 || !regions.insert(va >> 21).second) return;
        }
        std::uint64_t lo = 0, hi = 0;
        std::uint32_t id = 0;
        {
            std::lock_guard lock(title_window.mutex);
            if (const TitleWindow::Import* imp = window_import_at(va, &id)) {
                lo = imp->lo;
                hi = imp->hi;
            }
        }
        std::fprintf(stderr, "[rt] d3d12: %s: 0x%llx + 0x%llx (%s) is imported now: import #%u 0x%llx..0x%llx, %s; "
                     "logged once per 2 MiB region\n", how, static_cast<unsigned long long>(va),
                     static_cast<unsigned long long>(bytes), what, id, static_cast<unsigned long long>(lo),
                     static_cast<unsigned long long>(hi), rt::d3d12_xs::gpu_page_history(va).c_str());
    }

    // PROJECTL6_SLOT31_IMPORT: queue slot 31 mapped GPU pages (`ranges`, sorted): the pending pages are imported now, on
    // the title's thread inside the slot-31 call (after xmem's alias views exist; xmem's lock is not held), so the
    // page table is right before the lists naming them are submitted. The pending pages inside the mapped ranges
    // first, then up to 64 others (pages a dropped import left; uncommitted ones cost a miss-cache lookup). An entry
    // that still cannot be imported is dropped after 30 s.
    void import_pending_pages(const std::pair<std::uintptr_t, std::uint64_t>* ranges, std::size_t count) {
        if (!pl6_slot31_import()) return;
        struct Want {
            std::uint64_t page, want_end;
            const char* what;
            ULONGLONG since;
        };
        std::vector<Want> wants;
        {
            std::lock_guard lock(title_window.mutex);
            TitleWindow& w = title_window;
            if (w.pending.empty() || w.owner.empty()) return;
            const ULONGLONG now = GetTickCount64();
            for (std::size_t r = 0; r < count; ++r) {
                const std::uint64_t lo = ranges[r].first & ~std::uint64_t(kWindowPage - 1);
                const std::uint64_t hi = ranges[r].first + ranges[r].second;
                for (auto it = w.pending.lower_bound(lo); it != w.pending.end() && it->first < hi;) {
                    wants.push_back({it->first, it->second.want_end, it->second.what, it->second.since});
                    it = w.pending.erase(it);
                }
            }
            unsigned others = 0;
            for (auto it = w.pending.begin(); it != w.pending.end() && others < 64;) {
                if (now - it->second.since > 30000) {
                    it = w.pending.erase(it);
                    continue;
                }
                ++others;
                wants.push_back({it->first, it->second.want_end, it->second.what, it->second.since});
                it = w.pending.erase(it);
            }
        }
        static std::atomic<unsigned> calls{0};
        unsigned imported = 0, failed = 0;
        for (const Want& want : wants) {
            std::uint64_t size = std::max<std::uint64_t>(want.want_end - want.page, kWindowPage);
            VkBuffer buffer = VK_NULL_HANDLE;
            VkDeviceSize offset = 0;
            if (untracked_buffer_at(want.page, size, buffer, offset)) {
                ++imported;
                pl6_log_imported("PROJECTL6_SLOT31_IMPORT", want.what, want.page, want.want_end - want.page);
                continue;
            }
            ++failed;
            // Not mapped yet (or not importable): kept, with its first time, for a later slot-31 call.
            std::lock_guard lock(title_window.mutex);
            if (title_window.pending.size() < 65536)
                title_window.pending.emplace(want.page,
                                             TitleWindow::Pending{want.want_end, want.what, want.since});
        }
        const unsigned n = calls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (imported && (n <= 16 || (n & (n - 1)) == 0))
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_SLOT31_IMPORT: slot-31 call #%u: %u pending page(s) imported, %u not "
                         "yet\n", n, imported, failed);
    }

    // PROJECTL6_IMPORT_GEN (default on; =0 off): an import is made only over pages whose host mapping is not being
    // changed, and is dropped when one of them was changed while it was being made (rt::xmem::PageChange, shims.h).
    // Run 162: the GPU faulted reading live import #2422 (0x4649780000..0x4649ad0000, a merged 3.3 MiB range of
    // slot-31 pool pages) at a page its table entry mapped correctly, the page committed and mapped by slot 31: the
    // driver's mapping of the import was no longer the page's. xmem calls page_unmap_hook (which drops the imports
    // over the pages, under title_window.mutex) BEFORE it unmaps and maps the views, and an import is made under
    // title_window.mutex but not xmem's lock: one made between the hook and the remap pinned the old view and was
    // registered after the hook had looked. Its VkBuffer was bound 6062 ms before the fault and registered
    // (window_add) only 2781 ms before it, 3.3 s with an unregistered import. Every caller holds
    // title_window.mutex from here to window_add, so a change that begins after the second look calls the hook
    // after window_add and drops the import there; one that began before shows in the generations.
    static bool pl6_import_gen() {
        static const bool on = pl6_on("PROJECTL6_IMPORT_GEN");
        return on;
    }
    // The generation of each page of [at, at + bytes); false when a change is in progress over one of them.
    static bool page_generations(std::uint64_t at, std::uint64_t bytes, std::vector<std::uint32_t>& out) {
        out.clear();
        for (std::uint64_t p = at & ~std::uint64_t(kWindowPage - 1); p < at + bytes; p += kWindowPage) {
            const std::uint64_t v = rt::xmem::page_gen_word(std::uintptr_t(p)).load(std::memory_order_seq_cst);
            if (v & 0xff) return false;
            out.push_back(std::uint32_t(v >> 8) & 0xffffffu);
        }
        return true;
    }
    bool import_host_range(std::uint64_t at, std::uint64_t bytes, VkBuffer& buffer, VkDeviceMemory& memory,
                           const char*& call, VkResult& result, std::uint32_t& host_types,
                           std::vector<std::uint32_t>* gens_out = nullptr) {
        // PROJECTL6_IMPORT_REGIONS (default on; =0 off): one import covers one host allocation and only committed pages.
        // The window's chunk walk (bind_title_range) went on over neighbouring committed regions whatever their
        // allocation, and the title's XMemVirtualAlloc regions lie back to back (0x4800000000..0x4848a00000 and
        // 0x4848a00000..0x4898700000 in run 166), so a 16 MiB chunk or a merged range could take in two allocations;
        // whether the driver maps such a range whole is not something Vulkan promises. Refused here as a host range
        // check (the caller then imports the range alone, then run by run, each run inside one host region). A change
        // of protection or type inside one allocation is logged, not refused.
        static const bool regions = pl6_on("PROJECTL6_IMPORT_REGIONS");
        if (regions) {
            const void* first_base = nullptr;
            unsigned allocations = 0, changes = 0;
            bool hole = false;
            DWORD protect = 0, type = 0;
            for (std::uint64_t p = at, end = at + bytes; p < end;) {
                MEMORY_BASIC_INFORMATION q{};
                if (!VirtualQuery(reinterpret_cast<const void*>(p), &q, sizeof q) || !q.RegionSize) {
                    hole = true;
                    break;
                }
                if (q.State != MEM_COMMIT) hole = true;
                if (!allocations || q.AllocationBase != first_base) {
                    if (allocations) changes = 0;
                    ++allocations;
                    first_base = q.AllocationBase;
                } else if (q.Protect != protect || q.Type != type) {
                    ++changes;
                }
                protect = q.Protect;
                type = q.Type;
                const std::uint64_t next = reinterpret_cast<std::uint64_t>(q.BaseAddress) + q.RegionSize;
                if (next <= p) break;
                p = next;
            }
            static std::atomic<unsigned> refused{0}, mixed{0};
            if (hole || allocations > 1) {
                buffer = VK_NULL_HANDLE;
                memory = VK_NULL_HANDLE;
                call = hole ? "host range check (PROJECTL6_IMPORT_REGIONS: a page is not committed; not given to the driver)"
                            : "host range check (PROJECTL6_IMPORT_REGIONS: the range spans host allocations; not given to the "
                              "driver)";
                result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
                host_types = 0;
                const unsigned n = refused.fetch_add(1, std::memory_order_relaxed) + 1;
                if (n <= 16 || (n & (n - 1)) == 0)
                    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_IMPORT_REGIONS: import of 0x%llx + 0x%llx refused: %s (%u "
                                 "allocation(s)); it is imported in pieces (#%u)\n", static_cast<unsigned long long>(at),
                                 static_cast<unsigned long long>(bytes),
                                 hole ? "an uncommitted page inside" : "more than one host allocation", allocations, n);
                return false;
            }
            if (changes) {
                const unsigned n = mixed.fetch_add(1, std::memory_order_relaxed) + 1;
                if (n <= 16 || (n & (n - 1)) == 0)
                    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_IMPORT_REGIONS: import of 0x%llx + 0x%llx (one allocation "
                                 "0x%llx) has %u change(s) of protection or type inside; imported whole (#%u)\n",
                                 static_cast<unsigned long long>(at), static_cast<unsigned long long>(bytes),
                                 static_cast<unsigned long long>(reinterpret_cast<std::uint64_t>(first_base)), changes,
                                 n);
            }
        }
        if (!pl6_import_gen()) return import_host_range_raw(at, bytes, buffer, memory, call, result, host_types);
        std::vector<std::uint32_t> before, after;
        static std::atomic<unsigned> changing{0}, remapped{0};
        if (!page_generations(at, bytes, before)) {
            buffer = VK_NULL_HANDLE;
            memory = VK_NULL_HANDLE;
            call = "host range check (a page's host mapping is being changed now; not given to the driver)";
            result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
            host_types = 0;
            const unsigned n = changing.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 8 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_IMPORT_GEN: import of 0x%llx + 0x%llx put off: a page's host "
                             "mapping is being changed now (#%u)\n", static_cast<unsigned long long>(at),
                             static_cast<unsigned long long>(bytes), n);
            return false;
        }
        if (!import_host_range_raw(at, bytes, buffer, memory, call, result, host_types)) return false;
        if (page_generations(at, bytes, after) && after == before) {
            if (gens_out) gens_out->swap(before);  // PROJECTL6_IMPORT_OUTSIDE_LOCK: checked again under the lock
            return true;
        }
        // Remapped while the driver imported it: the import may pin the old views. Nothing has seen it yet (no
        // table entry, no buffer handed out), so it goes now.
        std::uint64_t first_changed = at;
        for (std::size_t i = 0; i < before.size(); ++i)
            if (i >= after.size() || after[i] != before[i]) {
                first_changed = (at & ~std::uint64_t(kWindowPage - 1)) + std::uint64_t(i) * kWindowPage;
                break;
            }
        auto& vk = context->vk;
        vk.vkDestroyBuffer(info.device, buffer, nullptr);
        vk.vkFreeMemory(info.device, memory, nullptr);
        live_allocations.fetch_sub(1, std::memory_order_relaxed);
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        call = "host range check (a page was remapped while it was imported; the import is dropped)";
        result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        host_types = 0;
        const unsigned n = remapped.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 16 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_IMPORT_GEN: import of 0x%llx + 0x%llx dropped: page 0x%llx was "
                         "remapped while the driver imported it (%s; #%u)\n", static_cast<unsigned long long>(at),
                         static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(first_changed),
                         after.size() == before.size() ? "a new generation" : "a change still in progress", n);
        return false;
    }

    // PROJECTL6_IMPORT_GEN: live imports that own a page whose host mapping changed after the import was registered
    // (the page's last change began after `created`). A change does that only by missing page_unmap_hook, so each
    // one is a stale import: logged (first 16, then powers of two) and, with `drop`, dropped as the hook would
    // have (invalidate_window_pages). Pages outside the title's memory range share hashed words, so they are not
    // judged. Called at most once a second from bind_title_range, and by the device-fault report (no drop).
    void audit_window_imports(bool drop, const char* when) {
        if (!pl6_import_gen()) return;
        struct Stale {
            std::uint32_t id;
            std::uint64_t lo, hi, page;
            ULONGLONG created;
            std::uint32_t tick;
        };
        std::vector<Stale> stale;
        {
            std::lock_guard lock(title_window.mutex);
            TitleWindow& w = title_window;
            if (w.owner.empty()) return;
            for (const auto& [id, imp] : w.imports) {
                if (!imp.pages) continue;
                for (std::uint64_t page = imp.lo; page < imp.hi; page += kWindowPage) {
                    if (!rt::xmem::page_gen_exact(std::uintptr_t(page))) continue;
                    if (w.owner[std::size_t((page - w.base) / kWindowPage)] != id) continue;
                    const std::uint64_t v = rt::xmem::page_gen_word(std::uintptr_t(page)).load(std::memory_order_acquire);
                    if (v & 0xff) continue;  // being changed: its hook comes
                    const std::uint32_t tick = std::uint32_t(v >> 32);
                    if (!(v >> 8) || std::int32_t(tick - std::uint32_t(imp.created)) <= 0) continue;
                    stale.push_back({id, imp.lo, imp.hi, page, imp.created, tick});
                    break;
                }
            }
        }
        static std::atomic<unsigned> logged{0};
        const std::uint32_t now = std::uint32_t(GetTickCount64());
        for (const Stale& s : stale) {
            const unsigned n = logged.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 16 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_IMPORT_GEN (%s): import #%u (0x%llx..0x%llx) is stale: page 0x%llx "
                             "was remapped %u ms after the import was made (%u ms ago) without its import being "
                             "dropped; %s (#%u)\n", when, s.id, static_cast<unsigned long long>(s.lo),
                             static_cast<unsigned long long>(s.hi), static_cast<unsigned long long>(s.page),
                             s.tick - std::uint32_t(s.created), now - s.tick,
                             drop ? "dropped now" : "left as it is", n);
            if (drop) invalidate_window_pages(s.page, kWindowPage);
        }
    }

    bool import_host_range_raw(std::uint64_t at, std::uint64_t bytes, VkBuffer& buffer, VkDeviceMemory& memory,
                               const char*& call, VkResult& result, std::uint32_t& host_types) {
        pl6::startup::Scope import_timing(pl6::startup::xmem_import, bytes);
        const AllocationScope allocating;
        // PROJECTL6_HEAP_SYNC_TRACK: pages of a tracked heap in the range are writable while the driver imports them.
        const pl6::heap_track::ForeignAccess heap_pages_writable(reinterpret_cast<const void*>(at), std::size_t(bytes));
        auto& vk = context->vk;
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        if (import_fail_reset_on()) {
            std::lock_guard lock(sacrificial_mutex);
            make_sacrificial();
        }
        if (import_precheck_on()) {
            for (std::uint64_t p = at, end = at + bytes; p < end;) {
                MEMORY_BASIC_INFORMATION q{};
                if (!VirtualQuery(reinterpret_cast<const void*>(p), &q, sizeof q) || !q.RegionSize ||
                    q.State != MEM_COMMIT || (q.Protect & 0xff) != PAGE_READWRITE || (q.Protect & PAGE_GUARD)) {
                    call = "host range check (a page is not committed read-write; not given to the driver)";
                    result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
                    host_types = 0;
                    return false;
                }
                p = reinterpret_cast<std::uint64_t>(q.BaseAddress) + q.RegionSize;
            }
        }
        VkMemoryHostPointerPropertiesEXT host{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        result = get_host_pointer_properties(info.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                             reinterpret_cast<void*>(at), &host);
        host_types = host.memoryTypeBits;
        if (result != VK_SUCCESS) {
            call = "vkGetMemoryHostPointerPropertiesEXT";
            return false;
        }
        VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkBufferCreateInfo create{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
        create.size = bytes;
        create.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                       VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                       VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        share(create);
        result = vk.vkCreateBuffer(info.device, &create, nullptr, &buffer);
        if (result != VK_SUCCESS) {
            call = "vkCreateBuffer";
            buffer = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryRequirements requirements{};
        vk.vkGetBufferMemoryRequirements(info.device, buffer, &requirements);
        const std::uint32_t types = requirements.memoryTypeBits & host.memoryTypeBits;
        call = "memory type choice (the buffer and the host pointer share none)";
        result = VK_ERROR_FORMAT_NOT_SUPPORTED;
        for (std::uint32_t i = 0; i < this->memory.memoryTypeCount && !memory; ++i) {
            if (!(types & (1u << i))) continue;
            VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
            import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            import.pHostPointer = reinterpret_cast<void*>(at);
            VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &import};
            flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
            allocate.allocationSize = std::max<VkDeviceSize>(bytes, requirements.size);
            allocate.memoryTypeIndex = i;
            result = vk.vkAllocateMemory(info.device, &allocate, nullptr, &memory);
            call = "vkAllocateMemory";
            if (result != VK_SUCCESS) {
                memory = VK_NULL_HANDLE;
                reset_after_failed_import();
            }
        }
        if (memory) {
            live_allocations.fetch_add(1, std::memory_order_relaxed);
            result = vk.vkBindBufferMemory(info.device, buffer, memory, 0);
            call = "vkBindBufferMemory";
        }
        if (!memory || result != VK_SUCCESS) {
            if (memory) {
                vk.vkFreeMemory(info.device, memory, nullptr);
                live_allocations.fetch_sub(1, std::memory_order_relaxed);
            }
            vk.vkDestroyBuffer(info.device, buffer, nullptr);
            buffer = VK_NULL_HANDLE;
            memory = VK_NULL_HANDLE;
            return false;
        }
        call = nullptr;
        return true;
    }

