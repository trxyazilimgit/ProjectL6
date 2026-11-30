// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 12786-15264):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: class PipelineState (pipeline state and variants).
// Preceded by: d3d12/vk/pipeline_stream.inc.
// PROJECTL6_PIPELINE_PRELOAD: the compute preload (ComputePreload, defined after PipelineState).
class ComputePreload;
bool preload_on();
void preload_offer(PipelineState* pso);   // a deferred compute PSO in used_order.txt was created
void preload_forget(PipelineState* pso);  // its destructor (waits for a preload build of it to end)
void preload_note_use(const std::string& name);  // a shader's first binding this run (the window's progress)

class PipelineState final
    : public Child<PipelineState, XboxPipelineStateStubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable,
                   ID3D12PipelineState> {
public:
    // {8d2f6c14-b0e7-4a93-9c58-1f4a7e3b6d20}
    static constexpr GUID kTag{0x8d2f6c14, 0xb0e7, 0x4a93, {0x9c, 0x58, 0x1f, 0x4a, 0x7e, 0x3b, 0x6d, 0x20}};
    explicit PipelineState(DeviceState& device) : device_(device) {}

    ~PipelineState() override {
        // First: a preload build of this one may be running on a preload worker; this waits for it to end.
        if (preload_registered_) preload_forget(this);
        if (lru_registered_) {
            std::lock_guard lru(device_.lru_mutex);  // waits for an LRU round that is evicting this one
            device_.lru_pipelines.erase(this);
        }
        auto& vk = device_.context->vk;
        const VkDevice dev = device_.info.device;
        if (registered_) device_.context->remove_pipeline(id());
        forget_pipeline_notes(id());
        if (lazy_compute_) vk.vkDestroyPipeline(dev, lazy_compute_, nullptr);
        if (pipeline_.layout) vk.vkDestroyPipelineLayout(dev, pipeline_.layout, nullptr);
        if (module_) device_.release_module(module_);
        if (graphics_.pipeline) vk.vkDestroyPipeline(dev, graphics_.pipeline, nullptr);
        for (const auto& [unbound, built] : variants_) vk.vkDestroyPipeline(dev, built, nullptr);
        for (const auto& [formats, built] : format_variants_) vk.vkDestroyPipeline(dev, built, nullptr);
        for (auto& slot : format_hits_) delete slot.exchange(nullptr);  // PROJECTL6_VARIANT_CACHE
        for (auto& slot : unbound_hits_) delete slot.exchange(nullptr);
        if (graphics_.layout) vk.vkDestroyPipelineLayout(dev, graphics_.layout, nullptr);
        for (VkShaderModule module : modules_) device_.release_module(module);
        if (rect_module_) vk.vkDestroyShaderModule(dev, rect_module_, nullptr);
        if (code_bytes_) device_.arena_release(code_base_, code_bytes_, DeviceState::arena_shader);
    }

    // Pipeline layouts declare the whole 144-byte block as one push-constant range. A device whose
    // maxPushConstantsSize is smaller (128 bytes is the Vulkan minimum, which some Intel and mobile drivers
    // report) needs the uniform-buffer tail #224 flags with push_constants_need_fallback, which is not built yet,
    // so pipelines are refused there with the limit named instead of breaking VUID-VkPushConstantRange-size-00298.
    bool push_constants_fit() const {
        const std::uint32_t limit = device_.info.max_push_constants_size;
        if (limit == 0 || limit >= sizeof(pl6::ShaderUserData)) return true;  // 0: not queried
        log_once("pipelines need 144 bytes of push constants (uniform-buffer fallback not built yet); "
                 "maxPushConstantsSize",
                 int(limit));
        return false;
    }

    // Asks for the subgroup size the shader was translated for, where the device allows (vk/subgroup_size.h): the
    // stage gets VkPipelineShaderStageRequiredSubgroupSizeCreateInfo in `storage` (which must outlive pipeline
    // creation) and, for compute, REQUIRE_FULL_SUBGROUPS. A size the device cannot give is reported, not hidden.
    // The compute pipeline from compute_stage_ and pipeline_.layout; once for a deferred one (kept in lazy_compute_).
    // `urgent`: a caller that needs it now (a submission, PSO creation), not a LazyComputeWorkers prebuild. An
    // urgent caller that finds a prebuild of it under way raises that worker's priority and has its memory
    // reservation (d3d12/pso/compile_memory.h) go first, as pso_store's take() does for the warm-up.
    // A LazyComputeWorkers job: builds this deferred pipeline in the background once the GPU is idle and VRAM has
    // room (DeviceState::background_build_allowed), else goes back in the queue after a pause (50 ms doubling to
    // 800 ms). A dispatch that needs it meanwhile builds it at once (build_compute(true)); then this finds it built.
    // Holds the reference the post took.
    void lazy_prebuild(unsigned attempt) {
        if (std::atomic_ref<VkPipeline>(lazy_compute_).load(std::memory_order_acquire) ||
            compute_urgent_.load(std::memory_order_relaxed) || device_.background_build_allowed()) {
            build_compute(false);
            Release();
            return;
        }
        static std::atomic<unsigned> told{0};
        if (attempt == 0 && told.fetch_add(1, std::memory_order_relaxed) < 16)
            std::fprintf(stderr, "[rt] d3d12: background compute build of %s deferred: the GPU is busy or VRAM is "
                                 "over 90%% of its budget\n",
                         compute_name_.c_str());
        Sleep(DWORD(std::min(50u << std::min(attempt, 4u), 800u)));
        LazyComputeWorkers::get().post([this, attempt] { lazy_prebuild(attempt + 1); });
    }

    // The pipeline LRU: this deferred pipeline's size, when a replay last used it (ms on the submit-log clock, 0:
    // never), whether it is built now; and its eviction (DeviceState's lru_mutex held by the caller, so the PSO is
    // alive). Not while it is being built: the build lock is only tried.
    std::size_t lru_words() const { return compute_words_; }
    double lru_last_use() const {
        if (!pipeline_.last_use) return 0;
        const std::uint64_t bits = pipeline_.last_use->load(std::memory_order_relaxed);
        double ms;
        std::memcpy(&ms, &bits, sizeof ms);
        return ms;
    }
    bool lru_built() const {
        return std::atomic_ref<VkPipeline>(const_cast<VkPipeline&>(lazy_compute_)).load(std::memory_order_acquire);
    }
    const std::string& lru_name() const { return compute_name_; }
    bool lru_evict() {
        std::unique_lock<std::mutex> lock(lazy_compute_mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return false;
        const VkPipeline current = std::atomic_ref<VkPipeline>(lazy_compute_).load(std::memory_order_acquire);
        if (!current) return false;
        const bool evicted = device_.context->evict_compute_pipeline(id(), current, [this] {
            std::atomic_ref<VkPipeline>(lazy_compute_).store(VK_NULL_HANDLE, std::memory_order_release);
            compute_polled_.store(false, std::memory_order_release);
            return true;
        });
        if (evicted) {
            ++lru_evictions_;
            lru_evicted_at_ = pl6::submit_log::now_ms();
        }
        return evicted;
    }

    // PROJECTL6_PIPELINE_PRELOAD: one preload build, on a preload worker (ComputePreload keeps this PSO alive meanwhile),
    // through build_compute: the same lock, the same cache lookups, the same compile memory guard and deferred-rate
    // limiter (gate::pace_deferred_compute) as the first use, and the same handle (lazy_compute_) the first use then
    // finds. A submission that needs it while this runs waits for this build (build_compute's lock) and raises it.
    // `compile` false: the caches are only asked (a miss leaves it to the first use). Returns the outcome.
    enum class PreloadOutcome { built, missed, failed, already, used };
    PreloadOutcome preload_build(ULONGLONG keep_ms, bool compile) {
        if (used_.load(std::memory_order_relaxed)) return PreloadOutcome::used;
        if (std::atomic_ref<VkPipeline>(lazy_compute_).load(std::memory_order_acquire)) return PreloadOutcome::already;
        preload_missed_.store(false, std::memory_order_relaxed);
        preload_lookup_only_.store(!compile, std::memory_order_relaxed);
        const VkPipeline built = build_compute(false);
        preload_lookup_only_.store(false, std::memory_order_relaxed);
        if (!built) return preload_missed_.load(std::memory_order_relaxed) ? PreloadOutcome::missed : PreloadOutcome::failed;
        preload_keep_until_.store(GetTickCount64() + keep_ms, std::memory_order_relaxed);
        if (used_.load(std::memory_order_relaxed)) preload_keep_until_.store(0, std::memory_order_relaxed);
        return PreloadOutcome::built;
    }
    // A preloaded pipeline kept past preload_keep_until_ and never resolved into a replay is destroyed (as an
    // eviction: the next use builds it again from the cache). False when it is in use, being built, or not built.
    bool preload_expire() {
        std::unique_lock<std::mutex> lock(lazy_compute_mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return false;
        const VkPipeline current = std::atomic_ref<VkPipeline>(lazy_compute_).load(std::memory_order_acquire);
        if (!current) {
            preload_keep_until_.store(0, std::memory_order_relaxed);
            return false;
        }
        // 1: destroyed; 0: the context's locks were busy (tried again next round); -1: resolved (the LRU's now).
        const int outcome = device_.context->expire_unresolved_compute_pipeline(id(), [this, current] {
            std::atomic_ref<VkPipeline>(lazy_compute_).store(VK_NULL_HANDLE, std::memory_order_release);
            compute_polled_.store(false, std::memory_order_release);
            return current;
        });
        if (outcome > 0) {
            ++lru_evictions_;     // build_compute makes the module again from the library's words
            lru_evicted_at_ = -1;  // not a giant-LRU eviction: no rebuild line, no thrash
        }
        if (outcome != 0) preload_keep_until_.store(0, std::memory_order_relaxed);
        return outcome > 0;
    }
    bool preload_keep_passed(ULONGLONG now) const {
        const ULONGLONG until = preload_keep_until_.load(std::memory_order_relaxed);
        return until && now >= until;
    }
    bool preload_used() const { return used_.load(std::memory_order_relaxed); }

    VkPipeline build_compute(bool urgent = true) {
        static const bool trace_compute = [] {
            char v[8] = {};
            return pl6_env::GetA("PROJECTL6_TRACE_COMPUTE_BUILD", v, sizeof v) && v[0] == '1';
        }();
        if (urgent) compute_urgent_.store(true, std::memory_order_relaxed);
        std::unique_lock<std::mutex> lock(lazy_compute_mutex_, std::try_to_lock);
        if (!lock.owns_lock()) {
            DWORD builder_tid = 0;
            if (urgent) {
                std::lock_guard builder_lock(compute_builder_mutex_);
                if (compute_builder_) SetThreadPriority(compute_builder_, THREAD_PRIORITY_ABOVE_NORMAL);
                builder_tid = compute_builder_tid_;
            }
            if (trace_compute)
                std::fprintf(stderr, "[rt] d3d12: compute build wait %s tid %lu%s for tid %lu\n", compute_name_.c_str(),
                             GetCurrentThreadId(), urgent ? " (needed now)" : "", builder_tid);
            lock.lock();
        }
        if (VkPipeline done = std::atomic_ref<VkPipeline>(lazy_compute_).load(std::memory_order_acquire)) return done;
        if (trace_compute)
            std::fprintf(stderr, "[rt] d3d12: compute build start %s (%zu words) tid %lu%s%s\n", compute_name_.c_str(),
                         compute_words_, GetCurrentThreadId(), pipeline_.build ? " (deferred)" : "",
                         urgent ? " (needed now)" : " (prebuild)");
        // A deferred pipeline the LRU evicted is built again from its words: the library's file (read again, not
        // kept in RAM), the native 03141 module or the empty stub, as at creation. Dropped again after the build.
        std::shared_ptr<const std::vector<std::uint32_t>> rebuilt_words;
        if (!compute_stage_.module && (lru_evictions_ || compute_words_deferred_)) {
            const std::uint32_t* words = nullptr;
            std::size_t count = 0;
            if (compute_native_) {
                const bool clock = device_.info.shader_device_clock;
                words = clock ? kHeapCompactClockSpv : kHeapCompactSpv;
                count = clock ? sizeof kHeapCompactClockSpv / sizeof kHeapCompactClockSpv[0]
                              : sizeof kHeapCompactSpv / sizeof kHeapCompactSpv[0];
            } else {
                const pl6::ShaderLibrary* library = device_.library();
                rebuilt_words = compute_stub_ ? empty_cs_words()
                                : (library && compute_entry_) ? library->spirv_shared(*compute_entry_)
                                                               : nullptr;
                if (rebuilt_words && !rebuilt_words->empty()) {
                    words = rebuilt_words->data();
                    count = rebuilt_words->size();
                }
            }
            if (!words || device_.create_module(words, count, module_) != VK_SUCCESS) {
                std::fprintf(stderr, "[rt] d3d12: pipeline lru: %s cannot be built again (no words)\n",
                             compute_name_.c_str());
                return VK_NULL_HANDLE;
            }
            pl6::gpu_checkpoints::name_module(module_, compute_name_);
            if (compute_emulated_) pl6::gpu_times::note_emulated(compute_name_);  // PROJECTL6_GPU_TIMES class
            compute_stage_.module = module_;
            // PROJECTL6_LAZY_DEFERRED_SPIRV: the words are read for the first time now.
            if (compute_words_deferred_ && rebuilt_words && !compute_module_.ref.words) {
                compute_words_ = rebuilt_words->size();
                if (device_.pso_keys())
                    compute_module_ = {{pl6::pso_journal::hash_words(*rebuilt_words),
                                        std::uint32_t(rebuilt_words->size())},
                                       compute_name_, {}};
            }
        }
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.stage = compute_stage_;
        info.layout = pipeline_.layout;
        std::optional<pl6::pso_journal::Key> key;
        if (device_.pso_keys() && compute_module_.ref.words)
            key = pl6::pso_journal::capture_compute(info, compute_module_.ref, compute_layout_);
        // A warm pipeline (the PSO store's warm-up made it from the journal) or a new one.
        const auto build_started = std::chrono::steady_clock::now();
        bool compiled = false;  // create_two_caches: neither cache had it (the PSO store's in-game list)
        const VkPipeline built = device_.obtain_pipeline(key, std::span(&compute_module_, 1), [&] {
            count_pipeline_build(false);
            // Named in the slow-build line: a 1000 ms build in a replay came right before a device loss (25.11).
            char what[256];
            std::snprintf(what, sizeof what, "%s (%zu words%s%s)", compute_name_.c_str(), compute_words_,
                          compute_emulated_ ? ", wave64-emulated" : "",
                          pipeline_.build ? ", deferred to its first use" : "");
            // This thread is the builder: an urgent caller may raise its priority (a real handle, closed after).
            HANDLE self = nullptr;
            DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &self,
                            THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION, FALSE, 0);
            {
                std::lock_guard builder_lock(compute_builder_mutex_);
                compute_builder_ = self;
                compute_builder_tid_ = GetCurrentThreadId();
                if (compute_urgent_.load(std::memory_order_relaxed) && !urgent && self)
                    SetThreadPriority(self, THREAD_PRIORITY_ABOVE_NORMAL);
            }
            struct BuilderReset {
                PipelineState* p;
                HANDLE self;
                ~BuilderReset() {
                    std::lock_guard builder_lock(p->compute_builder_mutex_);
                    p->compute_builder_ = nullptr;
                    p->compute_builder_tid_ = 0;
                    if (self) CloseHandle(self);
                }
            } builder_reset{this, self};
            // The full-cache boot stall limiter (driver_calls.h, gate::pace_deferred_compute: WHY it exists is there;
            // runs 57-72). Only background prebuilds are spaced out: an urgent build (`urgent`, or compute_urgent_
            // raised while this one waits) bypasses it because a submission is blocked on it, and --precompile
            // bypasses it because it is a separate process with no title GPU work. Do not route the prebuilds
            // around it, and re-test a boot with the full pipeline cache before changing it.
            if (!urgent && !g_pso_precompile.load(std::memory_order_relaxed))
                pl6::driver_calls::gate::pace_deferred_compute(&compute_urgent_);
            pl6::compile_memory::Guard::Ticket memory;
            pl6::compile_memory::Guard::get().reserve(memory, compute_words_, compute_name_, &compute_urgent_);
            DriverTimer timer(2, what);
            PROJECTL6_STARTUP_ONCE("first compute pipeline", nullptr);
            pl6::startup::Scope pipeline_timing(pl6::startup::pipeline);
            VkPipeline made = VK_NULL_HANDLE;
            const VkPipelineCache cache =
                pl6::driver_calls::gate::compute_gets_cache(compute_name_, compute_words_) ? device_.pipeline_cache()
                                                                                               : VK_NULL_HANDLE;
            const pl6::driver_calls::IsaSoloExclusive solo(compute_words_);  // PROJECTL6_ISA_PROBE_SOLO
            pl6::driver_calls::IsaProbe isa;  // the driver VRAM this build costs (top 20 in the VRAM log)
            // PROJECTL6_PIPELINE_PRELOAD: a preload build nobody needs yet only asks the caches; a miss is left to the
            // first use (no compile storm while the title loads). Once a caller needs it, it is made as always.
            const bool lookup_only = preload_lookup_only_.load(std::memory_order_relaxed) &&
                                     !compute_urgent_.load(std::memory_order_relaxed);
            // PROJECTL6_PSO_CREATE_TRACE: each call's cache and result, and a compile's side-cache growth.
            std::string create_steps;
            const VkResult result = device_.create_two_caches(
                cache,
                [&](VkPipelineCache c, VkPipelineCreateFlags extra) {
                    VkComputePipelineCreateInfo one = info;
                    one.flags |= extra;
                    made = VK_NULL_HANDLE;
                    const bool trace = pso_create_trace();
                    const bool side = c && (c == device_.side_cache_handle || c == device_.fresh_cache_handle);
                    std::size_t before = 0;
                    if (trace && side && !extra)
                        device_.context->vk.vkGetPipelineCacheData(device_.info.device, c, &before, nullptr);
                    const VkResult r = device_.context->vk.vkCreateComputePipelines(device_.info.device, c, 1, &one,
                                                                                    nullptr, &made);
                    if (trace) {
                        char step[96];
                        std::snprintf(step, sizeof step, " %s%s=%d", side ? "side" : c ? "main" : "none",
                                      extra ? "/lookup" : "/compile", int(r));
                        create_steps += step;
                        if (side && !extra) {
                            std::size_t after = 0;
                            device_.context->vk.vkGetPipelineCacheData(device_.info.device, c, &after, nullptr);
                            std::snprintf(step, sizeof step, " side_grew=%lld",
                                          static_cast<long long>(after) - static_cast<long long>(before));
                            create_steps += step;
                        }
                    }
                    return r;
                },
                lookup_only, &compiled);
            if (pso_create_trace())
                std::fprintf(stderr, "[rt] pso-create: %s jkey=%016llx%s | %s\n", compute_name_.c_str(),
                             static_cast<unsigned long long>(key ? key->hash : 0), create_steps.c_str(),
                             describe_compute_create(info).c_str());
            if (result != VK_SUCCESS) {
                made = VK_NULL_HANDLE;
                if (lookup_only && result == VK_PIPELINE_COMPILE_REQUIRED)
                    preload_missed_.store(true, std::memory_order_relaxed);
            }
            isa.done(compute_name_, compute_words_);
            return made;
        }, &compiled);
        pl6::gpu_checkpoints::name_pipeline(built, &info.stage, 1);
        if (trace_compute)
            std::fprintf(stderr, "[rt] d3d12: compute build end %s tid %lu\n", compute_name_.c_str(),
                         GetCurrentThreadId());
        std::atomic_ref<VkPipeline>(lazy_compute_).store(built, std::memory_order_release);  // pipeline_.poll reads it
        if (built && lru_evictions_ && lru_evicted_at_ >= 0) {  // built again after an eviction (either LRU)
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - build_started).count();
            const double since = pl6::submit_log::now_ms() - ms - lru_evicted_at_;
            lru_evicted_at_ = -1;
            giant_lru::note_rebuild(compute_name_, compute_words_, ms, since,
                                    compute_words_ >= giant_lru::words_threshold());
        }
        if (built && pipeline_.last_use) {  // just built: not the LRU's first pick before its dispatch stamps it
            const double now = pl6::submit_log::now_ms();
            std::uint64_t bits;
            std::memcpy(&bits, &now, sizeof bits);
            pipeline_.last_use->store(bits, std::memory_order_relaxed);
        }
        // A compile over a second is saved to the pipeline cache file now, not at the next periodic save: a crash
        // or a closed game before that would compile it again next run. On a pipeline worker, not this thread.
        if (built && std::chrono::steady_clock::now() - build_started > std::chrono::seconds(1)) {
            DeviceState* const device = &device_;
            PipelineWorkers::get().post([device] { device->save_pipeline_cache(true); });
        }
        if (built && module_ && drop_modules()) {  // built once: the module is not needed again
            device_.release_module(module_);
            module_ = VK_NULL_HANDLE;
            compute_stage_.module = VK_NULL_HANDLE;
        }
        // A preload lookup that missed: its module (made from words read just now) is not kept until the first use,
        // which makes it again from the library as after an eviction.
        if (!built && preload_missed_.load(std::memory_order_relaxed) && module_ && drop_modules() &&
            (compute_words_deferred_ || lru_evictions_)) {
            device_.release_module(module_);
            module_ = VK_NULL_HANDLE;
            compute_stage_.module = VK_NULL_HANDLE;
        }
        return built;
    }

    // PROJECTL6_PSO_CREATE_TRACE (default off): a "pso-create" line for every in-game compute pipeline creation.
    static bool pso_create_trace() {
        static const bool on = [] {
            char v[4] = {};
            return pl6_env::GetA("PROJECTL6_PSO_CREATE_TRACE", v, sizeof v) && v[0] == '1';
        }();
        return on;
    }
    // The create info as the driver sees it (DeviceState::describe_compute_info) and this pipeline's library entry.
    std::string describe_compute_create(const VkComputePipelineCreateInfo& ci) {
        char tail[160];
        std::snprintf(tail, sizeof tail, " | set0=%d push=%u words=%zu bindings=%llu sg=%u",
                      compute_entry_ && compute_entry_->binding_count ? 1 : 0, unsigned(sizeof(pl6::ShaderUserData)),
                      compute_words_,
                      static_cast<unsigned long long>(compute_entry_ ? compute_entry_->binding_count : 0),
                      compute_entry_ ? unsigned(compute_entry_->subgroup_size) : 0u);
        return device_.describe_compute_info(ci) + tail;
    }

    void subgroup_size_for(const pl6::ShaderEntry& entry, VkPipelineShaderStageRequiredSubgroupSizeCreateInfo& storage,
                           VkPipelineShaderStageCreateInfo& stage) {
        const pl6::SubgroupRequest request = pl6::decide_subgroup_size(entry, device_.info.subgroup);
        if (request.outcome == pl6::SubgroupOutcome::unavailable)
            report_subgroup_unavailable(entry, request, device_.info.subgroup);
        pl6::apply_subgroup_request(request, storage, stage);
        subgroup_requests_.push_back(request);
    }

    std::uintptr_t id() const { return reinterpret_cast<std::uintptr_t>(static_cast<const ID3D12PipelineState*>(this)); }
    void set_cache_key(pl6::cached_pso::Key key) { cache_key_ = std::move(key); }

    // A null pointer is accepted with S_OK, as by the PC runtime (measured on an RTX 3060 and WARP).
    HRESULT STDMETHODCALLTYPE GetCachedBlob(ID3DBlob** blob) override {
        if (!blob) return S_OK;
        *blob = new CachedBlob(pl6::cached_pso::encode(device_.pso_identity, cache_key_));
        return S_OK;
    }

    // Slots 9 and 10: console methods no caller is known to use; refused, and named once in the log.
    HRESULT STDMETHODCALLTYPE xbox_slot9(UINT64, UINT64, UINT64) override {
        log_once("console pipeline slot called (not implemented); slot", 9);
        return E_NOTIMPL;
    }
    HRESULT STDMETHODCALLTYPE xbox_slot10(UINT64, UINT64, UINT64) override {
        log_once("console pipeline slot called (not implemented); slot", 10);
        return E_NOTIMPL;
    }

    // Slot 11, called by the FidelityFX DLL as (0, 0, &obj) after it creates a pipeline. It reads one dword through
    // obj's slot 3 (the shape of ID3DBlob::GetBufferPointer), multiplies it by 1024, releases obj through slot 2, and
    // creates and binds a compute scratch buffer before a dispatch only when that value is non-zero (measured in the
    // DLL's code, docs/d3d12_command_objects.md). The answer is a blob holding 0: none of the build A DLL's 29 programs
    // enables scratch (COMPUTE_PGM_RSRC2.SCRATCH_EN clear in all 29) or has a scratch instruction (measured), and a
    // translated module keeps its private data in SPIR-V, not in a console scratch buffer. With 0 the DLL creates no
    // scratch buffer and skips list slot 141. The arguments are logged once when they are not the measured zeros.
    HRESULT STDMETHODCALLTYPE xbox_slot11(UINT64 a, UINT64 b, void** out) override {
        if (a || b) log_once("console pipeline slot 11 with unexpected arguments; first", int(a ? a : b));
        if (!out) return E_POINTER;
        *out = static_cast<ID3DBlob*>(new CachedBlob(std::vector<std::uint8_t>(4, 0)));
        return S_OK;
    }

    bool compute() const { return registered_ && !is_graphics_; }
    bool graphics() const { return registered_ && is_graphics_; }

    // The first SetPipelineState that binds it: its shaders' library names go to used_order.txt.
    void note_first_use() {
        if (used_.load(std::memory_order_relaxed) || used_.exchange(true)) return;
        preload_keep_until_.store(0, std::memory_order_relaxed);  // PROJECTL6_PIPELINE_PRELOAD: the LRU's rules from now
        if (!is_graphics_) {
            note_used_order(compute_name_);
            preload_note_use(compute_name_);
            return;
        }
        for (const StageSource& source : recipe_.sources) {
            note_used_order(source.name);
            preload_note_use(source.name);
        }
    }
    // PROJECTL6_PIPELINE_PRELOAD: preloaded and not used yet, and kept so until preload_keep_until_ (the LRU leaves it).
    bool lru_preload_exempt() const {
        const ULONGLONG until = preload_keep_until_.load(std::memory_order_relaxed);
        return until && GetTickCount64() < until;
    }
    const std::vector<pl6::SubgroupRequest>& subgroup_requests() const { return subgroup_requests_; }

    // A VS (+ GS) (+ PS) pipeline for dynamic rendering. Vertex input comes from the input layout matched to the
    // VS's input signature by semantic name and index: location = the element's register, the translator's rule
    // (docs/design.md, "Vertex fetch"). Refused with a log: hull and domain stages, stream output, the centre
    // multisample pattern, two stages that both read their code base, and state that needs a Vulkan feature the
    // device lacks (including the geometryShader feature a GS needs). A GS takes triangles; the sample count may
    // be above one. Viewport, scissor, topology, vertex strides, stencil reference and blend factor are dynamic,
    // set from the list's state at each draw.
    // With `ms` (a pipeline state stream's MS subobject) it is an MS (+ PS) pipeline on VK_EXT_mesh_shader instead:
    // no VS, no vertex input or input assembly (the input layout, topology type and strip cut are ignored, as D3D12
    // does for mesh PSOs), drawn by DispatchMesh. An AS (amplification shader) is refused: the game has none.
    void request_depth_bounds(bool on) { depth_bounds_request_ = on; }
    HRESULT create_graphics(const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc, const D3D12_SHADER_BYTECODE* ms = nullptr,
                            const D3D12_SHADER_BYTECODE* as = nullptr) {
        auto& vk = device_.context->vk;
        const VkDevice dev = device_.info.device;
        const bool mesh = ms && ms->pShaderBytecode && ms->BytecodeLength;
        if (as && as->pShaderBytecode && as->BytecodeLength) {
            log_once("amplification shaders are not supported (the game has none); bytes", int(as->BytecodeLength));
            return E_NOTIMPL;
        }
        if (mesh && (desc.VS.BytecodeLength || desc.HS.BytecodeLength || desc.DS.BytecodeLength ||
                     desc.GS.BytecodeLength || desc.StreamOutput.NumEntries))
            return E_INVALIDARG;  // D3D12: a mesh PSO has no vertex, tessellation or geometry stage
        if (!mesh && (!desc.VS.pShaderBytecode || !desc.VS.BytecodeLength)) return E_INVALIDARG;
        if (mesh && (!device_.info.mesh_shader || !vk.vkCmdDrawMeshTasksEXT)) {
            log_once("mesh-shader PSOs need VK_EXT_mesh_shader, which the device has not enabled; stage", 1);
            return E_NOTIMPL;
        }
        if (!device_.arena.mapped) {
            log_once("pipelines need the GPU address arena (bufferDeviceAddress); stage", 1);
            return E_NOTIMPL;
        }
        if (!push_constants_fit()) return E_NOTIMPL;
        if (!vk.graphics_complete()) {
            log_once("graphics pipelines need Vulkan 1.3 dynamic rendering and extended dynamic state; stage", 1);
            return E_NOTIMPL;
        }
        if (desc.NumRenderTargets > D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT) return E_INVALIDARG;
        if (desc.HS.BytecodeLength || desc.DS.BytecodeLength || desc.StreamOutput.NumEntries) {
            log_once("graphics pipeline stage not supported yet (hull/domain/stream output):", 0);
            return E_NOTIMPL;
        }
        // A geometry shader is the translator's Vulkan geometry stage (docs/design.md, "Geometry shaders"): it takes
        // triangles and emits a triangle strip. It needs the geometryShader feature, and the PSO's topology type must
        // be its input primitive, as D3D12 requires.
        const bool geometry = desc.GS.pShaderBytecode && desc.GS.BytecodeLength;
        if (geometry && !device_.info.features.geometryShader) {
            log_once("geometry shaders need the Vulkan geometryShader feature; stage", 0);
            return E_NOTIMPL;
        }
        if (geometry && desc.PrimitiveTopologyType != D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE) {
            log_once("a translated geometry shader takes triangles; topology type", desc.PrimitiveTopologyType);
            return E_INVALIDARG;
        }
        const UINT samples = desc.SampleDesc.Count;
        if (!samples || samples > D3D12_MAX_MULTISAMPLE_SAMPLE_COUNT || (samples & (samples - 1))) {
            log_once("invalid graphics pipeline sample count:", int(samples));
            return E_INVALIDARG;
        }
        // D3D12 takes quality 0 and the two pattern values (measured natively on an RX 7800 XT, a Radeon iGPU and
        // WARP: 0, D3D12_STANDARD_MULTISAMPLE_PATTERN and D3D12_CENTER_MULTISAMPLE_PATTERN succeed, 1 is
        // E_INVALIDARG, as NumQualityLevels is 1). The standard pattern is Vulkan's standard sample positions, so it
        // is quality 0 here. The centre pattern puts every sample at the pixel centre, which needs custom sample
        // locations: refused with a log until those are set.
        if (desc.SampleDesc.Quality == DXGI_CENTER_MULTISAMPLE_QUALITY_PATTERN) {
            log_once("D3D12_CENTER_MULTISAMPLE_PATTERN needs custom sample locations (not set yet); samples",
                     int(samples));
            return E_NOTIMPL;
        }
        if (desc.SampleDesc.Quality != 0 && desc.SampleDesc.Quality != DXGI_STANDARD_MULTISAMPLE_QUALITY_PATTERN) {
            log_once("invalid graphics pipeline sample quality:", int(desc.SampleDesc.Quality));
            return E_INVALIDARG;
        }
        const pl6::ShaderLibrary* library = device_.library();
        if (!library) return E_FAIL;

        struct Stage {
            const char* name;
            VkShaderStageFlagBits bit;
            const D3D12_SHADER_BYTECODE& code;
            const pl6::ShaderEntry* entry = nullptr;
            std::vector<std::uint8_t> fssm;
            std::vector<std::uint32_t> words;  // empty while only its metadata is known (SpirvMetaCache)
            SpirvMeta meta;
        };
        Stage stages[3] = {mesh ? Stage{"ms", VK_SHADER_STAGE_MESH_BIT_EXT, *ms}
                                : Stage{"vs", VK_SHADER_STAGE_VERTEX_BIT, desc.VS},
                           {"gs", VK_SHADER_STAGE_GEOMETRY_BIT, desc.GS},
                           {"ps", VK_SHADER_STAGE_FRAGMENT_BIT, desc.PS}};
        // stage_infos.size() indexes the recipe's per-stage required-size structs: one for every table entry.
        static_assert(std::size(stages) <= std::size(decltype(recipe_.required_sizes){}),
                      "Recipe::required_sizes needs an entry per graphics stage");
        bool uses_bindless = false;  // a stage declares set-0 bindings: the layout holds the device's set 0
        std::vector<VkPipelineShaderStageCreateInfo> stage_infos;
        std::vector<StageSource> sources;  // one per stage_infos entry
        // Chained from stage_infos, which the recipe keeps for variants built at draw time: so they live in the recipe.
        auto& required_sizes = recipe_.required_sizes;
        const Stage* code_stage = nullptr;
        // D24_UNORM_S8_UINT stored as D32_SFLOAT_S8_UINT (no D24 on the GPU): the pixel stage writes the depth D24
        // would hold, biased in D24 units and quantised (vk/spirv/depth24_fragment.h, D3D-309), and the rasterizer's own
        // bias is turned off. Multisampled targets keep the old path: a FragDepth write is per pixel.
        const bool d24_as_float = desc.DSVFormat != DXGI_FORMAT_UNKNOWN &&
                                  vulkan_format(desc.DSVFormat, true).format == VK_FORMAT_D24_UNORM_S8_UINT &&
                                  !device_.depth_usable(VK_FORMAT_D24_UNORM_S8_UINT);
        bool depth24_fragment = d24_as_float && desc.DepthStencilState.DepthEnable;
        if (depth24_fragment && samples > 1) {
            log_once("D24 depth stored as D32 keeps float depth bias and precision on multisampled targets; samples",
                     int(samples));
            depth24_fragment = false;
        }
        const pl6::Depth24Bias depth24_bias{desc.RasterizerState.DepthBias,
                                                desc.RasterizerState.SlopeScaledDepthBias,
                                                desc.RasterizerState.DepthBiasClamp};
        for (Stage& stage : stages) {
            if (!stage.code.pShaderBytecode || !stage.code.BytecodeLength) continue;  // no PS: depth only
            const std::span<const std::uint8_t> bytecode{static_cast<const std::uint8_t*>(stage.code.pShaderBytecode),
                                                         stage.code.BytecodeLength};
            stage.fssm = pl6::fssm_program(bytecode);
            // A pipeline-library program (device slot 57 passes the library's native program bytes, not an FSSM
            // container): found by the SHA-256 of those bytes, the fspx_code_sha256 its translation is indexed by.
            const bool library_program = stage.fssm.empty();
            if (library_program) stage.fssm.assign(bytecode.begin(), bytecode.end());
            const std::string hash = pl6::sha256_hex(stage.fssm);
            // Containers with the same program can differ in their input signature or bindings: a VS must have its
            // inputs fed by this input layout (else the layout check below reports it).
            const bool vertex = stage.bit == VK_SHADER_STAGE_VERTEX_BIT;
            stage.entry = pick_entry(library_program ? library->fspx_candidates(stage.name, hash)
                                                     : library->candidates(stage.name, hash),
                                     [&](const pl6::ShaderEntry& e) {
                                         return !vertex || layout_feeds(e, desc.InputLayout);
                                     });
            if (!stage.entry) {
                std::fprintf(stderr, "[rt] d3d12: no translated %s for %s sha256 %s\n", stage.name,
                             library_program ? "library program" : "FSSM", hash.c_str());
                const char* api = stage.bit == VK_SHADER_STAGE_MESH_BIT_EXT   ? "MS"
                                  : stage.bit == VK_SHADER_STAGE_VERTEX_BIT   ? "VS"
                                  : stage.bit == VK_SHADER_STAGE_GEOMETRY_BIT ? "GS"
                                                                              : "PS";
                device_.dump_missing({library_program ? "library" : "fssm", stage.name,
                                      library_program ? "pipeline library" : "FSSM", api, hash, bytecode,
                                      stage.fssm, {}});
                return E_INVALIDARG;
            }
            {
                static std::atomic<int> shown{0};
                // PROJECTL6_TRACE_UI names every pipeline too, so its trace-ui lines' pipelines can be looked up.
                static const bool all =
                    pl6_env::getenv("PROJECTL6_CONSOLE_DRAW_DUMP") != nullptr || pl6_env::getenv("PROJECTL6_TRACE_UI") != nullptr;
                if (shown.fetch_add(1, std::memory_order_relaxed) < (all ? 20000 : library_program ? 64 : 0))
                    std::fprintf(stderr, "[rt] d3d12: library PSO %p %s = %s\n", static_cast<void*>(this), stage.name,
                                 stage.entry->name.c_str());
                // Diagnostic (PROJECTL6_DEBUG_PRESENT_PS=<name part>): the targets this pipeline draws into are
                // presented instead of the title's planes (console_pipeline_tagged).
                static const std::string tag = [] {
                    const char* v = pl6_env::getenv("PROJECTL6_DEBUG_PRESENT_PS");
                    return std::string(v ? v : "");
                }();
                note_pipeline_info(id(), std::string(stage.name) + "=" + stage.entry->name);
                if (stage.bit != VK_SHADER_STAGE_GEOMETRY_BIT)
                    note_pipeline_abi(id(), *stage.entry, stage.bit == VK_SHADER_STAGE_FRAGMENT_BIT,
                                      stage.bit == VK_SHADER_STAGE_MESH_BIT_EXT);
                graphics_name_ += (graphics_name_.empty() ? "" : " ") + std::string(stage.name) + "=" + stage.entry->name;
                if (stage.entry->name.find("lib_cs_03138") != std::string::npos) note_cbuffer_loop_pipeline(id(), 1);
                if (stage.entry->name.find("lib_cs_03141") != std::string::npos) note_cbuffer_loop_pipeline(id(), 2);
                note_capture_pipeline(id(), stage.entry->name);
                note_probe_pipeline(id(), stage.entry->name);
                if (!tag.empty() && stage.entry->name.find(tag) != std::string::npos) {
                    std::lock_guard lock(debug_tagged_mutex());
                    debug_tagged()[id()] += stage.entry->name + " ";
                }
            }
            if (stage.entry->binding_count) {
                if (!device_.bindless) {
                    std::fprintf(stderr, "[rt] d3d12: %s uses set-0 bindings; the device has no bindless set 0\n",
                                 stage.entry->name.c_str());
                    return E_NOTIMPL;
                }
                uses_bindless = true;
                register_literal_samplers(device_, *stage.entry);
            }
            if (stage.bit == VK_SHADER_STAGE_MESH_BIT_EXT) {
                // The SPIR-V's output arrays are sized from PSV0 (the index's max_vertices / max_primitives); Vulkan
                // has no per-pipeline limit to set, so a mesh shader beyond the device's is refused here
                // (docs/d3d12_vulkan.md, "Pipelines").
                const VkPhysicalDeviceMeshShaderPropertiesEXT& limits = device_.mesh_limits();
                const auto& n = stage.entry->local_size;
                if (stage.entry->max_vertices > limits.maxMeshOutputVertices ||
                    stage.entry->max_primitives > limits.maxMeshOutputPrimitives ||
                    n[0] > limits.maxMeshWorkGroupSize[0] || n[1] > limits.maxMeshWorkGroupSize[1] ||
                    n[2] > limits.maxMeshWorkGroupSize[2] ||
                    std::uint64_t(n[0]) * n[1] * n[2] > limits.maxMeshWorkGroupInvocations) {
                    std::fprintf(stderr,
                                 "[rt] d3d12: %s needs %u vertices, %u primitives, %ux%ux%u threads; the device "
                                 "allows %u, %u, %u invocations\n",
                                 stage.entry->name.c_str(), stage.entry->max_vertices, stage.entry->max_primitives,
                                 n[0], n[1], n[2], limits.maxMeshOutputVertices, limits.maxMeshOutputPrimitives,
                                 limits.maxMeshWorkGroupInvocations);
                    return E_NOTIMPL;
                }
            }
            if (stage.entry->uses_code_base) {
                if (code_stage) {
                    log_once("two stages read their code base; one push-constant slot holds one (question 14)", 0);
                    return E_NOTIMPL;
                }
                code_stage = &stage;
            }
            // A PSO not built now needs only what the words say, not the words (SpirvMetaCache).
            const bool use_meta = SpirvMetaCache::enabled() && defer_stage_modules();
            const std::uint64_t stamp = use_meta ? library->spirv_stamp(*stage.entry) : 0;
            if (!use_meta || !SpirvMetaCache::get().find(stage.entry->name, stamp, stage.meta)) {
                stage.words = library->spirv(*stage.entry);
                if (stage.words.empty()) return E_FAIL;
                stage.meta = SpirvMetaCache::compute(stage.words, stamp);
                if (use_meta) SpirvMetaCache::get().store(stage.entry->name, stage.meta);
            }
            const pl6::conservative_raster::InnerCoverageRequirements inner{
                stage.meta.inner_valid, stage.meta.fully_covered, stage.meta.post_depth};
            if (!inner.valid) return E_INVALIDARG;
            if (inner.fully_covered &&
                (stage.bit != VK_SHADER_STAGE_FRAGMENT_BIT ||
                 device_.conservative_raster_tier != D3D12_CONSERVATIVE_RASTERIZATION_TIER_3 ||
                 (inner.post_depth && !device_.conservative_post_depth_coverage))) {
                log_once("FullyCoveredEXT needs an enabled Tier 3 shader ABI and device properties; stage", int(stage.bit));
                return E_NOTIMPL;
            }
        }
        // --f16-interp-fallback (SHADER-378): align/synthesize VS decoded f16 halves for this (VS, PS) pair before
        // creating the shader modules so colliding PS and high-param producers link within MoltenVK's 30 locations.
        // stages[] is {vs, gs, ps} since geometry shaders joined graphics PSOs (#2109): the PS is stages[2], and with a
        // GS the PS reads the GS's outputs, not the VS's, so the VS/PS halves link only applies without one.
        Stage& vs_stage = stages[0];
        Stage& gs_stage = stages[1];
        Stage& ps_stage = stages[2];
        // The words of a stage known only by its metadata, for an edit of them (or a module made now).
        const auto ensure_words = [&](Stage& stage) {
            if (!stage.entry || !stage.words.empty()) return true;
            stage.words = library->spirv(*stage.entry);
            return !stage.words.empty();
        };
        if (vs_stage.entry && ps_stage.entry && !ps_stage.entry->f16_halves.empty() && gs_stage.entry) {
            log_once("--f16-interp-fallback halves are linked VS->PS only; this PSO has a geometry shader", 0);
        }
        if (vs_stage.entry && ps_stage.entry && !gs_stage.entry && !ps_stage.entry->f16_halves.empty()) {
            std::string link_error;
            if (!ensure_words(vs_stage) || !ensure_words(ps_stage)) return E_FAIL;
            if (!pl6::link_f16_halves(vs_stage.words, *vs_stage.entry, ps_stage.words, *ps_stage.entry,
                                          &link_error)) {
                std::fprintf(stderr, "[rt] d3d12: %s\n", link_error.c_str());
                return E_FAIL;
            }
        }
        // PS inputs linked to the VS outputs by semantic (vk/spirv/ps_semantic_link.h): the translator numbers PS inputs by
        // attribute and VS outputs by parameter, which agree only when the pair orders its interpolants alike.
        // PROJECTL6_PS_SEMANTIC_LINK=0 keeps the translated Locations. A pair whose links are the identity is not
        // touched; one whose semantics are unknown is left as translated and named once.
        if (vs_stage.entry && ps_stage.entry && !gs_stage.entry && vs_stage.bit == VK_SHADER_STAGE_VERTEX_BIT &&
            vs_stage.code.pShaderBytecode && ps_stage.code.pShaderBytecode) {
            static const bool semantic_link = [] {
                const char* v = pl6_env::getenv("PROJECTL6_PS_SEMANTIC_LINK");
                return !(v && v[0] == '0');
            }();
            static std::mutex link_log_mutex;
            static std::set<std::string> link_logged;
            static unsigned link_unknown_logged = 0;
            // Once per pair; pairs left as translated are named up to 64 times, then once more to say so.
            const auto first_time = [&](bool unknown) {
                std::lock_guard lock(link_log_mutex);
                if (link_logged.size() >= 4096 ||
                    !link_logged.insert(vs_stage.entry->name + "|" + ps_stage.entry->name).second)
                    return false;
                if (!unknown) return true;
                if (++link_unknown_logged == 65)
                    std::fprintf(stderr, "[rt] ps-link: further pairs left as translated are not named\n");
                return link_unknown_logged <= 64;
            };
            const auto bytes = [](const D3D12_SHADER_BYTECODE& c) {
                return std::span<const std::uint8_t>(static_cast<const std::uint8_t*>(c.pShaderBytecode),
                                                     c.BytecodeLength);
            };
            if (semantic_link && vs_stage.entry->f16_halves.empty() && ps_stage.entry->f16_halves.empty()) {
                const pl6::ps_link::Plan link =
                    pl6::ps_link::plan(bytes(vs_stage.code), vs_stage.fssm, bytes(ps_stage.code), ps_stage.fssm);
                std::string why = link.why;
                if (link.kind == pl6::ps_link::Plan::Kind::remap) {
                    if (!ensure_words(vs_stage) || !ensure_words(ps_stage)) return E_FAIL;
                    std::vector<std::uint32_t> words = ps_stage.words;
                    std::uint32_t changed = 0;
                    if (pl6::ps_link::apply(words, vs_stage.words, link, changed, why)) {
                        ps_stage.words = std::move(words);
                        if (first_time(false))
                            std::fprintf(stderr, "[rt] ps-link: remapped %u inputs for VS %s / PS %s\n", changed,
                                         vs_stage.entry->name.c_str(), ps_stage.entry->name.c_str());
                        why.clear();
                    }
                }
                if (!why.empty() && first_time(true))
                    std::fprintf(stderr, "[rt] ps-link: VS %s / PS %s left as translated: %s\n",
                                 vs_stage.entry->name.c_str(), ps_stage.entry->name.c_str(), why.c_str());
            }
        }
        // A stage that declares a storage image or buffer it may write needs a device feature outside compute
        // (vk/spirv/spirv_stores.h). Without it the pipeline would be created all the same and break
        // VUID-RuntimeSpirv-NonWritable-06340 / -06341, so the PSO is refused here with the stage named.
        for (const Stage& stage : stages) {
            if (!stage.entry) continue;
            const bool pixel = stage.bit == VK_SHADER_STAGE_FRAGMENT_BIT;
            const VkBool32 allowed = pixel ? device_.info.features.fragmentStoresAndAtomics
                                           : device_.info.features.vertexPipelineStoresAndAtomics;
            if (allowed || !stage.meta.writable_storage) continue;
            std::fprintf(stderr,
                         "[rt] d3d12: %s (%s) writes a storage image or buffer, which needs the Vulkan feature %s; "
                         "the device does not have it enabled, so the pipeline is refused\n",
                         stage.entry->name.c_str(), stage.name,
                         pixel ? "fragmentStoresAndAtomics" : "vertexPipelineStoresAndAtomics");
            return E_NOTIMPL;
        }
        std::uint32_t e5_packed_locations = 0;  // PROJECTL6_E5_RENDER_TARGET: R9G9B9E5 locations given R32_UINT attachments
        for (Stage& stage : stages) {
            if (!stage.entry) continue;
            // After the f16 link above, which can also edit the pixel shader's words.
            if (depth24_fragment && stage.bit == VK_SHADER_STAGE_FRAGMENT_BIT) {
                if (!ensure_words(stage)) return E_FAIL;
                std::string why;
                std::vector<std::uint32_t> patched = pl6::depth24_patch_fragment(stage.words, depth24_bias, why);
                if (patched.empty()) {
                    std::fprintf(stderr, "[rt] d3d12: %s keeps float depth on a D24 target stored as D32: %s\n",
                                 stage.entry->name.c_str(), why.c_str());
                    depth24_fragment = false;
                } else {
                    stage.words = std::move(patched);
                }
            }
            // A8_UNORM targets are R8_UNORM images, which keep the output's .x; D3D stores .w there. The pixel shader
            // is edited to move .w into .x for those locations (vk/spirv/a8_target_fragment.h); the blend state follows
            // below. PROJECTL6_A8_TARGET_W=0 turns this off.
            if (stage.bit == VK_SHADER_STAGE_FRAGMENT_BIT) {
                static const bool a8_w = [] {
                    const char* v = pl6_env::getenv("PROJECTL6_A8_TARGET_W");
                    return !(v && v[0] == '0');
                }();
                std::uint32_t a8_locations = 0;
                for (UINT i = 0; i < desc.NumRenderTargets && i < 8; ++i)
                    if (desc.RTVFormats[i] == DXGI_FORMAT_A8_UNORM) a8_locations |= 1u << i;
                if (a8_w && a8_locations) {
                    if (!ensure_words(stage)) return E_FAIL;
                    std::string why;
                    std::uint32_t done = 0;
                    std::vector<std::uint32_t> patched =
                        pl6::a8_target_patch_fragment(stage.words, a8_locations, done, why);
                    static std::atomic<int> shown{0};
                    const bool show = shown.fetch_add(1, std::memory_order_relaxed) < 32;
                    if (patched.empty()) {
                        if (show)
                            std::fprintf(stderr, "[rt] d3d12: %s draws into an A8 target but keeps .x there: %s\n",
                                         stage.entry->name.c_str(), why.c_str());
                    } else {
                        stage.words = std::move(patched);
                        if (show)
                            std::fprintf(stderr, "[rt] d3d12: %s writes .w to its A8 target(s) (locations 0x%x)\n",
                                         stage.entry->name.c_str(), done);
                    }
                }
            }
            // PROJECTL6_E5_RENDER_TARGET (default on): an R9G9B9E5_SHAREDEXP location whose targets are R32_UINT images (no
            // E5B9G9R9 attachment on the GPU, texture_format) gets the RGB9E5 packing of the shader's colour as a uint
            // output (vk/spirv/e5_target_fragment.h), and an R32_UINT attachment below. Packed bits cannot blend: such a
            // location keeps no attachment, loudly. Off (=0): no attachment at all, as before.
            if (stage.bit == VK_SHADER_STAGE_FRAGMENT_BIT && pl6_e5_render_target() &&
                !device_.color_attachment_usable(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32)) {
                std::uint32_t e5_locations = 0;
                for (UINT i = 0; i < desc.NumRenderTargets && i < 8; ++i) {
                    if (desc.RTVFormats[i] != DXGI_FORMAT_R9G9B9E5_SHAREDEXP) continue;
                    const D3D12_RENDER_TARGET_BLEND_DESC& b =
                        desc.BlendState.RenderTarget[desc.BlendState.IndependentBlendEnable ? i : 0];
                    if (b.BlendEnable || b.LogicOpEnable) {
                        static std::atomic<int> shown{0};
                        if (shown.fetch_add(1, std::memory_order_relaxed) < 32)
                            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_RENDER_TARGET: %s BLENDS into R9G9B9E5 location %u "
                                         "(blend %d logic %d src %d dst %d op %d): packed RGB9E5 cannot blend, the "
                                         "location is written nowhere\n", stage.entry->name.c_str(), i,
                                         int(b.BlendEnable), int(b.LogicOpEnable), int(b.SrcBlend), int(b.DestBlend),
                                         int(b.BlendOp));
                        continue;
                    }
                    e5_locations |= 1u << i;
                }
                if (e5_locations) {
                    if (!ensure_words(stage)) return E_FAIL;
                    std::string why;
                    std::uint32_t done = 0;
                    std::vector<std::uint32_t> patched =
                        pl6::e5_target_patch_fragment(stage.words, e5_locations, done, why);
                    static std::atomic<int> shown{0};
                    const bool show = shown.fetch_add(1, std::memory_order_relaxed) < 64;
                    if (patched.empty()) {
                        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_RENDER_TARGET: %s draws into R9G9B9E5 location(s) "
                                     "0x%x but cannot pack them (written nowhere): %s\n", stage.entry->name.c_str(),
                                     e5_locations, why.c_str());
                    } else {
                        stage.words = std::move(patched);
                        e5_packed_locations = done;
                        console_e5_pipeline_packed(id());  // a draw into a noted E5 target checks it
                        if (show)
                            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_RENDER_TARGET: %s packs RGB9E5 into its R32_UINT "
                                         "target(s) (locations 0x%x)\n", stage.entry->name.c_str(), done);
                    }
                }
            }
            // PROJECTL6_DUAL_SOURCE (default on; =0: as before): target 0 blends with SRC1 factors (the console's
            // CB_BLEND0_CONTROL 0xf1010f01 of the tile-classified lighting: ONE + dst * SRC1), so the shader's
            // Location 1 output is target 0's second source: it becomes Location 0 Index 1
            // (vk/spirv/dual_source_fragment.h). Without it the second export went to an attachment that is not there
            // (or to rt1) and the blend read an undefined SRC1: what the HDR target held was erased.
            if (stage.bit == VK_SHADER_STAGE_FRAGMENT_BIT && desc.NumRenderTargets) {
                static const bool dual_on = [] {
                    const char* v = pl6_env::getenv("PROJECTL6_DUAL_SOURCE");
                    return !(v && v[0] == '0');
                }();
                const D3D12_RENDER_TARGET_BLEND_DESC& b0 = desc.BlendState.RenderTarget[0];
                const auto src1 = [](D3D12_BLEND f) {
                    return f == D3D12_BLEND_SRC1_COLOR || f == D3D12_BLEND_INV_SRC1_COLOR ||
                           f == D3D12_BLEND_SRC1_ALPHA || f == D3D12_BLEND_INV_SRC1_ALPHA;
                };
                if (dual_on && b0.BlendEnable &&
                    (src1(b0.SrcBlend) || src1(b0.DestBlend) || src1(b0.SrcBlendAlpha) || src1(b0.DestBlendAlpha))) {
                    if (!ensure_words(stage)) return E_FAIL;
                    std::string why, note;
                    std::vector<std::uint32_t> patched = pl6::dual_source_patch_fragment(stage.words, why, note);
                    static std::atomic<unsigned> dual_patched{0}, dual_kept{0};
                    if (patched.empty()) {
                        const unsigned n = dual_kept.fetch_add(1, std::memory_order_relaxed) + 1;
                        if (n <= 16 || (n & (n - 1)) == 0)
                            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_DUAL_SOURCE: %s blends with SRC1 but keeps its "
                                         "outputs: %s (#%u)\n", stage.entry->name.c_str(), why.c_str(), n);
                    } else {
                        stage.words = std::move(patched);
                        const unsigned n = dual_patched.fetch_add(1, std::memory_order_relaxed) + 1;
                        if (n <= 16 || (n & (n - 1)) == 0 || !note.empty())
                            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_DUAL_SOURCE: %s: its Location 1 output is target "
                                         "0's second source (Location 0 Index 1), %u pipelines so far, %u render "
                                         "target(s)%s%s\n", stage.entry->name.c_str(), n, desc.NumRenderTargets,
                                         note.empty() ? "" : "; ", note.c_str());
                    }
                }
            }
            VkShaderModule module = VK_NULL_HANDLE;
            if (defer_stage_modules()) {
                // Not built now (formats from the bound targets, or lazy): build() makes the module from its source
                // when the pipeline is first built. Run 13 made ~90k modules here only to drop them at once (11 s
                // of vkCreateShaderModule in the first minute).
                modules_dropped_ = true;
            } else {
                if (!ensure_words(stage)) return E_FAIL;
                {
                    DriverTimer timer(0);
                    if (device_.create_module(stage.words.data(), stage.words.size(), module) != VK_SUCCESS)
                        return E_FAIL;
                }
                pl6::gpu_checkpoints::name_module(module, stage.entry->name);
                if (stage.entry->emulated()) pl6::gpu_times::note_emulated(stage.entry->name);  // PROJECTL6_GPU_TIMES
                modules_.push_back(module);
            }
            {
                // Where the words come from for later builds (drop_modules): the library when unchanged. The PSO
                // journal names the module the same way (its words only when edited for this PSO).
                StageSource source;
                source.name = stage.entry->name;
                if ((drop_modules() || device_.pso_keys()) && stage.words.empty()) {
                    // Known by its metadata only: the words are the library's, unedited.
                    if (drop_modules()) source.entry = stage.entry;
                    if (device_.pso_keys()) {
                        source.record.ref = {stage.meta.hash, stage.meta.words};
                        source.record.name = stage.entry->name;
                    }
                } else if (drop_modules() || device_.pso_keys()) {
                    const auto base = library->spirv_shared(*stage.entry);
                    const bool unchanged = base && *base == stage.words;
                    if (drop_modules()) {
                        if (unchanged) source.entry = stage.entry;
                        else source.words = std::make_shared<const std::vector<std::uint32_t>>(stage.words);
                    }
                    if (device_.pso_keys()) {
                        source.record.ref = {pl6::pso_journal::hash_words(stage.words),
                                             std::uint32_t(stage.words.size())};
                        source.record.name = stage.entry->name;
                        if (!unchanged)
                            source.record.words =
                                source.words ? source.words
                                             : std::make_shared<const std::vector<std::uint32_t>>(stage.words);
                    }
                }
                sources.push_back(std::move(source));
            }
            VkPipelineShaderStageCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            info.stage = stage.bit;
            info.module = module;
            info.pName = "main";
            subgroup_size_for(*stage.entry, required_sizes[stage_infos.size()], info);
            stage_infos.push_back(info);
        }
        if (depth24_fragment && !ps_stage.entry) {  // no pixel shader: a built-in one writes the depth
            const std::vector<std::uint32_t> words = pl6::depth24_depth_only_fragment(depth24_bias);
            VkShaderModule module = VK_NULL_HANDLE;
            if (words.empty() || device_.create_module(words.data(), words.size(), module) != VK_SUCCESS)
                return E_FAIL;
            modules_.push_back(module);
            {
                StageSource source;
                source.name = "depth24 depth-only fragment";
                if (drop_modules() || device_.pso_keys())
                    source.words = std::make_shared<const std::vector<std::uint32_t>>(words);
                if (device_.pso_keys())
                    source.record = {{pl6::pso_journal::hash_words(words), std::uint32_t(words.size())},
                                     source.name, source.words};
                sources.push_back(std::move(source));
            }
            VkPipelineShaderStageCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            info.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            info.module = module;
            info.pName = "main";
            stage_infos.push_back(info);
        }

        // Input layout -> vertex input, by semantic. A mesh pipeline has none.
        std::vector<VkVertexInputAttributeDescription> attributes;
        std::vector<VkVertexInputBindingDescription> bindings;
        std::vector<VkVertexInputBindingDivisorDescriptionEXT> divisors;
        std::uint32_t divisor_slots = 0;
        UINT slot_end[D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT] = {};
        for (UINT i = 0; !mesh && i < desc.InputLayout.NumElements; ++i) {
            const D3D12_INPUT_ELEMENT_DESC& element = desc.InputLayout.pInputElementDescs[i];
            if (element.InputSlot >= D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT) return E_INVALIDARG;
            VkFormat format;
            UINT bytes;
            if (!vertex_format(element.Format, format, bytes)) {
                log_once("vertex attribute format not supported yet:", element.Format);
                return E_INVALIDARG;
            }
            const UINT alignment = std::min(bytes, 4u);
            const UINT offset = element.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT
                                    ? (slot_end[element.InputSlot] + alignment - 1) / alignment * alignment
                                    : element.AlignedByteOffset;
            slot_end[element.InputSlot] = offset + bytes;
            const pl6::SignatureElement* input = nullptr;
            for (const auto& e : stages[0].entry->input_signature)
                if (e.system_value == 0 && e.semantic_index == element.SemanticIndex &&
                    equal_semantic(e.semantic, element.SemanticName))
                    input = &e;
            if (!input) continue;  // the shader does not read this element
            attributes.push_back({input->register_index, element.InputSlot, format, offset});
            const bool instance = element.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA;
            // Step rate 0: every instance reads element 0, which a stride of 0 gives (set at each draw).
            if (instance && element.InstanceDataStepRate == 0) graphics_.zero_step_slots |= 1u << element.InputSlot;
            if (instance && element.InstanceDataStepRate > 1) {
                if (!device_.info.vertex_attribute_divisor) {
                    log_once("instance step rates above 1 need vertexAttributeInstanceRateDivisor; rate",
                             int(element.InstanceDataStepRate));
                    return E_NOTIMPL;
                }
                if (!(divisor_slots & (1u << element.InputSlot))) {
                    divisor_slots |= 1u << element.InputSlot;
                    divisors.push_back({element.InputSlot, element.InstanceDataStepRate});
                }
            }
            if (!(graphics_.vertex_slots & (1u << element.InputSlot))) {
                graphics_.vertex_slots |= 1u << element.InputSlot;
                bindings.push_back({element.InputSlot, 0,  // stride: dynamic, from IASetVertexBuffers
                                    instance ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX});
            }
        }
        for (const auto& e : stages[0].entry->input_signature) {
            if (e.system_value) continue;
            const bool fed = std::any_of(attributes.begin(), attributes.end(),
                                         [&](const auto& a) { return a.location == e.register_index; });
            if (!fed) {  // D3D12 rejects an input layout that leaves a shader input unfed
                std::fprintf(stderr, "[rt] d3d12: the input layout does not feed %s%u (register %u)\n",
                             e.semantic.c_str(), e.semantic_index, e.register_index);
                return E_INVALIDARG;
            }
        }
        VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        switch (mesh ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE : desc.PrimitiveTopologyType) {  // mesh: not used
        case D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT: assembly.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; break;
        case D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE: assembly.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; break;
        case D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE: assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; break;
        default:
            // An Xbox-only topology type (run 12: 19, two PSOs refused with E_INVALIDARG and their draws dropped). The
            // draw's own topology (IASetPrimitiveTopology, rectangle lists through vk/spirv/rect_list_gs.h) decides at draw
            // time; the PSO takes triangles. PROJECTL6_TOPOLOGY_TYPE_REFUSE=1 restores the refusal.
            if (int(desc.PrimitiveTopologyType) >= 16 &&
                !(pl6_env::GetA("PROJECTL6_TOPOLOGY_TYPE_REFUSE", nullptr, 0) > 0)) {
                log_once("an Xbox primitive topology type is taken as triangles:", desc.PrimitiveTopologyType);
                assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                break;
            }
            log_once("primitive topology type not supported:", desc.PrimitiveTopologyType);
            return E_INVALIDARG;
        }
        if (!mesh) {  // a mesh PSO has no index buffer: its strip cut is ignored
            if (desc.IBStripCutValue != D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED &&
                desc.IBStripCutValue != D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF &&
                desc.IBStripCutValue != D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF) {
                log_once("index-buffer strip cut value not supported:", desc.IBStripCutValue);
                return E_INVALIDARG;
            }
            graphics_.strip_cut = desc.IBStripCutValue;
        }

        const D3D12_RASTERIZER_DESC& r = desc.RasterizerState;
        if (r.ConservativeRaster != D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF &&
            r.ConservativeRaster != D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON) return E_INVALIDARG;
        if (r.ConservativeRaster == D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON) {
            if (device_.conservative_raster_tier == D3D12_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED) {
                log_once("conservative rasterization needs enabled VK_EXT_conservative_rasterization and Tier 1 precision", 1);
                return E_INVALIDARG;
            }
            if (r.FillMode != D3D12_FILL_MODE_SOLID ||
                desc.PrimitiveTopologyType != D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE) return E_INVALIDARG;
            // Target-independent rasterization is a separate pipeline path; do not silently ignore its count.
            if (r.ForcedSampleCount) return E_NOTIMPL;
        }
        VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        raster.polygonMode = r.FillMode == D3D12_FILL_MODE_WIREFRAME ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
        raster.cullMode = r.CullMode == D3D12_CULL_MODE_FRONT  ? VK_CULL_MODE_FRONT_BIT
                          : r.CullMode == D3D12_CULL_MODE_BACK ? VK_CULL_MODE_BACK_BIT
                                                               : VK_CULL_MODE_NONE;
        // Diagnostic: PROJECTL6_CULL_NONE=1 draws both faces of everything (a winding error then shows as pixels).
        static const bool cull_none = pl6_env::GetA("PROJECTL6_CULL_NONE", nullptr, 0) > 0;
        if (cull_none) raster.cullMode = VK_CULL_MODE_NONE;
        // With the negative-height viewport, framebuffer winding matches D3D12's screen-space winding.
        raster.frontFace = r.FrontCounterClockwise ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
        // The D24-as-D32 pixel stage applies the bias itself, in D24 units (depth24_fragment above): the
        // rasterizer's bias stays off and zero, so its clamp needs no depthBiasClamp feature either.
        raster.depthBiasEnable = !depth24_fragment && (r.DepthBias || r.SlopeScaledDepthBias != 0.0f);
        if (raster.depthBiasEnable) {
            raster.depthBiasConstantFactor = float(r.DepthBias);
            raster.depthBiasClamp = r.DepthBiasClamp;
            raster.depthBiasSlopeFactor = r.SlopeScaledDepthBias;
        }
        raster.lineWidth = 1.0f;
        // No depth clipping: fragments outside the viewport's depth range are kept and their depth clamped to it, as
        // D3D12 clamps output depth to MinDepth..MaxDepth anyway (needs depthClamp, checked below).
        raster.depthClampEnable = r.DepthClipEnable ? VK_FALSE : VK_TRUE;

        VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        multisample.rasterizationSamples = VkSampleCountFlagBits(samples);
        const VkSampleMask sample_mask = desc.SampleMask;
        multisample.pSampleMask = &sample_mask;
        multisample.alphaToCoverageEnable = desc.BlendState.AlphaToCoverageEnable;

        const D3D12_DEPTH_STENCIL_DESC& ds = desc.DepthStencilState;
        VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depth.depthTestEnable = ds.DepthEnable;
        depth.depthWriteEnable = ds.DepthEnable && ds.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL;
        depth.depthCompareOp = compare_op(ds.DepthFunc);
        depth.stencilTestEnable = ds.StencilEnable;
        depth.front = stencil_face(ds.FrontFace, ds.StencilReadMask, ds.StencilWriteMask);
        depth.back = stencil_face(ds.BackFace, ds.StencilReadMask, ds.StencilWriteMask);

        std::vector<VkPipelineColorBlendAttachmentState> blends(desc.NumRenderTargets);
        for (UINT i = 0; i < desc.NumRenderTargets; ++i) {
            const D3D12_RENDER_TARGET_BLEND_DESC& b =
                desc.BlendState.RenderTarget[desc.BlendState.IndependentBlendEnable ? i : 0];
            blends[i].blendEnable = b.BlendEnable;
            blends[i].srcColorBlendFactor = blend_factor(b.SrcBlend);
            blends[i].dstColorBlendFactor = blend_factor(b.DestBlend);
            blends[i].colorBlendOp = blend_op(b.BlendOp);
            blends[i].srcAlphaBlendFactor = blend_factor(b.SrcBlendAlpha);
            blends[i].dstAlphaBlendFactor = blend_factor(b.DestBlendAlpha);
            blends[i].alphaBlendOp = blend_op(b.BlendOpAlpha);
            blends[i].colorWriteMask = b.RenderTargetWriteMask & 0xf;  // R, G, B, A in both APIs
            // A8_UNORM targets are R8_UNORM images (as A8 textures are): the A write bit becomes the R bit. The pixel
            // shader delivers its .w in .x for them (a8_target_patch_fragment above), so R is blended as D3D blends
            // the alpha: the colour equation takes the alpha factors and op. In that slot an alpha factor reads the
            // same value through its colour twin where the alpha would not: the destination's "alpha" is R (an R8
            // image reads A as 1) and the blend constant's is .a; SRC_ALPHA_SAT is 1 for alpha in D3D.
            if (desc.RTVFormats[i] == DXGI_FORMAT_A8_UNORM) {
                static const bool a8_w = [] {
                    const char* v = pl6_env::getenv("PROJECTL6_A8_TARGET_W");
                    return !(v && v[0] == '0');
                }();
                if (b.RenderTargetWriteMask & D3D12_COLOR_WRITE_ENABLE_ALPHA)
                    blends[i].colorWriteMask |= VK_COLOR_COMPONENT_R_BIT;
                // D3D writes only alpha to an A8 target: a mask of R, G, B without A writes nothing there. Keeping
                // the title's R bit then let such a draw (a colour pass that also binds the mask target) write its
                // .w into the stored mask; R follows the A bit alone.
                else if (a8_w)
                    blends[i].colorWriteMask &= ~VkColorComponentFlags(VK_COLOR_COMPONENT_R_BIT);
                if (a8_w) {
                    const auto as_colour = [](VkBlendFactor f) {
                        switch (f) {
                        case VK_BLEND_FACTOR_SRC_COLOR: return VK_BLEND_FACTOR_SRC_ALPHA;
                        case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                        case VK_BLEND_FACTOR_DST_ALPHA: return VK_BLEND_FACTOR_DST_COLOR;
                        case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
                        case VK_BLEND_FACTOR_CONSTANT_COLOR: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
                        case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
                        case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE: return VK_BLEND_FACTOR_ONE;
                        case VK_BLEND_FACTOR_SRC1_COLOR: return VK_BLEND_FACTOR_SRC1_ALPHA;
                        case VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
                        default: return f;  // DST_COLOR (R, the stored alpha), SRC_ALPHA, ONE, ZERO, ...
                        }
                    };
                    blends[i].srcColorBlendFactor = as_colour(blends[i].srcAlphaBlendFactor);
                    blends[i].dstColorBlendFactor = as_colour(blends[i].dstAlphaBlendFactor);
                    blends[i].colorBlendOp = blends[i].alphaBlendOp;
                }
            }
            // B8G8R8X8 has no alpha, so blending reads destination alpha as 1 there (WARP and AMD's D3D12 driver),
            // where its BGRA8 Vulkan image would read the X byte. For colour SRC_ALPHA_SAT is min(As, 1 - Ad), so 0;
            // for alpha it is 1 in both APIs already.
            if (alpha_unused(desc.RTVFormats[i])) {
                const auto dest_alpha_one = [](VkBlendFactor& factor, bool colour) {
                    if (factor == VK_BLEND_FACTOR_DST_ALPHA) factor = VK_BLEND_FACTOR_ONE;
                    else if (factor == VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA) factor = VK_BLEND_FACTOR_ZERO;
                    else if (colour && factor == VK_BLEND_FACTOR_SRC_ALPHA_SATURATE) factor = VK_BLEND_FACTOR_ZERO;
                };
                dest_alpha_one(blends[i].srcColorBlendFactor, true);
                dest_alpha_one(blends[i].dstColorBlendFactor, true);
                dest_alpha_one(blends[i].srcAlphaBlendFactor, false);
                dest_alpha_one(blends[i].dstAlphaBlendFactor, false);
            }
            // PROJECTL6_E5_RENDER_TARGET: the packed word is R of an R32_UINT attachment (blending off, checked above). Any
            // of R, G, B writes it: the channels share their exponent, so a partial mask has no exact equivalent.
            if (i < 32 && (e5_packed_locations >> i & 1u)) {
                blends[i].blendEnable = VK_FALSE;
                const UINT mask = b.RenderTargetWriteMask & 0x7;
                blends[i].colorWriteMask = mask ? VK_COLOR_COMPONENT_R_BIT : 0;
                if (mask && mask != 0x7)
                    log_once("PROJECTL6_E5_RENDER_TARGET: a partial R9G9B9E5 write mask writes the whole packed texel; mask",
                             int(b.RenderTargetWriteMask));
            }
        }
        if (frame_dump_configured()) {
            char text[160];
            // The depth-stencil state (agent N, run 109's first NaN): DSV format, depth test, function and write,
            // stencil test, masks and the front face's function and operations.
            std::snprintf(text, sizeof text, "ds:fmt%d,depth%d(func%d,write%d),stencil%d(r%02x,w%02x,f%d,pass%d,fail%d,zfail%d)",
                          int(desc.DSVFormat), int(ds.DepthEnable), int(ds.DepthFunc), int(ds.DepthWriteMask),
                          int(ds.StencilEnable), unsigned(ds.StencilReadMask), unsigned(ds.StencilWriteMask),
                          int(ds.FrontFace.StencilFunc), int(ds.FrontFace.StencilPassOp),
                          int(ds.FrontFace.StencilFailOp), int(ds.FrontFace.StencilDepthFailOp));
            note_pipeline_info(id(), text);
            // The rasterizer (a zero-fragment draw: culling, winding, depth clip) and the sample mask.
            std::snprintf(text, sizeof text, "rs:fill%d,cull%d,ccw%d,clip%d,bias%d/%g,samples%u,mask%x",
                          int(r.FillMode), int(r.CullMode), int(r.FrontCounterClockwise), int(r.DepthClipEnable),
                          int(r.DepthBias), double(r.SlopeScaledDepthBias), unsigned(samples), unsigned(desc.SampleMask));
            note_pipeline_info(id(), text);
            for (std::size_t i = 0; i < blends.size(); ++i) {
                // A PSO whose formats come from the bound targets (library pipelines): its desc formats are
                // placeholders, "fmt=bound;descN"; the variant built for the draw is noted with its formats (post_format_variant).
                std::snprintf(text, sizeof text, "rt%zu:fmt%s%d,blend%u(%d,%d,%d/%d,%d,%d),mask%x", i,
                              pl6::pso_formats_from_targets_hint ? "=bound;desc" : "", int(desc.RTVFormats[i]),
                              unsigned(blends[i].blendEnable),
                              int(blends[i].srcColorBlendFactor), int(blends[i].dstColorBlendFactor),
                              int(blends[i].colorBlendOp), int(blends[i].srcAlphaBlendFactor),
                              int(blends[i].dstAlphaBlendFactor), int(blends[i].alphaBlendOp),
                              unsigned(blends[i].colorWriteMask));
                note_pipeline_info(id(), text);
            }
        }
        if (pl6_env::GetA("PROJECTL6_TRACE_BLEND", nullptr, 0) > 0) {  // diagnostic: each PSO's blend state
            static std::atomic<int> shown{0};
            if (shown.fetch_add(1, std::memory_order_relaxed) < 4000) {
                if (blends.empty())
                    std::fprintf(stderr, "[rt] d3d12: PSO %p blend: no render targets\n", static_cast<void*>(this));
                for (std::size_t i = 0; i < blends.size(); ++i)
                    std::fprintf(stderr, "[rt] d3d12: PSO %p blend rt %zu/%u: enable %u src %d dst %d op %d "
                                 "srcA %d dstA %d opA %d mask 0x%x format %d\n",
                                 static_cast<void*>(this), i, desc.NumRenderTargets, unsigned(blends[i].blendEnable),
                                 int(blends[i].srcColorBlendFactor), int(blends[i].dstColorBlendFactor),
                                 int(blends[i].colorBlendOp), int(blends[i].srcAlphaBlendFactor),
                                 int(blends[i].dstAlphaBlendFactor), int(blends[i].alphaBlendOp),
                                 unsigned(blends[i].colorWriteMask), int(desc.RTVFormats[i]));
            }
        }
        VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        blend.attachmentCount = std::uint32_t(blends.size());
        blend.pAttachments = blends.data();
        // A logic op replaces blending for every target in Vulkan (one per pipeline), and D3D12 takes it from
        // RenderTarget[0]. Vulkan applies it to integer and normalized formats and skips float ones.
        const D3D12_RENDER_TARGET_BLEND_DESC& first = desc.BlendState.RenderTarget[0];
        if (desc.NumRenderTargets && first.LogicOpEnable) {
            if (unsigned(first.LogicOp) > D3D12_LOGIC_OP_OR_INVERTED) return E_INVALIDARG;
            blend.logicOpEnable = VK_TRUE;
            blend.logicOp = logic_op(first.LogicOp);
        }

        // State that needs a Vulkan feature the device did not enable (VulkanDeviceInfo::features) is refused, rather
        // than handed to the driver against the spec.
        const VkPhysicalDeviceFeatures& features = device_.info.features;
        const auto refuse = [&](const char* what, int value) {
            log_once(what, value);
            return E_NOTIMPL;
        };
        if (raster.polygonMode != VK_POLYGON_MODE_FILL && !features.fillModeNonSolid)
            return refuse("wireframe fill needs fillModeNonSolid, which the device lacks; fill mode", r.FillMode);
        if (raster.depthBiasEnable && raster.depthBiasClamp != 0.0f && !features.depthBiasClamp)
            return refuse("a depth-bias clamp needs depthBiasClamp, which the device lacks; clamp x1000",
                          int(raster.depthBiasClamp * 1000));
        for (std::size_t i = 1; i < blends.size(); ++i)
            if (std::memcmp(&blends[i], &blends[0], sizeof(blends[0])) != 0 && !features.independentBlend)
                return refuse("per-render-target blend state needs independentBlend, which the device lacks; target",
                              int(i));
        const auto src1 = [](VkBlendFactor f) {
            return f == VK_BLEND_FACTOR_SRC1_COLOR || f == VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR ||
                   f == VK_BLEND_FACTOR_SRC1_ALPHA || f == VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
        };
        for (const auto& b : blends)
            if (b.blendEnable && !features.dualSrcBlend &&
                (src1(b.srcColorBlendFactor) || src1(b.dstColorBlendFactor) || src1(b.srcAlphaBlendFactor) ||
                 src1(b.dstAlphaBlendFactor)))
                return refuse("SRC1 blend factors need dualSrcBlend, which the device lacks; factor",
                              int(b.srcColorBlendFactor));
        if (blend.logicOpEnable && !features.logicOp)
            return refuse("logic ops need logicOp, which the device lacks; op", int(first.LogicOp));
        if (raster.depthClampEnable && !features.depthClamp)
            return refuse("DepthClipEnable = FALSE needs depthClamp, which the device lacks; flag", 0);
        if (depth_bounds_request_ && depth_bounds_on()) {
            if (features.depthBounds) {
                depth.depthBoundsTestEnable = VK_TRUE;
                depth.minDepthBounds = 0.0f;
                depth.maxDepthBounds = 1.0f;
                graphics_.depth_bounds = true;
            } else {
                log_once("a PSO's depth-bounds test is dropped: the device has no depthBounds feature; PSOs", 1);
            }
        }

        graphics_.color_formats.assign(desc.NumRenderTargets, VK_FORMAT_UNDEFINED);
        for (UINT i = 0; i < desc.NumRenderTargets; ++i) {
            if (desc.RTVFormats[i] == DXGI_FORMAT_UNKNOWN) continue;
            graphics_.color_formats[i] =
                vulkan_format(desc.RTVFormats[i] == DXGI_FORMAT_A8_UNORM ? DXGI_FORMAT_R8_UNORM : desc.RTVFormats[i],
                              false).format;
            if (graphics_.color_formats[i] == VK_FORMAT_A4R4G4B4_UNORM_PACK16 &&
                !device_.color_attachment_usable(graphics_.color_formats[i]))
                graphics_.color_formats[i] = VK_FORMAT_R8G8B8A8_UNORM;  // as texture_format stores the target
            if (graphics_.color_formats[i] == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 && (e5_packed_locations >> i & 1u) &&
                !device_.color_attachment_usable(graphics_.color_formats[i])) {
                // PROJECTL6_E5_RENDER_TARGET: the pixel shader packs RGB9E5 into a uint (above); the target's R32_UINT image
                // is the attachment.
                graphics_.color_formats[i] = VK_FORMAT_R32_UINT;
                continue;
            }
            if (graphics_.color_formats[i] == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 &&
                !device_.color_attachment_usable(graphics_.color_formats[i])) {
                // Its targets are R32_UINT images with null render-target views (texture_format): no attachment.
                log_once("R9G9B9E5_SHAREDEXP render-target location without E5B9G9R9 attachments: written nowhere; "
                         "location",
                         int(i));
                graphics_.color_formats[i] = VK_FORMAT_UNDEFINED;
                continue;
            }
            if (graphics_.color_formats[i] == VK_FORMAT_UNDEFINED) {
                log_once("render-target format not supported yet:", desc.RTVFormats[i]);
                return E_INVALIDARG;
            }
        }
        if (desc.DSVFormat != DXGI_FORMAT_UNKNOWN) {
            Format f = vulkan_format(desc.DSVFormat, true);
            if (f.format == VK_FORMAT_D24_UNORM_S8_UINT && !device_.depth_usable(f.format))
                f.format = VK_FORMAT_D32_SFLOAT_S8_UINT;  // as CreateCommittedResource does
            graphics_.depth_format = f.format;
            graphics_.depth_aspects = f.aspects;
        }
        if (samples > 1) {
            const auto& dinfo = device_.info;
            const bool has_color = std::any_of(graphics_.color_formats.begin(), graphics_.color_formats.end(),
                                               [](VkFormat f) { return f != VK_FORMAT_UNDEFINED; });
            const bool has_depth = graphics_.depth_format != VK_FORMAT_UNDEFINED;
            if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                    dinfo.get_instance_proc ? dinfo.get_instance_proc(dinfo.instance, "vkGetPhysicalDeviceProperties")
                                            : nullptr)) {
                VkPhysicalDeviceProperties props{};
                get_props(dinfo.physical, &props);
                VkSampleCountFlags supported = ~VkSampleCountFlags(0);
                if (has_color) supported &= props.limits.framebufferColorSampleCounts;
                if (has_depth && (graphics_.depth_aspects & VK_IMAGE_ASPECT_DEPTH_BIT))
                    supported &= props.limits.framebufferDepthSampleCounts;
                if (has_depth && (graphics_.depth_aspects & VK_IMAGE_ASPECT_STENCIL_BIT))
                    supported &= props.limits.framebufferStencilSampleCounts;
                if (!has_color && !has_depth) supported &= props.limits.framebufferNoAttachmentsSampleCounts;
                if (!(supported & samples)) {
                    log_once("multisample count not supported by framebuffer limits; samples", int(samples));
                    return E_INVALIDARG;
                }
            }
            if ((has_color || has_depth) && !device_.image_format_properties) {
                log_once("cannot query per-format multisample support; samples", int(samples));
                return E_INVALIDARG;
            }
            for (const VkFormat fmt : graphics_.color_formats) {
                if (fmt == VK_FORMAT_UNDEFINED) continue;
                VkImageFormatProperties img_props{};
                if (device_.image_format_properties(dinfo.physical, fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                                                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, &img_props) != VK_SUCCESS ||
                    !(img_props.sampleCounts & samples)) {
                    log_once("multisample count not supported by color attachment format; samples", int(samples));
                    return E_INVALIDARG;
                }
            }
            if (has_depth) {
                VkImageFormatProperties img_props{};
                if (device_.image_format_properties(dinfo.physical, graphics_.depth_format, VK_IMAGE_TYPE_2D,
                                                    VK_IMAGE_TILING_OPTIMAL,
                                                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0,
                                                    &img_props) != VK_SUCCESS ||
                    !(img_props.sampleCounts & samples)) {
                    log_once("multisample count not supported by depth/stencil attachment format; samples",
                             int(samples));
                    return E_INVALIDARG;
                }
            }
        }
        // Every stage this path accepts reads the user SGPRs, so the range covers the whole stage table, not only the
        // stages present. A stage added to the table (geometry, mesh) is covered without touching this.
        // (The geometry bit only where the device has the stage: a range may not name a stage it cannot run.)
        for (const Stage& stage : stages)
            if (stage.bit != VK_SHADER_STAGE_GEOMETRY_BIT || device_.info.features.geometryShader)
                graphics_.push_stages |= stage.bit;
        const VkPushConstantRange push{graphics_.push_stages, 0, sizeof(pl6::ShaderUserData)};
        recipe_.layout_key = {push.stageFlags, push.offset, push.size, uses_bindless};
        VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout_info.pushConstantRangeCount = 1;
        layout_info.pPushConstantRanges = &push;
        VkDescriptorSetLayout set0_layout = VK_NULL_HANDLE;
        if (uses_bindless) {
            set0_layout = device_.bindless->layout();
            layout_info.setLayoutCount = 1;
            layout_info.pSetLayouts = &set0_layout;
            graphics_.bindless_set = device_.bindless->set();
        }
        if (vk.vkCreatePipelineLayout(dev, &layout_info, nullptr, &graphics_.layout) != VK_SUCCESS) return E_FAIL;

        // Kept for variants: a draw that leaves a slot unbound needs this pipeline with that format undefined.
        graphics_.mesh = mesh;
        graphics_.name = &graphics_name_;
        recipe_.mesh = mesh;
        recipe_.stages = std::move(stage_infos);
        recipe_.sources = std::move(sources);
        recipe_.attributes = std::move(attributes);
        recipe_.bindings = std::move(bindings);
        recipe_.divisors = std::move(divisors);
        recipe_.assembly = assembly;
        recipe_.raster = raster;
        recipe_.conservative = r.ConservativeRaster == D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON;
        recipe_.multisample = multisample;
        graphics_.samples = samples;
        recipe_.sample_mask = sample_mask;
        recipe_.depth = depth;
        if (graphics_.depth_bounds) {  // named once each, the first 512 (32 shadow PSOs alone filled the old 32)
            static std::atomic<unsigned> named{0};
            if (named.fetch_add(1, std::memory_order_relaxed) < 512)
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_DEPTH_BOUNDS: a PSO with a depth-bounds test: %s\n",
                             graphics_name_.c_str());
        }
        // The deferred local lights (PSSpotLight / PSPointLight / PSCapsuleLight ...): their depth state, the first
        // 128, to see whether they bound the depth range they light (depth bounds) or rely on depth / stencil tests.
        if (graphics_name_.find("Light") != std::string::npos) {
            static std::atomic<unsigned> lights{0};
            if (lights.fetch_add(1, std::memory_order_relaxed) < 128)
                std::fprintf(stderr, "[rt] d3d12: light PSO %s: depth test %d write %d op %d, bounds %d (asked %d), "
                             "stencil %d (front func %d pass %d, back func %d)\n",
                             graphics_name_.c_str(), int(depth.depthTestEnable), int(depth.depthWriteEnable),
                             int(depth.depthCompareOp), int(depth.depthBoundsTestEnable), int(depth_bounds_request_),
                             int(depth.stencilTestEnable), int(depth.front.compareOp), int(depth.front.passOp),
                             int(depth.back.compareOp));
        }
        recipe_.blends = std::move(blends);
        recipe_.blend = blend;
        // The console's rectangle lists get a geometry stage at draw time (vk/spirv/rect_list_gs.h): only without a GS of
        // the PSO's own, on a device with the stage, and for a VS whose outputs it can copy.
        recipe_.rect_list = !mesh && !geometry && device_.info.features.geometryShader && vs_stage.entry &&
                            (vs_stage.words.empty()
                                 ? (recipe_.rect_outputs = vs_stage.meta.rect_outputs, vs_stage.meta.rect_ok)
                                 : pl6::rect_list::vertex_outputs(vs_stage.words, recipe_.rect_outputs));
        graphics_.rect_list = recipe_.rect_list;
        // The frame dump's draw line: whether a rectangle-list draw (topology 0x11) of this PSO is expanded.
        if (frame_dump_configured()) note_pipeline_info(id(), recipe_.rect_list ? "rectgs:yes" : "rectgs:no");
        // A PSO whose formats come from the bound targets (pipeline-library PSOs, device slot 57) is drawn only
        // through format_variant, so its base pipeline is not built: the title creates tens of thousands of them
        // in its first minute and building each here held its render thread past its GPU-hang timeout. Its
        // pipeline is built on first draw, once per target formats.
        static const bool lazy = [] {
            char v[8] = {};
            return pl6_env::GetA("PROJECTL6_LAZY_PIPELINES", v, sizeof v) && v[0] == '1';
        }();
        if (!pl6::pso_formats_from_targets_hint && lazy) {
            graphics_.lazy = true;  // built by the first draw that uses it (variant(0))
        } else if (!pl6::pso_formats_from_targets_hint) {
            graphics_.pipeline = build(0);
            if (!graphics_.pipeline) return E_FAIL;
        }
        drop_stage_modules();
        graphics_.variant = [this](std::uint32_t unbound) { return variant(unbound); };
        graphics_.variant_post = [this](std::uint32_t unbound) { post_variant(unbound); };
        if (pl6::pso_formats_from_targets_hint) {
            graphics_.formats_from_targets = true;
            graphics_.format_variant = [this](const std::vector<VkFormat>& colors, VkFormat depth, bool rect_list) {
                return format_variant(colors, depth, rect_list);
            };
            graphics_.format_variant_post = [this](const std::vector<VkFormat>& colors, VkFormat depth,
                                                   bool rect_list) { post_format_variant(colors, depth, rect_list); };
        }

        if (code_stage) {
            VkDeviceSize offset = 0;
            if (!device_.arena_allocate(code_stage->fssm.size(), 256, offset, DeviceState::arena_shader)) return E_OUTOFMEMORY;
            std::memcpy(device_.arena.mapped + offset, code_stage->fssm.data(), code_stage->fssm.size());
            code_bytes_ = code_stage->fssm.size();
            code_base_ = offset;
            graphics_.code_base = offset;
        }
        device_.context->add_graphics_pipeline(id(), graphics_);
        registered_ = true;
        is_graphics_ = true;
        return S_OK;
    }

    HRESULT create_compute(const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc) {
        auto& vk = device_.context->vk;
        const VkDevice dev = device_.info.device;
        if (!desc.CS.pShaderBytecode || !desc.CS.BytecodeLength) return E_INVALIDARG;
        if (!device_.arena.mapped) {
            log_once("pipelines need the GPU address arena (bufferDeviceAddress); stage", 0);
            return E_NOTIMPL;
        }
        if (!push_constants_fit()) return E_NOTIMPL;
        // The game's FSSM program, or the FidelityFX DLL's FSPX kind-6 program: in a DXBC container's ACCC part at
        // slot 62, bare from a slot-67 description (docs/fspx.md, "Run-time lookup").
        const pl6::ComputeProgram program = pl6::compute_program(
            {static_cast<const std::uint8_t*>(desc.CS.pShaderBytecode), desc.CS.BytecodeLength});
        if (program.kind == pl6::ComputeProgram::Kind::none) {
            log_once("compute shader bytecode holds no FSSM or FSPX program; bytes", int(desc.CS.BytecodeLength));
            return E_INVALIDARG;
        }
        const pl6::ShaderLibrary* library = device_.library();
        if (!library) return E_FAIL;
        // A binding-free entry wins over one with bindings for the same program (pick_entry).
        // An FSPX program from a container is matched on its kind-0 state too; a bare kind-6 program whose
        // translations differ is ambiguous without that state and is refused (program_candidates).
        bool ambiguous = false;
        const pl6::ShaderEntry* entry = pick_entry(library->program_candidates("cs", program, &ambiguous),
                                                       [](const pl6::ShaderEntry&) { return true; });
        bool stub = false;
        if (!entry) {
            const bool fspx = program.kind == pl6::ComputeProgram::Kind::fspx;
            if (ambiguous)
                std::fprintf(stderr, "[rt] d3d12: FSPX kind-6 program sha256 %s is ambiguous without its kind-0 "
                                     "state: its translations differ\n", pl6::sha256_hex(program.bytes).c_str());
            else {
                std::fprintf(stderr, "[rt] d3d12: no translated compute shader for %s sha256 %s\n",
                             fspx ? (program.state.empty() ? "FSPX kind-6" : "FSPX kind-6 and kind-0") : "FSSM",
                             pl6::sha256_hex(program.bytes).c_str());
                device_.dump_missing(
                    {fspx ? "fspx" : "fssm", "cs", fspx ? "FSPX" : "FSSM", "CS", pl6::sha256_hex(program.bytes),
                     {static_cast<const std::uint8_t*>(desc.CS.pShaderBytecode), desc.CS.BytecodeLength},
                     program.bytes, program.state});
            }
            if (!fspx || !fspx_stub()) return E_INVALIDARG;
            entry = &fspx_stub_entry();
            stub = true;
            static std::atomic<unsigned> stubs{0};
            std::fprintf(stderr, "[rt] d3d12: FSPX program sha256 %s gets an empty stub pipeline (#%u): its dispatches "
                                 "do nothing (PROJECTL6_FSPX_STUB=0: fail as before)\n",
                         pl6::sha256_hex(program.bytes).c_str(), stubs.fetch_add(1, std::memory_order_relaxed) + 1);
        }
        // Set 0 (bindless images, samplers, the descriptor hash table): the device keeps it, and a pipeline whose
        // shader declares bindings has it in its layout and has it bound at every dispatch.
        if (entry->binding_count && !device_.bindless) {
            std::fprintf(stderr, "[rt] d3d12: %s uses set-0 bindings; the device has no bindless set 0\n",
                         entry->name.c_str());
            return E_NOTIMPL;
        }
        if (entry->binding_count) register_literal_samplers(device_, *entry);
        // SHADER-309: a module over the device's maxComputeSharedMemorySize is invalid usage that spirv-val accepts
        // and RADV dies on (#1721); some drivers report 32768. Refuse it here instead of creating the pipeline.
        if (entry->lds_bytes) {
            const auto& dinfo = device_.info;
            if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                    dinfo.get_instance_proc ? dinfo.get_instance_proc(dinfo.instance, "vkGetPhysicalDeviceProperties")
                                            : nullptr)) {
                VkPhysicalDeviceProperties props{};
                get_props(dinfo.physical, &props);
                if (entry->lds_bytes > props.limits.maxComputeSharedMemorySize) {
                    std::fprintf(stderr,
                                 "[rt] d3d12: %s declares %u bytes of workgroup memory, over the device's "
                                 "maxComputeSharedMemorySize %u\n",
                                 entry->name.c_str(), unsigned(entry->lds_bytes),
                                 unsigned(props.limits.maxComputeSharedMemorySize));
                    return E_NOTIMPL;
                }
            }
        }
        // PROJECTL6_LAZY_DEFERRED_SPIRV (default on; =0 reads them now as before): a program deferred to its first
        // dispatch (PROJECTL6_LAZY_PIPELINES=1, PROJECTL6_LAZY_COMPUTE_WORDS, judged by its file's size) is not read and
        // gets no module here; build_compute reads the words and makes the module when it first builds it, as it
        // does after an LRU eviction. Runs 102/103 read 4.27 GB of SPIR-V and made 2640 modules in the boot.
        std::uint64_t deferred_bytes = 0;
        const bool defer_words = [&] {
            static const bool on = [] {
                char v[4] = {};
                return !(pl6_env::GetA("PROJECTL6_LAZY_DEFERRED_SPIRV", v, sizeof v) && v[0] == '0');
            }();
            static const bool lazy_on = [] {
                char v[8] = {};
                return pl6_env::GetA("PROJECTL6_LAZY_PIPELINES", v, sizeof v) && v[0] == '1';
            }();
            static const std::size_t min_words = [] {
                char v[32] = {};
                return pl6_env::GetA("PROJECTL6_LAZY_COMPUTE_WORDS", v, sizeof v)
                           ? static_cast<std::size_t>(std::strtoull(v, nullptr, 10))
                           : std::size_t{20000};
            }();
            if (!on || !lazy_on || stub) return false;
            if (heap_compact_native() && (entry->name.find("lib_cs_03141") != std::string::npos ||
                                          entry->name.find("lib_cs_03093") != std::string::npos))
                return false;
            return library->file_stamp(*entry, &deferred_bytes) != 0 && deferred_bytes / 4 >= min_words;
        }();
        static const std::vector<std::uint32_t> no_words;
        const std::shared_ptr<const std::vector<std::uint32_t>> shared_words =
            defer_words ? nullptr : stub ? empty_cs_words() : library->spirv_shared(*entry);
        const std::vector<std::uint32_t>& words = defer_words ? no_words : *shared_words;
        if (words.empty() && !defer_words) {
            std::fprintf(stderr, "[rt] d3d12: %s.spv is missing or not SPIR-V\n", entry->name.c_str());
            return E_FAIL;
        }

        // lib_cs_03141 (twin 03093) runs as vk/shaders/cs_heap_compact.comp, a native module with the same push
        // constants (s0..s31, heap base, code base) and the same reads and writes: the translated module never
        // finishes once one of its wave-divergent list walks runs (offline replay on an RTX 4060: a one-block heap
        // times out, both walks off runs in 0.2 ms), which lost the device in Series S/X runs 36-39.
        // PROJECTL6_CS_03141_NATIVE=0 keeps the translated module.
        const std::uint32_t* module_words = words.data();
        std::size_t module_count = words.size();
        if (heap_compact_native() &&
            (entry->name.find("lib_cs_03141") != std::string::npos ||
             entry->name.find("lib_cs_03093") != std::string::npos)) {
            const bool clock = device_.info.shader_device_clock;
            module_words = clock ? kHeapCompactClockSpv : kHeapCompactSpv;
            module_count = clock ? sizeof kHeapCompactClockSpv / sizeof kHeapCompactClockSpv[0]
                                 : sizeof kHeapCompactSpv / sizeof kHeapCompactSpv[0];
            static std::atomic<unsigned> shown{0};
            if (shown.fetch_add(1, std::memory_order_relaxed) < 8)
                std::fprintf(stderr, "[rt] d3d12: %s runs as the native heap-compaction module "
                                     "(cs_heap_compact.comp%s; PROJECTL6_CS_03141_NATIVE=0 for the translation)\n",
                             entry->name.c_str(), clock ? ", 100 ms time guard" : ", no device clock: no time guard");
        }
        if (!defer_words) {
            {
                DriverTimer timer(0);
                if (device_.create_module(module_words, module_count, module_) != VK_SUCCESS) return E_FAIL;
            }
            pl6::gpu_checkpoints::name_module(module_, entry->name);
            if (entry->emulated()) pl6::gpu_times::note_emulated(entry->name);  // PROJECTL6_GPU_TIMES class
        }
        compute_words_deferred_ = defer_words;
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pl6::ShaderUserData)};
        VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout_info.pushConstantRangeCount = 1;
        layout_info.pPushConstantRanges = &push;
        VkDescriptorSetLayout set0_layout = VK_NULL_HANDLE;
        if (entry->binding_count) {
            set0_layout = device_.bindless->layout();
            layout_info.setLayoutCount = 1;
            layout_info.pSetLayouts = &set0_layout;
            pipeline_.bindless_set = device_.bindless->set();
        }
        if (vk.vkCreatePipelineLayout(dev, &layout_info, nullptr, &pipeline_.layout) != VK_SUCCESS) return E_FAIL;
        compute_stage_ = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        compute_stage_.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        compute_stage_.module = module_;
        compute_stage_.pName = "main";
        subgroup_size_for(*entry, compute_required_size_, compute_stage_);
        compute_name_ = entry->name;
        note_capture_pipeline(id(), entry->name);
        note_pipeline_abi(id(), *entry, false, false);
        {
            // The CS guard (d3d12/com/d3d12_com.cpp loop_guard_skips): lib_cs_03138 and lib_cs_03141 come to compute
            // pipelines under their own names or their twins' with the same SPIR-V words (03084 = 03138,
            // 03093 = 03141, seen in device-loss trails). Before, only the graphics library path registered 03138,
            // so no compute dispatch was ever checked (Series S run 10: no guard line at all).
            const auto has = [&](const char* n) { return entry->name.find(n) != std::string::npos; };
            // Kind 3 (PROJECTL6_CS_GUARD_COPY=1, off by default): lib_cs_03146 / twin 03117, its ExecuteIndirect
            // guarded on the GPU (cs_guard.comp).
            static const bool guard_copy = [] {
                char v[4] = {};
                return pl6_env::GetA("PROJECTL6_CS_GUARD_COPY", v, sizeof v) && v[0] == '1';
            }();
            const int kind = has("lib_cs_03138") || has("lib_cs_03084") ? 1
                             : has("lib_cs_03141") || has("lib_cs_03093") ? 2
                             : guard_copy && (has("lib_cs_03146") || has("lib_cs_03117")) ? 3
                                                                          : 0;
            if (kind) {
                note_cbuffer_loop_pipeline(id(), kind);
                // The GPU guard is set up now, not at the first guarded dispatch: its "ready" line then says it can
                // run even in a run that never reaches one (runs 11 and 12 had no 03138/03141 dispatch at all).
                CsGuardSlot unused;
                console_cs_guard_slot(unused);
                static std::atomic<unsigned> armed{0};
                if (armed.fetch_add(1, std::memory_order_relaxed) < 16)
                    std::fprintf(stderr, "[rt] d3d12: CS guard armed for %s (pipeline %p, kind %d)\n",
                                 entry->name.c_str(), reinterpret_cast<void*>(id()), kind);
            }
        }
        compute_words_ = defer_words ? std::size_t(deferred_bytes / 4) : words.size();
        compute_emulated_ = entry->emulated();
        compute_entry_ = entry;
        compute_stub_ = stub;
        compute_native_ = !defer_words && module_words != words.data();
        if (device_.pso_keys()) {  // what the PSO journal names this pipeline's shader and layout by
            if (!defer_words)  // else build_compute names it once it has read the words
                compute_module_ = {{pl6::pso_journal::hash_words(words), std::uint32_t(words.size())}, entry->name,
                                   {}};
            compute_layout_ = {VK_SHADER_STAGE_COMPUTE_BIT, 0, std::uint32_t(sizeof(pl6::ShaderUserData)),
                               entry->binding_count != 0};
        }
        // Some translated compute programs are millions of SPIR-V words (ray tracing, screen probes, tiled
        // shadows) and the driver takes minutes on each; the title creates them in a boot job it waits for. With
        // PROJECTL6_LAZY_PIPELINES=1 those are compiled at their first dispatch instead.
        static const bool lazy = [] {
            char v[8] = {};
            return pl6_env::GetA("PROJECTL6_LAZY_PIPELINES", v, sizeof v) && v[0] == '1';
        }();
        // PROJECTL6_LAZY_COMPUTE_WORDS: the size from which a compute program is deferred (default 20000 words).
        static const std::size_t lazy_words = [] {
            char v[32] = {};
            return pl6_env::GetA("PROJECTL6_LAZY_COMPUTE_WORDS", v, sizeof v)
                       ? static_cast<std::size_t>(std::strtoull(v, nullptr, 10))
                       : std::size_t{20000};
        }();
        pipeline_.name = &compute_name_;
        bool offer_preload = false;  // PROJECTL6_PIPELINE_PRELOAD: handed to ComputePreload once registered (below)
        if (defer_words || (lazy && words.size() >= lazy_words)) {
            if (module_words == words.data()) note_lazy_compute(entry->name);  // not the native 03141 module
            pipeline_.build = [this] { return build_compute(); };
            pipeline_.last_use = std::make_shared<std::atomic<std::uint64_t>>(0);
            {
                std::lock_guard lru(device_.lru_mutex);
                device_.lru_pipelines.insert(this);
                lru_registered_ = true;
            }
            // PROJECTL6_COMPUTE_WAIT_BUDGET_MS: the built pipeline without waiting; start: build it (urgently) on a
            // thread of its own first, once, holding a reference so the PSO outlives the build.
            pipeline_.poll = [this](bool start) -> VkPipeline {
                if (VkPipeline done = std::atomic_ref<VkPipeline>(lazy_compute_).load(std::memory_order_acquire))
                    return done;
                if (start && !compute_polled_.exchange(true, std::memory_order_acq_rel)) {
                    AddRef();
                    std::thread([this] {
                        build_compute(true);
                        Release();
                    }).detach();
                }
                return VK_NULL_HANDLE;
            };
            if (LazyComputeWorkers::on()) {
                AddRef();  // the job keeps the PSO alive; its last Release may run on the worker
                LazyComputeWorkers::get().post([this] { lazy_prebuild(0); });
            } else if (preload_on()) {
                // PROJECTL6_PIPELINE_PRELOAD: a shader runs used (used_order.txt) is built ahead of its first use.
                preload_rank_ = used_order_rank(entry->name);
                if (preload_rank_ != ~std::uint32_t(0)) {
                    preload_state_ = std::make_shared<std::atomic<std::uint8_t>>(std::uint8_t(pl6::preload_queued));
                    pipeline_.preload = preload_state_;
                    offer_preload = true;
                }
            }
        } else {
            pipeline_.pipeline = build_compute();
            if (!pipeline_.pipeline) return E_FAIL;
        }

        // The code base: shaders read constant tables embedded in their own program through s_getpc_b64. The
        // translator's code offsets are into the bytes the key hashes (the FSSM blob, or the kind-6 program).
        const std::vector<std::uint8_t>& code = program.bytes;
        VkDeviceSize offset = 0;
        if (!device_.arena_allocate(code.size(), 256, offset, DeviceState::arena_shader)) return E_OUTOFMEMORY;
        std::memcpy(device_.arena.mapped + offset, code.data(), code.size());
        code_bytes_ = code.size();
        code_base_ = offset;
        pipeline_.code_base = offset;
        device_.context->add_pipeline(id(), pipeline_);
        registered_ = true;
        if (offer_preload) preload_offer(this);
        return S_OK;
    }

private:
    // What a graphics pipeline is made from, so variants can be built at draw time.
    // Where a graphics stage's words come from when its module has to be made again (drop_modules).
    struct StageSource {
        const pl6::ShaderEntry* entry = nullptr;                // the library's words, unchanged
        std::shared_ptr<const std::vector<std::uint32_t>> words;  // or the words as edited for this PSO
        std::string name;
        pl6::pso_journal::ModuleRecord record;  // the PSO journal's name for the module (pso_keys())
    };

    // After the PSO's first build (or at once for one built at its first draw): its modules go (drop_modules).
    void drop_stage_modules() {
        if (!drop_modules() || modules_.empty() || recipe_.sources.size() != recipe_.stages.size()) return;
        for (const StageSource& source : recipe_.sources)
            if (!source.entry && !source.words) return;  // nothing to make it again from: keep them
        for (VkShaderModule module : modules_) device_.release_module(module);
        modules_.clear();
        for (VkPipelineShaderStageCreateInfo& stage : recipe_.stages) stage.module = VK_NULL_HANDLE;
        modules_dropped_ = true;
        static std::atomic<unsigned> dropped{0};
        const unsigned n = dropped.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n == 1 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: %u graphics PSOs keep no shader modules between builds "
                                 "(PROJECTL6_DROP_MODULES=0 keeps them)\n", n);
    }

    struct Recipe {
        bool mesh = false;  // no vertex input or input assembly state, and no dynamic topology or strides
        std::vector<VkPipelineShaderStageCreateInfo> stages;
        // One per entry of create_graphics's stage table (VS, GS, PS), static_assert there; what `stages` chain.
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required_sizes[3]{};
        std::vector<VkVertexInputAttributeDescription> attributes;
        std::vector<VkVertexInputBindingDescription> bindings;
        std::vector<VkVertexInputBindingDivisorDescriptionEXT> divisors;
        VkPipelineInputAssemblyStateCreateInfo assembly{};
        VkPipelineRasterizationStateCreateInfo raster{};
        bool conservative = false;
        VkPipelineMultisampleStateCreateInfo multisample{};
        VkSampleMask sample_mask = ~0u;
        VkPipelineDepthStencilStateCreateInfo depth{};
        std::vector<VkPipelineColorBlendAttachmentState> blends;
        VkPipelineColorBlendStateCreateInfo blend{};
        bool rect_list = false;  // a rectangle-list variant can be built (vk/spirv/rect_list_gs.h)
        std::vector<pl6::rect_list::Output> rect_outputs;
        std::vector<StageSource> sources;  // one per stage
        pl6::pso_journal::LayoutKey layout_key;  // the layout as the PSO journal keys it
    };

    // The graphics pipeline with the formats of the `unbound` slots (pl6::GraphicsPipeline::variant) undefined.
    VkPipeline build(std::uint32_t unbound, const std::vector<VkFormat>* color_override = nullptr,
                     const VkFormat* depth_override = nullptr) const {
        // The stride state is last: a pipeline without vertex bindings (a full-screen pass that builds its vertices
        // from SV_VertexID) leaves it out, since no vkCmdBindVertexBuffers2 would ever set it
        // (VUID-vkCmdDraw-pStrides-04913).
        static constexpr VkDynamicState dynamic_states[] = {
            VK_DYNAMIC_STATE_VIEWPORT,          VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY, VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE,
            VK_DYNAMIC_STATE_STENCIL_REFERENCE, VK_DYNAMIC_STATE_BLEND_CONSTANTS,
            VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE};
        const Recipe& r = recipe_;
        // A rectangle-list variant: the recipe's stages plus the geometry stage that completes each rectangle.
        std::vector<VkPipelineShaderStageCreateInfo> stages = r.stages;
        // The modules were dropped after the first build: made again for this one and released after it.
        struct Made {
            DeviceState& device;
            std::vector<VkShaderModule> modules;
            ~Made() {
                for (VkShaderModule m : modules) device.release_module(m);
            }
        } made{device_, {}};
        if (modules_dropped_) {
            const pl6::ShaderLibrary* library = device_.library();
            for (std::size_t i = 0; i < stages.size() && i < r.sources.size(); ++i) {
                const StageSource& source = r.sources[i];
                std::shared_ptr<const std::vector<std::uint32_t>> words = source.words;
                if (!words && source.entry && library) words = library->spirv_shared(*source.entry);
                VkShaderModule module = VK_NULL_HANDLE;
                if (!words || words->empty() ||
                    device_.create_module(words->data(), words->size(), module) != VK_SUCCESS) {
                    log_once("a shader module could not be made again for a pipeline variant; stage", int(i));
                    return VK_NULL_HANDLE;
                }
                made.modules.push_back(module);
                pl6::gpu_checkpoints::name_module(module, source.name);
                stages[i].module = module;
            }
        }
        if (unbound & pl6::GraphicsPipeline::rect_list_bit) {
            if (!r.rect_list) return VK_NULL_HANDLE;
            if (!rect_module_) {
                const std::vector<std::uint32_t> words = pl6::rect_list::geometry_shader(r.rect_outputs);
                rect_record_ = {{pl6::pso_journal::hash_words(words), std::uint32_t(words.size())},
                                "rect-list geometry", std::make_shared<const std::vector<std::uint32_t>>(words)};
                VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
                module_info.codeSize = words.size() * 4;
                module_info.pCode = words.data();
                if (device_.context->vk.vkCreateShaderModule(device_.info.device, &module_info, nullptr,
                                                             &rect_module_) != VK_SUCCESS) {
                    rect_module_ = VK_NULL_HANDLE;
                    return VK_NULL_HANDLE;
                }
            }
            VkPipelineShaderStageCreateInfo gs{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            gs.stage = VK_SHADER_STAGE_GEOMETRY_BIT;
            gs.module = rect_module_;
            gs.pName = "main";
            stages.push_back(gs);
        }
        std::vector<VkFormat> colors = color_override ? *color_override : graphics_.color_formats;
        for (std::size_t slot = 0; slot < colors.size(); ++slot)
            if (unbound & (1u << slot)) colors[slot] = VK_FORMAT_UNDEFINED;
        // PROJECTL6_E5_RENDER_TARGET: a variant for bound targets (formats from the targets) whose slot is an R9G9B9E5
        // target stored as R32_UINT (the replay keys it E5B9G9R9, pl6::target_variant_format): that slot is an
        // R32_UINT attachment and the pixel shader packs RGB9E5 into it (vk/spirv/e5_target_fragment.h), as
        // CreateGraphicsPipelineState does for a PSO that names R9G9B9E5. Its module record names the edited words,
        // so the PSO journal keeps it apart from the unedited variant.
        std::vector<VkPipelineColorBlendAttachmentState> e5_blends;
        std::optional<pl6::pso_journal::ModuleRecord> e5_record;
        std::size_t e5_stage = ~std::size_t(0);
        if (color_override && !device_.color_attachment_usable(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32)) {
            std::uint32_t e5_mask = 0;
            for (std::size_t slot = 0; slot < colors.size() && slot < 8; ++slot) {
                if (colors[slot] != VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) continue;
                colors[slot] = VK_FORMAT_UNDEFINED;  // unless packed below: written nowhere
                const bool blends = slot < r.blends.size() && r.blends[slot].blendEnable;
                if (!pl6_e5_render_target()) continue;
                if (blends) {
                    static std::atomic<int> shown{0};
                    if (shown.fetch_add(1, std::memory_order_relaxed) < 32)
                        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_RENDER_TARGET: %s BLENDS into its bound R9G9B9E5 "
                                     "target (slot %zu, variant for bound formats): packed RGB9E5 cannot blend, "
                                     "the slot is written nowhere\n", graphics_name_.c_str(), slot);
                    continue;
                }
                e5_mask |= 1u << slot;
            }
            for (std::size_t i = 0; e5_mask && i < stages.size() && i < r.sources.size(); ++i) {
                if (stages[i].stage != VK_SHADER_STAGE_FRAGMENT_BIT) continue;
                const StageSource& source = r.sources[i];
                std::shared_ptr<const std::vector<std::uint32_t>> words = source.words;
                const pl6::ShaderLibrary* library = device_.library();
                if (!words && source.entry && library) words = library->spirv_shared(*source.entry);
                std::string why = "no words for the pixel shader";
                std::uint32_t done = 0;
                std::vector<std::uint32_t> patched;
                if (words && !words->empty()) patched = pl6::e5_target_patch_fragment(*words, e5_mask, done, why);
                VkShaderModule module = VK_NULL_HANDLE;
                if (patched.empty() || device_.create_module(patched.data(), patched.size(), module) != VK_SUCCESS) {
                    static std::atomic<int> shown{0};
                    if (shown.fetch_add(1, std::memory_order_relaxed) < 32)
                        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_RENDER_TARGET: %s cannot pack its bound R9G9B9E5 "
                                     "target(s) 0x%x (variant for bound formats; written nowhere): %s\n",
                                     graphics_name_.c_str(), e5_mask, patched.empty() ? why.c_str() : "no module");
                    break;
                }
                made.modules.push_back(module);
                pl6::gpu_checkpoints::name_module(module, source.name);
                stages[i].module = module;
                e5_stage = i;
                e5_blends = r.blends;
                for (std::size_t slot = 0; slot < colors.size() && slot < 8; ++slot) {
                    if (!(done >> slot & 1u)) continue;
                    colors[slot] = VK_FORMAT_R32_UINT;
                    if (slot < e5_blends.size()) {
                        e5_blends[slot].blendEnable = VK_FALSE;
                        e5_blends[slot].colorWriteMask =
                            (e5_blends[slot].colorWriteMask & 0x7) ? VK_COLOR_COMPONENT_R_BIT : 0;
                    }
                }
                auto shared = std::make_shared<const std::vector<std::uint32_t>>(std::move(patched));
                e5_record = pl6::pso_journal::ModuleRecord{
                    {pl6::pso_journal::hash_words(*shared), std::uint32_t(shared->size())},
                    source.name + " (e5 packed)", shared};
                console_e5_pipeline_packed(id());
                static std::atomic<int> shown{0};
                if (shown.fetch_add(1, std::memory_order_relaxed) < 64)
                    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_RENDER_TARGET: %s packs RGB9E5 into its bound R32_UINT "
                                 "target(s) (variant for bound formats, slots 0x%x)\n", graphics_name_.c_str(), done);
                break;
            }
        }
        const bool depth_bound = !(unbound & pl6::GraphicsPipeline::unbound_depth);
        VkFormat depth_format = graphics_.depth_format;
        VkImageAspectFlags depth_aspects = graphics_.depth_aspects;
        if (depth_override) {
            depth_format = *depth_override;
            switch (depth_format) {
            case VK_FORMAT_UNDEFINED: depth_aspects = 0; break;
            case VK_FORMAT_D16_UNORM: case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_X8_D24_UNORM_PACK32:
                depth_aspects = VK_IMAGE_ASPECT_DEPTH_BIT; break;
            case VK_FORMAT_S8_UINT: depth_aspects = VK_IMAGE_ASPECT_STENCIL_BIT; break;
            default: depth_aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT; break;
            }
        }
        VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rendering.colorAttachmentCount = std::uint32_t(colors.size());
        rendering.pColorAttachmentFormats = colors.data();
        if (depth_bound && (depth_aspects & VK_IMAGE_ASPECT_DEPTH_BIT))
            rendering.depthAttachmentFormat = depth_format;
        if (depth_bound && (depth_aspects & VK_IMAGE_ASPECT_STENCIL_BIT))
            rendering.stencilAttachmentFormat = depth_format;

        VkPipelineVertexInputStateCreateInfo vertex_input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineVertexInputDivisorStateCreateInfoEXT divisor_state{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT};
        if (!r.divisors.empty()) {
            divisor_state.vertexBindingDivisorCount = std::uint32_t(r.divisors.size());
            divisor_state.pVertexBindingDivisors = r.divisors.data();
            vertex_input.pNext = &divisor_state;
        }
        vertex_input.vertexBindingDescriptionCount = std::uint32_t(r.bindings.size());
        vertex_input.pVertexBindingDescriptions = r.bindings.data();
        vertex_input.vertexAttributeDescriptionCount = std::uint32_t(r.attributes.size());
        vertex_input.pVertexAttributeDescriptions = r.attributes.data();
        VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        viewport.viewportCount = 1;
        viewport.scissorCount = 1;
        VkPipelineMultisampleStateCreateInfo multisample = r.multisample;
        VkPipelineRasterizationStateCreateInfo raster = r.raster;
        VkPipelineRasterizationConservativeStateCreateInfoEXT conservative{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT};
        if (r.conservative) {
            conservative.conservativeRasterizationMode = VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT;
            conservative.extraPrimitiveOverestimationSize = 0.0f;
            conservative.pNext = raster.pNext;
            raster.pNext = &conservative;
        }
        multisample.pSampleMask = &r.sample_mask;
        VkPipelineColorBlendStateCreateInfo blend = r.blend;
        blend.attachmentCount = std::uint32_t(r.blends.size());
        blend.pAttachments = e5_blends.empty() ? r.blends.data() : e5_blends.data();  // PROJECTL6_E5_RENDER_TARGET
        // A mesh pipeline takes neither the topology nor the strides as dynamic state
        // (VUID-VkGraphicsPipelineCreateInfo-pDynamicStates-07065 and -07066).
        static constexpr VkDynamicState mesh_dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                                                 VK_DYNAMIC_STATE_STENCIL_REFERENCE,
                                                                 VK_DYNAMIC_STATE_BLEND_CONSTANTS};
        VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        if (r.mesh) {
            dynamic.dynamicStateCount = std::uint32_t(std::size(mesh_dynamic_states));
            dynamic.pDynamicStates = mesh_dynamic_states;
        } else {
            dynamic.dynamicStateCount = std::uint32_t(std::size(dynamic_states)) - (r.bindings.empty() ? 1 : 0);
            dynamic.pDynamicStates = dynamic_states;
        }
        // PROJECTL6_DEPTH_BOUNDS: the bounds come from the draw (vkCmdSetDepthBounds).
        std::vector<VkDynamicState> with_bounds;
        if (r.depth.depthBoundsTestEnable) {
            with_bounds.assign(dynamic.pDynamicStates, dynamic.pDynamicStates + dynamic.dynamicStateCount);
            with_bounds.push_back(VK_DYNAMIC_STATE_DEPTH_BOUNDS);
            dynamic.dynamicStateCount = std::uint32_t(with_bounds.size());
            dynamic.pDynamicStates = with_bounds.data();
        }

        VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rendering};
        info.stageCount = std::uint32_t(stages.size());
        info.pStages = stages.data();
        info.pVertexInputState = r.mesh ? nullptr : &vertex_input;  // ignored with a mesh stage; null for clarity
        info.pInputAssemblyState = r.mesh ? nullptr : &r.assembly;
        info.pViewportState = &viewport;
        info.pRasterizationState = &raster;
        info.pMultisampleState = &multisample;
        info.pDepthStencilState = &r.depth;
        info.pColorBlendState = &blend;
        info.pDynamicState = &dynamic;
        info.layout = graphics_.layout;
        // The PSO journal's key: every stage's module named (the library's file or its own words).
        std::optional<pl6::pso_journal::Key> key;
        std::vector<pl6::pso_journal::ModuleRecord> records;
        if (device_.pso_keys() && r.sources.size() == r.stages.size()) {
            std::vector<pl6::pso_journal::ModuleRef> refs;
            for (const StageSource& source : r.sources) records.push_back(source.record);
            if (e5_record && e5_stage < records.size()) records[e5_stage] = *e5_record;  // PROJECTL6_E5_RENDER_TARGET
            if (stages.size() > r.stages.size()) records.push_back(rect_record_);
            bool named = records.size() == stages.size();
            for (const auto& record : records) {
                named = named && record.ref.words;
                refs.push_back(record.ref);
            }
            if (named) key = pl6::pso_journal::capture_graphics(info, refs, r.layout_key);
        }
        bool compiled = false;  // create_two_caches: neither cache had it (the PSO store's in-game list)
        const VkPipeline pipeline = device_.obtain_pipeline(key, records, [&] {
            count_pipeline_build(true);
            DriverTimer graphics_timer(1, graphics_name_.c_str());
            PROJECTL6_STARTUP_ONCE("first graphics pipeline", nullptr);
            pl6::startup::Scope pipeline_timing(pl6::startup::pipeline);
            VkPipeline made = VK_NULL_HANDLE;
            if (device_.info.graphics_pipeline_library) {  // PROJECTL6_GPL=1: linked from its parts
                if (device_.create_graphics_gpl(info, device_.pipeline_cache(), made) != VK_SUCCESS)
                    made = VK_NULL_HANDLE;
            } else if (device_.create_two_caches(device_.pipeline_cache(), [&](VkPipelineCache cache,
                                                                               VkPipelineCreateFlags extra) {
                           VkGraphicsPipelineCreateInfo one = info;
                           one.flags |= extra;
                           made = VK_NULL_HANDLE;
                           return device_.context->vk.vkCreateGraphicsPipelines(device_.info.device, cache, 1, &one,
                                                                                nullptr, &made);
                       }, false, &compiled) != VK_SUCCESS)
                made = VK_NULL_HANDLE;
            if (made) {
                std::uint64_t words = 0;
                for (const auto& record : records) words += record.ref.words;
                giant_lru::graphics_words.fetch_add(words, std::memory_order_relaxed);
            }
            return made;
        }, &compiled);
        if (!pipeline) return VK_NULL_HANDLE;
        pl6::gpu_checkpoints::name_pipeline(pipeline, info.pStages, info.stageCount);
        return pipeline;
    }

    // A formats_from_targets pipeline with the bound targets' formats; built on first use and kept. With
    // async_pipelines() the first use queues the build and gets pl6::kPipelinePending (the draw is skipped).
    // PROJECTL6_PENDING_PIPELINE_WAIT (default on; =0 the old background build, whose draws are dropped meanwhile): a
    // draw whose pipeline variant is not built yet waits for it (built here, on the replaying thread, or the
    // background build already queued for it) instead of being dropped. Run 113: the title draws its lookup tables
    // once (lib_vs_04905 into the 256x256 RGBA16F BRDF table and four others); each draw was the first use of its
    // variant, was dropped, and the tables stayed zero for the whole run (the lighting's NaN). 8,192 draws dropped.
    // PROJECTL6_PIPELINE_WAIT_BUDGET_MS (default 0: wait as before, vulkan_replay.h pipeline_wait_budget_ms): a draw whose
    // variant is not built waits at most that long (the build is posted to the pipeline workers when nobody builds
    // it), then gets kPipelinePending and is skipped for this frame (prepare, counted per pipeline in the
    // "PROJECTL6_PIPELINE_WAIT_BUDGET over" lines). Once a variant of this PSO ran out of budget in a frame, its later draws
    // in that frame do not wait again (a list of 500 draws of one pipeline must not wait 500 budgets).
    template <class Map, class Key, class Post>
    VkPipeline variant_within_budget(Map& built, const Key& key, const Post& post) {
        const unsigned budget = pl6::pipeline_wait_budget_ms();
        const auto find = [&](VkPipeline& out) {
            std::lock_guard lock(variants_mutex_);
            const auto it = built.find(key);
            if (it == built.end()) return false;
            out = it->second;
            return true;
        };
        VkPipeline pipeline = VK_NULL_HANDLE;
        if (find(pipeline)) return pipeline;
        const std::uint64_t frame = pl6::gpu_times::g_frame.load(std::memory_order_relaxed);
        if (budget_frame_.load(std::memory_order_relaxed) == frame) return pl6::kPipelinePending;
        post();
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(budget);
        for (;;) {
            if (find(pipeline)) return pipeline;
            if (std::chrono::steady_clock::now() >= until) break;
            Sleep(1);
        }
        budget_frame_.store(frame, std::memory_order_relaxed);
        return pl6::kPipelinePending;
    }
    std::atomic<std::uint64_t> budget_frame_{~0ull};

    static bool pending_wait() {
        static const bool on = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_PENDING_PIPELINE_WAIT", v, sizeof v) && v[0] == '0');
        }();
        return on;
    }
    // pending_wait(): the variant under `key` from `built` (variants_mutex_ taken here), built now when no background
    // build has it, else waited for; a wait or build over 100 ms is logged.
    template <class Map, class Key, class Pending, class Build>
    VkPipeline variant_now(Map& built, const Key& key, Pending& pending, const Build& build, const char* what) {
        const auto t0 = std::chrono::steady_clock::now();
        bool waited = false;
        for (;;) {
            {
                std::lock_guard lock(variants_mutex_);
                if (const auto it = built.find(key); it != built.end()) {
                    if (waited) note_variant_wait(t0, what, "waited for its background build");
                    return it->second;
                }
                if (!pending.count(key)) {
                    pending.insert(key);
                    note_variant_count();
                    break;
                }
            }
            waited = true;
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(30)) break;  // build it here after all
            Sleep(1);
        }
        const VkPipeline pipeline = build();
        {
            std::lock_guard lock(variants_mutex_);
            pending.erase(key);
            if (const auto it = built.find(key); it != built.end()) return it->second;
            built.emplace(key, pipeline);
        }
        device_.save_pipeline_cache(false);
        note_variant_wait(t0, what, waited ? "built here after a 30 s wait" : "built here");
        return pipeline;
    }
    void note_variant_wait(std::chrono::steady_clock::time_point t0, const char* what, const char* how) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        g_draw_outcome.variant_wait_ms.fetch_add(unsigned(ms + 0.5), std::memory_order_relaxed);
        // PROJECTL6_FRAME_TIMES: variant_wait_in_ecl_ms / variant_wait_outside_ecl_ms (a wait or a build here).
        {
            namespace ft = pl6::frame_times;
            const bool inside = ft::in_ecl();
            ft::add_outside(inside ? ft::kVariantWaitIn : ft::kVariantWaitOut,
                            ft::ns_between(t0, std::chrono::steady_clock::now()), !inside);
        }
        if (ms < 100.0) return;
        static std::atomic<unsigned> shown{0};
        const unsigned n = shown.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 64 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: draw waited %.0f ms for its pipeline variant (%s, %s) #%u: %s\n", ms, what,
                         how, n, graphics_name_.c_str());
    }

    // VulkanContext::prebuild_graphics: the variant's build started on the pipeline workers, unless it is built or
    // being built already. format_variant / variant then wait for it (variant_now).
    void post_format_variant(const std::vector<VkFormat>& colors, VkFormat depth, bool rect_list) {
        if (find_format_hit(colors, depth, rect_list)) return;  // PROJECTL6_VARIANT_CACHE: built (the map has it)
        std::vector<std::uint32_t> key(colors.begin(), colors.end());
        key.push_back(std::uint32_t(depth));
        key.push_back(rect_list ? 1u : 0u);
        {
            std::lock_guard lock(variants_mutex_);
            if (format_variants_.count(key) || !pending_formats_.insert(key).second) return;
            note_variant_count();
        }
        AddRef();  // the job keeps the PSO alive
        PipelineWorkers::get().post([this, key, colors, depth, rect_list] {
            const auto t0 = std::chrono::steady_clock::now();
            const VkPipeline pipeline =
                build_variant_locked(rect_list ? pl6::GraphicsPipeline::rect_list_bit : 0, &colors, &depth);
            {  // the frame dump: the formats this variant really has (Vulkan formats; 0 = slot not attached)
                std::string text = "variant[";
                for (std::size_t i = 0; i < colors.size(); ++i)
                    text += (i ? "," : "") + std::string("rt") + std::to_string(i) + ":vk" + std::to_string(int(colors[i]));
                text += ",ds:vk" + std::to_string(int(depth)) + (pipeline ? "]" : " not built]");
                note_pipeline_info(id(), text);
            }
            if (!pipeline)
                log_once("a pipeline variant for the bound target formats could not be built; first format",
                         colors.empty() ? int(depth) : int(colors[0]));
            {
                std::lock_guard done(variants_mutex_);
                pending_formats_.erase(key);
                format_variants_.emplace(key, pipeline);
            }
            note_background_build(t0, "target formats");
            device_.save_pipeline_cache(false);
            Release();
        });
    }
    void post_variant(std::uint32_t unbound) {
        if (find_unbound_hit(unbound)) return;  // PROJECTL6_VARIANT_CACHE: built (the map has it)
        {
            std::lock_guard lock(variants_mutex_);
            if (variants_.count(unbound) || !pending_variants_.insert(unbound).second) return;
            note_variant_count();
        }
        AddRef();
        PipelineWorkers::get().post([this, unbound] {
            const auto t0 = std::chrono::steady_clock::now();
            const VkPipeline pipeline = build_variant_locked(unbound);
            if (!pipeline)
                log_once("a pipeline variant for unbound attachment slots could not be built; slots", int(unbound));
            {
                std::lock_guard done(variants_mutex_);
                pending_variants_.erase(unbound);
                variants_.emplace(unbound, pipeline);
            }
            note_background_build(t0, "unbound slots");
            device_.save_pipeline_cache(false);
            Release();
        });
    }
    void note_background_build(std::chrono::steady_clock::time_point t0, const char* what) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ms < 1000.0) return;
        static std::atomic<unsigned> shown{0};
        const unsigned n = shown.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 64 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: pipeline variant (%s) built on a pipeline worker in %.0f ms #%u: %s\n",
                         what, ms, n, graphics_name_.c_str());
    }

    VkPipeline format_variant(const std::vector<VkFormat>& colors, VkFormat depth, bool rect_list) {
        if (const VkPipeline hit = find_format_hit(colors, depth, rect_list)) return hit;  // PROJECTL6_VARIANT_CACHE
        const VkPipeline pipeline = format_variant_uncached(colors, depth, rect_list);
        keep_format_hit(colors, depth, rect_list, pipeline);
        return pipeline;
    }
    VkPipeline format_variant_uncached(const std::vector<VkFormat>& colors, VkFormat depth, bool rect_list) {
        std::vector<std::uint32_t> key(colors.begin(), colors.end());
        key.push_back(std::uint32_t(depth));
        key.push_back(rect_list ? 1u : 0u);
        if (pending_wait() && pl6::pipeline_wait_budget_ms())  // PROJECTL6_PIPELINE_WAIT_BUDGET_MS
            return variant_within_budget(format_variants_, key, [&] { post_format_variant(colors, depth, rect_list); });
        if (pending_wait())
            return variant_now(format_variants_, key, pending_formats_, [&] {
                const VkPipeline pipeline = build_variant_locked(
                    rect_list ? pl6::GraphicsPipeline::rect_list_bit : 0, &colors, &depth);
                if (!pipeline)
                    log_once("a pipeline variant for the bound target formats could not be built; first format",
                             colors.empty() ? int(depth) : int(colors[0]));
                return pipeline;
            }, "target formats");
        {
            std::lock_guard lock(variants_mutex_);
            if (const auto it = format_variants_.find(key); it != format_variants_.end()) return it->second;
            if (async_pipelines()) {
                if (!pending_formats_.insert(key).second) return pl6::kPipelinePending;
                note_variant_count();
                AddRef();  // the job keeps the PSO alive
                PipelineWorkers::get().post([this, key, colors, depth, rect_list] {
                    const VkPipeline pipeline = build_variant_locked(
                        rect_list ? pl6::GraphicsPipeline::rect_list_bit : 0, &colors, &depth);
                    if (!pipeline)
                        log_once("a pipeline variant for the bound target formats could not be built; first format",
                                 colors.empty() ? int(depth) : int(colors[0]));
                    {
                        std::lock_guard done(variants_mutex_);
                        pending_formats_.erase(key);
                        format_variants_.emplace(key, pipeline);  // a failure is kept too: not rebuilt every draw
                    }
                    device_.save_pipeline_cache(false);
                    Release();
                });
                return pl6::kPipelinePending;
            }
        }
        std::lock_guard lock(variants_mutex_);
        if (const auto it = format_variants_.find(key); it != format_variants_.end()) return it->second;
        const VkPipeline pipeline =
            build_variant_locked(rect_list ? pl6::GraphicsPipeline::rect_list_bit : 0, &colors, &depth);
        if (!pipeline) {
            log_once("a pipeline variant for the bound target formats could not be built; first format",
                     colors.empty() ? int(depth) : int(colors[0]));
            return VK_NULL_HANDLE;
        }
        format_variants_.emplace(std::move(key), pipeline);
        return pipeline;
    }

    // Built on first use and kept until the PSO is released (replay may call this from any queue); in the
    // background with async_pipelines(), as format_variant.
    VkPipeline variant(std::uint32_t unbound) {
        if (const VkPipeline hit = find_unbound_hit(unbound)) return hit;  // PROJECTL6_VARIANT_CACHE
        const VkPipeline pipeline = variant_uncached(unbound);
        keep_unbound_hit(unbound, pipeline);
        return pipeline;
    }
    VkPipeline variant_uncached(std::uint32_t unbound) {
        if (pending_wait() && pl6::pipeline_wait_budget_ms())  // PROJECTL6_PIPELINE_WAIT_BUDGET_MS
            return variant_within_budget(variants_, unbound, [&] { post_variant(unbound); });
        if (pending_wait())
            return variant_now(variants_, unbound, pending_variants_, [&] {
                const VkPipeline pipeline = build_variant_locked(unbound);
                if (!pipeline)
                    log_once("a pipeline variant for unbound attachment slots could not be built; slots", int(unbound));
                return pipeline;
            }, "unbound slots");
        {
            std::lock_guard lock(variants_mutex_);
            if (const auto it = variants_.find(unbound); it != variants_.end()) return it->second;
            if (async_pipelines()) {
                if (!pending_variants_.insert(unbound).second) return pl6::kPipelinePending;
                note_variant_count();
                AddRef();
                PipelineWorkers::get().post([this, unbound] {
                    const VkPipeline pipeline = build_variant_locked(unbound);
                    if (!pipeline)
                        log_once("a pipeline variant for unbound attachment slots could not be built; slots",
                                 int(unbound));
                    {
                        std::lock_guard done(variants_mutex_);
                        pending_variants_.erase(unbound);
                        variants_.emplace(unbound, pipeline);
                    }
                    device_.save_pipeline_cache(false);
                    Release();
                });
                return pl6::kPipelinePending;
            }
        }
        std::lock_guard lock(variants_mutex_);
        if (const auto it = variants_.find(unbound); it != variants_.end()) return it->second;
        const VkPipeline pipeline = build_variant_locked(unbound);
        if (!pipeline) {
            log_once("a pipeline variant for unbound attachment slots could not be built; slots", int(unbound));
            return VK_NULL_HANDLE;
        }
        variants_.emplace(unbound, pipeline);
        return pipeline;
    }

    // One build at a time per PSO (build() makes rect_module_ on first use).
    VkPipeline build_variant_locked(std::uint32_t unbound, const std::vector<VkFormat>* colors = nullptr,
                                    const VkFormat* depth = nullptr) {
        std::lock_guard lock(build_mutex_);
        const VkPipeline pipeline = colors ? build(unbound, colors, depth) : build(unbound);
        if (pipeline) device_.pipelines_since_save.fetch_add(1, std::memory_order_relaxed);
        return pipeline;
    }

    // Variants per PSO are not capped (a draw needs the one matching its targets), but a PSO with many is logged.
    // variants_mutex_ held.
    void note_variant_count() {
        const std::size_t n = variants_.size() + format_variants_.size() + pending_variants_.size() +
                              pending_formats_.size() + 1;
        if (n == 16 || n == 64 || n == 256) {
            static std::atomic<int> shown{0};
            if (shown.fetch_add(1, std::memory_order_relaxed) < 16)
                std::fprintf(stderr, "[rt] d3d12: a pipeline state has %zu variants (%p)\n", n,
                             static_cast<void*>(this));
        }
    }

    DeviceState& device_;
    pl6::ComputePipeline pipeline_;
    pl6::GraphicsPipeline graphics_;
    Recipe recipe_;
    std::mutex variants_mutex_;
    std::mutex build_mutex_;
    std::set<std::uint32_t> pending_variants_;
    std::set<std::vector<std::uint32_t>> pending_formats_;
    std::map<std::uint32_t, VkPipeline> variants_;
    std::map<std::vector<std::uint32_t>, VkPipeline> format_variants_;
    // PROJECTL6_VARIANT_CACHE (default on; =0 off): the first kVariantHits built variants of each kind, readable without
    // variants_mutex_. Each draw of a formats_from_targets PSO (prepare_draw, prebuild_graphics) made a key vector,
    // took variants_mutex_ and searched a std::map<std::vector>; a PSO has one or a few variants, all built in the
    // first frames. An entry is published once (fill-only: slot k only after slot k-1, by compare-exchange) and
    // never changed or freed before the PSO is: the maps never erase or replace a key, so an entry holds what the map
    // would return for its key from then on. Only built pipelines are kept (not VK_NULL_HANDLE, not pending): a miss
    // takes the map path as before. Allocations only when an entry is added (at most kVariantHits per PSO).
    static constexpr std::size_t kVariantHits = 8, kVariantHitColors = 8;
    struct FormatHit {
        std::uint32_t count;
        VkFormat colors[kVariantHitColors];
        VkFormat depth;
        bool rect;
        VkPipeline pipeline;
    };
    struct UnboundHit {
        std::uint32_t unbound;
        VkPipeline pipeline;
    };
    std::atomic<const FormatHit*> format_hits_[kVariantHits] = {};
    std::atomic<const UnboundHit*> unbound_hits_[kVariantHits] = {};
    static bool variant_cache_on() {
        static const bool on = pl6_on("PROJECTL6_VARIANT_CACHE");
        return on;
    }
    VkPipeline find_format_hit(const std::vector<VkFormat>& colors, VkFormat depth, bool rect) const {
        if (!variant_cache_on() || colors.size() > kVariantHitColors) return VK_NULL_HANDLE;
        for (const auto& slot : format_hits_) {
            const FormatHit* h = slot.load(std::memory_order_acquire);
            if (!h) break;  // filled in order: none after it
            if (h->count == colors.size() && h->depth == depth && h->rect == rect &&
                std::equal(colors.begin(), colors.end(), h->colors))
                return h->pipeline;
        }
        return VK_NULL_HANDLE;
    }
    void keep_format_hit(const std::vector<VkFormat>& colors, VkFormat depth, bool rect, VkPipeline pipeline) {
        if (!variant_cache_on() || !pipeline || pipeline == pl6::kPipelinePending ||
            colors.size() > kVariantHitColors || find_format_hit(colors, depth, rect))
            return;
        auto* h = new FormatHit{std::uint32_t(colors.size()), {}, depth, rect, pipeline};
        std::copy(colors.begin(), colors.end(), h->colors);
        for (auto& slot : format_hits_) {
            const FormatHit* expected = nullptr;
            if (slot.compare_exchange_strong(expected, h, std::memory_order_acq_rel)) return;
        }
        delete h;  // full: this key stays on the map path
    }
    VkPipeline find_unbound_hit(std::uint32_t unbound) const {
        if (!variant_cache_on()) return VK_NULL_HANDLE;
        for (const auto& slot : unbound_hits_) {
            const UnboundHit* h = slot.load(std::memory_order_acquire);
            if (!h) break;
            if (h->unbound == unbound) return h->pipeline;
        }
        return VK_NULL_HANDLE;
    }
    void keep_unbound_hit(std::uint32_t unbound, VkPipeline pipeline) {
        if (!variant_cache_on() || !pipeline || pipeline == pl6::kPipelinePending || find_unbound_hit(unbound))
            return;
        auto* h = new UnboundHit{unbound, pipeline};
        for (auto& slot : unbound_hits_) {
            const UnboundHit* expected = nullptr;
            if (slot.compare_exchange_strong(expected, h, std::memory_order_acq_rel)) return;
        }
        delete h;
    }
    VkShaderModule module_ = VK_NULL_HANDLE;
    // The compute stage, kept so a deferred pipeline can be built at first dispatch (build_compute).
    VkPipelineShaderStageCreateInfo compute_stage_{};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo compute_required_size_{};
    std::string compute_name_;
    std::atomic<bool> used_{false};  // note_first_use
    pl6::pso_journal::ModuleRecord compute_module_;  // the PSO journal's name for the module (pso_keys())
    pl6::pso_journal::LayoutKey compute_layout_;
    std::size_t compute_words_ = 0;
    bool compute_words_deferred_ = false;  // PROJECTL6_LAZY_DEFERRED_SPIRV: no words or module until the first build
    bool compute_emulated_ = false;  // translated with --wave64-emulate (ShaderEntry::wave64_exchange)
    std::mutex lazy_compute_mutex_;
    std::atomic<bool> compute_urgent_{false};  // build_compute: a caller needs it now
    std::string graphics_name_;  // "vs=<shader> ps=<shader>": GraphicsPipeline::name
    bool depth_bounds_request_ = false;  // the stream's depth-bounds test (request_depth_bounds)
    std::atomic<bool> compute_polled_{false};  // pipeline_.poll started its background build
    // The pipeline LRU: where a deferred pipeline's words come from when it is built again, and how often it was
    // evicted (lazy_compute_mutex_).
    const pl6::ShaderEntry* compute_entry_ = nullptr;
    bool compute_stub_ = false;
    bool compute_native_ = false;
    bool lru_registered_ = false;
    unsigned lru_evictions_ = 0;
    double lru_evicted_at_ = -1;  // submit-log ms of the last eviction (-1: never); under lazy_compute_mutex_
    std::mutex compute_builder_mutex_;
    HANDLE compute_builder_ = nullptr;  // the thread compiling it (build_compute), for an urgent caller
    DWORD compute_builder_tid_ = 0;
    VkPipeline lazy_compute_ = VK_NULL_HANDLE;  // what build_compute built (pipeline_.pipeline too unless deferred)
    // PROJECTL6_PIPELINE_PRELOAD (ComputePreload): this deferred pipeline's state there (shared with the context's copy
    // for the wait lines), its used_order.txt rank, whether build_compute only asks the caches (a preload build that
    // no caller needs yet) and whether that found nothing, and until when (GetTickCount64) a pipeline preloaded and
    // not used yet is kept (then preload_expire destroys it; 0: not such a one). ComputePreload is a friend.
    friend class ComputePreload;
    std::shared_ptr<std::atomic<std::uint8_t>> preload_state_;
    std::uint32_t preload_rank_ = ~std::uint32_t(0);
    bool preload_registered_ = false;  // in ComputePreload's list (left first thing in the destructor)
    std::atomic<bool> preload_lookup_only_{false};
    std::atomic<bool> preload_missed_{false};
    std::atomic<ULONGLONG> preload_keep_until_{0};
    std::vector<VkShaderModule> modules_;
    bool modules_dropped_ = false;  // drop_stage_modules: build() makes them again
    mutable VkShaderModule rect_module_ = VK_NULL_HANDLE;  // built with the first rectangle-list variant
    mutable pl6::pso_journal::ModuleRecord rect_record_;  // its words, for the PSO journal
    VkDeviceSize code_base_ = 0;
    VkDeviceSize code_bytes_ = 0;
    bool registered_ = false;
    bool is_graphics_ = false;
    std::vector<pl6::SubgroupRequest> subgroup_requests_;  // one per stage, in creation order
    pl6::cached_pso::Key cache_key_;
};

