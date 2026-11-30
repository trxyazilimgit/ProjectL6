// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 16059-16665):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: ComputePreload, preload notes, pipeline and giant LRU rounds.
// Preceded by: d3d12/vk/query_heap.inc.
// ---- PROJECTL6_PIPELINE_PRELOAD (default on; =0 off) ----
// The first cutscene's title card came 15 s (run 176) to 144 s (run 166) after its sound: at scene start the title's
// submissions needed ~300 deferred compute pipelines at once ("submission waited 3793 ms ... for 300 deferred compute
// pipelines"), all in the pipeline cache but each still made by the driver from it (SPIR-V of 1-4 MiB read,
// vkCreateShaderModule, vkCreateComputePipelines with a cache hit: 0.3-1 s for a giant), on few threads, while the
// render thread waited. The title creates those PSOs long before (its boot and loading jobs); only their driver
// pipelines are deferred (PROJECTL6_LAZY_DEFERRED_SPIRV / PROJECTL6_LAZY_PIPELINES). This builds them ahead, in the
// background, in the order runs first used their shaders (<PSO dir>\used_order.txt), so the scene finds them built.
//
// What is preloaded: deferred compute PSOs whose shader name is in used_order.txt, offered as the title creates them
// (PipelineState::create_compute -> preload_offer). Each goes through PipelineState::preload_build ->
// build_compute(false): the first use's own path (its lock, the PSO journal / store, the two pipeline caches, the
// compile memory guard, gate::pace_deferred_compute's 20 per second, PROJECTL6_PIPELINE_RATE in the driver-call
// wrappers), into the very handle (lazy_compute_) the first use returns; a submission that needs one being preloaded
// waits on that same build (build_compute's lock) and raises its priority. Graphics pipelines: see
// PROJECTL6_PIPELINE_PRELOAD_GRAPHICS in start_pso_store (opt-in: the journal warm-up, restricted the same way).
// Bounds:
//   - cache only: a preload build asks the main and the side cache and compiles nothing; a miss is left to its first
//     use (no storm of giant compiles while the title loads). PROJECTL6_PIPELINE_PRELOAD_COMPILE=1 compiles misses too.
//     Without pipelineCreationCacheControl a lookup cannot be asked: the preload is then off unless COMPILE=1.
//   - window: only ranks below the furthest rank the title has bound this run + PROJECTL6_PIPELINE_PRELOAD_AHEAD (256);
//     lowest rank first.
//   - memory: the live code estimate of the giant LRU (giant_lru::caps(): every built deferred compute pipeline and
//     the graphics floor against PROJECTL6_ISA_BUDGET_MB, the giants against PROJECTL6_LRU_GIANT_CAP_MB) stays under
//     PROJECTL6_PIPELINE_PRELOAD_ISA_PCT (80) % of each with what is preloaded; no preload start while VRAM is over 90% of
//     its budget (DeviceState::vram_pressure). A preloaded pipeline counts toward those caps and is not evicted by
//     either LRU before its first use (PipelineState::lru_preload_exempt) for PROJECTL6_PIPELINE_PRELOAD_KEEP_MS (120000);
//     not used by then it is destroyed (preload_expire: as an eviction; its next use builds it from the cache).
//   - count: at most PROJECTL6_PIPELINE_PRELOAD_MAX (1024) preload builds, and none once the process has made
//     PROJECTL6_PIPELINE_PRELOAD_STOP_AT (1800) compute pipelines (the full-cache stall followed a cumulative ~1905, runs
//     57-72 and V1: driver_calls.h).
//   - title first: no preload build starts while a title thread waits in the runtime for pipelines
//     (wait_hold::title_waiting); PROJECTL6_PIPELINE_PRELOAD_THREADS (4, 1..8) workers below normal priority.
// Logs: "PROJECTL6_PIPELINE_PRELOAD: on ..." once; "PROJECTL6_PIPELINE_PRELOAD: preloaded a/b, hits h, misses m, waiting title
// w ..." every 10 s while something changed; the "submission waited ... deferred compute pipelines" lines say how
// many of those were preloaded.
// Lock order: mutex_ is never held while calling out (build, LRU, context), and never taken with lazy_compute_mutex_,
// lru_mutex, resource_mutex_ or the wait-hold mutex held; a PSO's destructor takes it (forget, waiting for a preload
// build of that PSO) before lru_mutex, and the workers take lru_mutex (the caps) with mutex_ released.
class ComputePreload {
public:
    struct Config {
        bool on = true;
        bool compile = false;
        unsigned threads = 4;
        std::uint32_t ahead = 256;
        unsigned max = 1024;
        unsigned stop_at = 1800;
        double isa_pct = 80;
        ULONGLONG keep_ms = 120000;
    };
    static const Config& config() {
        static const Config c = [] {
            const auto number = [](const char* name, double fallback) {
                char v[24] = {};
                if (!pl6_env::GetA(name, v, sizeof v)) return fallback;
                char* end = nullptr;
                const double n = std::strtod(v, &end);
                return end != v ? n : fallback;
            };
            Config out;
            out.on = number("PROJECTL6_PIPELINE_PRELOAD", 1) != 0;
            out.compile = number("PROJECTL6_PIPELINE_PRELOAD_COMPILE", 0) != 0;
            out.threads = unsigned(std::clamp(number("PROJECTL6_PIPELINE_PRELOAD_THREADS", 4), 1.0, 8.0));
            out.ahead = std::uint32_t(std::max(1.0, number("PROJECTL6_PIPELINE_PRELOAD_AHEAD", 256)));
            out.max = unsigned(std::max(0.0, number("PROJECTL6_PIPELINE_PRELOAD_MAX", 1024)));
            out.stop_at = unsigned(std::max(0.0, number("PROJECTL6_PIPELINE_PRELOAD_STOP_AT", 1800)));
            out.isa_pct = std::clamp(number("PROJECTL6_PIPELINE_PRELOAD_ISA_PCT", 80), 1.0, 100.0);
            out.keep_ms = ULONGLONG(std::max(1000.0, number("PROJECTL6_PIPELINE_PRELOAD_KEEP_MS", 120000)));
            return out;
        }();
        return c;
    }
    static ComputePreload& get() {
        static ComputePreload* preload = new ComputePreload;  // never destroyed, as the other worker pools
        return *preload;
    }

    void offer(PipelineState* pso) {
        bool start = false;
        {
            std::lock_guard lock(mutex_);
            Entry& e = entries_[pso];
            e.rank = pso->preload_rank_;
            e.words = pso->lru_words();
            e.giant = e.words >= giant_lru::words_threshold();
            queue_.emplace(e.rank, pso);
            pso->preload_registered_ = true;
            ++offered_;
            if (!device_) device_ = &pso->device_;
            if (!started_) start = started_ = true;
        }
        if (start) begin();
        changed_.notify_all();
    }

    void forget(PipelineState* pso) {
        std::unique_lock lock(mutex_);
        const auto it = entries_.find(pso);
        if (it == entries_.end()) return;
        changed_.wait(lock, [&] { return !it->second.busy; });  // a preload build or expiry of it ends first
        for (auto [q, end] = queue_.equal_range(it->second.rank); q != end; ++q)
            if (q->second == pso) {
                queue_.erase(q);
                break;
            }
        entries_.erase(it);
    }

    void note_use(std::uint32_t rank) {
        const std::uint32_t reach = rank + 1;
        std::uint32_t was = frontier_.load(std::memory_order_relaxed);
        while (reach > was && !frontier_.compare_exchange_weak(was, reach, std::memory_order_relaxed)) {
        }
    }
    // The window's end: ranks below it may be preloaded now.
    std::uint32_t window_limit() const { return frontier_.load(std::memory_order_relaxed) + config().ahead; }

private:
    struct Entry {
        std::uint32_t rank = ~std::uint32_t(0);
        std::size_t words = 0;
        bool giant = false;
        bool busy = false;  // a worker builds or expires it now (the PSO is alive: forget waits)
        bool kept = false;  // preloaded and not used yet: expired after its keep time
    };
    // The live code estimate (giant_lru::caps()) of what is built now, refreshed every 250 ms under lru_mutex.
    struct Isa {
        double total = 0, giants = 0;
        ULONGLONG at = 0;
    };

    void begin() {
        const Config& c = config();
        std::fprintf(stderr,
                     "[rt] PROJECTL6_PIPELINE_PRELOAD: on: %zu names in used_order.txt; deferred compute PSOs with one of "
                     "them are built ahead as the title creates them, lowest rank first, on %u threads below normal "
                     "priority; window %u ranks past the furthest the title has bound (PROJECTL6_PIPELINE_PRELOAD_AHEAD); %s; "
                     "caps: %.0f%% of the ISA budget %.0f MiB and of the giant cap %.0f MiB, %u preload builds, none "
                     "past %u compute pipelines made; kept unused %llu ms; paused while the title waits for pipelines "
                     "(PROJECTL6_PIPELINE_PRELOAD=0 off)\n",
                     used_order_ranks().size(), c.threads, c.ahead,
                     c.compile ? "cache misses compiled (PROJECTL6_PIPELINE_PRELOAD_COMPILE=1)"
                               : "cache hits only, a miss is left to its first use",
                     c.isa_pct, giant_lru::caps().total_budget, giant_lru::caps().cap_mib, c.max, c.stop_at,
                     static_cast<unsigned long long>(c.keep_ms));
        for (unsigned i = 0; i < c.threads; ++i) std::thread([this] { work(); }).detach();
        std::thread([this] { tend(); }).detach();
    }

    Isa isa_now() {
        {
            std::lock_guard lock(isa_mutex_);
            if (isa_.at && GetTickCount64() - isa_.at < 250) return isa_;
        }
        Isa fresh;
        if (device_) {
            std::lock_guard lru(device_->lru_mutex);
            const std::size_t threshold = giant_lru::words_threshold();
            for (PipelineState* p : device_->lru_pipelines) {
                if (!p->lru_built()) continue;
                const double mib = giant_lru::isa_mib(p->lru_words());
                fresh.total += mib;
                if (p->lru_words() >= threshold) fresh.giants += mib;
            }
        }
        fresh.total +=
            double(giant_lru::graphics_words.load(std::memory_order_relaxed)) / 1e6 * giant_lru::caps().graphics_mib_per_mword;
        fresh.at = GetTickCount64();
        std::lock_guard lock(isa_mutex_);
        isa_ = fresh;
        return isa_;
    }
    // Whether `e` fits under the caps with what preload builds have added since the estimate was taken.
    bool fits(const Entry& e, const Isa& isa) const {
        const giant_lru::Caps& caps = giant_lru::caps();
        const double pct = config().isa_pct / 100.0;
        const double mib = giant_lru::isa_mib(e.words);
        const double added = added_mib_.load(std::memory_order_relaxed);
        if (caps.total_budget > 0 && isa.total + added + mib > caps.total_budget * pct) return false;
        if (e.giant && caps.cap_mib > 0 && isa.giants + added + mib > caps.cap_mib * pct) return false;
        return true;
    }

    void work() {
        const Config& c = config();
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        for (;;) {
            // PROJECTL6_PIPELINE_PRELOAD_LOST_STOP (default on; =0 builds on, as before): after a device loss no preload
            // build starts (the driver calls would fail or hang on a lost device, and nothing will use them).
            static const bool lost_stop = [] {
                char v[4] = {};
                return !(pl6_env::GetA("PROJECTL6_PIPELINE_PRELOAD_LOST_STOP", v, sizeof v) && v[0] == '0');
            }();
            if (lost_stop && device_ && device_->context && device_->context->is_device_lost()) {
                if (!lost_logged_.exchange(true))
                    std::fprintf(stderr, "[rt] PROJECTL6_PIPELINE_PRELOAD: the device is lost: no more preload builds\n");
                Sleep(1000);
                continue;
            }
            // Nothing starts while the title waits for pipelines, VRAM is tight, or a count cap is reached.
            if (pl6::wait_hold::title_waiting()) {
                title_pauses_.fetch_add(1, std::memory_order_relaxed);
                Sleep(20);
                continue;
            }
            const unsigned made = g_pipeline_builds[0].load(std::memory_order_relaxed);
            if ((c.max && preloads_.load(std::memory_order_relaxed) >= c.max) || (c.stop_at && made >= c.stop_at)) {
                if (!count_capped_.exchange(true))
                    std::fprintf(stderr, "[rt] PROJECTL6_PIPELINE_PRELOAD: no more preload builds: %u done (cap %u), %u "
                                 "compute pipelines made in all (stop at %u)\n",
                                 preloads_.load(), c.max, made, c.stop_at);
                Sleep(1000);
                continue;
            }
            if (device_ && device_->vram_pressure()) {
                vram_pauses_.fetch_add(1, std::memory_order_relaxed);
                Sleep(500);
                continue;
            }
            const Isa isa = isa_now();
            PipelineState* pso = nullptr;
            std::uint32_t rank = 0;
            {
                std::unique_lock lock(mutex_);
                const std::uint32_t limit = frontier_.load(std::memory_order_relaxed) + c.ahead;
                bool capped = false;
                for (auto it = queue_.begin(); it != queue_.end() && it->first < limit; ++it) {
                    const Entry& e = entries_[it->second];
                    if (!fits(e, isa)) {
                        capped = true;
                        continue;
                    }
                    pso = it->second;
                    rank = it->first;
                    queue_.erase(it);
                    break;
                }
                if (!pso) {
                    if (capped) isa_capped_.fetch_add(1, std::memory_order_relaxed);
                    changed_.wait_for(lock, std::chrono::milliseconds(capped ? 500 : 200));
                    continue;
                }
                entries_[pso].busy = true;
                if (pso->preload_state_) pso->preload_state_->store(pl6::preload_building, std::memory_order_relaxed);
            }
            preloads_.fetch_add(1, std::memory_order_relaxed);
            const auto from = std::chrono::steady_clock::now();
            const PipelineState::PreloadOutcome outcome = pso->preload_build(c.keep_ms, c.compile);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);  // raised for an urgent caller
            {
                std::lock_guard lock(mutex_);
                Entry& e = entries_[pso];
                e.busy = false;
                std::uint8_t state = pl6::preload_none;
                switch (outcome) {
                case PipelineState::PreloadOutcome::built:
                    ++built_;
                    if (c.compile) ++compiled_or_hit_;
                    else ++hits_;
                    e.kept = true;
                    state = pl6::preload_built;
                    added_mib_.store(added_mib_.load(std::memory_order_relaxed) + giant_lru::isa_mib(e.words),
                                     std::memory_order_relaxed);
                    build_ms_ += ms;
                    break;
                case PipelineState::PreloadOutcome::missed: ++misses_; state = pl6::preload_left; break;
                case PipelineState::PreloadOutcome::failed: ++failed_; state = pl6::preload_left; break;
                case PipelineState::PreloadOutcome::already: ++already_; break;
                case PipelineState::PreloadOutcome::used: ++used_first_; break;
                }
                if (pso->preload_state_) pso->preload_state_->store(state, std::memory_order_relaxed);
                (void)rank;
            }
            changed_.notify_all();
        }
    }

    // Every second: preloaded pipelines kept too long unused are destroyed; every 10 s a progress line (when
    // something changed); the ISA estimate's own preload share is dropped once a fresh estimate includes it.
    void tend() {
        unsigned ticks = 0;
        std::string last;
        for (;;) {
            Sleep(1000);
            {
                std::lock_guard lock(isa_mutex_);
                isa_.at = 0;  // the next estimate is fresh and has every preloaded pipeline in it
            }
            added_mib_.store(0, std::memory_order_relaxed);
            const ULONGLONG now = GetTickCount64();
            std::vector<PipelineState*> due;
            {
                std::lock_guard lock(mutex_);
                for (auto& [pso, e] : entries_) {
                    if (!e.kept || e.busy) continue;
                    if (pso->preload_used()) {
                        e.kept = false;
                        ++used_after_;
                        continue;
                    }
                    if (!pso->preload_keep_passed(now)) continue;
                    e.busy = true;
                    due.push_back(pso);
                }
            }
            for (PipelineState* pso : due) {
                const bool gone = pso->preload_expire();
                std::lock_guard lock(mutex_);
                Entry& e = entries_[pso];
                e.busy = false;
                if (gone) {
                    e.kept = false;
                    ++expired_;
                    if (pso->preload_state_) pso->preload_state_->store(pl6::preload_left, std::memory_order_relaxed);
                } else if (!pso->preload_keep_passed(now)) {
                    e.kept = false;  // resolved meanwhile: the LRU's
                }
            }
            if (!due.empty()) changed_.notify_all();
            if (++ticks % 10) continue;
            char line[512];
            std::string key;
            {
                std::lock_guard lock(mutex_);
                // The pause counters move while the title plays: a line only when the preload's own counts changed.
                key = std::to_string(built_) + "/" + std::to_string(offered_) + "/" + std::to_string(misses_) + "/" +
                      std::to_string(expired_) + "/" + std::to_string(used_after_);
                std::size_t kept = 0;
                for (const auto& [pso, e] : entries_) kept += e.kept ? 1 : 0;
                std::snprintf(line, sizeof line,
                              "preloaded %llu/%llu, hits %llu, misses %llu, waiting title %llu (pauses of 20 ms); "
                              "%llu compiled, %llu failed, %llu used by the title first, %llu built already, %llu used "
                              "after their preload, %zu kept unused, %llu expired; %zu queued, window below rank %u; "
                              "%llu waits on the ISA caps, %llu on VRAM; %.0f ms average a preload",
                              u(built_), u(offered_), u(hits_), u(misses_), u(title_pauses_.load()),
                              u(compiled_or_hit_), u(failed_), u(used_first_), u(already_), u(used_after_), kept,
                              u(expired_), queue_.size(), frontier_.load() + config().ahead, u(isa_capped_.load()),
                              u(vram_pauses_.load()), built_ ? build_ms_ / double(built_) : 0.0);
            }
            if (key == last) continue;
            last = key;
            std::fprintf(stderr, "[rt] PROJECTL6_PIPELINE_PRELOAD: %s\n", line);
        }
    }
    static unsigned long long u(std::uint64_t v) { return static_cast<unsigned long long>(v); }

    std::mutex mutex_;  // guards entries_, queue_, started_, device_ and the counts below (not the atomics)
    std::condition_variable changed_;
    std::map<PipelineState*, Entry> entries_;
    std::multimap<std::uint32_t, PipelineState*> queue_;  // not tried yet, by used_order.txt rank
    bool started_ = false;
    DeviceState* device_ = nullptr;  // set once, with the first offer
    std::uint64_t offered_ = 0, built_ = 0, hits_ = 0, compiled_or_hit_ = 0, misses_ = 0, failed_ = 0, already_ = 0,
                  used_first_ = 0, used_after_ = 0, expired_ = 0;
    double build_ms_ = 0;
    std::atomic<std::uint32_t> frontier_{0};  // 1 + the highest rank the title has bound this run
    std::atomic<std::uint64_t> preloads_{0}, title_pauses_{0}, vram_pauses_{0}, isa_capped_{0};
    std::atomic<bool> count_capped_{false};
    std::atomic<bool> lost_logged_{false};  // PROJECTL6_PIPELINE_PRELOAD_LOST_STOP
    std::atomic<double> added_mib_{0};  // ISA estimate of what preload built since the last fresh estimate
    std::mutex isa_mutex_;              // guards isa_ (taken alone)
    Isa isa_;
};

bool preload_on() {
    static const bool on = [] {
        const ComputePreload::Config& c = ComputePreload::config();
        if (!c.on || g_pso_precompile.load()) return false;
        if (used_order_ranks().empty()) {
            std::fprintf(stderr, "[rt] PROJECTL6_PIPELINE_PRELOAD: off: used_order.txt is empty or missing\n");
            return false;
        }
        if (!c.compile && !g_pipeline_cache_control.load()) {
            std::fprintf(stderr, "[rt] PROJECTL6_PIPELINE_PRELOAD: off: no pipelineCreationCacheControl, so a cache lookup "
                                 "cannot be asked without compiling (PROJECTL6_PIPELINE_PRELOAD_COMPILE=1 compiles)\n");
            return false;
        }
        return true;
    }();
    return on;
}
void preload_offer(PipelineState* pso) { ComputePreload::get().offer(pso); }
void preload_forget(PipelineState* pso) { ComputePreload::get().forget(pso); }
void preload_note_use(const std::string& name) {
    if (!preload_on()) return;
    const std::uint32_t rank = used_order_rank(name);
    if (rank != ~std::uint32_t(0)) ComputePreload::get().note_use(rank);
}

// ---- Pipeline LRU (PROJECTL6_DRIVER_CODE_CAP_MB, default 0 = off; e.g. 1536 turns it on) ----
// Off by default since run 81: it evicted 8 x 16 pipelines (8.7M words) and the driver share did not move at all
// ("1500 -> 1500", "2134 -> 2134"), so destroying pipelines gives the NVIDIA driver's share nothing back and only
// costs rebuilds. The code stays for experiments.
// Runs 79 and 80 both stalled the GPU with the driver's own device-local share (heap usage less what the runtime
// allocated: its shader/ISA heap and the like) at 2123-2145 and 2137 MiB, while the counted total and the budget
// differed: an internal NVIDIA code heap limit near 2 GiB is suspected, not VRAM as a whole. So the driver's share is
// kept under a cap: from 128 MiB below it, deferred compute pipelines not used for PROJECTL6_PIPELINE_LRU_IDLE_MS
// (default 5000) are destroyed (the giants of 500k words and up first, then the least recently used), at most 16 a
// round (every 500 ms). The deletion queue destroys each once the GPU has passed every submission made before
// (VulkanContext::evict_compute_pipeline), and its next dispatch builds it again: from the pipeline cache, with its
// words read from the library again (PipelineState::build_compute). Each round that evicts logs
// "pipeline lru: evicted N (...)", and the next one what the driver's share did since.
void pipeline_lru_round(DeviceState& device) {
    static const std::uint64_t cap = [] {
        char t[16] = {};
        return (pl6_env::GetA("PROJECTL6_DRIVER_CODE_CAP_MB", t, sizeof t) ? std::strtoull(t, nullptr, 10)
                                                                                  : 0ull) << 20;
    }();
    static const double idle_ms = [] {
        char t[16] = {};
        return pl6_env::GetA("PROJECTL6_PIPELINE_LRU_IDLE_MS", t, sizeof t) ? std::strtod(t, nullptr) : 5000.0;
    }();
    if (!cap) return;
    const std::uint64_t used = pl6::driver_calls::local_usage();
    if (!used) return;  // no VK_EXT_memory_budget
    const std::uint64_t counted = pl6::driver_calls::counted_local.load(std::memory_order_relaxed);
    const std::uint64_t own = used > counted ? used - counted : 0;
    static std::uint64_t reported_from = 0;  // the share when the last eviction round ran (0: none since reported)
    static unsigned last_evicted = 0;
    if (reported_from) {
        std::fprintf(stderr, "[rt] d3d12: pipeline lru: driver share %.0f -> %.0f MiB in the 500 ms after evicting %u\n",
                     double(reported_from) / 1048576.0, double(own) / 1048576.0, last_evicted);
        reported_from = 0;
    }
    if (own + (std::uint64_t(128) << 20) < cap) return;
    const double now = pl6::submit_log::now_ms();
    struct Candidate {
        PipelineState* pso;
        bool giant;
        double last;
    };
    std::lock_guard lock(device.lru_mutex);
    std::vector<Candidate> candidates;
    for (PipelineState* pso : device.lru_pipelines) {
        if (!pso->lru_built()) continue;
        const double last = pso->lru_last_use();
        if (now - last < idle_ms) continue;
        if (pso->lru_preload_exempt()) continue;  // PROJECTL6_PIPELINE_PRELOAD: preloaded, not used yet
        candidates.push_back({pso, pso->lru_words() >= 500000, last});
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.giant != b.giant ? a.giant : a.last < b.last;
    });
    unsigned evicted = 0;
    std::uint64_t words = 0;
    std::string names;
    for (const Candidate& c : candidates) {
        if (evicted >= 16) break;
        if (!c.pso->lru_evict()) continue;
        ++evicted;
        words += c.pso->lru_words();
        if (evicted <= 4) names += (names.empty() ? "" : ", ") + c.pso->lru_name();
    }
    static std::atomic<unsigned> idle_told{0};
    if (!evicted) {
        if (idle_told.fetch_add(1, std::memory_order_relaxed) < 8)
            std::fprintf(stderr, "[rt] d3d12: pipeline lru: driver share %.0f MiB near the cap %.0f MiB, but no "
                                 "deferred compute pipeline is idle for %.0f ms (%zu candidates)\n",
                         double(own) / 1048576.0, double(cap) / 1048576.0, idle_ms, candidates.size());
        return;
    }
    std::fprintf(stderr, "[rt] d3d12: pipeline lru: evicted %u (%.1fM SPIR-V words: %s%s) at driver share %.0f MiB "
                         "(cap %.0f MiB)\n",
                 evicted, double(words) / 1e6, names.c_str(), evicted > 4 ? ", ..." : "", double(own) / 1048576.0,
                 double(cap) / 1048576.0);
    reported_from = own;
    last_evicted = evicted;
}

// ---- Giant LRU (on by default; PROJECTL6_LRU_GIANT=0 turns it off) ----
// Offline (projectl6rt --precompile with PROJECTL6_PRECOMPILE_KEEP=1 and run 81's 1027 deferred compute shaders, all from
// the cache): the driver's own device-local share climbed 25 -> 1694 MiB as they stayed alive, almost all of it from
// the ~165 giants (500k SPIR-V words and up, about 10 MiB of driver VRAM each); with each destroyed after its build
// (5490 creations) it peaked at 646 MiB: destroyed space is reused, though usage does not drop. Run 81's LRU had
// evicted mostly small pipelines (128 for 8.7M words) and found no giant idle for its 5 s, so it showed nothing.
// This one evicts giants first: while their estimated live ISA (PROJECTL6_LRU_GIANT_MIB_PER_MWORD, default 4.2 MiB
// per million words) is over PROJECTL6_LRU_GIANT_CAP_MB (default 600, +8 giants' worth per thrash), or more than
// PROJECTL6_LRU_GIANT_CAP are built (a count, off by default), the least recently used giants idle for
// PROJECTL6_LRU_GIANT_IDLE_MS (default 500) are evicted, at most 48 a round (every 500 ms); while the whole code-heap
// budget below is over, any idle deferred compute pipeline goes, oldest first. Eviction defers the
// destroy until the GPU has passed every submission made before on all queues (evict_compute_pipeline); the next
// use builds it again from the pipeline cache (PipelineState::build_compute logs each rebuild with its time).
void giant_lru_round(DeviceState& device) {
    const auto env = [](const char* name, double fallback) {
        char t[24] = {};
        return pl6_env::GetA(name, t, sizeof t) ? std::strtod(t, nullptr) : fallback;
    };
    static const bool on = env("PROJECTL6_LRU_GIANT", 1) != 0;
    // The budget is the giants' live machine code (ISA), what fills the driver's shader code heap: that heap grows
    // in doubling chunks that stay (run 84: +12, +24, ... +384, +768 MiB, the last two at lib_cs_02768 and
    // lib_cs_01562, then DEVICE_LOST at a 2.06 GiB share), so the live ISA is kept under the capacity the chunks
    // before the 768 MiB one give (about 756 MiB, less the other pipelines' code). Estimated from the SPIR-V words:
    // 3.8 MiB per million (lib_cs_01606, 1.295M words, 4.89 MB of ISA; VK_KHR_pipeline_executable_properties would
    // need the capture flag at creation, a different pipeline-cache key). Run 82: ~120 giants hot within 1 s, about
    // 570 MiB of ISA by this estimate, so the default cap sits just above it. PROJECTL6_LRU_GIANT_CAP (a count) is
    // off by default (0).
    static const double cap_count = env("PROJECTL6_LRU_GIANT_CAP", 0), cap_mib = giant_lru::caps().cap_mib,
                        mib_per_mword = giant_lru::caps().mib_per_mword,
                        idle_ms = env("PROJECTL6_LRU_GIANT_IDLE_MS", 500);
    // And the code heap as a whole: all deferred compute pipelines built and every graphics pipeline
    // (PROJECTL6_ISA_GRAPHICS_MIB_PER_MWORD, default 0.5) are kept under PROJECTL6_ISA_BUDGET_MB (default 700, 0 off)
    // by evicting any idle deferred compute pipeline, oldest first: runs 84, 86 and 87 stalled right after the heap's
    // 768 MiB chunk was made (the chunks before it hold about 756 MiB), so the live code stays under that. The ISA
    // per SPIR-V word grows with the module: offline Binary Size over 873 deferred modules is 1.9 MiB per million
    // words under 50k words, 2.7-3.2 from 50k to 200k, 4.05 from 200k (13 modules); and the heap steps of runs 84-87
    // (the words built when each +384 / +768 MiB chunk was made, against the chunks before it) give 3.75-4.4 for the
    // big unmeasured ones. So 2.0 under 50k words (PROJECTL6_ISA_SMALL_MIB_PER_MWORD), 3.0 under 200k
    // (PROJECTL6_ISA_MID_MIB_PER_MWORD) and the giants' rate from 200k: that puts those seven +384 / +768 steps at
    // 0.94-1.08 of the capacity before them. The heap steps leave no room for the graphics words at 2.7 (they would
    // add ~230 MiB), hence 0.5.
    // (PROJECTL6_ISA_BUDGET_MB, PROJECTL6_ISA_GRAPHICS_MIB_PER_MWORD, PROJECTL6_ISA_SMALL_MIB_PER_MWORD and
    // PROJECTL6_ISA_MID_MIB_PER_MWORD: giant_lru::caps(), shared with PROJECTL6_PIPELINE_PRELOAD.)
    static const double total_budget = giant_lru::caps().total_budget,
                        graphics_mib_per_mword = giant_lru::caps().graphics_mib_per_mword;
    const auto isa_mib = [](std::size_t words) { return giant_lru::isa_mib(words); };
    static std::atomic<bool> announced{false};
    if (!on || cap_mib <= 0) return;
    if (!announced.exchange(true))
        std::fprintf(stderr, "[rt] d3d12: giant lru: on (giants of %zu words and up; cap %.0f MiB of ISA estimated at "
                             "%.1f MiB per million words%s; idle %.0f ms; PROJECTL6_LRU_GIANT=0 turns it off)\n",
                     giant_lru::words_threshold(), cap_mib, mib_per_mword,
                     cap_count > 0 ? " or a count cap (PROJECTL6_LRU_GIANT_CAP)" : "", idle_ms);
    const std::size_t threshold = giant_lru::words_threshold();
    const double bonus = double(giant_lru::cap_bonus.load());
    const double now = pl6::submit_log::now_ms();
    struct Candidate {
        PipelineState* pso;
        double last, mib;
        bool giant;
    };
    std::lock_guard lock(device.lru_mutex);
    std::vector<Candidate> idle;
    double live = 0, live_mib = 0, all_mib = 0;
    for (PipelineState* pso : device.lru_pipelines) {
        if (!pso->lru_built()) continue;
        const double mib = isa_mib(pso->lru_words());
        const bool giant = pso->lru_words() >= threshold;
        all_mib += mib;
        if (giant) {
            ++live;
            live_mib += mib;
        }
        const double last = pso->lru_last_use();
        // PROJECTL6_PIPELINE_PRELOAD: a pipeline preloaded and not used yet counts toward the caps but is not evicted
        // before its first use or its keep time (PROJECTL6_PIPELINE_PRELOAD_KEEP_MS; ComputePreload expires it then).
        if (pso->lru_preload_exempt()) continue;
        if (now - last >= idle_ms) idle.push_back({pso, last, mib, giant});
    }
    const double count_limit = cap_count > 0 ? cap_count + bonus : 1e18;
    const double average_mib = live ? live_mib / live : 0;
    const double graphics_mib = double(giant_lru::graphics_words.load(std::memory_order_relaxed)) / 1e6 *
                                graphics_mib_per_mword;
    const double mib_limit = cap_mib + bonus * average_mib;
    // The whole live estimate (every built deferred compute pipeline and the graphics floor) against the budget:
    // any idle deferred compute pipeline may go for it, oldest first; the giants' own cap only evicts giants. The
    // thrash bonus raises the giants' cap only: past the budget the heap needs its 768 MiB chunk, and that stalls.
    double total = all_mib + graphics_mib;
    const double budget = total_budget > 0 ? total_budget : 1e18;
    const auto giants_over = [&] { return live > count_limit || live_mib > mib_limit; };
    const auto total_over = [&] { return total > budget; };
    if (!giants_over() && !total_over()) return;
    std::sort(idle.begin(), idle.end(), [](const Candidate& a, const Candidate& b) { return a.last < b.last; });
    unsigned evicted = 0, evicted_small = 0;
    double evicted_mib = 0;
    std::string names;
    for (const Candidate& c : idle) {
        if (evicted >= 48 || (!giants_over() && !total_over())) break;
        if (!total_over() && !c.giant) continue;  // only the giants' cap is over
        if (!c.pso->lru_evict()) continue;
        ++evicted;
        evicted_mib += c.mib;
        total -= c.mib;
        if (!c.giant) ++evicted_small;
        if (c.giant) {
            --live;
            live_mib -= c.mib;
        }
        if (evicted <= 3) names += (names.empty() ? "" : ", ") + c.pso->lru_name();
    }
    const std::uint64_t used = pl6::driver_calls::local_usage();
    const std::uint64_t counted = pl6::driver_calls::counted_local.load(std::memory_order_relaxed);
    const double own = used > counted ? double(used - counted) / 1048576.0 : 0.0;
    static std::atomic<unsigned> blocked_told{0};
    if (!evicted) {
        if (blocked_told.fetch_add(1) < 8)
            std::fprintf(stderr, "[rt] d3d12: giant lru: %.0f giants built (%.0f MiB ISA est., cap %.0f), live total "
                                 "%.0f MiB (budget %.0f) but none idle for %.0f ms; driver share %.0f MiB\n",
                         live, live_mib, mib_limit, total, budget < 1e17 ? budget : 0.0, idle_ms, own);
        return;
    }
    const std::uint64_t evicted_all = giant_lru::evictions.fetch_add(evicted) + evicted;
    const std::uint64_t rebuilt = giant_lru::rebuilds.load();
    std::fprintf(stderr, "[rt] d3d12: giant lru: evicted %u (%u under the giant size; %.0f MiB ISA est.: %s%s); now "
                         "%.0f giants built, %.0f MiB ISA est. (cap %.0f MiB; all deferred compute %.0f + graphics "
                         "%.0f = %.0f of %.0f MiB); driver share %.0f MiB; %llu evicted in all, %llu rebuilt (%.0f ms "
                         "average, %llu ms max), %llu thrashes\n",
                 evicted, evicted_small, evicted_mib, names.c_str(), evicted > 3 ? ", ..." : "", live, live_mib,
                 mib_limit,
                 total - graphics_mib, graphics_mib, total, budget < 1e17 ? budget : 0.0, own,
                 static_cast<unsigned long long>(evicted_all), static_cast<unsigned long long>(rebuilt),
                 rebuilt ? double(giant_lru::rebuild_ms_total.load()) / double(rebuilt) : 0.0,
                 static_cast<unsigned long long>(giant_lru::rebuild_ms_max.load()),
                 static_cast<unsigned long long>(giant_lru::thrashes.load()));
}

