// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 8316-8766):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: pipeline build counters, SpirvMetaCache, PipelineWorkers, lazy compute, used order, LazyComputeWorkers, DriverTimer.
// Preceded by: d3d12/vk/formats_device.inc.
void count_pipeline_build(bool graphics) {
    std::atomic<unsigned>* const counts = g_pipeline_builds;
    const unsigned n = counts[graphics].fetch_add(1, std::memory_order_relaxed) + 1;
    if (n % 1000 == 0 || n == 1)
        std::fprintf(stderr, "[rt] d3d12: %u %s pipelines built (%u %s)\n", n, graphics ? "graphics" : "compute",
                     counts[!graphics].load(std::memory_order_relaxed), graphics ? "compute" : "graphics");
}

// Background pipeline compiles (PipelineState::variant / format_variant). A variant the replay asks for used to be
// compiled on the submitting thread, inside ExecuteCommandLists ("replay 36130.7 ms", many single builds of 1.4-5 s).
// It is now queued here and the draw that wanted it is skipped until it exists (kPipelinePending, like the lazy
// compute pipelines). PROJECTL6_ASYNC_PIPELINES=0 compiles in place as before; PROJECTL6_PIPELINE_THREADS sets the
// worker count (default: half the logical processors, 2..8).
bool async_pipelines() {
    static const bool on = [] {
        // Only where a skipped draw is allowed (PROJECTL6_SKIP_UNRESOLVED_DRAWS=1, as play.ps1 runs); elsewhere a
        // pending pipeline would fail the list.
        char v[4] = {}, skip[4] = {};
        return !(pl6_env::GetA("PROJECTL6_ASYNC_PIPELINES", v, sizeof v) && v[0] == '0') &&
               pl6_env::GetA("PROJECTL6_SKIP_UNRESOLVED_DRAWS", skip, sizeof skip) && skip[0] == '1';
    }();
    return on;
}

// Shader modules live only while a pipeline is created from them. The driver keeps a copy of the SPIR-V of every
// live VkShaderModule in its own arenas (about 16.9k modules of ~0.6 MB, ~10 GB of nvoglv64 private memory in the
// retail boot), and a pipeline needs its modules only during vkCreate*Pipelines (the spec lets them be destroyed
// after). A PSO keeps where each stage's words come from (the shader library's entry, read again through its LRU
// cache or the file, or its own copy when the words were edited for this PSO) and makes the modules again for each
// later build (variants, a lazy first build). PROJECTL6_DROP_MODULES=0 keeps every PSO's modules for its life, as
// before (shared between PSOs with the same words, PROJECTL6_SHARE_MODULES).
bool drop_modules() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_DROP_MODULES", v, sizeof v) && v[0] == '0');
    }();
    return on;
}

// A graphics PSO not built at its creation (formats from the bound targets: pso_formats_from_targets_hint, or
// PROJECTL6_LAZY_PIPELINES=1) makes no shader modules there at all: build() makes them from the stage sources.
// PROJECTL6_DEFER_MODULES=0 makes them at creation again (and drops them right after).
bool defer_stage_modules() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_DEFER_MODULES", v, sizeof v) && v[0] == '0');
    }();
    static const bool lazy = [] {
        char v[8] = {};
        return pl6_env::GetA("PROJECTL6_LAZY_PIPELINES", v, sizeof v) && v[0] == '1';
    }();
    return on && drop_modules() && (pl6::pso_formats_from_targets_hint || lazy);
}

// What a graphics PSO's creation learns from a stage's SPIR-V words, kept per module so the words need not be read
// there (run 15: 11.5 GiB of SPIR-V, 23k files read once each at PSO creation, ~15 s of the black startup minute).
// Keyed by the module name and its file stamp (ShaderLibrary::spirv_stamp); persisted in
// %LOCALAPPDATA%\ProjectL6\spirv_meta.bin (appended as modules are first read; a few MB) and loaded at first use.
// The words are still read when the PSO is built now, when its words are edited (f16 halves, D24, A8 targets) or
// when no metadata is known. PROJECTL6_SPIRV_META=0 turns it off (the words are read at every creation, as before).
struct SpirvMeta {
    std::uint64_t stamp = 0;
    std::uint64_t hash = 0;  // pl6::pso_journal::hash_words of the unedited words
    std::uint32_t words = 0;
    bool inner_valid = false, fully_covered = false, post_depth = false;
    bool writable_storage = false;
    bool rect_ok = false;
    std::vector<pl6::rect_list::Output> rect_outputs;
};

class SpirvMetaCache {
public:
    static SpirvMetaCache& get() {
        static auto* cache = new SpirvMetaCache;  // immortal
        return *cache;
    }
    static bool enabled() {
        static const bool on = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_SPIRV_META", v, sizeof v) && v[0] == '0');
        }();
        return on;
    }
    bool find(const std::string& name, std::uint64_t stamp, SpirvMeta& out) {
        std::lock_guard lock(mutex_);
        load_locked();
        const auto it = map_.find(name);
        const bool hit = it != map_.end() && it->second.stamp == stamp && stamp;
        if (hit) out = it->second;
        const std::uint64_t n = ++(hit ? hits_ : misses_);
        if ((n & (n - 1)) == 0 && n >= 256)
            std::fprintf(stderr, "[rt] d3d12: SPIR-V metadata cache: %llu hits, %llu misses, %zu modules known\n",
                         static_cast<unsigned long long>(hits_), static_cast<unsigned long long>(misses_), map_.size());
        return hit;
    }
    static SpirvMeta compute(const std::vector<std::uint32_t>& words, std::uint64_t stamp) {
        SpirvMeta m;
        m.stamp = stamp;
        m.hash = pl6::pso_journal::hash_words(words);
        m.words = std::uint32_t(words.size());
        const auto inner = pl6::conservative_raster::inner_coverage_requirements(words);
        m.inner_valid = inner.valid;
        m.fully_covered = inner.fully_covered;
        m.post_depth = inner.post_depth;
        m.writable_storage = pl6::spirv_declares_writable_storage(words);
        m.rect_ok = pl6::rect_list::vertex_outputs(words, m.rect_outputs);
        return m;
    }
    void store(const std::string& name, const SpirvMeta& m) {
        if (!m.stamp) return;
        std::lock_guard lock(mutex_);
        load_locked();
        auto [it, fresh] = map_.insert_or_assign(name, m);
        (void)it;
        if (!file_) return;
        // name length, name, stamp, hash, words, flags, rect output count, (location, components)...
        const std::uint16_t length = std::uint16_t(std::min<std::size_t>(name.size(), 0xffff));
        std::uint8_t flags = (m.inner_valid ? 1 : 0) | (m.fully_covered ? 2 : 0) | (m.post_depth ? 4 : 0) |
                             (m.writable_storage ? 8 : 0) | (m.rect_ok ? 16 : 0);
        const std::uint8_t outputs = std::uint8_t(std::min<std::size_t>(m.rect_outputs.size(), 255));
        std::fwrite(&length, 2, 1, file_);
        std::fwrite(name.data(), 1, length, file_);
        std::fwrite(&m.stamp, 8, 1, file_);
        std::fwrite(&m.hash, 8, 1, file_);
        std::fwrite(&m.words, 4, 1, file_);
        std::fwrite(&flags, 1, 1, file_);
        std::fwrite(&outputs, 1, 1, file_);
        for (std::size_t i = 0; i < outputs; ++i) {
            const std::uint8_t pair[2] = {std::uint8_t(m.rect_outputs[i].location),
                                          std::uint8_t(m.rect_outputs[i].components)};
            std::fwrite(pair, 1, 2, file_);
        }
        if (++unflushed_ >= 64) {
            std::fflush(file_);
            unflushed_ = 0;
        }
    }

private:
    static constexpr std::uint32_t kMagic = 0x4d565053;  // "SPVM"
    static constexpr std::uint32_t kVersion = 1;

    void load_locked() {
        if (loaded_) return;
        loaded_ = true;
        char base[MAX_PATH] = {};
        const DWORD n = pl6_env::GetA("LOCALAPPDATA", base, sizeof base);
        if (!n || n >= sizeof base) return;
        std::string dir = std::string(base) + "\\ProjectL6";
        CreateDirectoryA(dir.c_str(), nullptr);
        const std::string path = dir + "\\spirv_meta.bin";
        std::size_t records = 0;
        bool good_header = false;
        if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
            std::uint32_t head[2] = {};
            good_header = std::fread(head, 4, 2, f) == 2 && head[0] == kMagic && head[1] == kVersion;
            while (good_header) {
                std::uint16_t length = 0;
                if (std::fread(&length, 2, 1, f) != 1) break;
                std::string name(length, '\0');
                SpirvMeta m;
                std::uint8_t flags = 0, outputs = 0;
                if (std::fread(name.data(), 1, length, f) != length || std::fread(&m.stamp, 8, 1, f) != 1 ||
                    std::fread(&m.hash, 8, 1, f) != 1 || std::fread(&m.words, 4, 1, f) != 1 ||
                    std::fread(&flags, 1, 1, f) != 1 || std::fread(&outputs, 1, 1, f) != 1)
                    break;
                bool ok = true;
                for (std::uint8_t i = 0; i < outputs && ok; ++i) {
                    std::uint8_t pair[2] = {};
                    ok = std::fread(pair, 1, 2, f) == 2;
                    m.rect_outputs.push_back({pair[0], pair[1]});
                }
                if (!ok) break;
                m.inner_valid = flags & 1;
                m.fully_covered = flags & 2;
                m.post_depth = flags & 4;
                m.writable_storage = flags & 8;
                m.rect_ok = flags & 16;
                map_[name] = std::move(m);  // a later record (the module rewritten) replaces an earlier one
                ++records;
            }
            std::fclose(f);
        }
        file_ = std::fopen(path.c_str(), good_header ? "ab" : "wb");
        if (file_ && !good_header) {
            const std::uint32_t head[2] = {kMagic, kVersion};
            std::fwrite(head, 4, 2, file_);
            std::fflush(file_);
        }
        std::fprintf(stderr, "[rt] d3d12: SPIR-V metadata cache %s: %zu modules known%s\n", path.c_str(), map_.size(),
                     file_ ? "" : " (not writable)");
        (void)records;
    }

    std::mutex mutex_;
    bool loaded_ = false;
    std::FILE* file_ = nullptr;
    unsigned unflushed_ = 0;
    std::unordered_map<std::string, SpirvMeta> map_;
    std::uint64_t hits_ = 0, misses_ = 0;
};

class PipelineWorkers {
public:
    static PipelineWorkers& get() {
        static PipelineWorkers* workers = new PipelineWorkers;  // never destroyed: detached threads use it to the end
        return *workers;
    }
    void post(std::function<void()> job) {
        {
            std::lock_guard lock(mutex_);
            jobs_.push_back(std::move(job));
            ++queued_;
        }
        ready_.notify_one();
    }
    std::size_t backlog() {
        std::lock_guard lock(mutex_);
        return jobs_.size();
    }

private:
    PipelineWorkers() {
        unsigned n = std::max(2u, std::thread::hardware_concurrency() / 2);
        char v[8] = {};
        if (pl6_env::GetA("PROJECTL6_PIPELINE_THREADS", v, sizeof v)) n = unsigned(std::strtoul(v, nullptr, 10));
        n = std::clamp(n, 1u, 8u);
        for (unsigned i = 0; i < n; ++i) std::thread([this] { run(); }).detach();
        std::fprintf(stderr, "[rt] d3d12: %u pipeline compile threads (variants are built in the background; "
                             "PROJECTL6_ASYNC_PIPELINES=0 builds them in place)\n", n);
    }
    void run() {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock lock(mutex_);
                ready_.wait(lock, [this] { return !jobs_.empty(); });
                job = std::move(jobs_.front());
                jobs_.pop_front();
            }
            job();
        }
    }
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::function<void()>> jobs_;
    std::uint64_t queued_ = 0;
};

// At most one save every 60 s from here (a save merges this run's compiles into the side cache blob); the PSO
// store's periodic save (every minute) and the device's teardown
// write what is left.
void DeviceState::queue_side_save() {
    if (GetTickCount64() - side_last_save.load(std::memory_order_relaxed) < 60000) return;
    if (side_save_queued.exchange(true, std::memory_order_acq_rel)) return;
    PipelineWorkers::get().post([this] {
        side_save_queued.store(false, std::memory_order_release);
        save_side_cache();
    });
}

// %LOCALAPPDATA%\ProjectL6\lazy_compute.txt: the library names of the deferred compute shaders (PROJECTL6_LAZY_PIPELINES)
// titles created, one a line, used or not. projectl6rt --precompile compiles them into the pipeline cache before a run, so
// a first dispatch finds them there: the PSO journal only has the ones a run compiled, and a run that ends before
// a cutscene's shaders are dispatched never gets them (run 42: 87 compiles, 368 s, the cutscene ~90 s after
// Confirm).
std::filesystem::path lazy_compute_list_path() {
    const std::filesystem::path dir = pl6::pso_store::data_dir();
    return dir.empty() ? std::filesystem::path() : dir / L"lazy_compute.txt";
}

std::set<std::string> read_lazy_compute_list() {
    std::set<std::string> names;
    const std::filesystem::path path = lazy_compute_list_path();
    if (path.empty()) return names;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (!line.empty()) names.insert(line);
    }
    return names;
}

void note_lazy_compute(const std::string& name) {
    static std::mutex mutex;
    static std::set<std::string>* known = nullptr;  // never destroyed
    std::lock_guard lock(mutex);
    if (!known) known = new std::set<std::string>(read_lazy_compute_list());
    if (!known->insert(name).second) return;
    const std::filesystem::path path = lazy_compute_list_path();
    if (path.empty()) return;
    std::ofstream out(path, std::ios::app | std::ios::binary);
    out << name << '\n';
}

// %LOCALAPPDATA%\ProjectL6\used_order.txt: the library names of the shaders of the pipelines runs bound, in the order
// they were first bound (SetPipelineState; compute and graphics), one a line, each once over all runs. The line is
// the rank: --precompile compiles the deferred compute shaders in that order first (then the never-used rest, the
// smallest first), and the PSO warm-up takes the graphics pipelines in it. PROJECTL6_USED_ORDER=0 records nothing.
std::filesystem::path used_order_path() {
    const std::filesystem::path dir = pl6::pso_store::data_dir();
    return dir.empty() ? std::filesystem::path() : dir / L"used_order.txt";
}

// The ranks of used_order.txt: name -> line (0 first). Read once; what this run adds is not in it.
const std::map<std::string, std::uint32_t>& used_order_ranks() {
    static const std::map<std::string, std::uint32_t>* ranks = [] {
        auto* r = new std::map<std::string, std::uint32_t>;  // never destroyed
        const std::filesystem::path path = used_order_path();
        if (path.empty()) return r;
        std::ifstream in(path);
        for (std::string line; std::getline(in, line);) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (!line.empty()) r->emplace(line, std::uint32_t(r->size()));
        }
        return r;
    }();
    return *ranks;
}

std::uint32_t used_order_rank(const std::string& name) {
    const auto& ranks = used_order_ranks();
    const auto it = ranks.find(name);
    return it == ranks.end() ? ~std::uint32_t(0) : it->second;
}

void note_used_order(const std::string& name) {
    static const bool off = [] {
        char v[4] = {};
        return pl6_env::GetA("PROJECTL6_USED_ORDER", v, sizeof v) && v[0] == '0';
    }();
    if (off || name.empty()) return;
    static std::mutex mutex;
    static std::set<std::string>* known = nullptr;  // never destroyed
    static std::ofstream* out = nullptr;            // never destroyed: kept open, a line a first use
    std::lock_guard lock(mutex);
    if (!known) {
        known = new std::set<std::string>;
        for (const auto& [n, rank] : used_order_ranks()) known->insert(n);
    }
    if (!known->insert(name).second) return;
    if (!out) {
        const std::filesystem::path path = used_order_path();
        if (path.empty()) return;
        out = new std::ofstream(path, std::ios::app | std::ios::binary);
    }
    *out << name << '\n';
    out->flush();
}

// Deferred compute pipelines (PROJECTL6_LAZY_PIPELINES) start compiling here when their PSO is created, so the first
// dispatch finds them built or under way instead of compiling then (run 40: 10.5 s and 12.9 s at first use). Two
// threads below normal priority, apart from PipelineWorkers so graphics variants are not queued behind compiles of
// many seconds.
//
// OFF BY DEFAULT IN GAME RUNS - read before turning it back on. With the full pipeline cache the background prebuild
// of every journaled compute pipeline stalled the whole GPU at boot (runs 57-72, V1): every VkQueue stopped at once,
// and both F and V1 stalled at the same point, about 1905 compute pipelines created, whatever the creation rate
// (V1 had the 20/s limit and stalled later, at ~93 s, at the same count). So it is a cumulative count/size limit of
// created pipelines in the driver, not a rate problem. Test H (prebuild off, full cache): 507 compute pipelines
// created, no stall, the boot reached the cutscene. So deferred compute pipelines are built at their first dispatch
// (or when a submission needs them). PROJECTL6_LAZY_PREBUILD=1 brings the prebuild back for a game run; --precompile
// (a separate process, no title GPU work) keeps it. Re-test a full boot with the full pipeline cache before
// changing this default.
class LazyComputeWorkers {
public:
    static LazyComputeWorkers& get() {
        static LazyComputeWorkers* workers = new LazyComputeWorkers;  // never destroyed, as PipelineWorkers
        return *workers;
    }
    static bool on() {
        static const bool yes = [] {
            char v[4] = {};
            if (pl6_env::GetA("PROJECTL6_LAZY_PREBUILD", v, sizeof v)) return v[0] == '1';
            const bool precompile = g_pso_precompile.load();
            if (!precompile)
                std::fprintf(stderr, "[rt] d3d12: deferred compute pipelines are built at their first use, not in the "
                             "background (the full-cache boot stall at ~1905 pipelines; PROJECTL6_LAZY_PREBUILD=1 "
                             "prebuilds)\n");
            return precompile;
        }();
        return yes;
    }
    void post(std::function<void()> job) {
        pl6::compile_memory::pending().fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard lock(mutex_);
            jobs_.push_back(std::move(job));
        }
        ready_.notify_one();
    }

private:
    // PROJECTL6_LAZY_COMPUTE_THREADS: how many (default 2, 1 to 16).
    static unsigned thread_count() {
        char v[16] = {};
        unsigned n = 2;
        if (pl6_env::GetA("PROJECTL6_LAZY_COMPUTE_THREADS", v, sizeof v) && std::strtoul(v, nullptr, 10))
            n = std::clamp(unsigned(std::strtoul(v, nullptr, 10)), 1u, 16u);
        return n;
    }
    LazyComputeWorkers() {
        const unsigned threads = thread_count();
        for (unsigned i = 0; i < threads; ++i)
            std::thread([this] {
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                for (;;) {
                    std::function<void()> job;
                    {
                        std::unique_lock lock(mutex_);
                        ready_.wait(lock, [this] { return !jobs_.empty(); });
                        job = std::move(jobs_.front());
                        jobs_.pop_front();
                    }
                    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);  // raised for an urgent one
                    job();
                    pl6::compile_memory::pending().fetch_sub(1, std::memory_order_relaxed);
                }
            }).detach();
        std::fprintf(stderr, "[rt] d3d12: deferred compute pipelines compile on %u background threads from their "
                             "creation (PROJECTL6_LAZY_COMPUTE_THREADS; PROJECTL6_LAZY_PREBUILD=0: at first dispatch)\n",
                     threads);
    }
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::function<void()>> jobs_;
};

// Diagnostic: time spent in driver object creation, by kind (0 shader module, 1 graphics, 2 compute), logged every
// 2000th call per kind and for any single call over 250 ms.
struct DriverTimer {
    int kind;
    const char* what = nullptr;  // the object's name for the slow-call line (a compute pipeline's shader)
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    explicit DriverTimer(int k, const char* name = nullptr) : kind(k), what(name) {}
    ~DriverTimer() {
        static std::atomic<unsigned long long> total_us[3];
        static std::atomic<unsigned> calls[3];
        static const char* names[3] = {"shader modules", "graphics pipelines", "compute pipelines"};
        const auto us = static_cast<unsigned long long>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
        const unsigned long long t = total_us[kind].fetch_add(us, std::memory_order_relaxed) + us;
        const unsigned n = calls[kind].fetch_add(1, std::memory_order_relaxed) + 1;
        if (kind && pl6::driver_calls::attrib::on()) pl6::driver_calls::attrib::claim_big(kind == 1, what);
        if (n % 2000 == 0 || us > 250000)
            std::fprintf(stderr, "[rt] d3d12: driver %s: %u calls, %llu ms total, this one %llu ms%s%s (tid %lu)\n",
                         names[kind], n, t / 1000, us / 1000, what ? ": " : "", what ? what : "",
                         GetCurrentThreadId());
    }
};

