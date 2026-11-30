// The PSO journal and warm-up of a device.
//
// Every pipeline the D3D12 layer creates goes through Store::obtain with its key (d3d12/pso/pso_journal.h). A key first
// seen is appended to %LOCALAPPDATA%\ProjectL6\pso_journal.bin. At device creation the journal is read on a
// background thread and a pool of low-priority workers creates every pipeline it lists, compute first, into the
// device's pipeline cache and into a warm map; obtain() then hands the warm pipeline out instead of compiling (its
// first use is a hit). The title is never made to wait for the warm-up as a whole:
//   - a key not started yet is taken off the warm-up and created by the caller (no duplicate creation);
//   - a key being created by a worker is waited for (that one only), which is no longer than creating it;
//   - a key created already is handed over.
// A warm pipeline nobody asked for is destroyed with the store.
//
// PROJECTL6_PSO_JOURNAL=0 turns the journal off (no keys written; nothing to warm next time), PROJECTL6_PSO_WARMUP=1
// the warm-up on (default off; --precompile on), PROJECTL6_PSO_WARMUP_THREADS=N sets the workers (default 2),
// PROJECTL6_PSO_DIR=<folder> moves the journal (and the pipeline cache) out of %LOCALAPPDATA%\ProjectL6.
#pragma once

#include "../../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include "compile_memory.h"
#include "precompile_control.h"
#include "pso_journal.h"

#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <cstring>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace pl6::pso_store {

inline bool env_off(const char* name) {
    char v[8] = {};
    return pl6_env::GetA(name, v, sizeof v) && v[0] == '0';
}

inline unsigned env_unsigned(const char* name, unsigned fallback) {
    char v[16] = {};
    if (!pl6_env::GetA(name, v, sizeof v)) return fallback;
    char* end = nullptr;
    const unsigned long n = std::strtoul(v, &end, 10);
    return end != v ? unsigned(n) : fallback;
}

// %LOCALAPPDATA%\ProjectL6 (PROJECTL6_PSO_DIR overrides), created; empty when there is none.
inline std::filesystem::path data_dir() {
    static const std::filesystem::path dir = [] {
        std::wstring text(32768, L'\0');
        DWORD n = pl6_env::GetW(L"PROJECTL6_PSO_DIR", text.data(), DWORD(text.size()));
        std::filesystem::path out;
        if (n && n < text.size()) {
            out = std::filesystem::path(text.substr(0, n));
        } else {
            n = pl6_env::GetW(L"LOCALAPPDATA", text.data(), DWORD(text.size()));
            if (!n || n >= text.size()) return std::filesystem::path();
            out = std::filesystem::path(text.substr(0, n)) / L"ProjectL6";
        }
        std::error_code error;
        std::filesystem::create_directories(out, error);
        return std::filesystem::is_directory(out, error) ? out : std::filesystem::path();
    }();
    return dir;
}

// What the store needs of the device. Every callback may be called from a worker thread.
struct Hooks {
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkCreateComputePipelines create_compute = nullptr;
    PFN_vkCreateGraphicsPipelines create_graphics = nullptr;
    PFN_vkDestroyPipeline destroy_pipeline = nullptr;
    PFN_vkCreatePipelineLayout create_layout = nullptr;
    PFN_vkDestroyPipelineLayout destroy_layout = nullptr;
    std::function<VkPipelineCache()> cache;
    std::function<VkShaderModule(const std::vector<std::uint32_t>&)> make_module;  // null handle on failure
    std::function<void(VkShaderModule)> release_module;
    // The shader library's words for a module name; null or empty when there is none.
    std::function<std::shared_ptr<const std::vector<std::uint32_t>>(const std::string&)> library_words;
    // Optional: the library's file for a module name and its size in words (0: no such file), without reading it.
    std::function<std::uint64_t(const std::string&, std::filesystem::path&)> library_file;
    VkDescriptorSetLayout bindless_layout = VK_NULL_HANDLE;  // set 0; null: no bindless set on this device
    std::function<void(VkPipeline, const char*)> name_pipeline;  // optional
    std::function<void()> created;                               // optional: a pipeline was compiled (cache grew)
    // Optional: called every `save_seconds` from a store thread (the pipeline cache's periodic save).
    std::function<void()> save_cache;
    unsigned save_seconds = 60;
    // Optional: a module name's rank in the order runs first bound its pipelines (lower first; ~0u: never). The
    // graphics warm-up takes a pipeline by its lowest stage rank, the never-bound ones after in journal order.
    std::function<std::uint32_t(const std::string&)> use_rank;
    // Optional, both: true while the title creates resources or device memory (a warm-up worker starts no build
    // then), and how many builds may run at once now (the first lit frame raises it).
    std::function<bool()> paused;
    std::function<unsigned()> active_limit;
    // VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT works (pipelineCreationCacheControl): a warm-up build
    // first asks the cache only, so the watchdog knows a cache hit (2 s allowed) from a compile (60 s).
    bool cache_control = false;
    // The warm-up watchdog's list (one key hash in hex per line): pipelines a run's watchdog caught stuck in the
    // driver, skipped by later warm-ups. Empty: none.
    std::filesystem::path skip_file;
    // PROJECTL6_PIPELINE_PRELOAD_GRAPHICS (Options::preload): whether the next build in used order (its rank, the highest
    // of its modules' used_order.txt ranks) may start now (the window, no title wait for pipelines, the rate limit);
    // and the second cache a cache-only build asks after the main one (the run's side cache; null: none).
    std::function<bool(std::uint32_t rank)> preload_admit;
    std::function<VkPipelineCache()> side_cache;
};

class Store {
public:
    struct Options {
        bool journal = true;
        bool warmup = true;
        bool keep_warm = true;  // false (--precompile): a warmed pipeline is destroyed at once, kept in the cache only
        unsigned threads = 0;   // 0: 2
        bool threads_given = false;  // PROJECTL6_PSO_WARMUP_THREADS: no lower limit before the first lit frame
        // PROJECTL6_PSO_RESOLVE_BY_NAME (default on in --precompile, off in game runs): a journaled module whose words
        // are the library's file is rebuilt from the library's current file of that name even when its hash
        // changed (shaders_v2 -> shaders_v3: every module was rewritten; the driver's cache keys on the words
        // given, so the result serves a run with the new files). Modules journaled with their own (edited) words
        // keep those words.
        bool resolve_by_name = false;
        // PROJECTL6_PSO_RECORD_ONLY=1 (game runs): a graphics pipeline not warm is journaled and not compiled (the
        // draw then has no pipeline and is skipped). One run through a scene lists every variant it needs, exact
        // (target formats, depth state), for --precompile; nothing is drawn meanwhile.
        bool record_only = false;
        // PROJECTL6_PSO_RECORD_ONLY_MIN_WORDS (default 100000): only pipelines with at least this many SPIR-V words over
        // their stages are journaled and skipped; smaller ones (the menu, the UI, the blits into the presented
        // image: run 117's menu stopped presenting when those were skipped) are built as usual.
        std::uint64_t record_min_words = 100000;
        // PROJECTL6_PRECOMPILE_JOURNAL_MAX=N: only the first N journaled pipelines (after ordering; a smoke test).
        std::size_t max_items = 0;
        // PROJECTL6_PRECOMPILE_JOURNAL_KIND=graphics (or compute): only that kind of journaled pipeline.
        int only_kind = 0;
        // PROJECTL6_PRECOMPILE_JOURNAL_NAME=<part>[,<part>...]: only pipelines with a module whose name contains one
        // (a smoke test of one shader).
        std::vector<std::string> only_names;
        // PROJECTL6_PIPELINE_PRELOAD_GRAPHICS=1 (game runs, opt-in): the warm-up as the graphics half of the pipeline
        // preload: only graphics pipelines (the exact variants, formats included, the journal has) whose named
        // modules are all in used_order.txt, in that order, each admitted by Hooks::preload_admit, asked of the
        // caches only (a miss is left to the title: preload_compile false), at most preload_max of them.
        bool preload = false;
        bool preload_compile = false;
        std::size_t preload_max = 0;
    };

    Store(Hooks hooks, Options options) : hooks_(std::move(hooks)), options_(options) {}
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;
    ~Store() { stop(); }

    static Options options_from_environment() {
        Options o;
        o.journal = !env_off("PROJECTL6_PSO_JOURNAL");
        // Off unless PROJECTL6_PSO_WARMUP=1 (runs 53a, 53b and 55 hung at boot with it, at its 1128th pipeline each
        // time; run 54 without it went on). projectl6rt --precompile turns it on itself.
        {
            char v[8] = {};
            o.warmup = pl6_env::GetA("PROJECTL6_PSO_WARMUP", v, sizeof v) && v[0] == '1';
        }
        o.threads = env_unsigned("PROJECTL6_PSO_WARMUP_THREADS", 0);
        o.threads_given = o.threads != 0;
        {
            char v[8] = {};
            o.record_only = pl6_env::GetA("PROJECTL6_PSO_RECORD_ONLY", v, sizeof v) && v[0] == '1';
        }
        o.record_min_words = env_unsigned("PROJECTL6_PSO_RECORD_ONLY_MIN_WORDS", 100000);
        o.max_items = env_unsigned("PROJECTL6_PRECOMPILE_JOURNAL_MAX", 0);
        {
            char v[16] = {};
            if (pl6_env::GetA("PROJECTL6_PRECOMPILE_JOURNAL_KIND", v, sizeof v))
                o.only_kind = v[0] == 'g' ? int(pso_journal::Kind::graphics) : v[0] == 'c' ? int(pso_journal::Kind::compute) : 0;
        }
        {
            char v[16384] = {};
            if (pl6_env::GetA("PROJECTL6_PRECOMPILE_JOURNAL_NAME", v, sizeof v))
                for (const char* p = v; *p;) {
                    const char* e = p;
                    while (*e && *e != ',') ++e;
                    if (e > p) o.only_names.emplace_back(p, e);
                    p = *e ? e + 1 : e;
                }
        }
        return o;
    }

    // Reads the journal and starts the warm-up, both off the calling thread.
    void start() {
        if (hooks_.save_cache) saver_ = std::thread([this] { save_loop(); });
        const std::filesystem::path dir = data_dir();
        if (dir.empty()) {
            std::fprintf(stderr, "[rt] pso: no %%LOCALAPPDATA%%\\ProjectL6 folder: no PSO journal or warm-up\n");
            {
                std::lock_guard lock(mutex_);
                slots_ready_ = true;
            }
            finish();
            return;
        }
        path_ = dir / L"pso_journal.bin";
        started_ = std::chrono::steady_clock::now();
        coordinator_ = std::thread([this] { coordinate(); });
    }

    // Stops the workers (each finishes the pipeline it is creating) and destroys what was warmed and not used.
    void stop() {
        {
            std::lock_guard lock(mutex_);
            if (stopped_) return;
            stopped_ = true;
            stop_.store(true);
        }
        changed_.notify_all();
        if (saver_.joinable()) saver_.join();
        if (coordinator_.joinable()) coordinator_.join();
        for (std::thread& t : workers_)
            if (t.joinable()) t.join();
        workers_.clear();
        if (watchdog_.joinable()) watchdog_.join();
        std::lock_guard lock(mutex_);
        std::size_t unused = 0;
        for (auto& [hash, slot] : slots_)
            if (slot.state == State::ready && slot.pipeline) {
                hooks_.destroy_pipeline(hooks_.device, slot.pipeline, nullptr);
                ++unused;
            }
        slots_.clear();
        for (auto& [key, layout] : layouts_) hooks_.destroy_layout(hooks_.device, layout, nullptr);
        layouts_.clear();
        if (hits_ || unused)
            std::fprintf(stderr, "[rt] pso: %llu warm pipelines used (%llu waited for), %zu warmed and not used\n",
                         static_cast<unsigned long long>(hits_), static_cast<unsigned long long>(waits_), unused);
        journal_.close();
        std::lock_guard ingame_lock(ingame_mutex_);
        ingame_summary_locked();  // the exit line (a killed run has the periodic ones)
        if (ingame_file_) std::fclose(ingame_file_);
        ingame_file_ = nullptr;
    }

    // The pipeline for `key`: a warm one, or what `create` makes (journaled when new). Without a key, `create`.
    // `compiled` (optional): set by `create` when the driver compiled it (neither pipeline cache had it); a game run
    // then lists it in ingame_compiled.txt for the next --precompile (PROJECTL6_PRECOMPILE_INGAME_LIST).
    VkPipeline obtain(const std::optional<pso_journal::Key>& key, std::span<const pso_journal::ModuleRecord> modules,
                      const std::function<VkPipeline()>& create, const bool* compiled = nullptr) {
        if (!key) {
            const VkPipeline made = create();
            if (made && compiled && *compiled) note_ingame(nullptr, modules, false);
            return made;
        }
        if (const VkPipeline warm = take(key->hash)) return warm;
        if (options_.record_only && key->kind == pso_journal::Kind::graphics) {
            std::uint64_t words = 0;
            for (const pso_journal::ModuleRef& ref : key->modules) words += ref.words;
            if (key->modules.empty())
                for (const pso_journal::ModuleRecord& m : modules) words += m.ref.words;
            if (words >= options_.record_min_words) {
                bool fresh = false, queued = false;
                {
                    std::lock_guard lock(mutex_);
                    if (options_.journal && !journal_open_) {
                        pending_.push_back(
                            {*key, std::vector<pso_journal::ModuleRecord>(modules.begin(), modules.end())});
                        queued = true;
                    }
                }
                // JournalWriter::append flushes every record to the OS as it is written: a killed run keeps them.
                if (!queued && options_.journal) fresh = journal_.append(*key, modules);
                static std::atomic<unsigned> recorded{0}, added{0};
                static std::atomic<std::uint64_t> last_ms{0};
                const unsigned n = recorded.fetch_add(1, std::memory_order_relaxed) + 1;
                const unsigned a = added.fetch_add(fresh ? 1u : 0u, std::memory_order_relaxed) + (fresh ? 1u : 0u);
                const std::uint64_t now = GetTickCount64(), last = last_ms.load(std::memory_order_relaxed);
                if (n == 1 || (n & (n - 1)) == 0 || now - last >= 5000) {
                    last_ms.store(now, std::memory_order_relaxed);
                    std::error_code error;
                    const auto bytes = std::filesystem::file_size(path_, error);
                    std::fprintf(stderr, "[rt] pso: PROJECTL6_PSO_RECORD_ONLY: %u graphics pipelines of %llu+ words "
                                 "journaled and skipped (%u new to the journal%s); journal %zu pipelines, %llu bytes "
                                 "on disk; %llu smaller ones built as usual\n", n,
                                 static_cast<unsigned long long>(options_.record_min_words), a,
                                 queued ? ", some queued until the journal opens" : "", journal_.pipeline_count(),
                                 static_cast<unsigned long long>(error ? 0 : bytes),
                                 static_cast<unsigned long long>(record_built_.load()));
                }
                return VK_NULL_HANDLE;
            }
            record_built_.fetch_add(1, std::memory_order_relaxed);
        }
        const VkPipeline made = create();
        if (!made) return made;
        if (hooks_.created) hooks_.created();
        const bool was_compiled = compiled && *compiled;
        bool queued = false;
        {
            std::lock_guard lock(mutex_);
            if (!slots_ready_) created_early_.insert(key->hash);  // the warm-up will not make it again
            if (options_.journal && !journal_open_) {
                pending_.push_back({*key, std::vector<pso_journal::ModuleRecord>(modules.begin(), modules.end())});
                queued = true;  // appended when the journal opens
            }
        }
        if (options_.journal && !queued) journal_.append(*key, modules);
        if (was_compiled)
            note_ingame(&*key, modules, options_.journal && (queued || journal_.has_pipeline(key->hash)));
        return made;
    }

    // ---- the in-game compile list (PROJECTL6_PRECOMPILE_INGAME_LIST, default on) --------------------------------------
    // A game run appends every pipeline the driver compiled (no cache had it) to <PSO dir>\ingame_compiled.txt, one
    // line each: key hash (hex), kind, stages, module names, attachment formats, tab-separated. These are exactly the
    // draw-time variants (formats resolved from the bound targets, depth aspects, rect-list GS), and the same keys go
    // to the journal. The next --precompile builds every listed key first, whatever its used-list rank, and
    // checks at its end that each one was built. =0 turns off both the list and its use.
    static bool ingame_list_on() {
        static const bool on = !env_off("PROJECTL6_PRECOMPILE_INGAME_LIST");
        return on;
    }
    static std::filesystem::path ingame_list_path() {
        const std::filesystem::path dir = data_dir();
        return dir.empty() ? dir : dir / L"ingame_compiled.txt";
    }
    // "rect-list", "ms+ps", "ms", "vs+ps", "compute" or "other": the panel's classes.
    static const char* ingame_class(bool compute, const std::string& stages,
                                    std::span<const pso_journal::ModuleRecord> modules) {
        if (compute) return "compute";
        for (const pso_journal::ModuleRecord& m : modules)
            if (m.name == "rect-list geometry") return "rect-list";
        if (stages == "ms+ps" || stages == "ms" || stages == "vs+ps") return stages == "ms+ps" ? "ms+ps"
                                                                            : stages == "ms"  ? "ms"
                                                                                              : "vs+ps";
        return "other";
    }
    // A game run's compile: listed and counted. Off the draw path's hot part (it follows a driver compile).
    void note_ingame(const pso_journal::Key* key, std::span<const pso_journal::ModuleRecord> modules, bool journaled) {
        if (!options_.keep_warm || !ingame_list_on()) return;  // --precompile's own builds are not in-game compiles
        std::string stages = "?", formats = "-", names;
        bool compute = key && key->kind == pso_journal::Kind::compute;
        if (key) {
            pso_journal::Materialized m;
            if (m.parse(key->bytes)) {
                stages = m.stage_tags();
                formats = m.format_text();
            }
        }
        for (const pso_journal::ModuleRecord& m : modules) {
            if (!names.empty()) names += '+';
            names += m.name.empty() ? std::string("?") : m.name;
        }
        const char* cls = key ? ingame_class(compute, stages, modules) : "no key";
        std::lock_guard lock(ingame_mutex_);
        if (!ingame_file_ && !ingame_failed_) {
            const std::filesystem::path path = ingame_list_path();
            ingame_file_ = path.empty() ? nullptr : pso_journal::detail::open_file(path, "ab");
            ingame_failed_ = !ingame_file_;
            if (ingame_file_) {
                SYSTEMTIME t{};
                GetLocalTime(&t);
                std::fprintf(ingame_file_, "# run pid %lu, %04u-%02u-%02u %02u:%02u:%02u\n", GetCurrentProcessId(),
                             t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
            }
        }
        if (ingame_file_) {
            std::fprintf(ingame_file_, "%016llx\t%s\t%s\t%s\t%s\t%s\n",
                         static_cast<unsigned long long>(key ? key->hash : 0), compute ? "C" : "G", stages.c_str(),
                         names.c_str(), formats.c_str(), cls);
            std::fflush(ingame_file_);  // a killed run keeps its lines
        }
        ++ingame_counts_[cls];
        ++(journaled ? ingame_journaled_ : ingame_unjournaled_);
        const std::uint64_t n = ingame_journaled_ + ingame_unjournaled_;
        const std::uint64_t now = GetTickCount64();
        if (n == 1 || (n & (n - 1)) == 0 || now - ingame_last_ms_ >= 10000) {
            ingame_last_ms_ = now;
            ingame_summary_locked();
        }
    }
    // "[rt] pso: this run compiled N pipelines in-game (...); in the journal: ..." (ingame_mutex_ held).
    void ingame_summary_locked() {
        const std::uint64_t n = ingame_journaled_ + ingame_unjournaled_;
        if (!n) return;
        const auto count = [&](const char* c) {
            const auto it = ingame_counts_.find(c);
            return static_cast<unsigned long long>(it == ingame_counts_.end() ? 0 : it->second);
        };
        const unsigned long long graphics =
            count("ms+ps") + count("ms") + count("vs+ps") + count("rect-list") + count("other");
        std::fprintf(stderr, "[rt] pso: this run compiled %llu pipelines in-game (graphics %llu: ms+ps %llu, ms %llu, "
                             "vs+ps %llu, rect-list %llu, other %llu; compute %llu; no key %llu); now in the journal: "
                             "%s (%llu yes, %llu no); listed in %s\n",
                     static_cast<unsigned long long>(n), graphics, count("ms+ps"), count("ms"), count("vs+ps"),
                     count("rect-list"), count("other"), count("compute"), count("no key"),
                     ingame_unjournaled_ ? "no" : "yes", static_cast<unsigned long long>(ingame_journaled_),
                     static_cast<unsigned long long>(ingame_unjournaled_),
                     ingame_file_ ? ingame_list_path().string().c_str() : "(no list file)");
    }


    // Blocks until the warm-up has gone through the journal (--precompile).
    void wait() {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [this] { return warm_done_ || stop_.load(); });
    }

    struct Counts {
        std::size_t listed = 0, built = 0, failed = 0, stale = 0, claimed = 0;
        double seconds = 0;
    };
    Counts counts() {
        std::lock_guard lock(mutex_);
        return counts_;
    }

private:
    enum class State { queued, building, ready };
    struct Slot {
        State state = State::queued;
        VkPipeline pipeline = VK_NULL_HANDLE;
        HANDLE builder = nullptr;  // the worker making it (building): raised while the title waits for it
    };
    // A worker's build now, for the watchdog and the hang dump.
    static constexpr unsigned kMaxWorkers = 64;
    struct WorkerState {
        std::atomic<std::size_t> item{~std::size_t(0)};  // index in items_; ~0: none
        std::atomic<std::uint64_t> since_ms{0};          // GetTickCount64 when the phase began
        std::atomic<unsigned long> tid{0};
        std::atomic<int> phase{0};  // 0 idle, 1 asking the cache only, 2 compiling
        std::atomic<bool> flagged{false};
    };
    struct Item {
        const std::vector<std::uint8_t>* bytes = nullptr;
        std::uint64_t hash = 0;
        pso_journal::Kind kind = pso_journal::Kind::compute;
        std::uint64_t words = 0;  // all stages' words
        std::uint32_t rank = ~std::uint32_t(0);  // Hooks::use_rank: the lowest of its modules'
        std::uint32_t urank = ~std::uint32_t(0);  // PROJECTL6_PRECOMPILE_USED: the highest used-list rank of its modules
        bool forced = false;  // PROJECTL6_PRECOMPILE_INGAME_LIST: a game run compiled it in-game; built first
        std::uint8_t plan_class = 0;  // PlanClass
    };
    enum PlanClass : std::uint8_t { plan_ms_ps, plan_ms, plan_vs_ps, plan_rect, plan_gfx_other, plan_compute, plan_count };
    PlanClass plan_class_of(const pso_journal::Materialized& m) const {
        if (m.kind() == pso_journal::Kind::compute) return plan_compute;
        for (const pso_journal::ModuleRef& ref : m.modules()) {
            const auto it = contents_.modules.find(ref.hash);
            if (it != contents_.modules.end() && it->second.name == "rect-list geometry") return plan_rect;
        }
        const std::string tags = m.stage_tags();
        return tags == "ms+ps" ? plan_ms_ps : tags == "ms" ? plan_ms : tags == "vs+ps" ? plan_vs_ps : plan_gfx_other;
    }

    // A module the layer generated itself (the rect-list geometry stage, the depth24 depth-only fragment, ...): its
    // words are in the journal and no library file has its name. Such names are never in used_order.txt (which
    // lists the title's shaders as bound), so the used filter does not ask for them: run 177 compiled the 250
    // rect-list variants in-game that the used-only precompile had left out for the name "rect-list geometry".
    // PROJECTL6_PRECOMPILE_USED_LAYER_MODULES=1 counts them as before.
    bool layer_made(const pso_journal::ModuleRecord& record) {
        static const bool count_them = [] {
            char v[4] = {};
            return pl6_env::GetA("PROJECTL6_PRECOMPILE_USED_LAYER_MODULES", v, sizeof v) && v[0] == '1';
        }();
        if (count_them || !record.words || !hooks_.library_file) return false;
        const auto [it, fresh] = layer_made_.emplace(record.ref.hash, false);
        if (fresh) {
            std::filesystem::path path;
            it->second = hooks_.library_file(record.name, path) == 0;
        }
        return it->second;
    }

    // --precompile: false for a journaled pipeline to leave out: one whose named modules are not all in the used
    // list (PROJECTL6_PRECOMPILE_USED; item.urank set otherwise; modules the layer made are not asked for), or one that is
    // the same pipeline as one kept already once its modules are rebuilt by name (resolve_by_name: journal keys of
    // older words of the same shader, 2-3 per giant in the 2026-11-28 journal; built at once they ran as separate
    // compiles of ~130 s each, finishing within milliseconds of each other, so 10 "under way" were ~4 real
    // compiles). A pipeline the last game runs compiled in-game (item.forced) passes the used filter, rank 0.
    bool precompile_filter(const pso_journal::Materialized& m, Item& item, const std::vector<std::uint8_t>& bytes) {
        const precompile::UsedList& used = precompile::used_list(data_dir());
        const std::vector<pso_journal::ModuleRef> refs = m.modules();
        if (used.on) {
            bool named = false, all = true, layer = false;
            std::uint32_t worst = 0;
            for (const pso_journal::ModuleRef& ref : refs) {
                const auto it = contents_.modules.find(ref.hash);
                if (it == contents_.modules.end() || it->second.name.empty()) continue;
                const std::uint32_t r = used.rank_of(it->second.name);
                if (r == ~std::uint32_t(0) && layer_made(it->second)) {
                    layer = true;
                    continue;
                }
                named = true;
                if (r == ~std::uint32_t(0)) all = false;
                else worst = std::max(worst, r);
            }
            if (item.forced) {
                if (!named || !all) ++ingame_forced_past_filter_;
                item.urank = 0;
            } else if (!named || !all) {
                ++not_used_;
                return false;
            } else {
                item.urank = worst;
                if (layer) ++layer_let_through_;
            }
        } else if (item.forced) {
            item.urank = 0;
        }
        static const bool dedup = !env_off("PROJECTL6_PRECOMPILE_DEDUP");
        if (!dedup || !options_.resolve_by_name) return true;
        std::vector<std::uint8_t> copy(bytes);
        for (const pso_journal::ModuleRef& ref : refs) {
            const auto it = contents_.modules.find(ref.hash);
            if (it == contents_.modules.end() || it->second.words || it->second.name.empty()) continue;
            // The 12 bytes put_stage wrote for this module (hash, words) -> the name's hash and the file's words.
            std::uint8_t from[12], to[12];
            std::memcpy(from, &ref.hash, 8);
            std::memcpy(from + 8, &ref.words, 4);
            const std::uint64_t named = pso_journal::hash64(it->second.name.data(), it->second.name.size(), 0x504c36ull);
            const std::uint32_t words = std::uint32_t(current_words(ref));
            std::memcpy(to, &named, 8);
            std::memcpy(to + 8, &words, 4);
            for (std::size_t at = 0; at + 12 <= copy.size(); ++at)
                if (std::memcmp(copy.data() + at, from, 12) == 0) {
                    std::memcpy(copy.data() + at, to, 12);
                    at += 11;
                }
        }
        if (!resolved_keys_.insert(pso_journal::hash64(copy.data(), copy.size())).second && !item.forced) {
            ++duplicates_;
            return false;
        }
        return true;
    }
    struct Pending {
        pso_journal::Key key;
        std::vector<pso_journal::ModuleRecord> modules;
    };

    VkPipeline take(std::uint64_t hash) {
        if (!options_.warmup || !options_.keep_warm) return VK_NULL_HANDLE;
        std::unique_lock lock(mutex_);
        for (;;) {
            const auto it = slots_.find(hash);
            if (it == slots_.end()) return VK_NULL_HANDLE;
            switch (it->second.state) {
            case State::queued:  // not started: the caller creates it, the warm-up skips it
                slots_.erase(it);
                ++counts_.claimed;
                return VK_NULL_HANDLE;
            case State::building:  // wait for this one only, its worker no longer at the lowest priority
                ++waits_;
                if (it->second.builder) SetThreadPriority(it->second.builder, THREAD_PRIORITY_ABOVE_NORMAL);
                changed_.wait(lock);
                continue;
            case State::ready: {
                const VkPipeline pipeline = it->second.pipeline;
                slots_.erase(it);
                ++hits_;
                return pipeline;
            }
            }
        }
    }

    void coordinate() {
        pso_journal::Contents contents = pso_journal::read_journal(path_);
        const auto read_at = std::chrono::steady_clock::now();
        if (options_.journal) {
            const bool opened = journal_.open(path_, contents);
            std::vector<Pending> pending;
            {
                std::lock_guard lock(mutex_);
                journal_open_ = true;
                pending.swap(pending_);
            }
            for (const Pending& p : pending) journal_.append(p.key, p.modules);
            std::fprintf(stderr, "[rt] pso: journal %s: %zu pipelines, %zu modules%s%s\n",
                         opened ? "open" : "could not be opened", contents.pipelines.size(), contents.modules.size(),
                         contents.torn ? " (a torn tail was cut)" : "",
                         options_.warmup ? "" : "; no warm-up (PROJECTL6_PSO_WARMUP=1 turns it on)");
        } else {
            std::lock_guard lock(mutex_);
            journal_open_ = true;
            pending_.clear();
            std::fprintf(stderr, "[rt] pso: PROJECTL6_PSO_JOURNAL=0: pipelines are not journaled\n");
        }
        if (!options_.warmup || contents.pipelines.empty() || stop_.load()) {
            {
                std::lock_guard lock(mutex_);
                slots_ready_ = true;
            }
            finish();
            return;
        }
        contents_ = std::move(contents);
        if (!options_.keep_warm) self_check();
        const std::set<std::uint64_t> skipped = read_skip_file();
        std::size_t skipped_items = 0;
        if (!options_.keep_warm && ingame_list_on()) read_ingame_list();
        // Compute first (the boot waits for those), the largest first: a module of millions of words takes the
        // driver minutes, so starting it last would leave one worker busy long after the others are done. Graphics
        // then, in the order the last runs first made them (roughly the order a run needs them).
        for (const auto& bytes : contents_.pipelines) {
            pso_journal::Materialized m;
            if (!m.parse(bytes)) continue;
            if (options_.only_kind && int(m.kind()) != options_.only_kind) {
                ++left_kind_;
                continue;
            }
            if (!options_.only_names.empty()) {
                bool named = false;
                for (const pso_journal::ModuleRef& ref : m.modules()) {
                    const auto it = contents_.modules.find(ref.hash);
                    if (it == contents_.modules.end()) continue;
                    for (const std::string& part : options_.only_names)
                        named = named || it->second.name.find(part) != std::string::npos;
                }
                if (!named) {
                    ++left_name_;
                    continue;
                }
            }
            Item item{&bytes, pso_journal::hash64(bytes.data(), bytes.size()), m.kind(), 0};
            if (skipped.count(item.hash)) {
                ++skipped_items;
                continue;
            }
            if (!options_.keep_warm) {
                item.plan_class = plan_class_of(m);
                if (const auto listed = ingame_listed_.find(item.hash); listed != ingame_listed_.end()) {
                    item.forced = true;
                    ++ingame_forced_;
                    ingame_in_journal_.insert(item.hash);
                }
            }
            for (const pso_journal::ModuleRef& ref : m.modules()) {
                item.words += current_words(ref);
                if (!hooks_.use_rank || item.kind == pso_journal::Kind::compute) continue;
                const auto named = contents_.modules.find(ref.hash);
                if (named != contents_.modules.end())
                    item.rank = std::min(item.rank, hooks_.use_rank(named->second.name));
            }
            if (!options_.keep_warm && !precompile_filter(m, item, bytes)) continue;
            // PROJECTL6_PIPELINE_PRELOAD_GRAPHICS: graphics only (the compute half preloads the title's own PSOs), every
            // named module in the used order; its rank is the highest of theirs (its last shader first used).
            if (options_.preload) {
                if (item.kind != pso_journal::Kind::graphics || !hooks_.use_rank) continue;
                bool named = false, all = true;
                std::uint32_t worst = 0;
                for (const pso_journal::ModuleRef& ref : m.modules()) {
                    const auto it = contents_.modules.find(ref.hash);
                    if (it == contents_.modules.end() || it->second.name.empty()) continue;
                    named = true;
                    const std::uint32_t r = hooks_.use_rank(it->second.name);
                    if (r == ~std::uint32_t(0)) all = false;
                    else worst = std::max(worst, r);
                }
                if (!named || !all) {
                    ++not_used_;
                    continue;
                }
                item.urank = worst;
            }
            items_.push_back(item);
        }
        const precompile::UsedList& used = precompile::used_list(data_dir());
        if (!options_.keep_warm && (used.on || duplicates_))
            std::fprintf(stderr, "[rt] pso: --precompile: journal: %zu pipelines kept; %zu left out as not in the used "
                                 "list (PROJECTL6_PRECOMPILE_USED %s), %zu as the same pipeline as another once rebuilt by "
                                 "name (PROJECTL6_PRECOMPILE_DEDUP=0 keeps them)\n",
                         items_.size(), not_used_, used.on ? "on" : "off", duplicates_);
        if (skipped_items)
            std::fprintf(stderr, "[rt] pso: warm-up skips %zu journaled pipelines a watchdog caught stuck before (%s)\n",
                         skipped_items, hooks_.skip_file.string().c_str());
        // --precompile (keep_warm off): the graphics pipelines largest first too (a mesh pipeline of ~2 MB of
        // SPIR-V compiles for ~110 s), as no title waits for them in order.
        // PROJECTL6_PRECOMPILE_USED: the order the shaders were first used in, both kinds together (ties: compute, then
        // the larger first).
        const bool by_size = !options_.keep_warm;
        const bool by_use = (!options_.keep_warm && used.on) || options_.preload;
        std::stable_sort(items_.begin(), items_.end(), [by_size, by_use](const Item& a, const Item& b) {
            // --precompile: what the last game runs compiled in-game first (PROJECTL6_PRECOMPILE_INGAME_LIST).
            if (by_size && a.forced != b.forced) return a.forced;
            if (by_use) {
                if (a.urank != b.urank) return a.urank < b.urank;
                if (a.kind != b.kind) return a.kind == pso_journal::Kind::compute;
                return a.words > b.words;
            }
            if (a.kind != b.kind) return a.kind == pso_journal::Kind::compute;
            if (a.kind == pso_journal::Kind::compute || by_size) return a.words > b.words;
            return a.rank < b.rank;
        });
        if (options_.max_items && items_.size() > options_.max_items) {
            std::fprintf(stderr, "[rt] pso: PROJECTL6_PRECOMPILE_JOURNAL_MAX: the first %zu of %zu journaled pipelines\n",
                         options_.max_items, items_.size());
            left_max_ = items_.size() - options_.max_items;
            items_.resize(options_.max_items);
        }
        if (!options_.keep_warm) print_plan(skipped_items);
        if (options_.preload) {
            const std::size_t all = items_.size();
            if (options_.preload_max && items_.size() > options_.preload_max) items_.resize(options_.preload_max);
            std::fprintf(stderr, "[rt] PROJECTL6_PIPELINE_PRELOAD_GRAPHICS: %zu journaled graphics pipelines with every shader "
                                 "in used_order.txt (%zu kept, at most %zu), %zu left out; in first-use order, %s\n",
                         all, items_.size(), options_.preload_max, not_used_,
                         options_.preload_compile ? "cache misses compiled" : "cache hits only");
        }
        {
            std::lock_guard lock(mutex_);
            for (const Item& item : items_)
                if (!created_early_.count(item.hash)) slots_.emplace(item.hash, Slot{});
            counts_.listed = items_.size();
            counts_.claimed = items_.size() - slots_.size();
            slots_ready_ = true;
            created_early_.clear();
        }
        if (!options_.keep_warm) {
            std::size_t giants = 0;
            for (const Item& item : items_) giants += item.words >= precompile::giant_words() ? 1 : 0;
            precompile::progress().begin("journal", items_.size(), giants, not_used_ + duplicates_);
        }
        // Two by default (runs 53a/53b: hardware threads - 4 = 17 workers in vkCreateGraphicsPipelines and a
        // title thread in vkAllocateMemory all waited on one lock of the driver while the GPU stood: the boot hung
        // at the warm-up's 1128th of 2823 both times; without the warm-up it went on).
        unsigned threads = options_.threads;
        if (!threads) threads = 2;
        threads = std::clamp(threads, 1u, 64u);
        std::fprintf(stderr,
                     "[rt] pso: warm-up of %zu journaled pipelines on %u low-priority threads (journal read in %.2f s; "
                     "PROJECTL6_PSO_WARMUP_THREADS sets them; none starts a build while the title creates resources%s; "
                     "PROJECTL6_PSO_WARMUP=0 turns it off)\n",
                     items_.size(), threads, std::chrono::duration<double>(read_at - started_).count(),
                     options_.threads_given ? "" : ", and one builds until the first lit frame");
        running_.store(threads);
        for (unsigned i = 0; i < threads && !stop_.load(); ++i) workers_.emplace_back([this] { work(); });
        if (workers_.size() < threads) running_.fetch_sub(unsigned(threads - workers_.size()));
        if (workers_.empty()) finish();
        // In a game run only (--precompile compiles for minutes on purpose).
        if (options_.keep_warm && !workers_.empty()) watchdog_ = std::thread([this] { watch(); });
    }

    // A warm-up build stuck in the driver (runs 53a, 53b, 55: a worker in vkCreate*Pipelines ->
    // NtGdiDdDDIUpdateGpuVirtualAddress, the title's allocations behind its lock): over 2 s on what the cache
    // should serve, or over 60 s compiling, no more warm-up builds start, the pipeline is named, and its key goes to
    // Hooks::skip_file so the next run's warm-up leaves it out.
    void watch() {
        while (!stop_.load() && running_.load()) {
            Sleep(100);
            const std::uint64_t now = now_ms();
            const unsigned used = std::min<unsigned>(worker_slots_.load(), kMaxWorkers);
            for (unsigned w = 0; w < used; ++w) {
                WorkerState& ws = worker_state_[w];
                const std::size_t i = ws.item.load();
                const int phase = ws.phase.load();
                if (i >= items_.size() || phase == 0 || ws.flagged.load()) continue;
                const std::uint64_t since = ws.since_ms.load();
                const std::uint64_t limit = phase == 1 ? 2000 : 60000;
                if (now < since || now - since <= limit) continue;
                ws.flagged.store(true);
                halted_.store(true);
                const Item& item = items_[i];
                std::fprintf(stderr,
                             "[rt] pso warmup watchdog: tid %lu has been %llu ms in vkCreate%sPipelines on #%zu %s "
                             "(key %016llx, %s): no more warm-up builds start; the key goes to %s\n",
                             ws.tid.load(), static_cast<unsigned long long>(now - since),
                             item.kind == pso_journal::Kind::compute ? "Compute" : "Graphics", i + 1,
                             item_name(item).c_str(), static_cast<unsigned long long>(item.hash),
                             phase == 1 ? "a cache hit expected" : "compiling",
                             hooks_.skip_file.empty() ? "(no skip file)" : hooks_.skip_file.string().c_str());
                if (!hooks_.skip_file.empty())
                    if (std::FILE* f = pso_journal::detail::open_file(hooks_.skip_file, "ab")) {
                        std::fprintf(f, "%016llx %s\n", static_cast<unsigned long long>(item.hash),
                                     item_name(item).c_str());
                        std::fclose(f);
                    }
            }
        }
    }

    std::set<std::uint64_t> read_skip_file() const {
        std::set<std::uint64_t> out;
        if (hooks_.skip_file.empty()) return out;
        std::FILE* f = pso_journal::detail::open_file(hooks_.skip_file, "rb");
        if (!f) return out;
        char line[512];
        while (std::fgets(line, sizeof line, f)) {
            char* end = nullptr;
            const unsigned long long hash = std::strtoull(line, &end, 16);
            if (end != line && hash) out.insert(hash);
        }
        std::fclose(f);
        return out;
    }

    // "<module name>+<module name>" (journal names) for the logs; only off the hot path.
    std::string item_name(const Item& item) const {
        pso_journal::Materialized m;
        if (!item.bytes || !m.parse(*item.bytes)) return "?";
        std::string out;
        for (const pso_journal::ModuleRef& ref : m.modules()) {
            const auto named = contents_.modules.find(ref.hash);
            out += (out.empty() ? "" : "+") + (named != contents_.modules.end() ? named->second.name : std::string("?"));
        }
        return out;
    }

    static std::uint64_t now_ms() { return GetTickCount64(); }

public:
    // For a hang dump: each warm-up worker's pipeline now and how long it has been on it.
    std::string debug_workers() const {
        std::string out;
        const std::uint64_t now = now_ms();
        const unsigned used = std::min<unsigned>(worker_slots_.load(), kMaxWorkers);
        for (unsigned w = 0; w < used; ++w) {
            const WorkerState& ws = worker_state_[w];
            const std::size_t i = ws.item.load();
            const int phase = ws.phase.load();
            char line[600];
            if (i >= items_.size() || phase == 0) {
                std::snprintf(line, sizeof line, "warm-up worker tid %lu: idle\n", ws.tid.load());
            } else {
                const std::uint64_t since = ws.since_ms.load();
                std::snprintf(line, sizeof line, "warm-up worker tid %lu: #%zu %s (key %016llx) for %llu ms, %s\n",
                              ws.tid.load(), i + 1, item_name(items_[i]).c_str(),
                              static_cast<unsigned long long>(items_[i].hash),
                              static_cast<unsigned long long>(now >= since ? now - since : 0),
                              phase == 1 ? "asking the cache" : "compiling");
            }
            out += line;
        }
        if (halted_.load()) out += "warm-up halted by its watchdog\n";
        return out;
    }

private:

    void work() {
        HANDLE self = nullptr;  // a real handle, for a waiting title thread to raise this one's priority
        DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &self,
                        THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION, FALSE, 0);
        const unsigned slot = worker_slots_.fetch_add(1);
        WorkerState* ws = slot < kMaxWorkers ? &worker_state_[slot] : nullptr;
        if (ws) ws->tid.store(GetCurrentThreadId());
        for (;;) {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
            if (stop_.load() || halted_.load()) break;
            if (!options_.keep_warm && precompile::stop_requested().load()) break;  // Ctrl+C / precompile.stop
            // Before taking an item (a slot claimed here would hold up a title thread that wants it): no build
            // while the title creates resources or memory, and no more at once than the limit of the moment.
            bool admitted = false;
            for (unsigned waited = 0; !stop_.load(); ++waited) {
                const bool pause = hooks_.paused && hooks_.paused();
                // PROJECTL6_PIPELINE_PRELOAD_GRAPHICS: the next one in used order waits for its window (and the title).
                bool held = false;
                if (!pause && options_.preload && hooks_.preload_admit) {
                    const std::size_t peek = next_.load();
                    held = peek < items_.size() && !hooks_.preload_admit(items_[peek].urank);
                }
                const unsigned limit = hooks_.active_limit ? std::max(1u, hooks_.active_limit()) : ~0u;
                unsigned active = active_.load();
                if (!pause && !held && active < limit && active_.compare_exchange_weak(active, active + 1)) {
                    admitted = true;
                    break;
                }
                if (pause || held) ++pauses_;
                Sleep(held ? 50 : waited < 100 ? 1 : 5);
            }
            if (!admitted) break;
            struct Active {
                std::atomic<unsigned>& count;
                ~Active() { count.fetch_sub(1); }
            } active{active_};
            const std::size_t i = next_.fetch_add(1);
            if (i >= items_.size()) break;
            const Item& item = items_[i];
            {
                std::lock_guard lock(mutex_);
                const auto it = slots_.find(item.hash);
                if (it == slots_.end() || it->second.state != State::queued) continue;  // claimed by the title
                it->second.state = State::building;
                it->second.builder = self;
            }
            // A module of several MiB takes the driver minutes and much memory. In a game run those are made one at a
            // time. In --precompile (no title, keep_warm off) they go through the compile memory guard instead, so
            // several run at once within its budget (all threads otherwise queued behind one giant for hours);
            // PROJECTL6_PSO_BIG_SERIAL=1 keeps them one at a time there too.
            std::unique_lock<std::mutex> big;
            compile_memory::Guard::Ticket big_memory;
            // --precompile: every graphics pipeline of 1 MiB or more goes through the guard too (16 mesh pipelines
            // of ~2 MB at once).
            const std::uint64_t guard_bytes =
                !options_.keep_warm && item.kind == pso_journal::Kind::graphics ? (std::uint64_t(1) << 20)
                                                                                 : (std::uint64_t(4) << 20);
            if (item.words * 4 > guard_bytes) {
                static const bool serial = [] {
                    char v[8] = {};
                    return pl6_env::GetA("PROJECTL6_PSO_BIG_SERIAL", v, sizeof v) && v[0] == '1';
                }();
                if (!options_.keep_warm && !serial)
                    compile_memory::Guard::get().reserve(big_memory, item.words, item_name(item), nullptr);
                else
                    big = std::unique_lock(big_mutex_);
            }
            // --precompile: a stop asked for while this one waited for memory: it does not start.
            if (!options_.keep_warm && precompile::stop_requested().load()) continue;
            const bool giant = !options_.keep_warm && item.words >= precompile::giant_words();
            if (!options_.keep_warm) precompile::progress().start_one(giant);
            bool stale = false;
            static const bool trace = [] {
                char v[8] = {};
                return pl6_env::GetA("PROJECTL6_PSO_WARMUP_TRACE", v, sizeof v) && v[0] == '1';
            }();
            if (ws) ws->item.store(i);
            const auto build_from = std::chrono::steady_clock::now();
            if (trace)
                std::fprintf(stderr, "[rt] pso warmup trace: #%zu start %s (key %016llx) tid %lu\n", i + 1,
                             item_name(item).c_str(), static_cast<unsigned long long>(item.hash), GetCurrentThreadId());
            bool cache_hit = false;
            const VkPipeline pipeline = build(*item.bytes, stale, ws, cache_hit);
            if (ws) ws->phase.store(0), ws->item.store(~std::size_t(0));
            if (!options_.keep_warm) precompile::progress().end_one(giant);
            const double build_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - build_from).count();
            if (trace || build_ms > 1000.0)
                std::fprintf(stderr, "[rt] pso warmup%s: #%zu end %s (key %016llx) tid %lu: %.0f ms, %s\n",
                             trace ? " trace" : " slow build", i + 1, item_name(item).c_str(),
                             static_cast<unsigned long long>(item.hash), GetCurrentThreadId(), build_ms,
                             !pipeline ? "failed" : cache_hit ? "from the cache" : "compiled");
            if (big.owns_lock()) big.unlock();
            big_memory.release();
            if (pipeline && hooks_.created) hooks_.created();
            {
                std::lock_guard lock(mutex_);
                const auto it = slots_.find(item.hash);
                if (pipeline && options_.keep_warm && it != slots_.end()) {
                    it->second.state = State::ready;
                    it->second.pipeline = pipeline;
                    it->second.builder = nullptr;
                } else {
                    if (pipeline) hooks_.destroy_pipeline(hooks_.device, pipeline, nullptr);
                    if (it != slots_.end()) slots_.erase(it);
                }
                ++(pipeline ? counts_.built : stale ? counts_.stale : counts_.failed);
                const std::size_t done = counts_.built + counts_.failed + counts_.stale;
                std::size_t step = std::max<std::size_t>(1, counts_.listed / 10);
                if (!options_.keep_warm) step = std::min<std::size_t>(step, 25);  // --precompile: often
                if (done % step == 0 && done < counts_.listed)
                    std::fprintf(stderr, "[rt] pso warmup: %zu of %zu after %.1f s (%zu built, %zu failed, %zu stale, "
                                 "%zu rebuilt by name)\n", done, counts_.listed,
                                 std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count(),
                                 counts_.built, counts_.failed, counts_.stale, renamed_.load());
            }
            changed_.notify_all();
        }
        if (self) CloseHandle(self);
        if (running_.fetch_sub(1) == 1) finish();
    }

    void finish() {
        {
            std::lock_guard lock(mutex_);
            if (warm_done_) return;
            warm_done_ = true;
            counts_.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
            if (counts_.listed)
                std::fprintf(stderr,
                             "[rt] pso warmup: %zu of %zu in %.1f s (%zu taken over by the title, %zu failed, %zu "
                             "stale: their shaders changed; %zu modules rebuilt by name from the current files)\n",
                             counts_.built, counts_.listed, counts_.seconds, counts_.claimed, counts_.failed,
                             counts_.stale, renamed_.load());
            if (options_.preload)
                std::fprintf(stderr, "[rt] PROJECTL6_PIPELINE_PRELOAD_GRAPHICS: %zu of the failed were not in the caches "
                                     "(left to the title)\n", preload_missed_.load());
            if (!options_.keep_warm) {
                std::lock_guard words_lock(file_words_mutex_);
                std::fprintf(stderr, "[rt] pso: %zu modules rebuilt by name, %zu unchanged, %zu missing\n",
                             module_renamed_, module_unchanged_, module_missing_);
            }
            ingame_self_check();  // mutex_ held (counts_); takes built_mutex_, which no holder of it waits on mutex_ for
        }
        changed_.notify_all();
    }

    void save_loop() {
        const auto period = std::chrono::seconds(std::max(5u, hooks_.save_seconds));
        std::unique_lock lock(mutex_);
        while (!stop_.load()) {
            changed_.wait_for(lock, period, [this] { return stop_.load(); });
            if (stop_.load()) break;
            lock.unlock();
            hooks_.save_cache();
            lock.lock();
        }
    }

    // --precompile with resolve_by_name: a module's words as the current library file has them (file size / 4), for
    // the memory guard and the largest-first order; the journal's count otherwise (or for inline modules).
    std::uint64_t current_words(const pso_journal::ModuleRef& ref) {
        if (options_.keep_warm || !options_.resolve_by_name || !hooks_.library_file) return ref.words;
        const auto it = contents_.modules.find(ref.hash);
        if (it == contents_.modules.end() || it->second.words) return ref.words;
        std::lock_guard lock(file_words_mutex_);
        if (const auto f = file_words_.find(ref.hash); f != file_words_.end()) return f->second;
        std::filesystem::path path;
        const std::uint64_t words = hooks_.library_file(it->second.name, path);
        file_words_[ref.hash] = words ? words : ref.words;
        return words ? words : ref.words;
    }

    // --precompile: the 5 largest journal modules, journal words vs the current file's, and how the modules split
    // between inline (edited words kept in the journal), present in the library and missing.
    void self_check() {
        if (!hooks_.library_file) return;
        std::vector<const pso_journal::ModuleRecord*> all;
        std::size_t inline_count = 0, present = 0, missing = 0, resized = 0;
        for (const auto& [hash, m] : contents_.modules) {
            all.push_back(&m);
            if (m.words) {
                ++inline_count;
                continue;
            }
            std::filesystem::path path;
            const std::uint64_t words = hooks_.library_file(m.name, path);
            ++(words ? present : missing);
            if (words && words != m.ref.words) ++resized;
        }
        std::sort(all.begin(), all.end(), [](const auto* a, const auto* b) { return a->ref.words > b->ref.words; });
        for (std::size_t i = 0; i < all.size() && i < 5; ++i) {
            std::filesystem::path path;
            const std::uint64_t words = all[i]->words ? 0 : hooks_.library_file(all[i]->name, path);
            std::fprintf(stderr, "[rt] pso: self-check: %s: journal %u words, file %llu words%s (%s)\n",
                         all[i]->name.c_str(), all[i]->ref.words, static_cast<unsigned long long>(words),
                         all[i]->words ? " [inline in the journal: its own words are built]" : "",
                         path.string().c_str());
        }
        std::fprintf(stderr, "[rt] pso: self-check: %zu modules: %zu in the library (%zu of another size than "
                             "journaled), %zu missing, %zu inline (edited words, built as journaled)\n",
                     all.size(), present, resized, missing, inline_count);
    }

    // Makes the module of a journal record; null when its words are gone or no longer what the key names.
    // `actual` (optional): the hash and length of the words the module was made from (the library's current file
    // when rebuilt by name), for the in-game list's self-check.
    VkShaderModule module_for(const pso_journal::ModuleRef& ref, bool& stale, pso_journal::ModuleRef* actual = nullptr) {
        const VkShaderModule made = module_for_inner(ref, stale, actual);
        return made;
    }
    VkShaderModule module_for_inner(const pso_journal::ModuleRef& ref, bool& stale, pso_journal::ModuleRef* actual) {
        const auto it = contents_.modules.find(ref.hash);
        if (it == contents_.modules.end()) {
            stale = true;
            return VK_NULL_HANDLE;
        }
        std::shared_ptr<const std::vector<std::uint32_t>> words = it->second.words;
        const char* source = words ? "inline in the journal" : "library";
        if (!words && hooks_.library_words) {
            words = hooks_.library_words(it->second.name);
            if (words && (words->size() != ref.words || pso_journal::hash_words(*words) != ref.hash)) {
                if (options_.resolve_by_name) {
                    renamed_.fetch_add(1, std::memory_order_relaxed);
                    source = "library, rebuilt by name";
                } else {
                    words = nullptr;
                }
            }
        }
        const bool ok = words && !words->empty();
        // --precompile: the words each module is built from (modules of 64Ki words or more; all of them with
        // PROJECTL6_PSO_MODULE_TRACE=1), and the split rebuilt by name / unchanged / missing.
        if (!options_.keep_warm) {
            static const bool all = [] {
                char v[8] = {};
                return pl6_env::GetA("PROJECTL6_PSO_MODULE_TRACE", v, sizeof v) && v[0] == '1';
            }();
            const std::uint64_t n = ok ? words->size() : 0;
            if (all || n >= 65536 || ref.words >= 65536) {
                std::filesystem::path path;
                if (!it->second.words && hooks_.library_file) hooks_.library_file(it->second.name, path);
                std::fprintf(stderr, "[rt] pso: module %s: %llu words to vkCreateShaderModule (journal %u) from %s "
                             "(%s)\n", it->second.name.c_str(), static_cast<unsigned long long>(n), ref.words,
                             it->second.words ? "the journal" : path.string().c_str(), ok ? source : "MISSING");
            }
            std::lock_guard lock(file_words_mutex_);
            if (seen_modules_.insert(ref.hash).second) {
                if (!ok) ++module_missing_;
                else if (std::strcmp(source, "library, rebuilt by name") == 0) ++module_renamed_;
                else ++module_unchanged_;
            }
        }
        if (!ok) {
            stale = true;
            return VK_NULL_HANDLE;
        }
        if (actual) {
            *actual = ref;
            if (std::strcmp(source, "library, rebuilt by name") == 0)
                *actual = {pso_journal::hash_words(*words), std::uint32_t(words->size())};
        }
        return hooks_.make_module(*words);
    }

    VkPipelineLayout layout_for(const pso_journal::LayoutKey& key) {
        std::lock_guard lock(layout_mutex_);
        if (const auto it = layouts_.find(key); it != layouts_.end()) return it->second;
        if (key.bindless && !hooks_.bindless_layout) return VK_NULL_HANDLE;
        const VkPushConstantRange push{key.push_stages, key.push_offset, key.push_size};
        VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        info.pushConstantRangeCount = key.push_size ? 1 : 0;
        info.pPushConstantRanges = &push;
        info.setLayoutCount = key.bindless ? 1 : 0;
        info.pSetLayouts = &hooks_.bindless_layout;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        if (hooks_.create_layout(hooks_.device, &info, nullptr, &layout) != VK_SUCCESS) layout = VK_NULL_HANDLE;
        layouts_.emplace(key, layout);  // a failure is kept too
        return layout;
    }

    // The first failures are named (at most 8), so a journal that no longer builds can be told from a driver error.
    void report_failure(const char* what, int value) {
        if (reported_.fetch_add(1) < 8)
            std::fprintf(stderr, "[rt] pso: a journaled pipeline was not made: %s %d\n", what, value);
    }

    VkPipeline build(const std::vector<std::uint8_t>& bytes, bool& stale, WorkerState* ws = nullptr) {
        bool cache_hit = false;
        return build(bytes, stale, ws, cache_hit);
    }

    // ws: the worker's state for the watchdog (phase 1 while only the cache is asked, 2 while compiling).
    VkPipeline build(const std::vector<std::uint8_t>& bytes, bool& stale, WorkerState* ws, bool& cache_hit) {
        pso_journal::Materialized m;
        if (!m.parse(bytes)) {
            report_failure("unreadable key, bytes", int(bytes.size()));
            return VK_NULL_HANDLE;
        }
        std::vector<VkShaderModule> made;
        // --precompile with an in-game list: each module's journal ref -> the words it was made from.
        const bool track = !options_.keep_warm && !ingame_listed_.empty();
        std::vector<std::pair<pso_journal::ModuleRef, pso_journal::ModuleRef>> actual;
        const auto module = [&](const pso_journal::ModuleRef& ref) {
            pso_journal::ModuleRef used = ref;
            const VkShaderModule handle = module_for(ref, stale, track ? &used : nullptr);
            if (handle) made.push_back(handle);
            if (handle && track && !(used == ref)) actual.emplace_back(ref, used);
            return handle;
        };
        const auto layout = [&](const pso_journal::LayoutKey& key) { return layout_for(key); };
        VkPipeline pipeline = VK_NULL_HANDLE;
        const VkPipelineCache cache = hooks_.cache ? hooks_.cache() : VK_NULL_HANDLE;
        VkResult result = VK_SUCCESS;
        bool filled = false;
        // A game run with cache control asks the cache alone first: VK_PIPELINE_COMPILE_REQUIRED is a miss, made then.
        const bool probe = hooks_.cache_control && options_.keep_warm && cache;
        const auto phase = [&](int p) {
            if (!ws) return;
            ws->since_ms.store(now_ms());
            ws->flagged.store(false);
            ws->phase.store(p);
        };
        const auto create = [&](auto& info, auto fn) {
            if (probe) {
                phase(1);
                const VkPipelineCreateFlags flags = info.flags;
                info.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
                result = fn(hooks_.device, cache, 1, &info, nullptr, &pipeline);
                info.flags = flags;
                if (result == VK_SUCCESS && pipeline) {
                    cache_hit = true;
                    return;
                }
                pipeline = VK_NULL_HANDLE;
                if (result != VK_PIPELINE_COMPILE_REQUIRED) return;
                // PROJECTL6_PIPELINE_PRELOAD_GRAPHICS: the run's side cache next, and no compile for a miss.
                if (options_.preload) {
                    if (const VkPipelineCache side = hooks_.side_cache ? hooks_.side_cache() : VK_NULL_HANDLE) {
                        const VkPipelineCreateFlags kept_flags = info.flags;
                        info.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
                        result = fn(hooks_.device, side, 1, &info, nullptr, &pipeline);
                        info.flags = kept_flags;
                        if (result == VK_SUCCESS && pipeline) {
                            cache_hit = true;
                            return;
                        }
                        pipeline = VK_NULL_HANDLE;
                        if (result != VK_PIPELINE_COMPILE_REQUIRED) return;
                    }
                    if (!options_.preload_compile) {
                        preload_missed_.fetch_add(1, std::memory_order_relaxed);
                        return;  // result stays VK_PIPELINE_COMPILE_REQUIRED: left to the title
                    }
                }
            }
            phase(2);
            result = fn(hooks_.device, cache, 1, &info, nullptr, &pipeline);
        };
        if (m.kind() == pso_journal::Kind::compute) {
            VkComputePipelineCreateInfo info{};
            filled = m.compute(info, module, layout);
            if (filled) create(info, hooks_.create_compute);
        } else {
            VkGraphicsPipelineCreateInfo info{};
            filled = m.graphics(info, module, layout);
            if (filled) create(info, hooks_.create_graphics);
        }
        if (result != VK_SUCCESS) pipeline = VK_NULL_HANDLE;
        if (!filled && !stale) report_failure("no pipeline layout (bindless set 0 missing?); kind", int(m.kind()));
        if (filled && !pipeline && !(options_.preload && result == VK_PIPELINE_COMPILE_REQUIRED))
            report_failure("the driver refused it: VkResult", int(result));
        if (pipeline && hooks_.name_pipeline)
            hooks_.name_pipeline(pipeline, m.kind() == pso_journal::Kind::compute ? "warm compute" : "warm graphics");
        for (VkShaderModule handle : made) hooks_.release_module(handle);
        if (pipeline && track) {
            // The key as built: the journal key with each rebuilt module's ref replaced by the words given (the 12
            // bytes put_stage wrote), i.e. the key a game run with the current files asks the caches for.
            std::vector<std::uint8_t> copy(bytes);
            for (const auto& [from_ref, to_ref] : actual) {
                std::uint8_t from[12], to[12];
                std::memcpy(from, &from_ref.hash, 8);
                std::memcpy(from + 8, &from_ref.words, 4);
                std::memcpy(to, &to_ref.hash, 8);
                std::memcpy(to + 8, &to_ref.words, 4);
                for (std::size_t at = 0; at + 12 <= copy.size(); ++at)
                    if (std::memcmp(copy.data() + at, from, 12) == 0) {
                        std::memcpy(copy.data() + at, to, 12);
                        at += 11;
                    }
            }
            std::lock_guard lock(built_mutex_);
            built_items_.insert(pso_journal::hash64(bytes.data(), bytes.size()));
            built_keys_.insert(pso_journal::hash64(copy.data(), copy.size()));
        }
        return pipeline;
    }

    // ---- --precompile and the in-game list ------------------------------------------------------------------------
    // Reads <PSO dir>\ingame_compiled.txt (note_ingame's lines of every game run since the last precompile that
    // covered them all).
    void read_ingame_list() {
        const std::filesystem::path path = ingame_list_path();
        if (path.empty()) return;
        std::FILE* f = pso_journal::detail::open_file(path, "rb");
        if (!f) {
            std::fprintf(stderr, "[rt] pso: --precompile: no in-game list (%s): nothing compiled in-game since the "
                                 "last precompile that covered it\n", path.string().c_str());
            return;
        }
        char line[4096];
        while (std::fgets(line, sizeof line, f)) {
            if (line[0] == '#' || line[0] == '\r' || line[0] == '\n') continue;
            char* end = nullptr;
            const unsigned long long hash = std::strtoull(line, &end, 16);
            if (end == line) continue;
            std::string desc(end);
            while (!desc.empty() && (desc.back() == '\n' || desc.back() == '\r')) desc.pop_back();
            for (char& c : desc) c = c == '\t' ? ' ' : c;
            while (!desc.empty() && desc.front() == ' ') desc.erase(desc.begin());
            if (hash) ingame_listed_.emplace(hash, std::move(desc));
            else ingame_nokey_.push_back(std::move(desc));
        }
        std::fclose(f);
    }

    // Before the first build: what will be built, by kind, and what is left out, by reason (for the panel).
    void print_plan(std::size_t watchdog_skipped) {
        std::size_t n[plan_count] = {};
        std::size_t giants = 0, forced = 0;
        for (const Item& item : items_) {
            ++n[item.plan_class < plan_count ? std::size_t(item.plan_class) : std::size_t(plan_gfx_other)];
            if (item.kind == pso_journal::Kind::compute && item.words >= precompile::giant_words()) ++giants;
            forced += item.forced ? 1 : 0;
        }
        const std::size_t graphics = n[plan_ms_ps] + n[plan_ms] + n[plan_vs_ps] + n[plan_rect] + n[plan_gfx_other];
        std::fprintf(stderr, "[rt] pso: --precompile: plan: %zu pipelines: graphics %zu (ms+ps %zu, ms %zu, vs+ps %zu, "
                             "rect-list %zu, other %zu), compute %zu (giants %zu of %llu+ words, others %zu); %zu first "
                             "as compiled in-game by the last runs\n",
                     items_.size(), graphics, n[plan_ms_ps], n[plan_ms], n[plan_vs_ps], n[plan_rect],
                     n[plan_gfx_other], n[plan_compute], giants,
                     static_cast<unsigned long long>(precompile::giant_words()), n[plan_compute] - giants, forced);
        const std::size_t left = not_used_ + duplicates_ + watchdog_skipped + left_kind_ + left_name_ + left_max_;
        std::fprintf(stderr, "[rt] pso: --precompile: plan: left out %zu: not in the used list %zu, the same pipeline "
                             "as another once rebuilt by name %zu, watchdog skip list %zu, "
                             "PROJECTL6_PRECOMPILE_JOURNAL_KIND %zu, PROJECTL6_PRECOMPILE_JOURNAL_NAME %zu, "
                             "PROJECTL6_PRECOMPILE_JOURNAL_MAX %zu; %zu kept whose layer-made modules (rect-list "
                             "geometry, ...) are not in the used list (PROJECTL6_PRECOMPILE_USED_LAYER_MODULES=1 leaves them "
                             "out)\n",
                     left, not_used_, duplicates_, watchdog_skipped, left_kind_, left_name_, left_max_,
                     layer_let_through_);
        if (!ingame_listed_.empty() || !ingame_nokey_.empty()) {
            std::string missing;
            std::size_t shown = 0, absent = 0;
            for (const auto& [hash, desc] : ingame_listed_) {
                if (ingame_in_journal_.count(hash)) continue;
                ++absent;
                if (shown++ < 16) missing += "\n[rt] pso:   not in the journal: " + desc;
            }
            for (const std::string& desc : ingame_nokey_)
                if (shown++ < 16) missing += "\n[rt] pso:   not in the journal (no key): " + desc;
            std::fprintf(stderr, "[rt] pso: --precompile: in-game list %s: %zu pipelines the last runs compiled "
                                 "in-game: %zu in the journal, planned first (%zu of them past the used filter), %zu "
                                 "not in the journal, %zu without a key%s\n",
                         ingame_list_path().string().c_str(), ingame_listed_.size() + ingame_nokey_.size(),
                         ingame_in_journal_.size(), ingame_forced_past_filter_, absent, ingame_nokey_.size(),
                         missing.c_str());
        }
    }

    // After the last build: each pipeline of the in-game list built or not; the list is moved aside when all were.
    void ingame_self_check() {
        if (options_.keep_warm || (ingame_listed_.empty() && ingame_nokey_.empty())) return;
        std::size_t covered = 0, newer = 0, missing = 0;
        std::string names;
        {
            std::lock_guard lock(built_mutex_);
            for (const auto& [hash, desc] : ingame_listed_) {
                if (built_keys_.count(hash)) ++covered;
                else if (built_items_.count(hash)) ++newer;  // built, from newer files than the run compiled
                else {
                    if (missing++ < 32) names += "\n[rt] pso:   not covered: " + desc;
                }
            }
        }
        for (const std::string& desc : ingame_nokey_)
            if (missing++ < 32) names += "\n[rt] pso:   not covered (no key): " + desc;
        const bool whole = !precompile::stop_requested().load() && counts_.failed == 0 && counts_.stale == 0;
        bool moved = false;
        const std::filesystem::path path = ingame_list_path();
        if (!missing && whole && !path.empty()) {
            std::filesystem::path done = path;
            done.replace_filename(L"ingame_compiled.covered.txt");
            moved = MoveFileExW(path.c_str(), done.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
        }
        std::fprintf(stderr, "[rt] pso: --precompile: self-check: %zu pipelines the last runs compiled in-game: %zu "
                             "covered, %zu built from newer shader files than that run had, %zu not covered%s%s\n",
                     ingame_listed_.size() + ingame_nokey_.size(), covered, newer, missing,
                     moved ? " (all covered: the list is now ingame_compiled.covered.txt)" : "", names.c_str());
    }

    Hooks hooks_;
    Options options_;
    std::filesystem::path path_;
    std::chrono::steady_clock::time_point started_ = std::chrono::steady_clock::now();
    pso_journal::JournalWriter journal_;
    pso_journal::Contents contents_;  // the journal as read; fixed once the workers start
    std::vector<Item> items_;         // fixed once the workers start
    std::set<std::uint64_t> resolved_keys_;  // --precompile: precompile_filter's keys as rebuilt by name
    std::size_t not_used_ = 0, duplicates_ = 0;
    // --precompile's plan: what else was left out, and why (coordinator thread only).
    std::size_t left_kind_ = 0, left_name_ = 0, left_max_ = 0, layer_let_through_ = 0;
    std::unordered_map<std::uint64_t, bool> layer_made_;  // module hash -> a module the layer generates (no library file)
    // PROJECTL6_PRECOMPILE_INGAME_LIST: a game run's list (note_ingame) ...
    std::mutex ingame_mutex_;
    std::FILE* ingame_file_ = nullptr;
    bool ingame_failed_ = false;
    std::map<std::string, std::uint64_t> ingame_counts_;
    std::uint64_t ingame_journaled_ = 0, ingame_unjournaled_ = 0, ingame_last_ms_ = 0;
    // ... and --precompile's use of it: the listed keys (hash -> the line's description), how many were forced past
    // the used filter, and what the workers built (journal key hashes, and the keys as built from the current words).
    std::unordered_map<std::uint64_t, std::string> ingame_listed_;
    std::vector<std::string> ingame_nokey_;          // listed without a key (never in the journal)
    std::set<std::uint64_t> ingame_in_journal_;      // listed keys found in the journal
    std::size_t ingame_forced_ = 0, ingame_forced_past_filter_ = 0;
    std::mutex built_mutex_;
    std::set<std::uint64_t> built_items_, built_keys_;
    std::atomic<std::size_t> next_{0};
    std::atomic<unsigned> running_{0};
    std::atomic<bool> stop_{false};
    std::atomic<unsigned> reported_{0};
    std::atomic<std::size_t> renamed_{0};
    std::atomic<std::size_t> preload_missed_{0};  // PROJECTL6_PIPELINE_PRELOAD_GRAPHICS: not in either cache, left to the title
    std::mutex file_words_mutex_;
    std::unordered_map<std::uint64_t, std::uint64_t> file_words_;  // module hash -> current file words
    std::set<std::uint64_t> seen_modules_;
    std::size_t module_renamed_ = 0, module_unchanged_ = 0, module_missing_ = 0;
    std::atomic<std::uint64_t> record_built_{0};  // PROJECTL6_PSO_RECORD_ONLY: graphics built as usual (small)  // modules built from the library's current file by name
    std::thread coordinator_;
    std::thread saver_;
    std::vector<std::thread> workers_;
    std::thread watchdog_;
    std::atomic<bool> halted_{false};  // the watchdog stopped the warm-up
    std::atomic<unsigned> worker_slots_{0};
    std::array<WorkerState, kMaxWorkers> worker_state_{};
    std::mutex big_mutex_;
    std::mutex layout_mutex_;
    std::map<pso_journal::LayoutKey, VkPipelineLayout> layouts_;

    std::mutex mutex_;  // guards what follows
    std::condition_variable changed_;
    std::unordered_map<std::uint64_t, Slot> slots_;
    std::atomic<unsigned> active_{0};          // workers building now (Hooks::active_limit)
    std::atomic<unsigned long long> pauses_{0};  // waits for Hooks::paused
    std::set<std::uint64_t> created_early_;  // created by the title before the journal was read
    std::vector<Pending> pending_;            // their records, appended once the journal is open
    bool journal_open_ = false;
    bool slots_ready_ = false;  // the warm map is filled (created_early_ no longer needed)
    bool warm_done_ = false;
    bool stopped_ = false;
    std::uint64_t hits_ = 0;
    std::uint64_t waits_ = 0;
    Counts counts_;
};

}  // namespace pl6::pso_store
