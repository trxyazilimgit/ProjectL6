// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 22186-22419):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: precompile_monitor, precompile_pipelines.
// Preceded by: d3d12/vk/device.members_c_api_resources.inc.
namespace precompile_monitor {

// Ctrl+C / Ctrl+Break presses (and console close) seen by the handler.
std::atomic<unsigned> g_breaks{0};

BOOL WINAPI on_console_break(DWORD type) {
    if (type != CTRL_C_EVENT && type != CTRL_BREAK_EVENT && type != CTRL_CLOSE_EVENT) return FALSE;
    const unsigned n = g_breaks.fetch_add(1) + 1;
    pl6::precompile::stop_requested().store(true);
    // A note only (the monitor thread does the work): fprintf from a handler thread is fine here.
    std::fprintf(stderr, "[rt] pso: --precompile: %s (%u): %s\n", type == CTRL_CLOSE_EVENT ? "console closing" : "Ctrl+C",
                 n, n == 1 ? "no new compile starts; the cache is saved and the process ends after the compiles under "
                             "way (Ctrl+C again: save and end now)"
                           : "saving and ending now");
    return TRUE;
}

std::uint64_t mib(std::uint64_t bytes) { return bytes >> 20; }

// Every second: the stop file and a second Ctrl+C; every PROJECTL6_PRECOMPILE_PROGRESS_S (30) a progress line; every
// PROJECTL6_PRECOMPILE_FLUSH_S (300) the main cache to disk.
class Monitor {
public:
    explicit Monitor(Device* device) : device_(device) {
        const std::filesystem::path dir = pl6::pso_store::data_dir();
        if (!dir.empty()) stop_file_ = dir / L"precompile.stop";
        std::error_code error;
        if (!stop_file_.empty() && std::filesystem::exists(stop_file_, error)) {
            std::filesystem::remove(stop_file_, error);
            std::fprintf(stderr, "[rt] pso: --precompile: an old %s was removed\n", stop_file_.string().c_str());
        }
        flush_s_ = pl6::precompile::env_number("PROJECTL6_PRECOMPILE_FLUSH_S", 300);
        progress_s_ = std::max(5u, pl6::precompile::env_number("PROJECTL6_PRECOMPILE_PROGRESS_S", 30));
        SetConsoleCtrlHandler(on_console_break, TRUE);
        std::fprintf(stderr, "[rt] pso: --precompile: progress every %u s, the pipeline cache written every %u s "
                             "(PROJECTL6_PRECOMPILE_FLUSH_S; 0 off); stop with Ctrl+C or by creating %s\n",
                     progress_s_, flush_s_, stop_file_.string().c_str());
        thread_ = std::thread([this] { run(); });
    }
    ~Monitor() {
        done_.store(true);
        if (thread_.joinable()) thread_.join();
        SetConsoleCtrlHandler(on_console_break, FALSE);
    }

private:
    struct Sample {
        std::uint64_t ms;
        std::size_t done, giants;
    };

    void run() {
        std::uint64_t last_progress = GetTickCount64(), last_flush = GetTickCount64();
        bool stop_logged = false;
        const char* phase = nullptr;
        while (!done_.load()) {
            Sleep(1000);
            std::error_code error;
            if (!stop_file_.empty() && !pl6::precompile::stop_requested().load() &&
                std::filesystem::exists(stop_file_, error)) {
                std::filesystem::remove(stop_file_, error);
                pl6::precompile::stop_requested().store(true);
            }
            if (pl6::precompile::stop_requested().load() && !stop_logged) {
                stop_logged = true;
                std::fprintf(stderr, "[rt] pso: --precompile: stop asked for: no new compile starts; %d under way "
                                     "finish first; saving the pipeline cache now\n",
                             pl6::precompile::progress().in_flight.load());
                device_->flush_pipeline_cache();
                last_flush = GetTickCount64();
            }
            if (g_breaks.load() >= 2) {
                std::fprintf(stderr, "[rt] pso: --precompile: second Ctrl+C: saving the pipeline cache and ending "
                                     "without waiting for the %d compiles under way\n",
                             pl6::precompile::progress().in_flight.load());
                device_->flush_pipeline_cache();
                std::fflush(stderr);
                TerminateProcess(GetCurrentProcess(), 3);
            }
            const std::uint64_t now = GetTickCount64();
            const char* current = pl6::precompile::progress().phase.load();
            if (current != phase) {  // a new phase: its own rate
                phase = current;
                samples_.clear();
            }
            if (now - last_progress >= progress_s_ * 1000ull) {
                last_progress = now;
                report(now);
            }
            if (flush_s_ && now - last_flush >= flush_s_ * 1000ull) {
                last_flush = now;
                device_->flush_pipeline_cache();
            }
        }
    }

    void report(std::uint64_t now) {
        auto& p = pl6::precompile::progress();
        const std::size_t done = p.done.load(), total = p.total.load();
        const std::size_t giants = p.giants_done.load(), giants_total = p.giants_total.load();
        samples_.push_back({now, done, giants});
        while (samples_.size() > 2 && now - samples_.front().ms > 10 * 60 * 1000ull) samples_.pop_front();
        const Sample& first = samples_.front();
        const double minutes = (now - first.ms) / 60000.0;
        const double rate = minutes > 0 ? (done - first.done) / minutes : 0.0;
        const double giant_rate = minutes > 0 ? (giants - first.giants) / minutes : 0.0;
        const double phase_minutes = (now - p.phase_started_ms.load()) / 60000.0;
        double eta = -1;
        if (giants_total > giants && giant_rate > 0) eta = (giants_total - giants) / giant_rate;
        else if (total > done && rate > 0) eta = (total - done) / rate;
        PROCESS_MEMORY_COUNTERS_EX pmc{};
        pmc.cb = sizeof pmc;
        K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof pmc);
        MEMORYSTATUSEX status{sizeof status};
        GlobalMemoryStatusEx(&status);
        char eta_text[48] = "unknown yet";
        if (eta >= 0) std::snprintf(eta_text, sizeof eta_text, "%.0f min", eta);
        std::fprintf(stderr, "[rt] pso: PL6 progress [%s, %.1f min]: %zu/%zu done (giants %zu/%zu), %d in flight (%d "
                             "giants), %.1f modules/min and %.1f giants/min over the last %.1f min, ETA %s; "
                             "working set %llu MiB, committed %llu MiB, %llu MiB free of %llu%s\n",
                     p.phase.load(), phase_minutes, done, total, giants, giants_total, p.in_flight.load(),
                     p.giants_in_flight.load(), rate, giant_rate, minutes, eta_text,
                     (unsigned long long)mib(pmc.WorkingSetSize), (unsigned long long)mib(pmc.PrivateUsage),
                     (unsigned long long)mib(status.ullAvailPhys), (unsigned long long)mib(status.ullTotalPhys),
                     pl6::precompile::stop_requested().load() ? "; STOPPING" : "");
    }

    Device* device_;
    std::filesystem::path stop_file_;
    unsigned flush_s_ = 300, progress_s_ = 30;
    std::deque<Sample> samples_;
    std::atomic<bool> done_{false};
    std::thread thread_;
};

}  // namespace precompile_monitor

int precompile_pipelines() {
    start_stack_sampler();
    g_pso_precompile.store(true);
    pl6::compile_memory::Guard::precompile_mode().store(true);  // before the guard is first made
    const auto started = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[rt] pso: --precompile: compiling the journaled pipelines into the pipeline cache\n");
    ID3D12Device* device = nullptr;
    if (FAILED(create_vulkan_device_standalone(__uuidof(ID3D12Device), reinterpret_cast<void**>(&device),
                                               QueueTestSettings::ignore)) ||
        !device) {
        std::fprintf(stderr, "[rt] pso: --precompile: no Vulkan device\n");
        return 1;
    }
    Device* own = Device::from<Device>(device);
    std::optional<precompile_monitor::Monitor> monitor;
    if (own) monitor.emplace(own);
    const pl6::pso_store::Store::Counts counts = own ? own->wait_pso_warmup() : pl6::pso_store::Store::Counts{};
    const double warm_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::fprintf(stderr, "[rt] pso: --precompile: journal: %zu of %zu pipelines in %.1f s (%zu failed, %zu stale)%s\n",
                 counts.built, counts.listed, warm_seconds, counts.failed, counts.stale,
                 counts.listed ? "" : "; the journal is empty: run the game once first");
    // PROJECTL6_GPL=1: every graphics shader's part (precompile_gpl); --precompile-gpl stops there
    // (PROJECTL6_PRECOMPILE_GPL_ONLY=1), leaving the deferred compute shaders to --precompile.
    const bool stopping = pl6::precompile::stop_requested().load();
    const Device::GplCounts gpl = own && !stopping && gpl_wanted() ? own->precompile_gpl() : Device::GplCounts{};
    char gpl_only_v[4] = {};
    const bool gpl_only =
        pl6_env::GetA("PROJECTL6_PRECOMPILE_GPL_ONLY", gpl_only_v, sizeof gpl_only_v) && gpl_only_v[0] == '1';
    Device::PrecompileCounts lazy =
        own && !gpl_only && !gpl.relaunch ? own->precompile_compute() : Device::PrecompileCounts{};
    lazy.relaunch = lazy.relaunch || gpl.relaunch;
    monitor.reset();
    if (pl6::precompile::stop_requested().load()) {
        lazy.relaunch = false;
        std::fprintf(stderr, "[rt] pso: --precompile: stopped (Ctrl+C or precompile.stop): what was compiled is kept; "
                             "run it again to go on (done ones come from the cache in milliseconds)\n");
    }
    device->Release();  // saves the pipeline cache
    if (lazy.relaunch) {
        // The driver's memory goes with the process only: the same command line again, as a new process with
        // this one's console and handles (PROJECTL6_PRECOMPILE_GENERATION counts them, at most 50), and this one
        // waits for it and hands on its exit code.
        char v[16] = {};
        unsigned generation = 0;
        if (pl6_env::GetA("PROJECTL6_PRECOMPILE_GENERATION", v, sizeof v))
            generation = unsigned(std::strtoul(v, nullptr, 10));
        if (generation < 50) {
            std::snprintf(v, sizeof v, "%u", generation + 1);
            SetEnvironmentVariableA("PROJECTL6_PRECOMPILE_GENERATION", v);
            std::wstring command = GetCommandLineW();
            // Its output goes where this one's does (pl6.log when the console was hidden): the C runtime's
            // stderr, which is not the process's standard handle after hide_own_console.
            STARTUPINFOW startup{sizeof startup};
            HANDLE log = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stderr)));
            HANDLE inherited = nullptr;
            if (log && log != INVALID_HANDLE_VALUE &&
                DuplicateHandle(GetCurrentProcess(), log, GetCurrentProcess(), &inherited, 0, TRUE,
                                DUPLICATE_SAME_ACCESS)) {
                startup.dwFlags = STARTF_USESTDHANDLES;
                startup.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
                startup.hStdOutput = inherited;
                startup.hStdError = inherited;
            }
            std::fflush(stderr);
            PROCESS_INFORMATION process{};
            if (CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &startup,
                               &process)) {
                std::fprintf(stderr, "[rt] pso: --precompile: started again as process %lu (generation %u)\n",
                             process.dwProcessId, generation + 1);
                CloseHandle(process.hThread);
                WaitForSingleObject(process.hProcess, INFINITE);
                DWORD code = 0;
                GetExitCodeProcess(process.hProcess, &code);
                CloseHandle(process.hProcess);
                if (inherited) CloseHandle(inherited);
                return int(code);
            }
            std::fprintf(stderr, "[rt] pso: --precompile: could not start again (error %lu)\n", GetLastError());
        }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    if (gpl.listed)
        std::fprintf(stderr, "[rt] gpl: --precompile: graphics parts: %zu of %zu shaders built (%zu compiled, the rest "
                             "from the cache; %zu failed)\n",
                     gpl.built, gpl.listed, gpl.compiled, gpl.failed);
    std::fprintf(stderr, "[rt] pso: --precompile: deferred compute: %zu of %zu built (%zu compiled, the rest from the "
                         "cache; %zu failed); %.1f s in all\n",
                 lazy.built, lazy.listed, lazy.slow, lazy.failed, seconds);
    return counts.failed || lazy.failed || gpl.failed ? 2 : 0;
}

std::shared_ptr<const pl6::TileHeapAllocation> tile_heap(ID3D12Heap* heap, const pl6::VulkanContext& context,
                                                           bool image, std::uint32_t memory_types) {
    auto* object = Heap::from<Heap>(heap);
    return object ? object->tiles(context, image, memory_types) : nullptr;
}

