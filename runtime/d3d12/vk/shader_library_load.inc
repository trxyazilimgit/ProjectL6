// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 734-971):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: built-in SPIR-V, the FSPX stub, shader directory, library load and missing-shader dumps.
// Preceded by: d3d12/vk/formats.inc.
// vk/shaders/cs_heap_compact.comp (glslangValidator -V --target-env vulkan1.2 -x): lib_cs_03141's native stand-in.
// The _clock build (-DHEAP_COMPACT_CLOCK) ends its walks after 100 ms of real time; it needs shaderDeviceClock.
const std::uint32_t kHeapCompactSpv[] = {
#include "../../vk/shaders/cs_heap_compact.spv.inc"
};
const std::uint32_t kHeapCompactClockSpv[] = {
#include "../../vk/shaders/cs_heap_compact_clock.spv.inc"
};
// vk/shaders/cs_empty.comp: what an FSPX program with no translation runs (fspx_stub()).
const std::uint32_t kEmptyCsSpv[] = {
#include "../../vk/shaders/cs_empty.spv.inc"
};
// PROJECTL6_FSPX_STUB=0 turns it off: an FSPX compute program (the FidelityFX upscaler DLL's, slot 67) with no
// translation then fails CreateComputePipelineState as before. The DLL does not check the result and dereferences
// the null PSO (run 45: amd_fidelityfx_upscaler_xbox.dll+0x65ff read 0x10, program 12 of its 29, one of the 11 the
// translator could not decode: VOP3P opcode 0x16 words llvm-mc refuses for gfx1030). With the stub the PSO is
// made and its dispatches do nothing: that upscaler pass leaves its output as it was.
bool fspx_stub() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_FSPX_STUB", v, sizeof v) && v[0] == '0');
    }();
    return on;
}
const pl6::ShaderEntry& fspx_stub_entry() {
    static const pl6::ShaderEntry* entry = [] {
        auto* e = new pl6::ShaderEntry;  // never destroyed: PSOs keep a pointer
        e->name = "fspx/untranslated (empty stub)";
        e->stage = "cs";
        return e;
    }();
    return *entry;
}
std::shared_ptr<const std::vector<std::uint32_t>> empty_cs_words() {
    static const auto words = std::make_shared<const std::vector<std::uint32_t>>(std::begin(kEmptyCsSpv),
                                                                                 std::end(kEmptyCsSpv));
    return words;
}
bool heap_compact_native() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_CS_03141_NATIVE", v, sizeof v) && v[0] == '0');
    }();
    return on;
}

std::filesystem::path configured_shader_directory() {
    constexpr wchar_t env_name[] = L"PROJECTL6_SHADERS";
    if (const DWORD size = pl6_env::GetW(env_name, nullptr, 0)) {
        std::wstring value(size, L'\0');
        const DWORD length = pl6_env::GetW(env_name, value.data(), size);
        if (length && length < size) {
            value.resize(length);
            return std::filesystem::path(value);
        }
    }

    std::wstring exe(32768, L'\0');
    const DWORD length = ::GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
    if (!length || length >= exe.size()) return {};
    exe.resize(length);
    const auto config = std::filesystem::path(exe).parent_path() / L"shader_path.txt";
    std::ifstream file(config, std::ios::binary);
    if (!file) return {};
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    if (text.empty() || text.find('\0') != std::string::npos) return {};

    // make_game records an absolute Unix path on Linux. Resolve it inside the running Wine prefix.
    if (text.front() == '/') {
        using WineDosPath = wchar_t* (CDECL*)(const char*);
        const auto to_dos = std::bit_cast<WineDosPath>(
            ::GetProcAddress(::GetModuleHandleW(L"kernel32.dll"), "wine_get_dos_file_name"));
        if (!to_dos) return {};
        const auto release = [](wchar_t* path) { ::HeapFree(::GetProcessHeap(), 0, path); };
        const std::unique_ptr<wchar_t, decltype(release)> path(to_dos(text.c_str()), release);
        if (path) return std::filesystem::path(path.get());
        return {};
    }
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

// The SPIR-V index (about 100 MiB of index.json, 5 s to parse) is loaded once per process: prefetch_shader_library
// starts it on a thread of its own before the title runs, and the first device that asks for the same folder waits
// for that load instead of starting its own. Its binary copy (ShaderLibrary::load's cache) lives in
// %LOCALAPPDATA%\ProjectL6\spirv_index_<folder hash>.bin. PROJECTL6_SPIRV_INDEX_CACHE=0 turns the binary copy off,
// PROJECTL6_SPIRV_INDEX_PREFETCH=0 the early load (the device loads it on first use, as before).
struct LibraryLoad {
    std::mutex mutex;
    std::condition_variable changed;
    bool started = false, done = false, ok = false;
    std::filesystem::path dir;
    std::string error;
    pl6::ShaderLibrary library;
};
LibraryLoad& library_load() {
    static LibraryLoad* load = new LibraryLoad;  // immortal: devices keep pointers into it
    return *load;
}

bool env_is_zero(const char* name) {
    char v[4] = {};
    return pl6_env::GetA(name, v, sizeof v) && v[0] == '0';
}

std::filesystem::path spirv_index_cache_path(const std::filesystem::path& dir) {
    if (env_is_zero("PROJECTL6_SPIRV_INDEX_CACHE")) return {};
    const std::filesystem::path data = pl6::pso_store::data_dir();
    if (data.empty()) return {};
    std::uint64_t hash = 0xcbf29ce484222325ull;
    for (wchar_t c : dir.lexically_normal().wstring()) hash = (hash ^ std::uint64_t(towlower(c))) * 0x100000001b3ull;
    char name[64];
    std::snprintf(name, sizeof name, "spirv_index_%016llx.bin", static_cast<unsigned long long>(hash));
    return data / name;
}

// Loads the index of `dir` into library_load(); called once, by whoever claimed the load.
void run_library_load(const std::filesystem::path& dir) {
    LibraryLoad& load = library_load();
    const auto t0 = std::chrono::steady_clock::now();
    pl6::startup::milestone("SPIR-V index load start");
    std::string error;
    bool ok = false;
    try {
        load.library.remember_stamps(true);
        ok = load.library.load(dir, &error, spirv_index_cache_path(dir));
    } catch (...) {
        error = "the SPIR-V index could not be loaded";
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (ok) {
        const auto path = dir.u8string();
        std::fprintf(stderr, "[rt] d3d12: %zu translated shaders from %s (%s, %.0f ms)\n", load.library.size(),
                     reinterpret_cast<const char*>(path.c_str()),
                     load.library.from_cache() ? "binary index cache" : "index.json parsed", ms);
        pl6::startup::milestone("SPIR-V index loaded");
    }
    std::lock_guard lock(load.mutex);
    load.done = true;
    load.ok = ok;
    load.error = error;
    load.changed.notify_all();
}

// True when this call is the one that starts the load of `dir` (false: it was started, for this or another folder).
bool claim_library_load(const std::filesystem::path& dir) {
    LibraryLoad& load = library_load();
    std::lock_guard lock(load.mutex);
    if (load.started) return false;
    load.started = true;
    load.dir = dir;
    return true;
}

// A shader the title asked for that has no translation: its bytes go to <work>/shaders/runtime_dump (the folder next
// to the translated shader folder, <work>/shaders/spirv), once per program SHA-256, so it can be translated offline
// with shader-recompiler. <kind>_<stage>_<sha256>.bin holds the bytes exactly as the title passed them (the DXBC
// container, or the bare program); <same>.program.bin holds the program the SHA-256 is of when that differs,
// <same>.state.bin an FSPX kind-0 state, and <same>.json says where it came from. Never overwrites, at most 256
// dumps per run. PROJECTL6_DUMP_MISSING_SHADERS=0 turns it off.
struct MissingShaderDump {
    const char* kind;    // "fssm", "library" or "fspx"
    const char* stage;   // "vs", "ps", "ms", "gs", "cs"
    const char* source;  // "FSSM", "pipeline library", "FSPX"
    const char* api;     // the D3D12 field the bytes came in: "VS", "PS", "MS", "GS", "CS"
    std::string sha256;  // of `program`, as the runtime's lookup (and its log line) names it
    std::span<const std::uint8_t> passed;   // the bytes as the title passed them
    std::span<const std::uint8_t> program;  // the program the lookup hashed (FSSM program, library or FSPX kind-6)
    std::span<const std::uint8_t> state;    // FSPX kind-0 state, when there is one
};

void dump_missing_shader(const std::filesystem::path& shader_dir, const MissingShaderDump& d) {
    static const bool enabled = [] {
        const char* v = pl6_env::getenv("PROJECTL6_DUMP_MISSING_SHADERS");
        return !(v && std::strcmp(v, "0") == 0);
    }();
    if (!enabled || shader_dir.empty() || d.passed.empty()) return;
    static std::mutex mutex;
    static std::set<std::string> seen;
    static int written = 0;
    constexpr int kMaxDumps = 256;
    std::lock_guard lock(mutex);
    const std::string stem = std::string(d.kind) + "_" + d.stage + "_" + d.sha256;
    if (!seen.insert(stem).second) return;
    if (written >= kMaxDumps) {
        if (written++ == kMaxDumps)
            std::fprintf(stderr, "[rt] shader dump: %d files written this run, no more\n", kMaxDumps);
        return;
    }
    std::error_code ec;
    const std::filesystem::path dir = shader_dir.parent_path() / L"runtime_dump";
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "[rt] shader dump: cannot create the dump folder: %s\n", ec.message().c_str());
        return;
    }
    // CREATE_NEW: a file already there (from an earlier run) is kept as it is. 1 written, 0 already there, -1 failed.
    const auto write_new = [](const std::filesystem::path& path, const void* data, std::size_t size) {
        const HANDLE h = ::CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL,
                                       nullptr);
        if (h == INVALID_HANDLE_VALUE) return ::GetLastError() == ERROR_FILE_EXISTS ? 0 : -1;
        DWORD done = 0;
        const BOOL ok = ::WriteFile(h, data, static_cast<DWORD>(size), &done, nullptr) && done == size;
        ::CloseHandle(h);
        if (!ok) {
            ::DeleteFileW(path.c_str());
            return -1;
        }
        return 1;
    };
    const std::filesystem::path bin = dir / (stem + ".bin");
    const int r = write_new(bin, d.passed.data(), d.passed.size());
    if (r == 0) return;  // dumped by an earlier run
    if (r < 0) {
        std::fprintf(stderr, "[rt] shader dump: cannot write %s.bin\n", stem.c_str());
        return;
    }
    ++written;
    const bool separate_program =
        !d.program.empty() && !(d.program.size() == d.passed.size() &&
                                std::memcmp(d.program.data(), d.passed.data(), d.passed.size()) == 0);
    if (separate_program) write_new(dir / (stem + ".program.bin"), d.program.data(), d.program.size());
    if (!d.state.empty()) write_new(dir / (stem + ".state.bin"), d.state.data(), d.state.size());
    const std::string program_file = separate_program ? stem + ".program.bin" : stem + ".bin";
    const std::string state_file = d.state.empty() ? std::string() : stem + ".state.bin";
    char json[1536];
    const int n = std::snprintf(
        json, sizeof(json),
        "{\n  \"source\": \"%s\",\n  \"kind\": \"%s\",\n  \"stage\": \"%s\",\n  \"api_field\": \"%s\",\n"
        "  \"program_sha256\": \"%s\",\n  \"passed_bytes\": %zu,\n  \"passed_sha256\": \"%s\",\n"
        "  \"program_bytes\": %zu,\n  \"program_file\": \"%s\",\n  \"state_bytes\": %zu,\n  \"state_file\": \"%s\"\n}\n",
        d.source, d.kind, d.stage, d.api, d.sha256.c_str(), d.passed.size(), pl6::sha256_hex(d.passed).c_str(),
        d.program.size(), program_file.c_str(), d.state.size(), state_file.c_str());
    if (n > 0 && n < int(sizeof(json))) write_new(dir / (stem + ".json"), json, std::size_t(n));
    const auto shown = bin.u8string();
    std::fprintf(stderr, "[rt] shader dump: wrote %s (%zu bytes)\n", reinterpret_cast<const char*>(shown.c_str()),
                 d.passed.size());
}

