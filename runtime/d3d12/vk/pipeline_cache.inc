// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 254-406):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: pipeline cache paths and PipelineCacheSeed.
// Preceded by: d3d12/vk/helpers_early.inc.
std::filesystem::path pipeline_cache_seed_path() {
    std::wstring path(32768, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (!length || length >= path.size()) return {};
    path.resize(length);
    return std::filesystem::path(path).parent_path() / L"pipeline_cache.bin";
}

// The cache a run loads and saves: %LOCALAPPDATA%\ProjectL6\pipeline_cache.bin (PROJECTL6_PSO_DIR moves it), or the
// seed's place beside projectl6rt.exe when there is no such folder. The seed (make_game.py's pipelines stage) is read
// when the user's own cache is missing or belongs to another device or driver.
std::filesystem::path pipeline_cache_path() {
    const std::filesystem::path dir = pl6::pso_store::data_dir();
    return dir.empty() ? pipeline_cache_seed_path() : dir / L"pipeline_cache.bin";
}

// PROJECTL6_GPL=1: graphics pipelines through VK_EXT_graphics_pipeline_library (vk/graphics_pipeline_library.h,
// docs/d3d12_vulkan.md "Pipelines"): each is linked from parts compiled on their own, which `projectl6rt
// --precompile-gpl` compiles ahead for every graphics shader of the library. Off by default (unset or 0): the
// extension is not enabled and every pipeline is made as before.
bool gpl_wanted() {
    static const bool on = [] {
        char v[4] = {};
        return pl6_env::GetA("PROJECTL6_GPL", v, sizeof v) && v[0] == '1';
    }();
    return on;
}

// The parts' own cache, beside the monolithic one (which a GPL run leaves as it is):
// %LOCALAPPDATA%\ProjectL6\pipeline_cache_gpl.bin, or beside projectl6rt.exe without that folder.
std::filesystem::path gpl_pipeline_cache_path() {
    const std::filesystem::path dir = pl6::pso_store::data_dir();
    return dir.empty() ? pipeline_cache_seed_path().parent_path() / L"pipeline_cache_gpl.bin"
                       : dir / L"pipeline_cache_gpl.bin";
}

// PROJECTL6_PIPELINE_CACHE=0: no cache is loaded or saved (the driver's own disk cache still works).
bool pipeline_cache_persistent() {
    static const bool on = [] {
        const bool off = pl6::pso_store::env_off("PROJECTL6_PIPELINE_CACHE");
        if (off) std::fprintf(stderr, "[rt] d3d12: PROJECTL6_PIPELINE_CACHE=0: the pipeline cache is not loaded or saved\n");
        return !off;
    }();
    return on;
}

// A corpus cache may be several GiB. Keep the read-only view alive through vkCreatePipelineCache
// and deny writers while the view is in use.
class PipelineCacheSeed {
public:
    explicit PipelineCacheSeed(const std::filesystem::path& path) {
        if (path.empty()) return;
        file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) return;
        LARGE_INTEGER length{};
        constexpr auto header_size = static_cast<LONGLONG>(sizeof(VkPipelineCacheHeaderVersionOne));
        if (!GetFileSizeEx(file_, &length) || length.QuadPart < header_size)
            return;
        const HANDLE mapping = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping) return;
        data_ = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(mapping);
        if (data_) size_ = static_cast<std::size_t>(length.QuadPart);
    }

    ~PipelineCacheSeed() {
        if (data_) UnmapViewOfFile(data_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    }

    PipelineCacheSeed(const PipelineCacheSeed&) = delete;
    PipelineCacheSeed& operator=(const PipelineCacheSeed&) = delete;

    const void* data() const { return data_; }
    std::size_t size() const { return size_; }

    bool compatible(const pl6::cached_pso::Identity& identity) const {
        // The header is little-endian, like the host. The driver interprets the opaque payload.
        return pl6::pso_journal::cache_header_matches(data_, size_, identity.vendor, identity.device,
                                                          identity.cache_uuid);
    }

private:
    HANDLE file_ = INVALID_HANDLE_VALUE;
    const void* data_ = nullptr;
    std::size_t size_ = 0;
};

// NVIDIA keeps ONE zstd dictionary for the whole process: the first one it registers (from a loaded cache blob, or by
// compiling a pipeline). Entries compressed with another dictionary stay in the blob but are never used. A pipeline
// compiled before the cache is loaded (the local memory pool sizer is the first of every run) or a second cache with
// a dictionary of its own made every dictionary-compressed entry of the main cache a miss after a reload (the
// precompile's 1.3 GB cache: 3603 of 3877 entries; the 273 compressed without it hit). Measured with a plain Vulkan
// probe: a cache with a dictionary made first keeps its entries; a pipeline compiled without any cache first, or a
// cache with another dictionary first, loses all of them. prime_pipeline_dictionary makes a throwaway cache of the
// blob's dictionary entry alone (a few ms, no scan of the 1.3 GB file beyond the entry headers); it must run before
// the first pipeline of the process is compiled. Returns the primer cache (kept until the device goes), or null.
VkPipelineCache prime_pipeline_dictionary(PFN_vkCreatePipelineCache create_cache, VkDevice device,
                                          const pl6::cached_pso::Identity& identity, std::uint32_t& dictionary_id) {
    dictionary_id = 0;
    if (!create_cache || !pipeline_cache_persistent()) return VK_NULL_HANDLE;
    // The same order as the loads: the main cache, the build's seed, then the side cache (.run), whose own dictionary
    // is registered first only when the others have none.
    const std::filesystem::path own = pipeline_cache_path(), seed_path = pipeline_cache_seed_path();
    std::filesystem::path side = own;
    if (!side.empty()) side += L".run";
    const std::filesystem::path* const order[3] = {&own, own == seed_path ? nullptr : &seed_path, &side};
    for (const std::filesystem::path* path : order) {
        if (!path || path->empty()) continue;
        const PipelineCacheSeed seed(*path);
        if (!seed.data() || seed.size() < 36 || !seed.compatible(identity)) continue;
        const auto* b = static_cast<const std::uint8_t*>(seed.data());
        std::uint32_t n = 0;
        std::memcpy(&n, b + 32, 4);
        std::size_t off = 36;
        for (std::uint32_t i = 0; i < n && off + 60 <= seed.size(); ++i) {
            std::uint32_t size = 0;
            std::memcpy(&size, b + off + 16, 4);
            if (off + 60 + std::size_t(size) > seed.size()) break;
            if (!std::memcmp(b + off + 8, "_NVDICT_", 8) && size >= 8) {
                std::vector<std::uint8_t> one(b, b + 36);
                const std::uint32_t one_entry = 1;
                std::memcpy(one.data() + 32, &one_entry, 4);
                one.insert(one.end(), b + off, b + off + 60 + size);
                const VkPipelineCacheCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0,
                                                       one.size(), one.data()};
                VkPipelineCache primer = VK_NULL_HANDLE;
                if (create_cache(device, &create, nullptr, &primer) != VK_SUCCESS) primer = VK_NULL_HANDLE;
                if (primer) std::memcpy(&dictionary_id, b + off + 60 + 4, 4);  // after the zstd dictionary magic
                std::fprintf(stderr, "[rt] d3d12: pipeline cache: the compression dictionary of %s (id %08x) registered "
                             "first (%s)\n", reinterpret_cast<const char*>(path->u8string().c_str()), dictionary_id,
                             primer ? "ok" : "declined");
                return primer;
            }
            off += 60 + std::size_t(size);
        }
    }
    return VK_NULL_HANDLE;
}

VkPipelineCache create_seeded_pipeline_cache(PFN_vkCreatePipelineCache create_cache, VkDevice device,
                                             const pl6::cached_pso::Identity& identity, std::size_t& loaded) {
    loaded = 0;
    if (!pipeline_cache_persistent()) return VK_NULL_HANDLE;
    // The user's cache first, then the build's seed; one of another device or driver is discarded.
    const std::filesystem::path own = pipeline_cache_path(), seed_path = pipeline_cache_seed_path();
    const std::filesystem::path* const order[2] = {&own, own == seed_path ? nullptr : &seed_path};
    for (const std::filesystem::path* path : order) {
        if (!path || path->empty()) continue;
        const PipelineCacheSeed seed(*path);
        if (!seed.data()) continue;
        const auto shown = path->u8string();
        const char* name = reinterpret_cast<const char*>(shown.c_str());
        if (!seed.compatible(identity)) {
            std::fprintf(stderr, "[rt] d3d12: %s is for another Vulkan device or driver: discarded\n", name);
            continue;
        }
        const VkPipelineCacheCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
                                               nullptr, 0, seed.size(), seed.data()};
        VkPipelineCache cache = VK_NULL_HANDLE;
        if (create_cache(device, &create, nullptr, &cache) != VK_SUCCESS) {
            std::fprintf(stderr, "[rt] d3d12: Vulkan declined the pipeline cache %s\n", name);
            continue;
        }
        std::fprintf(stderr, "[rt] d3d12: pipeline cache: loaded %zu bytes from %s\n", seed.size(), name);
        loaded = seed.size();
        return cache;
    }
    std::fprintf(stderr, "[rt] d3d12: pipeline cache: none to load; starting empty (saved to %s)\n",
                 reinterpret_cast<const char*>(own.u8string().c_str()));
    return VK_NULL_HANDLE;
}

// A shader whose subgroup size cannot be had runs at the device's: inexact if it crosses the halves of a wave64 (or,
// for a wave32 shader on a 64-wide default, reads lanes that are not its own). Logged once per stage with the first
// shader's name, then again at 10, 100, 1000... of that stage so a whole corpus stays readable.
void report_subgroup_unavailable(const pl6::ShaderEntry& entry, const pl6::SubgroupRequest& request,
                                 const pl6::SubgroupSizeCaps& caps) {
    static std::mutex mutex;
    static std::map<std::string, std::pair<std::set<std::string>, unsigned>> seen;  // stage -> names, next report
    std::lock_guard lock(mutex);
    auto& [names, next_report] = seen[entry.stage];
    if (!names.insert(entry.name).second) return;
    if (names.size() == 1) next_report = 10;
    else if (names.size() != next_report) return;
    else next_report *= 10;
    const bool emulable = entry.stage == "cs" || entry.stage == "ms";
    const std::string so_far =
        names.size() > 1 ? " (shaders of this stage so far: " + std::to_string(names.size()) + ")" : "";
    std::fprintf(stderr,
                 "[rt] d3d12: %s (%s) is a %u-wide shader but this device cannot require that subgroup size for the "
                 "stage (device sizes %u..%u, default %u, subgroupSizeControl %s); it runs at the device's size and "
                 "is inexact where lanes of the other half matter%s\n",
                 entry.name.c_str(), entry.stage.c_str(), request.wanted, caps.min_size, caps.max_size,
                 caps.default_size, caps.subgroup_size_control ? "on" : "off",
                 so_far.c_str());
    if (emulable && request.wanted == 64)
        std::fprintf(stderr, "[rt] d3d12: translate wave64 %s shaders with --wave64-emulate for this GPU "
                             "(make_game.py --wave64-emulate auto does)\n", entry.stage.c_str());
    else if (request.wanted == 64)
        std::fprintf(stderr, "[rt] d3d12: no emulation exists for wave64 %s shaders yet (docs/d3d12_vulkan.md, "
                             "subgroup size)\n", entry.stage.c_str());
}

