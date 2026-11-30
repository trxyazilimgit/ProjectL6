// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 144-253):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: opens the anonymous namespace; early helpers (sRGB pairs, debug tags, log_once, queue test settings, fault queues).
// Preceded by: the head of device_vk.cpp (its includes, namespace rt::d3d12, hang_dump allocation scope).
namespace {

// PROJECTL6_DEBUG_PRESENT_PS: the pipelines whose stage names matched (console_pipeline_tagged).
// The console casts an RGBA8 or BGRA8 texture between its UNORM and sRGB formats without a castable list (the
// title's Bink pass renders the video through a UNORM RTV into an R8G8B8A8_UNORM_SRGB target). With the console
// layout such a texture without its own list gets that pair as one, so its image is mutable and the view is allowed.
void console_srgb_pair(const D3D12_RESOURCE_DESC& desc, UINT& count, const DXGI_FORMAT*& list) {
    if (count || !console_graphics_layout() || desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) return;
    static const DXGI_FORMAT rgba[] = {DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB};
    static const DXGI_FORMAT bgra[] = {DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB};
    if (desc.Format == rgba[0] || desc.Format == rgba[1]) count = 2, list = rgba;
    else if (desc.Format == bgra[0] || desc.Format == bgra[1]) count = 2, list = bgra;
}

std::mutex& debug_tagged_mutex() {
    static std::mutex m;
    return m;
}
std::map<std::uintptr_t, std::string>& debug_tagged() {
    static std::map<std::uintptr_t, std::string> s;
    return s;
}

// Every descriptor slot is this many bytes; an RTV or DSV slot holds a pl6::TargetView. The console's own
// increments are open question 4 in docs/d3d12_vulkan.md; the application reads them from the device, as it must.
constexpr UINT kDescriptorSize = descriptor_size;
// The first 64 KiB of the GPU address arena are never handed out: VA 0 stays invalid, and the page is kept zero
// for unbound vertex and index buffers to read (D3D12 reads zeros there).
constexpr VkDeviceSize kArenaReserved = 64 * 1024;
// Inside the reserved page, past what an unbound vertex or index buffer reads: the title address window's base, size
// and page-table device address (DeviceState::TitleWindow), three little-endian u64 the translated shaders load (tools/rdna2spirv.py).
constexpr VkDeviceSize kTitleWindowHeader = kArenaReserved - 32;
static_assert(sizeof(pl6::TargetView) <= kDescriptorSize);

// The shader model and root signature version this layer can honour. Nothing in the runtime compiles DXIL: the
// game's shaders arrive as SPIR-V from the offline translator, and the only DXIL path (the BVH builder) is lowered
// to standard DXIL, whose baseline is 6.0. Answering the driver's own maximum would tell the game it can hand this
// layer shaders it has no front end for, which section 4.1 of docs/d3d12_vulkan.md calls worse than a false
// "unsupported" at boot. Raise these when a front end for the higher version lands.
constexpr D3D_SHADER_MODEL kHighestShaderModel = D3D_SHADER_MODEL_6_0;
constexpr D3D_ROOT_SIGNATURE_VERSION kHighestRootSignatureVersion = D3D_ROOT_SIGNATURE_VERSION_1_1;

std::atomic<int> g_global_realtime_privilege_override{-1};

void log_once(const char* what, int value) {
    static std::mutex mutex;
    static std::set<std::pair<std::string, int>> seen;
    std::lock_guard lock(mutex);
    if (seen.insert({what, value}).second) std::fprintf(stderr, "[rt] d3d12: %s %d\n", what, value);
}

// Two test settings that make the standalone device look like a GPU with fewer Vulkan queues, so the path where D3D12
// queues share a VkQueue runs on any GPU; both together give the Intel UHD 770 on Windows and lavapipe (one family,
// one queue). PROJECTL6_VK_MAX_QUEUES_PER_FAMILY=N (1 to 16): at most N VkQueues per queue family (unset, or not a
// number from 1 to 16: 16). PROJECTL6_VK_GRAPHICS_FAMILY_ONLY=1: COMPUTE and COPY queues use the graphics family, as on
// a GPU without async compute or transfer families. The game's device ignores both (QueueTestSettings::ignore).

// The setting's value, or false when it is unset; set but ignored, it says so.
bool queue_test_setting(const char* name, char* text, size_t size, rt::d3d12::QueueTestSettings settings) {
    size_t length = 0;
    if (pl6_env::getenv_s(&length, text, size, name) != 0 || length <= 1) return false;
    if (settings == rt::d3d12::QueueTestSettings::apply) return true;
    // PROJECTL6_QUEUE_TEST_GAME=1 applies them to the game's device too (diagnosis: async compute queues vs one family).
    {
        char g[8] = {};
        size_t n = 0;
        if (pl6_env::getenv_s(&n, g, sizeof g, "PROJECTL6_QUEUE_TEST_GAME") == 0 && n > 1 && g[0] == '1') {
            std::fprintf(stderr, "[rt] d3d12: %s applies to the game's device (PROJECTL6_QUEUE_TEST_GAME=1)\n", name);
            return true;
        }
    }
    std::fprintf(stderr, "[rt] d3d12: %s is a test setting; the game's device ignores it (all its Vulkan queues)\n",
                 name);
    return false;
}

bool graphics_family_only(rt::d3d12::QueueTestSettings settings) {
    char text[8] = {};
    const bool on = queue_test_setting("PROJECTL6_VK_GRAPHICS_FAMILY_ONLY", text, sizeof(text), settings) &&
                    text[0] != '0';
    if (on) std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VK_GRAPHICS_FAMILY_ONLY: every D3D12 queue in the graphics family\n");
    return on;
}

std::uint32_t max_queues_per_family(rt::d3d12::QueueTestSettings settings) {
    constexpr std::uint32_t most = 16;
    char text[16] = {};
    if (!queue_test_setting("PROJECTL6_VK_MAX_QUEUES_PER_FAMILY", text, sizeof(text), settings)) return most;
    char* end = nullptr;
    const unsigned long value = std::strtoul(text, &end, 10);
    if (end == text || *end || value < 1 || value > most) {
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VK_MAX_QUEUES_PER_FAMILY=%s is not a number from 1 to %u: ignored\n",
                     text, most);
        return most;
    }
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VK_MAX_QUEUES_PER_FAMILY: at most %lu Vulkan queue(s) per family\n",
                 value);
    return std::uint32_t(value);
}

// projectl6rt --precompile: the PSO store keeps no warm pipeline (each goes to the pipeline cache only).
std::atomic<bool> g_pso_precompile{false};

// The pipelines build stage writes its cache beside projectl6rt.exe, independently of the working directory.
// Every VkQueue of the device, for the checkpoint report of a lost device (PROJECTL6_DEVICE_FAULT).
std::vector<VkQueue>& fault_queues() {
    static std::vector<VkQueue> queues;
    return queues;
}

