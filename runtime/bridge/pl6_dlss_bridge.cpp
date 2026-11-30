// pl6_dlss.dll: the PROJECTL6_DLSS bridge (d3d12/upscale/pl6_dlss_api.h). The only translation unit that includes NVIDIA's NGX SDK
// headers and links its static library; built only with the CMake option PROJECTL6_BUILD_DLSS_BRIDGE=ON and
// PROJECTL6_DLSS_SDK pointing at a local copy of the DLSS SDK (nothing from the SDK is in this repository). It keeps the
// NGX static library's TLS (__declspec(thread), 8 bytes) out of projectl6rt.exe: the exe loads this DLL with LoadLibraryW
// only when PROJECTL6_DLSS=1. NGX is not thread safe: every entry point takes one mutex.
//
// Sequence (DLSS programming guide, NGX headers): the extension queries before instance / device creation,
// NVSDK_NGX_VULKAN_Init_with_ProjectID after it, the capability parameters (DLSS available, optimal settings), a
// feature per (render size, output size, flags) created with NGX_VULKAN_CREATE_DLSS_EXT1, evaluated each frame with
// NGX_VULKAN_EVALUATE_DLSS_EXT, released, NVSDK_NGX_VULKAN_Shutdown1.

#define PROJECTL6_DLSS_BUILDING
#include "../d3d12/upscale/pl6_dlss_api.h"

#include <windows.h>

#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_helpers.h>

namespace {

std::mutex g_mutex;
Pl6DlssLog g_log = nullptr;
NVSDK_NGX_Parameter* g_capabilities = nullptr;  // from GetCapabilityParameters (optimal settings callback)
NVSDK_NGX_Parameter* g_params = nullptr;        // for create / evaluate
std::vector<std::string> g_instance_names, g_device_names;
std::vector<const char*> g_instance_ptrs, g_device_ptrs;
std::wstring g_data_path, g_dll_dir;

// A project id in GUID form (NVSDK_NGX_ENGINE_TYPE_CUSTOM, no NVIDIA application id).
constexpr const char* kProjectId = "6c2f7a1e-4b93-4d58-9e07-a1b2c3d4e5f6";
constexpr const char* kEngineVersion = "1.0";

void say(const char* format, ...) {
    if (!g_log) return;
    char line[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(line, sizeof line, format, args);
    va_end(args);
    g_log(line);
}

void NVSDK_CONV ngx_log(const char* message, NVSDK_NGX_Logging_Level, NVSDK_NGX_Feature) {
    if (!g_log || !message) return;
    std::string line = "ngx: ";
    line += message;
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
    g_log(line.c_str());
}

NVSDK_NGX_FeatureCommonInfo common_info(const wchar_t* const* paths, unsigned count) {
    NVSDK_NGX_FeatureCommonInfo info{};
    info.PathListInfo.Path = paths;
    info.PathListInfo.Length = count;
    info.LoggingInfo.LoggingCallback = &ngx_log;
    info.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_ON;
    info.LoggingInfo.DisableOtherLoggingSinks = false;
    return info;
}

NVSDK_NGX_FeatureDiscoveryInfo discovery(const NVSDK_NGX_FeatureCommonInfo* info) {
    NVSDK_NGX_FeatureDiscoveryInfo d{};
    d.SDKVersion = NVSDK_NGX_Version_API;
    d.FeatureID = NVSDK_NGX_Feature_SuperSampling;
    d.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
    d.Identifier.v.ProjectDesc.ProjectId = kProjectId;
    d.Identifier.v.ProjectDesc.EngineType = NVSDK_NGX_ENGINE_TYPE_CUSTOM;
    d.Identifier.v.ProjectDesc.EngineVersion = kEngineVersion;
    d.ApplicationDataPath = g_data_path.c_str();
    d.FeatureInfo = info;
    return d;
}

uint32_t take(std::vector<std::string>& names, std::vector<const char*>& ptrs, uint32_t n,
              const VkExtensionProperties* props, uint32_t* count, const char* const** out) {
    names.clear();
    ptrs.clear();
    for (uint32_t i = 0; props && i < n; ++i) names.emplace_back(props[i].extensionName);
    for (const auto& s : names) ptrs.push_back(s.c_str());
    *count = uint32_t(ptrs.size());
    *out = ptrs.empty() ? nullptr : ptrs.data();
    return NVSDK_NGX_Result_Success;
}

}  // namespace

extern "C" {

PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_api_version(void) { return PROJECTL6_DLSS_API_VERSION; }

PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_instance_extensions(const wchar_t* data_path, Pl6DlssLog log, uint32_t* count,
                                                            const char* const** names) {
    std::lock_guard lock(g_mutex);
    g_log = log;
    g_data_path = data_path ? data_path : L".";
    if (!count || !names) return uint32_t(NVSDK_NGX_Result_FAIL_InvalidParameter);
    const NVSDK_NGX_FeatureCommonInfo info = common_info(nullptr, 0);
    const NVSDK_NGX_FeatureDiscoveryInfo d = discovery(&info);
    uint32_t n = 0;
    VkExtensionProperties* props = nullptr;
    const NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(&d, &n, &props);
    say("pl6_dlss: GetFeatureInstanceExtensionRequirements 0x%08x, %u extensions", unsigned(r), n);
    if (NVSDK_NGX_FAILED(r)) return uint32_t(r);
    return take(g_instance_names, g_instance_ptrs, n, props, count, names);
}

PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_device_extensions(VkInstance instance, VkPhysicalDevice physical,
                                                          PFN_vkGetInstanceProcAddr, uint32_t* count,
                                                          const char* const** names) {
    std::lock_guard lock(g_mutex);
    if (!count || !names) return uint32_t(NVSDK_NGX_Result_FAIL_InvalidParameter);
    const NVSDK_NGX_FeatureCommonInfo info = common_info(nullptr, 0);
    const NVSDK_NGX_FeatureDiscoveryInfo d = discovery(&info);
    NVSDK_NGX_FeatureRequirement requirement{};
    const NVSDK_NGX_Result rq = NVSDK_NGX_VULKAN_GetFeatureRequirements(instance, physical, &d, &requirement);
    say("pl6_dlss: GetFeatureRequirements 0x%08x: supported bits 0x%x (0 = supported), min arch 0x%x, min OS %s",
        unsigned(rq), unsigned(requirement.FeatureSupported), requirement.MinHWArchitecture, requirement.MinOSVersion);
    uint32_t n = 0;
    VkExtensionProperties* props = nullptr;
    const NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(instance, physical, &d, &n, &props);
    say("pl6_dlss: GetFeatureDeviceExtensionRequirements 0x%08x, %u extensions", unsigned(r), n);
    if (NVSDK_NGX_FAILED(r)) return uint32_t(r);
    return take(g_device_names, g_device_ptrs, n, props, count, names);
}

PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_init(VkInstance instance, VkPhysicalDevice physical, VkDevice device,
                                             PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa,
                                             const wchar_t* data_path, const wchar_t* dll_dir) {
    std::lock_guard lock(g_mutex);
    if (data_path) g_data_path = data_path;
    g_dll_dir = dll_dir ? dll_dir : L"";
    const wchar_t* paths[1] = {g_dll_dir.c_str()};
    const NVSDK_NGX_FeatureCommonInfo info = common_info(paths, g_dll_dir.empty() ? 0u : 1u);
    NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_Init_with_ProjectID(kProjectId, NVSDK_NGX_ENGINE_TYPE_CUSTOM, kEngineVersion,
                                                             g_data_path.c_str(), instance, physical, device, gipa,
                                                             gdpa, &info, NVSDK_NGX_Version_API);
    say("pl6_dlss: NVSDK_NGX_VULKAN_Init_with_ProjectID 0x%08x", unsigned(r));
    if (NVSDK_NGX_FAILED(r)) return uint32_t(r);
    r = NVSDK_NGX_VULKAN_GetCapabilityParameters(&g_capabilities);
    say("pl6_dlss: GetCapabilityParameters 0x%08x", unsigned(r));
    if (NVSDK_NGX_FAILED(r) || !g_capabilities) return uint32_t(r);
    int needs_driver = 0, available = 0, init_result = 0;
    unsigned major = 0, minor = 0;
    NVSDK_NGX_Parameter_GetI(g_capabilities, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, &needs_driver);
    NVSDK_NGX_Parameter_GetUI(g_capabilities, NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMajor, &major);
    NVSDK_NGX_Parameter_GetUI(g_capabilities, NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMinor, &minor);
    NVSDK_NGX_Parameter_GetI(g_capabilities, NVSDK_NGX_Parameter_SuperSampling_Available, &available);
    NVSDK_NGX_Parameter_GetI(g_capabilities, NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult, &init_result);
    say("pl6_dlss: DLSS available %d, needs a newer driver %d (min %u.%u), feature init result 0x%08x", available,
        needs_driver, major, minor, unsigned(init_result));
    r = NVSDK_NGX_VULKAN_AllocateParameters(&g_params);
    say("pl6_dlss: AllocateParameters 0x%08x", unsigned(r));
    if (r == NVSDK_NGX_Result_FAIL_OutOfDate) {
        g_params = g_capabilities;
        r = NVSDK_NGX_Result_Success;
    }
    if (NVSDK_NGX_FAILED(r)) return uint32_t(r);
    return available ? uint32_t(NVSDK_NGX_Result_Success) : uint32_t(NVSDK_NGX_Result_FAIL_FeatureNotSupported);
}

PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_query(const Pl6DlssCreate* create, int32_t* available, uint32_t* optimal_w,
                                              uint32_t* optimal_h, uint32_t* min_w, uint32_t* min_h, uint32_t* max_w,
                                              uint32_t* max_h) {
    std::lock_guard lock(g_mutex);
    if (!create || !g_capabilities) return uint32_t(NVSDK_NGX_Result_FAIL_NotInitialized);
    int a = 0;
    NVSDK_NGX_Parameter_GetI(g_capabilities, NVSDK_NGX_Parameter_SuperSampling_Available, &a);
    if (available) *available = a;
    unsigned ow = 0, oh = 0, xw = 0, xh = 0, nw = 0, nh = 0;
    float sharpness = 0;
    const NVSDK_NGX_Result r = NGX_DLSS_GET_OPTIMAL_SETTINGS(
        g_capabilities, create->output_width, create->output_height, NVSDK_NGX_PerfQuality_Value(create->quality), &ow,
        &oh, &xw, &xh, &nw, &nh, &sharpness);
    say("pl6_dlss: optimal settings for %ux%u quality %d: 0x%08x, render %ux%u (min %ux%u, max %ux%u)",
        create->output_width, create->output_height, create->quality, unsigned(r), ow, oh, nw, nh, xw, xh);
    if (optimal_w) *optimal_w = ow;
    if (optimal_h) *optimal_h = oh;
    if (min_w) *min_w = nw;
    if (min_h) *min_h = nh;
    if (max_w) *max_w = xw;
    if (max_h) *max_h = xh;
    return uint32_t(r);
}

PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_create(VkDevice device, VkCommandBuffer command_buffer,
                                               const Pl6DlssCreate* create, void** feature) {
    std::lock_guard lock(g_mutex);
    if (!create || !feature || !g_params) return uint32_t(NVSDK_NGX_Result_FAIL_NotInitialized);
    NVSDK_NGX_DLSS_Create_Params p{};
    p.Feature.InWidth = create->render_width;
    p.Feature.InHeight = create->render_height;
    p.Feature.InTargetWidth = create->output_width;
    p.Feature.InTargetHeight = create->output_height;
    p.Feature.InPerfQualityValue = NVSDK_NGX_PerfQuality_Value(create->quality);
    p.InFeatureCreateFlags = create->flags;
    p.InEnableOutputSubrects = false;
    NVSDK_NGX_Handle* handle = nullptr;
    const NVSDK_NGX_Result r = NGX_VULKAN_CREATE_DLSS_EXT1(device, command_buffer, 1, 1, &handle, g_params, &p);
    say("pl6_dlss: CREATE_DLSS_EXT1 %ux%u -> %ux%u quality %d flags 0x%x: 0x%08x", create->render_width,
        create->render_height, create->output_width, create->output_height, create->quality, create->flags,
        unsigned(r));
    *feature = NVSDK_NGX_FAILED(r) ? nullptr : handle;
    return uint32_t(r);
}

PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_evaluate(VkCommandBuffer command_buffer, void* feature,
                                                 const Pl6DlssEvaluate* e) {
    std::lock_guard lock(g_mutex);
    if (!feature || !e || !g_params) return uint32_t(NVSDK_NGX_Result_FAIL_NotInitialized);
    const auto resource = [](const Pl6DlssImage& i, bool rw) {
        VkImageSubresourceRange range{i.aspect ? i.aspect : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
        return NVSDK_NGX_Create_ImageView_Resource_VK(i.view, i.image, range, i.format, i.width, i.height, rw);
    };
    NVSDK_NGX_Resource_VK color = resource(e->color, false), depth = resource(e->depth, false),
                          motion = resource(e->motion, false), output = resource(e->output, true);
    NVSDK_NGX_VK_DLSS_Eval_Params p{};
    p.Feature.pInColor = &color;
    p.Feature.pInOutput = &output;
    p.pInDepth = &depth;
    p.pInMotionVectors = &motion;
    p.InJitterOffsetX = e->jitter_x;
    p.InJitterOffsetY = e->jitter_y;
    p.InRenderSubrectDimensions = {e->render_width, e->render_height};
    p.InReset = e->reset;
    p.InMVScaleX = e->mv_scale_x;
    p.InMVScaleY = e->mv_scale_y;
    p.InPreExposure = e->pre_exposure;
    p.InExposureScale = 1.0f;
    p.InFrameTimeDeltaInMsec = e->frame_time_ms;
    const NVSDK_NGX_Result r = NGX_VULKAN_EVALUATE_DLSS_EXT(command_buffer, static_cast<NVSDK_NGX_Handle*>(feature),
                                                            g_params, &p);
    static unsigned calls = 0;
    if (NVSDK_NGX_FAILED(r) || calls++ < 4) say("pl6_dlss: EVALUATE_DLSS_EXT #%u: 0x%08x", calls, unsigned(r));
    return uint32_t(r);
}

PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_release(void* feature) {
    std::lock_guard lock(g_mutex);
    if (!feature) return NVSDK_NGX_Result_Success;
    const NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_ReleaseFeature(static_cast<NVSDK_NGX_Handle*>(feature));
    say("pl6_dlss: ReleaseFeature 0x%08x", unsigned(r));
    return uint32_t(r);
}

PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_shutdown(VkDevice device) {
    std::lock_guard lock(g_mutex);
    if (g_params && g_params != g_capabilities) NVSDK_NGX_VULKAN_DestroyParameters(g_params);
    if (g_capabilities) NVSDK_NGX_VULKAN_DestroyParameters(g_capabilities);
    g_params = g_capabilities = nullptr;
    const NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_Shutdown1(device);
    say("pl6_dlss: Shutdown1 0x%08x", unsigned(r));
    return uint32_t(r);
}

}  // extern "C"
