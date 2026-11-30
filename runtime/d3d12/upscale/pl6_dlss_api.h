#pragma once
// PROJECTL6_DLSS: the narrow C interface between projectl6rt.exe and pl6_dlss.dll (bridge/pl6_dlss_bridge.cpp). The bridge is
// the only code that sees NVIDIA's NGX SDK; it is a separate, local-only build target (CMake option
// PROJECTL6_BUILD_DLSS_BRIDGE, default OFF), never linked into projectl6rt.exe, loaded with LoadLibraryW only when PROJECTL6_DLSS=1
// (vulkan_dlss.h). Only plain Vulkan handles and POD structs cross it. Every function returns the NGX result code
// (NVSDK_NGX_Result: 0x1 success, 0xBAD0xxxx failure), which the exe logs.

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PROJECTL6_DLSS_API_VERSION 1u
#define PROJECTL6_DLSS_OK 0x1u  // NVSDK_NGX_Result_Success

// The bridge defines PROJECTL6_DLSS_BUILDING; the exe only takes the function types below (GetProcAddress).
#ifdef PROJECTL6_DLSS_BUILDING
#define PROJECTL6_DLSS_EXPORT __declspec(dllexport)
#else
#define PROJECTL6_DLSS_EXPORT
#endif

// A line of text from the bridge or NGX's log callback (thread safe on the exe side).
typedef void (*Pl6DlssLog)(const char* line);

// Create flags (NVSDK_NGX_DLSS_Feature_Flags values, passed through).
#define PROJECTL6_DLSS_FLAG_HDR (1 << 0)
#define PROJECTL6_DLSS_FLAG_MV_LOW_RES (1 << 1)
#define PROJECTL6_DLSS_FLAG_MV_JITTERED (1 << 2)
#define PROJECTL6_DLSS_FLAG_DEPTH_INVERTED (1 << 3)
#define PROJECTL6_DLSS_FLAG_AUTO_EXPOSURE (1 << 6)

typedef struct Pl6DlssImage {
    VkImage image;
    VkImageView view;
    VkFormat format;
    VkImageAspectFlags aspect;
    uint32_t width, height;
} Pl6DlssImage;

typedef struct Pl6DlssCreate {
    uint32_t render_width, render_height;
    uint32_t output_width, output_height;
    int32_t quality;  // NVSDK_NGX_PerfQuality_Value (0 MaxPerf, 1 Balanced, 2 MaxQuality, 3 UltraPerformance, 5 DLAA)
    int32_t flags;    // PROJECTL6_DLSS_FLAG_*
} Pl6DlssCreate;

typedef struct Pl6DlssEvaluate {
    Pl6DlssImage color, depth, motion, output;  // output: read-write (storage), the others sampled
    float jitter_x, jitter_y;                   // render pixels
    float mv_scale_x, mv_scale_y;
    uint32_t render_width, render_height;       // the subrect of the inputs, from (0, 0)
    int32_t reset;
    float pre_exposure;
    float frame_time_ms;
} Pl6DlssEvaluate;

// Every function below is exported by pl6_dlss.dll under its own name.
PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_api_version(void);
// Before vkCreateInstance: the instance extensions DLSS needs (names owned by the bridge, valid until unload).
PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_instance_extensions(const wchar_t* data_path, Pl6DlssLog log, uint32_t* count, const char* const** names);
// Before vkCreateDevice.
PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_device_extensions(VkInstance instance, VkPhysicalDevice physical, PFN_vkGetInstanceProcAddr gipa,
                                    uint32_t* count, const char* const** names);
// After vkCreateDevice. `dll_dir`: where nvngx_dlss.dll is (besides the exe's folder); may be null.
PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_init(VkInstance instance, VkPhysicalDevice physical, VkDevice device, PFN_vkGetInstanceProcAddr gipa,
                       PFN_vkGetDeviceProcAddr gdpa, const wchar_t* data_path, const wchar_t* dll_dir);
// DLSS availability and the render size range for `create` (optimal, min, max); after init.
PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_query(const Pl6DlssCreate* create, int32_t* available, uint32_t* optimal_w, uint32_t* optimal_h,
                        uint32_t* min_w, uint32_t* min_h, uint32_t* max_w, uint32_t* max_h);
// Records the feature's creation into `command_buffer` (open, recording).
PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_create(VkDevice device, VkCommandBuffer command_buffer, const Pl6DlssCreate* create, void** feature);
// Records the evaluation. NGX changes the command buffer's bound state: the caller binds again afterwards.
PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_evaluate(VkCommandBuffer command_buffer, void* feature, const Pl6DlssEvaluate* evaluate);
// Once no submission that used it is in flight.
PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_release(void* feature);
PROJECTL6_DLSS_EXPORT uint32_t pl6_dlss_shutdown(VkDevice device);

typedef uint32_t (*Pl6DlssApiVersionFn)(void);
typedef uint32_t (*Pl6DlssInstanceExtensionsFn)(const wchar_t*, Pl6DlssLog, uint32_t*, const char* const**);
typedef uint32_t (*Pl6DlssDeviceExtensionsFn)(VkInstance, VkPhysicalDevice, PFN_vkGetInstanceProcAddr, uint32_t*,
                                             const char* const**);
typedef uint32_t (*Pl6DlssInitFn)(VkInstance, VkPhysicalDevice, VkDevice, PFN_vkGetInstanceProcAddr,
                                 PFN_vkGetDeviceProcAddr, const wchar_t*, const wchar_t*);
typedef uint32_t (*Pl6DlssQueryFn)(const Pl6DlssCreate*, int32_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*,
                                  uint32_t*, uint32_t*);
typedef uint32_t (*Pl6DlssCreateFn)(VkDevice, VkCommandBuffer, const Pl6DlssCreate*, void**);
typedef uint32_t (*Pl6DlssEvaluateFn)(VkCommandBuffer, void*, const Pl6DlssEvaluate*);
typedef uint32_t (*Pl6DlssReleaseFn)(void*);
typedef uint32_t (*Pl6DlssShutdownFn)(VkDevice);

#ifdef __cplusplus
}
#endif
