#pragma once
// PROJECTL6_DLSS (vulkan_dlss.h): what the replay hands the DLSS upscaler for one evaluation, and what its prepare() fills
// in. Portable (no Windows headers), so vulkan_replay.h can hold one.

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <cstdint>

namespace pl6 {

struct DlssJob {
    struct Image {
        VkImage image = VK_NULL_HANDLE;
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        std::uint32_t width = 0, height = 0;
        VkImageView view = VK_NULL_HANDLE;  // prepare()
    };
    Image color, depth, motion;
    std::uint32_t render_width = 0, render_height = 0, output_width = 0, output_height = 0;
    float jitter[2] = {}, mv_scale[2] = {1, 1};
    bool reset = false;
    float pre_exposure = 1, frame_time_ms = 0;
    std::int32_t flags = 0;               // PROJECTL6_DLSS_FLAG_* (pl6_dlss_api.h)
    VkImage scratch = VK_NULL_HANDLE;     // prepare(): RGBA16F, output size
    VkImageView scratch_view = VK_NULL_HANDLE;
};

}  // namespace pl6
