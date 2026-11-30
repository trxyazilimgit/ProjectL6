#pragma once
#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
// PROJECTL6_DLSS=1 (default off): NVIDIA DLSS Super Resolution in place of the title's FidelityFX upscale (ffx_hook.h),
// through pl6_dlss.dll (d3d12/upscale/pl6_dlss_api.h, bridge/pl6_dlss_bridge.cpp: the only code that sees the NGX SDK; loaded
// here with LoadLibraryW, never linked). Where the DLL is: PROJECTL6_DLSS_BRIDGE (a full path), else next to projectl6rt.exe.
// nvngx_dlss.dll is looked for by NGX in PROJECTL6_DLSS_PATH (a folder), then next to projectl6rt.exe. NGX writes its logs and
// data under %LOCALAPPDATA%\PL6\ngx.
//
// The device asks for the extensions NGX needs before it creates the instance and the device
// (dlss_instance_extensions / dlss_device_extensions), then DlssUpscaler::init runs NGX's init. Each UpscaleBlit the
// stand-in hook records with `dlss` set is evaluated by DLSS into an RGBA16F scratch image of the output size and
// packed into the title's R9G9B9E5 (R32_UINT) output by the stand-in's pass at 1:1 (vulkan_upscale_blit.h); when
// DLSS cannot run, the replay falls back to the bilinear stand-in for that command, with a line. Every NGX result code
// is logged by the bridge.

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include "../d3d12/upscale/dlss_job.h"
#include "../d3d12/upscale/pl6_dlss_api.h"

namespace pl6 {

namespace dlss_detail {

inline bool env_on(const char* name) {
    char v[8] = {};
    return pl6_env::GetA(name, v, sizeof v) && v[0] == '1';
}

inline void log_line(const char* line) {
    std::fprintf(stderr, "[rt] dlss: %s\n", line);
    std::fflush(stderr);
}

inline std::wstring exe_dir() {
    wchar_t path[MAX_PATH] = {};
    const DWORD n = GetModuleFileNameW(nullptr, path, MAX_PATH);
    std::wstring s(path, n);
    const auto slash = s.find_last_of(L"\\/");
    return slash == std::wstring::npos ? L"." : s.substr(0, slash);
}

inline std::wstring data_dir() {
    wchar_t base[MAX_PATH] = {};
    std::wstring dir = pl6_env::GetW(L"LOCALAPPDATA", base, MAX_PATH) ? std::wstring(base) : exe_dir();
    dir += L"\\PL6";
    CreateDirectoryW(dir.c_str(), nullptr);
    dir += L"\\ngx";
    CreateDirectoryW(dir.c_str(), nullptr);
    return dir;
}

// pl6_dlss.dll and its entry points, loaded once (PROJECTL6_DLSS=1 only).
struct Bridge {
    HMODULE module = nullptr;
    Pl6DlssInstanceExtensionsFn instance_extensions = nullptr;
    Pl6DlssDeviceExtensionsFn device_extensions = nullptr;
    Pl6DlssInitFn init = nullptr;
    Pl6DlssQueryFn query = nullptr;
    Pl6DlssCreateFn create = nullptr;
    Pl6DlssEvaluateFn evaluate = nullptr;
    Pl6DlssReleaseFn release = nullptr;
    Pl6DlssShutdownFn shutdown = nullptr;
    bool loaded() const { return module && init && create && evaluate; }
};

inline Bridge& bridge() {
    static Bridge b = [] {
        Bridge out;
        if (!env_on("PROJECTL6_DLSS")) return out;
        wchar_t path[MAX_PATH] = {};
        std::wstring file = pl6_env::GetW(L"PROJECTL6_DLSS_BRIDGE", path, MAX_PATH) ? std::wstring(path)
                                                                                        : exe_dir() + L"\\pl6_dlss.dll";
        out.module = LoadLibraryW(file.c_str());
        if (!out.module) {
            std::fprintf(stderr, "[rt] dlss: PROJECTL6_DLSS=1 but %ls could not be loaded (error %lu): DLSS is off\n",
                         file.c_str(), GetLastError());
            return out;
        }
        const auto get = [&](const char* name) { return reinterpret_cast<void*>(GetProcAddress(out.module, name)); };
        const auto version = reinterpret_cast<Pl6DlssApiVersionFn>(get("pl6_dlss_api_version"));
        if (!version || version() != PROJECTL6_DLSS_API_VERSION) {
            std::fprintf(stderr, "[rt] dlss: %ls has interface version %u, this runtime wants %u: DLSS is off\n",
                         file.c_str(), version ? version() : 0u, PROJECTL6_DLSS_API_VERSION);
            out.module = nullptr;
            return out;
        }
        out.instance_extensions = reinterpret_cast<Pl6DlssInstanceExtensionsFn>(get("pl6_dlss_instance_extensions"));
        out.device_extensions = reinterpret_cast<Pl6DlssDeviceExtensionsFn>(get("pl6_dlss_device_extensions"));
        out.init = reinterpret_cast<Pl6DlssInitFn>(get("pl6_dlss_init"));
        out.query = reinterpret_cast<Pl6DlssQueryFn>(get("pl6_dlss_query"));
        out.create = reinterpret_cast<Pl6DlssCreateFn>(get("pl6_dlss_create"));
        out.evaluate = reinterpret_cast<Pl6DlssEvaluateFn>(get("pl6_dlss_evaluate"));
        out.release = reinterpret_cast<Pl6DlssReleaseFn>(get("pl6_dlss_release"));
        out.shutdown = reinterpret_cast<Pl6DlssShutdownFn>(get("pl6_dlss_shutdown"));
        std::fprintf(stderr, "[rt] dlss: %ls loaded (%s)\n", file.c_str(), out.loaded() ? "all entry points" : "INCOMPLETE");
        return out;
    }();
    return b;
}

// Adds each of `names` not in `list` to it; true if any is unavailable (`available` lists what the driver has).
inline void add_missing(std::vector<const char*>& list, std::uint32_t count, const char* const* names,
                        const std::vector<VkExtensionProperties>& available, const char* what) {
    for (std::uint32_t i = 0; i < count; ++i) {
        bool have = false, offered = available.empty();
        for (const char* e : list) have = have || std::strcmp(e, names[i]) == 0;
        for (const auto& a : available) offered = offered || std::strcmp(a.extensionName, names[i]) == 0;
        std::fprintf(stderr, "[rt] dlss: NGX wants %s extension %s: %s\n", what, names[i],
                     have ? "already on" : offered ? "added" : "NOT OFFERED by the driver (left out)");
        if (!have && offered) list.push_back(names[i]);
    }
}

}  // namespace dlss_detail

// PROJECTL6_DLSS=1: before vkCreateInstance, the instance extensions NGX needs are added to `list` (when the driver has them).
inline void dlss_instance_extensions(std::vector<const char*>& list, const std::vector<VkExtensionProperties>& available) {
    auto& b = dlss_detail::bridge();
    if (!b.loaded() || !b.instance_extensions) return;
    std::uint32_t count = 0;
    const char* const* names = nullptr;
    const std::wstring data = dlss_detail::data_dir();
    if (b.instance_extensions(data.c_str(), &dlss_detail::log_line, &count, &names) != PROJECTL6_DLSS_OK) return;
    dlss_detail::add_missing(list, count, names, available, "instance");
}

// PROJECTL6_DLSS=1: before vkCreateDevice.
inline void dlss_device_extensions(VkInstance instance, VkPhysicalDevice physical, PFN_vkGetInstanceProcAddr gipa,
                                   std::vector<const char*>& list, const std::vector<VkExtensionProperties>& available) {
    auto& b = dlss_detail::bridge();
    if (!b.loaded() || !b.device_extensions) return;
    std::uint32_t count = 0;
    const char* const* names = nullptr;
    if (b.device_extensions(instance, physical, gipa, &count, &names) != PROJECTL6_DLSS_OK) return;
    dlss_detail::add_missing(list, count, names, available, "device");
}

class DlssUpscaler {
public:
    using Allocate = std::function<VkDeviceMemory(const VkMemoryRequirements&)>;

    DlssUpscaler(PFN_vkGetDeviceProcAddr get, VkDevice device, Allocate allocate)
        : device_(device), allocate_(std::move(allocate)) {
        loaded_ = vk_.load(get, device);
    }

    ~DlssUpscaler() {
        if (!loaded_) return;
        vk_.vkDeviceWaitIdle(device_);
        auto& b = dlss_detail::bridge();
        for (void* f : features_) b.release(f);
        if (ready_ && b.shutdown) b.shutdown(device_);
        for (const auto& [key, view] : views_) vk_.vkDestroyImageView(device_, view, nullptr);
        release_scratch();
    }
    DlssUpscaler(const DlssUpscaler&) = delete;
    DlssUpscaler& operator=(const DlssUpscaler&) = delete;

    // NGX's init on the device; false (with the NGX codes in the log) when DLSS cannot run.
    bool init(VkInstance instance, VkPhysicalDevice physical, PFN_vkGetInstanceProcAddr gipa,
              PFN_vkGetDeviceProcAddr gdpa) {
        auto& b = dlss_detail::bridge();
        if (!loaded_ || !b.loaded()) return false;
        wchar_t path[MAX_PATH] = {};
        const std::wstring dll_dir =
            pl6_env::GetW(L"PROJECTL6_DLSS_PATH", path, MAX_PATH) ? std::wstring(path) : dlss_detail::exe_dir();
        const std::wstring data = dlss_detail::data_dir();
        const std::uint32_t r = b.init(instance, physical, device_, gipa, gdpa, data.c_str(), dll_dir.c_str());
        ready_ = r == PROJECTL6_DLSS_OK;
        std::fprintf(stderr, "[rt] dlss: init 0x%08x: DLSS %s (nvngx_dlss.dll looked for in %ls)\n", r,
                     ready_ ? "ready" : "OFF", dll_dir.c_str());
        return ready_;
    }

    bool ready() const { return ready_; }

    // Views of the inputs and the scratch image of the output size; false when one cannot be made.
    bool prepare(DlssJob& job) {
        if (!ready_) return false;
        std::lock_guard lock(mutex_);
        for (DlssJob::Image* i : {&job.color, &job.depth, &job.motion}) {
            i->view = view(i->image, i->format, i->aspect);
            if (!i->view) return false;
        }
        if (!ensure_scratch(job.output_width, job.output_height)) return false;
        job.scratch = scratch_;
        job.scratch_view = scratch_view_;
        return true;
    }

    // Records the evaluation into the scratch image (left in GENERAL, its writes made visible to compute reads). The
    // inputs are in GENERAL (the caller's barriers). False: nothing usable was written (the caller falls back).
    bool run(VkCommandBuffer command_buffer, const DlssJob& job) {
        auto& b = dlss_detail::bridge();
        std::lock_guard lock(mutex_);
        const auto key = std::make_tuple(job.render_width, job.render_height, job.output_width, job.output_height,
                                         job.flags);
        if (!feature_ || key != feature_key_) {
            if (feature_) features_.push_back(feature_);  // released at the end (it may still be in flight)
            feature_ = nullptr;
            Pl6DlssCreate create{job.render_width, job.render_height, job.output_width, job.output_height,
                                 quality(job), job.flags};
            if (b.query) {
                std::int32_t available = 0;
                std::uint32_t ow = 0, oh = 0, nw = 0, nh = 0, xw = 0, xh = 0;
                b.query(&create, &available, &ow, &oh, &nw, &nh, &xw, &xh);
                if (ow && (job.render_width < nw || job.render_height < nh || job.render_width > xw ||
                           job.render_height > xh))
                    std::fprintf(stderr, "[rt] dlss: render size %ux%u is outside DLSS's range %ux%u..%ux%u for "
                                 "quality %d (evaluate may fail)\n", job.render_width, job.render_height, nw, nh, xw,
                                 xh, create.quality);
            }
            void* feature = nullptr;
            const std::uint32_t r = b.create(device_, command_buffer, &create, &feature);
            if (r != PROJECTL6_DLSS_OK || !feature) {
                if (create_failures_++ < 4)
                    std::fprintf(stderr, "[rt] dlss: feature creation failed 0x%08x: the stand-in runs instead\n", r);
                return false;
            }
            feature_ = feature;
            feature_key_ = key;
            fresh_ = true;
        }
        VkImageMemoryBarrier to_write{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        to_write.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        to_write.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        to_write.oldLayout = scratch_layout_;
        to_write.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        to_write.srcQueueFamilyIndex = to_write.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_write.image = scratch_;
        to_write.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vk_.vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &to_write);
        scratch_layout_ = VK_IMAGE_LAYOUT_GENERAL;
        const auto image = [](const DlssJob::Image& i) {
            return Pl6DlssImage{i.image, i.view, i.format, i.aspect, i.width, i.height};
        };
        Pl6DlssEvaluate e{};
        e.color = image(job.color);
        e.depth = image(job.depth);
        e.motion = image(job.motion);
        e.output = Pl6DlssImage{scratch_, scratch_view_, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
                                job.output_width, job.output_height};
        e.jitter_x = job.jitter[0] * jitter_sign(0);
        e.jitter_y = job.jitter[1] * jitter_sign(1);
        e.mv_scale_x = job.mv_scale[0];
        e.mv_scale_y = job.mv_scale[1];
        e.render_width = job.render_width;
        e.render_height = job.render_height;
        e.reset = (job.reset || fresh_) ? 1 : 0;
        e.pre_exposure = job.pre_exposure > 0 ? job.pre_exposure : 1.0f;
        e.frame_time_ms = job.frame_time_ms;
        const std::uint32_t r = b.evaluate(command_buffer, feature_, &e);
        fresh_ = false;
        if (r != PROJECTL6_DLSS_OK) {
            if (evaluate_failures_++ < 4)
                std::fprintf(stderr, "[rt] dlss: evaluate failed 0x%08x: the stand-in runs instead\n", r);
            return false;
        }
        VkMemoryBarrier written{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        written.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        written.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vk_.vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &written, 0, nullptr, 0, nullptr);
        evaluations_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // `image`'s resource is going: its views go to `defer`.
    template<typename Defer>
    void forget(VkImage image, Defer&& defer) {
        std::lock_guard lock(mutex_);
        for (auto it = views_.begin(); it != views_.end();) {
            if (std::get<0>(it->first) != image) {
                ++it;
                continue;
            }
            defer(it->second);
            it = views_.erase(it);
        }
    }

    std::uint64_t evaluations() const { return evaluations_.load(std::memory_order_relaxed); }

private:
    static std::int32_t quality(const DlssJob& job) {
        if (char v[8] = {}; pl6_env::GetA("PROJECTL6_DLSS_QUALITY", v, sizeof v) && v[0]) return std::atoi(v);
        const double ratio = job.render_width ? double(job.output_width) / job.render_width : 1.0;
        if (ratio >= 2.9) return 3;   // UltraPerformance (3.0x)
        if (ratio >= 1.95) return 0;  // MaxPerf / Performance (2.0x)
        if (ratio >= 1.65) return 1;  // Balanced (1.72x)
        if (ratio >= 1.2) return 2;   // MaxQuality / Quality (1.5x): 1280x720 -> 1920x1080
        return 5;                     // DLAA (1.0x)
    }

    // PROJECTL6_DLSS_JITTER_SIGN="sx,sy" (default "1,1"): the FidelityFX jitter times these, for DLSS.
    static float jitter_sign(int axis) {
        static const std::pair<float, float> signs = [] {
            char v[32] = {};
            float x = 1, y = 1;
            if (pl6_env::GetA("PROJECTL6_DLSS_JITTER_SIGN", v, sizeof v)) sscanf_s(v, "%f,%f", &x, &y);
            return std::make_pair(x, y);
        }();
        return axis ? signs.second : signs.first;
    }

    VkImageView view(VkImage image, VkFormat format, VkImageAspectFlags aspect) {
        if (!image) return VK_NULL_HANDLE;
        const auto key = std::make_tuple(image, format, aspect);
        if (const auto it = views_.find(key); it != views_.end()) return it->second;
        VkImageViewUsageCreateInfo usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        usage.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, &usage};
        info.image = image;
        info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        info.format = format;
        info.subresourceRange = {aspect, 0, 1, 0, 1};
        VkImageView out = VK_NULL_HANDLE;
        if (vk_.vkCreateImageView(device_, &info, nullptr, &out) != VK_SUCCESS) return VK_NULL_HANDLE;
        views_.emplace(key, out);
        return out;
    }

    bool ensure_scratch(std::uint32_t width, std::uint32_t height) {
        if (scratch_ && scratch_width_ == width && scratch_height_ == height) return true;
        if (scratch_) {  // a size change: rare (a resolution change); the old one may still be in flight
            vk_.vkDeviceWaitIdle(device_);
            release_scratch();
        }
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        info.extent = {width, height, 1};
        info.mipLevels = 1;
        info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vk_.vkCreateImage(device_, &info, nullptr, &scratch_) != VK_SUCCESS) return false;
        VkMemoryRequirements requirements{};
        vk_.vkGetImageMemoryRequirements(device_, scratch_, &requirements);
        scratch_memory_ = allocate_ ? allocate_(requirements) : VK_NULL_HANDLE;
        if (!scratch_memory_ || vk_.vkBindImageMemory(device_, scratch_, scratch_memory_, 0) != VK_SUCCESS) {
            release_scratch();
            return false;
        }
        VkImageViewCreateInfo view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view_info.image = scratch_;
        view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view_info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vk_.vkCreateImageView(device_, &view_info, nullptr, &scratch_view_) != VK_SUCCESS) {
            release_scratch();
            return false;
        }
        scratch_width_ = width;
        scratch_height_ = height;
        scratch_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
        std::fprintf(stderr, "[rt] dlss: scratch RGBA16F %ux%u (%.1f MiB)\n", width, height,
                     double(requirements.size) / (1 << 20));
        return true;
    }

    void release_scratch() {
        if (scratch_view_) vk_.vkDestroyImageView(device_, scratch_view_, nullptr);
        if (scratch_) vk_.vkDestroyImage(device_, scratch_, nullptr);
        if (scratch_memory_) vk_.vkFreeMemory(device_, scratch_memory_, nullptr);
        scratch_view_ = VK_NULL_HANDLE;
        scratch_ = VK_NULL_HANDLE;
        scratch_memory_ = VK_NULL_HANDLE;
        scratch_width_ = scratch_height_ = 0;
    }

    struct Functions {
#define PROJECTL6_DLSS_FUNCTIONS(X)                                                                              \
    X(vkCreateImage) X(vkDestroyImage) X(vkGetImageMemoryRequirements) X(vkBindImageMemory) X(vkFreeMemory)    \
    X(vkCreateImageView) X(vkDestroyImageView) X(vkCmdPipelineBarrier) X(vkDeviceWaitIdle)
#define PROJECTL6_DLSS_MEMBER(name) PFN_##name name = nullptr;
        PROJECTL6_DLSS_FUNCTIONS(PROJECTL6_DLSS_MEMBER)
#undef PROJECTL6_DLSS_MEMBER
        bool load(PFN_vkGetDeviceProcAddr get, VkDevice device) {
            bool all = true;
#define PROJECTL6_DLSS_LOAD(name)                              \
    name = reinterpret_cast<PFN_##name>(get(device, #name)); \
    all = all && name != nullptr;
            PROJECTL6_DLSS_FUNCTIONS(PROJECTL6_DLSS_LOAD)
#undef PROJECTL6_DLSS_LOAD
            return all;
        }
    };
#undef PROJECTL6_DLSS_FUNCTIONS

    VkDevice device_;
    Allocate allocate_;
    Functions vk_;
    bool loaded_ = false;
    bool ready_ = false;
    std::mutex mutex_;
    std::map<std::tuple<VkImage, VkFormat, VkImageAspectFlags>, VkImageView> views_;
    VkImage scratch_ = VK_NULL_HANDLE;
    VkDeviceMemory scratch_memory_ = VK_NULL_HANDLE;
    VkImageView scratch_view_ = VK_NULL_HANDLE;
    VkImageLayout scratch_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
    std::uint32_t scratch_width_ = 0, scratch_height_ = 0;
    void* feature_ = nullptr;
    std::tuple<std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::int32_t> feature_key_{};
    std::vector<void*> features_;  // replaced features, released at the end
    bool fresh_ = false;           // a new feature: its first evaluation resets the history
    unsigned create_failures_ = 0, evaluate_failures_ = 0;
    std::atomic<std::uint64_t> evaluations_{0};
};

}  // namespace pl6
