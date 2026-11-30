// PROJECTL6_UPSCALE_STANDIN: the compute pass that stands in for the title's FidelityFX upscale (ffx_hook.h). It reads the
// colour input's render rectangle and writes the output target's rectangle, stretched bilinearly with a half-texel
// inset and packed as RGB9E5 into the R32_UINT image that holds the title's R9G9B9E5 target (upscale_blit.comp).
// No history and no other input. The replay moves both images to GENERAL around the dispatch (vulkan_replay.h).
//
// Views and descriptor sets: the pass makes its own 2D views of mip 0, layer 0 (the context's views are 2D arrays and
// may be limited to attachment usage), a sampled one of the colour input and a storage one of the output, and one set
// per (colour image, output image) pair, written once when the pair is first seen. When either image's resource goes
// (forget(), from remove_resource) its views are handed to the context's deferred destroys and the set goes on a free
// list for a later pair: D3D12 has the title keep a resource alive until the GPU is done with it, so no submission
// still uses the set. At most kMaxSets pairs at once; beyond that a pair is refused (the replay skips the stand-in and
// says so). Thread safe (its own mutex; never held while calling out, except `defer` in forget()).
#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#include "shaders/upscale_blit_spv.h"

namespace pl6 {

class UpscaleBlitter {
public:
    static constexpr std::uint32_t kMaxSets = 32;

    UpscaleBlitter(PFN_vkGetDeviceProcAddr get, VkDevice device) : device_(device) { loaded_ = vk_.load(get, device); }

    ~UpscaleBlitter() {
        if (!loaded_) return;
        for (const auto& [key, entry] : pairs_) {
            vk_.vkDestroyImageView(device_, entry.src_view, nullptr);
            vk_.vkDestroyImageView(device_, entry.dst_view, nullptr);
        }
        if (pipeline_) vk_.vkDestroyPipeline(device_, pipeline_, nullptr);
        if (pipeline_layout_) vk_.vkDestroyPipelineLayout(device_, pipeline_layout_, nullptr);
        if (pool_) vk_.vkDestroyDescriptorPool(device_, pool_, nullptr);  // frees its sets
        if (set_layout_) vk_.vkDestroyDescriptorSetLayout(device_, set_layout_, nullptr);
    }
    UpscaleBlitter(const UpscaleBlitter&) = delete;
    UpscaleBlitter& operator=(const UpscaleBlitter&) = delete;

    bool loaded() const { return loaded_; }

    // The set for this pair (made and written the first time): `src` is read through a `src_format` view, `dst`
    // written through an R32_UINT one. Null when the pipeline, a view or the set cannot be made, or kMaxSets pairs are
    // live.
    VkDescriptorSet set_for(VkImage src, VkFormat src_format, VkImage dst) {
        if (!src || !dst || src == dst) return VK_NULL_HANDLE;
        std::lock_guard lock(mutex_);
        if (!ready()) return VK_NULL_HANDLE;
        const auto key = std::make_pair(src, dst);
        if (const auto it = pairs_.find(key); it != pairs_.end()) return it->second.set;
        VkDescriptorSet set = VK_NULL_HANDLE;
        if (!free_.empty()) {
            set = free_.back();
        } else {
            if (allocated_ >= kMaxSets) return VK_NULL_HANDLE;
            VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            allocate.descriptorPool = pool_;
            allocate.descriptorSetCount = 1;
            allocate.pSetLayouts = &set_layout_;
            if (vk_.vkAllocateDescriptorSets(device_, &allocate, &set) != VK_SUCCESS) return VK_NULL_HANDLE;
            ++allocated_;
            free_.push_back(set);
        }
        const VkImageView colour = make_view(src, src_format, VK_IMAGE_USAGE_SAMPLED_BIT);
        const VkImageView output = colour ? make_view(dst, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT) : VK_NULL_HANDLE;
        if (!output) {
            if (colour) vk_.vkDestroyImageView(device_, colour, nullptr);
            return VK_NULL_HANDLE;
        }
        free_.pop_back();
        const VkDescriptorImageInfo images[2] = {{VK_NULL_HANDLE, colour, VK_IMAGE_LAYOUT_GENERAL},
                                                 {VK_NULL_HANDLE, output, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet writes[2]{};
        for (std::uint32_t i = 0; i < 2; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[i].pImageInfo = &images[i];
        }
        vk_.vkUpdateDescriptorSets(device_, 2, writes, 0, nullptr);
        pairs_.emplace(key, Pair{colour, output, set});
        return set;
    }

    // `image`'s resource is going: the views of every pair it is in go to `defer` (the context's deferred destroys),
    // their sets to the free list.
    template<typename Defer>
    void forget(VkImage image, Defer&& defer) {
        std::lock_guard lock(mutex_);
        for (auto it = pairs_.begin(); it != pairs_.end();) {
            if (it->first.first != image && it->first.second != image) {
                ++it;
                continue;
            }
            defer(it->second.src_view);
            defer(it->second.dst_view);
            free_.push_back(it->second.set);
            it = pairs_.erase(it);
        }
    }

    // Records the dispatch; both images are in GENERAL (the caller's barriers).
    void run(VkCommandBuffer command_buffer, VkDescriptorSet set, std::uint32_t src_w, std::uint32_t src_h,
             std::uint32_t dst_w, std::uint32_t dst_h) const {
        const std::uint32_t push[4] = {src_w, src_h, dst_w, dst_h};
        vk_.vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        vk_.vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_, 0, 1, &set, 0,
                                    nullptr);
        vk_.vkCmdPushConstants(command_buffer, pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
        vk_.vkCmdDispatch(command_buffer, (dst_w + 7) / 8, (dst_h + 7) / 8, 1);
    }

private:
    struct Pair {
        VkImageView src_view, dst_view;
        VkDescriptorSet set;
    };

    VkImageView make_view(VkImage image, VkFormat format, VkImageUsageFlags usage) const {
        VkImageViewUsageCreateInfo usage_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        usage_info.usage = usage;
        VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, &usage_info};
        info.image = image;
        info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        info.format = format;
        info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView view = VK_NULL_HANDLE;
        return vk_.vkCreateImageView(device_, &info, nullptr, &view) == VK_SUCCESS ? view : VK_NULL_HANDLE;
    }

    bool ready() {
        if (state_ != 0) return state_ == 1;
        state_ = 2;
        if (!loaded_) return false;
        VkDescriptorSetLayoutBinding bindings[2]{};
        for (std::uint32_t i = 0; i < 2; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        set_info.bindingCount = 2;
        set_info.pBindings = bindings;
        if (vk_.vkCreateDescriptorSetLayout(device_, &set_info, nullptr, &set_layout_) != VK_SUCCESS) return false;
        const VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxSets},
                                               {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxSets}};
        VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool_info.maxSets = kMaxSets;
        pool_info.poolSizeCount = 2;
        pool_info.pPoolSizes = sizes;
        if (vk_.vkCreateDescriptorPool(device_, &pool_info, nullptr, &pool_) != VK_SUCCESS) return false;
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
        VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout_info.setLayoutCount = 1;
        layout_info.pSetLayouts = &set_layout_;
        layout_info.pushConstantRangeCount = 1;
        layout_info.pPushConstantRanges = &push;
        if (vk_.vkCreatePipelineLayout(device_, &layout_info, nullptr, &pipeline_layout_) != VK_SUCCESS) return false;
        VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module_info.codeSize = sizeof(upscale_blit_spirv);
        module_info.pCode = upscale_blit_spirv;
        VkShaderModule module = VK_NULL_HANDLE;
        if (vk_.vkCreateShaderModule(device_, &module_info, nullptr, &module) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline_info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                               VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr};
        pipeline_info.layout = pipeline_layout_;
        const VkResult made = vk_.vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline_);
        vk_.vkDestroyShaderModule(device_, module, nullptr);
        if (made != VK_SUCCESS) return false;
        state_ = 1;
        return true;
    }

    struct Functions {
#define PROJECTL6_UPSCALE_FUNCTIONS(X)                                                                           \
    X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreateDescriptorSetLayout)                            \
    X(vkDestroyDescriptorSetLayout) X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout)                       \
    X(vkCreateComputePipelines) X(vkDestroyPipeline) X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool)      \
    X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets)      \
    X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCreateImageView) X(vkDestroyImageView)
#define PROJECTL6_UPSCALE_MEMBER(name) PFN_##name name = nullptr;
        PROJECTL6_UPSCALE_FUNCTIONS(PROJECTL6_UPSCALE_MEMBER)
#undef PROJECTL6_UPSCALE_MEMBER
        bool load(PFN_vkGetDeviceProcAddr get, VkDevice device) {
            bool all = true;
#define PROJECTL6_UPSCALE_LOAD(name)                           \
    name = reinterpret_cast<PFN_##name>(get(device, #name)); \
    all = all && name != nullptr;
            PROJECTL6_UPSCALE_FUNCTIONS(PROJECTL6_UPSCALE_LOAD)
#undef PROJECTL6_UPSCALE_LOAD
            return all;
        }
    };
#undef PROJECTL6_UPSCALE_FUNCTIONS

    VkDevice device_;
    Functions vk_;
    bool loaded_ = false;
    int state_ = 0;  // 0 untried, 1 ready, 2 failed
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    std::mutex mutex_;
    std::uint32_t allocated_ = 0;
    std::vector<VkDescriptorSet> free_;
    std::map<std::pair<VkImage, VkImage>, Pair> pairs_;
};

}  // namespace pl6
