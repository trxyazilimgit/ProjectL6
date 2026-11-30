#pragma once
// VK_EXT_graphics_pipeline_library (GPL): a graphics pipeline made from four separately compiled parts instead of
// one monolithic compile (docs/d3d12_vulkan.md, "Pipelines"). The four parts are
//   vertex input interface   vertex bindings and attributes, input assembly
//   pre-rasterization        the VS or MS (and a GS), the layout, viewport and rasterization state
//   fragment shader          the PS, the layout, depth/stencil and multisample state
//   fragment output          the colour blend state, the attachment formats, multisample state
// Each part is created from the same VkGraphicsPipelineCreateInfo the monolithic pipeline would be made from: only
// that part's shader stages, dynamic states and (for the fragment shader part) no colour formats are passed, so a
// part is the same object whatever the other parts are, and the pipeline cache finds it again. The linked pipeline
// is made without VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT: the driver copies the parts' code together,
// it compiles nothing.
//
// Linked pipelines hold the same state as the monolithic one: every state pointer the monolithic pipeline reads is
// read by exactly one part (multisample state by the fragment shader and fragment output parts both, identically).
#include <vulkan/vulkan.h>

#include <chrono>
#include <cstdint>
#include <vector>

namespace pl6::gpl {

constexpr VkGraphicsPipelineLibraryFlagsEXT kVertexInput = VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT;
constexpr VkGraphicsPipelineLibraryFlagsEXT kPreRaster = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT;
constexpr VkGraphicsPipelineLibraryFlagsEXT kFragment = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;
constexpr VkGraphicsPipelineLibraryFlagsEXT kOutput = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;
constexpr VkGraphicsPipelineLibraryFlagsEXT kAllParts = kVertexInput | kPreRaster | kFragment | kOutput;

// The part a dynamic state belongs to (the spec's grouping of state into the four library parts); 0: unknown, which
// keeps the pipeline monolithic.
inline VkGraphicsPipelineLibraryFlagsEXT dynamic_state_part(VkDynamicState d) {
    switch (d) {
    case VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY:
    case VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE:
    case VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE:
    case VK_DYNAMIC_STATE_VERTEX_INPUT_EXT: return kVertexInput;
    case VK_DYNAMIC_STATE_VIEWPORT:
    case VK_DYNAMIC_STATE_SCISSOR:
    case VK_DYNAMIC_STATE_LINE_WIDTH:
    case VK_DYNAMIC_STATE_DEPTH_BIAS:
    case VK_DYNAMIC_STATE_CULL_MODE:
    case VK_DYNAMIC_STATE_FRONT_FACE:
    case VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT:
    case VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT:
    case VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE:
    case VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE:
    case VK_DYNAMIC_STATE_POLYGON_MODE_EXT:
    case VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT:
    case VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT:
    case VK_DYNAMIC_STATE_EXTRA_PRIMITIVE_OVERESTIMATION_SIZE_EXT:
    case VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT: return kPreRaster;
    case VK_DYNAMIC_STATE_DEPTH_BOUNDS:
    case VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK:
    case VK_DYNAMIC_STATE_STENCIL_WRITE_MASK:
    case VK_DYNAMIC_STATE_STENCIL_REFERENCE:
    case VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE:
    case VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE:
    case VK_DYNAMIC_STATE_DEPTH_COMPARE_OP:
    case VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE:
    case VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE:
    case VK_DYNAMIC_STATE_STENCIL_OP: return kFragment;
    case VK_DYNAMIC_STATE_BLEND_CONSTANTS:
    case VK_DYNAMIC_STATE_LOGIC_OP_EXT:
    case VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT:
    case VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT:
    case VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT:
    case VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT:
    case VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT:
    case VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT: return kOutput;
    case VK_DYNAMIC_STATE_SAMPLE_MASK_EXT:
    case VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT: return kFragment | kOutput;
    default: return 0;
    }
}

// The stages a part holds.
inline bool stage_in_part(VkShaderStageFlagBits stage, VkGraphicsPipelineLibraryFlagsEXT part) {
    if (stage == VK_SHADER_STAGE_FRAGMENT_BIT) return (part & kFragment) != 0;
    return (part & kPreRaster) != 0;  // vertex, tessellation, geometry, task, mesh
}

// Whether `full` can be split into the four parts: every dynamic state it names has a known part, and it uses
// dynamic rendering (no render pass).
inline bool splittable(const VkGraphicsPipelineCreateInfo& full) {
    if (full.renderPass != VK_NULL_HANDLE) return false;
    if (full.flags & (VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | VK_PIPELINE_CREATE_DERIVATIVE_BIT)) return false;
    // PartInfo copies the rendering info only: anything else chained would be lost.
    for (const VkBaseInStructure* next = static_cast<const VkBaseInStructure*>(full.pNext); next; next = next->pNext)
        if (next->sType != VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) return false;
    // Without rasterization there is no fragment part to make.
    if (!full.pRasterizationState || full.pRasterizationState->rasterizerDiscardEnable) return false;
    if (full.pDynamicState)
        for (std::uint32_t i = 0; i < full.pDynamicState->dynamicStateCount; ++i)
            if (!dynamic_state_part(full.pDynamicState->pDynamicStates[i])) return false;
    return true;
}

// A part's create info, made from the monolithic one. The structures it points at live in this object, so it must
// outlive the vkCreateGraphicsPipelines call it is passed to.
class PartInfo {
public:
    // `extra_flags`: added to the part's flags (VK_PIPELINE_CREATE_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT for a
    // later optimized link, VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT for a cache-only lookup).
    PartInfo(const VkGraphicsPipelineCreateInfo& full, VkGraphicsPipelineLibraryFlagsEXT part,
             VkPipelineCreateFlags extra_flags = 0)
        : info_(full) {
        library_.flags = part;
        info_.flags = (full.flags & ~VkPipelineCreateFlags(VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR)) |
                      VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | extra_flags;
        // The rendering info: the fragment shader part sees the view mask and the depth/stencil formats (whether
        // pDepthStencilState is read), not the colour formats, so a PS's part is one object for every target set.
        const VkBaseInStructure* next = static_cast<const VkBaseInStructure*>(full.pNext);
        for (; next; next = next->pNext)
            if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
                rendering_ = *reinterpret_cast<const VkPipelineRenderingCreateInfo*>(next);
                has_rendering_ = true;
            }
        // pNext: the library info, then the rendering info (a copy) - the runtime's chains hold nothing else.
        library_.pNext = nullptr;
        if (has_rendering_) {
            rendering_.pNext = nullptr;
            if (!(part & kOutput)) {
                rendering_.colorAttachmentCount = 0;
                rendering_.pColorAttachmentFormats = nullptr;
            }
            if (!(part & (kFragment | kOutput))) {
                rendering_.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
                rendering_.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;
            }
            library_.pNext = &rendering_;
        }
        info_.pNext = &library_;
        for (std::uint32_t i = 0; i < full.stageCount; ++i)
            if (stage_in_part(full.pStages[i].stage, part)) stages_.push_back(full.pStages[i]);
        info_.stageCount = std::uint32_t(stages_.size());
        info_.pStages = stages_.empty() ? nullptr : stages_.data();
        if (full.pDynamicState) {
            dynamic_ = *full.pDynamicState;
            for (std::uint32_t i = 0; i < full.pDynamicState->dynamicStateCount; ++i)
                if (dynamic_state_part(full.pDynamicState->pDynamicStates[i]) & part)
                    states_.push_back(full.pDynamicState->pDynamicStates[i]);
            dynamic_.dynamicStateCount = std::uint32_t(states_.size());
            dynamic_.pDynamicStates = states_.empty() ? nullptr : states_.data();
            info_.pDynamicState = states_.empty() ? nullptr : &dynamic_;
        }
        // State the part does not hold: left out, so it cannot change the part's cache key.
        if (!(part & kVertexInput)) {
            info_.pVertexInputState = nullptr;
            info_.pInputAssemblyState = nullptr;
        }
        if (!(part & kPreRaster)) {
            info_.pViewportState = nullptr;
            info_.pRasterizationState = nullptr;
            info_.pTessellationState = nullptr;
        }
        if (!(part & kFragment)) info_.pDepthStencilState = nullptr;
        if (!(part & (kFragment | kOutput))) info_.pMultisampleState = nullptr;
        if (!(part & kOutput)) info_.pColorBlendState = nullptr;
        if (!(part & (kPreRaster | kFragment))) info_.layout = VK_NULL_HANDLE;
        info_.basePipelineHandle = VK_NULL_HANDLE;
        info_.basePipelineIndex = -1;
    }
    PartInfo(const PartInfo&) = delete;
    PartInfo& operator=(const PartInfo&) = delete;

    const VkGraphicsPipelineCreateInfo& info() const { return info_; }

private:
    VkGraphicsPipelineCreateInfo info_;
    VkGraphicsPipelineLibraryCreateInfoEXT library_{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT};
    VkPipelineRenderingCreateInfo rendering_{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    bool has_rendering_ = false;
    std::vector<VkPipelineShaderStageCreateInfo> stages_;
    VkPipelineDynamicStateCreateInfo dynamic_{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    std::vector<VkDynamicState> states_;
};

// The create info that links `libraries` (one of each part) into a pipeline. `optimize`: with link-time
// optimization (the parts must have been made with VK_PIPELINE_CREATE_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT).
class LinkInfo {
public:
    LinkInfo(const VkPipeline* libraries, std::uint32_t count, VkPipelineLayout layout, bool optimize,
             VkPipelineCreateFlags extra_flags = 0) {
        libs_.libraryCount = count;
        libs_.pLibraries = libraries;
        info_.pNext = &libs_;
        info_.flags = extra_flags | (optimize ? VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT : 0);
        info_.layout = layout;
        info_.basePipelineIndex = -1;
    }
    LinkInfo(const LinkInfo&) = delete;
    LinkInfo& operator=(const LinkInfo&) = delete;
    const VkGraphicsPipelineCreateInfo& info() const { return info_; }

private:
    VkPipelineLibraryCreateInfoKHR libs_{VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR};
    VkGraphicsPipelineCreateInfo info_{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
};

// Whether `full` has a mesh stage: then it has no vertex input part.
inline bool has_mesh_stage(const VkGraphicsPipelineCreateInfo& full) {
    for (std::uint32_t i = 0; i < full.stageCount; ++i)
        if (full.pStages[i].stage == VK_SHADER_STAGE_MESH_BIT_EXT || full.pStages[i].stage == VK_SHADER_STAGE_TASK_BIT_EXT)
            return true;
    return false;
}

// `full` made as its parts (through `part_cache`, where the parts are found again) and linked without link-time
// optimization (no cache: linking compiles nothing). The parts are destroyed again: the linked pipeline keeps what
// it needs of them (measured on NVIDIA 621: destroying them frees no device memory), and the same part asked for
// again comes back from the cache at once. Returns the first failure, with nothing left made.
struct Calls {
    PFN_vkCreateGraphicsPipelines create = nullptr;
    PFN_vkDestroyPipeline destroy = nullptr;
};
struct LinkTimes {
    double parts_ms = 0, link_ms = 0;
};
inline VkResult create_linked(const Calls& vk, VkDevice device, VkPipelineCache part_cache,
                       const VkGraphicsPipelineCreateInfo& full, VkPipeline& out, LinkTimes* times = nullptr) {
    out = VK_NULL_HANDLE;
    const VkGraphicsPipelineLibraryFlagsEXT order[4] = {kVertexInput, kPreRaster, kFragment, kOutput};
    const bool mesh = has_mesh_stage(full);
    VkPipeline parts[4] = {};
    std::uint32_t made = 0;
    VkResult result = VK_SUCCESS;
    const auto t0 = std::chrono::steady_clock::now();
    for (const VkGraphicsPipelineLibraryFlagsEXT part : order) {
        if (mesh && part == kVertexInput) continue;
        const PartInfo info(full, part);
        VkPipeline p = VK_NULL_HANDLE;
        result = vk.create(device, part_cache, 1, &info.info(), nullptr, &p);
        if (result != VK_SUCCESS) break;
        parts[made++] = p;
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (result == VK_SUCCESS) {
        const LinkInfo link(parts, made, full.layout, false, full.flags & ~VkPipelineCreateFlags(
                                                                 VK_PIPELINE_CREATE_LIBRARY_BIT_KHR));
        result = vk.create(device, VK_NULL_HANDLE, 1, &link.info(), nullptr, &out);
        if (result != VK_SUCCESS) out = VK_NULL_HANDLE;
    }
    if (times) {
        times->parts_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        times->link_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    }
    for (std::uint32_t i = 0; i < made; ++i) vk.destroy(device, parts[i], nullptr);
    return result;
}

}  // namespace pl6::gpl
