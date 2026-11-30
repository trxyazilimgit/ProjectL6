// Pipeline keys, the PSO journal and the pipeline-cache header check.
//
// A pipeline key is the canonical byte form of a VkComputePipelineCreateInfo or VkGraphicsPipelineCreateInfo as the
// D3D12 layer builds them: every state that reaches the driver, with each shader module named by the 64-bit hash
// and word count of its SPIR-V, and the pipeline layout by its push-constant range and whether it holds the
// bindless set 0. capture_*() writes a key from the create info; Materialized rebuilds a create info from a key (the
// warm-up), so capture(materialize(key)) == key. A create info with a structure the key does not model is not
// captured (nullopt): such a pipeline is simply not journaled.
//
// The journal (pso_journal.bin) is append-only: a header, then records of {tag, type, size, payload hash, payload}.
// Module records carry a shader's name and, when its words are not the shader library's file unchanged, the words;
// pipeline records carry a key. A torn or corrupt tail (a crash while appending) ends the read there and the next
// writer truncates it. Records are deduplicated by hash.
//
// Pure: Vulkan headers and the standard library only, so the tests run without a device.
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace pl6::pso_journal {

// ---- hashing --------------------------------------------------------------------------------------------------
// 64-bit, 8 bytes per step (MurmurHash64A's mixing). Not cryptographic: it names modules and keys within one
// user's journal, where a collision costs a wrong warm-up hit only if two different states hash alike.
inline std::uint64_t hash64(const void* data, std::size_t bytes, std::uint64_t seed = 0x4c454f4e494441ull) {
    constexpr std::uint64_t m = 0xc6a4a7935bd1e995ull;
    constexpr int r = 47;
    std::uint64_t h = seed ^ (bytes * m);
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::size_t n = bytes / 8;
    for (std::size_t i = 0; i < n; ++i, p += 8) {
        std::uint64_t k;
        std::memcpy(&k, p, 8);
        k *= m;
        k ^= k >> r;
        k *= m;
        h ^= k;
        h *= m;
    }
    std::uint64_t tail = 0;
    const std::size_t rest = bytes & 7;
    if (rest) {
        std::memcpy(&tail, p, rest);
        h ^= tail;
        h *= m;
    }
    h ^= h >> r;
    h *= m;
    h ^= h >> r;
    return h;
}

inline std::uint64_t hash_words(std::span<const std::uint32_t> words) { return hash64(words.data(), words.size_bytes()); }

// ---- VkPipelineCache header -----------------------------------------------------------------------------------
// True when `data` starts with a VkPipelineCacheHeaderVersionOne for this vendor, device and pipelineCacheUUID.
inline bool cache_header_matches(const void* data, std::size_t size, std::uint32_t vendor, std::uint32_t device,
                                 const std::uint8_t (&uuid)[VK_UUID_SIZE]) {
    static_assert(sizeof(VkPipelineCacheHeaderVersionOne) == 32);
    if (!data || size < sizeof(VkPipelineCacheHeaderVersionOne)) return false;
    VkPipelineCacheHeaderVersionOne header{};
    std::memcpy(&header, data, sizeof(header));  // little-endian, like the host
    return header.headerSize >= sizeof(header) && header.headerSize <= size &&
           header.headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE && header.vendorID == vendor &&
           header.deviceID == device && std::memcmp(header.pipelineCacheUUID, uuid, VK_UUID_SIZE) == 0;
}

// ---- keys -----------------------------------------------------------------------------------------------------
constexpr std::uint32_t kKeyVersion = 1;
enum class Kind : std::uint8_t { compute = 1, graphics = 2 };

// A stage's module: the hash and length of its SPIR-V.
struct ModuleRef {
    std::uint64_t hash = 0;
    std::uint32_t words = 0;
    bool operator<(const ModuleRef& o) const { return hash != o.hash ? hash < o.hash : words < o.words; }
    bool operator==(const ModuleRef& o) const { return hash == o.hash && words == o.words; }
};

// The pipeline layout as the layer makes them: one push-constant range, and set 0 (the bindless set) or no set.
struct LayoutKey {
    VkShaderStageFlags push_stages = 0;
    std::uint32_t push_offset = 0;
    std::uint32_t push_size = 0;
    bool bindless = false;
    bool operator<(const LayoutKey& o) const {
        return std::tie(push_stages, push_offset, push_size, bindless) <
               std::tie(o.push_stages, o.push_offset, o.push_size, o.bindless);
    }
};

struct Key {
    std::vector<std::uint8_t> bytes;
    std::uint64_t hash = 0;
    Kind kind = Kind::compute;
    std::vector<ModuleRef> modules;  // one per stage, in stage order
};

namespace detail {
class Writer {
public:
    void u8(std::uint8_t v) { out.push_back(v); }
    void u32(std::uint32_t v) { raw(&v, 4); }
    void u64(std::uint64_t v) { raw(&v, 8); }
    void f32(float v) { raw(&v, 4); }
    void raw(const void* p, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(p);
        out.insert(out.end(), b, b + n);
    }
    void str(const char* s) {
        const std::size_t n = s ? std::strlen(s) : 0;
        u32(std::uint32_t(n));
        raw(s, n);
    }
    std::vector<std::uint8_t> out;
};

class Reader {
public:
    explicit Reader(std::span<const std::uint8_t> in) : in_(in) {}
    bool ok() const { return ok_; }
    bool done() const { return ok_ && at_ == in_.size(); }
    std::uint8_t u8() {
        std::uint8_t v = 0;
        raw(&v, 1);
        return v;
    }
    std::uint32_t u32() {
        std::uint32_t v = 0;
        raw(&v, 4);
        return v;
    }
    std::uint64_t u64() {
        std::uint64_t v = 0;
        raw(&v, 8);
        return v;
    }
    float f32() {
        float v = 0;
        raw(&v, 4);
        return v;
    }
    void raw(void* p, std::size_t n) {
        if (!ok_ || in_.size() - at_ < n) {
            ok_ = false;
            std::memset(p, 0, n);
            return;
        }
        std::memcpy(p, in_.data() + at_, n);
        at_ += n;
    }
    std::string str() {
        const std::uint32_t n = u32();
        if (!ok_ || in_.size() - at_ < n || n > (1u << 20)) {
            ok_ = false;
            return {};
        }
        std::string s(reinterpret_cast<const char*>(in_.data() + at_), n);
        at_ += n;
        return s;
    }
    // A count of items of at least `item_bytes` each that fits in what is left (bounds every allocation).
    std::uint32_t count(std::size_t item_bytes) {
        const std::uint32_t n = u32();
        if (!ok_ || (item_bytes && std::uint64_t(n) * item_bytes > in_.size() - at_)) {
            ok_ = false;
            return 0;
        }
        return n;
    }
    void fail() { ok_ = false; }

private:
    std::span<const std::uint8_t> in_;
    std::size_t at_ = 0;
    bool ok_ = true;
};

inline const VkBaseInStructure* next(const void* p) { return static_cast<const VkBaseInStructure*>(p); }

inline void put_layout(Writer& w, const LayoutKey& l) {
    w.u32(l.push_stages);
    w.u32(l.push_offset);
    w.u32(l.push_size);
    w.u8(l.bindless ? 1 : 0);
}

inline LayoutKey get_layout(Reader& r) {
    LayoutKey l;
    l.push_stages = r.u32();
    l.push_offset = r.u32();
    l.push_size = r.u32();
    l.bindless = r.u8() != 0;
    return l;
}

// A shader stage: flags, stage, entry name, module, required subgroup size, specialization.
inline bool put_stage(Writer& w, const VkPipelineShaderStageCreateInfo& s, const ModuleRef& module) {
    if (s.sType != VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO) return false;
    std::uint32_t required = 0;
    for (const VkBaseInStructure* n = next(s.pNext); n; n = n->pNext) {
        if (n->sType != VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO || required)
            return false;
        required = reinterpret_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(n)->requiredSubgroupSize;
        if (!required) return false;
    }
    w.u32(s.flags);
    w.u32(s.stage);
    w.str(s.pName);
    w.u64(module.hash);
    w.u32(module.words);
    w.u32(required);
    const VkSpecializationInfo* spec = s.pSpecializationInfo;
    w.u8(spec ? 1 : 0);
    if (spec) {
        w.u32(spec->mapEntryCount);
        for (std::uint32_t i = 0; i < spec->mapEntryCount; ++i) {
            w.u32(spec->pMapEntries[i].constantID);
            w.u32(spec->pMapEntries[i].offset);
            w.u64(spec->pMapEntries[i].size);
        }
        w.u64(spec->dataSize);
        w.raw(spec->pData, spec->dataSize);
    }
    return true;
}
}  // namespace detail

inline Key finish_key(detail::Writer&& w, Kind kind, std::vector<ModuleRef> modules) {
    Key key;
    key.bytes = std::move(w.out);
    key.hash = hash64(key.bytes.data(), key.bytes.size());
    key.kind = kind;
    key.modules = std::move(modules);
    return key;
}

// The key of a compute pipeline; `module` names info.stage.module.
inline std::optional<Key> capture_compute(const VkComputePipelineCreateInfo& info, const ModuleRef& module,
                                          const LayoutKey& layout) {
    if (info.sType != VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO || info.pNext || info.basePipelineHandle)
        return std::nullopt;
    detail::Writer w;
    w.u32(kKeyVersion);
    w.u8(std::uint8_t(Kind::compute));
    w.u32(info.flags);
    detail::put_layout(w, layout);
    if (!detail::put_stage(w, info.stage, module)) return std::nullopt;
    return finish_key(std::move(w), Kind::compute, {module});
}

// The key of a graphics pipeline for dynamic rendering; `modules[i]` names info.pStages[i].module.
inline std::optional<Key> capture_graphics(const VkGraphicsPipelineCreateInfo& info, std::span<const ModuleRef> modules,
                                           const LayoutKey& layout) {
    using detail::next;
    if (info.sType != VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO || info.renderPass || info.basePipelineHandle ||
        info.pTessellationState || modules.size() != info.stageCount)
        return std::nullopt;
    detail::Writer w;
    w.u32(kKeyVersion);
    w.u8(std::uint8_t(Kind::graphics));
    w.u32(info.flags);
    detail::put_layout(w, layout);
    w.u32(info.stageCount);
    for (std::uint32_t i = 0; i < info.stageCount; ++i)
        if (!detail::put_stage(w, info.pStages[i], modules[i])) return std::nullopt;
    // Dynamic rendering (the only pNext on the create info).
    const VkPipelineRenderingCreateInfo* rendering = nullptr;
    for (const VkBaseInStructure* n = next(info.pNext); n; n = n->pNext) {
        if (n->sType != VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO || rendering) return std::nullopt;
        rendering = reinterpret_cast<const VkPipelineRenderingCreateInfo*>(n);
    }
    w.u8(rendering ? 1 : 0);
    if (rendering) {
        w.u32(rendering->viewMask);
        w.u32(rendering->colorAttachmentCount);
        for (std::uint32_t i = 0; i < rendering->colorAttachmentCount; ++i)
            w.u32(rendering->pColorAttachmentFormats[i]);
        w.u32(rendering->depthAttachmentFormat);
        w.u32(rendering->stencilAttachmentFormat);
    }
    // Vertex input, with the divisor state (EXT and KHR share the structure type value).
    const VkPipelineVertexInputStateCreateInfo* vi = info.pVertexInputState;
    w.u8(vi ? 1 : 0);
    if (vi) {
        const VkPipelineVertexInputDivisorStateCreateInfoEXT* divisors = nullptr;
        for (const VkBaseInStructure* n = next(vi->pNext); n; n = n->pNext) {
            if (n->sType != VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT || divisors)
                return std::nullopt;
            divisors = reinterpret_cast<const VkPipelineVertexInputDivisorStateCreateInfoEXT*>(n);
        }
        w.u32(vi->flags);
        w.u32(vi->vertexBindingDescriptionCount);
        for (std::uint32_t i = 0; i < vi->vertexBindingDescriptionCount; ++i) {
            const auto& b = vi->pVertexBindingDescriptions[i];
            w.u32(b.binding);
            w.u32(b.stride);
            w.u32(b.inputRate);
        }
        w.u32(vi->vertexAttributeDescriptionCount);
        for (std::uint32_t i = 0; i < vi->vertexAttributeDescriptionCount; ++i) {
            const auto& a = vi->pVertexAttributeDescriptions[i];
            w.u32(a.location);
            w.u32(a.binding);
            w.u32(a.format);
            w.u32(a.offset);
        }
        w.u32(divisors ? divisors->vertexBindingDivisorCount : 0);
        for (std::uint32_t i = 0; divisors && i < divisors->vertexBindingDivisorCount; ++i) {
            w.u32(divisors->pVertexBindingDivisors[i].binding);
            w.u32(divisors->pVertexBindingDivisors[i].divisor);
        }
    }
    const VkPipelineInputAssemblyStateCreateInfo* ia = info.pInputAssemblyState;
    w.u8(ia ? 1 : 0);
    if (ia) {
        if (ia->pNext) return std::nullopt;
        w.u32(ia->flags);
        w.u32(ia->topology);
        w.u32(ia->primitiveRestartEnable);
    }
    const VkPipelineViewportStateCreateInfo* vp = info.pViewportState;
    w.u8(vp ? 1 : 0);
    if (vp) {
        if (vp->pNext || vp->pViewports || vp->pScissors) return std::nullopt;  // dynamic viewports only
        w.u32(vp->flags);
        w.u32(vp->viewportCount);
        w.u32(vp->scissorCount);
    }
    const VkPipelineRasterizationStateCreateInfo* rs = info.pRasterizationState;
    w.u8(rs ? 1 : 0);
    if (rs) {
        const VkPipelineRasterizationConservativeStateCreateInfoEXT* conservative = nullptr;
        for (const VkBaseInStructure* n = next(rs->pNext); n; n = n->pNext) {
            if (n->sType != VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT || conservative)
                return std::nullopt;
            conservative = reinterpret_cast<const VkPipelineRasterizationConservativeStateCreateInfoEXT*>(n);
        }
        w.u32(rs->flags);
        w.u32(rs->depthClampEnable);
        w.u32(rs->rasterizerDiscardEnable);
        w.u32(rs->polygonMode);
        w.u32(rs->cullMode);
        w.u32(rs->frontFace);
        w.u32(rs->depthBiasEnable);
        w.f32(rs->depthBiasConstantFactor);
        w.f32(rs->depthBiasClamp);
        w.f32(rs->depthBiasSlopeFactor);
        w.f32(rs->lineWidth);
        w.u8(conservative ? 1 : 0);
        if (conservative) {
            w.u32(conservative->flags);
            w.u32(conservative->conservativeRasterizationMode);
            w.f32(conservative->extraPrimitiveOverestimationSize);
        }
    }
    const VkPipelineMultisampleStateCreateInfo* ms = info.pMultisampleState;
    w.u8(ms ? 1 : 0);
    if (ms) {
        if (ms->pNext) return std::nullopt;
        w.u32(ms->flags);
        w.u32(ms->rasterizationSamples);
        w.u32(ms->sampleShadingEnable);
        w.f32(ms->minSampleShading);
        const std::uint32_t mask_words = (std::uint32_t(ms->rasterizationSamples) + 31) / 32;
        w.u8(ms->pSampleMask ? 1 : 0);
        for (std::uint32_t i = 0; ms->pSampleMask && i < mask_words; ++i) w.u32(ms->pSampleMask[i]);
        w.u32(ms->alphaToCoverageEnable);
        w.u32(ms->alphaToOneEnable);
    }
    const VkPipelineDepthStencilStateCreateInfo* ds = info.pDepthStencilState;
    w.u8(ds ? 1 : 0);
    if (ds) {
        if (ds->pNext) return std::nullopt;
        w.u32(ds->flags);
        w.u32(ds->depthTestEnable);
        w.u32(ds->depthWriteEnable);
        w.u32(ds->depthCompareOp);
        w.u32(ds->depthBoundsTestEnable);
        w.u32(ds->stencilTestEnable);
        for (const VkStencilOpState* s : {&ds->front, &ds->back}) {
            w.u32(s->failOp);
            w.u32(s->passOp);
            w.u32(s->depthFailOp);
            w.u32(s->compareOp);
            w.u32(s->compareMask);
            w.u32(s->writeMask);
            w.u32(s->reference);
        }
        w.f32(ds->minDepthBounds);
        w.f32(ds->maxDepthBounds);
    }
    const VkPipelineColorBlendStateCreateInfo* cb = info.pColorBlendState;
    w.u8(cb ? 1 : 0);
    if (cb) {
        if (cb->pNext) return std::nullopt;
        w.u32(cb->flags);
        w.u32(cb->logicOpEnable);
        w.u32(cb->logicOp);
        w.u32(cb->attachmentCount);
        for (std::uint32_t i = 0; i < cb->attachmentCount; ++i) {
            const auto& a = cb->pAttachments[i];
            w.u32(a.blendEnable);
            w.u32(a.srcColorBlendFactor);
            w.u32(a.dstColorBlendFactor);
            w.u32(a.colorBlendOp);
            w.u32(a.srcAlphaBlendFactor);
            w.u32(a.dstAlphaBlendFactor);
            w.u32(a.alphaBlendOp);
            w.u32(a.colorWriteMask);
        }
        for (float c : cb->blendConstants) w.f32(c);
    }
    const VkPipelineDynamicStateCreateInfo* dy = info.pDynamicState;
    w.u8(dy ? 1 : 0);
    if (dy) {
        if (dy->pNext) return std::nullopt;
        w.u32(dy->flags);
        w.u32(dy->dynamicStateCount);
        for (std::uint32_t i = 0; i < dy->dynamicStateCount; ++i) w.u32(dy->pDynamicStates[i]);
    }
    return finish_key(std::move(w), Kind::graphics, std::vector<ModuleRef>(modules.begin(), modules.end()));
}

// ---- materializing a key --------------------------------------------------------------------------------------
// The create info a key describes, with storage for everything it points at. `module` and `layout` give the
// handles (made by the caller from the journal's module records); a null handle fails the build.
class Materialized {
public:
    using ModuleFn = std::function<VkShaderModule(const ModuleRef&)>;
    using LayoutFn = std::function<VkPipelineLayout(const LayoutKey&)>;

    Materialized() = default;
    Materialized(const Materialized&) = delete;
    Materialized& operator=(const Materialized&) = delete;

    // Parses the key; false when it is not one this version writes.
    bool parse(std::span<const std::uint8_t> bytes) {
        detail::Reader r(bytes);
        if (r.u32() != kKeyVersion) return false;
        kind_ = Kind(r.u8());
        if (kind_ != Kind::compute && kind_ != Kind::graphics) return false;
        flags_ = r.u32();
        layout_ = detail::get_layout(r);
        const std::uint32_t stages = kind_ == Kind::compute ? 1 : r.count(24);
        if (!r.ok() || stages > 8) return false;
        stages_.resize(stages);
        for (Stage& s : stages_) read_stage(r, s);
        if (kind_ == Kind::graphics) read_graphics(r);
        if (!r.done()) return false;
        // Pointers are set only now that no vector grows any more.
        for (Stage& s : stages_) link_stage(s);
        return true;
    }

    Kind kind() const { return kind_; }
    const LayoutKey& layout() const { return layout_; }
    std::vector<ModuleRef> modules() const {
        std::vector<ModuleRef> out;
        for (const Stage& s : stages_) out.push_back(s.module);
        return out;
    }
    // "vs+ps", "ms+ps", "cs", ... (stage order), for logs and the precompile's plan line. Only after parse().
    std::string stage_tags() const {
        std::string out;
        for (const Stage& s : stages_) {
            const char* tag = "?";
            switch (s.info.stage) {
            case VK_SHADER_STAGE_VERTEX_BIT: tag = "vs"; break;
            case VK_SHADER_STAGE_GEOMETRY_BIT: tag = "gs"; break;
            case VK_SHADER_STAGE_FRAGMENT_BIT: tag = "ps"; break;
            case VK_SHADER_STAGE_COMPUTE_BIT: tag = "cs"; break;
            case VK_SHADER_STAGE_TASK_BIT_EXT: tag = "ts"; break;
            case VK_SHADER_STAGE_MESH_BIT_EXT: tag = "ms"; break;
            default: break;
            }
            if (!out.empty()) out += '+';
            out += tag;
        }
        return out;
    }
    // "c[97,37] d130 s130" (VkFormat values of the dynamic-rendering attachments); "-" without them.
    std::string format_text() const {
        if (kind_ != Kind::graphics || !has_rendering_) return "-";
        std::string out = "c[";
        for (std::size_t i = 0; i < colors_.size(); ++i) {
            if (i) out += ',';
            out += std::to_string(std::uint32_t(colors_[i]));
        }
        out += "] d" + std::to_string(std::uint32_t(rendering_.depthAttachmentFormat)) + " s" +
               std::to_string(std::uint32_t(rendering_.stencilAttachmentFormat));
        return out;
    }

    // Fills the create info (handles from the callbacks). Only after parse() succeeded.
    bool compute(VkComputePipelineCreateInfo& info, const ModuleFn& module, const LayoutFn& layout) {
        if (kind_ != Kind::compute || stages_.size() != 1) return false;
        info = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.flags = flags_;
        info.layout = layout(layout_);
        if (!resolve(module) || !info.layout) return false;
        info.stage = stages_[0].info;
        info.basePipelineIndex = -1;
        return true;
    }

    bool graphics(VkGraphicsPipelineCreateInfo& info, const ModuleFn& module, const LayoutFn& layout) {
        if (kind_ != Kind::graphics) return false;
        info = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        info.flags = flags_;
        info.layout = layout(layout_);
        if (!resolve(module) || !info.layout) return false;
        stage_infos_.clear();
        for (const Stage& s : stages_) stage_infos_.push_back(s.info);
        info.stageCount = std::uint32_t(stage_infos_.size());
        info.pStages = stage_infos_.data();
        info.pNext = has_rendering_ ? &rendering_ : nullptr;
        info.pVertexInputState = has_vi_ ? &vi_ : nullptr;
        info.pInputAssemblyState = has_ia_ ? &ia_ : nullptr;
        info.pViewportState = has_vp_ ? &vp_ : nullptr;
        info.pRasterizationState = has_rs_ ? &rs_ : nullptr;
        info.pMultisampleState = has_ms_ ? &ms_ : nullptr;
        info.pDepthStencilState = has_ds_ ? &ds_ : nullptr;
        info.pColorBlendState = has_cb_ ? &cb_ : nullptr;
        info.pDynamicState = has_dy_ ? &dy_ : nullptr;
        info.basePipelineIndex = -1;
        return true;
    }

private:
    struct Stage {
        VkPipelineShaderStageCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        std::string name;
        ModuleRef module;
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        bool has_spec = false;
        VkSpecializationInfo spec{};
        std::vector<VkSpecializationMapEntry> entries;
        std::vector<std::uint8_t> data;
    };

    static void read_stage(detail::Reader& r, Stage& s) {
        s.info.flags = r.u32();
        s.info.stage = VkShaderStageFlagBits(r.u32());
        s.name = r.str();
        s.module.hash = r.u64();
        s.module.words = r.u32();
        s.required.requiredSubgroupSize = r.u32();
        s.has_spec = r.u8() != 0;
        if (s.has_spec) {
            const std::uint32_t n = r.count(16);
            s.entries.resize(n);
            for (auto& e : s.entries) {
                e.constantID = r.u32();
                e.offset = r.u32();
                e.size = std::size_t(r.u64());
            }
            const std::uint64_t bytes = r.u64();
            if (bytes > (1u << 20)) r.fail();
            s.data.resize(r.ok() ? std::size_t(bytes) : 0);
            r.raw(s.data.data(), s.data.size());
        }
    }

    void link_stage(Stage& s) {
        s.info.pName = s.name.c_str();
        s.info.pNext = s.required.requiredSubgroupSize ? &s.required : nullptr;
        if (s.has_spec) {
            s.spec.mapEntryCount = std::uint32_t(s.entries.size());
            s.spec.pMapEntries = s.entries.data();
            s.spec.dataSize = s.data.size();
            s.spec.pData = s.data.data();
            s.info.pSpecializationInfo = &s.spec;
        }
    }

    bool resolve(const ModuleFn& module) {
        for (Stage& s : stages_) {
            s.info.module = module(s.module);
            if (!s.info.module) return false;
        }
        return true;
    }

    void read_graphics(detail::Reader& r) {
        has_rendering_ = r.u8() != 0;
        if (has_rendering_) {
            rendering_.viewMask = r.u32();
            colors_.resize(r.count(4));
            for (VkFormat& f : colors_) f = VkFormat(r.u32());
            rendering_.colorAttachmentCount = std::uint32_t(colors_.size());
            rendering_.pColorAttachmentFormats = colors_.data();
            rendering_.depthAttachmentFormat = VkFormat(r.u32());
            rendering_.stencilAttachmentFormat = VkFormat(r.u32());
        }
        has_vi_ = r.u8() != 0;
        if (has_vi_) {
            vi_.flags = r.u32();
            bindings_.resize(r.count(12));
            for (auto& b : bindings_) {
                b.binding = r.u32();
                b.stride = r.u32();
                b.inputRate = VkVertexInputRate(r.u32());
            }
            attributes_.resize(r.count(16));
            for (auto& a : attributes_) {
                a.location = r.u32();
                a.binding = r.u32();
                a.format = VkFormat(r.u32());
                a.offset = r.u32();
            }
            divisors_.resize(r.count(8));
            for (auto& d : divisors_) {
                d.binding = r.u32();
                d.divisor = r.u32();
            }
            vi_.vertexBindingDescriptionCount = std::uint32_t(bindings_.size());
            vi_.pVertexBindingDescriptions = bindings_.data();
            vi_.vertexAttributeDescriptionCount = std::uint32_t(attributes_.size());
            vi_.pVertexAttributeDescriptions = attributes_.data();
            if (!divisors_.empty()) {
                divisor_state_.vertexBindingDivisorCount = std::uint32_t(divisors_.size());
                divisor_state_.pVertexBindingDivisors = divisors_.data();
                vi_.pNext = &divisor_state_;
            }
        }
        has_ia_ = r.u8() != 0;
        if (has_ia_) {
            ia_.flags = r.u32();
            ia_.topology = VkPrimitiveTopology(r.u32());
            ia_.primitiveRestartEnable = r.u32();
        }
        has_vp_ = r.u8() != 0;
        if (has_vp_) {
            vp_.flags = r.u32();
            vp_.viewportCount = r.u32();
            vp_.scissorCount = r.u32();
        }
        has_rs_ = r.u8() != 0;
        if (has_rs_) {
            rs_.flags = r.u32();
            rs_.depthClampEnable = r.u32();
            rs_.rasterizerDiscardEnable = r.u32();
            rs_.polygonMode = VkPolygonMode(r.u32());
            rs_.cullMode = r.u32();
            rs_.frontFace = VkFrontFace(r.u32());
            rs_.depthBiasEnable = r.u32();
            rs_.depthBiasConstantFactor = r.f32();
            rs_.depthBiasClamp = r.f32();
            rs_.depthBiasSlopeFactor = r.f32();
            rs_.lineWidth = r.f32();
            if (r.u8()) {
                conservative_.flags = r.u32();
                conservative_.conservativeRasterizationMode = VkConservativeRasterizationModeEXT(r.u32());
                conservative_.extraPrimitiveOverestimationSize = r.f32();
                rs_.pNext = &conservative_;
            }
        }
        has_ms_ = r.u8() != 0;
        if (has_ms_) {
            ms_.flags = r.u32();
            ms_.rasterizationSamples = VkSampleCountFlagBits(r.u32());
            ms_.sampleShadingEnable = r.u32();
            ms_.minSampleShading = r.f32();
            if (r.u8()) {
                const std::uint32_t words = (std::uint32_t(ms_.rasterizationSamples) + 31) / 32;
                if (words > 2) r.fail();
                sample_mask_.resize(r.ok() ? words : 0);
                for (auto& m : sample_mask_) m = r.u32();
                ms_.pSampleMask = sample_mask_.data();
            }
            ms_.alphaToCoverageEnable = r.u32();
            ms_.alphaToOneEnable = r.u32();
        }
        has_ds_ = r.u8() != 0;
        if (has_ds_) {
            ds_.flags = r.u32();
            ds_.depthTestEnable = r.u32();
            ds_.depthWriteEnable = r.u32();
            ds_.depthCompareOp = VkCompareOp(r.u32());
            ds_.depthBoundsTestEnable = r.u32();
            ds_.stencilTestEnable = r.u32();
            for (VkStencilOpState* s : {&ds_.front, &ds_.back}) {
                s->failOp = VkStencilOp(r.u32());
                s->passOp = VkStencilOp(r.u32());
                s->depthFailOp = VkStencilOp(r.u32());
                s->compareOp = VkCompareOp(r.u32());
                s->compareMask = r.u32();
                s->writeMask = r.u32();
                s->reference = r.u32();
            }
            ds_.minDepthBounds = r.f32();
            ds_.maxDepthBounds = r.f32();
        }
        has_cb_ = r.u8() != 0;
        if (has_cb_) {
            cb_.flags = r.u32();
            cb_.logicOpEnable = r.u32();
            cb_.logicOp = VkLogicOp(r.u32());
            blends_.resize(r.count(32));
            for (auto& a : blends_) {
                a.blendEnable = r.u32();
                a.srcColorBlendFactor = VkBlendFactor(r.u32());
                a.dstColorBlendFactor = VkBlendFactor(r.u32());
                a.colorBlendOp = VkBlendOp(r.u32());
                a.srcAlphaBlendFactor = VkBlendFactor(r.u32());
                a.dstAlphaBlendFactor = VkBlendFactor(r.u32());
                a.alphaBlendOp = VkBlendOp(r.u32());
                a.colorWriteMask = r.u32();
            }
            cb_.attachmentCount = std::uint32_t(blends_.size());
            cb_.pAttachments = blends_.data();
            for (float& c : cb_.blendConstants) c = r.f32();
        }
        has_dy_ = r.u8() != 0;
        if (has_dy_) {
            dy_.flags = r.u32();
            dynamic_.resize(r.count(4));
            for (auto& d : dynamic_) d = VkDynamicState(r.u32());
            dy_.dynamicStateCount = std::uint32_t(dynamic_.size());
            dy_.pDynamicStates = dynamic_.data();
        }
    }

    Kind kind_ = Kind::compute;
    VkPipelineCreateFlags flags_ = 0;
    LayoutKey layout_;
    std::vector<Stage> stages_;
    std::vector<VkPipelineShaderStageCreateInfo> stage_infos_;
    bool has_rendering_ = false, has_vi_ = false, has_ia_ = false, has_vp_ = false, has_rs_ = false, has_ms_ = false,
         has_ds_ = false, has_cb_ = false, has_dy_ = false;
    VkPipelineRenderingCreateInfo rendering_{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    std::vector<VkFormat> colors_;
    VkPipelineVertexInputStateCreateInfo vi_{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    std::vector<VkVertexInputBindingDescription> bindings_;
    std::vector<VkVertexInputAttributeDescription> attributes_;
    std::vector<VkVertexInputBindingDivisorDescriptionEXT> divisors_;
    VkPipelineVertexInputDivisorStateCreateInfoEXT divisor_state_{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT};
    VkPipelineInputAssemblyStateCreateInfo ia_{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    VkPipelineViewportStateCreateInfo vp_{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    VkPipelineRasterizationStateCreateInfo rs_{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    VkPipelineRasterizationConservativeStateCreateInfoEXT conservative_{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT};
    VkPipelineMultisampleStateCreateInfo ms_{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    std::vector<VkSampleMask> sample_mask_;
    VkPipelineDepthStencilStateCreateInfo ds_{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendStateCreateInfo cb_{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    std::vector<VkPipelineColorBlendAttachmentState> blends_;
    VkPipelineDynamicStateCreateInfo dy_{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    std::vector<VkDynamicState> dynamic_;
};

// ---- the journal file -----------------------------------------------------------------------------------------
constexpr char kMagic[8] = {'L', 'E', 'O', 'P', 'S', 'O', 'J', '1'};
constexpr std::uint32_t kRecordTag = 0x31434552;  // "REC1"
enum class RecordType : std::uint8_t { module = 1, pipeline = 2 };

// A shader module the journal can make again: by name from the shader library when `words` is empty (the file's
// words then must hash to `ref`), else from its own words (edited for one PSO, or generated by the layer).
struct ModuleRecord {
    ModuleRef ref;
    std::string name;
    std::shared_ptr<const std::vector<std::uint32_t>> words;  // null: the library's file
};

struct Contents {
    std::map<std::uint64_t, ModuleRecord> modules;  // by ModuleRef::hash
    std::vector<std::vector<std::uint8_t>> pipelines;
    std::set<std::uint64_t> pipeline_hashes;
    std::uint64_t good_bytes = 0;  // where the last intact record ends (the header's end when there is none)
    bool had_header = false;
    bool torn = false;  // bytes past good_bytes (a torn append), cut by the next writer
};

namespace detail {
inline std::FILE* open_file(const std::filesystem::path& path, const char* mode) {
#ifdef _WIN32
    const std::wstring wide(mode, mode + std::strlen(mode));
    return _wfopen(path.c_str(), wide.c_str());
#else
    return std::fopen(path.c_str(), mode);
#endif
}

inline std::vector<std::uint8_t> module_payload(const ModuleRecord& m) {
    Writer w;
    w.u64(m.ref.hash);
    w.u32(m.ref.words);
    w.str(m.name.c_str());
    w.u8(m.words ? 1 : 0);
    if (m.words) w.raw(m.words->data(), m.words->size() * 4);
    return std::move(w.out);
}

inline bool parse_module(std::span<const std::uint8_t> payload, ModuleRecord& m) {
    Reader r(payload);
    m.ref.hash = r.u64();
    m.ref.words = r.u32();
    m.name = r.str();
    const bool inline_words = r.u8() != 0;
    if (!r.ok()) return false;
    if (inline_words) {
        if (std::uint64_t(m.ref.words) * 4 > payload.size()) return false;
        auto words = std::make_shared<std::vector<std::uint32_t>>(m.ref.words);
        r.raw(words->data(), words->size() * 4);
        if (!r.ok() || hash_words(*words) != m.ref.hash) return false;
        m.words = std::move(words);
    }
    return r.done();
}
}  // namespace detail

// Reads what a journal holds; a missing file gives empty contents.
inline Contents read_journal(const std::filesystem::path& path) {
    Contents out;
    std::FILE* f = detail::open_file(path, "rb");
    if (!f) return out;
    std::vector<std::uint8_t> all;
    std::uint8_t chunk[1 << 16];
    for (std::size_t n; (n = std::fread(chunk, 1, sizeof chunk, f)) > 0;) all.insert(all.end(), chunk, chunk + n);
    std::fclose(f);
    if (all.size() < 16 || std::memcmp(all.data(), kMagic, 8) != 0) {
        out.torn = !all.empty();
        return out;
    }
    out.had_header = true;
    std::size_t at = 16;
    out.good_bytes = at;
    while (all.size() - at >= 20) {
        std::uint32_t tag, size;
        std::uint64_t hash;
        std::memcpy(&tag, &all[at], 4);
        const std::uint8_t type = all[at + 4];
        std::memcpy(&size, &all[at + 8], 4);
        std::memcpy(&hash, &all[at + 12], 8);
        if (tag != kRecordTag || all.size() - at - 20 < size) break;
        const std::span<const std::uint8_t> payload(all.data() + at + 20, size);
        if (hash64(payload.data(), payload.size()) != hash) break;
        if (type == std::uint8_t(RecordType::module)) {
            ModuleRecord m;
            if (!detail::parse_module(payload, m)) break;
            out.modules.emplace(m.ref.hash, std::move(m));
        } else if (type == std::uint8_t(RecordType::pipeline)) {
            if (out.pipeline_hashes.insert(hash).second) out.pipelines.emplace_back(payload.begin(), payload.end());
        } else {
            break;
        }
        at += 20 + size;
        out.good_bytes = at;
    }
    out.torn = at != all.size();
    return out;
}

// Appends to a journal. Thread-safe; every record is flushed to the OS when written, so a crash of the process
// loses nothing written before it (a torn last record is cut by the next open).
class JournalWriter {
public:
    JournalWriter() = default;
    JournalWriter(const JournalWriter&) = delete;
    JournalWriter& operator=(const JournalWriter&) = delete;
    ~JournalWriter() { close(); }

    // Opens (creating) the journal; `known` is what read_journal found there, whose records are not written again.
    bool open(const std::filesystem::path& path, const Contents& known) {
        std::lock_guard lock(mutex_);
        if (file_) return true;
        for (const auto& [hash, m] : known.modules) modules_.insert(hash);
        pipelines_ = known.pipeline_hashes;
        if (known.had_header) {
            if (known.torn) {  // cut the torn tail
                std::error_code error;
                std::filesystem::resize_file(path, known.good_bytes, error);
                if (error) return false;
            }
            file_ = detail::open_file(path, "ab");
        } else {
            file_ = detail::open_file(path, "wb");
            if (file_) {
                const std::uint32_t header[2] = {1, 0};  // format version, reserved
                bool ok = std::fwrite(kMagic, 1, 8, file_) == 8 && std::fwrite(header, 4, 2, file_) == 2;
                ok = std::fflush(file_) == 0 && ok;
                if (!ok) {
                    std::fclose(file_);
                    file_ = nullptr;
                }
            }
        }
        return file_ != nullptr;
    }

    void close() {
        std::lock_guard lock(mutex_);
        if (file_) std::fclose(file_);
        file_ = nullptr;
    }

    bool has_pipeline(std::uint64_t hash) {
        std::lock_guard lock(mutex_);
        return pipelines_.count(hash) != 0;
    }

    // The pipeline and the modules it needs; false when it was there already (or cannot be written).
    bool append(const Key& key, std::span<const ModuleRecord> modules) {
        std::lock_guard lock(mutex_);
        if (!file_ || pipelines_.count(key.hash)) return false;
        for (const ModuleRecord& m : modules) {
            if (modules_.count(m.ref.hash)) continue;
            if (!write(RecordType::module, detail::module_payload(m))) return false;
            modules_.insert(m.ref.hash);
        }
        if (!write(RecordType::pipeline, key.bytes)) return false;
        pipelines_.insert(key.hash);
        ++appended_;
        return true;
    }

    std::uint64_t appended() const { return appended_; }
    std::size_t pipeline_count() {
        std::lock_guard lock(mutex_);
        return pipelines_.size();
    }

private:
    bool write(RecordType type, const std::vector<std::uint8_t>& payload) {
        std::uint8_t head[20] = {};
        const std::uint32_t size = std::uint32_t(payload.size());
        const std::uint64_t hash = hash64(payload.data(), payload.size());
        std::memcpy(head, &kRecordTag, 4);
        head[4] = std::uint8_t(type);
        std::memcpy(head + 8, &size, 4);
        std::memcpy(head + 12, &hash, 8);
        const bool ok = std::fwrite(head, 1, 20, file_) == 20 &&
                        std::fwrite(payload.data(), 1, payload.size(), file_) == payload.size() &&
                        std::fflush(file_) == 0;
        if (!ok) {  // stop appending: a half-written record ends the journal at the next read
            std::fclose(file_);
            file_ = nullptr;
        }
        return ok;
    }

    std::mutex mutex_;
    std::FILE* file_ = nullptr;
    std::set<std::uint64_t> modules_;
    std::set<std::uint64_t> pipelines_;
    std::uint64_t appended_ = 0;
};

}  // namespace pl6::pso_journal
