// Pipeline keys, the PSO journal and the pipeline-cache header check (d3d12/pso/pso_journal.h) without a GPU: synthetic
// create infos as the D3D12 layer builds them, keyed, written to a journal, read back and made into create infos
// again, which must key the same. No game data.
#include "../d3d12/pso/pso_journal.h"

#include <cstdio>
#include <filesystem>
#include <string>

#define CHECK(condition) do {                                    \
    if (!(condition)) {                                          \
        std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
        return 1;                                                \
    }                                                            \
} while (0)

using namespace pl6::pso_journal;

namespace {

VkShaderModule fake_module(const ModuleRef& m) { return reinterpret_cast<VkShaderModule>(std::uintptr_t(m.hash | 1)); }
VkPipelineLayout fake_layout(const LayoutKey& l) {
    return reinterpret_cast<VkPipelineLayout>(std::uintptr_t(0x1000 + l.push_stages + (l.bindless ? 1 : 0)));
}

int header_checks() {
    const std::uint8_t uuid[VK_UUID_SIZE] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    std::uint8_t other[VK_UUID_SIZE] = {};
    std::memcpy(other, uuid, sizeof other);
    other[15] ^= 1;
    VkPipelineCacheHeaderVersionOne header{};
    header.headerSize = sizeof header;
    header.headerVersion = VK_PIPELINE_CACHE_HEADER_VERSION_ONE;
    header.vendorID = 0x10de;
    header.deviceID = 0x28a0;
    std::memcpy(header.pipelineCacheUUID, uuid, VK_UUID_SIZE);
    std::vector<std::uint8_t> blob(sizeof header + 64, 0xab);
    std::memcpy(blob.data(), &header, sizeof header);
    CHECK(cache_header_matches(blob.data(), blob.size(), 0x10de, 0x28a0, uuid));
    CHECK(!cache_header_matches(blob.data(), blob.size(), 0x1002, 0x28a0, uuid));  // vendor
    CHECK(!cache_header_matches(blob.data(), blob.size(), 0x10de, 0x28a1, uuid));  // device
    CHECK(!cache_header_matches(blob.data(), blob.size(), 0x10de, 0x28a0, other));  // driver build (UUID)
    CHECK(!cache_header_matches(blob.data(), 16, 0x10de, 0x28a0, uuid));            // truncated
    CHECK(!cache_header_matches(nullptr, 0, 0x10de, 0x28a0, uuid));
    header.headerVersion = VkPipelineCacheHeaderVersion(2);
    std::memcpy(blob.data(), &header, sizeof header);
    CHECK(!cache_header_matches(blob.data(), blob.size(), 0x10de, 0x28a0, uuid));
    return 0;
}

// A graphics create info with every structure the layer chains (see PipelineState::build).
struct Graphics {
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 32};
    VkPipelineShaderStageCreateInfo stages[2]{};
    VkFormat colors[3] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, VK_FORMAT_R16G16B16A16_SFLOAT};
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    VkVertexInputBindingDescription bindings[2] = {{0, 0, VK_VERTEX_INPUT_RATE_VERTEX}, {3, 0, VK_VERTEX_INPUT_RATE_INSTANCE}};
    VkVertexInputAttributeDescription attributes[2] = {{0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
                                                       {5, 3, VK_FORMAT_R8G8B8A8_UNORM, 12}};
    VkVertexInputBindingDivisorDescriptionEXT divisor{3, 4};
    VkPipelineVertexInputDivisorStateCreateInfoEXT divisors{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT};
    VkPipelineVertexInputStateCreateInfo vertex{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    VkPipelineRasterizationConservativeStateCreateInfoEXT conservative{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT};
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    VkSampleMask mask = 0xf;
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState blends[3]{};
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkDynamicState dynamic_states[3] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                        VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};

    Graphics() {
        for (auto& s : stages) s = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = reinterpret_cast<VkShaderModule>(std::uintptr_t(0x11));
        stages[0].pName = "main";
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = reinterpret_cast<VkShaderModule>(std::uintptr_t(0x22));
        stages[1].pName = "main";
        stages[1].flags = VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT;
        stages[1].pNext = &required;
        rendering.colorAttachmentCount = 3;
        rendering.pColorAttachmentFormats = colors;
        rendering.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;
        rendering.stencilAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;
        divisors.vertexBindingDivisorCount = 1;
        divisors.pVertexBindingDivisors = &divisor;
        vertex.pNext = &divisors;
        vertex.vertexBindingDescriptionCount = 2;
        vertex.pVertexBindingDescriptions = bindings;
        vertex.vertexAttributeDescriptionCount = 2;
        vertex.pVertexAttributeDescriptions = attributes;
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        viewport.viewportCount = viewport.scissorCount = 1;
        conservative.conservativeRasterizationMode = VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT;
        raster.pNext = &conservative;
        raster.cullMode = VK_CULL_MODE_BACK_BIT;
        raster.depthBiasEnable = VK_TRUE;
        raster.depthBiasConstantFactor = 2.0f;
        raster.depthBiasSlopeFactor = 1.5f;
        raster.lineWidth = 1.0f;
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_4_BIT;
        multisample.pSampleMask = &mask;
        depth.depthTestEnable = depth.depthWriteEnable = VK_TRUE;
        depth.depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL;
        depth.stencilTestEnable = VK_TRUE;
        depth.front = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xff, 0x0f, 0};
        depth.back = depth.front;
        blends[0].blendEnable = VK_TRUE;
        blends[0].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        blends[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        for (auto& b : blends) b.colorWriteMask = 0xf;
        blend.attachmentCount = 3;
        blend.pAttachments = blends;
        dynamic.dynamicStateCount = 3;
        dynamic.pDynamicStates = dynamic_states;
        info.pNext = &rendering;
        info.stageCount = 2;
        info.pStages = stages;
        info.pVertexInputState = &vertex;
        info.pInputAssemblyState = &assembly;
        info.pViewportState = &viewport;
        info.pRasterizationState = &raster;
        info.pMultisampleState = &multisample;
        info.pDepthStencilState = &depth;
        info.pColorBlendState = &blend;
        info.pDynamicState = &dynamic;
        info.layout = reinterpret_cast<VkPipelineLayout>(std::uintptr_t(0x99));
    }
};

const ModuleRef kVs{0x1111222233334444ull, 400};
const ModuleRef kPs{0x5555666677778888ull, 900};
const LayoutKey kGraphicsLayout{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 144, true};

int key_checks() {
    Graphics g;
    const ModuleRef modules[2] = {kVs, kPs};
    const auto key = capture_graphics(g.info, modules, kGraphicsLayout);
    CHECK(key && key->kind == Kind::graphics && key->modules.size() == 2);
    // The handles are not part of the key: the same state with other handles keys the same.
    Graphics h;
    h.stages[0].module = reinterpret_cast<VkShaderModule>(std::uintptr_t(0x77));
    h.info.layout = reinterpret_cast<VkPipelineLayout>(std::uintptr_t(0x55));
    const auto same = capture_graphics(h.info, modules, kGraphicsLayout);
    CHECK(same && same->hash == key->hash && same->bytes == key->bytes);
    // Every state is: one format, one blend factor, one dynamic state, the subgroup size, the layout each change it.
    h.colors[1] = VK_FORMAT_R8_UNORM;
    CHECK(capture_graphics(h.info, modules, kGraphicsLayout)->hash != key->hash);
    h.colors[1] = VK_FORMAT_UNDEFINED;
    h.blends[2].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    CHECK(capture_graphics(h.info, modules, kGraphicsLayout)->hash != key->hash);
    h.blends[2].dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    h.dynamic.dynamicStateCount = 2;
    CHECK(capture_graphics(h.info, modules, kGraphicsLayout)->hash != key->hash);
    h.dynamic.dynamicStateCount = 3;
    h.required.requiredSubgroupSize = 64;
    CHECK(capture_graphics(h.info, modules, kGraphicsLayout)->hash != key->hash);
    h.required.requiredSubgroupSize = 32;
    LayoutKey other = kGraphicsLayout;
    other.bindless = false;
    CHECK(capture_graphics(h.info, modules, other)->hash != key->hash);
    const ModuleRef edited[2] = {kVs, {kPs.hash ^ 1, kPs.words}};
    CHECK(capture_graphics(h.info, edited, kGraphicsLayout)->hash != key->hash);
    CHECK(capture_graphics(h.info, modules, kGraphicsLayout)->hash == key->hash);
    // A structure the key does not model is not keyed.
    VkPipelineRasterizationDepthClipStateCreateInfoEXT clip{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT};
    h.conservative.pNext = &clip;
    CHECK(!capture_graphics(h.info, modules, kGraphicsLayout));
    h.conservative.pNext = nullptr;

    // The key made into a create info again keys the same, and its pointers are its own.
    Materialized m;
    CHECK(m.parse(key->bytes));
    CHECK(m.kind() == Kind::graphics && m.modules().size() == 2 && m.modules()[1] == kPs);
    VkGraphicsPipelineCreateInfo rebuilt{};
    CHECK(m.graphics(rebuilt, fake_module, fake_layout));
    CHECK(rebuilt.layout == fake_layout(kGraphicsLayout));
    CHECK(rebuilt.pStages[1].module == fake_module(kPs));
    CHECK(rebuilt.pRasterizationState->pNext != nullptr);
    CHECK(*rebuilt.pMultisampleState->pSampleMask == 0xf);
    const auto again = capture_graphics(rebuilt, modules, kGraphicsLayout);
    CHECK(again && again->bytes == key->bytes);
    // A mesh pipeline: no vertex input or input assembly.
    h.info.pVertexInputState = nullptr;
    h.info.pInputAssemblyState = nullptr;
    const auto mesh = capture_graphics(h.info, modules, kGraphicsLayout);
    CHECK(mesh && mesh->hash != key->hash);
    Materialized mm;
    CHECK(mm.parse(mesh->bytes));
    CHECK(mm.graphics(rebuilt, fake_module, fake_layout) && !rebuilt.pVertexInputState);
    // A missing module fails the build.
    CHECK(!mm.graphics(rebuilt, [](const ModuleRef&) { return VkShaderModule(VK_NULL_HANDLE); }, fake_layout));
    // Damaged keys are refused, not read past their end.
    for (std::size_t cut = 0; cut < key->bytes.size(); cut += 7) {
        Materialized bad;
        CHECK(!bad.parse(std::span(key->bytes.data(), cut)));
    }

    // Compute, with a specialization constant.
    VkComputePipelineCreateInfo c{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    c.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    c.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    c.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    c.stage.pName = "main";
    const std::uint32_t value = 7;
    const VkSpecializationMapEntry entry{3, 0, 4};
    const VkSpecializationInfo spec{1, &entry, 4, &value};
    c.stage.pSpecializationInfo = &spec;
    const LayoutKey compute_layout{VK_SHADER_STAGE_COMPUTE_BIT, 0, 144, false};
    const auto ck = capture_compute(c, kVs, compute_layout);
    CHECK(ck && ck->kind == Kind::compute);
    Materialized cm;
    CHECK(cm.parse(ck->bytes));
    VkComputePipelineCreateInfo cr{};
    CHECK(cm.compute(cr, fake_module, fake_layout));
    CHECK(cr.stage.pSpecializationInfo && *static_cast<const std::uint32_t*>(cr.stage.pSpecializationInfo->pData) == 7);
    CHECK(capture_compute(cr, kVs, compute_layout)->bytes == ck->bytes);
    CHECK(!cm.graphics(rebuilt, fake_module, fake_layout));
    return 0;
}

int journal_checks() {
    const auto dir = std::filesystem::temp_directory_path() / "pl6_pso_journal_test";
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    std::filesystem::create_directories(dir);
    const auto path = dir / "pso_journal.bin";

    Graphics g;
    const ModuleRef modules[2] = {kVs, kPs};
    const auto key = capture_graphics(g.info, modules, kGraphicsLayout);
    CHECK(key);
    // The pixel stage edited for this PSO keeps its words; the vertex stage is the library's file.
    auto words = std::make_shared<std::vector<std::uint32_t>>(16, 0x07230203u);
    const ModuleRecord vs{kVs, "lib/vs_00001", nullptr};
    const ModuleRecord ps{{hash_words(*words), std::uint32_t(words->size())}, "ps edited", words};
    const ModuleRef stored[2] = {kVs, ps.ref};
    const auto key2 = capture_graphics(g.info, stored, kGraphicsLayout);
    VkComputePipelineCreateInfo c{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    c.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT,
               VK_NULL_HANDLE, "main", nullptr};
    const auto ck = capture_compute(c, kVs, {VK_SHADER_STAGE_COMPUTE_BIT, 0, 144, true});
    {
        JournalWriter w;
        CHECK(w.open(path, read_journal(path)));
        CHECK(w.append(*key2, std::vector<ModuleRecord>{vs, ps}));
        CHECK(!w.append(*key2, std::vector<ModuleRecord>{vs, ps}));  // deduplicated
        CHECK(w.append(*ck, std::vector<ModuleRecord>{vs}));
        CHECK(w.appended() == 2);
    }
    const auto first = std::filesystem::file_size(path);
    Contents read = read_journal(path);
    CHECK(read.had_header && !read.torn && read.good_bytes == first);
    CHECK(read.pipelines.size() == 2 && read.modules.size() == 2);
    CHECK(read.pipelines[0] == key2->bytes && read.pipelines[1] == ck->bytes);
    CHECK(!read.modules.at(kVs.hash).words && read.modules.at(kVs.hash).name == "lib/vs_00001");
    CHECK(read.modules.at(ps.ref.hash).words && *read.modules.at(ps.ref.hash).words == *words);

    // A second session appends only what is new.
    {
        JournalWriter w;
        CHECK(w.open(path, read));
        CHECK(!w.append(*ck, std::vector<ModuleRecord>{vs}));
        CHECK(w.append(*key, std::vector<ModuleRecord>{vs, {kPs, "lib/ps_00002", nullptr}}));
    }
    const auto second = std::filesystem::file_size(path);
    CHECK(second > first);
    read = read_journal(path);
    CHECK(read.pipelines.size() == 3 && read.modules.size() == 3 && !read.torn);

    // A crash mid-append: every cut keeps the records before it, and the next writer trims the torn tail.
    for (auto cut = first; cut < second; cut += 5) {
        std::filesystem::copy_file(path, dir / "torn.bin", std::filesystem::copy_options::overwrite_existing);
        std::filesystem::resize_file(dir / "torn.bin", cut);
        const Contents torn = read_journal(dir / "torn.bin");
        // (A cut between the new module record and its pipeline keeps the module: harmless, deduplicated.)
        CHECK(torn.pipelines.size() == 2 && torn.good_bytes >= first && torn.good_bytes <= cut);
        CHECK(torn.torn == (torn.good_bytes != cut));
    }
    {
        const Contents torn = read_journal(dir / "torn.bin");
        JournalWriter w;
        CHECK(w.open(dir / "torn.bin", torn));
        CHECK(w.append(*key, std::vector<ModuleRecord>{vs, {kPs, "lib/ps_00002", nullptr}}));
    }
    read = read_journal(dir / "torn.bin");
    CHECK(read.pipelines.size() == 3 && !read.torn);
    // A flipped byte inside a record ends the read at that record.
    {
        std::FILE* f = std::fopen((dir / "torn.bin").string().c_str(), "r+b");
        CHECK(f);
        std::fseek(f, long(first) + 30, SEEK_SET);
        std::fputc(0x5a, f);
        std::fclose(f);
    }
    read = read_journal(dir / "torn.bin");
    CHECK(read.pipelines.size() == 2 && read.torn);
    // Not a journal at all: empty contents, rewritten by the next writer.
    {
        std::FILE* f = std::fopen((dir / "junk.bin").string().c_str(), "wb");
        std::fputs("not a journal", f);
        std::fclose(f);
        const Contents junk = read_journal(dir / "junk.bin");
        CHECK(!junk.had_header && junk.pipelines.empty());
        JournalWriter w;
        CHECK(w.open(dir / "junk.bin", junk));
        CHECK(w.append(*ck, std::vector<ModuleRecord>{vs}));
    }
    CHECK(read_journal(dir / "junk.bin").pipelines.size() == 1);
    std::filesystem::remove_all(dir, ignored);
    return 0;
}

}  // namespace

int main() {
    if (const int failed = header_checks()) return failed;
    if (const int failed = key_checks()) return failed;
    if (const int failed = journal_checks()) return failed;
    std::printf("pso_journal: ok\n");
    return 0;
}
