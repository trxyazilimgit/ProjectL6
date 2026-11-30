// The PSO store's warm-up and journal (d3d12/pso/pso_store.h) against fake Vulkan entry points: a journaled pipeline is
// made once, by the warm-up or by its first user, never by both; a new one is journaled. No GPU, no game data.
#include "../d3d12/pso/pso_store.h"

#include <atomic>
#include <cstdio>

#define CHECK(condition) do {                                    \
    if (!(condition)) {                                          \
        std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
        return 1;                                                \
    }                                                            \
} while (0)

using namespace pl6;

namespace {

std::atomic<int> g_created{0};
std::atomic<int> g_destroyed{0};
std::atomic<int> g_delay_ms{0};
std::atomic<std::uintptr_t> g_next{0x1000};

VKAPI_ATTR VkResult VKAPI_CALL fake_compute(VkDevice, VkPipelineCache, std::uint32_t, const VkComputePipelineCreateInfo* info,
                                            const VkAllocationCallbacks*, VkPipeline* out) {
    if (!info->stage.module || !info->layout) return VK_ERROR_INITIALIZATION_FAILED;
    if (const int ms = g_delay_ms.load()) Sleep(DWORD(ms));
    ++g_created;
    *out = reinterpret_cast<VkPipeline>(g_next.fetch_add(16));
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL fake_graphics(VkDevice, VkPipelineCache, std::uint32_t, const VkGraphicsPipelineCreateInfo*,
                                             const VkAllocationCallbacks*, VkPipeline*) {
    return VK_ERROR_INITIALIZATION_FAILED;
}
VKAPI_ATTR void VKAPI_CALL fake_destroy(VkDevice, VkPipeline, const VkAllocationCallbacks*) { ++g_destroyed; }
VKAPI_ATTR VkResult VKAPI_CALL fake_layout(VkDevice, const VkPipelineLayoutCreateInfo*, const VkAllocationCallbacks*,
                                           VkPipelineLayout* out) {
    *out = reinterpret_cast<VkPipelineLayout>(std::uintptr_t(0x77));
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL fake_destroy_layout(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*) {}

pso_store::Hooks hooks() {
    pso_store::Hooks h;
    h.device = reinterpret_cast<VkDevice>(std::uintptr_t(0x10));
    h.create_compute = fake_compute;
    h.create_graphics = fake_graphics;
    h.destroy_pipeline = fake_destroy;
    h.create_layout = fake_layout;
    h.destroy_layout = fake_destroy_layout;
    h.make_module = [](const std::vector<std::uint32_t>&) { return reinterpret_cast<VkShaderModule>(std::uintptr_t(0x55)); };
    h.release_module = [](VkShaderModule) {};
    h.library_words = [](const std::string&) { return std::shared_ptr<const std::vector<std::uint32_t>>(); };
    return h;
}

// A compute key whose module is its own words (no library needed).
struct Pipeline {
    pso_journal::Key key;
    pso_journal::ModuleRecord module;
};
Pipeline compute(std::uint32_t seed) {
    auto words = std::make_shared<std::vector<std::uint32_t>>(8, seed);
    (*words)[0] = 0x07230203u;
    Pipeline p;
    p.module = {{pso_journal::hash_words(*words), std::uint32_t(words->size())}, "test", words};
    VkComputePipelineCreateInfo c{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    c.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    c.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    c.stage.pName = "main";
    p.key = *pso_journal::capture_compute(c, p.module.ref, {VK_SHADER_STAGE_COMPUTE_BIT, 0, 144, false});
    return p;
}

VkPipeline obtain(pso_store::Store& store, const Pipeline& p, int& made) {
    return store.obtain(p.key, std::span(&p.module, 1), [&] {
        ++made;
        ++g_created;
        return reinterpret_cast<VkPipeline>(g_next.fetch_add(16));
    });
}

}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / "pl6_pso_store_test";
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    std::filesystem::create_directories(dir);
    SetEnvironmentVariableW(L"PROJECTL6_PSO_DIR", dir.c_str());
    CHECK(pso_store::data_dir() == dir);
    std::vector<Pipeline> pipelines;
    for (std::uint32_t i = 0; i < 6; ++i) pipelines.push_back(compute(i + 1));

    // Run 1: an empty journal; every pipeline is made by its user and journaled.
    {
        pso_store::Store store(hooks(), {true, true, true, 2});
        store.start();
        int made = 0;
        for (const Pipeline& p : pipelines) CHECK(obtain(store, p, made));
        CHECK(made == 6);
        store.wait();
        CHECK(store.counts().listed == 0);
    }
    CHECK(pso_journal::read_journal(dir / "pso_journal.bin").pipelines.size() == 6);

    // Run 2: the warm-up makes all six; their users get them without compiling.
    g_created = 0;
    g_destroyed = 0;
    {
        pso_store::Store store(hooks(), {true, true, true, 3});
        store.start();
        store.wait();
        CHECK(store.counts().built == 6 && store.counts().failed == 0);
        int made = 0;
        for (std::size_t i = 0; i < 5; ++i) CHECK(obtain(store, pipelines[i], made));
        CHECK(made == 0 && g_created == 6);
    }
    CHECK(g_destroyed == 1);  // the sixth, warmed and not used

    // Run 3: slow compiles on one worker; the user asks for the last ones at once. Each pipeline is still made
    // exactly once: by the worker (the user waits for it, or takes it), or by the user (taken off the warm-up).
    g_created = 0;
    g_destroyed = 0;
    g_delay_ms = 150;
    {
        pso_store::Store store(hooks(), {true, true, true, 1});
        store.start();
        int made = 0;
        for (std::size_t i = pipelines.size(); i-- > 3;) CHECK(obtain(store, pipelines[i], made));
        store.wait();
        for (std::size_t i = 0; i < 3; ++i) CHECK(obtain(store, pipelines[i], made));
        const auto counts = store.counts();
        CHECK(g_created == 6);
        CHECK(int(counts.built) + made == 6);
    }
    CHECK(g_destroyed == 0);
    g_delay_ms = 0;

    // Warm-up off: nothing is made ahead; the journal is still written for a new pipeline.
    g_created = 0;
    {
        pso_store::Store store(hooks(), {true, false, true, 2});
        store.start();
        store.wait();
        int made = 0;
        CHECK(obtain(store, compute(99), made) && made == 1 && g_created == 1);
    }
    CHECK(pso_journal::read_journal(dir / "pso_journal.bin").pipelines.size() == 7);

    // --precompile: everything is made and none is kept.
    g_created = 0;
    g_destroyed = 0;
    {
        pso_store::Store store(hooks(), {true, true, false, 4});
        store.start();
        store.wait();
        CHECK(store.counts().built == 7 && g_created == 7 && g_destroyed == 7);
    }
    std::filesystem::remove_all(dir, ignored);
    std::printf("pso_store: ok\n");
    return 0;
}
