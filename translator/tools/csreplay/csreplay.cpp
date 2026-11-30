// csreplay: one captured compute dispatch of the game (PROJECTL6_CS_CAPTURE) replayed on the GPU with two translations
// of its shader, the whole heap compared byte by byte afterwards. For checking a lane-local module
// (shader-recompiler translate --wave64-lane-local-list) against the emulated one on the game's real inputs before
// its program goes on the list.
//
//   csreplay <capture prefix> <a.spv> <b.spv> [--table-sgpr N] [--groups X Y Z]
//
// a.spv is the reference (the emulated module), b.spv the candidate. Each runs twice on the same input image:
// if the reference differs from itself the inputs race and nothing is decided; if it writes nothing, neither.
// The last line printed is the dispatch's summary ("SUMMARY <capture> groups ... | ... | identical"); replay_all.py
// runs every captured dispatch of a program and prints those lines.
//
// The capture (runtime: d3d12/vk/device_vk.cpp, cs_capture.comp): <prefix>push.bin (32 user-data dwords, heap_base,
// code_base), table.bin (16 V#s of 16 bytes), v<i>.bin (the bytes at V# i's base), info.txt, and where the runtime
// writes them v<i>_after.bin (the same bytes after the game's own dispatch). The heap image: no title window (every
// VA an arena offset, the arena the heap), the table at 0x20000 with each V#'s base moved to its bytes' place,
// user_data[N] pointing at it. V#s whose captured bytes overlap in the title's memory stay one piece.
//
// Build: build.cmd (cl, the Vulkan SDK, runtime/vk/vulkan_bindless.h). Derived from the exab2 A/B tool.
// Never run while the game runs: it takes the GPU.
#define NOMINMAX
#include "vulkan_bindless.h"
#include <windows.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <algorithm>
#include <string>
#include <vector>

#define FNS(X)                                                                                                         \
    X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) X(vkGetPhysicalDeviceFeatures2) X(vkCreateDevice)   \
    X(vkGetPhysicalDeviceMemoryProperties) X(vkGetDeviceProcAddr)
#define DFNS(X)                                                                                                        \
    X(vkCreatePipelineLayout) X(vkCreateShaderModule) X(vkCreateComputePipelines) X(vkDestroyPipeline)                \
    X(vkDestroyShaderModule) X(vkCreateCommandPool) X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer)               \
    X(vkEndCommandBuffer) X(vkCmdBindPipeline) X(vkCmdDispatch) X(vkQueueSubmit) X(vkDeviceWaitIdle)                  \
    X(vkGetDeviceQueue) X(vkResetCommandBuffer) X(vkCreateBuffer) X(vkGetBufferMemoryRequirements)                   \
    X(vkAllocateMemory) X(vkBindBufferMemory) X(vkGetBufferDeviceAddress) X(vkCmdFillBuffer)                         \
    X(vkCmdPipelineBarrier) X(vkCmdBindDescriptorSets) X(vkCmdPushConstants) X(vkCreateFence) X(vkWaitForFences)      \
    X(vkResetFences) X(vkMapMemory) X(vkCmdCopyBuffer)
#define DECL(x) static PFN_##x x##_p = nullptr;
DECL(vkCreateInstance)
FNS(DECL)
DFNS(DECL)
static PFN_vkGetInstanceProcAddr gipa;

static std::uint32_t find_type(const VkPhysicalDeviceMemoryProperties& mem, std::uint32_t bits, VkMemoryPropertyFlags want) {
    for (std::uint32_t t = 0; t < mem.memoryTypeCount; ++t)
        if ((bits & (1u << t)) && (mem.memoryTypes[t].propertyFlags & want) == want) return t;
    return ~0u;
}


// ---- the capture ---------------------------------------------------------------------------------------------
static std::vector<std::uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(f)), {});
}

// One V# of the captured table and the bytes captured at its base.
struct Vsharp {
    std::uint32_t w[4] = {};
    std::uint64_t base = 0;   // the console VA: w0 | (w1 & 0xffff) << 32
    std::uint64_t size = 0;   // stride * records (records when the stride is 0)
    std::vector<std::uint8_t> bytes;
    std::uint64_t at = 0;     // where its base is in the replay heap
};
// Captured bytes that overlap in the title's memory stay one piece of the replay heap, so V#s that alias still do.
struct Region {
    std::uint64_t base = 0;
    std::vector<std::uint8_t> bytes;
    std::vector<unsigned> members;
    std::uint64_t at = 0;
};
struct Capture {
    std::string prefix, a, b;
    unsigned table_sgpr = 5;  // PROJECTL6_CS_CAPTURE reads the table at user_data[5] unless told otherwise
    std::uint32_t groups[3] = {1, 1, 1};
    bool groups_given = false;
    std::vector<std::uint8_t> push, table;
    Vsharp v[16];
};
static const std::uint32_t kTableAt = 0x20000;        // the table's copy in the replay heap
static const std::uint64_t kFirstRegion = 0x100000;   // the V#s' bytes from here, 64 KiB apart at least

static int usage() {
    std::puts("csreplay <capture prefix> <a.spv> <b.spv> [--table-sgpr N] [--groups X Y Z]\n"
              "  <capture prefix>: ...\\cscap\\003_lib_cs_01009_ (push.bin, table.bin, v<i>.bin, info.txt,\n"
              "  optional v<i>_after.bin). Runs a.spv (the reference) and b.spv twice each on the captured inputs\n"
              "  and compares the whole heap byte by byte. Exit 0: identical; 1: different; 3: undecided.");
    return 2;
}

int main(int argc, char** argv) {
    if (argc < 4) return usage();
    Capture cap;
    cap.prefix = argv[1];
    cap.a = argv[2];
    cap.b = argv[3];
    for (int i = 4; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--table-sgpr") && i + 1 < argc) {
            cap.table_sgpr = unsigned(std::atoi(argv[++i])) & 31;
        } else if (!std::strcmp(argv[i], "--groups") && i + 3 < argc) {
            for (int k = 0; k < 3; ++k) cap.groups[k] = std::uint32_t(std::atoi(argv[++i]));
            cap.groups_given = true;
        } else {
            return usage();
        }
    }
    cap.push = read_file(cap.prefix + "push.bin");
    cap.table = read_file(cap.prefix + "table.bin");
    if (cap.push.size() < 128 || cap.table.size() < 256) {
        std::printf("%spush.bin (%zu bytes, 144 expected) or table.bin (%zu, 256 expected) is missing or short\n",
                    cap.prefix.c_str(), cap.push.size(), cap.table.size());
        return 2;
    }
    if (!cap.groups_given) {
        // "groups: 3 x 1 x 1" in info.txt (the dispatch's group counts).
        const std::vector<std::uint8_t> info = read_file(cap.prefix + "info.txt");
        const std::string text(info.begin(), info.end());
        for (std::size_t at = text.find("groups"); at != std::string::npos; at = text.find("groups", at + 1)) {
            unsigned x, y, z;
            if (std::sscanf(text.c_str() + at, "groups: %u x %u x %u", &x, &y, &z) == 3 ||
                std::sscanf(text.c_str() + at, "groups %u x %u x %u", &x, &y, &z) == 3) {
                cap.groups[0] = x, cap.groups[1] = y, cap.groups[2] = z;
                cap.groups_given = true;
                break;
            }
        }
        if (!cap.groups_given) std::puts("no group counts in info.txt (\"groups: X x Y x Z\"): 1 x 1 x 1 (--groups)");
    }
    // The V#s and the bytes captured at each.
    std::vector<Region> regions;
    for (unsigned v = 0; v < 16; ++v) {
        Vsharp& s = cap.v[v];
        std::memcpy(s.w, cap.table.data() + v * 16, 16);
        s.base = std::uint64_t(s.w[0]) | (std::uint64_t(s.w[1] & 0xffffu) << 32);
        const std::uint32_t stride = (s.w[1] >> 16) & 0x3fffu;
        s.size = stride ? std::uint64_t(s.w[2]) * stride : s.w[2];
        s.bytes = read_file(cap.prefix + "v" + std::to_string(v) + ".bin");
        if (!(s.w[0] | s.w[1] | s.w[2] | s.w[3])) s.bytes.clear();  // an empty slot of the table
        if (s.bytes.empty()) continue;
        std::printf("V#%-2u base 0x%llx stride %u records %u: %llu bytes, %zu captured%s\n", v,
                    static_cast<unsigned long long>(s.base), stride, s.w[2], static_cast<unsigned long long>(s.size),
                    s.bytes.size(), s.bytes.size() < s.size ? " (TRUNCATED: reads past it see zeros)" : "");
        regions.push_back({s.base, s.bytes, {v}, 0});
    }
    // Merge what overlaps (the same title memory seen through two V#s).
    std::sort(regions.begin(), regions.end(), [](const Region& x, const Region& y) { return x.base < y.base; });
    std::vector<Region> merged;
    for (Region& r : regions) {
        if (!merged.empty() && r.base < merged.back().base + merged.back().bytes.size()) {
            Region& m = merged.back();
            const std::uint64_t off = r.base - m.base;
            if (off + r.bytes.size() > m.bytes.size()) m.bytes.resize(off + r.bytes.size());
            std::uint64_t clash = 0;
            for (std::size_t i = 0; i < r.bytes.size(); ++i) {
                // Both captures are of the same moment: the bytes agree unless one is a slot's stale table words.
                if (off + i < m.bytes.size() && m.bytes[off + i] != r.bytes[i] && m.bytes[off + i] != 0) ++clash;
                m.bytes[off + i] = r.bytes[i];
            }
            if (clash) std::printf("  V#%u overlaps V#%u with %llu different bytes\n", r.members[0], m.members[0],
                                   static_cast<unsigned long long>(clash));
            m.members.push_back(r.members[0]);
        } else {
            merged.push_back(std::move(r));
        }
    }
    regions = std::move(merged);
    std::uint64_t next = kFirstRegion;
    for (Region& r : regions) {
        r.at = next;
        next = (next + r.bytes.size() + 0x10000 + 0xffff) & ~0xffffull;  // a 64 KiB gap of zeros after each
        for (unsigned v : r.members) cap.v[v].at = r.at + (cap.v[v].base - r.base);
    }
    const VkDeviceSize heap_size = std::max<std::uint64_t>(64ull << 20, (next + (1ull << 20) + 0xfffff) & ~0xfffffull);
    if (heap_size > (2ull << 30)) {
        std::printf("the capture needs a %llu MiB heap: over the 2 GiB this tool allows\n",
                    static_cast<unsigned long long>(heap_size >> 20));
        return 2;
    }
    // The input image: the title-window header (no window: every VA is an arena offset, the arena is the heap),
    // the table with each V#'s base moved to where its bytes are, and the bytes.
    std::vector<std::uint8_t> image(heap_size, 0);
    {
        const std::uint64_t header[3] = {0, 0, 0};
        std::memcpy(image.data() + 0xFFE0, header, sizeof header);
        const std::uint32_t arena = std::uint32_t(std::min<std::uint64_t>(heap_size, 0xffff0000ull));
        std::memcpy(image.data() + 0xFFF8, &arena, 4);
        std::memcpy(image.data() + kTableAt, cap.table.data(), 256);
        for (unsigned v = 0; v < 16; ++v) {
            if (cap.v[v].bytes.empty()) continue;
            const std::uint32_t w0 = std::uint32_t(cap.v[v].at), w1 = cap.v[v].w[1] & 0xffff0000u;
            std::memcpy(image.data() + kTableAt + v * 16, &w0, 4);
            std::memcpy(image.data() + kTableAt + v * 16 + 4, &w1, 4);
        }
        for (const Region& r : regions) std::memcpy(image.data() + r.at, r.bytes.data(), r.bytes.size());
    }
    std::printf("heap %llu MiB, %zu regions, table at 0x%x through s%u, groups %u x %u x %u\n",
                static_cast<unsigned long long>(heap_size >> 20), regions.size(), kTableAt, cap.table_sgpr,
                cap.groups[0], cap.groups[1], cap.groups[2]);

    // ---- the device (as exab2) -----------------------------------------------------------------------------------
    HMODULE lib = LoadLibraryA("vulkan-1.dll");
    gipa = (PFN_vkGetInstanceProcAddr)GetProcAddress(lib, "vkGetInstanceProcAddr");
    vkCreateInstance_p = (PFN_vkCreateInstance)gipa(nullptr, "vkCreateInstance");
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance;
    if (vkCreateInstance_p(&ici, nullptr, &instance) != VK_SUCCESS) return 1;
#define LI(x) x##_p = (PFN_##x)gipa(instance, #x);
    FNS(LI)
    std::uint32_t n = 0;
    vkEnumeratePhysicalDevices_p(instance, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices_p(instance, &n, pds.data());
    VkPhysicalDevice pd = pds[0];
    for (auto p : pds) {
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties_p(p, &pr);
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) pd = p;
    }
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR exf{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &exf};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    vkGetPhysicalDeviceFeatures2_p(pd, &f2);
    f2.features.robustBufferAccess = VK_FALSE;
    f13.robustImageAccess = VK_FALSE;
    float prio = 1;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueFamilyIndex = 0;
    q.queueCount = 1;
    q.pQueuePriorities = &prio;
    const char* exts[] = {VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &q;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = exts;
    VkDevice dev;
    if (vkCreateDevice_p(pd, &dci, nullptr, &dev) != VK_SUCCESS) return 1;
#define LD(x) x##_p = (PFN_##x)vkGetDeviceProcAddr_p(dev, #x);
    DFNS(LD)
    auto getProps = (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr_p(dev, "vkGetPipelineExecutablePropertiesKHR");
    auto getStats = (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr_p(dev, "vkGetPipelineExecutableStatisticsKHR");
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties_p(pd, &mem);
    pl6::BindlessFeatures bf;
    bf.update_after_bind = f12.descriptorBindingSampledImageUpdateAfterBind;
    bf.partially_bound = false;
    pl6::BindlessSet set(vkGetDeviceProcAddr_p, dev, mem, bf);
    if (!set.ok()) {
        std::puts("bindless set failed");
        return 1;
    }
    const auto make_buffer = [&](VkBufferUsageFlags usage, VkMemoryPropertyFlags want, bool bda, VkBuffer& b,
                                 VkDeviceMemory& m) -> bool {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = heap_size;
        bci.usage = usage;
        vkCreateBuffer_p(dev, &bci, nullptr, &b);
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements_p(dev, b, &req);
        VkMemoryAllocateFlagsInfo maf{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        maf.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, bda ? &maf : nullptr};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = find_type(mem, req.memoryTypeBits, want);
        if (mai.memoryTypeIndex == ~0u || vkAllocateMemory_p(dev, &mai, nullptr, &m) != VK_SUCCESS) return false;
        vkBindBufferMemory_p(dev, b, m, 0);
        return true;
    };
    VkBuffer heap, stage;
    VkDeviceMemory heap_mem, stage_mem;
    if (!make_buffer(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                         VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true, heap, heap_mem) ||
        !make_buffer(VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false, stage,
                     stage_mem))
        return 1;
    VkBufferDeviceAddressInfo bai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bai.buffer = heap;
    const VkDeviceAddress heap_va = vkGetBufferDeviceAddress_p(dev, &bai);
    std::uint32_t* host = nullptr;
    vkMapMemory_p(dev, stage_mem, 0, heap_size, 0, reinterpret_cast<void**>(&host));

    VkDescriptorSetLayout sl = set.layout();
    VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 144};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.setLayoutCount = 1;
    lci.pSetLayouts = &sl;
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &push;
    VkPipelineLayout layout;
    vkCreatePipelineLayout_p(dev, &lci, nullptr, &layout);
    VkQueue queue;
    vkGetDeviceQueue_p(dev, 0, 0, &queue);
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cpool;
    vkCreateCommandPool_p(dev, &cpi, nullptr, &cpool);
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = cpool;
    cai.commandBufferCount = 1;
    VkCommandBuffer cb;
    vkAllocateCommandBuffers_p(dev, &cai, &cb);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    vkCreateFence_p(dev, &fci, nullptr, &fence);
    const auto run = [&](const char* what, auto record) -> bool {
        vkResetCommandBuffer_p(cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer_p(cb, &bi);
        record();
        vkEndCommandBuffer_p(cb);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        vkResetFences_p(dev, 1, &fence);
        VkResult r = vkQueueSubmit_p(queue, 1, &si, fence);
        if (r == VK_SUCCESS) r = vkWaitForFences_p(dev, 1, &fence, VK_TRUE, 60ull * 1000000000ull);
        if (r != VK_SUCCESS) std::printf("  %s: result %d\n", what, int(r));
        return r == VK_SUCCESS;
    };
    const auto barrier = [&] {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                           VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier_p(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                               nullptr, 0, nullptr);
    };
    if (!run("fallback init", [&] { set.record_fallback_init(cb); })) return 3;

    // ---- the two modules -------------------------------------------------------------------------------------
    struct UserData {
        std::uint32_t s[32];
        std::uint64_t heap_base;
        std::uint64_t code_base;
    } ud{};
    std::memcpy(ud.s, cap.push.data(), sizeof ud.s);
    ud.s[cap.table_sgpr] = kTableAt;
    ud.heap_base = heap_va;
    ud.code_base = heap_va;
    VkDescriptorSet ds = set.set();
    const auto build = [&](const char* path, VkPipeline& pipe) -> bool {
        std::vector<std::uint32_t> words;
        std::ifstream f(path, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(f)), {});
        words.resize(bytes.size() / 4);
        std::memcpy(words.data(), bytes.data(), words.size() * 4);
        VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mci.codeSize = words.size() * 4;
        mci.pCode = words.data();
        VkShaderModule module;
        if (words.empty() || vkCreateShaderModule_p(dev, &mci, nullptr, &module) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pci.stage.module = module;
        pci.stage.pName = "main";
        pci.layout = layout;
        const auto t0 = std::chrono::steady_clock::now();
        const VkResult cr = vkCreateComputePipelines_p(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe);
        std::printf("%s: %zu words, build %.1f s, result %d\n", path, words.size(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), int(cr));
        return cr == VK_SUCCESS;
    };
    // One run: the input image up, the dispatch, the whole heap back.
    const auto replay = [&](VkPipeline pipe, std::vector<std::uint8_t>& out, double& ms) -> bool {
        std::memcpy(host, image.data(), heap_size);
        if (!run("upload", [&] {
                VkBufferCopy c{0, 0, heap_size};
                vkCmdCopyBuffer_p(cb, stage, heap, 1, &c);
                barrier();
            }))
            return false;
        const auto d0 = std::chrono::steady_clock::now();
        const bool ok = run("dispatch", [&] {
            vkCmdBindPipeline_p(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets_p(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants_p(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof ud, &ud);
            vkCmdDispatch_p(cb, cap.groups[0], cap.groups[1], cap.groups[2]);
            barrier();
            VkBufferCopy c{0, 0, heap_size};
            vkCmdCopyBuffer_p(cb, heap, stage, 1, &c);
        });
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d0).count();
        out.assign(reinterpret_cast<const std::uint8_t*>(host), reinterpret_cast<const std::uint8_t*>(host) + heap_size);
        return ok;
    };
    // Where a heap offset is: the V#s whose bytes hold it.
    const auto where = [&](std::uint64_t at) {
        std::string s;
        for (const Region& r : regions)
            if (at >= r.at && at < r.at + r.bytes.size())
                for (unsigned v : r.members) {
                    char t[96];
                    std::snprintf(t, sizeof t, "%sV#%u + 0x%llx", s.empty() ? "" : ", ", v,
                                  static_cast<unsigned long long>(at - r.at + r.base - cap.v[v].base));
                    s += t;
                }
        if (s.empty()) s = at >= kTableAt && at < kTableAt + 256 ? "the table" : "outside every V#";
        return s;
    };
    const auto diff = [&](const char* what, const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
        std::uint64_t n = 0;
        for (std::uint64_t i = 0; i < heap_size; ++i)
            if (a[i] != b[i] && n++ < 8)
                std::printf("    %s: heap 0x%llx (%s): %02x != %02x\n", what, static_cast<unsigned long long>(i),
                            where(i).c_str(), a[i], b[i]);
        std::printf("  %s: %llu bytes differ\n", what, static_cast<unsigned long long>(n));
        return n;
    };
    VkPipeline pipe_a = VK_NULL_HANDLE, pipe_b = VK_NULL_HANDLE;
    if (!build(cap.a.c_str(), pipe_a) || !build(cap.b.c_str(), pipe_b)) return 5;
    std::vector<std::uint8_t> a1, a2, b1, b2;
    double ms[4] = {};
    if (!replay(pipe_a, a1, ms[0]) || !replay(pipe_a, a2, ms[1]) || !replay(pipe_b, b1, ms[2]) ||
        !replay(pipe_b, b2, ms[3]))
        return 7;
    std::uint64_t written_a = 0, written_b = 0;
    for (std::uint64_t i = 0; i < heap_size; ++i) {
        written_a += a1[i] != image[i];
        written_b += b1[i] != image[i];
    }
    std::printf("A: %llu bytes written, %.1f / %.1f ms\nB: %llu bytes written, %.1f / %.1f ms\n",
                static_cast<unsigned long long>(written_a), ms[0], ms[1], static_cast<unsigned long long>(written_b),
                ms[2], ms[3]);
    const std::uint64_t aa = diff("A run 1 vs A run 2", a1, a2);
    const std::uint64_t bb = diff("B run 1 vs B run 2", b1, b2);
    const std::uint64_t ab = diff("A vs B", a1, b1);
    // The game's own result (the capture after the dispatch), where the capture has it.
    std::uint64_t after_bytes = 0, after_diff = 0;
    for (unsigned v = 0; v < 16; ++v) {
        const std::vector<std::uint8_t> after = read_file(cap.prefix + "v" + std::to_string(v) + "_after.bin");
        if (after.empty() || cap.v[v].bytes.empty()) continue;
        const std::uint64_t at = cap.v[v].at;
        for (std::uint64_t i = 0; i < after.size() && at + i < heap_size; ++i) {
            ++after_bytes;
            if (a1[at + i] != after[i] && after_diff++ < 8)
                std::printf("    A vs the game: V#%u + 0x%llx: %02x != %02x\n", v, static_cast<unsigned long long>(i),
                            a1[at + i], after[i]);
        }
    }
    if (after_bytes)
        std::printf("  A vs the game's result: %llu of %llu bytes differ\n", static_cast<unsigned long long>(after_diff),
                    static_cast<unsigned long long>(after_bytes));
    vkDeviceWaitIdle_p(dev);
    // One line a dispatch: what ran, what each module wrote, the verdict.
    const char* verdict = aa ? "undecided (the reference differs from itself: the inputs race)"
                          : !written_a ? "undecided (the reference wrote nothing)"
                          : (ab || bb) ? "DIFFERENT"
                                       : "identical";
    std::string name = cap.prefix;
    if (const std::size_t cut = name.find_last_of("\\/"); cut != std::string::npos) name = name.substr(cut + 1);
    std::printf("SUMMARY %s groups %u x %u x %u | A wrote %llu bytes, B wrote %llu | A/A %llu, B/B %llu, A/B %llu bytes "
                "differ | %s\n",
                name.c_str(), cap.groups[0], cap.groups[1], cap.groups[2], static_cast<unsigned long long>(written_a),
                static_cast<unsigned long long>(written_b), static_cast<unsigned long long>(aa),
                static_cast<unsigned long long>(bb), static_cast<unsigned long long>(ab), verdict);
    return aa || !written_a ? 3 : (ab || bb) ? 1 : 0;
}
