// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 23720-23963):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: PROJECTL6_VRAM_MIRROR (phase 1 mirror).
// Preceded by: diag/diag_watch_capture.inc.
// ---- PROJECTL6_VRAM_MIRROR (step 1: per dispatch copy-in / copy-out; notes agents\X2_vram_mirror.md) ----------------
// Y2 (csreplay2): lib_cs_01330 takes 0.072 ms with its heap in VRAM and 43.8 ms with it imported from system RAM, as
// the title window imports it: the shader's reads of the big read-mostly V# buffers cross PCIe one latency at a time.
// For a listed program each dispatch gets, recorded in its own command list around it (d3d12/com/d3d12_com.cpp):
//   mode 1  the variant page table = the main one (the span of entries ever set; the whole table on first use)
//   mode 2  each listed page copied into the pool and a shadow, its variant entry -> the pool copy, the window header
//           (heap offset 0xFFE0) -> the variant table
//   the dispatch (every title-window access of it, through any V#, root address or loaded pointer, reads the copy)
//   mode 4  header -> the main table, the dwords that differ from the shadow written back to the page, the variant
//           entry restored
// with a barrier after each. Exact as long as nothing else writes those pages while the dispatch runs (another queue
// would write the copy, and its changes are written back too; a CPU write to a dword the dispatch also changed is
// lost). Not redirected: Vulkan descriptors that name an import's VkBuffer directly (typed buffer views, the root
// arguments the runtime binds as VkBuffers) still read the import; the heap arena (VAs < 4 GiB) is not in the window.
// PROJECTL6_VRAM_MIRROR_MB (default 128): the pool (and as much again for the shadow), device-local.
// PROJECTL6_VRAM_MIRROR_MAX_MB (default 32): pages one dispatch mirrors at most (the smallest V#s first; the rest stay on
// the import, which is still exact).
namespace {
const std::uint32_t kVramMirrorWords[] = {
#include "../../vk/shaders/cs_vram_mirror.spv.inc"
};
struct VramMirror {
    std::mutex mutex;
    bool tried = false, ok = false;
    VkShaderModule module = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkBuffer slots = VK_NULL_HANDLE, pool = VK_NULL_HANDLE, shadow = VK_NULL_HANDLE, variant = VK_NULL_HANDLE;
    VkDeviceMemory slots_memory = VK_NULL_HANDLE, pool_memory = VK_NULL_HANDLE, shadow_memory = VK_NULL_HANDLE,
                   variant_memory = VK_NULL_HANDLE;
    volatile std::uint8_t* mapped = nullptr;
    std::uint64_t slots_address = 0, pool_address = 0, shadow_address = 0, variant_address = 0;
    std::uint64_t pool_bytes = 0, max_pages = 0, slot_bytes = 0;
    std::uint64_t window_base = 0, window_size = 0;
    static constexpr std::uint32_t kSlots = 256;
    static constexpr std::uint64_t kControl = 0x100;  // the first 256 bytes: the span words
    struct Slot {
        std::uint64_t hash = 0, pool_first = 0, pool_pages = 0;
        bool used = false;
    };
    std::array<Slot, kSlots> slot{};
    std::unordered_map<std::uint64_t, std::uint32_t> by_hash;
    std::uint32_t next_slot = 0;
    std::uint64_t pool_next = 0;  // pages
    bool variant_used = false;
    // Totals (the period line) and per program (its first lines).
    std::uint64_t dispatches = 0, pages = 0, reused = 0, refused = 0, truncated = 0;
    ULONGLONG period_start = 0;
    std::unordered_map<std::uintptr_t, unsigned> shown;
};
VramMirror g_vram_mirror;

std::uint64_t mirror_env_mb(const char* name, std::uint64_t fallback, std::uint64_t lo, std::uint64_t hi) {
    char v[32] = {};
    const DWORD n = pl6_env::GetA(name, v, sizeof v);
    const std::uint64_t mb = n && n < sizeof v ? std::strtoull(v, nullptr, 10) : fallback;
    return std::clamp<std::uint64_t>(mb ? mb : fallback, lo, hi);
}

// The mirror's pipeline, buffers and the window it redirects. g_vram_mirror.mutex held.
bool vram_mirror_setup(DeviceState* device) {
    VramMirror& m = g_vram_mirror;
    if (m.tried) return m.ok;
    m.tried = true;
    {
        std::lock_guard lock(device->title_window.mutex);
        if (!device->title_window.entries || !device->title_window.table) {
            m.tried = false;  // the window comes with the first slot-133 range: try again later
            return false;
        }
        m.window_base = device->title_window.base;
        m.window_size = device->title_window.size;
    }
    auto& vk = device->context->vk;
    const VkDevice dev = device->info.device;
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = sizeof kVramMirrorWords;
    mi.pCode = kVramMirrorWords;
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pl6::ShaderUserData)};
    VkPipelineLayoutCreateInfo l{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    l.pushConstantRangeCount = 1;
    l.pPushConstantRanges = &push;
    bool ok = vk.vkCreateShaderModule(dev, &mi, nullptr, &m.module) == VK_SUCCESS &&
              vk.vkCreatePipelineLayout(dev, &l, nullptr, &m.layout) == VK_SUCCESS;
    if (ok) {
        VkComputePipelineCreateInfo p{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        p.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        p.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        p.stage.module = m.module;
        p.stage.pName = "main";
        p.layout = m.layout;
        ok = vk.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &p, nullptr, &m.pipeline) == VK_SUCCESS;
    }
    m.pool_bytes = mirror_env_mb("PROJECTL6_VRAM_MIRROR_MB", 128, 4, 4096) << 20;
    m.max_pages = std::min<std::uint64_t>(mirror_env_mb("PROJECTL6_VRAM_MIRROR_MAX_MB", 32, 1, 1024) << 4,
                                          m.pool_bytes / DeviceState::kWindowPage);
    m.slot_bytes = (0x100 + 8 * m.max_pages + 0xff) & ~std::uint64_t(0xff);
    const VkDeviceSize table_bytes = (m.window_size / DeviceState::kWindowPage) * sizeof(std::uint64_t);
    constexpr VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    void* mapped = nullptr;
    ok = ok &&
         device->make_buffer(VramMirror::kControl + VramMirror::kSlots * m.slot_bytes, storage,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m.slots,
                             m.slots_memory) &&
         vk.vkMapMemory(dev, m.slots_memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS &&
         device->make_buffer(m.pool_bytes, storage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, m.pool, m.pool_memory) &&
         device->make_buffer(m.pool_bytes, storage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, m.shadow, m.shadow_memory) &&
         device->make_buffer(table_bytes, storage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, m.variant, m.variant_memory);
    if (ok) {
        m.mapped = static_cast<volatile std::uint8_t*>(mapped);
        m.slots_address = device->device_address(m.slots);
        m.pool_address = device->device_address(m.pool);
        m.shadow_address = device->device_address(m.shadow);
        m.variant_address = device->device_address(m.variant);
        ok = m.slots_address && m.pool_address && m.shadow_address && m.variant_address;
    }
    if (ok) {
        // The span words, then published to set_entry_locked so later imports reach the GPU before it copies.
        volatile std::uint64_t* span = reinterpret_cast<volatile std::uint64_t*>(m.mapped);
        std::lock_guard lock(device->title_window.mutex);
        auto& w = device->title_window;
        span[0] = w.span_first == ~std::uint64_t(0) ? 0 : w.span_first;
        span[1] = w.span_end;
        w.span_out.store(span, std::memory_order_release);
        pl6::ComputePipeline cp{};
        cp.pipeline = m.pipeline;
        cp.layout = m.layout;
        device->context->add_pipeline(reinterpret_cast<std::uintptr_t>(&m.pipeline), cp);
    }
    m.ok = ok;
    m.period_start = GetTickCount64();
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_MIRROR %s: pool %llu MiB (+ as much for the shadow) in VRAM, %llu pages "
                 "a dispatch at most, variant page table %llu MiB, window 0x%llx + %llu GiB\n",
                 ok ? "ready" : "could not be set up (the dispatches read the import)",
                 static_cast<unsigned long long>(m.pool_bytes >> 20), static_cast<unsigned long long>(m.max_pages),
                 static_cast<unsigned long long>(table_bytes >> 20), static_cast<unsigned long long>(m.window_base),
                 static_cast<unsigned long long>(m.window_size >> 30));
    return ok;
}
}  // namespace

bool console_vram_mirror_wanted(std::uintptr_t pipeline) { return vram_mirror_wanted_impl(pipeline); }

bool console_vram_mirror_slot(std::uintptr_t pipeline, std::vector<std::uint64_t>&& pages, std::uint64_t vsharps,
                              std::uint64_t skipped, VramMirrorSlot& out) {
    DeviceState* device = DeviceState::console.load();
    if (!device) return false;
    std::string name;
    {
        VramMirrorNames& n = vram_mirror_names();
        std::lock_guard lock(n.mutex);
        const auto it = n.pipelines.find(pipeline);
        if (it == n.pipelines.end()) return false;
        name = it->second;
    }
    VramMirror& m = g_vram_mirror;
    std::lock_guard lock(m.mutex);
    if (!vram_mirror_setup(device)) return false;
    const auto refuse = [&](const char* why) {
        ++m.refused;
        unsigned& shown = m.shown[pipeline];
        if (++shown <= 4 || (shown & (shown - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_MIRROR: %s: not mirrored (%s), the dispatch reads the import "
                         "(#%u)\n", name.c_str(), why, shown);
        return false;
    };
    for (std::uint64_t& va : pages) va &= ~std::uint64_t(DeviceState::kWindowPage - 1);
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    pages.erase(std::remove_if(pages.begin(), pages.end(),
                               [&](std::uint64_t va) {
                                   return va < m.window_base || va - m.window_base >= m.window_size;
                               }),
                pages.end());
    if (pages.empty()) return refuse("no V# page in the title window");
    if (pages.size() > m.max_pages) return refuse("more pages than PROJECTL6_VRAM_MIRROR_MAX_MB");
    std::uint64_t hash = 0xcbf29ce484222325ull;
    for (const std::uint64_t va : pages) hash = (hash ^ va) * 0x100000001b3ull;
    std::uint32_t index = 0;
    bool reuse = false;
    if (const auto it = m.by_hash.find(hash); it != m.by_hash.end()) {
        index = it->second;
        reuse = true;
    } else {
        index = m.next_slot;
        m.next_slot = (m.next_slot + 1) % VramMirror::kSlots;
        VramMirror::Slot& s = m.slot[index];
        if (s.used) m.by_hash.erase(s.hash);
        // The pool's pages, a ring: a slot whose pages are given out again is no longer reused (lists already
        // recorded with it share the pages with the new one: they only conflict if both run at the same time).
        const std::uint64_t pool_pages = m.pool_bytes / DeviceState::kWindowPage;
        if (m.pool_next + pages.size() > pool_pages) m.pool_next = 0;
        const std::uint64_t first = m.pool_next, end = first + pages.size();
        m.pool_next = end;
        for (std::uint32_t k = 0; k < VramMirror::kSlots; ++k) {
            VramMirror::Slot& o = m.slot[k];
            if (k == index || !o.used || o.pool_first >= end || o.pool_first + o.pool_pages <= first) continue;
            m.by_hash.erase(o.hash);
            o.hash = 0;
        }
        s = {hash, first, pages.size(), true};
        m.by_hash[hash] = index;
        volatile std::uint8_t* at = m.mapped + VramMirror::kControl + std::uint64_t(index) * m.slot_bytes;
        volatile std::uint64_t* q = reinterpret_cast<volatile std::uint64_t*>(at);
        *reinterpret_cast<volatile std::uint32_t*>(at) = std::uint32_t(pages.size());
        q[1] = m.pool_address + first * DeviceState::kWindowPage;
        q[2] = m.shadow_address + first * DeviceState::kWindowPage;
        q[3] = m.variant_address;
        q[4] = 0;
        q[5] = m.slots_address;  // the span words at the buffer's start
        for (std::size_t i = 0; i < pages.size(); ++i) q[0x100 / 8 + i] = pages[i];
    }
    out.pipeline = reinterpret_cast<std::uintptr_t>(&m.pipeline);
    out.slot_address = m.slots_address + VramMirror::kControl + std::uint64_t(index) * m.slot_bytes;
    out.pages = std::uint32_t(pages.size());
    out.full_table = !m.variant_used;
    m.variant_used = true;
    ++m.dispatches;
    m.pages += pages.size();
    if (reuse) ++m.reused;
    if (skipped) ++m.truncated;
    unsigned& shown = m.shown[pipeline];
    const std::uint64_t kib = pages.size() * (DeviceState::kWindowPage >> 10);
    if (++shown <= 4 || (shown & (shown - 1)) == 0)
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_MIRROR: %s: %zu pages mirrored (%llu KiB in, up to %llu KiB back: "
                     "the changed dwords), pool %llu MiB; %llu V#s, %llu left on the import (budget)%s (#%u)\n",
                     name.c_str(), pages.size(), static_cast<unsigned long long>(kib),
                     static_cast<unsigned long long>(kib), static_cast<unsigned long long>(m.pool_bytes >> 20),
                     static_cast<unsigned long long>(vsharps), static_cast<unsigned long long>(skipped),
                     reuse ? ", slot reused" : "", shown);
    const ULONGLONG now = GetTickCount64();
    if (now - m.period_start >= 10000) {
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_MIRROR period %.1f s: %llu dispatches mirrored (%llu slots reused), "
                     "%llu pages (%llu MiB copied in), %llu refused, %llu with V#s left on the import\n",
                     double(now - m.period_start) / 1000.0, static_cast<unsigned long long>(m.dispatches),
                     static_cast<unsigned long long>(m.reused), static_cast<unsigned long long>(m.pages),
                     static_cast<unsigned long long>((m.pages * DeviceState::kWindowPage) >> 20),
                     static_cast<unsigned long long>(m.refused), static_cast<unsigned long long>(m.truncated));
        m.dispatches = m.pages = m.reused = m.refused = m.truncated = 0;
        m.period_start = now;
    }
    return true;
}

