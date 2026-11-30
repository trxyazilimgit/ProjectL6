// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 22505-23719):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: render-target watch, CS guard, CS capture and merged captures.
// Preceded by: d3d12/vk/console_bridge_a.inc.
// PROJECTL6_RT_TABLE_WATCH (d3d12_com.h): the watched render targets' title pages and sizes, and how many events each
// has logged.
namespace {
struct RtWatch {
    const std::uint8_t* address = nullptr;
    std::size_t bytes = 0;
    unsigned events = 0;
    bool first_srv = false;
    bool replayed = false;  // its first replayed draw was logged
};
std::mutex& rt_watch_mutex() {
    static std::mutex m;
    return m;
}
std::unordered_map<std::uintptr_t, RtWatch>& rt_watches() {
    static std::unordered_map<std::uintptr_t, RtWatch> m;
    return m;
}
// Nonzero bytes in [p, p + n), or -1 when the pages cannot be read. No C++ objects: __try.
long long count_nonzero_title_bytes(const std::uint8_t* p, std::size_t n) {
    __try {
        long long k = 0;
        for (std::size_t i = 0; i < n; ++i) k += p[i] != 0;
        return k;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return -1;
    }
}
}  // namespace

void console_rt_watch_add(ID3D12Resource* texture, const void* address) {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_RT_TABLE_WATCH", v, sizeof v) && v[0] == '0');
    }();
    if (!on || !texture || !address) return;
    const D3D12_RESOURCE_DESC d = texture->GetDesc();
    const pl6::BlockFormat block = footprint_block(vulkan_format(d.Format, false), VK_IMAGE_ASPECT_COLOR_BIT);
    const std::size_t bytes = std::size_t(d.Width) * d.Height * (block.bytes ? block.bytes : 4);
    // PROJECTL6_E5_RENDER_TARGET: the 1920x1080 R9G9B9E5 target (8 MB) is watched too: its draws report REPLAYED / DROPPED.
    if (bytes > (std::size_t(4) << 20) && d.Format != DXGI_FORMAT_R9G9B9E5_SHAREDEXP) return;
    const std::uintptr_t id = reinterpret_cast<std::uintptr_t>(texture);
    {
        std::lock_guard lock(rt_watch_mutex());
        const unsigned n = g_rt_watch_count.load(std::memory_order_relaxed);
        if (n >= 32 || rt_watches().count(id)) return;
        rt_watches()[id] = RtWatch{static_cast<const std::uint8_t*>(address), bytes, 0, false};
        g_rt_watch[n].store(id, std::memory_order_relaxed);
        g_rt_watch_count.store(n + 1, std::memory_order_release);
    }
    console_rt_watch_event(id, "created (title-placed render target)", "");
}

void console_rt_watch_event(std::uintptr_t id, const char* what, const std::string& detail) {
    RtWatch w;
    {
        std::lock_guard lock(rt_watch_mutex());
        const auto it = rt_watches().find(id);
        if (it == rt_watches().end() || it->second.events >= 24) return;
        ++it->second.events;
        w = it->second;
    }
    const D3D12_RESOURCE_DESC d = reinterpret_cast<ID3D12Resource*>(id)->GetDesc();
    const long long nonzero = count_nonzero_title_bytes(w.address, w.bytes);
    std::fprintf(stderr, "[rt] rt-watch: %.1f s: texture 0x%llx %llux%u format %d at %p: %s%s%s; title pages: %lld of "
                 "%zu bytes nonzero\n",
                 double(GetTickCount64()) / 1000.0, static_cast<unsigned long long>(id),
                 static_cast<unsigned long long>(d.Width), d.Height, int(d.Format), static_cast<const void*>(w.address),
                 what, detail.empty() ? "" : " ", detail.c_str(), nonzero, w.bytes);
}

// pl6::replay_draw_outcome_hook: every draw the replay drops for an unresolved pipeline or buffer is logged (the
// first 64, then powers of two) with the reason, the pipeline's shaders, the render targets and the time; a watched
// render target gets "draw DROPPED: <reason>" or, for its first replayed draw, "first draw REPLAYED" on its rt-watch
// line (the title-page count there is the CPU's view; the GPU's writes are in the Vulkan image).
void replay_draw_outcome(const pl6::Draw& draw, const char* dropped, int line) {
    g_draw_outcome.dropped.store(dropped, std::memory_order_relaxed);
    g_draw_outcome.line.store(line, std::memory_order_relaxed);
    g_draw_outcome.seq.fetch_add(1, std::memory_order_release);
    const unsigned targets = draw.views ? std::min<unsigned>(draw.views->render_target_count, 8) : 0;
    if (dropped) {
        static std::atomic<unsigned> count{0};
        const unsigned n = count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 64 || (n & (n - 1)) == 0) {
            std::string rts;
            for (unsigned k = 0; k < targets; ++k) {
                const std::uintptr_t id = draw.views->render_targets[k].resource;
                if (!id) continue;
                const D3D12_RESOURCE_DESC d = reinterpret_cast<ID3D12Resource*>(id)->GetDesc();
                char t[96];
                std::snprintf(t, sizeof t, " rt%u 0x%llx %llux%u fmt %d", k, static_cast<unsigned long long>(id),
                              static_cast<unsigned long long>(d.Width), d.Height, int(d.Format));
                rts += t;
            }
            if (draw.depth.resource) {
                const D3D12_RESOURCE_DESC d = reinterpret_cast<ID3D12Resource*>(draw.depth.resource)->GetDesc();
                char t[96];
                std::snprintf(t, sizeof t, " depth 0x%llx %llux%u fmt %d",
                              static_cast<unsigned long long>(draw.depth.resource),
                              static_cast<unsigned long long>(d.Width), d.Height, int(d.Format));
                rts += t;
            }
            std::fprintf(stderr, "[rt] replay: draw DROPPED #%u at %.1f s (vulkan_replay.h:%d): %s; pipeline %p [%s];%s\n",
                         n, double(GetTickCount64()) / 1000.0, line, dropped && *dropped ? dropped : "?",
                         reinterpret_cast<void*>(draw.pipeline), console_pipeline_info(draw.pipeline).c_str(),
                         rts.empty() ? " no targets" : rts.c_str());
        }
    }
    if (!g_rt_watch_count.load(std::memory_order_relaxed)) return;
    for (unsigned k = 0; k < targets; ++k) {
        const std::uintptr_t id = draw.views->render_targets[k].resource;
        if (!id || !rt_watched(id)) continue;
        if (dropped) {
            console_rt_watch_event(id, "draw DROPPED:", std::string(dropped) + " [" + console_pipeline_info(draw.pipeline) + "]");
            continue;
        }
        {
            std::lock_guard lock(rt_watch_mutex());
            const auto it = rt_watches().find(id);
            if (it == rt_watches().end() || it->second.replayed) continue;
            it->second.replayed = true;
        }
        console_rt_watch_event(id, "first draw REPLAYED (prepared for the GPU)",
                               "rt" + std::to_string(k) + " [" + console_pipeline_info(draw.pipeline) + "]");
    }
}

// The first shader-resource view of a watched render target (CreateShaderResourceView).
void console_rt_watch_srv(std::uintptr_t id) {
    {
        std::lock_guard lock(rt_watch_mutex());
        const auto it = rt_watches().find(id);
        if (it == rt_watches().end() || it->second.first_srv) return;
        it->second.first_srv = true;
    }
    console_rt_watch_event(id, "first shader-resource view", "");
}

ID3D12Resource* console_ds_shadow(ID3D12Resource* real, unsigned plane) {
    if (!real || !g_ds_shadow_count.load(std::memory_order_relaxed)) return nullptr;
    const Resource* r = Resource::from<Resource>(real);
    return r ? r->ds_shadow(plane) : nullptr;
}

// PROJECTL6_DEPTH_UAV, for the frame dump: what last fed `real`'s depth plane (null: not a shadowed texture).
const char* console_depth_shadow_feed(ID3D12Resource* real, std::uint64_t& to_real, std::uint64_t& to_shadow) {
    if (!real || !g_ds_shadow_count.load(std::memory_order_relaxed)) return nullptr;
    DeviceState* device = DeviceState::console.load();
    if (!device || !device->context) return nullptr;
    return device->context->depth_shadow_feed(resource_id(real), to_real, to_shadow);
}

std::string console_pipeline_info(std::uintptr_t id) {
    {
        std::lock_guard lock(pipeline_info_mutex());
        const auto it = pipeline_info().find(id);
        if (it != pipeline_info().end()) return it->second;
    }
    return console_compute_name(id);  // a compute pipeline: its library name, or "?"
}

bool console_pipeline_loops_on_cbuffer(std::uintptr_t id) {
    return console_pipeline_loop_kind(id) != 0;
}

// ---- The GPU-side hang guard (vk/shaders/cs_guard.comp) --------------------------------------------------------
// One per process (the console device): the guard pipeline, registered with the context under the address of
// `pipeline`, and a host-visible buffer of 16-byte indirect-dispatch slots (offset 0: the counter of zeroed
// dispatches). PROJECTL6_CS_GPU_GUARD=0 turns it off.
namespace {
const std::uint32_t kCsGuardWords[] = {
#include "../vk/shaders/cs_guard.spv.inc"
};
struct CsGuard {
    std::mutex mutex;
    bool tried = false, ok = false;
    VkShaderModule module = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    volatile std::uint32_t* mapped = nullptr;
    VkDeviceAddress address = 0;
    pl6::ResourceBinding binding{};
    std::uint32_t next = 0, logged_zeroed = 0;
    std::uint64_t used = 0;
    static constexpr std::uint32_t kBytes = 1u << 20, kFirst = 256, kSlot = 16;
} g_cs_guard;
}  // namespace

bool console_cs_guard_slot(CsGuardSlot& out) {
    static const bool on = [] {
        const char* v = pl6_env::getenv("PROJECTL6_CS_GPU_GUARD");
        return !v || v[0] != '0';
    }();
    DeviceState* device = DeviceState::console.load();
    if (!on || !device) return false;
    CsGuard& g = g_cs_guard;
    std::lock_guard lock(g.mutex);
    if (!g.tried) {
        g.tried = true;
        auto& vk = device->context->vk;
        const VkDevice dev = device->info.device;
        VkShaderModuleCreateInfo m{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        m.codeSize = sizeof kCsGuardWords;
        m.pCode = kCsGuardWords;
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pl6::ShaderUserData)};
        VkPipelineLayoutCreateInfo l{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        l.pushConstantRangeCount = 1;
        l.pPushConstantRanges = &push;
        void* mapped = nullptr;
        bool ok = vk.vkCreateShaderModule(dev, &m, nullptr, &g.module) == VK_SUCCESS &&
                  vk.vkCreatePipelineLayout(dev, &l, nullptr, &g.layout) == VK_SUCCESS;
        if (ok) {
            VkComputePipelineCreateInfo c{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            c.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            c.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            c.stage.module = g.module;
            c.stage.pName = "main";
            c.layout = g.layout;
            ok = vk.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &c, nullptr, &g.pipeline) == VK_SUCCESS;
        }
        ok = ok && device->make_buffer(CsGuard::kBytes,
                                       VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                       g.buffer, g.memory) &&
             vk.vkMapMemory(dev, g.memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS;
        if (ok) {
            g.mapped = static_cast<volatile std::uint32_t*>(mapped);
            std::memset(mapped, 0, CsGuard::kBytes);
            g.address = device->device_address(g.buffer);
            g.binding.buffer = g.buffer;
            g.binding.size = CsGuard::kBytes;
            device->context->add_resource(reinterpret_cast<pl6::ResourceId>(&g.binding), g.binding);
            pl6::ComputePipeline cp{};
            cp.pipeline = g.pipeline;
            cp.layout = g.layout;
            device->context->add_pipeline(reinterpret_cast<std::uintptr_t>(&g.pipeline), cp);
        }
        g.ok = ok && g.address;
        std::fprintf(stderr, "[rt] d3d12: CS GPU guard %s (lib_cs_03138/03141 dispatches go through a %u-word "
                     "check; PROJECTL6_CS_GPU_GUARD=0 turns it off)\n", g.ok ? "ready" : "could not be made",
                     unsigned(sizeof kCsGuardWords / 4));
    }
    if (!g.ok) return false;
    const std::uint32_t slots = (CsGuard::kBytes - CsGuard::kFirst) / CsGuard::kSlot;
    const std::uint32_t slot = g.next;
    g.next = (g.next + 1) % slots;
    ++g.used;
    out.pipeline = reinterpret_cast<std::uintptr_t>(&g.pipeline);
    out.args = reinterpret_cast<pl6::ResourceId>(&g.binding);
    out.offset = CsGuard::kFirst + std::uint64_t(slot) * CsGuard::kSlot;
    out.slot_address = g.address + out.offset;
    out.counter_address = g.address;
    // The counter the shader raises for every zeroed dispatch, read back here (a few submissions late).
    const std::uint32_t zeroed = g.mapped[0];
    if (zeroed != g.logged_zeroed && (g.logged_zeroed < 32 || (zeroed & (zeroed - 1)) == 0 ||
                                      zeroed - g.logged_zeroed >= 64)) {
        std::fprintf(stderr, "[rt] d3d12: CS GPU guard: %u of %llu guarded dispatches zeroed on the GPU (it would "
                     "have looped)\n", zeroed, static_cast<unsigned long long>(g.used));
        g.logged_zeroed = zeroed;
    }
    return true;
}

int console_pipeline_loop_kind(std::uintptr_t id) {
    if (!g_cbuffer_loop_any.load(std::memory_order_acquire)) return 0;
    std::lock_guard lock(cbuffer_loop_mutex());
    const auto it = cbuffer_loop_pipelines().find(id);
    return it == cbuffer_loop_pipelines().end() ? 0 : it->second;
}

// ---- PROJECTL6_CS_CAPTURE (vk/shaders/cs_capture.comp) -------------------------------------------------------------
// For the first 8 dispatches (direct or indirect) of each listed pipeline (capture_names), the GPU copies what the
// dispatch will read, right before it and after the title's barriers for it: the descriptor table at user_data[5]
// (16 V#s), the first 64 KiB at each V#'s base, and an indirect dispatch's argument records, into a host-visible
// slot. A thread writes each completed slot to %USERPROFILE%\Documents\ProjectL6\scratch\cscap: <seq>_<name>_push.bin
// (the 32 user-data dwords, heap_base, code_base: 144 bytes), _table.bin, _v<i>.bin, _args.bin and _info.txt (the
// VAs, V# words, sizes and what backs each VA: arena, a title-window import, the window's scratch page, or a
// slot-133 fallback buffer). For the shader simulator (scratchpad sim\spvsim.py).
namespace {
const std::uint32_t kCsCaptureWords[] = {
#include "../vk/shaders/cs_capture.spv.inc"
};
struct CsCapture {
    static constexpr std::uint64_t kData = 0x400;
    static constexpr unsigned kPerName = 8, kMaxSlots = 40;
    // Set up with the first capture: bytes per V# (PROJECTL6_CS_CAPTURE_MAX_MB, default 1, a power-of-two multiple of
    // 64 KiB, halved until all slots fit in 2 GiB), the second copy after the dispatch (PROJECTL6_CS_CAPTURE_AFTER,
    // default on), the table's user-data register (PROJECTL6_CS_CAPTURE_TABLE, default 5; lib_cs_01009's is 4).
    std::uint64_t vsharp_bytes = 0x10000, slot_bytes = 0;
    bool after = true;
    unsigned table_register = 5;
    struct Pending {
        unsigned seq = 0;
        std::string name, entry;
        std::uint32_t table_va = 0;
        std::uint32_t user_data[32] = {};
        UINT x = 0, y = 0, z = 0;
        std::uint64_t args_va = 0;
        std::uintptr_t pipeline = 0;
        std::uint32_t slot = 0;
        bool written = false;
    };
    std::mutex mutex;
    bool tried = false, ok = false;
    VkShaderModule module = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    const volatile std::uint8_t* mapped = nullptr;
    VkDeviceAddress address = 0;
    pl6::ResourceBinding binding{};
    std::uint32_t slots = 0, next = 0;
    unsigned seq = 0;
    std::unordered_map<std::string, unsigned> taken;  // per listed name
    std::vector<Pending> pending;
    std::wstring dir;
} g_cs_capture;

// The slot-133 buffers that could not use the title's pages (create_placed_x's last resort): arena VA -> title VA
// and size, for the capture's backing column.
std::mutex g_fallback_mutex;
std::map<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>> g_fallback_buffers;

std::string describe_backing(DeviceState* device, std::uint64_t va) {
    char text[200];
    if (!va) return "null";
    if (va < (std::uint64_t(1) << 32)) {
        std::lock_guard lock(g_fallback_mutex);
        auto it = g_fallback_buffers.upper_bound(va);
        if (it != g_fallback_buffers.begin() && va < (--it)->first + it->second.second) {
            std::snprintf(text, sizeof text, "FALLBACK private buffer (slot 133) for title 0x%llx + 0x%llx",
                          static_cast<unsigned long long>(it->second.first),
                          static_cast<unsigned long long>(it->second.second));
            return text;
        }
        return va < device->arena.size ? "arena" : "beyond the arena";
    }
    auto& w = device->title_window;
    std::lock_guard lock(w.mutex);
    if (w.owner.empty() || va < w.base || va - w.base >= w.size) return "outside the title window";
    const std::uint32_t id = w.owner[std::size_t((va - w.base) / DeviceState::kWindowPage)];
    const auto it = id ? w.imports.find(id) : w.imports.end();
    if (it == w.imports.end()) return "SCRATCH page (not imported)";
    std::snprintf(text, sizeof text, "import #%u 0x%llx..0x%llx", id, static_cast<unsigned long long>(it->second.lo),
                  static_cast<unsigned long long>(it->second.hi));
    return text;
}

bool write_capture_file(const std::wstring& path, const volatile std::uint8_t* data, std::size_t bytes) {
    std::vector<std::uint8_t> copy(bytes);
    for (std::size_t i = 0; i < bytes; ++i) copy[i] = data[i];
    FILE* f = _wfopen(path.c_str(), L"wb");
    bool ok = f != nullptr;
    if (f) {
        ok = std::fwrite(copy.data(), 1, bytes, f) == bytes;
        ok = std::fclose(f) == 0 && ok;
    }
    if (!ok) {
        static std::atomic<unsigned> failed{0};
        if (failed.fetch_add(1, std::memory_order_relaxed) < 16)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_CS_CAPTURE could not write %ls (errno %d)\n", path.c_str(), errno);
    }
    return ok;
}

// Writes the slots the GPU has completed. g_cs_capture.mutex held.
void flush_captures(DeviceState* device) {
    CsCapture& g = g_cs_capture;
    for (CsCapture::Pending& p : g.pending) {
        if (p.written) continue;
        const volatile std::uint8_t* slot = g.mapped + std::uint64_t(p.slot) * g.slot_bytes;
        if (*reinterpret_cast<const volatile std::uint32_t*>(slot) != 0x50414343u) continue;
        p.written = true;
        // The file names: <seq>_<name with '/' and '\\' as '_'>_<part> ("000_lib_lib_cs_01851_push.bin"); the
        // real name stays in _info.txt. A '/' in the name made a folder that does not exist (run 118 wrote nothing).
        std::string file_name = p.name;
        for (char& c : file_name)
            if (c == '/' || c == '\\' || c == ':') c = '_';
        wchar_t stem[200];
        std::swprintf(stem, 200, L"\\%03u_%hs_", p.seq, file_name.c_str());
        const std::wstring base = g.dir + stem;
        // The push block as the dispatch got it: its user data, the arena's heap_base (from the GPU) and code_base
        // (the capture pipeline's, 0: the dispatch's own is not known here).
        std::uint8_t push[144] = {};
        std::memcpy(push, p.user_data, 128);
        for (int i = 0; i < 8; ++i) push[128 + i] = slot[0x88 + i];
        write_capture_file(base + L"push.bin", push, sizeof push);
        write_capture_file(base + L"table.bin", slot + 0x100, 256);
        if (p.args_va) write_capture_file(base + L"args.bin", slot + 0x200, 64);
        std::string info;
        char line[400];
        std::uint64_t heap_base = 0;
        for (int i = 0; i < 8; ++i) heap_base |= std::uint64_t(slot[0x88 + i]) << (8 * i);
        std::snprintf(line, sizeof line,
                      "capture %03u: %s (entry %s, pipeline %p), %s dispatch %u x %u x %u\n"
                      "heap_base 0x%llx (arena 0x%llx bytes)\n",
                      p.seq, p.name.c_str(), p.entry.c_str(), reinterpret_cast<void*>(p.pipeline),
                      p.args_va ? "indirect" : "direct", p.x, p.y, p.z, static_cast<unsigned long long>(heap_base),
                      static_cast<unsigned long long>(device->arena.size));
        info += line;
        {
            std::uint32_t a[3] = {};
            for (int k = 0; k < 3; ++k)
                for (int b = 0; b < 4; ++b) a[k] |= std::uint32_t(slot[0x200 + k * 4 + b]) << (8 * b);
            if (p.args_va)
                std::snprintf(line, sizeof line, "groups: %u x %u x %u (the first argument record, as the GPU read it)\n",
                              a[0], a[1], a[2]);
            else
                std::snprintf(line, sizeof line, "groups: %u x %u x %u\n", p.x, p.y, p.z);
            info += line;
        }
        info += "user data:";
        for (int i = 0; i < 32; ++i) {
            std::snprintf(line, sizeof line, "%s%08x", i % 8 ? " " : "\n  ", p.user_data[i]);
            info += line;
        }
        std::snprintf(line, sizeof line, "\ntable (user_data[%u]) VA 0x%x: %s\n", g.table_register, p.table_va,
                      describe_backing(device, p.table_va).c_str());
        info += line;
        if (p.args_va) {
            std::uint64_t resolved = 0;
            for (int i = 0; i < 8; ++i) resolved |= std::uint64_t(slot[0x98 + i]) << (8 * i);
            std::snprintf(line, sizeof line, "arguments VA 0x%llx -> device 0x%llx: %s (args.bin, 64 bytes)\n",
                          static_cast<unsigned long long>(p.args_va), static_cast<unsigned long long>(resolved),
                          describe_backing(device, p.args_va).c_str());
            info += line;
        }
        for (unsigned v = 0; v < 16; ++v) {
            std::uint32_t w[4] = {};
            for (int k = 0; k < 4; ++k)
                for (int b = 0; b < 4; ++b) w[k] |= std::uint32_t(slot[0x100 + v * 16 + k * 4 + b]) << (8 * b);
            const std::uint64_t vbase = w[0] | (std::uint64_t(w[1] & 0xffff) << 32);
            std::uint64_t resolved = 0;
            for (int i = 0; i < 8; ++i) resolved |= std::uint64_t(slot[0x8 + v * 8 + i]) << (8 * i);
            const unsigned stride = (w[1] >> 16) & 0x3fff;
            const std::uint64_t extent = stride ? std::uint64_t(w[2]) * stride : w[2];
            const std::uint64_t taken = std::min<std::uint64_t>((extent + 3) & ~std::uint64_t(3), g.vsharp_bytes);
            std::snprintf(line, sizeof line,
                          "V#%-2u +0x%02x: %08x %08x %08x %08x base 0x%llx stride %u records %u (%llu bytes, %llu "
                          "captured%s) -> device 0x%llx: %s%s\n",
                          v, v * 16, w[0], w[1], w[2], w[3], static_cast<unsigned long long>(vbase), stride, w[2],
                          static_cast<unsigned long long>(extent), static_cast<unsigned long long>(taken),
                          taken < extent ? ", CUT at PROJECTL6_CS_CAPTURE_MAX_MB" : "",
                          static_cast<unsigned long long>(resolved),
                          vbase ? describe_backing(device, vbase).c_str() : "-", vbase ? "" : " (none)");
            info += line;
            if (!vbase || !taken) continue;
            wchar_t name[24];
            std::swprintf(name, 24, L"v%u.bin", v);
            write_capture_file(base + name, slot + CsCapture::kData + v * g.vsharp_bytes, std::size_t(taken));
            if (g.after) {
                std::swprintf(name, 24, L"v%u_after.bin", v);
                write_capture_file(base + name, slot + CsCapture::kData + (16 + v) * g.vsharp_bytes, std::size_t(taken));
            }
        }
        info += "(v<i>.bin: V# i's extent (up to the cap) as the GPU read it just before the dispatch; v<i>_after.bin "
                "the same right after it; pages that were not imported read the window's scratch page)\n";
        write_capture_file(base + L"info.txt", reinterpret_cast<const std::uint8_t*>(info.data()), info.size());
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_CS_CAPTURE wrote %03u_%s_* for %s (%s, %u x %u x %u)\n", p.seq,
                     file_name.c_str(), p.name.c_str(), p.args_va ? "indirect" : "direct", p.x, p.y, p.z);
    }
}
}  // namespace

// PROJECTL6_MS_CAPTURE: one past the last byte of the title-window import that holds `va` (0: none, a scratch page,
// or outside the window).
std::uint64_t console_va_import_end(std::uint64_t va) {
    DeviceState* device = DeviceState::console.load();
    if (!device || !va) return 0;
    auto& w = device->title_window;
    std::lock_guard lock(w.mutex);
    if (w.owner.empty() || va < w.base || va - w.base >= w.size) return 0;
    const std::uint32_t id = w.owner[std::size_t((va - w.base) / DeviceState::kWindowPage)];
    const auto it = id ? w.imports.find(id) : w.imports.end();
    return it == w.imports.end() ? 0 : it->second.hi;
}

std::string console_va_backing(std::uint64_t va) {
    DeviceState* device = DeviceState::console.load();
    return device ? describe_backing(device, va) : std::string("?");
}

std::string console_pipeline_probe_name(std::uintptr_t id) {
    std::lock_guard lock(probe_pipelines_mutex());
    const auto it = probe_pipelines().find(id);
    return it == probe_pipelines().end() ? std::string() : it->second;
}

void console_note_fallback_buffer(std::uint64_t arena_va, std::uint64_t title_va, std::uint64_t bytes) {
    std::lock_guard lock(g_fallback_mutex);
    g_fallback_buffers[arena_va] = {title_va, bytes};
}

bool console_dump_stats_objects(pl6::QueryHeapId& heap_id, pl6::ResourceId& buffer_id,
                                const volatile std::uint64_t*& mapped) {
    static std::mutex m;
    static bool tried = false;
    static pl6::QueryHeapId heap = 0;
    static pl6::ResourceBinding binding{};
    static const volatile std::uint64_t* words = nullptr;
    std::lock_guard lock(m);
    if (!tried) {
        tried = true;
        DeviceState* device = DeviceState::console.load();
        if (device) {
            auto* q = new QueryHeap(*device);
            const D3D12_QUERY_HEAP_DESC desc{D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 1, 0};
            if (SUCCEEDED(q->create(desc))) heap = query_heap_id(q);  // kept for the process
            else q->Release();
            VkBuffer buffer = VK_NULL_HANDLE;
            VkDeviceMemory memory = VK_NULL_HANDLE;
            void* map = nullptr;
            if (heap &&
                device->make_buffer(256, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, buffer,
                                    memory) &&
                device->context->vk.vkMapMemory(device->info.device, memory, 0, VK_WHOLE_SIZE, 0, &map) == VK_SUCCESS) {
                binding.buffer = buffer;
                binding.size = 256;
                device->context->add_resource(reinterpret_cast<pl6::ResourceId>(&binding), binding);
                words = static_cast<const volatile std::uint64_t*>(map);
            }
        }
        std::fprintf(stderr, "[rt] frame-dump: PROJECTL6_FRAME_DUMP_STATS %s\n",
                     heap && words ? "ready (a pipeline-statistics query around dumped draws)" : "could not be set up");
    }
    heap_id = heap;
    buffer_id = reinterpret_cast<pl6::ResourceId>(&binding);
    mapped = words;
    return heap && words;
}

bool console_cs_capture_slot(std::uintptr_t pipeline, const std::uint32_t* user_data, UINT x, UINT y, UINT z,
                             std::uint64_t args_va, CsCaptureSlot& out) {
    CaptureNames& names = capture_names();
    if (names.wanted.empty()) return false;
    if (console_cs_merged_config().on) return false;  // the merged format (console_cs_capture_merged) instead
    std::pair<std::string, std::string> which;
    {
        std::lock_guard lock(names.mutex);
        const auto it = names.pipelines.find(pipeline);
        if (it == names.pipelines.end()) return false;
        which = it->second;
    }
    DeviceState* device = DeviceState::console.load();
    if (!device) return false;
    CsCapture& g = g_cs_capture;
    std::lock_guard lock(g.mutex);
    if (!g.tried) {
        g.tried = true;
        auto& vk = device->context->vk;
        const VkDevice dev = device->info.device;
        VkShaderModuleCreateInfo m{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        m.codeSize = sizeof kCsCaptureWords;
        m.pCode = kCsCaptureWords;
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pl6::ShaderUserData)};
        VkPipelineLayoutCreateInfo l{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        l.pushConstantRangeCount = 1;
        l.pPushConstantRanges = &push;
        bool ok = vk.vkCreateShaderModule(dev, &m, nullptr, &g.module) == VK_SUCCESS &&
                  vk.vkCreatePipelineLayout(dev, &l, nullptr, &g.layout) == VK_SUCCESS;
        if (ok) {
            VkComputePipelineCreateInfo c{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            c.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            c.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            c.stage.module = g.module;
            c.stage.pName = "main";
            c.layout = g.layout;
            ok = vk.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &c, nullptr, &g.pipeline) == VK_SUCCESS;
        }
        const unsigned want = unsigned(names.wanted.size()) * CsCapture::kPerName;
        g.slots = std::min(want, CsCapture::kMaxSlots);
        {
            char v[16] = {};
            if (pl6_env::GetA("PROJECTL6_CS_CAPTURE_TABLE", v, sizeof v)) g.table_register = unsigned(std::atoi(v)) & 31;
            if (g.table_register >= 24) g.table_register = 5;  // s24..s31 carry the capture's own words
            g.after = !(pl6_env::GetA("PROJECTL6_CS_CAPTURE_AFTER", v, sizeof v) && v[0] == '0');
            unsigned mb = pl6_env::GetA("PROJECTL6_CS_CAPTURE_MAX_MB", v, sizeof v) ? unsigned(std::atoi(v)) : 1;
            mb = std::clamp(mb, 1u, 256u);
            g.vsharp_bytes = 0x10000;
            while (g.vsharp_bytes < (std::uint64_t(mb) << 20)) g.vsharp_bytes <<= 1;
            const auto slot_of = [&] { return CsCapture::kData + (g.after ? 32 : 16) * g.vsharp_bytes; };
            while (g.vsharp_bytes > 0x10000 && std::uint64_t(g.slots) * slot_of() > (std::uint64_t(2) << 30))
                g.vsharp_bytes >>= 1;
            g.slot_bytes = slot_of();
        }
        void* mapped = nullptr;
        ok = ok && device->make_buffer(std::uint64_t(g.slots) * g.slot_bytes,
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                       g.buffer, g.memory) &&
             vk.vkMapMemory(dev, g.memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS;
        wchar_t profile[MAX_PATH] = {};
        if (ok && pl6_env::GetW(L"USERPROFILE", profile, MAX_PATH)) {
            g.dir = std::wstring(profile) + L"\\Documents\\ProjectL6\\scratch";
            CreateDirectoryW(g.dir.c_str(), nullptr);
            g.dir += L"\\cscap";
            CreateDirectoryW(g.dir.c_str(), nullptr);
        } else {
            ok = false;
        }
        if (ok) {
            std::memset(mapped, 0, std::size_t(g.slots) * g.slot_bytes);
            g.mapped = static_cast<const volatile std::uint8_t*>(mapped);
            g.address = device->device_address(g.buffer);
            g.binding.buffer = g.buffer;
            g.binding.size = std::uint64_t(g.slots) * g.slot_bytes;
            device->context->add_resource(reinterpret_cast<pl6::ResourceId>(&g.binding), g.binding);
            pl6::ComputePipeline cp{};
            cp.pipeline = g.pipeline;
            cp.layout = g.layout;
            device->context->add_pipeline(reinterpret_cast<std::uintptr_t>(&g.pipeline), cp);
            // The writer: completed slots are written within a quarter second (the GPU marks each one).
            std::thread([device] {
                for (;;) {
                    Sleep(250);
                    std::lock_guard lock(g_cs_capture.mutex);
                    flush_captures(device);
                    bool all = g_cs_capture.next >= g_cs_capture.slots;
                    for (const auto& p : g_cs_capture.pending) all = all && p.written;
                    if (all) break;
                }
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_CS_CAPTURE: every slot written\n");
            }).detach();
        }
        g.ok = ok && g.address;
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_CS_CAPTURE %s: %u slots of %llu KiB (%llu KiB a V#, %s), table "
                     "in s%u, first %u dispatches per name, files in %ls\n",
                     g.ok ? "ready" : "could not be set up", g.slots,
                     static_cast<unsigned long long>(g.slot_bytes >> 10),
                     static_cast<unsigned long long>(g.vsharp_bytes >> 10), g.after ? "before and after" : "before",
                     g.table_register, CsCapture::kPerName, g.dir.c_str());
    }
    if (!g.ok || g.next >= g.slots) return false;
    unsigned& taken = g.taken[which.first];
    if (taken >= CsCapture::kPerName) return false;
    ++taken;
    CsCapture::Pending p;
    p.seq = g.seq++;
    p.name = which.first;
    p.entry = which.second;
    std::memcpy(p.user_data, user_data, sizeof p.user_data);
    p.x = x;
    p.y = y;
    p.z = z;
    p.args_va = args_va;
    p.pipeline = pipeline;
    p.slot = g.next++;
    p.table_va = user_data[g.table_register];
    out.pipeline = reinterpret_cast<std::uintptr_t>(&g.pipeline);
    out.slot_address = g.address + std::uint64_t(p.slot) * g.slot_bytes;
    out.table_va = p.table_va;
    out.cap_words = std::uint32_t(g.vsharp_bytes / 4);
    out.after = g.after;
    out.arena_size = std::uint32_t(std::min<std::uint64_t>(device->arena.size, 0xffffffffu));
    g.pending.push_back(std::move(p));
    return true;
}

// ---- PROJECTL6_CS_CAPTURE merged format (format 2; vk/shaders/cs_capture_ranges.comp) ------------------------------
// The compute twin of the mesh capture-all's merged layout (agents\X2_cs_capture_format.md): at record time
// cs_merged_plan (d3d12/com/d3d12_com.cpp) lists every user-data table and the merged extents of the V#s in them; the GPU
// copies those ranges right before the dispatch and again right after it; a thread writes the files once the slot is
// marked. At most 8 slots (PROJECTL6_CS_CAPTURE_COUNT per listed name); a slot is 0x1000 + (after ? 2 : 1) *
// PROJECTL6_CS_CAPTURE_MAX_MB, host-visible (8 slots of 16 MiB with the defaults).
namespace {
const std::uint32_t kCsRangesWords[] = {
#include "../vk/shaders/cs_capture_ranges.spv.inc"
};
constexpr std::uint32_t kCsMergedMaxRanges = (0x1000 - 0x100) / 16;
struct CsMerged {
    static constexpr unsigned kMaxSlots = 8;
    struct Pending {
        unsigned seq = 0, slot = 0;
        std::string name, entry;
        std::uintptr_t pipeline = 0;
        CsMergedPlan plan;
        bool written = false;
        // PROJECTL6_CS_CAPTURE_GPU_IMAGE_MB: the images copied by the GPU right before and right after the dispatch.
        struct GpuImage {
            std::string file, what;
            std::uint64_t before = 0, after = 0;
            std::uint32_t row_pitch = 0, rows = 0, slices = 0;
            std::uint64_t row_bytes = 0;
            unsigned named = 0;  // T#s of the tables naming it
        };
        std::vector<GpuImage> gpu;
    };
    std::mutex mutex;
    bool tried = false, ok = false;
    VkShaderModule module = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    volatile std::uint8_t* mapped = nullptr;
    VkDeviceAddress address = 0;
    pl6::ResourceBinding binding{};
    // PROJECTL6_CS_CAPTURE_GPU_IMAGE_MB (default 16, 0 off): per slot, that many bytes for the before copies and as
    // many for the after copies of the images (host-visible, a resource the lists copy into).
    VkBuffer image_buffer = VK_NULL_HANDLE;
    VkDeviceMemory image_memory = VK_NULL_HANDLE;
    volatile std::uint8_t* image_mapped = nullptr;
    pl6::ResourceBinding image_binding{};
    std::uint64_t image_side = 0;
    bool image_all = false;  // PROJECTL6_CS_CAPTURE_GPU_IMAGES=all: also images only one T# names
    std::uint64_t slot_bytes = 0, after_offset = 0;
    std::uint32_t slots = 0, next = 0;
    unsigned seq = 0;
    std::unordered_map<std::string, unsigned> taken;
    std::unordered_map<std::string, unsigned> passed;  // PROJECTL6_CS_CAPTURE_SKIP: dispatches let by, per name
    std::vector<Pending> pending;
    std::string dir;
} g_cs_merged;

std::uint64_t env_number(const char* name, std::uint64_t fallback) {
    char v[32] = {};
    const DWORD n = pl6_env::GetA(name, v, sizeof v);
    return n && n < sizeof v ? std::strtoull(v, nullptr, 0) : fallback;
}

void write_merged_file(const std::string& path, const void* data, std::size_t bytes) {
    FILE* f = std::fopen(path.c_str(), "wb");
    bool ok = f != nullptr;
    if (f) {
        ok = std::fwrite(data, 1, bytes, f) == bytes;
        ok = std::fclose(f) == 0 && ok;
    }
    if (!ok) {
        static std::atomic<unsigned> failed{0};
        if (failed.fetch_add(1, std::memory_order_relaxed) < 16)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_CS_CAPTURE could not write %s (errno %d)\n", path.c_str(), errno);
    }
}

std::string after_name(const std::string& file) {
    const std::size_t dot = file.rfind(".bin");
    return dot == std::string::npos ? file + "_after" : file.substr(0, dot) + "_after.bin";
}

// Writes the slots the GPU has marked. g_cs_merged.mutex held. `late`: the images to read again (path, T#), which the
// writer thread reads with the mutex released (ReadFromSubresource waits for the GPU).
using LateImages = std::vector<std::pair<std::string, std::array<std::uint32_t, 8>>>;
void flush_merged(DeviceState* device, LateImages& late) {
    CsMerged& g = g_cs_merged;
    const CsMergedConfig& c = console_cs_merged_config();
    for (CsMerged::Pending& p : g.pending) {
        if (p.written) continue;
        volatile std::uint8_t* slot = g.mapped + std::uint64_t(p.slot) * g.slot_bytes;
        if (*reinterpret_cast<volatile std::uint32_t*>(slot) != 0x32414343u) continue;
        p.written = true;
        std::string stem = p.name;
        for (char& ch : stem)
            if (ch == '/' || ch == '\\' || ch == ':') ch = '_';
        char head[64];
        std::snprintf(head, sizeof head, "\\%03u_", p.seq);
        const std::string base = g.dir + head + stem + "_";
        std::vector<std::uint8_t> copy;
        const auto slot_bytes = [&](std::uint64_t at, std::size_t bytes) -> const std::vector<std::uint8_t>& {
            copy.resize(bytes);
            for (std::size_t i = 0; i < bytes; ++i) copy[i] = slot[at + i];
            return copy;
        };
        std::uint64_t heap_base = 0, code_base = 0;
        for (int i = 0; i < 8; ++i) {
            heap_base |= std::uint64_t(slot[0x10 + i]) << (8 * i);
            code_base |= std::uint64_t(slot[0x18 + i]) << (8 * i);
        }
        std::uint8_t push[144] = {};
        std::memcpy(push, p.plan.user_data, 128);
        std::memcpy(push + 128, &heap_base, 8);
        std::memcpy(push + 136, &code_base, 8);
        write_merged_file(base + "push.bin", push, sizeof push);
        std::uint64_t bytes = 0;
        for (const CsMergedRange& r : p.plan.ranges) {
            const auto& before = slot_bytes(0x1000 + r.offset, r.bytes);
            write_merged_file(base + r.file, before.data(), before.size());
            if (c.after) {
                const auto& after = slot_bytes(0x1000 + g.after_offset + r.offset, r.bytes);
                write_merged_file(base + after_name(r.file), after.data(), after.size());
            }
            bytes += r.bytes;
        }
        for (const auto& [file, data] : p.plan.blobs) write_merged_file(base + file, data.data(), data.size());
        std::string gpu_info;  // PROJECTL6_CS_CAPTURE_GPU_IMAGE_MB: tightly packed rows, before and after
        for (const CsMerged::Pending::GpuImage& gi : p.gpu) {
            const std::uint64_t n = std::uint64_t(gi.rows) * gi.slices;
            for (int side = 0; side < (c.after ? 2 : 1); ++side) {
                const std::uint64_t at = side ? gi.after : gi.before;
                copy.resize(std::size_t(n * gi.row_bytes));
                for (std::uint64_t r = 0; r < n; ++r)
                    for (std::uint64_t b = 0; b < gi.row_bytes; ++b)
                        copy[std::size_t(r * gi.row_bytes + b)] = g.image_mapped[at + r * gi.row_pitch + b];
                write_merged_file(base + gi.file + (side ? "_gpu_after.bin" : "_gpu_before.bin"), copy.data(),
                                  copy.size());
            }
            gpu_info += "gpu img " + gi.file + ": " + gi.what + "\n";
        }
        std::string info;
        char line[512];
        std::snprintf(line, sizeof line,
                      "cs-capture format 2 (merged)\ncapture %03u: %s (entry %s, pipeline %p), %s dispatch %u x %u x %u\n"
                      "heap_base 0x%llx code_base 0x%llx (arena 0x%llx bytes)\n",
                      p.seq, p.name.c_str(), p.entry.c_str(), reinterpret_cast<void*>(p.pipeline),
                      p.plan.args_va ? "indirect" : "direct", p.plan.x, p.plan.y, p.plan.z,
                      static_cast<unsigned long long>(heap_base), static_cast<unsigned long long>(code_base),
                      static_cast<unsigned long long>(device->arena.size));
        info += line;
        info += p.plan.info;
        std::snprintf(line, sizeof line,
                      "copied by the GPU right before the dispatch%s; %llu range bytes, %zu ranges, %zu other files\n",
                      c.after ? " and again right after it (<file>_after.bin)" : "",
                      static_cast<unsigned long long>(bytes), p.plan.ranges.size(), p.plan.blobs.size());
        info += line;
        if (!p.plan.images.empty()) {
            // The images are runtime textures, not ranges the GPU copies: img_*.bin was read at record time (the
            // texture as the work submitted before the list left it), img_*_late.bin is read when the writer
            // thread sees the slot marked, so after the captured dispatch and everything the GPU ran up to then.
            std::snprintf(line, sizeof line, "images: %zu read at record time (img_*.bin) and again once the slot was "
                          "marked (img_*_late.bin: after the dispatch, and after whatever ran before the read)\n",
                          p.plan.images.size());
            info += line;
        }
        if (!p.gpu.empty()) {
            std::snprintf(line, sizeof line, "gpu images: %zu copied by the GPU in the dispatch's own command list right "
                          "before it (<img>_gpu_before.bin)%s, mip 0 (every slice of a volume, slice 0 of an array), "
                          "tight rows; the images two or more T#s name first (PROJECTL6_CS_CAPTURE_GPU_IMAGES=all: every "
                          "image), PROJECTL6_CS_CAPTURE_GPU_IMAGE_MB a side\n",
                          p.gpu.size(), c.after ? " and right after it (<img>_gpu_after.bin)" : "");
            info += line;
            info += gpu_info;
        }
        for (const auto& [file, words] : p.plan.images) {
            const std::size_t dot = file.rfind(".bin");
            late.push_back({base + (dot == std::string::npos ? file + "_late" : file.substr(0, dot) + "_late.bin"), words});
        }
        write_merged_file(base + "info.txt", info.data(), info.size());
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_CS_CAPTURE (merged) wrote %s* for %s (%s, %u x %u x %u, %llu KiB)\n",
                     base.c_str(), p.name.c_str(), p.plan.args_va ? "indirect" : "direct", p.plan.x, p.plan.y, p.plan.z,
                     static_cast<unsigned long long>(bytes >> 10));
        p.plan = CsMergedPlan{};  // the memory back
    }
}

// The late image reads flush_merged listed, with g_cs_merged.mutex released.
void write_late_images(const LateImages& late) {
    const CsMergedConfig& c = console_cs_merged_config();
    std::uint64_t left = c.image_cap;
    for (const auto& [path, words] : late) {
        std::vector<std::uint8_t> bytes;
        std::string what;
        if (!left || !console_image_bytes(words.data(), left, bytes, what)) {
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_CS_CAPTURE (merged): %s not read (%s)\n", path.c_str(),
                         left ? what.c_str() : "PROJECTL6_CS_CAPTURE_IMAGE_MB used up");
            continue;
        }
        left -= std::min<std::uint64_t>(left, bytes.size());
        write_merged_file(path, bytes.data(), bytes.size());
    }
}
}  // namespace

const CsMergedConfig& console_cs_merged_config() {
    static const CsMergedConfig c = [] {
        CsMergedConfig cfg;
        char v[16] = {};
        const bool legacy = pl6_env::GetA("PROJECTL6_CS_CAPTURE_FORMAT", v, sizeof v) && v[0] == 'l';
        cfg.on = !legacy && !capture_names().wanted.empty();
        cfg.max_bytes = std::clamp<std::uint64_t>(env_number("PROJECTL6_CS_CAPTURE_MAX_MB", 8), 1, 256) << 20;
        cfg.vsharp_cap = std::clamp<std::uint64_t>(env_number("PROJECTL6_CS_CAPTURE_VSHARP_KB", 2048), 4, 262144) << 10;
        cfg.wide_cap = std::clamp<std::uint64_t>(env_number("PROJECTL6_CS_CAPTURE_WIDE_KB", 256), 4, 262144) << 10;
        cfg.table_bytes = std::uint32_t(std::clamp<std::uint64_t>(env_number("PROJECTL6_CS_CAPTURE_TABLE_BYTES", 0x2000),
                                                                256, 0x10000)) & ~3u;
        cfg.image_cap = std::min<std::uint64_t>(env_number("PROJECTL6_CS_CAPTURE_IMAGE_MB", 64), 1024) << 20;
        cfg.max_images = unsigned(std::clamp<std::uint64_t>(env_number("PROJECTL6_CS_CAPTURE_IMAGES", 64), 1, 1024));
        cfg.after = !(pl6_env::GetA("PROJECTL6_CS_CAPTURE_AFTER", v, sizeof v) && v[0] == '0');
        cfg.per_name = unsigned(std::clamp<std::uint64_t>(env_number("PROJECTL6_CS_CAPTURE_COUNT", 2), 1, 8));
        cfg.skip = unsigned(std::min<std::uint64_t>(env_number("PROJECTL6_CS_CAPTURE_SKIP", 0), 1u << 20));
        return cfg;
    }();
    return c;
}

bool console_cs_capture_merged_armed(std::uintptr_t pipeline) {
    const CsMergedConfig& c = console_cs_merged_config();
    if (!c.on) return false;
    CaptureNames& names = capture_names();
    std::string name;
    {
        std::lock_guard lock(names.mutex);
        const auto it = names.pipelines.find(pipeline);
        if (it == names.pipelines.end()) return false;
        name = it->second.first;
    }
    CsMerged& g = g_cs_merged;
    std::lock_guard lock(g.mutex);
    if (g.tried && (!g.ok || g.next >= g.slots)) return false;
    const auto it = g.taken.find(name);
    if (it != g.taken.end() && it->second >= c.per_name) return false;
    // PROJECTL6_CS_CAPTURE_SKIP=N: the first N dispatches of each name go by uncaptured (the first scene frames can
    // come before any geometry: run 228 captured 03003/01976 with an all-zero depth the frame dump shows filled later).
    if (c.skip) {
        unsigned& passed = g.passed[name];
        if (passed < c.skip) {
            ++passed;
            return false;
        }
    }
    return true;
}

bool console_cs_capture_merged(std::uintptr_t pipeline, CsMergedPlan&& plan, CsCaptureSlot& out) {
    const CsMergedConfig& c = console_cs_merged_config();
    if (!c.on || plan.ranges.empty() || plan.ranges.size() > kCsMergedMaxRanges || plan.data_bytes > c.max_bytes)
        return false;
    CaptureNames& names = capture_names();
    std::pair<std::string, std::string> which;
    {
        std::lock_guard lock(names.mutex);
        const auto it = names.pipelines.find(pipeline);
        if (it == names.pipelines.end()) return false;
        which = it->second;
    }
    DeviceState* device = DeviceState::console.load();
    if (!device) return false;
    CsMerged& g = g_cs_merged;
    std::lock_guard lock(g.mutex);
    if (!g.tried) {
        g.tried = true;
        auto& vk = device->context->vk;
        const VkDevice dev = device->info.device;
        VkShaderModuleCreateInfo m{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        m.codeSize = sizeof kCsRangesWords;
        m.pCode = kCsRangesWords;
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pl6::ShaderUserData)};
        VkPipelineLayoutCreateInfo l{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        l.pushConstantRangeCount = 1;
        l.pPushConstantRanges = &push;
        bool ok = vk.vkCreateShaderModule(dev, &m, nullptr, &g.module) == VK_SUCCESS &&
                  vk.vkCreatePipelineLayout(dev, &l, nullptr, &g.layout) == VK_SUCCESS;
        if (ok) {
            VkComputePipelineCreateInfo p{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            p.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            p.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            p.stage.module = g.module;
            p.stage.pName = "main";
            p.layout = g.layout;
            ok = vk.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &p, nullptr, &g.pipeline) == VK_SUCCESS;
        }
        g.slots = std::min<std::uint32_t>(std::uint32_t(names.wanted.size()) * c.per_name, CsMerged::kMaxSlots);
        g.after_offset = c.max_bytes;
        g.slot_bytes = 0x1000 + (c.after ? 2 : 1) * c.max_bytes;
        while (g.slots > 1 && std::uint64_t(g.slots) * g.slot_bytes > (std::uint64_t(1) << 30)) --g.slots;  // 1 GiB at most
        void* mapped = nullptr;
        ok = ok && device->make_buffer(std::uint64_t(g.slots) * g.slot_bytes,
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                       g.buffer, g.memory) &&
             vk.vkMapMemory(dev, g.memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS;
        // The folder: PROJECTL6_CS_CAPTURE_DIR, else Documents\ProjectL6\scratch\cscap_<yyyymmdd_hhmmss> (new each run).
        char v[MAX_PATH] = {};
        if (const DWORD n = pl6_env::GetA("PROJECTL6_CS_CAPTURE_DIR", v, sizeof v); n && n < sizeof v) {
            g.dir = v;
        } else if (pl6_env::GetA("USERPROFILE", v, sizeof v)) {
            SYSTEMTIME st{};
            GetLocalTime(&st);
            char stamp[32];
            std::snprintf(stamp, sizeof stamp, "%04u%02u%02u_%02u%02u%02u", st.wYear, st.wMonth, st.wDay, st.wHour,
                          st.wMinute, st.wSecond);
            g.dir = std::string(v) + "\\Documents\\ProjectL6\\scratch";
            CreateDirectoryA(g.dir.c_str(), nullptr);
            g.dir += std::string("\\cscap_") + stamp;
        } else {
            ok = false;
        }
        if (ok) CreateDirectoryA(g.dir.c_str(), nullptr);
        if (ok) {
            g.mapped = static_cast<volatile std::uint8_t*>(mapped);
            for (std::uint32_t s = 0; s < g.slots; ++s)
                *reinterpret_cast<volatile std::uint32_t*>(g.mapped + std::uint64_t(s) * g.slot_bytes) = 0;
            g.address = device->device_address(g.buffer);
            g.binding.buffer = g.buffer;
            g.binding.size = std::uint64_t(g.slots) * g.slot_bytes;
            device->context->add_resource(reinterpret_cast<pl6::ResourceId>(&g.binding), g.binding);
            {  // PROJECTL6_CS_CAPTURE_GPU_IMAGE_MB: the dispatch-time image copies
                g.image_side = std::min<std::uint64_t>(env_number("PROJECTL6_CS_CAPTURE_GPU_IMAGE_MB", 16), 128) << 20;
                char a[8] = {};
                g.image_all = pl6_env::GetA("PROJECTL6_CS_CAPTURE_GPU_IMAGES", a, sizeof a) && a[0] == 'a';
                void* image_mapped = nullptr;
                const std::uint64_t bytes = std::uint64_t(g.slots) * 2 * g.image_side;
                if (bytes && device->make_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                                 g.image_buffer, g.image_memory) &&
                    vk.vkMapMemory(dev, g.image_memory, 0, VK_WHOLE_SIZE, 0, &image_mapped) == VK_SUCCESS) {
                    g.image_mapped = static_cast<volatile std::uint8_t*>(image_mapped);
                    g.image_binding.buffer = g.image_buffer;
                    g.image_binding.size = bytes;
                    device->context->add_resource(reinterpret_cast<pl6::ResourceId>(&g.image_binding),
                                                  g.image_binding);
                } else {
                    g.image_side = 0;
                }
            }
            pl6::ComputePipeline cp{};
            cp.pipeline = g.pipeline;
            cp.layout = g.layout;
            device->context->add_pipeline(reinterpret_cast<std::uintptr_t>(&g.pipeline), cp);
            std::thread([device] {
                for (;;) {
                    Sleep(250);
                    LateImages late;
                    bool all = false;
                    {
                        std::lock_guard lock(g_cs_merged.mutex);
                        flush_merged(device, late);
                        all = g_cs_merged.next >= g_cs_merged.slots;
                        for (const auto& p : g_cs_merged.pending) all = all && p.written;
                    }
                    write_late_images(late);
                    if (all) break;
                }
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_CS_CAPTURE (merged): every slot written\n");
            }).detach();
        }
        g.ok = ok && g.address;
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_CS_CAPTURE merged format %s: %u slots of %llu KiB (%llu KiB of ranges "
                     "a capture, %s), %u per name, V# cap %llu KiB (past slot 15 %llu KiB), tables %u bytes, images "
                     "%llu MiB; files in %s\n",
                     g.ok ? "ready" : "could not be set up", g.slots, static_cast<unsigned long long>(g.slot_bytes >> 10),
                     static_cast<unsigned long long>(c.max_bytes >> 10), c.after ? "before and after" : "before",
                     c.per_name, static_cast<unsigned long long>(c.vsharp_cap >> 10),
                     static_cast<unsigned long long>(c.wide_cap >> 10), c.table_bytes,
                     static_cast<unsigned long long>(c.image_cap >> 20), g.dir.c_str());
    }
    if (!g.ok || g.next >= g.slots) return false;
    unsigned& taken = g.taken[which.first];
    if (taken >= c.per_name) return false;
    ++taken;
    CsMerged::Pending p;
    p.seq = g.seq++;
    p.slot = g.next++;
    p.name = which.first;
    p.entry = which.second;
    p.pipeline = pipeline;
    volatile std::uint8_t* slot = g.mapped + std::uint64_t(p.slot) * g.slot_bytes;
    const auto put32 = [&](std::uint64_t at, std::uint32_t v) {
        *reinterpret_cast<volatile std::uint32_t*>(slot + at) = v;
    };
    put32(0, 0);
    put32(4, std::uint32_t(plan.ranges.size()));
    put32(8, std::uint32_t(g.after_offset));
    for (std::size_t i = 0; i < plan.ranges.size(); ++i) {
        const CsMergedRange& r = plan.ranges[i];
        put32(0x100 + i * 16, std::uint32_t(r.va));
        put32(0x104 + i * 16, std::uint32_t(r.va >> 32));
        put32(0x108 + i * 16, r.bytes);
        put32(0x10c + i * 16, r.offset);
    }
    // PROJECTL6_CS_CAPTURE_GPU_IMAGE_MB: the images named by two T#s or more (read and written, as 01976's HDR),
    // then with PROJECTL6_CS_CAPTURE_GPU_IMAGES=all the others, in table order, while the slot's bytes last.
    if (g.image_mapped && g.image_side) {
        std::vector<std::uint64_t> order;
        std::unordered_map<std::uint64_t, std::pair<unsigned, std::array<std::uint32_t, 8>>> count;
        for (const auto& [address, words] : plan.named) {
            auto [it, fresh] = count.try_emplace(address, 0u, words);
            ++it->second.first;
            if (fresh) order.push_back(address);
        }
        std::stable_sort(order.begin(), order.end(), [&](std::uint64_t a, std::uint64_t b) {
            return (count[a].first >= 2) > (count[b].first >= 2);
        });
        const std::uint64_t base = std::uint64_t(p.slot) * 2 * g.image_side;
        std::uint64_t used = 0;
        for (const std::uint64_t address : order) {
            const unsigned named = count[address].first;
            if (named < 2 && !g.image_all) continue;
            ID3D12Resource* owner = nullptr;
            {
                std::lock_guard owners(image_owner_mutex());
                const auto it = image_owners().find(address);
                if (it != image_owners().end()) {
                    owner = it->second;
                    owner->AddRef();
                }
            }
            if (!owner) continue;
            const D3D12_RESOURCE_DESC d = owner->GetDesc();
            ID3D12Device* dev = nullptr;
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
            UINT rows = 0;
            UINT64 row_bytes = 0, total = 0;
            if (d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && d.SampleDesc.Count <= 1 &&
                SUCCEEDED(owner->GetDevice(__uuidof(ID3D12Device), reinterpret_cast<void**>(&dev))) && dev) {
                dev->GetCopyableFootprints(&d, 0, 1, 0, &fp, &rows, &row_bytes, &total);
                dev->Release();
            }
            const std::uint64_t bytes = (total + 511) & ~std::uint64_t(511);
            if (!rows || !total || used + bytes > g.image_side) {
                owner->Release();
                continue;
            }
            CsGpuImageCopy copy;
            copy.owner = owner;  // the list side releases it
            copy.buffer = reinterpret_cast<std::uintptr_t>(&g.image_binding);
            copy.before = base + used;
            copy.after = base + g.image_side + used;
            copy.width = fp.Footprint.Width;
            copy.height = fp.Footprint.Height;
            copy.depth = fp.Footprint.Depth;
            copy.row_pitch = fp.Footprint.RowPitch;
            copy.format = fp.Footprint.Format;
            out.gpu_images.push_back(copy);
            CsMerged::Pending::GpuImage gi;
            char name[64];
            std::snprintf(name, sizeof name, "img_%llx", static_cast<unsigned long long>(address));
            gi.file = name;
            char what[192];
            std::snprintf(what, sizeof what, "address 0x%llx, named by %u T#s: %ux%ux%u DXGI %d, %u rows of %llu bytes "
                          "(pitch %u) x %u slices", static_cast<unsigned long long>(address), named, copy.width,
                          copy.height, copy.depth, int(copy.format), rows, static_cast<unsigned long long>(row_bytes),
                          copy.row_pitch, copy.depth);
            gi.what = what;
            gi.before = copy.before;
            gi.after = copy.after;
            gi.row_pitch = copy.row_pitch;
            gi.rows = rows;
            gi.slices = copy.depth;
            gi.row_bytes = row_bytes;
            gi.named = named;
            p.gpu.push_back(gi);
            used += bytes;
        }
    }
    p.plan = std::move(plan);
    out.pipeline = reinterpret_cast<std::uintptr_t>(&g.pipeline);
    out.slot_address = g.address + std::uint64_t(p.slot) * g.slot_bytes;
    out.after = c.after;
    out.table_va = 0;
    out.cap_words = std::uint32_t(p.plan.ranges.size());  // the capture dispatch's workgroups
    out.arena_size = std::uint32_t(std::min<std::uint64_t>(device->arena.size, 0xffffffffu));
    g.pending.push_back(std::move(p));
    return true;
}

bool console_image_bytes(const std::uint32_t* t, std::uint64_t cap, std::vector<std::uint8_t>& out, std::string& what) {
    out.clear();
    pl6::gfx10::ImageWords words{};
    std::memcpy(words.data(), t, 32);
    pl6::gfx10::Image image{};
    if (!pl6::gfx10::decode(words, image)) {
        what = "not an image descriptor";
        return false;
    }
    char text[256];
    std::snprintf(text, sizeof text, "address 0x%llx format %u %ux%ux%u type %u mips %u layers %u",
                  static_cast<unsigned long long>(image.address), image.format, image.width, image.height, image.depth,
                  unsigned(image.type), image.mip_count, image.layer_count);
    what = text;
    ID3D12Resource* owner = nullptr;
    {
        std::lock_guard lock(image_owner_mutex());
        const auto it = image_owners().find(image.address);
        if (it != image_owners().end()) {
            owner = it->second;
            owner->AddRef();
        }
    }
    if (!owner) {
        what += "; no runtime texture at that address (not read)";
        return false;
    }
    const D3D12_RESOURCE_DESC d = owner->GetDesc();
    ID3D12Device* dev = nullptr;
    bool ok = false;
    if (SUCCEEDED(owner->GetDevice(__uuidof(ID3D12Device), reinterpret_cast<void**>(&dev))) && dev) {
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout{};
        UINT rows = 0;
        UINT64 row_bytes = 0, total = 0;
        dev->GetCopyableFootprints(&d, 0, 1, 0, &layout, &rows, &row_bytes, &total);
        const bool volume = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        const std::uint64_t slices = volume ? d.DepthOrArraySize : 1;
        const std::uint64_t bytes = row_bytes * rows * slices;
        std::snprintf(text, sizeof text, "; texture dim %d %llux%ux%u DXGI %u, mip 0%s: %u rows of %llu bytes x %llu "
                      "slices (tight)", int(d.Dimension), static_cast<unsigned long long>(d.Width), d.Height,
                      unsigned(d.DepthOrArraySize), unsigned(d.Format),
                      !volume && d.DepthOrArraySize > 1 ? ", slice 0" : "", rows,
                      static_cast<unsigned long long>(row_bytes), static_cast<unsigned long long>(slices));
        what += text;
        if (!bytes || row_bytes * rows > 0xffffffffu || bytes > 0xffffffffu) {
            what += "; no footprint";
        } else if (bytes > cap) {
            what += "; over PROJECTL6_CS_CAPTURE_IMAGE_MB (not read)";
        } else {
            out.resize(std::size_t(bytes));
            const HRESULT hr = owner->ReadFromSubresource(out.data(), UINT(row_bytes), UINT(row_bytes * rows), 0, nullptr);
            ok = SUCCEEDED(hr);
            if (!ok) {
                std::snprintf(text, sizeof text, "; readback hr 0x%08lx", static_cast<unsigned long>(hr));
                what += text;
                out.clear();
            }
        }
        dev->Release();
    }
    owner->Release();
    return ok;
}

