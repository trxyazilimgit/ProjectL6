// Translation unit of the device_vk.cpp split (phase 2a; old shims/d3d12_vulkan_device.cpp lines 972-1240): per-pipeline notes: info, cbuffer loops, capture / compute names, ABIs, VRAM mirror names, probes.
// Moved unchanged from device_vk.cpp's anonymous namespace into rt::d3d12::vk_tu (declared in vk_tu.h, taken in by
// device_vk.cpp's anonymous namespace with a using-directive); the only edit: "static" dropped from the
// definitions vk_tu.h declares.
#include "device_vk_includes.h"
#include "vk_tu.h"

namespace rt::d3d12::vk_tu {

// The last batch of mapped-texture uploads (DeviceState::UploadRing): its timeline semaphore and value, which every
// queue's next ExecuteCommandLists waits for on the GPU (console_upload_fence).
// PROJECTL6_FRAME_DUMP (d3d12/com/d3d12_com.cpp, frame_dump): each pipeline's shader names and blend state, by pipeline id,
// recorded only while the frame dump is configured.
bool frame_dump_configured() {
    static const bool on = pl6_env::GetA("PROJECTL6_FRAME_DUMP", nullptr, 0) > 0;
    return on;
}
std::mutex& pipeline_info_mutex() {
    static std::mutex m;
    return m;
}
std::unordered_map<std::uintptr_t, std::string>& pipeline_info() {
    static std::unordered_map<std::uintptr_t, std::string> m;
    return m;
}
// Always kept (the scratch-page and other per-pipeline log lines name pipelines by it), at most 256 characters a
// pipeline without PROJECTL6_FRAME_DUMP and 1024 with it.
void note_pipeline_info(std::uintptr_t id, const std::string& text) {
    pl6::frame_times::lock_timed(pipeline_info_mutex(), pl6::frame_times::kLockPipelineInfo);  // PROJECTL6_FRAME_TIMES
    std::lock_guard lock(pipeline_info_mutex(), std::adopt_lock);
    std::string& s = pipeline_info()[id];
    if (s.size() < (frame_dump_configured() ? 1024u : 256u)) s += text + " ";
}

// Pipelines whose shader loops on a constant-buffer dword (lib_cs_03138: s_ff1_i32_b32(cb[+0x24]) rounds with a
// barrier each; a zero there makes ff1 -1, ~4 billion rounds and a TDR). Their dispatches check that dword
// (console_pipeline_loops_on_cbuffer, d3d12/com/d3d12_com.cpp record_dispatch).
std::mutex& cbuffer_loop_mutex() {
    static std::mutex m;
    return m;
}
// id -> 1 for lib_cs_03138, 2 for lib_cs_03141 (loops forever on a zero header in its heap).
std::unordered_map<std::uintptr_t, int>& cbuffer_loop_pipelines() {
    static std::unordered_map<std::uintptr_t, int> s;
    return s;
}

CaptureNames& capture_names() {
    static CaptureNames* c = [] {
        auto* n = new CaptureNames;
        char v[1024] = {};
        const DWORD len = pl6_env::GetA("PROJECTL6_CS_CAPTURE", v, sizeof v);
        if (len && len < sizeof v) {
            std::string text(v);
            for (std::size_t at = 0; at <= text.size();) {
                const std::size_t end = std::min(text.find_first_of(",; ", at), text.size());
                if (end > at) n->wanted.push_back(text.substr(at, end - at));
                at = end + 1;
            }
        }
        return n;
    }();
    return *c;
}
// Compute pipelines by id, with their library names (console_note_dispatch_base's log; console_pipeline_info
// knows graphics pipelines only).
std::mutex& compute_names_mutex() {
    static std::mutex* m = new std::mutex;
    return *m;
}
std::unordered_map<std::uintptr_t, std::string>& compute_names() {
    static auto* m = new std::unordered_map<std::uintptr_t, std::string>;
    return *m;
}
std::unordered_map<std::uintptr_t, unsigned>& compute_flags_map() {
    static auto* m = new std::unordered_map<std::uintptr_t, unsigned>;
    return *m;
}
std::mutex& pipeline_abi_mutex() {
    static std::mutex m;
    return m;
}
std::unordered_map<std::uintptr_t, ConsolePipelineAbi>& pipeline_abis() {
    static auto* m = new std::unordered_map<std::uintptr_t, ConsolePipelineAbi>;
    return *m;
}
void note_pipeline_abi(std::uintptr_t id, const pl6::ShaderEntry& e, bool pixel, bool mesh) {
    std::lock_guard lock(pipeline_abi_mutex());
    ConsolePipelineAbi& a = pipeline_abis()[id];
    const int k = pixel ? 1 : 0;
    a.known = true;
    if (mesh) {
        a.mesh = true;
        a.mesh_user_data_shift = e.mesh_user_data_shift;
    }
    a.sgprs[k] = e.user_sgpr_mask;
    a.resource_heap[k] = e.resource_heap_indexed;
    a.sampler_heap[k] = e.sampler_heap_indexed;
    a.names[k] = e.name;
}
VramMirrorNames& vram_mirror_names() {
    static VramMirrorNames* n = [] {
        auto* m = new VramMirrorNames;
        char v[1024] = {};
        const DWORD len = pl6_env::GetA("PROJECTL6_VRAM_MIRROR", v, sizeof v);
        if (len && len < sizeof v && !(v[0] == '0' && !v[1])) {
            const std::string text(v);
            for (std::size_t at = 0; at <= text.size();) {
                const std::size_t end = std::min(text.find_first_of(",; ", at), text.size());
                if (end > at) m->wanted.push_back(text.substr(at, end - at));
                at = end + 1;
            }
        }
        return m;
    }();
    return *n;
}
void note_vram_mirror_pipeline(std::uintptr_t id, const std::string& entry) {
    VramMirrorNames& n = vram_mirror_names();
    if (n.wanted.empty()) return;
    std::lock_guard lock(n.mutex);
    n.pipelines.erase(id);
    for (const std::string& want : n.wanted)
        if (entry.find(want) != std::string::npos) {
            n.pipelines[id] = entry;
            n.any.store(true, std::memory_order_release);
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_MIRROR armed for %s (pipeline %p)\n", entry.c_str(),
                         reinterpret_cast<void*>(id));
            return;
        }
}
bool vram_mirror_wanted_impl(std::uintptr_t pipeline) {
    VramMirrorNames& n = vram_mirror_names();
    if (!n.any.load(std::memory_order_acquire)) return false;
    std::lock_guard lock(n.mutex);
    return n.pipelines.count(pipeline) != 0;
}
// A PSO with a depth-bounds test used to be refused (E_NOTIMPL): Series S run 12 had 14 such PSOs fail right before
// the language Confirm, their draws dropped. The test is dropped instead (the pipeline draws more pixels than the
// console would, not none). PROJECTL6_DEPTH_BOUNDS_REFUSE=1 restores the refusal.
bool refuse_depth_bounds() {
    static const bool refuse = [] {
        char v[4] = {};
        return pl6_env::GetA("PROJECTL6_DEPTH_BOUNDS_REFUSE", v, sizeof v) && v[0] == '1';
    }();
    return refuse;
}

// PROJECTL6_DRAW_PROBE=<name part>[,<name part>...] (default sga_dr, =0 off): graphics pipelines whose stage names contain it; their
// draws log their buffers and what backs each one's first and last byte (d3d12/com/d3d12_com.cpp, probe_draw). Run 11 lost
// the device in a draw of %sga_dr_vs_pos_color + sga_dr_ps reading a host address outside every import.
std::mutex& probe_pipelines_mutex() {
    static std::mutex m;
    return m;
}
std::unordered_map<std::uintptr_t, std::string>& probe_pipelines() {
    static std::unordered_map<std::uintptr_t, std::string> m;
    return m;
}
void note_probe_pipeline(std::uintptr_t id, const std::string& entry) {
    // A comma-separated list: a pipeline is probed when a stage name contains any of the parts.
    static const std::vector<std::string> wants = [] {
        char v[256] = {};
        const DWORD n = pl6_env::GetA("PROJECTL6_DRAW_PROBE", v, sizeof v);
        const std::string all = n && n < sizeof v ? std::string(v) : std::string("sga_dr");
        std::vector<std::string> out;
        if (all == "0") return out;
        for (std::size_t at = 0; at <= all.size();) {
            const std::size_t comma = std::min(all.find(',', at), all.size());
            if (comma > at) out.push_back(all.substr(at, comma - at));
            at = comma + 1;
        }
        return out;
    }();
    if (std::none_of(wants.begin(), wants.end(),
                     [&](const std::string& w) { return entry.find(w) != std::string::npos; }))
        return;
    std::lock_guard lock(probe_pipelines_mutex());
    std::string& s = probe_pipelines()[id];
    if (s.size() < 256) s += (s.empty() ? "" : " + ") + entry;
}


}  // namespace rt::d3d12::vk_tu
