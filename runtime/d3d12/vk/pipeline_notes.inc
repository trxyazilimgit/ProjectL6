// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 972-1240):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: the per-pipeline notes that write globals (cbuffer-loop flag, BVH counters, note_capture_pipeline) and forget_pipeline_notes (it clears debug_tagged of helpers_early); the other notes are their own translation unit pipeline_notes.cpp since phase 2a.
// Preceded by: d3d12/vk/shader_library_load.inc.
static std::atomic<bool> g_cbuffer_loop_any{false};
static void note_cbuffer_loop_pipeline(std::uintptr_t id, int kind = 1) {
    std::lock_guard lock(cbuffer_loop_mutex());
    cbuffer_loop_pipelines()[id] = kind;
    g_cbuffer_loop_any.store(true, std::memory_order_release);
}
static std::atomic<unsigned> g_bvh_pipelines{0};
static std::atomic<ULONGLONG> g_bvh_last_created{0};

void resident_note_pipeline(std::uintptr_t id, const std::string& entry);  // PROJECTL6_RESIDENT_HEAP (defined with it)

static void note_capture_pipeline(std::uintptr_t id, const std::string& entry) {
    note_vram_mirror_pipeline(id, entry);
    resident_note_pipeline(id, entry);
    {
        std::lock_guard lock(compute_names_mutex());
        compute_names()[id] = entry;
        const bool bvh = entry.rfind("bvh/", 0) == 0 || entry.rfind("bvh_tw/", 0) == 0;
        unsigned flags = bvh ? 1u : 0u;
        if (bvh && (entry.find("CompactedSize") != std::string::npos || entry.find("Compact") != std::string::npos))
            flags |= 2u;
        if (flags) compute_flags_map()[id] = flags;
        else compute_flags_map().erase(id);
        if (bvh) {
            g_bvh_pipelines.fetch_add(1, std::memory_order_relaxed);
            g_bvh_last_created.store(GetTickCount64(), std::memory_order_relaxed);
        }
    }
    CaptureNames& c = capture_names();
    if (c.wanted.empty()) return;
    static const std::pair<const char*, const char*> twins[] = {
        {"lib_cs_03138", "lib_cs_03084"}, {"lib_cs_03141", "lib_cs_03093"}, {"lib_cs_03146", "lib_cs_03117"}};
    for (const std::string& want : c.wanted) {
        bool match = entry.find(want) != std::string::npos;
        for (const auto& [a, b] : twins)
            if (!match && ((want == a && entry.find(b) != std::string::npos) ||
                           (want == b && entry.find(a) != std::string::npos)))
                match = true;
        if (!match) continue;
        std::lock_guard lock(c.mutex);
        c.pipelines[id] = {want, entry};
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_CS_CAPTURE armed for %s (as %s, pipeline %p)\n", entry.c_str(),
                     want.c_str(), reinterpret_cast<void*>(id));
        return;
    }
}


// A destroyed pipeline's notes go with it: they were kept for the run, and a new pipeline at the same address (its
// id) inherited them (a cbuffer-loop check or a debug tag on a pipeline that has neither).
static void forget_pipeline_notes(std::uintptr_t id) {
    {
        std::lock_guard lock(probe_pipelines_mutex());
        probe_pipelines().erase(id);
    }
    if (!capture_names().wanted.empty()) {
        std::lock_guard lock(capture_names().mutex);
        capture_names().pipelines.erase(id);
    }
    if (!vram_mirror_names().wanted.empty()) {
        std::lock_guard lock(vram_mirror_names().mutex);
        vram_mirror_names().pipelines.erase(id);
    }
    {
        std::lock_guard lock(cbuffer_loop_mutex());
        cbuffer_loop_pipelines().erase(id);
    }
    {
        std::lock_guard lock(debug_tagged_mutex());
        debug_tagged().erase(id);
    }
    {
        std::lock_guard lock(pipeline_info_mutex());
        pipeline_info().erase(id);
    }
    {
        std::lock_guard lock(compute_names_mutex());
        compute_names().erase(id);
        compute_flags_map().erase(id);
    }
}
