// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 23964-24017):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: pl6_library_ps_targets.
// Preceded by: d3d12/vk/vram_mirror.inc.
// PROJECTL6_LIBRARY_TARGETS (d3d12/xs/xs_pipeline.cpp library PSOs): the colour targets a pipeline-library pixel program writes,
// the highest fragment output Location of its translated module (Index 1 outputs, a dual-source pair's second
// source, do not count; BuiltIns have no Location) plus one; 0 when it has no colour output; -1 when its translation
// or module is not found. Looked up as CreateGraphicsPipelineState will (fspx_candidates of the program's SHA-256,
// pick_entry), read once per program and cached.
extern "C" int pl6_library_ps_targets(const void* code, std::size_t size) {
    if (!code || !size) return -1;
    DeviceState* device = DeviceState::console.load();
    const pl6::ShaderLibrary* library = device ? device->library() : nullptr;
    if (!library) return -1;
    const std::span<const std::uint8_t> bytes{static_cast<const std::uint8_t*>(code), size};
    const std::string hash = pl6::sha256_hex(std::vector<std::uint8_t>(bytes.begin(), bytes.end()));
    static std::mutex mutex;
    static std::unordered_map<std::string, int> cache;
    {
        std::lock_guard lock(mutex);
        if (const auto it = cache.find(hash); it != cache.end()) return it->second;
    }
    const pl6::ShaderEntry* entry =
        pick_entry(library->fspx_candidates("ps", hash), [](const pl6::ShaderEntry&) { return true; });
    int targets = -1;
    if (entry) {
        const std::vector<std::uint32_t> words = library->spirv(*entry);
        if (words.size() > 5 && words[0] == 0x07230203u) {
            std::unordered_map<std::uint32_t, std::uint32_t> location, index;
            std::vector<std::uint32_t> outputs;
            for (std::size_t at = 5; at < words.size();) {
                const std::uint32_t count = words[at] >> 16, op = words[at] & 0xffffu;
                if (!count || at + count > words.size()) break;
                if (op == 71 && count >= 4 && words[at + 2] == 30) location[words[at + 1]] = words[at + 3];  // Location
                if (op == 71 && count >= 4 && words[at + 2] == 32) index[words[at + 1]] = words[at + 3];     // Index
                if (op == 59 && count >= 4 && words[at + 3] == 3) outputs.push_back(words[at + 2]);         // Output
                at += count;
            }
            targets = 0;
            for (const std::uint32_t id : outputs) {
                const auto l = location.find(id);
                if (l == location.end()) continue;
                const auto i = index.find(id);
                if (i != index.end() && i->second == 1) continue;
                targets = std::max(targets, int(std::min<std::uint32_t>(l->second, 7)) + 1);
            }
        }
    }
    std::lock_guard lock(mutex);
    cache[hash] = targets;
    return targets;
}

// ---- Hang dump (PROJECTL6_HANG_DUMP=<seconds>: every that many seconds, at most 8 times; F10: on demand) --------
// For a title that stops making progress without a device loss (the load after the language screen's Confirm):
// every thread's stack (module+offset frames) and, for a thread blocked in a wait system call, the handles it
// waits on with their type and state; the fence waits pending in the dispatcher; every DirectStorage queue's
// unfinished entries; and the process's memory (see memory_report).
