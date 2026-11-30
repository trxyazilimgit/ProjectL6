// What the GPU was doing when the device was lost.
//
// Always on (PROJECTL6_GPU_TRAIL=0 turns it off): a ring of the last 256 pipeline binds, dispatches, indirect commands
// and copies recorded into command buffers, with the shaders of the bound pipelines and the dispatch sizes. It is
// written on the CPU while the replay records, so it shows the end of what was submitted, not where the GPU stopped;
// a lost device prints the last 64 entries. Cost: one relaxed atomic increment and a few stores per recorded command.
//
// Diagnostic (PROJECTL6_DEVICE_FAULT=1 on a driver with VK_NV_device_diagnostic_checkpoints): every pipeline bind,
// copy and indirect command also leaves a checkpoint in its command buffer, and a lost device prints the last
// checkpoints each queue reached. VK_EXT_device_fault (on by default where the driver has it) says what address
// faulted; the checkpoints say which pipeline was running when it did.
#pragma once

#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace pl6::gpu_times {
inline bool wrappers_wanted();  // gpu_times.h (included below, before the wrappers)
}

namespace pl6::gpu_checkpoints {

inline PFN_vkCmdSetCheckpointNV set_checkpoint = nullptr;
inline PFN_vkGetQueueCheckpointDataNV get_checkpoints = nullptr;

inline std::mutex names_mutex;
inline std::unordered_map<VkShaderModule, std::string> module_names;
inline std::unordered_map<VkPipeline, std::string> pipeline_names;

inline bool on() { return set_checkpoint != nullptr; }

// The recorded-command trail (see the top of the file).
inline bool trail_on() {
    static const bool enabled = [] {
        const char* v = pl6_env::getenv("PROJECTL6_GPU_TRAIL");
        return !(v && v[0] == '0');
    }();
    return enabled;
}

// Pipelines and modules are named when the trail or the checkpoints are on (creation is rare: a map insert each).
inline bool skipping();
inline bool naming() { return on() || trail_on() || skipping() || gpu_times::wrappers_wanted(); }

inline void name_module(VkShaderModule module, const std::string& name) {
    // PROJECTL6_LOG_SHADERS=1: every shader the title uses, once, so a retranslation can start with those.
    static const bool log = [] {
        const char* v = pl6_env::getenv("PROJECTL6_LOG_SHADERS");
        return v && v[0] == '1';
    }();
    if (log && module) {
        static std::mutex log_mutex;
        static std::unordered_map<std::string, int> logged;
        std::lock_guard lock(log_mutex);
        if (logged.emplace(name, 0).second) std::fprintf(stderr, "[rt] shader used: %s\n", name.c_str());
    }
    if (!naming() || !module) return;
    std::lock_guard lock(names_mutex);
    // A module shared by several translated shaders with the same words (d3d12 create_module) keeps every name, so
    // a device-fault report does not name only the last one.
    std::string& names = module_names[module];
    if (names.empty()) {
        names = name;
    } else if (names != name && names.find(name) == std::string::npos && names.size() < 512) {
        names += " = " + name;
    }
}

// A destroyed module's names are dropped: the driver reuses handles, and a new module at an old handle used to
// inherit the old names ("lib_cs_03093 = lib_cs_03141" in a device-loss trail), while the map grew with every module
// PROJECTL6_DROP_MODULES destroyed.
inline void forget_module(VkShaderModule module) {
    if (!module) return;
    std::lock_guard lock(names_mutex);
    module_names.erase(module);
}

// The pipeline's name: the names of its stages' modules.
inline void name_pipeline(VkPipeline pipeline, const VkPipelineShaderStageCreateInfo* stages, std::size_t count) {
    if (!naming() || !pipeline) return;
    std::lock_guard lock(names_mutex);
    std::string name;
    for (std::size_t i = 0; i < count; ++i) {
        const auto it = module_names.find(stages[i].module);
        if (!name.empty()) name += " + ";
        name += it == module_names.end() ? "?" : it->second;
    }
    pipeline_names[pipeline] = name;
}

// Markers for the commands that are not a pipeline bind: the address of one of these strings.
inline const char* const kCopyBuffer = "copy buffer";
inline const char* const kCopyBufferToImage = "copy buffer to image";
inline const char* const kCopyImageToBuffer = "copy image to buffer";
inline const char* const kCopyImage = "copy image";
inline const char* const kDrawIndirect = "draw indirect";
inline const char* const kDispatchIndirect = "dispatch indirect";
inline const char* const kDispatch = "dispatch";
inline const char* const kDraw = "draw";

inline std::string describe(void* marker) {
    for (const char* tag : {kCopyBuffer, kCopyBufferToImage, kCopyImageToBuffer, kCopyImage, kDrawIndirect,
                            kDispatchIndirect, kDispatch, kDraw})
        if (marker == tag) return tag;
    // A dispatch's checkpoint: the bound compute pipeline's handle | 1 (indirect) or | 2 (direct). Handles are
    // 16-byte aligned. Before, a lost device's checkpoints all read "dispatch indirect" (run 42: 03138, 03141, 03146
    // and 03138 again were all indirect, and which one the GPU stopped in could not be told).
    // | 8: the checkpoint right after that dispatch ("after"): a stage that reached it passed the whole dispatch
    // command (top of pipe: the front end went on to what follows; bottom of pipe: the dispatch finished).
    if (const auto bits = reinterpret_cast<std::uintptr_t>(marker) & 15) {
        void* const pipeline = reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(marker) & ~std::uintptr_t(15));
        std::lock_guard lock(names_mutex);
        const auto it = pipeline_names.find(reinterpret_cast<VkPipeline>(pipeline));
        char buf[112];
        // | 4: an indirect draw (vkCmdDraw*Indirect, vkCmdDrawMeshTasksIndirectEXT) of the bound graphics pipeline.
        std::snprintf(buf, sizeof buf, "%s%s of pipeline %p", (bits & 8) ? "after " : "",
                      (bits & 4) ? kDrawIndirect : (bits & 3) == 1 ? kDispatchIndirect : kDispatch, pipeline);
        return it == pipeline_names.end() ? std::string(buf) + " (unnamed)" : std::string(buf) + " " + it->second;
    }
    std::lock_guard lock(names_mutex);
    const auto it = pipeline_names.find(reinterpret_cast<VkPipeline>(marker));
    char buf[64];
    std::snprintf(buf, sizeof buf, "bind pipeline %p", marker);
    return it == pipeline_names.end() ? std::string(buf) + " (unnamed)" : std::string(buf) + " " + it->second;
}


// ---- Breadcrumbs (VK_AMD_buffer_marker, PROJECTL6_DEVICE_FAULT=1) -------------------------------------------------
// NV checkpoints come back empty for a queue whose GPU work is stuck but not lost (run 60: "no checkpoint data" on all
// 26 queues in a hang dump), so each command buffer also gets a slot of two words in host-visible coherent memory:
// before a command the GPU's front end writes its id (top of pipe), after it the id again once all work before it is
// done (bottom of pipe). A hang dump reads every slot: "started" past "finished" is the command the GPU is in.
// Ids index a ring of what each command was (kRing entries).
inline PFN_vkCmdWriteBufferMarkerAMD write_marker = nullptr;
inline VkBuffer crumb_buffer = VK_NULL_HANDLE;
inline volatile std::uint32_t* crumb_words = nullptr;  // [slot * 2] started, [slot * 2 + 1] finished
inline constexpr std::uint32_t kSlots = 2048;
inline constexpr std::uint32_t kRing = 1u << 16;
struct Crumb {
    std::atomic<std::uint32_t> id{0};
    std::atomic<void*> marker{nullptr};
    std::atomic<VkCommandBuffer> command_buffer{VK_NULL_HANDLE};
    std::atomic<std::uint32_t> x{0}, y{0}, z{0};
    std::atomic<const char*> tag{nullptr};  // a command named by its kind (crumb_tagged), not by a marker
    std::atomic<std::uint32_t> prev{0};     // the id recorded before it into the same command buffer (sampler)
    std::atomic<std::uint64_t> args_va{0};  // an indirect draw's argument record (title VA; pending_args_va)
    std::atomic<std::uint32_t> record{0};        // PROJECTL6_DRAW_RECORD: the draw's record-time fingerprint id (0: none)
    std::atomic<std::uint64_t> args_serial{0};   // PROJECTL6_INDIRECT_ARGS: the ring entry its record was copied to
};
// Set by the replay right before a draw or dispatch, per command buffer slot (no allocation: slot_of only finds the
// slot), and taken by that command's breadcrumb: a draw/dispatch marker, not a copy or a tagged command.
inline std::atomic<std::uint32_t> pending_record[kSlots];
inline std::atomic<std::uint64_t> pending_args_serial[kSlots];
// Set by the replay right before an indirect draw: the record's title VA, taken by that draw's crumb (per command
// buffer; no thread_local: the executable's TLS block must not grow).
inline std::mutex pending_args_mutex;
inline std::unordered_map<VkCommandBuffer, std::uint64_t> pending_args;
inline void set_pending_args(VkCommandBuffer cb, std::uint64_t va) {
    std::lock_guard lock(pending_args_mutex);
    pending_args[cb] = va;
}
inline std::uint64_t take_pending_args(VkCommandBuffer cb) {
    std::lock_guard lock(pending_args_mutex);
    const auto it = pending_args.find(cb);
    if (it == pending_args.end()) return 0;
    const std::uint64_t va = it->second;
    pending_args.erase(it);
    return va;
}
inline Crumb crumbs[kRing];
inline std::atomic<std::uint32_t> crumb_next{0};
inline std::mutex slot_mutex;
inline std::unordered_map<VkCommandBuffer, std::uint32_t> slots;
// Per slot, the last id recorded into the command buffer (host side): past what the GPU started, the GPU has not
// reached the rest of its latest recording (it never began it, or stopped before that command).
inline std::atomic<std::uint32_t> slot_recorded[kSlots];

inline bool crumbs_on() { return write_marker && crumb_words; }

inline void start_sampler();
inline bool init_mesh_args(VkDevice device, PFN_vkGetDeviceProcAddr gdpa, const VkPhysicalDeviceMemoryProperties& memory);
// Makes the marker buffer (DEVICE_FAULT with VK_AMD_buffer_marker enabled). False: no breadcrumbs.
inline bool init_crumbs(VkDevice device, PFN_vkGetDeviceProcAddr gdpa, const VkPhysicalDeviceMemoryProperties& memory) {
    write_marker = reinterpret_cast<PFN_vkCmdWriteBufferMarkerAMD>(gdpa(device, "vkCmdWriteBufferMarkerAMD"));
    const auto create_buffer = reinterpret_cast<PFN_vkCreateBuffer>(gdpa(device, "vkCreateBuffer"));
    const auto requirements = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(gdpa(device, "vkGetBufferMemoryRequirements"));
    const auto allocate = reinterpret_cast<PFN_vkAllocateMemory>(gdpa(device, "vkAllocateMemory"));
    const auto bind = reinterpret_cast<PFN_vkBindBufferMemory>(gdpa(device, "vkBindBufferMemory"));
    const auto map = reinterpret_cast<PFN_vkMapMemory>(gdpa(device, "vkMapMemory"));
    if (!write_marker || !create_buffer || !requirements || !allocate || !bind || !map) return write_marker = nullptr, false;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = VkDeviceSize(kSlots) * 8;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (create_buffer(device, &info, nullptr, &crumb_buffer) != VK_SUCCESS) return write_marker = nullptr, false;
    VkMemoryRequirements req{};
    requirements(device, crumb_buffer, &req);
    std::uint32_t type = ~0u;
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (std::uint32_t i = 0; i < memory.memoryTypeCount && type == ~0u; ++i)
        if ((req.memoryTypeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & want) == want &&
            !(memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            type = i;
    for (std::uint32_t i = 0; i < memory.memoryTypeCount && type == ~0u; ++i)
        if ((req.memoryTypeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & want) == want) type = i;
    if (type == ~0u) return write_marker = nullptr, false;
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = type;
    VkDeviceMemory memory_handle = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (allocate(device, &alloc, nullptr, &memory_handle) != VK_SUCCESS ||
        bind(device, crumb_buffer, memory_handle, 0) != VK_SUCCESS ||
        map(device, memory_handle, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
        return write_marker = nullptr, false;
    crumb_words = static_cast<volatile std::uint32_t*>(mapped);
    for (std::uint32_t i = 0; i < kSlots * 2; ++i) crumb_words[i] = 0;
    init_mesh_args(device, gdpa, memory);
    start_sampler();
    return true;
}

inline std::uint32_t slot_of(VkCommandBuffer cb) {
    std::lock_guard lock(slot_mutex);
    const auto it = slots.find(cb);
    if (it != slots.end()) return it->second;
    if (slots.size() >= kSlots) return ~0u;
    const std::uint32_t slot = std::uint32_t(slots.size());
    slots.emplace(cb, slot);
    return slot;
}

// PROJECTL6_DRAW_RECORD: the next draw/dispatch breadcrumb in `cb` carries `record` (see Crumb::record).
inline void set_pending_record(VkCommandBuffer cb, std::uint32_t record) {
    if (!crumbs_on()) return;
    const std::uint32_t slot = slot_of(cb);
    if (slot != ~0u) pending_record[slot].store(record, std::memory_order_relaxed);
}

// ---- PROJECTL6_INDIRECT_ARGS (default on with the breadcrumbs; =0 off; =2 every indirect draw, not only mesh) ----------
// Right before an indirect draw's rendering scope (a copy is not allowed inside one), its first argument record (12
// bytes) is copied by the GPU into an entry of a host-visible ring, and the entry's serial written next to it: the
// device-loss report prints the group counts the GPU itself read for the draw it was in ("groups = N"), not what the
// title's buffer holds by then. The copy follows a barrier from every earlier write to the transfer read (the draw
// reads the same bytes later: read after read). Entry: words 0..2 the record, word 4 the serial's low 32 bits.
inline constexpr std::uint32_t kMeshArgs = 4096;
inline VkBuffer margs_buffer = VK_NULL_HANDLE;
inline volatile std::uint32_t* margs_words = nullptr;
inline PFN_vkCmdCopyBuffer margs_copy = nullptr;
inline PFN_vkCmdUpdateBuffer margs_update = nullptr;
inline PFN_vkCmdPipelineBarrier margs_barrier = nullptr;
inline std::atomic<std::uint64_t> margs_next{0};
inline std::atomic<std::uint64_t> margs_va[kMeshArgs];  // the record's title VA, per entry (host side)
inline int margs_mode() {
    static const int mode = [] {
        const char* v = pl6_env::getenv("PROJECTL6_INDIRECT_ARGS");
        return !v || !*v ? 1 : v[0] == '0' ? 0 : v[0] == '2' ? 2 : 1;
    }();
    return mode;
}
inline bool margs_on() { return margs_words && margs_copy && margs_update && margs_barrier && crumbs_on(); }
inline bool init_mesh_args(VkDevice device, PFN_vkGetDeviceProcAddr gdpa, const VkPhysicalDeviceMemoryProperties& memory) {
    if (!margs_mode()) return false;
    margs_copy = reinterpret_cast<PFN_vkCmdCopyBuffer>(gdpa(device, "vkCmdCopyBuffer"));
    margs_update = reinterpret_cast<PFN_vkCmdUpdateBuffer>(gdpa(device, "vkCmdUpdateBuffer"));
    margs_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(gdpa(device, "vkCmdPipelineBarrier"));
    const auto create_buffer = reinterpret_cast<PFN_vkCreateBuffer>(gdpa(device, "vkCreateBuffer"));
    const auto requirements = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(gdpa(device, "vkGetBufferMemoryRequirements"));
    const auto allocate = reinterpret_cast<PFN_vkAllocateMemory>(gdpa(device, "vkAllocateMemory"));
    const auto bind = reinterpret_cast<PFN_vkBindBufferMemory>(gdpa(device, "vkBindBufferMemory"));
    const auto map = reinterpret_cast<PFN_vkMapMemory>(gdpa(device, "vkMapMemory"));
    if (!margs_copy || !margs_update || !margs_barrier || !create_buffer || !requirements || !allocate || !bind || !map)
        return false;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = VkDeviceSize(kMeshArgs) * 32;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buffer = VK_NULL_HANDLE;
    if (create_buffer(device, &info, nullptr, &buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    requirements(device, buffer, &req);
    std::uint32_t type = ~0u;
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (std::uint32_t i = 0; i < memory.memoryTypeCount && type == ~0u; ++i)
        if ((req.memoryTypeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & want) == want &&
            !(memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            type = i;
    for (std::uint32_t i = 0; i < memory.memoryTypeCount && type == ~0u; ++i)
        if ((req.memoryTypeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & want) == want) type = i;
    if (type == ~0u) return false;
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = type;
    VkDeviceMemory memory_handle = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (allocate(device, &alloc, nullptr, &memory_handle) != VK_SUCCESS ||
        bind(device, buffer, memory_handle, 0) != VK_SUCCESS ||
        map(device, memory_handle, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
        return false;
    auto* words = static_cast<volatile std::uint32_t*>(mapped);
    for (std::uint32_t i = 0; i < kMeshArgs * 8; ++i) words[i] = 0;
    margs_buffer = buffer;
    margs_words = words;
    std::fprintf(stderr, "[rt] vulkan: PROJECTL6_INDIRECT_ARGS: the GPU copies each indirect %s draw's first record into a "
                 "%u-entry ring right before it (=0 off, =2 every indirect draw)\n",
                 margs_mode() == 2 ? "" : "mesh", kMeshArgs);
    return true;
}
// Outside a rendering scope, before an indirect draw whose record is at `offset` in `b` (title VA `va`, for the
// report). The draw's breadcrumb takes the entry (pending_args_serial). `mesh`: a mesh draw (mode 1 copies only those).
inline void margs_capture(VkCommandBuffer cb, VkBuffer b, VkDeviceSize offset, std::uint64_t va, bool mesh) {
    if (!margs_on() || !b || (!mesh && margs_mode() != 2)) return;
    const std::uint32_t slot = slot_of(cb);
    if (slot == ~0u) return;
    const std::uint64_t n = margs_next.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::uint32_t e = std::uint32_t(n % kMeshArgs);
    margs_va[e].store(va, std::memory_order_relaxed);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    margs_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0,
                  nullptr);
    const VkBufferCopy region{offset, VkDeviceSize(e) * 32, 12};
    margs_copy(cb, b, margs_buffer, 1, &region);
    const std::uint32_t tag = std::uint32_t(n);
    margs_update(cb, margs_buffer, VkDeviceSize(e) * 32 + 16, 4, &tag);
    pending_args_serial[slot].store(n, std::memory_order_relaxed);
}
// The record the GPU copied for ring entry `n`: false when the entry was not reached or was reused since.
inline bool margs_seen(std::uint64_t n, std::uint32_t out[3]) {
    if (!n || !margs_words) return false;
    const std::uint32_t e = std::uint32_t(n % kMeshArgs);
    if (margs_words[e * 8 + 4] != std::uint32_t(n)) return false;
    for (int i = 0; i < 3; ++i) out[i] = margs_words[e * 8 + i];
    return true;
}

// Before a command: a new id, recorded in the ring, written when the front end reaches it. Returns the id (0: off).
inline std::uint32_t crumb_before(VkCommandBuffer cb, void* marker, std::uint32_t x = 0, std::uint32_t y = 0,
                                  std::uint32_t z = 0) {
    if (!crumbs_on()) return 0;
    const std::uint32_t slot = slot_of(cb);
    if (slot == ~0u) return 0;
    std::uint32_t id = crumb_next.fetch_add(1, std::memory_order_relaxed) + 1;
    if (!id) id = crumb_next.fetch_add(1, std::memory_order_relaxed) + 1;
    Crumb& c = crumbs[id % kRing];
    c.marker.store(marker, std::memory_order_relaxed);
    c.command_buffer.store(cb, std::memory_order_relaxed);
    c.x.store(x, std::memory_order_relaxed);
    c.y.store(y, std::memory_order_relaxed);
    c.z.store(z, std::memory_order_relaxed);
    c.tag.store(nullptr, std::memory_order_relaxed);
    c.prev.store(slot_recorded[slot].load(std::memory_order_relaxed), std::memory_order_relaxed);
    c.args_va.store(0, std::memory_order_relaxed);
    const bool command = marker && marker != kCopyBuffer && marker != kCopyBufferToImage &&
                         marker != kCopyImageToBuffer && marker != kCopyImage;
    c.record.store(command ? pending_record[slot].exchange(0, std::memory_order_relaxed) : 0,
                   std::memory_order_relaxed);
    c.args_serial.store(command ? pending_args_serial[slot].exchange(0, std::memory_order_relaxed) : 0,
                        std::memory_order_relaxed);
    c.id.store(id, std::memory_order_release);
    write_marker(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, crumb_buffer, VkDeviceSize(slot) * 8, id);
    slot_recorded[slot].store(id, std::memory_order_relaxed);
    return id;
}
// A command named by `tag` (a string literal), with up to three of its counts.
inline std::uint32_t crumb_tagged(VkCommandBuffer cb, const char* tag, std::uint32_t x = 0, std::uint32_t y = 0,
                                  std::uint32_t z = 0) {
    const std::uint32_t id = crumb_before(cb, nullptr, x, y, z);
    if (id) crumbs[id % kRing].tag.store(tag, std::memory_order_relaxed);
    return id;
}
inline void crumb_after(VkCommandBuffer cb, std::uint32_t id) {
    if (!id || !crumbs_on()) return;
    const std::uint32_t slot = slot_of(cb);
    if (slot != ~0u) write_marker(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, crumb_buffer, VkDeviceSize(slot) * 8 + 4, id);
}

inline std::string describe(void* marker);
inline std::string crumb_text(std::uint32_t id) {
    if (!id) return "none";
    const Crumb& c = crumbs[id % kRing];
    if (c.id.load(std::memory_order_acquire) != id) return "#" + std::to_string(id) + " (overwritten)";
    char buf[96];
    std::snprintf(buf, sizeof buf, "#%u %ux%ux%u ", id, c.x.load(), c.y.load(), c.z.load());
    if (const char* tag = c.tag.load()) return buf + std::string(tag);
    return buf + describe(c.marker.load());
}

// The sampler's last oldest unfinished command per slot and when it saw it (a device loss may leave the slot words
// equal: the report then still names what the GPU was in).
inline std::atomic<std::uint32_t> sampled_oldest[kSlots];
inline std::atomic<std::uint64_t> sampled_ms[kSlots];
inline std::uint64_t crumb_now_ms() {
    return std::uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count());
}
inline bool read_title_dword(std::uint64_t va, std::uint32_t& out) {
    __try {
        out = *reinterpret_cast<const volatile std::uint32_t*>(va);
        return true;
    } __except (1) {
        return false;
    }
}
// A crumb's indirect record as the CPU reads it now (title memory, CPU address = VA).
inline std::string crumb_args_text(std::uint32_t id) {
    const Crumb& c = crumbs[id % kRing];
    if (c.id.load(std::memory_order_acquire) != id) return {};
    std::string out;
    char buf[200];
    // PROJECTL6_INDIRECT_ARGS: what the GPU itself read right before the draw.
    if (const std::uint64_t n = c.args_serial.load(std::memory_order_relaxed)) {
        std::uint32_t g[3] = {};
        if (margs_seen(n, g))
            std::snprintf(buf, sizeof buf, "; PROJECTL6_INDIRECT_ARGS: the GPU read its record as %u,%u,%u (groups = %llu) "
                          "right before it", g[0], g[1], g[2],
                          static_cast<unsigned long long>(std::uint64_t(g[0]) * g[1] * g[2]));
        else
            std::snprintf(buf, sizeof buf, "; PROJECTL6_INDIRECT_ARGS: entry #%llu not written by the GPU (not reached, or "
                          "reused)", static_cast<unsigned long long>(n));
        out += buf;
    }
    const std::uint64_t va = c.args_va.load(std::memory_order_relaxed);
    if (!va) return out;
    std::uint32_t w[3] = {};
    if (!read_title_dword(va, w[0]) || !read_title_dword(va + 4, w[1]) || !read_title_dword(va + 8, w[2])) {
        std::snprintf(buf, sizeof buf, "; its record at 0x%llx unreadable", static_cast<unsigned long long>(va));
        return out + buf;
    }
    std::snprintf(buf, sizeof buf, "; its record at 0x%llx now %u,%u,%u", static_cast<unsigned long long>(va), w[0],
                  w[1], w[2]);
    return out + buf;
}

// For the device-loss report (PROJECTL6_DRAW_RECORD): the breadcrumbs the GPU was in, per command buffer: the sampler's
// last oldest unfinished command (the last 10 s) and the last started one when it has not finished. Up to `cap`
// distinct ids into `ids`; returns how many.
inline std::size_t inflight_crumbs(std::uint32_t* ids, std::size_t cap) {
    if (!crumbs_on()) return 0;
    std::size_t n = 0;
    const auto add = [&](std::uint32_t id) {
        if (!id || n >= cap) return;
        for (std::size_t i = 0; i < n; ++i)
            if (ids[i] == id) return;
        ids[n++] = id;
    };
    const std::uint64_t now = crumb_now_ms();
    std::unique_lock lock(slot_mutex, std::try_to_lock);  // the device is lost: a holder may be stuck
    if (!lock.owns_lock()) return 0;
    for (const auto& [cb, slot] : slots) {
        const std::uint32_t sampled = sampled_oldest[slot].load(std::memory_order_relaxed);
        if (sampled && now - sampled_ms[slot].load(std::memory_order_relaxed) <= 10000) add(sampled);
        const std::uint32_t started = crumb_words[slot * 2], finished = crumb_words[slot * 2 + 1];
        if (started != finished) add(started);
    }
    return n;
}
inline std::uint32_t crumb_record(std::uint32_t id) {
    const Crumb& c = crumbs[id % kRing];
    return c.id.load(std::memory_order_acquire) == id ? c.record.load(std::memory_order_relaxed) : 0;
}

// For a hang dump: every command buffer whose last started command has not finished, with both.
inline void report_crumbs(std::FILE* out) {
    if (!crumbs_on()) return;
    {
        // What the sampler last saw each command buffer held up by (PROJECTL6_GPU_SAMPLE), the last 10 s.
        const std::uint64_t now = crumb_now_ms();
        std::lock_guard lock(slot_mutex);
        for (const auto& [cb, slot] : slots) {
            const std::uint32_t id = sampled_oldest[slot].load(std::memory_order_relaxed);
            const std::uint64_t at = sampled_ms[slot].load(std::memory_order_relaxed);
            if (!id || now - at > 10000) continue;
            const std::uint32_t finished = crumb_words[slot * 2 + 1];
            std::fprintf(out, "[rt] vulkan: breadcrumb cb %p: the sampler's last oldest unfinished command (%llu ms "
                         "ago): %s%s; last finished %s\n", static_cast<void*>(cb),
                         static_cast<unsigned long long>(now - at), crumb_text(id).c_str(),
                         crumb_args_text(id).c_str(), crumb_text(finished).c_str());
        }
    }
    std::vector<std::pair<VkCommandBuffer, std::uint32_t>> all;
    {
        std::lock_guard lock(slot_mutex);
        all.assign(slots.begin(), slots.end());
    }
    unsigned busy = 0, behind = 0;
    for (const auto& [cb, slot] : all) {
        const std::uint32_t started = crumb_words[slot * 2], finished = crumb_words[slot * 2 + 1];
        const std::uint32_t recorded = slot_recorded[slot].load(std::memory_order_relaxed);
        if (started == finished && finished == recorded) continue;
        if (started != finished) ++busy;
        else ++behind;
        // The first command recorded after what the GPU started: where it is stuck, or what it never reached.
        std::uint32_t next = 0;
        for (std::uint32_t i = 0; i < kRing; ++i) {
            const std::uint32_t id = crumbs[i].id.load(std::memory_order_acquire);
            if (id > started && id <= recorded && crumbs[i].command_buffer.load() == cb && (!next || id < next))
                next = id;
        }
        std::fprintf(out, "[rt] vulkan: breadcrumb cb %p: %s; started %s%s; finished %s; recorded up to %s; next "
                     "after started %s%s\n", static_cast<void*>(cb),
                     started != finished ? "IN A COMMAND" : "the GPU has not reached its latest recording",
                     crumb_text(started).c_str(), crumb_args_text(started).c_str(), crumb_text(finished).c_str(),
                     crumb_text(recorded).c_str(), crumb_text(next).c_str(), crumb_args_text(next).c_str());
    }
    std::fprintf(out, "[rt] vulkan: breadcrumbs: %zu command buffers, %u with a command started and not finished, "
                 "%u with recorded commands not reached\n", all.size(), busy, behind);
}


// ---- GPU sampling profiler (PROJECTL6_GPU_SAMPLE=1, needs the breadcrumbs of PROJECTL6_DEVICE_FAULT=1) ---------------
// Where the GPU's time goes, without timestamp queries: a thread reads every command buffer's breadcrumb slot about
// once a millisecond. A slot whose started id is past its finished id is executing; the oldest command of it not yet
// finished (walked back from the started one through each crumb's `prev`, down to the finished id) is what holds that
// command buffer up, and the tick is charged to it. Every 5 s the top commands by share of ticks are logged with the
// share of ticks the GPU had anything in flight. Shares add up past 100% when several queues run at once. A frame of
// seconds shows here as the one or two shaders that take it (or as a spread over everything: a GPU-wide slowdown).
inline std::string sample_name(void* marker, const char* tag) {
    if (tag) return tag;
    for (const char* t : {kCopyBuffer, kCopyBufferToImage, kCopyImageToBuffer, kCopyImage, kDrawIndirect,
                          kDispatchIndirect, kDispatch, kDraw})
        if (marker == t) return t;
    const auto bits = reinterpret_cast<std::uintptr_t>(marker) & 15;
    const auto pipeline = reinterpret_cast<VkPipeline>(reinterpret_cast<std::uintptr_t>(marker) & ~std::uintptr_t(15));
    std::string name;
    {
        std::lock_guard lock(names_mutex);
        const auto it = pipeline_names.find(pipeline);
        name = it == pipeline_names.end() ? std::string("(unnamed pipeline)") : it->second;
    }
    const char* kind = !bits ? "draw" : (bits & 4) ? "draw indirect" : (bits & 3) == 1 ? "dispatch indirect" : "dispatch";
    return std::string(kind) + " " + name;
}

inline void sample_loop() {
    struct Stat {
        std::uint64_t ticks = 0;
        std::uint32_t x = 0, y = 0, z = 0;
        const char* tag = nullptr;
    };
    std::unordered_map<void*, Stat> stats;
    std::uint64_t ticks = 0, busy = 0, in_flight = 0;
    auto since = std::chrono::steady_clock::now();
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::size_t n = 0;
        {
            std::lock_guard lock(slot_mutex);
            n = slots.size();
        }
        ++ticks;
        bool any = false;
        for (std::size_t slot = 0; slot < n; ++slot) {
            const std::uint32_t started = crumb_words[slot * 2], finished = crumb_words[slot * 2 + 1];
            if (!started || started <= finished) continue;
            std::uint32_t id = started;
            for (int k = 0; k < 512; ++k) {
                const Crumb& c = crumbs[id % kRing];
                if (c.id.load(std::memory_order_acquire) != id) break;
                const std::uint32_t p = c.prev.load(std::memory_order_relaxed);
                if (!p || p <= finished || p >= id) break;
                id = p;
            }
            sampled_oldest[slot].store(id, std::memory_order_relaxed);
            sampled_ms[slot].store(crumb_now_ms(), std::memory_order_relaxed);
            const Crumb& c = crumbs[id % kRing];
            void* key = nullptr;
            const char* tag = "(overwritten)";
            if (c.id.load(std::memory_order_acquire) == id) {
                tag = c.tag.load(std::memory_order_relaxed);
                key = tag ? const_cast<char*>(tag) : c.marker.load(std::memory_order_relaxed);
            }
            Stat& st = stats[key];
            ++st.ticks;
            st.tag = tag;
            st.x = c.x.load(std::memory_order_relaxed);
            st.y = c.y.load(std::memory_order_relaxed);
            st.z = c.z.load(std::memory_order_relaxed);
            any = true;
            ++in_flight;
        }
        if (any) ++busy;
        const auto now = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(now - since).count();
        if (seconds < 5.0) continue;
        // Pipelines rebuilt by the LRU get new handles: the shares go by name.
        struct Row {
            std::uint64_t ticks = 0;
            std::uint32_t x = 0, y = 0, z = 0;
        };
        std::unordered_map<std::string, Row> rows;
        for (const auto& [key, st] : stats) {
            Row& r = rows[sample_name(key, st.tag)];
            r.ticks += st.ticks;
            r.x = st.x, r.y = st.y, r.z = st.z;
        }
        std::vector<std::pair<std::string, Row>> sorted(rows.begin(), rows.end());
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second.ticks > b.second.ticks; });
        const double t = ticks ? double(ticks) : 1.0;
        std::fprintf(stderr, "[rt] vulkan: GPU sample over %.1f s (PROJECTL6_GPU_SAMPLE): %llu ticks, something in flight "
                     "in %.1f%%, %.2f command buffers executing on average; the oldest unfinished command, by share of "
                     "ticks:\n", seconds, static_cast<unsigned long long>(ticks), 100.0 * double(busy) / t,
                     double(in_flight) / t);
        for (std::size_t i = 0; i < sorted.size() && i < 14; ++i)
            std::fprintf(stderr, "[rt] vulkan:   %5.1f%%  %s (last %ux%ux%u)\n", 100.0 * double(sorted[i].second.ticks) / t,
                         sorted[i].first.c_str(), sorted[i].second.x, sorted[i].second.y, sorted[i].second.z);
        stats.clear();
        ticks = busy = in_flight = 0;
        since = now;
    }
}

inline void start_sampler() {
    static std::once_flag once;
    std::call_once(once, [] {
        const char* v = pl6_env::getenv("PROJECTL6_GPU_SAMPLE");
        if (!v || v[0] != '1') return;
        std::fprintf(stderr, "[rt] vulkan: PROJECTL6_GPU_SAMPLE: the breadcrumbs are sampled every ~1 ms; a report "
                             "every 5 s\n");
        std::thread(sample_loop).detach();
    });
}

// ---- Indirect-argument trace (PROJECTL6_INDIRECT_ARGS_TRACE=<pipeline name substring>[,<substring>...]) ------------
// Before each dispatch-indirect of a pipeline whose name contains one of the substrings, the 12 argument bytes are
// copied (vkCmdCopyBuffer) into a slot of a host-visible coherent ring, after a barrier making all earlier writes
// visible to the copy (it only reads them; the dispatch reads them too, read after read). Every hang dump and device
// loss prints the last entries: the group counts the GPU actually used, with the breadcrumb id of the dispatch
// (match it to "IN A COMMAND #id"). A slot still 0xdeadbeef: the GPU never reached that copy. Draw-indirect is not
// traced: it is recorded inside a render pass, where a copy is not allowed.
inline constexpr std::uint32_t kArgsSlots = 512;
struct ArgsEntry {
    std::atomic<std::uint64_t> serial{0};  // 0: never written
    std::atomic<VkCommandBuffer> command_buffer{VK_NULL_HANDLE};
    std::atomic<VkPipeline> pipeline{VK_NULL_HANDLE};
    std::atomic<VkBuffer> buffer{VK_NULL_HANDLE};
    std::atomic<std::uint64_t> offset{0};
    std::atomic<std::uint32_t> crumb{0};
    std::atomic<std::uint64_t> recorded_ms{0};
    std::atomic<VkBuffer> raw_buffer{VK_NULL_HANDLE};  // the title's record (args_raw), when dispatched from a copy
    std::atomic<std::uint64_t> raw_offset{0};
    std::atomic<std::uint64_t> raw_first{0}, raw_bytes{0};  // what of record-8 .. record+24 was copied
};
inline ArgsEntry args_entries[kArgsSlots];
inline std::atomic<std::uint64_t> args_next{0};
inline VkBuffer args_buffer = VK_NULL_HANDLE;
inline volatile std::uint32_t* args_words = nullptr;  // [slot * 16 + 0..2] x, y, z used; [slot * 16 + 8..15] raw
// The raw words: 32 bytes of the title's buffer from 8 bytes before its record (cut at the binding's ends).
inline PFN_vkCmdCopyBuffer args_copy = nullptr;
inline PFN_vkCmdPipelineBarrier args_barrier = nullptr;
inline std::uint32_t args_max[3] = {0, 0, 0};
inline std::vector<std::string> args_filters;
inline std::mutex args_match_mutex;
inline std::unordered_map<VkPipeline, bool> args_match;
// The title's own argument record when the replay dispatches from its clamped copy (vulkan_replay.h: every
// dispatch-indirect goes through the counted-dispatch copy, which clamps each group count to 65535): set just before
// the dispatch, per command buffer, and taken by the next traced dispatch in it.
struct ArgsRaw {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize low = 0, high = 0;  // the binding's range in `buffer`: the 32 bytes copied stay inside it
};
inline std::mutex args_raw_mutex;
inline std::unordered_map<VkCommandBuffer, ArgsRaw> args_raw;
inline void args_raw_source(VkCommandBuffer cb, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize low,
                            VkDeviceSize high);

inline bool args_on() { return args_words && args_copy && args_barrier && !args_filters.empty(); }

inline std::uint64_t args_now_ms() {
    return std::uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count());
}

// After device creation; `max` is maxComputeWorkGroupCount. False: off (the setting is unset, or no memory).
inline bool init_args_trace(VkDevice device, PFN_vkGetDeviceProcAddr gdpa, const VkPhysicalDeviceMemoryProperties& memory,
                            const std::uint32_t max[3]) {
    const char* v = pl6_env::getenv("PROJECTL6_INDIRECT_ARGS_TRACE");
    if (!v || !*v || (v[0] == '0' && !v[1])) return false;
    for (const char* p = v; *p;) {
        const char* e = p;
        while (*e && *e != ',') ++e;
        if (e > p) args_filters.emplace_back(p, e);
        p = *e ? e + 1 : e;
    }
    for (int i = 0; i < 3; ++i) args_max[i] = max[i];
    args_copy = reinterpret_cast<PFN_vkCmdCopyBuffer>(gdpa(device, "vkCmdCopyBuffer"));
    args_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(gdpa(device, "vkCmdPipelineBarrier"));
    const auto create_buffer = reinterpret_cast<PFN_vkCreateBuffer>(gdpa(device, "vkCreateBuffer"));
    const auto requirements =
        reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(gdpa(device, "vkGetBufferMemoryRequirements"));
    const auto allocate = reinterpret_cast<PFN_vkAllocateMemory>(gdpa(device, "vkAllocateMemory"));
    const auto bind = reinterpret_cast<PFN_vkBindBufferMemory>(gdpa(device, "vkBindBufferMemory"));
    const auto map = reinterpret_cast<PFN_vkMapMemory>(gdpa(device, "vkMapMemory"));
    if (!args_copy || !args_barrier || !create_buffer || !requirements || !allocate || !bind || !map) return false;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = VkDeviceSize(kArgsSlots) * 64;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (create_buffer(device, &info, nullptr, &args_buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    requirements(device, args_buffer, &req);
    std::uint32_t type = ~0u;
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (std::uint32_t i = 0; i < memory.memoryTypeCount && type == ~0u; ++i)
        if ((req.memoryTypeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & want) == want &&
            !(memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            type = i;
    for (std::uint32_t i = 0; i < memory.memoryTypeCount && type == ~0u; ++i)
        if ((req.memoryTypeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & want) == want) type = i;
    if (type == ~0u) return false;
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = type;
    VkDeviceMemory memory_handle = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (allocate(device, &alloc, nullptr, &memory_handle) != VK_SUCCESS ||
        bind(device, args_buffer, memory_handle, 0) != VK_SUCCESS ||
        map(device, memory_handle, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
        return false;
    for (std::uint32_t i = 0; i < kArgsSlots * 16; ++i) static_cast<volatile std::uint32_t*>(mapped)[i] = 0xdeadbeefu;
    args_words = static_cast<volatile std::uint32_t*>(mapped);
    return true;
}

inline bool args_traced(VkPipeline pipeline) {
    if (!pipeline) return false;
    {
        std::lock_guard lock(args_match_mutex);
        const auto it = args_match.find(pipeline);
        if (it != args_match.end()) return it->second;
    }
    bool match = false;
    {
        std::lock_guard lock(names_mutex);
        for (const std::string& f : args_filters) match = match || f == "*";
        const auto it = pipeline_names.find(pipeline);
        if (it != pipeline_names.end())
            for (const std::string& f : args_filters)
                match = match || f == "*" || it->second.find(f) != std::string::npos;  // "*": every pipeline
    }
    // A handle reused after destruction keeps the first answer: it only traces too much or too little.
    std::lock_guard lock(args_match_mutex);
    args_match[pipeline] = match;
    return match;
}

inline bool args_over_max(std::uint32_t slot) {
    for (int i = 0; i < 3; ++i) {
        const std::uint32_t v = args_words[slot * 16 + i];
        if (v != 0xdeadbeefu && args_max[i] && v > args_max[i]) return true;
    }
    return false;
}

inline void args_print(std::FILE* out, std::uint64_t n, const char* prefix) {
    const std::uint32_t slot = std::uint32_t(n % kArgsSlots);
    const ArgsEntry& e = args_entries[slot];
    if (e.serial.load(std::memory_order_acquire) != n) return;
    const std::uint32_t x = args_words[slot * 16], y = args_words[slot * 16 + 1], z = args_words[slot * 16 + 2];
    std::string name;
    {
        std::lock_guard lock(names_mutex);
        const auto it = pipeline_names.find(e.pipeline.load());
        name = it == pipeline_names.end() ? "(unnamed)" : it->second;
    }
    char groups[96];
    if (x == 0xdeadbeefu && y == 0xdeadbeefu && z == 0xdeadbeefu)
        std::snprintf(groups, sizeof groups, "not copied (the GPU has not reached it)");
    else
        std::snprintf(groups, sizeof groups, "%u x %u x %u groups%s", x, y, z, args_over_max(slot) ? " OVER MAX" : "");
    char raw[200] = "no raw record (dispatched from the title's buffer)";
    if (e.raw_buffer.load()) {
        // Words from record-8 to record+24; the record's three are in [ ]. "--------": outside the binding.
        const std::uint64_t off = e.raw_offset.load(), first = e.raw_first.load();
        int at = std::snprintf(raw, sizeof raw, "raw");
        for (int k = 0; k < 8; ++k) {
            const std::uint64_t word_at = off - 8 + std::uint64_t(k) * 4;
            const bool in = word_at >= first && word_at < first + e.raw_bytes.load();
            const std::uint32_t w = args_words[slot * 16 + 8 + std::uint32_t((word_at - (off - 8)) / 4)];
            char text[12];
            if (in) std::snprintf(text, sizeof text, "%08x", w);
            else std::snprintf(text, sizeof text, "--------");
            at += std::snprintf(raw + at, sizeof raw - at, "%s%s%s", k == 2 ? " [" : " ", text, k == 4 ? "]" : "");
        }
        std::snprintf(raw + at, sizeof raw - at, " at buffer %p +0x%llx", static_cast<void*>(e.raw_buffer.load()),
                      static_cast<unsigned long long>(off));
    }
    std::fprintf(out, "[rt] vulkan: %s args #%llu cb %p crumb #%u %s: buffer %p +0x%llx: %s; %s (recorded %llu ms "
                      "ago)\n",
                 prefix, static_cast<unsigned long long>(n), static_cast<void*>(e.command_buffer.load()),
                 e.crumb.load(), name.c_str(), static_cast<void*>(e.buffer.load()),
                 static_cast<unsigned long long>(e.offset.load()), groups, raw,
                 static_cast<unsigned long long>(args_now_ms() - e.recorded_ms.load()));
}

// Called in the dispatch-indirect wrapper, before the dispatch. `crumb`: its breadcrumb id (0 without breadcrumbs).
inline void args_record(VkCommandBuffer cb, VkPipeline pipeline, VkBuffer b, VkDeviceSize o, std::uint32_t crumb) {
    if (!args_on()) return;
    ArgsRaw raw{};
    {
        std::lock_guard lock(args_raw_mutex);
        if (const auto it = args_raw.find(cb); it != args_raw.end()) {
            raw = it->second;
            args_raw.erase(it);
        }
    }
    if (!args_traced(pipeline)) return;
    const std::uint64_t n = args_next.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::uint32_t slot = std::uint32_t(n % kArgsSlots);
    // The entry 64 back has most likely run: warn (rate limited) when its group counts exceed the device's limit.
    if (n > 64) {
        const std::uint64_t old = n - 64;
        if (args_entries[old % kArgsSlots].serial.load(std::memory_order_acquire) == old &&
            args_over_max(std::uint32_t(old % kArgsSlots))) {
            static std::atomic<unsigned> warned{0};
            const unsigned w = warned.fetch_add(1, std::memory_order_relaxed) + 1;
            if (w <= 16 || (w & (w - 1)) == 0) args_print(stderr, old, "WARNING: group count over the device max:");
        }
    }
    ArgsEntry& e = args_entries[slot];
    e.serial.store(0, std::memory_order_relaxed);
    for (int i = 0; i < 16; ++i) args_words[slot * 16 + i] = 0xdeadbeefu;
    const VkDeviceSize raw_first = raw.buffer ? std::max(raw.low, raw.offset >= 8 ? raw.offset - 8 : 0) : 0;
    const VkDeviceSize raw_end = raw.buffer ? std::min(raw.high, raw.offset + 24) : 0;
    e.raw_first.store(raw_first, std::memory_order_relaxed);
    e.raw_bytes.store(raw_end > raw_first ? raw_end - raw_first : 0, std::memory_order_relaxed);
    e.raw_buffer.store(raw.buffer, std::memory_order_relaxed);
    e.raw_offset.store(raw.offset, std::memory_order_relaxed);
    e.command_buffer.store(cb, std::memory_order_relaxed);
    e.pipeline.store(pipeline, std::memory_order_relaxed);
    e.buffer.store(b, std::memory_order_relaxed);
    e.offset.store(o, std::memory_order_relaxed);
    e.crumb.store(crumb, std::memory_order_relaxed);
    e.recorded_ms.store(args_now_ms(), std::memory_order_relaxed);
    e.serial.store(n, std::memory_order_release);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    args_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0,
                 nullptr);
    const VkBufferCopy region{o, VkDeviceSize(slot) * 64, 12};
    args_copy(cb, b, args_buffer, 1, &region);
    if (raw.buffer) {
        if (raw_end > raw_first) {
            // Placed at its offset from record-8 in the slot's raw words.
            const VkDeviceSize into = VkDeviceSize(slot) * 64 + 32 + (raw_first - (raw.offset - 8));
            const VkBufferCopy raw_region{raw_first, into, raw_end - raw_first};
            args_copy(cb, raw.buffer, args_buffer, 1, &raw_region);
        }
    }
}

inline void args_raw_source(VkCommandBuffer cb, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize low,
                            VkDeviceSize high) {
    if (!args_on()) return;
    std::lock_guard lock(args_raw_mutex);
    args_raw[cb] = {buffer, offset, low, high};
}

// For a hang dump and a device loss: the last `count` traced dispatches, oldest first.
inline void report_args(std::FILE* out, std::size_t count = 32) {
    if (!args_on()) return;
    const std::uint64_t last = args_next.load(std::memory_order_acquire);
    std::fprintf(out, "[rt] vulkan: indirect-argument trace (PROJECTL6_INDIRECT_ARGS_TRACE): %llu traced; device max "
                      "%u x %u x %u; the last %llu (oldest first):\n",
                 static_cast<unsigned long long>(last), args_max[0], args_max[1], args_max[2],
                 static_cast<unsigned long long>(std::min<std::uint64_t>(last, count)));
    const std::uint64_t first = last >= count ? last - count + 1 : 1;
    for (std::uint64_t n = first; n <= last; ++n) args_print(out, n, " ");
}

// ---- The trail ---------------------------------------------------------------------------------------------------
struct TrailEntry {
    std::atomic<std::uint64_t> sequence{0};  // 0: never written
    std::atomic<void*> marker{nullptr};      // a pipeline handle or one of the tags above
    std::atomic<VkCommandBuffer> command_buffer{VK_NULL_HANDLE};
    std::atomic<std::uint32_t> x{0}, y{0}, z{0};  // dispatch groups, indirect draw count, copy regions
};
inline constexpr std::size_t kTrailSize = 256;
inline TrailEntry trail[kTrailSize];
inline std::atomic<std::uint64_t> trail_next{0};

inline void note(VkCommandBuffer cb, void* marker, std::uint32_t x = 0, std::uint32_t y = 0, std::uint32_t z = 0) {
    const std::uint64_t n = trail_next.fetch_add(1, std::memory_order_relaxed) + 1;
    TrailEntry& e = trail[n % kTrailSize];
    e.marker.store(marker, std::memory_order_relaxed);
    e.command_buffer.store(cb, std::memory_order_relaxed);
    e.x.store(x, std::memory_order_relaxed);
    e.y.store(y, std::memory_order_relaxed);
    e.z.store(z, std::memory_order_relaxed);
    e.sequence.store(n, std::memory_order_release);
}

// Prints the last `count` trail entries, oldest first.
inline void (*report_extra)() = nullptr;  // vulkan_indirect_dispatch_count.h: the largest accepted indirect records
inline void report_trail(std::size_t count = 64) {
    report_args(stderr);  // the hang dump and the device loss both come here
    if (report_extra) report_extra();
    if (!trail_on()) return;
    const std::uint64_t last = trail_next.load(std::memory_order_acquire);
    if (!last) return;
    if (count > kTrailSize) count = kTrailSize;
    const std::uint64_t first = last >= count ? last - count + 1 : 1;
    std::fprintf(stderr, "[rt] vulkan: the last %llu commands recorded before the device was lost (oldest first; the "
                         "GPU may have stopped earlier; PROJECTL6_DEVICE_FAULT=1 adds where each queue stopped):\n",
                 static_cast<unsigned long long>(last - first + 1));
    for (std::uint64_t n = first; n <= last; ++n) {
        const TrailEntry& e = trail[n % kTrailSize];
        if (e.sequence.load(std::memory_order_acquire) != n) continue;  // overwritten meanwhile
        void* marker = e.marker.load(std::memory_order_relaxed);
        const std::string what = describe(marker);
        const std::uint32_t x = e.x.load(std::memory_order_relaxed), y = e.y.load(std::memory_order_relaxed),
                            z = e.z.load(std::memory_order_relaxed);
        char extra[64] = "";
        if (marker == kDispatch) std::snprintf(extra, sizeof extra, " %ux%ux%u groups", x, y, z);
        else if (marker == kDrawIndirect) std::snprintf(extra, sizeof extra, " (%u draws, stride %u)", x, y);
        std::fprintf(stderr, "[rt] vulkan:   #%llu cb %p: %s%s\n", static_cast<unsigned long long>(n),
                     static_cast<void*>(e.command_buffer.load(std::memory_order_relaxed)), what.c_str(), extra);
    }
}

// Called on device loss with every queue of the device.
inline void report(const std::vector<VkQueue>& queues) {
    if (!get_checkpoints) return;
    for (std::size_t q = 0; q < queues.size(); ++q) {
        if (!queues[q]) continue;
        std::uint32_t count = 0;
        get_checkpoints(queues[q], &count, nullptr);
        if (!count) {
            // Run 47: four queues showed finished markers and the faulting one none; naming the empty queues tells
            // which one that was.
            std::fprintf(stderr, "[rt] vulkan: queue %p (#%zu): no checkpoint data\n", static_cast<void*>(queues[q]), q);
            continue;
        }
        std::vector<VkCheckpointDataNV> data(count, VkCheckpointDataNV{VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV});
        get_checkpoints(queues[q], &count, data.data());
        for (std::uint32_t i = 0; i < count; ++i)
            std::fprintf(stderr, "[rt] vulkan: queue %p checkpoint (stage 0x%x): %s\n", static_cast<void*>(queues[q]),
                         unsigned(data[i].stage), describe(data[i].pCheckpointMarker).c_str());
    }
}

}  // namespace pl6::gpu_checkpoints

#include "gpu_times.h"  // PROJECTL6_GPU_TIMES: uses the slots, crumbs and names above; the wrappers below feed it

namespace pl6::gpu_checkpoints {

// Wrappers installed in place of the replay's function pointers when the trail or the checkpoints are on.
inline PFN_vkCmdBindPipeline real_bind_pipeline = nullptr;
inline PFN_vkCmdCopyBuffer real_copy_buffer = nullptr;
inline PFN_vkCmdCopyBufferToImage real_copy_buffer_to_image = nullptr;
inline PFN_vkCmdCopyImageToBuffer real_copy_image_to_buffer = nullptr;
inline PFN_vkCmdCopyImage real_copy_image = nullptr;
inline PFN_vkCmdDrawIndirect real_draw_indirect = nullptr;
inline PFN_vkCmdDrawIndexedIndirect real_draw_indexed_indirect = nullptr;
inline PFN_vkCmdDispatchIndirect real_dispatch_indirect = nullptr;
inline PFN_vkCmdDispatch real_dispatch = nullptr;

inline void mark(VkCommandBuffer cb, const char* tag, std::uint32_t x = 0, std::uint32_t y = 0, std::uint32_t z = 0) {
    if (set_checkpoint) set_checkpoint(cb, const_cast<char*>(tag));
    if (trail_on()) note(cb, const_cast<char*>(tag), x, y, z);
}

// The compute pipeline bound in each command buffer, for the dispatch checkpoints (only with the checkpoints on).
inline std::mutex bound_mutex;
inline std::unordered_map<VkCommandBuffer, VkPipeline> bound_compute;
inline std::unordered_map<VkCommandBuffer, VkPipeline> bound_graphics;
// An indirect draw's checkpoint: the bound graphics pipeline | 4 (| 8 after it), or the bare tag when none is known.
// Run 49 lost the device in a "draw indirect" no pipeline was named for.
inline void* draw_marker(VkCommandBuffer cb, bool after) {
    VkPipeline pipeline = VK_NULL_HANDLE;
    {
        std::lock_guard lock(bound_mutex);
        const auto it = bound_graphics.find(cb);
        if (it != bound_graphics.end()) pipeline = it->second;
    }
    const auto handle = reinterpret_cast<std::uintptr_t>(pipeline);
    if (!pipeline || (handle & 15)) return after ? nullptr : const_cast<char*>(kDrawIndirect);
    return reinterpret_cast<void*>(handle | 4 | (after ? 8 : 0));
}
inline void mark_draw_indirect(VkCommandBuffer cb, std::uint32_t n, std::uint32_t stride) {
    if (set_checkpoint) set_checkpoint(cb, draw_marker(cb, false));
    if (trail_on()) note(cb, const_cast<char*>(kDrawIndirect), n, stride);
}
inline void mark_after_draw_indirect(VkCommandBuffer cb) {
    if (!set_checkpoint) return;
    if (void* marker = draw_marker(cb, true)) set_checkpoint(cb, marker);
}
inline void* dispatch_marker(VkCommandBuffer cb, bool indirect, bool after) {
    VkPipeline pipeline = VK_NULL_HANDLE;
    {
        std::lock_guard lock(bound_mutex);
        const auto it = bound_compute.find(cb);
        if (it != bound_compute.end()) pipeline = it->second;
    }
    const auto handle = reinterpret_cast<std::uintptr_t>(pipeline);
    if (!pipeline || (handle & 15)) return after ? nullptr : const_cast<char*>(indirect ? kDispatchIndirect : kDispatch);
    return reinterpret_cast<void*>(handle | (indirect ? 1 : 2) | (after ? 8 : 0));
}
inline void mark_dispatch(VkCommandBuffer cb, bool indirect, std::uint32_t x = 0, std::uint32_t y = 0,
                          std::uint32_t z = 0) {
    const char* const tag = indirect ? kDispatchIndirect : kDispatch;
    if (set_checkpoint) set_checkpoint(cb, dispatch_marker(cb, indirect, false));
    if (trail_on()) note(cb, const_cast<char*>(tag), x, y, z);
}
// The checkpoint after a dispatch (run 44: both stages at "dispatch indirect of lib_cs_03141" could mean 03141
// running, or 03141 done and the next unmarked work stuck).
inline void mark_after_dispatch(VkCommandBuffer cb, bool indirect) {
    if (!set_checkpoint) return;
    if (void* marker = dispatch_marker(cb, indirect, true)) set_checkpoint(cb, marker);
}

// PROJECTL6_SKIP_CS=name[,name...] (diagnosis only): dispatches, direct and indirect, of a compute pipeline whose
// name (its modules' names, "lib/lib_cs_03117 = lib/lib_cs_03146") contains one of the names are not recorded. For a
// device loss that always ends in the same compute shaders (Series S/X: lib_cs_03093/03117/03084): with them skipped
// the run shows whether they are the hang. The frame then lacks their results; nothing else changes.
inline const std::vector<std::string>& skip_names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> out;
        const char* v = pl6_env::getenv("PROJECTL6_SKIP_CS");
        if (!v) return out;
        std::string cur;
        for (const char* p = v;; ++p) {
            if (!*p || *p == ',' || *p == ';' || *p == ' ') {
                if (!cur.empty()) out.push_back(cur);
                cur.clear();
                if (!*p) break;
            } else {
                cur += *p;
            }
        }
        return out;
    }();
    return names;
}
inline bool skipping() { return !skip_names().empty(); }
inline std::mutex skip_mutex;
inline std::unordered_map<VkPipeline, std::pair<std::string, bool>> skip_pipelines;  // name -> decision, per handle
inline std::unordered_map<VkCommandBuffer, bool> skip_bound;         // the bound compute pipeline is skipped
inline void note_compute_bind(VkCommandBuffer cb, VkPipeline pipeline) {
    std::string name;
    {
        std::lock_guard lock(names_mutex);
        const auto it = pipeline_names.find(pipeline);
        if (it != pipeline_names.end()) name = it->second;
    }
    std::lock_guard lock(skip_mutex);
    auto found = skip_pipelines.find(pipeline);
    if (found == skip_pipelines.end() || found->second.first != name) {  // new, or a reused handle
        bool skip = false;
        for (const std::string& n : skip_names())
            if (name.find(n) != std::string::npos) skip = true;
        found = skip_pipelines.insert_or_assign(pipeline, std::make_pair(name, skip)).first;
        if (skip) std::fprintf(stderr, "[rt] vulkan: PROJECTL6_SKIP_CS: dispatches of %p %s are skipped\n",
                               static_cast<void*>(pipeline), name.c_str());
    }
    skip_bound[cb] = found->second.second;
}
inline bool skip_dispatch(VkCommandBuffer cb) {
    if (!skipping()) return false;
    std::lock_guard lock(skip_mutex);
    const auto it = skip_bound.find(cb);
    if (it == skip_bound.end() || !it->second) return false;
    static std::atomic<unsigned> n{0};
    const unsigned k = n.fetch_add(1, std::memory_order_relaxed);
    if (k < 8 || (k & (k - 1)) == 0) std::fprintf(stderr, "[rt] vulkan: PROJECTL6_SKIP_CS: dispatch #%u skipped\n", k + 1);
    return true;
}

inline void VKAPI_CALL bind_pipeline(VkCommandBuffer cb, VkPipelineBindPoint point, VkPipeline pipeline) {
    real_bind_pipeline(cb, point, pipeline);
    gpu_times::note_bind(cb, point, pipeline);
    if (point == VK_PIPELINE_BIND_POINT_COMPUTE && skipping()) note_compute_bind(cb, pipeline);
    if (set_checkpoint || args_on()) {  // the indirect-argument trace names its dispatches by the bound pipeline
        if (set_checkpoint) set_checkpoint(cb, reinterpret_cast<void*>(pipeline));
        std::lock_guard lock(bound_mutex);
        (point == VK_PIPELINE_BIND_POINT_COMPUTE ? bound_compute : bound_graphics)[cb] = pipeline;
    }
    if (trail_on()) note(cb, reinterpret_cast<void*>(pipeline), std::uint32_t(point));
}
inline void VKAPI_CALL copy_buffer(VkCommandBuffer cb, VkBuffer src, VkBuffer dst, std::uint32_t n,
                                   const VkBufferCopy* r) {
    mark(cb, kCopyBuffer, n);
    const std::uint32_t crumb = crumb_before(cb, const_cast<char*>(kCopyBuffer), n);
    gpu_times::command(cb, kCopyBuffer, gpu_times::kTransfer);
    real_copy_buffer(cb, src, dst, n, r);
    crumb_after(cb, crumb);
}
inline void VKAPI_CALL copy_buffer_to_image(VkCommandBuffer cb, VkBuffer src, VkImage dst, VkImageLayout layout,
                                            std::uint32_t n, const VkBufferImageCopy* r) {
    mark(cb, kCopyBufferToImage, n);
    const std::uint32_t crumb = crumb_before(cb, const_cast<char*>(kCopyBufferToImage), n);
    gpu_times::command(cb, kCopyBufferToImage, gpu_times::kTransfer);
    real_copy_buffer_to_image(cb, src, dst, layout, n, r);
    crumb_after(cb, crumb);
}
inline void VKAPI_CALL copy_image_to_buffer(VkCommandBuffer cb, VkImage src, VkImageLayout layout, VkBuffer dst,
                                            std::uint32_t n, const VkBufferImageCopy* r) {
    mark(cb, kCopyImageToBuffer, n);
    const std::uint32_t crumb = crumb_before(cb, const_cast<char*>(kCopyImageToBuffer), n);
    gpu_times::command(cb, kCopyImageToBuffer, gpu_times::kTransfer);
    real_copy_image_to_buffer(cb, src, layout, dst, n, r);
    crumb_after(cb, crumb);
}
inline void VKAPI_CALL copy_image(VkCommandBuffer cb, VkImage src, VkImageLayout src_layout, VkImage dst,
                                  VkImageLayout dst_layout, std::uint32_t n, const VkImageCopy* r) {
    mark(cb, kCopyImage, n);
    const std::uint32_t crumb = crumb_before(cb, const_cast<char*>(kCopyImage), n);
    gpu_times::command(cb, kCopyImage, gpu_times::kTransfer);
    real_copy_image(cb, src, src_layout, dst, dst_layout, n, r);
    crumb_after(cb, crumb);
}
inline void VKAPI_CALL draw_indirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, std::uint32_t n,
                                     std::uint32_t stride) {
    mark_draw_indirect(cb, n, stride);
    const std::uint32_t crumb = crumb_before(cb, draw_marker(cb, false), n, stride);
    if (const std::uint64_t va = take_pending_args(cb); crumb) crumbs[crumb % kRing].args_va.store(va, std::memory_order_relaxed);
    gpu_times::command_bound(cb, false, gpu_times::kDraw);
    real_draw_indirect(cb, b, o, n, stride);
    crumb_after(cb, crumb);
    mark_after_draw_indirect(cb);
}
inline void VKAPI_CALL draw_indexed_indirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, std::uint32_t n,
                                             std::uint32_t stride) {
    mark_draw_indirect(cb, n, stride);
    const std::uint32_t crumb = crumb_before(cb, draw_marker(cb, false), n, stride);
    if (const std::uint64_t va = take_pending_args(cb); crumb) crumbs[crumb % kRing].args_va.store(va, std::memory_order_relaxed);
    gpu_times::command_bound(cb, false, gpu_times::kDraw);
    real_draw_indexed_indirect(cb, b, o, n, stride);
    crumb_after(cb, crumb);
    mark_after_draw_indirect(cb);
}
inline PFN_vkCmdDrawMeshTasksIndirectEXT real_draw_mesh_tasks_indirect = nullptr;
inline void VKAPI_CALL draw_mesh_tasks_indirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, std::uint32_t n,
                                                std::uint32_t stride) {
    mark_draw_indirect(cb, n, stride);
    const std::uint32_t crumb = crumb_before(cb, draw_marker(cb, false), n, stride);
    if (const std::uint64_t va = take_pending_args(cb); crumb) crumbs[crumb % kRing].args_va.store(va, std::memory_order_relaxed);
    gpu_times::command_bound(cb, false, gpu_times::kMesh);
    real_draw_mesh_tasks_indirect(cb, b, o, n, stride);
    crumb_after(cb, crumb);
    mark_after_draw_indirect(cb);
}
inline void VKAPI_CALL dispatch_indirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o) {
    if (skip_dispatch(cb)) return;
    mark_dispatch(cb, true);
    if (args_on()) {
        VkPipeline pipeline = VK_NULL_HANDLE;
        {
            std::lock_guard lock(bound_mutex);
            const auto it = bound_compute.find(cb);
            if (it != bound_compute.end()) pipeline = it->second;
        }
        // Before the dispatch's breadcrumb, so "IN A COMMAND" still names the dispatch; the entry carries the id that
        // breadcrumb takes next (another thread may take one in between: then it is off by a few).
        args_record(cb, pipeline, b, o, crumbs_on() ? crumb_next.load(std::memory_order_relaxed) + 1 : 0);
    }
    const std::uint32_t crumb = crumb_before(cb, dispatch_marker(cb, true, false));
    gpu_times::command_bound(cb, true, gpu_times::kCompute);
    real_dispatch_indirect(cb, b, o);
    crumb_after(cb, crumb);
    mark_after_dispatch(cb, true);
}
inline void VKAPI_CALL dispatch(VkCommandBuffer cb, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    if (skip_dispatch(cb)) return;
    mark_dispatch(cb, false, x, y, z);
    const std::uint32_t crumb = crumb_before(cb, dispatch_marker(cb, false, false), x, y, z);
    gpu_times::command_bound(cb, true, gpu_times::kCompute);
    real_dispatch(cb, x, y, z);
    crumb_after(cb, crumb);
    mark_after_dispatch(cb, false);
}

inline PFN_vkCmdDraw real_draw = nullptr;
inline PFN_vkCmdDrawIndexed real_draw_indexed = nullptr;
inline PFN_vkCmdDrawMeshTasksEXT real_draw_mesh_tasks = nullptr;
inline void* graphics_marker(VkCommandBuffer cb) {
    std::lock_guard lock(bound_mutex);
    const auto it = bound_graphics.find(cb);
    return it == bound_graphics.end() ? const_cast<char*>(kDraw) : reinterpret_cast<void*>(it->second);
}
inline void VKAPI_CALL draw(VkCommandBuffer cb, std::uint32_t vertices, std::uint32_t instances, std::uint32_t first,
                            std::uint32_t first_instance) {
    const std::uint32_t crumb = crumb_before(cb, graphics_marker(cb), vertices, instances);
    gpu_times::command_bound(cb, false, gpu_times::kDraw);
    real_draw(cb, vertices, instances, first, first_instance);
    crumb_after(cb, crumb);
}
inline void VKAPI_CALL draw_indexed(VkCommandBuffer cb, std::uint32_t indices, std::uint32_t instances,
                                    std::uint32_t first, std::int32_t base_vertex, std::uint32_t first_instance) {
    const std::uint32_t crumb = crumb_before(cb, graphics_marker(cb), indices, instances);
    gpu_times::command_bound(cb, false, gpu_times::kDraw);
    real_draw_indexed(cb, indices, instances, first, base_vertex, first_instance);
    crumb_after(cb, crumb);
}
inline void VKAPI_CALL draw_mesh_tasks(VkCommandBuffer cb, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    const std::uint32_t crumb = crumb_before(cb, graphics_marker(cb), x, y, z);
    gpu_times::command_bound(cb, false, gpu_times::kMesh);
    real_draw_mesh_tasks(cb, x, y, z);
    crumb_after(cb, crumb);
}

// More breadcrumbs (crumbs_on() only): every other command the replay records, so a command the GPU front end
// is stuck in (a barrier, a predicate or query read, an indirect count from a bad address) is named too.
inline PFN_vkCmdPipelineBarrier crumb_real_pipeline_barrier = nullptr;
inline void VKAPI_CALL crumb_pipeline_barrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkDependencyFlags flags, std::uint32_t nm, const VkMemoryBarrier* m, std::uint32_t nb, const VkBufferMemoryBarrier* b, std::uint32_t ni, const VkImageMemoryBarrier* i) {
    const std::uint32_t crumb = crumb_tagged(cb, "pipeline barrier", nm, nb, ni);
    crumb_real_pipeline_barrier(cb, src, dst, flags, nm, m, nb, b, ni, i);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdPipelineBarrier2 crumb_real_pipeline_barrier2 = nullptr;
inline void VKAPI_CALL crumb_pipeline_barrier2(VkCommandBuffer cb, const VkDependencyInfo* d) {
    const std::uint32_t crumb = crumb_tagged(cb, "pipeline barrier2", d ? d->memoryBarrierCount : 0, d ? d->bufferMemoryBarrierCount : 0, d ? d->imageMemoryBarrierCount : 0);
    crumb_real_pipeline_barrier2(cb, d);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdClearColorImage crumb_real_clear_color_image = nullptr;
inline void VKAPI_CALL crumb_clear_color_image(VkCommandBuffer cb, VkImage image, VkImageLayout layout, const VkClearColorValue* c, std::uint32_t n, const VkImageSubresourceRange* r) {
    const std::uint32_t crumb = crumb_tagged(cb, "clear color image", n);
    gpu_times::command(cb, "clear color image", gpu_times::kTransfer);
    crumb_real_clear_color_image(cb, image, layout, c, n, r);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdClearDepthStencilImage crumb_real_clear_depth_stencil_image = nullptr;
inline void VKAPI_CALL crumb_clear_depth_stencil_image(VkCommandBuffer cb, VkImage image, VkImageLayout layout, const VkClearDepthStencilValue* c, std::uint32_t n, const VkImageSubresourceRange* r) {
    const std::uint32_t crumb = crumb_tagged(cb, "clear depth stencil image", n);
    gpu_times::command(cb, "clear depth stencil image", gpu_times::kTransfer);
    crumb_real_clear_depth_stencil_image(cb, image, layout, c, n, r);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdClearAttachments crumb_real_clear_attachments = nullptr;
inline void VKAPI_CALL crumb_clear_attachments(VkCommandBuffer cb, std::uint32_t na, const VkClearAttachment* a, std::uint32_t nr, const VkClearRect* r) {
    const std::uint32_t crumb = crumb_tagged(cb, "clear attachments", na, nr);
    gpu_times::command(cb, "clear attachments", gpu_times::kTransfer);
    crumb_real_clear_attachments(cb, na, a, nr, r);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdResolveImage crumb_real_resolve_image = nullptr;
inline void VKAPI_CALL crumb_resolve_image(VkCommandBuffer cb, VkImage src, VkImageLayout sl, VkImage dst, VkImageLayout dl, std::uint32_t n, const VkImageResolve* r) {
    const std::uint32_t crumb = crumb_tagged(cb, "resolve image", n);
    gpu_times::command(cb, "resolve image", gpu_times::kTransfer);
    crumb_real_resolve_image(cb, src, sl, dst, dl, n, r);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdFillBuffer crumb_real_fill_buffer = nullptr;
inline void VKAPI_CALL crumb_fill_buffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize size, std::uint32_t data) {
    const std::uint32_t crumb = crumb_tagged(cb, "fill buffer", std::uint32_t(size));
    gpu_times::command(cb, "fill buffer", gpu_times::kTransfer);
    crumb_real_fill_buffer(cb, b, o, size, data);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdUpdateBuffer crumb_real_update_buffer = nullptr;
inline void VKAPI_CALL crumb_update_buffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize size, const void* data) {
    const std::uint32_t crumb = crumb_tagged(cb, "update buffer", std::uint32_t(size));
    gpu_times::command(cb, "update buffer", gpu_times::kTransfer);
    crumb_real_update_buffer(cb, b, o, size, data);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdBeginConditionalRenderingEXT crumb_real_begin_conditional_rendering = nullptr;
inline void VKAPI_CALL crumb_begin_conditional_rendering(VkCommandBuffer cb, const VkConditionalRenderingBeginInfoEXT* info) {
    const std::uint32_t crumb = crumb_tagged(cb, "begin conditional rendering", info ? std::uint32_t(info->offset) : 0, info ? info->flags : 0);
    crumb_real_begin_conditional_rendering(cb, info);
    gpu_times::note_conditional(cb, true);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdEndConditionalRenderingEXT crumb_real_end_conditional_rendering = nullptr;
inline void VKAPI_CALL crumb_end_conditional_rendering(VkCommandBuffer cb) {
    const std::uint32_t crumb = crumb_tagged(cb, "end conditional rendering");
    crumb_real_end_conditional_rendering(cb);
    gpu_times::note_conditional(cb, false);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdResetQueryPool crumb_real_reset_query_pool = nullptr;
inline void VKAPI_CALL crumb_reset_query_pool(VkCommandBuffer cb, VkQueryPool pool, std::uint32_t first, std::uint32_t n) {
    const std::uint32_t crumb = crumb_tagged(cb, "reset query pool", first, n);
    crumb_real_reset_query_pool(cb, pool, first, n);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdBeginQuery crumb_real_begin_query = nullptr;
inline void VKAPI_CALL crumb_begin_query(VkCommandBuffer cb, VkQueryPool pool, std::uint32_t q, VkQueryControlFlags flags) {
    const std::uint32_t crumb = crumb_tagged(cb, "begin query", q);
    crumb_real_begin_query(cb, pool, q, flags);
    gpu_times::note_query(cb, +1);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdEndQuery crumb_real_end_query = nullptr;
inline void VKAPI_CALL crumb_end_query(VkCommandBuffer cb, VkQueryPool pool, std::uint32_t q) {
    const std::uint32_t crumb = crumb_tagged(cb, "end query", q);
    crumb_real_end_query(cb, pool, q);
    gpu_times::note_query(cb, -1);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdWriteTimestamp crumb_real_write_timestamp = nullptr;
inline void VKAPI_CALL crumb_write_timestamp(VkCommandBuffer cb, VkPipelineStageFlagBits stage, VkQueryPool pool, std::uint32_t q) {
    const std::uint32_t crumb = crumb_tagged(cb, "write timestamp", q);
    crumb_real_write_timestamp(cb, stage, pool, q);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdCopyQueryPoolResults crumb_real_copy_query_pool_results = nullptr;
inline void VKAPI_CALL crumb_copy_query_pool_results(VkCommandBuffer cb, VkQueryPool pool, std::uint32_t first, std::uint32_t n, VkBuffer b, VkDeviceSize o, VkDeviceSize stride, VkQueryResultFlags flags) {
    const std::uint32_t crumb = crumb_tagged(cb, "copy query pool results", first, n, flags);
    crumb_real_copy_query_pool_results(cb, pool, first, n, b, o, stride, flags);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdBuildAccelerationStructuresKHR crumb_real_build_acceleration_structures = nullptr;
inline void VKAPI_CALL crumb_build_acceleration_structures(VkCommandBuffer cb, std::uint32_t n, const VkAccelerationStructureBuildGeometryInfoKHR* infos, const VkAccelerationStructureBuildRangeInfoKHR* const* ranges) {
    const std::uint32_t crumb = crumb_tagged(cb, "build acceleration structures", n);
    gpu_times::command(cb, "build acceleration structures", gpu_times::kOther);
    crumb_real_build_acceleration_structures(cb, n, infos, ranges);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdBeginRendering crumb_real_begin_rendering = nullptr;
inline void VKAPI_CALL crumb_begin_rendering(VkCommandBuffer cb, const VkRenderingInfo* info) {
    const std::uint32_t crumb = crumb_tagged(cb, "begin rendering", info ? info->renderArea.extent.width : 0, info ? info->renderArea.extent.height : 0, info ? info->colorAttachmentCount : 0);
    crumb_real_begin_rendering(cb, info);
    gpu_times::note_rendering(cb, true);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdEndRendering crumb_real_end_rendering = nullptr;
inline void VKAPI_CALL crumb_end_rendering(VkCommandBuffer cb) {
    const std::uint32_t crumb = crumb_tagged(cb, "end rendering");
    crumb_real_end_rendering(cb);
    gpu_times::note_rendering(cb, false);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdDrawIndirectCount crumb_real_draw_indirect_count = nullptr;
inline void VKAPI_CALL crumb_draw_indirect_count(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer cbuf, VkDeviceSize co, std::uint32_t max, std::uint32_t stride) {
    const std::uint32_t crumb = crumb_tagged(cb, "draw indirect count", max, stride);
    gpu_times::command_bound(cb, false, gpu_times::kDraw);
    crumb_real_draw_indirect_count(cb, b, o, cbuf, co, max, stride);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdDrawIndexedIndirectCount crumb_real_draw_indexed_indirect_count = nullptr;
inline void VKAPI_CALL crumb_draw_indexed_indirect_count(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer cbuf, VkDeviceSize co, std::uint32_t max, std::uint32_t stride) {
    const std::uint32_t crumb = crumb_tagged(cb, "draw indexed indirect count", max, stride);
    gpu_times::command_bound(cb, false, gpu_times::kDraw);
    crumb_real_draw_indexed_indirect_count(cb, b, o, cbuf, co, max, stride);
    crumb_after(cb, crumb);
}
inline PFN_vkCmdDrawMeshTasksIndirectCountEXT crumb_real_draw_mesh_tasks_indirect_count = nullptr;
inline void VKAPI_CALL crumb_draw_mesh_tasks_indirect_count(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer cbuf, VkDeviceSize co, std::uint32_t max, std::uint32_t stride) {
    const std::uint32_t crumb = crumb_tagged(cb, "draw mesh tasks indirect count", max, stride);
    gpu_times::command_bound(cb, false, gpu_times::kMesh);
    crumb_real_draw_mesh_tasks_indirect_count(cb, b, o, cbuf, co, max, stride);
    crumb_after(cb, crumb);
}

// Replaces the replay's pointers (a struct with the members named below) by the wrappers.
template <class Replay>
void install(Replay& r) {
    if (!on() && !trail_on() && !skipping() && !args_on() && !gpu_times::wrappers_wanted()) return;
    real_bind_pipeline = r.bind_pipeline;
    real_copy_buffer = r.copy_buffer;
    real_copy_buffer_to_image = r.copy_buffer_to_image;
    real_copy_image_to_buffer = r.copy_image_to_buffer;
    real_copy_image = r.copy_image;
    real_draw_indirect = r.draw_indirect;
    real_draw_indexed_indirect = r.draw_indexed_indirect;
    real_dispatch_indirect = r.dispatch_indirect;
    real_dispatch = r.dispatch;
    if (real_bind_pipeline) r.bind_pipeline = bind_pipeline;
    if (real_copy_buffer) r.copy_buffer = copy_buffer;
    if (real_copy_buffer_to_image) r.copy_buffer_to_image = copy_buffer_to_image;
    if (real_copy_image_to_buffer) r.copy_image_to_buffer = copy_image_to_buffer;
    if (real_copy_image) r.copy_image = copy_image;
    if (real_draw_indirect) r.draw_indirect = draw_indirect;
    if (real_draw_indexed_indirect) r.draw_indexed_indirect = draw_indexed_indirect;
    real_draw_mesh_tasks_indirect = r.draw_mesh_tasks_indirect;
    if (real_draw_mesh_tasks_indirect) r.draw_mesh_tasks_indirect = draw_mesh_tasks_indirect;
    if (real_dispatch_indirect) r.dispatch_indirect = dispatch_indirect;
    if (real_dispatch) r.dispatch = dispatch;
    // Direct draws too (bound_graphics is kept while checkpoints are on); PROJECTL6_GPU_TIMES / PROJECTL6_SUBMIT_SPLIT need them all.
    if (crumbs_on() || gpu_times::wrappers_wanted()) {
        real_draw = r.draw;
        real_draw_indexed = r.draw_indexed;
        real_draw_mesh_tasks = r.draw_mesh_tasks;
        if (real_draw) r.draw = draw;
        if (real_draw_indexed) r.draw_indexed = draw_indexed;
        if (real_draw_mesh_tasks) r.draw_mesh_tasks = draw_mesh_tasks;
        crumb_real_pipeline_barrier = r.pipeline_barrier;
        if (crumb_real_pipeline_barrier) r.pipeline_barrier = crumb_pipeline_barrier;
        crumb_real_pipeline_barrier2 = r.pipeline_barrier2;
        if (crumb_real_pipeline_barrier2) r.pipeline_barrier2 = crumb_pipeline_barrier2;
        crumb_real_clear_color_image = r.clear_color_image;
        if (crumb_real_clear_color_image) r.clear_color_image = crumb_clear_color_image;
        crumb_real_clear_depth_stencil_image = r.clear_depth_stencil_image;
        if (crumb_real_clear_depth_stencil_image) r.clear_depth_stencil_image = crumb_clear_depth_stencil_image;
        crumb_real_clear_attachments = r.clear_attachments;
        if (crumb_real_clear_attachments) r.clear_attachments = crumb_clear_attachments;
        crumb_real_resolve_image = r.resolve_image;
        if (crumb_real_resolve_image) r.resolve_image = crumb_resolve_image;
        crumb_real_fill_buffer = r.fill_buffer;
        if (crumb_real_fill_buffer) r.fill_buffer = crumb_fill_buffer;
        crumb_real_update_buffer = r.update_buffer;
        if (crumb_real_update_buffer) r.update_buffer = crumb_update_buffer;
        crumb_real_begin_conditional_rendering = r.begin_conditional_rendering;
        if (crumb_real_begin_conditional_rendering) r.begin_conditional_rendering = crumb_begin_conditional_rendering;
        crumb_real_end_conditional_rendering = r.end_conditional_rendering;
        if (crumb_real_end_conditional_rendering) r.end_conditional_rendering = crumb_end_conditional_rendering;
        crumb_real_reset_query_pool = r.reset_query_pool;
        if (crumb_real_reset_query_pool) r.reset_query_pool = crumb_reset_query_pool;
        crumb_real_begin_query = r.begin_query;
        if (crumb_real_begin_query) r.begin_query = crumb_begin_query;
        crumb_real_end_query = r.end_query;
        if (crumb_real_end_query) r.end_query = crumb_end_query;
        crumb_real_write_timestamp = r.write_timestamp;
        if (crumb_real_write_timestamp) r.write_timestamp = crumb_write_timestamp;
        crumb_real_copy_query_pool_results = r.copy_query_pool_results;
        if (crumb_real_copy_query_pool_results) r.copy_query_pool_results = crumb_copy_query_pool_results;
        crumb_real_build_acceleration_structures = r.build_acceleration_structures;
        if (crumb_real_build_acceleration_structures) r.build_acceleration_structures = crumb_build_acceleration_structures;
        crumb_real_begin_rendering = r.begin_rendering;
        if (crumb_real_begin_rendering) r.begin_rendering = crumb_begin_rendering;
        crumb_real_end_rendering = r.end_rendering;
        if (crumb_real_end_rendering) r.end_rendering = crumb_end_rendering;
        crumb_real_draw_indirect_count = r.draw_indirect_count;
        if (crumb_real_draw_indirect_count) r.draw_indirect_count = crumb_draw_indirect_count;
        crumb_real_draw_indexed_indirect_count = r.draw_indexed_indirect_count;
        if (crumb_real_draw_indexed_indirect_count) r.draw_indexed_indirect_count = crumb_draw_indexed_indirect_count;
        crumb_real_draw_mesh_tasks_indirect_count = r.draw_mesh_tasks_indirect_count;
        if (crumb_real_draw_mesh_tasks_indirect_count) r.draw_mesh_tasks_indirect_count = crumb_draw_mesh_tasks_indirect_count;
    }
}

}  // namespace pl6::gpu_checkpoints
