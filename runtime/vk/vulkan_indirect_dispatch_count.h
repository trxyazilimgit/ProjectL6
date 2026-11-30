// GPU-only count gating for simple D3D12 ExecuteIndirect(DISPATCH) signatures.
// Vulkan has vkCmdDispatchIndirect but no vkCmdDispatchIndirectCount. We prepare a private indirect
// buffer with zero-group records past the GPU count, then execute all MaxCommandCount records.
#pragma once
#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <string>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>
#include "shaders/indirect_dispatch_count_spv.h"
#include "../diag/gpu_checkpoints.h"  // pipeline names for the impossible-record log
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include "vulkan_batch_recycle.h"

namespace pl6 {

struct CountedDispatch {
    VkBuffer indirect = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceAddress arguments = 0;
    VkDeviceAddress count = 0;
    VkDeviceAddress output = 0;
    std::uint32_t stride = 0;
    std::uint32_t max_count = 0;
    bool counted = true;  // false: no count buffer, every record is enabled (still clamped per group count)
    VkPipeline pipeline = VK_NULL_HANDLE;  // the dispatch's pipeline, named when a record of it is emptied (set by emit's caller)
};

// PROJECTL6_INDIRECT_EMPTY_IMPOSSIBLE (default on; 0: clamp instead) and PROJECTL6_INDIRECT_MAX_GROUPS (the total cap,
// default 2^24 groups; 0: none). See indirect_dispatch_count.comp.
inline bool indirect_empty_impossible() {
    static const bool on = [] {
        const char* v = pl6_env::getenv("PROJECTL6_INDIRECT_EMPTY_IMPOSSIBLE");
        return !(v && v[0] == '0' && !v[1]);
    }();
    return on;
}
inline std::uint32_t indirect_max_groups() {
    static const std::uint32_t cap = [] {
        const char* v = pl6_env::getenv("PROJECTL6_INDIRECT_MAX_GROUPS");
        return v && *v ? std::uint32_t(std::strtoul(v, nullptr, 0)) : (1u << 24);
    }();
    return cap;
}

class IndirectDispatchCounter {
public:
    IndirectDispatchCounter(PFN_vkGetDeviceProcAddr get, VkDevice device,
                            const VkPhysicalDeviceMemoryProperties& memory, const VkPhysicalDeviceLimits& limits)
        : get_(get), device_(device), memory_(memory), limits_(limits) {}
    ~IndirectDispatchCounter() {
        for (const auto& a : spares_) {  // PROJECTL6_BATCH_RECYCLE
            fn<PFN_vkDestroyBuffer>("vkDestroyBuffer")(device_, a.buffer, nullptr);
            fn<PFN_vkFreeMemory>("vkFreeMemory")(device_, a.memory, nullptr);
        }
        if (log_buffer_) fn<PFN_vkDestroyBuffer>("vkDestroyBuffer")(device_, log_buffer_, nullptr);
        if (log_memory_) fn<PFN_vkFreeMemory>("vkFreeMemory")(device_, log_memory_, nullptr);
        if (pipeline_) fn<PFN_vkDestroyPipeline>("vkDestroyPipeline")(device_, pipeline_, nullptr);
        if (layout_) fn<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(device_, layout_, nullptr);
    }
    IndirectDispatchCounter(const IndirectDispatchCounter&) = delete;
    IndirectDispatchCounter& operator=(const IndirectDispatchCounter&) = delete;

    // Retained by the command-buffer slot until its submission's timeline ticket completes.
    struct Batch {
        IndirectDispatchCounter& owner;
        struct Allocation {
            VkBuffer buffer = VK_NULL_HANDLE;
            VkDeviceMemory memory = VK_NULL_HANDLE;
            VkDeviceSize bytes = 0;  // the buffer's size (PROJECTL6_BATCH_RECYCLE: its size class)
        };
        std::vector<Allocation> allocations;
        VkDeviceSize used = 0;  // PROJECTL6_COUNTED_ARENA: bytes handed out from allocations.back()
        explicit Batch(IndirectDispatchCounter& value) : owner(value) {}
        ~Batch() {
            for (auto& a : allocations) {
                if (owner.keep_spare(a)) continue;  // PROJECTL6_BATCH_RECYCLE
                if (a.buffer) owner.fn<PFN_vkDestroyBuffer>("vkDestroyBuffer")(owner.device_, a.buffer, nullptr);
                if (a.memory) owner.fn<PFN_vkFreeMemory>("vkFreeMemory")(owner.device_, a.memory, nullptr);
            }
        }
        Batch(const Batch&) = delete;
        Batch& operator=(const Batch&) = delete;

        bool prepare(VkBuffer arguments, VkDeviceSize argument_offset, VkBuffer count,
                     VkDeviceSize count_offset, std::uint32_t stride, std::uint32_t max_count,
                     CountedDispatch& out) {
            out = {};
            // A null `count`: no count buffer (every record enabled); the copy then only clamps the group counts.
            const bool counted = count != VK_NULL_HANDLE;
            if (!counted) {
                count = arguments;
                count_offset = argument_offset;
            }
            if (!arguments || !count || !stride || stride % 4 || !max_count ||
                !owner.limits_.maxComputeWorkGroupCount[0] || !owner.make_pipeline()) return false;
            constexpr VkDeviceSize record_bytes = 3 * sizeof(std::uint32_t);
            if (VkDeviceSize(max_count) > std::numeric_limits<VkDeviceSize>::max() / record_bytes)
                return false;
            const VkDeviceSize bytes = VkDeviceSize(max_count) * record_bytes;
            // PROJECTL6_COUNTED_ARENA: the records go at the next aligned offset of the batch's last buffer when they fit
            // (one buffer per kCountedArenaChunk of records instead of one per counted dispatch).
            const bool arena = counted_arena();
            const VkDeviceSize need =
                arena ? (bytes + kCountedArenaAlign - 1) / kCountedArenaAlign * kCountedArenaAlign : bytes;
            if (arena && !allocations.empty() && allocations.back().bytes &&
                allocations.back().bytes - used >= need) {
                const VkDeviceSize at = used;
                used += need;
                return finish(allocations.back(), at, arguments, argument_offset, count, count_offset, stride,
                              max_count, counted, out);
            }
            // PROJECTL6_BATCH_RECYCLE: a kept buffer of the size class, or a new one of it (the GPU writes every record).
            const bool recycle = batch_recycle();
            const VkDeviceSize size = arena ? batch_size_class(std::max(need, kCountedArenaChunk), 4096)
                                      : recycle ? batch_size_class(bytes, 4096) : bytes;
            used = need;  // arena: the new buffer's first records
            if (Allocation spare{}; recycle && owner.take_spare(size, spare)) {
                allocations.push_back(spare);
                return finish(allocations.back(), 0, arguments, argument_offset, count, count_offset, stride,
                              max_count, counted, out);
            }
            VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            info.size = size;
            info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            Allocation scratch{};
            if (owner.fn<PFN_vkCreateBuffer>("vkCreateBuffer")(owner.device_, &info, nullptr, &scratch.buffer) != VK_SUCCESS)
                return false;
            allocations.push_back(scratch);  // all failure paths free it with the batch
            auto& a = allocations.back();
            VkMemoryRequirements requirements{};
            owner.fn<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(
                owner.device_, a.buffer, &requirements);
            std::uint32_t memory_type = UINT32_MAX;
            for (std::uint32_t i = 0; i < owner.memory_.memoryTypeCount; ++i) {
                if (!(requirements.memoryTypeBits & (1u << i))) continue;
                if (memory_type == UINT32_MAX) memory_type = i;
                if (owner.memory_.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
                    memory_type = i;
                    break;
                }
            }
            if (memory_type == UINT32_MAX) return false;
            VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
            flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
            allocation.allocationSize = requirements.size;
            allocation.memoryTypeIndex = memory_type;
            if (owner.fn<PFN_vkAllocateMemory>("vkAllocateMemory")(owner.device_, &allocation, nullptr, &a.memory) != VK_SUCCESS ||
                owner.fn<PFN_vkBindBufferMemory>("vkBindBufferMemory")(owner.device_, a.buffer, a.memory, 0) != VK_SUCCESS)
                return false;
            a.bytes = size;  // bound: from here it may be kept (PROJECTL6_BATCH_RECYCLE)
            return finish(a, 0, arguments, argument_offset, count, count_offset, stride, max_count, counted, out);
        }

        // The device addresses of the record and count buffers and of `a`, the batch's output buffer for the job.
        bool finish(const Allocation& a, VkDeviceSize at, VkBuffer arguments, VkDeviceSize argument_offset,
                    VkBuffer count, VkDeviceSize count_offset, std::uint32_t stride, std::uint32_t max_count,
                    bool counted, CountedDispatch& out) {
            const auto address = owner.fn<PFN_vkGetBufferDeviceAddress>("vkGetBufferDeviceAddress");
            VkBufferDeviceAddressInfo addr{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            addr.buffer = arguments;
            const VkDeviceAddress args_va = address(owner.device_, &addr);
            addr.buffer = count;
            const VkDeviceAddress count_va = address(owner.device_, &addr);
            addr.buffer = a.buffer;
            const VkDeviceAddress output_va = address(owner.device_, &addr) + at;
            if (!args_va || !count_va || output_va == at ||
                argument_offset > UINT64_MAX - args_va || count_offset > UINT64_MAX - count_va)
                return false;
            out = {a.buffer, at, args_va + argument_offset, count_va + count_offset,
                   output_va, stride, max_count, counted};
            return true;
        }
    };

    std::unique_ptr<Batch> batch() { return std::make_unique<Batch>(*this); }

    // PROJECTL6_BATCH_RECYCLE: a finished batch's output buffer is kept (false: over the cap or off, the caller frees it),
    // and a kept one of exactly `bytes` (a size class) is taken. Batches finish and start on any queue's thread.
    bool keep_spare(const Batch::Allocation& a) {
        if (!batch_recycle() || !a.buffer || !a.memory || !a.bytes) return false;
        std::lock_guard lock(spare_mutex_);
        if (spares_.size() >= kBatchMaxSpares || spare_bytes_ + a.bytes > kBatchMaxSpareBytes) return false;
        spares_.push_back(a);
        spare_bytes_ += a.bytes;
        return true;
    }
    bool take_spare(VkDeviceSize bytes, Batch::Allocation& out) {
        std::lock_guard lock(spare_mutex_);
        for (std::size_t i = spares_.size(); i-- > 0;) {
            if (spares_[i].bytes != bytes) continue;
            out = spares_[i];
            spares_[i] = spares_.back();
            spares_.pop_back();
            spare_bytes_ -= bytes;
            return true;
        }
        return false;
    }

    void emit(VkCommandBuffer cb, const CountedDispatch& job) const {
        const auto barrier = fn<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier");
        VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        before.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        before.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &before, 0, nullptr, 0, nullptr);
        fn<PFN_vkCmdBindPipeline>("vkCmdBindPipeline")(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        struct Push {
            VkDeviceAddress arguments, count, output;
            std::uint32_t stride_words, first_record, records, flags;
            VkDeviceAddress log;
            std::uint32_t max_x, max_y, max_z, max_groups, tag, pad;
        };
        static_assert(sizeof(Push) == 72);
        report_emptied();
        report_window();
        const bool empty = indirect_empty_impossible() && log_address_;
        // X up to the device's limit, at most 2^20 (this title has real records past 65535 groups in X); Y and Z
        // up to 65535 (D3D12's limit).
        const std::uint32_t max_x = std::min<std::uint32_t>(limits_.maxComputeWorkGroupCount[0], 1u << 20);
        const std::uint32_t max_y = std::min<std::uint32_t>(limits_.maxComputeWorkGroupCount[1], 65535u);
        const std::uint32_t max_z = std::min<std::uint32_t>(limits_.maxComputeWorkGroupCount[2], 65535u);
        const std::uint32_t tag = tag_of(job.pipeline);
        const VkDeviceSize dispatch_limit = VkDeviceSize(limits_.maxComputeWorkGroupCount[0]) * 64;
        // Bound per-dispatch indexing to 32 bits, even when the D3D12 stride is very large.
        // The shader loads three consecutive dwords, so leave room for the final +2.
        const VkDeviceSize index_limit = (UINT32_MAX - 2u) / (job.stride / 4);
        const VkDeviceSize chunk_limit = std::min(dispatch_limit, index_limit + 1);
        for (VkDeviceSize first = 0; first < job.max_count;) {
            const std::uint32_t count = std::uint32_t(std::min<VkDeviceSize>(chunk_limit, job.max_count - first));
            const Push push{job.arguments + first * job.stride, job.count, job.output + first * 12,
                            job.stride / 4, std::uint32_t(first), count, (job.counted ? 1u : 0u) | (empty ? 2u : 0u),
                            log_address_, max_x, max_y, max_z, indirect_max_groups(), tag, 0};
            fn<PFN_vkCmdPushConstants>("vkCmdPushConstants")(cb, layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                                             0, sizeof(push), &push);
            fn<PFN_vkCmdDispatch>("vkCmdDispatch")(cb, (count + 63u) / 64u, 1, 1);
            first += count;
        }
        VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        after.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        after.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_MEMORY_READ_BIT |
                              VK_ACCESS_MEMORY_WRITE_BIT;
        barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                0, 1, &after, 0, nullptr, 0, nullptr);
    }

private:
    template<typename T> T fn(const char* name) const { return reinterpret_cast<T>(get_(device_, name)); }
    bool make_pipeline() {
        if (pipeline_) return true;
        for (const char* name : {"vkCreateBuffer", "vkDestroyBuffer", "vkGetBufferMemoryRequirements",
             "vkAllocateMemory", "vkFreeMemory", "vkBindBufferMemory", "vkGetBufferDeviceAddress",
             "vkCreateShaderModule", "vkDestroyShaderModule", "vkCreatePipelineLayout",
             "vkDestroyPipelineLayout", "vkCreateComputePipelines", "vkDestroyPipeline",
             "vkCmdPipelineBarrier", "vkCmdBindPipeline", "vkCmdPushConstants", "vkCmdDispatch"})
            if (!get_(device_, name)) return false;
        VkShaderModule module = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkShaderModuleCreateInfo shader{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        shader.codeSize = sizeof(indirect_dispatch_count_spirv);
        shader.pCode = indirect_dispatch_count_spirv;
        bool ok = fn<PFN_vkCreateShaderModule>("vkCreateShaderModule")(device_, &shader, nullptr, &module) == VK_SUCCESS;
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 72};
        VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout_info.pushConstantRangeCount = 1;
        layout_info.pPushConstantRanges = &range;
        ok = ok && fn<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(device_, &layout_info, nullptr, &layout) == VK_SUCCESS;
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = module;
        info.stage.pName = "main";
        info.layout = layout;
        ok = ok && fn<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(
            device_, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline) == VK_SUCCESS;
        if (module) fn<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(device_, module, nullptr);
        if (!ok) {
            if (pipeline) fn<PFN_vkDestroyPipeline>("vkDestroyPipeline")(device_, pipeline, nullptr);
            if (layout) fn<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(device_, layout, nullptr);
            return false;
        }
        layout_ = layout;
        pipeline_ = pipeline;
        make_log();
        return true;
    }

    // The impossible-record log (indirect_dispatch_count.comp): host-visible coherent, so the CPU reads what the GPU
    // wrote without a fence (a diagnostic; a record is reported once its write lands). Without it the shader clamps.
    void make_log() {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = kLogWords * 4;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (fn<PFN_vkCreateBuffer>("vkCreateBuffer")(device_, &info, nullptr, &log_buffer_) != VK_SUCCESS) return;
        VkMemoryRequirements req{};
        fn<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(device_, log_buffer_, &req);
        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        std::uint32_t type = UINT32_MAX;
        for (std::uint32_t i = 0; i < memory_.memoryTypeCount && type == UINT32_MAX; ++i)
            if ((req.memoryTypeBits & (1u << i)) && (memory_.memoryTypes[i].propertyFlags & want) == want) type = i;
        const auto map = fn<PFN_vkMapMemory>("vkMapMemory");
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = type;
        void* mapped = nullptr;
        if (type == UINT32_MAX || !map ||
            fn<PFN_vkAllocateMemory>("vkAllocateMemory")(device_, &alloc, nullptr, &log_memory_) != VK_SUCCESS ||
            fn<PFN_vkBindBufferMemory>("vkBindBufferMemory")(device_, log_buffer_, log_memory_, 0) != VK_SUCCESS ||
            map(device_, log_memory_, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
            return;
        log_words_ = static_cast<volatile std::uint32_t*>(mapped);
        for (std::uint32_t i = 0; i < kLogWords; ++i) log_words_[i] = 0;
        for (std::uint32_t t = 0; t < 4096; ++t) log_words_[kStats + t * kStatWords + 2] = 0xffffffffu;
        VkBufferDeviceAddressInfo addr{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        addr.buffer = log_buffer_;
        log_address_ = fn<PFN_vkGetBufferDeviceAddress>("vkGetBufferDeviceAddress")(device_, &addr);
        // Hang dumps and device loss print each pipeline's largest accepted record (gpu_checkpoints::report_trail).
        reporter() = this;
        gpu_checkpoints::report_extra = [] {
            if (const IndirectDispatchCounter* c = reporter()) {
                c->report_largest();
                c->report_emptied_total();
            }
        };
        std::fprintf(stderr, "[rt] vulkan: indirect dispatch records that cannot be real work run empty "
                             "(PROJECTL6_INDIRECT_EMPTY_IMPOSSIBLE=%d, X <= %u, Y/Z <= 65535, X*Y*Z <= %u)%s",
                     indirect_empty_impossible() ? 1 : 0,
                     std::min<std::uint32_t>(limits_.maxComputeWorkGroupCount[0], 1u << 20), indirect_max_groups(),
                     "\n");
    }

    static const IndirectDispatchCounter*& reporter() {
        static const IndirectDispatchCounter* one = nullptr;
        return one;
    }

    // The 12 pipelines whose accepted indirect records had the most groups (PROJECTL6_INDIRECT_MAX_GROUPS below one
    // of these would empty real-looking records of it).
    void report_largest() const {
        if (!log_words_) return;
        std::vector<std::pair<std::uint32_t, VkPipeline>> top;
        {
            std::unique_lock lock(log_mutex_, std::try_to_lock);  // a device loss may come while emit holds it
            for (std::uint32_t t = 0; t < tags_.size() && t < 4096; ++t)
                if (const std::uint32_t g = log_words_[257 + t]) top.push_back({g, tags_[t]});
        }
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::fprintf(stderr, "[rt] vulkan: indirect dispatch: %zu pipelines ran records; largest X*Y*Z that ran (the "
                             "PROJECTL6_INDIRECT_MAX_GROUPS cap is %u):%s", top.size(), indirect_max_groups(), "\n");
        for (std::size_t i = 0; i < top.size() && i < 12; ++i) {
            std::string name = "(unnamed)";
            {
                std::lock_guard names(gpu_checkpoints::names_mutex);
                const auto it = gpu_checkpoints::pipeline_names.find(top[i].second);
                if (it != gpu_checkpoints::pipeline_names.end()) name = it->second;
            }
            std::fprintf(stderr, "[rt] vulkan:   %10u groups  %s%s", top[i].first, name.c_str(), "\n");
        }
    }

    std::uint32_t tag_of(VkPipeline pipeline) const {
        std::lock_guard lock(log_mutex_);
        for (std::uint32_t i = 0; i < tags_.size(); ++i)
            if (tags_[i] == pipeline) return i;
        if (tags_.size() >= 4096) return UINT32_MAX;
        tags_.push_back(pipeline);
        return std::uint32_t(tags_.size() - 1);
    }

    // PROJECTL6_INDIRECT_STATS (default on; 0 off): every 5 s, for the 8 pipelines whose indirect records ran the most
    // groups in that window, the records that ran, groups min / median (a log2 bucket) / max and their sum; then the
    // window starts over. GPU-side counts (indirect_dispatch_count.comp); a record counted as the CPU resets the
    // words may be lost.
    void report_window() const {
        static const bool on = [] {
            const char* v = pl6_env::getenv("PROJECTL6_INDIRECT_STATS");
            return !(v && v[0] == '0');
        }();
        if (!on || !log_words_) return;
        const std::uint64_t now = std::uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                                                    std::chrono::steady_clock::now().time_since_epoch())
                                                    .count());
        std::lock_guard lock(log_mutex_);
        if (!window_ms_) window_ms_ = now;
        if (now - window_ms_ < 5000) return;
        const double seconds = double(now - window_ms_) / 1000.0;
        window_ms_ = now;
        struct Row {
            std::uint32_t tag, records, sum, lo, hi, median_bucket, emptied, raw[3];
        };
        std::vector<Row> rows;
        for (std::uint32_t t = 0; t < tags_.size() && t < 4096; ++t) {
            volatile std::uint32_t* w = log_words_ + kStats + t * kStatWords;
            const std::uint32_t records = w[0], emptied = w[20];
            if (!records && !emptied) continue;
            Row row{t, records, w[1], records ? w[2] : 0, w[3], 0, emptied, {w[21], w[22], w[23]}};
            if (emptied) emptied_pipelines_.insert(tags_[t]);
            std::uint32_t seen = 0;
            for (std::uint32_t b = 0; b < 16; ++b) {
                seen += w[4 + b];
                if (seen * 2 >= records) {
                    row.median_bucket = b;
                    break;
                }
            }
            rows.push_back(row);
            for (std::uint32_t k = 0; k < kStatWords; ++k) w[k] = 0;
            w[2] = 0xffffffffu;
        }
        if (rows.empty()) return;
        // Most groups first; pipelines with emptied records always make the list.
        std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
            if ((a.emptied != 0) != (b.emptied != 0)) return a.emptied != 0;
            return a.sum > b.sum;
        });
        std::fprintf(stderr, "[rt] vulkan: indirect dispatch, last %.1f s: %zu pipelines ran records (most groups first)%s",
                     seconds, rows.size(), "\n");
        for (std::size_t i = 0; i < rows.size() && (i < 8 || rows[i].emptied); ++i) {
            const Row& row = rows[i];
            std::string name = "(unnamed)";
            {
                std::lock_guard names(gpu_checkpoints::names_mutex);
                const auto it = gpu_checkpoints::pipeline_names.find(tags_[row.tag]);
                if (it != gpu_checkpoints::pipeline_names.end()) name = it->second;
            }
            const std::uint32_t b = row.median_bucket;
            const std::uint32_t mlo = b ? 1u << (b - 1) : 0u, mhi = b ? (b == 15 ? 0xffffffffu : (1u << b) - 1) : 0u;
            char emptied[96] = "";
            if (row.emptied)
                std::snprintf(emptied, sizeof emptied, "; %u EMPTIED as impossible, the first %08x %08x %08x",
                              row.emptied, row.raw[0], row.raw[1], row.raw[2]);
            std::fprintf(stderr, "[rt] vulkan:   %-36s %7u records, groups min %u median %u..%u max %u, %u groups "
                         "in all%s%s", name.c_str(), row.records, row.lo, mlo, mhi, row.hi, row.sum, emptied, "\n");
        }
    }

    // Prints the emptied records the GPU has logged since the last call: once per pipeline with its raw words, and
    // the running total at powers of two.
    // Hang dumps and device loss: "indirect records emptied this run: N over M pipelines" (M: the pipelines named
    // by the once-per-pipeline lines and the 5 s windows).
    void report_emptied_total() const {
        if (!log_words_) return;
        std::lock_guard lock(log_mutex_);
        std::set<VkPipeline> all = emptied_pipelines_;
        for (std::uint32_t t = 0; t < tags_.size() && t < 4096; ++t)
            if (log_words_[kStats + t * kStatWords + 20]) all.insert(tags_[t]);
        for (VkPipeline p : named_) all.insert(p);
        std::fprintf(stderr, "[rt] vulkan: indirect records emptied this run: %u over %zu pipelines%s",
                     std::uint32_t(log_words_[0]), all.size(), "\n");
    }

    void report_emptied() const {
        if (!log_words_) return;
        std::lock_guard lock(log_mutex_);
        const std::uint32_t total = log_words_[0];
        if (total == reported_) return;
        for (std::uint32_t n = reported_; n < total && n < 64; ++n) {
            const std::uint32_t x = log_words_[1 + n * 4], y = log_words_[2 + n * 4], z = log_words_[3 + n * 4],
                                tag = log_words_[4 + n * 4];
            const VkPipeline pipeline = tag < tags_.size() ? tags_[tag] : VK_NULL_HANDLE;
            if (!named_.insert(pipeline).second) continue;
            std::string name = "(unnamed)";
            {
                std::lock_guard names(gpu_checkpoints::names_mutex);
                const auto it = gpu_checkpoints::pipeline_names.find(pipeline);
                if (it != gpu_checkpoints::pipeline_names.end()) name = it->second;
            }
            std::fprintf(stderr, "[rt] vulkan: indirect dispatch of %s: a record that cannot be real work ran empty: "
                                 "%08x %08x %08x (logged once per pipeline)%s", name.c_str(), x, y, z, "\n");
        }
        for (std::uint32_t n = reported_ + 1; n <= total; ++n)
            if ((n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] vulkan: indirect dispatch: %u records that cannot be real work ran empty so "
                                     "far%s", n, "\n");
        reported_ = total;
    }
    PFN_vkGetDeviceProcAddr get_;
    VkDevice device_;
    VkPhysicalDeviceMemoryProperties memory_;
    VkPhysicalDeviceLimits limits_;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    // + each tag's largest accepted X * Y * Z, + per tag 24 words of window statistics (count, sum, min, max, 16
    // log2 buckets, records emptied, the first emptied record's x y z; indirect_dispatch_count.comp).
    static constexpr std::uint32_t kStats = 1 + 64 * 4 + 4096, kStatWords = 24;
    mutable std::set<VkPipeline> emptied_pipelines_;  // every pipeline with an emptied record this run
    static constexpr std::uint32_t kLogWords = kStats + 4096 * kStatWords;
    mutable std::uint64_t window_ms_ = 0;
    VkBuffer log_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory log_memory_ = VK_NULL_HANDLE;
    volatile std::uint32_t* log_words_ = nullptr;
    VkDeviceAddress log_address_ = 0;
    mutable std::mutex log_mutex_;
    mutable std::vector<VkPipeline> tags_;
    mutable std::set<VkPipeline> named_;
    mutable std::uint32_t reported_ = 0;
    std::mutex spare_mutex_;  // PROJECTL6_BATCH_RECYCLE: the kept output buffers
    std::vector<Batch::Allocation> spares_;
    VkDeviceSize spare_bytes_ = 0;
};
}  // namespace pl6
