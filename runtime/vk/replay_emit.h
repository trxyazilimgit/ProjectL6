#pragma once

#include "replay_list.h"

namespace pl6 {

// A submission is planned against the currently published query state plus its own earlier lists.
// Keep every physical pool referenced by the recorded batch alive until that batch completes.
class QueryReplay {
public:
    // `statistics_pool` holds the list's pipeline-statistics segments (plan_statistics_segments). Without one, the
    // list's statistics queries are not split: ordinary helper commands are refused, as are resolves that dispatch.
    ReplayResult plan(PreparedList& list, const std::shared_ptr<const OcclusionSegmentPool>& pool = {},
                      std::uint32_t base = 0, bool can_sum = false,
                      const std::shared_ptr<const OcclusionSegmentPool>& statistics_pool = {},
                      std::uint32_t statistics_base = 0) {
        if (list.segment_count) {
            if (!pool) return ReplayResult::unsupported;
            retain(pool);
            list.segment_pool = pool->pool;
            list.segment_base = base;
        }
        if (list.statistics_segment_count) {
            const bool mesh = std::find(list.statistics_mesh.begin(), list.statistics_mesh.end(), 1) !=
                              list.statistics_mesh.end();
            if (statistics_pool && (!mesh || statistics_pool->mesh_pool)) {
                retain(statistics_pool);
                list.statistics_pool = statistics_pool->pool;
                list.statistics_mesh_pool = statistics_pool->mesh_pool;
                list.statistics_base = statistics_base;
            } else if (mesh) {
                // Unsplit, the query would be active around a mesh draw with counters Vulkan forbids there.
                return ReplayResult::unsupported;
            } else if (list.statistics_overlaps) {
                // Whole queries on the heap pool would keep two pipeline-statistics queries active at once.
                return ReplayResult::unsupported;
            } else {
                for (const auto& command : list.commands)
                    if (command.statistics_end != detail::PreparedQuery::no_segment)
                        return ReplayResult::unsupported;
                for (auto& query : list.queries) {
                    query.statistics_end = query.statistics_begin = detail::PreparedQuery::no_segment;
                    query.statistics_count = 0;
                }
                list.statistics_segment_count = 0;
            }
        }
        for (auto& query : list.queries) {
            const Command& command = list.list->commands()[query.command];
            if (const auto* begin = std::get_if<BeginQuery>(&command)) {
                pending_[{query.heap, begin->index}] = {};
            } else if (const auto* end = std::get_if<EndQuery>(&command)) {
                Value result{true, {}};
                if (query.result_count) result.occlusion = {pool, base + query.first_result, query.result_count};
                if (query.statistics_count)
                    result.occlusion = {statistics_pool, statistics_base + query.statistics_first,
                                        query.statistics_count};
                pending_[{query.heap, end->index}] = std::move(result);
            } else {
                const auto& resolve = std::get<ResolveQueries>(command);
                const bool binary = resolve.type == d3d12_query::binary_occlusion;
                const bool statistics = resolve.type == d3d12_query::pipeline_statistics;
                // A helper dispatch inside an unsplit statistics query would count in the application's
                // CSInvocations.
                const bool uncounted = !query.statistics_active ||
                                       query.statistics_end != detail::PreparedQuery::no_segment;
                const std::uint32_t size = query_result_size(resolve.type);
                const auto offset = list.commands[query.command].binding.buffer_offset + resolve.offset;
                for (std::uint32_t i = 0; i < resolve.count; ++i) {
                    const auto index = resolve.first + i;
                    const auto value = lookup(*query.heap, index);
                    if (binary && value.ended && !uncounted) return ReplayResult::unsupported;
                    needs_binary |= binary && value.ended;
                    detail::QueryResolveRun run{value.ended ? query.heap->pool : VK_NULL_HANDLE,
                                                index, 1, offset + VkDeviceSize(i) * size};
                    if (value.occlusion.segments) {
                        if (resolve.type != d3d12_query::occlusion && !binary && !statistics)
                            return ReplayResult::invalid_query;
                        const auto& saved = value.occlusion;
                        const std::uint8_t* kinds = saved.segments->mesh.empty() ? nullptr
                                                                                 : saved.segments->mesh.data();
                        // A mesh segment's four counters go through the sum to land in their D3D12 fields.
                        const bool any_mesh = kinds && std::find(kinds + saved.first, kinds + saved.first + saved.count,
                                                                 std::uint8_t(1)) != kinds + saved.first + saved.count;
                        run = {saved.segments->pool, saved.first, saved.count, run.offset,
                               saved.count > 1 || any_mesh, saved.segments->mesh_pool, kinds};
                        if (any_mesh && !statistics) return ReplayResult::invalid_query;
                        if (!can_sum || (run.sum && !uncounted)) return ReplayResult::unsupported;
                        if (statistics) needs_statistics_sum |= run.sum;
                        else if (binary) (run.sum ? needs_sum_binary : needs_binary) = true;
                        else needs_sum |= run.sum;
                        retain(saved.segments);
                    }
                    if (!query.resolves.empty() && !run.sum && run.count == 1) {
                        auto& last = query.resolves.back();
                        if (!last.sum && last.pool == run.pool && last.first + last.count == run.first) {
                            ++last.count;
                            continue;
                        }
                    }
                    query.resolves.push_back(run);
                }
            }
        }
        return ReplayResult::success;
    }

    void commit() {
        for (auto& [key, result] : pending_) {
            const auto [heap, index] = key;
            heap->ended[index] = result.ended;
            if (result.occlusion.segments) heap->occlusion[index] = std::move(result.occlusion);
            else heap->occlusion.erase(index);
        }
    }

    bool needs_sum = false;
    bool needs_binary = false;
    bool needs_statistics_sum = false;
    bool needs_sum_binary = false;  // a binary query whose segments must be summed before the 0/1 normalize
    std::vector<std::shared_ptr<const OcclusionSegmentPool>> retained;

private:
    struct Value {
        bool ended = false;
        OcclusionResult occlusion;
    };

    Value lookup(QueryPool& heap, std::uint32_t index) const {
        if (const auto it = pending_.find({&heap, index}); it != pending_.end()) return it->second;
        if (const auto it = heap.occlusion.find(index); it != heap.occlusion.end()) return {true, it->second};
        return {heap.ended[index], {}};
    }

    void retain(const std::shared_ptr<const OcclusionSegmentPool>& pool) {
        if (std::find(retained.begin(), retained.end(), pool) == retained.end()) retained.push_back(pool);
    }

    std::map<std::pair<QueryPool*, std::uint32_t>, Value> pending_;
};

namespace detail {

// A physical pipeline-statistics segment (plan_statistics_segments), in the pool its kind needs.
inline VkQueryPool statistics_segment_pool(const PreparedList& list, std::uint32_t segment) {
    return list.statistics_mesh[segment] ? list.statistics_mesh_pool : list.statistics_pool;
}

inline void end_statistics_segment(const PreparedList& list, std::uint32_t segment, VkCommandBuffer cb,
                                   const ReplayFunctions& vk) {
    if (segment == PreparedQuery::no_segment) return;
    vk.end_query(cb, statistics_segment_pool(list, segment), list.statistics_base + segment);
}

inline void begin_statistics_segment(const PreparedList& list, std::uint32_t segment, VkCommandBuffer cb,
                                     const ReplayFunctions& vk) {
    if (segment == PreparedQuery::no_segment) return;
    const auto pool = statistics_segment_pool(list, segment);
    vk.reset_query_pool(cb, pool, list.statistics_base + segment, 1);
    vk.begin_query(cb, pool, list.statistics_base + segment, 0);
}

}  // namespace detail

inline void emit_query(const PreparedList& list, const detail::PreparedQuery& query, VkCommandBuffer cb,
                       const ReplayFunctions& vk, const VkConditionalRenderingBeginInfoEXT& predicate) {
    constexpr auto none = detail::PreparedQuery::no_segment;
    if (query.end_segment != none || query.begin_segment != none) {
        if (query.end_segment != none) vk.end_query(cb, list.segment_pool, list.segment_base + query.end_segment);
        if (query.begin_segment != none) {
            const auto index = list.segment_base + query.begin_segment;
            vk.reset_query_pool(cb, list.segment_pool, index, 1);
            vk.begin_query(cb, list.segment_pool, index, list.precise_segments ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
        }
        return;
    }
    // A split pipeline-statistics query (plan_statistics_segments): its counters run in the physical segments.
    const auto end_statistics = [&] { detail::end_statistics_segment(list, query.statistics_end, cb, vk); };
    const auto begin_statistics = [&] { detail::begin_statistics_segment(list, query.statistics_begin, cb, vk); };
    const auto& command = list.list->commands()[query.command];
    const QueryPool& heap = *query.heap;
    if (!std::holds_alternative<ResolveQueries>(command) &&
        (query.statistics_begin != none || query.statistics_end != none)) {
        end_statistics();
        begin_statistics();
        return;
    }
    // A heap without a Vulkan pool (stream-output statistics: the layer has no stream output) runs nothing for
    // BeginQuery and EndQuery; its resolves were planned as zero fills.
    if (!heap.pool && !std::holds_alternative<ResolveQueries>(command)) return;
    if (const auto* begin = std::get_if<BeginQuery>(&command)) {
        vk.reset_query_pool(cb, heap.pool, begin->index, 1);
        const bool precise = begin->type == d3d12_query::occlusion && heap.precise;
        vk.begin_query(cb, heap.pool, begin->index, precise ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
    } else if (const auto* end = std::get_if<EndQuery>(&command)) {
        if (end->type == d3d12_query::timestamp) {
            vk.reset_query_pool(cb, heap.pool, end->index, 1);
            vk.write_timestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, heap.pool, end->index);
        } else {
            vk.end_query(cb, heap.pool, end->index);
        }
    } else {
        const auto& resolve = std::get<ResolveQueries>(command);
        const bool binary = resolve.type == d3d12_query::binary_occlusion;
        const auto size = query_result_size(resolve.type);
        const auto dst = list.commands[query.command].binding.buffer;
        // ResolveQueryData is unconditional in D3D12. Suspend conditional rendering for the whole resolve rather
        // than only before helper dispatches: on Intel's Windows Vulkan driver, vkCmdFillBuffer (used for un-ended
        // queries) is suppressed inside an active conditional rendering scope after PredicateReducer::capture's
        // compute dispatch (D3D-148).
        const bool suspend = predicate.buffer && !query.resolves.empty();
        end_statistics();
        if (suspend) vk.end_conditional_rendering(cb);
        if (resolve.type == d3d12_query::timestamp && vk.order_timestamp_copy &&
            std::any_of(query.resolves.begin(), query.resolves.end(), [](const auto& run) { return run.pool; }))
            vk.order_timestamp_copy(cb);
        for (const auto& run : query.resolves) {
            if (!run.pool) {
                vk.fill_buffer(cb, dst, run.offset, VkDeviceSize(run.count) * size, 0);
            } else if (run.sum && resolve.type == d3d12_query::pipeline_statistics) {
                vk.sum_statistics(cb, run.pool, run.mesh_pool, run.mesh, run.first, run.count, dst, run.offset);
            } else if (run.sum && binary) {
                vk.sum_binary_occlusion(cb, run.pool, run.first, run.count, dst, run.offset);
            } else if (run.sum || binary) {
                const auto& resolve_occlusion = run.sum ? vk.sum_occlusion : vk.resolve_binary_occlusion;
                resolve_occlusion(cb, run.pool, run.first, run.count, dst, run.offset);
            } else {
                vk.copy_query_pool_results(cb, run.pool, run.first, run.count, dst, run.offset, size,
                                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            }
        }
        if (suspend) vk.begin_conditional_rendering(cb, &predicate);
        begin_statistics();
    }
}

// Ends the debug labels a submission left open, so every command buffer is balanced as Vulkan requires.
inline void close_labels(VkCommandBuffer command_buffer, const ReplayFunctions& vk, std::uint32_t& open_labels) {
    for (; open_labels && vk.end_label; --open_labels) vk.end_label(command_buffer);
    open_labels = 0;
}

// Writes a prepared list. With a tracker, barriers start from the tracked layouts and update them.
// `open_labels` counts the debug labels begun and not yet ended in this command buffer: an EndEvent with none open
// is dropped (Vulkan requires a matching begin), and the caller ends what is still open before it ends the buffer
// (close_labels). Without it, the list's own events are balanced at its end.
inline void emit(const PreparedList& prepared, VkCommandBuffer command_buffer, const ReplayFunctions& vk,
                 LayoutTracker* tracker = nullptr, std::uint32_t* open_labels = nullptr) {
    std::uint32_t own_labels = 0;
    std::uint32_t& labels = open_labels ? *open_labels : own_labels;
    const auto commands = prepared.list->commands();
    const bool separate = vk.separate_depth_stencil_layouts;
    const VulkanAccess transfer_dst = vulkan_access(d3d12_state::copy_dest, false);
    // The extension is enabled: barriers into and out of PREDICATION also cover conditional rendering's read.
    const bool predicates = vk.begin_conditional_rendering != nullptr;
    VkConditionalRenderingBeginInfoEXT predicate{VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT};
    std::size_t next_query = 0;
    // A dispatch honours conditional rendering and a copy does not (the layer runs copies unpredicated), so the
    // conversion around a copy must run whatever the predicate says: end it for the dispatch and begin it again.
    const auto run_depth24 = [&](const Depth24Job& job) {
        if (predicate.buffer) vk.end_conditional_rendering(command_buffer);
        vk.depth24_run(command_buffer, job);
        if (predicate.buffer) vk.begin_conditional_rendering(command_buffer, &predicate);
    };

    for (std::size_t i = 0; i < commands.size(); ++i) {
        // PROJECTL6_SUBMIT_SPLIT: the command buffer may be ended and submitted here, the rest going to a new one. Only
        // before a draw or a dispatch: both bind everything they use (an ExecuteIndirect dispatch without a pipeline
        // relies on the one bound before it, which a new command buffer would not have).
        if (vk.split_point && !predicate.buffer &&
            (std::holds_alternative<Draw>(commands[i]) || std::holds_alternative<Dispatch>(commands[i])))
            command_buffer = vk.split_point(command_buffer);
        const auto& command = commands[i];
        const auto& p = prepared.commands[i];
        if (next_query < prepared.queries.size() && prepared.queries[next_query].command == i) {
            emit_query(prepared, prepared.queries[next_query++], command_buffer, vk, predicate);
            continue;
        }
        // Helpers run outside the per-command rendering scopes; both segment endpoints stay outside too.
        const auto end_statistics = [&] {
            detail::end_statistics_segment(prepared, p.statistics_end, command_buffer, vk);
        };
        const auto begin_statistics = [&] {
            detail::begin_statistics_segment(prepared, p.statistics_begin, command_buffer, vk);
        };
        // A draw of the other kind inside a statistics query starts a segment in its pool (D3D-291), before the
        // draw's own rendering scope begins.
        if (std::holds_alternative<Draw>(command) || std::holds_alternative<ExecuteIndirect>(command)) {
            end_statistics();
            begin_statistics();
        }
        if (const auto* predication = std::get_if<Predication>(&command)) {
            // Conditional rendering cannot nest, so a new predicate ends the previous one first.
            if (predicate.buffer) vk.end_conditional_rendering(command_buffer);
            predicate.buffer = predication->buffer ? p.predicate.scratch : VK_NULL_HANDLE;
            if (predicate.buffer) {
                end_statistics();
                vk.capture_predicate(command_buffer, p.predicate);
                begin_statistics();
                predicate.offset = p.predicate.offset + 8;
                // Vulkan discards the commands when the word is 0, which is EQUAL_ZERO; INVERTED gives NOT_EQUAL_ZERO.
                predicate.flags = predication->op == d3d12_predication::not_equal_zero
                                      ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT
                                      : 0;
                vk.begin_conditional_rendering(command_buffer, &predicate);
            }
            continue;
        }
        const ResourceId id = std::visit(
            [](const auto& c) -> ResourceId {
                using T = std::decay_t<decltype(c)>;
                if constexpr (std::is_same_v<T, ClearRenderTarget> || std::is_same_v<T, ClearDepthStencil>)
                    return c.target.resource;
                else if constexpr (std::is_same_v<T, ClearUnorderedAccess>)
                    return c.view.resource;
                else if constexpr (requires { c.resource; })
                    return c.resource;
                else
                    return 0;
            },
            command);

        if (const auto* transition = std::get_if<TransitionBarrier>(&command)) {
            const VulkanAccess from = vulkan_access(transition->before, p.binding.presentable, predicates);
            const VulkanAccess to = vulkan_access(transition->after, p.binding.presentable, predicates);
            if (!p.binding.image || p.skip) {  // skip: PROJECTL6_SKIP_INVALID_SUBRESOURCE, memory order only
                detail::memory_barrier(vk, command_buffer, from.access, from.stages, to.access, to.stages);
                continue;
            }
            const auto range = detail::planes_for_layout(p.binding, p.range, separate);
            const VkImageLayout new_layout = image_layout(p.binding, to.layout);
            auto pieces = detail::current(tracker, id, range, image_layout(p.binding, from.layout));
            detail::initialize(vk, command_buffer, p.binding, id, pieces, image_layout(p.binding, from.layout), tracker);
            for (const auto& piece : pieces)
                detail::image_barrier(vk, command_buffer, p.binding, piece.range, piece.layout, new_layout,
                                      from.access, from.stages, to.access, to.stages);
            if (tracker) tracker->set(id, range, new_layout);
        } else if (std::holds_alternative<UavBarrier>(command)) {
            const VulkanAccess uav = vulkan_access(d3d12_state::unordered_access, false);
            VkAccessFlags src_access = VK_ACCESS_SHADER_WRITE_BIT;
            VkAccessFlags dst_access = uav.access;
            VkPipelineStageFlags stages = uav.stages;
            if (vk.build_acceleration_structures) {
                src_access |= VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
                dst_access |= VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                              VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
                stages |= VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            }
            detail::memory_barrier(vk, command_buffer, src_access, stages, dst_access, stages);
        } else if (std::holds_alternative<AliasingBarrier>(command)) {
            detail::memory_barrier(vk, command_buffer, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        } else if (std::holds_alternative<GlobalBarrier>(command) || std::holds_alternative<BufferBarrier>(command)) {
            const auto [sync_before, sync_after, access_before, access_after] = std::visit(
                [](const auto& c) -> std::array<std::uint32_t, 4> {
                    if constexpr (requires { c.sync_before; })
                        return {c.sync_before, c.sync_after, c.access_before, c.access_after};
                    else
                        return {};
                },
                command);
            const BarrierScope src = vulkan_barrier_scope(sync_before, access_before, predicates);
            const BarrierScope dst = vulkan_barrier_scope(sync_after, access_after, predicates);
            VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            barrier.srcStageMask = src.stages;
            barrier.dstStageMask = dst.stages;
            barrier.srcAccessMask = src.access;
            barrier.dstAccessMask = dst.access;
            if (barrier.srcStageMask) detail::restrict_to_queue(vk, barrier.srcStageMask, barrier.srcAccessMask);
            if (barrier.dstStageMask) detail::restrict_to_queue(vk, barrier.dstStageMask, barrier.dstAccessMask);
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.memoryBarrierCount = 1;
            dependency.pMemoryBarriers = &barrier;
            vk.pipeline_barrier2(command_buffer, &dependency);
        } else if (const auto* texture = std::get_if<TextureBarrier>(&command)) {
            if (p.skip) {  // PROJECTL6_SKIP_INVALID_SUBRESOURCE: no layout change, its memory order only
                const BarrierScope src = vulkan_barrier_scope(texture->sync_before, texture->access_before, predicates);
                const BarrierScope dst = vulkan_barrier_scope(texture->sync_after, texture->access_after, predicates);
                VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                barrier.srcStageMask = src.stages;
                barrier.dstStageMask = dst.stages;
                barrier.srcAccessMask = src.access;
                barrier.dstAccessMask = dst.access;
                if (barrier.srcStageMask) detail::restrict_to_queue(vk, barrier.srcStageMask, barrier.srcAccessMask);
                if (barrier.dstStageMask) detail::restrict_to_queue(vk, barrier.dstStageMask, barrier.dstAccessMask);
                VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dependency.memoryBarrierCount = 1;
                dependency.pMemoryBarriers = &barrier;
                vk.pipeline_barrier2(command_buffer, &dependency);
                continue;
            }
            const auto range = detail::planes_for_layout(p.binding, p.range, separate);
            const bool discard = (texture->flags & texture_barrier_discard) ||
                                 texture->layout_before == d3d12_layout::undefined;
            const VkImageLayout new_layout =
                image_layout(p.binding, vulkan_layout(texture->layout_after, p.binding.presentable));
            LayoutPieces pieces;
            if (discard && tracker && detail::keep_discarded()) {
                // PROJECTL6_KEEP_DISCARDED: from the tracked layout; a part still UNDEFINED stays so (no zero-fill).
                pieces = detail::current(tracker, id, range, VK_IMAGE_LAYOUT_UNDEFINED);
                for (const auto& piece : pieces)
                    if (piece.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                        detail::note_kept_discard("a texture barrier from UNDEFINED", id, p.binding);
                        break;
                    }
            } else if (discard)
                pieces.push_back({range, VK_IMAGE_LAYOUT_UNDEFINED});
            else {
                const VkImageLayout before =
                    image_layout(p.binding, vulkan_layout(texture->layout_before, p.binding.presentable));
                pieces = detail::current(tracker, id, range, before);
                detail::initialize(vk, command_buffer, p.binding, id, pieces, before, tracker);
            }
            const BarrierScope src = vulkan_barrier_scope(texture->sync_before, texture->access_before, predicates);
            const BarrierScope dst = vulkan_barrier_scope(texture->sync_after, texture->access_after, predicates);
            // One barrier for each piece: nearly always one or two (LayoutPieces), which stay on the stack.
            std::array<VkImageMemoryBarrier2, 2> few;
            std::vector<VkImageMemoryBarrier2> many;
            if (pieces.size() > few.size()) many.resize(pieces.size());
            VkImageMemoryBarrier2* const barriers = many.empty() ? few.data() : many.data();
            std::uint32_t barrier_count = 0;
            for (const auto& piece : pieces) {
                VkImageMemoryBarrier2& b = barriers[barrier_count++];
                b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                b.srcStageMask = src.stages;
                b.dstStageMask = dst.stages;
                b.srcAccessMask = src.access;
                b.dstAccessMask = dst.access;
                b.oldLayout = piece.layout;
                b.newLayout = new_layout;
                if (discard && piece.layout != VK_IMAGE_LAYOUT_UNDEFINED && !b.srcStageMask) {
                    // PROJECTL6_KEEP_DISCARDED: the title's SYNC_NONE assumed no contents to keep; the kept ones are
                    // ordered after every earlier write.
                    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
                }
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = p.binding.image;
                b.subresourceRange = detail::layout_range(p.binding, piece.range);
                if (b.srcStageMask) detail::restrict_to_queue(vk, b.srcStageMask, b.srcAccessMask);
                if (b.dstStageMask) detail::restrict_to_queue(vk, b.dstStageMask, b.dstAccessMask);
            }
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.imageMemoryBarrierCount = barrier_count;
            dependency.pImageMemoryBarriers = barriers;
            vk.pipeline_barrier2(command_buffer, &dependency);
            if (tracker) tracker->set(id, range, new_layout);
        } else if (const auto* color_clear = std::get_if<ClearRenderTarget>(&command)) {
            if (p.skip) continue;
            const VulkanAccess state = vulkan_access(d3d12_state::render_target, false);
            auto pieces = detail::current(tracker, id, p.range, image_layout(p.binding, state.layout));
            detail::initialize(vk, command_buffer, p.binding, id, pieces, image_layout(p.binding, state.layout), tracker);
            VkClearColorValue color = detail::render_target_clear_color(p.clear_format, color_clear->color);
            // PROJECTL6_E5_RENDER_TARGET: an R9G9B9E5 target stored as R32_UINT holds packed texels; the colour is packed.
            if (color_clear->rgb9e5 && p.clear_format == VK_FORMAT_R32_UINT) color.uint32[0] = color_clear->rgb9e5_bits;
            if (p.rects.empty()) {
                detail::round_trip(vk, command_buffer, p.binding, pieces, image_layout(p.binding, transfer_dst.layout),
                                   state, transfer_dst.access, transfer_dst.stages, [&] {
                    vk.clear_color_image(command_buffer, p.binding.image, image_layout(p.binding, transfer_dst.layout),
                                         &color, 1, &p.range);
                });
                continue;
            }
            const VkImageLayout attachment = image_layout(p.binding, state.layout);
            detail::round_trip(vk, command_buffer, p.binding, pieces, attachment, state, state.access,
                               state.stages, [&] {
                VkRenderingAttachmentInfo info{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                info.imageView = p.view;
                info.imageLayout = attachment;
                info.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                info.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
                rendering.renderArea = {{0, 0}, detail::mip_extent(p.binding, color_clear->target.mip)};
                rendering.layerCount = color_clear->target.layer_count;
                rendering.colorAttachmentCount = 1;
                rendering.pColorAttachments = &info;
                vk.begin_rendering(command_buffer, &rendering);
                VkClearAttachment attachment_clear{VK_IMAGE_ASPECT_COLOR_BIT, 0, {}};
                attachment_clear.clearValue.color = color;
                vk.clear_attachments(command_buffer, 1, &attachment_clear, std::uint32_t(p.rects.size()), p.rects.data());
                vk.end_rendering(command_buffer);
            });
        } else if (const auto* depth_clear = std::get_if<ClearDepthStencil>(&command)) {
            if (p.skip) continue;
            // With separate layouts only the cleared planes move; otherwise both do.
            const auto range = detail::planes_for_layout(p.binding, p.range, separate);
            const VulkanAccess state = vulkan_access(d3d12_state::depth_write, false);
            auto pieces = detail::current(tracker, id, range, image_layout(p.binding, state.layout));
            detail::initialize(vk, command_buffer, p.binding, id, pieces, image_layout(p.binding, state.layout), tracker);
            const float depth = p.binding.depth24 ? depth24_clear_value(depth_clear->depth)  // see depth24.h
                                : p.binding.format == VK_FORMAT_D16_UNORM
                                    ? detail::quantize_unorm(depth_clear->depth, 65535.0)  // see quantize_unorm
                                    : depth_clear->depth;
            const VkClearDepthStencilValue value{depth, depth_clear->stencil};
            if (p.rects.empty()) {
                detail::round_trip(vk, command_buffer, p.binding, pieces, image_layout(p.binding, transfer_dst.layout),
                                   state, transfer_dst.access, transfer_dst.stages, [&] {
                    vk.clear_depth_stencil_image(command_buffer, p.binding.image,
                                                 image_layout(p.binding, transfer_dst.layout), &value, 1, &p.range);
                });
                continue;
            }
            const VkImageLayout attachment = image_layout(p.binding, state.layout);
            detail::round_trip(vk, command_buffer, p.binding, pieces, attachment, state, state.access,
                               state.stages, [&] {
                VkRenderingAttachmentInfo info{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                info.imageView = p.view;
                info.imageLayout = attachment;
                info.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                info.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
                rendering.renderArea = {{0, 0}, detail::mip_extent(p.binding, depth_clear->target.mip)};
                rendering.layerCount = depth_clear->target.layer_count;
                if (p.range.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) rendering.pDepthAttachment = &info;
                if (p.range.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) rendering.pStencilAttachment = &info;
                vk.begin_rendering(command_buffer, &rendering);
                VkClearAttachment attachment_clear{p.range.aspectMask, 0, {}};
                attachment_clear.clearValue.depthStencil = value;
                vk.clear_attachments(command_buffer, 1, &attachment_clear, std::uint32_t(p.rects.size()), p.rects.data());
                vk.end_rendering(command_buffer);
            });
        } else if (const auto* uav = std::get_if<ClearUnorderedAccess>(&command)) {
            if (p.skip) continue;
            // The UAV state, widened to transfers: a later barrier from SYNC_CLEAR_UNORDERED_ACCESS_VIEW names the
            // clear stage, which is a transfer stage in the legacy masks.
            VulkanAccess state = vulkan_access(d3d12_state::unordered_access, false);
            state.access |= VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            state.stages |= VK_PIPELINE_STAGE_TRANSFER_BIT;
            if (uav->view.buffer) {
                constexpr VkAccessFlags transfer = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                detail::memory_barrier(vk, command_buffer, state.access, state.stages, transfer,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT);
                for (std::size_t f = 0; f < p.fills.size(); ++f) {
                    if (f)  // rectangles may overlap
                        detail::memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                               VK_PIPELINE_STAGE_TRANSFER_BIT, transfer, VK_PIPELINE_STAGE_TRANSFER_BIT);
                    detail::emit_buffer_fill(vk, command_buffer, p.binding.buffer, p.element, p.fills[f][0],
                                             p.fills[f][1], p.fill_scratch, p.fill_scratch_offset);
                }
                detail::memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       state.access, state.stages);
                continue;
            }
            // Cleared in place in GENERAL, the UAV layout, which transfer clears and attachments both accept.
            const VkImageLayout layout = image_layout(p.binding, state.layout);
            auto pieces = detail::current(tracker, id, p.range, layout);
            detail::initialize(vk, command_buffer, p.binding, id, pieces, layout, tracker);
            if (p.staged && !p.staged_writes.empty() && !p.fills.empty()) {  // the bit-exact clear (prepare)
                std::uint32_t word = 0;
                for (unsigned b = 0; b < 4; ++b) word |= std::uint32_t(p.element.bytes[b % p.element.size]) << (8 * b);
                detail::round_trip(vk, command_buffer, p.binding, pieces, layout, state,
                                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, [&] {
                    vk.fill_buffer(command_buffer, p.staged, p.fills[0][0], p.fills[0][1], word);
                    detail::memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT);
                    vk.copy_buffer_to_image(command_buffer, p.staged, p.binding.image, layout,
                                            std::uint32_t(p.staged_writes.size()), p.staged_writes.data());
                });
                continue;
            }
            if (p.rects.empty()) {
                detail::round_trip(vk, command_buffer, p.binding, pieces, layout, state,
                                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, [&] {
                    vk.clear_color_image(command_buffer, p.binding.image, layout, &p.clear_color, 1, &p.range);
                });
                continue;
            }
            detail::round_trip(vk, command_buffer, p.binding, pieces, layout, state,
                               VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, [&] {
                VkRenderingAttachmentInfo info{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                info.imageView = p.view;
                info.imageLayout = layout;
                info.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                info.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
                rendering.renderArea = {{0, 0}, detail::mip_extent(p.binding, uav->view.mip)};
                rendering.layerCount = uav->view.layer_count;
                rendering.colorAttachmentCount = 1;
                rendering.pColorAttachments = &info;
                vk.begin_rendering(command_buffer, &rendering);
                VkClearAttachment attachment_clear{VK_IMAGE_ASPECT_COLOR_BIT, 0, {}};
                attachment_clear.clearValue.color = p.clear_color;
                vk.clear_attachments(command_buffer, 1, &attachment_clear, std::uint32_t(p.rects.size()), p.rects.data());
                vk.end_rendering(command_buffer);
            });
        } else if (std::holds_alternative<CopyBuffer>(command) || std::holds_alternative<CopyTexture>(command) ||
                   std::holds_alternative<CopyResource>(command)) {
            const auto [dst_id, src_id] = copy_ids(command);
            if (p.skip) continue;  // PROJECTL6_COPY_MERGE: its region went with the copy before it
            if (!p.predicated_copy.empty()) {
                end_statistics();
                vk.emit_predicated_copy(command_buffer, p.predicated_copy);
                begin_statistics();
            } else if (!p.buffer_copies.empty()) {
                vk.copy_buffer(command_buffer, p.source.buffer, p.binding.buffer, std::uint32_t(p.buffer_copies.size()),
                               p.buffer_copies.data());
            } else if (p.staged) {
                // Depth <-> colour, or a block-compressed copy no one extent fits: the source into the scratch, then
                // the scratch into the destination. The destination's copy_layout comes after the scratch write, so
                // its barrier orders every earlier transfer write before the destination's (#860, Vonsek's
                // synchronization-validation run).
                const VkImageLayout src_layout = detail::copy_layout(
                    vk, command_buffer, p.source, src_id, detail::planes_for_layout(p.source, p.source_range, separate),
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT, tracker);
                vk.copy_image_to_buffer(command_buffer, p.source.image, src_layout, p.staged,
                                        std::uint32_t(p.staged_reads.size()), p.staged_reads.data());
                detail::memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                const VkImageLayout dst_layout = detail::copy_layout(
                    vk, command_buffer, p.binding, dst_id, detail::planes_for_layout(p.binding, p.range, separate),
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, tracker);
                vk.copy_buffer_to_image(command_buffer, p.staged, p.binding.image, dst_layout,
                                        std::uint32_t(p.staged_writes.size()), p.staged_writes.data());
            } else if (!p.image_copies.empty()) {
                // A subresource can be both the source and destination only in a shared layout.
                const bool self = p.same_copy_subresource;
                const VkImageLayout src_layout = detail::copy_layout(
                    vk, command_buffer, p.source, src_id, detail::planes_for_layout(p.source, p.source_range, separate),
                    self ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    self ? VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_TRANSFER_READ_BIT,
                    tracker);
                const VkImageLayout dst_layout = self ? src_layout : detail::copy_layout(
                    vk, command_buffer, p.binding, dst_id, detail::planes_for_layout(p.binding, p.range, separate),
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, tracker);
                const auto count = std::uint32_t(p.image_copies.size());
                const auto depth_stencil = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
                if (std::holds_alternative<CopyResource>(command) &&
                    (p.binding.aspects & depth_stencil) == depth_stencil) {
                    // prepare_resource_copy groups regions by aspect. On RX 5700 XT (Windows driver
                    // 32.0.21045.5002), copying both groups in one command corrupts stencil in multi-mip
                    // arrays, even with validation clean. Order the aspect writes explicitly; a barrier
                    // before or after the bulk copy does not fix it. Keep all mips/layers batched per aspect.
                    const auto depth_count = p.source.mip_levels;
                    vk.copy_image(command_buffer, p.source.image, src_layout, p.binding.image, dst_layout,
                                  depth_count, p.image_copies.data());
                    detail::memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT);
                    vk.copy_image(command_buffer, p.source.image, src_layout, p.binding.image, dst_layout,
                                  count - depth_count, p.image_copies.data() + depth_count);
                } else {
                    vk.copy_image(command_buffer, p.source.image, src_layout, p.binding.image, dst_layout,
                                  count, p.image_copies.data());
                }
            } else if (p.binding.image) {
                VkBuffer source = p.source.buffer;
                std::vector<VkBufferImageCopy> converted;
                const std::vector<VkBufferImageCopy>* regions = &p.buffer_image_copies;
                if (p.tile_scratch) {
                    vk.copy_buffer(command_buffer, source, p.tile_scratch, std::uint32_t(p.tile_rows.size()),
                                   p.tile_rows.data());
                    detail::memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                    source = p.tile_scratch;
                } else if (p.has_depth24) {
                    // The words become floats in the scratch buffer, which the copy then reads (tightly packed).
                    detail::memory_barrier(vk, command_buffer, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    end_statistics();
                    for (const auto& part : p.depth24_parts) run_depth24(part);
                    begin_statistics();
                    detail::memory_barrier(vk, command_buffer, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                           VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                    converted = p.buffer_image_copies;
                    converted[0].bufferOffset = p.depth24.scratch_offset;
                    converted[0].bufferRowLength = 0;
                    converted[0].bufferImageHeight = 0;
                    regions = &converted;
                    source = p.depth24.scratch;
                }
                const VkImageLayout dst_layout = detail::copy_layout(
                    vk, command_buffer, p.binding, dst_id, detail::planes_for_layout(p.binding, p.range, separate),
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, tracker);
                vk.copy_buffer_to_image(command_buffer, source, p.binding.image, dst_layout,
                                        std::uint32_t(regions->size()), regions->data());
            } else {
                // PROJECTL6_CS_CAPTURE's readbacks (keep_layout): the source goes back to the layouts it had, so the
                // captured dispatch sees the image as it would have without the capture.
                const auto* keep_copy = std::get_if<CopyTexture>(&command);
                const bool keep = keep_copy && keep_copy->keep_layout && tracker;
                LayoutPieces kept_pieces;
                if (keep)
                    kept_pieces = detail::current(tracker, src_id,
                                                  detail::planes_for_layout(p.source, p.source_range, separate),
                                                  VK_IMAGE_LAYOUT_UNDEFINED);
                struct KeepLayouts {
                    const ReplayFunctions& vk;
                    VkCommandBuffer cb;
                    const ResourceBinding& image;
                    ResourceId id;
                    LayoutTracker* tracker;
                    const LayoutPieces& pieces;
                    bool on;
                    VkImageLayout now;
                    ~KeepLayouts() {
                        if (!on) return;
                        for (const auto& piece : pieces) {
                            if (piece.layout == VK_IMAGE_LAYOUT_UNDEFINED || piece.layout == now) continue;
                            detail::image_barrier(vk, cb, image, piece.range, now, piece.layout,
                                                  VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                  VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                                  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                            tracker->set(id, piece.range, piece.layout);
                        }
                    }
                } keep_layouts{vk, command_buffer, p.source, src_id, tracker, kept_pieces, keep, VK_IMAGE_LAYOUT_UNDEFINED};
                const VkImageLayout src_layout = detail::copy_layout(
                    vk, command_buffer, p.source, src_id, detail::planes_for_layout(p.source, p.source_range, separate),
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT, tracker);
                keep_layouts.now = src_layout;
                if (!p.has_depth24) {
                    const auto target = p.tile_scratch ? p.tile_scratch : p.binding.buffer;
                    vk.copy_image_to_buffer(command_buffer, p.source.image, src_layout, target,
                                            std::uint32_t(p.buffer_image_copies.size()), p.buffer_image_copies.data());
                    if (p.tile_scratch) {
                        detail::memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT,
                                               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                               VK_PIPELINE_STAGE_TRANSFER_BIT);
                        vk.copy_buffer(command_buffer, p.tile_scratch, p.binding.buffer,
                                       std::uint32_t(p.tile_rows.size()), p.tile_rows.data());
                    }
                } else {
                    // The floats land tightly packed in the scratch buffer; the pass turns them into the footprint's words.
                    VkBufferImageCopy region = p.buffer_image_copies[0];
                    region.bufferOffset = p.depth24.scratch_offset;
                    region.bufferRowLength = 0;
                    region.bufferImageHeight = 0;
                    vk.copy_image_to_buffer(command_buffer, p.source.image, src_layout, p.depth24.scratch, 1, &region);
                    detail::memory_barrier(vk, command_buffer, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    end_statistics();
                    for (const auto& part : p.depth24_parts) run_depth24(part);
                    begin_statistics();
                    detail::memory_barrier(vk, command_buffer, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                           VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                           VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                }
            }
        } else if (std::holds_alternative<ResolveSubresource>(command)) {
            // resolve_source and resolve_dest are the transfer layouts, as copy_source and copy_dest are.
            const auto [dst_id, src_id] = copy_ids(command);
            if (p.resolve_mode != VK_RESOLVE_MODE_NONE) {
                // A rendering scope of its own, with no draws: the source plane as the attachment, the destination
                // as its resolve target. Both go to the attachment layout and back. Resolves run in the colour
                // attachment output stage with colour attachment accesses, depth and stencil ones included.
                constexpr VkAccessFlags attachment_access =
                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                    VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                constexpr VkPipelineStageFlags attachment_stages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                                                   VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                const VulkanAccess source_state = vulkan_access(d3d12_state::resolve_source, false);
                const VulkanAccess dest_state = vulkan_access(d3d12_state::resolve_dest, false);
                const VkImageLayout source_layout = image_layout(p.source, source_state.layout);
                const VkImageLayout dest_layout = image_layout(p.binding, dest_state.layout);
                auto source_pieces = detail::current(
                    tracker, src_id, detail::planes_for_layout(p.source, p.source_range, separate), source_layout);
                detail::initialize(vk, command_buffer, p.source, src_id, source_pieces, source_layout, tracker);
                auto dest_pieces = detail::current(
                    tracker, dst_id, detail::planes_for_layout(p.binding, p.range, separate), dest_layout);
                detail::initialize(vk, command_buffer, p.binding, dst_id, dest_pieces, dest_layout, tracker);
                // The texels around the rectangle, kept in `staged` across the resolve (keep_around_resolve).
                const auto keep = [&](VkImageLayout wanted, VkAccessFlags access, auto&& copy) {
                    const VkImageLayout layout = image_layout(p.binding, wanted);
                    detail::round_trip(vk, command_buffer, p.binding, dest_pieces, layout, dest_state, access,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT, [&] { copy(layout); });
                };
                const auto bands = std::uint32_t(p.staged_reads.size());
                if (p.staged) {
                    keep(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT, [&](VkImageLayout layout) {
                        vk.copy_image_to_buffer(command_buffer, p.binding.image, layout, p.staged, bands,
                                                p.staged_reads.data());
                    });
                    detail::memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT);
                }
                const VkImageLayout source_attachment =
                    image_layout(p.source, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
                const VkImageLayout dest_attachment =
                    image_layout(p.binding, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
                detail::round_trip(vk, command_buffer, p.source, source_pieces, source_attachment, source_state,
                                   attachment_access, attachment_stages, [&] {
                    detail::round_trip(vk, command_buffer, p.binding, dest_pieces, dest_attachment, dest_state,
                                       attachment_access, attachment_stages, [&] {
                        if (p.resolve_framebuffer) {  // D3D-417 (prepare): the same resolve as a render pass
                            VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                            begin.renderPass = p.resolve_pass;
                            begin.framebuffer = p.resolve_framebuffer;
                            begin.renderArea = {{p.resolve.srcOffset.x, p.resolve.srcOffset.y},
                                                {p.resolve.extent.width, p.resolve.extent.height}};
                            vk.begin_render_pass(command_buffer, &begin, VK_SUBPASS_CONTENTS_INLINE);
                            vk.end_render_pass(command_buffer);
                            return;
                        }
                        VkRenderingAttachmentInfo info{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                        info.imageView = p.view;
                        info.imageLayout = source_attachment;
                        info.resolveMode = p.resolve_mode;
                        info.resolveImageView = p.resolve_view;
                        info.resolveImageLayout = dest_attachment;
                        info.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                        info.storeOp = VK_ATTACHMENT_STORE_OP_NONE;  // the source is only read
                        VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
                        rendering.renderArea = {{p.resolve.srcOffset.x, p.resolve.srcOffset.y},
                                                {p.resolve.extent.width, p.resolve.extent.height}};
                        rendering.layerCount = 1;
                        // One plane only, so independentResolve(None) never applies.
                        if (p.range.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT) rendering.pDepthAttachment = &info;
                        else rendering.pStencilAttachment = &info;
                        vk.begin_rendering(command_buffer, &rendering);
                        vk.end_rendering(command_buffer);
                    });
                });
                if (p.staged) {
                    keep(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, [&](VkImageLayout layout) {
                        vk.copy_buffer_to_image(command_buffer, p.staged, p.binding.image, layout, bands,
                                                p.staged_reads.data());
                    });
                }
                continue;
            }
            const VkImageLayout src_layout = detail::copy_layout(
                vk, command_buffer, p.source, src_id, detail::planes_for_layout(p.source, p.source_range, separate),
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT, tracker);
            const VkImageLayout dst_layout = detail::copy_layout(
                vk, command_buffer, p.binding, dst_id, detail::planes_for_layout(p.binding, p.range, separate),
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, tracker);
            vk.resolve_image(command_buffer, p.source.image, src_layout, p.binding.image, dst_layout, 1, &p.resolve);
        } else if (const auto* marker = std::get_if<DebugMarker>(&command)) {
            if (!vk.insert_label || !vk.begin_label || !vk.end_label) continue;
            VkDebugUtilsLabelEXT label{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
            label.pLabelName = marker->label.c_str();
            if (marker->kind == DebugMarker::Kind::set) {
                vk.insert_label(command_buffer, &label);
            } else if (marker->kind == DebugMarker::Kind::begin) {
                vk.begin_label(command_buffer, &label);
                ++labels;
            } else if (labels) {
                vk.end_label(command_buffer);
                --labels;
            }
        } else if (std::holds_alternative<DiscardResource>(command)) {
            // oldLayout = UNDEFINED tells the driver the contents may go; the image stays in the layout the tracker
            // has for it, so later commands see no change. Without a tracker the layout is unknown, and a part
            // never used yet is still to be zero-filled: both are left alone. Without separate depth/stencil
            // layouts, discarding one plane would also discard the other, so that is left alone too.
            constexpr VkAccessFlags any_memory = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            for (const auto& range : p.discards) {
                if (!tracker || detail::planes_for_layout(p.binding, range, separate).aspectMask != range.aspectMask)
                    continue;
                LayoutPieces pieces;
                if (!tracker->pieces(id, range, pieces)) continue;
                if (detail::keep_discarded()) {  // PROJECTL6_KEEP_DISCARDED: nothing to emit
                    for (const auto& piece : pieces)
                        if (piece.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                            detail::note_kept_discard("DiscardResource", id, p.binding);
                            break;
                        }
                    continue;
                }
                for (const auto& piece : pieces)
                    if (piece.layout != VK_IMAGE_LAYOUT_UNDEFINED)
                        detail::image_barrier(vk, command_buffer, p.binding, piece.range, VK_IMAGE_LAYOUT_UNDEFINED,
                                              piece.layout, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                              any_memory, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            }
        } else if (const auto* write = std::get_if<WriteImmediate>(&command)) {
            if (p.skip) continue;  // its address did not resolve in prepare
            // vkCmdUpdateBuffer runs in the transfer stage. MARKER_OUT waits for every earlier command to finish
            // and sees its writes. MARKER_IN only needs them started, which Vulkan cannot express (TOP_OF_PIPE in a
            // first scope is no stage at all), so it waits for them to finish too, without their writes. DEFAULT is
            // ordered like any copy, by the application's barriers.
            if (write->mode == write_immediate_mode::marker_out)
                detail::memory_barrier(vk, command_buffer, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            else if (write->mode == write_immediate_mode::marker_in)
                detail::memory_barrier(vk, command_buffer, 0, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT);
            // WriteBufferImmediate is unconditional on hardware D3D12 (measured on Intel and NVIDIA D3D12; not in
            // SetPredication's predicated list). Suspend conditional rendering around vkCmdUpdateBuffer because
            // Intel's Windows Vulkan driver suppresses it after PredicateReducer::capture's compute dispatch.
            if (predicate.buffer) vk.end_conditional_rendering(command_buffer);
            vk.update_buffer(command_buffer, p.write_buffer, p.write_offset, 4, &write->value);
            if (predicate.buffer) vk.begin_conditional_rendering(command_buffer, &predicate);
        } else if (std::holds_alternative<AtomicCopyBuffer>(command)) {
            // Every earlier write, to the dependent resources among others, finishes and is visible before the copy.
            // Vulkan promises no atomicity for a transfer; that a naturally aligned 4- or 8-byte copy is one write
            // is an assumption about the hardware (docs/d3d12_vulkan.md, section 4.2).
            detail::memory_barrier(vk, command_buffer, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT);
            vk.copy_buffer(command_buffer, p.source.buffer, p.binding.buffer, 1, p.buffer_copies.data());
        } else if (const auto* ind = std::get_if<ExecuteIndirect>(&command)) {
            if (p.skip) continue;  // skipped in prepare (PROJECTL6_COMPUTE_WAIT_BUDGET_MS)
            const VkDeviceSize arguments = p.binding.buffer_offset + ind->argument_offset;
            if (ind->count_buffer && ind->kind != IndirectKind::dispatch) {
                const VkDeviceSize count = p.source.buffer_offset + ind->count_offset;
                if (ind->kind == IndirectKind::draw) {
                    vk.draw_indirect_count(command_buffer, p.binding.buffer, arguments, p.source.buffer,
                                           count, ind->max_count, ind->stride);
                } else if (ind->kind == IndirectKind::draw_indexed) {
                    vk.draw_indexed_indirect_count(command_buffer, p.binding.buffer, arguments,
                                                   p.source.buffer, count, ind->max_count, ind->stride);
                } else if (ind->kind == IndirectKind::dispatch_mesh) {
                    vk.draw_mesh_tasks_indirect_count(command_buffer, p.binding.buffer, arguments, p.source.buffer,
                                                      count, ind->max_count, ind->stride);
                }
            } else {
                if (ind->kind == IndirectKind::draw) {
                    vk.draw_indirect(command_buffer, p.binding.buffer, arguments, ind->max_count, ind->stride);
                } else if (ind->kind == IndirectKind::draw_indexed) {
                    vk.draw_indexed_indirect(command_buffer, p.binding.buffer, arguments, ind->max_count, ind->stride);
                } else if (ind->kind == IndirectKind::dispatch_mesh) {
                    vk.draw_mesh_tasks_indirect(command_buffer, p.binding.buffer, arguments, ind->max_count,
                                                ind->stride);
                } else if (ind->kind == IndirectKind::dispatch) {
                    const bool via_copy = p.counted_dispatch.indirect != VK_NULL_HANDLE;
                    if (via_copy) {
                        // No D3D12 query must count this internal compute pass as an application dispatch.
                        end_statistics();
                        CountedDispatch job = p.counted_dispatch;
                        job.pipeline = p.compute_pipeline();  // named if a record of it is emptied
                        vk.emit_counted_dispatch(command_buffer, job);
                        begin_statistics();
                    }
                    if (ind->pipeline) {
                        ShaderUserData data{};
                        std::copy(ind->user_data.begin(), ind->user_data.end(), data.s);
                        data.heap_base = vk.heap_base;
                        data.code_base = p.compute_code_base();
                        vk.bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, p.compute_pipeline());
                        if (p.compute_bindless_set()) {
                            const VkDescriptorSet set0 = vk.bindless_set ? vk.bindless_set : p.compute_bindless_set();
                            vk.bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, p.compute_layout(),
                                                    0, 1, &set0, 0, nullptr);
                        }
                        vk.push_constants(command_buffer, p.compute_layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                          sizeof(data), &data);
                    }
                    for (std::uint32_t k = 0; k < ind->max_count; ++k) {
                        if (via_copy)
                            gpu_checkpoints::args_raw_source(command_buffer, p.binding.buffer,
                                                             arguments + VkDeviceSize(k) * ind->stride,
                                                             p.binding.buffer_offset,
                                                             p.binding.buffer_offset + p.binding.size);
                        vk.dispatch_indirect(command_buffer,
                            via_copy ? p.counted_dispatch.indirect : p.binding.buffer,
                            (via_copy ? p.counted_dispatch.offset + VkDeviceSize(k) * 12
                                      : arguments + VkDeviceSize(k) * ind->stride));
                    }
                }
            }
        } else if (const auto* xdxr_build = std::get_if<BuildAccelerationStructure>(&command);
                   xdxr_build && vk.xdxr_record) {
            vk.xdxr_record(command_buffer, *xdxr_build);
            (xdxr_build->is_tlas ? replay_as.tlas : replay_as.blas).fetch_add(1, std::memory_order_relaxed);
        } else if (const auto* blit = std::get_if<UpscaleBlit>(&command)) {
            if (p.skip) continue;  // PROJECTL6_UPSCALE_STANDIN: refused in prepare, with a line
            // Both images go to GENERAL for the pass and back to where they were, so the tracker is unchanged.
            constexpr VkAccessFlags any = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            constexpr VkPipelineStageFlags all = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            constexpr VkPipelineStageFlags compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            constexpr VkImageLayout general = VK_IMAGE_LAYOUT_GENERAL;
            auto src_pieces = detail::current(tracker, blit->color, p.source_range, general);
            detail::initialize(vk, command_buffer, p.source, blit->color, src_pieces, general, tracker);
            auto dst_pieces = detail::current(tracker, blit->output, p.range, general);
            detail::initialize(vk, command_buffer, p.binding, blit->output, dst_pieces, general, tracker);
            const auto there = [&](const ResourceBinding& r, const LayoutPieces& pieces, VkAccessFlags access) {
                for (const auto& piece : pieces) {
                    if (piece.layout == general) detail::memory_barrier(vk, command_buffer, any, all, access, compute);
                    else detail::image_barrier(vk, command_buffer, r, piece.range, piece.layout, general, any, all,
                                               access, compute);
                }
            };
            const auto back = [&](const ResourceBinding& r, const LayoutPieces& pieces, VkAccessFlags access) {
                for (const auto& piece : pieces) {
                    if (piece.layout == general) detail::memory_barrier(vk, command_buffer, access, compute, any, all);
                    else detail::image_barrier(vk, command_buffer, r, piece.range, general, piece.layout, access,
                                               compute, any, all);
                }
            };
            there(p.source, src_pieces, VK_ACCESS_SHADER_READ_BIT);
            there(p.binding, dst_pieces, VK_ACCESS_SHADER_WRITE_BIT);
            bool evaluated = false;
            if (p.dlss) {
                // PROJECTL6_DLSS: depth and motion vectors to GENERAL too (all their aspects), DLSS into the scratch, then
                // the scratch packed into the output at 1:1.
                const auto whole = [](const ResourceBinding& r) {
                    return VkImageSubresourceRange{r.aspects, 0, 1, 0, 1};
                };
                const VkImageSubresourceRange depth_range = whole(p.dlss->depth), motion_range = whole(p.dlss->motion);
                auto depth_pieces = detail::current(tracker, blit->depth, depth_range, general);
                detail::initialize(vk, command_buffer, p.dlss->depth, blit->depth, depth_pieces, general, tracker);
                auto motion_pieces = detail::current(tracker, blit->motion, motion_range, general);
                detail::initialize(vk, command_buffer, p.dlss->motion, blit->motion, motion_pieces, general, tracker);
                there(p.dlss->depth, depth_pieces, VK_ACCESS_SHADER_READ_BIT);
                there(p.dlss->motion, motion_pieces, VK_ACCESS_SHADER_READ_BIT);
                evaluated = vk.dlss_run(command_buffer, p.dlss->job);
                if (evaluated) {
                    vk.upscale_run(command_buffer, p.dlss->pack, blit->dst_width, blit->dst_height, blit->dst_width,
                                   blit->dst_height);
                    replay_upscale.dlss.fetch_add(1, std::memory_order_relaxed);
                } else {
                    note_dlss_fallback("DLSS did not evaluate (see the dlss lines)");
                }
                back(p.dlss->depth, depth_pieces, VK_ACCESS_SHADER_READ_BIT);
                back(p.dlss->motion, motion_pieces, VK_ACCESS_SHADER_READ_BIT);
            }
            if (!evaluated)
                vk.upscale_run(command_buffer, p.upscale_set, blit->src_width, blit->src_height, blit->dst_width,
                               blit->dst_height);
            back(p.source, src_pieces, VK_ACCESS_SHADER_READ_BIT);
            back(p.binding, dst_pieces, VK_ACCESS_SHADER_WRITE_BIT);
            replay_upscale.recorded.fetch_add(1, std::memory_order_relaxed);
        } else if (const auto* copy = std::get_if<CopyAccelerationStructure>(&command)) {
            vk.xdxr_copy(command_buffer, copy->src_va, copy->dst_va, p.xdxr_bytes);
            replay_as.copies.fetch_add(1, std::memory_order_relaxed);
        } else if (const auto* postbuild = std::get_if<AccelerationStructurePostbuild>(&command);
                   postbuild && !p.skip) {
            for (std::size_t s = 0; s < postbuild->sources.size(); ++s)
                vk.xdxr_postbuild(command_buffer, postbuild->sources[s], postbuild->dest_va + 8 * s);
            replay_as.postbuilds.fetch_add(postbuild->sources.size(), std::memory_order_relaxed);
        } else if (const auto* build = std::get_if<BuildAccelerationStructure>(&command)) {
            // The build's addresses are console VAs into the GPU address arena (heap_base is its device address).
            // A null VA (no index buffer, no transform) stays null: heap_base + 0 would name the arena's zero page.
            const VkDeviceSize heap_base = vk.heap_base;
            const auto addr = [&](std::uint64_t va) -> VkDeviceAddress { return va ? heap_base + va : 0; };
            std::vector<VkAccelerationStructureGeometryKHR> geoms;
            std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
            if (build->is_tlas) {
                VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
                g.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
                g.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
                g.geometry.instances.arrayOfPointers = p.khr_instances ? VK_TRUE : VK_FALSE;
                g.geometry.instances.data.deviceAddress =
                    p.khr_instances ? p.khr_instances : addr(build->instances_va);
                geoms.push_back(g);
                ranges.push_back({build->instance_count, 0, 0, 0});
            } else {
                geoms.reserve(build->triangles.size());
                ranges.reserve(build->triangles.size());
                for (const auto& t : build->triangles) {
                    VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
                    g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                    g.flags = t.opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0u;
                    auto& tr = g.geometry.triangles;
                    tr.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                    tr.vertexFormat = static_cast<VkFormat>(t.vertex_format);
                    tr.vertexData.deviceAddress = addr(t.vertex_va);
                    tr.vertexStride = t.vertex_stride;
                    tr.maxVertex = t.vertex_count ? (t.vertex_count - 1u) : 0u;
                    tr.indexType = (t.index_type == 1)
                                       ? VK_INDEX_TYPE_UINT16
                                       : ((t.index_type == 2) ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_NONE_KHR);
                    tr.indexData.deviceAddress = addr(t.index_va);
                    tr.transformData.deviceAddress = addr(t.transform_va);
                    geoms.push_back(g);
                    const std::uint32_t prim_count =
                        (t.index_type != 0 && t.index_count >= 3) ? (t.index_count / 3u) : (t.vertex_count / 3u);
                    ranges.push_back({prim_count, 0, 0, 0});
                }
            }
            VkAccelerationStructureBuildGeometryInfoKHR info{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            info.type = build->is_tlas ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                                       : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            info.flags = build->build_flags;
            info.mode = build->update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                                      : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            info.srcAccelerationStructure = build->update ? p.accel_src : VK_NULL_HANDLE;
            info.dstAccelerationStructure = p.accel_dst;
            info.geometryCount = static_cast<std::uint32_t>(geoms.size());
            info.pGeometries = geoms.data();
            info.scratchData.deviceAddress = addr(build->scratch_va);
            const VkAccelerationStructureBuildRangeInfoKHR* range_ptr = ranges.data();
            vk.build_acceleration_structures(command_buffer, 1, &info, &range_ptr);
        } else if (const auto* dispatch = std::get_if<Dispatch>(&command)) {
            if (p.skip) continue;  // skipped in prepare (PROJECTL6_COMPUTE_WAIT_BUDGET_MS)
            ShaderUserData data{};
            std::copy(dispatch->user_data.begin(), dispatch->user_data.end(), data.s);
            data.heap_base = vk.heap_base;
            data.code_base = p.compute_code_base();
            vk.bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, p.compute_pipeline());
            if (p.compute_bindless_set()) {
                const VkDescriptorSet set0 = vk.bindless_set ? vk.bindless_set : p.compute_bindless_set();
                vk.bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, p.compute_layout(), 0, 1,
                                        &set0, 0, nullptr);
            }
            vk.push_constants(command_buffer, p.compute_layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(data), &data);
            gpu_checkpoints::set_pending_record(command_buffer, dispatch->pl6_record);  // PROJECTL6_DRAW_RECORD
            vk.dispatch(command_buffer, dispatch->x, dispatch->y, dispatch->z);
        } else if (const auto* draw = std::get_if<Draw>(&command)) {
            if (p.skip) continue;  // dropped in prepare (PROJECTL6_SKIP_UNRESOLVED_DRAWS)
            const detail::PreparedDraw& d = prepared.draws[p.draw];
            constexpr VkAccessFlags color_access =
                VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            constexpr VkAccessFlags depth_access =
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            constexpr VkPipelineStageFlags depth_stages =
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            std::array<VkRenderingAttachmentInfo, detail::max_render_targets> colors;
            colors.fill({VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO});
            for (std::size_t slot = 0; slot < d.colors.size(); ++slot) {
                const auto& a = d.colors[slot];
                if (!a.id) continue;  // an unbound slot: no image view, writes are dropped
                const VkImageLayout layout = image_layout(a.binding, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                detail::to_attachment(vk, command_buffer, a, layout, color_access,
                                      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, tracker, separate);
                colors[slot].imageView = a.view;
                colors[slot].imageLayout = layout;
                colors[slot].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                colors[slot].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }
            VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            if (d.depth.id) {
                const VkImageLayout layout = image_layout(d.depth.binding, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
                detail::to_attachment(vk, command_buffer, d.depth, layout, depth_access, depth_stages, tracker,
                                      separate);
                depth.imageView = d.depth.view;
                depth.imageLayout = layout;
                depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }
            VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
            rendering.renderArea = {{0, 0}, d.area};
            rendering.layerCount = d.layers;  // array views: SV_RenderTargetArrayIndex picks the layer
            rendering.colorAttachmentCount = std::uint32_t(d.colors.size());
            rendering.pColorAttachments = colors.data();
            const GraphicsPipeline& graphics = *d.graphics;
            // Formats from the bound targets (DSVFormat UNKNOWN: the slot-57 library PSOs): the variant was built with
            // the bound DSV's format, so the attachment's planes are the bound image's. Before this such draws had no
            // depth test, no depth write and no stencil at all (PROJECTL6_DEPTH_FROM_TARGET=0 gives that back).
            static const bool depth_from_target = [] {
                char v[8] = {};
                return !(pl6_env::GetA("PROJECTL6_DEPTH_FROM_TARGET", v, sizeof v) && v[0] == '0');
            }();
            const VkImageAspectFlags depth_aspects = graphics.formats_from_targets && depth_from_target
                                                         ? d.depth.binding.aspects : graphics.depth_aspects;
            if (d.depth.id && (depth_aspects & VK_IMAGE_ASPECT_DEPTH_BIT)) rendering.pDepthAttachment = &depth;
            if (d.depth.id && (depth_aspects & VK_IMAGE_ASPECT_STENCIL_BIT)) rendering.pStencilAttachment = &depth;
            // PROJECTL6_INDIRECT_ARGS: the record as the GPU reads it, copied before the rendering scope.
            if (const ExecuteIndirect* ind = draw->indirect.get())
                gpu_checkpoints::margs_capture(command_buffer, p.binding.buffer,
                                               p.binding.buffer_offset + ind->argument_offset, ind->argument_va,
                                               ind->kind == IndirectKind::dispatch_mesh);
            vk.begin_rendering(command_buffer, &rendering);

            ShaderUserData data{};
            std::copy(draw->user_data.begin(), draw->user_data.end(), data.s);
            data.heap_base = vk.heap_base;
            data.code_base = graphics.code_base;
            vk.bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, d.pipeline);
            if (graphics.bindless_set) {
                const VkDescriptorSet set0 = vk.bindless_set ? vk.bindless_set : graphics.bindless_set;
                vk.bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics.layout, 0, 1,
                                        &set0, 0, nullptr);
            }
            vk.push_constants(command_buffer, graphics.layout, graphics.push_stages, 0, sizeof(data), &data);
            // Translated vertex shaders write D3D clip coordinates (y up); a negative-height viewport keeps the
            // image upright, and winding as D3D12 sees it.
            const Viewport& v = draw->viewport;
            const VkViewport viewport{v.x, v.y + v.height, v.width, -v.height, v.min_depth, v.max_depth};
            vk.set_viewport(command_buffer, 0, 1, &viewport);
            const Rect& s = draw->scissor;
            const VkRect2D scissor{{std::max(0, s.left), std::max(0, s.top)},
                                   {std::uint32_t(std::max(0, s.right - std::max(0, s.left))),
                                    std::uint32_t(std::max(0, s.bottom - std::max(0, s.top)))}};
            vk.set_scissor(command_buffer, 0, 1, &scissor);
            // A mesh pipeline has no input assembly: its topology comes from the shader, and neither the topology
            // nor primitive restart is dynamic state there (VUID-VkGraphicsPipelineCreateInfo-pDynamicStates-07065).
            if (!draw->mesh) {
                const VkPrimitiveTopology topology = detail::vulkan_topology(draw->topology);
                vk.set_primitive_topology(command_buffer, topology);
                const bool restart = draw->indexed && detail::strip_topology(topology) &&
                                     ((graphics.strip_cut == 1 && d.index_type == VK_INDEX_TYPE_UINT16) ||
                                      (graphics.strip_cut == 2 && d.index_type == VK_INDEX_TYPE_UINT32));
                vk.set_primitive_restart_enable(command_buffer, restart ? VK_TRUE : VK_FALSE);
            }
            vk.set_stencil_reference(command_buffer, VK_STENCIL_FACE_FRONT_BIT, draw->stencil_front);
            vk.set_stencil_reference(command_buffer, VK_STENCIL_FACE_BACK_BIT, draw->stencil_back);
            if (graphics.depth_bounds && vk.set_depth_bounds)
                vk.set_depth_bounds(command_buffer, std::clamp(draw->depth_bounds_min, 0.0f, 1.0f),
                                    std::clamp(draw->depth_bounds_max, 0.0f, 1.0f));
            vk.set_blend_constants(command_buffer, draw->blend_factor.data());
            for (std::uint32_t slot = 0; slot < d.vertex_buffers.size(); ++slot) {
                if (!d.vertex_buffers[slot]) continue;
                vk.bind_vertex_buffers2(command_buffer, slot, 1, &d.vertex_buffers[slot], &d.vertex_offsets[slot],
                                        &d.vertex_sizes[slot], &d.vertex_strides[slot]);
            }
            gpu_checkpoints::set_pending_record(command_buffer, draw->pl6_record);  // PROJECTL6_DRAW_RECORD
            if (const ExecuteIndirect* ind = draw->indirect.get()) {
                // The records come from the argument buffer (prepare checked it and the count buffer).
                const VkDeviceSize arguments = p.binding.buffer_offset + ind->argument_offset;
                if (gpu_checkpoints::crumbs_on()) gpu_checkpoints::set_pending_args(command_buffer, ind->argument_va);  // for the draw's breadcrumb (device loss)
                if (ind->kind == IndirectKind::draw_indexed)
                    vk.bind_index_buffer(command_buffer, d.index_buffer, d.index_offset, d.index_type);
                if (ind->count_buffer) {
                    const VkDeviceSize count = p.source.buffer_offset + ind->count_offset;
                    if (ind->kind == IndirectKind::draw)
                        vk.draw_indirect_count(command_buffer, p.binding.buffer, arguments, p.source.buffer, count,
                                               ind->max_count, ind->stride);
                    else if (ind->kind == IndirectKind::draw_indexed)
                        vk.draw_indexed_indirect_count(command_buffer, p.binding.buffer, arguments, p.source.buffer,
                                                       count, ind->max_count, ind->stride);
                    else
                        vk.draw_mesh_tasks_indirect_count(command_buffer, p.binding.buffer, arguments,
                                                          p.source.buffer, count, ind->max_count, ind->stride);
                } else if (ind->kind == IndirectKind::draw) {
                    vk.draw_indirect(command_buffer, p.binding.buffer, arguments, ind->max_count, ind->stride);
                } else if (ind->kind == IndirectKind::draw_indexed) {
                    vk.draw_indexed_indirect(command_buffer, p.binding.buffer, arguments, ind->max_count, ind->stride);
                } else {
                    vk.draw_mesh_tasks_indirect(command_buffer, p.binding.buffer, arguments, ind->max_count,
                                                ind->stride);
                }
            } else if (draw->mesh) {
                vk.draw_mesh_tasks(command_buffer, draw->count, draw->instances, draw->first);
            } else if (draw->indexed) {
                // Index fetch has no robustness: indices past the bound buffer read whatever follows it, and a UI
                // draw that did read past an imported host buffer into an unimported region and lost the device
                // (~30 s after the language screen). The count is clamped to the indices the buffer holds.
                const VkDeviceSize index_bytes = d.index_type == VK_INDEX_TYPE_UINT32 ? 4 : 2;
                const VkDeviceSize available = d.index_size / index_bytes;
                const std::uint32_t count =
                    draw->first >= available ? 0
                                             : std::uint32_t(std::min<VkDeviceSize>(draw->count, available - draw->first));
                if (count != draw->count) {
                    static std::atomic<int> shown{0};
                    if (shown.fetch_add(1, std::memory_order_relaxed) < 16)
                        std::fprintf(stderr, "[rt] replay: indexed draw of %u indices from %u clamped to %u (index buffer "
                                     "holds %llu)\n", draw->count, draw->first, count,
                                     static_cast<unsigned long long>(available));
                }
                vk.bind_index_buffer(command_buffer, d.index_buffer, d.index_offset, d.index_type);
                if (count)
                    vk.draw_indexed(command_buffer, count, draw->instances, draw->first, draw->base_vertex,
                                    draw->first_instance);
            } else {
                vk.draw(command_buffer, draw->count, draw->instances, draw->first, draw->first_instance);
            }
            vk.end_rendering(command_buffer);
        }
    }
    // Predication does not carry over to the next command list.
    if (predicate.buffer) vk.end_conditional_rendering(command_buffer);
    if (!open_labels) close_labels(command_buffer, vk, own_labels);
}

// prepare + emit for one list. A failed replay leaves the command buffer and the tracker untouched.
// With `keep` and vk.create_segment_pool (and the sum helpers) set, overlapping occlusion or statistics queries get
// segment pools as in the batched path; the caller holds `keep` until the command buffer has completed.
template<typename Resolve>
ReplayResult replay(const CommandList& list, VkCommandBuffer command_buffer, Resolve&& resolve,
                    const ReplayFunctions& vk, LayoutTracker* tracker = nullptr,
                    std::vector<std::shared_ptr<const OcclusionSegmentPool>>* keep = nullptr) {
    if (tracker && tracker->separate_depth_stencil_layouts() != vk.separate_depth_stencil_layouts)
        return ReplayResult::unsupported;
    const bool pools = keep && vk.create_segment_pool && vk.sum_occlusion && vk.resolve_binary_occlusion &&
                       vk.sum_statistics && vk.sum_binary_occlusion;
    PreparedList prepared;
    if (const auto result = prepare(list, resolve, vk, prepared, pools); result != ReplayResult::success)
        return result;
    if (tracker && zero_clear_unavailable(prepared, vk, *tracker)) return ReplayResult::unsupported;
    std::shared_ptr<const OcclusionSegmentPool> physical, statistics;
    if (pools && prepared.segment_count &&
        !(physical = vk.create_segment_pool(VK_QUERY_TYPE_OCCLUSION, prepared.segment_count)))
        return ReplayResult::unsupported;
    if (pools && prepared.statistics_segment_count &&
        !(statistics = vk.create_segment_pool(VK_QUERY_TYPE_PIPELINE_STATISTICS, prepared.statistics_segment_count)))
        return ReplayResult::unsupported;
    QueryReplay queries;
    if (const auto result = queries.plan(prepared, physical, 0, pools, statistics, 0); result != ReplayResult::success)
        return result;
    emit(prepared, command_buffer, vk, tracker);
    queries.commit();  // the caller owns submission of the legacy command buffer
    if (keep) keep->insert(keep->end(), queries.retained.begin(), queries.retained.end());
    return ReplayResult::success;
}

} // namespace pl6
