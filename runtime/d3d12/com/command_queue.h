#pragma once
// Part of the d3d12_com translation unit: included once, by d3d12/com/d3d12_com.cpp (a pure move out of the
// former shims/d3d12_com.cpp; it relies on the includes and declarations before it there).

namespace rt::d3d12 {
namespace {

class CommandQueue final
    : public Child<CommandQueue, ID3D12CommandQueueStubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable,
                    ID3D12CommandQueue> {
public:
    // {e1a85d76-0b3f-4c29-a7d4-58f2c6e0b913}
    static constexpr GUID kTag{0xe1a85d76, 0x0b3f, 0x4c29, {0xa7, 0xd4, 0x58, 0xf2, 0xc6, 0xe0, 0xb9, 0x13}};

    // What a held batch (queue_holds.h) keeps alive until it has run: the pipeline states and root signatures its
    // lists name, which the application may release and Reset away as soon as ExecuteCommandLists returns. Resources
    // are not held (a D3D12 application keeps them until the fence it signals; the docs, section 4.4, list this).
    static std::shared_ptr<void> pin_lists(const std::vector<const GraphicsCommandList*>& lists) {
        auto objects = std::shared_ptr<std::vector<IUnknown*>>(new std::vector<IUnknown*>, [](auto* held) {
            for (IUnknown* object : *held) object->Release();
            delete held;
        });
        for (const GraphicsCommandList* list : lists)
            for (IUnknown* object : list->pinned()) {
                object->AddRef();
                objects->push_back(object);
            }
        return objects;
    }

    // A D3D12 queue holds the fences it waits on and signals until the work has been submitted.
    static pl6::VulkanQueue::PinFn fence_pin(ID3D12Fence* fence) {
        return [fence]() -> std::shared_ptr<void> {
            fence->AddRef();
            return std::shared_ptr<void>(fence, [](void* held) { static_cast<ID3D12Fence*>(held)->Release(); });
        };
    }

    static pl6::VulkanQueue::QueueKind queue_kind_for(D3D12_COMMAND_LIST_TYPE type) {
        if (type == D3D12_COMMAND_LIST_TYPE_COPY) return pl6::VulkanQueue::QueueKind::copy;
        if (type == D3D12_COMMAND_LIST_TYPE_COMPUTE) return pl6::VulkanQueue::QueueKind::compute;
        return pl6::VulkanQueue::QueueKind::direct;
    }

    CommandQueue(pl6::VulkanContext& context, VkQueue queue, std::uint32_t family,
                 const D3D12_COMMAND_QUEUE_DESC& desc, const QueueClock& clock, std::shared_ptr<void> queue_lease)
        : desc_(desc), context_(context), queue_lease_(std::move(queue_lease)),
          queue_(context, queue, family, queue_kind_for(desc.Type)),
          vk_queue_(queue), family_(family), clock_(clock) {
        rt::d3d12_xs::list_memory_op_hook = &CommandQueue::note_memory_op;
    }

    // rt::d3d12_xs::list_memory_op_hook: the console list's slot 71 and 74 as MemoryOps of the PC list it records into.
    static bool note_memory_op(ID3D12GraphicsCommandList* list, bool wait, std::uint64_t va, std::uint32_t value,
                               std::uint32_t func) {
        if (!memory_waits::on() || !list) return false;
        GraphicsCommandList* g = GraphicsCommandList::from(list);
        if (!g) return false;
        pl6::MemoryOp op;
        op.va = va;
        op.value = value;
        op.func = func;
        op.wait = wait;
        return g->memory_op(op);
    }

    ~CommandQueue() override {
        if (!stamp_.pool) return;
        const VkDevice device = context_.device();
        stamp_.destroy_query_pool(device, stamp_.queries, nullptr);
        context_.vk.vkDestroyCommandPool(device, stamp_.pool, nullptr);
    }

    bool ok() const { return queue_.ok(); }
    pl6::ReplayResult last_result() {
        // A batch the queue held fails when it is released, after the call returned: the failure is the result.
        if (const auto held = queue_.take_held_failure(); held != pl6::ReplayResult::success) last_result_ = held;
        return last_result_;
    }

    D3D12_COMMAND_QUEUE_DESC STDMETHODCALLTYPE GetDesc() override {
        d3d12_trace::record("ID3D12CommandQueue::GetDesc");
        D3D12_COMMAND_QUEUE_DESC desc = desc_;
        if (!desc.NodeMask) desc.NodeMask = 1;  // node mask 0 reads back as the one node, as on the host
        return desc;
    }

    void STDMETHODCALLTYPE ExecuteCommandLists(UINT count, ID3D12CommandList* const* lists) override {
        constexpr auto method = "ID3D12CommandQueue::ExecuteCommandLists";
        PROJECTL6_STARTUP_ONCE("first ExecuteCommandLists", nullptr);
        note_execute_for_startup();
        pl6::startup::Scope execute_timing(pl6::startup::execute);
        // Diagnostic (PROJECTL6_TIME_EXECUTE=1): a call of 20 ms or more is split into the CPU uploads before it
        // (mirrors, title pages, shadows), the wait for the queue lock, and the replay and submission.
        static const bool timed = pl6_env::GetA("PROJECTL6_TIME_EXECUTE", nullptr, 0) > 0;
        LARGE_INTEGER t0{}, t1{}, t2{};
        if (timed) QueryPerformanceCounter(&t0);
        console_upload_shadows();
        if (timed) QueryPerformanceCounter(&t1);
        std::lock_guard lock(mutex_);
        if (timed) QueryPerformanceCounter(&t2);
        // The mapped-texture uploads (Bink's planes) are no longer waited for on the CPU: this submission waits for
        // the last batch on the GPU, once per batch per queue.
        {
            VkSemaphore uploads = VK_NULL_HANDLE;
            std::uint64_t value = 0;
            if (console_upload_fence(uploads, value) && value > upload_waited_) {
                queue_.wait(uploads, value);
                upload_waited_ = value;
            }
        }
        struct Timer {
            bool on;
            LARGE_INTEGER t0, t1, t2;
            ~Timer() {
                if (!on) return;
                LARGE_INTEGER t3{}, f{};
                QueryPerformanceCounter(&t3);
                QueryPerformanceFrequency(&f);
                const auto ms = [&](LONGLONG a, LONGLONG b) { return double(b - a) * 1000.0 / double(f.QuadPart); };
                static std::atomic<int> shown{0};
                if (ms(t0.QuadPart, t3.QuadPart) >= 20.0 && shown.fetch_add(1, std::memory_order_relaxed) < 400)
                    std::fprintf(stderr, "[rt] d3d12: ExecuteCommandLists %.1f ms: uploads %.1f, lock %.1f, replay %.1f\n",
                                 ms(t0.QuadPart, t3.QuadPart), ms(t0.QuadPart, t1.QuadPart),
                                 ms(t1.QuadPart, t2.QuadPart), ms(t2.QuadPart, t3.QuadPart));
            }
        } timer{timed, t0, t1, t2};
        std::vector<const pl6::CommandList*> recorded;
        std::vector<const GraphicsCommandList*> graphics;
        for (UINT i = 0; i < count; ++i) {
            const GraphicsCommandList* list = GraphicsCommandList::from(lists[i]);
            if (list) frame_dump::ms_capture_submit(list);  // PROJECTL6_MS_CAPTURE: the records as submitted
            if (!list || list->type() == D3D12_COMMAND_LIST_TYPE_BUNDLE) {
                std::fprintf(stderr, "[rt] d3d12: ExecuteCommandLists: list %u is not a direct command list\n", i);
                last_result_ = pl6::ReplayResult::unsupported;
                d3d12_trace::record(method, "failed");
                return;
            }
            // A list runs only on a queue of its own type (the debug layer's EXECUTECOMMANDLISTS_COMMANDLISTMISMATCH,
            // message 836): a DIRECT list's draws would otherwise be recorded for a COPY queue's transfer-only
            // Vulkan family. The whole batch is refused, as for the other checks here.
            if (list->type() != desc_.Type) {
                std::fprintf(stderr, "[rt] d3d12: ExecuteCommandLists: list %u has type %d, the queue type %d\n", i,
                             int(list->type()), int(desc_.Type));
                last_result_ = pl6::ReplayResult::unsupported;
                d3d12_trace::record(method, "failed");
                return;
            }
            if (!timestamps_fit(*list)) {
                last_result_ = pl6::ReplayResult::invalid_query;
                d3d12_trace::record(method, "failed");
                return;
            }
            recorded.push_back(&list->commands());
            graphics.push_back(list);
        }
        // PROJECTL6_TABLE_DRIFT: the watched draws these lists recorded are submitted now (retire tickets around it).
        for (const GraphicsCommandList* g : graphics) console_table_drift_submitted(g, false);
        struct DriftAfter {
            const std::vector<const GraphicsCommandList*>& lists;
            ~DriftAfter() {
                for (const GraphicsCommandList* g : lists) console_table_drift_submitted(g, true);
            }
        } drift_after{graphics};
        if (!frame_dump::dir().empty() && frame_dump::poll()) {
            last_result_ = dump_execute(graphics);
            d3d12_trace::record(method, last_result_ == pl6::ReplayResult::success ? "ok" : "failed");
            return;
        }
        console_zero_scratch();
        bool memory_ops = false;
        if (memory_waits::on())
            for (const GraphicsCommandList* g : graphics) memory_ops |= !g->commands().memory_ops().empty();
        last_result_ = memory_ops ? execute_with_memory_ops(graphics)
                                  : queue_.execute(recorded, [&graphics] { return pin_lists(graphics); });
        d3d12_trace::record(method, last_result_ == pl6::ReplayResult::success ? "ok" : "failed");
        if (last_result_ != pl6::ReplayResult::success)
            std::fprintf(stderr, "[rt] d3d12: ExecuteCommandLists failed: %s; nothing was submitted (last command kind %d at %zu)\n",
                         name(last_result_), pl6::replay_last_kind.load(), pl6::replay_last_index.load());
    }

    // PROJECTL6_MEMORY_WAITS (memory_waits above): the batch in parts, cut at each slot-74 wait whose value comes from a
    // recorded slot-71 write; each part waits on the writes it needs, and each part's own writes signal after it.
    pl6::ReplayResult execute_with_memory_ops(const std::vector<const GraphicsCommandList*>& graphics) {
        auto& st = memory_waits::state();
        const auto pin = [&graphics] { return pin_lists(graphics); };
        std::deque<pl6::CommandList> pieces;  // stable addresses until the parts are submitted (or copied, held)
        std::vector<const pl6::CommandList*> part;
        std::vector<std::pair<std::uint64_t, std::uint32_t>> part_writes;
        pl6::ReplayResult result = pl6::ReplayResult::success;
        const auto flush = [&] {
            if (!part.empty()) {
                const pl6::ReplayResult r = queue_.execute(part, pin);
                if (r != pl6::ReplayResult::success && result == pl6::ReplayResult::success) result = r;
                part.clear();
            }
            for (const auto& [va, value] : part_writes) signal_write(va, value);
            part_writes.clear();
        };
        const auto slice = [&](const pl6::CommandList& list, std::size_t from, std::size_t to) {
            if (from >= to) return;
            if (from == 0 && to >= list.commands().size()) {
                part.push_back(&list);
                return;
            }
            pieces.emplace_back();
            pl6::CommandList& piece = pieces.back();
            piece.execute_bundle(list, from, to);
            piece.close();
            part.push_back(&piece);
        };
        for (const GraphicsCommandList* g : graphics) {
            const pl6::CommandList& list = g->commands();
            std::size_t start = 0;
            for (const pl6::MemoryOp& op : list.memory_ops()) {
                if (!op.wait) {
                    part_writes.emplace_back(op.va, op.value);
                    continue;
                }
                st.waits.fetch_add(1, std::memory_order_relaxed);
                memory_waits::report();
                if (op.func != 7) {  // D3D12_COMPARISON_FUNC_GREATER_EQUAL, the only one the title was seen to use
                    st.other_func.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                std::uint32_t now = 0;
                if (memory_waits::read_word(op.va, now) && now >= op.value) {
                    st.met.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                bool needed = false;
                for (const auto& [va, value] : part_writes) needed |= va == op.va && value >= op.value;
                if (!needed) {
                    VkSemaphore semaphore = VK_NULL_HANDLE;
                    std::uint64_t step = 0;
                    std::lock_guard lock(st.mutex);
                    needed = memory_waits::pending_writer(st, op.va, op.value, semaphore, step);
                }
                if (!needed) {
                    st.unmatched.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (!list.can_cut(op.at)) {
                    st.uncut.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                slice(list, start, op.at);
                start = op.at;
                flush();  // this part's writes are recorded (and signalled) now, the one this wait needs among them
                VkSemaphore semaphore = VK_NULL_HANDLE;
                std::uint64_t step = 0;
                bool found = false;
                {
                    std::lock_guard lock(st.mutex);
                    found = memory_waits::pending_writer(st, op.va, op.value, semaphore, step);
                }
                if (found) {
                    queue_.wait(semaphore, step);  // the fence lives for the process: no pin
                    st.chained.fetch_add(1, std::memory_order_relaxed);
                } else {
                    st.met.fetch_add(1, std::memory_order_relaxed);  // completed meanwhile
                }
            }
            slice(list, start, list.commands().size());
        }
        flush();
        return result;
    }

    // A slot-71 write this queue submitted: its word's semaphore (one per word and queue) steps after it.
    void signal_write(std::uint64_t va, std::uint32_t value) {
        auto& st = memory_waits::state();
        VkSemaphore semaphore = VK_NULL_HANDLE;
        std::uint64_t step = 0;
        {
            std::lock_guard lock(st.mutex);
            auto& writers = st.words[va];
            memory_waits::Writer* mine = nullptr;
            for (auto& w : writers)
                if (w->queue == this) mine = w.get();
            if (!mine) {
                auto w = std::make_unique<memory_waits::Writer>();
                w->queue = this;
                w->fence = std::make_unique<pl6::VulkanFence>(context_, 0);
                mine = w.get();
                writers.push_back(std::move(w));
            }
            if (!mine->fence->semaphore()) return;
            step = ++mine->counter;
            mine->writes.push_back({step, value});
            if (mine->writes.size() > 64) mine->writes.pop_front();
            semaphore = mine->fence->semaphore();
        }
        queue_.signal(semaphore, step);
        st.writes.fetch_add(1, std::memory_order_relaxed);
    }

    // PROJECTL6_FRAME_DUMP: the lists run in pieces that each end with one dumped command (frame_dump above).
    // Queries and predication spanning pieces may not replay; such a piece is logged and the rest goes on.
    pl6::ReplayResult dump_execute(const std::vector<const GraphicsCommandList*>& graphics) {
        const pl6::frame_times::OutsideScope pl6_dump{pl6::frame_times::kDump};  // PROJECTL6_FRAME_TIMES
        auto& st = frame_dump::state();
        pl6::ReplayResult result = pl6::ReplayResult::success;
        static unsigned call = 0;
        ++call;
        for (std::size_t li = 0; li < graphics.size(); ++li) {
            const pl6::CommandList& list = graphics[li]->commands();
            const auto commands = list.commands();
            std::size_t start = 0;
            for (std::size_t ci = 0; ci <= commands.size(); ++ci) {
                const bool last = ci == commands.size();
                const bool cut = !last && frame_dump::dumped_kind(commands[ci]);
                if (!cut && !last) continue;
                const std::size_t end = last ? commands.size() : ci + 1;
                if (start >= end) continue;
                pl6::CommandList piece;
                // PROJECTL6_FRAME_DUMP_STATS: the draw inside a pipeline-statistics query, resolved into a host buffer.
                const auto* cut_draw = cut ? std::get_if<pl6::Draw>(&commands[ci]) : nullptr;
                pl6::QueryHeapId stats_heap = 0;
                pl6::ResourceId stats_buffer = 0;
                const volatile std::uint64_t* stats_words = nullptr;
                bool with_stats = false;
                if (cut_draw && frame_dump::stats_on() &&
                    console_dump_stats_objects(stats_heap, stats_buffer, stats_words)) {
                    std::lock_guard lock(st.mutex);
                    unsigned& n = cut_draw->mesh ? st.stats_mesh : st.stats_other;
                    // Agent S3: every tiled-lighting draw too (lib_vs_04924/04926/04930), whatever its number.
                    bool lighting = false;
                    if (!cut_draw->mesh && !(n < 64 || n % 16 == 0)) {
                        const std::string info = console_pipeline_info(cut_draw->pipeline);
                        lighting = info.find("lib_vs_04924") != std::string::npos ||
                                   info.find("lib_vs_04926") != std::string::npos ||
                                   info.find("lib_vs_04930") != std::string::npos;
                    }
                    with_stats = st.dump >= 0 && (n < 64 || n % 16 == 0 || lighting);
                    ++n;
                }
                if (with_stats) {
                    piece.execute_bundle(list, start, ci);
                    with_stats = piece.begin_query({stats_heap, pl6::d3d12_query::pipeline_statistics, 0});
                    piece.execute_bundle(list, ci, ci + 1);
                    if (with_stats) {
                        piece.end_query({stats_heap, pl6::d3d12_query::pipeline_statistics, 0});
                        piece.resolve_queries(
                            {stats_heap, pl6::d3d12_query::pipeline_statistics, 0, 1, stats_buffer, 0});
                    }
                } else {
                    piece.execute_bundle(list, start, end);
                }
                piece.close();
                queue_.idle();
                if (with_stats)
                    for (int k = 0; k < 11; ++k) const_cast<volatile std::uint64_t*>(stats_words)[k] = ~0ull;
                const unsigned outcome_seq = g_draw_outcome.seq.load(std::memory_order_acquire);
                g_draw_outcome.variant_wait_ms.store(0, std::memory_order_relaxed);
                const pl6::CommandList* one[] = {&piece};
                const std::vector<const GraphicsCommandList*> pin_these{graphics[li]};
                const pl6::ReplayResult r = queue_.execute(one, [&pin_these] { return pin_lists(pin_these); });
                if (r != pl6::ReplayResult::success) result = r;
                queue_.idle();
                start = end;
                if (!cut) continue;
                std::uint64_t stats[11] = {};
                if (with_stats)
                    for (int k = 0; k < 11; ++k) stats[k] = stats_words[k];
                std::lock_guard lock(st.mutex);
                if (st.dump < 0) continue;
                const pl6::Command& c = commands[ci];
                const unsigned n = st.index++;
                std::string line;
                char buf[512];
                std::snprintf(buf, sizeof buf, "%04u call %u list %zu cmd %zu %s%s", n, call, li, ci,
                              frame_dump::kind_name(c), r == pl6::ReplayResult::success ? "" : " (REPLAY FAILED)");
                line = buf;
                ID3D12Resource* picture_target = nullptr;
                std::uint32_t mip = 0, layer = 0;
                if (const auto* d = std::get_if<pl6::Draw>(&c)) {
                    std::snprintf(buf, sizeof buf, " pipeline 0x%llx [%s] %s%s %u x %u first %u vp %g,%g %gx%g sc %d,%d-%d,%d "
                                  "stencil %u depth %s ud %08x %08x %08x %08x %08x %08x %08x %08x",
                                  static_cast<unsigned long long>(d->pipeline), console_pipeline_info(d->pipeline).c_str(),
                                  d->mesh ? "mesh" : d->indexed ? "idx" : "vtx",
                                  d->mesh ? (d->indirect ? " indirect (groups from the argument buffer; 1 x 1 is a placeholder)" : "")
                                  : d->topology == 0x11
                                      ? (d->indirect ? " topology 0x11 RECT-LIST indirect (expanded when rectgs:yes)"
                                                     : " topology 0x11 RECT-LIST (expanded when rectgs:yes)")
                                      : (" topology " + std::to_string(d->topology)).c_str(),
                                  d->count, d->instances, d->first,
                                  d->viewport.x, d->viewport.y, d->viewport.width, d->viewport.height, d->scissor.left,
                                  d->scissor.top, d->scissor.right, d->scissor.bottom, d->stencil_front,
                                  frame_dump::target_text(d->depth.resource).c_str(), d->user_data[0], d->user_data[1],
                                  d->user_data[2], d->user_data[3], d->user_data[4], d->user_data[5], d->user_data[6],
                                  d->user_data[7]);
                    line += buf;
                    // The replay's outcome for this draw (replay_draw_outcome), and the variant wait it had.
                    if (g_draw_outcome.seq.load(std::memory_order_acquire) == outcome_seq) {
                        line += " | replay: NOT PREPARED (the piece was refused)";
                    } else if (const char* why = g_draw_outcome.dropped.load(std::memory_order_relaxed)) {
                        std::snprintf(buf, sizeof buf, " | replay: DROPPED at vulkan_replay.h:%d: %s",
                                      g_draw_outcome.line.load(std::memory_order_relaxed), why);
                        line += buf;
                    } else {
                        line += " | replay: drawn";
                    }
                    // The first 16 indirect mesh draws of a dump: their argument records as the GPU left them.
                    if (d->mesh && d->indirect && st.indirect_mesh_probes < 16) {
                        ++st.indirect_mesh_probes;
                        line += " | INDIRECT MESH ARGS: " + frame_dump::indirect_records_text(*d->indirect);
                    }
                    if (const unsigned ms = g_draw_outcome.variant_wait_ms.load(std::memory_order_relaxed)) {
                        std::snprintf(buf, sizeof buf, " (waited %u ms for its pipeline variant)", ms);
                        line += buf;
                    }
                    if (with_stats) {
                        if (stats[0] == ~0ull) {
                            line += " | stats: not resolved";
                        } else {
                            std::snprintf(buf, sizeof buf,
                                          " | stats: ia verts %llu prims %llu, vs %llu, clip in %llu out %llu, ps %llu",
                                          static_cast<unsigned long long>(stats[0]),
                                          static_cast<unsigned long long>(stats[1]),
                                          static_cast<unsigned long long>(stats[2]),
                                          static_cast<unsigned long long>(stats[5]),
                                          static_cast<unsigned long long>(stats[6]),
                                          static_cast<unsigned long long>(stats[7]));
                            line += buf;
                        }
                    }
                    // A mesh draw that reached no fragment shader (the G-buffer of runs 109-113): what it reads.
                    if (with_stats && d->mesh && stats[0] != ~0ull && stats[7] == 0 && st.zero_fragment_probes < 4) {
                        ++st.zero_fragment_probes;
                        line += " | ZERO-FRAGMENT mesh draw: ud0..31" + frame_dump::all_user_data(d->user_data.data()) +
                                " | inputs" + frame_dump::inputs_text(d->user_data.data(), d->user_data.size());
                        for (int s = 0; s < 16; ++s) {
                            const std::uint32_t table = d->user_data[s];
                            if (table < 0x10000 || table >= 0x20000000u || (table & 3)) continue;
                            line += " || s" + std::to_string(s) + " table 0x" + [&] {
                                char h[16];
                                std::snprintf(h, sizeof h, "%x", table);
                                return std::string(h);
                            }() + ":" + frame_dump::table_text(table, 8);
                        }
                        if (d->depth.resource) {
                            const auto it = st.depth_clears.find(d->depth.resource);
                            if (it != st.depth_clears.end())
                                std::snprintf(buf, sizeof buf, " || its DSV was last cleared to depth %g in this dump",
                                              double(it->second));
                            else
                                std::snprintf(buf, sizeof buf, " || its DSV was not cleared in this dump");
                            line += buf;
                            line += " | " + frame_dump::depth_stats(reinterpret_cast<ID3D12Resource*>(d->depth.resource),
                                                                    d->depth.mip);
                        }
                    }
                    // The UI pixel programs (lib_ps_00068, 00538, 00252, ...) load their T# from s[8:9] with s9
                    // forced to 0 and their S# from s11 + s9 * 16: s8 is the T#'s arena address.
                    std::snprintf(buf, sizeof buf, " s8..15 %08x %08x %08x %08x %08x %08x %08x %08x", d->user_data[8],
                                  d->user_data[9], d->user_data[10], d->user_data[11], d->user_data[12],
                                  d->user_data[13], d->user_data[14], d->user_data[15]);
                    line += buf;
                    if (d->mesh) line += " | ud0..31" + frame_dump::all_user_data(d->user_data.data());
                    if (d->heap_sgpr)
                        std::snprintf(buf, sizeof buf, " | heaps: res 0x%08x at s%u, smp 0x%08x at s%u%s",
                                      d->heap_bases[0], d->heap_sgpr, d->heap_bases[1], d->heap_sgpr + 1,
                                      d->mesh ? " (+8 in the mesh stage)" : "");
                    else
                        std::snprintf(buf, sizeof buf, " | heaps: not written (res 0x%08x smp 0x%08x)",
                                      d->heap_bases[0], d->heap_bases[1]);
                    line += buf;
                    if (d->user_data[8]) {
                        // T#s at s8 (the UI image quads) and at s8 + 0x20 (a second texture: the Scaleform
                        // gradient-mask programs sample their A8 mask there; the composite pass its source).
                        for (std::uint32_t at : {0u, 0x20u}) {
                            const std::string tex = console_texture_probe(std::uint64_t(d->user_data[8]) + at);
                            if (at && (tex.find("not an image descriptor") != std::string::npos ||
                                       tex.find("outside the arena") != std::string::npos))
                                continue;
                            line += at ? " || tex1 " : " | tex0 ";
                            line += tex;
                        }
                    }
                    if (d->views)
                        for (std::uint32_t k = 0; k < d->views->render_target_count && k < 8; ++k)
                            if (d->views->render_targets[k].resource)
                                line += " rt" + std::to_string(k) + " " +
                                        frame_dump::target_text(d->views->render_targets[k].resource);
                    if (d->views && d->views->render_targets[0].resource) {
                        picture_target = reinterpret_cast<ID3D12Resource*>(d->views->render_targets[0].resource);
                        mip = d->views->render_targets[0].mip;
                        layer = d->views->render_targets[0].first_layer;
                    }
                    // The other colour targets' content (a G-buffer's rt1..rt7).
                    if (d->views)
                        for (std::uint32_t k = 1; k < d->views->render_target_count && k < 8; ++k)
                            if (const auto& t = d->views->render_targets[k]; t.resource)
                                line += " | rt" + std::to_string(k) + " content " +
                                        frame_dump::target_content(reinterpret_cast<ID3D12Resource*>(t.resource),
                                                                   t.mip, t.first_layer);
                    // At a change of the target set: the previous set's DSV as it was left, and this draw's after it.
                    const pl6::ResourceId rt0 = d->views ? d->views->render_targets[0].resource : 0;
                    // PROJECTL6_DSV_WATCH=1: the depth target's state after every draw that writes depth or stencil (one
                    // readback per such draw: for a single dump). Names who fills the main DSV.
                    static const bool dsv_watch = [] {
                        char v[4] = {};
                        return pl6_env::GetA("PROJECTL6_DSV_WATCH", v, sizeof v) && v[0] == '1';
                    }();
                    if (dsv_watch && d->depth.resource) {
                        const std::string info = console_pipeline_info(d->pipeline);
                        if (info.find("write1") != std::string::npos || info.find("pass3") != std::string::npos ||
                            info.find("wff") != std::string::npos)
                            line += " | DSV WATCH after: " +
                                    frame_dump::depth_stats(reinterpret_cast<ID3D12Resource*>(d->depth.resource),
                                                            d->depth.mip);
                    }
                    if (rt0 != st.previous_rt0 || d->depth.resource != st.previous_depth) {
                        if (st.previous_depth)
                            line += " | target set changed; previous " +
                                    frame_dump::depth_stats(reinterpret_cast<ID3D12Resource*>(st.previous_depth),
                                                            st.previous_depth_mip);
                        if (d->depth.resource)
                            line += " | this draw's " +
                                    frame_dump::depth_stats(reinterpret_cast<ID3D12Resource*>(d->depth.resource),
                                                            d->depth.mip);
                        st.previous_rt0 = rt0;
                        st.previous_depth = d->depth.resource;
                        st.previous_depth_mip = d->depth.mip;
                    }
                    // The first lighting draw of the dump (lib_ps_04923 / 04925 / 04927): the run 112 probe set.
                    if (!st.lighting_done) {
                        const std::string info = console_pipeline_info(d->pipeline);
                        if (info.find("lib_ps_04923") != std::string::npos ||
                            info.find("lib_ps_04925") != std::string::npos ||
                            info.find("lib_ps_04927") != std::string::npos) {
                            st.lighting_done = true;
                            line += " | FIRST LIGHTING DRAW:" + frame_dump::lighting_probe(*d);
                        }
                    }
                    // Agent S3: every tiled-lighting draw (lib_vs_04924/04926/04930, z = s10/65535 under depth
                    // EQUAL): how many texels of its D16 variant mask hold k = s10.
                    if (d->depth.resource &&
                        frame_dump::stored_as_d16(reinterpret_cast<ID3D12Resource*>(d->depth.resource))) {
                        const std::string info = console_pipeline_info(d->pipeline);
                        if (info.find("lib_vs_04924") != std::string::npos ||
                            info.find("lib_vs_04926") != std::string::npos ||
                            info.find("lib_vs_04930") != std::string::npos) {
                            std::snprintf(buf, sizeof buf, " | mask texels with k == s10 (%u): %lld", d->user_data[10],
                                          frame_dump::d16_count(reinterpret_cast<ID3D12Resource*>(d->depth.resource),
                                                                d->depth.mip, d->user_data[10]));
                            line += buf;
                        }
                    }
                } else if (const auto* x = std::get_if<pl6::ClearRenderTarget>(&c)) {
                    std::snprintf(buf, sizeof buf, " %s color %g %g %g %g rects %zu",
                                  frame_dump::target_text(x->target.resource).c_str(), x->color[0], x->color[1],
                                  x->color[2], x->color[3], x->rects.size());
                    line += buf;
                    picture_target = reinterpret_cast<ID3D12Resource*>(x->target.resource);
                    mip = x->target.mip;
                    layer = x->target.first_layer;
                } else if (const auto* x = std::get_if<pl6::ClearDepthStencil>(&c)) {
                    std::snprintf(buf, sizeof buf, " %s mip %u%s%s depth %g stencil %u rects %zu",
                                  frame_dump::target_text(x->target.resource).c_str(), x->target.mip,
                                  (x->flags & 1) ? " clear-depth" : "", (x->flags & 2) ? " clear-stencil" : "",
                                  x->depth, unsigned(x->stencil), x->rects.size());
                    line += buf;
                    if (x->flags & 1) st.depth_clears[x->target.resource] = x->depth;
                } else if (const auto* x = std::get_if<pl6::Dispatch>(&c)) {
                    std::snprintf(buf, sizeof buf, " pipeline 0x%llx [%s] %u x %u x %u",
                                  static_cast<unsigned long long>(x->pipeline),
                                  console_pipeline_info(x->pipeline).c_str(), x->x, x->y, x->z);
                    line += buf;
                    std::snprintf(buf, sizeof buf, " | heaps: res 0x%08x smp 0x%08x at s%u/s%u%s", x->heap_bases[0],
                                  x->heap_bases[1], x->heap_sgpr, x->heap_sgpr + 1, x->heap_sgpr ? "" : " (not written)");
                    line += buf;
                } else if (const auto* x = std::get_if<pl6::CopyTexture>(&c)) {
                    line += " dst " + frame_dump::target_text(x->dst.footprint ? 0 : x->dst.resource) + " src " +
                            frame_dump::target_text(x->src.footprint ? 0 : x->src.resource);
                } else if (const auto* x = std::get_if<pl6::CopyResource>(&c)) {
                    line += " dst " + frame_dump::target_text(x->dst) + " src " + frame_dump::target_text(x->src);
                }
                // PROJECTL6_FRAME_DUMP_WATCH (default lib_cs_01449,lib_cs_01452,lib_cs_01456; =0 off): after each
                // such dispatch, the watched argument records, its own records (an indirect one) and its inputs.
                {
                    static const std::vector<std::string> watch = frame_dump::name_list(
                        "PROJECTL6_FRAME_DUMP_WATCH", "lib_cs_01449,lib_cs_01452,lib_cs_01456");
                    std::uintptr_t pipeline = 0;
                    const std::uint32_t* ud = nullptr;
                    const pl6::ExecuteIndirect* ei = std::get_if<pl6::ExecuteIndirect>(&c);
                    if (const auto* x = std::get_if<pl6::Dispatch>(&c)) {
                        pipeline = x->pipeline;
                        ud = x->user_data.data();
                    } else if (ei && ei->kind == pl6::IndirectKind::dispatch) {
                        pipeline = ei->pipeline;
                        ud = ei->user_data.data();
                        std::snprintf(buf, sizeof buf, " pipeline 0x%llx [%s] indirect",
                                      static_cast<unsigned long long>(pipeline),
                                      console_pipeline_info(pipeline).c_str());
                        line += buf;
                    }
                    if (pipeline && !watch.empty()) {
                        const std::string info = console_pipeline_info(pipeline);
                        if (frame_dump::name_matches(info, watch)) {
                            line += " | WATCHED" + frame_dump::watched_records();
                            if (ei && ei->kind == pl6::IndirectKind::dispatch)
                                line += frame_dump::dispatch_records_text(*ei);
                            line += " |" + frame_dump::inputs_with_content(ud, 32);
                        }
                    }
                    if (const auto* d = std::get_if<pl6::Draw>(&c); d && d->mesh)
                        line += frame_dump::ms_capture(*d, console_pipeline_info(d->pipeline));
                    // PROJECTL6_FRAME_DUMP_PROBE: the listed slots of a named draw / dispatch, after it ran.
                    if (const auto* d = std::get_if<pl6::Draw>(&c))
                        line += frame_dump::probe_command(d->pipeline, d->user_data.data(), st.probe_counts);
                    else if (pipeline)
                        line += frame_dump::probe_command(pipeline, ud, st.probe_counts);
                }
                if (picture_target) line += " | " + frame_dump::picture(picture_target, mip, layer, st.dump, n);
                if (frame_dump::nan_scan()) line += nan_scan_after(c, n, st.dump);
                if (st.text) {
                    std::fprintf(st.text, "%s\n", line.c_str());
                    std::fflush(st.text);
                }
                if (--st.left == 0) {
                    std::fprintf(stderr, "[rt] frame-dump %d: done, %u commands\n", st.dump, st.index);
                    if (st.text) std::fclose(st.text);
                    st.text = nullptr;
                    st.dump = -1;
                }
            }
        }
        return result;
    }

    // PROJECTL6_NAN_SCAN: the float targets this command writes join the watched set; then every watched target is
    // read back and counted. One "nan-scan" line per changed target; the first command after which a target holds
    // NaN or Inf is marked FIRST NaN, with the command's inputs (its user data words, what backs each one read as a
    // console VA, and for a draw the T#s at s8). Called with the dump's State::mutex held.
    std::string nan_scan_after(const pl6::Command& c, unsigned n, int dump) {
        namespace fd = frame_dump;
        if (n == 0) fd::watched().clear();  // a new dump
        if (const auto* d = std::get_if<pl6::Draw>(&c)) {
            if (d->views)
                for (std::uint32_t k = 0; k < d->views->render_target_count && k < 8; ++k)
                    fd::watch(d->views->render_targets[k].resource, d->views->render_targets[k].mip,
                              d->views->render_targets[k].first_layer);
        } else if (const auto* x = std::get_if<pl6::ClearRenderTarget>(&c)) {
            fd::watch(x->target.resource, x->target.mip, x->target.first_layer);
        } else if (const auto* x = std::get_if<pl6::CopyTexture>(&c)) {
            if (!x->dst.footprint && x->dst.resource) {
                const UINT mips = std::max<UINT>(1, reinterpret_cast<ID3D12Resource*>(x->dst.resource)->GetDesc().MipLevels);
                fd::watch(x->dst.resource, x->dst.subresource % mips, x->dst.subresource / mips);
            }
        } else if (const auto* x = std::get_if<pl6::CopyResource>(&c)) {
            fd::watch(x->dst, 0, 0);
        }
        std::string out;
        bool first_nan = false;
        for (fd::Watched& w : fd::watched()) {
            const fd::FloatStats s = fd::float_stats(reinterpret_cast<ID3D12Resource*>(w.id), w.mip, w.layer);
            if (!s.ok) continue;
            const bool changed = !w.scanned || s.nan != w.nan || s.inf != w.inf || s.negative != w.negative ||
                                 s.zero != w.zero;
            const bool now_bad = (s.nan || s.inf) && !(w.nan || w.inf) && !w.marked;
            if (changed) {
                char buf[320];
                std::snprintf(buf, sizeof buf, " || nan-scan %s mip %u: %ux%u nan %llu inf %llu neg %llu zero %llu of %llu%s",
                              fd::target_text(w.id).c_str(), w.mip, s.width, s.height,
                              static_cast<unsigned long long>(s.nan), static_cast<unsigned long long>(s.inf),
                              static_cast<unsigned long long>(s.negative), static_cast<unsigned long long>(s.zero),
                              static_cast<unsigned long long>(s.texels), now_bad ? " FIRST NaN/Inf" : "");
                out += buf;
                out += ";" + s.channels();
            }
            if (now_bad) {
                w.marked = true;
                first_nan = true;
                std::fprintf(stderr, "[rt] nan-scan: dump %d command %04u: %s gets its first NaN/Inf (%llu NaN, %llu "
                             "Inf texels of %llu)\n", dump, n, fd::target_text(w.id).c_str(),
                             static_cast<unsigned long long>(s.nan), static_cast<unsigned long long>(s.inf),
                             static_cast<unsigned long long>(s.texels));
            }
            w.scanned = true;
            w.nan = s.nan;
            w.inf = s.inf;
            w.negative = s.negative;
            w.zero = s.zero;
        }
        if (first_nan) {
            const std::uint32_t* ud = nullptr;
            std::size_t words = 0;
            std::uintptr_t pipeline = 0;
            if (const auto* d = std::get_if<pl6::Draw>(&c)) {
                ud = d->user_data.data();
                words = d->user_data.size();
                pipeline = d->pipeline;
            } else if (const auto* x = std::get_if<pl6::Dispatch>(&c)) {
                ud = x->user_data.data();
                words = x->user_data.size();
                pipeline = x->pipeline;
            }
            out += " || inputs of the first NaN [" + console_pipeline_info(pipeline) + "]:" +
                   fd::inputs_text(ud, words);
            if (const auto* d = std::get_if<pl6::Draw>(&c); d && d->user_data[8]) {
                // The table slots lib_ps_04923 loads (agent N): depth 0xf80, 1-bit mask 0x7a0, stencil view 0x6c0,
                // history 0xfc0 / 0x720 / 0x1080; and the buffer at 0x2a0 with {pre-exposure, exposure}.
                const std::uint64_t s8 = d->user_data[8];
                for (const std::uint32_t slot : {0x6c0u, 0xf80u, 0x7a0u, 0xfc0u, 0x720u, 0x1080u}) {
                    char tag[32];
                    std::snprintf(tag, sizeof tag, " | T#[s8+0x%x] ", slot);
                    out += tag + console_texture_probe(s8 + slot);
                }
                out += " | " + fd::buffer_floats(s8 + 0x2a0, 2);
            }
            if (const auto* d = std::get_if<pl6::Draw>(&c); d && d->depth.resource)
                out += " | " + fd::depth_stats(reinterpret_cast<ID3D12Resource*>(d->depth.resource), d->depth.mip);
            for (const fd::Watched& w : fd::watched())
                if (!w.marked) {
                    char buf[200];
                    std::snprintf(buf, sizeof buf, " | watched %s nan %llu zero %llu", fd::target_text(w.id).c_str(),
                                  static_cast<unsigned long long>(w.nan), static_cast<unsigned long long>(w.zero));
                    out += buf;
                }
        }
        return out;
    }

    // A copy list's timestamps go to COPY_QUEUE_TIMESTAMP heaps and every other list's to TIMESTAMP heaps.
    bool timestamps_fit(const GraphicsCommandList& list) {
        namespace h = pl6::d3d12_query_heap;
        const auto other = list.type() == D3D12_COMMAND_LIST_TYPE_COPY ? h::timestamp : h::copy_queue_timestamp;
        for (const auto& command : list.commands().commands()) {
            const auto range = pl6::query_range(command);
            if (range.count && range.type == pl6::d3d12_query::timestamp &&
                context_.query_heap_type(range.heap) == other)
                return false;
        }
        return true;
    }

    void STDMETHODCALLTYPE UpdateTileMappings(ID3D12Resource* resource, UINT region_count,
                                              const D3D12_TILED_RESOURCE_COORDINATE* starts,
                                              const D3D12_TILE_REGION_SIZE* sizes, ID3D12Heap* heap, UINT range_count,
                                              const D3D12_TILE_RANGE_FLAGS* flags, const UINT* offsets,
                                              const UINT* counts, D3D12_TILE_MAPPING_FLAGS mapping_flags) override {
        constexpr auto method = "ID3D12CommandQueue::UpdateTileMappings";
        if (!update_tiles(resource, region_count, starts, sizes, heap, range_count, flags, offsets, counts,
                          mapping_flags)) {
            d3d12_trace::record(method, "refused");
            note_once("ID3D12CommandQueue::UpdateTileMappings: invalid mapping or sparse residency unavailable");
        } else {
            d3d12_trace::record(method, "ok");
        }
    }

    void STDMETHODCALLTYPE CopyTileMappings(ID3D12Resource* dst, const D3D12_TILED_RESOURCE_COORDINATE* dst_start,
                                            ID3D12Resource* src, const D3D12_TILED_RESOURCE_COORDINATE* src_start,
                                            const D3D12_TILE_REGION_SIZE* size, D3D12_TILE_MAPPING_FLAGS flags) override {
        constexpr auto method = "ID3D12CommandQueue::CopyTileMappings";
        std::lock_guard lock(mutex_);
        std::vector<pl6::TileRegion> from, to;
        if ((flags & ~D3D12_TILE_MAPPING_FLAG_NO_HAZARD) || !dst_start || !src_start || !size ||
            !append_tile_regions(src_start, size, tile_grid(src), from) ||
            !append_tile_regions(dst_start, size, tile_grid(dst), to) ||
            !queue_.copy_tile_mappings(resource_id(dst), to, resource_id(src), from)) {
            d3d12_trace::record(method, "refused");
            note_once("ID3D12CommandQueue::CopyTileMappings: invalid mapping or sparse residency unavailable");
        } else {
            d3d12_trace::record(method, "ok");
        }
    }

    HRESULT STDMETHODCALLTYPE Signal(ID3D12Fence* fence, UINT64 value) override {
        constexpr auto method = "ID3D12CommandQueue::Signal";
        Fence* f = Fence::from(fence);
        if (!f) return d3d12_trace::result(method, E_INVALIDARG);
        std::lock_guard lock(mutex_);
        if (!f->claim(value, true)) return d3d12_trace::result(method, S_OK);
        return d3d12_trace::result(method, queue_.signal(f->semaphore(), value, fence_pin(fence)) ? S_OK : E_FAIL);
    }

    HRESULT STDMETHODCALLTYPE Wait(ID3D12Fence* fence, UINT64 value) override {
        constexpr auto method = "ID3D12CommandQueue::Wait";
        Fence* f = Fence::from(fence);
        if (!f) return d3d12_trace::result(method, E_INVALIDARG);
        std::lock_guard lock(mutex_);
        queue_.wait(f->semaphore(), value, fence_pin(fence));
        return d3d12_trace::result(method, S_OK);
    }

    // Ticks per second of the timestamps EndQuery writes: one tick is timestampPeriod nanoseconds. Every D3D12
    // queue of the device shares one VkQueue, so they share one frequency. E_FAIL when that queue has no
    // timestamps (timestampValidBits 0), as D3D12 reports for a queue that does not support them.
    HRESULT STDMETHODCALLTYPE GetTimestampFrequency(UINT64* frequency) override {
        if (!frequency) return E_INVALIDARG;
        const double period = context_.timestamp_period();
        if (!(period > 0)) return E_FAIL;
        *frequency = static_cast<UINT64>(1e9 / period + 0.5);
        return S_OK;
    }

    // Queue labels, in order with the submissions around them.
    void STDMETHODCALLTYPE SetMarker(UINT metadata, const void* data, UINT size) override {
        d3d12_trace::record("ID3D12CommandQueue::SetMarker");
        marker(pl6::DebugMarker::Kind::set, metadata, data, size);
    }
    void STDMETHODCALLTYPE BeginEvent(UINT metadata, const void* data, UINT size) override {
        d3d12_trace::record("ID3D12CommandQueue::BeginEvent");
        marker(pl6::DebugMarker::Kind::begin, metadata, data, size);
    }
    void STDMETHODCALLTYPE EndEvent() override {
        d3d12_trace::record("ID3D12CommandQueue::EndEvent");
        marker(pl6::DebugMarker::Kind::end, 0, nullptr, 0);
    }

    // The GPU timestamp is in device ticks (what GetTimestampFrequency counts: 1e9 / timestampPeriod per second)
    // and the CPU one is QueryPerformanceCounter's, both read at about the same moment.
    HRESULT STDMETHODCALLTYPE GetClockCalibration(UINT64* gpu, UINT64* cpu) override {
        if (!gpu || !cpu) return E_INVALIDARG;
        if (clock_.calibrated) {
            VkCalibratedTimestampInfoKHR domains[2]{{VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR},
                                                    {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR}};
            domains[0].timeDomain = VK_TIME_DOMAIN_DEVICE_KHR;
            domains[1].timeDomain = VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR;
            std::uint64_t stamps[2]{}, deviation = 0;
            LARGE_INTEGER before{}, after{};
            QueryPerformanceCounter(&before);
            if (clock_.calibrated(context_.device(), 2, domains, stamps, &deviation) == VK_SUCCESS) {
                QueryPerformanceCounter(&after);
                // Wine can expose a host monotonic clock that differs from its Win32 QPC clock.
                // Keep the GPU and CPU samples paired by taking a fresh GPU sample on fallback.
                if (stamps[1] >= UINT64(before.QuadPart) && stamps[1] <= UINT64(after.QuadPart)) {
                    *gpu = stamps[0];
                    *cpu = stamps[1];
                    return S_OK;
                }
            }
        }
        return submitted_calibration(*gpu, *cpu);
    }

    bool uses_calibrated_timestamps() const { return clock_.calibrated != nullptr; }

    static CommandQueue* from(IUnknown* object) { return Child::from<CommandQueue>(object); }

private:
    // The fallback without calibrated timestamps: wait for the queue to go idle, then submit a timestamp write and
    // wait for it, with QueryPerformanceCounter read just before the submission and just after it completes. The
    // GPU timestamp falls between the two; the midpoint is the answer, off by at most half the round trip (tens of
    // microseconds). It stalls the queue, which is acceptable for a call profilers make once per capture.
    HRESULT submitted_calibration(UINT64& gpu, UINT64& cpu) {
        std::lock_guard lock(mutex_);
        if (!clock_.timestamp_valid_bits || !clock_.get_device_proc || !create_stamp()) return E_FAIL;
        auto& vk = context_.vk;
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vk.vkBeginCommandBuffer(stamp_.commands, &begin) != VK_SUCCESS) return E_FAIL;
        stamp_.reset_query_pool(stamp_.commands, stamp_.queries, 0, 1);
        stamp_.write_timestamp(stamp_.commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, stamp_.queries, 0);
        if (vk.vkEndCommandBuffer(stamp_.commands) != VK_SUCCESS) return E_FAIL;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &stamp_.commands;
        LARGE_INTEGER before{}, after{};
        {
            std::lock_guard submit_lock(context_.submit_mutex());
            if (vk.vkQueueWaitIdle(vk_queue_) != VK_SUCCESS) return E_FAIL;
            QueryPerformanceCounter(&before);
            const VkResult submitted = vk.vkQueueSubmit(vk_queue_, 1, &submit, VK_NULL_HANDLE);
            pl6::submit_log::record(vk_queue_, "timestamp calibration", submitted, {}, nullptr, {}, nullptr, 1);
            if (submitted != VK_SUCCESS || vk.vkQueueWaitIdle(vk_queue_) != VK_SUCCESS) return E_FAIL;
            QueryPerformanceCounter(&after);
        }
        std::uint64_t stamp = 0;
        if (stamp_.get_query_pool_results(context_.device(), stamp_.queries, 0, 1, sizeof(stamp), &stamp,
                                          sizeof(stamp), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
            return E_FAIL;
        if (clock_.timestamp_valid_bits < 64) stamp &= (std::uint64_t(1) << clock_.timestamp_valid_bits) - 1;
        gpu = stamp;
        cpu = UINT64(before.QuadPart) + UINT64(after.QuadPart - before.QuadPart) / 2;
        return S_OK;
    }

    // The fallback's command buffer and one-query timestamp pool, made on first use. Called with mutex_ held.
    bool create_stamp() {
        if (stamp_.pool) return true;
        const VkDevice device = context_.device();
        const auto get = clock_.get_device_proc;
        stamp_.create_query_pool = reinterpret_cast<PFN_vkCreateQueryPool>(get(device, "vkCreateQueryPool"));
        stamp_.destroy_query_pool = reinterpret_cast<PFN_vkDestroyQueryPool>(get(device, "vkDestroyQueryPool"));
        stamp_.reset_query_pool = reinterpret_cast<PFN_vkCmdResetQueryPool>(get(device, "vkCmdResetQueryPool"));
        stamp_.write_timestamp = reinterpret_cast<PFN_vkCmdWriteTimestamp>(get(device, "vkCmdWriteTimestamp"));
        stamp_.get_query_pool_results =
            reinterpret_cast<PFN_vkGetQueryPoolResults>(get(device, "vkGetQueryPoolResults"));
        if (!stamp_.create_query_pool || !stamp_.destroy_query_pool || !stamp_.reset_query_pool ||
            !stamp_.write_timestamp || !stamp_.get_query_pool_results)
            return false;
        auto& vk = context_.vk;
        VkQueryPoolCreateInfo queries{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        queries.queryType = VK_QUERY_TYPE_TIMESTAMP;
        queries.queryCount = 1;
        if (stamp_.create_query_pool(device, &queries, nullptr, &stamp_.queries) != VK_SUCCESS) return false;
        VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool.queueFamilyIndex = family_;
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        if (vk.vkCreateCommandPool(device, &pool, nullptr, &stamp_.pool) == VK_SUCCESS) {
            allocate.commandPool = stamp_.pool;
            if (vk.vkAllocateCommandBuffers(device, &allocate, &stamp_.commands) == VK_SUCCESS) return true;
            vk.vkDestroyCommandPool(device, stamp_.pool, nullptr);
            stamp_.pool = VK_NULL_HANDLE;
        }
        stamp_.destroy_query_pool(device, stamp_.queries, nullptr);
        stamp_.queries = VK_NULL_HANDLE;
        return false;
    }

    void marker(pl6::DebugMarker::Kind kind, UINT metadata, const void* data, UINT size) {
        const std::string label = event_label(metadata, data, size);
        std::lock_guard lock(mutex_);
        queue_.marker(kind, label.c_str());
    }

    bool update_tiles(ID3D12Resource* resource, UINT region_count, const D3D12_TILED_RESOURCE_COORDINATE* starts,
                      const D3D12_TILE_REGION_SIZE* sizes, ID3D12Heap* heap, UINT range_count,
                      const D3D12_TILE_RANGE_FLAGS* flags, const UINT* offsets, const UINT* counts,
                      D3D12_TILE_MAPPING_FLAGS mapping_flags) {
        if (!region_count || !range_count || (!starts && region_count != 1) ||
            (mapping_flags & ~D3D12_TILE_MAPPING_FLAG_NO_HAZARD)) return false;
        const auto grid = tile_grid(resource);
        std::vector<pl6::TileRegion> regions;
        regions.reserve(region_count);
        for (UINT i = 0; i < region_count; ++i) {
            if (!append_tile_regions(starts ? starts + i : nullptr, sizes ? sizes + i : nullptr, grid, regions))
                return false;
        }
        std::uint64_t total = 0;
        for (const auto& region : regions) {
            if (region.count > UINT64_MAX - total) return false;
            total += region.count;
        }

        std::vector<pl6::TileRange> ranges;
        ranges.reserve(range_count);
        std::uint64_t remaining = total, heap_tiles_required = 0;
        for (UINT i = 0; i < range_count; ++i) {
            const auto count = counts ? counts[i] : (range_count == 1 ? total : 1);
            if (!count) continue;
            if (count > remaining) return false;
            remaining -= count;
            using pl6::TileRangeMode;
            const auto flag = flags ? flags[i] : D3D12_TILE_RANGE_FLAG_NONE;
            switch (flag) {
            case D3D12_TILE_RANGE_FLAG_NONE:
            case D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE: {
                if (!offsets) return false;
                const auto used = flag == D3D12_TILE_RANGE_FLAG_NONE ? count : 1;
                if (used > UINT64_MAX - offsets[i]) return false;
                heap_tiles_required = std::max(heap_tiles_required, offsets[i] + used);
                ranges.push_back({flag == D3D12_TILE_RANGE_FLAG_NONE ? TileRangeMode::sequential : TileRangeMode::reuse,
                                  offsets[i], count});
                break;
            }
            case D3D12_TILE_RANGE_FLAG_NULL:
                ranges.push_back({TileRangeMode::unmap, 0, count});
                break;
            case D3D12_TILE_RANGE_FLAG_SKIP:
                ranges.push_back({TileRangeMode::skip, 0, count});
                break;
            default:
                return false;
            }
        }
        if (remaining || (heap_tiles_required &&
            (!heap || heap_tiles_required > heap->GetDesc().SizeInBytes / pl6::tile_size_in_bytes))) return false;
        std::lock_guard lock(mutex_);
        return queue_.update_tiles(resource_id(resource), regions, ranges,
                                   [&](bool image, std::uint32_t types) {
                                       return heap_tiles_required ? tile_heap(heap, context_, image, types) : nullptr;
                                   });
    }

    D3D12_COMMAND_QUEUE_DESC desc_;
    pl6::VulkanContext& context_;
    std::mutex mutex_;
    // Destroyed after queue_ has waited idle, so the handle cannot be reused prematurely.
    std::shared_ptr<void> queue_lease_;
    pl6::VulkanQueue queue_;
    pl6::ReplayResult last_result_ = pl6::ReplayResult::success;
    VkQueue vk_queue_;
    std::uint32_t family_;
    std::uint64_t upload_waited_ = 0;  // the last mapped-texture upload value this queue waited for (mutex_)
    QueueClock clock_;
    struct {
        PFN_vkCreateQueryPool create_query_pool = nullptr;
        PFN_vkDestroyQueryPool destroy_query_pool = nullptr;
        PFN_vkCmdResetQueryPool reset_query_pool = nullptr;
        PFN_vkCmdWriteTimestamp write_timestamp = nullptr;
        PFN_vkGetQueryPoolResults get_query_pool_results = nullptr;
        VkQueryPool queries = VK_NULL_HANDLE;
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer commands = VK_NULL_HANDLE;
    } stamp_;
};

}  // namespace
}  // namespace rt::d3d12
