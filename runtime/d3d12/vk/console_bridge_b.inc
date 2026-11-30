// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 24930-25139):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: console bridge: upload shadows, compute names, scratch, imports.
// Preceded by: diag/diag_hang_dump.inc.
// Each part timed: a pass over 50 ms names the slow part (logged for the first 16 and every power of two).
void console_upload_shadows() {
    LARGE_INTEGER f{}, t[6]{};
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t[0]);
    Resource::dump_a8_targets();
    QueryPerformanceCounter(&t[1]);
    Resource::upload_dirty_mirrors();
    QueryPerformanceCounter(&t[2]);
    Resource::upload_title_textures();
    QueryPerformanceCounter(&t[3]);
    // The title-layout pass waits for the GPU queue (its uploads are staged copies, staged_copy waits for idle), 40 to
    // 170 ms with the queue busy for one 4 KiB texture: it runs on a thread of its own, every 50 ms (the pass itself
    // keeps its 250 ms period), not in ExecuteCommandLists. PROJECTL6_TITLE_LAYOUT_THREAD=0 keeps it here.
    static const bool layout_thread = [] {
        char v[4] = {};
        if (pl6_env::GetA("PROJECTL6_TITLE_LAYOUT_THREAD", v, sizeof v) && v[0] == '0') return false;
        std::thread([] {
            for (;;) {
                Sleep(50);
                Resource::upload_urgent_layouts();  // PROJECTL6_UPLOAD_BEFORE_USE
                Resource::upload_title_layouts(true);
            }
        }).detach();
        return true;
    }();
    if (!layout_thread) {
        Resource::upload_urgent_layouts();
        Resource::upload_title_layouts();
    }
    QueryPerformanceCounter(&t[4]);
    Resource::upload_dirty_shadows();
    QueryPerformanceCounter(&t[5]);
    const auto ms = [&](int a, int b) { return double(t[b].QuadPart - t[a].QuadPart) * 1000.0 / double(f.QuadPart); };
    if (ms(0, 5) >= 50.0) {
        static std::atomic<unsigned> slow{0};
        const unsigned n = slow.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 16 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: uploads %.1f ms (#%u): a8 dump %.1f, mirrors %.1f, title pages %.1f, "
                         "title layouts %.1f, shadows %.1f\n", ms(0, 5), n, ms(0, 1), ms(1, 2), ms(2, 3), ms(3, 4),
                         ms(4, 5));
    }
}

unsigned console_compute_flags(std::uintptr_t pipeline) {
    std::lock_guard lock(compute_names_mutex());
    const auto it = compute_flags_map().find(pipeline);
    return it == compute_flags_map().end() ? 0u : it->second;
}

ConsolePipelineAbi console_pipeline_abi(std::uintptr_t pipeline) {
    std::lock_guard lock(pipeline_abi_mutex());
    const auto it = pipeline_abis().find(pipeline);
    return it == pipeline_abis().end() ? ConsolePipelineAbi{} : it->second;
}

std::string console_compute_name(std::uintptr_t pipeline) {
    std::lock_guard lock(compute_names_mutex());
    const auto it = compute_names().find(pipeline);
    return it == compute_names().end() ? std::string("?") : it->second;
}

bool console_bvh_gate_closed() {
    static const bool on = [] {
        char v[4] = {};
        return pl6_env::GetA("PROJECTL6_BVH_GATE", v, sizeof v) && v[0] == '1';
    }();
    static const unsigned want = [] {
        char v[16] = {};
        return pl6_env::GetA("PROJECTL6_BVH_GATE_COUNT", v, sizeof v) ? unsigned(std::strtoul(v, nullptr, 10))
                                                                               : 66u;
    }();
    if (!on) return false;
    const unsigned have = g_bvh_pipelines.load(std::memory_order_relaxed);
    const bool closed =
        have < want || GetTickCount64() - g_bvh_last_created.load(std::memory_order_relaxed) < 1000;
    static std::atomic<unsigned long long> dropped{0}, opened{0};
    if (closed) {
        const unsigned long long n = dropped.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_BVH_GATE: %llu builder dispatches dropped (%u of %u builder "
                         "pipelines exist)\n", n, have, want);
    } else if (!opened.exchange(1)) {
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_BVH_GATE: open (%u builder pipelines), %llu dispatches dropped "
                     "before\n", have, static_cast<unsigned long long>(dropped.load()));
    }
    return closed;
}

void console_zero_scratch() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_WINDOW_SCRATCH_ZERO", v, sizeof v) && v[0] == '0');
    }();
    DeviceState* device = DeviceState::console.load();
    if (!on || !device) return;
    std::uint32_t* words = device->title_window.scratch_mapped;
    if (!words) return;
    // At most once a millisecond: 128 KiB of writes (through the BAR when in VRAM) per ExecuteCommandLists is not free.
    static std::atomic<long long> last{0};
    static const long long tick = [] {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        return f.QuadPart / 1000;
    }();
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    long long prev = last.load(std::memory_order_relaxed);
    if (now.QuadPart - prev < tick) return;
    if (!last.compare_exchange_strong(prev, now.QuadPart)) return;
    std::memset(words, 0, std::size_t(2 * DeviceState::kWindowPage));
}

void console_dump_scratch() {
    DeviceState* device = DeviceState::console.load();
    if (!device || !device->title_window.scratch_mapped) return;
    const volatile std::uint32_t* words = device->title_window.scratch_mapped;
    const std::size_t n = std::size_t(2 * DeviceState::kWindowPage / 4);
    std::size_t nonzero = 0, pointers = 0, shown = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t v = words[i];
        if (!v) continue;
        ++nonzero;
        const bool pointer_like = v >= 0x3e000000u && v < 0x42000000u;
        pointers += pointer_like;
        if (shown < 48 && (pointer_like || shown < 24)) {
            ++shown;
            std::fprintf(stderr, "[rt] vulkan:   scratch +0x%05zx: 0x%08x%s\n", i * 4, v,
                         pointer_like ? " (in 0x3e000000..0x42000000, like the faulting VAs)" : "");
        }
    }
    std::fprintf(stderr, "[rt] vulkan: scratch pages at the device loss: %zu non-zero words of %zu, %zu of them in "
                 "0x3e000000..0x42000000\n", nonzero, n, pointers);
}

bool console_upload_fence(VkSemaphore& semaphore, std::uint64_t& value) {
    value = g_mirror_upload_value.load(std::memory_order_acquire);
    semaphore = g_mirror_upload_semaphore.load(std::memory_order_acquire);
    return semaphore != VK_NULL_HANDLE && value != 0;
}

bool console_import_title_va(std::uint64_t va, std::uint64_t bytes) {
    DeviceState* device = DeviceState::console.load();
    if (!device || !va) return false;
    std::uint64_t size = std::max<std::uint64_t>(bytes, 1);
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    return device->untracked_buffer_at(va, size, buffer, offset);
}

bool console_import_root_view(std::uint64_t va, std::uint64_t bytes, const char* what) {
    DeviceState* device = DeviceState::console.load();
    if (!pl6_root_view_import() || !device || va < 0x10000 || (va >> 48)) return false;
    // Only addresses in the title window: a root view the runtime made (a resource's 32-bit arena address) needs none.
    const int before = device->window_page_state(va);
    if (before == 0) return false;
    std::uint64_t size = bytes ? bytes : pl6_root_view_bytes();
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    const bool ok = device->untracked_buffer_at(va, size, buffer, offset);
    if (!ok) device->note_pending(va, bytes ? bytes : pl6_root_view_bytes(), what);
    else if (before == 2) device->pl6_log_imported("PROJECTL6_ROOT_VIEW_IMPORT", what, va, size);
    return ok;
}

void console_note_dispatch_base(std::uintptr_t pipeline, std::uint64_t va, std::uint64_t bytes, const char* what,
                                std::uint64_t table, std::uint64_t table_offset, const std::uint32_t* words) {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_VSHARP_MISS_LOG", v, sizeof v) && v[0] == '0');
    }();
    DeviceState* device = DeviceState::console.load();
    // A V# of no records (bytes 1) reads nothing: the tables hold words that are not V#s too.
    if (!on || !pipeline || !device || !va || bytes <= 1) return;
    static std::mutex mutex;
    static std::unordered_set<std::uintptr_t> logged;
    {
        std::lock_guard lock(mutex);
        if (logged.count(pipeline)) return;
    }
    // The first and the last byte: a buffer that runs past its import's end reads the scratch page there.
    const std::uint64_t last = va + std::max<std::uint64_t>(bytes, 1) - 1;
    const int first_state = device->window_page_state(va), last_state = device->window_page_state(last);
    if (first_state != 2 && last_state != 2) return;
    std::string name;
    {
        std::lock_guard lock(compute_names_mutex());
        const auto it = compute_names().find(pipeline);
        name = it != compute_names().end() ? it->second : console_pipeline_info(pipeline);
    }
    {
        std::lock_guard lock(mutex);
        if (!logged.insert(pipeline).second) return;
    }
    // Where the word came from (H2: to tell a real V# from table words the shader never reads as one: compare the
    // byte offset with the shader's s_load offsets from that table), and what slot 31 last did to its page.
    char where[192] = "";
    if (words)
        std::snprintf(where, sizeof where, " [table 0x%llx +0x%llx: %08x %08x %08x %08x; %s]",
                      static_cast<unsigned long long>(table), static_cast<unsigned long long>(table_offset), words[0],
                      words[1], words[2], words[3], rt::d3d12_xs::gpu_page_history(va).c_str());
    std::fprintf(stderr, "[rt] d3d12: dispatch of %s: %s base 0x%llx + 0x%llx reads the scratch page (no import at "
                 "its %s%s)%s; logged once per pipeline\n", name.c_str(), what,
                 static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes),
                 first_state == 2 ? "first byte" : "", first_state == 2 && last_state == 2 ? " and last byte"
                                                       : last_state == 2 ? "last byte" : "", where);
}

std::uint64_t console_table_scan_generation() { return g_table_seen_generation.load(std::memory_order_relaxed); }

