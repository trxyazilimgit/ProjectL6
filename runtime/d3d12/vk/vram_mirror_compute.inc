// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 25140-26359):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: mirror switches, AS ranges, census state, RO mirror, compute mirror.
// Preceded by: d3d12/vk/console_bridge_b.inc.
// ---- PROJECTL6_VRAM_CENSUS / PROJECTL6_VRAM_RO_MIRROR (step 2 of the VRAM mirror; notes agents\X2_vram_mirror.md) ----------
// PROJECTL6_VRAM_CENSUS=1 (default off): one frame every PROJECTL6_VRAM_CENSUS_MS (default 10000) collects what the shaders of
// every issued draw and dispatch can address: each root/descriptor table console_import_table_buffers scans (every
// stage) is parsed once per distinct content in that frame; its V#s (the scan's plausibility rule) give the 64 KiB
// title-window pages they cover, its T#s the image addresses they name. At the frame's present one line gives the
// distinct pages and the VRAM they need, split by the GPU half of the title's allocation protection (xmem
// gpu_write_hook: GPU read-only / GPU-writable / no record) and imported or not, the largest contiguous runs; a second
// line the T#s that still name a texture PROJECTL6_TEXTURE_LINGER holds (the stale reference of the released-texture faults).
// PROJECTL6_VRAM_RO_MIRROR=1 (default off; turns the census on): GPU-read-only pages the census found imported get a
// persistent VRAM copy (a DEVICE_LOCAL|HOST_VISIBLE pool of PROJECTL6_VRAM_RO_MIRROR_MB, default 64, in 64 KiB slots, with a
// host shadow of the same size); their title-window entry points at the copy, so every access through the window
// (V#s, root addresses, loaded pointers, every stage) reads VRAM. CPU writes are found by write protection
// (heap_track::Tracker, one per run of mirrored pages, at most 8; P3's PROJECTL6_HEAP_SYNC_TRACK) and uploaded at every
// ExecuteCommandLists (sync_placed_descriptor_heaps) by a compare with the shadow, without any GPU work or wait: the GPU
// never writes these pages, and the title rewrites only bytes the GPU is done with (PROJECTL6_FRAME_LATENCY), as on the
// console where the GPU reads the live bytes. A new entry for a mirrored page (re-import, unmap, remap) ends its
// redirect at once (set_entry_locked); the slot is used again 8 presents later. Not redirected: descriptors that name
// the import's VkBuffer directly (they read the same bytes, as of the last sync, at host speed).
// PROJECTL6_VRAM_MIRROR_PAGES=1 (default off; implies the above): also the pages that only draws' tables name, whatever their
// protection class (the first approximation of "never written by the GPU" until the translator flags programs with
// stores), and the imported pages inside V#s of 64 MiB or more that only draws name (allocation blocks: the window's
// import runs they cover, in ascending order while slots last). Pages a dispatch names stay on the import; a mirrored
// page a later census finds named by a dispatch goes back to it. Every census also compares 64 mirrored pages (round
// robin) with their shadow: a difference is a GPU write (the approximation failed for that page), which is copied back
// to the title where the CPU has not written since, counted, and the page goes back to the import. Its pool:
// PROJECTL6_VRAM_RO_MIRROR_MB (default 256 in this mode; halved down to 16 MiB when it cannot be made). The trackers arm
// GPU-writable blocks too (the GPU's accesses of these pages go to the copy).
namespace {
bool pl6_env_one(const char* name) {
    char v[4] = {};
    return pl6_env::GetA(name, v, sizeof v) && v[0] == '1';
}
bool vram_mirror_draw_only() {
    static const bool on = pl6_env_one("PROJECTL6_VRAM_MIRROR_PAGES");
    return on;
}
bool vram_ro_mirror_on() {
    static const bool on = pl6_env_one("PROJECTL6_VRAM_RO_MIRROR") || vram_mirror_draw_only();
    return on;
}
// PROJECTL6_VRAM_MIRROR_COMPUTE=1 (default off; turns the census on, the read-only mirror not): phase 2, the pages
// dispatches name (notes agents\X2_vram_mirror.md "Phase 2").
bool vram_mirror_compute() {
    static const bool on = pl6_env_one("PROJECTL6_VRAM_MIRROR_COMPUTE");
    return on;
}
// PROJECTL6_AS_DEVICE_LOCAL=1 (default off; needs PROJECTL6_VRAM_MIRROR_COMPUTE): the title's acceleration-structure memory in
// VRAM. Which memory: the buffers the title places at its own pages (device slot 133) with
// D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE, noted here always (logged: count and MiB). Their pages are
// phase-2 mirror candidates every census, first in the queue, scored above every ranked page (EVICT_SCORE never
// displaces them; named every census, the stale eviction never takes them), under buffer resources too (their
// VkBuffer uses give them back first, as PROJECTL6_VRAM_MIRROR_COVERED). The guard keeps it exact whoever touches the bytes:
// the title's BVH builder writes them with its own compute (bvh/* pipelines, through the window), and a CPU access,
// a kernel write or an import resolves the page as for any mirrored page. Ranges are not forgotten at release (a
// stale one is only an extra candidate; the guard stays exact). At most 4096 ranges.
struct AsRanges {
    std::mutex mutex;
    std::map<std::uint64_t, std::uint64_t> ranges;  // VA -> bytes
    std::uint64_t noted = 0, bytes = 0;
};
AsRanges g_as_ranges;
bool as_device_local() {
    static const bool on = pl6_env_one("PROJECTL6_AS_DEVICE_LOCAL") && vram_mirror_compute();
    return on;
}
void as_note_range(std::uint64_t va, std::uint64_t bytes) {
    if (!va || !bytes) return;
    AsRanges& a = g_as_ranges;
    std::uint64_t n = 0, total = 0;
    {
        std::lock_guard lock(a.mutex);
        auto [it, fresh] = a.ranges.try_emplace(va, bytes);
        if (!fresh) {
            if (it->second >= bytes) return;
            a.bytes += bytes - it->second;
            it->second = bytes;
        } else {
            if (a.ranges.size() > 4096) {
                a.ranges.erase(it);
                return;
            }
            a.bytes += bytes;
        }
        n = ++a.noted;
        total = a.bytes;
    }
    if (n <= 16 || (n & (n - 1)) == 0)
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_AS_DEVICE_LOCAL: title-placed acceleration-structure buffer 0x%llx + "
                     "0x%llx (#%llu; %.1f MiB noted in all)%s\n", static_cast<unsigned long long>(va),
                     static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(n),
                     double(total) / 1048576.0, as_device_local() ? "" : " (PROJECTL6_AS_DEVICE_LOCAL off: stays imported)");
}
bool vram_census_on() {
    static const bool on = pl6_env_one("PROJECTL6_VRAM_CENSUS") || vram_ro_mirror_on() || vram_mirror_compute();
    return on;
}
std::atomic<std::uint64_t> g_vram_presents{0};

struct VramCensus {
    std::mutex mutex;  // a leaf
    std::atomic<bool> active{false};
    ULONGLONG last = 0;
    std::uint64_t frame = 0;
    std::unordered_set<std::uint64_t> hashes;  // table contents parsed in this census frame
    std::unordered_map<std::uint64_t, std::uint8_t> pages;  // 64 KiB page VA -> 1 a draw's table names it, 2 a dispatch's
    std::unordered_map<std::uint64_t, std::uint64_t> huge;  // V#s of 64 MiB or more: base -> bytes (the largest)
    std::unordered_map<std::uint64_t, std::uint8_t> huge_who;  // their base -> 1 a draw's table names it, 2 a dispatch's
    struct ImageRef {
        std::uint64_t table = 0;
        std::uint32_t offset = 0, width = 0, height = 0, format = 0;
    };
    std::unordered_map<std::uint64_t, ImageRef> images;  // T# address -> where it was first seen
    // PROJECTL6_VRAM_MIRROR_RANK: the compute pipelines (ids) whose tables named a page / a 64 MiB+ V# base (up to 4 each).
    std::unordered_map<std::uint64_t, std::array<std::uintptr_t, 4>> pipes, huge_pipes;
    std::uint64_t calls = 0, dispatch_calls = 0, vsharps = 0, clamped = 0, outside = 0;
};
VramCensus g_vram_census;

// PROJECTL6_VRAM_MIRROR_RANK=1 (with PROJECTL6_VRAM_MIRROR_COMPUTE and PROJECTL6_GPU_TIMES): candidates are installed in the order of
// the GPU time of the dispatches whose tables name them (vram_compute_candidates).
bool vram_mirror_rank() {
    static const bool on = [] {
        const bool v = pl6_env_one("PROJECTL6_VRAM_MIRROR_RANK") && vram_mirror_compute();
        if (v) pl6::gpu_times::g_rank_wanted.store(true, std::memory_order_relaxed);
        return v;
    }();
    return on;
}
void note_pipe(std::array<std::uintptr_t, 4>& ids, std::uintptr_t pipeline) {
    for (std::uintptr_t& id : ids) {
        if (id == pipeline) return;
        if (!id) {
            id = pipeline;
            return;
        }
    }
}

bool resident_rank_on();  // PROJECTL6_RESIDENT_HEAP (defined with it)
void resident_take_census(std::unordered_map<std::uint64_t, float> score, std::unordered_map<std::uint64_t, std::string> name,
                          std::unordered_map<std::uint64_t, std::uint8_t> stores);
int resident_program_class(std::uintptr_t pipeline);

void vram_census_table(const DeviceState& device, std::uint64_t table, const std::uint8_t* src, std::size_t dwords,
                       std::uint64_t hash, std::uintptr_t pipeline) {
    VramCensus& c = g_vram_census;
    static const bool rank_on = vram_mirror_rank() || resident_rank_on();  // PROJECTL6_RESIDENT_HEAP ranks too
    constexpr std::uint64_t page = DeviceState::kWindowPage;
    const std::uint64_t wbase = device.title_window.base, wsize = device.title_window.size;
    std::lock_guard lock(c.mutex);
    if (!c.active.load(std::memory_order_relaxed)) return;
    ++c.calls;
    if (pipeline) ++c.dispatch_calls;
    if (!c.hashes.insert(hash ^ dwords ^ (pipeline ? 0x9E3779B97F4A7C15ull : 0)).second) return;
    const std::uint8_t who = pipeline ? 2 : 1;
    for (std::size_t k = 0; k + 4 <= dwords; k += 4) {
        std::uint32_t d[4];
        std::memcpy(d, src + 4 * k, sizeof d);
        if (!(d[0] | d[1] | d[2] | d[3])) continue;
        if ((d[3] >> 28) >= 8) {  // an image descriptor (TYPE): 8 dwords
            if (k + 8 > dwords) break;
            pl6::gfx10::ImageWords words{};
            std::memcpy(words.data(), src + 4 * k, sizeof(std::uint32_t) * words.size());
            pl6::gfx10::Image image{};
            if (pl6::gfx10::decode(words, image) && image.address && c.images.size() < 65536)
                c.images.emplace(image.address, VramCensus::ImageRef{table, std::uint32_t(4 * k), std::uint32_t(image.width),
                                                                     std::uint32_t(image.height),
                                                                     std::uint32_t(image.format)});
            k += 4;
            continue;
        }
        if (d[3] >> 30) continue;
        const std::uint64_t base = std::uint64_t(d[0]) | (std::uint64_t(d[1] & 0xffff) << 32);
        const std::uint32_t stride = (d[1] >> 16) & 0x3fff;
        const std::uint64_t bytes = std::uint64_t(d[2]) * std::max<std::uint32_t>(stride, 1);
        if (!(d[3] & 0xfff) || (base & 3) || base < 0x10000 || !bytes) continue;
        if (bytes >= (std::uint64_t(64) << 20)) {
            ++c.clamped;
            if (c.huge.size() < 65536) {
                std::uint64_t& h = c.huge[base];
                h = std::max(h, bytes);
                c.huge_who[base] |= who;
                if (pipeline && rank_on) note_pipe(c.huge_pipes[base], pipeline);
            }
            continue;
        }
        if (!wsize || base < wbase || base + bytes > wbase + wsize) {
            ++c.outside;
            continue;
        }
        ++c.vsharps;
        for (std::uint64_t p = base & ~(page - 1); p < base + bytes; p += page) {
            c.pages[p] |= who;
            if (pipeline && rank_on) note_pipe(c.pipes[p], pipeline);
        }
    }
}

// PROJECTL6_VRAM_MIRROR_RANK: the last census frame's page -> pipelines, swapped out of the census at its report.
std::unordered_map<std::uint64_t, std::array<std::uintptr_t, 4>> g_rank_pipes, g_rank_huge_pipes;

// The read-only mirror (PROJECTL6_VRAM_RO_MIRROR).
struct RoMirror {
    std::mutex mutex;  // -> title_window.mutex, -> heap_track's g_lock
    bool tried = false, ok = false;
    VkBuffer pool = VK_NULL_HANDLE;
    VkDeviceMemory pool_memory = VK_NULL_HANDLE;
    std::uint8_t* mapped = nullptr;
    std::uint64_t pool_address = 0;
    std::uint32_t slots = 0;
    std::uint8_t* shadow = nullptr;          // slots * 64 KiB of host memory (VirtualAlloc)
    std::vector<std::uint64_t> slot_va;      // 0: free
    std::vector<std::uint64_t> slot_free_at; // the present count from which a dropped slot may be used again
    std::vector<std::uint64_t> slot_orig;    // the window entry the slot's redirect replaced (PROJECTL6_VRAM_MIRROR_PAGES returns)
    std::uint32_t check_next = 0;            // PROJECTL6_VRAM_MIRROR_PAGES: the next slot the GPU-write check compares
    std::uint64_t gpu_written = 0, copied_back = 0, returned = 0;
    std::unordered_map<std::uint64_t, std::uint32_t> by_va;
    struct Run {
        std::uint64_t lo = 0, hi = 0;
        std::unique_ptr<pl6::heap_track::Tracker> track;
        std::uint32_t live = 0;  // mirrored pages in it
    };
    std::vector<Run> runs;
    std::vector<std::uint32_t> flagged, dropped;
    std::uint64_t installed = 0, refused = 0, drops = 0, syncs = 0, pages_flagged = 0, pages_changed = 0,
                  unreadable = 0;
    ULONGLONG last_log = 0;
    // PROJECTL6_VRAM_MIRROR_COMPUTE (vram_compute_sync): slot kind (0 the read-only / draw mirror, 1 a guarded compute
    // page), the guard trackers (never freed at exit: their destructor would touch the pool), the live guarded pages
    // (VA -> slot, protection class, the census that last named it), the returns waiting for their retire ticket, the
    // pages a CPU access, kernel write, import or alias gave back (not guarded again until their tick), and the
    // candidates of the last census (installed at a sync while the GPU is idle).
    std::vector<std::uint8_t> slot_kind;
    std::vector<std::uint64_t> slot_ro_gen;  // PROJECTL6_VRAM_MIRROR_SKIP_RO: guarded GPU read-only at this generation (~0: not)
    struct Guard {
        std::uint64_t lo = 0, hi = 0;
        pl6::heap_track::Tracker* track = nullptr;
        std::uint32_t live = 0;
    };
    std::vector<Guard> guards;
    struct Live {
        std::uint32_t slot = 0;
        std::uint8_t cls = 0;
        std::uint64_t named = 0;
        std::uint64_t since = 0;  // the census it was installed in (PROJECTL6_VRAM_MIRROR_EVICT_SCORE)
        std::uint32_t refreshes = 0;  // PROJECTL6_VRAM_MIRROR_REFRESH: in place since refresh_since (10 s windows)
        ULONGLONG refresh_since = 0;
    };
    std::unordered_map<std::uint64_t, Live> cby_va;
    // PROJECTL6_VRAM_MIRROR_RANK: the last census's score per candidate page (GPU ms/s; absent: 0). Under `mutex`.
    std::unordered_map<std::uint64_t, float> page_score;
    // PROJECTL6_VRAM_MIRROR_REFRESH_RW: per page, CPU returns in the current 10 s window (count, window start).
    std::unordered_map<std::uint64_t, std::pair<std::uint32_t, ULONGLONG>> rw_returns;
    std::unordered_map<std::uint64_t, std::uint8_t> rw_again;  // page -> class: queued again once merged
    std::vector<DeviceState::TitleWindow::GuardReturn> pending;
    std::unordered_map<std::uint64_t, ULONGLONG> cooldown;
    std::vector<std::pair<std::uint64_t, std::uint8_t>> queued;  // (page VA, class)
    std::uint64_t census_seq = 0, verify_next = 0;
    std::uint64_t tight_gen = 0;  // PROJECTL6_VRAM_MIRROR_RO_READABLE: the generation the readable blocks were judged at
    struct ComputeCounters {
        std::uint64_t installs = 0, install_bytes = 0, busy_syncs = 0, refused_overlap = 0, refused_tracker = 0,
                      refused_slot = 0, refused_live = 0, refused_guard = 0, cooldown_skips = 0, evicted = 0, evicted_score = 0,
                      returns[10] = {}, merges = 0, merge_dwords = 0, merge_conflicts = 0, merge_lost = 0,
                      verified = 0, bad_entries = 0, stale_imports = 0, behind_guard = 0, unguarded = 0,
                      merge_skipped = 0, refreshes = 0, refresh_hot = 0, refresh_failed = 0, ro_kept = 0, ro_tightened = 0, requeued = 0;
        double merge_ms = 0;
    } cc, cc_last;
    ULONGLONG compute_last_log = 0;
};
RoMirror g_ro_mirror;
constexpr std::size_t kRoRuns = 8;

// Copies `bytes` of title memory with streaming loads (the title's pages are write-combined); false when they cannot
// be read. No C++ objects: __try.
bool ro_read_title(const std::uint8_t* from, std::uint8_t* to, std::size_t bytes) {
    __try {
        std::size_t i = 0;
        if (!(reinterpret_cast<std::uintptr_t>(from) & 15))
            for (; i + 64 <= bytes; i += 64) {
                __m128i* s = reinterpret_cast<__m128i*>(const_cast<std::uint8_t*>(from + i));
                const __m128i a = _mm_stream_load_si128(s), b = _mm_stream_load_si128(s + 1),
                              c = _mm_stream_load_si128(s + 2), d = _mm_stream_load_si128(s + 3);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(to + i), a);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(to + i + 16), b);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(to + i + 32), c);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(to + i + 48), d);
            }
        std::memcpy(to + i, from + i, bytes - i);
        return true;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER
                                                                 : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
}

// g_ro_mirror.mutex held.
bool ro_mirror_setup(DeviceState* device) {
    RoMirror& m = g_ro_mirror;
    if (m.tried) return m.ok;
    m.tried = true;
    // PROJECTL6_VRAM_MIRROR_COMPUTE: PROJECTL6_VRAM_MIRROR_MB (default 256) is the pool's hard cap (host RAM: the same again for
    // the shadow), for every slot kind.
    std::uint64_t mb = vram_mirror_compute()
                           ? mirror_env_mb("PROJECTL6_VRAM_MIRROR_MB", 256, 16, 2048)
                           : mirror_env_mb("PROJECTL6_VRAM_RO_MIRROR_MB", vram_mirror_draw_only() ? 256 : 64, 4, 2048);
    {
        // The pool is DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT memory (the whole VRAM with Resizable BAR, else
        // usually a 256 MiB window): installs and uploads are plain stores into its persistent mapping, no staging
        // copy and no transfer command; the CPU reads it only to give a page back (rare, write-combined: slow).
        // Without such a type the mirror stays off (no staging path).
        constexpr VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkPhysicalDeviceMemoryProperties& mp = device->memory;
        std::uint32_t best = ~0u;
        for (std::uint32_t k = 0; k < mp.memoryTypeCount; ++k)
            if ((mp.memoryTypes[k].propertyFlags & want) == want &&
                (best == ~0u || mp.memoryHeaps[mp.memoryTypes[k].heapIndex].size >
                                    mp.memoryHeaps[mp.memoryTypes[best].heapIndex].size))
                best = k;
        if (best == ~0u)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_MIRROR: host-visible device-local memory not available: no pool "
                         "(the mirror has no staging path and stays off)\n");
        else
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_MIRROR: host-visible device-local memory type %u, heap %u of "
                         "%llu MiB (%s); pool of %llu MiB asked\n", best, mp.memoryTypes[best].heapIndex,
                         static_cast<unsigned long long>(mp.memoryHeaps[mp.memoryTypes[best].heapIndex].size >> 20),
                         mp.memoryHeaps[mp.memoryTypes[best].heapIndex].size > (std::uint64_t(512) << 20)
                             ? "Resizable BAR"
                             : "no Resizable BAR: the BAR window",
                         static_cast<unsigned long long>(mb));
    }
    void* mapped = nullptr;
    VkDeviceSize bytes = 0;
    for (;;) {  // PROJECTL6_VRAM_MIRROR_PAGES: without resizable BAR the device-local host-visible heap may be 256 MiB in all
        m.slots = std::uint32_t((mb << 20) / DeviceState::kWindowPage);
        bytes = VkDeviceSize(m.slots) * DeviceState::kWindowPage;
        m.ok = device->make_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                   m.pool, m.pool_memory);
        if (m.ok || !(vram_mirror_draw_only() || vram_mirror_compute()) || mb <= 16) break;
        mb /= 2;
    }
    m.ok = m.ok &&
           device->context->vk.vkMapMemory(device->info.device, m.pool_memory, 0, VK_WHOLE_SIZE, 0, &mapped) ==
               VK_SUCCESS;
    if (m.ok) {
        m.mapped = static_cast<std::uint8_t*>(mapped);
        m.pool_address = device->device_address(m.pool);
        m.shadow = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        m.ok = m.pool_address && m.shadow;
    }
    if (m.ok) {
        m.slot_va.assign(m.slots, 0);
        m.slot_free_at.assign(m.slots, 0);
        m.slot_orig.assign(m.slots, 0);
        m.slot_kind.assign(m.slots, 0);
        m.slot_ro_gen.assign(m.slots, ~std::uint64_t(0));
        // PROJECTL6_VRAM_MIRROR_SKIP_RO / PROJECTL6_VRAM_MIRROR_STREAM_READ (phase 2 resolves and merges).
        if (pl6_env_one("PROJECTL6_VRAM_MIRROR_SKIP_RO")) {
            pl6::heap_track::g_prot_gen = &rt::xmem::gpu_access_gen;
            pl6::heap_track::g_ro_readable = pl6_env_one("PROJECTL6_VRAM_MIRROR_RO_READABLE");
        }
        pl6::heap_track::g_stream_read = pl6_env_one("PROJECTL6_VRAM_MIRROR_STREAM_READ");
    }
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_RO_MIRROR: %s (%s; pool %llu MiB device-local host-visible, %u slots of "
                 "64 KiB; up to %zu runs tracked by write protection)\n",
                 m.ok ? "ready" : "OFF: no device-local host-visible pool or no shadow",
                 vram_mirror_draw_only() ? "PROJECTL6_VRAM_MIRROR_PAGES: read-only pages, pages only draws name, and the import "
                                           "runs of 64 MiB+ V#s only draws name"
                                         : "GPU-read-only pages only",
                 static_cast<unsigned long long>(mb), m.slots, kRoRuns);
    return m.ok;
}

// The slots set_entry_locked took back go free (used again 8 presents later). Both locks held.
void ro_harvest_locked(DeviceState::TitleWindow& w) {
    RoMirror& m = g_ro_mirror;
    const std::uint64_t now = g_vram_presents.load(std::memory_order_relaxed);
    for (const std::uint32_t s : w.ro_dropped) {
        if (s >= m.slots || !m.slot_va[s]) continue;
        const std::uint64_t va = m.slot_va[s];
        m.by_va.erase(va);
        m.slot_va[s] = 0;
        m.slot_free_at[s] = now + 8;
        ++m.drops;
        for (RoMirror::Run& r : m.runs)
            if (va >= r.lo && va < r.hi && r.live) --r.live;
    }
    w.ro_dropped.clear();
}

// Writes `bytes` to title memory; false when it cannot be written. No C++ objects: __try.
bool ro_write_title(std::uint8_t* to, const std::uint8_t* from, std::size_t bytes) {
    __try {
        std::memcpy(to, from, bytes);
        return true;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER
                                                                 : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
}

// PROJECTL6_VRAM_MIRROR_PAGES: slot `s` goes back to the import (g_ro_mirror.mutex held; takes the window lock). What the GPU wrote
// to the copy (4 KiB pieces where the copy and the shadow differ) is copied back to the title where the CPU has not
// written since the last sync (the title piece still equals the shadow); its pieces are counted.
void ro_return_slot(DeviceState* device, std::uint32_t s) {
    RoMirror& m = g_ro_mirror;
    constexpr std::uint64_t page = DeviceState::kWindowPage;
    constexpr std::size_t kPiece = 4096;
    if (s >= m.slots || !m.slot_va[s]) return;
    const std::uint64_t va = m.slot_va[s];
    alignas(64) static std::uint8_t gpu[kPiece], title[kPiece];  // under m.mutex
    for (std::size_t at = 0; at < page; at += kPiece) {
        const std::size_t off = std::size_t(s) * std::size_t(page) + at;
        std::memcpy(gpu, m.mapped + off, kPiece);
        if (!std::memcmp(gpu, m.shadow + off, kPiece)) continue;
        ++m.gpu_written;
        if (!ro_read_title(reinterpret_cast<const std::uint8_t*>(va + at), title, kPiece) ||
            std::memcmp(title, m.shadow + off, kPiece))
            continue;  // the CPU wrote it since: its bytes win
        if (ro_write_title(reinterpret_cast<std::uint8_t*>(va + at), gpu, kPiece)) {
            std::memcpy(m.shadow + off, gpu, kPiece);
            ++m.copied_back;
        }
    }
    std::lock_guard wl(device->title_window.mutex);
    DeviceState::TitleWindow& w = device->title_window;
    ro_harvest_locked(w);
    if (!m.slot_va[s]) return;  // a new window entry took it back meanwhile
    const std::size_t i = std::size_t((va - w.base) / page);
    const auto it = w.ro_slot.find(std::uint32_t(i));
    if (it != w.ro_slot.end() && it->second == s && i < w.owner.size()) {
        w.entries[i] = m.slot_orig[s];
        w.ro_slot.erase(it);
    }
    m.by_va.erase(va);
    m.slot_va[s] = 0;
    m.slot_free_at[s] = g_vram_presents.load(std::memory_order_relaxed) + 8;
    ++m.returned;
    for (RoMirror::Run& r : m.runs)
        if (va >= r.lo && va < r.hi && r.live) --r.live;
}

// At a census report: mirrors read-only imported pages (ascending VAs) not mirrored yet, as far as free slots and the
// run limit go. PROJECTL6_VRAM_MIRROR_PAGES: first the mirrored pages a dispatch now names (dispatch_named, unless GPU read-only)
// and those the GPU wrote (64 compared a report, round robin) go back to the import.
void ro_mirror_pick(DeviceState* device, const std::vector<std::uint64_t>& candidates,
                    const std::function<bool(std::uint64_t)>& dispatch_named = {}) {
    RoMirror& m = g_ro_mirror;
    constexpr std::uint64_t page = DeviceState::kWindowPage;
    std::lock_guard lock(m.mutex);
    if (!ro_mirror_setup(device)) return;
    {
        std::lock_guard wl(device->title_window.mutex);
        ro_harvest_locked(device->title_window);
    }
    if (vram_mirror_draw_only()) {
        std::vector<std::uint32_t> back;
        if (dispatch_named)
            for (const auto& [va, s] : m.by_va)
                if (dispatch_named(va) &&
                    !(rt::xmem::gpu_write_hook && rt::xmem::gpu_write_hook(std::uintptr_t(va), std::size_t(page)) == 0))
                    back.push_back(s);
        const std::uint64_t written_before = m.gpu_written;
        for (std::uint32_t k = 0; k < 64 && m.slots; ++k) {
            const std::uint32_t s = m.check_next++ % m.slots;
            if (!m.slot_va[s] || m.slot_kind[s]) continue;  // (a compute slot's copy is the GPU's to write)
            const std::size_t off = std::size_t(s) * std::size_t(page);
            alignas(64) static std::uint8_t gpu[DeviceState::kWindowPage];  // under m.mutex
            std::memcpy(gpu, m.mapped + off, std::size_t(page));
            if (std::memcmp(gpu, m.shadow + off, std::size_t(page))) back.push_back(s);
        }
        std::sort(back.begin(), back.end());
        back.erase(std::unique(back.begin(), back.end()), back.end());
        for (const std::uint32_t s : back) ro_return_slot(device, s);
        if (!back.empty())
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_MIRROR_PAGES: %zu mirrored pages back to the import (named by a "
                         "dispatch or written by the GPU; %llu 4 KiB pieces the GPU wrote found now, %llu in all, %llu "
                         "copied back to the title)\n", back.size(),
                         static_cast<unsigned long long>(m.gpu_written - written_before),
                         static_cast<unsigned long long>(m.gpu_written), static_cast<unsigned long long>(m.copied_back));
    }
    if (candidates.empty()) return;
    // Runs with no page left lose their tracker (its pages writable again).
    m.runs.erase(std::remove_if(m.runs.begin(), m.runs.end(), [](const RoMirror::Run& r) { return !r.live; }),
                 m.runs.end());
    const std::uint64_t now = g_vram_presents.load(std::memory_order_relaxed);
    std::vector<std::uint32_t> free_slots;
    for (std::uint32_t s = 0; s < m.slots; ++s)
        if (!m.slot_va[s] && m.slot_free_at[s] <= now) free_slots.push_back(s);
    // New runs: candidates not mirrored yet, gaps up to 1 MiB inside a run (tracked, not mirrored).
    struct Pick {
        std::uint64_t lo, hi;
        std::vector<std::uint64_t> pages;
    };
    std::vector<Pick> picks;
    for (const std::uint64_t p : candidates) {
        if (m.by_va.count(p)) continue;
        bool inside = false;
        for (const RoMirror::Run& r : m.runs) inside |= p >= r.lo && p < r.hi;
        if (inside) continue;  // inside a live run's range: its tracker would have to grow (not done: next pick)
        if (!picks.empty() && p >= picks.back().hi &&
            p - picks.back().hi <= (std::uint64_t(vram_mirror_draw_only() ? 4 : 1) << 20)) {
            picks.back().hi = p + page;
            picks.back().pages.push_back(p);
        } else {
            picks.push_back({p, p + page, {p}});
        }
    }
    std::sort(picks.begin(), picks.end(), [](const Pick& a, const Pick& b) { return a.pages.size() > b.pages.size(); });
    std::uint64_t installed = 0, refused = 0;
    for (Pick& pick : picks) {
        if (m.runs.size() >= kRoRuns || free_slots.empty()) {
            refused += pick.pages.size();
            continue;
        }
        if (pick.pages.size() > free_slots.size()) {
            refused += pick.pages.size() - free_slots.size();
            pick.pages.resize(free_slots.size());
            pick.hi = pick.pages.back() + page;
        }
        RoMirror::Run run;
        run.lo = pick.lo;
        run.hi = pick.hi;
        run.track.reset(new (std::nothrow) pl6::heap_track::Tracker());
        if (!run.track || !run.track->init(reinterpret_cast<const std::uint8_t*>(run.lo), std::size_t(run.hi - run.lo),
                                           vram_mirror_draw_only())) {
            refused += pick.pages.size();
            continue;
        }
        m.flagged.clear();
        run.track->collect(m.flagged, 0);  // arms every page: a write from now on is flagged for the next sync
        // The copies first (title bytes -> shadow and pool), then the entries.
        std::vector<std::pair<std::uint64_t, std::uint32_t>> ready;
        for (const std::uint64_t p : pick.pages) {
            const std::uint32_t s = free_slots.back();
            std::uint8_t* shadow = m.shadow + std::size_t(s) * page;
            if (!ro_read_title(reinterpret_cast<const std::uint8_t*>(p), shadow, std::size_t(page))) {
                ++m.unreadable;
                continue;
            }
            std::memcpy(m.mapped + std::size_t(s) * page, shadow, std::size_t(page));
            free_slots.pop_back();
            ready.push_back({p, s});
        }
        {
            std::lock_guard wl(device->title_window.mutex);
            DeviceState::TitleWindow& w = device->title_window;
            ro_harvest_locked(w);
            for (const auto& [p, s] : ready) {
                const std::size_t i = std::size_t((p - w.base) / page);
                const bool live = p >= w.base && p - w.base < w.size && i < w.owner.size() && w.owner[i] &&
                                  w.entries[i] != w.scratch_address - p && !w.ro_slot.count(std::uint32_t(i));
                if (!live) {
                    free_slots.push_back(s);
                    ++refused;
                    continue;
                }
                m.slot_orig[s] = w.entries[i];
                w.entries[i] = m.pool_address + std::uint64_t(s) * page - p;
                w.ro_slot[std::uint32_t(i)] = s;
                m.slot_va[s] = p;
                m.by_va[p] = s;
                ++run.live;
                ++installed;
            }
        }
        if (run.live) m.runs.push_back(std::move(run));
    }
    m.installed += installed;
    m.refused += refused;
    std::size_t live = m.by_va.size();
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_RO_MIRROR: %llu pages mirrored now (%llu not: no slot, no run, not "
                 "imported or unreadable); %zu pages = %.1f MiB in VRAM in %zu runs, %zu slots free\n",
                 static_cast<unsigned long long>(installed), static_cast<unsigned long long>(refused), live,
                 double(live) * page / 1048576.0, m.runs.size(), free_slots.size());
}

// ---- PROJECTL6_VRAM_MIRROR_COMPUTE (phase 2: the pages dispatches name) --------------------------------------------
// A guarded page's VRAM copy is the only copy the GPU uses (its window entry points at it, every stage and every
// address form). The title's page is PAGE_NOACCESS (heap_track guard tracker), so nothing on the CPU can see or change
// it without first resolving it: title := copy (where nothing wrote the title behind the guard), the page writable
// again; that page then goes back to its import at the next sync (or at once from set_entry_locked / untracked_buffer_at,
// which see a new entry or a VkBuffer access coming). The GPU work submitted before the return may still write the
// copy: after its retire ticket those writes are merged into the title where the title still holds what the resolve
// gave it. Installs happen only while the GPU is idle (PROJECTL6_VRAM_MIRROR_BUSY=1: also while it is not; then a write of
// in-flight work to the import after the copy is lost), from the census's dispatch-named imported pages that no
// buffer resource covers. Exact under the title's own synchronisation: a CPU read of GPU results sees the copy as of
// the fault, a CPU write lands in the title and reaches the GPU through the import from the next submission on.

// title[k] := pool[k] where the GPU changed it since the resolve (pool != shadow) and the title still holds what the
// resolve gave it (title == shadow). Counts the dwords merged and the conflicts (both changed, differently); -1 when
// the title could not be written. No C++ objects: __try.
long long guard_merge_after(std::uint32_t* title, const std::uint32_t* shadow, const std::uint32_t* pool,
                            std::size_t dwords, long long* conflicts) {
    long long merged = 0, both = 0;
    __try {
        for (std::size_t k = 0; k < dwords; ++k) {
            if (pool[k] == shadow[k]) continue;
            const std::uint32_t t = title[k];
            if (t == shadow[k]) {
                title[k] = pool[k];
                ++merged;
            } else if (t != pool[k]) {
                ++both;
            }
        }
        *conflicts = both;
        return merged;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        *conflicts = both;
        return -1;
    }
}

unsigned compute_env(const char* name, unsigned fallback) {
    char v[16] = {};
    const DWORD n = pl6_env::GetA(name, v, sizeof v);
    return n && n < sizeof v ? unsigned(std::strtoul(v, nullptr, 10)) : fallback;
}

// The guard tracker covering page p, made when none does (at most kGuardRuns; each over the largest aligned window
// of 1 GiB, 64 MiB or the page alone that no other tracker overlaps). g_ro_mirror.mutex held.
constexpr std::size_t kGuardRuns = 4;
// PROJECTL6_VRAM_MIRROR_GUARD_RUNS (default 4, at most 12: heap_track has 16 registry places, PROJECTL6_HEAP_SYNC_TRACK takes a few):
// run 263 refused 250-600 pages per 10 s as "no tracker", every one of them outside the 4 trackers made first.
std::size_t guard_runs() {
    static const std::size_t n = std::min<std::size_t>(12, std::max(1u, compute_env("PROJECTL6_VRAM_MIRROR_GUARD_RUNS", unsigned(kGuardRuns))));
    return n;
}
pl6::heap_track::Tracker* guard_for(std::uint64_t p) {
    RoMirror& m = g_ro_mirror;
    for (const RoMirror::Guard& g : m.guards)
        if (p >= g.lo && p < g.hi) return g.track;
    if (m.guards.size() >= guard_runs()) return nullptr;
    for (const std::uint64_t span : {std::uint64_t(1) << 30, std::uint64_t(64) << 20, std::uint64_t(64) << 10}) {
        const std::uint64_t lo = p & ~(span - 1), hi = lo + span;
        bool clash = false;
        for (const RoMirror::Guard& g : m.guards) clash |= lo < g.hi && g.lo < hi;
        if (clash || !pl6::heap_track::Tracker::range_free(std::uintptr_t(lo), std::uintptr_t(hi))) continue;
        auto* t = new (std::nothrow) pl6::heap_track::Tracker();
        if (!t) return nullptr;
        if (!t->init_guard(reinterpret_cast<const std::uint8_t*>(lo), std::size_t(hi - lo))) {
            delete t;
            return nullptr;  // the registry is full (16 trackers in all)
        }
        m.guards.push_back({lo, hi, t, 0});
        return t;
    }
    return nullptr;
}

// Pages given back (window returns, resolves the trackers report) leave the live set; the returns whose retire ticket
// completed merge the GPU's late writes and free their slot. g_ro_mirror.mutex held.
void compute_returns(DeviceState* device) {
    RoMirror& m = g_ro_mirror;
    constexpr std::uint64_t page = DeviceState::kWindowPage;
    using T = pl6::heap_track::Tracker;
    std::vector<std::pair<std::uintptr_t, std::uint8_t>> resolved;
    for (const RoMirror::Guard& g : m.guards) g.track->take_resolved(resolved);
    // PROJECTL6_VRAM_MIRROR_REFRESH=1 (default off; needs PROJECTL6_VRAM_MIRROR_SKIP_RO): phase 3's first brick. A block guarded
    // as GPU read-only whose record generation has not moved since (so no submission could write its copy) and that
    // a CPU access resolved keeps its slot and its window entry: here, before this sync's submission, the title's
    // bytes go to the copy and the shadow again and the block is guarded again (guard_block). No return to the
    // import, no merge, no 30 s cooldown. Exact as the return is: no submission runs between the fault and this sync
    // (this hook comes before every ExecuteCommandLists), so the next one sees the CPU's writes; work still in flight
    // only reads the copy (it may see the new bytes, as on the console it would see the CPU's store). Kernel causes
    // (an OVERLAPPED ReadFile may still be writing) and every other cause take the return. A block refreshed
    // PROJECTL6_VRAM_MIRROR_REFRESH_MAX (8) times in 10 s is CPU-hot: the return and its cooldown.
    static const bool refresh = pl6_env_one("PROJECTL6_VRAM_MIRROR_REFRESH") && pl6::heap_track::g_prot_gen;
    static const unsigned refresh_max = std::max(1u, compute_env("PROJECTL6_VRAM_MIRROR_REFRESH_MAX", 8));
    if (refresh && !resolved.empty()) {
        const ULONGLONG t = GetTickCount64();
        std::lock_guard wl(device->title_window.mutex);
        DeviceState::TitleWindow& w = device->title_window;
        std::erase_if(resolved, [&](const std::pair<std::uintptr_t, std::uint8_t>& rv) {
            const std::uint64_t va = rv.first;
            if (rv.second != T::kCauseCpu || va < w.base || va - w.base >= w.size) return false;
            const auto it = m.cby_va.find(va);
            if (it == m.cby_va.end()) return false;
            RoMirror::Live& l = it->second;
            const std::uint32_t s = l.slot;
            if (s >= m.slots || m.slot_va[s] != va || m.slot_ro_gen[s] == ~std::uint64_t(0)) return false;
            const std::size_t i = std::size_t((va - w.base) / page);
            const auto g = w.ro_guard.find(std::uint32_t(i));
            if (g == w.ro_guard.end() || g->second.slot != s || w.entries[i] != m.pool_address + std::uint64_t(s) * page - va)
                return false;
            const std::uint64_t gen = rt::xmem::gpu_access_gen.load(std::memory_order_acquire);
            if (gen != m.slot_ro_gen[s]) return false;  // a record changed: the copy may have been written
            if (t - l.refresh_since >= 10000) {
                l.refresh_since = t;
                l.refreshes = 0;
            }
            if (l.refreshes >= refresh_max) {
                ++m.cc.refresh_hot;
                return false;
            }
            if (!g->second.track->guard_block(std::uintptr_t(va), m.mapped + std::size_t(s) * std::size_t(page),
                                              m.shadow + std::size_t(s) * std::size_t(page), true, gen)) {
                ++m.cc.refresh_failed;  // remapped meanwhile, or no longer read-write: the return
                return false;
            }
            ++l.refreshes;
            ++m.cc.refreshes;
            return true;
        });
    }
    {
        std::lock_guard wl(device->title_window.mutex);
        DeviceState::TitleWindow& w = device->title_window;
        if (!resolved.empty()) device->ro_guard_drain_locked();  // PROJECTL6_VRAM_MIRROR_EXACT_RETURN
        for (const auto& [va, cause] : resolved)
            if (va >= w.base && va - w.base < w.size) device->ro_guard_drop_locked(std::size_t((va - w.base) / page), cause);
        for (const DeviceState::TitleWindow::GuardReturn& r : w.ro_guard_returned) m.pending.push_back(r);
        w.ro_guard_returned.clear();
    }
    const ULONGLONG now = GetTickCount64();
    static const unsigned cool_ms = compute_env("PROJECTL6_VRAM_MIRROR_COOLDOWN_MS", 30000);
    // PROJECTL6_VRAM_MIRROR_REFRESH_RW=1 (default off): phase 3, commit 3. A page a CPU access gave back (any class) skips
    // the cooldown and goes back to the front of the queue once its merge after the GPU is done, unless it came back
    // more than PROJECTL6_VRAM_MIRROR_REFRESH_MAX (8) times in 10 s (CPU-hot: the cooldown). Its next install is an
    // ordinary one (the GPU idle, PROJECTL6_VRAM_MIRROR_BUSY aside), so it is exactly as exact as a first install: the copy
    // is made when no submitted work can write the page through its import. Kernel, import, external, alias, verify
    // returns keep the cooldown.
    static const bool refresh_rw = pl6_env_one("PROJECTL6_VRAM_MIRROR_REFRESH_RW");
    static const unsigned rw_max = std::max(1u, compute_env("PROJECTL6_VRAM_MIRROR_REFRESH_MAX", 8));
    auto& again = m.rw_again;
    // The resolves reported here and the drops carry their cause; the merge below runs once per return.
    for (const DeviceState::TitleWindow::GuardReturn& r : m.pending) {
        const auto it = m.cby_va.find(r.va);
        if (it == m.cby_va.end() || it->second.slot != r.slot) continue;  // counted already
        const std::uint8_t cls = it->second.cls;
        m.cby_va.erase(it);
        ++m.cc.returns[r.cause < 10 ? r.cause : 0];
        for (RoMirror::Guard& g : m.guards)
            if (r.va >= g.lo && r.va < g.hi && g.live) --g.live;
        if (refresh_rw && r.cause == T::kCauseCpu) {
            if (m.rw_returns.size() > 65536) m.rw_returns.clear();
            auto& [count, since] = m.rw_returns[r.va];
            if (now - since >= 10000) {
                since = now;
                count = 0;
            }
            if (++count <= rw_max) {
                again[r.va] = cls;
                continue;
            }
            ++m.cc.refresh_hot;
        }
        if (r.cause != T::kCauseDrop && r.cause != T::kCauseEvict && cool_ms) {
            if (m.cooldown.size() > 65536) m.cooldown.clear();
            m.cooldown[r.va] = now + cool_ms;
        }
    }
    const std::uint64_t done = device->context->completed_retire_ticket();
    alignas(64) static std::uint8_t pool[DeviceState::kWindowPage];  // under m.mutex
    LARGE_INTEGER q0{}, q1{}, f{};
    QueryPerformanceFrequency(&f);
    std::erase_if(m.pending, [&](const DeviceState::TitleWindow::GuardReturn& r) {
        if (r.ticket > done) return false;
        const std::size_t off = std::size_t(r.slot) * std::size_t(page);
        QueryPerformanceCounter(&q0);
        // PROJECTL6_VRAM_MIRROR_SKIP_RO: GPU read-only all along (the generation unchanged since before its class was
        // read): the copy still equals the shadow, nothing to read or merge.
        const bool ro = r.slot < m.slots && m.slot_ro_gen[r.slot] != ~std::uint64_t(0) &&
                        pl6::heap_track::g_prot_gen &&
                        pl6::heap_track::g_prot_gen->load(std::memory_order_acquire) == m.slot_ro_gen[r.slot];
        if (ro)
            ++m.cc.merge_skipped;
        else
            pl6::heap_track::wc_read(pool, m.mapped + off, std::size_t(page));
        if (!ro && std::memcmp(pool, m.shadow + off, std::size_t(page))) {
            long long conflicts = 0;
            const long long merged = guard_merge_after(reinterpret_cast<std::uint32_t*>(r.va),
                                                       reinterpret_cast<const std::uint32_t*>(m.shadow + off),
                                                       reinterpret_cast<const std::uint32_t*>(pool), page / 4, &conflicts);
            ++m.cc.merges;
            if (merged < 0) {
                ++m.cc.merge_lost;
            } else {
                m.cc.merge_dwords += std::uint64_t(merged);
            }
            m.cc.merge_conflicts += std::uint64_t(conflicts);
        }
        QueryPerformanceCounter(&q1);
        m.cc.merge_ms += double(q1.QuadPart - q0.QuadPart) * 1000.0 / double(f.QuadPart ? f.QuadPart : 1);
        if (r.slot < m.slots && m.slot_va[r.slot] == r.va && m.slot_kind[r.slot]) {
            m.slot_va[r.slot] = 0;
            m.slot_kind[r.slot] = 0;
            m.slot_ro_gen[r.slot] = ~std::uint64_t(0);
            m.slot_free_at[r.slot] = g_vram_presents.load(std::memory_order_relaxed) + 2;
        }
        // PROJECTL6_VRAM_MIRROR_REFRESH_RW: merged, so the title holds every GPU write: queued again (front).
        if (const auto a = again.find(r.va); a != again.end()) {
            if (std::none_of(m.queued.begin(), m.queued.end(), [&](const auto& q) { return q.first == r.va; })) {
                m.queued.insert(m.queued.begin(), {r.va, a->second});
                ++m.cc.requeued;
            }
            again.erase(a);
        }
        return true;
    });
    // Trackers with nothing guarded and nothing waiting go (their registry places are few).
    std::erase_if(m.guards, [&](const RoMirror::Guard& g) {
        if (g.live) return false;
        for (const auto& r : m.pending)
            if (r.va >= g.lo && r.va < g.hi) return false;
        for (const auto& [p, c] : m.queued)  // still wanted (not churned every sync)
            if (p >= g.lo && p < g.hi) return false;
        delete g.track;
        return true;
    });
}

// PROJECTL6_VRAM_MIRROR_RO_READABLE: before this sync's submission, when the GPU-protection generation moved, every block
// left readable is judged again (the generation first, then the class, as at the install): still GPU read-only, it
// stays readable under the new generation; else PAGE_NOACCESS. Between the record change and this sync no
// submission ran, so the GPU has not written it. A block given back here reaches the next returns pass.
// g_ro_mirror.mutex held.
void compute_tighten() {
    RoMirror& m = g_ro_mirror;
    if (!pl6::heap_track::g_ro_readable) return;
    constexpr std::uint64_t page = DeviceState::kWindowPage;
    const std::uint64_t gen = rt::xmem::gpu_access_gen.load(std::memory_order_acquire);
    if (gen == m.tight_gen) return;
    std::vector<std::pair<std::uintptr_t, std::uint64_t>> blocks;
    for (const RoMirror::Guard& g : m.guards) {
        blocks.clear();
        g.track->readable_blocks(blocks);
        for (const auto& [va, seen] : blocks) {
            if (seen == gen) continue;
            const bool ro = rt::xmem::gpu_write_hook && rt::xmem::gpu_write_hook(va, std::size_t(page)) == 0;
            if (!g.track->tighten_block(va, seen, gen, ro)) continue;
            if (ro) {
                ++m.cc.ro_kept;
                if (const auto it = m.cby_va.find(va); it != m.cby_va.end() && it->second.slot < m.slots &&
                                                       m.slot_ro_gen[it->second.slot] == seen)
                    m.slot_ro_gen[it->second.slot] = gen;
            } else {
                ++m.cc.ro_tightened;
            }
        }
    }
    m.tight_gen = gen;
}

// PROJECTL6_VRAM_MIRROR_VERIFY=N: N guarded pages a sync (round robin): the entry still points at the copy, the import that
// owns the page still exists, nothing changed the title behind the guard (title == shadow), the page is still
// PAGE_NOACCESS. A failed check gives the page back (cause verify) and is counted; the first 16 are logged.
void compute_verify(DeviceState* device, unsigned n) {
    RoMirror& m = g_ro_mirror;
    if (!n || m.cby_va.empty()) return;
    constexpr std::uint64_t page = DeviceState::kWindowPage;
    std::vector<std::uint64_t> vas;
    vas.reserve(m.cby_va.size());
    for (const auto& [va, l] : m.cby_va) vas.push_back(va);
    std::sort(vas.begin(), vas.end());
    static unsigned shown = 0;
    for (unsigned k = 0; k < n && k < vas.size(); ++k) {
        const std::uint64_t va = vas[std::size_t(m.verify_next++ % vas.size())];
        const std::uint32_t s = m.cby_va[va].slot;
        ++m.cc.verified;
        const char* bad = nullptr;
        pl6::heap_track::Tracker* track = nullptr;
        {
            std::lock_guard wl(device->title_window.mutex);
            DeviceState::TitleWindow& w = device->title_window;
            const std::size_t i = std::size_t((va - w.base) / page);
            const auto g = w.ro_guard.find(std::uint32_t(i));
            const std::uint32_t id = w.published.empty() ? (i < w.owner.size() ? w.owner[i] : 0) : w.published[i];
            if (g == w.ro_guard.end()) continue;  // given back meanwhile (the next returns pass counts it)
            track = g->second.track;
            if (g->second.slot != s || w.entries[i] != m.pool_address + std::uint64_t(s) * page - va) {
                ++m.cc.bad_entries;
                bad = "its window entry no longer points at its copy";
            } else if (!id || !w.imports.count(id)) {
                ++m.cc.stale_imports;
                bad = "the import that owns the page is gone";
            }
            if (bad) device->ro_guard_drop_locked(i, pl6::heap_track::Tracker::kCauseVerify);
        }
        if (!bad && track) {
            const long long d = track->verify_block(std::uintptr_t(va));
            if (d == -2) {
                ++m.cc.unguarded;
                bad = "the page is no longer PAGE_NOACCESS (remapped behind the guard)";
            } else if (d > 0) {
                ++m.cc.behind_guard;
                bad = "the title changed behind the guard";
            }
            if (bad) {
                std::lock_guard wl(device->title_window.mutex);
                DeviceState::TitleWindow& w = device->title_window;
                device->ro_guard_drop_locked(std::size_t((va - w.base) / page),
                                             pl6::heap_track::Tracker::kCauseVerify);
            }
        }
        if (bad && shown < 16) {
            ++shown;
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_MIRROR_VERIFY: page 0x%llx (slot %u): %s; given back\n",
                         static_cast<unsigned long long>(va), s, bad);
        }
    }
}

// PROJECTL6_VRAM_MIRROR_COVERED: a record-time use of a buffer resource's VkBuffer (VulkanContext::guard_use: a copy, a
// vertex, index or indirect buffer, a clear; buffer_at narrows it to the bytes used) reaches the resource's own
// import, not the window: the guarded pages under it go back first (and wait for the GPU with
// PROJECTL6_VRAM_MIRROR_EXACT_RETURN). The buffer's views are not rebuilt: they never see the VRAM copy, so the page is
// mirrored only while no such use comes (then a 30 s cooldown). Takes title_window.mutex (after the context's
// resource lock: the order untracked_buffer_at already has).
void guard_buffer_use(std::uint64_t va, std::uint64_t bytes) {
    DeviceState* device = DeviceState::console.load();
    if (!device) return;
    std::lock_guard wl(device->title_window.mutex);
    device->ro_guard_drop_range_locked(va, va + bytes);
}

// Installs queued candidates: free slots (ascending, so neighbouring pages get neighbouring slots), guard, redirect.
// Only while every submitted ticket is complete (PROJECTL6_VRAM_MIRROR_BUSY=1: always). When the pool is short, live pages
// no census named in the last two give way first (evicted: back to their import, the slot after its ticket).
// g_ro_mirror.mutex held.
void compute_install(DeviceState* device) {
    RoMirror& m = g_ro_mirror;
    if (m.queued.empty()) return;
    constexpr std::uint64_t page = DeviceState::kWindowPage;
    static const bool busy_ok = pl6_env_one("PROJECTL6_VRAM_MIRROR_BUSY");
    if (!busy_ok && device->context->completed_retire_ticket() < device->context->submitted_retire_ticket()) {
        ++m.cc.busy_syncs;
        return;
    }
    static const unsigned per_sync = std::max(1u, compute_env("PROJECTL6_VRAM_MIRROR_INSTALL_PAGES", 512));
    static const bool skip_ro = pl6_env_one("PROJECTL6_VRAM_MIRROR_SKIP_RO");
    // PROJECTL6_VRAM_MIRROR_COVERED: the hook before the first guard, the range widened as pages are guarded (before the
    // page's entry changes, so a VkBuffer use recorded from then on sees it).
    static const bool covered_ok = pl6_env_one("PROJECTL6_VRAM_MIRROR_COVERED");
    if (covered_ok || as_device_local()) device->context->set_guard_use_hook(&guard_buffer_use);
    const std::uint64_t now_p = g_vram_presents.load(std::memory_order_relaxed);
    const ULONGLONG now = GetTickCount64();
    std::vector<std::uint32_t> free_slots;
    for (std::uint32_t s = 0; s < m.slots; ++s)
        if (!m.slot_va[s] && m.slot_free_at[s] <= now_p) free_slots.push_back(s);
    std::size_t want = 0;
    for (const auto& [p, c] : m.queued) want += !m.cby_va.count(p);
    // PROJECTL6_VRAM_MIRROR_EVICT_SCORE=1 (default off; needs PROJECTL6_VRAM_MIRROR_RANK and PROJECTL6_GPU_TIMES for scores): when
    // the pool is short, after the pages no census named for two censuses, a live page still named but with a low
    // score gives its slot to a queued page whose score is at least 1.5 times its own (and > 0). A page is not
    // displaced so in the census it was installed in, nor the next one (no ping-pong between two near scores). The
    // slot frees when its return merges (a later sync); the queued pages it was freed for stay queued till then.
    static const bool evict_score = pl6_env_one("PROJECTL6_VRAM_MIRROR_EVICT_SCORE");
    std::size_t held_for_evicted = 0;
    if (want > free_slots.size()) {
        const auto score_of = [&](std::uint64_t va) {
            const auto it = m.page_score.find(va);
            return it == m.page_score.end() ? 0.0f : it->second;
        };
        std::vector<std::uint64_t> old;
        std::vector<std::pair<float, std::uint64_t>> low;  // (score, VA): named live pages, lowest first
        for (const auto& [va, l] : m.cby_va) {
            if (l.named + 2 <= m.census_seq) old.push_back(va);
            else if (evict_score && l.since + 2 <= m.census_seq) low.push_back({score_of(va), va});
        }
        std::sort(old.begin(), old.end());
        const std::size_t short_by = want - free_slots.size();
        std::vector<std::uint64_t> drop;
        for (std::size_t k = 0; k < old.size() && k < short_by; ++k) drop.push_back(old[k]);
        std::size_t score_evicted = 0;
        if (evict_score && drop.size() < short_by && !low.empty()) {
            // The queued pages that find no slot, best first (queued is in rank order): they are the ones past the
            // free slots and the stale pages' slots.
            std::vector<float> wanting;
            std::size_t seen = 0;
            for (const auto& [p, c] : m.queued) {
                if (m.cby_va.count(p)) continue;
                if (seen++ < free_slots.size() + drop.size()) continue;
                wanting.push_back(score_of(p));
            }
            std::sort(wanting.begin(), wanting.end(), std::greater<float>());
            std::sort(low.begin(), low.end());
            for (std::size_t k = 0; k < wanting.size() && k < low.size() && drop.size() < short_by; ++k) {
                if (!(wanting[k] > 0.0f) || wanting[k] < 1.5f * low[k].first) break;
                drop.push_back(low[k].second);
                ++score_evicted;
            }
        }
        if (!drop.empty()) {
            std::lock_guard wl(device->title_window.mutex);
            DeviceState::TitleWindow& w = device->title_window;
            for (const std::uint64_t va : drop) {
                device->ro_guard_drop_locked(std::size_t((va - w.base) / page),
                                             pl6::heap_track::Tracker::kCauseEvict);
                ++m.cc.evicted;
            }
        }
        m.cc.evicted_score += score_evicted;
        held_for_evicted = evict_score ? drop.size() : 0;
    }
    std::reverse(free_slots.begin(), free_slots.end());  // pop_back takes the lowest
    // Guard trackers first, outside the window lock (init registers the range with xmem, whose lock comes before
    // the window's); a page whose earlier return still waits for its merge is not guarded again yet.
    std::unordered_set<std::uint64_t> waiting;
    for (const auto& r : m.pending) waiting.insert(r.va);
    for (const auto& [p, c] : m.queued)
        if (!m.cby_va.count(p) && !waiting.count(p)) (void)guard_for(p);
    const auto covering = [&](std::uint64_t p) -> pl6::heap_track::Tracker* {
        for (const RoMirror::Guard& g : m.guards)
            if (p >= g.lo && p < g.hi) return g.track;
        return nullptr;
    };
    std::vector<std::pair<std::uint64_t, std::uint8_t>> rest;
    unsigned done = 0;
    std::size_t k = 0;
    while (k < m.queued.size()) {
        // Batches of 16 pages under the window lock (a guard copies 64 KiB of title memory each).
        std::lock_guard wl(device->title_window.mutex);
        DeviceState::TitleWindow& w = device->title_window;
        for (unsigned b = 0; b < 16 && k < m.queued.size(); ++b, ++k) {
            const auto [p, cls] = m.queued[k];
            if (m.cby_va.count(p) || waiting.count(p)) continue;
            if (done >= per_sync) {
                rest.push_back(m.queued[k]);
                continue;
            }
            if (const auto c = m.cooldown.find(p); c != m.cooldown.end()) {
                if (now < c->second) {
                    ++m.cc.cooldown_skips;
                    continue;
                }
                m.cooldown.erase(c);
            }
            if (free_slots.empty()) {
                ++m.cc.refused_slot;
                if (held_for_evicted) {  // PROJECTL6_VRAM_MIRROR_EVICT_SCORE: it takes an evicted page's slot when it frees
                    --held_for_evicted;
                    rest.push_back(m.queued[k]);
                }
                continue;
            }
            const std::size_t i = std::size_t((p - w.base) / page);
            const std::uint32_t id = w.published.empty() ? (i < w.owner.size() ? w.owner[i] : 0) : w.published[i];
            const auto imp = id ? w.imports.find(id) : w.imports.end();
            // Live: owned and published by an import whose entry the page holds now (no other redirect).
            if (p < w.base || p - w.base >= w.size || i >= w.owner.size() || !w.owner[i] || imp == w.imports.end() ||
                w.entries[i] != imp->second.device - imp->second.lo || w.ro_slot.count(std::uint32_t(i)) ||
                w.ro_guard.count(std::uint32_t(i))) {
                ++m.cc.refused_live;
                continue;
            }
            pl6::heap_track::Tracker* t = covering(p);
            if (!t) {
                ++m.cc.refused_tracker;
                continue;
            }
            const std::uint32_t s = free_slots.back();
            std::uint8_t* pool = m.mapped + std::size_t(s) * std::size_t(page);
            std::uint8_t* shadow = m.shadow + std::size_t(s) * std::size_t(page);
            // PROJECTL6_VRAM_MIRROR_SKIP_RO: the generation first, then the class (a change between them shows at the resolve).
            const std::uint64_t prot_gen = rt::xmem::gpu_access_gen.load(std::memory_order_acquire);
            const bool gpu_ro = skip_ro && rt::xmem::gpu_write_hook &&
                                rt::xmem::gpu_write_hook(std::uintptr_t(p), std::size_t(page)) == 0;
            if (!t->guard_block(std::uintptr_t(p), pool, shadow, gpu_ro, prot_gen)) {
                ++m.cc.refused_guard;  // aliased, not read-write in one region, being remapped
                continue;
            }
            free_slots.pop_back();
            m.slot_ro_gen[s] = gpu_ro ? prot_gen : ~std::uint64_t(0);
            w.ro_guard_lo = std::min(w.ro_guard_lo, p);
            w.ro_guard_hi = std::max(w.ro_guard_hi, p);
            if (covered_ok || as_device_local())
                device->context->set_guard_use_range(w.ro_guard_lo, w.ro_guard_hi + page);
            w.entries[i] = m.pool_address + std::uint64_t(s) * page - p;
            w.ro_guard[std::uint32_t(i)] = {s, t};
            m.slot_va[s] = p;
            m.slot_kind[s] = 1;
            m.cby_va[p] = {s, cls, m.census_seq, m.census_seq};
            for (RoMirror::Guard& g : m.guards)
                if (p >= g.lo && p < g.hi) ++g.live;
            ++m.cc.installs;
            m.cc.install_bytes += page;
            ++done;
        }
    }
    m.queued.swap(rest);
}

// The 10 s line.
void compute_log(DeviceState* device) {
    RoMirror& m = g_ro_mirror;
    const ULONGLONG t = GetTickCount64();
    if (t - m.compute_last_log < 10000) return;
    m.compute_last_log = t;
    constexpr double mib = double(DeviceState::kWindowPage) / 1048576.0;
    std::uint64_t by_cls[3] = {};
    for (const auto& [va, l] : m.cby_va) ++by_cls[l.cls < 3 ? l.cls : 2];
    const RoMirror::ComputeCounters& c = m.cc;
    RoMirror::ComputeCounters& b = m.cc_last;
    const auto& g = pl6::heap_track::g_counters;
    static std::uint64_t ticks_before = 0, bytes_before = 0, ext_before = 0, lost_before = 0, spur_before = 0, kread_before = 0, skip_before = 0;
    const std::uint64_t ticks = g.guard_ticks.load(std::memory_order_relaxed),
                        bytes = g.guard_bytes.load(std::memory_order_relaxed),
                        ext = g.guard_external.load(std::memory_order_relaxed),
                        lost = g.guard_lost.load(std::memory_order_relaxed),
                        spur = g.guard_spurious.load(std::memory_order_relaxed),
                        kread = g.guard_kernel_reads.load(std::memory_order_relaxed),
                        skip = g.guard_skipped.load(std::memory_order_relaxed);
    const double ms = double(ticks - ticks_before) * 1000.0 / double(pl6::heap_track::qpc_frequency());
    // PROJECTL6_VRAM_MIRROR_EXACT_RETURN
    DeviceState::GuardDrain& gd = DeviceState::guard_drain_stats();
    static std::uint64_t drains_before = 0, dto_before = 0, didle_before = 0, dticks_before = 0;
    const std::uint64_t drains = gd.drains.load(std::memory_order_relaxed), dto = gd.timeouts.load(std::memory_order_relaxed),
                        didle = gd.idle.load(std::memory_order_relaxed), dticks = gd.ticks.load(std::memory_order_relaxed);
    const double drain_ms = double(dticks - dticks_before) * 1000.0 / double(pl6::heap_track::qpc_frequency());
    std::uint64_t ret[10];
    for (int k = 0; k < 10; ++k) ret[k] = c.returns[k] - b.returns[k];
    using T = pl6::heap_track::Tracker;
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_MIRROR_COMPUTE: %zu pages = %.1f MiB in VRAM (GPU-writable %llu, no "
                 "protection record %llu, GPU read-only %llu) in %zu guard trackers, %zu returns waiting, %zu queued; "
                 "last 10 s: installs %llu (%.1f MiB uploaded), syncs that waited for an idle GPU %llu, refused: not "
                 "live %llu / no tracker %llu / not guardable %llu / no slot %llu, cooldown %llu, evicted %llu (%llu by score); returns: "
                 "cpu %llu kernel %llu import %llu external %llu alias %llu drop %llu evict %llu verify %llu; readback "
                 "%.1f MiB in %.1f ms (%llu dwords kept from behind the guard, %llu not writable); faults found already given "
                 "back %llu (run again), kernel reads that resolved first %llu, resolves without a read (GPU read-only) %llu; "
                 "merges after the GPU "
                 "%llu (%llu dwords, %llu conflicts, %llu not writable, %.1f ms, %llu skipped: GPU read-only); verify %llu checked: bad entries %llu, "
                 "stale imports %llu, changed behind the guard %llu, unguarded by a remap %llu; returns that waited for the "
                 "GPU %llu (%.1f ms, %llu timed out, %llu found it idle); refreshed in place %llu (%llu CPU-hot: "
                 "returned, %llu not guardable); read-only blocks left readable, judged again: kept %llu, made "
                 "no-access %llu; given back by the CPU and queued again (PROJECTL6_VRAM_MIRROR_REFRESH_RW) %llu\n",
                 m.cby_va.size(), double(m.cby_va.size()) * mib, static_cast<unsigned long long>(by_cls[1]),
                 static_cast<unsigned long long>(by_cls[2]), static_cast<unsigned long long>(by_cls[0]),
                 m.guards.size(), m.pending.size(), m.queued.size(),
                 static_cast<unsigned long long>(c.installs - b.installs), double(c.install_bytes - b.install_bytes) / 1048576.0,
                 static_cast<unsigned long long>(c.busy_syncs - b.busy_syncs),
                 static_cast<unsigned long long>(c.refused_live - b.refused_live),
                 static_cast<unsigned long long>(c.refused_tracker - b.refused_tracker),
                 static_cast<unsigned long long>(c.refused_guard - b.refused_guard),
                 static_cast<unsigned long long>(c.refused_slot - b.refused_slot),
                 static_cast<unsigned long long>(c.cooldown_skips - b.cooldown_skips),
                 static_cast<unsigned long long>(c.evicted - b.evicted),
                 static_cast<unsigned long long>(c.evicted_score - b.evicted_score),
                 static_cast<unsigned long long>(ret[T::kCauseCpu]), static_cast<unsigned long long>(ret[T::kCauseKernel]),
                 static_cast<unsigned long long>(ret[T::kCauseForeign]),
                 static_cast<unsigned long long>(ret[T::kCauseExternal]),
                 static_cast<unsigned long long>(ret[T::kCauseAlias]), static_cast<unsigned long long>(ret[T::kCauseDrop]),
                 static_cast<unsigned long long>(ret[T::kCauseEvict]), static_cast<unsigned long long>(ret[T::kCauseVerify]),
                 double(bytes - bytes_before) / 1048576.0, ms, static_cast<unsigned long long>(ext - ext_before),
                 static_cast<unsigned long long>(lost - lost_before),
                 static_cast<unsigned long long>(spur - spur_before), static_cast<unsigned long long>(kread - kread_before),
                 static_cast<unsigned long long>(skip - skip_before),
                 static_cast<unsigned long long>(c.merges - b.merges),
                 static_cast<unsigned long long>(c.merge_dwords - b.merge_dwords),
                 static_cast<unsigned long long>(c.merge_conflicts - b.merge_conflicts),
                 static_cast<unsigned long long>(c.merge_lost - b.merge_lost), c.merge_ms - b.merge_ms,
                 static_cast<unsigned long long>(c.merge_skipped - b.merge_skipped),
                 static_cast<unsigned long long>(c.verified - b.verified),
                 static_cast<unsigned long long>(c.bad_entries - b.bad_entries),
                 static_cast<unsigned long long>(c.stale_imports - b.stale_imports),
                 static_cast<unsigned long long>(c.behind_guard - b.behind_guard),
                 static_cast<unsigned long long>(c.unguarded - b.unguarded),
                 static_cast<unsigned long long>(drains - drains_before), drain_ms,
                 static_cast<unsigned long long>(dto - dto_before), static_cast<unsigned long long>(didle - didle_before),
                 static_cast<unsigned long long>(c.refreshes - b.refreshes),
                 static_cast<unsigned long long>(c.refresh_hot - b.refresh_hot),
                 static_cast<unsigned long long>(c.refresh_failed - b.refresh_failed),
                 static_cast<unsigned long long>(c.ro_kept - b.ro_kept),
                 static_cast<unsigned long long>(c.ro_tightened - b.ro_tightened),
                 static_cast<unsigned long long>(c.requeued - b.requeued));
    drains_before = drains;
    dto_before = dto;
    didle_before = didle;
    dticks_before = dticks;
    b = c;
    ticks_before = ticks;
    bytes_before = bytes;
    ext_before = ext;
    lost_before = lost;
    spur_before = spur;
    kread_before = kread;
    skip_before = skip;
    (void)device;
}

// Every ExecuteCommandLists (vram_ro_mirror_sync), before the title's command buffers.
void vram_compute_sync() {
    DeviceState* device = DeviceState::console.load();
    if (!device || !device->title_window.size) return;
    RoMirror& m = g_ro_mirror;
    if (vram_ro_mirror_on()) {  // phase 1's write trackers would overlap the guards: one or the other
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_MIRROR_COMPUTE: off, PROJECTL6_VRAM_RO_MIRROR / PROJECTL6_VRAM_MIRROR_PAGES "
                         "is on (they cannot run together)\n");
        return;
    }
    std::lock_guard lock(m.mutex);
    if (!ro_mirror_setup(device)) return;
    compute_returns(device);
    compute_tighten();
    static const unsigned verify = compute_env("PROJECTL6_VRAM_MIRROR_VERIFY", 0);
    compute_verify(device, verify);
    if (verify) compute_returns(device);  // what the checks gave back
    compute_install(device);
    compute_log(device);
}

// At a census report: the compute candidates (page VA, protection class: 0 GPU read-only, 1 GPU-writable, 2 none)
// replace the queue; live pages among them are stamped as named.
void vram_compute_queue(DeviceState* device, std::vector<std::pair<std::uint64_t, std::uint8_t>> candidates,
                        std::unordered_map<std::uint64_t, float> scores) {
    RoMirror& m = g_ro_mirror;
    std::lock_guard lock(m.mutex);
    if (!ro_mirror_setup(device)) return;
    ++m.census_seq;
    m.page_score.swap(scores);
    for (const auto& [p, c] : candidates)
        if (const auto it = m.cby_va.find(p); it != m.cby_va.end()) it->second.named = m.census_seq;
    m.queued.swap(candidates);
}

