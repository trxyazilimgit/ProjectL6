// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 29110-30063):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: placed descriptor heap sync, table drift, draw records.
// Preceded by: d3d12/vk/console_bridge_c.inc.
// ---- Placed heap mirror sync (PROJECTL6_HEAP_SYNC_DIRTY / PROJECTL6_HEAP_SYNC_WAIT) and PROJECTL6_TABLE_DRIFT --------------------
// The GPU reads a title-placed heap from its arena mirror, which the sync below refreshes at every ExecuteCommandLists
// of every queue (the Xbox queue proxy's before-execute hook). The title writes the heap for later frames while
// earlier submissions have not run yet (they wait behind pipeline builds, or the GPU runs behind): on the console
// the GPU reads the live bytes at its own time, and its frame pacing (WaitFrameEventX, which returns at once here)
// keeps the GPU within `latency` frames of the title, so the title never rewrites what queued work still reads. A
// full copy at each ExecuteCommandLists hands that queued work the newer bytes (U2: non-descriptor data in a slot a
// root table names, re-packed to a 7-17 GiB V# base).
//
// Lock order: g_heap_sync_mutex (outer, held for one whole sync) -> g_drift_mutex -> g_placed_heaps_mutex (leaf).
// PROJECTL6_HEAP_SYNC_TRACK: g_placed_heaps_mutex -> heap_track::g_lock (a leaf but for xmem's lock -> g_lock).
// g_heap_inflight_mutex is a leaf of its own. The GPU waits hold only g_heap_sync_mutex: recording threads (which
// take g_drift_mutex and g_placed_heaps_mutex) are never blocked by them, and nothing a submission needs to finish
// takes g_heap_sync_mutex (only the before-execute hook does).
namespace {

// PROJECTL6_HEAP_SYNC_WAIT_FRAMES (below, with PROJECTL6_FRAME_LATENCY's present ring).
bool heap_wait_frame_target(std::uint64_t& ticket);

std::mutex g_heap_sync_mutex;
std::mutex g_heap_inflight_mutex;
std::condition_variable g_heap_inflight_cv;
int g_heap_inflight = 0;                         // ExecuteCommandLists past their sync that have not returned
std::atomic<std::uint64_t> g_heap_sync_gen{0};   // syncs so far

unsigned pl6_env_unsigned(const char* name, unsigned fallback) {
    char v[16] = {};
    if (!pl6_env::GetA(name, v, sizeof v)) return fallback;
    char* end = nullptr;
    const unsigned long n = std::strtoul(v, &end, 10);
    return end == v ? fallback : unsigned(n);
}

bool pl6_heap_sync_wait() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_HEAP_SYNC_WAIT", v, sizeof v) && v[0] == '0');
    }();
    return on;
}

bool pl6_table_drift() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_TABLE_DRIFT", v, sizeof v) && v[0] == '0');
    }();
    return on;
}

struct HeapSyncStats {
    std::uint64_t syncs = 0, changed = 0, pages = 0, waits = 0, timeouts = 0, lag_sum = 0, lag_max = 0;
    std::uint64_t inflight_waits = 0;
    // PROJECTL6_HEAP_SYNC_WAIT_FRAMES: waits bounded by the present `latency` back, those of them that found it done, and
    // waits for every submission (the mode off, or no frame latency known yet).
    std::uint64_t frame_waits = 0, frame_free = 0, full_waits = 0;
    double wait_ms = 0, wait_max_ms = 0, compare_ms = 0;
    // PROJECTL6_HEAP_SYNC_TRACK: pages compared because the tracking flagged them, pages compared by the rolling backstop
    // and what it found changed (missed by the tracking), PROJECTL6_HEAP_SYNC_VERIFY's misses and its pages changed after
    // the collect (flagged for the next sync: not misses), the tracker's own time.
    std::uint64_t flagged = 0, backstop = 0, backstop_hits = 0, verify_missed = 0, verify_late = 0, verify_syncs = 0;
    double track_ms = 0;
    // The parts of the syncs (PROJECTL6_HEAP_SYNC_TRACK line): the tracker's wait for its lock and its time holding it, the
    // VirtualProtect calls it made and those it left for a later sync (PROJECTL6_HEAP_SYNC_TRACK_ARM_BUDGET); the longest
    // sync and the syncs over PROJECTL6_HEAP_SYNC_SLOW_MS.
    double track_lock_wait_ms = 0, track_locked_ms = 0, sync_max_ms = 0;
    std::uint64_t track_protects = 0, track_deferred = 0, slow_syncs = 0;
    ULONGLONG last = 0;
};
HeapSyncStats g_heap_stats;  // under g_heap_sync_mutex

// One sync's parts for the slow-sync line (under g_heap_sync_mutex; reset at each sync).
struct HeapSyncParts {
    double track_wait_ms = 0, track_locked_ms = 0, track_ms = 0, page_compare_ms = 0;
    std::uint64_t flagged = 0, compared = 0, protects = 0, deferred = 0, rearmed_blocks = 0, untracked_blocks = 0;
};
HeapSyncParts g_heap_parts;

double qpc_ms(std::int64_t ticks) {
    return double(ticks) * 1000.0 / double(pl6::heap_track::qpc_frequency());
}

// ---- PROJECTL6_TABLE_DRIFT ---------------------------------------------------------------------------------------------
// Only the 16-byte table slots the watched shaders load are kept and compared (U2's listings): tables are packed in
// a ring, so the bytes past a table's end are the next draw's table, written after this one was recorded.
constexpr std::size_t kDriftEntries = 512, kDriftTables = 4, kDriftSlots = 10, kDriftPerSync = 16;
struct DriftSpec {
    std::uint8_t word;  // user-data word (D3D SGPR index) holding the table's arena VA; 0xff: any table word
    std::uint16_t offsets[kDriftSlots];
    std::uint8_t count;
};
// Families: 0 lib_ms_11105 / 11513 (native s17 = D3D s9 +0x20..+0xc0, s16 = D3D s8 +0x600..+0xb20); 1 lib_vs_12927
// / 12926 (s14 = D3D s9); 2 lib_cs_02138 (s4); 3 any other watched pipeline: the first four slots of every table.
constexpr DriftSpec kDriftSpecs[4][2] = {
    {{9, {0x20, 0x40, 0x60, 0x80, 0xc0}, 5}, {8, {0x600, 0x920, 0xac0, 0xb20}, 4}},
    {{9, {0x40, 0x60, 0x80, 0xa0, 0xc0, 0xe0, 0x140, 0x160}, 8}, {0, {}, 0}},
    {{4, {0x20, 0x2c0, 0x480}, 3}, {0, {}, 0}},
    {{0xff, {0x00, 0x10, 0x20, 0x30}, 4}, {0, {}, 0}},
};
struct DriftEntry {
    int state = 0;  // 0 free, 1 recorded, 2 submitted
    bool reported = false, compute = false, after_done = false;
    const void* list = nullptr;
    std::uintptr_t pipeline = 0;
    std::uint64_t seq = 0, gen_record = 0, gen_submit = 0, ticket_before = 0, ticket_after = 0;
    std::uint32_t tables = 0;
    std::uint32_t table_va[kDriftTables] = {};
    std::uint8_t table_word[kDriftTables] = {};
    std::uint8_t slots[kDriftTables] = {};
    std::uint16_t offset[kDriftTables][kDriftSlots] = {};
    std::uint8_t data[kDriftTables][kDriftSlots][16];
};
std::mutex g_drift_mutex;
DriftEntry g_drift[kDriftEntries];  // static storage: no allocation per draw
std::uint64_t g_drift_seq = 0, g_drift_recorded = 0, g_drift_certain = 0, g_drift_open_changed = 0,
              g_drift_after_wait = 0, g_drift_retired = 0;
std::atomic<std::uint64_t> g_drift_budget_gen{0};
std::atomic<unsigned> g_drift_budget{0};

// Watched pipelines, by id: 0 unknown, 1 no, 2 + family (kDriftSpecs). Open addressing, never removed (ids of
// released pipelines stay; a reused id keeps its first answer, which is fine for a diagnostic). Full: not watched.
constexpr std::size_t kDriftWatchSlots = 8192;
std::atomic<std::uintptr_t> g_drift_watch_key[kDriftWatchSlots];
std::atomic<std::uint8_t> g_drift_watch_val[kDriftWatchSlots];

// The family of a watched pipeline, or -1.
int drift_watched(std::uintptr_t pipeline) {
    if (!pipeline) return -1;
    const auto answer = [](std::size_t slot) {
        std::uint8_t v;
        while ((v = g_drift_watch_val[slot].load(std::memory_order_acquire)) == 0) std::this_thread::yield();
        return v >= 2 ? int(v) - 2 : -1;
    };
    std::size_t i = std::size_t((pipeline >> 4) * 0x9E3779B97F4A7C15ull) % kDriftWatchSlots;
    for (std::size_t probe = 0; probe < 64; ++probe, i = (i + 1) % kDriftWatchSlots) {
        const std::uintptr_t k = g_drift_watch_key[i].load(std::memory_order_acquire);
        if (k == pipeline) return answer(i);
        if (k) continue;
        std::uintptr_t expected = 0;
        if (!g_drift_watch_key[i].compare_exchange_strong(expected, pipeline, std::memory_order_acq_rel)) {
            if (expected != pipeline) continue;
            return answer(i);
        }
        // First sight of this pipeline (an allocation per pipeline, not per draw).
        static const std::string watch = [] {
            char v[512] = {};
            const DWORD n = pl6_env::GetA("PROJECTL6_TABLE_DRIFT_WATCH", v, sizeof v);
            return std::string(n && n < sizeof v ? v
                                                 : "lib_ms_11105,lib_ms_11513,lib_vs_12927,lib_vs_12926,lib_cs_02138");
        }();
        const std::string info = console_pipeline_info(pipeline);
        bool yes = false;
        for (std::size_t from = 0; from < watch.size();) {
            std::size_t to = watch.find(',', from);
            if (to == std::string::npos) to = watch.size();
            if (to > from && info.find(watch.substr(from, to - from)) != std::string::npos) yes = true;
            from = to + 1;
        }
        int family = 3;
        if (info.find("lib_ms_11105") != std::string::npos || info.find("lib_ms_11513") != std::string::npos) family = 0;
        else if (info.find("lib_vs_12927") != std::string::npos || info.find("lib_vs_12926") != std::string::npos)
            family = 1;
        else if (info.find("lib_cs_02138") != std::string::npos) family = 2;
        g_drift_watch_val[i].store(yes ? std::uint8_t(2 + family) : std::uint8_t(1), std::memory_order_release);
        return yes ? family : -1;
    }
    return -1;
}

const PlacedHeap* heap_of(std::uint64_t arena_va, const DeviceState& d) {  // g_placed_heaps_mutex held
    if (!d.arena.mapped || arena_va >= d.arena.size) return nullptr;
    const std::uint8_t* at = d.arena.mapped + arena_va;
    for (const PlacedHeap& h : g_placed_heaps)
        if (at >= h.arena && at < h.arena + h.bytes) return &h;
    return nullptr;
}

std::string drift_words(const std::uint8_t* p) {
    std::uint32_t w[4];
    std::memcpy(w, p, sizeof w);
    char buf[48];
    std::snprintf(buf, sizeof buf, "%08x %08x %08x %08x", w[0], w[1], w[2], w[3]);
    return buf;
}

// Called at each sync before anything is copied (g_drift_mutex and g_placed_heaps_mutex held): the submitted records
// whose slots the title has rewritten since they were recorded. `completed` / `submitted`: the retire tickets now.
// Returns how many records certainly not run yet are about to see other bytes.
std::uint64_t drift_check(std::uint64_t gen, std::uint64_t completed, std::uint64_t submitted, bool will_wait) {
    std::uint64_t certain_now = 0;
    DeviceState* d = DeviceState::console.load();
    if (!d || !d->arena.mapped) return 0;
    for (DriftEntry& e : g_drift) {
        if (e.state != 2) continue;
        // Run once its ExecuteCommandLists has returned (after_done) and the retire ticket then has completed (a held
        // batch takes its ticket later: such a record may retire early, which only hides a drift).
        if ((e.after_done && completed >= e.ticket_after) || gen > e.gen_submit + 4096) {
            e.state = 0;  // run (or too old to tell)
            ++g_drift_retired;
            continue;
        }
        if (e.reported) continue;
        const bool not_run = completed <= e.ticket_before;
        for (std::uint32_t t = 0; t < e.tables; ++t) {
            const PlacedHeap* h = heap_of(e.table_va[t], *d);
            if (!h) continue;
            const std::size_t off = std::size_t(d->arena.mapped + e.table_va[t] - h->arena);
            const std::uint8_t* mirror_base = h->shadow ? h->shadow + off : nullptr;  // no WC reads in full-copy mode
            std::uint32_t s = 0;
            for (; s < e.slots[t]; ++s) {
                const std::size_t at = e.offset[t][s];
                if (off + at + 16 > h->bytes) continue;
                if (std::memcmp(e.data[t][s], h->cpu + off + at, 16) ||
                    (mirror_base && std::memcmp(e.data[t][s], mirror_base + at, 16)))
                    break;
            }
            if (s == e.slots[t]) continue;
            const std::size_t at = e.offset[t][s];
            const std::uint8_t* title = h->cpu + off;
            const std::uint8_t* mirror = mirror_base;
            e.reported = true;
            if (not_run) {
                ++g_drift_certain;
                ++certain_now;
            } else {
                ++g_drift_open_changed;
            }
            const std::uint64_t n = not_run ? g_drift_certain : g_drift_open_changed;
            if (n <= 32 || std::has_single_bit(n)) {
                const bool already = mirror && std::memcmp(e.data[t][s], mirror + at, 16) != 0;
                std::fprintf(stderr,
                             "[rt] d3d12: PROJECTL6_TABLE_DRIFT: %s %s #%llu (list %p) table s%u 0x%x +0x%zx (heap slot %llu): "
                             "%s at record, title now %s, mirror %s%s; recorded %llu syncs ago, submitted %llu syncs "
                             "ago; retire ticket before its submission %llu, after %llu, completed now %llu of %llu "
                             "submitted: %s%s (%llu certain, %llu uncertain so far)\n",
                             console_pipeline_info(e.pipeline).c_str(), e.compute ? "dispatch" : "draw",
                             static_cast<unsigned long long>(e.seq), e.list, unsigned(e.table_word[t]),
                             e.table_va[t], at,
                             static_cast<unsigned long long>((off + at) / kDescriptorSize),
                             drift_words(e.data[t][s]).c_str(), drift_words(title + at).c_str(),
                             mirror ? drift_words(mirror + at).c_str() : "(not kept: PROJECTL6_HEAP_SYNC_DIRTY=0)",
                             already ? " (the GPU already sees other bytes)" : "",
                             static_cast<unsigned long long>(gen - e.gen_record),
                             static_cast<unsigned long long>(gen - e.gen_submit),
                             static_cast<unsigned long long>(e.ticket_before),
                             static_cast<unsigned long long>(e.ticket_after),
                             static_cast<unsigned long long>(completed), static_cast<unsigned long long>(submitted),
                             not_run ? "CERTAINLY NOT RUN YET" : "maybe run already",
                             not_run ? (will_wait ? "; PROJECTL6_HEAP_SYNC_WAIT holds the copy back until it has run"
                                                  : "; the copy below hands it the new bytes")
                                     : "",
                             static_cast<unsigned long long>(g_drift_certain),
                             static_cast<unsigned long long>(g_drift_open_changed));
            }
            break;
        }
    }
    return certain_now;
}

// PROJECTL6_HEAP_SYNC_VERIFY (default 0; =1 with PROJECTL6_HEAP_SYNC_TRACK on): every sync also compares every page, as without
// the tracking, logs each changed page the tracking did not flag (must be none) and copies it all the same, so the
// mirror gets exactly what it gets without the tracking. Costs today's full compare.
bool pl6_heap_sync_verify() {
    static const bool on = [] {
        char v[4] = {};
        return pl6_env::GetA("PROJECTL6_HEAP_SYNC_VERIFY", v, sizeof v) && v[0] == '1';
    }();
    return on;
}

// A tracked heap's page work (g_heap_sync_mutex and g_placed_heaps_mutex held): the pages the tracker flagged are
// compared; PROJECTL6_HEAP_SYNC_TRACK_BACKSTOP (default 32; 0 none) more pages of the heap in turn at every sync (a full
// round every ~300 syncs of the 38 MiB heap) catch writes the tracking cannot see (GPU or kernel writes into the
// title's pages), counted and logged; PROJECTL6_HEAP_SYNC_VERIFY compares the rest.
void collect_tracked(const PlacedHeap& h, std::vector<std::uint32_t>& dirty) {
    constexpr std::size_t kPage = 4096;
    static const unsigned backstop = pl6_env_unsigned("PROJECTL6_HEAP_SYNC_TRACK_BACKSTOP", 32);
    static const bool verify = pl6_heap_sync_verify();
    // PROJECTL6_HEAP_SYNC_TRACK_ARM_BUDGET (default 256; 0: no bound, as before): VirtualProtect calls to arm per sync.
    static const unsigned arm_budget = pl6_env_unsigned("PROJECTL6_HEAP_SYNC_TRACK_ARM_BUDGET", 256);
    static std::vector<std::uint32_t> flagged;  // under g_heap_sync_mutex; capacity kept
    HeapSyncStats& st = g_heap_stats;
    HeapSyncParts& part = g_heap_parts;
    const std::size_t pages = (h.bytes + kPage - 1) / kPage;
    const auto differs = [&](std::size_t k) {
        const std::size_t off = k * kPage;
        ++part.compared;
        return std::memcmp(h.cpu + off, h.shadow + off, std::min(kPage, h.bytes - off)) != 0;
    };
    LARGE_INTEGER t0{}, t1{}, t2{};
    QueryPerformanceCounter(&t0);
    flagged.clear();
    const pl6::heap_track::Tracker::Collected got = h.track->collect(flagged, arm_budget);
    QueryPerformanceCounter(&t1);
    const double track_ms = qpc_ms(t1.QuadPart - t0.QuadPart);
    st.track_ms += track_ms;
    st.track_lock_wait_ms += qpc_ms(got.lock_wait_ticks);
    st.track_locked_ms += qpc_ms(got.locked_ticks);
    st.track_protects += got.protects;
    st.track_deferred += got.deferred;
    part.track_ms += track_ms;
    part.track_wait_ms += qpc_ms(got.lock_wait_ticks);
    part.track_locked_ms += qpc_ms(got.locked_ticks);
    part.protects += got.protects;
    part.deferred += got.deferred;
    part.rearmed_blocks += got.rearmed_blocks;
    part.untracked_blocks += got.untracked_blocks;
    part.flagged += flagged.size();
    st.flagged += flagged.size();
    for (const std::uint32_t k : flagged)
        if (differs(k)) dirty.push_back(k);
    const auto listed = [&](std::size_t k) { return std::binary_search(flagged.begin(), flagged.end(), std::uint32_t(k)); };
    bool unsorted = false;
    if (backstop && !verify) {
        std::size_t& at = h.track->backstop_cursor;
        for (unsigned i = 0; i < backstop && i < pages; ++i, ++at) {
            const std::size_t k = at % pages;
            if (listed(k)) continue;
            ++st.backstop;
            if (!differs(k)) continue;
            // Changed without a flag: a write the protection did not see (or one after the collect, flagged now).
            if (h.track->flagged_now(std::uint32_t(k))) continue;  // the next sync takes it; copying it now is harmless
            dirty.push_back(std::uint32_t(k));
            unsorted = true;
            const std::uint64_t n = ++st.backstop_hits;
            static std::atomic<unsigned> logged{0};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 32 || std::has_single_bit(n))
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_HEAP_SYNC_TRACK backstop: page +0x%zx (%p) of heap %p + %zu KiB changed "
                             "without a CPU write fault (block %s); a GPU or kernel write? (#%llu in this period)\n",
                             k * kPage, static_cast<const void*>(h.cpu + k * kPage), static_cast<const void*>(h.cpu),
                             h.bytes / 1024, h.track->block_state_text(std::uintptr_t(h.cpu + k * kPage)),
                             static_cast<unsigned long long>(n));
        }
        at %= pages;
    }
    if (verify) {
        ++st.verify_syncs;
        for (std::size_t k = 0; k < pages; ++k) {
            if (listed(k) || !differs(k)) continue;
            dirty.push_back(std::uint32_t(k));
            unsorted = true;
            if (h.track->flagged_now(std::uint32_t(k))) {
                ++st.verify_late;  // written after the collect: flagged for the next sync
                continue;
            }
            const std::uint64_t n = ++st.verify_missed;
            static std::atomic<unsigned> logged{0};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 64 || std::has_single_bit(n))
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_HEAP_SYNC_VERIFY: MISSED page +0x%zx (%p) of heap %p + %zu KiB: changed "
                             "since the last sync and not flagged by the tracking (block %s; #%llu in this period)\n",
                             k * kPage, static_cast<const void*>(h.cpu + k * kPage), static_cast<const void*>(h.cpu),
                             h.bytes / 1024, h.track->block_state_text(std::uintptr_t(h.cpu + k * kPage)),
                             static_cast<unsigned long long>(n));
        }
    }
    if (unsorted) std::sort(dirty.begin(), dirty.end());  // the copy loop walks them in order
    QueryPerformanceCounter(&t2);
    part.page_compare_ms += qpc_ms(t2.QuadPart - t1.QuadPart);
}

// One sync's page work for one heap (g_placed_heaps_mutex held). `dirty` collects the changed page indices (its
// capacity is kept from call to call: no allocation once warm). Returns false when the heap has no shadow.
bool collect_dirty(const PlacedHeap& h, std::vector<std::uint32_t>& dirty) {
    if (!h.shadow) return false;
    if (h.track) {
        collect_tracked(h, dirty);
        return true;
    }
    constexpr std::size_t kPage = 4096;
    for (std::size_t off = 0, page = 0; off < h.bytes; off += kPage, ++page) {
        const std::size_t n = std::min(kPage, h.bytes - off);
        if (std::memcmp(h.cpu + off, h.shadow + off, n)) dirty.push_back(std::uint32_t(page));
    }
    return true;
}

// ---- PROJECTL6_DRAW_RECORD ---------------------------------------------------------------------------------------------
// A record-time fingerprint of every draw and dispatch (console_table_drift_record), lock-free: recording threads
// never take g_placed_heaps_mutex for it (a sync holds that lock for milliseconds while it compares pages). The
// placed heaps' ranges come from a snapshot each sync refreshes (g_rec_heaps); a heap released since is read under SEH.
std::atomic<std::uint64_t> g_heap_give_ups{0};  // PROJECTL6_HEAP_SYNC_WAIT give-ups so far (the mirror may then move early)
constexpr std::size_t kRecTables = 4, kRecSlots = 8, kRecHeaps = 4;
struct RecHeap {
    std::atomic<std::uint64_t> lo{0}, bytes{0};  // arena offset and size
    std::atomic<const std::uint8_t*> cpu{nullptr};
};
RecHeap g_rec_heaps[kRecHeaps];
struct DrawRec {
    std::atomic<std::uint32_t> id{0};  // 0: free or being written
    std::uintptr_t pipeline = 0;
    std::uint64_t ticket = 0, give_ups = 0, gen = 0;
    bool compute = false, mesh = false;
    std::uint8_t tables = 0;
    std::uint8_t word[kRecTables] = {};
    std::uint8_t slots[kRecTables] = {};
    std::uint32_t table_va[kRecTables] = {};
    std::uint32_t hashed[kRecTables] = {};
    std::uint64_t hash[kRecTables] = {};
    std::uint16_t offset[kRecTables][kRecSlots] = {};
    std::uint8_t data[kRecTables][kRecSlots][16];
};
std::atomic<std::uint64_t> g_rec_next{0};
DrawRec* g_rec = nullptr;  // PROJECTL6_DRAW_RECORD_RING entries (a power of two), made once
std::size_t g_rec_size = 0;

bool pl6_draw_record_on() {
    static const bool on = [] {
        char v[4] = {};
        if (pl6_env::GetA("PROJECTL6_DRAW_RECORD", v, sizeof v) && v[0] == '0') return false;
        std::size_t n = 1;
        const unsigned want = std::clamp(pl6_env_unsigned("PROJECTL6_DRAW_RECORD_RING", 32768), 256u, 1u << 20);
        while (n < want) n <<= 1;
        g_rec = new (std::nothrow) DrawRec[n];
        if (!g_rec) return false;
        g_rec_size = n;
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_DRAW_RECORD: every draw and dispatch keeps a record-time fingerprint of its "
                     "root tables (%zu entries, %.1f MiB; hash of the first %u bytes of each)\n", n,
                     double(n * sizeof(DrawRec)) / 1048576.0, pl6_env_unsigned("PROJECTL6_DRAW_RECORD_BYTES", 2048));
        return true;
    }();
    return on;
}

std::uint64_t rec_hash_plain(const std::uint8_t* p, std::size_t n) {
    std::uint64_t h = 0x9E3779B97F4A7C15ull ^ n;
    for (std::size_t i = 0; i + 8 <= n; i += 8) {
        std::uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 0xff51afd7ed558ccdull;
        h ^= h >> 32;
    }
    return h;
}
// SEH helpers (no C++ objects in them): a heap released since the snapshot faults instead of crashing.
bool rec_hash(const std::uint8_t* p, std::size_t n, std::uint64_t* out) {
    __try {
        *out = rec_hash_plain(p, n);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}
bool rec_copy(void* dst, const void* src, std::size_t n) {
    __try {
        std::memcpy(dst, src, n);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

// The snapshot of the placed heaps (g_placed_heaps_mutex held), at each sync.
void rec_heaps_refresh(const DeviceState* d) {
    std::size_t i = 0;
    if (d && d->arena.mapped)
        for (const PlacedHeap& h : g_placed_heaps) {
            if (i == kRecHeaps) break;
            g_rec_heaps[i].cpu.store(nullptr, std::memory_order_release);
            g_rec_heaps[i].lo.store(std::uint64_t(h.arena - d->arena.mapped), std::memory_order_relaxed);
            g_rec_heaps[i].bytes.store(h.bytes, std::memory_order_relaxed);
            g_rec_heaps[i].cpu.store(h.cpu, std::memory_order_release);
            ++i;
        }
    for (; i < kRecHeaps; ++i) g_rec_heaps[i].cpu.store(nullptr, std::memory_order_release);
}

// The 16-byte slots kept for a table: what U2's listings show the shaders of that kind load.
std::uint8_t rec_offsets(bool mesh, bool compute, std::uint32_t word, std::uint16_t out[kRecSlots]) {
    static constexpr std::uint16_t ms9[kRecSlots] = {0x20, 0x40, 0x60, 0x80, 0xc0, 0x00, 0x10, 0x30};
    static constexpr std::uint16_t ms8[kRecSlots] = {0x600, 0x920, 0xac0, 0xb20, 0x00, 0x10, 0x20, 0x30};
    static constexpr std::uint16_t vs9[kRecSlots] = {0x40, 0x60, 0x80, 0xa0, 0xc0, 0xe0, 0x140, 0x160};
    static constexpr std::uint16_t first[kRecSlots] = {0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70};
    const std::uint16_t* src = mesh && word == 9 ? ms9 : mesh && word == 8 ? ms8 : !mesh && !compute && word == 9 ? vs9 : first;
    std::memcpy(out, src, sizeof(std::uint16_t) * kRecSlots);
    return std::uint8_t(kRecSlots);
}

std::uint32_t draw_record(std::uintptr_t pipeline, const std::uint32_t* user_data, bool compute, bool mesh) {
    if (!pl6_draw_record_on()) return 0;
    static const std::size_t hash_bytes = std::clamp<std::size_t>(pl6_env_unsigned("PROJECTL6_DRAW_RECORD_BYTES", 2048), 16, 65536) & ~std::size_t(7);
    const std::uint64_t n = g_rec_next.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::uint32_t id = std::uint32_t(n) ? std::uint32_t(n) : 1u;
    DrawRec& e = g_rec[id & (g_rec_size - 1)];
    e.id.store(0, std::memory_order_release);
    e.tables = 0;
    // Graphics: the D3D s8..s15 tables first (the mesh and vertex tables), then the rest.
    static constexpr std::uint8_t gfx_order[32] = {8,  9,  10, 11, 12, 13, 14, 15, 0,  1,  2,  3,  4,  5,  6,  7,
                                                   16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
    for (std::uint32_t i = 0; i < 32 && e.tables < kRecTables; ++i) {
        const std::uint32_t k = compute ? i : gfx_order[i];
        const std::uint32_t va = user_data[k];
        if (!va) continue;
        bool dup = false;
        for (std::uint32_t t = 0; t < e.tables; ++t) dup |= e.table_va[t] == va;
        if (dup) continue;
        for (const RecHeap& h : g_rec_heaps) {
            const std::uint8_t* cpu = h.cpu.load(std::memory_order_acquire);
            if (!cpu) break;
            const std::uint64_t lo = h.lo.load(std::memory_order_relaxed), bytes = h.bytes.load(std::memory_order_relaxed);
            if (va < lo || va - lo >= bytes) continue;
            const std::size_t off = std::size_t(va - lo);
            const std::uint32_t t = e.tables;
            const std::size_t span = std::min<std::size_t>(hash_bytes, std::size_t(bytes) - off) & ~std::size_t(7);
            if (!rec_hash(cpu + off, span, &e.hash[t])) break;
            e.table_va[t] = va;
            e.word[t] = std::uint8_t(k);
            e.hashed[t] = std::uint32_t(span);
            std::uint16_t offsets[kRecSlots];
            const std::uint8_t count = rec_offsets(mesh, compute, k, offsets);
            std::uint8_t kept = 0;
            for (std::uint8_t s = 0; s < count; ++s) {
                if (off + offsets[s] + 16 > bytes) continue;
                if (!rec_copy(e.data[t][kept], cpu + off + offsets[s], 16)) break;
                e.offset[t][kept++] = offsets[s];
            }
            e.slots[t] = kept;
            e.tables = std::uint8_t(t + 1);
            break;
        }
    }
    DeviceState* d = DeviceState::console.load();
    pl6::VulkanContext* context = d && d->context ? d->context.get() : nullptr;
    e.pipeline = pipeline;
    e.compute = compute;
    e.mesh = mesh;
    e.ticket = context ? context->submitted_retire_ticket() : 0;
    e.give_ups = g_heap_give_ups.load(std::memory_order_relaxed);
    e.gen = g_heap_sync_gen.load(std::memory_order_relaxed);
    e.id.store(id, std::memory_order_release);
    return id;
}

// An RDNA2 buffer V# (dword 3: dst_sel 0..11, format 12..18, index_stride 21..22, add_tid 23, resource_level 24,
// oob_select 28..29, type 30..31; 0 is a buffer).
std::string vsharp_text(const std::uint8_t* p) {
    std::uint32_t w[4];
    std::memcpy(w, p, sizeof w);
    const std::uint64_t base = std::uint64_t(w[0]) | (std::uint64_t(w[1] & 0xffffu) << 32);
    const unsigned stride = (w[1] >> 16) & 0x3fffu, format = (w[3] >> 12) & 0x7fu, type = w[3] >> 30;
    const bool level = (w[3] >> 24) & 1u;
    const bool vsharp = type == 0 && level && format != 0;
    char buf[200];
    std::snprintf(buf, sizeof buf, "%08x %08x %08x %08x = base 0x%llx stride %u records %u format %u type %u%s", w[0],
                  w[1], w[2], w[3], static_cast<unsigned long long>(base), stride, w[2], format, type,
                  vsharp ? "" : (w[0] | w[1] | w[2] | w[3]) ? " (NOT a valid buffer V#)" : " (null)");
    return buf;
}

}  // namespace

void sync_placed_descriptor_heaps() {
    vram_ro_mirror_sync();  // PROJECTL6_VRAM_RO_MIRROR: CPU writes to the VRAM copies of GPU-read-only pages
    static const bool dirty_mode = pl6_heap_sync_dirty();
    static const bool wait_mode = pl6_heap_sync_wait();
    // The wait gives up after stall_ms with no retire ticket completed or submitted (a GPU that keeps finishing work,
    // or a queue that keeps submitting while a pipeline build holds the rest, is waited for), or max_ms in all (0: no
    // such bound). Run 178 gave up twice at the old fixed 2000 ms with 14..18 tickets outstanding.
    static const unsigned max_ms = pl6_env_unsigned("PROJECTL6_HEAP_SYNC_WAIT_MAX_MS", 0);
    static const unsigned stall_ms = std::max(1u, pl6_env_unsigned("PROJECTL6_HEAP_SYNC_WAIT_STALL_MS", 15000));
    static const bool drift_mode = pl6_table_drift();
    static const unsigned stats_s = pl6_env_unsigned("PROJECTL6_HEAP_SYNC_STATS", 10);
    static std::once_flag said;
    std::call_once(said, [] {
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_HEAP_SYNC: dirty pages %s, wait %s (gives up after %u ms without GPU "
                     "progress, %u ms in all; 0 = no bound), PROJECTL6_TABLE_DRIFT %s, PROJECTL6_DRAW_RECORD %s; stats every %u s\n",
                     dirty_mode ? "on" : "off (full copy)", wait_mode && dirty_mode ? "on" : "off", stall_ms, max_ms,
                     drift_mode ? "on" : "off", pl6_draw_record_on() ? "on" : "off", stats_s);
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_HEAP_SYNC_TRACK: %s (heaps of at least PROJECTL6_HEAP_SYNC_TRACK_MIN_KB; "
                     "PROJECTL6_HEAP_SYNC_TRACK_BACKSTOP %u pages per sync; PROJECTL6_HEAP_SYNC_TRACK_ARM_BUDGET %u protect calls "
                     "per sync, 0 = no bound), PROJECTL6_HEAP_SYNC_VERIFY %s; slow-sync line over PROJECTL6_HEAP_SYNC_SLOW_MS %u\n",
                     pl6_heap_sync_track() ? "on: changed pages found by write protection" : "off: every page compared",
                     pl6_env_unsigned("PROJECTL6_HEAP_SYNC_TRACK_BACKSTOP", 32),
                     pl6_env_unsigned("PROJECTL6_HEAP_SYNC_TRACK_ARM_BUDGET", 256),
                     pl6_heap_sync_verify() ? "on (every page compared as well; misses logged)" : "off",
                     pl6_env_unsigned("PROJECTL6_HEAP_SYNC_SLOW_MS", 50));
    });
    const auto pl6_t0 = std::chrono::steady_clock::now();  // PROJECTL6_FRAME_TIMES
    std::uint64_t pl6_wait_ns = 0;
    // The slow-sync line's clock (PROJECTL6_HEAP_SYNC_SLOW_MS): QPC at each step.
    LARGE_INTEGER s0{}, s1{}, s2{}, h0{}, h1{}, s3{}, s4{};
    QueryPerformanceCounter(&s0);
    std::lock_guard sync(g_heap_sync_mutex);
    QueryPerformanceCounter(&s1);
    g_heap_parts = HeapSyncParts{};
    const std::uint64_t gen = g_heap_sync_gen.fetch_add(1, std::memory_order_acq_rel) + 1;
    DeviceState* console = DeviceState::console.load();
    pl6::VulkanContext* context = console && console->context ? console->context.get() : nullptr;
    const bool lost = !context || context->is_device_lost();
    // The tickets are read before any of our locks: completed_retire_ticket takes submit_mutex_.
    std::uint64_t submitted = context ? context->submitted_retire_ticket() : 0;
    std::uint64_t completed = context && !lost ? context->completed_retire_ticket() : submitted;
    QueryPerformanceCounter(&s2);
    HeapSyncStats& st = g_heap_stats;
    ++st.syncs;
    const std::uint64_t lag = submitted > completed ? submitted - completed : 0;
    st.lag_sum += lag;
    st.lag_max = std::max(st.lag_max, lag);
    // Per placed heap (8 at most get dirty-page syncs, the rest the full copy), under g_heap_sync_mutex: the changed
    // 4 KiB pages and the heap's title bytes they belong to. The vectors keep their capacity (no allocation once warm).
    static std::vector<std::uint32_t> dirty[8];
    static const std::uint8_t* dirty_cpu[8];
    for (const std::uint8_t*& p : dirty_cpu) p = nullptr;
    bool any_dirty = false, full_copy_done = false;
    std::uint64_t drift_now = 0;  // PROJECTL6_TABLE_DRIFT records certainly not run whose slots this sync changes
    LARGE_INTEGER c0{}, c1{};
    QueryPerformanceCounter(&c0);
    {
        std::unique_lock drift_lock(g_drift_mutex, std::defer_lock);
        if (drift_mode) drift_lock.lock();
        std::lock_guard lock(g_placed_heaps_mutex);
        QueryPerformanceCounter(&h0);
        rec_heaps_refresh(console);  // PROJECTL6_DRAW_RECORD's lock-free view of the heaps
        if (drift_mode) drift_now = drift_check(gen, completed, submitted, wait_mode && dirty_mode && !lost);
        QueryPerformanceCounter(&h1);
        for (std::size_t i = 0; i < g_placed_heaps.size(); ++i) {
            const PlacedHeap& h = g_placed_heaps[i];
            if (dirty_mode && i < std::size(dirty)) {
                dirty[i].clear();
                if (collect_dirty(h, dirty[i])) {
                    dirty_cpu[i] = h.cpu;
                    any_dirty |= !dirty[i].empty();
                    continue;
                }
            }
            std::memcpy(h.arena, h.cpu, h.bytes);  // PROJECTL6_HEAP_SYNC_DIRTY=0, no shadow, or a ninth heap
            full_copy_done = true;
        }
    }
    QueryPerformanceCounter(&c1);
    // PROJECTL6_HEAP_SYNC_WAIT: a changed page waits until no earlier submission can read the mirror any more.
    if (any_dirty && wait_mode && !lost) {
        using sclock = std::chrono::steady_clock;
        const auto start = sclock::now();
        const auto hard = max_ms ? start + std::chrono::milliseconds(max_ms) : sclock::time_point::max();
        // Progress: the completed or submitted retire ticket moved (the ExecuteCommandLists in progress count down
        // through the cv). The stall clock restarts at each.
        auto progress_at = start;
        std::uint64_t seen_done = completed, seen_sub = submitted;
        const auto progressed = [&] {
            const std::uint64_t done = context->completed_retire_ticket(), sub = context->submitted_retire_ticket();
            if (done != seen_done || sub != seen_sub) {
                seen_done = done;
                seen_sub = sub;
                progress_at = sclock::now();
            }
            return sclock::now() < std::min(hard, progress_at + std::chrono::milliseconds(stall_ms));
        };
        bool ok = true;
        int others = 0;
        // PROJECTL6_HEAP_SYNC_WAIT_FRAMES: the console's bound instead of an empty queue (heap_wait_frame_target).
        std::uint64_t frame_target = 0;
        const bool by_frame = heap_wait_frame_target(frame_target);
        if (by_frame) {
            ++st.frame_waits;
            if (context->completed_retire_ticket() >= frame_target) ++st.frame_free;
        } else {
            ++st.full_waits;
        }
        if (!by_frame) {
            std::unique_lock lock(g_heap_inflight_mutex);
            if (g_heap_inflight) ++st.inflight_waits;
            while (g_heap_inflight) {
                const int before = g_heap_inflight;
                g_heap_inflight_cv.wait_for(lock, std::chrono::milliseconds(50));
                if (g_heap_inflight != before) progress_at = sclock::now();
                lock.unlock();
                const bool go_on = progressed();  // takes submit_mutex_: not under g_heap_inflight_mutex
                lock.lock();
                if (!go_on && g_heap_inflight) {
                    ok = false;
                    break;
                }
            }
            others = g_heap_inflight;
        }
        submitted = by_frame ? frame_target : context->submitted_retire_ticket();
        while (ok && !context->wait_retire_ticket_for(submitted, 50'000'000ull))  // 50 ms steps
            ok = progressed();
        const double ms = std::chrono::duration<double, std::milli>(sclock::now() - start).count();
        pl6_wait_ns = pl6::frame_times::ns_between(start, sclock::now());  // PROJECTL6_FRAME_TIMES
        pl6::frame_times::add(pl6::frame_times::kHeapWait, pl6_wait_ns);
        if (ok && drift_now && !by_frame) {
            std::lock_guard lock(g_drift_mutex);
            g_drift_after_wait += drift_now;  // their submissions ran before the changed pages reached the mirror
        }
        ++st.waits;
        st.wait_ms += ms;
        st.wait_max_ms = std::max(st.wait_max_ms, ms);
        if (!ok) {
            ++st.timeouts;
            g_heap_give_ups.fetch_add(1, std::memory_order_relaxed);
            const std::uint64_t done = context->completed_retire_ticket();
            if (st.timeouts <= 16 || std::has_single_bit(st.timeouts))
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_HEAP_SYNC_WAIT: gave up after %.0f ms (#%llu), %.0f ms of it "
                             "without GPU progress: %d ExecuteCommandLists still between their heap sync and their "
                             "return, retire ticket %llu of %llu done (%llu completed during the wait); the changed "
                             "pages go to the mirror now, earlier work may read them (PROJECTL6_HEAP_SYNC_WAIT_STALL_MS=%u, "
                             "PROJECTL6_HEAP_SYNC_WAIT_MAX_MS=%u)\n", ms, static_cast<unsigned long long>(st.timeouts),
                             std::chrono::duration<double, std::milli>(sclock::now() - progress_at).count(), others,
                             static_cast<unsigned long long>(done), static_cast<unsigned long long>(submitted),
                             static_cast<unsigned long long>(done > completed ? done - completed : 0), stall_ms,
                             max_ms);
        } else if (ms >= 1000.0) {
            static std::atomic<unsigned> long_waits{0};
            const unsigned k = long_waits.fetch_add(1, std::memory_order_relaxed) + 1;
            if (k <= 16 || std::has_single_bit(k))
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_HEAP_SYNC_WAIT: a wait of %.0f ms ended with the GPU done (#%u "
                             "over 1 s; the old fixed bound of 2000 ms would have given up at 2000)\n", ms, k);
        }
    }
    QueryPerformanceCounter(&s3);
    LARGE_INTEGER s3l = s3;
    std::uint64_t copied = 0;
    if (any_dirty) {
        ++st.changed;
        std::lock_guard lock(g_placed_heaps_mutex);
        QueryPerformanceCounter(&s3l);
        constexpr std::size_t kPage = 4096;
        alignas(64) static std::uint8_t page_buf[kPage];  // under g_heap_sync_mutex
        for (const PlacedHeap& h : g_placed_heaps) {
            if (!h.shadow) continue;
            // The heaps by their title bytes: one made or released during the wait shifts the indices. A heap phase 1
            // did not see is compared now.
            std::size_t i = 0;
            while (i < std::size(dirty) && dirty_cpu[i] != h.cpu) ++i;
            if (i == std::size(dirty)) {
                for (i = 0; i < std::size(dirty) && dirty_cpu[i]; ++i) {}
                if (i == std::size(dirty)) {
                    std::memcpy(h.arena, h.cpu, h.bytes);  // no list left: the full copy
                    continue;
                }
                dirty[i].clear();
                collect_dirty(h, dirty[i]);
            }
            for (const std::uint32_t page : dirty[i]) {
                const std::size_t off = std::size_t(page) * kPage;
                if (off >= h.bytes) break;
                const std::size_t n = std::min(kPage, h.bytes - off);
                // One read of the title's page: the shadow and the mirror get the same bytes even while the title
                // writes it (a page it changes again is dirty again at the next sync).
                std::memcpy(page_buf, h.cpu + off, n);
                std::memcpy(h.shadow + off, page_buf, n);
                std::memcpy(h.arena + off, page_buf, n);
                ++st.pages;
                ++copied;
            }
        }
    }
    (void)full_copy_done;
    QueryPerformanceCounter(&s4);
    // PROJECTL6_FRAME_TIMES: compare + copy (and the lock), the GPU wait counted on its own.
    {
        const std::uint64_t all = pl6::frame_times::ns_between(pl6_t0, std::chrono::steady_clock::now());
        pl6::frame_times::add(pl6::frame_times::kHeapCopy, all - (std::min)(pl6_wait_ns, all));
    }
    if (rt::d3d12_xs::after_execute_hook_set()) {  // else nothing would count it down
        std::lock_guard lock(g_heap_inflight_mutex);
        ++g_heap_inflight;  // until placed_heaps_after_execute: this submission has taken its bytes
    }
    LARGE_INTEGER f{};
    QueryPerformanceFrequency(&f);
    st.compare_ms += double(c1.QuadPart - c0.QuadPart) * 1000.0 / double(f.QuadPart);
    // PROJECTL6_HEAP_SYNC_SLOW_MS (default 50; 0: no line): a sync that took longer, with its parts.
    {
        static const unsigned slow_ms = pl6_env_unsigned("PROJECTL6_HEAP_SYNC_SLOW_MS", 50);
        const double total = qpc_ms(s4.QuadPart - s0.QuadPart);
        st.sync_max_ms = std::max(st.sync_max_ms, total);
        if (slow_ms && total >= double(slow_ms)) {
            const std::uint64_t n = ++st.slow_syncs;
            static std::atomic<unsigned> logged{0};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 64 || std::has_single_bit(n)) {
                const HeapSyncParts& p = g_heap_parts;
                const double in_heaps = qpc_ms(c1.QuadPart - h1.QuadPart);  // collect + compares of every heap
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_HEAP_SYNC slow sync: %.1f ms | sync_lock_ms %.1f | tickets_ms %.1f "
                             "| heaps_lock_ms %.1f | drift_ms %.1f | track_lock_wait_ms %.1f | track_locked_ms %.1f | "
                             "track_ms %.1f | page_compare_ms %.1f | other_heaps_ms %.1f | gpu_wait_ms %.1f | "
                             "copy_lock_ms %.1f | copy_ms %.1f | flagged %llu | compared %llu | copied %llu | "
                             "protect_calls %llu | deferred_arms %llu | rearmed_blocks %llu | untracked_blocks %llu "
                             "(#%llu in this period)\n",
                             total, qpc_ms(s1.QuadPart - s0.QuadPart), qpc_ms(s2.QuadPart - s1.QuadPart),
                             qpc_ms(h0.QuadPart - c0.QuadPart), qpc_ms(h1.QuadPart - h0.QuadPart), p.track_wait_ms,
                             p.track_locked_ms, p.track_ms, p.page_compare_ms,
                             std::max(0.0, in_heaps - p.track_ms - p.page_compare_ms),
                             double(pl6_wait_ns) / 1e6, qpc_ms(s3l.QuadPart - s3.QuadPart),
                             qpc_ms(s4.QuadPart - s3l.QuadPart), static_cast<unsigned long long>(p.flagged),
                             static_cast<unsigned long long>(p.compared), static_cast<unsigned long long>(copied),
                             static_cast<unsigned long long>(p.protects), static_cast<unsigned long long>(p.deferred),
                             static_cast<unsigned long long>(p.rearmed_blocks),
                             static_cast<unsigned long long>(p.untracked_blocks), static_cast<unsigned long long>(n));
            }
        }
    }
    const ULONGLONG now = GetTickCount64();
    if (!st.last) st.last = now;
    if (stats_s && now - st.last >= ULONGLONG(stats_s) * 1000) {
        std::uint64_t recorded = 0, certain = 0, uncertain = 0, retired = 0, after_wait = 0;
        if (drift_mode) {
            std::lock_guard lock(g_drift_mutex);
            recorded = g_drift_recorded;
            certain = g_drift_certain;
            uncertain = g_drift_open_changed;
            retired = g_drift_retired;
            after_wait = g_drift_after_wait;
        }
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_HEAP_SYNC over %.1f s: %llu syncs, %llu with changed pages, %llu pages "
                     "(%.1f MiB) written to the mirror, compare+copy %.1f ms in all; %llu GPU waits (%llu also for "
                     "ExecuteCommandLists in progress) %.0f ms in all, longest %.0f ms, %llu gave up; GPU behind by "
                     "%.1f retire tickets on average, %llu at most | PROJECTL6_TABLE_DRIFT: %llu records, %llu certain drifts "
                     "(%llu of them held back by the wait), %llu uncertain, %llu retired | PROJECTL6_HEAP_SYNC_WAIT_FRAMES: "
                     "%llu waits for the present `latency` back (%llu of them already done), %llu full drains\n",
                     double(now - st.last) / 1000.0, static_cast<unsigned long long>(st.syncs),
                     static_cast<unsigned long long>(st.changed), static_cast<unsigned long long>(st.pages),
                     double(st.pages) * 4096.0 / 1048576.0, st.compare_ms, static_cast<unsigned long long>(st.waits),
                     static_cast<unsigned long long>(st.inflight_waits), st.wait_ms, st.wait_max_ms,
                     static_cast<unsigned long long>(st.timeouts),
                     st.syncs ? double(st.lag_sum) / double(st.syncs) : 0.0, static_cast<unsigned long long>(st.lag_max),
                     static_cast<unsigned long long>(recorded), static_cast<unsigned long long>(certain),
                     static_cast<unsigned long long>(after_wait), static_cast<unsigned long long>(uncertain),
                     static_cast<unsigned long long>(retired), static_cast<unsigned long long>(st.frame_waits),
                     static_cast<unsigned long long>(st.frame_free), static_cast<unsigned long long>(st.full_waits));
        if (pl6_heap_sync_track()) {
            // The tracker's counters since the last line (they are totals).
            namespace ht = pl6::heap_track;
            static std::uint64_t last[11] = {};
            const std::uint64_t now_c[11] = {ht::g_counters.faults.load(), ht::g_counters.spurious.load(),
                                             ht::g_counters.protects.load(), ht::g_counters.protect_fails.load(),
                                             ht::g_counters.remaps.load(), ht::g_counters.external.load(),
                                             ht::g_counters.aliased.load(), ht::g_counters.kernel_calls.load(),
                                             ht::g_counters.kernel_avoided.load(), ht::g_counters.kernel_blocks.load(),
                                             ht::g_counters.noaccess.load()};
            std::uint64_t d[11];
            for (int k = 0; k < 11; ++k) {
                d[k] = now_c[k] - last[k];
                last[k] = now_c[k];
            }
            const double per = double(st.syncs ? st.syncs : 1);
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_HEAP_SYNC_TRACK over %.1f s: syncs %llu | flagged_pages_per_sync %.1f | "
                         "changed_pages_per_sync %.1f | write_faults %llu | faults_per_sync %.1f | spurious %llu | "
                         "protect_calls %llu | protect_fails %llu | remapped_blocks %llu | external_writes %llu | "
                         "aliased_blocks %llu | track_ms_per_sync %.3f | compare_ms_per_sync %.3f | backstop_pages %llu | "
                         "backstop_missed %llu | verify_syncs %llu | verify_missed %llu | verify_late %llu | "
                         "track_lock_wait_ms_per_sync %.3f | track_locked_ms_per_sync %.3f | arm_protects %llu | "
                         "deferred_arms %llu | sync_max_ms %.1f | slow_syncs %llu | kernel_write_calls %llu | "
                         "kernel_writes_into_armed_avoided %llu | kernel_untracked_blocks %llu | noaccess_results %llu\n",
                         double(now - st.last) / 1000.0, static_cast<unsigned long long>(st.syncs),
                         double(st.flagged) / per, double(st.pages) / per, static_cast<unsigned long long>(d[0]),
                         double(d[0]) / per, static_cast<unsigned long long>(d[1]), static_cast<unsigned long long>(d[2]),
                         static_cast<unsigned long long>(d[3]), static_cast<unsigned long long>(d[4]),
                         static_cast<unsigned long long>(d[5]), static_cast<unsigned long long>(d[6]),
                         st.track_ms / per, st.compare_ms / per, static_cast<unsigned long long>(st.backstop),
                         static_cast<unsigned long long>(st.backstop_hits), static_cast<unsigned long long>(st.verify_syncs),
                         static_cast<unsigned long long>(st.verify_missed), static_cast<unsigned long long>(st.verify_late),
                         st.track_lock_wait_ms / per, st.track_locked_ms / per,
                         static_cast<unsigned long long>(st.track_protects),
                         static_cast<unsigned long long>(st.track_deferred), st.sync_max_ms,
                         static_cast<unsigned long long>(st.slow_syncs), static_cast<unsigned long long>(d[7]),
                         static_cast<unsigned long long>(d[8]), static_cast<unsigned long long>(d[9]),
                         static_cast<unsigned long long>(d[10]));
        }
        const std::uint64_t timeouts = st.timeouts;
        st = HeapSyncStats{};
        st.timeouts = timeouts;  // the give-up line's numbering runs on
        st.last = now;
    }
}

void placed_heaps_after_execute() {
    {
        std::lock_guard lock(g_heap_inflight_mutex);
        if (g_heap_inflight > 0) --g_heap_inflight;
    }
    g_heap_inflight_cv.notify_all();
    // PROJECTL6_WITNESS / PROJECTL6_VA_PAGE_MAP: the ring and the page map's stats, every PROJECTL6_WITNESS_PERIOD_MS (no lock held).
    if (DeviceState* d = DeviceState::console.load()) d->witness_poll(false);
}

// PROJECTL6_TABLE_DRIFT's part of console_table_drift_record: watched pipelines only, rate limited.
static void drift_record_watched(const void* list, std::uintptr_t pipeline, const std::uint32_t* user_data,
                                 bool compute) {
    if (!pl6_table_drift() || !user_data) return;
    const int family = drift_watched(pipeline);
    if (family < 0) return;
    // Rate limit: kDriftPerSync records between two syncs.
    const std::uint64_t gen = g_heap_sync_gen.load(std::memory_order_acquire);
    std::uint64_t seen = g_drift_budget_gen.load(std::memory_order_acquire);
    if (seen != gen && g_drift_budget_gen.compare_exchange_strong(seen, gen)) g_drift_budget.store(0);
    if (g_drift_budget.fetch_add(1, std::memory_order_relaxed) >= kDriftPerSync) return;
    DeviceState* d = DeviceState::console.load();
    if (!d || !d->arena.mapped) return;
    std::lock_guard drift(g_drift_mutex);
    DriftEntry* e = nullptr;
    for (DriftEntry& x : g_drift)
        if (x.state == 0) {
            e = &x;
            break;
        }
    if (!e) {  // full: the oldest record never submitted makes room
        for (DriftEntry& x : g_drift)
            if (x.state == 1 && (!e || x.seq < e->seq)) e = &x;
        if (!e) return;
    }
    std::lock_guard lock(g_placed_heaps_mutex);
    e->tables = 0;
    for (const DriftSpec& spec : kDriftSpecs[family]) {
        if (!spec.count) continue;
        const std::uint32_t first = spec.word == 0xff ? (compute ? 0u : 8u) : spec.word;
        const std::uint32_t last = spec.word == 0xff ? 16u : spec.word + 1u;
        for (std::uint32_t k = first; k < last && e->tables < kDriftTables; ++k) {
            const std::uint32_t va = user_data[k];
            if (!va) continue;
            bool dup = false;
            for (std::uint32_t t = 0; t < e->tables; ++t) dup |= e->table_va[t] == va;
            if (dup) continue;
            const PlacedHeap* h = heap_of(va, *d);
            if (!h) continue;
            const std::size_t off = std::size_t(d->arena.mapped + va - h->arena);
            const std::uint32_t t = e->tables++;
            e->table_va[t] = va;
            e->table_word[t] = std::uint8_t(k);
            e->slots[t] = 0;
            for (std::uint8_t s = 0; s < spec.count; ++s) {
                if (off + spec.offsets[s] + 16 > h->bytes) continue;
                const std::uint8_t n = e->slots[t]++;
                e->offset[t][n] = spec.offsets[s];
                // The title's bytes: what this draw is meant to read.
                std::memcpy(e->data[t][n], h->cpu + off + spec.offsets[s], 16);
            }
        }
    }
    if (!e->tables) {
        e->state = 0;
        return;
    }
    e->state = 1;
    e->reported = false;
    e->compute = compute;
    e->list = list;
    e->pipeline = pipeline;
    e->seq = ++g_drift_seq;
    e->gen_record = gen;
    e->gen_submit = 0;
    e->ticket_before = e->ticket_after = 0;
    e->after_done = false;
    ++g_drift_recorded;
}

std::uint32_t console_table_drift_record(const void* list, std::uintptr_t pipeline, const std::uint32_t* user_data,
                                         bool compute, bool mesh) {
    if (!user_data) return 0;
    const std::uint32_t id = draw_record(pipeline, user_data, compute, mesh);  // PROJECTL6_DRAW_RECORD
    drift_record_watched(list, pipeline, user_data, compute);               // PROJECTL6_TABLE_DRIFT
    return id;
}

