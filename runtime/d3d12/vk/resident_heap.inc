// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 26360-26988):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: PROJECTL6_RESIDENT_HEAP and its step-3 measurement.
// Preceded by: d3d12/vk/vram_mirror_compute.inc.
// PROJECTL6_RESIDENT_HEAP (phase 3, default off; =1 on): whole title-window imports in device-local memory. Unit: the import
// (a buffer range of the title's memory), not the 64 KiB page. A resident import gets a twin: a DEVICE_LOCAL |
// HOST_VISIBLE | HOST_COHERENT buffer (VRAM through Resizable BAR) of its size. The window entries it publishes point at
// the twin (set_entry_locked), and untracked_buffer_at hands the twin out at the same offset (vertex / index /
// indirect / copy-source uses, table V#s). Window-slice buffer resources over it (create_window_buffer) are
// recorded with the twin too: VulkanContext::set_buffer_twin keeps a redirect copy of their bindings for resolve. The host import stays: the title's CPU reads and writes it as before.
//
// Version 1 takes only the class that needs no readback: an import whose every page is GPU read-only by the title's
// protection record (rt::xmem::gpu_write_hook == 0). On the console a GPU write there is a GPU page fault, so the twin
// is never written by the GPU and is exact as long as it follows the CPU's writes:
//   - install (only here, before a submission): a heap_track write tracker arms the import's pages, then every page
//     is copied title -> twin, and only then do the entries and lookups move to the twin. A CPU write after the arm
//     faults and is copied by the next sync;
//   - every sync (before each ExecuteCommandLists): the tracker's collect gives the 4 KiB pages written since (also
//     pages written through another mapping, remapped blocks and kernel writes: the tracker's own rules, "compared
//     at every sync"), and they are copied title -> twin before the submission;
//   - when gpu_access_gen moves, every twin's class is read again; an import some page of which became GPU-writable
//     goes back to the import before the submission (entries and lookups), and its twin is released after the GPU;
//   - an import the window drops (remap, unmap, merge) takes its twin with it (window_release_if_unused ->
//     resident_gone; released after the GPU, its tracker here).
// Not with the phase 1/2 mirrors (PROJECTL6_VRAM_RO_MIRROR, PROJECTL6_VRAM_MIRROR_PAGES, PROJECTL6_VRAM_MIRROR_COMPUTE): they redirect
// entries of their own. Known gap: GPU work already running that waits on a CPU-written word (slot 74) and then reads
// CPU-written data of a resident import sees it only from the next sync on.
//   PROJECTL6_RESIDENT_MB          budget of the twins (default 512, 16..8192)
//   PROJECTL6_RESIDENT_MIN_MB      smallest import made resident (default 1)
//   PROJECTL6_RESIDENT_INSTALL_MB  most bytes installed by one sync (default 64)
//   PROJECTL6_RESIDENT_VERIFY=N    N 4 KiB pieces of not-flagged pages compared title vs twin per sync (default 0)
//   PROJECTL6_RESIDENT_HOT=N       an import whose tracker flags more than N pages a sync, 8 syncs running, goes back
//                            (CPU-hot; default 256)
// Ranking: with PROJECTL6_VRAM_CENSUS the census's GPU ms/s of the dispatches whose tables named the import's pages
// (PROJECTL6_GPU_TIMES), else the lookups that named it since the last pick.
bool resident_heap_on() {
    static const bool on = pl6_env_one("PROJECTL6_RESIDENT_HEAP");
    return on;
}
// With the census on (PROJECTL6_VRAM_CENSUS) the resident heap ranks imports by GPU time (PROJECTL6_GPU_TIMES's rank).
bool resident_rank_on() {
    static const bool on = [] {
        const bool v = resident_heap_on() && vram_census_on();
        if (v) pl6::gpu_times::g_rank_wanted.store(true, std::memory_order_relaxed);
        return v;
    }();
    return on;
}

struct ResidentHeap {
    std::mutex mutex;  // -> title_window.mutex -> heap_track's g_lock
    bool tried = false, ok = false;
    std::uint64_t budget = 0, min_bytes = 0, install_bytes = 0, used = 0;
    unsigned verify = 0, hot_pages = 256;
    std::uint64_t gen = 0;
    struct Twin {
        std::uint64_t lo = 0, hi = 0;
        VkBuffer import = VK_NULL_HANDLE;  // the import's own buffer, to tell a re-import at the same range apart
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::uint8_t* mapped = nullptr;
        std::uint64_t device = 0;
        std::unique_ptr<pl6::heap_track::Tracker> track;
        unsigned hot = 0;  // syncs running with more than hot_pages flagged
        double score = 0;
    };
    std::unordered_map<std::uint32_t, Twin> twins;  // import id -> twin
    std::unordered_map<std::uint32_t, std::uint64_t> hits_seen;  // import id -> Import::hits at the last pick
    std::unordered_map<std::uint32_t, ULONGLONG> cooldown;  // import id -> tick until which it is not picked again
    std::vector<std::uint32_t> flagged;
    ULONGLONG last_pick = 0, last_log = 0;
    std::uint64_t verify_next = 0;
    // The census's page scores (GPU ms/s) and the name of a dispatch that named the page (resident_take_census).
    std::unordered_map<std::uint64_t, float> page_score;
    std::unordered_map<std::uint64_t, std::string> page_name;
    std::unordered_map<std::uint64_t, std::uint8_t> page_stores;  // step 3: 1 store-capable, 2 store-free, 4 unknown
    struct Refused {
        std::uint64_t lo = 0, bytes = 0;
        double score = 0;
        std::string name;
        std::uint8_t stores = 0;  // the OR of its pages' page_stores
    };
    // Step 3: the GPU-writable imports of the last pick by who named them in the census frame (bytes).
    std::uint64_t writable_by_store = 0, writable_store_free_only = 0, writable_unnamed = 0;
    std::uint64_t subs = 0, subs_capable = 0, subs_free = 0, subs_none = 0, subs_unknown = 0;  // since the last line
    std::vector<Refused> refused_writable;  // the last pick's imports refused because a page is GPU-writable by record
    std::uint64_t refused_writable_bytes = 0, refused_norecord_bytes = 0;
    struct Counters {
        std::uint64_t installs = 0, installed_bytes = 0, refreshes = 0, refreshed_pages = 0, unreadable = 0,
                      returns[6] = {}, refused_budget = 0, refused_tracker = 0, refused_alloc = 0, syncs = 0,
                      verified = 0, verify_bad = 0, redirects = 0, slices = 0, slices_back = 0;
        double refresh_ms = 0, install_ms = 0;
    } c, last;
    enum Cause { kWritable, kGone, kHot, kUnreadable, kReimported, kCauses };
};
ResidentHeap g_resident;

// At a census report (vram_census_report): the page scores of this census frame.
void resident_take_census(std::unordered_map<std::uint64_t, float> score, std::unordered_map<std::uint64_t, std::string> name,
                          std::unordered_map<std::uint64_t, std::uint8_t> stores) {
    ResidentHeap& r = g_resident;
    std::lock_guard lock(r.mutex);
    r.page_score.swap(score);
    r.page_name.swap(name);
    r.page_stores.swap(stores);
}

// PROJECTL6_RESIDENT_HEAP step 3 (measurement only): the translator's per-program "has stores" bit
// (PROJECTL6_RESIDENT_STORES_TSV: tab-separated program, stage, has_stores, counts; a header row and # lines skipped). A
// pipeline is store-capable when any of its stages is, or when a stage is not in the file (no file: all of them).
struct ResidentStores {
    std::shared_mutex mutex;
    bool loaded = false, file = false;
    std::unordered_map<std::string, bool> by_name;          // program -> has stores
    std::unordered_map<std::uintptr_t, std::uint8_t> by_id;  // pipeline -> 1 store-capable, 2 store-free
    std::uint64_t rows = 0, matched = 0, unmatched = 0, free_pipes = 0;
};
ResidentStores g_resident_stores;
std::atomic<unsigned> g_resident_interval{0};  // bits: 1 store-capable, 2 store-free, 4 unknown program
// The current graphics PSO of a recording thread (no thread_local: a slot per thread id; a clash only blurs the
// measurement).
struct ResidentGfxSlot {
    std::atomic<DWORD> tid{0};
    std::atomic<std::uintptr_t> pipeline{0};
};
ResidentGfxSlot g_resident_gfx[64];

std::string resident_program_key(const std::string& name) {
    const std::size_t b = name.find_last_of("/\\");
    std::string k = b == std::string::npos ? name : name.substr(b + 1);
    const std::size_t dot = k.find_last_of('.');
    if (dot != std::string::npos && k.size() - dot <= 6) k.resize(dot);
    return k;
}

// ResidentStores.mutex held exclusive.
void resident_stores_load_locked(ResidentStores& s) {
    if (s.loaded) return;
    s.loaded = true;
    char path[MAX_PATH] = {};
    const DWORD n = pl6_env::GetA("PROJECTL6_RESIDENT_STORES_TSV", path, sizeof path);
    FILE* f = nullptr;
    if (n && n < sizeof path && fopen_s(&f, path, "rb") != 0) f = nullptr;
    if (f) {
        s.file = true;
        char line[2048];
        while (std::fgets(line, sizeof line, f)) {
            if (line[0] == '#') continue;
            std::string l(line);
            while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back();
            std::string col[3];
            std::size_t at = 0;
            for (int c = 0; c < 3 && at <= l.size(); ++c) {
                const std::size_t tab = l.find('\t', at);
                col[c] = l.substr(at, tab == std::string::npos ? std::string::npos : tab - at);
                if (tab == std::string::npos) break;
                at = tab + 1;
            }
            const std::string& v = col[2];
            const char c0 = v.empty() ? 0 : v[0];
            if (col[0].empty() || !(c0 == '0' || c0 == '1' || c0 == 'y' || c0 == 'n' || c0 == 'Y' || c0 == 'N' ||
                                    c0 == 't' || c0 == 'f' || c0 == 'T' || c0 == 'F'))
                continue;  // the header, or not a row
            const bool stores = c0 == '1' || c0 == 'y' || c0 == 'Y' || c0 == 't' || c0 == 'T';
            ++s.rows;
            const std::string keys[2] = {col[0], resident_program_key(col[0])};
            for (const std::string& k : keys) {
                auto [it, fresh] = s.by_name.try_emplace(k, stores);
                if (!fresh) it->second = it->second || stores;  // one stage with stores makes the program store-capable
            }
        }
        std::fclose(f);
    }
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_RESIDENT_HEAP step 3: %s%s (%llu rows)\n",
                 f ? "store bits from " : "no store-bit file (PROJECTL6_RESIDENT_STORES_TSV): every program counts as store-capable",
                 f ? path : "", static_cast<unsigned long long>(s.rows));
}

void resident_note_pipeline(std::uintptr_t id, const std::string& entry) {
    if (!resident_heap_on() || !id) return;
    ResidentStores& s = g_resident_stores;
    std::unique_lock lock(s.mutex);
    resident_stores_load_locked(s);
    auto it = s.by_name.find(entry);
    if (it == s.by_name.end()) it = s.by_name.find(resident_program_key(entry));
    const std::uint8_t k = it == s.by_name.end() || it->second ? 1 : 2;
    ++(it == s.by_name.end() ? s.unmatched : s.matched);
    std::uint8_t& v = s.by_id[id];
    const std::uint8_t was = v;
    v = v == 1 || k == 1 ? 1 : 2;  // the stages of a graphics PSO come one by one
    if (v == 2 && was != 2) ++s.free_pipes;
    if (v == 1 && was == 2) --s.free_pipes;
}

// 1 store-capable, 2 store-free, 0 not noted.
int resident_program_class(std::uintptr_t pipeline) {
    if (!pipeline) return 0;
    ResidentStores& s = g_resident_stores;
    std::shared_lock lock(s.mutex);
    const auto it = s.by_id.find(pipeline);
    return it == s.by_id.end() ? 0 : it->second;
}

std::string resident_stores_summary() {
    ResidentStores& s = g_resident_stores;
    std::shared_lock lock(s.mutex);
    char b[192];
    std::snprintf(b, sizeof b, "%s, %llu stage names matched, %llu not, %llu store-free pipelines of %zu",
                  s.file ? "file" : "no file", static_cast<unsigned long long>(s.matched),
                  static_cast<unsigned long long>(s.unmatched), static_cast<unsigned long long>(s.free_pipes),
                  s.by_id.size());
    return b;
}

// g_resident.mutex held.
bool resident_setup(DeviceState* device) {
    ResidentHeap& r = g_resident;
    if (r.tried) return r.ok;
    r.tried = true;
    r.budget = mirror_env_mb("PROJECTL6_RESIDENT_MB", 512, 16, 8192) << 20;
    r.min_bytes = mirror_env_mb("PROJECTL6_RESIDENT_MIN_MB", 1, 1, 4096) << 20;
    r.install_bytes = mirror_env_mb("PROJECTL6_RESIDENT_INSTALL_MB", 64, 1, 4096) << 20;
    r.verify = compute_env("PROJECTL6_RESIDENT_VERIFY", 0);
    r.hot_pages = compute_env("PROJECTL6_RESIDENT_HOT", 256);
    heap_track_hooks();  // the trackers see remaps, writes through other mappings and aliases (xmem)
    r.gen = rt::xmem::gpu_access_gen.load(std::memory_order_acquire);
    const bool mirrors = vram_ro_mirror_on() || vram_mirror_compute();
    r.ok = !mirrors && rt::xmem::gpu_write_hook && device->title_window.size;
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_RESIDENT_HEAP: %s (budget %llu MiB, imports of %llu MiB and more, %llu MiB "
                 "installed per sync at most, verify %u pieces per sync; class: imports GPU read-only by record)\n",
                 r.ok ? "on"
                 : mirrors ? "OFF: a phase 1/2 mirror switch is on (PROJECTL6_VRAM_RO_MIRROR / PROJECTL6_VRAM_MIRROR_PAGES / "
                             "PROJECTL6_VRAM_MIRROR_COMPUTE)"
                           : "OFF: no protection record hook or no title window",
                 static_cast<unsigned long long>(r.budget >> 20), static_cast<unsigned long long>(r.min_bytes >> 20),
                 static_cast<unsigned long long>(r.install_bytes >> 20), r.verify);
    return r.ok;
}

// The entries of the pages import `id` publishes now point at `delta` + page (the twin's or the import's own).
// title_window.mutex held.
void resident_point_entries_locked(DeviceState::TitleWindow& w, std::uint32_t id, std::uint64_t lo, std::uint64_t hi,
                                   std::uint64_t delta) {
    constexpr std::uint64_t page = DeviceState::kWindowPage;
    for (std::uint64_t p = lo; p < hi; p += page) {
        const std::size_t i = std::size_t((p - w.base) / page);
        if (i >= w.owner.size()) break;
        const std::uint32_t publisher = w.published.empty() ? w.owner[i] : w.published[i];
        if (publisher == id) w.entries[i] = delta;
    }
}

// A twin goes: the import (when it is still there) is pointed back at itself, the tracker is dropped and the twin is
// released after every queue and every ExecuteCommandLists in flight is past it. g_resident.mutex held, not the window's.
void resident_drop(DeviceState* device, std::uint32_t id, ResidentHeap::Twin& t, int cause) {
    ResidentHeap& r = g_resident;
    // The window-slice buffer resources over it record with the import again (before the window lock: buffer_at
    // takes that one under resource_mutex_).
    r.c.slices_back += device->context->set_buffer_twin(t.import, VK_NULL_HANDLE);
    {
        std::lock_guard wl(device->title_window.mutex);
        DeviceState::TitleWindow& w = device->title_window;
        const auto it = w.imports.find(id);
        if (it != w.imports.end() && it->second.twin == t.buffer) {
            it->second.twin = VK_NULL_HANDLE;
            it->second.twin_device = 0;
            resident_point_entries_locked(w, id, it->second.lo, it->second.hi, it->second.device - it->second.lo);
        }
    }
    t.track.reset();  // outside the window lock: its destructor takes xmem's lock (the watch hook)
    pl6::VulkanContext::GpuBufferRelease rel;
    rel.kind = "resident twin";
    rel.buffer = t.buffer;
    rel.memory = t.memory;
    rel.va = t.lo;
    rel.device = t.device;
    rel.bytes = t.hi - t.lo;
    if (t.mapped) device->context->vk.vkUnmapMemory(device->info.device, t.memory);
    device->context->release_gpu_buffer(rel);
    r.used -= t.hi - t.lo;
    ++r.c.returns[cause];
    if (cause != ResidentHeap::kGone) r.cooldown[id] = GetTickCount64() + 30000;  // no ping-pong
}

// Copies the pages `flagged` names (tracker-relative 4 KiB indices) from the title to the twin. g_resident.mutex held.
bool resident_copy_flagged(ResidentHeap::Twin& t, const std::vector<std::uint32_t>& flagged, std::uint64_t& pages) {
    constexpr std::size_t kPage = pl6::heap_track::kPage;
    for (const std::uint32_t k : flagged) {
        const std::uint64_t off = std::uint64_t(k) * kPage;
        if (off >= t.hi - t.lo) continue;
        const std::size_t n = std::size_t(std::min<std::uint64_t>(kPage, t.hi - t.lo - off));
        if (!ro_read_title(reinterpret_cast<const std::uint8_t*>(t.lo + off), t.mapped + off, n)) return false;
        ++pages;
    }
    return true;
}

// The score of [lo, hi): the census's GPU ms/s summed over its pages (and a dispatch name), else 0.
double resident_score(const ResidentHeap& r, std::uint64_t lo, std::uint64_t hi, std::string* name) {
    if (r.page_score.empty()) return 0;
    constexpr std::uint64_t page = DeviceState::kWindowPage;
    double s = 0, best = 0;
    for (std::uint64_t p = lo; p < hi; p += page)
        if (const auto it = r.page_score.find(p); it != r.page_score.end()) {
            s += it->second;
            if (name && it->second > best)
                if (const auto n = r.page_name.find(p); n != r.page_name.end()) {
                    best = it->second;
                    *name = n->second;
                }
        }
    return s;
}

// Picks and installs (at most PROJECTL6_RESIDENT_INSTALL_MB this sync; candidates every 2 s). g_resident.mutex held.
void resident_install(DeviceState* device) {
    ResidentHeap& r = g_resident;
    const ULONGLONG now = GetTickCount64();
    if (now - r.last_pick < 2000) return;
    r.last_pick = now;
    struct Cand {
        std::uint32_t id;
        std::uint64_t lo, hi;
        VkBuffer import;
        double score;
    };
    std::vector<Cand> cands;
    {
        std::lock_guard wl(device->title_window.mutex);
        DeviceState::TitleWindow& w = device->title_window;
        std::unordered_map<std::uint32_t, std::uint64_t> seen;
        for (const auto& [id, imp] : w.imports) {
            seen[id] = imp.hits;
            if (const auto cd = r.cooldown.find(id); cd != r.cooldown.end()) {
                if (now < cd->second) continue;
                r.cooldown.erase(cd);
            }
            if (imp.twin || imp.hi - imp.lo < r.min_bytes || imp.hi - imp.lo > r.budget || imp.touch_pending) continue;
            const std::uint64_t pages = (imp.hi - imp.lo) / DeviceState::kWindowPage;
            if (!pages || imp.pages != pages) continue;  // it publishes all its pages, no other import owns one
            const auto h = r.hits_seen.find(id);
            cands.push_back({id, imp.lo, imp.hi, imp.buffer, double(imp.hits - (h == r.hits_seen.end() ? 0 : h->second))});
        }
        r.hits_seen.swap(seen);
    }
    // The class, outside the window lock (xmem's leaf lock): GPU read-only (0), writable (1), no record (-1).
    const std::uint64_t gen = rt::xmem::gpu_access_gen.load(std::memory_order_acquire);
    std::vector<Cand> ok;
    std::vector<ResidentHeap::Refused> writable;
    r.refused_writable_bytes = r.refused_norecord_bytes = 0;
    r.writable_by_store = r.writable_store_free_only = r.writable_unnamed = 0;
    for (Cand& c : cands) {
        std::string name;
        const double score = resident_score(r, c.lo, c.hi, &name);
        if (!r.page_score.empty()) c.score = score;
        const int q = rt::xmem::gpu_write_hook(std::uintptr_t(c.lo), std::size_t(c.hi - c.lo));
        if (q == 0) {
            ok.push_back(c);
        } else if (q == 1) {
            r.refused_writable_bytes += c.hi - c.lo;
            // Step 3: who named its pages in the census frame (a gate on store-free programs could take it when
            // only store-free ones did and no copy / clear / resolve targets it).
            std::uint8_t st = 0;
            if (!r.page_stores.empty())
                for (std::uint64_t p = c.lo; p < c.hi; p += DeviceState::kWindowPage)
                    if (const auto it = r.page_stores.find(p); it != r.page_stores.end()) st |= it->second;
            (st & 5 ? r.writable_by_store : st ? r.writable_store_free_only : r.writable_unnamed) += c.hi - c.lo;
            writable.push_back({c.lo, c.hi - c.lo, score ? score : c.score, name, st});
        } else {
            r.refused_norecord_bytes += c.hi - c.lo;
        }
    }
    std::sort(writable.begin(), writable.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
    if (writable.size() > 8) writable.resize(8);
    r.refused_writable.swap(writable);
    std::stable_sort(ok.begin(), ok.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
    std::uint64_t this_sync = 0;
    auto& vk = device->context->vk;
    for (const Cand& c : ok) {
        const std::uint64_t bytes = c.hi - c.lo;
        if (r.used + bytes > r.budget) {
            ++r.c.refused_budget;
            continue;
        }
        if (this_sync + bytes > r.install_bytes && this_sync) break;
        LARGE_INTEGER f{}, t0{}, t1{};
        QueryPerformanceFrequency(&f);
        QueryPerformanceCounter(&t0);
        ResidentHeap::Twin t;
        t.lo = c.lo;
        t.hi = c.hi;
        t.import = c.import;
        t.score = c.score;
        void* mapped = nullptr;
        if (!device->make_buffer(bytes,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                     VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 t.buffer, t.memory) ||
            vk.vkMapMemory(device->info.device, t.memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
            if (t.buffer) {
                pl6::VulkanContext::GpuBufferRelease rel;
                rel.kind = "resident twin (failed)";
                rel.buffer = t.buffer;
                rel.memory = t.memory;
                rel.bytes = bytes;
                device->context->release_gpu_buffer(rel);
            }
            ++r.c.refused_alloc;
            break;  // the budget's memory is not there: try again at the next pick
        }
        t.mapped = static_cast<std::uint8_t*>(mapped);
        t.device = device->device_address(t.buffer);
        t.track = std::make_unique<pl6::heap_track::Tracker>();
        bool armed = t.device && t.track->init(reinterpret_cast<const std::uint8_t*>(c.lo), std::size_t(bytes));
        std::uint64_t pages = 0;
        if (armed) {
            r.flagged.clear();
            t.track->collect(r.flagged);  // arms every page first, then they are read
            armed = resident_copy_flagged(t, r.flagged, pages);
        }
        bool placed = false;
        if (armed && rt::xmem::gpu_access_gen.load(std::memory_order_acquire) == gen) {
            std::lock_guard wl(device->title_window.mutex);
            DeviceState::TitleWindow& w = device->title_window;
            const auto it = w.imports.find(c.id);
            if (it != w.imports.end() && it->second.buffer == c.import && it->second.lo == c.lo &&
                it->second.hi == c.hi && !it->second.twin) {
                it->second.twin = t.buffer;
                it->second.twin_device = t.device;
                resident_point_entries_locked(w, c.id, c.lo, c.hi, t.device - c.lo);
                placed = true;
            }
        }
        QueryPerformanceCounter(&t1);
        r.c.install_ms += double(t1.QuadPart - t0.QuadPart) * 1000.0 / double(f.QuadPart);
        if (!placed) {
            if (!armed) ++r.c.refused_tracker;
            t.track.reset();
            vk.vkUnmapMemory(device->info.device, t.memory);
            pl6::VulkanContext::GpuBufferRelease rel;
            rel.kind = "resident twin (not placed)";
            rel.buffer = t.buffer;
            rel.memory = t.memory;
            rel.bytes = bytes;
            device->context->release_gpu_buffer(rel);
            continue;
        }
        // Window-slice buffer resources over the import (create_window_buffer) record with the twin from now on.
        r.c.slices += device->context->set_buffer_twin(c.import, t.buffer);
        r.used += bytes;
        this_sync += bytes;
        ++r.c.installs;
        r.c.installed_bytes += bytes;
        r.twins.emplace(c.id, std::move(t));
    }
}

// PROJECTL6_RESIDENT_VERIFY: n 4 KiB pieces of not-flagged pages, title vs twin (round robin over the twins).
void resident_verify(unsigned n) {
    ResidentHeap& r = g_resident;
    if (!n || r.twins.empty()) return;
    constexpr std::size_t kPage = pl6::heap_track::kPage;
    alignas(64) static std::uint8_t a[kPage], b[kPage];  // under g_resident.mutex
    for (unsigned k = 0; k < n; ++k) {
        auto it = r.twins.begin();
        std::advance(it, std::ptrdiff_t(r.verify_next++ % r.twins.size()));
        ResidentHeap::Twin& t = it->second;
        const std::uint64_t pages = (t.hi - t.lo) / kPage;
        if (!pages) continue;
        const std::uint64_t p = (r.verify_next * 2654435761ull) % pages;
        if (!t.track || t.track->flagged_now(std::uint32_t(p))) continue;  // written since the sync: not comparable
        if (!ro_read_title(reinterpret_cast<const std::uint8_t*>(t.lo + p * kPage), a, kPage) ||
            !ro_read_title(t.mapped + p * kPage, b, kPage))
            continue;
        if (t.track->flagged_now(std::uint32_t(p))) continue;
        ++r.c.verified;
        if (std::memcmp(a, b, kPage)) {
            const std::uint64_t bad = ++r.c.verify_bad;
            if (bad <= 16) {
                std::size_t d = 0;
                while (d < kPage && a[d] == b[d]) ++d;
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_RESIDENT_VERIFY: twin of import [0x%llx, 0x%llx) differs from the "
                             "title at 0x%llx (first byte +0x%zx: title 0x%02x twin 0x%02x)\n",
                             static_cast<unsigned long long>(t.lo), static_cast<unsigned long long>(t.hi),
                             static_cast<unsigned long long>(t.lo + p * kPage), d, unsigned(a[d]), unsigned(b[d]));
            }
            std::memcpy(t.mapped + p * kPage, a, kPage);  // healed; counted
        }
    }
}

void resident_log(DeviceState* device) {
    ResidentHeap& r = g_resident;
    const ULONGLONG now = GetTickCount64();
    if (now - r.last_log < 10000) return;
    r.last_log = now;
    const auto& c = r.c;
    const auto& l = r.last;
    const std::uint64_t redirects = device->resident_redirects.load(std::memory_order_relaxed);
    std::string refused;
    for (const auto& x : r.refused_writable) {
        char buf[192];
        std::snprintf(buf, sizeof buf, "%s0x%llx %.1f MiB score %.1f%s%s [%s]", refused.empty() ? "" : ", ",
                      static_cast<unsigned long long>(x.lo), double(x.bytes) / 1048576.0, x.score,
                      x.name.empty() ? "" : " ", x.name.c_str(),
                      x.stores & 1   ? "a store-capable program named it"
                      : x.stores & 4 ? "an unknown program named it"
                      : x.stores     ? "only store-free programs named it"
                                     : "not named in the census frame");
        refused += buf;
    }
    const std::uint64_t syncs = c.syncs - l.syncs;
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_RESIDENT_HEAP: %zu imports = %.1f MiB resident (GPU read-only by record) of "
                 "%llu MiB; last 10 s: %llu installed (%.1f MiB, %.1f ms), %llu syncs refreshed %llu pages = %.2f MiB "
                 "(%.3f MiB and %.3f ms a sync), %llu lookups redirected, buffer resources redirected %llu / back %llu; returns: writable %llu, gone %llu, CPU-hot "
                 "%llu, unreadable %llu, re-imported %llu; refused: budget %llu, tracker %llu, allocation %llu; verify "
                 "%llu checked, %llu differed; readback 0 MiB (none in this class); not resident by record: GPU-writable "
                 "%.1f MiB, no record %.1f MiB; step 3: submissions %llu, %.1f%% without a store-capable program (%llu store-free only, %llu "
                 "with no program noted), %llu with a store-capable one, %llu with an unknown one; store bits: %s; GPU-writable "
                 "imports by who named them (census frame): a store-capable or unknown program %.1f MiB, only store-free programs "
                 "%.1f MiB (the gate alone could take these unless a copy / clear target: not checked yet), not named %.1f MiB; "
                 "biggest GPU-writable readers: %s\n",
                 r.twins.size(), double(r.used) / 1048576.0, static_cast<unsigned long long>(r.budget >> 20),
                 static_cast<unsigned long long>(c.installs - l.installs),
                 double(c.installed_bytes - l.installed_bytes) / 1048576.0, c.install_ms - l.install_ms,
                 static_cast<unsigned long long>(syncs), static_cast<unsigned long long>(c.refreshed_pages - l.refreshed_pages),
                 double(c.refreshed_pages - l.refreshed_pages) * 4096.0 / 1048576.0,
                 syncs ? double(c.refreshed_pages - l.refreshed_pages) * 4096.0 / 1048576.0 / double(syncs) : 0.0,
                 syncs ? (c.refresh_ms - l.refresh_ms) / double(syncs) : 0.0,
                 static_cast<unsigned long long>(redirects - l.redirects),
                 static_cast<unsigned long long>(c.slices - l.slices),
                 static_cast<unsigned long long>(c.slices_back - l.slices_back),
                 static_cast<unsigned long long>(c.returns[ResidentHeap::kWritable] - l.returns[ResidentHeap::kWritable]),
                 static_cast<unsigned long long>(c.returns[ResidentHeap::kGone] - l.returns[ResidentHeap::kGone]),
                 static_cast<unsigned long long>(c.returns[ResidentHeap::kHot] - l.returns[ResidentHeap::kHot]),
                 static_cast<unsigned long long>(c.returns[ResidentHeap::kUnreadable] - l.returns[ResidentHeap::kUnreadable]),
                 static_cast<unsigned long long>(c.returns[ResidentHeap::kReimported] - l.returns[ResidentHeap::kReimported]),
                 static_cast<unsigned long long>(c.refused_budget - l.refused_budget),
                 static_cast<unsigned long long>(c.refused_tracker - l.refused_tracker),
                 static_cast<unsigned long long>(c.refused_alloc - l.refused_alloc),
                 static_cast<unsigned long long>(c.verified - l.verified),
                 static_cast<unsigned long long>(c.verify_bad - l.verify_bad), double(r.refused_writable_bytes) / 1048576.0,
                 double(r.refused_norecord_bytes) / 1048576.0, static_cast<unsigned long long>(r.subs),
                 r.subs ? 100.0 * double(r.subs_free + r.subs_none) / double(r.subs) : 0.0,
                 static_cast<unsigned long long>(r.subs_free), static_cast<unsigned long long>(r.subs_none),
                 static_cast<unsigned long long>(r.subs_capable), static_cast<unsigned long long>(r.subs_unknown),
                 resident_stores_summary().c_str(), double(r.writable_by_store) / 1048576.0,
                 double(r.writable_store_free_only) / 1048576.0, double(r.writable_unnamed) / 1048576.0,
                 refused.empty() ? "none" : refused.c_str());
    r.subs = r.subs_capable = r.subs_free = r.subs_none = r.subs_unknown = 0;
    r.last = r.c;
    r.last.redirects = redirects;
}

// Every ExecuteCommandLists, before the title's command buffers (vram_ro_mirror_sync).
void resident_sync() {
    if (!resident_heap_on()) return;
    DeviceState* device = DeviceState::console.load();
    if (!device || !device->title_window.size || !device->context) return;
    ResidentHeap& r = g_resident;
    std::lock_guard lock(r.mutex);
    if (!resident_setup(device)) return;
    ++r.c.syncs;
    // Step 3: the programs whose tables were scanned since the last ExecuteCommandLists (record time; this title
    // records its lists right before it submits them).
    {
        const unsigned v = g_resident_interval.exchange(0, std::memory_order_acq_rel);
        ++r.subs;
        ++(v & 1 ? r.subs_capable : v & 4 ? r.subs_unknown : v & 2 ? r.subs_free : r.subs_none);
    }
    // 1. Twins whose import went (released, or another import at the range): dropped.
    std::vector<std::pair<std::uint32_t, int>> drop;
    {
        std::lock_guard wl(device->title_window.mutex);
        DeviceState::TitleWindow& w = device->title_window;
        for (const std::uint32_t id : w.resident_gone)
            if (r.twins.count(id)) drop.push_back({id, ResidentHeap::kGone});
        w.resident_gone.clear();
        for (const auto& [id, t] : r.twins) {
            const auto it = w.imports.find(id);
            if (it == w.imports.end()) {
                if (std::none_of(drop.begin(), drop.end(), [&](const auto& d) { return d.first == id; }))
                    drop.push_back({id, ResidentHeap::kGone});
            } else if (it->second.twin != t.buffer) {
                drop.push_back({id, ResidentHeap::kReimported});
            }
        }
    }
    // 2. The protection records changed: every twin's class again.
    const std::uint64_t gen = rt::xmem::gpu_access_gen.load(std::memory_order_acquire);
    if (gen != r.gen) {
        r.gen = gen;
        for (const auto& [id, t] : r.twins)
            if (rt::xmem::gpu_write_hook(std::uintptr_t(t.lo), std::size_t(t.hi - t.lo)) != 0 &&
                std::none_of(drop.begin(), drop.end(), [&](const auto& d) { return d.first == id; }))
                drop.push_back({id, ResidentHeap::kWritable});
    }
    // 3. The CPU's writes since the last sync reach the twins.
    LARGE_INTEGER f{}, t0{}, t1{};
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t0);
    for (auto& [id, t] : r.twins) {
        if (std::any_of(drop.begin(), drop.end(), [&](const auto& d) { return d.first == id; })) continue;
        r.flagged.clear();
        t.track->collect(r.flagged, 256);
        std::uint64_t pages = 0;
        if (!resident_copy_flagged(t, r.flagged, pages)) {
            ++r.c.unreadable;
            drop.push_back({id, ResidentHeap::kUnreadable});
            continue;
        }
        r.c.refreshed_pages += pages;
        if (pages) ++r.c.refreshes;
        t.hot = r.flagged.size() > r.hot_pages ? t.hot + 1 : 0;
        if (t.hot >= 8) drop.push_back({id, ResidentHeap::kHot});
    }
    QueryPerformanceCounter(&t1);
    r.c.refresh_ms += double(t1.QuadPart - t0.QuadPart) * 1000.0 / double(f.QuadPart);
    for (const auto& [id, cause] : drop) {
        const auto it = r.twins.find(id);
        if (it == r.twins.end()) continue;
        resident_drop(device, id, it->second, cause);
        r.twins.erase(it);
    }
    resident_verify(r.verify);
    resident_install(device);
    resident_log(device);
}

