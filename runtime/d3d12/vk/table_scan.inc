// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 27576-28094):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: texture-used stamps, table block cache, console_import_table_buffers.
// Preceded by: d3d12/vk/vram_sync_census.inc.
// PROJECTL6_TEXTURE_USED (default on; =0 off): the root/descriptor tables of every issued draw (direct, indirect,
// DispatchMesh: import_graphics_tables) and dispatch (import_compute_tables) are scanned for V#s by
// console_import_table_buffers; the same pass now also takes the T#s in them that name a runtime image (an address
// the runtime gave a texture: 1 << 32 .. next_image_address) and stamps the owning texture (image_owners) with the
// tick. The slot-133 registry's sweep never drops a texture used within PROJECTL6_TEXTURE_USED_MS (default 30000).
// Cost: the T# pass runs once per distinct table content (the content hash the V# scan computes anyway) per
// min(1000, window / 4) ms, through a 4096-entry direct-mapped throttle of atomics (no allocation, no lock); a pass
// reads the table's words again (at most the scan extent) and takes image_owner_mutex once for the up to 256 distinct
// image addresses it found, one hash lookup and one relaxed atomic store each. A T# whose address is a runtime image
// address with no live owner is the texture-gone symptom (its views were forgotten: the shader samples the fallback);
// counted, and logged at each power of two.
static bool pl6_texture_used() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_TEXTURE_USED", v, sizeof v) && v[0] == '0');
    }();
    return on;
}
static std::uint64_t pl6_texture_used_stamp_ms() {
    static const std::uint64_t ms = [] {
        char v[16] = {};
        std::uint64_t window = 30000;
        if (pl6_env::GetA("PROJECTL6_TEXTURE_USED_MS", v, sizeof v)) window = std::strtoull(v, nullptr, 10);
        return std::clamp<std::uint64_t>(window / 4, 1, 1000);
    }();
    return ms;
}
constexpr std::size_t kUsedStampSlots = 4096;
static std::atomic<std::uint64_t> g_used_stamp_key[kUsedStampSlots];
static std::atomic<std::uint64_t> g_used_stamp_tick[kUsedStampSlots];
static std::atomic<std::uint64_t> g_used_gone{0};

// The T# pass over dwords [from, to) of the table (a T# may run 4 dwords past `to`, up to `dwords`): returns the
// dword where the pass stopped (`to`, or `to` + 4 when a T# started in the last 4 dwords before `to`).
static std::size_t stamp_table_range(const DeviceState& device, std::uint64_t table, const std::uint8_t* src,
                                     std::size_t dwords, std::size_t from, std::size_t to, std::uint64_t now,
                                     std::uintptr_t pipeline) {
    const std::uint64_t limit = device.next_image_address.load(std::memory_order_relaxed);
    constexpr std::size_t kMax = 256;
    std::uint64_t address[kMax];
    std::uint32_t offset[kMax];
    std::uint16_t width[kMax], height[kMax], format[kMax];
    std::size_t count = 0;
    std::size_t k = from;
    for (; k < to && k + 8 <= dwords && count < kMax; k += 4) {
        std::uint32_t w3;
        std::memcpy(&w3, src + 4 * k + 12, sizeof w3);
        if ((w3 >> 28) < 8) continue;  // TYPE: not an image
        pl6::gfx10::ImageWords words{};
        std::memcpy(words.data(), src + 4 * k, sizeof(std::uint32_t) * words.size());
        pl6::gfx10::Image image{};
        if (!pl6::gfx10::decode(words, image)) continue;
        k += 4;  // its second half is not a descriptor of its own
        const std::uint64_t a = image.address;
        if (a < (std::uint64_t(1) << 32) || a >= limit) continue;  // the title's own memory, or not an address given
        if (std::find(address, address + count, a) != address + count) continue;
        address[count] = a;
        offset[count] = std::uint32_t(4 * k - 16);
        width[count] = std::uint16_t(image.width);
        height[count] = std::uint16_t(image.height);
        format[count] = std::uint16_t(image.format);
        ++count;
    }
    if (!count) return k;
    unsigned gone = 0;
    std::size_t first_gone = 0;
    bool is_gone[kMax];
    {
        // ~Resource erases its entries under this lock before its members go, so an owner found here is alive.
        std::lock_guard lock(image_owner_mutex());
        const auto& owners = image_owners();
        for (std::size_t i = 0; i < count; ++i) {
            const auto it = owners.find(address[i]);
            is_gone[i] = it == owners.end();
            if (it != owners.end()) {
                const Resource* used = static_cast<const Resource*>(it->second);
                used->note_used(now);
                if (Resource::upload_before_use_on()) used->want_layout_now();  // PROJECTL6_UPLOAD_BEFORE_USE
            } else if (!gone++) {
                first_gone = i;
            }
        }
    }
    // PROJECTL6_TEXTURE_LINGER: a gone address that is a held texture's counts it as still named (the budget frees it last).
    if (gone && DeviceState::linger_on())
        for (std::size_t i = first_gone; i < count; ++i)
            if (is_gone[i]) const_cast<DeviceState&>(device).linger_named(address[i], now, table, offset[i], pipeline);
    if (!gone) return k;
    const std::uint64_t before = g_used_gone.fetch_add(gone, std::memory_order_relaxed);
    const std::uint64_t total = before + gone;
    if (std::bit_floor(total) > before)
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TEXTURE_USED: %llu T# lookups named a texture that is gone (image address "
                     "0x%llx, format %u %ux%u, table 0x%llx +0x%x; a runtime image address with no live texture: the "
                     "draw samples the fallback; may also be stale T# words past what the shader reads)\n",
                     static_cast<unsigned long long>(total), static_cast<unsigned long long>(address[first_gone]),
                     unsigned(format[first_gone]), unsigned(width[first_gone]), unsigned(height[first_gone]),
                     static_cast<unsigned long long>(table), offset[first_gone]);
    return k;
}

static void stamp_table_textures(const DeviceState& device, std::uint64_t table, const std::uint8_t* src,
                                 std::size_t dwords, std::uint64_t key, std::uint64_t now, std::uintptr_t pipeline = 0) {
    const std::size_t slot = std::size_t((key * 0x9E3779B97F4A7C15ull) >> 52) & (kUsedStampSlots - 1);
    if (g_used_stamp_key[slot].load(std::memory_order_relaxed) == key &&
        now - g_used_stamp_tick[slot].load(std::memory_order_relaxed) < pl6_texture_used_stamp_ms())
        return;
    g_used_stamp_key[slot].store(key, std::memory_order_relaxed);
    g_used_stamp_tick[slot].store(now, std::memory_order_relaxed);
    stamp_table_range(device, table, src, dwords, 0, dwords, now, pipeline);
}

// ---- PROJECTL6_TABLE_BLOCK_CACHE ------------------------------------------------------------------------------------------
// PROJECTL6_TABLE_BLOCK_CACHE (default off; =1 on): the wide part of a table scan (past the first 64 dwords) and its T#
// pass are done per 64-dword block, and a block whose bytes were done before is skipped.
// Why: run 262 scanned ~22k wide graphics tables per 10 s and found only ~550 unchanged: a 2048-dword extent runs
// over the tables the title is still writing behind it, so the whole-table hash (by_table / by_bytes) nearly never
// repeats, while most 64-dword blocks of it do. table_scan_hash + _decode cost 700-2700 ms per frame (summed over
// the recording threads), much of it in g_table_seen_mutex and the T# lookups under image_owner_mutex.
// Exactness (the same rule the whole-table caches use, per block, plus a recheck they do not make):
//  - V#s: the wide part's rule does not depend on a V#'s position (only k >= 64), so a block of the same bytes yields
//    the same V#s. A block is kept (key: its 64-bit content hash, and g_table_seen_generation as read at the start of
//    that scan) only after its V#s' 2 MiB steps went into g_table_seen and their imports ran, and only when none of
//    its plausible V#s was left unimported (window_page_state 2). The set only grows within a generation (entries
//    leave only through forget_table_pages and the cap clear, both bump it), so in a later scan of the same
//    generation every step is already seen: no V# of the block is fresh, nothing would be imported for it, and its
//    plausible ones would only be retried (PROJECTL6_TABLE_RETRY) if unimported. A hit therefore rechecks each kept
//    plausible V#'s first and last byte (lock-free window_page_state) and is taken only when none is unimported;
//    otherwise the block is scanned in full as today. What a hit skips: the block's decode, its g_table_seen inserts
//    (all known to be present) and console_note_dispatch_base (the once-per-pipeline scratch-page log, which the
//    whole-table caches skip too). Its plausible count (`extra`) is returned as stored.
//  - T#s: PROJECTL6_TEXTURE_USED already skips a table whose hash was stamped within PROJECTL6_TEXTURE_USED_MS / 4; per block
//    the same bound holds: a block's T# addresses (the pass reads up to 4 dwords past the block, and where it starts
//    in the block, 0 or 4, is part of the key) had note_used / linger_named at most that long ago.
//  - Same race as the whole-table caches: a 64-bit hash collision, or a generation read just before a concurrent
//    forget_table_pages bumps it.
static bool pl6_table_block_cache() {
    static const bool on = [] {
        char v[4] = {};
        const bool enabled = pl6_env::GetA("PROJECTL6_TABLE_BLOCK_CACHE", v, sizeof v) && v[0] == '1';
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TABLE_BLOCK_CACHE: %s\n",
                     enabled ? "on (wide table scans skip 64-dword blocks done before)" : "off (whole-table scans)");
        return enabled;
    }();
    return on;
}
constexpr std::size_t kTableBlock = 64;       // dwords
constexpr std::size_t kTableBlockMax = 256;   // blocks of one scan kept (16384 dwords); the rest scanned as today
static std::uint64_t table_block_hash(const std::uint8_t* src, std::size_t from, std::size_t to, std::uint64_t seed) {
    std::uint64_t h = (0xcbf29ce484222325ull ^ seed) + std::uint64_t(to - from) * 0x9E3779B97F4A7C15ull;
    std::size_t k = from;
    for (; k + 2 <= to; k += 2) {
        std::uint64_t w;
        std::memcpy(&w, src + 4 * k, sizeof w);
        h = (h ^ w) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    if (k < to) {
        std::uint32_t w;
        std::memcpy(&w, src + 4 * k, sizeof w);
        h = (h ^ w) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    return h;
}
struct TableBlockEntry {
    std::uint64_t key = 0, gen = 0;
    std::uint32_t extra = 0, count = 0;  // plausible V#s of the block (all past the narrow part); `count` kept below
    std::uint64_t base[16] = {}, bytes[16] = {};
};
struct TableBlockCache {
    static constexpr std::size_t kSlots = 16384, kShards = 64;
    std::mutex shard[kShards];  // leaf
    TableBlockEntry slot[kSlots];
    std::atomic<std::uint64_t> hits{0}, misses{0};
};
static TableBlockCache& table_block_cache() {
    static TableBlockCache* c = new TableBlockCache;
    return *c;
}
static std::size_t table_block_slot(std::uint64_t key) {
    return std::size_t((key * 0x9E3779B97F4A7C15ull) >> 40) & (TableBlockCache::kSlots - 1);
}
// The T# pass per block (PROJECTL6_TABLE_BLOCK_CACHE): bit 0 of a stamped key is where the next block's pass starts (+4).
constexpr std::size_t kBlockStampSlots = 8192;
static std::atomic<std::uint64_t> g_block_stamp_key[kBlockStampSlots];
static std::atomic<std::uint64_t> g_block_stamp_tick[kBlockStampSlots];
static void stamp_table_blocks(const DeviceState& device, std::uint64_t table, const std::uint8_t* src,
                               std::size_t dwords, std::uint64_t now, std::uintptr_t pipeline) {
    std::size_t k = 0;
    for (std::size_t from = 0; from < dwords && k + 8 <= dwords; from += kTableBlock) {
        const std::size_t to = std::min(from + kTableBlock, dwords);
        if (k >= to) continue;
        const std::uint64_t key =
            table_block_hash(src, k, std::min(to + 4, dwords), 0x5354414d50ull + (k - from)) & ~std::uint64_t(1);
        const std::size_t slot = std::size_t((key * 0x9E3779B97F4A7C15ull) >> 51) & (kBlockStampSlots - 1);
        const std::uint64_t seen = g_block_stamp_key[slot].load(std::memory_order_relaxed);
        if ((seen & ~std::uint64_t(1)) == key &&
            now - g_block_stamp_tick[slot].load(std::memory_order_relaxed) < pl6_texture_used_stamp_ms()) {
            k = to + 4 * std::size_t(seen & 1);
            continue;
        }
        k = stamp_table_range(device, table, src, dwords, k, to, now, pipeline);
        g_block_stamp_key[slot].store(key | (k > to ? 1 : 0), std::memory_order_relaxed);
        g_block_stamp_tick[slot].store(now, std::memory_order_relaxed);
    }
}

static void pl6_texture_lookup_start();  // PROJECTL6_TEXTURE_LOOKUP (below)

// PROJECTL6_RESIDENT_HEAP step 3: a list records a draw (graphics) or dispatch with tables under `pipeline`
// (CommandList import_graphics_tables / import_compute_tables). Marks the interval to the next ExecuteCommandLists.
void console_note_program(std::uintptr_t pipeline, bool graphics) {
    if (!resident_heap_on()) return;
    const int k = resident_program_class(pipeline);
    g_resident_interval.fetch_or(k == 1 ? 1u : k == 2 ? 2u : 4u, std::memory_order_relaxed);
    if (!graphics) return;
    const DWORD tid = GetCurrentThreadId();
    ResidentGfxSlot& slot = g_resident_gfx[(tid * 2654435761u) >> 26];
    slot.tid.store(tid, std::memory_order_relaxed);
    slot.pipeline.store(pipeline, std::memory_order_relaxed);
}

// The graphics PSO the calling thread's list draws with (console_note_program), or 0.
static std::uintptr_t resident_graphics_pipeline() {
    if (!resident_heap_on()) return 0;
    const DWORD tid = GetCurrentThreadId();
    const ResidentGfxSlot& slot = g_resident_gfx[(tid * 2654435761u) >> 26];
    return slot.tid.load(std::memory_order_relaxed) == tid ? slot.pipeline.load(std::memory_order_relaxed) : 0;
}

std::size_t console_import_table_buffers(std::uint64_t table, std::size_t dwords, std::uintptr_t pipeline,
                                         int* outcome) {
    if (outcome) *outcome = 0;
    DeviceState* device = DeviceState::console.load();
    if (!device || !device->arena.mapped || table >= device->arena.size) return 0;
    pl6_texture_lookup_start();  // once
    dwords = std::min<std::size_t>(dwords, std::size_t((device->arena.size - table) / 4));
    // PROJECTL6_COST_SPLIT: table_scan_hash / _lookup / _decode / _import.
    static constexpr pl6::frame_times::Extra kScanPhases[4] = {
        pl6::frame_times::kScanHash, pl6::frame_times::kScanLookup, pl6::frame_times::kScanDecode,
        pl6::frame_times::kScanImport};
    pl6::frame_times::PhaseSplit pl6_split{kScanPhases};
    // A table in a title-placed heap (this title's 38 MiB CBV_SRV_UAV heap is one) is read from the title's own
    // bytes: the arena copy is the mirror sync_placed_descriptor_heaps makes at each ExecuteCommandLists, so at record
    // time it still holds the previous submission's descriptors, and a table written since then read as zeros or as
    // the old V#s. Bounded by that heap's end. PROJECTL6_TABLE_SCAN_MIRROR=1 reads the arena mirror as before.
    static const bool title_copy = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_TABLE_SCAN_MIRROR", v, sizeof v) && v[0] == '1');
    }();
    const std::uint8_t* src = device->arena.mapped + table;
    if (title_copy) {
        std::lock_guard lock(g_placed_heaps_mutex);
        const std::uint8_t* at = device->arena.mapped + table;
        for (const PlacedHeap& h : g_placed_heaps)
            if (at >= h.arena && at < h.arena + h.bytes) {
                src = h.cpu + (at - h.arena);
                dwords = std::min<std::size_t>(dwords, std::size_t((h.arena + h.bytes - at) / 4));
                break;
            }
    }
    // A wide scan (more than the first 16 V#s) runs again only when the table's bytes or the seen set changed since
    // the last scan of that table, and not at all when a table at another VA with the same bytes was scanned since
    // the seen set last changed (V# bases are absolute: the same bytes import the same pages). Most tables are
    // scanned again and again with the same contents, and per-draw tables repeat at new VAs.
    constexpr std::size_t kNarrow = 64;
    struct Seen {
        std::uint64_t hash, gen;
        std::size_t extra;
        ULONGLONG retry;  // PROJECTL6_TABLE_RETRY: 0, or the tick from which a scan that left a V# unimported runs again
    };
    static std::mutex cache_mutex;
    static std::unordered_map<std::uint64_t, Seen> by_table;  // table VA -> its last scan
    static std::unordered_map<std::uint64_t, Seen> by_bytes;  // content hash -> its last scan
    const bool wide = dwords > kNarrow;
    std::uint64_t h = 0xcbf29ce484222325ull ^ dwords;
    std::uint64_t gen = 0;
    const ULONGLONG scan_now = GetTickCount64();
    const auto current = [&](const Seen& s) { return s.gen == gen && (!s.retry || scan_now < s.retry); };
    // The content hash, for narrow tables too (64 dwords at most): PROJECTL6_TEXTURE_USED throttles its T# pass by it.
    for (std::size_t k = 0; k + 2 <= dwords; k += 2) {
        std::uint64_t w;
        std::memcpy(&w, src + 4 * k, sizeof w);
        h = (h ^ w) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    // PROJECTL6_TEXTURE_USED: before the caches below return, so a table skipped as unchanged still marks its textures used.
    if (pl6_texture_used()) {
        if (wide && pl6_table_block_cache())  // PROJECTL6_TABLE_BLOCK_CACHE: per block, by the block's bytes
            stamp_table_blocks(*device, table, src, dwords, scan_now, pipeline);
        else
            stamp_table_textures(*device, table, src, dwords, h, scan_now, pipeline);
    }
    // PROJECTL6_RESIDENT_HEAP step 3: a graphics scan (pipeline 0) is attributed to the thread's PSO for the census.
    if (g_vram_census.active.load(std::memory_order_relaxed))
        vram_census_table(*device, table, src, dwords, h, pipeline ? pipeline : resident_graphics_pipeline());
    pl6_split.mark(1);
    if (wide) {
        gen = g_table_seen_generation.load(std::memory_order_relaxed);
        std::lock_guard lock(cache_mutex);
        if (by_table.size() > 65536) by_table.clear();
        if (by_bytes.size() > 65536) by_bytes.clear();
        const auto it = by_table.find(table);
        if (it != by_table.end() && it->second.hash == h && current(it->second)) {
            if (outcome) *outcome = 1;
            return it->second.extra;
        }
        const auto c = by_bytes.find(h);
        if (c != by_bytes.end() && current(c->second)) {
            by_table[table] = c->second;
            if (outcome) *outcome = 2;
            return c->second.extra;
        }
    }
    pl6_split.mark(2);
    if (outcome) *outcome = wide ? 3 : 0;
    // The descriptors to import, collected first: the seen set is then locked once per table, not once per V#.
    struct Found {
        std::size_t k;
        std::uint32_t d[4];
        std::uint64_t base, bytes;
        bool plausible, fresh;
    };
    std::vector<Found> found;
    std::size_t extra = 0;
    std::uint32_t d[4];
    const auto decode_at = [&](std::size_t k) {
        std::memcpy(d, src + 4 * k, sizeof d);
        if (!d[0] && !d[1]) return;
        if (d[3] >> 30) return;  // not a buffer descriptor (an image's TYPE is in the top bits)
        const std::uint64_t base = std::uint64_t(d[0]) | (std::uint64_t(d[1] & 0xffff) << 32);
        if (base < 0x10000 || base >= 0x7fff'0000'0000ull) return;
        // Past the first 16 only words that look like V#s (DST_SEL set, 4-byte aligned base) are taken.
        if (k >= kNarrow && (!(d[3] & 0xfff) || (base & 3))) return;
        // A base outside the title address window cannot be imported: skipped before it is remembered. Root tables
        // hold words that are not buffer descriptors (floats read as V#s, bases like 0x4cd034783424): each such
        // "buffer" of up to 64 MiB put 32 entries into the seen set, which is cleared at 65536, after which every
        // dispatch re-imported everything again (run 20: after Confirm the main thread spent one to two minutes in
        // bind_title_range's VirtualQuery walks under Dispatch, and the title stalled).
        if (device->title_window.size &&
            (base < device->title_window.base || base >= device->title_window.base + device->title_window.size))
            return;
        const std::uint32_t stride = (d[1] >> 16) & 0x3fff;
        std::uint64_t bytes = std::uint64_t(d[2]) * std::max<std::uint32_t>(stride, 1);
        bytes = std::clamp<std::uint64_t>(bytes, 1, std::uint64_t(64) << 20);
        // Only V#s that look like buffer descriptors are reported (G, run 104: about 90% of the lines were table
        // words that are not V#s): DST_SEL set, a 4-byte aligned base, and not the 64 MiB clamp of a wild size.
        // PROJECTL6_VSHARP_STRICT: and a FORMAT with valid DST_SELs (H2: the "V#s" 0x5b00000000 + 0x5c and 0x2d00000050 +
        // 0x1b of run 142 are small integers, word 3 with FORMAT 0; each took its pipeline's one miss line).
        const bool plausible = (d[3] & 0xfff) != 0 && (base & 3) == 0 && bytes < (std::uint64_t(64) << 20) &&
                               (!pl6_vsharp_strict() || vsharp_word3_plausible(d[3]));
        if (k >= kNarrow && plausible) ++extra;
        found.push_back(Found{k, {d[0], d[1], d[2], d[3]}, base, bytes, plausible, false});
    };
    // PROJECTL6_TABLE_BLOCK_CACHE: the wide part per 64-dword block, a block done before (same bytes, same seen generation,
    // no kept V# unimported now) taken from the cache; `blocks` holds this scan's other blocks, kept after the imports.
    const bool block_cache = wide && pl6_table_block_cache();
    const auto unimported_at = [&](std::uint64_t base, std::uint64_t bytes) {
        const std::uint64_t last = base + std::max<std::uint64_t>(bytes, 1) - 1;
        return device->window_page_state(base) == 2 || device->window_page_state(last) == 2;
    };
    struct BlockSpan {
        std::uint64_t key;
        std::size_t first, end;  // its V#s in `found`
    };
    BlockSpan blocks[kTableBlockMax];
    std::size_t block_count = 0;
    if (!block_cache) {
        for (std::size_t k = 0; k + 4 <= dwords; k += 4) decode_at(k);
    } else {
        TableBlockCache& cache = table_block_cache();
        std::size_t k = 0;
        for (; k < kNarrow && k + 4 <= dwords; k += 4) decode_at(k);
        std::uint64_t hits = 0, misses = 0;
        for (std::size_t from = kNarrow; from + 4 <= dwords; from += kTableBlock) {
            const std::size_t to = std::min(from + kTableBlock, dwords);
            const bool keep = block_count < kTableBlockMax;
            const std::uint64_t key = keep ? table_block_hash(src, from, to, 0) : 0;
            if (keep) {
                TableBlockEntry e;
                bool hit = false;
                {
                    const std::size_t i = table_block_slot(key);
                    std::lock_guard lock(cache.shard[i % TableBlockCache::kShards]);
                    if (cache.slot[i].key == key && cache.slot[i].gen == gen) {
                        e = cache.slot[i];
                        hit = true;
                    }
                }
                for (std::uint32_t j = 0; hit && pl6_table_retry() && j < e.count; ++j)
                    if (unimported_at(e.base[j], e.bytes[j])) hit = false;
                if (hit) {
                    extra += e.extra;
                    ++hits;
                    continue;
                }
                ++misses;
                blocks[block_count++] = {key, found.size(), 0};
            }
            for (std::size_t j = from; j + 4 <= to; j += 4) decode_at(j);
            if (keep) blocks[block_count - 1].end = found.size();
        }
        const std::uint64_t before = cache.hits.fetch_add(hits, std::memory_order_relaxed);
        cache.misses.fetch_add(misses, std::memory_order_relaxed);
        if (hits && std::bit_floor(before + hits) > before && before + hits >= 1024)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TABLE_BLOCK_CACHE: %llu block hits, %llu blocks scanned\n",
                         static_cast<unsigned long long>(before + hits),
                         static_cast<unsigned long long>(cache.misses.load(std::memory_order_relaxed)));
    }
    if (!found.empty()) {
        constexpr std::uint64_t step = kTableSeenStep;
        std::lock_guard lock(g_table_seen_mutex);
        for (Found& f : found) {
            // Only window pages are kept (2 MiB steps: 131072 cover the 256 GiB window), so this cap is never reached.
            if (g_table_seen.size() > (std::size_t(1) << 18)) {
                g_table_seen.clear();
                g_table_seen_generation.fetch_add(1, std::memory_order_relaxed);
            }
            for (std::uint64_t p = f.base & ~(step - 1); p < f.base + f.bytes; p += step)
                f.fresh |= g_table_seen.insert(p).second;
        }
    }
    pl6_split.mark(3);
    // PROJECTL6_TABLE_RETRY: the seen set is kept per 2 MiB step, but an import is clipped to the host region of its
    // address: one 64 KiB view (or a run of them) in the slot-31 GPU range. So a V# in a step some other V# made
    // "seen" was never imported, nor one whose first import failed before slot 31 mapped its page (H2, run 142:
    // table V# 0x458c3d9580 + 0x590 read the scratch page in 16 pipelines). Such a V# (first or last page in the
    // window, not imported) is imported anyway, at most once per 100 ms per page.
    const auto unimported = [&](const Found& f) {
        const std::uint64_t last = f.base + std::max<std::uint64_t>(f.bytes, 1) - 1;
        return device->window_page_state(f.base) == 2 || device->window_page_state(last) == 2;
    };
    const auto retry_due = [&](std::uint64_t va) {
        static std::mutex gate_mutex;
        static std::unordered_map<std::uint64_t, ULONGLONG> gate;  // 64 KiB page -> last retry
        std::lock_guard lock(gate_mutex);
        if (gate.size() > 65536) gate.clear();
        ULONGLONG& last = gate[va >> 16];
        if (last && scan_now - last < 100) return false;
        last = scan_now;
        return true;
    };
    bool incomplete = false;
    for (const Found& f : found) {
        const bool retry = !f.fresh && pl6_table_retry() && f.plausible && unimported(f);
        if (!f.fresh && !(retry && retry_due(f.base))) {
            if (retry) incomplete = true;
            if (f.plausible) console_note_dispatch_base(pipeline, f.base, f.bytes, "table V#", table, 4 * f.k, f.d);
            continue;
        }
        std::uint64_t size = f.bytes;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        const bool ok = device->untracked_buffer_at(f.base, size, buffer, offset);
        if (f.plausible && pl6_table_retry()) {
            if (unimported(f)) {
                incomplete = true;
                device->note_pending(f.base, f.bytes, "a table V#");
            } else if (retry) {
                device->pl6_log_imported("PROJECTL6_TABLE_RETRY", "a table V# in a 2 MiB step seen before", f.base, f.bytes);
            }
        }
        if (f.plausible) console_note_dispatch_base(pipeline, f.base, f.bytes, "table V#", table, 4 * f.k, f.d);
        static std::atomic<int> shown{0};
        if (!retry && shown.fetch_add(1) < 64) {
            float fl[8] = {};
            SIZE_T got = 0;
            ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(f.base), fl, sizeof fl, &got);
            std::fprintf(stderr, "[rt] d3d12: table V# at 0x%llx: %08x %08x %08x %08x base 0x%llx, %llu bytes -> %s "
                         "(window 0x%llx + 0x%llx) data %g %g %g %g %g %g %g %g\n",
                         static_cast<unsigned long long>(table + 4 * f.k), f.d[0], f.d[1], f.d[2], f.d[3],
                         static_cast<unsigned long long>(f.base), static_cast<unsigned long long>(f.bytes),
                         ok ? "imported" : "not title memory",
                         static_cast<unsigned long long>(device->title_window.base),
                         static_cast<unsigned long long>(device->title_window.size), fl[0], fl[1], fl[2], fl[3], fl[4],
                         fl[5], fl[6], fl[7]);
        }
    }
    // A scan that left a V# unimported is not cached for more than 100 ms (its table bytes do not change when slot 31
    // maps the page); the per-list graphics cache does not keep it at all (outcome 4).
    const ULONGLONG retry_at = incomplete ? scan_now + 100 : 0;
    if (incomplete && outcome) *outcome = 4;
    // PROJECTL6_TABLE_BLOCK_CACHE: this scan's blocks, after their imports, unless one of their plausible V#s is still
    // unimported (that block is scanned again next time, as the whole-table caches keep such a scan only 100 ms).
    if (block_count) {
        TableBlockCache& cache = table_block_cache();
        for (std::size_t b = 0; b < block_count; ++b) {
            TableBlockEntry e;
            e.key = blocks[b].key;
            e.gen = gen;
            bool complete = true;
            for (std::size_t i = blocks[b].first; i < blocks[b].end && complete; ++i) {
                const Found& f = found[i];
                if (!f.plausible) continue;
                if (pl6_table_retry() && unimported_at(f.base, f.bytes)) {
                    complete = false;
                } else if (e.count < 16) {
                    e.base[e.count] = f.base;
                    e.bytes[e.count] = f.bytes;
                    ++e.count;
                }
                ++e.extra;
            }
            if (!complete || e.extra != e.count) continue;
            const std::size_t i = table_block_slot(e.key);
            std::lock_guard lock(cache.shard[i % TableBlockCache::kShards]);
            cache.slot[i] = e;
        }
    }
    if (wide) {
        // Remembered after the scan (it was stored before it with 0 V#s, so a cached table reported none).
        std::lock_guard lock(cache_mutex);
        by_table[table] = {h, gen, extra, retry_at};
        by_bytes[h] = {h, gen, extra, retry_at};
    }
    return extra;
}


