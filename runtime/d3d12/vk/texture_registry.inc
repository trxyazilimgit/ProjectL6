// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 28509-28916):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: texture probe, lookup census, image owner lookup.
// Preceded by: d3d12/vk/e5_target.inc.
std::string console_texture_probe(std::uint64_t offset) {
    DeviceState* device = DeviceState::console.load();
    std::uint32_t t[8] = {};
    char buf[512];
    if (!device || !console_arena_peek(offset, t, sizeof t)) {
        std::snprintf(buf, sizeof buf, "T#@0x%llx: outside the arena", static_cast<unsigned long long>(offset));
        return buf;
    }
    pl6::gfx10::ImageWords words{};
    std::memcpy(words.data(), t, sizeof t);
    std::string out;
    std::snprintf(buf, sizeof buf, "T#@0x%llx %08x %08x %08x %08x %08x %08x %08x %08x",
                  static_cast<unsigned long long>(offset), t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
    out = buf;
    pl6::gfx10::Image image{};
    if (!pl6::gfx10::decode(words, image)) return out + ": not an image descriptor";
    bool exact = false;
    std::size_t by_address = 0;
    {
        pl6::DescriptorKey key{};
        std::memcpy(key.data(), t, 32);
        std::lock_guard lock(device->descriptor_mutex);
        exact = device->image_entries.count(key) != 0;
        by_address = device->image_keys.count(image.address);
    }
    std::snprintf(buf, sizeof buf,
                  ": address 0x%llx format %u %ux%u type %u mips %u/%u layers %u sw_mode %u swizzle %u%u%u%u; hash "
                  "table %s (%zu view(s) of that address)",
                  static_cast<unsigned long long>(image.address), image.format, image.width, image.height,
                  unsigned(image.type), image.mip_count, image.resource_mips, image.layer_count, (t[3] >> 20) & 0x1f,
                  unsigned(image.swizzle[0]), unsigned(image.swizzle[1]), unsigned(image.swizzle[2]),
                  unsigned(image.swizzle[3]),
                  exact ? "FOUND" : "MISSING (samples the fallback)", by_address);
    out += buf;
    ID3D12Resource* owner = nullptr;
    {
        std::lock_guard lock(image_owner_mutex());
        const auto it = image_owners().find(image.address);
        if (it != image_owners().end()) {
            owner = it->second;
            owner->AddRef();
        }
    }
    if (owner) {
        if (const Resource* r = Resource::from<Resource>(static_cast<IUnknown*>(owner));
            r && r->took_over_address(image.address))
            out += "; PROJECTL6_TEXTURE_REPLACE: an older texture's address, resolved to the newest texture placed at "
                   "the same title address";
        out += "; runtime texture: " + rt::d3d12_xs::texture_content(owner, 0);
        owner->Release();
    } else if (image.address >= (std::uint64_t(1) << 32) && image.address < device->next_image_address.load()) {
        out += "; a runtime image address with no live texture";
    } else {
        out += "; title address: " + rt::d3d12_xs::title_memory(image.address);
    }
    return out;
}

// ---- PROJECTL6_TEXTURE_LOOKUP ---------------------------------------------------------------------------------------------
// PROJECTL6_TEXTURE_LOOKUP (default on; =0 off; =<seconds>: the period, default 10): what the shaders' bindless T# lookups
// find. A translated shader finds a T# by its exact 8 words in the descriptor hash table (descriptor_table.h); a miss
// samples index 0, the fallback image, which is zeroed (BindlessSet::record_fallback_init): black, alpha 0. Every
// period a thread of its own reads the title's placed descriptor heaps (the title's bytes, as the next sync mirrors
// them), takes every 32-byte slot holding an image descriptor, and looks each distinct T# up as a shader would:
//   hit                  the exact words are filed;
//   fields differ        the texture at its address has views filed, but not with these words (a T# the title
//                        edited after the view was made: a mip clamp, a base level, a swizzle);
//   re-placed            the address is an older texture's that a newer one took over (PROJECTL6_TEXTURE_REPLACE) and
//                        none of its views could be filed again (a type it cannot take: cube, 3D against 2D, MSAA);
//   not filed            the texture is live, no view of it is filed at all;
//   released             a runtime image address with no live texture;
//   not ours             an address the runtime never gave (the title's own memory, or stale words).
// The heap also holds slots the title no longer uses, so the counts are an upper bound of what draws miss; the top
// missing T#s (by heap slots) name address, size, mips, format, the words that differ from a view filed at the same
// address, and the texture there. Read-only: no lookup, view or texture is changed.
namespace {
struct LookupCandidate {
    std::uint64_t address = 0, heap_offset = 0;
    std::uint32_t width = 0, height = 0, mips = 0, format = 0, type = 0;
    std::uint32_t slots = 0;
    int reason = 0;          // 0 hit, 1 fields differ, 2 re-placed, 3 not filed, 4 released, 5 not ours
    std::uint32_t diff = 0;  // bit i: word i differs from `nearest`
    std::uint32_t views = 0;  // views filed at the address
    pl6::DescriptorKey nearest{};  // of those, the one with the fewest words differing
};
constexpr const char* kLookupReason[6] = {"hit", "fields differ", "re-placed", "not filed", "released", "not ours"};
}  // namespace
static void texture_lookup_census() {
    DeviceState* device = DeviceState::console.load();
    if (!device) return;
    std::vector<std::pair<const std::uint8_t*, std::size_t>> heaps;
    {
        std::lock_guard lock(g_placed_heaps_mutex);
        for (const PlacedHeap& h : g_placed_heaps)
            if (h.cpu && h.bytes) heaps.emplace_back(h.cpu, h.bytes);
    }
    if (heaps.empty()) return;
    std::map<pl6::DescriptorKey, LookupCandidate> found;
    std::vector<std::uint8_t> chunk(std::size_t(1) << 20);
    std::uint64_t slots = 0, unreadable = 0;
    for (std::size_t hi = 0; hi < heaps.size(); ++hi) {
        const std::uint8_t* const cpu = heaps[hi].first;
        const std::size_t bytes = heaps[hi].second;
        for (std::size_t at = 0; at + 32 <= bytes; at += chunk.size()) {
            const std::size_t n = std::min(chunk.size(), bytes - at) & ~std::size_t(31);
            SIZE_T got = 0;
            if (!ReadProcessMemory(GetCurrentProcess(), cpu + at, chunk.data(), n, &got) || got != n) {
                ++unreadable;
                continue;
            }
            for (std::size_t o = 0; o + 32 <= n; o += 32) {
                pl6::gfx10::ImageWords words{};
                std::memcpy(words.data(), chunk.data() + o, 32);
                if ((words[3] >> 28) < 8) continue;  // TYPE: not an image
                pl6::gfx10::Image image{};
                if (!pl6::gfx10::decode(words, image)) continue;
                ++slots;
                pl6::DescriptorKey key{};
                std::memcpy(key.data(), words.data(), 32);
                LookupCandidate& c = found[key];
                if (!c.slots++) {
                    c.address = image.address;
                    c.heap_offset = std::uint64_t(hi) << 40 | std::uint64_t(at + o);
                    c.width = image.width;
                    c.height = image.height;
                    c.mips = image.mip_count;
                    c.format = image.format;
                    c.type = unsigned(image.type);
                }
            }
        }
    }
    // As a shader would: the exact words; else what the address has filed.
    // An address the runtime never gave is never filed (every filed key names a runtime image address): such words
    // (material constants and the like between the descriptors) are counted without a lookup.
    std::vector<std::pair<const pl6::DescriptorKey*, LookupCandidate*>> misses;
    const std::uint64_t runtime_end = device->next_image_address.load(std::memory_order_relaxed);
    const auto foreign = [runtime_end](std::uint64_t a) { return a < (std::uint64_t(1) << 32) || a >= runtime_end; };
    for (auto& [key, c] : found)
        if (foreign(c.address)) c.reason = 5;
    for (auto it = found.begin(); it != found.end();) {
        std::lock_guard lock(device->descriptor_mutex);  // short batches: the title files views meanwhile
        for (unsigned k = 0; k < 512 && it != found.end(); ++it) {
            LookupCandidate& c = it->second;
            if (c.reason == 5) continue;
            ++k;
            if (device->image_entries.count(it->first)) continue;
            const auto [first, last] = device->image_keys.equal_range(c.address);
            int best = 9;
            for (auto at = first; at != last; ++at) {
                std::uint32_t diff = 0;
                for (int w = 0; w < 8; ++w)
                    if (at->second[w] != it->first[w]) diff |= 1u << w;
                ++c.views;
                if (std::popcount(diff) < best) {
                    best = std::popcount(diff);
                    c.diff = diff;
                    c.nearest = at->second;
                }
            }
            if (c.views) c.reason = 1;
            misses.emplace_back(&it->first, &c);
        }
    }
    const auto owner_of = [](std::uint64_t address) {
        ID3D12Resource* owner = nullptr;
        std::lock_guard lock(image_owner_mutex());
        const auto it = image_owners().find(address);
        if (it != image_owners().end()) {
            owner = it->second;
            owner->AddRef();
        }
        return owner;
    };
    for (auto& [key, c] : misses) {
        if (c->reason == 1) continue;
        ID3D12Resource* owner = owner_of(c->address);
        if (!owner) {
            c->reason = 4;
            continue;
        }
        const Resource* r = Resource::from<Resource>(static_cast<IUnknown*>(owner));
        c->reason = r && r->took_over_address(c->address) ? 2 : 3;
        owner->Release();
    }
    // Released: whether a table scan named the address in the last 10 s (live: a draw or a dispatch still binds a
    // table holding it) and by what, whether PROJECTL6_TEXTURE_LINGER holds its image, and how it went.
    const ULONGLONG census_now = GetTickCount64();
    std::uint64_t rel_named = 0, rel_named_draw = 0, rel_named_compute = 0, rel_held = 0, rel_known = 0,
                  rel_registry = 0, rel_own = 0, rel_handed = 0, rel_lingered = 0;
    {
        std::vector<DeviceState::LingerSeen> held;
        device->linger_snapshot(held);
        std::unordered_set<std::uint64_t> held_at;
        for (const auto& h : held) held_at.insert(h.image_address);
        std::vector<std::pair<std::uint64_t, std::uintptr_t>> named;  // address, pipeline of the scans within 10 s
        {
            std::lock_guard lock(device->linger.mutex);
            for (const auto& [key, c] : misses) {
                if (c->reason != 4) continue;
                const auto na = device->linger.named_at.find(c->address);
                if (na != device->linger.named_at.end() && census_now - na->second.at < 10000)
                    named.emplace_back(c->address, na->second.pipeline);
            }
        }
        rel_named = named.size();
        for (const auto& [a, pipeline] : named) ++(pipeline ? rel_named_compute : rel_named_draw);
        for (const auto& [key, c] : misses) {
            if (c->reason != 4) continue;
            if (held_at.count(c->address)) ++rel_held;
            ReleasedImage gone;
            if (!find_released_image(c->address, gone)) continue;
            ++rel_known;
            ++(gone.title_placed ? rel_registry : rel_own);
            if (gone.handed_off) ++rel_handed;
            if (gone.lingered) ++rel_lingered;
        }
    }
    // PROJECTL6_TEXTURE_ALIAS_FIELDS (default on; =0 off): a title T# that differs from a view filed at its address only
    // in words 4-7 (DEPTH / last layer, MAX_MIP, ARRAY_PITCH, MIN_LOD_WARN / PERF_MOD, the metadata words), with the
    // same BASE_ARRAY, gets a set-0 entry under its own words: the view the filed T# has, of the same image. Words 0-3
    // (address, format, extent, swizzle, the mip range the sampler may use, type) are the same, so the texels the
    // shader can reach are the same; the title writes these words as 0 for textures whose layers, depth and mips are
    // not (runs 268/271: 3D 32x32x32 with DEPTH 0, a 53-layer array with last layer 0, 7-mip textures with MAX_MIP 0),
    // so on the console they cannot be what selects the texels. Before: the exact-key lookup missed and the shader
    // sampled the zeroed fallback.
    static const bool alias_on = pl6_on("PROJECTL6_TEXTURE_ALIAS_FIELDS");
    static std::uint64_t alias_filed = 0;  // census thread only
    std::uint64_t alias_now = 0, by_depth = 0, by_max_mip = 0, by_pitch = 0, by_w4_other = 0, by_w5_other = 0,
                  by_meta = 0, refused_base = 0, refused_low = 0, refused_owner = 0, refused_bind = 0;
    if (alias_on)
        for (const auto& [key, c] : misses) {
            if (c->reason != 1) continue;
            const pl6::DescriptorKey& k = *key;
            const pl6::DescriptorKey& n = c->nearest;
            if (c->diff & 0x0f) {
                ++refused_low;
                continue;
            }
            if (((k[4] ^ n[4]) >> 16 & 0x1fff) != 0) {  // BASE_ARRAY: another first layer, another view
                ++refused_base;
                continue;
            }
            pl6::gfx10::ImageWords filed{}, title{};
            for (int w = 0; w < 8; ++w) {
                filed[w] = n[w];
                title[w] = k[w];
            }
            pl6::gfx10::Image image{};
            if (!pl6::gfx10::decode(filed, image)) {
                ++refused_bind;
                continue;
            }
            ID3D12Resource* owner = owner_of(c->address);
            const Resource* r = owner ? Resource::from<Resource>(static_cast<IUnknown*>(owner)) : nullptr;
            VkImage vk_image = VK_NULL_HANDLE;
            bool storage = false;
            if (r) {
                std::lock_guard lock(device->descriptor_mutex);
                const auto e = device->image_entries.find(n);
                if (e != device->image_entries.end()) {
                    vk_image = e->second.image;
                    storage = e->second.storage != VK_NULL_HANDLE;
                }
            }
            if (!r || !vk_image || vk_image != r->image()) {  // the filed view is another image's, or the owner went
                ++refused_owner;
                if (owner) owner->Release();
                continue;
            }
            const bool bound = device->bind_image(title, image, r->image(), r->format(), r->aspects(), storage,
                                                  r->has_view_format_list(), r->r9g9b9e5_as_r32_uint(), r->e5_views());
            owner->Release();
            if (!bound) {
                ++refused_bind;
                continue;
            }
            ++alias_now;
            const std::uint32_t d4 = k[4] ^ n[4], d5 = k[5] ^ n[5];
            if (d4 & 0x1fff) ++by_depth;
            if (d4 & ~0x1fff1fffu) ++by_w4_other;
            if (d5 & 0xf0) ++by_max_mip;
            if (d5 & 0x0f) ++by_pitch;
            if (d5 & ~0xffu) ++by_w5_other;
            if ((k[6] ^ n[6]) | (k[7] ^ n[7])) ++by_meta;
        }
    alias_filed += alias_now;
    std::uint64_t keys[6] = {}, weight[6] = {};
    for (const auto& [key, c] : found) {
        ++keys[c.reason];
        weight[c.reason] += c.slots;
    }
    std::uint64_t missing_keys = 0, missing_slots = 0;
    for (int r = 1; r < 6; ++r) {
        missing_keys += keys[r];
        missing_slots += weight[r];
    }
    const auto u = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TEXTURE_LOOKUP: T# lookups %llu (%llu heap slots in %zu heap(s)%s), "
                 "hits %llu (%llu slots), miss %llu (%llu slots; by reason T#s/slots: fields differ %llu/%llu, "
                 "re-placed %llu/%llu, not filed %llu/%llu, released %llu/%llu, not ours %llu/%llu), black/fallback "
                 "served %llu "
                 "(every miss samples the zeroed fallback)\n",
                 u(found.size()), u(slots), heaps.size(), unreadable ? ", some MiB unreadable" : "", u(keys[0]),
                 u(weight[0]), u(missing_keys), u(missing_slots), u(keys[1]), u(weight[1]), u(keys[2]), u(weight[2]),
                 u(keys[3]), u(weight[3]), u(keys[4]), u(weight[4]), u(keys[5]), u(weight[5]), u(missing_keys));
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TEXTURE_LOOKUP released: %llu T#s, %llu named by a table scan in the last "
                 "10 s (live: %llu by a draw's, %llu by a dispatch's), %llu with the image held by PROJECTL6_TEXTURE_LINGER; "
                 "%llu in the release table: %llu slot-133 (the registry let it go last), %llu the title's own "
                 "Release, %llu address handed to a newer texture, %llu lingered when released\n",
                 u(keys[4]), u(rel_named), u(rel_named_draw), u(rel_named_compute), u(rel_held), u(rel_known),
                 u(rel_registry), u(rel_own), u(rel_handed), u(rel_lingered));
    if (alias_on)
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TEXTURE_ALIAS_FIELDS: %llu aliases filed now, %llu in all (by differing "
                     "field: depth/last layer %llu, MAX_MIP %llu, ARRAY_PITCH %llu, word 4 other %llu, word 5 other "
                     "%llu, words 6-7 %llu); refused: BASE_ARRAY differs %llu, words 0-3 differ %llu, owner gone or "
                     "another image's view %llu, no view made %llu\n",
                     u(alias_now), u(alias_filed), u(by_depth), u(by_max_mip), u(by_pitch), u(by_w4_other),
                     u(by_w5_other), u(by_meta), u(refused_base), u(refused_low), u(refused_owner), u(refused_bind));
    std::sort(misses.begin(), misses.end(),
              [](const auto& a, const auto& b) { return a.second->slots > b.second->slots; });
    // The top of each real reason ("not ours" are not T#s), 6 each, by heap slots.
    unsigned shown[6] = {};
    std::size_t i = 0;
    for (const auto& [key, cand] : misses) {
        const pl6::DescriptorKey& k = *key;
        const LookupCandidate& c = *cand;
        if (c.reason == 5 || shown[c.reason] >= 6) continue;
        ++shown[c.reason];
        ++i;
        std::string there = "none";
        if (ID3D12Resource* owner = owner_of(c.address)) {
            there = rt::d3d12_xs::texture_content(owner, 0);
            owner->Release();
        }
        if (c.reason == 4) {
            // What went, when and how; and whether a draw's or dispatch's table scan named it lately (PROJECTL6_TEXTURE_USED
            // with PROJECTL6_TEXTURE_LINGER files the last scan naming an address with no owner): live, not a stale slot.
            const ULONGLONG now = GetTickCount64();
            ReleasedImage gone;
            char what[320];
            if (find_released_image(c.address, gone))
                std::snprintf(what, sizeof what, "released %.1f s ago: %ux%u mips %u format %u, %s%s%s",
                              double(now - gone.tick) / 1000.0, gone.width, gone.height, gone.mips, gone.format,
                              gone.title_placed ? "a slot-133 texture (the registry let it go last)"
                                                : "not slot-133 (the title's own Release)",
                              gone.lingered ? ", image kept by PROJECTL6_TEXTURE_LINGER" : "",
                              gone.handed_off ? ", its address handed to a newer texture" : "");
            else
                std::snprintf(what, sizeof what, "released (not in the release table: long ago)");
            there = what;
            DeviceState::LingerState::Named named{};
            {
                std::lock_guard lock(device->linger.mutex);
                const auto na = device->linger.named_at.find(c.address);
                if (na != device->linger.named_at.end()) named = na->second;
            }
            there += named.at ? "; named by a table scan " + std::to_string((now - named.at) / 1000) + " s ago (" +
                                    (named.pipeline ? console_compute_name(named.pipeline) : std::string("a draw")) +
                                    ", live)"
                              : "; no table scan named it (PROJECTL6_TEXTURE_LINGER files that)";
        }
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TEXTURE_LOOKUP miss #%zu: %s, %u heap slot(s) (heap %llu +0x%llx), "
                     "address 0x%llx %ux%u mips %u format %u type %u, words %08x %08x %08x %08x %08x %08x %08x %08x, "
                     "%u view(s) filed at the address, nearest %08x %08x %08x %08x %08x %08x %08x %08x (words "
                     "differing: mask 0x%02x); texture there: %s\n", i, kLookupReason[c.reason], c.slots,
                     u(c.heap_offset >> 40), u(c.heap_offset & ((std::uint64_t(1) << 40) - 1)), u(c.address), c.width,
                     c.height, c.mips, c.format, c.type, k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], c.views,
                     c.nearest[0], c.nearest[1], c.nearest[2], c.nearest[3], c.nearest[4], c.nearest[5],
                     c.nearest[6], c.nearest[7], c.diff, there.c_str());
    }
}
// Started by the first table scan (console_import_table_buffers); runs for the process.
static void pl6_texture_lookup_start() {
    static std::atomic<bool> started{false};
    if (started.load(std::memory_order_relaxed) || started.exchange(true)) return;
    const unsigned seconds = pl6_texture_lookup_period();
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TEXTURE_LOOKUP: %s\n",
                 seconds ? "on (the placed heaps' T#s looked up every PROJECTL6_TEXTURE_LOOKUP s, default 10)" : "off");
    if (!seconds) return;
    std::thread([seconds] {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);  // the title's threads first
        for (;;) {
            Sleep(DWORD(seconds) * 1000);
            texture_lookup_census();
        }
    }).detach();
}

// PROJECTL6_FRAME_DUMP_PROBE: the live texture at a T# image address (AddRef'd; the caller releases it), or null; its
// VkFormat in *vk_format.
ID3D12Resource* console_image_owner(std::uint64_t address, int* vk_format) {
    ID3D12Resource* owner = nullptr;
    {
        std::lock_guard lock(image_owner_mutex());
        const auto it = image_owners().find(address);
        if (it != image_owners().end()) {
            owner = it->second;
            owner->AddRef();
        }
    }
    if (vk_format) {
        const Resource* r = owner ? Resource::from<Resource>(static_cast<IUnknown*>(owner)) : nullptr;
        *vk_format = r ? int(r->format()) : 0;
    }
    return owner;
}

