// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 30490-30824):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: fault scan and fault reports.
// Preceded by: d3d12/vk/presenter_bindless.inc.
// ---- PROJECTL6_FAULT_SCAN: where a faulting address came from -------------------------------------------------------
// A translated shader adds heap_base to every VA outside the title window (host_addr), so a GPU read of an address
// that is in no import and past the arena (runs 80..92: 0xa1e499b3000 and others, a different one each run) is
// heap_base + a VA the shader took from memory: a buffer descriptor's (V#) 48-bit base, or a raw 64-bit pointer.
// The shaders running then (lib_cs_01462, 01456, 01842: V#s from the root table at s4 and from the bindless heap at
// s6) read those from a title-placed shader-visible heap's arena mirror, which sync_placed_descriptor_heaps
// refreshes from the title's copy only at ExecuteCommandLists. After a device fault this scans every placed heap's
// arena mirror (what the GPU read) and title copy (what the title wrote), and then the whole arena (the shaders
// load every V# from 32-bit table and heap addresses, all in the arena), for 16-byte records that reach the fault
// as a V#: a buffer access is base + a 32-bit offset (buffer_address), so base <= VA < base + min(4 GiB + 64 KiB,
// num_records * max(stride, 1) + 64 KiB), num_records != 0; and for 8-byte words within 64 MiB below the VA (raw
// pointers). It also counts the 32-byte slots where a mirror and its title copy differ. Run 93: no V# within 64 MiB
// below the fault in any placed heap and no slot differing, so the window is now the full 32-bit reach. It runs
// only once the device is lost: on by default, PROJECTL6_FAULT_SCAN=0 off.
namespace {
int fault_scan_mode() {
    char v[4] = {};
    if (!pl6_env::GetA("PROJECTL6_FAULT_SCAN", v, sizeof v)) return 1;
    return v[0] == '0' ? 0 : 1;
}

struct FaultScanHit {
    std::uint64_t offset;
    std::uint32_t w[4];
    bool pointer;  // an 8-byte word in the range; else a V# whose base is
    std::uint64_t distance;  // V#: va - base; pointer: hi - word (smaller is closer; the hits kept are the closest)
};

// A V# whose access can reach `va` (see the top of this section).
// Only records shaped like a buffer V#: TYPE (word 3 bits 31:30) 0, which an image descriptor (TYPE 8..15 in
// bits 31:28) never has, and a nonzero DST_SEL (word 3 bits 11:0), which every real buffer V# has.
inline bool fault_scan_reaches(std::uint32_t w0, std::uint32_t w1, std::uint32_t w2, std::uint32_t w3,
                               std::uint64_t va) {
    if (!w2 || (w3 >> 30) || !(w3 & 0xfffu)) return false;
    const std::uint64_t base = std::uint64_t(w0) | (std::uint64_t(w1 & 0xffffu) << 32);
    if (base > va) return false;
    const std::uint64_t stride = (w1 >> 16) & 0x3fffu;
    const std::uint64_t reach =
        std::min<std::uint64_t>((std::uint64_t(1) << 32), std::uint64_t(w2) * (stride ? stride : 1)) + 0x10000;
    return va - base < reach;
}

// `va`: the fault's VA (V#s that reach it); [lo, hi): the range for raw pointers.
// SEH (a title copy may be gone): false when the memory faulted part way. No objects with destructors here.
bool fault_scan_bytes(const volatile std::uint8_t* p, std::size_t bytes, std::uint64_t va, std::uint64_t lo,
                      std::uint64_t hi, FaultScanHit* hits, std::size_t max_hits, std::size_t* found) {
    __try {
        const auto* w = reinterpret_cast<const volatile std::uint32_t*>(p);
        const std::size_t records = bytes / 16;
        for (std::size_t r = 0; r < records; ++r) {
            const std::uint32_t w0 = w[r * 4], w1 = w[r * 4 + 1], w2 = w[r * 4 + 2], w3 = w[r * 4 + 3];
            const std::uint64_t q0 = std::uint64_t(w0) | (std::uint64_t(w1) << 32);
            const std::uint64_t q1 = std::uint64_t(w2) | (std::uint64_t(w3) << 32);
            const bool vsharp = fault_scan_reaches(w0, w1, w2, w3, va);
            const bool p0 = q0 >= lo && q0 < hi, p1 = q1 >= lo && q1 < hi;
            if (!vsharp && !p0 && !p1) continue;
            const std::uint64_t distance = vsharp ? va - (std::uint64_t(w0) | (std::uint64_t(w1 & 0xffffu) << 32))
                                                  : hi - (p0 ? q0 : q1);
            std::size_t at = std::min(*found, max_hits);  // insertion into the closest max_hits, sorted
            while (at && hits[at - 1].distance > distance) {
                if (at < max_hits) hits[at] = hits[at - 1];
                --at;
            }
            if (at < max_hits) {
                FaultScanHit& h = hits[at];
                h.offset = std::uint64_t(r) * 16 + (!vsharp && !p0 ? 8 : 0);
                h.w[0] = w0, h.w[1] = w1, h.w[2] = w2, h.w[3] = w3;
                h.pointer = !vsharp;
                h.distance = distance;
            }
            ++*found;
        }
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

// The number of 32-byte slots where a and b differ, and the first `max_first` of them. SEH as above.
bool fault_scan_diff(const volatile std::uint8_t* a, const volatile std::uint8_t* b, std::size_t bytes,
                     std::uint64_t* first, std::size_t max_first, std::size_t* differing) {
    __try {
        const auto* x = reinterpret_cast<const volatile std::uint64_t*>(a);
        const auto* y = reinterpret_cast<const volatile std::uint64_t*>(b);
        for (std::size_t s = 0; s < bytes / 32; ++s) {
            bool same = true;
            for (int k = 0; k < 4; ++k) same = same && x[s * 4 + k] == y[s * 4 + k];
            if (same) continue;
            if (*differing < max_first) first[*differing] = std::uint64_t(s) * 32;
            ++*differing;
        }
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool fault_scan_read16(const volatile std::uint8_t* p, std::uint32_t* out) {
    __try {
        const auto* w = reinterpret_cast<const volatile std::uint32_t*>(p);
        for (int k = 0; k < 4; ++k) out[k] = w[k];
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

void fault_scan_region(const char* what, std::size_t heap, const volatile std::uint8_t* p, std::size_t bytes,
                       std::uint64_t va, std::uint64_t lo, std::uint64_t hi, const volatile std::uint8_t* other) {
    FaultScanHit hits[8];
    std::size_t found = 0;
    const bool ok = fault_scan_bytes(p, bytes, va, lo, hi, hits, std::size(hits), &found);
    std::fprintf(stderr, "[rt] vulkan:   fault scan: %s of placed heap %zu: %zu record(s) point there%s\n", what,
                 heap, found, ok ? "" : " (the memory faulted part way)");
    for (std::size_t i = 0; i < std::min(found, std::size(hits)); ++i) {
        const FaultScanHit& h = hits[i];
        const std::uint64_t at = h.offset & ~std::uint64_t(15);
        std::uint32_t o[4] = {};
        const bool other_ok = other && fault_scan_read16(other + at, o);
        const std::uint64_t base = std::uint64_t(h.w[0]) | (std::uint64_t(h.w[1] & 0xffffu) << 32);
        std::fprintf(stderr, "[rt] vulkan:     +0x%llx (slot %llu +0x%llx): %s %08x %08x %08x %08x (as a V#: base 0x%llx, "
                             "records %u, fault 0x%llx past it); the other copy there: %s %08x %08x %08x %08x\n",
                     static_cast<unsigned long long>(h.offset),
                     static_cast<unsigned long long>(h.offset / kDescriptorSize),
                     static_cast<unsigned long long>(h.offset % kDescriptorSize), h.pointer ? "pointer" : "V#",
                     h.w[0], h.w[1], h.w[2], h.w[3], static_cast<unsigned long long>(base), h.w[2],
                     static_cast<unsigned long long>(h.pointer ? 0 : h.distance), !other_ok ? "unreadable" : std::memcmp(o, h.w, sizeof o) ? "DIFFERENT" : "same", o[0], o[1],
                     o[2], o[3]);
    }
}

std::vector<PlacedHeap> placed_heaps_for_report() {
    // Without the lock when a thread holds it: the device is lost, and a mirror copy may be stuck mid-way.
    std::unique_lock lock(g_placed_heaps_mutex, std::try_to_lock);
    return g_placed_heaps;
}

// One faulting address (VK_EXT_device_fault, a read or write of an invalid address).
void fault_scan_address(DeviceState* d, std::uint64_t at, std::uint64_t precision) {
    static const int mode = fault_scan_mode();
    if (!mode || !d || !d->arena.address || !d->arena.mapped || at < d->arena.address) return;
    if (!precision) precision = 1;
    const std::uint64_t va = (at & ~(precision - 1)) - d->arena.address;
    const std::uint64_t slack = std::uint64_t(64) << 20;
    const std::uint64_t lo = va > slack ? va - slack : 0, hi = va + precision;
    std::fprintf(stderr, "[rt] vulkan:   fault scan (PROJECTL6_FAULT_SCAN): V#s whose 32-bit reach covers VA 0x%llx, and "
                         "8-byte words in VA 0x%llx..0x%llx (heap_base + VA is the fault)\n",
                 static_cast<unsigned long long>(va), static_cast<unsigned long long>(lo),
                 static_cast<unsigned long long>(hi));
    const std::vector<PlacedHeap> heaps = placed_heaps_for_report();
    for (std::size_t i = 0; i < heaps.size(); ++i) {
        const PlacedHeap& h = heaps[i];
        std::fprintf(stderr, "[rt] vulkan:   placed heap %zu: title 0x%llx, arena VA 0x%llx + 0x%zx\n", i,
                     static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(h.cpu)),
                     static_cast<unsigned long long>(h.arena - d->arena.mapped), h.bytes);
        fault_scan_region("arena mirror (what the GPU reads)", i, h.arena, h.bytes, va, lo, hi, h.cpu);
        fault_scan_region("title copy (what the title wrote)", i, h.cpu, h.bytes, va, lo, hi, h.arena);
    }
    {
        FaultScanHit hits[8];
        std::size_t found = 0;
        const bool ok = fault_scan_bytes(d->arena.mapped, std::size_t(d->arena.size), va, lo, hi, hits,
                                         std::size(hits), &found);
        std::fprintf(stderr, "[rt] vulkan:   fault scan: the whole arena (0x%llx bytes): %zu record(s)%s\n",
                     static_cast<unsigned long long>(d->arena.size), found, ok ? "" : " (faulted part way)");
        for (std::size_t k = 0; k < std::min(found, std::size(hits)); ++k)
            std::fprintf(stderr, "[rt] vulkan:     arena VA 0x%llx: %s %08x %08x %08x %08x (V# base 0x%llx, stride %u; "
                                 "closeness 0x%llx)\n",
                         static_cast<unsigned long long>(hits[k].offset), hits[k].pointer ? "pointer" : "V#",
                         hits[k].w[0], hits[k].w[1], hits[k].w[2], hits[k].w[3],
                         static_cast<unsigned long long>(hits[k].w[0] |
                                                         (std::uint64_t(hits[k].w[1] & 0xffffu) << 32)),
                         (hits[k].w[1] >> 16) & 0x3fffu, static_cast<unsigned long long>(hits[k].distance));
    }
}

// Once per fault report: how far each placed heap's arena mirror is from the title's copy.
void fault_scan_mirrors(DeviceState* d) {
    static const int mode = fault_scan_mode();
    if (!mode || !d || !d->arena.mapped) return;
    const std::vector<PlacedHeap> heaps = placed_heaps_for_report();
    for (std::size_t i = 0; i < heaps.size(); ++i) {
        const PlacedHeap& h = heaps[i];
        std::uint64_t first[8] = {};
        std::size_t differing = 0;
        const bool ok = fault_scan_diff(h.arena, h.cpu, h.bytes, first, std::size(first), &differing);
        std::fprintf(stderr, "[rt] vulkan:   placed heap %zu (arena VA 0x%llx + 0x%zx): %zu of %zu 32-byte slots differ "
                             "between the arena mirror and the title's copy%s%s",
                     i, static_cast<unsigned long long>(h.arena - d->arena.mapped), h.bytes, differing,
                     h.bytes / 32, ok ? "" : " (the title copy faulted part way)", differing ? "; first at" : "");
        for (std::size_t k = 0; k < std::min(differing, std::size(first)); ++k)
            std::fprintf(stderr, " +0x%llx", static_cast<unsigned long long>(first[k]));
        std::fputc('\n', stderr);
    }
}

// PROJECTL6_TABLE_DRIFT at the fault: every watched record still open (recorded, or submitted and not known to have run),
// its slots at record time against the title's bytes and the arena mirror (what the GPU read) now.
void table_drift_fault_report(DeviceState* d) {
    if (!pl6_table_drift() || !d || !d->arena.mapped) return;
    std::unique_lock drift(g_drift_mutex, std::try_to_lock);  // the device is lost: a holder may be stuck
    const std::vector<PlacedHeap> heaps = placed_heaps_for_report();
    unsigned open = 0, shown = 0, differ = 0;
    for (const DriftEntry& e : g_drift) {
        if (e.state == 0) continue;
        ++open;
        for (std::uint32_t t = 0; t < e.tables; ++t) {
            const std::uint8_t* at = d->arena.mapped + e.table_va[t];
            const PlacedHeap* h = nullptr;
            for (const PlacedHeap& x : heaps)
                if (at >= x.arena && at < x.arena + x.bytes) h = &x;
            if (!h) continue;
            const std::size_t off = std::size_t(at - h->arena);
            for (std::uint32_t s = 0; s < e.slots[t]; ++s) {
                const std::size_t o = e.offset[t][s];
                if (off + o + 16 > h->bytes) continue;
                std::uint8_t mirror[16], title[16];
                std::memcpy(mirror, h->arena + off + o, 16);
                std::memcpy(title, h->cpu + off + o, 16);
                const bool m = std::memcmp(mirror, e.data[t][s], 16) != 0, c = std::memcmp(title, e.data[t][s], 16) != 0;
                if (!m && !c) continue;
                ++differ;
                if (shown++ >= 64) continue;
                std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_TABLE_DRIFT at the fault: %s #%llu (%s, list %p) table s%u 0x%x "
                             "+0x%zx: %s at record, mirror %s%s, title %s%s; submitted ticket before %llu after %llu\n",
                             console_pipeline_info(e.pipeline).c_str(), static_cast<unsigned long long>(e.seq),
                             e.state == 1 ? "recorded, not submitted" : "submitted", e.list, unsigned(e.table_word[t]),
                             e.table_va[t], o, drift_words(e.data[t][s]).c_str(), drift_words(mirror).c_str(),
                             m ? " (DIFFERENT)" : "", drift_words(title).c_str(), c ? " (DIFFERENT)" : "",
                             static_cast<unsigned long long>(e.ticket_before),
                             static_cast<unsigned long long>(e.ticket_after));
            }
        }
    }
    std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_TABLE_DRIFT at the fault: %u open records, %u slots differ from their "
                 "record-time words%s; so far %llu records, %llu certain drifts, %llu uncertain\n", open, differ,
                 drift.owns_lock() ? "" : " (read without the lock)",
                 static_cast<unsigned long long>(g_drift_recorded), static_cast<unsigned long long>(g_drift_certain),
                 static_cast<unsigned long long>(g_drift_open_changed));
}

// PROJECTL6_DRAW_RECORD at the fault: for each draw or dispatch the GPU was in (the breadcrumbs: the sampler's oldest
// unfinished command, the started and unfinished one), its record-time fingerprint against the title's bytes and the
// arena mirror (what the GPU reads) now. `targets`: the faulting addresses as heap_base-relative VAs (V# bases are
// such VAs), to name the V#s of the table that reach them. The question it answers: were the slots already
// non-descriptor data when the draw was recorded (record = mirror, a V# there reaches the fault), or did the mirror
// change after (record != mirror)?
void draw_record_fault_report(DeviceState* d, const std::uint64_t* targets, std::size_t target_count) {
    if (!pl6_draw_record_on() || !d || !d->arena.mapped || !g_rec) return;
    std::uint32_t crumb_ids[32];
    const std::size_t n = pl6::gpu_checkpoints::inflight_crumbs(crumb_ids, std::size(crumb_ids));
    const std::vector<PlacedHeap> heaps = placed_heaps_for_report();
    pl6::VulkanContext* context = d->context ? d->context.get() : nullptr;
    const std::uint64_t submitted = context ? context->submitted_retire_ticket() : 0;
    const std::uint64_t gen_now = g_heap_sync_gen.load(), give_ups_now = g_heap_give_ups.load();
    std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_DRAW_RECORD at the fault: %zu command(s) the GPU was in; %llu records "
                 "made, retire ticket %llu submitted, %llu heap syncs, %llu heap-wait give-ups so far\n", n,
                 static_cast<unsigned long long>(g_rec_next.load()), static_cast<unsigned long long>(submitted),
                 static_cast<unsigned long long>(gen_now), static_cast<unsigned long long>(give_ups_now));
    for (std::size_t c = 0; c < n; ++c) {
        const std::uint32_t crumb = crumb_ids[c];
        const std::uint32_t rec = pl6::gpu_checkpoints::crumb_record(crumb);
        const std::string what = pl6::gpu_checkpoints::crumb_text(crumb) +
                                 pl6::gpu_checkpoints::crumb_args_text(crumb);
        const DrawRec* e = rec ? &g_rec[rec & (g_rec_size - 1)] : nullptr;
        if (!e || e->id.load(std::memory_order_acquire) != rec) {
            std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_DRAW_RECORD: breadcrumb %s: %s\n", what.c_str(),
                         rec ? "its record was overwritten (PROJECTL6_DRAW_RECORD_RING is too small for the GPU's lag)"
                             : "no record (not a draw or dispatch of a command list)");
            continue;
        }
        std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_DRAW_RECORD: breadcrumb %s: record #%u %s (%s%s), recorded at retire "
                     "ticket %llu, %llu heap syncs ago, %llu heap-wait give-ups since (0: the mirror cannot have "
                     "changed under submitted work while the wait was on), %u root table(s)\n", what.c_str(), rec,
                     console_pipeline_info(e->pipeline).c_str(), e->compute ? "dispatch" : "draw",
                     e->mesh ? ", mesh" : "", static_cast<unsigned long long>(e->ticket),
                     static_cast<unsigned long long>(gen_now - e->gen),
                     static_cast<unsigned long long>(give_ups_now - e->give_ups), unsigned(e->tables));
        for (std::uint32_t t = 0; t < e->tables && t < kRecTables; ++t) {
            const std::uint8_t* at = d->arena.mapped + e->table_va[t];
            const PlacedHeap* h = nullptr;
            for (const PlacedHeap& x : heaps)
                if (at >= x.arena && at < x.arena + x.bytes) h = &x;
            if (!h) {
                std::fprintf(stderr, "[rt] vulkan:     table s%u VA 0x%x: no longer in a placed heap\n",
                             unsigned(e->word[t]), e->table_va[t]);
                continue;
            }
            const std::size_t off = std::size_t(at - h->arena);
            const std::size_t span = std::min<std::size_t>(e->hashed[t], h->bytes - off);
            std::uint64_t title_hash = 0, mirror_hash = 0;
            const bool title_ok = rec_hash(h->cpu + off, span, &title_hash);
            const bool mirror_ok = rec_hash(h->arena + off, span, &mirror_hash);
            std::fprintf(stderr, "[rt] vulkan:     table s%u VA 0x%x (heap slot %zu), first %zu bytes: hash at record "
                         "%016llx, title now %016llx (%s), mirror now %016llx (%s)\n", unsigned(e->word[t]),
                         e->table_va[t], off / kDescriptorSize, span, static_cast<unsigned long long>(e->hash[t]),
                         static_cast<unsigned long long>(title_hash),
                         !title_ok ? "unreadable" : title_hash == e->hash[t] ? "SAME" : "CHANGED",
                         static_cast<unsigned long long>(mirror_hash),
                         !mirror_ok ? "unreadable" : mirror_hash == e->hash[t] ? "SAME" : "CHANGED");
            for (std::uint32_t s = 0; s < e->slots[t] && s < kRecSlots; ++s) {
                const std::size_t o = e->offset[t][s];
                std::uint8_t title[16] = {}, mirror[16] = {};
                const bool tr = rec_copy(title, h->cpu + off + o, 16), mr = rec_copy(mirror, h->arena + off + o, 16);
                const bool tsame = tr && !std::memcmp(title, e->data[t][s], 16);
                const bool msame = mr && !std::memcmp(mirror, e->data[t][s], 16);
                std::fprintf(stderr, "[rt] vulkan:       +0x%03zx record %s | title now %s | mirror now %s\n", o,
                             vsharp_text(e->data[t][s]).c_str(),
                             !tr ? "unreadable" : tsame ? "same" : vsharp_text(title).c_str(),
                             !mr ? "unreadable" : msame ? "same" : vsharp_text(mirror).c_str());
            }
            // The table's 16-byte slots (mirror now) whose V# base reaches a faulting address within 4 GiB.
            for (std::size_t k = 0; k < target_count; ++k) {
                unsigned shown = 0;
                for (std::size_t o = 0; o + 16 <= span && shown < 8; o += 16) {
                    std::uint8_t m[16];
                    if (!rec_copy(m, h->arena + off + o, 16)) break;
                    std::uint32_t w[4];
                    std::memcpy(w, m, sizeof w);
                    const std::uint64_t base = std::uint64_t(w[0]) | (std::uint64_t(w[1] & 0xffffu) << 32);
                    if (!base || targets[k] < base || targets[k] - base >= (std::uint64_t(1) << 32)) continue;
                    ++shown;
                    std::uint8_t tnow[16] = {};
                    const bool tr = rec_copy(tnow, h->cpu + off + o, 16);
                    std::fprintf(stderr, "[rt] vulkan:       reaches the fault VA 0x%llx (+0x%llx): +0x%03zx mirror %s; "
                                 "title now %s\n", static_cast<unsigned long long>(targets[k]),
                                 static_cast<unsigned long long>(targets[k] - base), o, vsharp_text(m).c_str(),
                                 !tr ? "unreadable" : !std::memcmp(tnow, m, 16) ? "same" : vsharp_text(tnow).c_str());
                }
            }
        }
    }
}
}  // namespace

