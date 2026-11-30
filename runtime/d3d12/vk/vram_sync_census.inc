// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 26989-27575):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: vram_ro_mirror_sync, the VRAM census report and present hooks.
// Preceded by: d3d12/vk/resident_heap.inc.
// Every ExecuteCommandLists, before the title's command buffers: the CPU writes since the last sync reach the copies.
void vram_ro_mirror_sync() {
    resident_sync();  // PROJECTL6_RESIDENT_HEAP
    if (vram_mirror_compute()) vram_compute_sync();  // PROJECTL6_VRAM_MIRROR_COMPUTE
    if (!vram_ro_mirror_on()) return;
    RoMirror& m = g_ro_mirror;
    DeviceState* device = DeviceState::console.load();
    if (!device) return;
    constexpr std::size_t kPage = pl6::heap_track::kPage;
    constexpr std::uint64_t page = DeviceState::kWindowPage;
    std::lock_guard lock(m.mutex);
    if (!m.ok) return;
    {
        std::lock_guard wl(device->title_window.mutex);
        ro_harvest_locked(device->title_window);
    }
    ++m.syncs;
    alignas(64) static std::uint8_t now_bytes[kPage];  // under m.mutex
    for (RoMirror::Run& r : m.runs) {
        if (!r.live || !r.track) continue;
        m.flagged.clear();
        r.track->collect(m.flagged, 256);
        for (const std::uint32_t k : m.flagged) {
            const std::uint64_t va = r.lo + std::uint64_t(k) * kPage;
            const auto it = m.by_va.find(va & ~(page - 1));
            if (it == m.by_va.end()) continue;
            ++m.pages_flagged;
            const std::size_t at = std::size_t(it->second) * std::size_t(page) + std::size_t(va & (page - 1));
            if (!ro_read_title(reinterpret_cast<const std::uint8_t*>(va), now_bytes, kPage)) {
                ++m.unreadable;
                continue;
            }
            if (!std::memcmp(now_bytes, m.shadow + at, kPage)) continue;
            std::memcpy(m.shadow + at, now_bytes, kPage);
            std::memcpy(m.mapped + at, now_bytes, kPage);
            ++m.pages_changed;
        }
    }
    const ULONGLONG t = GetTickCount64();
    if (t - m.last_log >= 10000) {
        m.last_log = t;
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_RO_MIRROR: %zu pages in VRAM (%.1f MiB) in %zu runs; %llu syncs, %llu "
                     "4 KiB pages flagged by write protection, %llu changed and uploaded (%.1f MiB), %llu dropped "
                     "(a new window entry), %llu installed in all, %llu unreadable reads\n",
                     m.by_va.size(), double(m.by_va.size()) * page / 1048576.0, m.runs.size(),
                     static_cast<unsigned long long>(m.syncs), static_cast<unsigned long long>(m.pages_flagged),
                     static_cast<unsigned long long>(m.pages_changed), double(m.pages_changed) * kPage / 1048576.0,
                     static_cast<unsigned long long>(m.drops), static_cast<unsigned long long>(m.installed),
                     static_cast<unsigned long long>(m.unreadable));
    }
}

// PROJECTL6_VRAM_MIRROR_COMPUTE: the census's compute candidates. Imported pages a dispatch's tables name through a V# under
// 64 MiB; for a dispatch-named V# of 64 MiB or more (its record count is often not the buffer's size), the pages of
// the import that holds its base, from the base on, at most PROJECTL6_VRAM_MIRROR_HUGE_MB (default 16) each. A page some
// buffer resource covers stays on the import (its descriptors and copies would bypass the copy). One line: the MiB
// by protection class and what was left out. Called without locks.
void vram_compute_candidates(DeviceState* device, std::uint64_t frame, const std::vector<std::uint64_t>& pages,
                             const std::vector<std::uint8_t>& cls, const std::vector<std::uint8_t>& imported,
                             const std::unordered_map<std::uint64_t, std::uint8_t>& who,
                             const std::unordered_map<std::uint64_t, std::uint64_t>& huge,
                             const std::unordered_map<std::uint64_t, std::uint8_t>& huge_who) {
    constexpr std::uint64_t page = DeviceState::kWindowPage;
    static const std::uint64_t huge_cap = std::uint64_t(std::max(1u, compute_env("PROJECTL6_VRAM_MIRROR_HUGE_MB", 16))) << 20;
    // PROJECTL6_VRAM_MIRROR_DRAWS=1: pages only draws name too (bit 1; dispatches: bit 2). PROJECTL6_VRAM_MIRROR_COVERED=1: pages a
    // buffer resource covers too (its record-time VkBuffer uses give them back first: VulkanContext::guard_use).
    static const std::uint8_t named_by = pl6_env_one("PROJECTL6_VRAM_MIRROR_DRAWS") ? 3 : 2;
    static const bool covered_ok = pl6_env_one("PROJECTL6_VRAM_MIRROR_COVERED");
    std::vector<std::pair<std::uint64_t, std::uint8_t>> out;
    std::uint64_t named = 0, not_imported = 0;
    for (std::size_t i = 0; i < pages.size(); ++i) {
        const auto it = who.find(pages[i]);
        if (it == who.end() || !(it->second & named_by)) continue;
        ++named;
        if (!imported[i]) {
            ++not_imported;
            continue;
        }
        out.push_back({pages[i], cls[i]});
    }
    std::vector<std::uint64_t> from_huge;
    {
        std::lock_guard wl(device->title_window.mutex);
        const DeviceState::TitleWindow& w = device->title_window;
        for (const auto& [b, bytes] : huge) {
            const auto hw = huge_who.find(b);
            if (hw == huge_who.end() || !(hw->second & named_by) || b < w.base || b - w.base >= w.size) continue;
            const std::size_t k = std::size_t((b - w.base) / page);
            const std::uint32_t id = k < w.owner.size() ? w.owner[k] : 0;
            const auto imp = id ? w.imports.find(id) : w.imports.end();
            if (imp == w.imports.end()) continue;
            const std::uint64_t lo = b & ~(page - 1);
            const std::uint64_t hi = std::min({b + bytes, imp->second.hi, lo + huge_cap});
            for (std::uint64_t p = lo; p < hi && from_huge.size() < 65536; p += page) {
                const std::size_t q = std::size_t((p - w.base) / page);
                if (q < w.owner.size() && w.owner[q] == id) from_huge.push_back(p);
            }
        }
    }
    for (const std::uint64_t p : from_huge) {
        if (who.count(p)) continue;  // counted above
        const int q = rt::xmem::gpu_write_hook ? rt::xmem::gpu_write_hook(std::uintptr_t(p), std::size_t(page)) : -1;
        out.push_back({p, std::uint8_t(q == 0 ? 0 : q == 1 ? 1 : 2)});
    }
    // PROJECTL6_AS_DEVICE_LOCAL: every imported page of the noted acceleration-structure buffers.
    std::unordered_set<std::uint64_t> as_pages;
    std::uint64_t as_noted_bytes = 0;
    if (as_device_local()) {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
        {
            std::lock_guard lock(g_as_ranges.mutex);
            ranges.assign(g_as_ranges.ranges.begin(), g_as_ranges.ranges.end());
            as_noted_bytes = g_as_ranges.bytes;
        }
        {
            std::lock_guard wl(device->title_window.mutex);
            const DeviceState::TitleWindow& w = device->title_window;
            for (const auto& [va, bytes] : ranges)
                for (std::uint64_t p = va & ~(page - 1); p < va + bytes && as_pages.size() < 65536; p += page) {
                    if (p < w.base || p - w.base >= w.size) continue;
                    const std::size_t q = std::size_t((p - w.base) / page);
                    if (q < w.owner.size() && w.owner[q] && w.imports.count(w.owner[q])) as_pages.insert(p);
                }
        }
        for (const std::uint64_t p : as_pages) {
            const int q = rt::xmem::gpu_write_hook ? rt::xmem::gpu_write_hook(std::uintptr_t(p), std::size_t(page)) : -1;
            out.push_back({p, std::uint8_t(q == 0 ? 0 : q == 1 ? 1 : 2)});
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first == b.first; }),
              out.end());
    std::uint64_t by_cls[3] = {}, covered = 0;
    std::vector<std::pair<std::uint64_t, std::uint8_t>> kept;
    kept.reserve(out.size());
    for (const auto& c : out) {
        if (device->context->buffer_overlaps(c.first, page)) {
            ++covered;
            if (!covered_ok && !as_pages.count(c.first)) continue;
        }
        ++by_cls[c.second < 3 ? c.second : 2];
        kept.push_back(c);
    }
    // PROJECTL6_VRAM_MIRROR_RANK: a page's score is the GPU ms per second (PROJECTL6_GPU_TIMES, by name, the last reports) of
    // the dispatches whose tables named it (a page under a 64 MiB+ V# takes its base's); best first, then by VA.
    double ranked_ms = 0;
    std::size_t ranked = 0;
    std::string top_names;
    std::unordered_map<std::uint64_t, float> page_score;  // ranked candidates only
    if (vram_mirror_rank() && !kept.empty()) {
        std::unordered_map<std::string, double> by_name;
        pl6::gpu_times::rank_ms_by_name(by_name);
        std::unordered_map<std::uintptr_t, double> by_id;
        const auto short_name = [](const std::string& s) {
            const std::size_t slash = s.find_last_of('/');
            return slash == std::string::npos ? s : s.substr(slash + 1);
        };
        std::unordered_map<std::string, double> by_short;
        for (const auto& [n, ms] : by_name) by_short[short_name(n)] += ms;
        const auto id_ms = [&](std::uintptr_t id) {
            const auto it = by_id.find(id);
            if (it != by_id.end()) return it->second;
            const auto s = by_short.find(short_name(console_compute_name(id)));
            const double ms = s == by_short.end() ? 0.0 : s->second;
            by_id.emplace(id, ms);
            return ms;
        };
        std::unordered_map<std::uint64_t, double> score;
        std::unordered_map<std::uint64_t, std::uint64_t> base_of;  // a page from a huge V#: its base
        for (const auto& [b, ids] : g_rank_huge_pipes) {
            double ms = 0;
            for (const std::uintptr_t id : ids)
                if (id) ms += id_ms(id);
            const auto hb = huge.find(b);
            if (!ms || hb == huge.end()) continue;
            const std::uint64_t hi = std::min(b + hb->second, (b & ~(page - 1)) + huge_cap);
            for (std::uint64_t p = b & ~(page - 1); p < hi; p += page) score[p] = std::max(score[p], ms);
        }
        for (const auto& [p, ids] : g_rank_pipes) {
            double ms = 0;
            for (const std::uintptr_t id : ids)
                if (id) ms += id_ms(id);
            if (ms) score[p] = std::max(score[p], ms);
        }
        std::stable_sort(kept.begin(), kept.end(), [&](const auto& a, const auto& b) {
            const auto sa = score.find(a.first), sb = score.find(b.first);
            return (sa == score.end() ? 0.0 : sa->second) > (sb == score.end() ? 0.0 : sb->second);
        });
        for (const auto& k : kept)
            if (const auto s = score.find(k.first); s != score.end() && s->second > 0) {
                ++ranked;
                page_score.emplace(k.first, float(s->second));
            }
        std::vector<std::pair<double, std::string>> names;
        for (const auto& [n, ms] : by_short) names.push_back({ms, n});
        std::sort(names.begin(), names.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (std::size_t i = 0; i < names.size() && i < 6; ++i) {
            char buf[96];
            std::snprintf(buf, sizeof buf, "%s%s %.1f", i ? ", " : "", names[i].second.c_str(), names[i].first);
            top_names += buf;
        }
        if (!kept.empty())
            if (const auto s = score.find(kept.front().first); s != score.end()) ranked_ms = s->second;
    }
    if (!as_pages.empty()) {
        // PROJECTL6_AS_DEVICE_LOCAL: the structures first (in VA order), above every ranked page.
        std::stable_partition(kept.begin(), kept.end(), [&](const auto& k) { return as_pages.count(k.first) != 0; });
        for (const std::uint64_t p : as_pages) page_score[p] = 1e9f;
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_AS_DEVICE_LOCAL census frame %llu: %zu acceleration-structure pages "
                     "(%.1f MiB imported of %.1f MiB noted) queued first\n", static_cast<unsigned long long>(frame),
                     as_pages.size(), double(as_pages.size()) * double(page) / 1048576.0,
                     double(as_noted_bytes) / 1048576.0);
    }
    if (vram_mirror_rank())
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_MIRROR_RANK census frame %llu: %zu of %zu candidates named by a timed "
                     "dispatch (best %.1f GPU ms/s); %s (ms/s by name: %s)\n", static_cast<unsigned long long>(frame),
                     ranked, kept.size(), ranked_ms,
                     pl6::gpu_times::mode() ? "installed best first" : "PROJECTL6_GPU_TIMES is off: VA order",
                     top_names.empty() ? "none yet" : top_names.c_str());
    const double mib = double(page) / 1048576.0;
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_MIRROR_COMPUTE census frame %llu: dispatch-named pages %llu = %.1f MiB "
                 "(%llu not imported); from 64 MiB+ V#s' imports %zu pages; candidates %zu = %.1f MiB: GPU-writable %.1f "
                 "MiB, no protection record %.1f MiB, GPU read-only %.1f MiB; %llu pages (%.1f MiB) under a buffer "
                 "resource: %s\n",
                 static_cast<unsigned long long>(frame), static_cast<unsigned long long>(named), double(named) * mib,
                 static_cast<unsigned long long>(not_imported), from_huge.size(), kept.size(),
                 double(kept.size()) * mib, double(by_cls[1]) * mib, double(by_cls[2]) * mib, double(by_cls[0]) * mib,
                 static_cast<unsigned long long>(covered), double(covered) * mib,
                 covered_ok ? "candidates too (PROJECTL6_VRAM_MIRROR_COVERED: their VkBuffer uses give them back)"
                            : "left on the import");
    vram_compute_queue(device, std::move(kept), std::move(page_score));
}

// The census frame's report (at its present).
void vram_census_report(DeviceState* device) {
    VramCensus& c = g_vram_census;
    constexpr std::uint64_t page = DeviceState::kWindowPage;
    std::vector<std::uint64_t> pages;
    std::unordered_map<std::uint64_t, std::uint8_t> who;
    std::unordered_map<std::uint64_t, std::uint64_t> huge;
    std::unordered_map<std::uint64_t, std::uint8_t> huge_who;
    std::unordered_map<std::uint64_t, VramCensus::ImageRef> images;
    std::uint64_t calls, dispatch_calls, distinct, vsharps, clamped, outside, frame;
    {
        std::lock_guard lock(c.mutex);
        c.active.store(false, std::memory_order_relaxed);
        pages.reserve(c.pages.size());
        for (const auto& [p, w] : c.pages) pages.push_back(p);
        who.swap(c.pages);
        huge.swap(c.huge);
        huge_who.swap(c.huge_who);
        images.swap(c.images);
        g_rank_pipes.swap(c.pipes);  // PROJECTL6_VRAM_MIRROR_RANK (read by vram_compute_candidates on this thread)
        g_rank_huge_pipes.swap(c.huge_pipes);
        c.pipes.clear();
        c.huge_pipes.clear();
        calls = c.calls;
        dispatch_calls = c.dispatch_calls;
        distinct = c.hashes.size();
        vsharps = c.vsharps;
        clamped = c.clamped;
        outside = c.outside;
        frame = c.frame;
        c.pages.clear();
        c.hashes.clear();
    }
    std::sort(pages.begin(), pages.end());
    // Class per page: 0 GPU read-only, 1 GPU-writable, 2 no record; imported or not.
    std::vector<std::uint8_t> cls(pages.size(), 2), imported(pages.size(), 0);
    for (std::size_t i = 0; i < pages.size(); ++i) {
        const int q = rt::xmem::gpu_write_hook ? rt::xmem::gpu_write_hook(std::uintptr_t(pages[i]), std::size_t(page)) : -1;
        cls[i] = q == 0 ? 0 : q == 1 ? 1 : 2;
    }
    {
        std::lock_guard wl(device->title_window.mutex);
        const DeviceState::TitleWindow& w = device->title_window;
        for (std::size_t i = 0; i < pages.size(); ++i) {
            const std::uint64_t k = (pages[i] - w.base) / page;
            imported[i] = pages[i] >= w.base && k < w.owner.size() && w.owner[k] != 0;
        }
    }
    std::uint64_t n[3] = {}, ni = 0, ro_imported = 0;
    std::vector<std::uint64_t> candidates;
    for (std::size_t i = 0; i < pages.size(); ++i) {
        ++n[cls[i]];
        ni += imported[i];
        if (!cls[i] && imported[i]) {
            ++ro_imported;
            candidates.push_back(pages[i]);
        }
    }
    // PROJECTL6_VRAM_MIRROR_PAGES: also the pages only draws name, and the import runs inside 64 MiB+ V#s only draws name; never a
    // page a dispatch names (through any V#, a 64 MiB+ one included).
    std::vector<std::pair<std::uint64_t, std::uint64_t>> dispatch_spans;  // merged [lo, hi) of dispatch-named huge V#s
    std::uint64_t draw_only_pages = 0, huge_pages = 0;
    const auto in_dispatch_span = [&](std::uint64_t p) {
        const auto it = std::upper_bound(dispatch_spans.begin(), dispatch_spans.end(),
                                         std::pair<std::uint64_t, std::uint64_t>{p, ~0ull});
        return it != dispatch_spans.begin() && p < std::prev(it)->second;
    };
    if (vram_mirror_draw_only()) {
        for (const auto& [b, bytes] : huge)
            if (huge_who[b] & 2) dispatch_spans.push_back({b & ~(page - 1), b + bytes});
        std::sort(dispatch_spans.begin(), dispatch_spans.end());
        std::vector<std::pair<std::uint64_t, std::uint64_t>> merged;
        for (const auto& s : dispatch_spans)
            if (!merged.empty() && s.first <= merged.back().second)
                merged.back().second = std::max(merged.back().second, s.second);
            else
                merged.push_back(s);
        dispatch_spans.swap(merged);
        for (std::size_t i = 0; i < pages.size(); ++i)
            if (cls[i] && imported[i] && who[pages[i]] == 1 && !in_dispatch_span(pages[i])) {
                candidates.push_back(pages[i]);
                ++draw_only_pages;
            }
        constexpr std::uint64_t kHugePagesMax = 32768;  // 2 GiB of 64 KiB pages: past any pool
        {
            std::lock_guard wl(device->title_window.mutex);
            const DeviceState::TitleWindow& w = device->title_window;
            for (const auto& [b, bytes] : huge) {
                if (huge_who[b] != 1) continue;
                const std::uint64_t lo = std::max(b & ~(page - 1), w.base), hi = std::min(b + bytes, w.base + w.size);
                for (std::uint64_t p = lo; p < hi && huge_pages < kHugePagesMax; p += page) {
                    const std::uint64_t k = (p - w.base) / page;
                    if (k >= w.owner.size() || !w.owner[k] || who.count(p) || in_dispatch_span(p)) continue;
                    candidates.push_back(p);
                    ++huge_pages;
                }
            }
        }
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_MIRROR_PAGES frame %llu: candidates %zu pages = %.1f MiB (read-only %llu, "
                     "only draws name %llu, in 64 MiB+ V#s only draws name %llu); %zu dispatch-named 64 MiB+ spans "
                     "kept on the import\n",
                     static_cast<unsigned long long>(frame), candidates.size(),
                     double(candidates.size()) * page / 1048576.0, static_cast<unsigned long long>(ro_imported),
                     static_cast<unsigned long long>(draw_only_pages), static_cast<unsigned long long>(huge_pages),
                     dispatch_spans.size());
    }
    // Contiguous runs, the four largest.
    struct RunInfo {
        std::uint64_t lo, pages, ro;
    };
    std::vector<RunInfo> runs;
    for (std::size_t i = 0; i < pages.size(); ++i) {
        if (!runs.empty() && pages[i] == runs.back().lo + runs.back().pages * page) {
            ++runs.back().pages;
        } else {
            runs.push_back({pages[i], 1, 0});
        }
        runs.back().ro += !cls[i];
    }
    const std::size_t run_count = runs.size();
    std::partial_sort(runs.begin(), runs.begin() + std::min<std::size_t>(4, runs.size()), runs.end(),
                      [](const RunInfo& a, const RunInfo& b) { return a.pages > b.pages; });
    std::string top;
    char t[160];
    for (std::size_t i = 0; i < std::min<std::size_t>(4, runs.size()); ++i) {
        std::snprintf(t, sizeof t, "%s0x%llx + %.1f MiB (%llu%% read-only)", i ? ", " : "",
                      static_cast<unsigned long long>(runs[i].lo), double(runs[i].pages) * page / 1048576.0,
                      static_cast<unsigned long long>(100 * runs[i].ro / runs[i].pages));
        top += t;
    }
    const double mib = double(page) / 1048576.0;
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_CENSUS frame %llu: %llu table scans (%llu distinct contents; %llu from "
                 "dispatches), %llu V#s in the window (%llu of 64 MiB or more, %llu outside it, not counted); %zu "
                 "distinct 64 KiB pages = %.1f MiB: GPU read-only %llu (%.1f MiB), GPU-writable %llu (%.1f MiB), no "
                 "protection record %llu (%.1f MiB); imported %llu, not imported %llu; %zu runs, largest %s; a "
                 "read-only VRAM mirror needs %.1f MiB (read-only and imported)\n",
                 static_cast<unsigned long long>(frame), static_cast<unsigned long long>(calls),
                 static_cast<unsigned long long>(distinct), static_cast<unsigned long long>(dispatch_calls),
                 static_cast<unsigned long long>(vsharps), static_cast<unsigned long long>(clamped),
                 static_cast<unsigned long long>(outside), pages.size(), double(pages.size()) * mib,
                 static_cast<unsigned long long>(n[0]), double(n[0]) * mib, static_cast<unsigned long long>(n[1]),
                 double(n[1]) * mib, static_cast<unsigned long long>(n[2]), double(n[2]) * mib,
                 static_cast<unsigned long long>(ni), static_cast<unsigned long long>(pages.size() - ni), run_count,
                 top.empty() ? "none" : top.c_str(), double(ro_imported) * mib);
    // Who names the pages: only draws' tables (vertex/pixel/mesh stages: they mostly read), only dispatches', both;
    // by protection class. And the V#s of 64 MiB or more the census leaves out (whole-heap views): distinct bases,
    // their bytes merged (many may be words that are not V#s).
    std::uint64_t by_who[4][3] = {};
    for (std::size_t i = 0; i < pages.size(); ++i) ++by_who[who[pages[i]] & 3][cls[i]];
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans(huge.begin(), huge.end());
    std::sort(spans.begin(), spans.end());
    std::uint64_t huge_bytes = 0, huge_end = 0, huge_largest = 0;
    for (const auto& [b, n_bytes] : spans) {
        const std::uint64_t e = b + n_bytes;
        huge_largest = std::max(huge_largest, n_bytes);
        if (e <= huge_end) continue;
        huge_bytes += e - std::max(b, huge_end);
        huge_end = e;
    }
    const auto mb3 = [&](const std::uint64_t (&row)[3], int k) { return double(row[k]) * mib; };
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_CENSUS frame %llu: pages named only by draws %.1f MiB (read-only %.1f, "
                 "GPU-writable %.1f, no record %.1f), only by dispatches %.1f MiB (%.1f / %.1f / %.1f), by both %.1f MiB "
                 "(%.1f / %.1f / %.1f); V#s of 64 MiB or more: %zu distinct bases covering %.1f MiB (largest %.1f MiB), "
                 "not in the page counts\n",
                 static_cast<unsigned long long>(frame),
                 mb3(by_who[1], 0) + mb3(by_who[1], 1) + mb3(by_who[1], 2), mb3(by_who[1], 0), mb3(by_who[1], 1),
                 mb3(by_who[1], 2), mb3(by_who[2], 0) + mb3(by_who[2], 1) + mb3(by_who[2], 2), mb3(by_who[2], 0),
                 mb3(by_who[2], 1), mb3(by_who[2], 2), mb3(by_who[3], 0) + mb3(by_who[3], 1) + mb3(by_who[3], 2),
                 mb3(by_who[3], 0), mb3(by_who[3], 1), mb3(by_who[3], 2), spans.size(),
                 double(huge_bytes) / 1048576.0, double(huge_largest) / 1048576.0);
    // T#s that still name a texture PROJECTL6_TEXTURE_LINGER holds (its runtime image address, or inside its title range).
    std::vector<DeviceState::LingerSeen> held;
    device->linger_snapshot(held);
    std::unordered_map<std::uint64_t, std::size_t> by_address;
    for (std::size_t i = 0; i < held.size(); ++i)
        if (held[i].image_address) by_address.emplace(held[i].image_address, i);
    std::uint64_t hits = 0, by_range = 0;
    std::string first;
    const ULONGLONG now = GetTickCount64();
    for (const auto& [address, ref] : images) {
        std::size_t which = held.size();
        bool range = false;
        if (const auto it = by_address.find(address); it != by_address.end()) {
            which = it->second;
        } else {
            for (std::size_t i = 0; i < held.size() && which == held.size(); ++i)
                if (held[i].lo && address >= held[i].lo && address < held[i].hi) {
                    which = i;
                    range = true;
                }
        }
        if (which == held.size()) continue;
        ++hits;
        by_range += range;
        if (hits <= 4) {
            const DeviceState::LingerSeen& h = held[which];
            std::snprintf(t, sizeof t, "%s0x%llx (%s) in table 0x%llx +0x%x, T# %ux%u format %u, texture %ux%u format "
                          "%u released %.1f s ago", hits > 1 ? "; " : "", static_cast<unsigned long long>(address),
                          range ? "in its title range" : "its image address", static_cast<unsigned long long>(ref.table),
                          ref.offset, ref.width, ref.height, ref.format, h.width, h.height, h.format,
                          double(now - h.at) / 1000.0);
            first += t;
        }
    }
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_VRAM_CENSUS frame %llu: %zu distinct T# addresses, %llu name a released "
                 "texture PROJECTL6_TEXTURE_LINGER holds (%llu by title range; %zu held)%s%s\n",
                 static_cast<unsigned long long>(frame), images.size(), static_cast<unsigned long long>(hits),
                 static_cast<unsigned long long>(by_range), held.size(), hits ? ": " : "", first.c_str());
    if (vram_ro_mirror_on())
        ro_mirror_pick(device, candidates, [&](std::uint64_t va) {
            const auto it = who.find(va);
            return (it != who.end() && (it->second & 2)) || in_dispatch_span(va);
        });
    // PROJECTL6_RESIDENT_HEAP: each named page's GPU ms/s (PROJECTL6_GPU_TIMES, by name) of the dispatches whose tables named it, and
    // the name of the costliest, for the resident heap's ranking and its line of the big GPU-writable readers.
    if (resident_rank_on()) {
        std::unordered_map<std::string, double> by_name;
        pl6::gpu_times::rank_ms_by_name(by_name);
        const auto short_name = [](const std::string& s) {
            const std::size_t slash = s.find_last_of('/');
            return slash == std::string::npos ? s : s.substr(slash + 1);
        };
        std::unordered_map<std::string, double> by_short;
        for (const auto& [nm, ms] : by_name) by_short[short_name(nm)] += ms;
        std::unordered_map<std::uintptr_t, std::pair<double, std::string>> by_id;
        const auto id_ms = [&](std::uintptr_t id) -> const std::pair<double, std::string>& {
            auto it = by_id.find(id);
            if (it == by_id.end()) {
                const std::string n = short_name(console_compute_name(id));
                const auto s = by_short.find(n);
                it = by_id.emplace(id, std::make_pair(s == by_short.end() ? 0.0 : s->second, n)).first;
            }
            return it->second;
        };
        std::unordered_map<std::uint64_t, float> score;
        std::unordered_map<std::uint64_t, std::string> name;
        // Step-3 measurement: per page, named by a store-capable program (1), a store-free one (2), or a table scan
        // without a known program (4: a graphics scan on a thread with no PSO noted).
        std::unordered_map<std::uint64_t, std::uint8_t> stores;
        const auto note = [&](std::uint64_t p, const std::array<std::uintptr_t, 4>& ids) {
            double ms = 0, best = 0;
            std::string top;
            std::uint8_t& st = stores[p];
            for (const std::uintptr_t id : ids) {
                const int k = id ? resident_program_class(id) : 0;
                st |= k == 1 ? 1 : k == 2 ? 2 : 4;
            }
            for (const std::uintptr_t id : ids)
                if (id) {
                    const auto& [m, n] = id_ms(id);
                    ms += m;
                    if (m > best) {
                        best = m;
                        top = n;
                    }
                }
            if (ms <= 0 || ms <= score[p]) return;
            score[p] = float(ms);
            name[p] = top;
        };
        for (const auto& [p, ids] : g_rank_pipes) note(p, ids);
        for (const auto& [b, ids] : g_rank_huge_pipes) {
            const auto hb = huge.find(b);
            if (hb == huge.end()) continue;
            const std::uint64_t hi = std::min(b + hb->second, (b & ~(page - 1)) + (std::uint64_t(16) << 20));
            for (std::uint64_t p = b & ~(page - 1); p < hi; p += page) note(p, ids);
        }
        resident_take_census(std::move(score), std::move(name), std::move(stores));
    }
    if (vram_mirror_compute()) vram_compute_candidates(device, frame, pages, cls, imported, who, huge, huge_who);
}

// At each present: ends a census frame (its report) or starts one every PROJECTL6_VRAM_CENSUS_MS.
// PROJECTL6_AS (always; =0 off): every 10 s, the acceleration-structure commands of the period (pl6::replay_as): XDXR
// builds by level, refused (xdxr_check / no build path) and unresolved, copies, postbuild values, and the D3D12 calls.
// The first quiet period prints too ("none"), so a log tells whether the title builds structures through D3D12 at all
// (its own BVH builder DLL dispatches bvh/* compute pipelines instead, which this does not count).
void as_counters_present() {
    static const bool off = [] {
        char v[4] = {};
        return pl6_env::GetA("PROJECTL6_AS", v, sizeof v) && v[0] == '0';
    }();
    if (off) return;
    static std::atomic<ULONGLONG> last{0};
    const ULONGLONG now = GetTickCount64();
    ULONGLONG before = last.load(std::memory_order_relaxed);
    if (!before) {
        last.compare_exchange_strong(before, now, std::memory_order_relaxed);
        return;
    }
    if (now - before < 10000 || !last.compare_exchange_strong(before, now, std::memory_order_relaxed)) return;
    pl6::ReplayAsCounters& c = pl6::replay_as;
    const std::uint64_t v[9] = {c.tlas.load(), c.blas.load(), c.refused.load(), c.unresolved.load(), c.copies.load(),
                                c.postbuilds.load(), c.build_calls.load(), c.copy_calls.load(), c.postbuild_calls.load()};
    static std::uint64_t seen[9] = {};  // under the CAS above: one thread a period
    static bool quiet_said = false;
    std::uint64_t d[9];
    bool any = false;
    for (int i = 0; i < 9; ++i) {
        d[i] = v[i] - seen[i];
        any |= d[i] != 0;
        seen[i] = v[i];
    }
    if (!any && quiet_said) return;
    quiet_said |= !any;
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_AS: %s in %.1f s: builds %llu (tlas %llu / blas %llu), refused %llu "
                 "(xdxr_check or no build path), unresolved %llu, copies %llu, postbuild values %llu; D3D12 calls: "
                 "BuildRaytracingAccelerationStructure %llu, CopyRaytracingAccelerationStructure %llu, "
                 "EmitRaytracingAccelerationStructurePostbuildInfo %llu (in all: builds %llu, calls %llu)\n",
                 any ? "acceleration-structure commands" : "none", double(now - before) / 1000.0,
                 static_cast<unsigned long long>(d[0] + d[1]), static_cast<unsigned long long>(d[0]),
                 static_cast<unsigned long long>(d[1]), static_cast<unsigned long long>(d[2]),
                 static_cast<unsigned long long>(d[3]), static_cast<unsigned long long>(d[4]),
                 static_cast<unsigned long long>(d[5]), static_cast<unsigned long long>(d[6]),
                 static_cast<unsigned long long>(d[7]), static_cast<unsigned long long>(d[8]),
                 static_cast<unsigned long long>(v[0] + v[1]), static_cast<unsigned long long>(v[6] + v[7] + v[8]));
}

void vram_census_present() {
    const std::uint64_t presents = g_vram_presents.fetch_add(1, std::memory_order_relaxed) + 1;
    as_counters_present();
    if (!vram_census_on()) return;
    DeviceState* device = DeviceState::console.load();
    if (!device || !device->title_window.size) return;
    VramCensus& c = g_vram_census;
    // PROJECTL6_VRAM_CENSUS_WINDOW_MS (default 0: one present to the next, as before; 2000 with PROJECTL6_VRAM_MIRROR_COMPUTE):
    // the census frame lasts at least this long. Runs 224 / 251 saw 6..21 table scans in one present interval while
    // a GPU frame took 1-1.5 s (presents come faster than the scene's frames): the census missed most dispatches.
    static const ULONGLONG window = compute_env("PROJECTL6_VRAM_CENSUS_WINDOW_MS", vram_mirror_compute() ? 2000 : 0);
    if (c.active.load(std::memory_order_relaxed)) {
        if (window && GetTickCount64() - c.last < window) return;
        vram_census_report(device);
        return;
    }
    static const ULONGLONG period = [] {
        char v[16] = {};
        return pl6_env::GetA("PROJECTL6_VRAM_CENSUS_MS", v, sizeof v) ? std::max<ULONGLONG>(std::strtoull(v, nullptr, 10), 100) : 10000;
    }();
    const ULONGLONG now = GetTickCount64();
    std::lock_guard lock(c.mutex);
    if (c.last && now - c.last < period) return;
    c.last = now;
    c.frame = presents;
    c.calls = c.dispatch_calls = c.vsharps = c.clamped = c.outside = 0;
    c.pages.clear();
    c.hashes.clear();
    c.images.clear();
    c.huge.clear();
    c.active.store(true, std::memory_order_relaxed);
}
}  // namespace

