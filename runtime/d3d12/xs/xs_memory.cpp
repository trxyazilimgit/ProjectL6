// Xbox-ABI device proxy (split from d3d12_xs_device.cpp): GPU page mappings, the placed-range registry and page pools.
//
// See xs_proxies.cpp for how the proxy forwards and xs_internal.h for what the files share.
#include "../../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include "../../d3d12/xs/d3d12_xs_device.h"
#include "../../diag/d3d12_trace.h"
#include "../../diag/page_trace.h"
#include "../../loader/shims.h"  // rt::xmem::page_gone_hook
#include "../../d3d12/pso/shader_library.h"  // pl6::fspx_payload_from_parts for slot 67
#include "../../d3d12/model/command_list.h"  // pl6::console_signature_types (slot 41)

#include <windows.h>
#include <dxgi1_4.h>

#include "../../d3d12/dxgi/frame_pacer.h"
#include "../../diag/frame_times.h"  // PROJECTL6_FRAME_TIMES
#include "../../d3d12/xs/d3d12_xs_alloc_size.h"
#include "../../d3d12/xs/xg_xs.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <intrin.h>
#include <iterator>
#include <new>
#include <memory>
#include <array>
#include <mutex>
#include <thread>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <utility>
#include <vector>
#include "xs_internal.h"

namespace rt::d3d12_xs {
inline namespace xs_impl {  // shared by xs_proxies/xs_memory/xs_pipeline/xs_resources.cpp and diag/diag_*.cpp

// Per GPU page, the last slot-31 op on it: pool page + 1, negated after an unmap (gpu_page_history).
std::mutex g_gpu_history_mutex;
std::unordered_map<std::uint64_t, std::int64_t> g_gpu_history;

HRESULT queue_gpu_page_mappings_now(std::uint64_t count, const GpuPageRange* ranges, std::uint64_t pool_va,
                                    std::uint64_t pool_pages);

// Slot 31's cost (run 110: the title's main thread sat seconds here, alias_pages -> map_page, a kernel call per
// 64 KiB page): per call its ops, pages mapped and unmapped, and how many pages came in multi-page ops (one run of
// consecutive pool pages at consecutive GPU VAs each, which PROJECTL6_XMEM_ALIAS_RUNS maps as one view). A call over
// 20 ms, or the slowest yet, gets a line; every 5 s a summary. PROJECTL6_GPU_PAGE_STATS=0 turns the lines off.
HRESULT queue_gpu_page_mappings(std::uint64_t count, const GpuPageRange* ranges, std::uint64_t pool_va,
                                std::uint64_t pool_pages) {
    static const bool stats = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_GPU_PAGE_STATS", v, sizeof v) && v[0] == '0');
    }();
    if (!stats || !ranges || count == 0 || count > (1u << 20))
        return queue_gpu_page_mappings_now(count, ranges, pool_va, pool_pages);
    std::uint64_t ops = 0, map_pages = 0, unmap_pages = 0, run_pages = 0, runs = 0;
    for (std::uint64_t r = 0; r < count; ++r) {
        if (!ranges[r].op) continue;
        for (std::uint32_t k = 0; k < ranges[r].ops; ++k) {
            const GpuPageOp& op = ranges[r].op[k];
            ++ops;
            (op.kind == 1 ? map_pages : unmap_pages) += op.pages;
            if (op.pages > 1) {
                ++runs;
                run_pages += op.pages;
            }
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    const HRESULT hr = queue_gpu_page_mappings_now(count, ranges, pool_va, pool_pages);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    static std::mutex m;
    static double worst = 0, total_ms = 0;
    static std::uint64_t calls = 0, pages = 0, in_runs = 0;
    static auto last = std::chrono::steady_clock::now();
    std::lock_guard lock(m);
    ++calls;
    total_ms += ms;
    pages += map_pages + unmap_pages;
    in_runs += run_pages;
    const std::uint64_t n = map_pages + unmap_pages;
    if (ms > 20.0 || ms > worst) {
        worst = std::max(worst, ms);
        std::fprintf(stderr, "[rt] d3d12_xs: slot 31 call: %llu range(s) %llu op(s), %llu page(s) mapped, %llu "
                     "unmapped, %llu in %llu multi-page op(s); %.2f ms (%.3f ms a page)%s\n",
                     static_cast<unsigned long long>(count), static_cast<unsigned long long>(ops),
                     static_cast<unsigned long long>(map_pages), static_cast<unsigned long long>(unmap_pages),
                     static_cast<unsigned long long>(run_pages), static_cast<unsigned long long>(runs), ms,
                     n ? ms / double(n) : 0.0, ms >= worst ? " (slowest yet)" : "");
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - last >= std::chrono::seconds(5)) {
        last = now;
        std::fprintf(stderr, "[rt] d3d12_xs: slot 31 so far: %llu call(s), %llu page(s), %llu of them in multi-page "
                     "ops, %.1f ms in all (%.3f ms a page), slowest %.1f ms\n",
                     static_cast<unsigned long long>(calls), static_cast<unsigned long long>(pages),
                     static_cast<unsigned long long>(in_runs), total_ms, pages ? total_ms / double(pages) : 0.0, worst);
    }
    return hr;
}

HRESULT queue_gpu_page_mappings_now(std::uint64_t count, const GpuPageRange* ranges, std::uint64_t pool_va,
                                    std::uint64_t pool_pages) {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_GPU_PAGE_MAPS", v, sizeof v) && v[0] == '0');
    }();
    if (!on || !rt::xmem::alias_pages_hook) return E_NOTIMPL;
    constexpr std::uint64_t kPage = 0x10000;
    pool_pages &= 0xffffffffull;  // a 32-bit stack argument
    if (count == 0) return S_OK;
    if (!ranges || count > (1u << 20) || !pool_va || (pool_va & (kPage - 1))) return E_INVALIDARG;
    static std::atomic<unsigned> calls{0}, odd{0};
    std::uint64_t mapped = 0, unmapped = 0, skipped = 0;
    // PROJECTL6_GPU_MAP_BATCH (default on; =0 one texture scan per map op as before): the ranges this call maps,
    // handed to the texture registry once at the end.
    static const bool batch_on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_GPU_MAP_BATCH", v, sizeof v) && v[0] == '0');
    }();
    const bool batch_rearm = batch_on && gpu_pages_mapped_batch_hook;
    std::vector<std::pair<std::uintptr_t, std::uint64_t>> fresh;
    // Per-page state as the ops say it (diagnosis of title+0xf2cae9, Series S run 8: the title's own unmap found a
    // page with no pool page and pushed -1 on its free list). An unmap of a page no op mapped, a map over a page
    // still mapped, or two GPU pages mapped to one pool page are logged (first 32, then powers of two).
    static std::mutex state_mutex;
    static std::unordered_map<std::uint64_t, std::uint32_t> gpu_page;   // GPU page -> pool page
    static std::unordered_map<std::uint32_t, std::uint64_t> pool_user;  // pool page -> GPU page
    static std::atomic<unsigned> anomalies{0};
    const auto anomaly = [&](const char* what, std::uint64_t va, std::uint32_t page, std::uint64_t other) {
        const unsigned n = anomalies.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 32 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12_xs: GPU page mapping anomaly #%u (call %u): %s at 0x%llx pool page %u "
                         "(0x%llx)\n", n, calls.load(std::memory_order_relaxed) + 1, what,
                         static_cast<unsigned long long>(va), page, static_cast<unsigned long long>(other));
    };
    std::lock_guard state_lock(state_mutex);
    for (std::uint64_t r = 0; r < count; ++r) {
        const GpuPageRange& range = ranges[r];
        std::uint64_t va = range.va & ~(kPage - 1);
        for (std::uint32_t k = 0; k < range.ops && range.op; ++k) {
            const GpuPageOp& op = range.op[k];
            const std::uint64_t pages = op.pages;
            rt::page_trace::note(rt::page_trace::xs31, va, op.kind, op.page, pages);
            if (op.kind == 1 && std::uint64_t(op.page) + pages <= pool_pages) {
                for (std::uint64_t i = 0; i < pages; ++i) {
                    const std::uint64_t at = va + i * kPage;
                    const std::uint32_t pp = op.page + std::uint32_t(i);
                    if (const auto it = gpu_page.find(at); it != gpu_page.end())
                        anomaly("map over a mapped page (old pool page in parentheses)", at, pp, it->second);
                    if (const auto it = pool_user.find(pp); it != pool_user.end() && it->second != at)
                        anomaly("pool page already mapped at another GPU page (that page in parentheses)", at, pp,
                                it->second);
                    gpu_page[at] = pp;
                    pool_user[pp] = at;
                    std::lock_guard history(g_gpu_history_mutex);
                    g_gpu_history[at] = std::int64_t(pp) + 1;
                }
                mapped += rt::xmem::alias_pages_hook(va, pool_va + op.page * kPage, std::size_t(pages));
                if (batch_rearm) fresh.emplace_back(std::uintptr_t(va), pages * kPage);
                else if (gpu_pages_mapped_hook) gpu_pages_mapped_hook(std::uintptr_t(va), pages * kPage);
            } else if (op.kind == 2) {
                for (std::uint64_t i = 0; i < pages; ++i) {
                    const std::uint64_t at = va + i * kPage;
                    {
                        std::lock_guard history(g_gpu_history_mutex);
                        auto& h = g_gpu_history[at];
                        h = h > 0 ? -h : h ? h : -1;
                    }
                    const auto it = gpu_page.find(at);
                    if (it == gpu_page.end()) {
                        anomaly("unmap of a page no op mapped", at, op.page, pages);
                        continue;
                    }
                    if (const auto u = pool_user.find(it->second); u != pool_user.end() && u->second == at)
                        pool_user.erase(u);
                    gpu_page.erase(it);
                }
                unmapped += rt::xmem::alias_pages_hook(va, 0, std::size_t(pages));
            } else {
                skipped += pages;
                if (odd.fetch_add(1, std::memory_order_relaxed) < 8)
                    std::fprintf(stderr, "[rt] d3d12_xs: GPU page mapping op kind %u page %u pages %u at 0x%llx "
                                 "skipped (pool of %llu pages)\n", op.kind, op.page, op.pages,
                                 static_cast<unsigned long long>(va), static_cast<unsigned long long>(pool_pages));
            }
            va += pages * kPage;
        }
    }
    if (!fresh.empty()) {
        // One pass over the watched textures for the whole call (run 110: 15 s at 184-194 s in
        // Resource::gpu_pages_mapped, a scan of every title texture under its registry lock for each map op).
        std::sort(fresh.begin(), fresh.end());
        std::size_t out = 0;
        for (std::size_t i = 1; i < fresh.size(); ++i) {
            auto& last = fresh[out];
            if (fresh[i].first <= last.first + last.second)
                last.second = std::max(last.first + last.second, fresh[i].first + fresh[i].second) - last.first;
            else
                fresh[++out] = fresh[i];
        }
        fresh.resize(out + 1);
        gpu_pages_mapped_batch_hook(fresh.data(), fresh.size());
    }
    const unsigned n = calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || (n & (n - 1)) == 0)
        std::fprintf(stderr, "[rt] d3d12_xs: GPU page mappings #%u: %llu range(s) from 0x%llx, %llu page(s) mapped to "
                     "the pool at 0x%llx, %llu unmapped, %llu skipped\n", n, static_cast<unsigned long long>(count),
                     static_cast<unsigned long long>(ranges[0].va), static_cast<unsigned long long>(mapped),
                     static_cast<unsigned long long>(pool_va), static_cast<unsigned long long>(unmapped),
                     static_cast<unsigned long long>(skipped));
    return S_OK;
}

std::mutex g_placed_ranges_mutex;
std::multimap<std::uint64_t, PlacedBuffer> g_placed_ranges;
std::uint64_t g_placed_order = 0;
std::uint64_t g_placed_largest = 0;  // the largest size placed: how far below an address a buffer may start
std::uint64_t g_prune_cursor = 0;    // the next base the incremental pruning looks at

// Slot-133 textures by their base address, for slot 70's texture views (newest first on lookup). For these the
// range's size field holds the Xbox layout word instead.
std::vector<PlacedRange> g_placed_textures;
std::unordered_map<std::uint64_t, ID3D12Resource*> g_texture_at;  // the same textures by base, for slot 70

// Both registries hold a reference to each resource. Without pruning, every slot-133 buffer the title ever placed
// stayed alive with its own import of the title's pages (pinned host memory): the GPU-visible system memory ran out
// and the title address window's imports failed with VK_ERROR_OUT_OF_DEVICE_MEMORY after the language screen.
// A buffer whose resource only the registry still holds (the title released it) is dropped
// (prune_buffers_some_locked); textures go by their pages instead (textures_page_gone).
// Textures are not dropped when the title releases them. The title keeps sampling a texture through the T# its
// slot-70 view wrote into its own descriptor memory after it released the resource object (on the console the
// texture is the title's memory, not the object), and slot 70 makes resources of its own for views at addresses
// nothing was placed at (create_at_view_address), which only this registry holds. Dropping those when only the
// registry held them destroyed images the title still sampled: the language list's 13 rows (960x128 BC, frame dump
// fd7/d0: "a runtime image address with no live texture", the fallback sampled, rows invisible). A texture goes
// when its first page is unmapped or replaced by the title (xmem's page_gone_hook), when another texture is placed
// at its address, or past 4096 textures (oldest first).
std::vector<ID3D12Resource*> g_textures_gone;  // dropped by page_gone_hook; released outside xmem's lock

// PROJECTL6_TEXTURE_REPLACE (default on; =0 off): a texture whose first page went (page_gone_hook) is kept, by its title
// address, until a new texture is placed there (which then takes over its descriptors, texture_replaced_hook) or
// 1024 newer ones went (oldest first). Before, it was released at once, so a texture streamed into reused memory
// found no older texture at its address and the title's descriptors kept naming a destroyed image.
bool pl6_texture_replace() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_TEXTURE_REPLACE", v, sizeof v) && v[0] == '0');
    }();
    return on;
}
std::unordered_map<std::uint64_t, ID3D12Resource*> g_gone_at;  // g_placed_ranges_mutex
std::vector<std::uint64_t> g_gone_order;                        // the bases in g_gone_at, oldest first

void keep_gone_texture_locked(std::uint64_t base, ID3D12Resource* resource) {
    if (const auto it = g_gone_at.find(base); it != g_gone_at.end()) {
        g_textures_gone.push_back(it->second);
        it->second = resource;
        return;
    }
    g_gone_at.emplace(base, resource);
    g_gone_order.push_back(base);
    while (g_gone_order.size() > 1024) {
        const std::uint64_t oldest = g_gone_order.front();
        g_gone_order.erase(g_gone_order.begin());
        if (const auto it = g_gone_at.find(oldest); it != g_gone_at.end()) {
            g_textures_gone.push_back(it->second);
            g_gone_at.erase(it);
        }
    }
}

// The texture kept for `base` (g_gone_at), handed to the caller with its reference; null when none.
ID3D12Resource* take_gone_texture_locked(std::uint64_t base) {
    const auto it = g_gone_at.find(base);
    if (it == g_gone_at.end()) return nullptr;
    ID3D12Resource* r = it->second;
    g_gone_at.erase(it);
    g_gone_order.erase(std::remove(g_gone_order.begin(), g_gone_order.end(), base), g_gone_order.end());
    return r;
}

void textures_page_gone(std::uintptr_t va, std::size_t bytes) {
    std::lock_guard lock(g_placed_ranges_mutex);
    if (g_texture_at.empty()) return;
    auto& v = g_placed_textures;
    std::size_t write = 0;
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (v[i].base >= va && v[i].base - va < bytes) {
            bool newest = false;
            if (const auto at = g_texture_at.find(v[i].base); at != g_texture_at.end() && at->second == v[i].resource) {
                g_texture_at.erase(at);
                newest = true;
            }
            const bool keep = newest && pl6_texture_replace() && rt::d3d12_xs::texture_replaced_hook;
            static unsigned shown = 0;  // g_placed_ranges_mutex; agent S3
            if (shown < 48 && ++shown)
                std::fprintf(stderr, "[rt] d3d12_xs: PROJECTL6_TEXTURE_GONE base 0x%llx (page range 0x%llx + 0x%zx) %s\n",
                             static_cast<unsigned long long>(v[i].base), static_cast<unsigned long long>(va), bytes,
                             keep ? "kept for a replacement" : "released");
            if (keep)
                keep_gone_texture_locked(v[i].base, v[i].resource);
            else
                g_textures_gone.push_back(v[i].resource);
            continue;
        }
        v[write++] = v[i];
    }
    v.resize(write);
}

void install_texture_page_hook() {
    static const bool installed = [] {
        rt::xmem::page_gone_hook = &textures_page_gone;
        return true;
    }();
    (void)installed;
}

// Called with g_placed_ranges_mutex held: hands the textures page_gone_hook dropped to the caller to release.
void prune_textures_locked(std::vector<ID3D12Resource*>& dropped) {
    dropped.insert(dropped.end(), g_textures_gone.begin(), g_textures_gone.end());
    g_textures_gone.clear();
}

// Buffers: a few entries per insertion from a cursor that walks the addresses and wraps, instead of the whole
// registry every 256 insertions (tens of thousands of AddRef/Release pairs under the lock).
void prune_buffers_some_locked(std::vector<ID3D12Resource*>& dropped, unsigned count) {
    if (g_placed_ranges.empty()) return;
    auto it = g_placed_ranges.lower_bound(g_prune_cursor);
    for (unsigned n = 0; n < count; ++n) {
        if (it == g_placed_ranges.end()) it = g_placed_ranges.begin();
        if (it == g_placed_ranges.end()) break;
        ID3D12Resource* r = it->second.resource;
        r->AddRef();
        if (r->Release() == 1) {
            dropped.push_back(r);
            it = g_placed_ranges.erase(it);
        } else {
            ++it;
        }
    }
    g_prune_cursor = it == g_placed_ranges.end() ? 0 : it->first;
}
std::atomic<unsigned> g_placed_insertions{0};
std::atomic<std::uint64_t> g_placed_pruned{0};
void release_pruned(std::vector<ID3D12Resource*>& dropped) {
    if (dropped.empty()) return;
    for (ID3D12Resource* r : dropped) r->Release();
    const std::uint64_t total = g_placed_pruned.fetch_add(dropped.size(), std::memory_order_relaxed) + dropped.size();
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 16)
        std::fprintf(stderr, "[rt] d3d12_xs: released %zu slot-133 resources the title had released (%llu so far)\n",
                     dropped.size(), static_cast<unsigned long long>(total));
    dropped.clear();
}

// PROJECTL6_TEXTURE_VALIDITY (default on; =0 drops oldest-first at the cap as before): which slot-133 textures the registry
// lets go when it reaches its cap. Run 153: the registry held 16384 textures within a minute, 14799 of them only by
// the registry, and oldest-first dropped 8192 of them, the second slideshow picture among them. The bases were all
// distinct (a texture placed again at its own base already replaces the older one), so the title streams textures
// into pool pages it keeps mapped (the slot-74 pools, 3977 MiB): their pages never go (textures_page_gone), and a
// newer texture placed over the same memory supersedes an older one only by overlapping it. The sweep sorts the
// registry by base and goes by validity:
//   - never a texture the title still holds (a reference besides the registry's), nor one whose view filed a T# in
//     the last 10 s (texture_filed_hook; PROJECTL6_TEXTURE_RECENT_MS=<ms> sets another window);
//   - first the released ones whose first page is no longer committed (the memory is gone), then the released ones
//     a newer texture overlaps (its memory now holds another texture), and only then the oldest released ones.
// One sweep brings the registry down to 7/8 of the cap; when the title holds more than that, nothing it holds goes
// and the registry grows past the cap (the next sweep comes 1/8 of the cap later). The composition is logged at each
// power-of-two sweep. g_placed_ranges_mutex held; `out` gets the references to release outside the lock.
// PROJECTL6_TEXTURE_USED (default on; =0 off): nor one a draw or dispatch used in the last 30 s (texture_used_hook: the
// table scan of issued draws/dispatches met a T# naming its image; PROJECTL6_TEXTURE_USED_MS=<ms> sets another window).
// "Filed recently" is about a view being created, not used: the loading-screen slideshow pictures are textures the
// title released but keeps drawing through T#s it wrote long before (on the console a T# names title memory), and they
// went in the third class one by one once the registry was full. When the protected ones (held + filed + used)
// exceed the target, the registry grows past the cap (logged once) instead of dropping one of them.
bool pl6_texture_used_sweep() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_TEXTURE_USED", v, sizeof v) && v[0] == '0');
    }();
    return on;
}
bool pl6_texture_validity() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_TEXTURE_VALIDITY", v, sizeof v) && v[0] == '0');
    }();
    return on;
}
std::size_t g_texture_sweep_at = 0;  // the registry size that starts the next sweep (0: the cap)

void sweep_textures_locked(std::size_t keep_max, std::vector<ID3D12Resource*>& out) {
    static const std::uint64_t recent_ms = [] {
        char v[16] = {};
        if (pl6_env::GetA("PROJECTL6_TEXTURE_RECENT_MS", v, sizeof v)) return std::uint64_t(std::strtoull(v, nullptr, 10));
        return std::uint64_t(10000);
    }();
    static const std::uint64_t used_ms = [] {
        char v[16] = {};
        if (pl6_env::GetA("PROJECTL6_TEXTURE_USED_MS", v, sizeof v)) return std::uint64_t(std::strtoull(v, nullptr, 10));
        return std::uint64_t(30000);
    }();
    const bool use_used = pl6_texture_used_sweep() && rt::d3d12_xs::texture_used_hook && used_ms;
    auto& v = g_placed_textures;
    const std::size_t n = v.size();
    // PROJECTL6_TEXTURE_USED_EVER (default on; =0 off): a released texture a draw used at some time, but not in the last
    // window, is its own class (used_before), dropped only after every never-used one, the longest unused first. Run
    // 166: the slideshow pictures went grey with the window on: the registry drops in insertion order, so the pictures
    // loaded first went first, and a slideshow draws one picture at a time (each one's T# is met by the table scan
    // only while it is on screen; sweep #2: 4 used, 10732 mapped, 3438 superseded); the next picture's T# then named
    // a texture that was gone (PROJECTL6_TEXTURE_USED: 32769 such lookups). A superseded texture a draw ever used is
    // used_before too: overlap of two placed textures is also aliasing, which the console allows with both alive.
    static const bool used_ever = [] {
        char e[4] = {};
        return !(pl6_env::GetA("PROJECTL6_TEXTURE_USED_EVER", e, sizeof e) && e[0] == '0');
    }();
    // PROJECTL6_TEXTURE_VIEW_KEEP (default on; =0 off): a texture slot 70 made for a view by address
    // (create_at_view_address) whose memory is still mapped and holds no newer texture is kept (view_kept): the
    // title never had an object of it to release; its T#s name that memory, which on the console stays sampleable
    // for as long as it is mapped. Run 204: sweep #1 dropped 421 such "oldest released" ones during the load, among
    // them the 1x1 R8G8B8A8_UINT texture (runtime image 0x100000800, title 0x4856fca000) that the tiled deferred
    // lighting (lib_ps_04923) reads through T# s8+0x7a0 as its per-pixel coverage mask: the fallback's zero
    // killed every lighting pixel and the scene (HDR buffer, then plane 0) stayed black (fd193..fd203).
    static const bool view_keep = [] {
        char e[4] = {};
        return !(pl6_env::GetA("PROJECTL6_TEXTURE_VIEW_KEEP", e, sizeof e) && e[0] == '0');
    }();
    enum : std::uint8_t { held, recent, mapped, gone, superseded, used, used_before, view_kept };
    std::vector<std::uint8_t> kind(n, mapped);
    std::vector<std::uint64_t> last_used(n, 0);
    // Superseded: a newer texture (a later index) overlaps it. Both ranges are a lower bound of the texture's bytes,
    // so an overlap found is a real one. Each base looks at most 64 bases above it.
    {
        std::vector<std::uint32_t> by_base(n);
        for (std::size_t i = 0; i < n; ++i) by_base[i] = std::uint32_t(i);
        std::sort(by_base.begin(), by_base.end(), [&](std::uint32_t a, std::uint32_t b) { return v[a].base < v[b].base; });
        for (std::size_t k = 0; k < n; ++k) {
            const PlacedRange& lo = v[by_base[k]];
            if (!lo.bytes) continue;
            for (std::size_t m = k + 1; m < n && m - k <= 64 && v[by_base[m]].base < lo.base + lo.bytes; ++m)
                kind[std::min(by_base[k], by_base[m])] = superseded;
        }
    }
    const ULONGLONG now = GetTickCount64();
    unsigned count[8] = {};
    for (std::size_t i = 0; i < n; ++i) {
        ID3D12Resource* r = v[i].resource;
        r->AddRef();
        if (r->Release() > 1) {
            kind[i] = held;
        } else if (const std::uint64_t filed = rt::d3d12_xs::texture_filed_hook ? rt::d3d12_xs::texture_filed_hook(r) : 0;
                   filed && now - filed < recent_ms) {
            kind[i] = recent;
        } else if (const std::uint64_t last_use = (last_used[i] = use_used ? rt::d3d12_xs::texture_used_hook(r) : 0);
                   last_use && now - last_use < used_ms) {
            kind[i] = used;
        } else if (kind[i] != superseded || (used_ever && last_use)) {
            MEMORY_BASIC_INFORMATION mbi{};
            if (!VirtualQuery(reinterpret_cast<const void*>(v[i].base), &mbi, sizeof mbi) || mbi.State != MEM_COMMIT)
                kind[i] = gone;
            else if (used_ever && last_use)
                kind[i] = used_before;
        }
        if (view_keep && v[i].view_made && (kind[i] == mapped || kind[i] == used_before)) kind[i] = view_kept;
        ++count[kind[i]];
    }
    const std::size_t target = keep_max - keep_max / 8;
    std::size_t excess = n > target ? n - target : 0;
    unsigned dropped[8] = {};
    for (const std::uint8_t pass : {std::uint8_t(gone), std::uint8_t(superseded), std::uint8_t(mapped)}) {
        for (std::size_t i = 0; i < n && excess; ++i) {
            if (kind[i] != pass) continue;
            kind[i] = 0xff;  // dropped
            ++dropped[pass];
            --excess;
        }
    }
    if (excess && count[used_before]) {  // PROJECTL6_TEXTURE_USED_EVER: then the ones used longest ago
        std::vector<std::uint32_t> order;
        order.reserve(count[used_before]);
        for (std::size_t i = 0; i < n; ++i)
            if (kind[i] == used_before) order.push_back(std::uint32_t(i));
        std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return last_used[a] < last_used[b]; });
        for (std::size_t j = 0; j < order.size() && excess; ++j) {
            kind[order[j]] = 0xff;
            ++dropped[used_before];
            --excess;
        }
    }
    // Held, filed and used ones are never dropped: what is left of the excess stays, past the cap.
    if (excess) {
        static bool grew = false;
        if (!grew) {
            grew = true;
            std::fprintf(stderr,
                         "[rt] d3d12_xs: PROJECTL6_TEXTURE_USED: the slot-133 registry grows past its cap %zu (%zu textures, "
                         "target %zu): %u held by the title + %u filed in the last %llu ms + %u used by a draw in the "
                         "last %llu ms are protected, %zu more than the target kept; logged once\n",
                         keep_max, n, target, count[held], count[recent], static_cast<unsigned long long>(recent_ms),
                         count[used], static_cast<unsigned long long>(used_ms), excess);
        }
    }
    std::size_t write = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (kind[i] == 0xff) {
            if (const auto at = g_texture_at.find(v[i].base); at != g_texture_at.end() && at->second == v[i].resource)
                g_texture_at.erase(at);
            out.push_back(v[i].resource);
            continue;
        }
        v[write++] = v[i];
    }
    v.resize(write);
    g_texture_sweep_at = std::max(keep_max, write + keep_max / 8);
    static std::uint64_t sweeps = 0;
    const std::uint64_t s = ++sweeps;
    if ((s & (s - 1)) == 0)
        std::fprintf(stderr,
                     "[rt] d3d12_xs: PROJECTL6_TEXTURE_VALIDITY: sweep #%llu of %zu slot-133 textures (cap %zu): %u held by "
                     "the title, %u released but filed in the last %llu ms, %u released but used by a draw recently "
                     "(last %llu ms%s), %u released with pages mapped, %u released "
                     "with pages gone, %u released and superseded (a newer texture overlaps their memory); dropped %u "
                     "gone + %u superseded + %u oldest released + %u used by a draw before (of %u, PROJECTL6_TEXTURE_USED_EVER), %zu kept "
                     "(next sweep at %zu; %u made for views by address kept, PROJECTL6_TEXTURE_VIEW_KEEP)\n",
                     static_cast<unsigned long long>(s), n, keep_max, count[held], count[recent],
                     static_cast<unsigned long long>(recent_ms), count[used], static_cast<unsigned long long>(used_ms),
                     use_used ? "" : ", PROJECTL6_TEXTURE_USED off", count[mapped], count[gone], count[superseded],
                     dropped[gone], dropped[superseded], dropped[mapped], dropped[used_before], count[used_before], write,
                     g_texture_sweep_at, count[view_kept]);
}

ID3D12Resource* find_placed_texture(std::uint64_t va) {
    std::lock_guard lock(g_placed_ranges_mutex);
    const auto it = g_texture_at.find(va);
    return it == g_texture_at.end() ? nullptr : it->second;
}

bool find_placed_range(std::uint64_t va, PlacedRange& out) {
    std::lock_guard lock(g_placed_ranges_mutex);
    const PlacedBuffer* best = nullptr;
    std::uint64_t best_base = 0;
    // Bases at or below va, down to the largest buffer's size below it.
    for (auto it = g_placed_ranges.upper_bound(va); it != g_placed_ranges.begin();) {
        --it;
        if (va - it->first >= g_placed_largest) break;
        if (va - it->first < it->second.size && (!best || it->second.order < best->order)) {
            best = &it->second;
            best_base = it->first;
        }
    }
    if (!best) return false;
    out = {best_base, best->size, best->resource};
    return true;
}

std::mutex g_page_pools_mutex;
std::vector<PagePool> g_page_pools;

HRESULT proxy_register_page_pool(DeviceProxy* /*self*/, std::uint64_t va, std::uint64_t pages, std::uint64_t* out) {
    note_slot(74);
    if (!va || !pages) return E_INVALIDARG;
    {
        std::lock_guard lock(g_page_pools_mutex);
        g_page_pools.push_back({va, pages});
    }
    if (out) *out = va;
    std::fprintf(stderr, "[rt] d3d12_xs: slot 74 page pool at 0x%llx, %llu pages, recorded\n",
                 static_cast<unsigned long long>(va), static_cast<unsigned long long>(pages));
    return S_OK;
}

}  // namespace xs_impl
}  // namespace rt::d3d12_xs
