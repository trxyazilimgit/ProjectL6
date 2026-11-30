// Title-memory usage statistics (PROJECTL6_MEM_STATS=1; off: one branch at each hook, no thread, no memory).
//
// Data for a later "split memory by usage" design: which title pages the CPU keeps writing after load, and which the
// GPU only reads after their first fill. The unit is the 64 KiB page of the title address window (the GPU page
// table's page; each import of the window is made of them), grouped into regions of consecutive pages of one import
// and one class for the report.
//
// How each fact is found (no page-fault tracking):
// - contents: a sampler thread (below normal priority) hashes every imported page every PROJECTL6_MEM_STATS_SECONDS
//   (default 10). A page whose hash changed was written in that interval: by the CPU, or by the GPU when the page is
//   in a GPU-writable resource (UAV, render target, depth). Its first change and its changes after the first 60 s
//   of the run are counted (one at most an interval: the rate saturates at 60 / interval a minute).
// - GPU use: the submissions' lookups of title addresses (root views, vertex and index buffers, title-placed
//   buffers) counted per page. A shader's own loads through descriptors are not seen.
// - GPU writes: the page lies in a title-placed resource created with UAV, render-target or depth flags.
// - CPU reads back: Map of such a resource with a non-empty read range.
//
// Every 60 s and at exit: MiB per class (GPU-only after load; CPU-written rarely, under once a minute; CPU-written
// often; GPU-written + CPU-read), the 20 largest regions per class (VA, size, resource kind) and, through the
// device's callback, the VRAM and host-visible totals. No contents are logged: addresses and sizes only.
#pragma once

#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pl6::mem_stats {

inline bool on() {
    static const bool yes = [] {
        char v[4] = {};
        return pl6_env::GetA("PROJECTL6_MEM_STATS", v, sizeof v) && v[0] == '1';
    }();
    return yes;
}

constexpr std::uint64_t kPage = std::uint64_t(1) << 16;

// The hash of one page; false when it cannot be read (unmapped meanwhile). No C++ objects: __try needs none.
inline bool hash_page(const void* page, std::uint64_t* out) {
    __try {
        const auto* w = static_cast<const volatile std::uint64_t*>(page);
        std::uint64_t a = 0x9E3779B97F4A7C15ull, b = 0xC2B2AE3D27D4EB4Full, c = 0x165667B19E3779F9ull,
                      d = 0x27D4EB2F165667C5ull;
        for (std::size_t i = 0; i < kPage / 8; i += 4) {
            a = (a ^ w[i]) * 0x100000001B3ull;
            b = (b ^ w[i + 1]) * 0x100000001B3ull;
            c = (c ^ w[i + 2]) * 0x100000001B3ull;
            d = (d ^ w[i + 3]) * 0x100000001B3ull;
        }
        *out = a ^ (b << 1) ^ (c << 2) ^ (d << 3) ^ (b >> 7) ^ (d >> 13);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

class Stats {
public:
    using Imports = std::function<void(std::vector<std::pair<std::uint64_t, std::uint64_t>>&)>;  // [lo, hi)
    using Placement = std::function<void()>;  // logs the VRAM and host-visible totals

    static Stats& get() {
        static Stats* stats = new Stats;  // never destroyed: the sampler thread uses it to the end
        return *stats;
    }

    void start(Imports imports, Placement placement) {
        std::lock_guard lock(mutex_);
        if (started_) return;
        started_ = true;
        imports_ = std::move(imports);
        placement_ = std::move(placement);
        char v[16] = {};
        if (pl6_env::GetA("PROJECTL6_MEM_STATS_SECONDS", v, sizeof v) && std::strtoul(v, nullptr, 10))
            interval_ = std::clamp(unsigned(std::strtoul(v, nullptr, 10)), 1u, 60u);
        began_ = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[rt] mem stats: on (PROJECTL6_MEM_STATS=1): imported title pages hashed every %u s, a "
                             "summary every 60 s and at exit\n",
                     interval_);
        std::thread([this] { run(); }).detach();
    }

    void note_resource(std::uint64_t va, std::uint64_t size, const char* kind, bool gpu_writable) {
        if (!va || !size) return;
        std::lock_guard lock(mutex_);
        resources_[va] = Resource{size, kind, gpu_writable, false};
    }
    void forget_resource(std::uint64_t va) {
        std::lock_guard lock(mutex_);
        resources_.erase(va);
    }
    void note_cpu_read(std::uint64_t va) {
        std::lock_guard lock(mutex_);
        if (auto it = resources_.find(va); it != resources_.end()) it->second.cpu_reads = true;
    }
    void note_gpu_use(std::uint64_t va) {
        std::lock_guard lock(mutex_);
        ++pages_[va / kPage].gpu_uses;
    }

    // At exit (the process's last summary).
    void final_summary() {
        if (!started_) return;
        summary("at exit");
    }

private:
    struct Page {
        std::uint64_t hash = 0;
        std::uint64_t gpu_uses = 0;
        std::uint32_t first_seen_s = 0, first_change_s = 0;  // seconds into the run; 0: not yet
        std::uint32_t changes = 0, changes_after_load = 0;
        bool hashed = false;
        bool imported = false;  // in the last sample's imports
    };
    struct Resource {
        std::uint64_t size = 0;
        const char* kind = "";
        bool gpu_writable = false;
        bool cpu_reads = false;
    };
    enum Class { gpu_only, cpu_rarely, cpu_often, gpu_written_cpu_read, gpu_written, kClasses };

    std::uint32_t seconds() const {
        return std::uint32_t(
            std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - began_).count());
    }

    void run() {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        std::uint32_t last_summary = 0;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
        for (;;) {
            Sleep(interval_ * 1000);
            ranges.clear();
            imports_(ranges);
            sample(ranges);
            const std::uint32_t now = seconds();
            if (now - last_summary >= 60) {
                last_summary = now;
                summary("every 60 s");
            }
        }
    }

    void sample(const std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges) {
        const std::uint32_t now = std::max<std::uint32_t>(1, seconds());
        const auto started = std::chrono::steady_clock::now();
        std::size_t hashed = 0;
        {
            std::lock_guard lock(mutex_);
            for (auto& [index, page] : pages_) page.imported = false;
        }
        for (const auto& [lo, hi] : ranges)
            for (std::uint64_t at = lo & ~(kPage - 1); at < hi; at += kPage) {
                std::uint64_t h = 0;
                if (!hash_page(reinterpret_cast<const void*>(at), &h)) continue;  // hashed without the lock
                ++hashed;
                std::lock_guard lock(mutex_);
                Page& page = pages_[at / kPage];
                page.imported = true;
                if (!page.hashed) {
                    page.hashed = true;
                    page.hash = h;
                    page.first_seen_s = now;
                    continue;
                }
                if (page.hash == h) continue;
                page.hash = h;
                ++page.changes;
                if (!page.first_change_s) page.first_change_s = now;
                if (now > 60) ++page.changes_after_load;
            }
        sample_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        sampled_pages_ = hashed;
    }

    // The resource over `va`, or null (resources_ guarded by mutex_).
    const Resource* resource_at(std::uint64_t va, std::uint64_t* start) const {
        auto it = resources_.upper_bound(va);
        if (it == resources_.begin()) return nullptr;
        --it;
        if (va >= it->first + it->second.size) return nullptr;
        if (start) *start = it->first;
        return &it->second;
    }

    Class classify(std::uint64_t va, const Page& page, std::uint32_t now, const Resource* resource) const {
        if (resource && resource->gpu_writable)
            return resource->cpu_reads ? gpu_written_cpu_read : gpu_written;
        if (!page.changes_after_load) return gpu_only;
        const double minutes = now > 60 ? (now - 60) / 60.0 : 1.0;
        (void)va;
        return page.changes_after_load / std::max(minutes, 1.0) >= 1.0 ? cpu_often : cpu_rarely;
    }

    void summary(const char* when) {
        static const char* names[kClasses] = {"GPU-only after load", "CPU-written rarely (<1/min)",
                                              "CPU-written often", "GPU-written + CPU-read",
                                              "GPU-writable, not read back"};
        struct Region {
            std::uint64_t va = 0, bytes = 0, gpu_uses = 0;
            std::uint32_t first_seen_s = 0, first_change_s = 0, changes_after_load = 0;
            const char* kind = "";
        };
        std::vector<Region> regions[kClasses];
        std::uint64_t bytes[kClasses] = {};
        std::size_t pages = 0;
        const std::uint32_t now = seconds();
        {
            std::lock_guard lock(mutex_);
            std::vector<std::uint64_t> order;
            order.reserve(pages_.size());
            for (const auto& [index, page] : pages_)
                if (page.imported && page.hashed) order.push_back(index);
            std::sort(order.begin(), order.end());
            pages = order.size();
            Region open{};
            int open_class = -1;
            std::uint64_t open_resource = ~std::uint64_t(0);
            const auto close = [&] {
                if (open_class >= 0) regions[open_class].push_back(open);
                open_class = -1;
            };
            for (const std::uint64_t index : order) {
                const Page& page = pages_.at(index);
                const std::uint64_t va = index * kPage;
                std::uint64_t start = 0;
                const Resource* resource = resource_at(va, &start);
                const Class c = classify(va, page, now, resource);
                bytes[c] += kPage;
                const std::uint64_t res = resource ? start : ~std::uint64_t(0);
                if (open_class != int(c) || open.va + open.bytes != va || open_resource != res) {
                    close();
                    open = Region{va, 0, 0, page.first_seen_s, page.first_change_s, 0, resource ? resource->kind : ""};
                    open_class = int(c);
                    open_resource = res;
                }
                open.bytes += kPage;
                open.gpu_uses += page.gpu_uses;
                open.changes_after_load = std::max(open.changes_after_load, page.changes_after_load);
                if (page.first_change_s && (!open.first_change_s || page.first_change_s < open.first_change_s))
                    open.first_change_s = page.first_change_s;
            }
            close();
        }
        std::fprintf(stderr, "[rt] mem stats (%s, %u s): %zu title pages of 64 KiB imported (%.1f MiB), last sample "
                             "%.0f ms for %zu pages\n",
                     when, now, pages, pages * double(kPage) / 1048576.0, sample_ms_, sampled_pages_);
        for (int c = 0; c < kClasses; ++c)
            std::fprintf(stderr, "[rt] mem stats:   %-30s %10.1f MiB in %zu regions\n", names[c],
                         bytes[c] / 1048576.0, regions[c].size());
        for (int c = 0; c < kClasses; ++c) {
            auto& list = regions[c];
            std::sort(list.begin(), list.end(), [](const Region& a, const Region& b) { return a.bytes > b.bytes; });
            for (std::size_t i = 0; i < list.size() && i < 20; ++i) {
                const Region& r = list[i];
                std::fprintf(stderr, "[rt] mem stats:   %s #%zu: VA 0x%llx, %.2f MiB%s%s, first seen %u s, first "
                                     "change %u s, most changes of a page after 60 s %u, GPU lookups %llu\n",
                             names[c], i + 1, (unsigned long long)r.va, r.bytes / 1048576.0, *r.kind ? ", " : "",
                             r.kind, r.first_seen_s, r.first_change_s, r.changes_after_load,
                             (unsigned long long)r.gpu_uses);
            }
        }
        if (placement_) placement_();
    }

    std::mutex mutex_;
    bool started_ = false;
    unsigned interval_ = 10;
    Imports imports_;
    Placement placement_;
    std::chrono::steady_clock::time_point began_{};
    std::unordered_map<std::uint64_t, Page> pages_;  // by VA / 64 KiB
    std::map<std::uint64_t, Resource> resources_;    // title-placed resources by VA
    double sample_ms_ = 0;
    std::size_t sampled_pages_ = 0;
};

}  // namespace pl6::mem_stats
