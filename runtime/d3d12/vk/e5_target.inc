// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 28095-28508):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: fault tables, the E5 render target and storage.
// Preceded by: d3d12/vk/table_scan.inc.
// PROJECTL6_FRAME_DUMP: what the T# at arena offset `offset` names (one line): its words, decoded fields (GFX10
// SW_MODE in word 3 [24:20]), whether the descriptor hash table knows those exact bytes (a shader samples the
// fallback image when it does not), and the texture behind its address: a texture the runtime made (its contents,
// image vs. title memory) or the title's own memory (a T# the title wrote itself).
// ---- PROJECTL6_FAULT_TABLES ------------------------------------------------------------------------------------------------
// PROJECTL6_FAULT_TABLES (default "lib_cs_01938,lib_cs_03399,lib_cs_00873"; =0 off): the last 16 recorded direct dispatches
// of those programs (user data, group counts, when), and the V# list of each name's first 4 dispatches at record time
// (a healthy reference). At a device fault, one block: the dispatches newest first (the PROJECTL6_GPU_SLOW one marked),
// each with its user-data words and its root tables' V#s against the fault VAs (DeviceState::fault_tables_vsharps),
// then the T# entries whose image memory covers a fault device address.
namespace {
struct FaultTableDispatch {
    std::uintptr_t pipeline = 0;
    char name[48] = {};
    std::uint32_t ud[32] = {};
    std::uint32_t x = 0, y = 0, z = 0;
    ULONGLONG tick = 0;
    std::uint64_t n = 0;  // this name's dispatch number
};
struct FaultTables {
    std::mutex mutex;  // leaf
    std::vector<std::string> names;
    std::unordered_map<std::uintptr_t, int> verdict;  // pipeline -> name index, -1 none
    std::uint64_t counts[8] = {};
    FaultTableDispatch ring[16];
    std::uint64_t written = 0;
};
FaultTables& fault_tables() {
    static FaultTables* t = [] {
        auto* f = new FaultTables;
        char v[512] = {};
        const DWORD n = pl6_env::GetA("PROJECTL6_FAULT_TABLES", v, sizeof v);
        const std::string text = n && n < sizeof v ? std::string(v) : std::string("lib_cs_01938,lib_cs_03399,lib_cs_00873");
        if (text != "0")
            for (std::size_t at = 0; at < text.size() && f->names.size() < 8;) {
                std::size_t end = text.find_first_of(",;", at);
                if (end == std::string::npos) end = text.size();
                std::string name = text.substr(at, end - at);
                while (!name.empty() && name.front() == ' ') name.erase(name.begin());
                while (!name.empty() && name.back() == ' ') name.pop_back();
                if (!name.empty()) f->names.push_back(name);
                at = end + 1;
            }
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_FAULT_TABLES: %zu program name(s) watched for the fault report (%s)\n",
                     f->names.size(), text.c_str());
        return f;
    }();
    return *t;
}
}  // namespace

// PROJECTL6_E5_RENDER_TARGET (d3d12_com.h): on unless set to 0.
bool pl6_e5_render_target() {
    static const bool on = [] {
        char v[8] = {};
        const DWORD n = pl6_env::GetA("PROJECTL6_E5_RENDER_TARGET", v, sizeof v);
        const bool value = !(n && n < sizeof v && v[0] == '0');
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_RENDER_TARGET %s: R9G9B9E5 render targets stored as R32_UINT %s\n",
                     value ? "on" : "off", value ? "take packed RGB9E5 draws and clears" : "are written nowhere");
        return value;
    }();
    return on;
}
namespace {
struct E5Targets {
    static constexpr int slots = 16;
    std::mutex mutex;  // leaf: noting a target, the periodic report
    std::atomic<int> count{0};
    std::atomic<std::uintptr_t> resource[slots]{};
    unsigned width[slots] = {}, height[slots] = {};
    std::atomic<std::uint64_t> draws[slots]{};
    std::uint64_t reported[slots] = {};
    std::atomic<std::uint64_t> lost[slots]{};  // draws whose pipeline packs nothing (output lost)
    std::uint64_t lost_reported[slots] = {};
    std::atomic<int> lost_shown{0};
    std::unordered_set<std::uintptr_t> packed_pipelines;  // under mutex
    bool fill_pending[slots] = {};  // PROJECTL6_E5_DEBUG_FILL: noted, not filled yet (under mutex)
    unsigned next = 0;  // the slot a new target takes once all are used
    std::atomic<ULONGLONG> last{0};
};
E5Targets& e5_targets() {
    static E5Targets* t = new E5Targets;  // never freed: draws may count during shutdown
    return *t;
}
}  // namespace

void console_e5_target_note(std::uintptr_t resource, unsigned width, unsigned height) {
    if (!resource) return;
    // The replay keys a formats-from-targets variant E5B9G9R9 for such a target (pl6::target_variant_format).
    pl6::replay_e5_target.store(+[](std::uintptr_t id) { return console_e5_target_slot(id) >= 0; },
                                    std::memory_order_relaxed);
    E5Targets& t = e5_targets();
    std::lock_guard lock(t.mutex);
    const int n = t.count.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i)
        if (t.resource[i].load(std::memory_order_relaxed) == resource) {
            t.width[i] = width;  // a released resource's address taken by a new one
            t.height[i] = height;
            return;
        }
    const int slot = n < E5Targets::slots ? n : int(t.next++ % E5Targets::slots);
    t.width[slot] = width;
    t.height[slot] = height;
    t.draws[slot].store(0, std::memory_order_relaxed);
    t.reported[slot] = 0;
    t.resource[slot].store(resource, std::memory_order_release);
    if (n < E5Targets::slots) t.count.store(n + 1, std::memory_order_release);
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_RENDER_TARGET: resource %p %ux%u takes packed RGB9E5 draws (R32_UINT image, "
                 "slot %d)\n", reinterpret_cast<void*>(resource), width, height, slot);
    t.fill_pending[slot] = true;  // PROJECTL6_E5_DEBUG_FILL: filled at its first draw (e5_debug_fill), outside this lock
}

namespace {
// PROJECTL6_E5_DEBUG_FILL=<hex dword> (off by default): the E5 target's R32_UINT image is filled with that word at its
// first recorded draw and again after each PROJECTL6_E5_STATS readback, so the next readback tells whether the draws in
// between touched the attachment (still the fill: nothing landed; zero: they wrote packed zero). 84020100 is (1,1,1).
bool e5_fill_value(std::uint32_t& value) {
    static const std::pair<bool, std::uint32_t> v = [] {
        char s[16] = {};
        const DWORD n = pl6_env::GetA("PROJECTL6_E5_DEBUG_FILL", s, sizeof s);
        if (!n || n >= sizeof s) return std::pair<bool, std::uint32_t>{false, 0};
        const std::uint32_t x = std::uint32_t(std::strtoul(s, nullptr, 16));
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_DEBUG_FILL: E5 targets are filled with 0x%08x at their first draw and "
                     "after each PROJECTL6_E5_STATS readback\n", x);
        return std::pair<bool, std::uint32_t>{true, x};
    }();
    value = v.second;
    return v.first;
}
void e5_debug_fill(ID3D12Resource* resource) {
    std::uint32_t value = 0;
    if (!resource || !e5_fill_value(value)) return;
    const D3D12_RESOURCE_DESC desc = resource->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.Width > 8192 || desc.Height > 8192) return;
    const UINT w = UINT(desc.Width), h = desc.Height;
    const std::vector<std::uint32_t> texels(std::size_t(w) * h, value);
    const HRESULT hr = resource->WriteToSubresource(0, nullptr, texels.data(), w * 4, w * h * 4);
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_DEBUG_FILL: resource %p %ux%u filled with 0x%08x: hr 0x%08lx\n",
                 static_cast<void*>(resource), w, h, value, static_cast<unsigned long>(hr));
}
}  // namespace

// PROJECTL6_E5_STORAGE (d3d12_com.h): on unless set to 0.
bool pl6_e5_storage() {
    static const bool on = pl6_on("PROJECTL6_E5_STORAGE");
    return on;
}
namespace {
struct E5Storage {
    std::mutex mutex;  // leaf (taken under descriptor_mutex by bind_image)
    bool known = false;
    std::uint32_t words[8] = {};
    std::uint64_t binds = 0;
};
E5Storage& e5_storage() {
    static E5Storage* s = new E5Storage;
    return *s;
}
}  // namespace

void console_e5_storage_note(const std::uint32_t words[8], std::uint64_t address, std::uint32_t gfx10_format,
                             std::uint32_t index, int dimension) {
    E5Storage& s = e5_storage();
    std::uint64_t n;
    {
        std::lock_guard lock(s.mutex);
        std::memcpy(s.words, words, sizeof s.words);
        s.known = true;
        n = ++s.binds;
    }
    if (n <= 16 || (n & (n - 1)) == 0)
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_STORAGE: T# 5_9_9_9 (gfx10 format %u) of the R32_UINT image at 0x%llx "
                     "bound at the uint storage binding and r32ui (index %u, dimension %d); the float storage binding "
                     "keeps the fallback: a float image_store through it is lost #%llu; T# %08x %08x %08x %08x %08x "
                     "%08x %08x %08x\n", gfx10_format, static_cast<unsigned long long>(address), index, dimension,
                     static_cast<unsigned long long>(n), words[0], words[1], words[2], words[3], words[4], words[5],
                     words[6], words[7]);
}

bool console_e5_storage_words(std::uint32_t out[8]) {
    E5Storage& s = e5_storage();
    std::lock_guard lock(s.mutex);
    if (!s.known) return false;
    std::memcpy(out, s.words, sizeof s.words);
    return true;
}

int console_e5_target_slot(std::uintptr_t resource) {
    if (!resource) return -1;
    E5Targets& t = e5_targets();
    const int n = t.count.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i)
        if (t.resource[i].load(std::memory_order_relaxed) == resource) return i;
    return -1;
}

void console_e5_pipeline_packed(std::uintptr_t pipeline) {
    E5Targets& t = e5_targets();
    std::lock_guard lock(t.mutex);
    t.packed_pipelines.insert(pipeline);
}

void console_e5_target_draw(int slot, std::uintptr_t pipeline) {
    if (slot < 0 || slot >= E5Targets::slots) return;
    E5Targets& t = e5_targets();
    bool packed, fill = false;
    {
        std::lock_guard lock(t.mutex);
        packed = t.packed_pipelines.count(pipeline) != 0;
        std::swap(fill, t.fill_pending[slot]);
    }
    if (fill) e5_debug_fill(reinterpret_cast<ID3D12Resource*>(t.resource[slot].load(std::memory_order_relaxed)));
    if (packed) {
        t.draws[slot].fetch_add(1, std::memory_order_relaxed);
    } else {
        // A pipeline that does not pack RGB9E5 at an E5 location (no R9G9B9E5 RTV format in its desc, a PSO whose
        // formats come from the bound targets, a blending one, a failed edit): its colour cannot reach the
        // R32_UINT image as packed bits.
        t.lost[slot].fetch_add(1, std::memory_order_relaxed);
        if (t.lost_shown.fetch_add(1, std::memory_order_relaxed) < 8) {
            const std::string names = console_pipeline_info(pipeline);  // pipeline_info_mutex, not t.mutex
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_RENDER_TARGET: draw with unpatched pipeline %p %s into resource "
                         "%p: output lost\n", reinterpret_cast<void*>(pipeline), names.c_str(),
                         reinterpret_cast<void*>(t.resource[slot].load(std::memory_order_relaxed)));
        }
    }
    const ULONGLONG now = GetTickCount64();
    ULONGLONG before = t.last.load(std::memory_order_relaxed);
    if ((before && now - before < 10000) || !t.last.compare_exchange_strong(before, now)) return;
    {
    std::lock_guard lock(t.mutex);
    const int n = t.count.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i) {
        const std::uint64_t d = t.draws[i].load(std::memory_order_relaxed);
        const std::uint64_t l = t.lost[i].load(std::memory_order_relaxed);
        if (d == t.reported[i] && l == t.lost_reported[i]) continue;
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_RENDER_TARGET: resource %p %ux%u: %llu draws packed (%llu in all), "
                     "%llu with unpatched pipelines (output lost; %llu in all)\n",
                     reinterpret_cast<void*>(t.resource[i].load(std::memory_order_relaxed)), t.width[i], t.height[i],
                     static_cast<unsigned long long>(d - t.reported[i]), static_cast<unsigned long long>(d),
                     static_cast<unsigned long long>(l - t.lost_reported[i]), static_cast<unsigned long long>(l));
        t.reported[i] = d;
        t.lost_reported[i] = l;
    }
    }
    // PROJECTL6_E5_STATS (default on; =0 off): what the target image holds, read back once a period (a staged copy of
    // the R32_UINT image, what the GPU wrote by now): nonzero dwords and the centre texel decoded. The resource is
    // alive: the draw being recorded binds it.
    static const bool stats = [] {
        char v[8] = {};
        const DWORD k = pl6_env::GetA("PROJECTL6_E5_STATS", v, sizeof v);
        return !(k && k < sizeof v && v[0] == '0');
    }();
    if (!stats) return;
    auto* resource = reinterpret_cast<ID3D12Resource*>(t.resource[slot].load(std::memory_order_relaxed));
    if (!resource) return;
    const D3D12_RESOURCE_DESC desc = resource->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.Width > 8192 || desc.Height > 8192) return;
    const UINT w = UINT(desc.Width), h = desc.Height;
    std::vector<std::uint32_t> texels(std::size_t(w) * h);
    const HRESULT hr = resource->ReadFromSubresource(texels.data(), w * 4, w * h * 4, 0, nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_STATS: resource %p readback failed 0x%08lx\n",
                     static_cast<void*>(resource), static_cast<unsigned long>(hr));
        return;
    }
    std::size_t nonzero = 0;
    std::uint32_t largest_exp = 0;
    for (const std::uint32_t v : texels) {
        nonzero += v != 0;
        largest_exp = std::max(largest_exp, v >> 27);
    }
    const auto decode = [](std::uint32_t v, unsigned k) {
        return std::ldexp(double((v >> (9 * k)) & 0x1ffu), int(v >> 27) - 24);
    };
    const std::uint32_t c = texels[std::size_t(h / 2) * w + w / 2];
    const std::uint32_t q = texels[std::size_t(h / 4) * w + w / 4];
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_E5_STATS: resource %p %ux%u: nonzero %zu of %zu dwords, largest exponent "
                 "%u; texel(%u,%u) = 0x%08x = %g,%g,%g; texel(%u,%u) = 0x%08x = %g,%g,%g\n",
                 static_cast<void*>(resource), w, h, nonzero, texels.size(), largest_exp, w / 2, h / 2, c,
                 decode(c, 0), decode(c, 1), decode(c, 2), w / 4, h / 4, q, decode(q, 0), decode(q, 1), decode(q, 2));
    e5_debug_fill(resource);  // PROJECTL6_E5_DEBUG_FILL: the next readback shows what the draws in between wrote
}

void console_fault_tables_note(std::uintptr_t pipeline, const std::uint32_t* ud, std::uint32_t x, std::uint32_t y,
                               std::uint32_t z) {
    FaultTables& f = fault_tables();
    if (f.names.empty() || !pipeline || !ud) return;
    int which = -1;
    {
        std::lock_guard lock(f.mutex);
        const auto it = f.verdict.find(pipeline);
        if (it != f.verdict.end()) which = it->second;
        else which = -2;
    }
    if (which == -2) {  // first sight of this pipeline: its name, outside the lock
        const std::string name = console_compute_name(pipeline);
        which = -1;
        for (std::size_t i = 0; i < f.names.size(); ++i)
            if (name.find(f.names[i]) != std::string::npos) which = int(i);
        std::lock_guard lock(f.mutex);
        if (f.verdict.size() > 65536) f.verdict.clear();
        f.verdict[pipeline] = which;
    }
    if (which < 0) return;
    std::uint64_t n = 0;
    {
        std::lock_guard lock(f.mutex);
        n = ++f.counts[which];
        FaultTableDispatch& e = f.ring[f.written++ % std::size(f.ring)];
        e.pipeline = pipeline;
        std::snprintf(e.name, sizeof e.name, "%s", f.names[std::size_t(which)].c_str());
        std::memcpy(e.ud, ud, sizeof e.ud);
        e.x = x;
        e.y = y;
        e.z = z;
        e.tick = GetTickCount64();
        e.n = n;
    }
    if (n > 4) return;
    DeviceState* d = DeviceState::console.load();
    if (!d) return;
    std::string ud_text;
    char t[24];
    for (int k = 0; k < 32; ++k) {
        std::snprintf(t, sizeof t, "%s%08x", k % 8 ? " " : k ? " / " : "", ud[k]);
        ud_text += t;
    }
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_FAULT_TABLES: %s dispatch #%llu at record time (%u x %u x %u): ud %s%s\n",
                 f.names[std::size_t(which)].c_str(), static_cast<unsigned long long>(n), x, y, z, ud_text.c_str(),
                 d->fault_tables_vsharps(ud, {}, false).c_str());
}

// The fault report's block; `at` are the fault's data device addresses.
static void console_fault_tables_report(DeviceState* d, const std::vector<std::uint64_t>& at) {
    FaultTables& f = fault_tables();
    std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_FAULT_TABLES begin\n");
    std::vector<std::uint64_t> faults;  // as VA48 (heap_base + VA)
    for (const std::uint64_t a : at)
        if (d->arena.address) faults.push_back((a - d->arena.address) & ((std::uint64_t(1) << 48) - 1));
    std::string slow;
    {
        std::lock_guard lock(pl6::gpu_times::g_slow_text_mutex);
        slow = pl6::gpu_times::g_slow_text;
    }
    std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_FAULT_TABLES: the last PROJECTL6_GPU_SLOW command: %s\n",
                 slow.empty() ? "none" : slow.c_str());
    std::vector<FaultTableDispatch> list;
    {
        std::unique_lock lock(f.mutex, std::try_to_lock);
        for (int k = 0; k < 200 && !lock.owns_lock(); ++k) {
            Sleep(10);
            (void)lock.try_lock();
        }
        if (lock.owns_lock()) {
            const std::uint64_t kept = std::min<std::uint64_t>(f.written, std::size(f.ring));
            for (std::uint64_t k = 0; k < kept; ++k) list.push_back(f.ring[(f.written - 1 - k) % std::size(f.ring)]);
        }
    }
    const ULONGLONG now = GetTickCount64();
    unsigned shown = 0;
    for (const FaultTableDispatch& e : list) {
        const bool stuck = !slow.empty() && slow.find(e.name) != std::string::npos;
        if (shown >= 8 && !stuck) continue;
        ++shown;
        std::string ud_text;
        char t[24];
        for (int k = 0; k < 32; ++k) {
            std::snprintf(t, sizeof t, "%s%08x", k % 8 ? " " : k ? " / " : "", e.ud[k]);
            ud_text += t;
        }
        std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_FAULT_TABLES: %s dispatch #%llu (%u x %u x %u) recorded %llu ms ago%s: "
                     "ud %s%s\n", e.name, static_cast<unsigned long long>(e.n), e.x, e.y, e.z,
                     static_cast<unsigned long long>(now - e.tick),
                     stuck ? " [the PROJECTL6_GPU_SLOW program]" : "", ud_text.c_str(),
                     d->fault_tables_vsharps(e.ud, faults, true).c_str());
        std::fflush(stderr);
    }
    if (list.empty()) std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_FAULT_TABLES: no watched dispatch recorded\n");
    // T# entries whose image memory (the last bind the driver reported) covers a fault device address.
    std::vector<std::pair<VkImage, std::uint64_t>> images;  // image, T# address
    {
        std::unique_lock lock(d->descriptor_mutex, std::try_to_lock);
        for (int k = 0; k < 200 && !lock.owns_lock(); ++k) {
            Sleep(10);
            (void)lock.try_lock();
        }
        if (lock.owns_lock()) {
            std::unordered_set<VkImage> seen;
            for (const auto& [key, entry] : d->image_entries)
                if (entry.image && seen.insert(entry.image).second) images.push_back({entry.image, entry.address});
        } else {
            std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_FAULT_TABLES: the descriptor lock was busy: no T# pass\n");
        }
    }
    unsigned covering = 0;
    for (const auto& [image, address] : images) {
        std::uint64_t base = 0, size = 0;
        if (!pl6_range_of(reinterpret_cast<std::uint64_t>(image), base, size)) continue;
        for (const std::uint64_t a : at)
            if (a >= base && a - base < size && covering < 16) {
                ++covering;
                std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_FAULT_TABLES: T# address 0x%llx: live VkImage %p at device "
                             "0x%llx + 0x%llx covers 0x%llx (+0x%llx)\n", static_cast<unsigned long long>(address),
                             static_cast<void*>(image), static_cast<unsigned long long>(base),
                             static_cast<unsigned long long>(size), static_cast<unsigned long long>(a),
                             static_cast<unsigned long long>(a - base));
            }
    }
    std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_FAULT_TABLES end (%zu images with T# entries checked, %u cover a fault "
                 "address)\n", images.size(), covering);
    std::fflush(stderr);
}

