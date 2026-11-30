#pragma once
// Part of the d3d12_com translation unit: included once, by d3d12/com/d3d12_com.cpp (a pure move out of the
// former shims/d3d12_com.cpp; it relies on the includes and declarations before it there).

namespace rt::d3d12 {
// Diagnostic frame debugger. PROJECTL6_FRAME_DUMP=<dir> (or 1: %TEMP%\pl6_frame\) arms it; F9 (or
// PROJECTL6_FRAME_DUMP_AT=<seconds after the first submission>) starts a dump. The next PROJECTL6_FRAME_DUMP_COUNT
// (default 400) draws, dispatches, clears and copies are then submitted one at a time: before each, the queue is
// drained; after each, the queue is drained again and a draw's or clear's first render target is read back,
// downscaled to at most 480 pixels wide and written to <dir>\d<dump>_<n>.ppm (.pgm for one-channel targets). One
// line per command goes to <dir>\d<dump>.txt: the list and command index, the kind, the pipeline's shader names and
// blend state (console_pipeline_info), the targets with format and size, viewport, scissor, counts, the first user
// data words, and the target's content after the command (non-zero bytes, mean of the first channel). Slow (seconds)
// while dumping, one getenv-cached test per ExecuteCommandLists otherwise.
namespace frame_dump {

inline const std::string& dir() {
    static const std::string d = [] {
        char v[MAX_PATH] = {};
        if (!pl6_env::GetA("PROJECTL6_FRAME_DUMP", v, sizeof v) || v[0] == '0' || !v[0]) return std::string();
        std::string out(v);
        if (out == "1") {
            char temp[MAX_PATH] = {};
            out = GetTempPathA(sizeof temp, temp) ? std::string(temp) + "pl6_frame" : std::string();
        }
        if (out.empty()) return out;
        CreateDirectoryA(out.c_str(), nullptr);
        if (out.back() != '\\' && out.back() != '/') out += '\\';
        return out;
    }();
    return d;
}

struct State {
    std::mutex mutex;
    int dump = -1;          // the dump being written, -1 when idle
    unsigned left = 0;      // commands still to dump
    unsigned index = 0;     // the next command's number in this dump
    std::FILE* text = nullptr;
    int dumps = 0;
    bool key_down = false;
    ULONGLONG first = 0;
    bool at_done = false;
    // Per dump (reset when one starts): draws queried (PROJECTL6_FRAME_DUMP_STATS), zero-fragment probes written, the
    // first lighting draw's probe done, the previous draw's colour / depth targets, and the depth each DSV was
    // last cleared to.
    unsigned stats_mesh = 0, stats_other = 0, zero_fragment_probes = 0, indirect_mesh_probes = 0;
    bool lighting_done = false;
    std::map<std::string, unsigned> probe_counts;  // PROJECTL6_FRAME_DUMP_PROBE: probed commands per program
    pl6::ResourceId previous_rt0 = 0, previous_depth = 0;
    std::uint32_t previous_depth_mip = 0;
    std::map<pl6::ResourceId, float> depth_clears;
};
inline State& state() {
    static State s;
    return s;
}

// PROJECTL6_NAN_SCAN=1 (with PROJECTL6_FRAME_DUMP): every dumped command is followed by a NaN/Inf/negative/zero count
// of the float targets the dump has seen written (nan_scan below). Off by default; slow.
inline bool nan_scan() {
    static const bool on = [] {
        char v[4] = {};
        return pl6_env::GetA("PROJECTL6_NAN_SCAN", v, sizeof v) && v[0] == '1';
    }();
    return on;
}

// PROJECTL6_FRAME_DUMP_STATS=1: a pipeline-statistics query around dumped draws (the first 64 mesh draws and every
// 16th after, the same for the others), printed on the draw's line; a mesh draw that reaches no fragment shader is
// probed further (zero_fragment_probe, the first 4 per dump).
inline bool stats_on() {
    static const bool on = [] {
        char v[4] = {};
        return pl6_env::GetA("PROJECTL6_FRAME_DUMP_STATS", v, sizeof v) && v[0] == '1';
    }();
    return on;
}

// Commands per dump: PROJECTL6_FRAME_DUMP_MAX (or the older PROJECTL6_FRAME_DUMP_COUNT); default 400, 20000 with
// PROJECTL6_NAN_SCAN so the tonemap and the final blit are reached.
inline unsigned count() {
    static const unsigned n = [] {
        char v[16] = {};
        unsigned k = pl6_env::GetA("PROJECTL6_FRAME_DUMP_MAX", v, sizeof v) ? unsigned(std::atoi(v)) : 0;
        if (!k && pl6_env::GetA("PROJECTL6_FRAME_DUMP_COUNT", v, sizeof v)) k = unsigned(std::atoi(v));
        return k ? k : nan_scan() ? 20000u : 400u;
    }();
    return n;
}

// Starts a dump when F9 goes down or the configured time is reached; true while a dump is running.
inline bool poll() {
    if (dir().empty()) return false;
    State& st = state();
    std::lock_guard lock(st.mutex);
    const ULONGLONG now = GetTickCount64();
    if (!st.first) st.first = now;
    static const long long at = [] {
        char v[16] = {};
        return pl6_env::GetA("PROJECTL6_FRAME_DUMP_AT", v, sizeof v) ? std::atoll(v) : -1ll;
    }();
    // F9 is watched by a thread of its own every 15 ms (a tap between two submissions, or submissions seconds
    // apart while the title loads, was missed: run 16 after Confirm), and <dir>\dump.now starts one too (deleted).
    static std::atomic<bool> requested{false};
    static const bool watcher = [] {
        std::thread([] {
            bool was = false;
            for (;;) {
                const bool down = (GetAsyncKeyState(VK_F9) & 0x8000) != 0;
                if (down && !was) requested.store(true);
                was = down;
                Sleep(15);
            }
        }).detach();
        return true;
    }();
    (void)watcher;
    bool start = requested.exchange(false);
    {
        const std::string trigger = dir() + "dump.now";
        if (GetFileAttributesA(trigger.c_str()) != INVALID_FILE_ATTRIBUTES) {
            DeleteFileA(trigger.c_str());
            start = true;
        }
    }
    if (start && (st.dump >= 0 || st.dumps >= 32))
        std::fprintf(stderr, "[rt] frame-dump: F9 ignored (%s)\n",
                     st.dump >= 0 ? "a dump is still running" : "32 dumps written this run");
    if (at >= 0 && !st.at_done && now - st.first >= ULONGLONG(at) * 1000) {
        st.at_done = true;
        start = true;
    }
    if (start && st.dump < 0 && st.dumps < 32) {
        st.dump = st.dumps++;
        st.left = count();
        st.index = 0;
        st.stats_mesh = st.stats_other = st.zero_fragment_probes = st.indirect_mesh_probes = 0;
        st.lighting_done = false;
        st.probe_counts.clear();
        st.previous_rt0 = st.previous_depth = 0;
        st.depth_clears.clear();
        const std::string path = dir() + "d" + std::to_string(st.dump) + ".txt";
        st.text = std::fopen(path.c_str(), "w");
        std::fprintf(stderr, "[rt] frame-dump %d: started, %u commands -> %s\n", st.dump, st.left, path.c_str());
        const std::string textures = dir() + "d" + std::to_string(st.dump) + "_textures.txt";
        if (std::FILE* f = std::fopen(textures.c_str(), "w")) {
            rt::d3d12_xs::placed_texture_report(f);
            std::fclose(f);
        }
    }
    return st.dump >= 0;
}

inline bool dumped_kind(const pl6::Command& c) {
    return std::holds_alternative<pl6::Draw>(c) || std::holds_alternative<pl6::Dispatch>(c) ||
           std::holds_alternative<pl6::ClearRenderTarget>(c) || std::holds_alternative<pl6::ClearDepthStencil>(c) ||
           std::holds_alternative<pl6::CopyTexture>(c) || std::holds_alternative<pl6::CopyResource>(c) ||
           std::holds_alternative<pl6::CopyBuffer>(c) || std::holds_alternative<pl6::ExecuteIndirect>(c) ||
           std::holds_alternative<pl6::ClearUnorderedAccess>(c) ||
           // PROJECTL6_AS: whether the frame builds, copies or sizes acceleration structures at all.
           std::holds_alternative<pl6::BuildAccelerationStructure>(c) ||
           std::holds_alternative<pl6::CopyAccelerationStructure>(c) ||
           std::holds_alternative<pl6::AccelerationStructurePostbuild>(c);
}

inline const char* kind_name(const pl6::Command& c) {
    static const char* const names[] = {"Transition", "UavBarrier", "Aliasing", "GlobalBarrier", "BufferBarrier",
                                        "TextureBarrier", "ClearRT", "ClearDS", "CopyBuffer", "CopyTexture",
                                        "CopyResource", "Resolve", "Predication", "ClearUAV", "Discard",
                                        "WriteImmediate", "AtomicCopy", "BeginQuery", "EndQuery", "ResolveQueries",
                                        "Marker", "ExecuteIndirect", "BuildAS", "Dispatch", "Draw", "CopyAS",
                                        "ASPostbuild", "UpscaleBlit"};
    const std::size_t k = c.index();
    return k < sizeof(names) / sizeof(names[0]) ? names[k] : "?";
}

// Bytes per pixel of the formats the dump can picture (8-bit channels, or RGBA16F converted); 0 for the rest.
inline unsigned picture_bytes(DXGI_FORMAT f, bool& half) {
    half = false;
    switch (f) {
    case DXGI_FORMAT_R8_UNORM: case DXGI_FORMAT_A8_UNORM: case DXGI_FORMAT_R8_TYPELESS: return 1;
    case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8X8_UNORM: case DXGI_FORMAT_R10G10B10A2_UNORM: case DXGI_FORMAT_R11G11B10_FLOAT:
        return 4;
    case DXGI_FORMAT_R16G16B16A16_FLOAT: half = true; return 8;
    case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_R32_TYPELESS: return 0x104;  // grey from a float (0x100: float)
    case DXGI_FORMAT_R16_FLOAT: case DXGI_FORMAT_R16_TYPELESS: half = true; return 0x102;
    default: return 0;
    }
}

inline float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1f, mant = h & 0x3ff;
    std::uint32_t bits;
    if (!exp) bits = sign;  // zero and denormals read as 0
    else if (exp == 31) bits = sign | 0x7f800000u | (mant << 13);
    else bits = sign | ((exp + 112) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline std::string subresource_stats(ID3D12Resource* resource, std::uint32_t mip, std::uint32_t layer);
// Reads the target back and writes its picture; returns "nonzero N/M mean X" (or why not).
inline std::string picture(ID3D12Resource* resource, std::uint32_t mip, std::uint32_t layer, int dump, unsigned n) {
    if (!resource) return "no target";
    const D3D12_RESOURCE_DESC desc = resource->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) return "not 2D";
    bool half = false;
    const unsigned coded = picture_bytes(desc.Format, half);
    const bool single_float = coded & 0x100;  // R32F / R16F: grey, clamped to 0..1
    const unsigned bpp = coded & 0xff;
    const UINT width = std::max<UINT>(1, UINT(desc.Width >> mip)), height = std::max<UINT>(1, desc.Height >> mip);
    char text[160];
    if (!bpp || std::uint64_t(width) * height <= 16) {
        // PROJECTL6_FRAME_DUMP_PROBE: not pictured, or tiny (exposure targets, 1x1): the values / per-channel stats.
        std::snprintf(text, sizeof text, "format %d %ux%u not pictured: ", int(desc.Format), width, height);
        return text + subresource_stats(resource, mip, layer);
    }
    std::vector<std::uint8_t> data(std::size_t(width) * height * bpp);
    const UINT sub = mip + layer * desc.MipLevels;
    const HRESULT hr = resource->ReadFromSubresource(data.data(), width * bpp, UINT(data.size()), sub, nullptr);
    if (FAILED(hr)) {
        std::snprintf(text, sizeof text, "readback 0x%08lx", static_cast<unsigned long>(hr));
        return text;
    }
    std::size_t nonzero = 0;
    double sum = 0;
    for (std::size_t i = 0; i < data.size(); ++i) nonzero += data[i] != 0;
    const unsigned step = std::max(1u, (width + 479) / 480);
    const UINT ow = width / step ? width / step : 1, oh = height / step ? height / step : 1;
    const bool grey = bpp == 1 || single_float;
    std::vector<std::uint8_t> out(std::size_t(ow) * oh * (grey ? 1 : 3));
    const bool bgra = desc.Format == DXGI_FORMAT_B8G8R8A8_UNORM || desc.Format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB ||
                      desc.Format == DXGI_FORMAT_B8G8R8A8_TYPELESS || desc.Format == DXGI_FORMAT_B8G8R8X8_UNORM;
    for (UINT y = 0; y < oh; ++y)
        for (UINT x = 0; x < ow; ++x) {
            const std::uint8_t* px = data.data() + (std::size_t(y * step) * width + std::size_t(x) * step) * bpp;
            std::uint8_t rgb[3];
            if (single_float) {
                float f = 0;
                if (half) {
                    std::uint16_t h;
                    std::memcpy(&h, px, 2);
                    f = half_to_float(h);
                } else {
                    std::memcpy(&f, px, 4);
                }
                if (!(f == f)) f = 1.0f;  // NaN shows white
                rgb[0] = std::uint8_t(std::lround(std::clamp(f, 0.0f, 1.0f) * 255.0f));
            } else if (grey) {
                rgb[0] = px[0];
            } else if (half) {
                for (int c = 0; c < 3; ++c) {
                    std::uint16_t h;
                    std::memcpy(&h, px + 2 * c, 2);
                    const float f = std::clamp(half_to_float(h), 0.0f, 1.0f);
                    rgb[c] = std::uint8_t(std::lround(std::pow(f, 1.0f / 2.2f) * 255.0f));
                }
            } else {
                rgb[0] = px[bgra ? 2 : 0];
                rgb[1] = px[1];
                rgb[2] = px[bgra ? 0 : 2];
            }
            sum += rgb[0];
            std::memcpy(out.data() + (std::size_t(y) * ow + x) * (grey ? 1 : 3), rgb, grey ? 1 : 3);
        }
    char path[MAX_PATH * 2];
    std::snprintf(path, sizeof path, "%sd%d_%04u.%s", dir().c_str(), dump, n, grey ? "pgm" : "ppm");
    if (std::FILE* f = std::fopen(path, "wb")) {
        std::fprintf(f, "P%c\n%u %u\n255\n", grey ? '5' : '6', ow, oh);
        std::fwrite(out.data(), 1, out.size(), f);
        std::fclose(f);
    }
    std::snprintf(text, sizeof text, "content nonzero %zu/%zu mean0 %.1f fmt %d %ux%u -> d%d_%04u", nonzero,
                  data.size(), sum / double(std::size_t(ow) * oh), int(desc.Format), width, height, dump, n);
    return text;
}

// One float texel component's class.
enum : int { kFinite = 0, kNan = 1, kInf = 2 };
inline int class_bits(std::uint32_t exp_all_ones, std::uint32_t mant) { return exp_all_ones ? (mant ? kNan : kInf) : kFinite; }

struct FloatStats {
    bool ok = false;
    std::string why;
    std::uint64_t texels = 0, nan = 0, inf = 0, negative = 0, zero = 0;  // zero: every component 0
    UINT width = 0, height = 0;
    // Per component, the finite values as stored (half denormals included): min, max, sum and count.
    unsigned components = 0;
    double lo[4] = {1e300, 1e300, 1e300, 1e300}, hi[4] = {-1e300, -1e300, -1e300, -1e300}, sum[4] = {};
    std::uint64_t finite[4] = {};
    void add(unsigned k, double v) {
        lo[k] = std::min(lo[k], v);
        hi[k] = std::max(hi[k], v);
        sum[k] += v;
        ++finite[k];
    }
    std::string channels() const {
        std::string out;
        char t[96];
        for (unsigned k = 0; k < components; ++k) {
            if (!finite[k]) {
                std::snprintf(t, sizeof t, " c%u -", k);
            } else {
                std::snprintf(t, sizeof t, " c%u %.3g..%.3g mean %.3g", k, lo[k], hi[k], sum[k] / double(finite[k]));
            }
            out += t;
        }
        return out;
    }
};

// Exact values (denormals included) of the float encodings the scan reads.
inline double half_exact(std::uint16_t h) {
    const int exp = (h >> 10) & 0x1f, mant = h & 0x3ff;
    const double v = exp ? std::ldexp(1.0 + mant / 1024.0, exp - 15) : std::ldexp(mant / 1024.0, -14);
    return (h & 0x8000) ? -v : v;
}
inline double small_float_exact(std::uint32_t bits, int mant_bits) {  // R11G11B10's unsigned 5-bit-exponent floats
    const int exp = int(bits >> mant_bits), mant = int(bits & ((1u << mant_bits) - 1));
    const double m = double(mant) / double(1u << mant_bits);
    return exp ? std::ldexp(1.0 + m, exp - 15) : std::ldexp(m, -14);
}
// R9G9B9E5_SHAREDEXP (kind 3, PROJECTL6_E5_RENDER_TARGET): component k of a packed texel, 9-bit mantissa, shared exponent.
inline double rgb9e5_exact(std::uint32_t bits, unsigned k) {
    return std::ldexp(double((bits >> (9 * k)) & 0x1ffu), int(bits >> 27) - 24);
}

// Bytes per texel and components of the float formats nan_scan counts; 0 for others.
inline unsigned float_format(DXGI_FORMAT f, unsigned& components, int& kind) {
    // kind: 0 half, 1 float, 2 R11G11B10
    switch (f) {
    case DXGI_FORMAT_R16G16B16A16_FLOAT: components = 4; kind = 0; return 8;
    case DXGI_FORMAT_R16G16_FLOAT: components = 2; kind = 0; return 4;
    case DXGI_FORMAT_R16_FLOAT: components = 1; kind = 0; return 2;
    case DXGI_FORMAT_R32G32B32A32_FLOAT: components = 4; kind = 1; return 16;
    case DXGI_FORMAT_R32G32_FLOAT: components = 2; kind = 1; return 8;
    case DXGI_FORMAT_R32_FLOAT: components = 1; kind = 1; return 4;
    case DXGI_FORMAT_R11G11B10_FLOAT: components = 3; kind = 2; return 4;
    case DXGI_FORMAT_R9G9B9E5_SHAREDEXP: components = 3; kind = 3; return 4;  // stored as R32_UINT here
    default: return 0;
    }
}

inline FloatStats float_stats(ID3D12Resource* resource, std::uint32_t mip, std::uint32_t layer) {
    FloatStats out;
    if (!resource) {
        out.why = "no target";
        return out;
    }
    const D3D12_RESOURCE_DESC desc = resource->GetDesc();
    unsigned components = 0;
    int kind = 0;
    const unsigned bpp = float_format(desc.Format, components, kind);
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || !bpp) {
        out.why = "not a 2D float target";
        return out;
    }
    out.width = std::max<UINT>(1, UINT(desc.Width >> mip));
    out.height = std::max<UINT>(1, desc.Height >> mip);
    std::vector<std::uint8_t> data(std::size_t(out.width) * out.height * bpp);
    const UINT sub = mip + layer * desc.MipLevels;
    const HRESULT hr = resource->ReadFromSubresource(data.data(), out.width * bpp, UINT(data.size()), sub, nullptr);
    if (FAILED(hr)) {
        char t[32];
        std::snprintf(t, sizeof t, "readback 0x%08lx", static_cast<unsigned long>(hr));
        out.why = t;
        return out;
    }
    out.ok = true;
    out.texels = std::uint64_t(out.width) * out.height;
    out.components = components;
    for (std::size_t i = 0; i < data.size(); i += bpp) {
        const std::uint8_t* px = data.data() + i;
        bool any_nan = false, any_inf = false, any_neg = false, all_zero = true;
        const auto note = [&](int c, bool sign, bool nonzero) {
            any_nan |= c == kNan;
            any_inf |= c == kInf;
            any_neg |= c == kFinite && sign && nonzero;
            all_zero &= !nonzero;
        };
        if (kind == 0) {
            for (unsigned k = 0; k < components; ++k) {
                std::uint16_t h;
                std::memcpy(&h, px + 2 * k, 2);
                note(class_bits(((h >> 10) & 0x1f) == 0x1f, h & 0x3ff), h & 0x8000, (h & 0x7fff) != 0);
                if (((h >> 10) & 0x1f) != 0x1f) out.add(k, half_exact(h));
            }
        } else if (kind == 1) {
            for (unsigned k = 0; k < components; ++k) {
                std::uint32_t b;
                std::memcpy(&b, px + 4 * k, 4);
                note(class_bits(((b >> 23) & 0xff) == 0xff, b & 0x7fffff), b >> 31, (b & 0x7fffffff) != 0);
                if (((b >> 23) & 0xff) != 0xff) {
                    float f;
                    std::memcpy(&f, &b, 4);
                    out.add(k, f);
                }
            }
        } else if (kind == 3) {
            std::uint32_t b;
            std::memcpy(&b, px, 4);
            for (unsigned k = 0; k < 3; ++k) {
                const double v = rgb9e5_exact(b, k);
                note(kFinite, false, v != 0.0);
                out.add(k, v);
            }
        } else {
            std::uint32_t b;
            std::memcpy(&b, px, 4);
            const std::uint32_t r = b & 0x7ff, g = (b >> 11) & 0x7ff, bl = b >> 22;
            note(class_bits((r >> 6) == 0x1f, r & 0x3f), false, r != 0);
            note(class_bits((g >> 6) == 0x1f, g & 0x3f), false, g != 0);
            note(class_bits((bl >> 5) == 0x1f, bl & 0x1f), false, bl != 0);
            if ((r >> 6) != 0x1f) out.add(0, small_float_exact(r, 6));
            if ((g >> 6) != 0x1f) out.add(1, small_float_exact(g, 6));
            if ((bl >> 5) != 0x1f) out.add(2, small_float_exact(bl, 5));
        }
        out.nan += any_nan;
        out.inf += any_inf;
        out.negative += any_neg;
        out.zero += all_zero;
    }
    return out;
}

// The float targets a NaN-scan dump watches: every one it saw written (render targets, cleared, copied to), the 8
// most recent. Each keeps its last counts, so the first command after which it holds a NaN or an Inf is marked.
struct Watched {
    pl6::ResourceId id = 0;
    std::uint32_t mip = 0, layer = 0;
    std::uint64_t nan = 0, inf = 0, negative = 0, zero = 0;
    bool scanned = false, marked = false;
};
inline std::vector<Watched>& watched() {  // guarded by State::mutex
    static std::vector<Watched> w;
    return w;
}
inline void watch(pl6::ResourceId id, std::uint32_t mip, std::uint32_t layer) {
    if (!id) return;
    unsigned components = 0;
    int kind = 0;
    const D3D12_RESOURCE_DESC d = reinterpret_cast<ID3D12Resource*>(id)->GetDesc();
    if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || !float_format(d.Format, components, kind)) return;
    auto& w = watched();
    for (auto it = w.begin(); it != w.end(); ++it)
        if (it->id == id && it->mip == mip && it->layer == layer) {
            Watched keep = *it;
            w.erase(it);
            w.push_back(keep);
            return;
        }
    if (w.size() >= 8) w.erase(w.begin());
    w.push_back({id, mip, layer});
}

inline std::string target_text(pl6::ResourceId id) {
    if (!id) return "-";
    const auto* r = reinterpret_cast<ID3D12Resource*>(id);
    const D3D12_RESOURCE_DESC d = const_cast<ID3D12Resource*>(r)->GetDesc();
    char t[96];
    std::snprintf(t, sizeof t, "0x%llx(fmt%d %llux%u)", static_cast<unsigned long long>(id), int(d.Format),
                  static_cast<unsigned long long>(d.Width), d.Height);
    return t;
}

// The V# at arena offset `offset` and the first `count` floats of the buffer it names (arena memory first, then
// committed host memory at that VA, as the title window imports it). One line.
inline std::string buffer_floats(std::uint64_t offset, unsigned count) {
    std::uint32_t v[4] = {};
    char t[256];
    if (!console_arena_peek(offset, v, sizeof v)) {
        std::snprintf(t, sizeof t, "V#@0x%llx: outside the arena", static_cast<unsigned long long>(offset));
        return t;
    }
    const std::uint64_t base = v[0] | (std::uint64_t(v[1] & 0xffff) << 32);
    std::string out;
    std::snprintf(t, sizeof t, "V#@0x%llx %08x %08x %08x %08x base 0x%llx records %u:",
                  static_cast<unsigned long long>(offset), v[0], v[1], v[2], v[3],
                  static_cast<unsigned long long>(base), v[2]);
    out = t;
    float f[8] = {};
    count = std::min(count, 8u);
    bool read = base && console_arena_peek(base, f, count * 4);
    if (!read && base >= 0x10000) {
        MEMORY_BASIC_INFORMATION m{};
        if (VirtualQuery(reinterpret_cast<const void*>(base), &m, sizeof m) && m.State == MEM_COMMIT &&
            (m.Protect & (PAGE_READWRITE | PAGE_READONLY | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE)) &&
            !(m.Protect & PAGE_GUARD) &&
            reinterpret_cast<std::uintptr_t>(m.BaseAddress) + m.RegionSize >= base + count * 4) {
            std::memcpy(f, reinterpret_cast<const void*>(base), count * 4);
            read = true;
        }
    }
    if (!read) return out + " (not readable)";
    for (unsigned k = 0; k < count; ++k) {
        std::uint32_t b;
        std::memcpy(&b, &f[k], 4);
        std::snprintf(t, sizeof t, " %g (0x%08x)", f[k], b);
        out += t;
    }
    return out;
}

// Bytes per texel of the uncompressed single-plane DXGI formats picture_bytes does not handle (agent S3); 0 else.
inline unsigned raw_texel_bytes(DXGI_FORMAT f) {
    switch (unsigned(f)) {
    case 2: case 3: case 4: return 16;
    case 10: case 11: case 12: case 13: case 14: case 16: case 17: case 18: return 8;
    case 24: case 25: case 26: case 27: case 29: case 30: case 31: case 32:
    case 34: case 35: case 36: case 37: case 38: case 39: case 40: case 41: case 42: case 43: return 4;
    case 48: case 49: case 50: case 51: case 52: case 53: case 54: case 55: case 56: case 57: case 58: case 59: return 2;
    case 60: case 61: case 62: case 63: case 64: return 1;
    case 85: case 86: return 2;
    case 87: case 88: case 90: case 91: return 4;
    default: return 0;
    }
}

// PROJECTL6_DEPTH_UAV stores the fmt118 variant mask as D16_UNORM; its desc still says 118 and a 4-byte readback "works".
inline bool stored_as_d16(ID3D12Resource* resource) {
    std::uint64_t a = 0, b = 0;
    return resource->GetDesc().Format == DXGI_FORMAT(118) && console_depth_shadow_feed(resource, a, b) != nullptr;
}

// Texels of a D16 depth image equal to k, -1 when unreadable (agent S3: how many pixels a tiled-lighting draw with
// z = k/65535 can pass under depth EQUAL).
inline long long d16_count(ID3D12Resource* resource, std::uint32_t mip, std::uint32_t k) {
    const D3D12_RESOURCE_DESC desc = resource->GetDesc();
    const UINT w = std::max<UINT>(1, UINT(desc.Width >> mip)), h = std::max<UINT>(1, desc.Height >> mip);
    std::vector<std::uint16_t> data(std::size_t(w) * h);
    if (FAILED(resource->ReadFromSubresource(data.data(), w * 2, UINT(data.size() * 2), mip, nullptr))) return -1;
    long long n = 0;
    for (const std::uint16_t u : data) n += u == k;
    return n;
}

// A draw's depth-stencil target: depth min / max / NaN (plane 0, read as floats when the image holds 4 bytes a
// texel, else as 16-bit UNORM) and a stencil histogram (plane 1). One line.
inline std::string depth_stats(ID3D12Resource* resource, std::uint32_t mip) {
    const D3D12_RESOURCE_DESC desc = resource->GetDesc();
    const UINT w = std::max<UINT>(1, UINT(desc.Width >> mip)), h = std::max<UINT>(1, desc.Height >> mip);
    const UINT per_plane = std::max<UINT>(1, desc.MipLevels) * std::max<UINT>(1, desc.DepthOrArraySize);
    std::string out = "dsv " + target_text(reinterpret_cast<pl6::ResourceId>(resource));
    char t[256];
    {
        std::uint64_t to_real = 0, to_shadow = 0;  // PROJECTL6_DEPTH_UAV
        if (const char* feed = console_depth_shadow_feed(resource, to_real, to_shadow)) {
            std::snprintf(t, sizeof t, " [PROJECTL6_DEPTH_UAV: last fed by %s; %llu shadow->depth, %llu depth->shadow so far]",
                          feed, static_cast<unsigned long long>(to_real), static_cast<unsigned long long>(to_shadow));
            out += t;
        }
    }
    std::vector<std::uint8_t> data(std::size_t(w) * h * 4);
    const bool d16 = stored_as_d16(resource);  // agent S3: a D16 image read as floats gave pairs of texels
    HRESULT hr = d16 ? E_FAIL : resource->ReadFromSubresource(data.data(), w * 4, UINT(data.size()), mip, nullptr);
    unsigned bpp = 4;
    if (FAILED(hr)) {
        bpp = 2;
        hr = resource->ReadFromSubresource(data.data(), w * 2, UINT(w * h * 2), mip, nullptr);
    }
    if (FAILED(hr)) {
        std::snprintf(t, sizeof t, " depth readback 0x%08lx", static_cast<unsigned long>(hr));
        out += t;
    } else {
        double lo = 1e30, hi = -1e30;
        std::uint64_t nan = 0, zero = 0;
        std::map<float, std::uint64_t> values;  // the first distinct values (a variant mask has few)
        for (std::size_t i = 0; i < std::size_t(w) * h; ++i) {
            float z;
            if (bpp == 4) std::memcpy(&z, data.data() + i * 4, 4);
            else {
                std::uint16_t u;
                std::memcpy(&u, data.data() + i * 2, 2);
                z = float(u) / 65535.0f;
            }
            if (z != z) { ++nan; continue; }
            zero += z == 0.0f;
            lo = std::min(lo, double(z));
            hi = std::max(hi, double(z));
            if (values.size() < (bpp == 2 ? 128u : 16u) || values.count(z)) ++values[z];
        }
        if (bpp == 2) {  // agent S3: a 16-bit mask as integer k:count (all distinct values up to 128)
            std::snprintf(t, sizeof t, " depth(2 B) zero %llu of %u; k:count", static_cast<unsigned long long>(zero),
                          w * h);
            out += t;
            for (const auto& [z, n] : values) {
                std::snprintf(t, sizeof t, " %u:%llu", unsigned(double(z) * 65535.0 + 0.5),
                              static_cast<unsigned long long>(n));
                out += t;
            }
            return out;  // no stencil plane in the D16 storage
        }
        std::snprintf(t, sizeof t, " depth(%u B) min %.9g max %.9g nan %llu zero %llu of %u; values", bpp, lo, hi,
                      static_cast<unsigned long long>(nan), static_cast<unsigned long long>(zero), w * h);
        out += t;
        for (const auto& [z, n] : values) {
            std::snprintf(t, sizeof t, " %.9g*65535=%.3f:%llu", z, double(z) * 65535.0, static_cast<unsigned long long>(n));
            out += t;
        }
    }
    std::vector<std::uint8_t> st(std::size_t(w) * h);
    hr = resource->ReadFromSubresource(st.data(), w, UINT(st.size()), mip + per_plane, nullptr);
    if (FAILED(hr)) {
        std::snprintf(t, sizeof t, " | stencil readback 0x%08lx", static_cast<unsigned long>(hr));
        return out + t;
    }
    std::uint64_t hist[256] = {};
    for (const std::uint8_t s : st) ++hist[s];
    out += " | stencil";
    for (unsigned s = 0; s < 256; ++s)
        if (hist[s]) {
            std::snprintf(t, sizeof t, " %u:%llu", s, static_cast<unsigned long long>(hist[s]));
            out += t;
        }
    return out;
}

// A render target's content for the dump line without a picture: non-zero bytes, and for a float format the
// per-component raw min / max / mean (float_stats).
inline std::string target_content(ID3D12Resource* resource, std::uint32_t mip, std::uint32_t layer) {
    if (!resource) return "no target";
    const D3D12_RESOURCE_DESC desc = resource->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) return "not 2D";
    unsigned components = 0;
    int kind = 0;
    if (float_format(desc.Format, components, kind)) {
        const FloatStats s = float_stats(resource, mip, layer);
        if (!s.ok) return s.why;
        char t[160];
        std::snprintf(t, sizeof t, "fmt %d %ux%u zero %llu of %llu nan %llu inf %llu;", int(desc.Format), s.width,
                      s.height, static_cast<unsigned long long>(s.zero), static_cast<unsigned long long>(s.texels),
                      static_cast<unsigned long long>(s.nan), static_cast<unsigned long long>(s.inf));
        return t + s.channels();
    }
    bool half = false;
    unsigned bpp = picture_bytes(desc.Format, half) & 0xff;
    if (!bpp) bpp = raw_texel_bytes(desc.Format);  // agent S3: integer / packed targets (rt1 R32_UINT of lighting)
    if (!bpp) return "format " + std::to_string(int(desc.Format)) + " not read";
    const UINT width = std::max<UINT>(1, UINT(desc.Width >> mip)), height = std::max<UINT>(1, desc.Height >> mip);
    std::vector<std::uint8_t> data(std::size_t(width) * height * bpp);
    const HRESULT hr =
        resource->ReadFromSubresource(data.data(), width * bpp, UINT(data.size()), mip + layer * desc.MipLevels, nullptr);
    char t[96];
    if (FAILED(hr)) {
        std::snprintf(t, sizeof t, "readback 0x%08lx", static_cast<unsigned long>(hr));
        return t;
    }
    std::size_t nonzero = 0;
    for (const std::uint8_t b : data) nonzero += b != 0;
    std::snprintf(t, sizeof t, "fmt %d %ux%u nonzero %zu/%zu bytes", int(desc.Format), width, height, nonzero,
                  data.size());
    return t;
}

// A command's user-data words that are not 0, each with what backs it when it reads as a console VA (an arena
// offset, or with the next word a title VA).
// The 32 user-data dwords of a draw, raw (the mesh stage reads s16 and up).
inline std::string all_user_data(const std::uint32_t* ud) {
    std::string out;
    char buf[16];
    for (int k = 0; k < 32; ++k) {
        std::snprintf(buf, sizeof buf, "%s%08x", k % 8 ? " " : k ? " / " : " ", ud[k]);
        out += buf;
    }
    return out;
}

inline std::string inputs_text(const std::uint32_t* ud, std::size_t words) {
    std::string out;
    for (std::size_t k = 0; ud && k < words; ++k) {
        if (!ud[k]) continue;
        char buf[64];
        std::snprintf(buf, sizeof buf, " s%zu %08x", k, ud[k]);
        out += buf;
        const std::uint64_t pair = k + 1 < words ? (std::uint64_t(ud[k + 1]) << 32) | ud[k] : 0;
        if (pair >> 32 && (pair >> 32) < 0x100 && pair >= 0x4000000000ull)
            out += " (" + console_va_backing(pair) + ")";
        else if (ud[k] >= 0x10000 && ud[k] < 0x20000000u && !(ud[k] & 3))
            out += " (" + console_va_backing(ud[k]) + ")";
    }
    return out;
}

// The first `count` 16-byte descriptors of the table at arena offset `table`: a V# with its base, stride, records
// and what backs the base, or a T# (TYPE in dword 3) with its image base and what backs it.
inline std::string table_text(std::uint32_t table, unsigned count) {
    std::string out;
    char t[256];
    for (unsigned v = 0; v < count; ++v) {
        std::uint32_t d[4] = {};
        if (!console_arena_peek(std::uint64_t(table) + v * 16, d, sizeof d)) {
            std::snprintf(t, sizeof t, " [%u] outside the arena", v);
            out += t;
            break;
        }
        if (!(d[0] | d[1] | d[2] | d[3])) continue;
        if (d[3] >> 30) {
            const std::uint64_t base = (std::uint64_t(d[0]) | (std::uint64_t(d[1] & 0xff) << 32)) << 8;
            std::snprintf(t, sizeof t, " [%u] T# %08x %08x %08x %08x base 0x%llx (", v, d[0], d[1], d[2], d[3],
                          static_cast<unsigned long long>(base));
            out += t + console_va_backing(base) + ")";
        } else {
            const std::uint64_t base = d[0] | (std::uint64_t(d[1] & 0xffff) << 32);
            std::snprintf(t, sizeof t, " [%u] V# %08x %08x %08x %08x base 0x%llx stride %u records %u (", v, d[0], d[1],
                          d[2], d[3], static_cast<unsigned long long>(base), (d[1] >> 16) & 0x3fff, d[2]);
            out += t + (base ? console_va_backing(base) : std::string("null")) + ")";
        }
    }
    return out.empty() ? std::string(" (all zero)") : out;
}

// The probe set of run 112 (agent N) for a lighting draw: the T#s lib_ps_04923 loads from its table at s8 (depth
// 0xf80, 1-bit mask 0x7a0, stencil view 0x6c0, history 0xfc0 / 0x720 / 0x1080: the 256x256 table), each with the
// runtime texture's content, the {pre-exposure, exposure} floats behind 0x2a0, and the draw's DSV.
inline std::string nonzero_text(std::uint64_t va, std::uint64_t bytes, std::uint64_t cap);
inline bool peek_dword(std::uint64_t va, std::uint32_t& out);
inline std::string lighting_probe(const pl6::Draw& d) {
    std::string out;
    if (d.user_data[8]) {
        const std::uint64_t s8 = d.user_data[8];
        // Agent S3: plus the G-buffer / material / constant slots agent N read in lib_ps_04923 (0xfa0, 0x920,
        // 0x1240, 0xbc0, 0x540, 0xe0, 0x140, 0x300, 0x1620, 0x1640, 0x580, 0x2c0, 0x3a0).
        for (const std::uint32_t slot : {0x6c0u, 0xf80u, 0x7a0u, 0xfc0u, 0x720u, 0x1080u, 0xfa0u, 0x920u, 0x1240u,
                                         0xbc0u, 0x540u, 0xe0u, 0x140u, 0x300u, 0x1620u, 0x1640u, 0x580u, 0x2c0u,
                                         0x3a0u,
                                         // Agent Q3: lib_ps_04923's sun-term inputs (Tur 7): half-res depth, cloud /
                                         // terrain shadow, transmittance LUT.
                                         0xdc0u, 0xa80u, 0x1360u, 0x1320u}) {
            char tag[32];
            std::snprintf(tag, sizeof tag, " | T#[s8+0x%x] ", slot);
            out += tag + console_texture_probe(s8 + slot);
            // Agent S3: a slot holding a V# (constant / material buffers): its size, nonzero dwords of the title
            // memory behind it, and its first floats.
            std::uint32_t v[4] = {};
            if (console_arena_peek(s8 + slot, v, sizeof v) && (v[0] | v[1]) && !(v[3] >> 30)) {
                const std::uint64_t base = v[0] | (std::uint64_t(v[1] & 0xffff) << 32);
                const std::uint64_t stride = (v[1] >> 16) & 0x3fff;
                const std::uint64_t bytes = std::uint64_t(v[2]) * (stride ? stride : 1);
                out += " => V# " + nonzero_text(base, bytes, 1u << 20) + "; " + buffer_floats(s8 + slot, 8);
                // lib_ps_04923 reads the s8+0x7a0 mask's extent from bytes 900..907 of the s8+0x300 V#.
                std::uint32_t e[3] = {};
                if (slot == 0x300u && bytes >= 912 && peek_dword(base + 900, e[0]) && peek_dword(base + 904, e[1]) &&
                    peek_dword(base + 908, e[2])) {
                    char t[96];
                    std::snprintf(t, sizeof t, " [+900: %08x %08x %08x]", e[0], e[1], e[2]);
                    out += t;
                }
            }
        }
        out += " | " + buffer_floats(s8 + 0x2a0, 2);
    }
    if (d.user_data[9]) {
        // Agent S3: the tile-classification masks lib_vs_04924 reads through its s9 table (+0xe0 variant bitmask,
        // bit s10 % 30; +0xc0 second bitmask, bit s10 / 30; +0x100 a float per tile).
        const std::uint64_t s9 = d.user_data[9];
        // Agent Q3: plus lib_ps_04923's screen-space shadow mask (+0x120, gather4) and 3D light-cluster grid (+0x140).
        for (const std::uint32_t slot : {0xc0u, 0xe0u, 0x100u, 0x120u, 0x140u}) {
            char tag[32];
            std::snprintf(tag, sizeof tag, " | T#[s9+0x%x] ", slot);
            out += tag + console_texture_probe(s9 + slot);
        }
    }
    if (d.depth.resource) out += " | " + depth_stats(reinterpret_cast<ID3D12Resource*>(d.depth.resource), d.depth.mip);
    return out;
}

inline bool peek_dword(std::uint64_t va, std::uint32_t& out) {
    __try {
        out = *reinterpret_cast<const volatile std::uint32_t*>(va);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

// An ExecuteIndirect draw's argument records as the GPU left them: read after the dump's piece (the writers before
// it and the draw itself) ran and the queue went idle. The records live in the title's arena (CPU address = VA).
// The count buffer's value, then per record (the first 16) x y z and the record's other dwords (raw), and over all
// records (up to the count, at most 65536) the sum of x * y * z: 0 means the draw ran no mesh groups at all.
inline std::string indirect_records_text(const pl6::ExecuteIndirect& e) {
    char buf[160];
    std::string out;
    std::uint32_t count = e.max_count;
    if (e.count_buffer) {
        const std::uint64_t va =
            reinterpret_cast<ID3D12Resource*>(e.count_buffer)->GetGPUVirtualAddress() + e.count_offset;
        std::uint32_t c = 0;
        if (peek_dword(va, c)) {
            std::snprintf(buf, sizeof buf, "count buffer 0x%llx = %u", static_cast<unsigned long long>(va), c);
            count = std::min(count, c);
        } else {
            std::snprintf(buf, sizeof buf, "count buffer 0x%llx unreadable", static_cast<unsigned long long>(va));
        }
    } else {
        std::snprintf(buf, sizeof buf, "no count buffer");
    }
    out += buf;
    std::snprintf(buf, sizeof buf, ", max %u, stride %u, records at 0x%llx:", e.max_count, e.stride,
                  static_cast<unsigned long long>(e.argument_va));
    out += buf;
    const std::uint32_t words = std::min<std::uint32_t>(e.stride / 4, 8);
    std::uint64_t sum = 0;
    bool readable = e.argument_va != 0;
    const std::uint32_t scan = std::min<std::uint32_t>(count, 65536);
    for (std::uint32_t i = 0; i < scan && readable; ++i) {
        const std::uint64_t at = e.argument_va + std::uint64_t(i) * e.stride;
        std::uint32_t w[8] = {};
        for (std::uint32_t k = 0; k < words && readable; ++k) readable = peek_dword(at + 4 * k, w[k]);
        if (!readable) break;
        sum += std::uint64_t(w[0]) * w[1] * w[2];  // the record's group counts: its first three dwords
        if (i < 16) {
            std::snprintf(buf, sizeof buf, " #%u %u,%u,%u", i, w[0], w[1], w[2]);
            out += buf;
            if (words > 3) {
                out += " raw";
                for (std::uint32_t k = 3; k < words; ++k) {
                    std::snprintf(buf, sizeof buf, " %08x", w[k]);
                    out += buf;
                }
            }
        }
    }
    if (!readable) out += " (unreadable)";
    std::snprintf(buf, sizeof buf, "; %u records, sum of x*y*z %llu%s", scan, static_cast<unsigned long long>(sum),
                  sum == 0 ? " (ZERO GROUPS)" : "");
    out += buf;
    return out;
}


// ---- PROJECTL6_FRAME_DUMP_PROBE ----------------------------------------------------------------------------------------
// PROJECTL6_FRAME_DUMP_PROBE="<program substring>:s<reg>+<offset>[,s<reg>+<offset>...][;<next program>:...]": for every
// dumped draw / dispatch whose pipeline names the substring (pixel, vertex, mesh or compute; at most
// PROJECTL6_FRAME_DUMP_PROBE_MAX, default 16, per program and dump), each listed slot (the 32 bytes at user-data word
// s<reg> + offset, an arena offset) as a T# (address, format, dims, type; the runtime texture, FOUND / MISSING;
// its content per channel and per slice), a V# (base, stride, records, size; its first 256 bytes as hex and
// floats) or neither (the raw words: an S# or no descriptor). Read after the dumped command ran.
struct ProbeSpec {
    std::string name;
    std::vector<std::pair<unsigned, std::uint32_t>> slots;  // user-data word, byte offset
};
inline const std::vector<ProbeSpec>& probe_specs() {
    static const std::vector<ProbeSpec> specs = [] {
        std::vector<ProbeSpec> out;
        std::vector<char> v(32768, 0);
        const DWORD n = pl6_env::GetA("PROJECTL6_FRAME_DUMP_PROBE", v.data(), DWORD(v.size()));
        if (!n || n >= v.size()) return out;
        const std::string text(v.data());
        const auto trim = [](std::string s) {
            while (!s.empty() && (s.front() == ' ' || s.front() == '"')) s.erase(s.begin());
            while (!s.empty() && (s.back() == ' ' || s.back() == '"')) s.pop_back();
            return s;
        };
        for (std::size_t at = 0; at < text.size();) {
            std::size_t end = text.find(';', at);
            if (end == std::string::npos) end = text.size();
            const std::string part = text.substr(at, end - at);
            at = end + 1;
            const std::size_t colon = part.find(':');
            if (colon == std::string::npos) continue;
            ProbeSpec spec;
            spec.name = trim(part.substr(0, colon));
            const std::string list = part.substr(colon + 1);
            for (std::size_t p = 0; p < list.size();) {
                std::size_t q = list.find(',', p);
                if (q == std::string::npos) q = list.size();
                const std::string item = trim(list.substr(p, q - p));
                p = q + 1;
                if (item.size() < 2 || (item[0] != 's' && item[0] != 'S')) continue;
                char* e = nullptr;
                const unsigned long reg = std::strtoul(item.c_str() + 1, &e, 10);
                if (e == item.c_str() + 1 || reg >= 32) continue;
                std::uint32_t offset = 0;
                if (*e == '+') offset = std::uint32_t(std::strtoul(e + 1, nullptr, 0));
                spec.slots.push_back({unsigned(reg), offset});
            }
            if (!spec.name.empty() && !spec.slots.empty()) out.push_back(std::move(spec));
        }
        std::fprintf(stderr, "[rt] frame-dump: PROJECTL6_FRAME_DUMP_PROBE: %zu program(s)", out.size());
        for (const ProbeSpec& s : out) std::fprintf(stderr, " %s (%zu slots)", s.name.c_str(), s.slots.size());
        std::fprintf(stderr, "\n");
        return out;
    }();
    return specs;
}

// One texel's components as numbers: floats for the float formats, else its bytes in hex.
inline std::string texel_values(const std::uint8_t* px, DXGI_FORMAT f, unsigned bpp) {
    unsigned components = 0;
    int kind = 0;
    char t[48];
    std::string out;
    if (float_format(f, components, kind)) {
        for (unsigned k = 0; k < components; ++k) {
            double v = 0;
            if (kind == 0) {
                std::uint16_t h;
                std::memcpy(&h, px + 2 * k, 2);
                v = ((h >> 10) & 0x1f) == 0x1f ? ((h & 0x3ff) ? NAN : ((h & 0x8000) ? -INFINITY : INFINITY))
                                               : half_exact(h);
            } else if (kind == 1) {
                float x;
                std::memcpy(&x, px + 4 * k, 4);
                v = x;
            } else if (kind == 3) {
                std::uint32_t b;
                std::memcpy(&b, px, 4);
                v = rgb9e5_exact(b, k);
            } else {
                std::uint32_t b;
                std::memcpy(&b, px, 4);
                const std::uint32_t c = k == 0 ? (b & 0x7ff) : k == 1 ? ((b >> 11) & 0x7ff) : (b >> 22);
                v = small_float_exact(c, k == 2 ? 5 : 6);
            }
            std::snprintf(t, sizeof t, "%s%.7g", k ? "," : "", v);
            out += t;
        }
        return out;
    }
    for (unsigned k = 0; k < bpp; ++k) {
        std::snprintf(t, sizeof t, "%02x", px[bpp - 1 - k]);  // little-endian word, most significant byte first
        out += t;
    }
    return out;
}

// The content of `texels` texels: nonzero bytes; per component min / max / mean (float formats; 8-bit UNORM
// channels as bytes) or the most common texel values; every texel's value when there are at most 16.
inline std::string texels_stats(const std::uint8_t* data, std::size_t texels, DXGI_FORMAT f, unsigned bpp) {
    char t[160];
    std::size_t nonzero = 0;
    for (std::size_t i = 0; i < texels * bpp; ++i) nonzero += data[i] != 0;
    std::snprintf(t, sizeof t, "nonzero %zu/%zu bytes", nonzero, texels * bpp);
    std::string out = t;
    if (texels <= 16) {
        out += "; texels";
        for (std::size_t i = 0; i < texels; ++i) out += " " + texel_values(data + i * bpp, f, bpp);
        return out;
    }
    unsigned components = 0;
    int kind = 0;
    if (float_format(f, components, kind)) {
        double lo[4] = {1e300, 1e300, 1e300, 1e300}, hi[4] = {-1e300, -1e300, -1e300, -1e300}, sum[4] = {};
        std::uint64_t finite[4] = {}, bad = 0;
        for (std::size_t i = 0; i < texels; ++i) {
            const std::uint8_t* px = data + i * bpp;
            for (unsigned k = 0; k < components; ++k) {
                double v;
                if (kind == 0) {
                    std::uint16_t h;
                    std::memcpy(&h, px + 2 * k, 2);
                    if (((h >> 10) & 0x1f) == 0x1f) { ++bad; continue; }
                    v = half_exact(h);
                } else if (kind == 1) {
                    std::uint32_t b;
                    std::memcpy(&b, px + 4 * k, 4);
                    if (((b >> 23) & 0xff) == 0xff) { ++bad; continue; }
                    float x;
                    std::memcpy(&x, &b, 4);
                    v = x;
                } else if (kind == 3) {
                    std::uint32_t b;
                    std::memcpy(&b, px, 4);
                    v = rgb9e5_exact(b, k);
                } else {
                    std::uint32_t b;
                    std::memcpy(&b, px, 4);
                    const std::uint32_t c = k == 0 ? (b & 0x7ff) : k == 1 ? ((b >> 11) & 0x7ff) : (b >> 22);
                    if ((c >> (k == 2 ? 5 : 6)) == 0x1f) { ++bad; continue; }
                    v = small_float_exact(c, k == 2 ? 5 : 6);
                }
                lo[k] = std::min(lo[k], v);
                hi[k] = std::max(hi[k], v);
                sum[k] += v;
                ++finite[k];
            }
        }
        std::snprintf(t, sizeof t, "; nan/inf components %llu;", static_cast<unsigned long long>(bad));
        out += t;
        for (unsigned k = 0; k < components; ++k) {
            if (!finite[k]) {
                std::snprintf(t, sizeof t, " c%u none finite", k);
            } else {
                std::snprintf(t, sizeof t, " c%u min %.6g max %.6g mean %.6g", k, lo[k], hi[k],
                              sum[k] / double(finite[k]));
            }
            out += t;
        }
        return out;
    }
    const unsigned fmt = unsigned(f);
    const bool unorm8 = (fmt >= 27 && fmt <= 32) || (fmt >= 87 && fmt <= 93) || (fmt >= 48 && fmt <= 52) ||
                        (fmt >= 60 && fmt <= 65);
    if (unorm8) {
        out += ";";
        for (unsigned k = 0; k < bpp; ++k) {
            unsigned lo = 255, hi = 0;
            double sum = 0;
            for (std::size_t i = 0; i < texels; ++i) {
                const unsigned b = data[i * bpp + k];
                lo = std::min(lo, b);
                hi = std::max(hi, b);
                sum += b;
            }
            std::snprintf(t, sizeof t, " byte%u min %u max %u mean %.2f", k, lo, hi, sum / double(texels));
            out += t;
        }
        return out;
    }
    std::map<std::string, std::uint64_t> values;  // the first 64 distinct texel values and their counts
    std::uint64_t other = 0;
    for (std::size_t i = 0; i < texels; ++i) {
        const std::string v = texel_values(data + i * bpp, f, bpp);
        const auto it = values.find(v);
        if (it != values.end()) ++it->second;
        else if (values.size() < 64) values.emplace(v, 1);
        else ++other;
    }
    std::vector<std::pair<std::uint64_t, std::string>> top;
    for (const auto& [v, n] : values) top.push_back({n, v});
    std::sort(top.rbegin(), top.rend());
    out += "; most common";
    for (std::size_t i = 0; i < top.size() && i < 6; ++i) {
        std::snprintf(t, sizeof t, " %s:%llu", top[i].second.c_str(), static_cast<unsigned long long>(top[i].first));
        out += t;
    }
    if (other) {
        std::snprintf(t, sizeof t, " (+%llu texels past 64 distinct values)", static_cast<unsigned long long>(other));
        out += t;
    }
    return out;
}

// A texture's content at mip 0: per array layer (up to 16) or, for a volume, per W slice (up to 64 listed).
inline std::string texture_stats(ID3D12Resource* resource) {
    const D3D12_RESOURCE_DESC d = resource->GetDesc();
    if (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) return depth_stats(resource, 0);
    if (d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) return "a buffer";
    unsigned components = 0;
    int kind = 0;
    unsigned bpp = float_format(d.Format, components, kind);
    if (!bpp) bpp = raw_texel_bytes(d.Format);
    if (!bpp) return "format " + std::to_string(int(d.Format)) + " not read (block-compressed or planar)";
    const bool volume = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    const UINT w = UINT(std::max<UINT64>(1, d.Width)), h = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D ? 1 : std::max<UINT>(1, d.Height);
    const UINT slices = volume ? std::max<UINT>(1, d.DepthOrArraySize) : 1;
    const UINT layers = volume ? 1 : std::min<UINT>(16, std::max<UINT>(1, d.DepthOrArraySize));
    const std::uint64_t row = std::uint64_t(w) * bpp, slice = row * h;
    if (slice * slices > (64ull << 20)) return "too large to read (" + std::to_string(slice * slices) + " bytes)";
    std::vector<std::uint8_t> data(std::size_t(slice * slices));
    std::string out;
    char t[96];
    for (UINT layer = 0; layer < layers; ++layer) {
        const UINT sub = layer * std::max<UINT>(1, d.MipLevels);
        const HRESULT hr = resource->ReadFromSubresource(data.data(), UINT(row), UINT(slice), sub, nullptr);
        if (FAILED(hr)) {
            std::snprintf(t, sizeof t, " [layer %u] readback 0x%08lx", layer, static_cast<unsigned long>(hr));
            out += t;
            continue;
        }
        if (volume) {
            out += " [all " + std::to_string(slices) + " slices] " + texels_stats(data.data(), std::size_t(w) * h * slices, d.Format, bpp);
            for (UINT z = 0; z < slices && z < 64; ++z) {
                std::snprintf(t, sizeof t, " [slice %u] ", z);
                out += t + texels_stats(data.data() + z * slice, std::size_t(w) * h, d.Format, bpp);
            }
        } else {
            if (layers > 1) {
                std::snprintf(t, sizeof t, " [layer %u]", layer);
                out += t;
            }
            out += " " + texels_stats(data.data(), std::size_t(w) * h, d.Format, bpp);
        }
    }
    return out;
}

// Up to `bytes` at a console VA: from the arena when it lies there, else the CPU address = VA (guarded).
inline std::size_t read_va(std::uint64_t va, std::uint8_t* out, std::size_t bytes) {
    if (console_arena_peek(va, out, bytes)) return bytes;
    std::size_t got = 0;
    for (; got + 4 <= bytes; got += 4) {
        std::uint32_t w = 0;
        if (!peek_dword(va + got, w)) break;
        std::memcpy(out + got, &w, 4);
    }
    return got;
}

inline std::string probe_slot(std::uint64_t offset) {
    std::uint32_t t[8] = {};
    char buf[160];
    if (!console_arena_peek(offset, t, sizeof t)) {
        std::snprintf(buf, sizeof buf, "0x%llx outside the arena", static_cast<unsigned long long>(offset));
        return buf;
    }
    pl6::gfx10::ImageWords words{};
    std::memcpy(words.data(), t, sizeof t);
    pl6::gfx10::Image image{};
    if (pl6::gfx10::decode(words, image)) {
        std::string out = "T# " + console_texture_probe(offset);
        int vk_format = 0;
        if (ID3D12Resource* owner = console_image_owner(image.address, &vk_format)) {
            const D3D12_RESOURCE_DESC d = owner->GetDesc();
            std::snprintf(buf, sizeof buf, " || DXGI %d VkFormat %d %llux%ux%u:", int(d.Format), vk_format,
                          static_cast<unsigned long long>(d.Width), d.Height, unsigned(d.DepthOrArraySize));
            out += buf + texture_stats(owner);
            owner->Release();
        }
        return out;
    }
    if (!(t[3] >> 30) && (t[0] | t[1])) {
        const std::uint64_t base = t[0] | (std::uint64_t(t[1] & 0xffff) << 32);
        const std::uint32_t stride = (t[1] >> 16) & 0x3fff;
        const std::uint64_t size = std::uint64_t(t[2]) * (stride ? stride : 1);
        std::snprintf(buf, sizeof buf, "V# %08x %08x %08x %08x base 0x%llx stride %u records %u (%llu bytes); ",
                      t[0], t[1], t[2], t[3], static_cast<unsigned long long>(base), stride, t[2],
                      static_cast<unsigned long long>(size));
        std::string out = buf;
        out += (base ? console_va_backing(base) : std::string("null")) + "; " + nonzero_text(base, size, 1u << 20);
        std::uint8_t bytes[256] = {};
        const std::size_t want = std::size_t(std::min<std::uint64_t>(256, size ? size : 256));
        const std::size_t got = base ? read_va(base, bytes, want & ~std::size_t(3)) : 0;
        if (!got) return out + "; first bytes not readable";
        out += "; first " + std::to_string(got) + " bytes:";
        for (std::size_t i = 0; i < got; i += 4) {
            std::uint32_t w;
            std::memcpy(&w, bytes + i, 4);
            std::snprintf(buf, sizeof buf, " %08x", w);
            out += buf;
        }
        out += " | as floats:";
        for (std::size_t i = 0; i < got; i += 4) {
            float f;
            std::memcpy(&f, bytes + i, 4);
            std::snprintf(buf, sizeof buf, " %g", double(f));
            out += buf;
        }
        return out;
    }
    std::snprintf(buf, sizeof buf, "not a T# or V# (an S# or no descriptor): %08x %08x %08x %08x %08x %08x %08x %08x",
                  t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
    return buf;
}

// The probe text for a dumped draw / dispatch with this pipeline and user data ("" when no spec names it).
inline std::string probe_command(std::uintptr_t pipeline, const std::uint32_t* ud, std::map<std::string, unsigned>& counts) {
    const std::vector<ProbeSpec>& specs = probe_specs();
    if (specs.empty() || !pipeline || !ud) return {};
    static const unsigned most = [] {
        char v[16] = {};
        return pl6_env::GetA("PROJECTL6_FRAME_DUMP_PROBE_MAX", v, sizeof v) ? unsigned(std::strtoul(v, nullptr, 0))
                                                                               : 16u;
    }();
    const std::string info = console_pipeline_info(pipeline);
    std::string out;
    for (const ProbeSpec& spec : specs) {
        if (info.find(spec.name) == std::string::npos) continue;
        unsigned& n = counts[spec.name];
        if (n >= most) continue;
        ++n;
        out += " | PROBE " + spec.name + " #" + std::to_string(n) + ":";
        for (const auto& [reg, offset] : spec.slots) {
            char tag[48];
            std::snprintf(tag, sizeof tag, " || s%u+0x%x (s%u = 0x%x): ", reg, offset, reg, ud[reg]);
            out += tag;
            out += ud[reg] ? probe_slot(std::uint64_t(ud[reg]) + offset) : std::string("s-register is 0");
        }
    }
    return out;
}

// One subresource's content (picture(): the formats it does not picture, R32G32B32A32_FLOAT 1x1 exposure targets
// among them): texels_stats, so a texture of at most 16 texels shows every value.
inline std::string subresource_stats(ID3D12Resource* resource, std::uint32_t mip, std::uint32_t layer) {
    const D3D12_RESOURCE_DESC d = resource->GetDesc();
    if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
        return "not read";
    unsigned components = 0;
    int kind = 0;
    unsigned bpp = float_format(d.Format, components, kind);
    if (!bpp) bpp = raw_texel_bytes(d.Format);
    if (!bpp) return "not read";
    const UINT w = std::max<UINT>(1, UINT(d.Width >> mip)), h = std::max<UINT>(1, d.Height >> mip);
    const std::uint64_t bytes = std::uint64_t(w) * h * bpp;
    if (bytes > (64ull << 20)) return "too large to read";
    std::vector<std::uint8_t> data(static_cast<std::size_t>(bytes));
    const HRESULT hr = resource->ReadFromSubresource(data.data(), w * bpp, UINT(bytes),
                                                     mip + layer * std::max<UINT>(1, d.MipLevels), nullptr);
    if (FAILED(hr)) {
        char t[48];
        std::snprintf(t, sizeof t, "readback 0x%08lx", static_cast<unsigned long>(hr));
        return t;
    }
    return texels_stats(data.data(), std::size_t(w) * h, d.Format, bpp);
}

// ---- PROJECTL6_FRAME_DUMP_WATCH and PROJECTL6_MS_CAPTURE (both need PROJECTL6_FRAME_DUMP) ----------------------------------
// The names a setting lists, separated by ',' or ';' (spaces around a name are dropped); `fallback` when it is unset.
inline std::vector<std::string> name_list(const char* variable, const char* fallback) {
    char v[1024] = {};
    std::string text = pl6_env::GetA(variable, v, sizeof v) ? std::string(v) : std::string(fallback);
    std::vector<std::string> out;
    if (text == "0") return out;
    for (std::size_t at = 0; at < text.size();) {
        std::size_t end = text.find_first_of(",;", at);
        if (end == std::string::npos) end = text.size();
        std::size_t a = at, b = end;
        while (a < b && (text[a] == ' ' || text[a] == '\t')) ++a;
        while (b > a && (text[b - 1] == ' ' || text[b - 1] == '\t')) --b;
        if (b > a) out.push_back(text.substr(a, b - a));
        at = end + 1;
    }
    return out;
}
inline bool name_matches(const std::string& info, const std::vector<std::string>& names) {
    for (const std::string& n : names)
        if (info.find(n) != std::string::npos) return true;
    return false;
}
inline std::uint64_t env_u64(const char* variable, std::uint64_t fallback) {
    char v[64] = {};
    if (!pl6_env::GetA(variable, v, sizeof v)) return fallback;
    return std::strtoull(v, nullptr, 0);
}

// The buffer V#s of a 16-V# table: base and bytes (stride * records, or records when the stride is 0).
struct TableBuffer {
    unsigned index = 0;
    std::uint64_t base = 0, bytes = 0;
};
inline std::vector<TableBuffer> table_buffers(std::uint32_t table) {
    std::vector<TableBuffer> out;
    for (unsigned v = 0; v < 16; ++v) {
        std::uint32_t d[4] = {};
        if (!console_arena_peek(std::uint64_t(table) + v * 16, d, sizeof d)) break;
        if (!(d[0] | d[1] | d[2] | d[3]) || (d[3] >> 30)) continue;
        const std::uint64_t base = d[0] | (std::uint64_t(d[1] & 0xffff) << 32);
        const std::uint64_t stride = (d[1] >> 16) & 0x3fff;
        const std::uint64_t bytes = std::uint64_t(d[2]) * (stride ? stride : 1);
        if (!base || !bytes || bytes > (std::uint64_t(1) << 32)) continue;
        out.push_back({v, base, bytes});
    }
    return out;
}

// Nonzero dwords in the first `cap` bytes at a VA (CPU address = VA), and how many were readable.
inline std::string nonzero_text(std::uint64_t va, std::uint64_t bytes, std::uint64_t cap = 1u << 20) {
    const std::uint64_t n = std::min(bytes, cap) / 4;
    std::uint64_t nonzero = 0, read = 0;
    for (std::uint64_t i = 0; i < n; ++i) {
        std::uint32_t w = 0;
        if (!peek_dword(va + 4 * i, w)) break;
        ++read;
        if (w) ++nonzero;
    }
    char t[96];
    std::snprintf(t, sizeof t, "%llu of %llu dwords nonzero%s", static_cast<unsigned long long>(nonzero),
                  static_cast<unsigned long long>(read), read < n ? " (then unreadable)" : n * 4 < bytes ? " (capped)" : "");
    return t;
}

// The inputs of a command: user data with what backs each word, every table it points to (V#s and T#s with their
// backing) and, per buffer V#, how much of it is nonzero now.
inline std::string inputs_with_content(const std::uint32_t* ud, std::size_t words) {
    std::string out = " inputs" + inputs_text(ud, words);
    for (std::size_t k = 0; k < words; ++k) {
        const std::uint32_t table = ud[k];
        if (table < 0x10000 || table >= 0x20000000u || (table & 3)) continue;
        char h[48];
        std::snprintf(h, sizeof h, " || s%zu table 0x%x:", k, table);
        out += h + table_text(table, 16);
        // Agent S3: each T# of the table's first 32 units with its hash status and content (which image a compute
        // pass reads / writes and whether it holds anything).
        for (unsigned v = 0; v < 32; ++v) {
            std::uint32_t w[4] = {};
            if (!console_arena_peek(std::uint64_t(table) + v * 16, w, sizeof w)) break;
            if (!(w[3] >> 30) || !(w[0] | w[1])) continue;
            const std::string p = console_texture_probe(std::uint64_t(table) + v * 16);
            const std::size_t a = p.find(": address");
            std::string s = a == std::string::npos ? p.substr(0, 80) : p.substr(a + 2, 60);
            for (const char* key : {"hash table ", "runtime texture: resource ", " fmt ", "image ", "title memory",
                                    "no live texture"}) {
                const std::size_t at = p.find(key);
                if (at != std::string::npos) s += " ~ " + p.substr(at, std::min<std::size_t>(40, p.size() - at));
            }
            std::snprintf(h, sizeof h, " [T%u] ", v);
            out += h + s;
        }
        for (const TableBuffer& b : table_buffers(table)) {
            std::snprintf(h, sizeof h, " [%u] ", b.index);
            out += h + nonzero_text(b.base, b.bytes);
        }
    }
    return out;
}

// PROJECTL6_FRAME_DUMP_WATCH_VA (default 0x485d7b5800, the mesh argument records of runs 98-119): the first 16 records
// at PROJECTL6_FRAME_DUMP_WATCH_STRIDE (default 0x20) as x,y,z.
inline std::string watched_records() {
    static const std::uint64_t va = env_u64("PROJECTL6_FRAME_DUMP_WATCH_VA", 0x485d7b5800ull);
    static const std::uint64_t stride = env_u64("PROJECTL6_FRAME_DUMP_WATCH_STRIDE", 0x20);
    char t[64];
    std::snprintf(t, sizeof t, " | watched records at 0x%llx:", static_cast<unsigned long long>(va));
    std::string out = t;
    std::uint64_t groups = 0;
    for (unsigned i = 0; i < 16; ++i) {
        std::uint32_t w[3] = {};
        bool ok = true;
        for (int k = 0; k < 3 && ok; ++k) ok = peek_dword(va + i * stride + 4 * k, w[k]);
        if (!ok) return out + " unreadable";
        groups += std::uint64_t(w[0]) * w[1] * w[2];
        std::snprintf(t, sizeof t, " %u,%u,%u", w[0], w[1], w[2]);
        out += t;
    }
    std::snprintf(t, sizeof t, " (x*y*z %llu)", static_cast<unsigned long long>(groups));
    return out + t;
}

// A dispatch-indirect's records as the GPU left them, and whether the replay's counter would run each EMPTY
// (vulkan_indirect_dispatch_count.h: X > 2^20, Y or Z > 65535, X*Y*Z > 2^24).
inline std::string dispatch_records_text(const pl6::ExecuteIndirect& e) {
    std::string out = " | its records:";
    char t[96];
    for (std::uint32_t i = 0; i < e.max_count && i < 4; ++i) {
        std::uint32_t w[3] = {};
        bool ok = true;
        for (int k = 0; k < 3 && ok; ++k) ok = peek_dword(e.argument_va + std::uint64_t(i) * e.stride + 4 * k, w[k]);
        if (!ok) return out + " unreadable";
        const std::uint64_t g = std::uint64_t(w[0]) * w[1] * w[2];
        const bool empty = w[0] > (1u << 20) || w[1] > 65535 || w[2] > 65535 || g > (1u << 24);
        std::snprintf(t, sizeof t, " #%u %08x %08x %08x (%s)", i, w[0], w[1], w[2], empty ? "runs EMPTY" : "runs");
        out += t;
    }
    std::snprintf(t, sizeof t, " max %u stride %u", e.max_count, e.stride);
    return out + t;
}

// PROJECTL6_MS_CAPTURE (ms_capture below): its files.
inline bool write_file(const std::string& path, const void* data, std::size_t bytes) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    bool ok = f && std::fwrite(data, 1, bytes, f) == bytes;
    if (f) ok = std::fclose(f) == 0 && ok;
    if (!ok) std::fprintf(stderr, "[rt] frame-dump: PROJECTL6_MS_CAPTURE could not write %s (errno %d)\n", path.c_str(), errno);
    return ok;
}
// `bytes` at a title VA (CPU address = VA) in one copy; false when a page of it is not readable.
inline bool copy_title_chunk(void* dst, std::uint64_t va, std::size_t bytes) {
    __try {
        std::memcpy(dst, reinterpret_cast<const void*>(va), bytes);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}
// Whole dwords from a title VA, a 4 KiB page per copy: stops at the first page that is not readable.
inline std::vector<std::uint8_t> read_va(std::uint64_t va, std::uint64_t bytes) {
    std::vector<std::uint8_t> out(std::size_t(bytes & ~std::uint64_t(3)));
    std::size_t done = 0;
    while (done < out.size()) {
        const std::uint64_t at = va + done;
        const std::size_t n = std::min<std::size_t>(out.size() - done, std::size_t(0x1000 - (at & 0xfff)));
        if (!copy_title_chunk(out.data() + done, at, n)) break;
        done += n;
    }
    out.resize(done & ~std::size_t(3));
    return out;
}
inline bool append_file(const std::string& path, const std::string& text) {
    std::FILE* f = std::fopen(path.c_str(), "ab");
    bool ok = f && std::fwrite(text.data(), 1, text.size(), f) == text.size();
    if (f) ok = std::fclose(f) == 0 && ok;
    return ok;
}

// The settings of PROJECTL6_MS_CAPTURE, read once (see ms_capture_record).
struct MsCaptureConfig {
    std::vector<std::string> names;  // empty: off
    bool all = false;                // "*": every mesh pipeline (capture-all)
    bool pre = true;                 // PROJECTL6_MS_CAPTURE_MODE (always pre with "*")
    bool skip = false;               // PROJECTL6_MS_CAPTURE_SKIP
    bool merge = false;              // PROJECTL6_MS_CAPTURE_MERGE
    unsigned per = 0;                // PROJECTL6_MS_CAPTURE_PER: captures per pipeline (0: no per-pipeline limit)
    unsigned limit = 4;              // captures in all
    unsigned zero_tries = 8;         // PROJECTL6_MS_CAPTURE_ZERO_TRIES
    std::uint64_t zero_wait_ms = 2000;
    std::uint64_t cap = 0, wide_cap = 0, geometry_cap = 0, table_bytes = 0, capture_budget = 0, run_budget = 0;
};
inline const MsCaptureConfig& ms_capture_config() {
    static const MsCaptureConfig config = [] {
        MsCaptureConfig c;
        c.names = name_list("PROJECTL6_MS_CAPTURE", "0");
        c.all = std::find(c.names.begin(), c.names.end(), std::string("*")) != c.names.end();
        char v[16] = {};
        c.pre = c.all || !(pl6_env::GetA("PROJECTL6_MS_CAPTURE_MODE", v, sizeof v) && v[0] == 'p' && v[1] == 'o');
        c.skip = env_u64("PROJECTL6_MS_CAPTURE_SKIP", 0) != 0;
        c.merge = env_u64("PROJECTL6_MS_CAPTURE_MERGE", c.all ? 1 : 0) != 0;
        c.per = unsigned(env_u64("PROJECTL6_MS_CAPTURE_PER", c.all ? 1 : 0));
        c.limit = unsigned(c.all ? env_u64("PROJECTL6_MS_CAPTURE_MAX", 4096) : env_u64("PROJECTL6_MS_CAPTURE_COUNT", 4));
        c.zero_tries = unsigned(env_u64("PROJECTL6_MS_CAPTURE_ZERO_TRIES", 8));
        c.zero_wait_ms = env_u64("PROJECTL6_MS_CAPTURE_ZERO_WAIT_MS", 2000);
        c.cap = env_u64("PROJECTL6_MS_CAPTURE_MAX_MB", c.all ? 4 : 16) << 20;
        c.wide_cap = env_u64("PROJECTL6_MS_CAPTURE_WIDE_KB", c.all ? 256 : 1024) << 10;
        c.geometry_cap = env_u64("PROJECTL6_MS_CAPTURE_GEOMETRY_MB", c.all ? 8 : c.cap >> 20) << 20;
        c.table_bytes = std::clamp<std::uint64_t>(env_u64("PROJECTL6_MS_CAPTURE_TABLE_BYTES", 0x2000), 256, 0x10000);
        c.capture_budget = env_u64("PROJECTL6_MS_CAPTURE_TOTAL_MB", c.all ? 48 : 512) << 20;
        c.run_budget = env_u64("PROJECTL6_MS_CAPTURE_RUN_MB", c.all ? 16384 : (1u << 20)) << 20;
        return c;
    }();
    return config;
}
inline bool ms_capture_pre() { return ms_capture_config().pre; }

// The folder: PROJECTL6_MS_CAPTURE_DIR, else %USERPROFILE%\Documents\ProjectL6\scratch\mscap (with "*":
// ...\scratch\mscap_all_<yyyymmdd_hhmmss>, a new one each run).
inline const std::string& ms_capture_folder() {
    static const std::string folder = [] {
        const MsCaptureConfig& c = ms_capture_config();
        char v[MAX_PATH] = {};
        std::string f;
        if (pl6_env::GetA("PROJECTL6_MS_CAPTURE_DIR", v, sizeof v)) {
            f = v;
        } else {
            char home[MAX_PATH] = {};
            pl6_env::GetA("USERPROFILE", home, sizeof home);
            f = std::string(home) + "\\Documents\\ProjectL6\\scratch\\mscap";
            if (c.all) {
                SYSTEMTIME st{};
                GetLocalTime(&st);
                char stamp[32];
                std::snprintf(stamp, sizeof stamp, "_all_%04u%02u%02u_%02u%02u%02u", st.wYear, st.wMonth, st.wDay,
                              st.wHour, st.wMinute, st.wSecond);
                f += stamp;
            }
        }
        std::error_code error;
        std::filesystem::create_directories(f, error);
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_MS_CAPTURE armed (%s mode%s): files in %s; per pipeline %u, at most %u "
                     "captures, skip %s, merged %s, caps: V# slots 0..15 %llu KiB, past 15 %llu KiB, geometry %llu KiB, "
                     "tables %llu bytes, %llu MiB a capture, %llu MiB a run\n",
                     c.pre ? "pre" : "post", c.all ? ", every mesh pipeline" : "", f.c_str(), c.per, c.limit,
                     c.skip ? "on" : "off", c.merge ? "on" : "off", static_cast<unsigned long long>(c.cap >> 10),
                     static_cast<unsigned long long>(c.wide_cap >> 10), static_cast<unsigned long long>(c.geometry_cap >> 10),
                     static_cast<unsigned long long>(c.table_bytes), static_cast<unsigned long long>(c.capture_budget >> 20),
                     static_cast<unsigned long long>(c.run_budget >> 20));
        return f;
    }();
    return folder;
}

// A capture of an indirect draw waits for its records (ms_capture_submit / ms_capture_sweep): what the draw runs with
// when its list is submitted (or soon after), not what the records held when the draw was recorded.
struct PendingCapture {
    const void* owner = nullptr;
    std::shared_ptr<const pl6::ExecuteIndirect> indirect;
    std::string base, key;
    std::vector<std::string> files;
    std::uint64_t bytes = 0;
    bool submitted = false;
    std::chrono::steady_clock::time_point recorded, submitted_at;
};
struct PipelineCaptures {
    unsigned index = 0, taken = 0, kept = 0, discarded = 0;  // taken: kept + pending
    unsigned long long dropped = 0;
};
struct MsCaptureState {
    std::mutex mutex;
    std::unordered_map<std::string, PipelineCaptures> pipelines;  // "ms ps" (the module pair)
    std::vector<PendingCapture> pending;
    unsigned seq = 0, taken = 0, kept = 0, discarded = 0;
    unsigned long long dropped = 0;
    std::uint64_t written = 0;
    bool run_budget_logged = false;
};
inline MsCaptureState& ms_capture_state() {
    static MsCaptureState state;
    return state;
}

// "libgfx/lib_ms_12985 libgfx/lib_ps_12984" from a pipeline's info ("-" for a missing stage).
inline std::string stage_pair(const std::string& info) {
    const auto word = [&](const char* key) {
        const std::size_t at = info.find(key);
        if (at == std::string::npos) return std::string("-");
        const std::size_t from = at + 3, to = info.find_first_of(" ]", from);
        return info.substr(from, to == std::string::npos ? std::string::npos : to - from);
    };
    return word("ms=") + " " + word("ps=");
}

// The groups an indirect draw's records ask for now: x*y*z summed over min(max count, count buffer) records (the first
// 65536); 0 when unreadable.
inline std::uint64_t indirect_groups(const pl6::ExecuteIndirect& e) {
    std::uint32_t count = e.max_count;
    if (e.count_buffer) {
        const std::uint64_t va =
            reinterpret_cast<ID3D12Resource*>(e.count_buffer)->GetGPUVirtualAddress() + e.count_offset;
        std::uint32_t c = 0;
        if (!peek_dword(va, c)) return 0;
        count = std::min(count, c);
    }
    std::uint64_t sum = 0;
    for (std::uint32_t i = 0; i < count && i < 65536 && e.argument_va; ++i) {
        std::uint32_t w[3] = {};
        for (int k = 0; k < 3; ++k)
            if (!peek_dword(e.argument_va + std::uint64_t(i) * e.stride + 4 * k, w[k])) return sum;
        sum += std::uint64_t(w[0]) * w[1] * w[2];
    }
    return sum;
}

// A capture is final: counted, logged, listed in <folder>\captures.tsv.
inline void ms_capture_kept_locked(MsCaptureState& s, const std::string& key, const std::string& base,
                                   std::uint64_t bytes, const std::uint32_t* xyz, std::uint64_t groups, const char* when) {
    PipelineCaptures& p = s.pipelines[key];
    ++p.kept;
    ++s.kept;
    std::string stem = base;
    if (const std::size_t cut = stem.find_last_of("\\/"); cut != std::string::npos) stem = stem.substr(cut + 1);
    if (!stem.empty() && stem.back() == '_') stem.pop_back();
    char t[640];
    std::snprintf(t, sizeof t, "%s\t%u\t%s\t%u,%u,%u\t%llu\t%llu\t%s\n", stem.c_str(), p.index, key.c_str(), xyz[0], xyz[1],
                  xyz[2], static_cast<unsigned long long>(groups), static_cast<unsigned long long>(bytes), when);
    append_file(ms_capture_folder() + "\\captures.tsv", t);
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_MS_CAPTURE: pipeline #%u (%s) kept %s (record %u,%u,%u = %llu groups %s, "
                 "%.1f MiB) | %u kept, %zu pending, %u discarded (zero groups), %zu pipelines seen, %llu draws dropped, "
                 "%.0f MiB written\n", p.index, key.c_str(), stem.c_str(), xyz[0], xyz[1], xyz[2],
                 static_cast<unsigned long long>(groups), when, double(bytes) / (1 << 20), s.kept, s.pending.size(),
                 s.discarded, s.pipelines.size(), s.dropped, double(s.written) / (1 << 20));
}

// An indirect capture is final: args.bin as the records are now, info.txt gets the line.
inline void ms_capture_keep_locked(MsCaptureState& s, const PendingCapture& p, std::uint64_t groups, const char* when) {
    const pl6::ExecuteIndirect& e = *p.indirect;
    const std::uint64_t bytes = std::min<std::uint64_t>(std::uint64_t(e.max_count) * e.stride, 4096);
    const std::vector<std::uint8_t> args = read_va(e.argument_va, bytes);
    write_file(p.base + "args.bin", args.data(), args.size());
    append_file(p.base + "info.txt", std::string("indirect ") + when +
                                         " (args.bin; the record-time copy is args_record.bin): " +
                                         indirect_records_text(e) + "\n");
    std::uint32_t xyz[3] = {};
    std::memcpy(xyz, args.data(), std::min<std::size_t>(args.size(), sizeof xyz));
    ms_capture_kept_locked(s, p.key, p.base, p.bytes, xyz, groups, when);
}

// An indirect capture whose records stayed at zero groups: its files go, its pipeline is captured again.
inline void ms_capture_discard_locked(MsCaptureState& s, const PendingCapture& p) {
    for (const std::string& f : p.files) {
        std::error_code error;
        std::filesystem::remove(f, error);
    }
    PipelineCaptures& pc = s.pipelines[p.key];
    if (pc.taken) --pc.taken;
    ++pc.discarded;
    if (s.taken) --s.taken;
    ++s.discarded;
    s.written -= std::min(s.written, p.bytes);
    if ((s.discarded & (s.discarded - 1)) == 0)
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_MS_CAPTURE: %u captures discarded so far, their records stayed at zero "
                     "groups (latest: %s, pipeline #%u try %u)\n", s.discarded, p.key.c_str(), pc.index, pc.discarded);
}

// Settles pending captures: kept once a submitted one's records ask for groups; after PROJECTL6_MS_CAPTURE_ZERO_WAIT_MS at
// zero discarded (its pipeline is captured again) unless PROJECTL6_MS_CAPTURE_ZERO_TRIES discards were made already (then
// kept, marked ZERO GROUPS); one never submitted (a bundle, a list reset unsubmitted) settles after 10 s, or at the
// reset, on the records as they are then.
inline void ms_capture_settle_locked(MsCaptureState& s, std::chrono::steady_clock::time_point now,
                                     const void* reset_owner = nullptr) {
    const MsCaptureConfig& c = ms_capture_config();
    for (std::size_t i = 0; i < s.pending.size();) {
        const PendingCapture& p = s.pending[i];
        const std::uint64_t groups = indirect_groups(*p.indirect);
        const auto age = std::chrono::duration_cast<std::chrono::milliseconds>(
                             now - (p.submitted ? p.submitted_at : p.recorded)).count();
        char when[96] = "";
        bool settle = false, keep = false;
        if (p.submitted && groups) {
            if (age < 1) std::snprintf(when, sizeof when, "at submission");
            else std::snprintf(when, sizeof when, "read %lld ms after submission", static_cast<long long>(age));
            settle = keep = true;
        } else if (!p.submitted && ((reset_owner && p.owner == reset_owner) || std::uint64_t(age) >= 10000)) {
            std::snprintf(when, sizeof when, "%s", reset_owner && p.owner == reset_owner
                                                       ? "at a list reset, never submitted" : "never submitted (10 s)");
            settle = true;
            keep = groups != 0;
        } else if (p.submitted && std::uint64_t(age) >= c.zero_wait_ms) {
            std::snprintf(when, sizeof when, "ZERO GROUPS for %lld ms after submission", static_cast<long long>(age));
            settle = true;
        }
        if (!settle) {
            ++i;
            continue;
        }
        if (!keep && s.pipelines[p.key].discarded >= c.zero_tries) {
            std::snprintf(when + std::strlen(when), sizeof when - std::strlen(when), ", kept: %u tries used up",
                          c.zero_tries);
            keep = true;
        }
        if (keep) ms_capture_keep_locked(s, p, groups, when);
        else ms_capture_discard_locked(s, p);
        s.pending.erase(s.pending.begin() + std::ptrdiff_t(i));
    }
}

// The list is submitted: its pending captures read their records (ExecuteCommandLists, before the replay).
inline void ms_capture_submit(const void* owner) {
    const MsCaptureConfig& c = ms_capture_config();
    if (c.names.empty() || !c.pre) return;
    MsCaptureState& s = ms_capture_state();
    std::lock_guard lock(s.mutex);
    if (s.pending.empty()) return;
    const auto now = std::chrono::steady_clock::now();
    for (PendingCapture& p : s.pending)
        if (p.owner == owner && !p.submitted) p.submitted = true, p.submitted_at = now;
    ms_capture_settle_locked(s, now);
}
// A list reset: its captures that were never submitted settle on the records as they are now.
inline void ms_capture_drop(const void* owner) {
    const MsCaptureConfig& c = ms_capture_config();
    if (c.names.empty() || !c.pre) return;
    MsCaptureState& s = ms_capture_state();
    std::lock_guard lock(s.mutex);
    if (s.pending.empty()) return;
    ms_capture_settle_locked(s, std::chrono::steady_clock::now(), owner);
}

// The buffer V#s of a table of `bytes` bytes (16-byte V#s): past slot 15 only words that look like V#s (DST_SEL
// set, a 4-byte aligned base, not an image type).
inline std::vector<TableBuffer> wide_table_buffers(const std::uint8_t* raw, std::size_t bytes) {
    std::vector<TableBuffer> out;
    for (unsigned v = 0; v * 16 + 16 <= bytes; ++v) {
        std::uint32_t d[4];
        std::memcpy(d, raw + v * 16, sizeof d);
        if (!(d[0] | d[1] | d[2] | d[3]) || (d[3] >> 30)) continue;
        const std::uint64_t base = d[0] | (std::uint64_t(d[1] & 0xffff) << 32);
        const std::uint64_t stride = (d[1] >> 16) & 0x3fff;
        const std::uint64_t size = std::uint64_t(d[2]) * (stride ? stride : 1);
        if (!base || !size || size > (std::uint64_t(1) << 32)) continue;
        if (v >= 16 && (!(d[3] & 0xfff) || (base & 3) || base < 0x10000)) continue;
        out.push_back({v, base, size});
    }
    return out;
}

// Disjoint byte ranges [lo, hi) of title VAs; add() takes only bytes not held yet, at most `budget` of them.
struct VaRanges {
    std::map<std::uint64_t, std::uint64_t> r;
    void insert(std::uint64_t lo, std::uint64_t hi) {
        auto [it, fresh] = r.emplace(lo, hi);
        if (!fresh) it->second = std::max(it->second, hi);
        if (it != r.begin()) {
            auto prev = std::prev(it);
            if (prev->second >= it->first) {
                prev->second = std::max(prev->second, it->second);
                r.erase(it);
                it = prev;
            }
        }
        for (auto next = std::next(it); next != r.end() && next->first <= it->second; next = r.erase(next))
            it->second = std::max(it->second, next->second);
    }
    std::uint64_t add(std::uint64_t lo, std::uint64_t hi, std::uint64_t budget) {
        std::uint64_t added = 0, at = lo;
        while (at < hi && added < budget) {
            auto it = r.upper_bound(at);
            if (it != r.begin() && std::prev(it)->second > at) {  // inside a held range: past it
                at = std::prev(it)->second;
                continue;
            }
            const std::uint64_t gap_end = it == r.end() ? hi : std::min(hi, it->first);
            const std::uint64_t take = std::min(gap_end - at, budget - added);
            insert(at, at + take);
            added += take;
            at += take;
        }
        return added;
    }
    // Bytes held from `va` on without a break.
    std::uint64_t held_from(std::uint64_t va) const {
        auto it = r.upper_bound(va);
        if (it == r.begin()) return 0;
        --it;
        return it->second > va ? it->second - va : 0;
    }
};

// Writes one capture's files (no bookkeeping): see ms_capture_record. Returns the files and their buffer bytes.
inline PendingCapture ms_capture_write(const pl6::Draw& d, const std::string& info, bool pre, MsCaptureState& s,
                                       const std::string& key) {
    const MsCaptureConfig& c = ms_capture_config();
    const std::string& folder = ms_capture_folder();
    PendingCapture result;
    result.key = key;
    const std::uint64_t cap = c.cap, wide_cap = c.wide_cap, table_bytes = c.table_bytes;
    std::uint64_t budget = c.capture_budget;
    // The name: the mesh stage's entry ("ms=libgfx/lib_ms_12946") when the info has one, '/' and '\' as '_'.
    std::string name = "draw";
    if (const std::size_t at = info.find("ms="); at != std::string::npos)
        name = info.substr(at + 3, info.find(' ', at) - at - 3);
    for (char& ch : name)
        if (ch == '/' || ch == '\\' || ch == ':') ch = '_';
    char stem[64];
    std::snprintf(stem, sizeof stem, "\\%03u_", s.seq++);
    const std::string base = folder + stem + name + "_";
    result.base = base;
    const auto file = [&](const std::string& suffix, const void* data, std::size_t bytes) {
        write_file(base + suffix, data, bytes);
        result.files.push_back(base + suffix);
    };
    file("push.bin", d.user_data.data(), sizeof(std::uint32_t) * d.user_data.size());
    std::string text = "pipeline [" + info + "]\n";
    char t[512];
    if (c.all) {
        std::snprintf(t, sizeof t, "capture-all: pipeline #%u (%s), capture %u of it\n", s.pipelines[key].index,
                      key.c_str(), s.pipelines[key].taken);
        text += t;
    }
    std::snprintf(t, sizeof t, "viewport %g,%g %gx%g depth %g..%g; scissor %d,%d-%d,%d; %s\n", d.viewport.x,
                  d.viewport.y, d.viewport.width, d.viewport.height, d.viewport.min_depth, d.viewport.max_depth,
                  d.scissor.left, d.scissor.top, d.scissor.right, d.scissor.bottom,
                  !d.depth.resource ? "no depth target"
                  : pre ? "depth target set (not read: captured before the draw)"
                        : depth_stats(reinterpret_cast<ID3D12Resource*>(d.depth.resource), d.depth.mip).c_str());
    text += t;
    if (d.heap_sgpr)
        std::snprintf(t, sizeof t, "heaps: CBV_SRV_UAV 0x%08x at s%u, sampler 0x%08x at s%u (pixel numbering; the mesh "
                      "stage reads them 8 higher)\n", d.heap_bases[0], d.heap_sgpr, d.heap_bases[1], d.heap_sgpr + 1);
    else
        std::snprintf(t, sizeof t, "heaps: not written (CBV_SRV_UAV 0x%08x, sampler 0x%08x)\n", d.heap_bases[0],
                      d.heap_bases[1]);
    text += t;
    text += "user data:" + inputs_text(d.user_data.data(), d.user_data.size()) + "\n";
    if (c.merge) {
        std::snprintf(t, sizeof t, "caps: V# slots 0..15 %llu KiB, past 15 %llu KiB, geometry %llu KiB, tables %llu bytes, "
                      "%llu KiB a capture; V# bytes merged into mem_ files (a V# below is held from its base for the "
                      "bytes it says; the rest reads zeros offline)\n", static_cast<unsigned long long>(cap >> 10),
                      static_cast<unsigned long long>(wide_cap >> 10), static_cast<unsigned long long>(c.geometry_cap >> 10),
                      static_cast<unsigned long long>(table_bytes), static_cast<unsigned long long>(budget >> 10));
        text += t;
    }
    std::uint64_t written = 0, skipped = 0;
    const auto take = [&](std::uint64_t va, std::uint64_t bytes) {
        bytes = std::min(bytes, budget);
        std::vector<std::uint8_t> out = read_va(va, bytes);
        budget -= std::min<std::uint64_t>(budget, out.size());
        written += out.size();
        return out;
    };
    // The s16 table V#s the mesh stage reads at (s21 & 0x7ffffff) * 4 (agent Q / P: +0xa80 / +0xac0 / +0xb20).
    const std::uint64_t window_at = std::uint64_t(d.user_data[21] & 0x7ffffff) * 4;
    struct Window {
        std::uint64_t va, bytes;
        std::string what;
    };
    std::vector<Window> windows;
    // Merged mode: every range wanted, in the order the budget serves them (0 first: windows, geometry; then the mesh
    // stage's tables s16..s23, slots 0..15 before the rest; the pixel stage's s8..s15; the others).
    struct Want {
        std::uint64_t lo, hi;
        int priority;
        unsigned k, slot;
        std::uint64_t bytes;  // the V#'s own size (0: a window)
        std::string what;
    };
    std::vector<Want> wants;
    for (std::size_t k = 0; k < d.user_data.size(); ++k) {
        const std::uint32_t table = d.user_data[k];
        if (table < 0x10000 || table >= 0x20000000u || (table & 3)) continue;
        std::vector<std::uint8_t> raw(std::size_t(table_bytes), 0);
        std::size_t got = raw.size();
        while (got >= 256 && !console_arena_peek(table, raw.data(), got)) got /= 2;
        if (got < 256) continue;
        raw.resize(got);
        file("s" + std::to_string(k) + "_table.bin", raw.data(), raw.size());
        std::snprintf(t, sizeof t, "s%zu table 0x%x (%zu bytes%s):", k, table, raw.size(),
                      table == d.heap_bases[0] ? ", the CBV_SRV_UAV heap's start"
                      : table == d.heap_bases[1] ? ", the sampler heap's start" : "");
        text += t + table_text(table, 16) + "\n";
        for (const TableBuffer& b : wide_table_buffers(raw.data(), raw.size())) {
            const unsigned offset = b.index * 16;
            const bool windowed = k == 16 && (offset == 0xa80 || offset == 0xac0 || offset == 0xb20);
            std::uint64_t want = std::min(b.bytes, b.index < 16 ? cap : wide_cap);
            std::uint64_t win_lo = 0, win_hi = 0;
            if (windowed) {
                win_lo = window_at > 0x8000 ? window_at - 0x8000 : 0;
                win_hi = std::min(b.bytes, win_lo + 0x10000);
                if (win_lo < win_hi && win_hi > want) {
                    want = std::min<std::uint64_t>(want, 0x10000);  // the head stays small; the window goes to mem_
                    char h[160];
                    std::snprintf(h, sizeof h, "s16 table +0x%x V# window, start +0x%llx = (s21 & 0x7ffffff) * 4 0x%llx "
                                  "- 0x8000", offset, static_cast<unsigned long long>(win_lo),
                                  static_cast<unsigned long long>(window_at));
                    windows.push_back({b.base + win_lo, win_hi - win_lo, h});
                } else {
                    win_lo = win_hi = 0;  // the head already holds it (or the V# is shorter than the offset)
                }
            }
            if (c.merge) {
                const bool mesh_table = k >= 16 && k < 24, pixel_table = k >= 8 && k < 16;
                const int priority = (mesh_table ? 1 : pixel_table ? 3 : 5) + (b.index < 16 ? 0 : 1);
                wants.push_back({b.base, b.base + want, priority, unsigned(k), b.index, b.bytes,
                                 "s" + std::to_string(k) + "_v" + std::to_string(b.index)});
                continue;
            }
            if (!budget) {
                ++skipped;
                continue;
            }
            const std::vector<std::uint8_t> bytes = take(b.base, want);
            file("s" + std::to_string(k) + "_v" + std::to_string(b.index) + ".bin", bytes.data(), bytes.size());
            std::snprintf(t, sizeof t, "  s%zu_v%u.bin: +0x%x base 0x%llx, %llu bytes, %zu written from its start (%s)%s\n",
                          k, b.index, offset, static_cast<unsigned long long>(b.base),
                          static_cast<unsigned long long>(b.bytes), bytes.size(), console_va_backing(b.base).c_str(),
                          windowed ? (win_hi ? "; its window: a mem_ file" : "; holds the (s21 & 0x7ffffff) * 4 window")
                                   : "");
            text += t;
        }
    }
    // The geometry buffer the mesh stage addresses by s19 | s20 << 32.
    const std::uint64_t geometry = d.user_data[19] | (std::uint64_t(d.user_data[20]) << 32);
    if (geometry >= 0x10000 && !(geometry >> 48)) {
        const std::uint64_t end = console_va_import_end(geometry);
        const std::uint64_t whole = end > geometry ? end - geometry : 0;
        char h[160];
        std::snprintf(h, sizeof h, "geometry buffer s19 | s20 << 32, %s%s", end > geometry ? "to the end of its import"
                      : "not imported: 1 MiB", whole > c.geometry_cap ? " (CUT at the geometry cap)" : "");
        windows.push_back({geometry, whole ? std::min(whole, c.geometry_cap) : (std::uint64_t(1) << 20), h});
    }
    if (c.merge) {
        for (const Window& w : windows) wants.push_back({w.va, w.va + w.bytes, 0, 0, 0, 0, w.what});
        std::stable_sort(wants.begin(), wants.end(), [](const Want& a, const Want& b) { return a.priority < b.priority; });
        VaRanges held;
        std::uint64_t left = budget;
        unsigned starved = 0;
        for (const Want& w : wants) {
            if (w.hi <= w.lo) continue;
            if (!left) {
                ++starved;
                continue;
            }
            left -= held.add(w.lo, w.hi, left);
        }
        // The files: one per run of held bytes, gaps up to 4 KiB filled (less files; the gap is read too).
        std::vector<std::pair<std::uint64_t, std::uint64_t>> regions;
        for (const auto& [lo, hi] : held.r)
            if (!regions.empty() && lo - regions.back().second <= 0x1000) regions.back().second = hi;
            else regions.push_back({lo, hi});
        VaRanges copied;
        for (const auto& [lo, hi] : regions) {
            const std::vector<std::uint8_t> bytes = read_va(lo, hi - lo);
            written += bytes.size();
            if (bytes.empty()) continue;
            copied.insert(lo, lo + bytes.size());
            char name_mem[48];
            std::snprintf(name_mem, sizeof name_mem, "mem_%llx.bin", static_cast<unsigned long long>(lo));
            file(name_mem, bytes.data(), bytes.size());
            std::string what;
            unsigned n = 0;
            for (const Want& w : wants)
                if (w.lo < hi && w.hi > lo && ++n <= 4) what += (what.empty() ? "" : ", ") + w.what;
            if (n > 4) what += ", and " + std::to_string(n - 4) + " more";
            std::snprintf(t, sizeof t, "mem 0x%llx %zu %s (%s%s; ", static_cast<unsigned long long>(lo), bytes.size(),
                          name_mem, bytes.size() < hi - lo ? "SHORT: unreadable past this; " : "", what.c_str());
            text += t + console_va_backing(lo) + ")\n";
        }
        unsigned cut_cap = 0, cut_budget = 0;
        for (const Want& w : wants) {
            const std::uint64_t got = copied.held_from(w.lo);
            const std::uint64_t whole = w.bytes ? w.bytes : w.hi - w.lo;
            const bool capped = w.bytes && w.hi - w.lo < w.bytes;
            if (got < w.hi - w.lo) ++cut_budget;
            else if (capped) ++cut_cap;
            if (!w.bytes) continue;  // windows: their mem line says it
            std::snprintf(t, sizeof t, "  %s: +0x%x base 0x%llx, %llu bytes, %llu held from its base%s\n", w.what.c_str(),
                          w.slot * 16, static_cast<unsigned long long>(w.lo), static_cast<unsigned long long>(whole),
                          static_cast<unsigned long long>(std::min(got, whole)),
                          got < w.hi - w.lo ? " (CUT: capture budget or unreadable)" : capped ? " (CUT: per-V# cap)" : "");
            text += t;
        }
        std::snprintf(t, sizeof t, "cut: %u V#s by the per-V# cap, %u ranges short (capture budget or unreadable), %u not "
                      "taken at all (budget used up)\n", cut_cap, cut_budget, starved);
        text += t;
    } else {
        for (const Window& w : windows) {
            if (!budget) {
                ++skipped;
                continue;
            }
            const std::vector<std::uint8_t> bytes = take(w.va, w.bytes);
            char name_mem[48];
            std::snprintf(name_mem, sizeof name_mem, "mem_%llx.bin", static_cast<unsigned long long>(w.va));
            file(name_mem, bytes.data(), bytes.size());
            std::snprintf(t, sizeof t, "mem 0x%llx %zu %s (%s; %s)\n", static_cast<unsigned long long>(w.va), bytes.size(),
                          name_mem, w.what.c_str(), console_va_backing(w.va).c_str());
            text += t;
        }
    }
    if (skipped) {
        std::snprintf(t, sizeof t, "PROJECTL6_MS_CAPTURE_TOTAL_MB reached: %llu buffers not written\n",
                      static_cast<unsigned long long>(skipped));
        text += t;
    }
    std::snprintf(t, sizeof t, "%llu buffer bytes written\n", static_cast<unsigned long long>(written));
    text += t;
    if (d.indirect) {
        const std::uint64_t bytes = std::min<std::uint64_t>(std::uint64_t(d.indirect->max_count) * d.indirect->stride, 4096);
        const std::vector<std::uint8_t> args = read_va(d.indirect->argument_va, bytes);
        file("args.bin", args.data(), args.size());
        if (pre) file("args_record.bin", args.data(), args.size());
        text += std::string(pre ? "indirect (as the CPU sees it at record time): " : "indirect: ") +
                indirect_records_text(*d.indirect) + "\n";
    } else if (d.mesh) {
        const std::uint32_t groups[3] = {d.count, d.instances, d.first};
        file("args.bin", groups, sizeof groups);
        std::snprintf(t, sizeof t, "direct DispatchMesh %u x %u x %u (args.bin)\n", groups[0], groups[1], groups[2]);
        text += t;
    }
    text += pre ? "captured at record time, before the draw was issued\n" : "captured after the draw ran (frame dump)\n";
    file("info.txt", text.data(), text.size());
    result.bytes = written;
    s.written += written;
    if (!c.all)  // capture-all: the kept line (ms_capture_kept_locked) says it
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_MS_CAPTURE wrote %s* (%s, %llu buffer bytes, %zu files)\n", base.c_str(),
                     pre ? "pre" : "post", static_cast<unsigned long long>(written), result.files.size());
    return result;
}

// PROJECTL6_VRAM_MIRROR (console_vram_mirror_slot): the 64 KiB pages the V#s of a dispatch's tables cover, read at record
// time as cs_merged_plan finds them (every user-data register s0..s31 holding a table, wide_table_buffers over its
// first 0x2000 bytes). Whole V#s, the smallest first, until PROJECTL6_VRAM_MIRROR_MAX_MB; `skipped`: the V#s left out
// (larger than what was left, or over 64 MiB). The rest of the dispatch's accesses read the import as before.
inline void vram_mirror_plan(const std::uint32_t* ud, std::vector<std::uint64_t>& pages, std::uint64_t& vsharps,
                             std::uint64_t& skipped) {
    static const std::uint64_t budget = [] {
        char v[32] = {};
        const DWORD n = pl6_env::GetA("PROJECTL6_VRAM_MIRROR_MAX_MB", v, sizeof v);
        const std::uint64_t mb = n && n < sizeof v ? std::strtoull(v, nullptr, 10) : 32;
        return std::clamp<std::uint64_t>(mb ? mb : 32, 1, 1024) << 4;  // pages
    }();
    constexpr std::uint64_t page = 0x10000;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;  // base, bytes
    for (unsigned k = 0; k < 32; ++k) {
        const std::uint32_t table = ud[k];
        if (table < 0x10000 || table >= 0x20000000u || (table & 3)) continue;
        std::vector<std::uint8_t> raw(0x2000, 0);
        std::size_t got = raw.size();
        while (got >= 256 && !console_arena_peek(table, raw.data(), got)) got /= 2;
        if (got < 256) continue;
        for (const TableBuffer& b : wide_table_buffers(raw.data(), got))
            if (b.base >= (std::uint64_t(1) << 32)) ranges.push_back({b.base, b.bytes});
    }
    std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    vsharps = ranges.size();
    skipped = 0;
    std::set<std::uint64_t> taken;
    for (const auto& [base, bytes] : ranges) {
        const std::uint64_t first = base & ~(page - 1), end = (base + bytes + page - 1) & ~(page - 1);
        std::uint64_t fresh = 0;
        for (std::uint64_t p = first; p < end && fresh <= budget; p += page) fresh += !taken.count(p);
        if (bytes > (std::uint64_t(64) << 20) || taken.size() + fresh > budget) {
            ++skipped;
            continue;
        }
        for (std::uint64_t p = first; p < end; p += page) taken.insert(p);
    }
    pages.assign(taken.begin(), taken.end());
}

// PROJECTL6_CS_CAPTURE merged format (format 2, agents\X2_cs_capture_format.md; console_cs_capture_merged): what a
// captured dispatch can reach, listed at record time with the mesh capture-all's rules (wide_table_buffers, VaRanges,
// the "mem" lines): every user-data register s0..s31 that holds a table (s<k>_table.bin, PROJECTL6_CS_CAPTURE_TABLE_BYTES
// of it), every V# in those tables (slots 0..15 up to PROJECTL6_CS_CAPTURE_VSHARP_KB, past 15 up to
// PROJECTL6_CS_CAPTURE_WIDE_KB) merged into mem_<VA>.bin runs (gaps up to 4 KiB filled), an indirect dispatch's argument
// records (args.bin), all within PROJECTL6_CS_CAPTURE_MAX_MB. The GPU copies these ranges (the bytes the dispatch sees);
// the T#s' runtime images are read back now (img_ files, PROJECTL6_CS_CAPTURE_IMAGE_MB).
inline void cs_merged_plan(const std::uint32_t* ud, UINT x, UINT y, UINT z, std::uint64_t args_va,
                           std::uint64_t args_bytes, CsMergedPlan& plan) {
    const CsMergedConfig& c = console_cs_merged_config();
    std::memcpy(plan.user_data, ud, sizeof plan.user_data);
    plan.x = x;
    plan.y = y;
    plan.z = z;
    plan.args_va = args_va;
    std::string& text = plan.info;
    char t[512];
    text += "user data:" + inputs_text(ud, 32) + "\n";
    std::uint64_t offset = 0;
    unsigned refused = 0;
    const auto add_range = [&](std::uint64_t va, std::uint64_t bytes, const std::string& file) {
        bytes &= ~std::uint64_t(3);
        if (!bytes || plan.ranges.size() >= (0x1000 - 0x100) / 16 || offset + bytes > c.max_bytes) {
            ++refused;
            return false;
        }
        plan.ranges.push_back({va, std::uint32_t(bytes), std::uint32_t(offset), file});
        offset += bytes;
        return true;
    };
    if (args_va) {
        const std::uint64_t bytes = std::min<std::uint64_t>(args_bytes ? args_bytes : 12, 4096);
        add_range(args_va, bytes, "args.bin");
        std::snprintf(t, sizeof t, "indirect: args.bin = %llu bytes of argument records at 0x%llx (%s), as the GPU read "
                      "them right before the dispatch\n", static_cast<unsigned long long>(bytes),
                      static_cast<unsigned long long>(args_va), console_va_backing(args_va).c_str());
        text += t;
    } else {
        const std::uint32_t groups[3] = {x, y, z};
        plan.blobs.push_back({"args.bin", std::vector<std::uint8_t>(reinterpret_cast<const std::uint8_t*>(groups),
                                                                    reinterpret_cast<const std::uint8_t*>(groups) + 12)});
        std::snprintf(t, sizeof t, "direct Dispatch %u x %u x %u (args.bin)\n", x, y, z);
        text += t;
    }
    struct Want {
        std::uint64_t lo, hi;
        int priority;
        unsigned k, slot;
        std::uint64_t bytes;
        std::string what;
    };
    std::vector<Want> wants;
    std::set<std::uint64_t> images;
    std::uint64_t image_left = c.image_cap;
    for (unsigned k = 0; k < 32; ++k) {
        const std::uint32_t table = ud[k];
        if (table < 0x10000 || table >= 0x20000000u || (table & 3)) continue;
        std::vector<std::uint8_t> raw(c.table_bytes, 0);
        std::size_t got = raw.size();
        while (got >= 256 && !console_arena_peek(table, raw.data(), got)) got /= 2;
        if (got < 256) continue;
        raw.resize(got);
        if (!add_range(table, got, "s" + std::to_string(k) + "_table.bin")) continue;
        std::snprintf(t, sizeof t, "s%u table 0x%x (%zu bytes):", k, table, raw.size());
        text += t + table_text(table, 16) + "\n";
        for (const TableBuffer& b : wide_table_buffers(raw.data(), raw.size()))
            wants.push_back({b.base, b.base + std::min(b.bytes, b.index < 16 ? c.vsharp_cap : c.wide_cap),
                             b.index < 16 ? 1 : 2, k, b.index, b.bytes,
                             "s" + std::to_string(k) + "_v" + std::to_string(b.index)});
        // The T#s (GFX10 TYPE 8..15 in dword 3), 32 bytes each: their runtime images, read back now.
        for (std::size_t at = 0; at + 32 <= raw.size(); at += 32) {
            std::uint32_t d[8];
            std::memcpy(d, raw.data() + at, sizeof d);
            if ((d[3] >> 28) < 8 || !(d[0] | (d[1] & 0xff))) continue;
            const std::uint64_t address = (std::uint64_t(d[0]) | (std::uint64_t(d[1] & 0xff) << 32)) << 8;
            std::vector<std::uint8_t> bytes;
            std::string what;
            char file[48];
            std::snprintf(file, sizeof file, "img_s%u_%zx.bin", k, at);
            const bool fresh = images.insert(address).second;
            {
                std::array<std::uint32_t, 8> named{};
                std::memcpy(named.data(), d, sizeof d);
                plan.named.push_back({address, named});
            }
            if (fresh && image_left && images.size() <= c.max_images && console_image_bytes(d, image_left, bytes, what)) {
                image_left -= bytes.size();
                std::snprintf(t, sizeof t, "img s%u+0x%zx 0x%llx %zu %s (", k, at, static_cast<unsigned long long>(address),
                              bytes.size(), file);
                plan.blobs.push_back({file, std::move(bytes)});
                std::array<std::uint32_t, 8> words{};
                std::memcpy(words.data(), d, sizeof d);
                plan.images.push_back({file, words});
            } else {
                if (fresh && what.empty()) what = !image_left ? "PROJECTL6_CS_CAPTURE_IMAGE_MB used up"
                                                     : "over PROJECTL6_CS_CAPTURE_IMAGES (" + std::to_string(c.max_images) + ") images";
                std::snprintf(t, sizeof t, "img s%u+0x%zx 0x%llx 0 - (%s", k, at, static_cast<unsigned long long>(address),
                              fresh ? "" : "the same image as an earlier T#");
            }
            text += t + what + ")\n";
        }
    }
    std::stable_sort(wants.begin(), wants.end(), [](const Want& a, const Want& b) { return a.priority < b.priority; });
    VaRanges held;
    std::uint64_t left = c.max_bytes > offset ? c.max_bytes - offset : 0;
    unsigned starved = 0;
    for (const Want& w : wants) {
        if (w.hi <= w.lo) continue;
        if (!left) {
            ++starved;
            continue;
        }
        left -= held.add(w.lo, w.hi, left);
    }
    std::vector<std::pair<std::uint64_t, std::uint64_t>> regions;
    for (const auto& [lo, hi] : held.r)
        if (!regions.empty() && lo - regions.back().second <= 0x1000 &&
            hi - regions.back().first <= c.max_bytes - offset)
            regions.back().second = hi;
        else
            regions.push_back({lo, hi});
    VaRanges copied;
    for (const auto& [lo, hi] : regions) {
        char name_mem[48];
        std::snprintf(name_mem, sizeof name_mem, "mem_%llx.bin", static_cast<unsigned long long>(lo));
        if (!add_range(lo, hi - lo, name_mem)) continue;
        copied.insert(lo, lo + ((hi - lo) & ~std::uint64_t(3)));
        std::string what;
        unsigned n = 0;
        for (const Want& w : wants)
            if (w.lo < hi && w.hi > lo && ++n <= 4) what += (what.empty() ? "" : ", ") + w.what;
        if (n > 4) what += ", and " + std::to_string(n - 4) + " more";
        std::snprintf(t, sizeof t, "mem 0x%llx %llu %s (%s; ", static_cast<unsigned long long>(lo),
                      static_cast<unsigned long long>((hi - lo) & ~std::uint64_t(3)), name_mem, what.c_str());
        text += t + console_va_backing(lo) + ")\n";
    }
    unsigned cut_cap = 0, cut_budget = 0;
    for (const Want& w : wants) {
        const std::uint64_t got = copied.held_from(w.lo);
        const bool capped = w.hi - w.lo < w.bytes;
        if (got < w.hi - w.lo) ++cut_budget;
        else if (capped) ++cut_cap;
        std::snprintf(t, sizeof t, "  %s: +0x%x base 0x%llx, %llu bytes, %llu held from its base%s\n", w.what.c_str(),
                      w.slot * 16, static_cast<unsigned long long>(w.lo), static_cast<unsigned long long>(w.bytes),
                      static_cast<unsigned long long>(std::min(got, w.bytes)),
                      got < w.hi - w.lo ? " (CUT: capture budget)" : capped ? " (CUT: per-V# cap)" : "");
        text += t;
    }
    std::snprintf(t, sizeof t, "cut: %u V#s by the per-V# cap, %u ranges short (capture budget), %u not taken at all "
                  "(budget used up), %u ranges refused (PROJECTL6_CS_CAPTURE_MAX_MB or 240 ranges)\n", cut_cap, cut_budget,
                  starved, refused);
    text += t;
    text += "img_ files: mip 0 of the runtime image, read back at record time (as the GPU left it before this command "
            "list ran); mem_/s<k>_table/args: copied by the GPU at the dispatch (a page not imported reads the title "
            "window's scratch page, a VA nowhere reads 0)\n";
    plan.data_bytes = offset;
}

// PROJECTL6_MS_CAPTURE=<name part>[,...]: the first PROJECTL6_MS_CAPTURE_COUNT (default 4) mesh draws whose pipeline info
// contains one (the info names both stages, "ms=..." and "ps=...": a pixel shader's name matches too).
// PROJECTL6_MS_CAPTURE=* (capture-all): the first PROJECTL6_MS_CAPTURE_PER (default 1) draws of EVERY mesh pipeline (one
// module pair "ms ps"), at most PROJECTL6_MS_CAPTURE_MAX (4096) captures and PROJECTL6_MS_CAPTURE_RUN_MB (16384) MiB a run; always
// pre mode; merged files (PROJECTL6_MS_CAPTURE_MERGE, default on with "*"); smaller caps by default (below).
// A direct DispatchMesh of zero groups is not captured; an indirect draw is captured at record time and settles when
// its list is submitted (ms_capture_settle_locked): kept once its records ask for groups, discarded (files deleted, the
// pipeline's next draw is captured) when they stay at zero PROJECTL6_MS_CAPTURE_ZERO_WAIT_MS (2000) after submission, kept
// anyway after PROJECTL6_MS_CAPTURE_ZERO_TRIES (8) discards. PROJECTL6_MS_CAPTURE_SKIP=1 ("capture then skip"): every draw of a
// pipeline that has a capture (kept or pending, the captured draw itself too) is dropped, so a draw that hangs the GPU
// is written but never issued and the run goes on to the later pipelines. One log line per kept capture (with the
// counts so far); <folder>\captures.tsv lists them (stem, pipeline #, ms ps, record, groups, bytes, when).
// Files, in PROJECTL6_MS_CAPTURE_DIR (default %USERPROFILE%\Documents\ProjectL6\scratch\mscap; with "*" a new
// ...\scratch\mscap_all_<date_time>):
//   <seq>_<mesh stage name, '/' as '_'>_push.bin   the 32 user-data words (heap VAs after the root arguments included)
//   _s<k>_table.bin   PROJECTL6_MS_CAPTURE_TABLE_BYTES (default 0x2000) of each table a user-data word points to, from
//                     the table's start (less when the arena ends sooner)
//   _s<k>_v<i>.bin    (not merged) the buffer of V# slot i (16 bytes each) of that table, from its base: slots 0..15
//                     capped at PROJECTL6_MS_CAPTURE_MAX_MB (default 16; 4 with "*"), every V#-looking slot past 15 at
//                     PROJECTL6_MS_CAPTURE_WIDE_KB (default 1024; 256 with "*"); the V#s of the s16 table at +0xa80 /
//                     +0xac0 / +0xb20 (the mesh stage indexes them at (s21 & 0x7ffffff) * 4) only their first 64 KiB
//                     when the window below lies past it
//   _mem_<hex VA>.bin bytes at a title VA ("mem 0x<VA> <bytes> <file> (what)" in info.txt): the geometry buffer at
//                     s19 | s20 << 32 (to the end of its import, at most PROJECTL6_MS_CAPTURE_GEOMETRY_MB, default
//                     PROJECTL6_MS_CAPTURE_MAX_MB; 8 with "*"; 1 MiB when not imported), the 64 KiB windows of those
//                     three V#s around (s21 & 0x7ffffff) * 4; merged: also every V#'s capped bytes, overlaps once,
//                     runs with gaps up to 4 KiB in one file, served windows and geometry first, then s16..s23,
//                     s8..s15, the rest; info.txt lists every V# with what is held and what is CUT
//   _args.bin         the draw's group record: an indirect draw's records (up to 4 KiB) as when it settled
//                     (_args_record.bin: as at record time), a direct DispatchMesh's x, y, z
//   _info.txt         pipeline info, viewport, scissor, depth target, heap VAs, the inputs as the dump line has them
// At most PROJECTL6_MS_CAPTURE_TOTAL_MB (default 512; 48 with "*") of buffer bytes a capture.
// Returns true when the draw is to be dropped (PROJECTL6_MS_CAPTURE_SKIP). Pre mode, at record time (mesh_draw_filter).
inline bool ms_capture_record(const pl6::Draw& d, const std::string& info, const void* owner) {
    const MsCaptureConfig& c = ms_capture_config();
    if (c.names.empty() || !c.pre) return false;
    if (c.all ? info.find("ms=") == std::string::npos : !name_matches(info, c.names)) return false;
    const std::string key = stage_pair(info);
    MsCaptureState& s = ms_capture_state();
    std::lock_guard lock(s.mutex);
    const auto now = std::chrono::steady_clock::now();
    if (!s.pending.empty()) ms_capture_settle_locked(s, now);
    auto [it, fresh] = s.pipelines.try_emplace(key);
    PipelineCaptures& p = it->second;
    if (fresh) p.index = unsigned(s.pipelines.size());
    const bool wants = (!c.per || p.taken < c.per) && s.taken < c.limit && s.written < c.run_budget;
    if (wants) {
        if (!d.indirect && d.mesh && !(std::uint64_t(d.count) * d.instances * d.first))
            return false;  // a direct draw of zero groups: the pipeline's next draw is taken
        ++p.taken;
        ++s.taken;
        PendingCapture pc = ms_capture_write(d, info, true, s, key);
        if (d.indirect && owner) {
            pc.owner = owner;
            pc.indirect = d.indirect;
            pc.recorded = now;
            s.pending.push_back(std::move(pc));
        } else if (d.indirect) {
            pc.indirect = d.indirect;
            ms_capture_keep_locked(s, pc, indirect_groups(*d.indirect), "at record time (no list)");
        } else {
            const std::uint32_t xyz[3] = {d.count, d.instances, d.first};
            ms_capture_kept_locked(s, key, pc.base, pc.bytes, xyz, std::uint64_t(d.count) * d.instances * d.first,
                                   "direct");
        }
        return c.skip;
    }
    if (!s.run_budget_logged && s.written >= c.run_budget) {
        s.run_budget_logged = true;
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_MS_CAPTURE: PROJECTL6_MS_CAPTURE_RUN_MB reached (%.0f MiB): no more captures; "
                     "pipelines without one run normally\n", double(s.written) / (1 << 20));
    }
    if (c.skip && p.taken) {
        ++p.dropped;
        const unsigned long long n = ++s.dropped;
        if ((n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_MS_CAPTURE_SKIP: %llu draws of captured mesh pipelines dropped (latest "
                         "#%u %s, %llu of it) | %u kept, %zu pending, %zu pipelines seen\n", n, p.index, key.c_str(),
                         p.dropped, s.kept, s.pending.size(), s.pipelines.size());
        return true;
    }
    return false;
}

// Post mode (PROJECTL6_MS_CAPTURE_MODE=post, named only): in the frame dump, after the draw ran.
inline std::string ms_capture(const pl6::Draw& d, const std::string& info, bool pre = false,
                              const void* owner = nullptr) {
    (void)owner;
    const MsCaptureConfig& c = ms_capture_config();
    if (c.names.empty() || pre || c.pre || !name_matches(info, c.names)) return {};
    MsCaptureState& s = ms_capture_state();
    std::lock_guard lock(s.mutex);
    if (s.taken >= c.limit) return {};
    ++s.taken;
    const PendingCapture pc = ms_capture_write(d, info, false, s, stage_pair(info));
    return " | PROJECTL6_MS_CAPTURE wrote " + pc.base + "*";
}


// PROJECTL6_MESH_SKIP_FILE (default <PSO dir>\pl6_mesh_skip.txt, the PSO dir being PROJECTL6_PSO_DIR or %LOCALAPPDATA%\ProjectL6;
// =0 off): PROJECTL6_MESH_SKIP's list, read from a text file and read again while the game runs when the file changes
// (its write time is looked at once a second at most). One name part per line (or several split by ',' / ';');
// empty lines and lines starting with '#' are ignored. A missing file is an empty list. The draws dropped are counted
// per name and logged at powers of two ("PROJECTL6_MESH_SKIP_FILE: ..."); each reload is logged with its names.
struct MeshSkipFile {
    std::mutex mutex;  // a leaf
    std::vector<std::string> names;
    std::vector<std::unique_ptr<std::atomic<unsigned long long>>> dropped;  // per name, made at reload only
    std::filesystem::file_time_type stamp{};
    bool existed = false;
    std::atomic<long long> next_check_ms{0};
    std::atomic<bool> any{false};
};
inline std::filesystem::path mesh_skip_file_path() {
    static const std::filesystem::path path = [] {
        char v[1024] = {};
        if (pl6_env::GetA("PROJECTL6_MESH_SKIP_FILE", v, sizeof v)) {
            if (v[0] == '0' && v[1] == 0) return std::filesystem::path();
            return std::filesystem::path(v);
        }
        wchar_t w[32768] = {};
        DWORD n = pl6_env::GetW(L"PROJECTL6_PSO_DIR", w, DWORD(std::size(w)));
        if (n && n < std::size(w)) return std::filesystem::path(std::wstring(w, n)) / L"pl6_mesh_skip.txt";
        n = pl6_env::GetW(L"LOCALAPPDATA", w, DWORD(std::size(w)));
        if (n && n < std::size(w)) return std::filesystem::path(std::wstring(w, n)) / L"ProjectL6" / L"pl6_mesh_skip.txt";
        return std::filesystem::path();
    }();
    return path;
}
inline MeshSkipFile& mesh_skip_file() {
    static MeshSkipFile file;
    return file;
}
// Re-reads the file when it changed (at most once a second); true when the list has names.
inline bool mesh_skip_file_refresh() {
    const std::filesystem::path& path = mesh_skip_file_path();
    if (path.empty()) return false;
    MeshSkipFile& f = mesh_skip_file();
    const long long now = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now().time_since_epoch()).count();
    long long due = f.next_check_ms.load(std::memory_order_relaxed);
    if (now < due || !f.next_check_ms.compare_exchange_strong(due, now + 1000, std::memory_order_relaxed))
        return f.any.load(std::memory_order_relaxed);
    std::error_code error;
    const bool exists = std::filesystem::is_regular_file(path, error);
    const auto stamp = exists ? std::filesystem::last_write_time(path, error) : std::filesystem::file_time_type{};
    std::lock_guard lock(f.mutex);
    if (exists == f.existed && stamp == f.stamp) return f.any.load(std::memory_order_relaxed);
    f.existed = exists;
    f.stamp = stamp;
    std::vector<std::string> names;
    if (exists)
        if (FILE* in = _wfopen(path.c_str(), L"rb")) {
            char line[512];
            while (std::fgets(line, sizeof line, in) && names.size() < 64) {
                std::string text(line);
                while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
                std::size_t a = 0;
                while (a < text.size() && (text[a] == ' ' || text[a] == '\t')) ++a;
                if (a == text.size() || text[a] == '#') continue;
                for (std::size_t at = a; at < text.size();) {
                    std::size_t end = text.find_first_of(",;", at);
                    if (end == std::string::npos) end = text.size();
                    std::size_t s = at, e = end;
                    while (s < e && (text[s] == ' ' || text[s] == '\t')) ++s;
                    while (e > s && (text[e - 1] == ' ' || text[e - 1] == '\t')) --e;
                    if (e > s && names.size() < 64) names.push_back(text.substr(s, e - s));
                    at = end + 1;
                }
            }
            std::fclose(in);
        }
    f.names = std::move(names);
    f.dropped.clear();
    for (std::size_t i = 0; i < f.names.size(); ++i) f.dropped.push_back(std::make_unique<std::atomic<unsigned long long>>(0));
    f.any.store(!f.names.empty(), std::memory_order_relaxed);
    std::string list;
    for (const auto& n : f.names) list += (list.empty() ? "" : ", ") + n;
    std::fprintf(stderr, "[rt] d3d12: PROJECTL6_MESH_SKIP_FILE: %s %s: %zu names%s%s\n", exists ? "read" : "no file",
                 path.string().c_str(), f.names.size(), list.empty() ? "" : ": ", list.c_str());
    return !f.names.empty();
}
// True when the pipeline's info names one of the file's name parts (the draw is then dropped).
inline bool mesh_skip_file_drops(const std::string& info) {
    MeshSkipFile& f = mesh_skip_file();
    std::lock_guard lock(f.mutex);
    for (std::size_t i = 0; i < f.names.size(); ++i) {
        if (info.find(f.names[i]) == std::string::npos) continue;
        const unsigned long long n = f.dropped[i]->fetch_add(1, std::memory_order_relaxed) + 1;
        if ((n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_MESH_SKIP_FILE: %llu draws of *%s* dropped (%s)\n", n,
                         f.names[i].c_str(), info.c_str());
        return true;
    }
    return false;
}

}  // namespace frame_dump
}  // namespace rt::d3d12
