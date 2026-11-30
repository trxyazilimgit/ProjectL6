// Native BCPack decoder: entry points and history loading (port of tools/bcpack.py `decode_lanes`,
// `decode_with_info` and tools/bcpack_tables_bptc.py `load_bc6h` / `load_bc7`). See bcpack.h.

#include "../../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include "bcpack.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <fstream>
#include <sstream>

#include "bcpack_internal.h"
#include "../../d3d12/pso/shader_library.h"  // pl6::Json / JsonReader

namespace pl6::bcpack {
namespace {

using detail::Failure;
using detail::Lanes;

const char* codec_name(unsigned codec) {
    switch (codec) {
        case 1: return "BC1";
        case 3: return "BC3";
        case 4: return "BC4";
        case 5: return "BC5";
        case 6: return "BC6H";
        case 7: return "BC7";
        default: return nullptr;
    }
}

std::size_t block_bytes(unsigned codec) { return codec == 1 || codec == 4 ? 8 : 16; }

constexpr std::size_t kElementBytes = 8;  // bytes represented by one lane symbol tuple

Result failure(const Failure& f) {
    Result r;
    r.status = f.status;
    r.message = std::string(status_name(f.status)) + ": " + f.message;
    return r;
}

// decode_lanes: the entropy layer and the trailing-data check.
std::size_t lanes_of(const std::uint8_t* raw, std::size_t raw_size, unsigned codec, std::size_t out_size,
                     Lanes& lanes) {
    if (!codec_name(codec)) detail::raise_error("unsupported BCPack codec id: " + std::to_string(codec));
    if (out_size % block_bytes(codec) != 0)
        detail::raise_error("decoded size " + std::to_string(out_size) + " is not a whole number of " +
                            codec_name(codec) + " blocks");
    const std::size_t nsym = out_size / kElementBytes;
    const std::size_t used = detail::decode_lanes_raw(raw, raw_size, tables::kLaneWidths[codec],
                                                      tables::kLaneCount[codec], nsym, lanes);
    for (std::size_t i = used; i < raw_size; ++i)
        if (raw[i]) detail::raise_error("non-zero data left over after the last lane finished");
    for (const auto& lane : lanes)
        if (lane.size() != nsym) detail::raise_error("a lane ended with the wrong number of symbols");
    return used;
}

// ---- history files -------------------------------------------------------------------------------------------

std::filesystem::path from_utf8(const std::string& s) {
    return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}
std::string to_utf8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(reinterpret_cast<const char*>(u.data()), u.size());
}

struct LoadError {
    std::string message;
};
[[noreturn]] void bad(std::string message) { throw LoadError{std::move(message)}; }

bool read_text(const std::filesystem::path& path, std::string& text) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    text = ss.str();
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF && static_cast<unsigned char>(text[1]) == 0xBB &&
        static_cast<unsigned char>(text[2]) == 0xBF)
        text.erase(0, 3);  // utf-8-sig
    return true;
}

Json parse_file(const std::filesystem::path& path) {
    std::string text;
    if (!read_text(path, text)) bad(to_utf8(path) + ": cannot be read");
    Json root;
    if (!JsonReader(text).parse(root)) bad(to_utf8(path) + ": not valid JSON");
    if (root.kind != Json::Kind::object) bad(to_utf8(path) + ": expected a JSON object");
    return root;
}

// _read_history_section for one document: data[codec_key], else data itself when it has `marker`.
const Json* section(const Json& data, const char* codec_key, const char* marker) {
    if (const Json* s = data.find(codec_key)) return s;
    return data.find(marker) ? &data : nullptr;
}

long long as_int(const Json& v) {
    if (v.kind != Json::Kind::number) bad("history value is not a number");
    return static_cast<long long>(v.number);
}

// _iter_entries: a 256-element list or an index-keyed object.
template <typename Fn>
void each_entry(const Json* obj, Fn&& fn) {
    if (!obj || obj->kind == Json::Kind::null) return;
    if (obj->kind == Json::Kind::array) {
        if (obj->array.size() != 256) bad("expected 256 entries, got " + std::to_string(obj->array.size()));
        for (int i = 0; i < 256; ++i) fn(i, obj->array[i]);
    } else if (obj->kind == Json::Kind::object) {
        for (const auto& [key, value] : obj->object) {
            const int i = std::stoi(key);
            if (i < 0 || i > 255) bad("history entry index " + std::to_string(i) + " outside 0..255");
            fn(i, value);
        }
    } else {
        bad("history table must be a 256-element list or index-keyed dict");
    }
}

void flatten(const Json& v, std::vector<long long>& out) {
    if (v.kind == Json::Kind::array) {
        for (const Json& item : v.array) flatten(item, out);
    } else {
        out.push_back(as_int(v));
    }
}

// _flatten_bc7_entry
void bc7_entry(const Json& v, std::int32_t* dst, std::size_t n) {
    std::vector<long long> flat;
    flatten(v, flat);
    if (flat.size() != n)
        bad("expected " + std::to_string(n) + " integers in BC7 history entry, got " + std::to_string(flat.size()));
    for (std::size_t k = 0; k < n; ++k) dst[k] = static_cast<std::int32_t>(flat[k]);
}

void load_bc7(const Json& sec, History& h) {
    each_entry(sec.find("historyEndpoints"), [&](int i, const Json& v) { bc7_entry(v, h.bc7_endpoints[i], 24); });
    each_entry(sec.find("historyEndpointBits"), [&](int i, const Json& v) { bc7_entry(v, h.bc7_endpoint_bits[i], 24); });
    each_entry(sec.find("historyEndpointConfirmedBits"),
               [&](int i, const Json& v) { bc7_entry(v, h.bc7_endpoint_confirmed_bits[i], 24); });
    each_entry(sec.find("historyIndices"), [&](int i, const Json& v) { bc7_entry(v, h.bc7_indices[i], 32); });
    each_entry(sec.find("historyIndexBits"), [&](int i, const Json& v) { bc7_entry(v, h.bc7_index_bits[i], 32); });
    each_entry(sec.find("historyIndexConfirmedBits"),
               [&](int i, const Json& v) { bc7_entry(v, h.bc7_index_confirmed_bits[i], 32); });
    // Mid-range fill for endpoints known to 0 < d < 8 leading bits; readers taking <= d bits shift the low bits away.
    for (int i = 0; i < 256; ++i)
        for (int k = 0; k < 24; ++k) {
            const int d = h.bc7_endpoint_bits[i][k];
            if (d > 0 && d < 8) {
                const std::int32_t v = h.bc7_endpoints[i][k];
                h.bc7_endpoints[i][k] = ((v >> (8 - d)) << (8 - d)) | (1 << (7 - d));
            }
        }
    if (const Json* lr = sec.find("historyEndpointLastResort"); lr && lr->kind == Json::Kind::array) {
        for (const Json& item : lr->array) {
            if (item.kind != Json::Kind::array) bad("historyEndpointLastResort entries must have 2 or 4 integers");
            if (item.array.size() == 4) {
                const int k = static_cast<int>(as_int(item.array[0])), sub = static_cast<int>(as_int(item.array[1]));
                const int e = static_cast<int>(as_int(item.array[2])), c = static_cast<int>(as_int(item.array[3]));
                h.bc7_last_resort.insert({k, sub * 8 + e * 4 + c});
            } else if (item.array.size() == 2) {
                h.bc7_last_resort.insert({static_cast<int>(as_int(item.array[0])), static_cast<int>(as_int(item.array[1]))});
            } else {
                bad("historyEndpointLastResort entries must have 2 or 4 integers");
            }
        }
    }
    h.has_bc7 = true;
}

void bc6h_rows(const Json& v, std::int32_t (*dst)[4], const char* what, int i) {
    if (v.kind != Json::Kind::array || v.array.size() != 3) bad(std::string("BC6H ") + what + "[" + std::to_string(i) + "] must be 3x4 integers");
    for (int c = 0; c < 3; ++c) {
        const Json& ch = v.array[c];
        if (ch.kind != Json::Kind::array || ch.array.size() != 4)
            bad(std::string("BC6H ") + what + "[" + std::to_string(i) + "] must be 3x4 integers");
        for (int k = 0; k < 4; ++k) dst[c][k] = static_cast<std::int32_t>(as_int(ch.array[k]));
    }
}

void bc6h_pixels(const Json& v, std::int32_t* dst, const char* what, int i) {
    if (v.kind != Json::Kind::array || v.array.size() != 16)
        bad(std::string("BC6H ") + what + "[" + std::to_string(i) + "] must have 16 integers");
    for (int p = 0; p < 16; ++p) dst[p] = static_cast<std::int32_t>(as_int(v.array[p]));
}

void load_bc6h(const Json& sec, History& h) {
    each_entry(sec.find("endpointHistory"), [&](int i, const Json& v) { bc6h_rows(v, h.bc6h_endpoints[i], "endpointHistory", i); });
    each_entry(sec.find("indexHistory"), [&](int i, const Json& v) { bc6h_pixels(v, h.bc6h_indices[i], "indexHistory", i); });
    each_entry(sec.find("endpointClass"), [&](int i, const Json& v) { h.bc6h_endpoint_class[i] = static_cast<std::int32_t>(as_int(v)); });
    each_entry(sec.find("indexClass"), [&](int i, const Json& v) { h.bc6h_index_class[i] = static_cast<std::int32_t>(as_int(v)); });
    static constexpr int widths[4] = {16, 10, 6, 6};
    // Without depth tables a class-3 (confirmed) entry keeps full precision.
    for (int i = 0; i < 256; ++i) {
        for (int c = 0; c < 3; ++c)
            for (int k = 0; k < 4; ++k) h.bc6h_endpoint_confirmed_bits[i][c][k] = h.bc6h_endpoint_class[i] == 3 ? widths[k] : 0;
        for (int p = 0; p < 16; ++p) h.bc6h_index_confirmed_bits[i][p] = h.bc6h_index_class[i] == 3 ? 4 : 0;
    }
    // In an explicit (possibly sparse) depth table, omitted rows confirm no bits.
    if (const Json* t = sec.find("endpointConfirmedBits")) {
        std::memset(h.bc6h_endpoint_confirmed_bits, 0, sizeof h.bc6h_endpoint_confirmed_bits);
        each_entry(t, [&](int i, const Json& v) {
            bc6h_rows(v, h.bc6h_endpoint_confirmed_bits[i], "endpointConfirmedBits", i);
            for (int c = 0; c < 3; ++c)
                for (int k = 0; k < 4; ++k)
                    if (h.bc6h_endpoint_confirmed_bits[i][c][k] < 0 || h.bc6h_endpoint_confirmed_bits[i][c][k] > widths[k])
                        bad("BC6H endpointConfirmedBits[" + std::to_string(i) + "] bit depth out of bounds");
        });
    }
    if (const Json* t = sec.find("indexConfirmedBits")) {
        std::memset(h.bc6h_index_confirmed_bits, 0, sizeof h.bc6h_index_confirmed_bits);
        each_entry(t, [&](int i, const Json& v) {
            bc6h_pixels(v, h.bc6h_index_confirmed_bits[i], "indexConfirmedBits", i);
            for (int p = 0; p < 16; ++p)
                if (h.bc6h_index_confirmed_bits[i][p] < 0 || h.bc6h_index_confirmed_bits[i][p] > 4)
                    bad("BC6H indexConfirmedBits[" + std::to_string(i) + "] bit depth out of bounds");
        });
    }
    h.has_bc6h = true;
}

}  // namespace

const char* status_name(Status status) {
    switch (status) {
        case Status::ok: return "ok";
        case Status::error: return "BcpackError";
        case Status::provisional: return "BcpackProvisionalError";
        case Status::unsupported: return "BcpackUnsupportedCodec";
    }
    return "?";
}

std::shared_ptr<const History> load_history(const std::string& path_utf8, std::string& error) {
    auto h = std::make_shared<History>();
    try {
        const std::filesystem::path path = from_utf8(path_utf8);
        std::error_code ec;
        h->source = path_utf8;
        if (std::filesystem::is_directory(path, ec)) {
            for (const char* codec : {"bc7", "bc6h"}) {
                const std::filesystem::path file = path / (std::string(codec) + ".json");
                if (!std::filesystem::is_regular_file(file, ec)) continue;
                const Json data = parse_file(file);
                const bool bc7 = codec[2] == '7';
                if (const Json* sec = section(data, codec, bc7 ? "historyEndpoints" : "endpointHistory"))
                    bc7 ? load_bc7(*sec, *h) : load_bc6h(*sec, *h);
            }
        } else {
            const Json data = parse_file(path);
            if (const Json* sec = section(data, "bc7", "historyEndpoints")) load_bc7(*sec, *h);
            if (const Json* sec = section(data, "bc6h", "endpointHistory")) load_bc6h(*sec, *h);
        }
    } catch (const LoadError& e) {
        error = e.message;
        return nullptr;
    } catch (const std::exception& e) {
        error = e.what();
        return nullptr;
    }
    return h;
}

namespace {

std::string env_utf8(const char* name) {
#ifdef _WIN32
    wchar_t wname[64] = {};
    for (std::size_t i = 0; name[i] && i + 1 < std::size(wname); ++i) wname[i] = static_cast<wchar_t>(name[i]);
    wchar_t* value = nullptr;
    std::size_t len = 0;
    std::string out;
    if (pl6_env::wdupenv_s(&value, &len, wname) == 0 && value) out = to_utf8(std::filesystem::path(value));
    std::free(value);
    return out;
#else
    const char* v = pl6_env::getenv(name);
    return v ? v : "";
#endif
}

}  // namespace

std::string find_history_path() {
    std::error_code ec;
    if (const std::string chosen = env_utf8("PROJECTL6_BCPACK_HISTORY"); !chosen.empty())
        return std::filesystem::exists(from_utf8(chosen), ec) ? chosen : std::string();
#ifdef _WIN32
    const std::string home = env_utf8("USERPROFILE");
#else
    const std::string home = env_utf8("HOME");
#endif
    if (home.empty()) return {};
    const std::filesystem::path base = from_utf8(home) / "Documents" / "ProjectL6";
    for (const std::filesystem::path& candidate : {base / "bcpack_history", base / "work" / "bcpack_history"})
        if (std::filesystem::is_directory(candidate, ec) && !std::filesystem::is_empty(candidate, ec))
            return to_utf8(candidate);
    return {};
}

Options service_options(const History* history) {
    Options o;
    o.allow_provisional = true;
    o.best_effort_fraction = env_utf8("PROJECTL6_BCPACK_BEST_EFFORT") == "0" ? -1.0 : 0.5;
    o.history = history;
    return o;
}

Result decode_lanes(const std::uint8_t* raw, std::size_t raw_size, unsigned codec, std::size_t out_size,
                    std::vector<std::vector<std::uint16_t>>& lanes, std::size_t& used) {
    try {
        used = lanes_of(raw, raw_size, codec, out_size, lanes);
    } catch (const Failure& f) {
        return failure(f);
    }
    return {};
}

Result decode(const std::uint8_t* raw, std::size_t raw_size, unsigned codec, std::size_t out_size,
              const Options& options, std::vector<std::uint8_t>& out) {
    using Rebuild = std::vector<std::uint8_t> (*)(const Lanes&, std::size_t, const detail::Context&);
    Rebuild rebuild = nullptr;
    switch (codec) {
        case 1: rebuild = detail::bc1_blocks; break;
        case 3: rebuild = detail::bc3_blocks; break;
        case 4: rebuild = detail::bc4_blocks; break;
        case 5: rebuild = detail::bc5_blocks; break;
        case 6: rebuild = detail::bc6h_blocks; break;
        case 7: rebuild = detail::bc7_blocks; break;
        default: break;
    }
    Result result;
    try {
        if (!rebuild) {
            const char* name = codec_name(codec);
            detail::raise(Status::unsupported, "BCPack block rebuilder for codec " + std::to_string(codec) + " (" +
                                                   (name ? name : std::to_string(codec)) + ") is not implemented yet");
        }
        Lanes lanes;
        lanes_of(raw, raw_size, codec, out_size, lanes);
        detail::Context ctx;
        ctx.provisional = options.allow_provisional ? &result.provisional : nullptr;
        ctx.best_effort_fraction = options.best_effort_fraction;
        ctx.history = options.history;
        out = rebuild(lanes, out_size / block_bytes(codec), ctx);
    } catch (const Failure& f) {
        return failure(f);
    }
    return result;
}

}  // namespace pl6::bcpack
