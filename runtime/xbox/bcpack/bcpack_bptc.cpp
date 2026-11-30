// BCPack block rebuilders for BC6H and BC7 (port of tools/bcpack.py `_bc6h_blocks`, `_bc7_check`, `_bc7_rebuild`,
// `_bc7_blocks`). Both codecs predict endpoints and indices separately: an index predictor `di` blocks back and an
// endpoint predictor `de = di + delta` blocks back (0 = a neutral predictor; before the chunk's first block, one of
// the 256 calibrated history entries). The output is the standard D3D11/Khronos BC6H and BC7 block layout.

#include <cstring>
#include <map>
#include <string>
#include <string_view>

#include "bcpack_internal.h"

namespace pl6::bcpack::detail {
namespace {

const History& empty_history() {
    static const History* h = new History();  // all depths 0: every built-in entry unknown
    return *h;
}

std::string join(const std::vector<std::string>& items, std::size_t limit) {
    std::string s;
    for (std::size_t i = 0; i < items.size() && i < limit; ++i) {
        if (i) s += ", ";
        s += items[i];
    }
    return s;
}

// ---- BC6H ----------------------------------------------------------------------------------------------------

// Mode index (1..14, mode = lane15[2 * i] + 1) -> D3D11/Khronos mode bits.
constexpr int kBc6hCode[15] = {0, 0x00, 0x01, 0x02, 0x06, 0x0A, 0x0E, 0x12, 0x16, 0x1A, 0x1E, 0x03, 0x07, 0x0B, 0x0F};

struct Bc6hInfo {
    int code;
    int transformed;
    int base_bits;
    int delta_bits[3];
    int regions;
    const char* layout;  // standard header bit layout, LSB first after the 2- or 5-bit mode
};

constexpr Bc6hInfo kBc6hInfo[] = {
    {0x00, 1, 10, {5, 5, 5}, 2, "gy4 by4 bz4 rw10 gw10 bw10 rx5 gz4 gy4_ gx5 bz0 gz4_ bx5 bz1 by4_ ry5 bz2 rz5 bz3 d"},
    {0x01, 1, 7, {6, 6, 6}, 2,
     "gy5 gz4 gz5 rw7 bz0 bz1 by4 gw7 by5 bz2 gy4 bw7 bz3 bz5 bz4 rx6 gy4_ gx6 gz4_ bx6 by4_ ry6 rz6 d"},
    {0x02, 1, 11, {5, 4, 4}, 2, "rw10 gw10 bw10 rx5 rw:10 gy4_ gx4 gw:10 bz0 gz4_ bx4 bw:10 bz1 by4_ ry5 bz2 rz5 bz3 d"},
    {0x06, 1, 11, {4, 5, 4}, 2,
     "rw10 gw10 bw10 rx4 rw:10 gz4 gy4_ gx5 gw:10 gz4_ bx4 bw:10 bz1 by4_ ry4 bz0 bz2 rz4 gy4 bz3 d"},
    {0x0A, 1, 11, {4, 4, 5}, 2,
     "rw10 gw10 bw10 rx4 rw:10 by4 gy4_ gx4 gw:10 bz0 gz4_ bx5 bw:10 by4_ ry4 bz1 bz2 rz4 bz4 bz3 d"},
    {0x0E, 1, 9, {5, 5, 5}, 2, "rw9 by4 gw9 gy4 bw9 bz4 rx5 gz4 gy4_ gx5 bz0 gz4_ bx5 bz1 by4_ ry5 bz2 rz5 bz3 d"},
    {0x12, 1, 8, {6, 5, 5}, 2, "rw8 gz4 by4 gw8 bz2 gy4 bw8 bz3 bz4 rx6 gy4_ gx5 bz0 gz4_ bx5 bz1 by4_ ry6 rz6 d"},
    {0x16, 1, 8, {5, 6, 5}, 2,
     "rw8 bz0 by4 gw8 gy5 gy4 bw8 gz5 bz4 rx5 gz4 gy4_ gx6 gz4_ bx5 bz1 by4_ ry5 bz2 rz5 bz3 d"},
    {0x1A, 1, 8, {5, 5, 6}, 2,
     "rw8 bz1 by4 gw8 by5 gy4 bw8 bz5 bz4 rx5 gz4 gy4_ gx5 bz0 gz4_ bx6 by4_ ry5 bz2 rz5 bz3 d"},
    {0x1E, 0, 6, {6, 6, 6}, 2,
     "rw6 gz4 bz0 bz1 by4 gw6 gy5 by5 bz2 gy4 bw6 gz5 bz3 bz5 bz4 rx6 gy4_ gx6 gz4_ bx6 by4_ ry6 rz6 d"},
    {0x03, 0, 10, {10, 10, 10}, 1, "rw10 gw10 bw10 rx10 gx10 bx10"},
    {0x07, 1, 11, {9, 9, 9}, 1, "rw10 gw10 bw10 rx9 rw:10 gx9 gw:10 bx9 bw:10"},
    {0x0B, 1, 12, {8, 8, 8}, 1, "rw10 gw10 bw10 rx8 rw:11-10 gx8 gw:11-10 bx8 bw:11-10"},
    {0x0F, 1, 16, {4, 4, 4}, 1, "rw10 gw10 bw10 rx4 rw:15-10 gx4 gw:15-10 bx4 bw:15-10"},
};

// One header bit: bit `bit` of endpoint field (channel c, slot q), or of the partition (c = -1), at stream `pos`.
struct PlanItem {
    int c, q, bit, pos;
};
struct Bc6hPlan {
    const Bc6hInfo* info = nullptr;
    std::vector<PlanItem> items;
    int header_bits = 0;
};

// _bc6h_plan: expands a layout string into header bits.
Bc6hPlan make_plan(const Bc6hInfo& info) {
    Bc6hPlan plan;
    plan.info = &info;
    int pos = info.code < 2 ? 2 : 5;
    const auto field = [](std::string_view name, int& c, int& q) {
        c = name[0] == 'r' ? 0 : name[0] == 'g' ? 1 : 2;
        q = name[1] == 'w' ? 0 : name[1] == 'x' ? 1 : name[1] == 'y' ? 2 : 3;
    };
    std::string_view rest = info.layout;
    while (!rest.empty()) {
        const std::size_t space = rest.find(' ');
        const std::string_view token = rest.substr(0, space);
        rest = space == std::string_view::npos ? std::string_view() : rest.substr(space + 1);
        int c = 0, q = 0;
        if (token == "d") {
            for (int b = 0; b < 5; ++b) plan.items.push_back({-1, -1, b, pos + b});
            pos += 5;
        } else if (const std::size_t colon = token.find(':'); colon != std::string_view::npos) {
            field(token.substr(0, colon), c, q);
            const std::string span(token.substr(colon + 1));
            int hi = 0, lo = 0;
            if (const std::size_t dash = span.find('-'); dash != std::string::npos) {
                hi = std::stoi(span.substr(0, dash));
                lo = std::stoi(span.substr(dash + 1));
            } else {
                hi = lo = std::stoi(span);
            }
            for (int b = hi; b >= lo; --b) plan.items.push_back({c, q, b, pos++});
        } else if (token.back() == '_') {
            field(token.substr(0, 2), c, q);
            const int n = std::stoi(std::string(token.substr(2, token.size() - 3)));
            for (int b = 0; b < n; ++b) plan.items.push_back({c, q, b, pos + b});
            pos += n;
        } else {
            const std::string_view name = token.substr(0, 2);
            field(name, c, q);
            const int n = std::stoi(std::string(token.substr(2)));
            if (name[1] == 'w' || name[1] == 'x' || name == "ry" || name == "rz") {
                for (int b = 0; b < n; ++b) plan.items.push_back({c, q, b, pos + b});
                pos += n;
            } else {
                plan.items.push_back({c, q, n, pos++});
            }
        }
    }
    plan.header_bits = pos;
    return plan;
}

const Bc6hPlan& bc6h_plan(int code) {
    struct Plans {
        Bc6hPlan by_code[32];
        Plans() {
            for (const Bc6hInfo& info : kBc6hInfo) by_code[info.code] = make_plan(info);
        }
    };
    static const Plans plans;
    return plans.by_code[code];
}

// _bc6h_stream_w: BCPack's base endpoint `w` in the D3D11/Khronos bit order.
int bc6h_stream_w(int mode, int w) {
    if (mode == 13) return (w & 0x3FF) | (((w >> 10) & 1) << 11) | (((w >> 11) & 1) << 10);
    if (mode == 14) {
        int out = w & 0x3FF;
        for (int b = 10; b < 16; ++b) out |= ((w >> b) & 1) << (25 - b);
        return out;
    }
    return w;
}

// Insertion-ordered counts per history root (Python's dict `ends` / `idxs`).
struct RootCounts {
    std::vector<int> order;
    int count[256] = {};
    void add(int r) {
        if (count[r]++ == 0) order.push_back(r);
    }
};

}  // namespace

std::vector<std::uint8_t> bc6h_blocks(const Lanes& lanes, std::size_t nblocks, const Context& ctx) {
    if (lanes[0].size() != 2 * nblocks) raise_error("BC6H lane length does not match the block count");
    const History& H = ctx.history && ctx.history->has_bc6h ? *ctx.history : empty_history();
    const char* hint = ctx.history ? "" : " (pass --history <path>)";
    std::vector<std::uint8_t> out(nblocks * 16);
    using Endpoints = std::array<std::array<int, 4>, 3>;
    std::vector<Endpoints> st_e(nblocks);
    std::vector<std::array<int, 16>> st_i(nblocks);
    std::vector<int> eroot(nblocks, -1), iroot(nblocks, -1);
    RootCounts ends, idxs;
    std::set<int> weak_e, weak_i;
    std::size_t violations = 0;
    const auto &l0 = lanes[0], &l1 = lanes[1], &l15 = lanes[15];
    static const Endpoints none_e = {{{0x8000, 0x200, 0x20, 0x20}, {0x8000, 0x200, 0x20, 0x20}, {0x8000, 0x200, 0x20, 0x20}}};
    static const std::array<int, 16> none_i = {8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8};

    for (std::size_t i = 0; i < nblocks; ++i) {
        const std::size_t a = 2 * i, b = 2 * i + 1;
        const int m_sym = l15[a];
        if (m_sym > 13)
            raise_error("BC6H block " + std::to_string(i) + " mode symbol " + std::to_string(m_sym) +
                        " outside 0..13");
        const int mode = m_sym + 1;
        const int code = kBc6hCode[mode];
        const Bc6hPlan& plan = bc6h_plan(code);
        const Bc6hInfo& info = *plan.info;
        const int base = info.base_bits, reg = info.regions;
        const int part = l15[b] < 31 ? l15[b] : 31;
        const int ii = static_cast<int>(i);

        const int di = inter8(l1[a], l1[b]);
        const int de = (di + unzig(inter8(l0[a], l0[b]))) & 255;
        Endpoints eref;
        if (de == 0) {
            eref = none_e;
        } else if (ii >= de) {
            eref = st_e[i - de];
            eroot[i] = eroot[i - de];
        } else {
            const int entry = 256 + ii - de;
            for (int c = 0; c < 3; ++c)
                for (int k = 0; k < 4; ++k) eref[c][k] = H.bc6h_endpoints[entry][c][k];
            eroot[i] = entry;
            // Only direct initial-history reads consume the calibrated bits. Later blocks read the reconstructed
            // state, whose truncation and zero padding are determined by this block's mode and deltas.
            for (int c = 0; c < 3; ++c) {
                const int dc = info.delta_bits[c];
                const int need[4] = {base, dc, reg == 2 ? dc : 0, reg == 2 ? dc : 0};
                for (int k = 0; k < 4; ++k)
                    if (H.bc6h_endpoint_confirmed_bits[entry][c][k] < need[k]) weak_e.insert(entry);
            }
        }
        if (eroot[i] >= 0) ends.add(eroot[i]);

        std::array<int, 16> iref;
        if (di == 0) {
            iref = none_i;
        } else if (ii >= di) {
            iref = st_i[i - di];
            iroot[i] = iroot[i - di];
        } else {
            const int entry = 256 + ii - di;
            for (int p = 0; p < 16; ++p) iref[p] = H.bc6h_indices[entry][p];
            iroot[i] = entry;
            for (int p = 0; p < 16; ++p)
                if (H.bc6h_index_confirmed_bits[entry][p] < (reg == 2 ? 3 : 4)) weak_i.insert(entry);
        }
        if (iroot[i] >= 0) idxs.add(iroot[i]);

        const int mw = (1 << base) - 1;
        const int w_shift = 16 - base;
        int f_block[3][4] = {};
        Endpoints st_block{};
        for (int c = 0; c < 3; ++c) {
            const int dc = info.delta_bits[c];
            const int mD = (1 << dc) - 1;
            const int sh = dc < 6 ? 6 - dc : 0;
            const int dz0 = unzig(inter(lanes[2 + c][a], lanes[2 + c][b], 8));
            const int dz1 = unzig(inter(lanes[5 + c][a], lanes[5 + c][b], 5));
            const int dz2 = unzig(lanes[8 + c][a]);
            const int dz3 = unzig(lanes[8 + c][b]);
            const int r0 = eref[c][0], r1 = eref[c][1], r2 = eref[c][2], r3 = eref[c][3];
            const int w = ((r0 >> w_shift) + dz0) & mw;
            const int x = ((r1 >> (10 - dc)) + dz1) & mD;
            const int y = ((r2 >> sh) + dz2) & mD;
            const int z = ((r3 >> sh) + dz3) & mD;
            const int x10 = x << (10 - dc);
            if (reg == 2) {
                st_block[c] = {w << w_shift, x10, y << sh, z << sh};
                f_block[c][0] = bc6h_stream_w(mode, w), f_block[c][1] = x, f_block[c][2] = y, f_block[c][3] = z;
            } else {
                const int v = (w & mD) ^ (info.transformed == 1 ? (1 << (dc - 1)) : 0);
                const int low_y = dc >= 6 ? (v >> (dc - 6)) : (v << sh);
                st_block[c] = {w << w_shift, x10, low_y, x10 >> 4};
                f_block[c][0] = bc6h_stream_w(mode, w), f_block[c][1] = x, f_block[c][2] = 0, f_block[c][3] = 0;
            }
        }
        st_e[i] = st_block;

        const int ibits = reg == 2 ? 3 : 4;
        const int imask = (1 << ibits) - 1;
        const int ishift = 4 - ibits;
        int ix_block[16] = {};
        std::array<int, 16> si_block{};
        for (int yy = 0; yy < 4; ++yy) {
            const int sa = lanes[11 + yy][a], sb = lanes[11 + yy][b];
            int dv[4];
            if (yy < 3) dv[0] = deint(1, sa), dv[1] = deint(0, sa), dv[2] = deint(1, sb), dv[3] = deint(0, sb);
            else dv[0] = deint(0, sa), dv[1] = deint(1, sa), dv[2] = deint(0, sb), dv[3] = deint(1, sb);
            for (int off = 0; off < 4; ++off) {
                const int p = yy * 4 + off;
                const int ix = ((iref[p] >> ishift) + unzig(dv[off])) & imask;
                ix_block[p] = ix;
                si_block[p] = ix << ishift;
            }
        }
        st_i[i] = si_block;

        const int second = reg == 2 ? tables::kAnchor2[part] : -1;
        if (ix_block[0] & (reg == 2 ? 4 : 8)) ++violations;
        if (reg == 2 && (ix_block[second] & 4)) ++violations;

        BlockBits acc;
        acc.put(static_cast<std::uint64_t>(code), 5, 0);
        for (const PlanItem& it : plan.items) {
            if (it.c < 0) {
                if ((part >> it.bit) & 1) acc.set(it.pos);
            } else if ((f_block[it.c][it.q] >> it.bit) & 1) {
                acc.set(it.pos);
            }
        }
        int at = plan.header_bits;
        for (int p = 0; p < 16; ++p) {
            const int nb = (p == 0 || p == second) ? ibits - 1 : ibits;
            acc.put(static_cast<std::uint64_t>(ix_block[p] & ((1 << nb) - 1)), nb, at);
            at += nb;
        }
        std::memcpy(&out[16 * i], acc.bytes, 16);
    }

    if (!ctx.provisional) {
        std::vector<int> unconf_e, unconf_i;
        for (const int k : ends.order)
            if (H.bc6h_endpoint_class[k] != 3 || weak_e.count(k)) unconf_e.push_back(k);
        for (const int k : idxs.order)
            if (H.bc6h_index_class[k] != 3 || weak_i.count(k)) unconf_i.push_back(k);
        if (!unconf_e.empty() || !unconf_i.empty()) {
            const bool endpoint = !unconf_e.empty();
            const int k = endpoint ? unconf_e[0] : unconf_i[0];
            const int cls = endpoint ? H.bc6h_endpoint_class[k] : H.bc6h_index_class[k];
            raise_provisional(std::string("BC6H chunk references ") + (cls == 0 ? "unknown" : "unconfirmed") +
                              " built-in " + (endpoint ? "endpoint" : "index") + " history entry " +
                              std::to_string(k) + hint);
        }
        if (violations)
            raise_error("BC6H chunk has " + std::to_string(violations) + " anchor pixel(s) with an inconsistent index");
        return out;
    }

    std::set<int> unknown_e, unknown_i;
    std::set<std::string> missing_set;  // sorted as strings, as Python's sorted() of the labels
    for (const int k : ends.order)
        if (H.bc6h_endpoint_class[k] == 0) unknown_e.insert(k), missing_set.insert("endpoint " + std::to_string(k));
    for (const int k : idxs.order)
        if (H.bc6h_index_class[k] == 0) unknown_i.insert(k), missing_set.insert("index " + std::to_string(k));
    const std::vector<std::string> missing(missing_set.begin(), missing_set.end());
    const std::size_t lost = unknown_blocks(eroot, iroot, unknown_e, unknown_i);
    const std::size_t limit = loose_limit(ctx, nblocks);
    if (lost > limit)
        raise_provisional("BC6H chunk has " + std::to_string(lost) + "/" + std::to_string(nblocks) +
                          " blocks from unknown built-in history entries (" + join(missing, 6) +
                          (missing.size() > 6 ? ", ..." : "") + ")" + hint);
    if (violations > limit)
        raise_provisional("BC6H chunk has " + std::to_string(violations) + " anchor pixels with an inconsistent index");
    auto& prov = *ctx.provisional;
    if (!missing.empty()) prov.insert("BC6H unknown history " + join(missing, missing.size()) + " (" +
                                      std::to_string(lost) + " blocks)");
    if (violations) prov.insert("BC6H anchor index inconsistent in " + std::to_string(violations) + " pixels");
    for (const int k : weak_e)
        if (H.bc6h_endpoint_class[k] == 3) prov.insert("BC6H endpoint history " + std::to_string(k) + " (unconfirmed bits)");
    for (const int k : weak_i)
        if (H.bc6h_index_class[k] == 3) prov.insert("BC6H index history " + std::to_string(k) + " (unconfirmed bits)");
    for (int kind = 0; kind < 2; ++kind) {
        const RootCounts& entries = kind == 0 ? ends : idxs;
        const std::int32_t* cls = kind == 0 ? H.bc6h_endpoint_class : H.bc6h_index_class;
        const char* name = kind == 0 ? "endpoint" : "index";
        std::set<int> fitted, rough;
        for (const int k : entries.order) {
            if (cls[k] == 1) fitted.insert(k);
            if (cls[k] == 2) rough.insert(k);
        }
        const auto list = [](const std::set<int>& s) {
            std::string out;
            for (const int k : s) out += (out.empty() ? "" : ", ") + std::to_string(k);
            return out;
        };
        if (!fitted.empty()) prov.insert(std::string("BC6H ") + name + " history " + list(fitted));
        if (!rough.empty()) prov.insert(std::string("BC6H ") + name + " history " + list(rough) + " (last-resort)");
    }
    return out;
}

// ---- BC7 -----------------------------------------------------------------------------------------------------

namespace {

constexpr int kNs[8] = {3, 2, 3, 2, 1, 1, 1, 2};  // subsets
constexpr int kCb[8] = {4, 6, 5, 7, 5, 7, 7, 5};  // colour bits
constexpr int kAb[8] = {0, 0, 0, 0, 6, 8, 7, 5};  // alpha bits
constexpr int kPk[8] = {1, 2, 0, 1, 0, 0, 1, 1};  // 0 = none, 1 = per-endpoint p-bit, 2 = shared per subset
constexpr int kIb[8] = {3, 3, 2, 2, 3, 2, 4, 2};  // index bits of the primary index set (lanes 11..14)
constexpr int kPb[8] = {4, 6, 6, 6, 0, 0, 0, 6};  // partition field bits
constexpr int kLane[3][4] = {{2, 3, 4, 5}, {6, 7, 8, 9}, {10, 5, 9, -1}};
constexpr int kStatusAnchor = 8;
constexpr int kStatusPbit = 16;
constexpr int kStatusSignature = 32;
constexpr int kMinDepth = 4;

int rank_of(int a, int b) { return (a < 32 && b < 16) ? tables::kBc7RankOf[a * 16 + b] : -1; }

bool inferred(int rank) {
    for (const int r : tables::kBc7Inferred)
        if (r == rank) return true;
    return false;
}

// _bc7_field_bits: leading bits read from a stored endpoint byte for channels (R, G, B, A).
void field_bits(int mode, int rot, int out[4]) {
    int w[4] = {kCb[mode], kCb[mode], kCb[mode], kAb[mode]};
    if (rot) w[rot - 1] = kAb[mode], w[3] = kCb[mode];
    for (int c = 0; c < 4; ++c) out[c] = w[c] ? w[c] + ((kPk[mode] && c == 0) ? 1 : 0) : 0;
}

// A history reference that needs a deeper table than is known: (kind, entry), kind 0 = endpoint, 1 = index.
using Unknown = std::vector<std::pair<int, int>>;

// _bc7_check: validates signatures and built-in history coverage.
Unknown bc7_check(const Lanes& lanes, std::size_t nblocks, const History& H, const Context& ctx) {
    const auto &l0 = lanes[0], &l1 = lanes[1], &l15 = lanes[15];
    bool seen[512] = {};
    std::set<int> ranks;
    for (std::size_t i = 0; i < nblocks; ++i) {
        const int a = l15[2 * i], b = l15[2 * i + 1];
        const int rank = rank_of(a, b);
        if (rank < 0 || tables::kBc7Config[rank].mode > 7 || tables::kBc7Config[rank].partition == 255)
            raise_error("BC7 signature (" + std::to_string(a) + ", " + std::to_string(b) +
                        ") is outside the signature table");
        if (!seen[a * 16 + b]) seen[a * 16 + b] = true, ranks.insert(rank);
    }
    for (const int rank : ranks) {
        if (!inferred(rank)) continue;
        if (!ctx.provisional) raise_provisional("BC7 signature rank " + std::to_string(rank) + " is inferred-only (unconfirmed)");
        ctx.provisional->insert("BC7 signature " + std::to_string(rank));
    }

    std::map<int, std::array<std::array<int, 4>, 3>> need_e;
    std::map<int, std::array<int, 2>> need_i;
    for (std::size_t i = 0; i < std::min<std::size_t>(nblocks, 256); ++i) {
        const int ii = static_cast<int>(i);
        const tables::Bc7Config& cfg = tables::kBc7Config[rank_of(l15[2 * i], l15[2 * i + 1])];
        const int mode = cfg.mode, rot = cfg.rotation;
        const int di = inter8(l1[2 * i], l1[2 * i + 1]);
        const int de = (di + unzig(inter8(l0[2 * i], l0[2 * i + 1]))) & 255;
        if (de > ii) {
            int bits[4];
            field_bits(mode, rot, bits);
            auto [it, fresh] = need_e.try_emplace(256 + ii - de);
            if (fresh) it->second = {};
            for (int sub = 0; sub < kNs[mode]; ++sub)
                for (int c = 0; c < 4; ++c) it->second[sub][c] = std::max(it->second[sub][c], bits[c]);
        }
        if (di > ii) {
            auto [it, fresh] = need_i.try_emplace(256 + ii - di);
            if (fresh) it->second = {0, 0};
            it->second[0] = std::max(it->second[0], kIb[mode]);
            if (mode == 4 || mode == 5) it->second[1] = 2;
        }
    }

    Unknown unknown;
    const char* hint = ctx.history ? "" : " (pass --history <path>)";
    for (int kind = 0; kind < 2; ++kind) {
        const char* kinds = kind == 0 ? "endpoint" : "index";
        std::vector<std::pair<int, std::vector<std::pair<int, int>>>> needs;  // entry -> (slot, bits), by entry
        if (kind == 0) {
            for (const auto& [k, want] : need_e) {
                std::vector<std::pair<int, int>> slots;
                for (int sub = 0; sub < 3; ++sub)
                    for (int e = 0; e < 2; ++e)
                        for (int c = 0; c < 4; ++c)
                            if (want[sub][c]) slots.emplace_back(sub * 8 + e * 4 + c, want[sub][c]);
                needs.emplace_back(k, std::move(slots));
            }
        } else {
            for (const auto& [k, want] : need_i) {
                std::vector<std::pair<int, int>> slots;
                for (int st = 0; st < 2; ++st)
                    for (int p = 0; p < 16; ++p)
                        if (want[st]) slots.emplace_back(st * 16 + p, want[st]);
                needs.emplace_back(k, std::move(slots));
            }
        }
        for (const auto& [k, slots] : needs) {
            const std::int32_t* bk = kind == 0 ? H.bc7_endpoint_bits[k] : H.bc7_index_bits[k];
            const std::int32_t* ck = kind == 0 ? H.bc7_endpoint_confirmed_bits[k] : H.bc7_index_confirmed_bits[k];
            bool weak = false, missing = false;
            int shallow = 8;
            for (const auto& [j, b] : slots) {
                if (bk[j] < b) {
                    missing = true;
                    if (bk[j] < shallow) shallow = bk[j];
                }
                if (ck[j] < b) weak = true;
            }
            if (missing) {
                if (!ctx.provisional)
                    raise_provisional(std::string("BC7 chunk references unknown built-in ") + kinds +
                                      " history entry " + std::to_string(k) + hint);
                if (kind == 0 && shallow >= kMinDepth)
                    ctx.provisional->insert("BC7 endpoint history " + std::to_string(k) + " (top " +
                                            std::to_string(shallow) + " bits known)");
                else
                    unknown.emplace_back(kind, k);
            } else if (weak) {
                if (!ctx.provisional)
                    raise_provisional(std::string("BC7 chunk references unconfirmed built-in ") + kinds +
                                      " history entry " + std::to_string(k));
                ctx.provisional->insert(std::string("BC7 ") + kinds + " history " + std::to_string(k));
            }
            if (kind == 0 && ctx.provisional) {
                for (const auto& [j, b] : slots)
                    if (H.bc7_last_resort.count({k, j})) {
                        ctx.provisional->insert("BC7 endpoint history " + std::to_string(k) + " (last-resort)");
                        break;
                    }
            }
        }
    }
    return unknown;
}

// _bc7_rebuild: the blocks and a per-block consistency status.
std::vector<std::uint8_t> bc7_rebuild(const Lanes& lanes, std::size_t nblocks, const History& H,
                                      std::vector<int>& status) {
    std::vector<std::uint8_t> out(16 * nblocks);
    status.assign(nblocks, 0);
    std::vector<std::array<std::int32_t, 24>> eps(nblocks);  // value-initialised: the zero predictor
    std::vector<std::array<std::int32_t, 32>> ixs(nblocks);
    static const std::array<std::int32_t, 24> zero_e{};
    static const std::array<std::int32_t, 32> zero_i{};
    const std::uint16_t* rows1[4] = {lanes[11].data(), lanes[12].data(), lanes[13].data(), lanes[14].data()};
    const std::uint16_t* rows2[4] = {lanes[6].data(), lanes[7].data(), lanes[8].data(), lanes[10].data()};
    const auto &l0 = lanes[0], &l1 = lanes[1], &l15 = lanes[15];

    for (std::size_t i = 0; i < nblocks; ++i) {
        const std::size_t a = 2 * i, b = 2 * i + 1;
        const int ii = static_cast<int>(i);
        const int rank = rank_of(l15[a], l15[b]);
        if (rank < 0 || tables::kBc7Config[rank].mode > 7) {
            status[i] = kStatusSignature;
            continue;  // eps[i] and ixs[i] stay zero
        }
        const tables::Bc7Config& cfg = tables::kBc7Config[rank];
        const int mode = cfg.mode, part = cfg.partition, rot = cfg.rotation, isel = cfg.index_selection;
        int st = 0;
        const int di = inter8(l1[a], l1[b]);
        const int de = (di + unzig(inter8(l0[a], l0[b]))) & 255;
        const std::int32_t* rep = de == 0 ? zero_e.data() : ii >= de ? eps[i - de].data() : H.bc7_endpoints[256 + ii - de];
        const std::int32_t* rix = di == 0 ? zero_i.data() : ii >= di ? ixs[i - di].data() : H.bc7_indices[256 + ii - di];

        const int ns = kNs[mode], cb = kCb[mode], ab = kAb[mode], pk = kPk[mode];
        int w[4] = {cb, cb, cb, ab};
        if (rot) w[rot - 1] = ab, w[3] = cb;

        int val[3][2][4] = {};
        std::array<std::int32_t, 24> sep{};
        int pb[3][2] = {};
        for (int sub = 0; sub < ns; ++sub) {
            const int base_sub = sub * 8;
            for (int c = 0; c < 4; ++c) {
                const int lane_idx = kLane[sub][c];
                const int wc = w[c];
                if (!wc || lane_idx < 0) continue;
                const int bits = wc + ((pk && c == 0) ? 1 : 0);
                const int shift = 8 - bits;
                const int mask = (1 << bits) - 1;
                const auto& ln = lanes[lane_idx];
                const int v0 = ((rep[base_sub + c] >> shift) + unzig(ln[a])) & mask;
                const int v1 = ((rep[base_sub + 4 + c] >> shift) + unzig(ln[b])) & mask;
                val[sub][0][c] = v0;
                val[sub][1][c] = v1;
                sep[base_sub + c] = v0 << shift;
                sep[base_sub + 4 + c] = v1 << shift;
            }
            if (pk == 1) {
                pb[sub][0] = val[sub][0][0] & 1;
                pb[sub][1] = val[sub][1][0] & 1;
            } else if (pk == 2) {
                const int p0 = val[sub][0][0] & 1;
                pb[sub][0] = pb[sub][1] = p0;
                if ((val[sub][1][0] & 1) != p0) st |= kStatusPbit;
            }
        }
        for (int sub = ns; sub < 3; ++sub)
            for (int k = 0; k < 8; ++k) sep[sub * 8 + k] = sep[k];
        eps[i] = sep;

        const int b1 = kIb[mode];
        const int b1_shift = 4 - b1;
        const int b1_mask = (1 << b1) - 1;
        const bool two = mode == 4 || mode == 5;
        int s1[16] = {}, s2[16] = {};
        std::array<std::int32_t, 32> six{};
        for (int y = 0; y < 4; ++y) {
            const int sa = rows1[y][a], sb = rows1[y][b];
            int dv[4];
            if (y < 3) dv[0] = deint(1, sa), dv[1] = deint(0, sa), dv[2] = deint(1, sb), dv[3] = deint(0, sb);
            else dv[0] = deint(0, sa), dv[1] = deint(1, sa), dv[2] = deint(0, sb), dv[3] = deint(1, sb);
            for (int off = 0; off < 4; ++off) {
                const int p = y * 4 + off;
                const int iv = ((rix[p] >> b1_shift) + unzig(dv[off])) & b1_mask;
                s1[p] = iv;
                six[p] = iv << b1_shift;
            }
            if (two) {
                const int s2a = rows2[y][a], s2b = rows2[y][b];
                int ev[4];
                if (y < 3) ev[0] = deint(1, s2a), ev[1] = deint(0, s2a), ev[2] = deint(1, s2b), ev[3] = deint(0, s2b);
                else ev[0] = deint(0, s2a), ev[1] = deint(1, s2a), ev[2] = deint(0, s2b), ev[3] = deint(1, s2b);
                for (int off = 0; off < 4; ++off) {
                    const int p = y * 4 + off;
                    const int iv2 = ((rix[16 + p] >> 2) + unzig(ev[off])) & 3;
                    s2[p] = iv2;
                    six[16 + p] = iv2 << 2;
                }
            }
        }
        ixs[i] = six;

        if (mode == 0 && part == 0) {
            bool any = false;
            for (const std::int32_t v : sep) any = any || v != 0;
            for (const int v : s1) any = any || v != 0;
            if (!any) {
                status[i] = st;
                continue;  // an all-zero block stays all zero
            }
        }

        // Subset of pixel p and the anchors of each subset.
        const auto subset_of = [&](int p) -> int {
            if (ns == 2) return (tables::kPartition2[part] >> p) & 1;
            if (ns == 3) return (tables::kPartition3[part] >> (2 * p)) & 3;
            return 0;
        };
        const int anchors[3] = {0, ns == 2 ? tables::kAnchor2[part] : ns == 3 ? tables::kAnchor3a[part] : 0,
                                ns == 3 ? tables::kAnchor3b[part] : 0};
        const int* pri;
        const int* sec;
        int ib, ib2;
        if (mode == 4) pri = s2, ib = 2, sec = s1, ib2 = 3;
        else if (mode == 5) pri = s1, ib = 2, sec = s2, ib2 = 2;
        else pri = s1, ib = b1, sec = nullptr, ib2 = 0;

        BlockBits acc;
        acc.set(mode);
        int pos = mode + 1;
        const int pbits = kPb[mode];
        if (pbits) {
            acc.put(static_cast<std::uint64_t>(part & ((1 << pbits) - 1)), pbits, pos);
            pos += pbits;
        }
        if (mode == 4 || mode == 5) {
            acc.put(static_cast<std::uint64_t>(rot & 3), 2, pos);
            pos += 2;
        }
        if (mode == 4) {
            acc.put(static_cast<std::uint64_t>(isel & 1), 1, pos);
            pos += 1;
        }
        const int cb_mask = (1 << cb) - 1;
        for (int c = 0; c < 3; ++c) {
            const int tc = (rot && c == rot - 1) ? 3 : c;
            const bool drop = pk && tc == 0;
            for (int sub = 0; sub < ns; ++sub)
                for (int e = 0; e < 2; ++e) {
                    const int v = val[sub][e][tc];
                    acc.put(static_cast<std::uint64_t>((drop ? v >> 1 : v) & cb_mask), cb, pos);
                    pos += cb;
                }
        }
        if (ab) {
            const int ab_mask = (1 << ab) - 1;
            const int tc = rot ? rot - 1 : 3;
            const bool drop = pk && tc == 0;
            for (int sub = 0; sub < ns; ++sub)
                for (int e = 0; e < 2; ++e) {
                    const int v = val[sub][e][tc];
                    acc.put(static_cast<std::uint64_t>((drop ? v >> 1 : v) & ab_mask), ab, pos);
                    pos += ab;
                }
        }
        if (pk == 1) {
            for (int sub = 0; sub < ns; ++sub) {
                acc.put(static_cast<std::uint64_t>(pb[sub][0] & 1), 1, pos++);
                acc.put(static_cast<std::uint64_t>(pb[sub][1] & 1), 1, pos++);
            }
        } else if (pk == 2) {
            for (int sub = 0; sub < ns; ++sub) acc.put(static_cast<std::uint64_t>(pb[sub][0] & 1), 1, pos++);
        }

        const int ib_mask = (1 << ib) - 1;
        const int ib_amask = (1 << (ib - 1)) - 1;
        for (int p = 0; p < 16; ++p) {
            const bool anchor = p == anchors[subset_of(p)];
            const int pv = pri[p];
            if (anchor) {
                if (pv >> (ib - 1)) st |= kStatusAnchor;
                acc.put(static_cast<std::uint64_t>(pv & ib_amask), ib - 1, pos);
                pos += ib - 1;
            } else {
                acc.put(static_cast<std::uint64_t>(pv & ib_mask), ib, pos);
                pos += ib;
            }
        }
        if (sec) {
            const int ib2_mask = (1 << ib2) - 1;
            const int ib2_amask = (1 << (ib2 - 1)) - 1;
            for (int p = 0; p < 16; ++p) {
                const int sv = sec[p];
                if (p == 0) {
                    if (sv >> (ib2 - 1)) st |= kStatusAnchor;
                    acc.put(static_cast<std::uint64_t>(sv & ib2_amask), ib2 - 1, pos);
                    pos += ib2 - 1;
                } else {
                    acc.put(static_cast<std::uint64_t>(sv & ib2_mask), ib2, pos);
                    pos += ib2;
                }
            }
        }
        if (pos != 128) st |= kStatusSignature;
        std::memcpy(&out[16 * i], acc.bytes, 16);
        status[i] = st;
    }
    return out;
}

}  // namespace

std::vector<std::uint8_t> bc7_blocks(const Lanes& lanes, std::size_t nblocks, const Context& ctx) {
    if (lanes[0].size() != 2 * nblocks) raise_error("BC7 lane length does not match the block count");
    const History& H = ctx.history && ctx.history->has_bc7 ? *ctx.history : empty_history();
    const Unknown unknown = bc7_check(lanes, nblocks, H, ctx);
    const std::size_t limit = loose_limit(ctx, nblocks);
    if (!unknown.empty()) {
        const auto &l0 = lanes[0], &l1 = lanes[1];
        std::vector<int> er(nblocks), ir(nblocks);
        for (std::size_t i = 0; i < nblocks; ++i) {
            const int ii = static_cast<int>(i);
            const int di = inter8(l1[2 * i], l1[2 * i + 1]);
            const int de = (di + unzig(inter8(l0[2 * i], l0[2 * i + 1]))) & 255;
            er[i] = de == 0 ? -1 : de > ii ? 256 + ii - de : er[i - de];
            ir[i] = di == 0 ? -1 : di > ii ? 256 + ii - di : ir[i - di];
        }
        std::set<int> unknown_e, unknown_i;
        std::vector<std::string> names;
        std::vector<std::size_t> counts;
        for (const auto& [kind, k] : unknown) {
            (kind == 0 ? unknown_e : unknown_i).insert(k);
            names.push_back(std::string(kind == 0 ? "endpoint " : "index ") + std::to_string(k));
            const std::vector<int>& roots = kind == 0 ? er : ir;
            counts.push_back(static_cast<std::size_t>(std::count(roots.begin(), roots.end(), k)));
        }
        const std::size_t total = unknown_blocks(er, ir, unknown_e, unknown_i);
        if (total > limit)
            raise_provisional("BC7 chunk has " + std::to_string(total) + "/" + std::to_string(nblocks) +
                              " blocks from unknown built-in history entries (" + join(names, 6) +
                              (names.size() > 6 ? ", ..." : "") + ")" + (ctx.history ? "" : " (pass --history <path>)"));
        for (std::size_t n = 0; n < unknown.size(); ++n)
            ctx.provisional->insert("BC7 unknown " + names[n].substr(0, names[n].find(' ')) + " history " +
                                    std::to_string(unknown[n].second) + " (" + std::to_string(counts[n]) + " blocks)");
    }
    std::vector<int> status;
    std::vector<std::uint8_t> data = bc7_rebuild(lanes, nblocks, H, status);
    std::size_t bad = 0, first = 0;
    for (std::size_t i = 0; i < nblocks; ++i)
        if (status[i]) {
            if (!bad) first = i;
            ++bad;
        }
    if (bad) {
        const std::string where = " (" + std::to_string(bad) + "/" + std::to_string(nblocks) + " blocks; first: block " +
                                  std::to_string(first) + ")";
        if (!(status[first] & (kStatusAnchor | kStatusPbit))) raise_error("BC7 chunk failed signature check" + where);
        if (!ctx.provisional || ctx.provisional->empty())
            raise_error("BC7 chunk failed anchor/p-bit consistency check" + where);
        if (bad > limit)
            raise_provisional("BC7 chunk failed anchor/p-bit consistency check in " + std::to_string(bad) + "/" +
                              std::to_string(nblocks) + " blocks");
        ctx.provisional->insert("BC7 consistency check failed in " + std::to_string(bad) + " blocks");
    }
    return data;
}

}  // namespace pl6::bcpack::detail
