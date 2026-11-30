// BCPack block rebuilders for BC1, BC3, BC4 and BC5 (port of tools/bcpack.py `_bc1_blocks` .. `_bc5_blocks`).
//
// Endpoints are zigzag deltas against a predictor `d` blocks back (0 = a fixed neutral predictor); a predictor
// before the chunk's first block is one of 256 built-in history entries (`256 + i - d`), confirmed or provisional
// (tools/bcpack_tables.py). Index bits come from rank tables. BC3 and BC5 carry two lane elements per block.

#include <array>
#include <string>

#include "bcpack_internal.h"

namespace pl6::bcpack::detail {
namespace {

// The built-in history of one codec: confirmed and provisional rows by entry (bcpack_tables.py).
template <int N>
struct BuiltinHistory {
    bool confirmed[256] = {};
    bool loose[256] = {};
    int confirmed_values[256][N] = {};
    int loose_values[256][N] = {};

    template <std::size_t C, std::size_t P>
    BuiltinHistory(const tables::HistoryRow<N> (&conf)[C], const tables::HistoryRow<N> (&prov)[P]) {
        for (const auto& row : conf)
            if (row.entry >= 0 && row.entry < 256) {
                confirmed[row.entry] = true;
                for (int k = 0; k < N; ++k) confirmed_values[row.entry][k] = row.values[k];
            }
        for (const auto& row : prov)
            if (row.entry >= 0 && row.entry < 256) {
                loose[row.entry] = true;
                for (int k = 0; k < N; ++k) loose_values[row.entry][k] = row.values[k];
            }
    }
};

const BuiltinHistory<6>& bc1_history() {
    static const BuiltinHistory<6> h(tables::kBc1Confirmed, tables::kBc1Provisional);
    return h;
}
const BuiltinHistory<8>& bc3_history() {
    static const BuiltinHistory<8> h(tables::kBc3Confirmed, tables::kBc3Provisional);
    return h;
}
const BuiltinHistory<2>& bc4_history() {
    static const BuiltinHistory<2> h(tables::kBc4Confirmed, tables::kBc4Provisional);
    return h;
}
const BuiltinHistory<4>& bc5_history() {
    static const BuiltinHistory<4> h(tables::kBc5Confirmed, tables::kBc5Provisional);
    return h;
}

void require_zero_lane1(const Lanes& lanes, const char* codec) {
    for (const std::uint16_t v : lanes[1])
        if (v) raise_error(std::string(codec) + " lane 1 is non-zero (unexpected)");
}

// The predictor distance of BC1 and BC4 (one lane element per block).
int short_distance(int v) { return (v & 1) ? 256 - ((v + 1) >> 1) : (v >> 1); }

// Python's repr of a sorted list of ints, for provisional labels: "[3, 17]".
std::string int_list(const std::set<int>& values) {
    std::string s = "[";
    bool first = true;
    for (const int v : values) {
        if (!first) s += ", ";
        s += std::to_string(v);
        first = false;
    }
    return s + "]";
}

void put_u16(std::uint8_t* at, unsigned v) {
    at[0] = static_cast<std::uint8_t>(v & 0xFF);
    at[1] = static_cast<std::uint8_t>((v >> 8) & 0xFF);
}

void put_bits48(std::uint8_t* at, std::uint64_t bits) {
    for (int k = 0; k < 6; ++k) at[k] = static_cast<std::uint8_t>((bits >> (8 * k)) & 0xFF);
}

// A BC1-style colour half: two RGB565 endpoints and the four quadrant symbols (pixels TL, TR, BL, BR of each
// quadrant in bits 0-1, 2-3, 4-5, 6-7).
void put_colour(std::uint8_t* at, unsigned c0, unsigned c1, int a, int b, int c, int d) {
    put_u16(at, c0);
    put_u16(at + 2, c1);
    at[4] = static_cast<std::uint8_t>((a & 15) | ((b & 15) << 4));
    at[5] = static_cast<std::uint8_t>((a >> 4) | ((b >> 4) << 4));
    at[6] = static_cast<std::uint8_t>((c & 15) | ((d & 15) << 4));
    at[7] = static_cast<std::uint8_t>((c >> 4) | ((d >> 4) << 4));
}

// Four rows of two 3-bit index pairs (BC3 alpha, BC4, BC5): 48 bits.
std::uint64_t pair_rows(const std::uint8_t (*pairs)[2], const std::uint16_t* left_syms[4], std::size_t left_at,
                        const std::uint16_t* right_syms[4], std::size_t right_at) {
    std::uint64_t bits = 0;
    for (int r = 0; r < 4; ++r) {
        const std::uint8_t* left = pairs[left_syms[r][left_at]];
        const std::uint8_t* right = pairs[right_syms[r][right_at]];
        const std::uint64_t row = left[0] | (left[1] << 3) | (right[0] << 6) | (right[1] << 9);
        bits |= row << (12 * r);
    }
    return bits;
}

}  // namespace

std::vector<std::uint8_t> bc1_blocks(const Lanes& lanes, std::size_t nblocks, const Context& ctx) {
    require_zero_lane1(lanes, "BC1");
    const BuiltinHistory<6>& h = bc1_history();
    static constexpr int mods[6] = {32, 64, 32, 32, 64, 32};
    std::vector<std::uint8_t> out(nblocks * 8);
    std::vector<std::array<int, 6>> hist(nblocks);
    const auto& l0 = lanes[0];
    for (std::size_t i = 0; i < nblocks; ++i) {
        const int d = short_distance(l0[i]);
        const int* base;
        static constexpr int zero[6] = {};
        if (d == 0) {
            base = zero;
        } else if (static_cast<std::ptrdiff_t>(i) - d >= 0) {
            base = hist[i - d].data();
        } else {
            const int entry = 256 + static_cast<int>(i) - d;
            if (h.confirmed[entry]) {
                base = h.confirmed_values[entry];
            } else if (ctx.provisional && h.loose[entry]) {
                base = h.loose_values[entry];
                ctx.provisional->insert("BC1 history " + std::to_string(entry));
            } else {
                raise_provisional("BC1 block " + std::to_string(i) + " references " +
                                  (h.loose[entry] ? "unconfirmed" : "unknown") + " built-in history entry " +
                                  std::to_string(entry));
            }
        }
        std::array<int, 6> e;
        for (int k = 0; k < 6; ++k) e[k] = pymod(base[k] + unzig(lanes[2 + k][i]), mods[k]);
        hist[i] = e;
        const unsigned c0 = (e[0] << 11) | (e[1] << 5) | e[2];
        const unsigned c1 = (e[3] << 11) | (e[4] << 5) | e[5];
        const auto& quad = tables::kBc1Quadrant;
        put_colour(&out[i * 8], c0, c1, quad[lanes[8][i]], quad[lanes[9][i]], quad[lanes[10][i]], quad[lanes[11][i]]);
    }
    return out;
}

std::vector<std::uint8_t> bc3_blocks(const Lanes& lanes, std::size_t nblocks, const Context& ctx) {
    require_zero_lane1(lanes, "BC3");
    const BuiltinHistory<8>& h = bc3_history();
    static constexpr int mods[8] = {256, 256, 32, 64, 32, 32, 64, 32};
    static constexpr int none[8] = {128, 128, 0, 0, 0, 0, 0, 0};
    std::vector<std::uint8_t> out(nblocks * 16);
    std::vector<std::array<int, 8>> hist(nblocks);
    std::vector<char> lost(nblocks, 0);
    std::set<int> unknown;
    const auto &l0 = lanes[0], &alpha = lanes[2], &lr = lanes[7], &lg = lanes[8], &lb = lanes[9];
    const auto &top = lanes[10], &bottom = lanes[11];
    const std::uint16_t* rows[4] = {lanes[3].data(), lanes[4].data(), lanes[5].data(), lanes[6].data()};
    for (std::size_t i = 0; i < nblocks; ++i) {
        const std::size_t a = 2 * i, b = 2 * i + 1;
        const int d = unzig(inter8(l0[a], l0[b])) & 255;
        const int* base;
        if (d == 0) {
            base = none;
        } else if (static_cast<std::ptrdiff_t>(i) - d >= 0) {
            base = hist[i - d].data();
            lost[i] = lost[i - d];
        } else {
            const int entry = 256 + static_cast<int>(i) - d;
            base = h.confirmed[entry] ? h.confirmed_values[entry] : nullptr;
            if (!base && h.loose[entry]) {
                if (!ctx.provisional)
                    raise_provisional("BC3 block " + std::to_string(i) +
                                      " references unconfirmed built-in history entry " + std::to_string(entry));
                base = h.loose_values[entry];
                ctx.provisional->insert("BC3 history " + std::to_string(entry));
            }
            if (!base) {
                if (!ctx.provisional)
                    raise_provisional("BC3 block " + std::to_string(i) + " references unknown built-in history entry " +
                                      std::to_string(entry));
                base = none;
                lost[i] = 1;
                unknown.insert(entry);
            }
        }
        const int dz[8] = {alpha[a], alpha[b], lr[a], lg[a], lb[a], lr[b], lg[b], lb[b]};
        std::array<int, 8> e;
        for (int k = 0; k < 8; ++k) e[k] = pymod(base[k] + unzig(dz[k]), mods[k]);
        hist[i] = e;
        std::uint8_t* at = &out[i * 16];
        at[0] = static_cast<std::uint8_t>(e[0]);
        at[1] = static_cast<std::uint8_t>(e[1]);
        put_bits48(at + 2, pair_rows(tables::kBc3AlphaPair, rows, a, rows, b));
        const unsigned c0 = (e[2] << 11) | (e[3] << 5) | e[4];
        const unsigned c1 = (e[5] << 11) | (e[6] << 5) | e[7];
        const auto& quads = tables::kBc3ColourQuadrant;
        put_colour(at + 8, c0, c1, quads[top[a]], quads[top[b]], quads[bottom[a]], quads[bottom[b]]);
    }
    if (!unknown.empty()) {
        std::size_t total = 0;
        for (const char l : lost) total += l ? 1 : 0;
        if (total > loose_limit(ctx, nblocks))
            raise_provisional("BC3 chunk has " + std::to_string(total) + "/" + std::to_string(nblocks) +
                              " blocks from unknown built-in history entries");
        ctx.provisional->insert("BC3 unknown history " + int_list(unknown) + " (" + std::to_string(total) + " blocks)");
    }
    return out;
}

std::vector<std::uint8_t> bc4_blocks(const Lanes& lanes, std::size_t nblocks, const Context& ctx) {
    require_zero_lane1(lanes, "BC4");
    const BuiltinHistory<2>& h = bc4_history();
    std::vector<std::uint8_t> out(nblocks * 8);
    std::vector<std::array<int, 2>> hist(nblocks);
    const auto &l0 = lanes[0], &l2 = lanes[2], &l3 = lanes[3];
    const std::uint16_t* left[4] = {lanes[4].data(), lanes[6].data(), lanes[8].data(), lanes[10].data()};
    const std::uint16_t* right[4] = {lanes[5].data(), lanes[7].data(), lanes[9].data(), lanes[11].data()};
    for (std::size_t i = 0; i < nblocks; ++i) {
        const int d = short_distance(l0[i]);
        static constexpr int neutral[2] = {128, 128};
        const int* base;
        if (d == 0) {
            base = neutral;
        } else if (static_cast<std::ptrdiff_t>(i) - d >= 0) {
            base = hist[i - d].data();
        } else {
            const int entry = 256 + static_cast<int>(i) - d;
            if (h.confirmed[entry]) {
                base = h.confirmed_values[entry];
            } else if (ctx.provisional && h.loose[entry]) {
                base = h.loose_values[entry];
                ctx.provisional->insert("BC4 history " + std::to_string(entry));
            } else {
                raise_provisional("BC4 block " + std::to_string(i) + " references " +
                                  (h.loose[entry] ? "unconfirmed" : "unknown") + " built-in history entry " +
                                  std::to_string(entry));
            }
        }
        const int a0 = (base[0] + unzig(l2[i])) & 255;
        const int a1 = (base[1] + unzig(l3[i])) & 255;
        hist[i] = {a0, a1};
        std::uint8_t* at = &out[i * 8];
        at[0] = static_cast<std::uint8_t>(a0);
        at[1] = static_cast<std::uint8_t>(a1);
        put_bits48(at + 2, pair_rows(tables::kBc4Pair, left, i, right, i));
    }
    return out;
}

std::vector<std::uint8_t> bc5_blocks(const Lanes& lanes, std::size_t nblocks, const Context& ctx) {
    require_zero_lane1(lanes, "BC5");
    const BuiltinHistory<4>& h = bc5_history();
    static constexpr int neutral[4] = {128, 128, 128, 128};
    std::vector<std::uint8_t> out(nblocks * 16);
    std::vector<std::array<int, 4>> hist(nblocks);
    std::vector<char> lost(nblocks, 0);
    std::set<int> unknown;
    const auto &l0 = lanes[0], &red = lanes[2], &green = lanes[3];
    for (std::size_t i = 0; i < nblocks; ++i) {
        const std::size_t a = 2 * i, b = 2 * i + 1;
        const int d = unzig(inter8(l0[a], l0[b])) & 255;
        const int* base;
        if (d == 0) {
            base = neutral;
        } else if (static_cast<std::ptrdiff_t>(i) - d >= 0) {
            base = hist[i - d].data();
            lost[i] = lost[i - d];
        } else {
            const int entry = 256 + static_cast<int>(i) - d;
            base = h.confirmed[entry] ? h.confirmed_values[entry] : nullptr;
            if (!base && h.loose[entry]) {
                if (!ctx.provisional)
                    raise_provisional("BC5 block " + std::to_string(i) +
                                      " references unconfirmed built-in history entry " + std::to_string(entry));
                base = h.loose_values[entry];
                ctx.provisional->insert("BC5 history " + std::to_string(entry));
            }
            if (!base) {
                if (!ctx.provisional)
                    raise_provisional("BC5 block " + std::to_string(i) + " references unknown built-in history entry " +
                                      std::to_string(entry));
                base = neutral;
                lost[i] = 1;
                unknown.insert(entry);
            }
        }
        const std::array<int, 4> e = {(base[0] + unzig(red[a])) & 255, (base[1] + unzig(red[b])) & 255,
                                      (base[2] + unzig(green[a])) & 255, (base[3] + unzig(green[b])) & 255};
        hist[i] = e;
        std::uint8_t* at = &out[i * 16];
        for (int ch = 0; ch < 2; ++ch) {
            const std::uint16_t* rows[4] = {lanes[4 + 4 * ch].data(), lanes[5 + 4 * ch].data(),
                                            lanes[6 + 4 * ch].data(), lanes[7 + 4 * ch].data()};
            at[8 * ch] = static_cast<std::uint8_t>(e[2 * ch]);
            at[8 * ch + 1] = static_cast<std::uint8_t>(e[2 * ch + 1]);
            put_bits48(at + 8 * ch + 2, pair_rows(tables::kBc5Pair, rows, a, rows, b));
        }
    }
    if (!unknown.empty()) {
        std::size_t total = 0;
        for (const char l : lost) total += l ? 1 : 0;
        if (total > loose_limit(ctx, nblocks))
            raise_provisional("BC5 chunk has " + std::to_string(total) + "/" + std::to_string(nblocks) +
                              " blocks from unknown built-in history entries");
        ctx.provisional->insert("BC5 unknown history " + int_list(unknown) + " (" + std::to_string(total) + " blocks)");
    }
    return out;
}

}  // namespace pl6::bcpack::detail
