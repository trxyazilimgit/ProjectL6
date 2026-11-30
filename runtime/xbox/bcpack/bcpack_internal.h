#pragma once

// Shared pieces of the native BCPack decoder (bcpack.cpp, bcpack_lanes.cpp, bcpack_bc.cpp, bcpack_bptc.cpp).
// Internal to those files; the API is bcpack.h.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "bcpack.h"

namespace pl6::bcpack {

namespace tables {
template <int N>
struct HistoryRow {
    int entry;
    std::uint8_t values[N];
};
struct Bc7Config {
    std::uint8_t mode, partition, rotation, index_selection;
};
#include "bcpack_tables.inc"
}  // namespace tables

namespace detail {

using Lanes = std::vector<std::vector<std::uint16_t>>;

// A raised BcpackError / BcpackProvisionalError / BcpackUnsupportedCodec. Thrown inside the decoder and turned into
// a Result by decode(), so the port keeps the shape of the Python code (raise where Python raises).
struct Failure {
    Status status;
    std::string message;
};

[[noreturn]] inline void raise(Status status, std::string message) { throw Failure{status, std::move(message)}; }
[[noreturn]] inline void raise_error(std::string message) { raise(Status::error, std::move(message)); }
[[noreturn]] inline void raise_provisional(std::string message) { raise(Status::provisional, std::move(message)); }

// What a block rebuilder gets besides the lanes: `provisional` is null in strict mode (Python's `provisional is
// None`), else the label set.
struct Context {
    std::set<std::string>* provisional = nullptr;
    double best_effort_fraction = -1.0;
    const History* history = nullptr;
};

// _loose_limit: undetermined blocks permitted in provisional mode (1 in 1,024, min 2), or the best-effort fraction.
inline std::size_t loose_limit(const Context& ctx, std::size_t nblocks) {
    if (ctx.best_effort_fraction >= 0.0) {
        const double scaled = static_cast<double>(nblocks) * ctx.best_effort_fraction;  // int() truncates
        return std::max<std::size_t>(2, static_cast<std::size_t>(scaled));
    }
    return std::max<std::size_t>(2, nblocks / 1024);
}

inline int unzig(int v) { return (v & 1) ? -((v + 1) >> 1) : (v >> 1); }

// Python's a % m for m > 0 (never negative).
inline int pymod(int a, int m) {
    const int r = a % m;
    return r < 0 ? r + m : r;
}

// _inter: interleave the low n bits of a (even bits) and b (odd bits).
inline int inter(int a, int b, int n) {
    int d = 0;
    for (int k = 0; k < n; ++k) d |= (((a >> k) & 1) << (2 * k)) | (((b >> k) & 1) << (2 * k + 1));
    return d;
}
inline int inter8(int a, int b) { return inter(a, b, 4); }

// _DEINT: the even (0) and odd (1) bits of an 8-bit index-pair symbol.
inline int deint(int which, int s) {
    const int o = which;
    return ((s >> o) & 1) | (((s >> (2 + o)) & 1) << 1) | (((s >> (4 + o)) & 1) << 2) | (((s >> (6 + o)) & 1) << 3);
}

// _unknown_blocks: blocks whose endpoint or index history root is an unknown entry (one block counts once).
inline std::size_t unknown_blocks(const std::vector<int>& e_roots, const std::vector<int>& i_roots,
                                  const std::set<int>& unknown_e, const std::set<int>& unknown_i) {
    std::size_t n = 0;
    for (std::size_t i = 0; i < e_roots.size() && i < i_roots.size(); ++i)
        if (unknown_e.count(e_roots[i]) || unknown_i.count(i_roots[i])) ++n;
    return n;
}

// Little-endian bit writer for one 16-byte block (Python's `acc |= value << pos` then acc.to_bytes(16, "little")).
struct BlockBits {
    std::uint8_t bytes[16] = {};
    void set(int pos) {
        if (pos >= 0 && pos < 128) bytes[pos >> 3] |= static_cast<std::uint8_t>(1u << (pos & 7));
    }
    void put(std::uint64_t value, int nbits, int pos) {
        for (int k = 0; k < nbits; ++k)
            if ((value >> k) & 1) set(pos + k);
    }
};

std::vector<std::uint8_t> bc1_blocks(const Lanes& lanes, std::size_t nblocks, const Context& ctx);
std::vector<std::uint8_t> bc3_blocks(const Lanes& lanes, std::size_t nblocks, const Context& ctx);
std::vector<std::uint8_t> bc4_blocks(const Lanes& lanes, std::size_t nblocks, const Context& ctx);
std::vector<std::uint8_t> bc5_blocks(const Lanes& lanes, std::size_t nblocks, const Context& ctx);
std::vector<std::uint8_t> bc6h_blocks(const Lanes& lanes, std::size_t nblocks, const Context& ctx);
std::vector<std::uint8_t> bc7_blocks(const Lanes& lanes, std::size_t nblocks, const Context& ctx);

// _decode_lanes_raw: raises on a malformed stream; returns the bytes consumed.
std::size_t decode_lanes_raw(const std::uint8_t* raw, std::size_t raw_size, const std::uint8_t* widths, int nl,
                             std::size_t nsym, Lanes& out);

}  // namespace detail
}  // namespace pl6::bcpack
