#pragma once

// The console's XG texture layout in a GFX10 swizzle mode (d3d12/xs/xg_xs.cpp with PROJECTL6_XG_TILED=1): where each mip of
// each array slice lies, how large the texture is, and element addresses for copies between linear rows and the
// tiled bytes. The mip chain is AMD addrlib's (gfx10_swizzle.h describe_chain: mip tail first, at offset 0, then the
// standard mips from the smallest up, each padded to whole blocks; every array slice holds the whole chain). The
// layout the title reads per mip (offset, size, 2D slice size, row pitch, alignment) and the swizzle mode the console
// suggests follow VIctory (Marvisak, GPL-3, crates/victory-hle/src/modules/xg.rs): behaviour only, no code taken.
//
// Modes with a pipe/bank XOR (_X, _T: the console's render target and depth modes) have the block sizes of their
// family, so their sizes are known, but not their element addresses (they depend on the GPU's pipe configuration):
// copies and element offsets refuse them. 3D textures, multisampled ones and 12-byte elements are not described here
// (the caller keeps its linear layout for them).

#include "../gfx10/gfx10_swizzle.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace pl6::xg_tiled {

// GFX10 swizzle modes (addrlib AddrSwizzleMode): 0 linear, 1-3 256B_S/D/R, 4-7 4KB_Z/S/D/R, 8-11 64KB_Z/S/D/R,
// 16-19 64KB_*_T, 20-23 4KB_*_X, 24-27 64KB_*_X. log2 of the block size in bytes, 0 for linear or an unknown mode.
constexpr std::uint32_t block_log2_of(std::uint32_t mode) {
    if (mode >= 1 && mode <= 3) return 8;
    if ((mode >= 4 && mode <= 7) || (mode >= 20 && mode <= 23)) return 12;
    if ((mode >= 8 && mode <= 11) || (mode >= 16 && mode <= 19) || (mode >= 24 && mode <= 27)) return 16;
    return 0;
}

// A mode without XOR of the same block size: a thin block's dimensions depend only on its size and the element size.
constexpr std::uint32_t sizing_mode(std::uint32_t mode) {
    switch (block_log2_of(mode)) {
    case 8: return gfx10_swizzle::sw_256b_s;
    case 12: return gfx10_swizzle::sw_4kb_s;
    case 16: return gfx10_swizzle::sw_64kb_s;
    default: return gfx10_swizzle::linear;
    }
}

constexpr bool addressable(std::uint32_t mode) { return mode != 0 && gfx10_swizzle::supported(mode); }

inline constexpr std::uint32_t kSwizzled = 0x100;  // the Layout word: 0x100 | mode
inline constexpr std::uint32_t kSw4kbS = 5, kSw64kbZX = 24, kSw64kbRX = 27;

// The mode the console's XGSuggestSwizzleMode gives (VIctory's rule): linear for 1D, the XOR depth and render modes
// for depth-stencil and render targets, else SW_4KB_S. `dimension` is D3D12_RESOURCE_DIMENSION (2 = 1D), `flags`
// D3D12_RESOURCE_FLAGS (1 render target, 2 depth-stencil).
constexpr std::uint32_t suggested_mode(std::uint32_t dimension, std::uint32_t flags) {
    if (dimension == 2) return 0;
    if (flags & 2) return kSw64kbZX;
    if (flags & 1) return kSw64kbRX;
    return kSw4kbS;
}

// A 3D texture in a GFX10 display (D) mode keeps thin, 2D blocks one slice deep; every other swizzled mode is thick.
constexpr bool display_mode(std::uint32_t mode) {
    return mode == 2 || mode == 6 || mode == 10 || mode == 18 || mode == 22 || mode == 26;
}

// The block of a 3D texture in `mode`, in elements (addrlib's ComputeThickBlockDimension: the 1 KiB Block1K_3d by
// element size, grown to the block size a third per axis, y and then z first). False for linear and 256-byte modes.
inline bool volume_block(std::uint32_t mode, std::uint32_t element_bytes, std::uint32_t& w, std::uint32_t& h,
                         std::uint32_t& d) {
    const std::uint32_t log2_block = block_log2_of(mode);
    std::uint32_t e = 0;
    while ((1u << e) < element_bytes) ++e;
    if (log2_block < 12 || (1u << e) != element_bytes || e > 4) return false;
    if (display_mode(mode)) {
        const std::uint32_t n = log2_block - e;  // a thin block: the width takes the odd bit
        w = 1u << ((n + 1) / 2);
        h = 1u << (n / 2);
        d = 1;
        return true;
    }
    static constexpr std::uint32_t k1k[5][3] = {{16, 8, 8}, {8, 8, 8}, {8, 8, 4}, {8, 4, 4}, {4, 4, 4}};
    const std::uint32_t kb = log2_block - 10, average = kb / 3, rest = kb % 3;
    w = k1k[e][0] << average;
    h = k1k[e][1] << (average + rest / 2);
    d = k1k[e][2] << (average + (rest ? 1 : 0));
    return true;
}

// The console's size of a one-mip 3D texture in `mode`: whole blocks along x, y and z (`width`, `height` in texels,
// `block` texels per element side). 0 when it is not described here (linear or 256-byte modes, more than one mip).
inline std::uint64_t volume_size(std::uint32_t mode, std::uint32_t element_bytes, std::uint32_t block,
                                 std::uint32_t width, std::uint32_t height, std::uint32_t depth, std::uint32_t mips,
                                 std::uint64_t* alignment = nullptr) {
    std::uint32_t bw = 0, bh = 0, bd = 0;
    if (mips != 1 || !block || !volume_block(mode, element_bytes, bw, bh, bd)) return 0;
    const auto up = [](std::uint64_t v, std::uint64_t b) { return (v + b - 1) / b; };
    const std::uint64_t ew = up(std::max<std::uint32_t>(width, 1), block), eh = up(std::max<std::uint32_t>(height, 1), block);
    const std::uint64_t blocks = up(ew, bw) * up(eh, bh) * up(std::max<std::uint32_t>(depth, 1), bd);
    const std::uint64_t bytes = std::uint64_t(1) << block_log2_of(mode);
    if (alignment) *alignment = bytes;
    return blocks * bytes;
}

struct Mip {
    std::uint64_t offset = 0;      // bytes from the slice's start (a tail mip: its place in the tail block)
    std::uint64_t slice_size = 0;  // pitch x rows x element bytes (a tail mip: its share of the tail block)
    std::uint32_t width = 0, height = 0;  // in elements, as its data has them
    std::uint32_t pitch = 0, rows = 0;    // padded, in elements
    std::uint32_t alignment = 0;          // the block size; 256 in the tail
    bool in_tail = false;
};

struct Layout {
    std::uint32_t mode = 0, element_bytes = 0, block = 1;  // block: texels per element side
    std::uint32_t mips = 0, slices = 0, first_tail = 0;    // first_tail == mips: no tail
    std::uint64_t slice_size = 0, size = 0, alignment = 0;
    Mip mip[gfx10_swizzle::kMaxMips];
    gfx10_swizzle::Chain chain;  // in sizing_mode(mode); its element tables are the mode's when addressable(mode)
    bool valid = false;
};

// `width`, `height`: mip 0 in texels; `slices`: array slices; `mips`: 1..16. False for linear, an unknown mode or an
// element size other than 1, 2, 4, 8 or 16 bytes.
inline bool build(std::uint32_t mode, std::uint32_t element_bytes, std::uint32_t block, std::uint32_t width,
                  std::uint32_t height, std::uint32_t slices, std::uint32_t mips, Layout& L) {
    L.valid = false;
    const std::uint32_t log2_block = block_log2_of(mode);
    if (!log2_block || !slices || !mips || mips > gfx10_swizzle::kMaxMips) return false;
    const std::uint32_t table_mode = addressable(mode) ? mode : sizing_mode(mode);
    if (!gfx10_swizzle::describe_chain(table_mode, element_bytes, block, width, height, mips, L.chain)) return false;
    const gfx10_swizzle::Chain& c = L.chain;
    L.mode = mode;
    L.element_bytes = element_bytes;
    L.block = block;
    L.mips = mips;
    L.slices = slices;
    L.first_tail = c.first_tail;
    L.slice_size = c.slice_size;
    L.size = c.slice_size * slices;
    L.alignment = std::uint64_t(1) << log2_block;
    for (std::uint32_t i = 0; i < c.first_tail; ++i) {
        const gfx10_swizzle::Surface& s = c.mip[i];
        Mip& m = L.mip[i];
        m = Mip{};
        m.offset = c.offset[i];
        m.width = s.width;
        m.height = s.height;
        m.pitch = s.pitch;
        m.rows = s.rows;
        m.slice_size = std::uint64_t(s.pitch) * s.rows * element_bytes;
        m.alignment = std::uint32_t(L.alignment);
    }
    if (c.first_tail < mips) {
        // The tail's largest mip is the block with its width halved (even block size log2) or its height (odd); each
        // later tail mip halves that, down to a 256-byte micro tile. A tail mip m places (m = max - 1 - its index in
        // the tail) at byte (m > 6 ? 16 << m : m << 8) of the tail block.
        const gfx10_swizzle::Surface& b = c.mip[0];
        std::uint32_t pitch = b.block_w, rows = b.block_h;
        if (log2_block % 2 == 0) pitch >>= 1;
        else rows >>= 1;
        const std::uint32_t micro_log2 = 8 - std::uint32_t(gfx10_swizzle::log2_of(element_bytes));
        const std::uint32_t micro_w = 1u << ((micro_log2 + 1) / 2), micro_h = 1u << (micro_log2 - (micro_log2 + 1) / 2);
        const std::uint32_t max_in_tail = log2_block <= 11 ? 1 + (1u << (log2_block - 9)) : log2_block - 4;
        for (std::uint32_t i = c.first_tail; i < mips; ++i) {
            const std::uint32_t k = max_in_tail - 1 - (i - c.first_tail);
            Mip& m = L.mip[i];
            m = Mip{};
            m.in_tail = true;
            m.offset = k > 6 ? 16u << k : k << 8;
            m.width = c.mip[i].width;
            m.height = c.mip[i].height;
            m.pitch = pitch;
            m.rows = rows;
            m.slice_size = std::uint64_t(pitch) * rows * element_bytes;
            m.alignment = 256;
            pitch = pitch / 2 > micro_w ? pitch / 2 : micro_w;
            rows = rows / 2 > micro_h ? rows / 2 : micro_h;
        }
    }
    L.valid = true;
    return true;
}

// Byte offset of element (x, y) of `mip` in array slice `slice`; false outside the texture or for a mode without
// element addresses.
inline bool element_offset(const Layout& L, std::uint32_t mip, std::uint32_t x, std::uint32_t y, std::uint32_t slice,
                           std::uint64_t& at) {
    if (!L.valid || !addressable(L.mode) || mip >= L.mips || slice >= L.slices) return false;
    const gfx10_swizzle::Surface& s = L.chain.mip[mip];
    if (x >= s.width || y >= s.height) return false;
    const std::uint64_t base = std::uint64_t(slice) * L.slice_size;
    if (mip < L.first_tail) at = base + L.chain.offset[mip] + gfx10_swizzle::offset(s, x, y);
    else at = base + s.x_offset[L.chain.x0[mip] + x] + s.y_offset[L.chain.y0[mip] + y];
    return true;
}

// Copies one subresource between the tiled bytes at `tiled` (the texture's start, L.size bytes) and linear rows of
// its width, `row_pitch` bytes apart. False for a mode without element addresses or a row pitch below a row.
inline bool copy(const Layout& L, std::uint8_t* tiled, std::uint32_t mip, std::uint32_t slice, std::uint8_t* linear,
                 std::size_t row_pitch, bool into) {
    if (!L.valid || !addressable(L.mode) || mip >= L.mips || slice >= L.slices || !tiled || !linear) return false;
    const gfx10_swizzle::Surface& s = L.chain.mip[mip];
    const std::size_t bpe = L.element_bytes;
    if (row_pitch < std::size_t(s.width) * bpe) return false;
    for (std::uint32_t y = 0; y < s.height; ++y)
        for (std::uint32_t x = 0; x < s.width; ++x) {
            std::uint64_t at = 0;
            element_offset(L, mip, x, y, slice, at);
            std::uint8_t* l = linear + std::size_t(y) * row_pitch + std::size_t(x) * bpe;
            if (into) std::memcpy(tiled + at, l, bpe);
            else std::memcpy(l, tiled + at, bpe);
        }
    return true;
}

}  // namespace pl6::xg_tiled
