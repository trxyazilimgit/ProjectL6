#pragma once

// Element addresses of GFX10.3 (RDNA2, the Xbox Series GPU) 2D textures of one mip in the swizzle modes without a
// pipe/bank XOR: linear, SW_256B_S/D, SW_4KB_S/D and SW_64KB_S/D. A console title names these by the resource
// description's Layout word, 0x100 | the mode (d3d12/xs/xg_xs.cpp: "set to 0x100 | mode by the title"): 0x100 linear,
// 0x102 SW_256B_D, 0x105 SW_4KB_S, 0x10a SW_64KB_D. Textures the title loads from disk keep the layout they were
// baked in, and the PC image needs them as linear rows.
//
// The rules are AMD's address library (addrlib, MIT, as shipped in Mesa src/amd/addrlib): blocks of 2^n bytes laid
// out row-major over the padded surface (ComputeThinBlockDimension gives their size in elements), and inside a block
// the 256-byte micro tile patterns GFX10_SW_256_S_RBPLUS / GFX10_SW_256_D_RBPLUS (gfx10SwizzlePattern.h), the larger
// blocks taking address bits 8 and up from Y and X in turn. The way these are put together follows VIctory
// (Marvisak, GPL-3, crates/victory-formats/src/texture.rs): ideas only, no code taken. A one-mip texture has no mip
// tail (addrlib places a tail only in a chain), so mip 0 starts at offset 0.

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace pl6::gfx10_swizzle {

enum Mode : std::uint32_t {
    linear = 0,
    sw_256b_s = 1,
    sw_256b_d = 2,
    sw_4kb_s = 5,
    sw_4kb_d = 6,
    sw_64kb_s = 9,
    sw_64kb_d = 10,
};

// log2 of the block size in bytes, or 0 when the mode is not one of the above.
constexpr std::uint32_t block_log2(std::uint32_t mode) {
    switch (mode) {
    case sw_256b_s:
    case sw_256b_d: return 8;
    case sw_4kb_s:
    case sw_4kb_d: return 12;
    case sw_64kb_s:
    case sw_64kb_d: return 16;
    default: return 0;
    }
}

constexpr bool supported(std::uint32_t mode) { return mode == linear || block_log2(mode) != 0; }

constexpr int log2_of(std::uint32_t v) {
    int n = 0;
    while (v > 1) v >>= 1, ++n;
    return n;
}

// The micro tile patterns, by log2 of the element size: for address bits 0..7, the coordinate bit they take,
// 'x'/'y' and the bit's index; "--" for bits inside an element.
inline constexpr const char* kMicroS[5] = {"x0x1x2x3y0y1y2y3", "--x0x1x2y0y1y2x3", "----x0x1y0y1y2x2",
                                           "------x0y0y1x1x2", "--------y0y1x0x1"};
inline constexpr const char* kMicroD[5] = {"x0x1x2y1y0y2x3y3", "--x0x1x2y0y1y2x3", "----x0x1y0y1x2y2",
                                           "------x0y0x1x2y1", "--------x0y0x1y1"};

// A 2D surface of one mip: its blocks' size in elements and, for every X and Y inside a block, the byte offset that
// coordinate contributes (the two add up: no XOR).
struct Surface {
    std::uint32_t mode = linear;
    std::uint32_t element_bytes = 0;
    std::uint32_t width = 0, height = 0;  // in elements (texels, or 4x4 blocks of a compressed format)
    std::uint32_t block_w = 0, block_h = 0;
    std::uint32_t pitch = 0, rows = 0;  // padded to whole blocks (linear: the row is padded to 256 bytes)
    std::uint64_t size = 0;             // bytes the surface takes at the title's address
    std::uint32_t x_offset[256] = {};   // 64 KiB blocks of one-byte elements are 256 wide at most
    std::uint32_t y_offset[256] = {};
    bool valid = false;
};

// False for an element size that is not 1, 2, 4, 8 or 16 bytes, or a mode not listed above.
inline bool describe(std::uint32_t mode, std::uint32_t element_bytes, std::uint32_t width, std::uint32_t height,
                     Surface& s) {
    s = Surface{};
    if (!supported(mode) || !width || !height || element_bytes == 0 || element_bytes > 16 ||
        (element_bytes & (element_bytes - 1)))
        return false;
    s.mode = mode;
    s.element_bytes = element_bytes;
    s.width = width;
    s.height = height;
    const int e = log2_of(element_bytes);
    if (mode == linear) {
        const std::uint32_t row_bytes = (width * element_bytes + 255u) & ~255u;  // xg_xs's kRowAlign
        s.pitch = row_bytes / element_bytes;
        s.rows = height;
        s.block_w = s.block_h = 1;
        s.size = std::uint64_t(row_bytes) * height;
        s.valid = true;
        return true;
    }
    const std::uint32_t log2_block = block_log2(mode);
    // ComputeThinBlockDimension (one sample): the block's elements split with the extra bit going to the width.
    const std::uint32_t elements_log2 = log2_block - std::uint32_t(e);
    const std::uint32_t w_log2 = (elements_log2 + 1) / 2;
    s.block_w = 1u << w_log2;
    s.block_h = 1u << (elements_log2 - w_log2);
    s.pitch = (width + s.block_w - 1) / s.block_w * s.block_w;
    s.rows = (height + s.block_h - 1) / s.block_h * s.block_h;
    s.size = std::uint64_t(s.pitch) * s.rows * element_bytes;
    // The address bit each coordinate bit lands on.
    std::uint32_t x_bit[8] = {}, y_bit[8] = {};
    int x_bits = 0, y_bits = 0;
    const bool display = mode == sw_256b_d || mode == sw_4kb_d || mode == sw_64kb_d;
    const char* micro = display ? kMicroD[e] : kMicroS[e];
    for (std::uint32_t bit = 0; bit < 8; ++bit) {
        const char axis = micro[2 * bit];
        const int index = micro[2 * bit + 1] - '0';
        if (axis == 'x') x_bit[index] = bit, x_bits = index + 1 > x_bits ? index + 1 : x_bits;
        if (axis == 'y') y_bit[index] = bit, y_bits = index + 1 > y_bits ? index + 1 : y_bits;
    }
    for (std::uint32_t bit = 8, turn = 0; bit < log2_block; ++bit, ++turn) {
        if (turn % 2 == 0) y_bit[y_bits++] = bit;
        else x_bit[x_bits++] = bit;
    }
    if ((1u << x_bits) != s.block_w || (1u << y_bits) != s.block_h) return false;  // never: the tables agree
    for (std::uint32_t x = 0; x < s.block_w; ++x) {
        std::uint32_t o = 0;
        for (int i = 0; i < x_bits; ++i) o |= ((x >> i) & 1u) << x_bit[i];
        s.x_offset[x] = o;
    }
    for (std::uint32_t y = 0; y < s.block_h; ++y) {
        std::uint32_t o = 0;
        for (int i = 0; i < y_bits; ++i) o |= ((y >> i) & 1u) << y_bit[i];
        s.y_offset[y] = o;
    }
    s.valid = true;
    return true;
}

// The byte offset of element (x, y) at the title's address.
inline std::uint64_t offset(const Surface& s, std::uint32_t x, std::uint32_t y) {
    if (s.mode == linear) return (std::uint64_t(y) * s.pitch + x) * s.element_bytes;
    const std::uint32_t block_bytes = s.block_w * s.block_h * s.element_bytes;
    const std::uint64_t block = std::uint64_t(y / s.block_h) * (s.pitch / s.block_w) + x / s.block_w;
    return block * block_bytes + s.x_offset[x % s.block_w] + s.y_offset[y % s.block_h];
}

// Copies the surface at `tiled` (s.size bytes) into rows of `width` elements, `row_pitch` bytes apart.
inline void detile(const Surface& s, const std::uint8_t* tiled, std::uint8_t* rows, std::size_t row_pitch) {
    const std::uint32_t bpe = s.element_bytes;
    for (std::uint32_t y = 0; y < s.height; ++y) {
        std::uint8_t* out = rows + y * row_pitch;
        if (s.mode == linear) {
            std::memcpy(out, tiled + std::uint64_t(y) * s.pitch * bpe, std::size_t(s.width) * bpe);
            continue;
        }
        for (std::uint32_t x = 0; x < s.width; ++x) std::memcpy(out + std::size_t(x) * bpe, tiled + offset(s, x, y), bpe);
    }
}

// A mip chain of one array slice (addrlib Gfx10Lib::ComputeSurfaceInfoMacroTiled, GetMipTailDim,
// GetMaxNumMipsInTail, GetMipStartPos). The mips are laid out from the smallest up: when the chain has a mip tail
// (the small mips sharing one block), that block comes first, at offset 0, then the other mips from the largest
// index down, each padded to whole blocks, mip 0 last. A mip is in the tail when its size in elements fits the
// tail's (the block with its width halved for an even block size log2, its height for an odd one) and no more than
// the block's maximum of mips are left to the end of the chain; 256-byte blocks have no tail. A tail mip m places
// (m = max - 1 - its index in the tail) at byte (m > 6 ? 16 << m : m << 8) of the block, which names its start
// element through the block's address bits: X from bits 9, 11, 13.., Y from 8, 10, 12.. in 256-byte micro tiles
// (swapped for an odd block size log2). Linear chains are not described (false).
inline constexpr std::uint32_t kMaxMips = 16;

struct Chain {
    Surface mip[kMaxMips];                               // each mip on its own (size, padding, the block's tables)
    std::uint64_t offset[kMaxMips] = {};                 // bytes from the slice's start to the mip's first block
    std::uint32_t x0[kMaxMips] = {}, y0[kMaxMips] = {};  // a tail mip's first element inside the tail block
    std::uint32_t mips = 0;
    std::uint32_t first_tail = 0;  // == mips: no tail
    std::uint64_t slice_size = 0;  // bytes of one array slice's chain
    bool valid = false;
};

// `width`, `height`: mip 0 in texels; `block`: texels per element side (4 for BCn, else 1).
inline bool describe_chain(std::uint32_t mode, std::uint32_t element_bytes, std::uint32_t block, std::uint32_t width,
                           std::uint32_t height, std::uint32_t mips, Chain& c) {
    c = Chain{};
    if (mode == linear || !supported(mode) || mips == 0 || mips > kMaxMips || block == 0) return false;
    // A mip's elements as its data has them (texels halved rounding down, then whole elements) and as addrlib places
    // it (mip 0's elements halved rounding up, ShiftCeil): the second can be one more for odd sizes, and decides the
    // padding and the tail (tools/tex_headers.py compact_surface_layout, 0 mismatches over the measured corpus).
    const auto elements = [&](std::uint32_t texels, std::uint32_t mip) {
        const std::uint32_t t = (texels >> mip) ? (texels >> mip) : 1u;
        return (t + block - 1) / block;
    };
    const auto placed = [&](std::uint32_t texels, std::uint32_t mip) {
        const std::uint32_t e = (texels + block - 1) / block;
        const std::uint32_t p = std::uint32_t((std::uint64_t(e) + (std::uint64_t(1) << mip) - 1) >> mip);
        return p ? p : 1u;
    };
    std::uint32_t placed_w[kMaxMips] = {}, placed_h[kMaxMips] = {};
    for (std::uint32_t i = 0; i < mips; ++i) {
        placed_w[i] = placed(width, i);
        placed_h[i] = placed(height, i);
        if (!describe(mode, element_bytes, placed_w[i], placed_h[i], c.mip[i])) return false;
        c.mip[i].width = elements(width, i);
        c.mip[i].height = elements(height, i);
    }
    const Surface& b = c.mip[0];
    const std::uint32_t log2_block = block_log2(mode);
    const std::uint64_t block_bytes = std::uint64_t(1) << log2_block;
    std::uint32_t tail_w = b.block_w, tail_h = b.block_h;
    if (log2_block % 2 == 0) tail_w >>= 1;
    else tail_h >>= 1;
    std::uint32_t max_in_tail = 0;
    if (log2_block > 8) max_in_tail = log2_block <= 11 ? 1 + (1u << (log2_block - 9)) : log2_block - 4;
    c.mips = mips;
    c.first_tail = mips;
    for (std::uint32_t i = 0; i < mips; ++i)
        if (mips > 1 && placed_w[i] <= tail_w && placed_h[i] <= tail_h && mips - i <= max_in_tail) {
            c.first_tail = i;
            break;
        }
    // The 256-byte micro tile's size in elements: the unit of a tail mip's start.
    const std::uint32_t micro_log2 = 8 - std::uint32_t(log2_of(element_bytes));
    const std::uint32_t micro_w = 1u << ((micro_log2 + 1) / 2), micro_h = 1u << (micro_log2 - (micro_log2 + 1) / 2);
    for (std::uint32_t i = c.first_tail; i < mips; ++i) {
        const std::uint32_t m = max_in_tail - 1 - (i - c.first_tail);
        const std::uint32_t at = m > 6 ? 16u << m : m << 8;
        std::uint32_t x = 0, y = 0;
        for (std::uint32_t k = 0; k < 6; ++k) {
            x |= ((at >> (9 + 2 * k)) & 1u) << k;
            y |= ((at >> (8 + 2 * k)) & 1u) << k;
        }
        if (log2_block % 2) {
            const std::uint32_t t = x;
            x = y;
            y = t;
        }
        c.x0[i] = x * micro_w;
        c.y0[i] = y * micro_h;
        if (c.x0[i] + c.mip[i].width > b.block_w || c.y0[i] + c.mip[i].height > b.block_h) return false;
        c.offset[i] = 0;
    }
    std::uint64_t at = c.first_tail < mips ? block_bytes : 0;
    for (std::uint32_t i = c.first_tail; i-- > 0;) {
        c.offset[i] = at;
        at += c.mip[i].size;
    }
    c.slice_size = at;
    c.valid = true;
    return true;
}

// Copies mip `i` of the slice at `slice` (c.slice_size bytes) into rows of its width, `row_pitch` bytes apart.
inline void detile_mip(const Chain& c, std::uint32_t i, const std::uint8_t* slice, std::uint8_t* rows,
                       std::size_t row_pitch) {
    const Surface& s = c.mip[i];
    if (i < c.first_tail) {
        detile(s, slice + c.offset[i], rows, row_pitch);
        return;
    }
    const std::uint32_t bpe = s.element_bytes;
    for (std::uint32_t y = 0; y < s.height; ++y)
        for (std::uint32_t x = 0; x < s.width; ++x)
            std::memcpy(rows + y * row_pitch + std::size_t(x) * bpe,
                        slice + s.x_offset[c.x0[i] + x] + s.y_offset[c.y0[i] + y], bpe);
}

}  // namespace pl6::gfx10_swizzle
