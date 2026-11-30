// xg_xs.dll: the console's texture layout library (XGCreateTextureComputer, XGSuggestSwizzleMode).
//
// What the retail executable (build A) shows, measured from its call sites:
//   * The description it passes is a D3D12_RESOURCE_DESC (0x38 bytes) built at RVA 0x4ecc7f0: Dimension (2 = 1D,
//     3 = 2D, 4 = 3D), Alignment 0, Width, Height, DepthOrArraySize, MipLevels, DXGI format, SampleDesc, Layout (+0x2c,
//     filled by XGSuggestSwizzleMode(desc, 0, &desc.Layout) or set to 0x100 | mode by the title) and Flags (+0x30).
//   * XGCreateTextureComputer(desc, &computer) returns an object whose table the title calls at
//     +0x08 (Release, after every use), +0x10 (GetResourceLayout(layout*), RVA 0x979c9f and 0x5121a84),
//     +0x40 (CopyIntoSubresource(base, plane, subresource, linear data, row pitch, slice pitch), RVA 0x16f71fb) and
//     +0x50 (the arguments of ID3D12Device::GetResourceTiling, RVA 0x344283, only for reserved resources).
//   * The layout it reads: a 0x18-byte header, then up to four planes of 0x6c8 bytes (copied whole at RVA 0x5121aa9),
//     each a 0x38-byte header and fifteen 0x70-byte mip records; the title reads a mip's +0x00 (size), +0x10 (2D
//     slice size) and +0x1c (row pitch) (RVA 0x979ca5).
//
// What this is: a LINEAR layout. Every resource this runtime makes is read back by this runtime's own D3D12 layer, so
// the layout only has to agree with itself; XGSuggestSwizzleMode suggests mode 0 (0x100 | SW_LINEAR) to say so.
// Rows are padded to 256 bytes and subresources to 512 (D3D12's placed-footprint rules), mips follow each other and
// a mip holds all its array slices. ASSUMPTION: the field names of the 0x38-byte plane header and of the mip record
// past +0x1c follow the Xbox One XDK's XG_PLANE_LAYOUT / XG_MIPLEVEL_LAYOUT order; the title is not seen reading them.
// Methods the title is not seen calling log their slot and return E_NOTIMPL (slots 3-6: see xg_texel_offset).
//
// PROJECTL6_XG_TILED=1 (off by default until a run proves it): the CONSOLE's layout instead (d3d12/xs/xg_tiled_layout.h,
// AMD addrlib's GFX10 mip chain with its mip tail). The title derives the byte ranges it streams a texture's mips into
// from this layout (its chunk reads, 0x4ffd520, assert when a range starts inside a compressed chunk); with the linear
// sizes those ranges are not the ones the data was packed for. The description's Layout word is honoured (0 = the
// suggested mode, 1 = linear, 0x100 | mode), XGSuggestSwizzleMode gives the console's rule (linear for 1D, SW_64KB_Z_X
// for depth, SW_64KB_R_X for render targets, else SW_4KB_S), copies, element offsets and the 64 KiB tiling use the
// tiled addresses, and the runtime detiles such textures where it reads them (d3d12/vk/device_vk.cpp: the title
// layout watch, mapped-texture mirrors). The rule and the reported records follow VIctory (Marvisak, GPL-3,
// crates/victory-hle/src/modules/xg.rs): behaviour only, no code taken. Linear-mode, 3D, multisampled and 12-byte
// textures keep the linear layout above.
#include "../../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <cstddef>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>

#include "../../loader/shims.h"
#include "xg_xs.h"
#include "xg_tiled_layout.h"

namespace {

struct FormatShape {
    std::uint32_t block_bytes;  // bytes per element (a pixel, or a 4x4 block)
    std::uint32_t block_dim;    // 1, or 4 for block-compressed formats
};

FormatShape format_shape(std::uint32_t f) {
    if (f >= 1 && f <= 4) return {16, 1};
    if (f >= 5 && f <= 8) return {12, 1};
    if (f >= 9 && f <= 22) return {8, 1};
    if (f >= 23 && f <= 47) return {4, 1};
    if (f >= 48 && f <= 59) return {2, 1};
    if (f >= 60 && f <= 66) return {1, 1};
    if (f >= 67 && f <= 69) return {4, 1};
    if ((f >= 70 && f <= 72) || (f >= 79 && f <= 81)) return {8, 4};             // BC1, BC4
    if ((f >= 73 && f <= 78) || (f >= 82 && f <= 84) || (f >= 94 && f <= 99)) return {16, 4};  // BC2/3/5/6H/7
    if (f == 85 || f == 86 || f == 115) return {2, 1};
    if (f >= 87 && f <= 93) return {4, 1};
    return {4, 1};
}

constexpr std::uint64_t kRowAlign = 256;          // D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
constexpr std::uint64_t kSubresourceAlign = 512;  // D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT
constexpr std::uint64_t kResourceAlign = 64 * 1024;
constexpr std::uint32_t kMaxMips = 15;

bool tiled_enabled() {
    static const bool on = [] {
        char v[8] = {};
        const bool yes = pl6_env::GetA("PROJECTL6_XG_TILED", v, sizeof v) && v[0] == '1';
        if (yes) std::fprintf(stderr, "[rt] xg_xs: PROJECTL6_XG_TILED=1: texture layouts are the console's GFX10 tiled ones\n");
        return yes;
    }();
    return on;
}

// Formats whose element size format_shape knows (not planar video formats or unknown ones), 1/2/4/8/16 bytes.
bool tiled_format(std::uint32_t f) {
    if (f >= 5 && f <= 8) return false;  // 12-byte elements: no GFX10 pattern here
    return (f >= 1 && f <= 99) || f == 115;
}

std::uint64_t align_up(std::uint64_t v, std::uint64_t a) { return (v + a - 1) / a * a; }

#pragma pack(push, 1)
struct MipRecord {  // 0x70 bytes
    std::uint64_t size_bytes;          // +0x00 (all slices)
    std::uint64_t offset_bytes;        // +0x08
    std::uint64_t slice2d_size_bytes;  // +0x10
    std::uint32_t pitch_pixels;        // +0x18
    std::uint32_t pitch_bytes;         // +0x1c
    std::uint32_t alignment_bytes;     // +0x20
    std::uint32_t padded_width;        // +0x24
    std::uint32_t padded_height;       // +0x28
    std::uint32_t padded_depth;        // +0x2c
    std::uint32_t width_elements;      // +0x30
    std::uint32_t height_elements;     // +0x34
    std::uint32_t depth_or_array;      // +0x38
    std::uint32_t sample_count;        // +0x3c
    std::uint32_t tile_mode;           // +0x40
    std::uint8_t rest[0x70 - 0x44];
};
struct PlaneLayout {  // 0x6c8 bytes
    std::uint32_t usage;                 // +0x00
    std::uint32_t pad0;
    std::uint64_t size_bytes;            // +0x08
    std::uint64_t base_offset_bytes;     // +0x10
    std::uint64_t base_alignment_bytes;  // +0x18
    std::uint32_t bytes_per_element;     // +0x20
    std::uint8_t rest[0x38 - 0x24];
    MipRecord mip[kMaxMips];
};
struct ResourceLayout {  // what GetResourceLayout writes: 0x18 + 4 planes (+ a dimension word)
    std::uint64_t size_bytes;
    std::uint64_t base_alignment_bytes;
    std::uint32_t mip_levels;
    std::uint32_t planes;
    PlaneLayout plane[4];
    std::uint32_t dimension;
};
#pragma pack(pop)
static_assert(sizeof(MipRecord) == 0x70);
static_assert(sizeof(PlaneLayout) == 0x6c8);
static_assert(offsetof(ResourceLayout, plane) == 0x18);

struct Computer;
using Slot = std::uintptr_t (*)(Computer*, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t,
                                std::uintptr_t, std::uintptr_t);

struct Computer {
    void* const* vtable;
    std::atomic<long> refs{1};
    D3D12_RESOURCE_DESC desc{};
    ResourceLayout layout{};
    std::uint32_t array_slices = 1;  // slices that are subresources (1 for 3D)
    pl6::xg_tiled::Layout* tiled = nullptr;  // PROJECTL6_XG_TILED: the console layout, or null (linear)
    ~Computer() { delete tiled; }
};

// The swizzle mode the console's XGSuggestSwizzleMode gives this description.
std::uint32_t suggested_mode(const D3D12_RESOURCE_DESC& d) {
    return pl6::xg_tiled::suggested_mode(static_cast<std::uint32_t>(d.Dimension), static_cast<std::uint32_t>(d.Flags));
}

// The mode a description's Layout word names (0: the suggested one, 1: row major), or -1 for a word that is neither.
int layout_mode(const D3D12_RESOURCE_DESC& d) {
    const auto word = static_cast<std::uint32_t>(d.Layout);
    if (word == 0) return int(suggested_mode(d));
    if (word == 1) return 0;
    if ((word & ~0xffu) == pl6::xg_tiled::kSwizzled) return int(word & 0xff);
    return -1;
}

// The mode a tail mip is reported in (VIctory: the 256-byte mode of its kind; 3 for the render kind; Z itself).
std::uint32_t tail_mode(std::uint32_t mode) {
    switch (mode) {
    case 2: case 6: case 10: case 18: case 22: case 26: return 2;
    case 23: case 27: return 3;
    case 24: return 24;
    default: return 1;
    }
}

// The console layout for `d`, or null when it is linear or not described here (3D, multisampled, 12-byte or unknown
// formats): those keep the linear layout. `why` says which (null for a linear Layout word).
pl6::xg_tiled::Layout* make_tiled(const D3D12_RESOURCE_DESC& d, std::uint32_t mips, const char*& why) {
    why = nullptr;
    const int mode = layout_mode(d);
    if (mode <= 0) {
        why = mode < 0 ? "an unknown Layout word" : nullptr;
        return nullptr;
    }
    if (d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D) why = "3D";
    else if (d.SampleDesc.Count > 1) why = "multisampled";
    else if (!tiled_format(static_cast<std::uint32_t>(d.Format))) why = "format";
    else if (!pl6::xg_tiled::block_log2_of(std::uint32_t(mode))) why = "unknown swizzle mode";
    else if (d.Width > 16384 || d.Height > 16384) why = "too large";
    if (why) return nullptr;
    const FormatShape shape = format_shape(static_cast<std::uint32_t>(d.Format));
    auto* t = new (std::nothrow) pl6::xg_tiled::Layout;
    if (!t) return nullptr;
    const std::uint32_t slices = std::max<std::uint32_t>(d.DepthOrArraySize, 1);
    if (!pl6::xg_tiled::build(std::uint32_t(mode), shape.block_bytes, shape.block_dim, std::uint32_t(d.Width),
                                  std::max<std::uint32_t>(d.Height, 1), slices, mips, *t)) {
        delete t;
        why = "no GFX10 layout";
        return nullptr;
    }
    return t;
}

void build_layout(Computer& c) {
    const D3D12_RESOURCE_DESC& d = c.desc;
    const FormatShape shape = format_shape(static_cast<std::uint32_t>(d.Format));
    std::uint32_t mips = d.MipLevels;
    const std::uint64_t largest = std::max<std::uint64_t>({d.Width, d.Height, d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? d.DepthOrArraySize : 1u});
    std::uint32_t full = 1;
    while ((largest >> full) > 0) ++full;
    if (!mips || mips > full) mips = full;
    mips = std::min(mips, kMaxMips);
    const bool is3d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    c.array_slices = is3d ? 1u : std::max<std::uint32_t>(d.DepthOrArraySize, 1);
    ResourceLayout& L = c.layout;
    L = {};
    L.mip_levels = mips;
    L.planes = 1;
    L.base_alignment_bytes = kResourceAlign;
    L.dimension = static_cast<std::uint32_t>(d.Dimension);
    PlaneLayout& P = L.plane[0];
    P.base_alignment_bytes = kResourceAlign;
    P.bytes_per_element = shape.block_bytes;
    if (tiled_enabled()) {
        const char* why = nullptr;
        delete c.tiled;
        c.tiled = make_tiled(d, mips, why);
        if (why) {
            static std::atomic<unsigned> shown{0};
            if (shown.fetch_add(1, std::memory_order_relaxed) < 16)
                std::fprintf(stderr, "[rt] xg_xs: dimension %d %llux%ux%u mips %u format %u layout 0x%x keeps the linear "
                             "layout (%s)\n", int(d.Dimension), static_cast<unsigned long long>(d.Width), d.Height,
                             unsigned(d.DepthOrArraySize), mips, unsigned(d.Format), unsigned(d.Layout), why);
        }
    }
    if (const pl6::xg_tiled::Layout* t = c.tiled) {
        // As the console reports it (VIctory): a mip's size and 2D slice size are one array slice's, its offset is
        // in slice 0 (a tail mip's: its place in the tail block, which is the slice's first), the slices follow each
        // other a whole chain apart.
        L.size_bytes = t->size;
        L.base_alignment_bytes = t->alignment;
        P.size_bytes = t->size;
        P.base_alignment_bytes = t->alignment;
        for (std::uint32_t m = 0; m < mips; ++m) {
            const pl6::xg_tiled::Mip& tm = t->mip[m];
            MipRecord& r = P.mip[m];
            r.offset_bytes = tm.offset;
            r.slice2d_size_bytes = tm.slice_size;
            r.size_bytes = tm.slice_size;
            r.pitch_bytes = tm.pitch * shape.block_bytes;
            r.pitch_pixels = tm.pitch * shape.block_dim;
            r.alignment_bytes = tm.alignment;
            r.padded_width = tm.pitch;
            r.padded_height = tm.rows;
            r.padded_depth = c.array_slices;
            r.width_elements = tm.width;
            r.height_elements = tm.height;
            r.depth_or_array = c.array_slices;
            r.sample_count = 1;
            r.tile_mode = tm.in_tail ? tail_mode(t->mode) : t->mode;
        }
        return;
    }
    const std::uint32_t samples = std::max<std::uint32_t>(d.SampleDesc.Count, 1);
    std::uint64_t offset = 0;
    for (std::uint32_t m = 0; m < mips; ++m) {
        const std::uint64_t w = std::max<std::uint64_t>(d.Width >> m, 1);
        const std::uint32_t h = std::max<std::uint32_t>(d.Height >> m, 1);
        const std::uint32_t z = is3d ? std::max<std::uint32_t>(d.DepthOrArraySize >> m, 1) : c.array_slices;
        const std::uint32_t we = static_cast<std::uint32_t>((w + shape.block_dim - 1) / shape.block_dim);
        const std::uint32_t he = (h + shape.block_dim - 1) / shape.block_dim;
        const std::uint64_t pitch = align_up(std::uint64_t{we} * shape.block_bytes * samples, kRowAlign);
        const std::uint64_t slice = align_up(pitch * he, kSubresourceAlign);
        MipRecord& r = P.mip[m];
        r.offset_bytes = offset;
        r.slice2d_size_bytes = slice;
        r.size_bytes = slice * z;
        r.pitch_bytes = static_cast<std::uint32_t>(pitch);
        r.pitch_pixels = static_cast<std::uint32_t>(pitch / shape.block_bytes / samples * shape.block_dim);
        r.alignment_bytes = static_cast<std::uint32_t>(kSubresourceAlign);
        r.padded_width = static_cast<std::uint32_t>(pitch / shape.block_bytes / samples);
        r.padded_height = he;
        r.padded_depth = z;
        r.width_elements = we;
        r.height_elements = he;
        r.depth_or_array = z;
        r.sample_count = samples;
        r.tile_mode = 0;  // linear
        offset += r.size_bytes;
    }
    P.size_bytes = align_up(offset, kResourceAlign);
    L.size_bytes = P.size_bytes;
}

std::uintptr_t xg_addref(Computer* c, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t,
                         std::uintptr_t) {
    return static_cast<std::uintptr_t>(++c->refs);
}

std::uintptr_t xg_release(Computer* c, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t,
                          std::uintptr_t) {
    const long left = --c->refs;
    if (!left) delete c;
    return static_cast<std::uintptr_t>(left);
}

std::uintptr_t hr(HRESULT h) { return static_cast<std::uintptr_t>(static_cast<std::uint32_t>(h)); }

// +0x10: GetResourceLayout(layout*).
std::uintptr_t xg_get_resource_layout(Computer* c, std::uintptr_t out, std::uintptr_t, std::uintptr_t, std::uintptr_t,
                                      std::uintptr_t, std::uintptr_t) {
    if (!out) return hr(E_POINTER);
    std::memcpy(reinterpret_cast<void*>(out), &c->layout, sizeof(c->layout));
    return hr(S_OK);
}

// Copies one subresource between the layout at `tiled` and linear rows (`row_pitch`, `slice_pitch` apart).
HRESULT copy_subresource(Computer* c, std::uint8_t* tiled, std::uint32_t plane, std::uint32_t subresource,
                         std::uint8_t* linear, std::uint32_t row_pitch, std::uint32_t slice_pitch, bool into) {
    if (!tiled || !linear || plane != 0) return E_INVALIDARG;
    const std::uint32_t mips = c->layout.mip_levels;
    const std::uint32_t mip = subresource % mips;
    const std::uint32_t slice = subresource / mips;
    if (slice >= c->array_slices) return E_INVALIDARG;
    if (const pl6::xg_tiled::Layout* t = c->tiled) {
        if (!pl6::xg_tiled::addressable(t->mode)) {
            static std::atomic<unsigned> shown{0};
            if (shown.fetch_add(1, std::memory_order_relaxed) < 8)
                std::fprintf(stderr, "[rt] xg_xs: a copy %s a texture in swizzle mode %u (pipe/bank XOR) is not "
                             "supported; E_NOTIMPL\n", into ? "into" : "out of", t->mode);
            return E_NOTIMPL;
        }
        const auto& s = t->chain.mip[mip];
        const std::size_t row = row_pitch ? row_pitch : std::size_t(s.width) * t->element_bytes;
        return pl6::xg_tiled::copy(*t, tiled, mip, slice, linear, row, into) ? S_OK : E_INVALIDARG;
    }
    const MipRecord& r = c->layout.plane[0].mip[mip];
    const bool is3d = c->desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    const std::uint32_t depth = is3d ? r.depth_or_array : 1;
    const std::uint64_t row_bytes = std::uint64_t{r.width_elements} * c->layout.plane[0].bytes_per_element *
                                    std::max<std::uint32_t>(r.sample_count, 1);
    const std::uint64_t copy = std::min<std::uint64_t>(row_bytes, row_pitch ? row_pitch : row_bytes);
    std::uint8_t* base = tiled + r.offset_bytes + (is3d ? 0 : std::uint64_t{slice} * r.slice2d_size_bytes);
    for (std::uint32_t z = 0; z < depth; ++z) {
        for (std::uint32_t y = 0; y < r.height_elements; ++y) {
            std::uint8_t* t = base + std::uint64_t{z} * r.slice2d_size_bytes + std::uint64_t{y} * r.pitch_bytes;
            std::uint8_t* l = linear + std::uint64_t{z} * slice_pitch + std::uint64_t{y} * row_pitch;
            if (into) std::memcpy(t, l, copy);
            else std::memcpy(l, t, copy);
        }
    }
    return S_OK;
}

// +0x40: CopyIntoSubresource(tiled base, plane, subresource, linear data, row pitch, slice pitch).
std::uintptr_t xg_copy_into(Computer* c, std::uintptr_t base, std::uintptr_t plane, std::uintptr_t sub,
                            std::uintptr_t linear, std::uintptr_t row_pitch, std::uintptr_t slice_pitch) {
    return hr(copy_subresource(c, reinterpret_cast<std::uint8_t*>(base), static_cast<std::uint32_t>(plane),
                               static_cast<std::uint32_t>(sub), reinterpret_cast<std::uint8_t*>(linear),
                               static_cast<std::uint32_t>(row_pitch), static_cast<std::uint32_t>(slice_pitch), true));
}

// +0x48: CopyFromSubresource(linear data, plane, subresource, tiled base, row pitch, slice pitch). ASSUMPTION: the
// mirror of +0x40 (not seen called).
// PROJECTL6_XG_TILED: VIctory's order instead, (linear data, plane, subresource, sample, tiled base, row pitch, depth
// pitch).
std::uintptr_t xg_copy_from(Computer* c, std::uintptr_t linear, std::uintptr_t plane, std::uintptr_t sub,
                            std::uintptr_t base, std::uintptr_t row_pitch, std::uintptr_t slice_pitch,
                            std::uintptr_t depth_pitch) {
    static std::atomic<bool> said{false};
    if (!said.exchange(true)) std::fprintf(stderr, "[rt] xg_xs: texture computer slot 9 (CopyFromSubresource) called\n");
    if (c->tiled)
        return hr(copy_subresource(c, reinterpret_cast<std::uint8_t*>(row_pitch), static_cast<std::uint32_t>(plane),
                                   static_cast<std::uint32_t>(sub), reinterpret_cast<std::uint8_t*>(linear),
                                   static_cast<std::uint32_t>(slice_pitch), static_cast<std::uint32_t>(depth_pitch),
                                   false));
    return hr(copy_subresource(c, reinterpret_cast<std::uint8_t*>(base), static_cast<std::uint32_t>(plane),
                               static_cast<std::uint32_t>(sub), reinterpret_cast<std::uint8_t*>(linear),
                               static_cast<std::uint32_t>(row_pitch), static_cast<std::uint32_t>(slice_pitch), false));
}

// +0x50: the arguments of ID3D12Device::GetResourceTiling: (UINT* tiles, D3D12_PACKED_MIP_INFO*, D3D12_TILE_SHAPE*,
// UINT* subresource count (in/out), UINT first, D3D12_SUBRESOURCE_TILING*). The linear layout has no standard tile
// shape, so every mip is reported packed into the resource's 64 KiB tiles.
// PROJECTL6_XG_TILED (VIctory's behaviour): 64 KiB modes only, else E_FAIL as on the console. The mip tail is the
// packed part, tile 0 of each slice; the tilings list the standard mips of every slice in turn, two slices at most
// with a tail and all but the first zeroed (the title reads slice 0 only).
HRESULT tiled_resource_tiling(Computer* c, std::uintptr_t tiles, std::uintptr_t packed, std::uintptr_t shape,
                              std::uintptr_t count, std::uintptr_t first, std::uintptr_t out) {
    const pl6::xg_tiled::Layout& t = *c->tiled;
    constexpr std::uint64_t kTile = 64 * 1024;
    if (t.alignment != kTile) return E_FAIL;
    const std::uint32_t mips = t.mips, standard = t.first_tail;
    const bool tail = standard < mips;
    const std::uint64_t tail_tiles = standard == 0 ? t.slice_size / kTile : tail ? t.mip[standard - 1].offset / kTile : 0;
    if (tiles) *reinterpret_cast<UINT*>(tiles) = static_cast<UINT>(t.size / kTile);
    if (packed) {
        auto* p = reinterpret_cast<D3D12_PACKED_MIP_INFO*>(packed);
        p->NumStandardMips = static_cast<UINT8>(standard);
        p->NumPackedMips = static_cast<UINT8>(mips - standard);
        p->NumTilesForPackedMips = static_cast<UINT>(tail_tiles);
        p->StartTileIndexInOverallResource = 0;
    }
    const auto& b = t.chain.mip[0];
    if (shape) *reinterpret_cast<D3D12_TILE_SHAPE*>(shape) = {b.block_w * t.block, b.block_h * t.block, 1};
    if (count) {
        auto& n = *reinterpret_cast<UINT*>(count);
        const UINT slices = tail ? std::min<UINT>(t.slices, 2) : t.slices;
        const UINT all = standard * slices, start = static_cast<UINT>(first);
        const UINT wanted = std::min<UINT>(start < all ? all - start : 0, n);
        auto* tilings = reinterpret_cast<D3D12_SUBRESOURCE_TILING*>(out);
        for (UINT i = 0; tilings && i < wanted; ++i) {
            const UINT slice = (start + i) / standard, mip = (start + i) % standard;
            const pl6::xg_tiled::Mip& m = t.mip[mip];
            if (tail && slice > 0) tilings[i] = {0, 0, 0, 0};
            else
                tilings[i] = {m.pitch / b.block_w, static_cast<UINT16>(m.rows / b.block_h), 1,
                              static_cast<UINT>((std::uint64_t(slice) * t.slice_size + m.offset) / kTile)};
        }
        n = wanted;
    }
    return S_OK;
}

std::uintptr_t xg_get_resource_tiling(Computer* c, std::uintptr_t tiles, std::uintptr_t packed, std::uintptr_t shape,
                                      std::uintptr_t count, std::uintptr_t first, std::uintptr_t out) {
    if (c->tiled) return hr(tiled_resource_tiling(c, tiles, packed, shape, count, first, out));
    const auto total = static_cast<UINT>(c->layout.size_bytes / kResourceAlign);
    if (tiles) *reinterpret_cast<UINT*>(tiles) = total;
    if (packed) {
        auto* p = reinterpret_cast<D3D12_PACKED_MIP_INFO*>(packed);
        p->NumStandardMips = 0;
        p->NumPackedMips = static_cast<UINT8>(c->layout.mip_levels);
        p->NumTilesForPackedMips = total;
        p->StartTileIndexInOverallResource = 0;
    }
    if (shape) *reinterpret_cast<D3D12_TILE_SHAPE*>(shape) = {0, 0, 0};
    if (count) {
        auto& n = *reinterpret_cast<UINT*>(count);
        const UINT subresources = c->layout.mip_levels * c->array_slices;
        const UINT start = static_cast<UINT>(first);
        const UINT available = start < subresources ? subresources - start : 0;
        n = std::min(n, available);
        auto* tilings = reinterpret_cast<D3D12_SUBRESOURCE_TILING*>(out);
        for (UINT i = 0; tilings && i < n; ++i) tilings[i] = {0, 0, 0, D3D12_PACKED_TILE};
    }
    return hr(S_OK);
}

// Slots +0x18..+0x38 return numbers, not HRESULTs: an E_NOTIMPL there was used as a byte offset. The retail
// executable (build A) calls +0x30 at RVA 0x51df086 as (plane 0, mip, x, y, z or slice, sample 0, bit offset null) and
// reads a 16-bit texel at its data pointer + the result (RVA 0x51df08a): with 0x80004001 back it faulted there (an
// access violation 233 s into the 25.11 run). ASSUMPTION: the order of the Xbox XG texture computer, after
// GetResourceLayout: GetResourceSizeBytes, GetResourceBaseAlignmentBytes, GetMipLevelOffsetBytes(plane, mip),
// GetTexelElementOffsetBytes(plane, mip, x, y, z or slice, sample, bit offset*), GetTexelCoordinate. The offsets are the
// linear layout's (build_layout); X and Y count elements (a pixel, or a 4x4 block).
void note_slot(int n) {
    static std::atomic<unsigned> seen{0};
    const unsigned bit = 1u << n;
    if (!(seen.fetch_or(bit) & bit)) std::fprintf(stderr, "[rt] xg_xs: texture computer slot %d (+0x%x) called\n", n, n * 8);
}

// +0x18: GetResourceSizeBytes().
std::uintptr_t xg_size_bytes(Computer* c, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t,
                             std::uintptr_t, std::uintptr_t) {
    note_slot(3);
    return static_cast<std::uintptr_t>(c->layout.size_bytes);
}

// +0x20: GetResourceBaseAlignmentBytes().
std::uintptr_t xg_base_alignment(Computer* c, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t,
                                 std::uintptr_t, std::uintptr_t) {
    note_slot(4);
    return static_cast<std::uintptr_t>(c->layout.base_alignment_bytes);
}

// +0x28: GetMipLevelOffsetBytes(plane, mip).
std::uintptr_t xg_mip_offset(Computer* c, std::uintptr_t plane, std::uintptr_t mip, std::uintptr_t, std::uintptr_t,
                             std::uintptr_t, std::uintptr_t) {
    note_slot(5);
    if (plane != 0 || mip >= c->layout.mip_levels) return 0;
    return static_cast<std::uintptr_t>(c->layout.plane[0].mip[mip].offset_bytes);
}

// +0x30: GetTexelElementOffsetBytes(plane, mip, x, y, z or slice, sample, UINT* bit offset). Out of range: 0, the
// resource's first byte, rather than an address past it.
std::uintptr_t xg_texel_offset(Computer* c, std::uintptr_t plane, std::uintptr_t mip, std::uintptr_t x,
                               std::uintptr_t y, std::uintptr_t z, std::uintptr_t /*sample*/, std::uint32_t* bit_offset) {
    note_slot(6);
    if (bit_offset) *bit_offset = 0;
    const auto m = static_cast<std::uint32_t>(mip), yy = static_cast<std::uint32_t>(y),
               zz = static_cast<std::uint32_t>(z);
    if (plane != 0 || m >= c->layout.mip_levels) return 0;
    if (const pl6::xg_tiled::Layout* t = c->tiled) {
        std::uint64_t at = 0;
        if (pl6::xg_tiled::element_offset(*t, m, static_cast<std::uint32_t>(x), yy, zz, at))
            return static_cast<std::uintptr_t>(at);
        static std::atomic<unsigned> bad{0};
        if (bad.fetch_add(1, std::memory_order_relaxed) < 8)
            std::fprintf(stderr, "[rt] xg_xs: texel offset of mip %u (%llu, %u, %u) outside the texture or in mode %u "
                         "(no element addresses); 0\n", m, static_cast<unsigned long long>(x), yy, zz, t->mode);
        return 0;
    }
    const MipRecord& r = c->layout.plane[0].mip[m];
    const std::uint64_t xx = static_cast<std::uint32_t>(x);
    if (xx >= r.width_elements || yy >= r.height_elements || zz >= std::max<std::uint32_t>(r.depth_or_array, 1)) {
        static std::atomic<unsigned> bad{0};
        if (bad.fetch_add(1, std::memory_order_relaxed) < 8)
            std::fprintf(stderr, "[rt] xg_xs: texel offset asked outside mip %u (%llu, %u, %u of %ux%ux%u); 0\n", m,
                         static_cast<unsigned long long>(xx), yy, zz, r.width_elements, r.height_elements,
                         r.depth_or_array);
        return 0;
    }
    return static_cast<std::uintptr_t>(r.offset_bytes + std::uint64_t{zz} * r.slice2d_size_bytes +
                                       std::uint64_t{yy} * r.pitch_bytes +
                                       xx * c->layout.plane[0].bytes_per_element * std::max<std::uint32_t>(r.sample_count, 1));
}

template <int N>
std::uintptr_t xg_unknown(Computer*, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t,
                          std::uintptr_t) {
    static std::atomic<bool> said{false};
    if (!said.exchange(true))
        std::fprintf(stderr, "[rt] xg_xs: texture computer slot %d (+0x%x) is not implemented; E_NOTIMPL\n", N, N * 8);
    return hr(E_NOTIMPL);
}

void* const kComputerVtable[] = {
    reinterpret_cast<void*>(&xg_addref),
    reinterpret_cast<void*>(&xg_release),
    reinterpret_cast<void*>(&xg_get_resource_layout),
    reinterpret_cast<void*>(&xg_size_bytes),
    reinterpret_cast<void*>(&xg_base_alignment),
    reinterpret_cast<void*>(&xg_mip_offset),
    reinterpret_cast<void*>(&xg_texel_offset),
    reinterpret_cast<void*>(&xg_unknown<7>),
    reinterpret_cast<void*>(&xg_copy_into),
    reinterpret_cast<void*>(&xg_copy_from),
    reinterpret_cast<void*>(&xg_get_resource_tiling),
    reinterpret_cast<void*>(&xg_unknown<11>),
    reinterpret_cast<void*>(&xg_unknown<12>),
    reinterpret_cast<void*>(&xg_unknown<13>),
    reinterpret_cast<void*>(&xg_unknown<14>),
    reinterpret_cast<void*>(&xg_unknown<15>),
};

HRESULT __stdcall XGCreateTextureComputer(const D3D12_RESOURCE_DESC* desc, void** out) {
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!desc) return E_INVALIDARG;
    if (desc->Dimension < D3D12_RESOURCE_DIMENSION_TEXTURE1D || desc->Dimension > D3D12_RESOURCE_DIMENSION_TEXTURE3D ||
        !desc->Width)
        return E_INVALIDARG;
    auto* c = new (std::nothrow) Computer{kComputerVtable};
    if (!c) return E_OUTOFMEMORY;
    c->desc = *desc;
    build_layout(*c);
    static std::atomic<unsigned> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < (tiled_enabled() ? 32u : 6u))
        std::fprintf(stderr, "[rt] xg_xs: texture computer: dimension %d %llux%ux%u mips %u format %u layout 0x%x -> "
                             "%llu bytes (%s, mode %u, tail from mip %u)\n",
                     static_cast<int>(desc->Dimension), static_cast<unsigned long long>(desc->Width), desc->Height,
                     static_cast<unsigned>(desc->DepthOrArraySize), c->layout.mip_levels,
                     static_cast<unsigned>(desc->Format), static_cast<unsigned>(desc->Layout),
                     static_cast<unsigned long long>(c->layout.size_bytes), c->tiled ? "tiled" : "linear",
                     c->tiled ? c->tiled->mode : 0u, c->tiled ? c->tiled->first_tail : c->layout.mip_levels);
    *out = c;
    return S_OK;
}

// XGSuggestSwizzleMode(desc, 0, UINT* layout) (RVA 0x4eccca2 passes &desc->Layout). Linear: 0x100 | 0;
// PROJECTL6_XG_TILED: 0x100 | the console's mode (suggested_mode).
HRESULT __stdcall XGSuggestSwizzleMode(const D3D12_RESOURCE_DESC* desc, std::uintptr_t /*reserved*/,
                                       std::uint32_t* layout) {
    if (!layout) return E_POINTER;
    *layout = 0x100;
    if (tiled_enabled() && desc) *layout = pl6::xg_tiled::kSwizzled | suggested_mode(*desc);
    return S_OK;
}

}  // namespace

// xg_xs.h.
std::uint64_t rt::xg::console_texture_size(const D3D12_RESOURCE_DESC& desc, std::uint64_t* alignment) {
    if (!tiled_enabled() || desc.Dimension < D3D12_RESOURCE_DIMENSION_TEXTURE1D ||
        desc.Dimension > D3D12_RESOURCE_DIMENSION_TEXTURE3D || !desc.Width)
        return 0;
    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D) {
        // Size only: the volume's data keeps the linear layout. Whole thick (or, in a D mode, thin) blocks along x, y
        // and z, as run 30's 256x32x8 R16_FLOAT volume (Layout 0x105, desc #146) shows: the title reads it as one
        // 0x40000-byte chunk where the PC size is 0x20000. One mip only (volume_size is 0 otherwise).
        const int mode = layout_mode(desc);
        const auto f = static_cast<std::uint32_t>(desc.Format);
        if (mode <= 0 || desc.SampleDesc.Count > 1 || !tiled_format(f)) return 0;
        const FormatShape shape = format_shape(f);
        return pl6::xg_tiled::volume_size(std::uint32_t(mode), shape.block_bytes, shape.block_dim,
                                              std::uint32_t(desc.Width), desc.Height, desc.DepthOrArraySize,
                                              desc.MipLevels, alignment);
    }
    const auto f = static_cast<std::uint32_t>(desc.Format);
    if ((f >= 19 && f <= 22) || (f >= 44 && f <= 47)) {
        // Depth with stencil (D32_FLOAT_S8X24 19-22, D24_UNORM_S8 44-47): GFX10 keeps a 4-byte depth plane and a
        // separate 1-byte stencil plane in the same swizzle mode, not one 8-byte (or 4-byte) surface. As 8-byte
        // elements run 32's 3840x2160 D32S8 target asked 66,846,720 bytes; it is 33,423,360 + 8,847,360 (both
        // planes in 64 KiB blocks). The stencil plane starts at its own alignment after the depth plane.
        std::uint64_t a0 = 0, a1 = 0;
        D3D12_RESOURCE_DESC plane = desc;
        plane.Format = DXGI_FORMAT_R32_FLOAT;
        const std::uint64_t depth = console_texture_size(plane, &a0);
        plane.Format = DXGI_FORMAT_R8_UINT;
        const std::uint64_t stencil = console_texture_size(plane, &a1);
        if (!depth || !stencil || !a0 || !a1) return 0;
        if (alignment) *alignment = std::max(a0, a1);
        return (depth + a1 - 1) / a1 * a1 + stencil;
    }
    Computer c{kComputerVtable};
    c.desc = desc;
    build_layout(c);
    if (alignment) *alignment = c.tiled ? c.tiled->alignment : 0;
    return c.tiled ? c.tiled->size : 0;
}

bool rt::xg::tiled_layouts() { return tiled_enabled(); }

namespace {

}  // namespace

SHIM_TABLE(xg_xs,
    {"xg_xs.dll", "XGCreateTextureComputer", reinterpret_cast<void*>(&XGCreateTextureComputer)},
    {"xg_xs.dll", "XGSuggestSwizzleMode", reinterpret_cast<void*>(&XGSuggestSwizzleMode)},
);
