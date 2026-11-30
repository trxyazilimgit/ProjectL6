// Detiling and tiling round-trip verification (d3d12/gfx10/resource_detile.h), without a GPU.
//
// Tests bit-exact round-trip fidelity (linear -> tile -> detile == linear) across all RDNA2 64 KiB
// swizzle patterns (Mesa addrlib GFX10_SW_64K_D_RBPLUS_PATINFO), covering 1, 2, 4, 8, and 16 bytes
// per element, sub-tile, exact-tile, multi-tile, non-power-of-two, and block-compressed layouts.

#include "../d3d12/gfx10/resource_detile.h"
#include "../d3d12/gfx10/gfx10_swizzle.h"

#include <cstdio>
#include <cstdint>
#include <memory>
#include <vector>
#include <unordered_set>

#define CHECK(condition) do {                                        \
    if (!(condition)) {                                              \
        std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
        return 1;                                                    \
    }                                                                \
} while (0)

namespace {

using namespace pl6;

// Helper to fill a linear buffer with a deterministic synthetic pseudo-random pattern.
void fill_synthetic_linear(std::vector<std::byte>& buf, std::uint32_t seed) {
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<std::byte>((i * 37u + seed * 101u + 13u) & 0xFFu);
    }
}

// Test round-trip identity: linear -> tile -> detile == linear.
bool test_roundtrip(std::uint32_t width, std::uint32_t height,
                    std::uint32_t element_bytes, std::uint32_t block_dim = 1) {
    const std::size_t linear_size = linear_surface_size(width, height, element_bytes, block_dim);
    const std::size_t tiled_size = tiled_surface_size_64k(width, height, element_bytes, block_dim);
    if (!linear_size || !tiled_size) return false;

    std::vector<std::byte> original(linear_size);
    fill_synthetic_linear(original, width ^ (height << 8) ^ element_bytes);

    std::vector<std::byte> tiled(tiled_size, std::byte{0xCC});  // 0xCC poison
    std::vector<std::byte> recovered(linear_size, std::byte{0});

    // 1. Tile
    if (!tile_surface_64k(original, tiled, width, height, element_bytes, block_dim)) {
        std::fprintf(stderr, "tile_surface_64k failed for %ux%u eb=%u blk=%u\n",
                     width, height, element_bytes, block_dim);
        return false;
    }

    // 2. Detile
    if (!detile_surface_64k(tiled, recovered, width, height, element_bytes, block_dim)) {
        std::fprintf(stderr, "detile_surface_64k failed for %ux%u eb=%u blk=%u\n",
                     width, height, element_bytes, block_dim);
        return false;
    }

    // 3. Compare bitwise
    if (std::memcmp(original.data(), recovered.data(), linear_size) != 0) {
        std::fprintf(stderr, "mismatch in round-trip for %ux%u eb=%u blk=%u\n",
                     width, height, element_bytes, block_dim);
        return false;
    }

    // 4. Idempotence test: tile again from recovered -> must equal tiled active regions
    std::vector<std::byte> tiled2(tiled_size, std::byte{0xCC});
    if (!tile_surface_64k(recovered, tiled2, width, height, element_bytes, block_dim)) return false;
    if (!detile_surface_64k(tiled2, recovered, width, height, element_bytes, block_dim)) return false;
    if (std::memcmp(original.data(), recovered.data(), linear_size) != 0) return false;

    return true;
}

// Verify that intra-tile coordinates are 1-to-1 and strictly within [0, 65535].
template <std::uint32_t Bpe>
bool test_intra_tile_bijective() {
    constexpr SwizzleLut64K<Bpe> lut{};
    constexpr std::uint32_t tile_w = lut.tile_w;
    constexpr std::uint32_t tile_h = lut.tile_h;

    std::unordered_set<std::uint16_t> offsets;
    offsets.reserve(tile_w * tile_h);

    for (std::uint32_t y = 0; y < tile_h; ++y) {
        const std::uint16_t intra_y = lut.lut_y[y];
        for (std::uint32_t x = 0; x < tile_w; ++x) {
            const std::uint16_t intra_x = lut.lut_x[x];
            const std::uint16_t off = intra_x | intra_y;

            if (off >= tile_size_in_bytes) return false;
            // Intra-tile offset must be aligned to element_bytes:
            if (off % Bpe != 0) return false;

            offsets.insert(off);
        }
    }

    // Must be completely unique with zero collisions:
    return offsets.size() == (tile_w * tile_h);
}

}  // namespace

int main() {
    // Layout recognition:
    CHECK(xbox_tiled_layout == 0x101);
    CHECK(is_xbox_tiled(0x101));
    CHECK(!is_xbox_tiled(0));
    CHECK(!is_xbox_tiled(0x1));

    // Intra-tile bijective property (no collisions, full coverage, element alignment):
    CHECK(test_intra_tile_bijective<1>());
    CHECK(test_intra_tile_bijective<2>());
    CHECK(test_intra_tile_bijective<4>());
    CHECK(test_intra_tile_bijective<8>());
    CHECK(test_intra_tile_bijective<16>());

    // Invalid argument & bounds rejection:
    {
        std::vector<std::byte> lin(1024), til(65536);
        CHECK(!detile_surface_64k(til, lin, 0, 100, 4));
        CHECK(!detile_surface_64k(til, lin, 100, 0, 4));
        CHECK(!detile_surface_64k(til, lin, 100, 100, 3));   // unsupported 3 bytes
        CHECK(!detile_surface_64k(til, lin, 100, 100, 5));   // unsupported 5 bytes
        CHECK(!detile_surface_64k(til, lin, 100, 100, 12));  // unsupported 12 bytes
        CHECK(!detile_surface_64k(til, lin, 100, 100, 4, 2)); // invalid block dim 2
        // Undersized destination:
        std::vector<std::byte> small_lin(10);
        CHECK(!detile_surface_64k(til, small_lin, 128, 128, 4));
        // Undersized source:
        std::vector<std::byte> small_til(100);
        CHECK(!detile_surface_64k(small_til, lin, 128, 128, 4));
    }

    // 1. Single-tile exact dimensions:
    CHECK(test_roundtrip(256, 256, 1));   // 1 BPP tile: 256x256
    CHECK(test_roundtrip(256, 128, 2));   // 2 BPP tile: 256x128
    CHECK(test_roundtrip(128, 128, 4));   // 4 BPP tile: 128x128
    CHECK(test_roundtrip(128, 64, 8));    // 8 BPP tile: 128x64
    CHECK(test_roundtrip(64, 64, 16));    // 16 BPP tile: 64x64

    // 2. Sub-tile dimensions (partial tiles / mips):
    CHECK(test_roundtrip(50, 30, 2));
    CHECK(test_roundtrip(100, 100, 4));
    CHECK(test_roundtrip(64, 64, 4));
    CHECK(test_roundtrip(16, 16, 8));
    CHECK(test_roundtrip(32, 32, 16));
    CHECK(test_roundtrip(1, 1, 4));

    // 3. Multi-tile power-of-two surfaces:
    CHECK(test_roundtrip(512, 512, 1));
    CHECK(test_roundtrip(512, 512, 2));
    CHECK(test_roundtrip(512, 512, 4));
    CHECK(test_roundtrip(1024, 1024, 4));
    CHECK(test_roundtrip(512, 256, 8));
    CHECK(test_roundtrip(256, 256, 16));

    // 4. Non-power-of-two and wide/tall rectangular surfaces:
    CHECK(test_roundtrip(300, 200, 4));
    CHECK(test_roundtrip(1920, 1080, 4));  // 1080p RGBA8
    CHECK(test_roundtrip(4096, 64, 4));    // thin and wide
    CHECK(test_roundtrip(64, 4096, 4));    // thin and tall
    CHECK(test_roundtrip(1024, 768, 8));
    CHECK(test_roundtrip(800, 600, 2));

    // 5. Block-compressed surfaces (BCn with block_dim = 4):
    // BC1 (8-byte block): 1024x1024 texels -> 256x256 blocks
    CHECK(test_roundtrip(1024, 1024, 8, 4));
    // BC7 (16-byte block): 2048x1024 texels -> 512x256 blocks
    CHECK(test_roundtrip(2048, 1024, 16, 4));
    // Non-multiple of 4 texel dimensions:
    CHECK(test_roundtrip(1001, 603, 8, 4));
    CHECK(test_roundtrip(1920, 1080, 16, 4));

    // 6. gfx10_swizzle.h (title textures by Layout word) agrees with this header's SW_64KB_D for every element size,
    //    and its other modes give every element of the padded surface its own bytes.
    for (std::uint32_t bpe : {1u, 2u, 4u, 8u, 16u}) {
        const std::uint32_t w = 300, h = 170;
        pl6::gfx10_swizzle::Surface s;
        CHECK(pl6::gfx10_swizzle::describe(pl6::gfx10_swizzle::sw_64kb_d, bpe, w, h, s));
        std::vector<std::byte> tiled(pl6::tiled_surface_size_64k(w, h, bpe));
        CHECK(tiled.size() == s.size);
        for (std::size_t i = 0; i < tiled.size(); ++i) tiled[i] = std::byte((i * 131 + i / 251) & 0xff);
        std::vector<std::byte> a(std::size_t(w) * h * bpe), b(a.size());
        CHECK(pl6::detile_surface_64k(tiled, a, w, h, bpe));
        pl6::gfx10_swizzle::detile(s, reinterpret_cast<const std::uint8_t*>(tiled.data()),
                                       reinterpret_cast<std::uint8_t*>(b.data()), std::size_t(w) * bpe);
        CHECK(a == b);
        for (std::uint32_t mode : {1u, 2u, 5u, 6u, 9u}) {
            CHECK(pl6::gfx10_swizzle::describe(mode, bpe, 37, 29, s));
            std::unordered_set<std::uint64_t> seen;
            bool distinct = true;
            for (std::uint32_t y = 0; y < s.rows; ++y)
                for (std::uint32_t x = 0; x < s.pitch; ++x) {
                    const std::uint64_t o = pl6::gfx10_swizzle::offset(s, x, y);
                    distinct &= o % bpe == 0 && o + bpe <= s.size && seen.insert(o).second;
                }
            CHECK(distinct);
        }
    }

    // 7. Mip chains (describe_chain): the 512x512 BC3 chain of 8 mips in SW_4KB_S (the brightness screen's logo)
    //    puts mips 4..7 in the tail block at offset 0 (mip 4 at byte 2048 = element (8, 0)), mip 3..0 after it, and
    //    in every mode and element size the elements of all mips take distinct bytes inside the slice.
    {
        namespace sw = pl6::gfx10_swizzle;
        auto c = std::make_unique<sw::Chain>();
        CHECK(sw::describe_chain(sw::sw_4kb_s, 16, 4, 512, 512, 8, *c));
        CHECK(c->first_tail == 4);
        CHECK(c->x0[4] == 8 && c->y0[4] == 0);
        CHECK(c->offset[3] == 4096 && c->offset[2] == 8192 && c->offset[0] == 4096 + 4096 + 16384 + 65536);
        CHECK(c->slice_size == 352256);
        for (std::uint32_t bpe : {1u, 2u, 4u, 8u, 16u})
            for (std::uint32_t mode : {1u, 2u, 5u, 6u, 9u, 10u})
                for (std::uint32_t size : {256u, 200u, 37u}) {
                    std::uint32_t mips = 1;
                    while ((size >> mips) && mips < 9) ++mips;
                    CHECK(sw::describe_chain(mode, bpe, 1, size, size / 2 + 1, mips, *c));
                    std::unordered_set<std::uint64_t> seen;
                    bool distinct = true;
                    for (std::uint32_t i = 0; i < c->mips; ++i) {
                        const sw::Surface& s = c->mip[i];
                        for (std::uint32_t y = 0; y < s.height; ++y)
                            for (std::uint32_t x = 0; x < s.width; ++x) {
                                const std::uint64_t o =
                                    i < c->first_tail ? c->offset[i] + sw::offset(s, x, y)
                                                      : std::uint64_t(s.x_offset[c->x0[i] + x]) + s.y_offset[c->y0[i] + y];
                                distinct &= o % bpe == 0 && o + bpe <= c->slice_size && seen.insert(o).second;
                            }
                    }
                    CHECK(distinct);
                }
    }

    std::printf("resource detile: all 64 KiB GFX10 swizzle round-trip and validation checks passed\n");
    return 0;
}
