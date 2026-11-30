// xg_tiled_layout.h: the console's XG layout numbers in GFX10 swizzle modes.
//
// Expected values: tools/tex_headers.py compact_surface_layout (AMD addrlib's gfx10 mip chain; its allocation sizes
// match `next_allocation - base` with 0 mismatches over the 356,413 measured 2D descriptors, the texture notes (kept outside the repo) "The
// layout is the AMD mip tail"), printed for these shapes. Odd sizes check addrlib's ShiftCeil (mip extents rounded up
// for placement).
#include "../d3d12/xs/xg_tiled_layout.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

int failures = 0;

#define CHECK(c)                                                                \
    do {                                                                        \
        if (!(c)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

struct TailMip {
    std::uint32_t offset, x0, y0;
};

struct Case {
    std::uint32_t width, height, mips, element_bytes, block, mode;
    std::uint64_t size;
    std::uint32_t first_tail;
    std::vector<std::uint64_t> offsets;  // standard mips
    std::vector<TailMip> tail;           // tail mips: byte in the tail block, start element
};

void check_case(const Case& k) {
    namespace xt = pl6::xg_tiled;
    auto L = std::make_unique<xt::Layout>();
    CHECK(xt::build(k.mode, k.element_bytes, k.block, k.width, k.height, 1, k.mips, *L));
    if (!L->valid) return;
    if (L->size != k.size || L->first_tail != k.first_tail)
        std::fprintf(stderr, "%ux%u mips %u bpe %u mode %u: size %llu (want %llu), first tail %u (want %u)\n", k.width,
                     k.height, k.mips, k.element_bytes, k.mode, static_cast<unsigned long long>(L->size),
                     static_cast<unsigned long long>(k.size), L->first_tail, k.first_tail);
    CHECK(L->size == k.size);
    CHECK(L->first_tail == k.first_tail);
    for (std::size_t i = 0; i < k.offsets.size() && i < L->mips; ++i) {
        CHECK(!L->mip[i].in_tail);
        CHECK(L->mip[i].offset == k.offsets[i]);
    }
    for (std::size_t j = 0; j < k.tail.size(); ++j) {
        const std::uint32_t i = k.first_tail + std::uint32_t(j);
        CHECK(L->mip[i].in_tail);
        CHECK(L->mip[i].offset == k.tail[j].offset);
        CHECK(L->chain.x0[i] == k.tail[j].x0 && L->chain.y0[i] == k.tail[j].y0);
        CHECK(L->mip[i].alignment == 256);
    }
}

}  // namespace

int main() {
    namespace xt = pl6::xg_tiled;
    const std::vector<Case> cases = {
        // BC3 512x512, 3 mips: no tail.
        {512, 512, 3, 16, 4, 5, 344064, 3, {81920, 16384, 0}, {}},
        {256, 256, 2, 16, 4, 5, 81920, 2, {16384, 0}, {}},
        // BC1 512x256, 9 mips: tail from mip 3.
        {512, 256, 9, 8, 4, 5, 90112, 3, {24576, 8192, 4096},
         {{2048, 16, 0}, {1536, 8, 8}, {1280, 0, 12}, {1024, 0, 8}, {768, 8, 4}, {512, 8, 0}}},
        {512, 512, 10, 16, 4, 5, 352256, 4, {90112, 24576, 8192, 4096},
         {{2048, 8, 0}, {1536, 4, 8}, {1280, 0, 12}, {1024, 0, 8}, {768, 4, 4}, {512, 4, 0}}},
        {512, 32, 4, 8, 4, 5, 32768, 3, {16384, 8192, 4096}, {{2048, 16, 0}}},
        // RGBA8 1024x1024, full chain.
        {1024, 1024, 11, 4, 1, 5, 5595136, 6, {1400832, 352256, 90112, 24576, 8192, 4096},
         {{2048, 16, 0}, {1536, 8, 16}, {1280, 0, 24}, {1024, 0, 16}, {768, 8, 8}}},
        // Odd sizes (ShiftCeil).
        {1000, 600, 10, 16, 4, 5, 892928, 5, {237568, 73728, 24576, 8192, 4096},
         {{2048, 8, 0}, {1536, 4, 8}, {1280, 0, 12}, {1024, 0, 8}, {768, 4, 4}}},
        {333, 77, 9, 4, 1, 5, 212992, 5, {77824, 28672, 16384, 8192, 4096},
         {{2048, 16, 0}, {1536, 8, 16}, {1280, 0, 24}, {1024, 0, 16}}},
        // The language list's row bitmaps (960x128 BC3).
        {960, 128, 8, 16, 4, 5, 188416, 5, {65536, 32768, 16384, 8192, 4096},
         {{2048, 8, 0}, {1536, 4, 8}, {1280, 0, 12}}},
        {100, 60, 7, 1, 1, 5, 16384, 2, {8192, 4096},
         {{2048, 32, 0}, {1536, 16, 32}, {1280, 0, 48}, {1024, 0, 32}, {768, 16, 16}}},
        // One mip: no tail, whatever its size (the 128x4 texture the title reads texels of through slot 6).
        {128, 4, 1, 8, 1, 5, 16384, 1, {0}, {}},
        // SW_64KB_D BC3 2048x2048, full chain.
        {2048, 2048, 12, 16, 4, 10, 5636096, 4, {1441792, 393216, 131072, 65536},
         {{32768, 32, 0}, {16384, 0, 32}, {8192, 16, 0}, {4096, 0, 16}, {2048, 8, 0}, {1536, 4, 8}, {1280, 0, 12},
          {1024, 0, 8}}},
    };
    for (const Case& k : cases) check_case(k);

    // A render-target XOR mode is sized as its block family; it has no element addresses.
    {
        auto L = std::make_unique<xt::Layout>();
        auto D = std::make_unique<xt::Layout>();
        CHECK(xt::build(xt::kSw64kbRX, 4, 1, 1920, 1080, 1, 1, *L));
        CHECK(xt::build(10, 4, 1, 1920, 1080, 1, 1, *D));
        CHECK(L->size == D->size && L->size == 15ull * 9 * 65536);  // 128x128 tiles: 15 x 9
        std::uint64_t at = 0;
        CHECK(!xt::element_offset(*L, 0, 0, 0, 0, at));
        std::uint8_t row[16] = {};
        std::vector<std::uint8_t> tiled(L->size);
        CHECK(!xt::copy(*L, tiled.data(), 0, 0, row, sizeof row, true));
    }

    // Array slices each hold the whole chain.
    {
        auto L = std::make_unique<xt::Layout>();
        CHECK(xt::build(5, 8, 4, 512, 256, 6, 9, *L));
        CHECK(L->slice_size == 90112 && L->size == 6 * 90112ull);
        std::uint64_t a = 0, b = 0;
        CHECK(xt::element_offset(*L, 0, 3, 5, 0, a) && xt::element_offset(*L, 0, 3, 5, 4, b) && b - a == 4 * 90112ull);
    }

    // The console's suggestions.
    CHECK(xt::suggested_mode(2, 0) == 0);
    CHECK(xt::suggested_mode(3, 0) == 5 && xt::suggested_mode(4, 0) == 5);
    CHECK(xt::suggested_mode(3, 1) == 27 && xt::suggested_mode(3, 2) == 24 && xt::suggested_mode(3, 3) == 24);

    // Copies round-trip every mip, the tail included, and the elements of all mips take distinct bytes.
    for (std::uint32_t mode : {5u, 6u, 9u, 10u})
        for (std::uint32_t bpe : {1u, 4u, 16u}) {
            auto L = std::make_unique<xt::Layout>();
            CHECK(xt::build(mode, bpe, 1, 300, 70, 2, 9, *L));
            std::vector<std::uint8_t> tiled(L->size, 0), owner(L->size, 0);
            bool ok = true;
            for (std::uint32_t slice = 0; slice < 2; ++slice)
                for (std::uint32_t mip = 0; mip < L->mips; ++mip) {
                    const auto& s = L->chain.mip[mip];
                    const std::size_t pitch = std::size_t(s.width) * bpe + 3;
                    std::vector<std::uint8_t> in(pitch * s.height), out(pitch * s.height, 0);
                    for (std::size_t i = 0; i < in.size(); ++i) in[i] = std::uint8_t(i * 7 + mip * 13 + slice * 29 + 1);
                    ok &= xt::copy(*L, tiled.data(), mip, slice, in.data(), pitch, true);
                    ok &= xt::copy(*L, tiled.data(), mip, slice, out.data(), pitch, false);
                    for (std::uint32_t y = 0; y < s.height; ++y)
                        for (std::uint32_t x = 0; x < s.width * bpe; ++x)
                            ok &= in[y * pitch + x] == out[y * pitch + x];
                    for (std::uint32_t y = 0; y < s.height; ++y)
                        for (std::uint32_t x = 0; x < s.width; ++x) {
                            std::uint64_t at = 0;
                            ok &= xt::element_offset(*L, mip, x, y, slice, at) && at + bpe <= L->size;
                            const std::uint8_t tag = std::uint8_t(1 + mip + 16 * slice);
                            ok &= owner[at] == 0;
                            owner[at] = tag;
                        }
                }
            CHECK(ok);
        }

    // 3D: a 256x32x8 R16_FLOAT volume in SW_4KB_S has 8x16x16 thick blocks, 32 x 2 x 1 of them (run 30's desc #146,
    // which the title reads as one 0x40000-byte chunk); 64 KiB thick blocks of 2-byte elements are 32x32x32.
    {
        std::uint64_t align = 0;
        CHECK(xt::volume_size(5, 2, 1, 256, 32, 8, 1, &align) == 0x40000);
        CHECK(align == 0x1000);
        CHECK(xt::volume_size(24, 2, 1, 256, 32, 8, 1) == 0x80000);
        CHECK(xt::volume_size(6, 2, 1, 256, 32, 8, 1) == 0x20000);  // thin D: 64x32 per slice
        CHECK(xt::volume_size(5, 2, 1, 256, 32, 8, 2) == 0);
        CHECK(xt::volume_size(1, 2, 1, 256, 32, 8, 1) == 0);
    }

    if (failures) {
        std::fprintf(stderr, "xg tiled layout: %d check(s) failed\n", failures);
        return 1;
    }
    std::printf("xg tiled layout: all GFX10 layout checks passed\n");
    return 0;
}
