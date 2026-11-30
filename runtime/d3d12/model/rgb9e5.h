#pragma once

// RGB9E5 packing (EXT_texture_shared_exponent, N = 9, B = 15, Emax = 31), as R9G9B9E5_SHAREDEXP stores a colour:
// each channel clamped to [0, 65408] (NaN to 0), the shared exponent max(-16, floor(log2(max))) + 16, raised by one
// when the largest channel rounds to 512. e5_target_patch_fragment (vk/spirv/e5_target_fragment.h) emits the same steps in
// SPIR-V, so a cleared texel and a drawn one carry the same bits.

#include <cstdint>
#include <cstring>

namespace pl6 {

inline std::uint32_t rgb9e5_pack(float r, float g, float b) {
    const auto clamp = [](float v) { return !(v > 0.0f) ? 0.0f : v > 65408.0f ? 65408.0f : v; };
    const float rc = clamp(r), gc = clamp(g), bc = clamp(b);
    const float maxc = rc > gc ? (rc > bc ? rc : bc) : (gc > bc ? gc : bc);
    std::uint32_t bits;
    std::memcpy(&bits, &maxc, 4);
    const std::uint32_t biased = bits >> 23;
    const std::uint32_t exp_p = (biased > 111u ? biased : 111u) - 111u;  // max(-16, floor(log2(maxc))) + 16
    std::uint32_t mult_bits = (151u - exp_p) << 23;                      // 2^(24 - exp_p) = 1 / 2^(exp_p - B - N)
    float mult;
    std::memcpy(&mult, &mult_bits, 4);
    const auto round = [](float v) { return std::uint32_t(v + 0.5f); };  // floor(v + 0.5): v >= 0 truncates
    std::uint32_t exp_s = exp_p;
    if (round(maxc * mult) == 512u) {
        ++exp_s;
        mult *= 0.5f;
    }
    return round(rc * mult) | round(gc * mult) << 9 | round(bc * mult) << 18 | exp_s << 27;
}

}  // namespace pl6
