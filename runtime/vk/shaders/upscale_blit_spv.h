#pragma once
#include <cstdint>

namespace pl6 {

// upscale_blit.comp compiled with: glslc --target-env=vulkan1.1 -O -mfmt=c upscale_blit.comp -o upscale_blit.inc
inline constexpr std::uint32_t upscale_blit_spirv[] =
#include "upscale_blit.inc"
;

} // namespace pl6
