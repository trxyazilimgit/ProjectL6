// xg_xs.cpp's answers for the rest of the runtime.
#pragma once

#include <windows.h>
#include <d3d12.h>

#include <cstdint>

namespace rt::xg {

// PROJECTL6_XG_TILED=1: XG lays textures out as the console does (GFX10 tiled, xg_xs.cpp).
bool tiled_layouts();

// With PROJECTL6_XG_TILED=1, the bytes the console's XG layout of a texture description (an Xbox one: its Layout word
// 0 / 1 / 0x100 | mode) takes; 0 when the layouts are linear or the description keeps the linear layout.
// `alignment`, when given, receives the layout's base alignment (the block size: 4 KiB for SW_4KB_S).
std::uint64_t console_texture_size(const D3D12_RESOURCE_DESC& desc, std::uint64_t* alignment = nullptr);

}  // namespace rt::xg
