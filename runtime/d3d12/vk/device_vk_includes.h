// The includes of d3d12/vk/device_vk.cpp, shared by the translation units split out of it (phase 2a).
#pragma once
#include "../../pl6_env.h"  // PROJECT L6: the single read point for environment switches
// A Vulkan-backed ID3D12Device (PC ABI) for the Xbox-ABI device proxy (d3d12/xs/xs_proxies.cpp) to forward to.
// Implemented: queues, allocators, command lists, fences, descriptor heaps, render-target and depth-stencil views,
// committed buffers and textures (1D, 1D arrays, 2D, multisampled 2D, 3D) and their 1/2/3 variants, allocation
// info, CPU texture copies (WriteToSubresource/ReadFromSubresource), query heaps, a few feature queries. Everything else is a
// generated stub that reports itself once. See docs/d3d12_vulkan.md section 4.1/4.2 for what each answer means and
// what is still open.
#ifndef VK_USE_PLATFORM_WIN32_KHR
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#include "../com/d3d12_com.h"
#include "../../loader/shims.h"
#include "../d3d12_feature_compat.h"

#include "d3d12_stubs.h"  // generated
#include "../com/d3d12_com_object.h"
#include "../../diag/d3d12_trace.h"
#include "../xs/d3d12_xs_device.h"
#include "../dxgi/dxgi_com.h"
#include "../../vk/arena_size.h"
#include "../upscale/ffx_hook.h"
#include "../gfx10/gfx10_descriptors.h"
#include "../../vk/spirv/depth24_fragment.h"
#include "../../vk/spirv/a8_target_fragment.h"
#include "../../vk/spirv/dual_source_fragment.h"
#include "../../vk/spirv/e5_target_fragment.h"
#include "../model/uav_clear.h"
#include "../../vk/vulkan_bindless.h"
#include "../../vk/vulkan_memory.h"
#include "../model/resource_tiling.h"
#include "../model/cached_pso.h"
#include "../pso/pso_store.h"
#include "../pso/compile_memory.h"
#include "../../diag/mem_stats.h"
#include "../model/conservative_raster.h"
#include "../../vk/spirv/rect_list_gs.h"
#include "../gfx10/resource_detile.h"
#include "../pso/shader_library.h"
#include "../../vk/spirv/spirv_f16_halves.h"
#include "../../vk/spirv/ps_semantic_link.h"
#include "../../vk/graphics_pipeline_library.h"
#include "../../vk/spirv/spirv_stores.h"
#include "../../vk/vulkan_present.h"
#include "../../vk/vulkan_device_filter.h"
#include "../../vk/vulkan13_features.h"

#include <vulkan/vulkan_win32.h>
#include <psapi.h>
#include <tlhelp32.h>
#include <dbghelp.h>  // PROJECTL6_VA_HISTORY_STACK: only its types; dbghelp.dll is loaded when a fault report names frames
#include <winternl.h>
#include <io.h>
#ifdef _MSC_VER
#pragma comment(lib, "advapi32.lib")
#endif

#include <algorithm>
#include <unordered_set>

#include "../../diag/gpu_checkpoints.h"
#include "../../vk/heap_track.h"  // PROJECTL6_HEAP_SYNC_TRACK
#include "../../diag/texture_wb.h"    // PROJECTL6_TEXTURE_WB_DIAG
#include "../gfx10/gfx10_swizzle.h"
#include "../xs/xg_tiled_layout.h"
#include "../xs/xg_xs.h"
#include "../../diag/bink_trace.h"
#include <atomic>
#include <array>
#include <chrono>
#include <bit>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <map>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <type_traits>
#include <cwchar>
#include <thread>
#include <condition_variable>
#include <deque>
#include <functional>
#include <smmintrin.h>
#include <vector>
