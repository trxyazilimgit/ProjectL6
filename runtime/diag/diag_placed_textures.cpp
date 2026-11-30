// Xbox-ABI device proxy (split from d3d12_xs_device.cpp): placed-texture reports and title memory text (diagnostics).
//
// See xs_proxies.cpp for how the proxy forwards and xs_internal.h for what the files share.
#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include "../d3d12/xs/d3d12_xs_device.h"
#include "../diag/d3d12_trace.h"
#include "../diag/page_trace.h"
#include "../loader/shims.h"  // rt::xmem::page_gone_hook
#include "../d3d12/pso/shader_library.h"  // pl6::fspx_payload_from_parts for slot 67
#include "../d3d12/model/command_list.h"  // pl6::console_signature_types (slot 41)

#include <windows.h>
#include <dxgi1_4.h>

#include "../d3d12/dxgi/frame_pacer.h"
#include "../diag/frame_times.h"  // PROJECTL6_FRAME_TIMES
#include "../d3d12/xs/d3d12_xs_alloc_size.h"
#include "../d3d12/xs/xg_xs.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <intrin.h>
#include <iterator>
#include <new>
#include <memory>
#include <array>
#include <mutex>
#include <thread>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <utility>
#include <vector>
#include "../d3d12/xs/xs_internal.h"

namespace rt::d3d12_xs {
inline namespace xs_impl {  // shared by xs_proxies/xs_memory/xs_pipeline/xs_resources.cpp and diag/diag_*.cpp

// PROJECTL6_FRAME_DUMP: for every slot-133 texture (newest 400), whether the title's memory at its address holds
// data and whether the PC image (mip 0, first slice, read back) does. "memory has data, image ALL ZERO" is a
// texture whose texels never reached the GPU (nothing uploads title memory into slot-133 images).
void placed_texture_report_impl(std::FILE* out) {
    if (!out) return;
    std::vector<PlacedRange> list;
    {
        std::lock_guard lock(g_placed_ranges_mutex);
        const std::size_t first = g_placed_textures.size() > 400 ? g_placed_textures.size() - 400 : 0;
        list.assign(g_placed_textures.begin() + std::ptrdiff_t(first), g_placed_textures.end());
        for (const PlacedRange& r : list) r.resource->AddRef();
    }
    unsigned zero_image_with_data = 0, zero_volume_with_data = 0, volumes_read = 0;
    for (const PlacedRange& r : list) {
        const D3D12_RESOURCE_DESC d = r.resource->GetDesc();
        std::uint32_t bytes = 4, dim = 1;
        element_shape(d.Format, bytes, dim);
        const std::uint64_t w = (d.Width + dim - 1) / dim, h = (std::uint64_t(d.Height) + dim - 1) / dim;
        const std::uint64_t row = w * bytes, size = row * h;
        // A volume (3D) texture: mip 0's every W slice, in memory and in the image (a 3D upload or store path that
        // loses its texels gives LUTs and froxel volumes the same all-zero look as a 2D one).
        const bool volume = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        const std::uint64_t slices = volume ? std::max<std::uint64_t>(1, d.DepthOrArraySize) : 1;
        const std::uint64_t total = size * slices;
        // The title's memory: 64 samples spread over what mip 0 would take, linear or not.
        unsigned memory_nonzero = 0, memory_read = 0;
        for (unsigned k = 0; k < 64 && total; ++k) {
            std::uint8_t b[16] = {};
            const std::uint64_t at = total * k / 64;
            if (guarded_read(reinterpret_cast<const void*>(r.base + at), b, sizeof b)) {
                ++memory_read;
                for (std::uint8_t x : b)
                    if (x) {
                        ++memory_nonzero;
                        break;
                    }
            }
        }
        // The image: mip 0 read back (textures up to 64 MiB of mip 0, 2D or array slice 0, or every slice of a
        // volume).
        std::string image = "not read";
        if ((d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D || volume) && total && total <= (64ull << 20) &&
            !(d.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))) {
            std::vector<std::uint8_t> data(std::size_t(total), 0);
            const HRESULT hr = r.resource->ReadFromSubresource(data.data(), UINT(row), UINT(size), 0, nullptr);
            if (SUCCEEDED(hr)) {
                std::size_t nonzero = 0;
                for (std::uint8_t x : data) nonzero += x != 0;
                image = nonzero ? "image nonzero " + std::to_string(nonzero) + "/" + std::to_string(total)
                                : std::string("image ALL ZERO");
                if (volume) {
                    image += " (volume, " + std::to_string(slices) + " slices)";
                    ++volumes_read;
                }
                if (!nonzero && memory_nonzero) ++(volume ? zero_volume_with_data : zero_image_with_data);
            } else {
                char t[32];
                std::snprintf(t, sizeof t, "readback 0x%08lx", static_cast<unsigned long>(hr));
                image = t;
            }
        }
        MEMORY_BASIC_INFORMATION vq{};
        VirtualQuery(reinterpret_cast<const void*>(r.base), &vq, sizeof vq);
        std::fprintf(out, "placed texture %p va 0x%llx (state 0x%lx type 0x%lx protect 0x%lx allocation 0x%llx) dim %d "
                     "%llux%ux%u mips %u fmt %u layout 0x%llx flags 0x%x: memory %u/%u samples nonzero, %s\n",
                     static_cast<void*>(r.resource), static_cast<unsigned long long>(r.base),
                     static_cast<unsigned long>(vq.State), static_cast<unsigned long>(vq.Type),
                     static_cast<unsigned long>(vq.Protect),
                     static_cast<unsigned long long>(reinterpret_cast<std::uint64_t>(vq.AllocationBase)),
                     int(d.Dimension),
                     static_cast<unsigned long long>(d.Width), d.Height, unsigned(d.DepthOrArraySize),
                     unsigned(d.MipLevels), unsigned(d.Format), static_cast<unsigned long long>(r.size),
                     unsigned(d.Flags), memory_nonzero, memory_read, image.c_str());
        r.resource->Release();
    }
    std::fprintf(out, "placed textures: %zu listed, %u 2D with data in memory and an all-zero image; volumes: %u read, "
                 "%u with data in memory and an all-zero image\n", list.size(), zero_image_with_data, volumes_read,
                 zero_volume_with_data);
    std::fprintf(stderr, "[rt] frame-dump: %zu placed textures checked, %u have data in title memory but an all-zero "
                 "image (2D); volumes (dimension 4): %u read, %u with data in title memory but an all-zero image\n",
                 list.size(), zero_image_with_data, volumes_read, zero_volume_with_data);
}

// PROJECTL6_FRAME_DUMP (console_texture_probe): a texture's description, where the title placed it (slot 133, with
// its layout word) and whether the title's memory there and the image hold data.
std::string texture_content_impl(ID3D12Resource* resource, std::uint64_t title_va) {
    if (!resource) return "no resource";
    const D3D12_RESOURCE_DESC d = resource->GetDesc();
    std::uint64_t base = 0, layout = 0;
    {
        std::lock_guard lock(g_placed_ranges_mutex);
        for (auto it = g_placed_textures.rbegin(); it != g_placed_textures.rend(); ++it)
            if (it->resource == resource) {
                base = it->base;
                layout = it->size;
                break;
            }
    }
    if (!base) base = title_va;
    std::uint32_t bytes = 4, dim = 1;
    element_shape(d.Format, bytes, dim);
    const std::uint64_t w = (d.Width + dim - 1) / dim, h = (std::uint64_t(d.Height) + dim - 1) / dim;
    const std::uint64_t row = w * bytes, size = row * h;
    const bool volume = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;  // every W slice of mip 0
    const std::uint64_t total = size * (volume ? std::max<std::uint64_t>(1, d.DepthOrArraySize) : 1);
    unsigned memory_nonzero = 0, memory_read = 0;
    for (unsigned k = 0; k < 64 && total && base; ++k) {
        std::uint8_t b[16] = {};
        if (guarded_read(reinterpret_cast<const void*>(base + total * k / 64), b, sizeof b)) {
            ++memory_read;
            for (std::uint8_t x : b)
                if (x) {
                    ++memory_nonzero;
                    break;
                }
        }
    }
    std::string image = "image not read";
    if ((d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D || volume) && total && total <= (64ull << 20) &&
        !(d.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) {
        std::vector<std::uint8_t> data(std::size_t(total), 0);
        const HRESULT hr = resource->ReadFromSubresource(data.data(), UINT(row), UINT(size), 0, nullptr);
        if (SUCCEEDED(hr)) {
            std::size_t nonzero = 0;
            for (std::uint8_t x : data) nonzero += x != 0;
            image = nonzero ? "image nonzero " + std::to_string(nonzero) + "/" + std::to_string(total)
                            : std::string("image ALL ZERO");
            if (volume) image += " (volume, " + std::to_string(d.DepthOrArraySize) + " slices)";
            if (total <= 16) {  // agent S3: a tiny texture's bytes, and the title's first 16 bytes at its address
                char t[8];
                image += " [image";
                for (std::uint8_t x : data) {
                    std::snprintf(t, sizeof t, " %02x", x);
                    image += t;
                }
                std::uint8_t m[16] = {};
                if (base && guarded_read(reinterpret_cast<const void*>(base), m, sizeof m)) {
                    image += "; title";
                    for (std::uint8_t x : m) {
                        std::snprintf(t, sizeof t, " %02x", x);
                        image += t;
                    }
                }
                image += "]";
            }
        } else {
            char t[40];
            std::snprintf(t, sizeof t, "image readback hr 0x%08lx", static_cast<unsigned long>(hr));
            image = t;
        }
    } else if (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) {
        image = "image is a depth target (not read)";
    }
    // Where `base` is: a reserved placeholder (no pages mapped there now) or a mapped view, and its protection.
    char where[200] = "no address";
    if (base) {
        MEMORY_BASIC_INFORMATION m{};
        if (VirtualQuery(reinterpret_cast<const void*>(base), &m, sizeof m))
            std::snprintf(where, sizeof where, "va state 0x%lx type 0x%lx protect 0x%lx allocation 0x%llx region 0x%llx+0x%llx",
                          static_cast<unsigned long>(m.State), static_cast<unsigned long>(m.Type),
                          static_cast<unsigned long>(m.Protect),
                          static_cast<unsigned long long>(reinterpret_cast<std::uint64_t>(m.AllocationBase)),
                          static_cast<unsigned long long>(reinterpret_cast<std::uint64_t>(m.BaseAddress)),
                          static_cast<unsigned long long>(m.RegionSize));
    }
    char text[760];
    std::snprintf(text, sizeof text,
                  "resource %p dim %d %llux%ux%u mips %u fmt %u flags 0x%x placed va 0x%llx layout 0x%llx (%s): title "
                  "memory %u/%u samples nonzero, %s",
                  static_cast<void*>(resource), int(d.Dimension), static_cast<unsigned long long>(d.Width), d.Height,
                  unsigned(d.DepthOrArraySize), unsigned(d.MipLevels), unsigned(d.Format), unsigned(d.Flags),
                  static_cast<unsigned long long>(base), static_cast<unsigned long long>(layout), where,
                  memory_nonzero, memory_read, image.c_str());
    return text;
}

// The title's own memory at `va` (a T# naming a title address, not a texture the runtime made).
std::string title_memory_text(std::uint64_t va) {
    MEMORY_BASIC_INFORMATION m{};
    if (!VirtualQuery(reinterpret_cast<const void*>(va), &m, sizeof m)) return "VirtualQuery failed";
    if (m.State != MEM_COMMIT) return m.State == MEM_RESERVE ? "reserved, not committed" : "free (not allocated)";
    const std::uint64_t left = reinterpret_cast<std::uint64_t>(m.BaseAddress) + m.RegionSize - va;
    unsigned nonzero = 0, read = 0;
    for (unsigned k = 0; k < 64; ++k) {
        std::uint8_t b[16] = {};
        if (guarded_read(reinterpret_cast<const void*>(va + left * k / 64), b, sizeof b)) {
            ++read;
            for (std::uint8_t x : b)
                if (x) {
                    ++nonzero;
                    break;
                }
        }
    }
    ID3D12Resource* placed = nullptr;
    {
        std::lock_guard lock(g_placed_ranges_mutex);
        for (auto it = g_placed_textures.rbegin(); it != g_placed_textures.rend(); ++it)
            if (it->base == va) {
                placed = it->resource;
                break;
            }
    }
    char text[200];
    std::snprintf(text, sizeof text, "committed (region 0x%llx bytes left, protect 0x%lx), %u/%u samples nonzero%s",
                  static_cast<unsigned long long>(left), static_cast<unsigned long>(m.Protect), nonzero, read,
                  placed ? "; a slot-133 texture is placed here" : "; no slot-133 texture placed here");
    std::string out = text;
    if (placed) out += " -> " + texture_content_impl(placed, va);
    return out;
}

}  // namespace xs_impl
}  // namespace rt::d3d12_xs
