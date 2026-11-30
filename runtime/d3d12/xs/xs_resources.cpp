// Xbox-ABI device proxy (split from d3d12_xs_device.cpp): resources, views at addresses, samplers, console allocation sizes.
//
// See xs_proxies.cpp for how the proxy forwards and xs_internal.h for what the files share.
#include "../../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include "../../d3d12/xs/d3d12_xs_device.h"
#include "../../diag/d3d12_trace.h"
#include "../../diag/page_trace.h"
#include "../../loader/shims.h"  // rt::xmem::page_gone_hook
#include "../../d3d12/pso/shader_library.h"  // pl6::fspx_payload_from_parts for slot 67
#include "../../d3d12/model/command_list.h"  // pl6::console_signature_types (slot 41)

#include <windows.h>
#include <dxgi1_4.h>

#include "../../d3d12/dxgi/frame_pacer.h"
#include "../../diag/frame_times.h"  // PROJECTL6_FRAME_TIMES
#include "../../d3d12/xs/d3d12_xs_alloc_size.h"
#include "../../d3d12/xs/xg_xs.h"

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
#include "xs_internal.h"

namespace rt::d3d12_xs {
inline namespace xs_impl {  // shared by xs_proxies/xs_memory/xs_pipeline/xs_resources.cpp and diag/diag_*.cpp

HRESULT proxy_create_resource(DeviceProxy* self, const D3D12_HEAP_PROPERTIES* heap_properties,
                              D3D12_HEAP_FLAGS heap_flags, const D3D12_RESOURCE_DESC* xbox_desc,
                              D3D12_RESOURCE_STATES initial_state, const D3D12_CLEAR_VALUE* clear_value,
                              const IID* riid, void** out) {
    note_slot(76);
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!xbox_desc) return E_POINTER;
    if (!riid) return E_POINTER;

    // The measured description is 56 bytes plus Xbox extension words; D3D12_RESOURCE_DESC is exactly 56 bytes.
    // The Xbox layout word is 0x101 (tiled) or 0x1 (row-major buffer), and is not a PC layout value. Committed
    // resources take ROW_MAJOR for buffers and UNKNOWN for everything else, so the word is ignored and replaced.
    D3D12_RESOURCE_DESC pc_desc = *xbox_desc;
    const auto xbox_layout = static_cast<std::uint32_t>(pc_desc.Layout);
    pc_desc.Layout = pc_desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR
                                                                         : D3D12_TEXTURE_LAYOUT_UNKNOWN;

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[rt] d3d12_xs: slot 76 resource: dimension=%d xbox layout=0x%x -> PC layout=0x%x\n",
                     static_cast<int>(pc_desc.Dimension), xbox_layout, static_cast<unsigned>(pc_desc.Layout));
    }
    const HRESULT hr = self->real->CreateCommittedResource(heap_properties, heap_flags, &pc_desc, initial_state,
                                                           clear_value, *riid, out);
    if (SUCCEEDED(hr) && *out && pc_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && rt::d3d12_xs::texture_desc_hook)
        rt::d3d12_xs::texture_desc_hook(static_cast<ID3D12Resource*>(*out), *xbox_desc);  // riid is IID_ID3D12Resource
    return hr;
}

// Bytes per element of a buffer view: the stride for structured views, 4 for raw (R32_TYPELESS) views, else the
// format's size for the formats a typed buffer view commonly uses; 0 when unknown.
std::uint32_t buffer_view_element_size(const D3D12_SHADER_RESOURCE_VIEW_DESC& v) {
    if (v.Buffer.StructureByteStride) return v.Buffer.StructureByteStride;
    switch (v.Format) {
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT: case DXGI_FORMAT_R32G32B32A32_UINT:
    case DXGI_FORMAT_R32G32B32A32_SINT: return 16;
    case DXGI_FORMAT_R32G32B32_TYPELESS: case DXGI_FORMAT_R32G32B32_FLOAT: case DXGI_FORMAT_R32G32B32_UINT:
    case DXGI_FORMAT_R32G32B32_SINT: return 12;
    case DXGI_FORMAT_R32G32_TYPELESS: case DXGI_FORMAT_R32G32_FLOAT: case DXGI_FORMAT_R32G32_UINT:
    case DXGI_FORMAT_R32G32_SINT: case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_UNORM: case DXGI_FORMAT_R16G16B16A16_UINT: case DXGI_FORMAT_R16G16B16A16_SNORM:
    case DXGI_FORMAT_R16G16B16A16_SINT: return 8;
    case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_R32_UINT: case DXGI_FORMAT_R32_SINT:
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_UINT:
    case DXGI_FORMAT_R8G8B8A8_SNORM: case DXGI_FORMAT_R8G8B8A8_SINT: case DXGI_FORMAT_R16G16_TYPELESS:
    case DXGI_FORMAT_R16G16_FLOAT: case DXGI_FORMAT_R16G16_UINT: case DXGI_FORMAT_R16G16_SINT:
    case DXGI_FORMAT_R10G10B10A2_UNORM: case DXGI_FORMAT_R10G10B10A2_UINT: case DXGI_FORMAT_R11G11B10_FLOAT: return 4;
    case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_R16_FLOAT: case DXGI_FORMAT_R16_UINT: case DXGI_FORMAT_R16_SINT:
    case DXGI_FORMAT_R16_UNORM: case DXGI_FORMAT_R8G8_UNORM: case DXGI_FORMAT_R8G8_UINT: return 2;
    case DXGI_FORMAT_R8_TYPELESS: case DXGI_FORMAT_R8_UNORM: case DXGI_FORMAT_R8_UINT: case DXGI_FORMAT_R8_SINT: return 1;
    default: return 0;
    }
}

// Device slot 70: a shader-resource view of a buffer named by address, with no resource object (measured: the retail
// executable's wrapper at RVA 0x4ecc800, called from 0x5bdba67 and five other sites, passes RCX = a buffer
// D3D12_RESOURCE_DESC {BUFFER, width = stride * count}, RDX = a 0x40-byte view description that is a
// D3D12_SHADER_RESOURCE_VIEW_DESC (copied field by field by 0x4ecc890; format R32_TYPELESS, BUFFER, mapping 0x1688 at
// that site) followed at +0x28 by the buffer's GPU address, and R8 = the destination CPU descriptor handle).
// An address inside a slot-133 range is made a view of that range's resource, FirstElement moved by the offset; any
// other address gets a null view (logged), since the layer has no buffer there.
HRESULT proxy_create_placed_resource_x(DeviceProxy* self, void* va, const D3D12_RESOURCE_DESC* xbox_desc,
                                       std::uint32_t state, const IID* riid, void** out);

// A view by address of memory no slot-133 resource covers: the console needs no resource object for it (the
// view's T# names the memory), so the resource is made here from the description the title passes with the view,
// placed at that address as slot 133 would place it (which records it for later views). VIctory (GPL-3, by
// Marvisak) does the same when a placed view's heap slot is read; ideas only, no code. PROJECTL6_VIEW_RESOURCES=0
// turns it off (the views stay null, as before).
bool create_at_view_address(DeviceProxy* self, std::uint64_t va, const D3D12_RESOURCE_DESC* desc) {
    static const bool on = [] {
        char v[8] = {};
        return !(pl6_env::GetA("PROJECTL6_VIEW_RESOURCES", v, sizeof v) && v[0] == '0');
    }();
    if (!on || !desc || !va) return false;
    const bool buffer = desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
    if (desc->Dimension < D3D12_RESOURCE_DIMENSION_BUFFER || desc->Dimension > D3D12_RESOURCE_DIMENSION_TEXTURE3D ||
        !desc->Width || (!buffer && (!desc->Height || !desc->DepthOrArraySize || desc->MipLevels > 16 ||
                                      desc->Width > 16384 || desc->Height > 16384)))
        return false;
    void* object = nullptr;
    const HRESULT hr = proxy_create_placed_resource_x(self, reinterpret_cast<void*>(va), desc, 0xFFFFFFFFu,
                                                      &__uuidof(ID3D12Resource), &object);
    static std::atomic<unsigned> shown{0};
    const unsigned n = shown.fetch_add(1, std::memory_order_relaxed);
    if (n < 24 || (n & (n - 1)) == 0 || FAILED(hr))
        std::fprintf(stderr, "[rt] d3d12_xs: slot 70 view #%u: resource made at 0x%llx (dimension %d %llux%ux%u mips %u "
                     "format %u layout 0x%x) -> 0x%08lx\n", n + 1, static_cast<unsigned long long>(va),
                     static_cast<int>(desc->Dimension), static_cast<unsigned long long>(desc->Width), desc->Height,
                     static_cast<unsigned>(desc->DepthOrArraySize), static_cast<unsigned>(desc->MipLevels),
                     static_cast<unsigned>(desc->Format), static_cast<unsigned>(desc->Layout),
                     static_cast<unsigned long>(hr));
    // PROJECTL6_TEXTURE_VIEW_KEEP: marked as made for a view by address (sweep_textures_locked).
    if (object && !buffer) {
        std::lock_guard lock(g_placed_ranges_mutex);
        for (auto it = g_placed_textures.rbegin(); it != g_placed_textures.rend(); ++it)
            if (it->resource == object) {
                it->view_made = true;
                break;
            }
    }
    // Slot 133 took its own reference for the registry; the creation reference is handed to no one.
    if (object) static_cast<ID3D12Resource*>(object)->Release();
    return SUCCEEDED(hr) && object;
}

// PROJECTL6_TEXTURE_MATCH (default on; =0 off): run 188 had set-0 views in BC7 (16 bytes per 4x4 block) of BC1 images
// (8 bytes) and of a 16x10 R16G16B16A16_FLOAT image, from slot 70 views by address: the texture found at the address
// was an older one the title had placed there, not the one the view's resource description names. Such a view makes
// the sampler address up to one image size past the image's own memory (run 187: a read 0x3a000 past a 0x30000
// image) and shows the old picture (the slideshow's first picture, then grey). The slot-70 view's resource
// description is compared with the texture at the address: dimension, width, height, depth or array size, mip count
// (0: any), and the format's element bytes and block edge; the view format's element too. A different texture is
// made at the address from that description (slot 133's path: uploaded from the title's memory there, the registry
// and PROJECTL6_TEXTURE_REPLACE refile the older one's descriptors), and the view goes to it. A view whose own format does
// not fit the texture that matches, or a texture that cannot be made, gets a null view (the fallback), never the
// mismatching texture. Counted every 10 s.
struct TextureMatchStats {
    std::atomic<std::uint64_t> mismatching{0}, format_class{0}, extent{0}, mips{0}, view_format{0}, recreated{0},
        fallback{0}, logged{0};
    std::atomic<ULONGLONG> started{0}, line_at{0};
    std::mutex mutex;                                         // leaf: recreated_at
    std::unordered_map<std::uint64_t, std::uint32_t> recreated_at;  // re-creations by title address
};
static TextureMatchStats& texture_match_stats() {
    static TextureMatchStats s;
    return s;
}
static bool pl6_texture_match() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_TEXTURE_MATCH", v, sizeof v) && v[0] == '0');
    }();
    return on;
}
// Which way `have` (the texture at the address) differs from `want` (the title's description): bit 0 format class,
// bit 1 extent or dimension, bit 2 mips. 0: the same texture.
static unsigned texture_desc_mismatch(const D3D12_RESOURCE_DESC& have, const D3D12_RESOURCE_DESC& want) {
    unsigned kinds = 0;
    std::uint32_t hb = 4, hd = 1, wb = 4, wd = 1;
    element_shape(have.Format, hb, hd);
    element_shape(want.Format, wb, wd);
    if (want.Format != DXGI_FORMAT_UNKNOWN && (hb != wb || hd != wd)) kinds |= 1;
    if (have.Dimension != want.Dimension || have.Width != want.Width || have.Height != want.Height ||
        have.DepthOrArraySize != want.DepthOrArraySize)
        kinds |= 2;
    if (want.MipLevels && have.MipLevels && have.MipLevels != want.MipLevels) kinds |= 4;
    return kinds;
}
// Whether a view in `view` fits a texture of format `texture`: the same element bytes and block edge.
static bool texture_view_fits(DXGI_FORMAT view, DXGI_FORMAT texture) {
    if (view == DXGI_FORMAT_UNKNOWN) return true;
    std::uint32_t vb = 4, vd = 1, tb = 4, td = 1;
    element_shape(view, vb, vd);
    element_shape(texture, tb, td);
    return vb == tb && vd == td;
}
static void texture_match_line(std::uint64_t va, const char* what, const D3D12_RESOURCE_DESC& have,
                               const D3D12_RESOURCE_DESC* want, DXGI_FORMAT view) {
    TextureMatchStats& s = texture_match_stats();
    const std::uint64_t n = s.logged.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 24 || (n & (n - 1)) == 0)
        std::fprintf(stderr, "[rt] d3d12_xs: PROJECTL6_TEXTURE_MATCH #%llu at 0x%llx: %s; view format %u; texture there: "
                     "dimension %d %llux%ux%u mips %u format %u; title's description: dimension %d %llux%ux%u mips %u "
                     "format %u\n", static_cast<unsigned long long>(n), static_cast<unsigned long long>(va), what,
                     unsigned(view), int(have.Dimension), static_cast<unsigned long long>(have.Width), have.Height,
                     unsigned(have.DepthOrArraySize), unsigned(have.MipLevels), unsigned(have.Format),
                     want ? int(want->Dimension) : -1, static_cast<unsigned long long>(want ? want->Width : 0),
                     want ? want->Height : 0u, want ? unsigned(want->DepthOrArraySize) : 0u,
                     want ? unsigned(want->MipLevels) : 0u, want ? unsigned(want->Format) : 0u);
    const ULONGLONG now = GetTickCount64();
    ULONGLONG zero = 0;
    s.started.compare_exchange_strong(zero, now);
    ULONGLONG last = s.line_at.load(std::memory_order_relaxed);
    const bool periodic = now - last >= 10000 && s.line_at.compare_exchange_strong(last, now);
    if (periodic)
        std::fprintf(stderr, "[rt] d3d12_xs: PROJECTL6_TEXTURE_MATCH over %.1f s: %llu mismatching T# (by kind: format class "
                     "%llu, extent %llu, mips %llu, view format %llu), %llu re-created, %llu fallback\n",
                     double(now - s.started.load()) / 1000.0, static_cast<unsigned long long>(s.mismatching.load()),
                     static_cast<unsigned long long>(s.format_class.load()),
                     static_cast<unsigned long long>(s.extent.load()), static_cast<unsigned long long>(s.mips.load()),
                     static_cast<unsigned long long>(s.view_format.load()),
                     static_cast<unsigned long long>(s.recreated.load()),
                     static_cast<unsigned long long>(s.fallback.load()));
    // A storm (the same few addresses alternating between two textures) or new textures: the top addresses.
    if (periodic) {
        std::vector<std::pair<std::uint32_t, std::uint64_t>> top;
        std::size_t distinct = 0;
        {
            std::lock_guard lock(s.mutex);
            distinct = s.recreated_at.size();
            top.reserve(distinct);
            for (const auto& [address, count] : s.recreated_at) top.emplace_back(count, address);
        }
        const std::size_t shown = std::min<std::size_t>(top.size(), 6);
        std::partial_sort(top.begin(), top.begin() + std::ptrdiff_t(shown), top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::string text;
        for (std::size_t k = 0; k < shown; ++k) {
            char item[48];
            std::snprintf(item, sizeof item, " 0x%llx x%u", static_cast<unsigned long long>(top[k].second),
                          top[k].first);
            text += item;
        }
        std::fprintf(stderr, "[rt] d3d12_xs: PROJECTL6_TEXTURE_MATCH re-creations at %zu distinct addresses; most:%s\n",
                     distinct, text.empty() ? " none" : text.c_str());
    }
}
// PROJECTL6_TEXTURE_MATCH_RETURNS (diagnostic, default on; =0 off): whether re-creations come back to a texture an address
// held before (A -> B -> A: two textures the title aliases at one address, each view re-creating and re-uploading the
// other). The last 256 replaced descriptions are kept with their address; a re-creation whose description matches one
// of them at the same address counts as a return, logged at the 1st, 2nd, 4th, ... with how many re-creations ago.
// Measures whether a "last N textures per address" cache would save uploads. Leaf mutex, no allocation.
static void texture_match_note_return(std::uint64_t va, const D3D12_RESOURCE_DESC& replaced,
                                      const D3D12_RESOURCE_DESC& wanted) {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_TEXTURE_MATCH_RETURNS", v, sizeof v) && v[0] == '0');
    }();
    if (!on) return;
    struct Entry {
        std::uint64_t va;
        D3D12_RESOURCE_DESC desc;
    };
    static std::mutex m;
    static Entry ring[256] = {};
    static std::uint64_t written = 0, returns = 0;
    std::uint64_t ago = 0, n = 0;
    {
        std::lock_guard lock(m);
        const std::uint64_t kept = written < 256 ? written : 256;
        for (std::uint64_t i = 1; i <= kept && !ago; ++i) {
            const Entry& e = ring[(written - i) % 256];
            if (e.va == va && texture_desc_mismatch(e.desc, wanted) == 0) ago = i;
        }
        ring[written % 256] = {va, replaced};
        ++written;
        if (ago) n = ++returns;
    }
    if (ago && (n & (n - 1)) == 0)
        std::fprintf(stderr, "[rt] d3d12_xs: PROJECTL6_TEXTURE_MATCH_RETURNS #%llu at 0x%llx: re-created as a texture this "
                     "address held %llu re-creation(s) ago (dimension %d %llux%ux%u mips %u format %u): a per-address "
                     "texture cache would have saved this upload\n", static_cast<unsigned long long>(n),
                     static_cast<unsigned long long>(va), static_cast<unsigned long long>(ago), int(wanted.Dimension),
                     static_cast<unsigned long long>(wanted.Width), wanted.Height, unsigned(wanted.DepthOrArraySize),
                     unsigned(wanted.MipLevels), unsigned(wanted.Format));
}

// The texture a slot-70 view at `va` may be made on: the one there when it matches the title's description, else
// one made from that description; null (a null view) when none fits.
static ID3D12Resource* matching_texture_at(DeviceProxy* self, std::uint64_t va, const D3D12_RESOURCE_DESC* desc,
                                           DXGI_FORMAT view, ID3D12Resource* texture) {
    if (!texture || !pl6_texture_match()) return texture;
    TextureMatchStats& s = texture_match_stats();
    D3D12_RESOURCE_DESC have = texture->GetDesc();
    const unsigned kinds = desc ? texture_desc_mismatch(have, *desc) : 0u;
    if (kinds) {
        s.mismatching.fetch_add(1, std::memory_order_relaxed);
        if (kinds & 1) s.format_class.fetch_add(1, std::memory_order_relaxed);
        if (kinds & 2) s.extent.fetch_add(1, std::memory_order_relaxed);
        if (kinds & 4) s.mips.fetch_add(1, std::memory_order_relaxed);
        // PROJECTL6_TEXTURE_CARRY: the older texture kept alive over the re-creation (the registry may drop it meanwhile).
        ID3D12Resource* const older = rt::d3d12_xs::texture_carry_hook ? texture : nullptr;
        if (older) older->AddRef();
        ID3D12Resource* made = create_at_view_address(self, va, desc) ? find_placed_texture(va) : nullptr;
        if (older && made && made != texture) rt::d3d12_xs::texture_carry_hook(older, made);
        if (older) older->Release();
        if (!made || made == texture) {  // (the view-format test below still guards the made one)
            s.fallback.fetch_add(1, std::memory_order_relaxed);
            texture_match_line(va, "a different texture than the one there, and none could be made: NULL VIEW",
                               have, desc, view);
            return nullptr;
        }
        s.recreated.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard lock(s.mutex);
            ++s.recreated_at[va];
        }
        texture_match_line(va, "a different texture than the one there: made anew from the title's description",
                           have, desc, view);
        texture_match_note_return(va, have, *desc);  // PROJECTL6_TEXTURE_MATCH_RETURNS
        texture = made;
        have = made->GetDesc();
    }
    if (!texture_view_fits(view, have.Format)) {
        if (!kinds) s.mismatching.fetch_add(1, std::memory_order_relaxed);
        s.view_format.fetch_add(1, std::memory_order_relaxed);
        s.fallback.fetch_add(1, std::memory_order_relaxed);
        texture_match_line(va, "the view's format has another element size or block than the texture: NULL VIEW",
                           have, desc, view);
        return nullptr;
    }
    return texture;
}

void proxy_buffer_view_at_address(DeviceProxy* self, const D3D12_RESOURCE_DESC* resource_desc,
                                  const std::uint8_t* view, std::uint64_t handle) {
    note_slot(70);
    if (!view || !handle) return;
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    std::memcpy(&srv, view, sizeof(srv));
    std::uint64_t va = 0;
    std::memcpy(&va, view + 0x28, sizeof(va));
    static std::atomic<unsigned> logged{0};
    const bool log = logged.fetch_add(1, std::memory_order_relaxed) < 12;
    PlacedRange range{};
    const std::uint32_t element = buffer_view_element_size(srv);
    if (srv.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && va && !find_placed_range(va, range))
        create_at_view_address(self, va, resource_desc);
    // Every null view written below: once per reason with the view, then counted at powers of two.
    const auto null_reason = [&](const char* why) {
        static std::mutex mutex;
        static std::map<std::string, unsigned long long> counts;
        unsigned long long n = 0;
        {
            std::lock_guard lock(mutex);
            n = ++counts[why];
        }
        if ((n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12_xs: slot 70 NULL view (%s) #%llu: va 0x%llx, range base 0x%llx size "
                         "0x%llx, dimension %u, format %u, element %u bytes, %u elements, first %llu\n", why, n,
                         static_cast<unsigned long long>(va), static_cast<unsigned long long>(range.base),
                         static_cast<unsigned long long>(range.size), static_cast<unsigned>(srv.ViewDimension),
                         static_cast<unsigned>(srv.Format), element, srv.Buffer.NumElements,
                         static_cast<unsigned long long>(srv.Buffer.FirstElement));
    };
    const bool buffer = srv.ViewDimension == D3D12_SRV_DIMENSION_BUFFER;
    const bool in_range = buffer && va && find_placed_range(va, range);
    if (in_range && element) {
        // The view starts at the exact byte address. The title sub-allocates with 16-byte steps, so a stride-64
        // buffer is mostly not at a whole element from the range's base: the whole elements go to FirstElement and
        // the rest is added to the V#'s base after it is written (GFX10 V#: base in dword 0 and dword 1 [15:0]).
        // Before, such a view was written null (P: the instance-transform buffers of the drawing mesh draws).
        const std::uint64_t offset = va - range.base;
        const std::uint64_t rest = offset % element;
        srv.Buffer.FirstElement += offset / element;
        auto* words = reinterpret_cast<std::uint32_t*>(SIZE_T(handle));
        self->real->CreateShaderResourceView(range.resource, &srv, D3D12_CPU_DESCRIPTOR_HANDLE{SIZE_T(handle)});
        if (rest && (words[0] || words[1])) {
            const std::uint64_t base = (std::uint64_t(words[0]) | (std::uint64_t(words[1] & 0xffff) << 32)) + rest;
            words[0] = std::uint32_t(base);
            words[1] = (words[1] & 0xffff0000u) | std::uint32_t((base >> 32) & 0xffff);
            static std::atomic<unsigned> shifted{0};
            const unsigned n = shifted.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 8 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12_xs: slot 70 buffer view #%u at 0x%llx: %llu bytes past a whole %u-byte "
                             "element of its range (base 0x%llx); the V# base is the exact address\n", n,
                             static_cast<unsigned long long>(va), static_cast<unsigned long long>(rest), element,
                             static_cast<unsigned long long>(range.base));
        }
        if (!words[0] && !words[1]) null_reason("the device wrote a null V# (see its buffer SRV line)");
        if (log)
            std::fprintf(stderr, "[rt] d3d12_xs: slot 70 buffer view at 0x%llx (+0x%llx in a slot-133 range), format "
                         "%u, %u elements of %u bytes\n", static_cast<unsigned long long>(va),
                         static_cast<unsigned long long>(va - range.base), static_cast<unsigned>(srv.Format),
                         srv.Buffer.NumElements, element);
        return;
    }
    if (buffer) null_reason(!va ? "no address" : !in_range ? "no slot-133 range holds the address" : "element size 0 for the format");
    // A texture view by address (VIctory, GPL-3, by Marvisak: ideas only -- its placed SRVs carry the resource and
    // view descriptions and the address, and make the view of the texture at that memory). Before, every texture
    // view here was written null, so whatever sampled it read zeros. The view description (Shader4ComponentMapping
    // included) is the title's; the texture is the slot-133 one placed at that address.
    if (srv.ViewDimension != D3D12_SRV_DIMENSION_BUFFER && va) {
        static std::atomic<unsigned> hits{0}, misses{0};
        ID3D12Resource* texture = find_placed_texture(va);
        if (!texture && create_at_view_address(self, va, resource_desc)) texture = find_placed_texture(va);
        texture = matching_texture_at(self, va, resource_desc, srv.Format, texture);  // PROJECTL6_TEXTURE_MATCH
        if (texture) {
            self->real->CreateShaderResourceView(texture, &srv, D3D12_CPU_DESCRIPTOR_HANDLE{SIZE_T(handle)});
            const unsigned n = hits.fetch_add(1, std::memory_order_relaxed);
            if (n < 16 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12_xs: slot 70 texture view #%u at 0x%llx (dimension %u, format %u, "
                             "mapping 0x%x) made on the slot-133 texture there\n", n + 1,
                             static_cast<unsigned long long>(va), static_cast<unsigned>(srv.ViewDimension),
                             static_cast<unsigned>(srv.Format), srv.Shader4ComponentMapping);
            return;
        }
        const unsigned n = misses.fetch_add(1, std::memory_order_relaxed);
        if (n < 16 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12_xs: slot 70 texture view #%u at 0x%llx (dimension %u, format %u): no "
                         "slot-133 texture starts there, null view written\n", n + 1,
                         static_cast<unsigned long long>(va), static_cast<unsigned>(srv.ViewDimension),
                         static_cast<unsigned>(srv.Format));
    }
    // Not a buffer the layer has: a null view of the same kind keeps the slot defined.
    D3D12_SHADER_RESOURCE_VIEW_DESC null_desc = srv;
    null_desc.Buffer.FirstElement = 0;
    if (null_desc.Format == DXGI_FORMAT_UNKNOWN && !null_desc.Buffer.StructureByteStride)
        null_desc.Format = DXGI_FORMAT_R32_UINT;
    self->real->CreateShaderResourceView(nullptr, &null_desc, D3D12_CPU_DESCRIPTOR_HANDLE{SIZE_T(handle)});
    if (log)
        std::fprintf(stderr, "[rt] d3d12_xs: slot 70 view at 0x%llx (dimension %u, format %u, width %llu): not in a "
                     "slot-133 range, null view written\n", static_cast<unsigned long long>(va),
                     static_cast<unsigned>(srv.ViewDimension), static_cast<unsigned>(srv.Format),
                     resource_desc ? static_cast<unsigned long long>(resource_desc->Width) : 0ull);
}

// Device slot 61: the console's CreateSampler (desc, CPU descriptor handle). The retail title builds an 0x54-byte
// description (RVA 0x12b96b0, called through 0x12b9800); the fields below are read from that code, not from a header:
//   +0x04 min, +0x08 mag, +0x0c mip filter (1 = point, 2 = linear), +0x10 a fourth filter word (unused here),
//   +0x14 reduction (0 standard, 1 comparison, 2 minimum, 3 maximum), +0x18/+0x1c/+0x20 address U/V/W (copied bytes),
//   +0x24 MinLOD, +0x28 MaxLOD, +0x30 MipLODBias, +0x34 MaxAnisotropy (5 bits), +0x40 ComparisonFunc (1 = NEVER by
//   default), +0x44 the border colour (float4).
// ASSUMPTION: the filter, reduction and address values use these encodings; anything out of the PC's range is clamped
// (address to WRAP, comparison to NEVER) and logged. Unmeasured against the console.
HRESULT proxy_create_sampler_x(DeviceProxy* self, const std::uint8_t* x, D3D12_CPU_DESCRIPTOR_HANDLE handle) {
    note_slot(61);
    if (!x || !handle.ptr) return E_INVALIDARG;
    auto u32 = [&](std::size_t o) { std::uint32_t v; std::memcpy(&v, x + o, 4); return v; };
    auto f32 = [&](std::size_t o) { float v; std::memcpy(&v, x + o, 4); return v; };
    auto filter_type = [](std::uint32_t v) { return v >= 2 ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT; };
    auto address = [](std::uint32_t v) {
        return v >= 1 && v <= 5 ? static_cast<D3D12_TEXTURE_ADDRESS_MODE>(v) : D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    };
    const std::uint32_t reduction_word = u32(0x14);
    const auto reduction = static_cast<D3D12_FILTER_REDUCTION_TYPE>(reduction_word <= 3 ? reduction_word : 0);
    D3D12_SAMPLER_DESC desc{};
    desc.MaxAnisotropy = std::clamp<UINT>(u32(0x34), 1, 16);
    desc.Filter = desc.MaxAnisotropy > 1
                      ? D3D12_ENCODE_ANISOTROPIC_FILTER(reduction)
                      : D3D12_ENCODE_BASIC_FILTER(filter_type(u32(0x04)), filter_type(u32(0x08)),
                                                  filter_type(u32(0x0c)), reduction);
    desc.AddressU = address(u32(0x18));
    desc.AddressV = address(u32(0x1c));
    desc.AddressW = address(u32(0x20));
    desc.MipLODBias = std::isfinite(f32(0x30)) ? std::clamp(f32(0x30), -16.0f, 15.99f) : 0.0f;
    const std::uint32_t cmp = u32(0x40);
    desc.ComparisonFunc = cmp >= 1 && cmp <= 8 ? static_cast<D3D12_COMPARISON_FUNC>(cmp) : D3D12_COMPARISON_FUNC_NEVER;
    for (int i = 0; i < 4; ++i) desc.BorderColor[i] = f32(0x44 + 4 * i);
    desc.MinLOD = std::isfinite(f32(0x24)) ? f32(0x24) : 0.0f;
    desc.MaxLOD = std::isnan(f32(0x28)) ? D3D12_FLOAT32_MAX : f32(0x28);
    if (desc.MaxLOD < desc.MinLOD) desc.MaxLOD = desc.MinLOD;
    self->real->CreateSampler(&desc, handle);
    static std::atomic<unsigned> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 12)
        std::fprintf(stderr,
                     "[rt] d3d12_xs: slot 61 sampler: filters %u/%u/%u/%u reduction %u address %u/%u/%u lod %g..%g "
                     "bias %g aniso %u cmp %u -> filter 0x%x\n",
                     u32(0x04), u32(0x08), u32(0x0c), u32(0x10), reduction_word, u32(0x18), u32(0x1c), u32(0x20),
                     f32(0x24), f32(0x28), f32(0x30), u32(0x34), cmp, static_cast<unsigned>(desc.Filter));
    return S_OK;
}

// Device slot 127: CreateCommittedResource3 with the console's argument order (measured: the retail executable's
// RVA 0x193e1b4: RDX = D3D12_HEAP_PROPERTIES {DEFAULT, 0, 0, 1, 1}, R8 = heap flags 8, R9 = the resource description,
// then on the stack the initial barrier layout (0 or 0x1c), a D3D12_CLEAR_VALUE, null, 0, null, IID_ID3D12Resource and
// the out pointer: ten arguments, as ID3D12Device10::CreateCommittedResource3). The description is the console's
// 56-byte one (as slot 76's), copied into a D3D12_RESOURCE_DESC1 with no sampler-feedback region and the layout word
// made ROW_MAJOR for buffers and UNKNOWN otherwise; Xbox resource flag bits above the PC ones are dropped.
HRESULT proxy_create_committed_resource3(DeviceProxy* self, const D3D12_HEAP_PROPERTIES* heap,
                                         std::uint32_t heap_flags, const D3D12_RESOURCE_DESC* xbox_desc,
                                         std::uint32_t layout, const D3D12_CLEAR_VALUE* clear, std::uint64_t session,
                                         std::uint32_t castable_count, const DXGI_FORMAT* castable, const IID* riid,
                                         void** out) {
    note_slot(127);
    if (!out || !xbox_desc || !riid || !heap) return E_POINTER;
    *out = nullptr;
    D3D12_RESOURCE_DESC1 desc{};
    std::memcpy(&desc, xbox_desc, sizeof(D3D12_RESOURCE_DESC));
    const auto xbox_layout = static_cast<std::uint32_t>(desc.Layout);
    desc.Layout = desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR
                                                                     : D3D12_TEXTURE_LAYOUT_UNKNOWN;
    const auto xbox_flags = static_cast<std::uint32_t>(desc.Flags);
    desc.Flags = static_cast<D3D12_RESOURCE_FLAGS>(xbox_flags & 0x7ffu);
    ID3D12Device10* device10 = nullptr;
    if (FAILED(self->real->QueryInterface(IID_PPV_ARGS(&device10))) || !device10) return E_NOTIMPL;
    HRESULT hr = device10->CreateCommittedResource3(heap, static_cast<D3D12_HEAP_FLAGS>(heap_flags), &desc,
                                                    static_cast<D3D12_BARRIER_LAYOUT>(layout), clear,
                                                    reinterpret_cast<ID3D12ProtectedResourceSession*>(session),
                                                    castable_count, castable, *riid, out);
    if (FAILED(hr) && layout != 0) {
        // A layout the PC refuses for this resource: start it in COMMON rather than stop the title.
        hr = device10->CreateCommittedResource3(heap, static_cast<D3D12_HEAP_FLAGS>(heap_flags), &desc,
                                                D3D12_BARRIER_LAYOUT_COMMON, clear,
                                                reinterpret_cast<ID3D12ProtectedResourceSession*>(session),
                                                castable_count, castable, *riid, out);
    }
    // On the console the runtime takes a committed resource's memory from XMemAlloc with allocator id 0x80 and the
    // memory bits 0x8000 (bits 14..15), and the retail title hooks that to sub-allocate its first full-screen targets
    // from a fixed budget, asserting when more than 2 MiB is left (hook at RVA 0x56a2a60, registered at 0x247ad64, check
    // at 0x247af25). The layer's resource has its own memory, so the hook is called for the accounting only, with the
    // console's size (d3d12_xs_alloc_size.h; the PC size when that rule does not apply), and the block is not used.
    // ASSUMPTION: attribute bits other than the id and 0x8000 are unknown and passed as 0.
    if (SUCCEEDED(hr)) {
        if (const auto title_alloc = g_title_xmem_alloc.load(std::memory_order_acquire)) {
            D3D12_RESOURCE_DESC pc{};
            std::memcpy(&pc, &desc, sizeof(pc));
            UINT64 size = console_render_target_size(pc);
            if (!size) size = self->real->GetResourceAllocationInfo(0, 1, &pc).SizeInBytes;
            size = (size + 0xffff) & ~UINT64{0xffff};
            constexpr std::uint64_t kAttributes = (std::uint64_t{0x80} << 16) | 0x8000;
            void* const block = title_alloc(static_cast<std::size_t>(size), kAttributes);
            // PROJECTL6_COMMITTED_TITLE_VA (default on, =0 off): the block belongs to the resource, as on the console
            // (VIctory, Marvisak: "a resource's GPU address is its CPU address"): a texture reports it as its GPU
            // address, and the block goes back to the title's XMemFree hook when the resource is destroyed. Off, the
            // block is only accounted and never freed (the earlier rule).
            static const bool adopt = [] {
                char v[4] = {};
                return !(pl6_env::GetA("PROJECTL6_COMMITTED_TITLE_VA", v, sizeof v) && v[0] == '0');
            }();
            const bool adopted = adopt && block && *out && rt::d3d12_xs::committed_block_hook &&
                                 rt::d3d12_xs::title_xmem_free;
            if (adopted)
                rt::d3d12_xs::committed_block_hook(static_cast<ID3D12Resource*>(*out), block, kAttributes,
                                                   desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER);
            static std::atomic<unsigned> shown{0};
            if (shown.fetch_add(1, std::memory_order_relaxed) < 8)
                std::fprintf(stderr, "[rt] d3d12_xs: slot 127 %s %llu bytes through the title's XMemAlloc hook -> %p\n",
                             adopted ? "took" : "accounted", static_cast<unsigned long long>(size), block);
        }
    }
    device10->Release();
    if (SUCCEEDED(hr) && *out && desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && rt::d3d12_xs::texture_desc_hook)
        rt::d3d12_xs::texture_desc_hook(static_cast<ID3D12Resource*>(*out), *xbox_desc);
    static std::atomic<unsigned> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8 || FAILED(hr)) {
        std::fprintf(stderr,
                     "[rt] d3d12_xs: slot 127 CreateCommittedResource3: heap %d flags 0x%x dimension %d %llux%ux%u "
                     "format %u mips %u xbox layout 0x%x xbox flags 0x%x barrier layout 0x%x -> 0x%08lx\n",
                     static_cast<int>(heap->Type), heap_flags, static_cast<int>(desc.Dimension),
                     static_cast<unsigned long long>(desc.Width), desc.Height, static_cast<unsigned>(desc.DepthOrArraySize),
                     static_cast<unsigned>(desc.Format), static_cast<unsigned>(desc.MipLevels), xbox_layout, xbox_flags,
                     layout, static_cast<unsigned long>(hr));
    }
    return hr;
}

void** get_vtable();

// PROJECTL6_XG_TILED (xg_xs.h): one texture's allocation is its console XG size and alignment, as the console's
// GetResourceAllocationInfo answers (the PC device's own answer pads every subresource to 512 bytes and the whole to
// 4 or 64 KiB: a 128x128 BC1 chain is 16 KiB there, 12 KiB on the console). The title sizes the pages it streams a
// resource into from such answers (run 29: a 4-page read of data the file packs as 3 pages). Render targets and
// depth take their console size too (run 33: every placed resource's size the title kept was its XG size; keeping
// at least the PC size for them, with depth-stencil as one 8-byte surface, summed the Series S render graph's
// transients to 320 MiB of its fixed 297 MiB pool, the int3 at RVA 0x2473e88). PROJECTL6_XG_ALLOC_MAX=1 keeps at least
// the PC size for every texture (the earlier rule). True when the answer changed.
bool console_xg_size(UINT count, const D3D12_RESOURCE_DESC* xbox_descs, D3D12_RESOURCE_ALLOCATION_INFO& info) {
    if (count != 1 || !xbox_descs || info.SizeInBytes == ~0ull || !rt::xg::tiled_layouts() ||
        xbox_descs[0].Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
        return false;
    static const bool at_least_pc = [] {
        char v[4] = {};
        return pl6_env::GetA("PROJECTL6_XG_ALLOC_MAX", v, sizeof v) && v[0] == '1';
    }();
    const D3D12_RESOURCE_DESC& d = xbox_descs[0];
    std::uint64_t xg_alignment = 0;
    const UINT64 console = rt::xg::console_texture_size(d, &xg_alignment);
    if (!console || !xg_alignment) return false;
    D3D12_RESOURCE_ALLOCATION_INFO next = info;
    if (at_least_pc) {
        const UINT64 alignment = info.Alignment ? info.Alignment : 1;
        const UINT64 size = (console + alignment - 1) / alignment * alignment;
        if (size <= info.SizeInBytes) return false;
        next.SizeInBytes = size;
    } else {
        next.SizeInBytes = (console + xg_alignment - 1) / xg_alignment * xg_alignment;
        next.Alignment = xg_alignment;
        if (next.SizeInBytes == info.SizeInBytes && next.Alignment == info.Alignment) return false;
    }
    static std::atomic<unsigned> shown{0};
    const unsigned n = shown.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 64 || (n & (n - 1)) == 0)
        std::fprintf(stderr, "[rt] d3d12_xs: texture (dimension %d) %llux%ux%u mips %u format %u layout 0x%x flags 0x%x allocation "
                     "%llu (alignment 0x%llx) -> %llu (alignment 0x%llx), its console XG size (#%u)\n",
                     int(d.Dimension), static_cast<unsigned long long>(d.Width), d.Height, unsigned(d.DepthOrArraySize),
                     unsigned(d.MipLevels), unsigned(d.Format), unsigned(d.Layout), unsigned(d.Flags),
                     static_cast<unsigned long long>(info.SizeInBytes), static_cast<unsigned long long>(info.Alignment),
                     static_cast<unsigned long long>(next.SizeInBytes), static_cast<unsigned long long>(next.Alignment), n);
    info = next;
    return true;
}

// Device slot 133 is the console's CreatePlacedResourceX: (va, desc, state, clear, riid, out), measured on the retail
// executable (docs/retail_boot_chain.md, section 3.4). `va` is the start of a physical-page range the title has just
// mapped, `desc` a 56-byte description with Xbox bits above the PC resource flags and an Xbox layout word, and
// `state` is 0xFFFFFFFF, which is no PC state. The resource is a buffer on those pages, made by the handler the
// device behind the proxy registered (set_placed_at_va_handler), with the PC flags kept and the layout made
// ROW_MAJOR, as slot 76 does.
std::atomic<PlacedAtVaHandler> g_placed_at_va{nullptr};

HRESULT proxy_create_placed_resource_x(DeviceProxy* self, void* va, const D3D12_RESOURCE_DESC* xbox_desc,
                                       std::uint32_t state, const IID* riid, void** out) {
    note_slot(133);
    if (out) *out = nullptr;
    // Without a handler (a PC device behind the proxy, or none registered) the slot refuses like any slot past the
    // PC vtable, whatever its arguments.
    const PlacedAtVaHandler handler = g_placed_at_va.load(std::memory_order_acquire);
    if (!handler) return E_NOTIMPL;
    if (!out || !xbox_desc || !riid) return E_POINTER;
    // An integer mask: a D3D12_RESOURCE_FLAGS constant past the SDK's last enumerator is not a constant expression
    // for clang-cl with SDK 10.0.26100 (found in review). The cast is applied to the masked value at run time.
    constexpr std::uint32_t kPcResourceFlags = 0x7ff;
    D3D12_RESOURCE_DESC pc_desc = *xbox_desc;
    const auto xbox_flags = static_cast<std::uint32_t>(pc_desc.Flags);
    pc_desc.Flags = static_cast<D3D12_RESOURCE_FLAGS>(xbox_flags & kPcResourceFlags);
    if (pc_desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) pc_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[rt] d3d12_xs: slot 133 CreatePlacedResourceX: va=%p dimension=%d width=%llu xbox flags=0x%x "
                     "state=0x%x -> a buffer on the title's pages\n",
                     va, static_cast<int>(pc_desc.Dimension), static_cast<unsigned long long>(pc_desc.Width),
                     xbox_flags, state);
    }
    if (pc_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
        static std::atomic<unsigned> textures{0};
        if (textures.fetch_add(1, std::memory_order_relaxed) < 4000)
            std::fprintf(stderr,
                         "[rt] d3d12_xs: slot 133 texture va=%p dimension %d %llux%ux%u mips %u format %u xbox layout "
                         "0x%x xbox flags 0x%x\n",
                         va, static_cast<int>(pc_desc.Dimension), static_cast<unsigned long long>(pc_desc.Width),
                         pc_desc.Height, static_cast<unsigned>(pc_desc.DepthOrArraySize),
                         static_cast<unsigned>(pc_desc.MipLevels), static_cast<unsigned>(pc_desc.Format),
                         static_cast<unsigned>(xbox_desc->Layout), xbox_flags);
    }
    const HRESULT hr = handler(self->real, va, pc_desc, *riid, out);
    if (FAILED(hr)) {
        static std::atomic<unsigned> failed{0};
        if (failed.fetch_add(1, std::memory_order_relaxed) < 8)
            std::fprintf(stderr,
                         "[rt] d3d12_xs: slot 133 failed 0x%08lx: va=%p dimension %d %llux%ux%u mips %u format %u "
                         "samples %u xbox layout 0x%x xbox flags 0x%x\n",
                         static_cast<unsigned long>(hr), va, static_cast<int>(pc_desc.Dimension),
                         static_cast<unsigned long long>(pc_desc.Width), pc_desc.Height,
                         static_cast<unsigned>(pc_desc.DepthOrArraySize), static_cast<unsigned>(pc_desc.MipLevels),
                         static_cast<unsigned>(pc_desc.Format), pc_desc.SampleDesc.Count,
                         static_cast<unsigned>(xbox_desc->Layout), xbox_flags);
    }
    // Slot 70 makes buffer views from addresses in this range (proxy_buffer_view_at_address).
    if (SUCCEEDED(hr) && *out && pc_desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        auto* const resource = static_cast<ID3D12Resource*>(*out);  // riid is IID_ID3D12Resource
        resource->AddRef();
        std::vector<ID3D12Resource*> dropped;
        {
            std::lock_guard lock(g_placed_ranges_mutex);
            prune_textures_locked(dropped);
            prune_buffers_some_locked(dropped, 4);
            g_placed_ranges.emplace(reinterpret_cast<std::uint64_t>(va),
                                    PlacedBuffer{pc_desc.Width, resource, g_placed_order++});
            g_placed_largest = std::max<std::uint64_t>(g_placed_largest, pc_desc.Width);
        }
        release_pruned(dropped);
    } else if (SUCCEEDED(hr) && *out) {
        if (rt::d3d12_xs::texture_desc_hook)
            rt::d3d12_xs::texture_desc_hook(static_cast<ID3D12Resource*>(*out), *xbox_desc);
        if (rt::d3d12_xs::title_texture_hook)
            rt::d3d12_xs::title_texture_hook(static_cast<ID3D12Resource*>(*out), va,
                                             static_cast<std::uint32_t>(xbox_desc->Layout));
        // Slot 70 makes texture views from this base address (find_placed_texture).
        // The reference taken here keeps a texture the title released alive only until its address is placed
        // again or 4096 newer ones push it out (streamed textures must not pile up).
        auto* const resource = static_cast<ID3D12Resource*>(*out);
        resource->AddRef();
        ID3D12Resource* dropped = nullptr;
        ID3D12Resource* replaced = nullptr;  // PROJECTL6_TEXTURE_REPLACE: the older texture at this title address
        std::vector<ID3D12Resource*> pruned;
        std::vector<ID3D12Resource*> swept;  // PROJECTL6_TEXTURE_VALIDITY: the registry let them go
        {
            install_texture_page_hook();
            std::lock_guard lock(g_placed_ranges_mutex);
            prune_textures_locked(pruned);
            prune_buffers_some_locked(pruned, 4);
            const auto base = reinterpret_cast<std::uint64_t>(va);
            auto& v = g_placed_textures;
            if (g_texture_at.count(base)) {  // the list is searched only when the address is in it
                for (auto it = v.begin(); it != v.end(); ++it)
                    if (it->base == base) {
                        replaced = it->resource;
                        v.erase(it);
                        break;
                    }
            }
            // The one whose page went (textures_page_gone) before this one was placed there.
            if (ID3D12Resource* gone = take_gone_texture_locked(base)) {
                if (replaced) pruned.push_back(gone);
                else replaced = gone;
            }
            // PROJECTL6_TEXTURE_KEEP (default on; =0 the old 4096): how many slot-133 textures the registry keeps before it
            // drops the oldest. Run 151: the registry was full (4096, 4091 held only by it) while the scene streamed
            // in behind the loading screen, and the 13 slideshow pictures, placed early, went oldest-first while the
            // title still sampled them through their T#s (fd151: all 149 slideshow draws "hash table MISSING", "a
            // runtime image address with no live texture"; only the first picture ever showed). The sampled
            // textures were 155.6 MiB for 4190 of them (play.log 'slot-133 textures: sampled'), so 16384 costs about
            // 0.6 GiB of pageable VRAM. PROJECTL6_TEXTURE_KEEP_MAX=<n> sets another cap (1024..262144).
            static const std::size_t keep_max = [] {
                char v[16] = {};
                if (pl6_env::GetA("PROJECTL6_TEXTURE_KEEP", v, sizeof v) && v[0] == '0') return std::size_t(4096);
                char m[16] = {};
                if (pl6_env::GetA("PROJECTL6_TEXTURE_KEEP_MAX", m, sizeof m)) {
                    const unsigned long n = std::strtoul(m, nullptr, 10);
                    if (n >= 1024 && n <= 262144) return std::size_t(n);
                }
                return std::size_t(16384);
            }();
            if (pl6_texture_validity()) {
                if (v.size() >= std::max(keep_max, g_texture_sweep_at)) sweep_textures_locked(keep_max, swept);
            } else if (!dropped && v.size() >= keep_max) {
                dropped = v.front().resource;
                if (const auto at = g_texture_at.find(v.front().base); at != g_texture_at.end() && at->second == dropped)
                    g_texture_at.erase(at);
                v.erase(v.begin());
                static std::atomic<std::uint64_t> evicted{0};
                const std::uint64_t n = evicted.fetch_add(1, std::memory_order_relaxed) + 1;
                if ((n & (n - 1)) == 0)
                    std::fprintf(stderr, "[rt] d3d12_xs: PROJECTL6_TEXTURE_KEEP: %llu slot-133 textures dropped oldest-first "
                                 "at the registry's cap of %zu (a T# that still names one samples the fallback)\n",
                                 static_cast<unsigned long long>(n), keep_max);
            }
            // PROJECTL6_TEXTURE_VALIDITY: a lower bound of its bytes in the title's memory (mip 0 of every slice, no
            // tiling padding), for the sweep's overlap test.
            std::uint64_t bytes = 0;
            {
                std::uint32_t element = 0, dim = 1;
                element_shape(pc_desc.Format, element, dim);
                const std::uint64_t w = (pc_desc.Width + dim - 1) / dim;
                const std::uint64_t h = (std::uint64_t(std::max(1u, pc_desc.Height)) + dim - 1) / dim;
                bytes = w * h * element * std::max<std::uint64_t>(1, pc_desc.DepthOrArraySize);
            }
            v.push_back({base, std::uint64_t(xbox_desc->Layout), resource, bytes});  // size: the layout word
            g_texture_at[base] = resource;
        }
        for (ID3D12Resource* r : swept) r->Release();
        // PROJECTL6_TEXTURE_REPLACE: the title's descriptors of the older texture resolve to this one (texture_replaced).
        if (replaced && pl6_texture_replace() && rt::d3d12_xs::texture_replaced_hook)
            rt::d3d12_xs::texture_replaced_hook(replaced, resource);
        if (replaced) replaced->Release();
        if (dropped) dropped->Release();
        release_pruned(pruned);
    }
    return hr;
}

}  // namespace xs_impl
}  // namespace rt::d3d12_xs
