// Internal header of the device_vk.cpp split (phase 2a): the functions and small plain types of the pieces that are
// their own translation units, in rt::d3d12::vk_tu (device_vk.cpp's anonymous namespace takes them in with a
// using-directive). Only plain types without static members or static initialisation; no globals.
#pragma once

#include "device_vk_includes.h"

// ---- pipeline_state_helpers.cpp
namespace rt::d3d12::vk_tu {
bool vertex_format(DXGI_FORMAT format, VkFormat& out, UINT& bytes);
VkBlendFactor blend_factor(D3D12_BLEND blend);
VkBlendOp blend_op(D3D12_BLEND_OP op);
VkLogicOp logic_op(D3D12_LOGIC_OP op);
VkCompareOp compare_op(D3D12_COMPARISON_FUNC func);
VkStencilOp stencil_op(D3D12_STENCIL_OP op);
VkStencilOpState stencil_face(const D3D12_DEPTH_STENCILOP_DESC& face, UINT8 read_mask, UINT8 write_mask);
bool equal_semantic(const std::string& a, const char* b);
}  // namespace rt::d3d12::vk_tu

// ---- formats.cpp
namespace rt::d3d12::vk_tu {
struct Format {
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspects = 0;
    bool typeless = false;  // created with MUTABLE_FORMAT so typed views can reinterpret it
    bool d24_as_float = false;  // D24_UNORM_S8_UINT stored as D32_SFLOAT_S8_UINT (no D24 on the GPU)
    bool d24 = false;           // a D24_UNORM_S8_UINT family format, native or stored as D32
    bool r9g9b9e5_as_r32_uint = false;  // R9G9B9E5_SHAREDEXP UAV stored as mutable R32_UINT (no E5B9G9R9 storage)
    // A 96-bit R32G32B32 format, held in the R32G32B32A32 image `format` names (ResourceBinding::rgb96).
    bool rgb96 = false;
};

// 96-bit textures are always RGBA32 images, even where the GPU has an RGB32 one (most have none with optimal
// tiling): D3D12 places subresources at multiples of 512 bytes, Vulkan wants a copy's buffer offset to be a
// multiple of the 12-byte texel (VUID-vkCmdCopyBufferToImage-dstImage-07975), so copies need the repack either
// way (docs section 4.2).
constexpr Format rgb96_format(VkFormat wide, bool typeless = false) {
    Format format{wide, VK_IMAGE_ASPECT_COLOR_BIT, typeless};
    format.rgb96 = true;
    return format;
}
// The Xbox tiled layout word (slot 76, docs/d3d12_vulkan.md section 4.2) is outside D3D12_TEXTURE_LAYOUT's
// enumerators, so compare as an integer.
constexpr UINT kXboxTiledLayout = 0x101;

Format vulkan_format(DXGI_FORMAT format, bool depth);
Format texture_storage_format(DXGI_FORMAT format, bool depth);
VkFormat rgb96_named_format(VkFormat image_view_format);
VkFormat rgb96_view_format(VkFormat image_format, std::uint32_t gfx10_format);
pl6::BlockFormat footprint_block(const Format& format, VkImageAspectFlags aspect);
bool rgb96_refused(const D3D12_RESOURCE_DESC& desc);
bool alpha_unused(DXGI_FORMAT format);
bool rgba8_any_order(DXGI_FORMAT format);
UINT16 full_mips(UINT64 width, UINT height, UINT depth);
bool xr_bias_compatible(const D3D12_RESOURCE_DESC& desc);
bool is_tiled_layout(D3D12_TEXTURE_LAYOUT layout);
pl6::TargetView volume_rtv(pl6::ResourceId id, const D3D12_RESOURCE_DESC& resource, const D3D12_RENDER_TARGET_VIEW_DESC* view);
pl6::TargetView line_target_view(pl6::ResourceId id, const D3D12_RESOURCE_DESC& resource, UINT mip, UINT first_layer, UINT layer_count);
UINT view_slices(const D3D12_RESOURCE_DESC& resource, UINT first_layer, UINT layer_count);
}  // namespace rt::d3d12::vk_tu

// ---- texture_registry_early.cpp
namespace rt::d3d12::vk_tu {
// PROJECTL6_TEXTURE_LOOKUP: the last textures that went (~Resource), by runtime image address, so a T# naming a released
// address says what it was, when it went and how (diagnostic; a fixed table, the newest wins a slot).
struct ReleasedImage {
    std::uint64_t address = 0;
    ULONGLONG tick = 0;
    std::uint32_t width = 0, height = 0, mips = 0, format = 0;
    bool title_placed = false;  // a slot-133 texture: the registry held it, so the registry let it go last
    bool lingered = false;      // PROJECTL6_TEXTURE_LINGER kept its image (its views went all the same)
    bool handed_off = false;    // PROJECTL6_TEXTURE_REPLACE gave its address to a newer texture
};

std::mutex& image_owner_mutex();
std::unordered_map<std::uint64_t, ID3D12Resource*>& image_owners();
void note_released_image(const ReleasedImage& image);
unsigned pl6_texture_lookup_period();
bool find_released_image(std::uint64_t address, ReleasedImage& out);
}  // namespace rt::d3d12::vk_tu

// ---- pipeline_notes.cpp
namespace rt::d3d12::vk_tu {
// PROJECTL6_CS_CAPTURE=<name>[,<name>...] (console_cs_capture_slot): pipelines whose shader entry name contains a
// listed name (or its twin with the same SPIR-V words: 03084 = 03138, 03093 = 03141, 03117 = 03146), by id ->
// the listed name and the entry's own name.
struct CaptureNames {
    std::mutex mutex;
    std::vector<std::string> wanted;
    std::unordered_map<std::uintptr_t, std::pair<std::string, std::string>> pipelines;
};
// PROJECTL6_VRAM_MIRROR=<name part>[,...]: the compute pipelines whose entry name contains a listed part, by id -> name.
struct VramMirrorNames {
    std::mutex mutex;
    std::vector<std::string> wanted;
    std::unordered_map<std::uintptr_t, std::string> pipelines;
    std::atomic<bool> any{false};
};

bool frame_dump_configured();
std::mutex& pipeline_info_mutex();
std::unordered_map<std::uintptr_t, std::string>& pipeline_info();
void note_pipeline_info(std::uintptr_t id, const std::string& text);
std::mutex& cbuffer_loop_mutex();
std::unordered_map<std::uintptr_t, int>& cbuffer_loop_pipelines();
CaptureNames& capture_names();
std::mutex& compute_names_mutex();
std::unordered_map<std::uintptr_t, std::string>& compute_names();
std::unordered_map<std::uintptr_t, unsigned>& compute_flags_map();
std::mutex& pipeline_abi_mutex();
std::unordered_map<std::uintptr_t, ConsolePipelineAbi>& pipeline_abis();
void note_pipeline_abi(std::uintptr_t id, const pl6::ShaderEntry& e, bool pixel, bool mesh);
VramMirrorNames& vram_mirror_names();
void note_vram_mirror_pipeline(std::uintptr_t id, const std::string& entry);
bool vram_mirror_wanted_impl(std::uintptr_t pipeline);
bool refuse_depth_bounds();
std::mutex& probe_pipelines_mutex();
std::unordered_map<std::uintptr_t, std::string>& probe_pipelines();
void note_probe_pipeline(std::uintptr_t id, const std::string& entry);
}  // namespace rt::d3d12::vk_tu

// ---- diag_va_history.cpp
namespace rt::d3d12::vk_tu {
// PROJECTL6_VA_HISTORY (default on; =0 off): every GPU virtual-address range the driver binds or unbinds
// (VK_EXT_device_address_binding_report through a VK_EXT_debug_utils messenger: buffers, images, memory, the driver's
// own objects), kept in a ring of the last 262144 events (10 MiB; 42 MiB with the frames below). The read-invalid faults of runs 137..146 lie 10..50 MiB
// past small host imports and in none: the device-address space there is shared by imports, VRAM resources and
// the driver's own allocations, and an address that faults is one nothing is bound at now. The ring names what was
// bound there last and when it was unbound: a released import, a destroyed resource buffer or image, an internal
// driver object, or nothing ever (a pointer computed past any object). Printed by the device-fault report.
// PROJECTL6_VA_HISTORY_STACK (default on; =0 off): each event also keeps the calling thread and its return addresses
// (RtlCaptureStackBackTrace, 14 frames, no allocation), and the report names them (module + offset, and the symbol
// through dbghelp when the module has one): the code that made and the code that destroyed the object at a
// faulting address. Run 153: a 5.6 MiB VkBuffer with its own VkDeviceMemory at 0x65e6f0000 was bound and unbound in
// the same millisecond and read at +0x1a3000 31.7 s later, and no path that destroys a buffer that fast keeps its
// address; the frames say which one made it. 18 MiB for the ring.
static constexpr unsigned kPl6VaFrames = 14;
struct Pl6VaEvent {
    std::uint64_t base, size, handle;
    ULONGLONG tick;
    std::uint32_t object_type;
    std::uint8_t unbind, internal;
    std::uint8_t frame_count = 0;
    std::uint32_t thread = 0;
    void* frames[kPl6VaFrames] = {};
};
// PROJECTL6_IMAGE_BIND_SHORT (default on; =0 off) and PROJECTL6_NEAR: what each VkImage the runtime gave memory was made as
// (create info, requirements, the memory and offset it got, when, by which path), in a fixed table by handle (1 << 15
// slots, 32 probes, the oldest probed slot overwritten; filled at the bind, never per draw). Run 187 read 0x3a000
// past the end of a live 0x30000-byte image. The bind check: the requirement at the bind offset must fit the memory
// (or suballocation) the image got, at the required alignment; a short one is logged (first 16, then powers of two).
// The fault report (PROJECTL6_NEAR) names, for each data address, the nearest bound object below and above it and what
// held it, and for an image (or the memory of one) this entry.
struct Pl6ImageInfo {
    std::uint64_t handle = 0, memory = 0, req_size = 0, req_align = 0, mem_size = 0, offset = 0;
    ULONGLONG tick = 0;
    std::uint32_t width = 0, height = 0, depth = 0, layers = 0, mips = 0, format = 0, usage = 0, flags = 0;
    std::uint32_t samples = 0, type = 0;
    const char* path = "";
};
static constexpr std::size_t kPl6Images = std::size_t(1) << 15;
struct Pl6Images {
    std::mutex mutex;  // leaf
    std::vector<Pl6ImageInfo> slots = std::vector<Pl6ImageInfo>(kPl6Images);
    std::atomic<std::uint64_t> checked{0}, short_binds{0}, view_past{0};
};

bool pl6_on(const char* name);
Pl6Images& pl6_images();
bool pl6_image_bind_short_on();
std::size_t pl6_image_home(std::uint64_t handle);
bool pl6_image_of(std::uint64_t handle, Pl6ImageInfo& out);
bool pl6_image_on_memory(std::uint64_t memory, Pl6ImageInfo& out);
void pl6_note_image_bind(VkImage image, const VkImageCreateInfo& create, const VkMemoryRequirements& req, VkDeviceMemory memory, VkDeviceSize memory_size, VkDeviceSize offset, const char* path);
void pl6_image_line(const char* lead, const Pl6ImageInfo& i, ULONGLONG now);
const char* pl6_object_type_name(std::uint32_t t);
std::string pl6_frame_name(void* pc);
void pl6_import_region_report(std::uint64_t lo, std::uint64_t hi, std::uint64_t fault);
}  // namespace rt::d3d12::vk_tu
