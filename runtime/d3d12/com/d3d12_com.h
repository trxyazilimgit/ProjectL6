// D3D12 COM objects over the Vulkan backend (vk/vulkan_queue.h): command allocator, graphics command list,
// command queue and fence. Their vtables are the Windows SDK's (ID3D12GraphicsCommandList8, ID3D12CommandQueue,
// ID3D12CommandAllocator, ID3D12Fence1); every method not implemented here is a generated stub that reports its
// name once (tools/gen_d3d12_stubs.py). The Xbox-specific slots measured for the device do not apply to these
// interfaces as far as is known; docs/d3d12_vulkan.md section 3.1 lists what is still unverified.
//
// Contracts with the rest of the layer (the device proxy that will hand these objects out):
// - an ID3D12Resource's pl6::ResourceId is its pointer value; the device registers it with the VulkanContext;
// - so is an ID3D12QueryHeap's pl6::QueryHeapId, registered with its VkQueryPool;
// - the CPU handle of an RTV or DSV points at a pl6::TargetView in the device's descriptor heap.
#pragma once

#include <windows.h>
#include <d3d12.h>
#include <memory>
#include <vector>

#include "../gfx10/gfx10_descriptors.h"
#include "../../vk/vulkan_queue.h"

#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "../model/root_signature.h"
#include "../../vk/subgroup_size.h"

namespace pl6 {
class VulkanPresenter;
struct PresentPlanes;
struct VertexBufferView;
}

namespace rt::d3d12 {

// How a queue answers GetClockCalibration. With `calibrated` (vkGetCalibratedTimestampsKHR or its EXT alias, on a
// device whose time domains include DEVICE and QUERY_PERFORMANCE_COUNTER) both clocks are read in one call. Without
// it, the queue writes a timestamp query and reads QueryPerformanceCounter around it; that needs `get_device_proc`
// and a queue family with timestamp_valid_bits > 0. With neither, GetClockCalibration fails.
struct QueueClock {
    PFN_vkGetCalibratedTimestampsKHR calibrated = nullptr;
    PFN_vkGetDeviceProcAddr get_device_proc = nullptr;
    std::uint32_t timestamp_valid_bits = 0;
};

// `device` (optional) is what the object's GetDevice returns; the object holds a reference to it.
HRESULT create_command_queue(pl6::VulkanContext& context, VkQueue queue, std::uint32_t queue_family,
                             const D3D12_COMMAND_QUEUE_DESC& desc, REFIID riid, void** out,
                             IUnknown* device = nullptr, const QueueClock& clock = {},
                             std::shared_ptr<void> queue_lease = {});
HRESULT create_command_allocator(D3D12_COMMAND_LIST_TYPE type, REFIID riid, void** out, IUnknown* device = nullptr);
HRESULT create_command_list(D3D12_COMMAND_LIST_TYPE type, ID3D12CommandAllocator* allocator, REFIID riid,
                            void** out, IUnknown* device = nullptr, ID3D12PipelineState* initial_state = nullptr);
HRESULT create_fence(pl6::VulkanContext& context, UINT64 initial_value, D3D12_FENCE_FLAGS flags, REFIID riid,
                     void** out, IUnknown* device = nullptr);
HRESULT create_command_signature(pl6::IndirectKind kind, UINT byte_stride, REFIID riid, void** out,
                                 IUnknown* device = nullptr);
bool command_signature_info(ID3D12CommandSignature* signature, pl6::IndirectKind& kind, UINT& byte_stride);

// ID3D12Device1::SetEventOnMultipleFenceCompletion on fences from create_fence: sets `event` once every fence
// (D3D12_MULTIPLE_FENCE_WAIT_FLAG_ALL) or any fence (_ANY) has reached its value; a null event blocks until then.
HRESULT set_event_on_multiple_fence_completion(pl6::VulkanContext& context, ID3D12Fence* const* fences,
                                               const UINT64* values, UINT count,
                                               D3D12_MULTIPLE_FENCE_WAIT_FLAGS flags, HANDLE event);

std::shared_ptr<const pl6::TileHeapAllocation> tile_heap(ID3D12Heap* heap, const pl6::VulkanContext& context,
                                                           bool image, std::uint32_t memory_types);
bool is_sparse_image(ID3D12Resource* resource);

// The Vulkan objects a D3D12 device runs on. Vulkan 1.3 with dynamicRendering, synchronization2, timelineSemaphore
// and (when separate_depth_stencil_layouts is set) separateDepthStencilLayouts enabled.
struct VulkanDeviceInfo {
    PFN_vkGetInstanceProcAddr get_instance_proc = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;  // graphics queue used by staging and legacy single-queue callers
    std::uint32_t queue_family = 0;
    // Distinct handles from queue_family, when the creator requested more than one queue.
    // Empty for caller-owned devices that only supplied queue above.
    std::vector<VkQueue> command_queues;
    // The presenter's own VkQueue of queue_family, which no D3D12 queue or staging uses (null: it shares `queue`).
    // A present that holds its VkQueue then cannot stall the title's work (runs 61-65).
    VkQueue present_queue = VK_NULL_HANDLE;
    std::uint32_t compute_family = UINT32_MAX;
    std::uint32_t copy_family = UINT32_MAX;
    std::vector<VkQueue> compute_queues;
    std::vector<VkQueue> copy_queues;
    bool separate_depth_stencil_layouts = true;
    std::uint32_t max_push_constants_size = 0;
    bool push_constants_need_fallback = false;
    // maxBufferSize and maxMemoryAllocationSize, which cap the GPU address arena (vk/arena_size.h). 0: read from
    // the physical device when the D3D12 device is created; a test sets smaller ones to simulate a device.
    VkDeviceSize max_buffer_size = 0;
    VkDeviceSize max_memory_allocation_size = 0;
    // The subgroup sizes the device offers and whether subgroupSizeControl / computeFullSubgroups are enabled on it
    // (vk/subgroup_size.h). Default: nothing, so pipelines request no size.
    pl6::SubgroupSizeCaps subgroup;
    // Enabled: runtimeDescriptorArray, the dynamic indexing of sampled- and storage-image arrays, and update after
    // bind for sampled images, storage images and storage buffers. The device then keeps the bindless set 0 of
    // the translated shaders (docs section 3.4), and texture views and samplers are put in it as they are
    // created. bindless_partially_bound: descriptorBindingPartiallyBound is enabled as well.
    bool bindless = false;
    bool bindless_partially_bound = false;
    // samplerAnisotropy, samplerMirrorClampToEdge and samplerFilterMinmax enabled; without them such samplers are
    // approximated.
    bool sampler_anisotropy = false;
    bool sampler_mirror_clamp_to_edge = false;
    bool sampler_filter_minmax = false;
    // VK_KHR_calibrated_timestamps or VK_EXT_calibrated_timestamps is enabled on `device` (QueueClock).
    bool calibrated_timestamps = false;
    // VK_EXT_conditional_rendering (with its conditionalRendering feature) is enabled: SetPredication works, and
    // buffers are created with VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT. Without it a predicated list is
    // rejected at ExecuteCommandLists.
    bool conditional_rendering = false;
    bool storage_buffer_8bit = false; // storageBuffer8BitAccess enabled: byte-granular predicated buffer copies.
    // VK_EXT_conservative_rasterization is enabled on the logical device. Tier 1/2 depend on the physical
    // precision/overestimation properties; Tier 2 also requires post-snap degenerate triangles.
    bool conservative_rasterization = false;
    // Opt in only for shader libraries whose InnerCoverage input contract uses FullyCoveredEXT. The device
    // still checks physical Tier 2 and fullyCoveredFragmentShaderInputVariable properties. The standalone
    // device leaves this false until the Xbox PS input mapping is confirmed (synthetic GLSL is not that ABI).
    bool inner_coverage_abi = false;
    // VK_EXT_host_image_copy and its hostImageCopy feature are enabled on `device`: WriteToSubresource and
    // ReadFromSubresource on textures in CPU-visible heaps copy on the CPU instead of through a staging submit.
    bool host_image_copy = false;
    // VK_KHR_shader_fma and its shaderFmaFloat32 feature are enabled on `device`: translated shaders built with
    // `rdna2spirv.py --fma khr` (OpFmaKHR, capability FMAKHR in the index) can be created. Without it only the
    // default `--fma glsl` shaders can.
    bool shader_fma = false;
    bool shader_subgroup_clock = false;
    bool shader_device_clock = false;
    // The caller enabled textureCompressionBC on this logical device.
    bool texture_compression_bc = false;
    // Optional device features the caller enabled. Without occlusionQueryPrecise, D3D12_QUERY_TYPE_OCCLUSION counts
    // are only zero or non-zero; without pipelineStatisticsQuery, pipeline-statistics query heaps are refused.
    bool occlusion_query_precise = false;
    bool pipeline_statistics_query = false;
    bool presentation = false;  // VK_KHR_surface + VK_KHR_win32_surface on the instance, VK_KHR_swapchain on the device
    // VK_KHR_swapchain_maintenance1 (or VK_EXT_swapchain_maintenance1) and its swapchainMaintenance1 feature are
    // enabled on the device, with VK_KHR_get_surface_capabilities2 and the matching *_surface_maintenance1 on the
    // instance (only meaningful with `presentation`): a vsync swapchain can switch to IMMEDIATE or FIFO_RELAXED per
    // present, which PresentX's ImmediateThresholdPercent uses.
    bool swapchain_maintenance1 = false;
    // VK_EXT_swapchain_colorspace is enabled on the instance (with `presentation`): the surface can list its HDR10
    // (ST.2084) formats, which a PresentX plane in HDR10 uses. Without it HDR10 planes are tone mapped to SDR.
    bool swapchain_colorspace = false;
    // VK_EXT_image_view_min_lod and its minLod feature are enabled on the logical device.
    bool image_view_min_lod = false;
    // VK_KHR_vertex_attribute_divisor or VK_EXT_vertex_attribute_divisor with vertexAttributeInstanceRateDivisor.
    bool vertex_attribute_divisor = false;
    // Pixel-shader extensions translated shaders can declare, each enabled with its feature where the GPU has it:
    // VK_KHR_fragment_shader_barycentric (BaryCoordKHR / PerVertexKHR reads), VK_EXT_fragment_shader_interlock
    // (fragmentShaderPixelInterlock: POPS shaders run in PixelInterlockOrderedEXT) and VK_KHR_maintenance8 (texel
    // offsets outside gathers: the index's needs_maintenance8).
    bool fragment_shader_barycentric = false;
    bool fragment_shader_interlock = false;
    bool maintenance8 = false;
    // The instance enabled VK_EXT_debug_utils: SetMarker/BeginEvent/EndEvent become debug labels. Otherwise they
    // do nothing.
    bool debug_utils = false;
    // Vulkan 1.2 bufferDeviceAddress is enabled: buffers and shader-visible heaps then live in the GPU address
    // arena and have console VAs (docs section 3.3), and GetGPUVirtualAddress returns those addresses; ray tracing
    // needs it too. Without it, GetGPUVirtualAddress returns 0 and pipelines cannot be created.
    bool buffer_device_address = false;
    // Optional VK_KHR_acceleration_structure + VK_KHR_deferred_host_operations + VK_KHR_ray_query are enabled:
    // GetRaytracingAccelerationStructurePrebuildInfo and BuildRaytracingAccelerationStructure (BLAS + TLAS) work.
    bool ray_tracing = false;
    // BuildRaytracingAccelerationStructure writes the console's XDXR BVH4 records into the destination buffer
    // (vk/xdxr_build.h), the layout the game's translated traversal shaders read, instead of building a
    // VkAccelerationStructureKHR; needs buffer_device_address and the GPU address arena. The standalone device sets it
    // unless PROJECTL6_RT_AS=khr (docs/d3d12_vulkan.md 4.8); with it set, ray_tracing is not enabled.
    bool xdxr_acceleration_structures = false;
    // VK_EXT_mesh_shader with its meshShader feature is enabled on `device` (taskShader is not needed: the game's
    // shaders have no amplification stage). Mesh-shader PSOs and DispatchMesh work, and CheckFeatureSupport reports
    // D3D12_MESH_SHADER_TIER_1; without it mesh PSOs are refused and the tier is NOT_SUPPORTED.
    bool mesh_shader = false;
    // VK_KHR_pipeline_library + VK_EXT_graphics_pipeline_library with graphicsPipelineLibrary are enabled on
    // `device` (PROJECTL6_GPL=1 on the standalone device; off by default): graphics pipelines are linked from
    // separately compiled parts (vk/graphics_pipeline_library.h) kept in their own pipeline cache.
    bool graphics_pipeline_library = false;
    // The core features enabled on `device`. Graphics PSOs that need independentBlend, fillModeNonSolid,
    // depthBiasClamp or dualSrcBlend are refused unless it is set here.
    VkPhysicalDeviceFeatures features{};
    // Vulkan 1.2 shaderOutputLayer / shaderOutputViewportIndex enabled on `device`: a translated vertex shader that
    // writes the layer or viewport declares ShaderLayer / ShaderViewportIndex (the index's `features`).
    bool shader_output_layer = false;
    bool shader_output_viewport_index = false;
    // The translator's output folder for pipeline creation. An empty value uses PROJECTL6_SHADERS or the packaged path.
    std::string shader_dir;
    // VK_EXT_custom_border_color (with customBorderColors and customBorderColorWithoutFormat) is enabled on
    // `device`: samplers with custom border colours pass them through to Vulkan. Without it, custom border
    // colours fall back to transparent black.
    bool custom_border_color = false;
    bool custom_border_color_without_format = false;
    // VK_EXT_external_memory_host is enabled on `device` when this is non-zero (its
    // minImportedHostPointerAlignment): OpenExistingHeapFromAddress backs a heap with the caller's own committed
    // memory. Zero: existing heaps stay unsupported.
    VkDeviceSize host_pointer_alignment = 0;
};

// A Vulkan-backed ID3D12Device (PC ABI, up to ID3D12Device11) on caller-owned Vulkan objects, which must outlive
// the device and every object it created. Wrap it in rt::d3d12_xs::create_device_proxy for the Xbox ABI.
HRESULT create_vulkan_device(const VulkanDeviceInfo& info, REFIID riid, void** out);

// The same, on a Vulkan instance and device of its own (destroyed with the D3D12 device). Picks the first discrete
// GPU with the features above. PROJECTL6_VK_VALIDATION=1 enables VK_LAYER_KHRONOS_validation.
//
// The queue test settings (PROJECTL6_VK_MAX_QUEUES_PER_FAMILY, PROJECTL6_VK_GRAPHICS_FAMILY_ONLY; docs/testing.md) give
// the device fewer Vulkan queues than the GPU has, so the tests run the path where D3D12 queues share one. Only the
// tests apply them: the game's device (d3d12_xs, PROJECTL6_D3D12=vulkan) passes `ignore`, so a variable left set does
// not serialize the game's queues; it says once that it ignores them.
enum class QueueTestSettings { apply, ignore };
HRESULT create_vulkan_device_standalone(REFIID riid, void** out,
                                        QueueTestSettings queue_test_settings = QueueTestSettings::apply);

// projectl6rt --precompile: makes the standalone device, waits for the PSO warm-up to compile
// every pipeline of %LOCALAPPDATA%\ProjectL6\pso_journal.bin into the pipeline cache, saves the cache and returns the
// exit code (0, or 2 when some failed). No title runs.
int precompile_pipelines();

// Tells a device from create_vulkan_device* that `outer` (the Xbox-ABI proxy that owns it) is what its children's
// GetDevice must return. No reference is taken: the outer object owns the device. `outer` may be the proxy's
// IDXGIDevice1 pointer (what create_device_proxy returns for that IID); the proxy itself becomes the outer. For a
// proxy it also makes the proxy's IDXGIDevice1::GetAdapter return this layer's adapter (d3d12_xs_device.h).
void set_device_outer(ID3D12Device* device, IUnknown* outer);

// The VkImage behind a texture created by such a device, or VK_NULL_HANDLE. For tests and the swapchain.
VkImage vulkan_image(ID3D12Resource* resource);
// The VkBuffer behind a buffer created by such a device, or VK_NULL_HANDLE. For tests.
VkBuffer vulkan_buffer(ID3D12Resource* resource);
// What a device from create_vulkan_device* was created with (enabled features included), or null. For tests.
const VulkanDeviceInfo* vulkan_device_info(ID3D12Device* device);
// True when `device` has VK_KHR_acceleration_structure + VK_KHR_ray_query enabled.
bool device_supports_ray_tracing(ID3D12Device* device);

// Xbox device slot 133 (the console's CreatePlacedResourceX): a buffer on the caller's own pages at `address`, which
// becomes its console VA. The pages are imported with VK_EXT_external_memory_host, so what the CPU writes there is
// what the GPU reads. A buffer description only; E_NOTIMPL on a device that is not the Vulkan layer, without the
// extension, or for a texture.
HRESULT create_buffer_at_host_address(ID3D12Device* device, void* address, const D3D12_RESOURCE_DESC& desc,
                                      REFIID riid, void** out);
// The VkAccelerationStructureKHR registered for `va` on `device`, or VK_NULL_HANDLE. For tests.
VkAccelerationStructureKHR vulkan_acceleration_structure(ID3D12Device* device, D3D12_GPU_VIRTUAL_ADDRESS va);

// The property flags of the Vulkan memory type behind a resource created by such a device, or 0. For tests.
VkMemoryPropertyFlags vulkan_memory_flags(ID3D12Resource* resource);

// Whether the requested colour format has an integer numeric class.
bool color_resolve_format_is_integer(DXGI_FORMAT format);

// Whether both resources use the requested typed, non-integer colour format for a regional average resolve.
bool color_resolve_format_matches(DXGI_FORMAT format, ID3D12Resource* dst, ID3D12Resource* src);

// Whether a resolve of one depth or stencil plane can be replayed: both resources are depth-stencil textures of
// `format` (a depth format, or a plane's shader-resource format such as R24_UNORM_X8_TYPELESS), the source
// multisampled and the destination not, the same plane on both sides, MIN or MAX (or AVERAGE of the depth plane by
// its own format), the destination offset the source rectangle's corner (or 0, 0 without one), and the Vulkan device
// has the mode.
bool depth_stencil_resolve_supported(DXGI_FORMAT format, ID3D12Resource* dst, UINT dst_subresource, UINT x, UINT y,
                                     ID3D12Resource* src, UINT src_subresource, const D3D12_RECT* rect,
                                     D3D12_RESOLVE_MODE mode);

// The maxPushConstantsSize in bytes of the Vulkan physical device behind `device`, or 0 if not a Vulkan device.
std::uint32_t device_max_push_constants_size(ID3D12Device* device);

// True when `device`'s Vulkan physical device has maxPushConstantsSize < 144 bytes, requiring
// the uniform-buffer fallback for the 16-byte tail (heap/code base).
bool device_push_constants_need_fallback(ID3D12Device* device);

// True when `device` puts upload-heap buffers in DEVICE_LOCAL | HOST_VISIBLE memory: its GPU has Resizable BAR and
// PROJECTL6_UPLOAD_SYSMEM is not set (D3D-96).
bool device_upload_in_vram(ID3D12Device* device);

// True when the device can map reserved buffers onto its D3D12 heaps.
bool device_sparse_buffer_tiles(ID3D12Device* device);

// The size in bytes of the device's GPU address arena, or 0 without one. For tests.
std::uint64_t device_arena_size(ID3D12Device* device);

// Title-placed shader-visible descriptor heaps (Xbox). On the console a shader-visible heap's memory comes from
// XMemAlloc, which a title may hook to put the heap at an address of its own and then checks that
// GetCPUDescriptorHandleForHeapStart returns it (the retail executable, RVA 0x1cf336a). When a placement function is
// set, a shader-visible heap asks it for its CPU storage (NumDescriptors * descriptor size bytes); a null result keeps
// the heap in the arena as before. Such a heap keeps its GPU half in the arena, and sync_placed_descriptor_heaps()
// copies every placed heap's CPU bytes there: call it before work that reads descriptors is submitted.
using DescriptorHeapPlacement = void* (*)(std::size_t bytes);
void set_descriptor_heap_placement(DescriptorHeapPlacement placement);
// PROJECTL6_HEAP_SYNC_DIRTY (default on; =0 the old full memcpy at every call): a host shadow of each mirror, and only the
// 4 KiB pages whose title bytes differ from it are written to the arena. PROJECTL6_HEAP_SYNC_WAIT (default on; =0 off):
// before a page that changed is written, every earlier submission (and every ExecuteCommandLists that already took
// its heap bytes and has not returned yet) must have completed on the GPU; so each submission reads the heap as it
// was at its ExecuteCommandLists. The wait gives up only after PROJECTL6_HEAP_SYNC_WAIT_STALL_MS (default 15000) in which
// no retire ticket completed and none was submitted (a GPU that makes progress, however slowly, is waited for), or
// after PROJECTL6_HEAP_SYNC_WAIT_MAX_MS in all (default 0: no such bound). PROJECTL6_TABLE_DRIFT (default
// on): see console_table_drift_record. Lock order: the sync mutex, then g_placed_heaps_mutex (a leaf); the GPU waits
// hold neither.
void sync_placed_descriptor_heaps();
// The matching end of one ExecuteCommandLists (set_after_execute_hook).
void placed_heaps_after_execute();
// PROJECTL6_TABLE_DRIFT (default on; =0 off; PROJECTL6_TABLE_DRIFT_WATCH=<comma list of shader names>, default lib_ms_11105,
// lib_ms_11513, lib_vs_12927, lib_vs_12926, lib_cs_02138): a draw or dispatch of a watched pipeline records, at record
// time and rate-limited, the first 0x200 bytes of each root table (user-data words 0..15 that point into a placed
// heap) as the title has them, with a sequence number. ExecuteCommandLists marks the list's records submitted
// (console_table_drift_submitted, with the retire ticket before it). Each heap sync compares them with the title's
// bytes and the mirror: a slot that changed while its submission has certainly not completed is logged as
// "PROJECTL6_TABLE_DRIFT: ...", and the device-fault report lists the records still open ("PROJECTL6_TABLE_DRIFT at the fault").
// `list` identifies the command list. No allocation per draw (a fixed ring).
// PROJECTL6_DRAW_RECORD (default on; =0 off): every draw and dispatch, of any pipeline, also gets a record-time fingerprint
// in a fixed ring (PROJECTL6_DRAW_RECORD_RING entries, default 32768, ~20 MiB): per root table in a placed heap (up to four), a
// 64-bit hash of its first PROJECTL6_DRAW_RECORD_BYTES (default 2048) title bytes and the 16-byte slots a shader of that
// kind reads (mesh: D3D s9 +0x20/40/60/80/c0 and s8 +0x600/920/ac0/b20; vertex: s9 +0x40..+0x160; else the first
// eight), the pipeline and the retire ticket. The returned id (0: none) goes with the draw to its breadcrumb; the
// device-loss report prints, for the draws the GPU was in, those slots at record time, in the title now and in the
// mirror now, decoded as V#s, with the hashes and the V#s of the table that cover the faulting address.
std::uint32_t console_table_drift_record(const void* list, std::uintptr_t pipeline, const std::uint32_t* user_data,
                                         bool compute, bool mesh = false);
// PROJECTL6_FRAME_LATENCY (default on; =0 off): PresentX notes the retire ticket submitted by then
// (console_frame_present); WaitFrameEventX (console_frame_latency_wait) blocks while more than `latency` presents
// (SetFrameIntervalX's, 3 for the title; PROJECTL6_FRAME_LATENCY=<n> overrides) are not complete on the GPU, as the console
// paces the title. Gives up after PROJECTL6_FRAME_LATENCY_STALL_MS (default 5000) without GPU progress.
void console_frame_present();
void console_frame_latency_wait(unsigned latency);
// ExecuteCommandLists of `list`: before the queue gets it (after = false: the retire ticket then is a lower bound of
// its own) and after the call (after = true: an upper bound, unless the batch was held).
void console_table_drift_submitted(const void* list, bool after);

// The bindless set 0 a device with VulkanDeviceInfo::bindless keeps (vulkan_bindless.h), and its layout: what a
// pipeline whose shader declares set-0 bindings is created with and binds. Null without such a set. The set is
// brought up to date at every ExecuteCommandLists.
VkDescriptorSet bindless_set(ID3D12Device* device);
// What the bindless set did without waiting (D3D-314): table generations made because a flush grew the table or
// changed live entries, the retired ones not freed yet, and vkDeviceWaitIdle calls made for it (always 0 unless
// PROJECTL6_BINDLESS_IDLE_WAIT=1 restores the old wait, to compare frame times). All 0 without a bindless set.
struct BindlessStats {
    std::uint64_t generations_made = 0;
    std::uint64_t retired_pending = 0;
    std::uint64_t device_idle_waits = 0;
};
BindlessStats bindless_stats(ID3D12Device* device);
VkDescriptorSetLayout bindless_set_layout(ID3D12Device* device);
// The bindless index the descriptor hash table holds for the 8 key dwords of a T# (or the 4 of an S# followed by
// 0xFFFFFFFF x4), 0 (the fallback) when it has none or `device` has no such set. For tests.
std::uint32_t bindless_hash_lookup(ID3D12Device* device, const std::uint32_t (&key)[8]);
// The free indices of that set's 2D image and sampler arrays: how many more distinct 2D T#s and S#s
// CreateShaderResourceView and CreateSampler can register before they log that the array is full. Zeros when
// `device` has no such set. For tests.
struct BindlessRoom {
    std::uint32_t images_2d = 0;
    std::uint32_t samplers = 0;
};
BindlessRoom bindless_room(ID3D12Device* device);
// Gives each S# a sampler in that set and a key in its hash table, as CreateSampler does, without a heap slot: for
// the literal S#s a shader builds from immediates (`literal_samplers` in the shader index). An S# that has them
// already is left as it is. E_INVALIDARG when `device` is not such a device; E_FAIL when one of them could not be
// registered (no bindless set, or its sampler array is full), the others are registered all the same.
HRESULT register_samplers(ID3D12Device* device, std::span<const pl6::gfx10::SamplerWords> samplers);
// True when GetClockCalibration on `queue` reads calibrated timestamps, false when it submits a timestamp query
// (or `queue` is not one of this module's queues). For tests.
bool queue_uses_calibrated_timestamps(ID3D12CommandQueue* queue);

// Creates a Vulkan-backed IDXGIFactory4 bound to `device`'s VulkanContext, instance, physical device, and queue.
// Its CreateSwapChainForHwnd registers swapchain backbuffers directly with the device's VulkanContext.
HRESULT create_dxgi_factory(ID3D12Device* device, REFIID riid, void** out);

// SDRWhiteLevel of DISPLAYCONFIG_SDR_WHITE_LEVEL (1000 = 80 nits) to nits.
float sdr_white_nits_from_level(unsigned long level);

// Puts back buffers of a device from create_vulkan_device* into a window (pl6::VulkanPresenter), for the
// presentation front end the game uses (DXGI or PresentX, still open). Holds a reference to the device.
class WindowPresenter {
public:
    WindowPresenter(IUnknown* device, std::unique_ptr<pl6::VulkanPresenter> presenter);
    ~WindowPresenter();
    WindowPresenter(const WindowPresenter&) = delete;
    WindowPresenter& operator=(const WindowPresenter&) = delete;

    // `back_buffer` is a colour texture in D3D12's PRESENT state. sync_interval 0 presents without vsync.
    // S_OK also covers a skipped present while the window is minimised.
    // `src_rect` (when not null) limits the blit to that part of the texture, which is stretched to the window.
    // `tear` (with sync_interval > 0): present in the tearing mode when the swapchain has one (tear_supported()), so a
    // frame that missed its vblank is shown at once; last_present_tore() tells whether that happened.
    HRESULT present(ID3D12Resource* back_buffer, UINT sync_interval, const D3D12_RECT* src_rect = nullptr,
                    bool tear = false);
    // A black frame, nothing read (PresentX with no planes).
    HRESULT present_blank(UINT sync_interval);
    // One or two planes composed (VulkanPresenter::present_planes); `planes` names the textures by ResourceId, so the
    // caller fills it with resource_id(). DXGI_ERROR_UNSUPPORTED for a source the compose pass cannot read.
    HRESULT present_planes(const pl6::PresentPlanes& planes, UINT sync_interval, bool tear = false);
    // PROJECTL6_DEBUG_VIEW: VulkanPresenter::debug_viewable (a destroyed resource is false).
    bool debug_viewable(pl6::ResourceId id, pl6::ResourceBinding* out);
    // The swapchain holds HDR10 (ST.2084) values; and a test hook (VulkanPresenter::force_hdr_encoding).
    bool hdr_active() const;
    void force_hdr_encoding(bool on);
    std::uint64_t composed_presents() const;  // presents that went through the compose pass
    // Nits of SDR white the user set in Windows for the output the window is on (DISPLAYCONFIG_SDR_WHITE_LEVEL), or 0 when
    // it cannot be read (no window, no display config, not Windows). Only meaningful while hdr_active().
    float display_sdr_white_nits() const;
    void set_window(HWND window) { window_ = window; }
    bool tear_supported() const;
    bool last_present_tore() const;
    std::uint64_t tear_presents() const;
    // Screenshot support for tests: every presented frame is also copied to host memory (call before presenting).
    bool enable_capture();
    // See VulkanPresenter::set_abort: polled while a present waits for a swapchain image.
    void set_abort(std::function<bool()> abort);
    // See VulkanPresenter::read_back: false after a present skipped while the window is minimised, too.
    bool read_back(std::vector<std::uint8_t>& pixels, VkExtent2D* extent, VkFormat* format);
    // See VulkanPresenter::disable_capture and sample_lit (the startup probe: first non-black present).
    void disable_capture();
    bool sample_lit(std::uint32_t step, std::uint8_t threshold, std::uint32_t& lit, std::uint32_t& samples);
    VkExtent2D extent() const;
    std::uint64_t presented() const;

private:
    IUnknown* device_;
    HWND window_ = nullptr;
    std::unique_ptr<pl6::VulkanPresenter> presenter_;
};

// Whether `device` (from create_vulkan_device*) was created with VK_EXT_swapchain_colorspace on its instance.
bool device_has_swapchain_colorspace(ID3D12Device* device);

// Null when `device` is not a Vulkan device created with presentation, or the window cannot be presented to.
std::unique_ptr<WindowPresenter> create_window_presenter(ID3D12Device* device, HWND window);

// Starts loading the translated shaders' index (PROJECTL6_SHADERS or shader_path.txt) on a thread of its own, so the
// first device finds it loaded. PROJECTL6_SPIRV_INDEX_PREFETCH=0: not started (the device loads it on first use).
void prefetch_shader_library();

// Startup diagnostics (the idle dumps of start_hang_dump_watch): the title called ExecuteCommandLists now; a present
// with non-black content was seen (the dumps stop).
void note_execute_for_startup();
void note_startup_frame_lit();

// Where each root parameter's arguments go in the 32 user-data dwords the translated shaders read (docs section
// 3.5). Built when a Vulkan device creates the root signature. A signature can be bound at either bind point, so it
// carries both layouts:
//   - graphics: rt::rootsig::pack() (from s0, two dwords per table; D3D-448 keeps it until per-stage user-data windows
//     exist, because a mesh shader (s16) and a pixel shader (s8) share one push-constant block);
//   - compute: rt::rootsig::pack_stage(Stage::Compute), the measured console layout (from s4, one dword per table).
// A layout that refuses the signature is marked unusable; binding the signature there invalidates the list.
struct RootArgumentLayout {
    struct Parameter {
        rt::rootsig::ParamType type;
        std::uint32_t user_offset;     // graphics: first dword; unused for a parameter with no dwords
        std::uint32_t constant_count;  // constants only
        std::uint32_t compute_offset = rt::rootsig::kNoSgpr;  // compute: first user SGPR
        std::uint32_t console_offset = rt::rootsig::kNoSgpr;  // graphics, console layout: first user SGPR
    };
    std::vector<Parameter> parameters;
    bool graphics_ok = true;
    bool compute_ok = true;
    bool console_ok = false;  // pack_stage(Stage::Vertex) placed it
    // PROJECTL6_COMPUTE_SPILL: the compute layout's spill array (rt::rootsig::pack_stage_spill), in dwords; 0 none.
    std::uint32_t compute_spill_dwords = 0;
};
// PROJECTL6_COMPUTE_SPILL: a copy of a compute root-argument spill array in GPU-visible memory, for s[0:1] (a ring in
// the arena, like console_vertex_table); 0 when there is none.
std::uint64_t console_spill_table(const std::uint32_t* dwords, std::size_t count);

// PROJECTL6_GRAPHICS_LAYOUT=console: graphics root arguments take the console layout of a vertex or pixel program
// (rt::rootsig::pack_stage(Stage::Vertex): from s8, one dword per table), and each draw fills the system SGPRs
// below them the way the console's command processor does for a VS: s[0:1] the address of a table of vertex-buffer
// V#s (one 16-byte V# per input slot, console_vertex_table), s2 the base vertex, s3 the first instance. The
// programs read them so (lib_vs_00823: `s_load_dwordx4 s[8:11], s[0:1]`, then `buffer_load ... idxen` with
// v0 + s2; its table at s8 with s9 = 0). A mesh program (s16) is not covered.
bool console_graphics_layout();
// The console VA (an arena offset, which the translated shaders reach as heap_base + VA) of a table holding one V#
// per view, valid until the ring it is taken from wraps (64 Ki tables); 0 when there is none.
std::uint64_t console_vertex_table(const pl6::VertexBufferView* views, std::size_t count);
bool console_arena_peek(std::uint64_t offset, void* out, std::size_t bytes);
// The buffer descriptors (V#s) of the console descriptor table at arena offset `table` (`dwords` long): each one
// whose base is the title's own committed host memory (not a resource the runtime made) has those pages imported into
// the title address window, so the shaders' buffer loads through it read them instead of zeros.
// Returns how many V#-looking descriptors past the first 64 dwords the scan found (inside the window).
// `outcome` (optional): 0 a narrow scan (64 dwords or fewer, not cached), 1 skipped (that table's bytes unchanged),
// 2 skipped (a table with the same bytes was scanned), 3 scanned. A table in a title-placed heap is read from the
// title's bytes, not the arena mirror (synced only at submission).
// PROJECTL6_RESIDENT_HEAP step 3: a draw or dispatch with tables is recorded under `pipeline` (measurement only).
void console_note_program(std::uintptr_t pipeline, bool graphics);
std::size_t console_import_table_buffers(std::uint64_t table, std::size_t dwords, std::uintptr_t pipeline = 0,
                                         int* outcome = nullptr);
// Bumped whenever the import scan's seen set loses pages: a table cache older than it must scan again.
std::uint64_t console_table_scan_generation();
// PROJECTL6_VSHARP_MISS_LOG (default on; =0 off): once per compute pipeline, a buffer base a dispatch hands it (a root
// table V# or a root descriptor) inside the title address window with no import there, so the shader reads the
// scratch page. `what` names where the base came from.
// `table`, `table_offset`, `words` (optional): the table V# it came from, printed with the line.
void console_note_dispatch_base(std::uintptr_t pipeline, std::uint64_t va, std::uint64_t bytes, const char* what,
                                std::uint64_t table = 0, std::uint64_t table_offset = 0,
                                const std::uint32_t* words = nullptr);
// Imports the title's committed host pages holding [va, va + bytes) into the title address window (no-op when they
// already are); false when they are not committed host memory or the import fails.
bool console_import_title_va(std::uint64_t va, std::uint64_t bytes);
// PROJECTL6_ROOT_VIEW_IMPORT: a root view (root SRV / CBV / UAV address) a draw or dispatch binds, imported like
// console_import_title_va over `bytes` (0: PROJECTL6_ROOT_VIEW_IMPORT_KB); one not importable yet in the slot-31 GPU range
// is imported when slot 31 maps it (PROJECTL6_SLOT31_IMPORT). `what` names it in the log. False when PROJECTL6_ROOT_VIEW_IMPORT=0
// or the address is not imported.
bool console_import_root_view(std::uint64_t va, std::uint64_t bytes, const char* what);
// Copies the texture shadows the title wrote since the last call to their images (PROJECTL6_SHADOW_UPLOAD).
void console_upload_shadows();
// PROJECTL6_FRAME_DUMP: a pipeline's shader names and blend state ("?" when unknown).
std::string console_pipeline_info(std::uintptr_t pipeline);
// PROJECTL6_FRAME_DUMP: the T# at arena offset `offset`, decoded, with the texture behind it (one line).
std::string console_texture_probe(std::uint64_t offset);
// PROJECTL6_FAULT_TABLES: a recorded direct dispatch (its user data and group counts), for the device-fault report.
void console_fault_tables_note(std::uintptr_t pipeline, const std::uint32_t* ud, std::uint32_t x, std::uint32_t y,
                               std::uint32_t z);
// PROJECTL6_FRAME_DUMP_PROBE: the live texture at a T# image address (AddRef'd), or null; its VkFormat in *vk_format.
ID3D12Resource* console_image_owner(std::uint64_t address, int* vk_format);
// PROJECTL6_E5_RENDER_TARGET (default on; =0 off): R9G9B9E5_SHAREDEXP render targets stored as R32_UINT take draws whose pixel
// shaders pack RGB9E5 (vk/spirv/e5_target_fragment.h) and clears of the packed colour. The device notes each such target
// (its RTV); OMSetRenderTargets finds a bound one and record_draw counts the draws into it (a periodic log line).
bool pl6_e5_render_target();
void console_e5_target_note(std::uintptr_t resource, unsigned width, unsigned height);
int console_e5_target_slot(std::uintptr_t resource);  // -1: not a noted E5 target
// Counts a draw into a noted target; a pipeline that console_e5_pipeline_packed never named loses its output (logged).
void console_e5_target_draw(int slot, std::uintptr_t pipeline);
void console_e5_pipeline_packed(std::uintptr_t pipeline);  // the PSO packs RGB9E5 at its E5 location(s)
// PROJECTL6_E5_STORAGE (default on; =0 no log, no scan): the UAV T# of an R9G9B9E5 image stored as R32_UINT. bind_image puts
// its R32_UINT view at the uint storage binding and at r32ui; the float storage binding keeps the fallback. False
// until one is bound. The compute table scan names the dispatches whose tables hold it.
bool pl6_e5_storage();
bool console_e5_storage_words(std::uint32_t out[8]);
void console_e5_storage_note(const std::uint32_t words[8], std::uint64_t address, std::uint32_t gfx10_format,
                             std::uint32_t index, int dimension);
// True for a pipeline whose shader loops on a constant-buffer dword (lib_cs_03138, cb[+0x24]); its dispatches
// warn when that buffer is null or the dword is 0 (a ~4 billion round loop, a TDR).
bool console_pipeline_loops_on_cbuffer(std::uintptr_t pipeline);
// 1: lib_cs_03138 (loops on its constant buffer's +0x24 count), 2: lib_cs_03141 (loops on a zero heap header); 0: other.
int console_pipeline_loop_kind(std::uintptr_t pipeline);
// The GPU-side guard (vk/shaders/cs_guard.comp): a slot for one guarded dispatch. False: off or unavailable.
struct CsGuardSlot {
    std::uintptr_t pipeline = 0;   // the guard pipeline's id in the context
    pl6::ResourceId args = 0;  // the slot buffer
    std::uint64_t offset = 0;      // this dispatch's VkDispatchIndirectCommand in it
    std::uint64_t slot_address = 0, counter_address = 0;
};
bool console_cs_guard_slot(CsGuardSlot& out);
// PROJECTL6_VRAM_MIRROR=<program name part>[,<part>...] (default off; vk/shaders/cs_vram_mirror.comp): around each
// dispatch of a matching compute program, the title-window pages its table V#s cover are copied into a VRAM pool,
// the window header points at a variant page table naming the copies for the dispatch, and the dwords it changed
// are written back after it. True when `pipeline` is one of them (cheap: an atomic when none is listed).
bool console_vram_mirror_wanted(std::uintptr_t pipeline);
struct VramMirrorSlot {
    std::uintptr_t pipeline = 0;    // the mirror pipeline's id in the context
    std::uint64_t slot_address = 0;
    std::uint32_t pages = 0;        // the mode 2 / 4 workgroups
    bool full_table = false;        // mode 1 copies the whole table (the variant's first use)
};
// Takes the pages (console VAs, any order, duplicates allowed) the record-time plan found for this dispatch of
// `pipeline`; keeps those inside the title window up to PROJECTL6_VRAM_MIRROR_MAX_MB, fills a slot (one per distinct page
// list, reused). False: nothing to mirror, or the mirror could not be set up (logged), the dispatch reads the import.
bool console_vram_mirror_slot(std::uintptr_t pipeline, std::vector<std::uint64_t>&& pages, std::uint64_t vsharps,
                              std::uint64_t skipped, VramMirrorSlot& out);
// PROJECTL6_CS_CAPTURE merged: one image the GPU copies right before the captured dispatch and again right after it
// (PROJECTL6_CS_CAPTURE_GPU_IMAGE_MB), in the same command list: mip 0 (every slice of a volume, slice 0 of an array).
struct CsGpuImageCopy {
    ID3D12Resource* owner = nullptr;  // AddRef'd; released once the copies are recorded
    std::uintptr_t buffer = 0;        // the capture image buffer's resource id
    std::uint64_t before = 0, after = 0;  // byte offsets of the two copies in it
    UINT width = 0, height = 0, depth = 0, row_pitch = 0;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
};
// PROJECTL6_CS_CAPTURE (vk/shaders/cs_capture.comp): a capture slot for this dispatch of `pipeline` when it is one
// of the listed pipelines' first 8. `args_va`: an indirect dispatch's argument records (console VA), else 0.
struct CsCaptureSlot {
    std::uintptr_t pipeline = 0;  // the capture pipeline's id in the context
    std::uint64_t slot_address = 0;
    std::uint32_t arena_size = 0;
    std::uint32_t table_va = 0;   // the descriptor table (user data register PROJECTL6_CS_CAPTURE_TABLE, 5 by default)
    std::uint32_t cap_words = 0;  // words captured per V# at most (PROJECTL6_CS_CAPTURE_MAX_MB)
    bool after = false;           // capture the V#s again after the dispatch (PROJECTL6_CS_CAPTURE_AFTER)
    std::vector<CsGpuImageCopy> gpu_images;  // merged format: the images copied at dispatch time
};
bool console_cs_capture_slot(std::uintptr_t pipeline, const std::uint32_t* user_data, UINT x, UINT y, UINT z,
                             std::uint64_t args_va, CsCaptureSlot& out);
// PROJECTL6_CS_CAPTURE merged format (format 2, the default; PROJECTL6_CS_CAPTURE_FORMAT=legacy keeps the one-table
// format above; agents\X2_cs_capture_format.md). The settings, read once.
struct CsMergedConfig {
    bool on = false;                   // names listed and the merged format
    std::uint64_t max_bytes = 0;       // PROJECTL6_CS_CAPTURE_MAX_MB (default 8): buffer bytes a capture (tables apart)
    std::uint64_t vsharp_cap = 0;      // PROJECTL6_CS_CAPTURE_VSHARP_KB (default 2048): a V# in slots 0..15 at most
    std::uint64_t wide_cap = 0;        // PROJECTL6_CS_CAPTURE_WIDE_KB (default 256): a V# past slot 15 at most
    std::uint32_t table_bytes = 0;     // PROJECTL6_CS_CAPTURE_TABLE_BYTES (default 0x2000) of each table
    std::uint64_t image_cap = 0;       // PROJECTL6_CS_CAPTURE_IMAGE_MB (default 64): image bytes a capture (0: none)
    unsigned max_images = 64;          // PROJECTL6_CS_CAPTURE_IMAGES (default 64, 1..1024): distinct images a capture
    bool after = true;                 // PROJECTL6_CS_CAPTURE_AFTER (default on): the ranges again after the dispatch
    unsigned per_name = 2;             // PROJECTL6_CS_CAPTURE_COUNT (default 2): captures per listed name
    unsigned skip = 0;                 // PROJECTL6_CS_CAPTURE_SKIP (default 0): dispatches of each name let by first
};
const CsMergedConfig& console_cs_merged_config();
// True when `pipeline` is a listed one with captures left (cheap: before building a plan).
bool console_cs_capture_merged_armed(std::uintptr_t pipeline);
// One range the GPU copies (before the dispatch, and after it with CsMergedConfig::after) into the capture's data.
struct CsMergedRange {
    std::uint64_t va = 0;
    std::uint32_t bytes = 0;   // a multiple of 4
    std::uint32_t offset = 0;  // from the data's start
    std::string file;          // "s4_table.bin", "mem_4856fc6200.bin", "args.bin" (after: "_after" before ".bin")
};
// What cs_merged_plan (d3d12/com/d3d12_com.cpp) found at record time: the ranges, the files the CPU has already (images), and
// info.txt's lines (the device side adds the capture's own header and the after files).
struct CsMergedPlan {
    std::vector<CsMergedRange> ranges;
    std::uint64_t data_bytes = 0;  // the ranges' bytes
    std::vector<std::pair<std::string, std::vector<std::uint8_t>>> blobs;
    // The T#s whose images are in blobs (file, 8 dwords): read again once the GPU marked the slot (<file>_late.bin).
    std::vector<std::pair<std::string, std::array<std::uint32_t, 8>>> images;
    // Every T# of the tables (address, words), duplicates kept: an image named twice is likely read and written.
    std::vector<std::pair<std::uint64_t, std::array<std::uint32_t, 8>>> named;
    std::string info;
    std::uint32_t user_data[32] = {};
    UINT x = 0, y = 0, z = 0;
    std::uint64_t args_va = 0;
};
// Takes a slot for `plan` (false: none left, or the capture could not be set up); `out` as for the legacy slot
// (slot_address, arena_size, pipeline). The writer thread writes the files once the GPU marked the slot.
bool console_cs_capture_merged(std::uintptr_t pipeline, CsMergedPlan&& plan, CsCaptureSlot& out);
// The runtime image a T# (8 dwords) names, mip 0 read back now (every depth slice of a 3D image, slice 0 of an
// array), tightly packed; at most `cap` bytes. `what` describes it (or why it was not read).
bool console_image_bytes(const std::uint32_t* t, std::uint64_t cap, std::vector<std::uint8_t>& out, std::string& what);
// A slot-133 buffer that had to be a private DEFAULT buffer (its pages could not be imported): noted for the
// capture's backing column.
void console_note_fallback_buffer(std::uint64_t arena_va, std::uint64_t title_va, std::uint64_t bytes);
// What backs a console VA for the GPU: arena, a title-window import (its range), the scratch page, a fallback.
std::string console_va_backing(std::uint64_t va);
// One past the end of the title-window import holding `va` (0: not imported).
std::uint64_t console_va_import_end(std::uint64_t va);
// PROJECTL6_DRAW_PROBE: the probed pipeline's stage names, or empty when it is not probed.
std::string console_pipeline_probe_name(std::uintptr_t pipeline);
// The timeline semaphore and value of the last batch of mapped-texture uploads console_upload_shadows submitted;
// a queue's next submission waits for it on the GPU. False before the first batch.
bool console_upload_fence(VkSemaphore& semaphore, std::uint64_t& value);
// PROJECTL6_WINDOW_SCRATCH_ZERO (default on): clears the title window's scratch page (what unimported pages read), so a
// pointer a shader loads from there is 0 (inside the arena) rather than a stray write. Called per ExecuteCommandLists.
void console_zero_scratch();
// PROJECTL6_IMPORT_PRIORITY (default on; a no-op until something sets the hook): asked first when a title-window
// import fails, before cold imports are dropped (evict_cold_imports): it frees host memory the GPU holds in copies
// that can be made again (spilled sampled textures, which are copies of title memory) and returns the bytes it
// freed. A title-window import the GPU work needs must not lose to such copies. For the VRAM residency work to set.
inline std::uint64_t (*title_import_pressure_hook)(std::uint64_t bytes_wanted) = nullptr;
// PROJECTL6_DS_UAV_SHADOW (d3d12/vk/device_vk.cpp): how many depth-stencil textures have compute-writable plane
// shadows, and the shadow of `plane` (0 depth, 1 stencil) of `real`, or null. The command list copies between them
// at the title's transitions (GraphicsCommandList::sync_ds_shadow).
inline std::atomic<unsigned> g_ds_shadow_count{0};
// PROJECTL6_RT_TABLE_WATCH (default on; =0 off): small title-placed render targets ("#16: GPU-written" class, at most
// 4 MiB, the first 32), such as the 256x256 RGBA16F table lib_ps_04923 / 04927 sample (run 112: all zero, the NaN
// source). Each draw, clear or copy into one, and its first shader-resource view, is logged with the number of
// nonzero bytes in its title pages (console_rt_watch_event).
inline std::atomic<std::uintptr_t> g_rt_watch[32]{};
inline std::atomic<unsigned> g_rt_watch_count{0};
// The last draw the replay prepared (replay_draw_outcome): a sequence number, why it was dropped (nullptr: drawn)
// and the prepare_draw line; and the milliseconds draws waited for pipeline variants since the frame dump last reset
// it. Read by the frame dump, which replays one draw at a time.
struct DrawOutcome {
    std::atomic<unsigned> seq{0};
    std::atomic<const char*> dropped{nullptr};
    std::atomic<int> line{0};
    std::atomic<unsigned> variant_wait_ms{0};
};
inline DrawOutcome g_draw_outcome;
// PROJECTL6_FRAME_DUMP_STATS: a one-query pipeline-statistics heap and a host-visible buffer of 256 bytes the frame
// dump resolves it into; false when they could not be made.
bool console_dump_stats_objects(pl6::QueryHeapId& heap, pl6::ResourceId& buffer,
                                const volatile std::uint64_t*& mapped);
inline bool rt_watched(std::uintptr_t id) {
    const unsigned n = g_rt_watch_count.load(std::memory_order_acquire);
    for (unsigned i = 0; i < n && i < 32; ++i)
        if (g_rt_watch[i].load(std::memory_order_relaxed) == id) return true;
    return false;
}
// PROJECTL6_ZERO_TEXTURES: resources a CopyTextureRegion or CopyResource wrote (a hashed table, the newest wins a slot), so
// a title texture whose title memory stays zero can be told from one filled by a GPU copy (into the VkImage only).
inline std::atomic<std::uintptr_t> g_copy_dest[8192]{};
inline std::size_t copy_dest_slot(const void* r) {
    return std::size_t((std::uint64_t(reinterpret_cast<std::uintptr_t>(r)) * 0x9E3779B97F4A7C15ull) >> 51);
}
inline void note_copy_dest(const void* r) {
    if (r) g_copy_dest[copy_dest_slot(r)].store(reinterpret_cast<std::uintptr_t>(r), std::memory_order_relaxed);
}
inline bool was_copy_dest(const void* r) {
    return r && g_copy_dest[copy_dest_slot(r)].load(std::memory_order_relaxed) == reinterpret_cast<std::uintptr_t>(r);
}
void console_rt_watch_event(std::uintptr_t id, const char* what, const std::string& detail);
void console_rt_watch_add(ID3D12Resource* texture, const void* address);
void console_rt_watch_srv(std::uintptr_t id);
ID3D12Resource* console_ds_shadow(ID3D12Resource* real, unsigned plane);
const char* console_depth_shadow_feed(ID3D12Resource* real, std::uint64_t& to_real, std::uint64_t& to_shadow);
// Per compute pipeline: 1 a BVH builder program (bvh/*, bvh_tw/*), 2 one of its compaction steps
// (GetBVHCompactedSize, CopyAndCompactBVH). 0 for any other or an unknown id.
unsigned console_compute_flags(std::uintptr_t pipeline);
// PROJECTL6_BVH_GATE=1: true while fewer than PROJECTL6_BVH_GATE_COUNT (default 66) builder pipelines exist, or the
// last one was created under a second ago: a builder dispatch then is dropped (counted, logged).
bool console_bvh_gate_closed();
// The compute pipeline's library name, or "?".
std::string console_compute_name(std::uintptr_t pipeline);
// The console ABI of a pipeline's translated programs (index.json): per stage the user SGPRs read at entry and the
// direct heap-indexing flags; for a mesh pipeline whether its mesh module takes SGPR 16 + k from push dword 8 + k
// (mesh_user_data_shift 8). Stage 0 vertex or mesh (or compute), 1 pixel.
struct ConsolePipelineAbi {
    bool known = false;
    bool mesh = false;
    std::uint32_t mesh_user_data_shift = 0;
    std::uint64_t sgprs[2] = {};
    bool resource_heap[2] = {};
    bool sampler_heap[2] = {};
    std::string names[2];
};
ConsolePipelineAbi console_pipeline_abi(std::uintptr_t pipeline);
// At a device loss: the scratch page's non-zero words (and those that look like the faulting VAs).
void console_dump_scratch();
// Diagnostic: true for a graphics pipeline a stage of which matched PROJECTL6_DEBUG_PRESENT_PS.
bool console_pipeline_tagged(std::uintptr_t pipeline);
const char* console_pipeline_tag_name(std::uintptr_t pipeline);  // the tagged stages' names

// For the command list: the argument layout of a root signature from a Vulkan device, and the id it records for a
// compute pipeline state (0: not a compute PSO of a Vulkan device).
const RootArgumentLayout* root_signature_layout(ID3D12RootSignature* signature);
std::uintptr_t compute_pipeline_id(ID3D12PipelineState* pipeline);
std::uintptr_t graphics_pipeline_id(ID3D12PipelineState* pipeline);
// Records the first binding of a pipeline state (used_order.txt, the order --precompile follows).
void note_pipeline_use(ID3D12PipelineState* pipeline);
// What each stage of a Vulkan device's PSO asked for (vk/subgroup_size.h), in creation order; null for another PSO.
const std::vector<pl6::SubgroupRequest>* pipeline_subgroup_requests(ID3D12PipelineState* pipeline);

// The size of every descriptor slot (GetDescriptorHandleIncrementSize), for handle ranges.
inline constexpr UINT descriptor_size = 32;

// ExecuteCommandLists returns void; this is what the last call on the queue did.
pl6::ReplayResult last_execute_result(ID3D12CommandQueue* queue);

// True when the current thread or process token has SeIncreaseBasePriorityPrivilege enabled (or the test override
// forces it), which D3D12 requires for D3D12_COMMAND_QUEUE_PRIORITY_GLOBAL_REALTIME.
bool has_global_realtime_privilege();
// Test override for has_global_realtime_privilege(): -1 queries the token (default), 0 forces denied, 1 forces granted.
void set_global_realtime_privilege_override_for_test(int state);

// The front/back stencil references last recorded by ID3D12GraphicsCommandList8::OMSetFrontAndBackStencilRef on
// `list`. The values are kept for the future pipeline path, which is what would apply them. False when `list` is
// not one of this module's command lists.
bool front_back_stencil_ref(ID3D12GraphicsCommandList8* list, UINT& front, UINT& back);

// A copy of the commands `list` has recorded so far, for tests of what a bundle puts into its parent. False when
// `list` is not one of this module's command lists.
bool recorded_commands(ID3D12GraphicsCommandList* list, std::vector<pl6::Command>& commands);

// PROJECTL6_UPSCALE_STANDIN (ffx_hook.h): records `blit` into `list`, an open direct or compute list of this module. 0:
// recorded; 1: `list` is not one of this module's lists; 2: it is a bundle; 3: it is closed; 4: the pass is invalid
// (a zero id or size, or colour == output).
int record_upscale_blit(ID3D12GraphicsCommandList* list, const pl6::UpscaleBlit& blit);

inline pl6::ResourceId resource_id(const ID3D12Resource* resource) {
    return reinterpret_cast<pl6::ResourceId>(resource);
}

// A query heap's ID in the command-list IR and the VulkanContext: its pointer value, as for resources.
inline pl6::QueryHeapId query_heap_id(const ID3D12QueryHeap* heap) {
    return reinterpret_cast<pl6::QueryHeapId>(heap);
}

}  // namespace rt::d3d12
