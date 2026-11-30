// Xbox-ABI proxy around a PC ID3D12Device.
//
// Measured Xbox device deviations used here (vtable indices, x64):
//   slot 62   CreateComputePipelineState(desc, w2, w3, iid, out): two words (0 from XboxBvhBuilder, meaning unknown)
//             before the IID. The PC slot 62 is CreateStateObject.
//   slot 67   CreateComputePipelineState from native code (desc, iid, out): converts the Xbox native-code desc
//             (+0x00 root signature, +0x28 code, +0x30 size) to D3D12_COMPUTE_PIPELINE_STATE_DESC and forwards
//             to PC CreateComputePipelineState (slot 11). The PC slot 67 is CreateProtectedResourceSession1.
//   slot 76   resource creation -> PC CreateCommittedResource (PC slot 27), with the Xbox layout word ignored.
//   slot 48   CreateCommandQueueX(desc, riid, out) -> the same queue proxy as slot 8. The Xbox desc's first fields are
//             D3D12_COMMAND_QUEUE_DESC's (public HLE).
//   slot 73   CreateCommandListX(desc, allocator, initialState, riid, out) -> PC CreateCommandList(0, type, allocator,
//             initialState, riid, out). The type is the first word of the Xbox desc; there is no node-mask argument
//             in the console call (public HLE; the PC six-argument form differs).
//   slots 78/79/80  SetFrameIntervalX, ScheduleFrameEventX, WaitFrameEventX. A per-device token state machine answers
//             them before the PC vtable is indexed; WaitFrameEventX returns at once with a fresh non-zero token.
//             Slot 80 is outside a PC ID3D12Device11 table, so it is checked before the beyond-table refusal.
// The slots 48/73/78/79/80 are the public HLE Freminet/ScarlettX's observation, not Microsoft documentation, and can
// be moved with PROJECTL6_XS_QUEUE_X_SLOT, PROJECTL6_XS_LIST_X_SLOT, PROJECTL6_XS_FRAME_INTERVAL_SLOT,
// PROJECTL6_XS_SCHEDULE_EVENT_SLOT and PROJECTL6_XS_WAIT_EVENT_SLOT (3..127; anything else is logged once and ignored).
// The measured slots 9/10 (GetCPU/GPUDescriptorHandleForHeapStart) are ID3D12DescriptorHeap methods, not device
// methods: the PC device's 9/10 are CreateCommandAllocator/CreateGraphicsPipelineState and are forwarded unchanged.
// On the PC heap those getters use the hidden return pointer in RDX; the Xbox ABI returns the 8-byte handle in
// RAX. Device slot 14 therefore wraps the created heap in a heap proxy that performs that conversion. The heap
// proxy holds a reference to the device proxy, and its ID3D12DeviceChild::GetDevice returns that same proxy.
// The proxy's heap slots 9/10 expose only the Xbox shape: a PC C++ caller using the PC header's return convention
// would not receive the value, while GetDesc and the other heap slots forward the PC convention unchanged. A
// direct one-argument call against a real PC heap is invalid, so the device test exercises the conversion on the
// wrapper and compares it with a hidden-pointer call against the real heap.
//
// Every other PC device slot is forwarded by a generated thunk that swaps `this` to the PC device. The proxy's
// vtable therefore follows the PC device order, with slots 62 and 76 and the public HLE's 48/73/78/79/80 deliberately
// shadowed. The full Xbox vtable order is not known from the spec; slots beyond the PC device's own vtable return
// E_NOTIMPL and log once.
//
// Command queues and fences (device slots 8, 75, 36, and 32 for a shared fence) come back wrapped in queue and fence
// proxies of the same kind: the public chain (19 queue slots, 11 or 12 fence slots in SDK 10.0.26100) is forwarded
// in PC order, and a slot past it, up to the end of the proxy's table (128 queue, 64 fence slots), is logged with its
// first four argument words and refused with E_NOTIMPL. A slot past the table faults on the vtable read inside a
// reserved, never-committed region, and the fault is logged with the slot. That is where the console's queue methods
// (PresentX, SuspendX, ResumeX) will show up; their slots are not known and are not guessed, and that the console
// keeps the public slots is an assumption (docs/d3d12_command_objects.md §5.2). Heap, queue and fence proxies are
// unwrapped wherever a device or queue method hands them to the real runtime: queue Signal/Wait (14/15), device
// CreateSharedHandle (31), MakeResident/Evict (34/35), SetEventOnMultipleFenceCompletion (45), SetResidencyPriority
// (46) and EnqueueMakeResident (50). Command lists are not wrapped, so ExecuteCommandLists passes them through and a
// heap proxy given to a list's SetDescriptorHeaps reaches the real list as it is. QueryInterface answers only the
// modelled interfaces; one the real object has but the proxy does not model is logged once and refused.
#pragma once

#include <d3d12.h>

#include <cstddef>
#include <cstdio>
#include <string>
#include <utility>
#include <cstdint>

#include <cstdint>

namespace rt::d3d12_xs {

// Wraps `real` and returns the requested device interface through `out`. Takes ownership of one reference to
// `real` on success; on failure the caller keeps its reference. Returns E_NOINTERFACE if `riid` is not a D3D12
// device interface the PC device implements.
HRESULT create_device_proxy(ID3D12Device* real, REFIID riid, void** out);

// Queue slot 32 is PresentX(plane count, planes, params): measured on the retail executable (call at RVA 0x24824c1,
// arguments 1, pointer, pointer). The loader sets a handler that shows the planes in a window (d3d12_xs.cpp, with the
// Vulkan device); without one the slot answers E_NOTIMPL. `device` is the Xbox device proxy the queue was made by.
using PresentXHandler = HRESULT (*)(ID3D12Device* device, std::uint64_t plane_count, const void* planes,
                                    const void* params);
void set_present_x_handler(PresentXHandler handler);

// True when `device` points at a proxy created by create_device_proxy. Used by the tests.
bool is_device_proxy(const void* device);

// IDXGIDevice1 on the device. A GDKX title asks its device for IDXGIDevice1, then GetAdapter and EnumOutputs(0),
// to find the output it gives SetFrameIntervalX (docs/d3d12_vulkan.md section 4.5). The proxy answers IDXGIObject,
// IDXGIDevice and IDXGIDevice1 itself, as one COM object with the device (same reference count, QueryInterface
// both ways). GetAdapter and GetParent return the adapter of the device behind the proxy: by default the host DXGI
// adapter with that device's LUID. A provider replaces that: `real` is the device behind the proxy, and it returns
// the adapter as `riid`. rt::d3d12::set_device_outer sets one for the Vulkan-backed device (the layer's own adapter).
//
// A title may ask D3D12XboxCreateDevice (so create_device_proxy) for IDXGIDevice1 directly. What comes back then is
// the proxy's DXGI pointer, not the proxy: is_device_proxy is false for it. Code that takes "the proxy" from a
// creation call goes through device_proxy_primary first.
using DxgiAdapterProvider = HRESULT (*)(ID3D12Device* real, REFIID riid, void** out);
// `device` is the proxy or its DXGI pointer. False, with a line on stderr, when it is neither: nothing is set then.
bool set_device_adapter_provider(void* device, DxgiAdapterProvider provider);
// The device proxy an IDXGIDevice pointer handed out by one belongs to, or null.
void* device_proxy_from_dxgi_device(void* dxgi_device);
// The device proxy itself, given the proxy or its DXGI pointer; null for anything else.
void* device_proxy_primary(void* device);

// True when `heap` is a descriptor-heap proxy created by device slot 14.
bool is_heap_proxy(const void* heap);
ID3D12DescriptorHeap* heap_proxy_real_heap(const void* heap);

// Number of PC vtable slots the proxy forwards (detected from the interfaces the PC device supports).
unsigned device_proxy_slot_count(const void* device);

// The PC device behind a proxy. Null when `device` is not a proxy.
ID3D12Device* device_proxy_real_device(const void* device);

// Device slot 133 (the console's CreatePlacedResourceX) makes a buffer on the title's pages at `va`. The proxy does
// not create it itself: the device behind it does, through this handler, which the Vulkan layer registers
// (rt::d3d12::create_buffer_at_host_address). With none registered, or a PC device behind the proxy, the slot
// answers E_NOTIMPL.
using PlacedAtVaHandler = HRESULT (*)(ID3D12Device* real, void* va, const D3D12_RESOURCE_DESC& desc, REFIID riid,
                                      void** out);
void set_placed_at_va_handler(PlacedAtVaHandler handler);

// True for slots the proxy handles itself rather than forwarding verbatim: IUnknown (0-2), 8 and 75 (queue
// proxies), 9 (allocator proxies), 14, 31/34/35/45/46/50 (proxies unwrapped), 32 and 36 (fence proxies), 48/73 and
// 78/79/80 (the Xbox slots above, at their configured indices), 62, 67 and 76. Slot 10 is intentionally false: the
// measured 9/10 handle conversion is on the heap proxy, and device slot 9 is CreateCommandAllocator, which the proxy
// handles for the allocator proxy.
bool device_slot_overridden(unsigned slot);

// PROJECTL6_FRAME_DUMP: writes, per slot-133 texture, whether the title's memory and the PC image hold data.
void placed_texture_report(std::FILE* out);
// The slot-133 texture registry: textures held, and those only the registry holds (d3d12/xs/xs_proxies.cpp).
// held_bytes / only_bytes: the title sizes of the textures held, and of those only the registry holds.
// What queue slot 31 did to the GPU page holding `va`: "never mapped by slot 31", "mapped (pool page N)", or
// "unmapped by slot 31 (last pool page N)".
std::string gpu_page_history(std::uint64_t va);
// A console command list (the list_probe object the title records into, diag/diag_list_probe.cpp): is_console_list says
// whether `object` is one; console_list_target gives the PC list it forwards to, null when none or not one.
bool is_console_list(const void* object);
ID3D12GraphicsCommandList* console_list_target(const void* object);
void placed_texture_census(unsigned& held, unsigned& only_registry, std::uint64_t& pool_bytes,
                           std::uint64_t* held_bytes = nullptr, std::uint64_t* only_bytes = nullptr);
// PROJECTL6_FRAME_DUMP: a texture's description, placement and contents (title memory vs. image), one line.
std::string texture_content(ID3D12Resource* resource, std::uint64_t title_va);
// PROJECTL6_FRAME_DUMP: whether the title's memory at `va` is committed and holds data, and what is placed there.
std::string title_memory(std::uint64_t va);

// Queue and fence proxies created by device slots 8/75 and 36. The real_* accessors return the wrapped object
// (no reference added), or null when the pointer is not such a proxy.
bool is_queue_proxy(const void* queue);
bool is_fence_proxy(const void* fence);
ID3D12CommandQueue* queue_proxy_real_queue(const void* queue);
ID3D12Fence* fence_proxy_real_fence(const void* fence);
// Public slots forwarded (19 for a queue; 11 or 12 for a fence), and the size of the proxy's vtable.
unsigned queue_proxy_slot_count(const void* queue);
unsigned fence_proxy_slot_count(const void* fence);
unsigned queue_proxy_table_size();
unsigned fence_proxy_table_size();
// Live references on a queue, fence or allocator proxy (0 for anything else). Test helper.
unsigned long command_object_proxy_ref_count(const void* object);
// Per-slot call counters and first-call flags, shared by all queue proxies and all fence proxies.
std::uint64_t queue_slot_hits(unsigned slot);
bool queue_slot_first_call_seen(unsigned slot);
std::uint64_t fence_slot_hits(unsigned slot);
bool fence_slot_first_call_seen(unsigned slot);
// Vtable reads past a queue or fence proxy table that faulted in its guard region (counted by the fault logger).
std::uint64_t queue_table_overruns();
std::uint64_t fence_table_overruns();
// True when the queue, fence and allocator tables sit in front of their guard regions (false only if a reservation
// or the fault logger failed).
bool command_object_tables_guarded();

// Command allocator proxies (device slot 9): the public chain (9 slots: the base chain and Reset) is forwarded, a
// slot past it up to the end of the table (64 slots) is logged and refused with E_NOTIMPL, and a read past the
// table faults in a guard region, as for queues and fences. The console allocator's extra methods are not
// measured and not guessed. Slot 9 wraps only an allocator that answers kProjectL6CommandAllocatorTag, ProjectL6's
// own Vulkan-layer allocator: its command lists resolve the proxy (CreateCommandList, Reset). A PC runtime
// allocator goes back unchanged, because the PC runtime's lists would take a proxy for their own allocator; a
// command-list proxy that unwraps at Reset is what lets the host backend wrap allocators too.
// {7d0e6b51-34a2-4f0c-9a61-0c5b2e8f4a10}: the Vulkan layer's CommandAllocator answers it with its implementation.
inline constexpr GUID kProjectL6CommandAllocatorTag{
    0x7d0e6b51, 0x34a2, 0x4f0c, {0x9a, 0x61, 0x0c, 0x5b, 0x2e, 0x8f, 0x4a, 0x10}};
bool is_allocator_proxy(const void* allocator);
// The wrapped allocator (no reference added), or null when `allocator` is not an allocator proxy.
ID3D12CommandAllocator* allocator_proxy_real_allocator(const void* allocator);
unsigned allocator_proxy_slot_count(const void* allocator);
unsigned allocator_proxy_table_size();
std::uint64_t allocator_slot_hits(unsigned slot);
bool allocator_slot_first_call_seen(unsigned slot);
std::uint64_t allocator_table_overruns();
// Heap slots 0-2, 7 (GetDevice -> device proxy) and 9/10 (handle conversion).
bool heap_slot_overridden(unsigned slot);

// Number of live references on a device proxy. Test helper for the heap's GetDevice/lifetime checks.
unsigned long device_proxy_ref_count(const void* device);

// Per-slot call counters and first-call flags for the device and heap proxies. Slot 0 also counts the
// QueryInterface call made while a proxy is created, so tests reset the counters after creation.
// reset_device_proxy_stats also resets the queue and fence counters.
// The hit counters (device, heap, queue, fence and allocator) are for tests, and they are off at the start.
// A test must read a counter (any *_slot_hits function) or call reset_device_proxy_stats BEFORE the calls that it
// counts. Calls made before that are not counted (the counter stays 0); they set only the first-call flags.
std::uint64_t device_slot_hits(unsigned slot);
bool device_slot_first_call_seen(unsigned slot);
std::uint64_t heap_slot_hits(unsigned slot);
bool heap_slot_first_call_seen(unsigned slot);
void reset_device_proxy_stats();

// A function the Xbox queue proxy calls in ExecuteCommandLists before submitting (projectl6rt sets it to
// rt::d3d12::sync_placed_descriptor_heaps). Null by default.
void set_before_execute_hook(void (*hook)());
// Called when that ExecuteCommandLists returns, once for each call of the hook above (also when nothing reached the
// real queue). projectl6rt sets it to rt::d3d12::placed_heaps_after_execute (PROJECTL6_HEAP_SYNC_WAIT counts the calls between
// the two: submissions that took their heap bytes and are not submitted yet). Null by default.
void set_after_execute_hook(void (*hook)());
bool after_execute_hook_set();
// PROJECTL6_FRAME_LATENCY: called by queue PresentX before the presenter (projectl6rt: rt::d3d12::console_frame_present), and by
// WaitFrameEventX with SetFrameIntervalX's latency (0: never set) before it returns its token (projectl6rt:
// rt::d3d12::console_frame_latency_wait, which may block). Null by default.
void set_frame_present_hook(void (*hook)());
void set_frame_wait_hook(void (*hook)(unsigned latency));

// The title's XMemAlloc hook (its __XMemAllocationHooks__ export), which committed resources made through the
// proxy report their console size to (projectl6rt sets it). Null by default.
void set_title_xmem_alloc(void* (*alloc)(std::size_t, std::uint64_t));
// The title's XMemFree hook (the second entry of __XMemAllocationHooks__), set by projectl6rt. Null by default.
inline void (*title_xmem_free)(void* block, std::uint64_t attributes) = nullptr;
// Set by the Vulkan-backed device: a committed resource (slot 127) took `block` from the title's XMemAlloc hook, as the
// console's runtime takes its memory. The resource frees it through title_xmem_free when it is destroyed, and a
// texture reports it as its GPU address (`gpu_address`). Null: the block is only accounted (and never freed).
inline void (*committed_block_hook)(ID3D12Resource* resource, void* block, std::uint64_t attributes,
                                    bool gpu_address) = nullptr;
// Set by the Vulkan-backed device: a texture device slot 133 placed at `address` in the title's memory with the
// description's Layout word (0x100 | GFX10 swizzle mode), so its texels can be taken from there (null: nothing).
inline void (*title_texture_hook)(ID3D12Resource* texture, const void* address, std::uint32_t xbox_layout) = nullptr;
// Set by the Vulkan-backed device (PROJECTL6_TEXTURE_REPLACE): slot 133 placed `new_texture` at the title address
// `old_texture` was placed at; called before the registry's reference to the old one is released. Null: nothing.
inline void (*texture_replaced_hook)(ID3D12Resource* old_texture, ID3D12Resource* new_texture) = nullptr;
// Set by the Vulkan-backed device when PROJECTL6_TEXTURE_CARRY=1: PROJECTL6_TEXTURE_MATCH made `new_texture` in place of
// `old_texture` (alive for the call); the older one's matching mips are copied into it. Null: nothing.
inline void (*texture_carry_hook)(ID3D12Resource* old_texture, ID3D12Resource* new_texture) = nullptr;
// Set by the Vulkan-backed device (PROJECTL6_TEXTURE_VALIDITY): GetTickCount64() when a view of `texture` last filed its T#
// (a texture the title is using), 0 when never. Called with the slot-133 registry's lock held; it takes no lock.
inline std::uint64_t (*texture_filed_hook)(ID3D12Resource* texture) = nullptr;
// Set by the Vulkan-backed device (PROJECTL6_TEXTURE_USED): GetTickCount64() when the root/descriptor-table scan of an issued
// draw or dispatch last met a T# naming `texture`'s image (a texture the GPU samples now, even one the title released
// but still draws through T#s it wrote earlier), 0 when never. Called with the registry's lock held; it takes no lock.
inline std::uint64_t (*texture_used_hook)(ID3D12Resource* texture) = nullptr;
// Set by the Vulkan-backed device: a texture the proxy made (slots 76, 127, 133) and its Xbox description, whose Layout
// word says the layout the title writes it in through Map (xg_xs.h, PROJECTL6_XG_TILED). Null: nothing.
inline void (*texture_desc_hook)(ID3D12Resource* texture, const D3D12_RESOURCE_DESC& xbox_desc) = nullptr;
// Set by the Vulkan-backed device: the console queue's GPU page mappings (slot 31) put pool pages at
// [address, address + bytes): textures taken from there are read again (their bytes are new). Null: nothing.
inline void (*gpu_pages_mapped_hook)(std::uintptr_t address, std::uint64_t bytes) = nullptr;
// The same for many ranges at once, sorted by address and merged (one pass over the textures for a slot-31 call).
inline void (*gpu_pages_mapped_batch_hook)(const std::pair<std::uintptr_t, std::uint64_t>* ranges,
                                           std::size_t count) = nullptr;
// Set by the Vulkan-backed device (d3d12/com/d3d12_com.cpp, PROJECTL6_MEMORY_WAITS): notes a console memory command at the PC
// list's current end: the value write of slot 71 (wait false, after its WriteBufferImmediate) or the GPU wait on
// memory of slot 74 (wait true: until the word at `va` compares with `value` by `func`). False: not noted (the list
// is not the layer's, or the feature is off), and slot 74 is dropped as before.
inline bool (*list_memory_op_hook)(ID3D12GraphicsCommandList* list, bool wait, std::uint64_t va, std::uint32_t value,
                                   std::uint32_t func) = nullptr;

}  // namespace rt::d3d12_xs
