#include "../../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include "d3d12_com.h"

#include "d3d12_stubs.h"  // generated
#include "d3d12_com_object.h"
#include "d3d12_fence_waiter.h"
#include "../../diag/d3d12_trace.h"
#include "../../diag/texture_wb.h"  // PROJECTL6_TEXTURE_WB_DIAG
#include "../xs/d3d12_xs_device.h"
#include "../gfx10/gfx10_descriptors.h"
#include "../../vk/replay_emit.h"
#include "../../diag/startup_timing.h"
#include "../../diag/pl6_debug_view.h"
#include "../model/rgb9e5.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <cstdio>
#include <cstring>
#include <deque>
#include <unordered_map>
#include <mutex>
#include <set>
#include <unordered_set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace rt::d3d12 {

// Diagnostic: PROJECTL6_TRACE_TARGETS=1 logs the first render-target clears and bindings (and every 1000th), by view.
static bool trace_targets() {
    static const bool on = pl6_env::GetA("PROJECTL6_TRACE_TARGETS", nullptr, 0) > 0;
    return on;
}

}  // namespace rt::d3d12

#include "../../diag/diag_frame_dump.h"

namespace rt::d3d12 {

struct TileGrid {
    std::uint64_t columns = 0;
    std::uint64_t rows = 0;
};

static TileGrid tile_grid(ID3D12Resource* resource) {
    if (!resource) return {};
    const auto desc = resource->GetDesc();
    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && desc.Width)
        return {1 + (desc.Width - 1) / pl6::tile_size_in_bytes, 1};
    if (!is_sparse_image(resource)) return {};
    constexpr auto shape = pl6::element_tile_shape(false, 4);
    return {1 + (desc.Width - 1) / shape.width, 1 + (desc.Height - 1) / shape.height};
}

static bool append_tile_regions(const D3D12_TILED_RESOURCE_COORDINATE* start, const D3D12_TILE_REGION_SIZE* size,
                                TileGrid grid, std::vector<pl6::TileRegion>& regions) {
    const auto x = start ? start->X : 0;
    const auto y = start ? start->Y : 0;
    if ((start && (start->Z || start->Subresource)) || x >= grid.columns || y >= grid.rows) return false;
    const auto first = y * grid.columns + x;
    if (size && size->UseBox) {
        if (size->Depth != 1 || !size->Width || !size->Height ||
            size->Width > grid.columns - x || size->Height > grid.rows - y) return false;
        for (UINT row = 0; row < size->Height; ++row)
            regions.push_back({first + row * grid.columns, size->Width});
        return true;
    }
    const auto tiles = grid.columns * grid.rows;
    const auto count = size ? size->NumTiles : (start ? 1 : tiles);
    if (!count || count > tiles - first) return false;
    regions.push_back({first, count});
    return true;
}

void stub(const char* method) {
    // Generated API stubs pass a bare method name; explanatory diagnostics are not separate calls.
    if (!std::strchr(method, '(')) d3d12_trace::record(method, "unsupported");
    static std::mutex mutex;
    static std::set<std::string> seen;
    std::lock_guard lock(mutex);
    if (seen.insert(method).second) std::fprintf(stderr, "[rt] d3d12: unimplemented %s\n", method);
}

namespace {

// Reports a deliberate simplification once (unlike stub, which reports a method not implemented).
void note_once(const char* what) {
    static std::mutex mutex;
    static std::set<std::string> seen;
    std::lock_guard lock(mutex);
    if (seen.insert(what).second) std::fprintf(stderr, "[rt] d3d12: %s\n", what);
}

const char* name(pl6::ReplayResult result) {
    switch (result) {
    case pl6::ReplayResult::success: return "success";
    case pl6::ReplayResult::list_open: return "a list is not closed";
    case pl6::ReplayResult::unresolved_resource: return "unknown resource";
    case pl6::ReplayResult::invalid_subresource: return "invalid subresource";
    case pl6::ReplayResult::invalid_clear: return "invalid clear";
    case pl6::ReplayResult::invalid_copy: return "invalid copy or resolve";
    case pl6::ReplayResult::invalid_query: return "invalid query";
    case pl6::ReplayResult::invalid_indirect_arguments: return "invalid indirect argument or count buffer range";
    case pl6::ReplayResult::invalid_draw: return "draw kind does not match the pipeline (mesh or vertex)";
    case pl6::ReplayResult::unsupported: return "unsupported";
    }
    return "?";
}

// The label of a SetMarker/BeginEvent call, as UTF-8. Metadata says what the data is (WinPixEventRuntime's
// pix3_win.h: PIX_EVENT_UNICODE_VERSION 0, a UTF-16 string; PIX_EVENT_ANSI_VERSION 1, an ANSI string;
// PIX_EVENT_PIX3BLOB_VERSION 2, PIX's own encoded event). Strings end at their terminator or at `size` bytes. The
// PIX3 blob is not decoded (its console form is unmeasured, docs/d3d12_vulkan.md section 4.10); it gets a fixed
// label, so the event still nests.
std::string event_label(UINT metadata, const void* data, UINT size) {
    if (!data || !size) return {};
    std::wstring wide;
    if (metadata == 0) {
        const auto* text = static_cast<const wchar_t*>(data);
        const std::size_t limit = size / sizeof(wchar_t);
        std::size_t n = 0;
        while (n < limit && text[n]) ++n;
        wide.assign(text, n);
    } else if (metadata == 1) {
        const auto* text = static_cast<const char*>(data);
        std::size_t n = 0;
        while (n < size && text[n]) ++n;
        if (!n) return {};
        const int count = MultiByteToWideChar(CP_ACP, 0, text, int(n), nullptr, 0);
        wide.resize(std::size_t(std::max(count, 0)));
        if (count > 0) MultiByteToWideChar(CP_ACP, 0, text, int(n), wide.data(), count);
    } else {
        if (metadata != 2) stub("SetMarker/BeginEvent with unknown metadata");
        return "PIX event";
    }
    if (wide.empty()) return {};
    const int count = WideCharToMultiByte(CP_UTF8, 0, wide.data(), int(wide.size()), nullptr, 0, nullptr, nullptr);
    std::string out(std::size_t(std::max(count, 0)), '\0');
    if (count > 0) WideCharToMultiByte(CP_UTF8, 0, wide.data(), int(wide.size()), out.data(), count, nullptr, nullptr);
    return out;
}

class CommandSignature final
    : public Child<CommandSignature, ID3D12CommandSignatureStubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable,
                   ID3D12CommandSignature> {
public:
    // {9a4e1c2b-55d8-4f7a-b012-3c8e7a1f6d90}
    static constexpr GUID kTag{0x9a4e1c2b, 0x55d8, 0x4f7a, {0xb0, 0x12, 0x3c, 0x8e, 0x7a, 0x1f, 0x6d, 0x90}};

    CommandSignature(pl6::IndirectKind kind, UINT byte_stride) : kind_(kind), stride_(byte_stride) {}

    pl6::IndirectKind kind() const { return kind_; }
    UINT stride() const { return stride_; }
    static CommandSignature* from(IUnknown* object) { return Child::from<CommandSignature>(object); }

private:
    pl6::IndirectKind kind_;
    UINT stride_;
};

class CommandAllocator final
    : public Child<CommandAllocator, ID3D12CommandAllocatorStubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable,
                    ID3D12CommandAllocator> {
public:
    // {7d0e6b51-34a2-4f0c-9a61-0c5b2e8f4a10}, public in d3d12_xs_device.h: the device proxy's slot 9 wraps an allocator
    // in an Xbox-ABI allocator proxy only when it answers this tag, because from() below resolves such a proxy.
    static constexpr GUID kTag = d3d12_xs::kProjectL6CommandAllocatorTag;
    explicit CommandAllocator(D3D12_COMMAND_LIST_TYPE type) : type_(type) {}
    // Lists own their recorded commands, so there is nothing to free. As on the PC runtime (D3D-51, measured by
    // d3d12_vulkan_device_test): E_FAIL while a list is recording into this allocator, and S_OK while its lists are
    // still executing on the GPU (keeping that safe is the application's job on D3D12 too).
    HRESULT STDMETHODCALLTYPE Reset() override { return recording_ ? E_FAIL : S_OK; }
    D3D12_COMMAND_LIST_TYPE type() const { return type_; }
    // The one list that is recording into this allocator, or null. D3D12 allows one at a time.
    const void* recording() const { return recording_; }
    void set_recording(const void* list) { recording_ = list; }
    // An allocator proxy (the title's allocator from device slot 9) stands for the allocator behind it, so every
    // list method that takes an allocator (CreateCommandList, Reset) resolves it here.
    static CommandAllocator* from(IUnknown* object) {
        if (ID3D12CommandAllocator* real = d3d12_xs::allocator_proxy_real_allocator(object)) object = real;
        return Child::from<CommandAllocator>(object);
    }

private:
    D3D12_COMMAND_LIST_TYPE type_;
    const void* recording_ = nullptr;
};

}  // namespace
}  // namespace rt::d3d12

#include "command_list.h"
#include "fence.h"
#include "memory_waits.h"
#include "command_queue.h"

namespace rt::d3d12 {
namespace {
}  // namespace

HRESULT create_command_queue(pl6::VulkanContext& context, VkQueue queue, std::uint32_t queue_family,
                             const D3D12_COMMAND_QUEUE_DESC& desc, REFIID riid, void** out, IUnknown* device,
                             const QueueClock& clock, std::shared_ptr<void> queue_lease) {
    if (!out) return E_POINTER;
    *out = nullptr;
    auto* object = new CommandQueue(context, queue, queue_family, desc, clock, std::move(queue_lease));
    if (!object->ok()) {
        object->Release();
        return E_FAIL;
    }
    object->attach_device(device);
    return hand_out(object, riid, out);
}

HRESULT create_command_allocator(D3D12_COMMAND_LIST_TYPE type, REFIID riid, void** out, IUnknown* device) {
    // The host runtime's order (d3d12_vulkan_device_test, compare_invalid_arguments "command allocator:"): a type
    // past VIDEO_ENCODE is E_INVALIDARG, then a null output is E_UNEXPECTED.
    if (out) *out = nullptr;
    if (UINT(type) > UINT(D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE)) return E_INVALIDARG;
    if (!out) return E_UNEXPECTED;
    auto* object = new CommandAllocator(type);
    object->attach_device(device);
    return hand_out(object, riid, out);
}

HRESULT create_command_list(D3D12_COMMAND_LIST_TYPE type, ID3D12CommandAllocator* allocator, REFIID riid,
                            void** out, IUnknown* device, ID3D12PipelineState* initial_state) {
    if (out) *out = nullptr;
    CommandAllocator* command_allocator = CommandAllocator::from(allocator);
    if (!command_allocator || command_allocator->type() != type) return E_INVALIDARG;
    // A list is created open, so the allocator must be free: E_INVALIDARG as on the PC runtime (D3D-51).
    if (command_allocator->recording()) return E_INVALIDARG;
    // A null output only after the arguments, as the host runtime answers ("command list:" cases).
    if (!out) return E_UNEXPECTED;
    if (type != D3D12_COMMAND_LIST_TYPE_DIRECT && type != D3D12_COMMAND_LIST_TYPE_BUNDLE &&
        type != D3D12_COMMAND_LIST_TYPE_COMPUTE && type != D3D12_COMMAND_LIST_TYPE_COPY)
        stub("create_command_list(non-direct type)");
    auto* object = new GraphicsCommandList(type);  // created open, as D3D12 does
    object->record_into(command_allocator);
    object->attach_device(device);
    const HRESULT hr = hand_out(object, riid, out);  // releases the creation reference, so a failure frees the list
    // The initial pipeline state only once the list exists for the caller, as SetPipelineState on it would be.
    if (SUCCEEDED(hr) && initial_state)
        if (GraphicsCommandList* list = GraphicsCommandList::from(static_cast<IUnknown*>(*out)))
            list->set_initial_pipeline(initial_state);
    return hr;
}

HRESULT create_fence(pl6::VulkanContext& context, UINT64 initial_value, D3D12_FENCE_FLAGS flags, REFIID riid,
                     void** out, IUnknown* device) {
    if (!out) return E_POINTER;
    *out = nullptr;
    context.set_signal_event_fn([](void* h) { SetEvent(static_cast<HANDLE>(h)); });
    auto* object = new Fence(context, initial_value, flags);
    if (!object->ok()) {
        object->Release();
        return E_FAIL;
    }
    object->attach_device(device);
    return hand_out(object, riid, out);
}

HRESULT set_event_on_multiple_fence_completion(pl6::VulkanContext& context, ID3D12Fence* const* fences,
                                               const UINT64* values, UINT count,
                                               D3D12_MULTIPLE_FENCE_WAIT_FLAGS flags, HANDLE event) {
    if (flags != D3D12_MULTIPLE_FENCE_WAIT_FLAG_ALL && flags != D3D12_MULTIPLE_FENCE_WAIT_FLAG_ANY)
        return E_INVALIDARG;
    if (!count || !fences || !values) return E_INVALIDARG;  // no fences is refused, as on the host runtime
    std::vector<Fence*> objects(count);
    for (UINT i = 0; i < count; ++i)
        if (!(objects[i] = Fence::from(fences[i]))) return E_INVALIDARG;
    const bool any = flags == D3D12_MULTIPLE_FENCE_WAIT_FLAG_ANY;
    if (!event) {
        // One vkWaitSemaphores call: VK_SEMAPHORE_WAIT_ANY_BIT is the ANY flag, no flag is ALL.
        std::vector<VkSemaphore> semaphores(count);
        for (UINT i = 0; i < count; ++i) semaphores[i] = objects[i]->semaphore();
        VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wait.flags = any ? VK_SEMAPHORE_WAIT_ANY_BIT : 0;
        wait.semaphoreCount = count;
        wait.pSemaphores = semaphores.data();
        wait.pValues = values;
        const VkResult result = context.vk.vkWaitSemaphores(context.device(), &wait, UINT64_MAX);
        // Unlike a single fence's blocking SetEventOnCompletion, this path invokes Vulkan directly.
        // A lost device must wake its other registered fence waiters and reject later submissions.
        if (result == VK_ERROR_DEVICE_LOST) context.mark_device_lost();
        return result == VK_SUCCESS ? S_OK : E_FAIL;
    }
    // Each fence's own waiter thread counts the shared waiter down; no thread of its own.
    const auto waiter = std::make_shared<FenceWaiter>(event, any ? 1u : count);
    for (UINT i = 0; i < count && !waiter->done(); ++i) objects[i]->notify(values[i], waiter);
    return S_OK;
}

bool queue_uses_calibrated_timestamps(ID3D12CommandQueue* queue) {
    if (ID3D12CommandQueue* real = d3d12_xs::queue_proxy_real_queue(queue)) queue = real;  // the Xbox-ABI proxy
    const CommandQueue* q = CommandQueue::from(queue);
    return q && q->uses_calibrated_timestamps();
}

HRESULT create_command_signature(pl6::IndirectKind kind, UINT byte_stride, REFIID riid, void** out,
                                 IUnknown* device) {
    if (!out) return E_POINTER;
    *out = nullptr;
    auto* sig = new CommandSignature(kind, byte_stride);
    sig->attach_device(device);
    return hand_out(sig, riid, out);
}

bool command_signature_info(ID3D12CommandSignature* signature, pl6::IndirectKind& kind, UINT& byte_stride) {
    const CommandSignature* s = CommandSignature::from(signature);
    if (!s) return false;
    kind = s->kind();
    byte_stride = s->stride();
    return true;
}

pl6::ReplayResult last_execute_result(ID3D12CommandQueue* queue) {
    if (ID3D12CommandQueue* real = d3d12_xs::queue_proxy_real_queue(queue)) queue = real;  // the Xbox-ABI proxy
    CommandQueue* q = CommandQueue::from(queue);
    return q ? q->last_result() : pl6::ReplayResult::unsupported;
}

bool front_back_stencil_ref(ID3D12GraphicsCommandList8* list, UINT& front, UINT& back) {
    const GraphicsCommandList* l = GraphicsCommandList::from(list);
    if (!l) return false;
    front = l->front_stencil_ref();
    back = l->back_stencil_ref();
    return true;
}

int record_upscale_blit(ID3D12GraphicsCommandList* list, const pl6::UpscaleBlit& blit) {
    GraphicsCommandList* l = GraphicsCommandList::from(list);
    return l ? l->upscale_blit(blit) : 1;
}

bool recorded_commands(ID3D12GraphicsCommandList* list, std::vector<pl6::Command>& commands) {
    const GraphicsCommandList* l = GraphicsCommandList::from(list);
    if (!l) return false;
    const auto recorded = l->commands().commands();
    commands.assign(recorded.begin(), recorded.end());
    return true;
}

}  // namespace rt::d3d12
