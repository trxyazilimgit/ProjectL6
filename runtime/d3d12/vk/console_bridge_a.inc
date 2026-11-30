// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 22420-22504):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: console bridge: sparse images, device outer, pipeline ids and tags.
// Preceded by: d3d12/vk/device_precompile_monitor.inc.
bool is_sparse_image(ID3D12Resource* resource) {
    const auto* object = Resource::from<Resource>(resource);
    return object && object->sparse_image();
}

void set_device_outer(ID3D12Device* device, IUnknown* outer) {
    Device* d = Device::from<Device>(device);
    if (!d) return;
    // A caller passes what create_device_proxy returned, which is the proxy's DXGI pointer when the title asked
    // for IDXGIDevice1: the device's outer identity is the proxy itself either way.
    if (void* proxy = rt::d3d12_xs::device_proxy_primary(outer)) outer = static_cast<IUnknown*>(proxy);
    d->set_outer(outer);
    // Second job, for an outer that is the Xbox-ABI proxy: its IDXGIDevice1::GetAdapter (d3d12_xs_device.h) hands
    // out this layer's adapter, the one create_dxgi_factory enumerates, so a title on the Vulkan device never gets
    // a host DXGI object from it.
    if (!rt::d3d12_xs::is_device_proxy(outer)) return;
    rt::d3d12_xs::set_device_adapter_provider(outer, [](ID3D12Device* real, REFIID riid, void** out) {
        IDXGIFactory1* factory = nullptr;
        HRESULT hr = create_dxgi_factory(real, __uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory));
        if (FAILED(hr)) return hr;
        IDXGIAdapter* adapter = nullptr;
        hr = factory->EnumAdapters(0, &adapter);
        factory->Release();
        if (FAILED(hr)) return hr;
        hr = adapter->QueryInterface(riid, out);
        adapter->Release();
        return hr;
    });
}

const RootArgumentLayout* root_signature_layout(ID3D12RootSignature* signature) {
    const RootSignature* s = RootSignature::from<RootSignature>(signature);
    return s ? &s->layout() : nullptr;
}

std::uintptr_t compute_pipeline_id(ID3D12PipelineState* pipeline) {
    const PipelineState* p = PipelineState::from<PipelineState>(pipeline);
    return p && p->compute() ? p->id() : 0;
}

const char* console_pipeline_tag_name(std::uintptr_t pipeline) {
    std::lock_guard lock(debug_tagged_mutex());
    const auto it = debug_tagged().find(pipeline);
    // Entries are erased with their pipeline (forget_pipeline_notes), so the name handed out is an interned copy,
    // kept for the run (a debug tag: a handful of distinct strings). Not a thread_local std::string: that gives the
    // runtime's EXE dynamic TLS initialisation, which the PE loader's TLS scheme does not expect (dstorage.cpp,
    // pl6_dstorage_state) - the build that had one here died at startup (0xc0000409 in ucrtbase).
    if (it == debug_tagged().end()) return "";
    static std::set<std::string> interned;  // guarded by debug_tagged_mutex()
    return interned.insert(it->second).first->c_str();
}

bool console_pipeline_tagged(std::uintptr_t pipeline) {
    std::lock_guard lock(debug_tagged_mutex());
    return debug_tagged().count(pipeline) != 0;
}

void note_pipeline_use(ID3D12PipelineState* pipeline) {
    if (PipelineState* p = PipelineState::from<PipelineState>(pipeline)) p->note_first_use();
}

std::uintptr_t graphics_pipeline_id(ID3D12PipelineState* pipeline) {
    const PipelineState* p = PipelineState::from<PipelineState>(pipeline);
    return p && p->graphics() ? p->id() : 0;
}

bool console_graphics_layout() {
    static const bool on = [] {
        char v[16] = {};
        return pl6_env::GetA("PROJECTL6_GRAPHICS_LAYOUT", v, sizeof v) && std::strcmp(v, "console") == 0;
    }();
    return on;
}

// Bink's frame-ready point (BinkDoFrame, BinkDoFrameAsyncWait returning done, BinkNextFrame): the decoded frame's
// planes are complete in the mirrors now, and the title shows them from its next submission on. Uploading here, on
// the thread that waited for the decode, takes all three planes of that frame in one batch before the title can
// record the draw that shows it (the throttled per-submission pass could miss a frame decoded between two passes
// and show the buffer's contents from three frames before).
static void bink_frame_ready() { Resource::upload_dirty_mirrors(true); }
static const bool bink_hook_set = [] {
    ::rt::bink_trace::frame_ready_hook.store(&bink_frame_ready, std::memory_order_release);
    return true;
}();

