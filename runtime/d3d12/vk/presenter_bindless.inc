// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 30064-30489):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: frame latency, bindless, WindowPresenter, DXGI factory.
// Preceded by: d3d12/vk/heap_sync.inc.
// ---- PROJECTL6_FRAME_LATENCY ---------------------------------------------------------------------------------------------
// The console's frame pacing: WaitFrameEventX does not return while more than `latency` presented frames are still
// on the GPU, so the title never runs further ahead of the GPU than that, and the buffers (descriptor tables among
// them) it rewrites for frame N + latency are ones frame N no longer reads. Here WaitFrameEventX returned at once and
// the GPU fell up to 178 retire tickets behind (run 178). A present notes the retire ticket submitted by then (the
// frame's work is submitted before its PresentX; a batch held behind a pipeline build takes its ticket later, so a
// frame may count as done a little early); the wait is for the ticket of the present `latency` back.
namespace {
constexpr std::size_t kPresentRing = 64;
std::atomic<std::uint64_t> g_present_count{0};
std::atomic<std::uint64_t> g_present_ticket[kPresentRing];
struct FrameLatencyStats {
    std::uint64_t waits = 0, blocked = 0, gave_up = 0;
    double ms = 0, max_ms = 0;
    ULONGLONG last = 0;
};
std::mutex g_frame_latency_mutex;  // a leaf: the stats only
FrameLatencyStats g_frame_latency_stats;
int pl6_frame_latency_mode() {  // 0 off, else the latency override (1: the title's)
    static const int mode = [] {
        char v[8] = {};
        if (!pl6_env::GetA("PROJECTL6_FRAME_LATENCY", v, sizeof v)) return 1;
        if (v[0] == '0' && !v[1]) return 0;
        const int n = std::atoi(v);
        return n >= 2 ? n : 1;
    }();
    return mode;
}

// The latency WaitFrameEventX paced the title with last (0: none yet), for PROJECTL6_HEAP_SYNC_WAIT_FRAMES.
std::atomic<unsigned> g_frame_latency_used{0};

// PROJECTL6_HEAP_SYNC_WAIT_FRAMES (default 1; 0: every dirty sync waits until the GPU has run every submission, as
// before). The bound the console gives the title is PROJECTL6_FRAME_LATENCY's: when WaitFrameEventX lets frame N + latency
// start, frame N is done on the GPU, so the bytes the title rewrites now are ones no frame up to N reads, and frames
// after N read slots the title does not touch before their own turn comes (its rings are sized for `latency`
// frames in flight; on the console the GPU reads the live bytes, so queued work of those frames would see a rewrite
// there too). The mirror sync therefore needs only the present `latency` back to be done, the same ticket
// WaitFrameEventX waits for, not an empty queue: with the GPU less than `latency` frames behind it does not wait.
// Not used (true full drain) before PROJECTL6_FRAME_LATENCY has seen a WaitFrameEventX with a latency and `latency`
// presents. PROJECTL6_TABLE_DRIFT keeps checking: a record not yet run whose slots a sync changes is a "certain drift".
bool heap_wait_frame_target(std::uint64_t& ticket) {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_HEAP_SYNC_WAIT_FRAMES", v, sizeof v) && v[0] == '0');
    }();
    if (!on || !pl6_frame_latency_mode()) return false;
    const unsigned latency = g_frame_latency_used.load(std::memory_order_acquire);
    const std::uint64_t presents = g_present_count.load(std::memory_order_acquire);
    if (!latency || presents <= latency) return false;
    ticket = g_present_ticket[(presents - latency) % kPresentRing].load(std::memory_order_relaxed);
    return true;
}
}  // namespace

void console_frame_present() {
    vram_census_present();          // PROJECTL6_VRAM_CENSUS / PROJECTL6_VRAM_RO_MIRROR
    pl6::texture_wb::report(&console_pipeline_info);  // PROJECTL6_TEXTURE_WB_DIAG
    pl6::frame_times::frame();  // PROJECTL6_FRAME_TIMES: a frame boundary (before the PresentX it belongs to)
    pl6::gpu_times::frame();    // PROJECTL6_GPU_TIMES: the frame counter, verbose and period lines
    if (!pl6_frame_latency_mode()) return;
    DeviceState* d = DeviceState::console.load();
    pl6::VulkanContext* context = d && d->context ? d->context.get() : nullptr;
    if (!context) return;
    const std::uint64_t n = g_present_count.load(std::memory_order_relaxed) + 1;
    g_present_ticket[n % kPresentRing].store(context->submitted_retire_ticket(), std::memory_order_relaxed);
    g_present_count.store(n, std::memory_order_release);
}

void console_frame_latency_wait(unsigned latency) {
    const int mode = pl6_frame_latency_mode();
    if (!mode) return;
    if (mode >= 2) latency = unsigned(mode);  // PROJECTL6_FRAME_LATENCY=<n>, n >= 2: n frames (=1: the title's)
    if (!latency) return;  // the title set no frame interval
    latency = std::clamp(latency, 1u, unsigned(kPresentRing) - 2);
    g_frame_latency_used.store(latency, std::memory_order_release);  // PROJECTL6_HEAP_SYNC_WAIT_FRAMES
    static const unsigned stall_ms = std::max(1u, pl6_env_unsigned("PROJECTL6_FRAME_LATENCY_STALL_MS", 5000));
    static std::once_flag said;
    std::call_once(said, [&] {
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_FRAME_LATENCY: WaitFrameEventX waits while more than %u presented frames "
                     "are on the GPU (gives up after %u ms without GPU progress)\n", latency, stall_ms);
    });
    DeviceState* d = DeviceState::console.load();
    pl6::VulkanContext* context = d && d->context ? d->context.get() : nullptr;
    const std::uint64_t presents = g_present_count.load(std::memory_order_acquire);
    if (!context || context->is_device_lost() || presents <= latency) return;
    // At most `latency` unfinished: the present `latency` back must be complete.
    const std::uint64_t ticket = g_present_ticket[(presents - latency) % kPresentRing].load(std::memory_order_relaxed);
    using sclock = std::chrono::steady_clock;
    const auto start = sclock::now();
    auto progress_at = start;
    std::uint64_t seen = context->completed_retire_ticket();
    bool blocked = false, ok = true;
    while (seen < ticket && !context->is_device_lost()) {
        blocked = true;
        if (context->wait_retire_ticket_for(ticket, 50'000'000ull)) break;
        const std::uint64_t done = context->completed_retire_ticket();
        if (done != seen) {
            seen = done;
            progress_at = sclock::now();
        } else if (sclock::now() - progress_at >= std::chrono::milliseconds(stall_ms)) {
            ok = false;
            break;
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(sclock::now() - start).count();
    std::lock_guard lock(g_frame_latency_mutex);
    FrameLatencyStats& st = g_frame_latency_stats;
    ++st.waits;
    if (blocked) ++st.blocked;
    if (!ok) {
        ++st.gave_up;
        if (st.gave_up <= 8 || std::has_single_bit(st.gave_up))
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_FRAME_LATENCY: gave up after %.0f ms without GPU progress (#%llu): "
                         "present %llu's ticket %llu, %llu done\n", ms, static_cast<unsigned long long>(st.gave_up),
                         static_cast<unsigned long long>(presents - latency), static_cast<unsigned long long>(ticket),
                         static_cast<unsigned long long>(seen));
    }
    st.ms += ms;
    st.max_ms = std::max(st.max_ms, ms);
    const ULONGLONG now = GetTickCount64();
    if (!st.last) st.last = now;
    if (now - st.last >= 10000) {
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_FRAME_LATENCY over %.1f s: %llu WaitFrameEventX, %llu blocked on the GPU "
                     "(%.0f ms in all, longest %.0f ms), %llu gave up; latency %u, %llu presents\n",
                     double(now - st.last) / 1000.0, static_cast<unsigned long long>(st.waits),
                     static_cast<unsigned long long>(st.blocked), st.ms, st.max_ms,
                     static_cast<unsigned long long>(st.gave_up), latency, static_cast<unsigned long long>(presents));
        const std::uint64_t gave_up = st.gave_up;
        st = FrameLatencyStats{};
        st.gave_up = gave_up;
        st.last = now;
    }
}

void console_table_drift_submitted(const void* list, bool after) {
    if (!pl6_table_drift() || !list) return;
    DeviceState* d = DeviceState::console.load();
    pl6::VulkanContext* context = d && d->context ? d->context.get() : nullptr;
    const std::uint64_t ticket = context ? context->submitted_retire_ticket() : 0;
    const std::uint64_t gen = g_heap_sync_gen.load(std::memory_order_acquire);
    std::lock_guard drift(g_drift_mutex);
    for (DriftEntry& e : g_drift) {
        if (e.list != list) continue;
        if (!after && e.state == 1) {
            e.state = 2;
            e.gen_submit = gen;
            e.ticket_before = ticket;
            e.ticket_after = 0;
            e.after_done = false;
        } else if (after && e.state == 2 && !e.after_done) {
            e.ticket_after = ticket;
            e.after_done = true;
        }
    }
}

std::uint64_t device_arena_size(ID3D12Device* device) {
    if (!device) return 0;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (!real) real = device;
    const Device* d = Device::from<Device>(real);
    return d ? d->state().arena.size : 0;
}

namespace {
const pl6::BindlessSet* bindless_of(ID3D12Device* device) {
    if (!device) return nullptr;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    const Device* d = Device::from<Device>(real ? real : device);
    return d ? d->bindless() : nullptr;
}
} // namespace

VkDescriptorSet bindless_set(ID3D12Device* device) {
    const pl6::BindlessSet* set = bindless_of(device);
    return set ? set->set() : VK_NULL_HANDLE;
}

BindlessStats bindless_stats(ID3D12Device* device) {
    BindlessStats stats;
    if (!device) return stats;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    const Device* d = Device::from<Device>(real ? real : device);
    if (!d || !d->bindless()) return stats;
    stats.generations_made = d->bindless()->generations_made();
    stats.retired_pending = d->bindless()->retired_count();
    stats.device_idle_waits = d->state().bindless_idle_waits.load(std::memory_order_relaxed);
    return stats;
}

VkDescriptorSetLayout bindless_set_layout(ID3D12Device* device) {
    const pl6::BindlessSet* set = bindless_of(device);
    return set ? set->layout() : VK_NULL_HANDLE;
}

std::uint32_t bindless_hash_lookup(ID3D12Device* device, const std::uint32_t (&key)[8]) {
    const pl6::BindlessSet* set = bindless_of(device);
    return set ? set->table().lookup(key) : 0;
}

BindlessRoom bindless_room(ID3D12Device* device) {
    const pl6::BindlessSet* set = bindless_of(device);
    if (!set) return {};
    return {set->free_images(pl6::ImageDimension::dim_2d), set->free_samplers()};
}

WindowPresenter::WindowPresenter(IUnknown* device, std::unique_ptr<pl6::VulkanPresenter> presenter)
    : device_(device), presenter_(std::move(presenter)) {
    device_->AddRef();
}

WindowPresenter::~WindowPresenter() {
    presenter_.reset();  // before the device it runs on
    device_->Release();
}

namespace {
HRESULT present_result(VkResult result) {
    if (result == VK_SUCCESS) return S_OK;
    std::fprintf(stderr, "[rt] d3d12: present failed (VkResult %d)\n", int(result));
    if (result == VK_ERROR_DEVICE_LOST) return DXGI_ERROR_DEVICE_REMOVED;
    if (result == VK_ERROR_FORMAT_NOT_SUPPORTED) return DXGI_ERROR_UNSUPPORTED;
    return E_FAIL;
}
}  // namespace

HRESULT WindowPresenter::present(ID3D12Resource* back_buffer, UINT sync_interval, const D3D12_RECT* src_rect,
                                 bool tear) {
    if (!back_buffer) return E_INVALIDARG;
    const pl6::PresentRect rect = src_rect ? pl6::PresentRect{src_rect->left, src_rect->top, src_rect->right,
                                                                       src_rect->bottom}
                                               : pl6::PresentRect{};
    return present_result(presenter_->present(resource_id(back_buffer), sync_interval > 0, src_rect ? &rect : nullptr,
                                              tear));
}

bool WindowPresenter::tear_supported() const { return presenter_->tear_supported(); }
bool WindowPresenter::last_present_tore() const { return presenter_->last_present_tore(); }
std::uint64_t WindowPresenter::tear_presents() const { return presenter_->tear_presents(); }

HRESULT WindowPresenter::present_blank(UINT sync_interval) {
    return present_result(presenter_->present_blank(sync_interval > 0));
}

HRESULT WindowPresenter::present_planes(const pl6::PresentPlanes& planes, UINT sync_interval, bool tear) {
    return present_result(presenter_->present_planes(planes, sync_interval > 0, tear));
}
bool WindowPresenter::debug_viewable(pl6::ResourceId id, pl6::ResourceBinding* out) {
    return presenter_->debug_viewable(id, out);
}

bool WindowPresenter::hdr_active() const { return presenter_->hdr_active(); }
void WindowPresenter::force_hdr_encoding(bool on) { presenter_->force_hdr_encoding(on); }
std::uint64_t WindowPresenter::composed_presents() const { return presenter_->composed_presents(); }

// DISPLAYCONFIG_SDR_WHITE_LEVEL.SDRWhiteLevel is the white level in units of 80/1000 nits: 1000 is 80 nits (the scRGB 1.0),
// 2500 is 200 nits (MS Learn, DISPLAYCONFIG_SDR_WHITE_LEVEL). Zero is not a level.
float sdr_white_nits_from_level(unsigned long level) { return float(level) / 1000.0f * 80.0f; }

float WindowPresenter::display_sdr_white_nits() const {
    if (!window_) return 0.0f;
    // The GDI name of the monitor the window is on, matched to a display path's source, whose target has the setting.
    MONITORINFOEXW monitor{};
    monitor.cbSize = sizeof(monitor);
    if (!GetMonitorInfoW(MonitorFromWindow(window_, MONITOR_DEFAULTTONEAREST), &monitor)) return 0.0f;
    // The active configuration can change between the size query and the read (a hot-plug): ERROR_INSUFFICIENT_BUFFER asks
    // for the sizes again (the pattern Microsoft documents for QueryDisplayConfig).
    UINT32 path_count = 0, mode_count = 0;
    std::vector<DISPLAYCONFIG_PATH_INFO> paths;
    std::vector<DISPLAYCONFIG_MODE_INFO> modes;
    LONG status = ERROR_INSUFFICIENT_BUFFER;
    for (int attempt = 0; attempt < 8 && status == ERROR_INSUFFICIENT_BUFFER; ++attempt) {
        if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &path_count, &mode_count) != ERROR_SUCCESS) return 0.0f;
        paths.assign(path_count, {});
        modes.assign(mode_count, {});
        status = QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &path_count, paths.data(), &mode_count, modes.data(), nullptr);
    }
    if (status != ERROR_SUCCESS) return 0.0f;  // the caller keeps the last good value
    for (UINT32 i = 0; i < path_count; ++i) {
        DISPLAYCONFIG_SOURCE_DEVICE_NAME source{};
        source.header = {DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME, sizeof(source), paths[i].sourceInfo.adapterId,
                        paths[i].sourceInfo.id};
        if (DisplayConfigGetDeviceInfo(&source.header) != ERROR_SUCCESS ||
            std::wcscmp(source.viewGdiDeviceName, monitor.szDevice) != 0)
            continue;
        DISPLAYCONFIG_SDR_WHITE_LEVEL level{};
        level.header = {DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL, sizeof(level), paths[i].targetInfo.adapterId,
                        paths[i].targetInfo.id};
        if (DisplayConfigGetDeviceInfo(&level.header) != ERROR_SUCCESS || level.SDRWhiteLevel == 0) return 0.0f;
        return sdr_white_nits_from_level(level.SDRWhiteLevel);
    }
    return 0.0f;
}

bool WindowPresenter::enable_capture() { return presenter_->enable_capture(); }

void WindowPresenter::set_abort(std::function<bool()> abort) { presenter_->set_abort(std::move(abort)); }

bool WindowPresenter::read_back(std::vector<std::uint8_t>& pixels, VkExtent2D* extent, VkFormat* format) {
    return presenter_->read_back(pixels, extent, format);
}

void WindowPresenter::disable_capture() { presenter_->disable_capture(); }

bool WindowPresenter::sample_lit(std::uint32_t step, std::uint8_t threshold, std::uint32_t& lit,
                                 std::uint32_t& samples) {
    return presenter_->sample_lit(step, threshold, lit, samples);
}

void prefetch_shader_library() {
    if (env_is_zero("PROJECTL6_SPIRV_INDEX_PREFETCH")) return;
    std::filesystem::path dir;
    try {
        dir = configured_shader_directory();
    } catch (...) {
        return;
    }
    if (dir.empty() || !claim_library_load(dir)) return;
    std::thread([dir] { run_library_load(dir); }).detach();
}

VkExtent2D WindowPresenter::extent() const { return presenter_->extent(); }
std::uint64_t WindowPresenter::presented() const { return presenter_->presented(); }

bool device_has_swapchain_colorspace(ID3D12Device* device) {
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    Device* d = Device::from<Device>(real ? real : device);
    return d && d->state().info.swapchain_colorspace;
}

std::unique_ptr<WindowPresenter> create_window_presenter(ID3D12Device* device, HWND window) {
    // A title holds the Xbox-ABI proxy, not the layer's device: look behind it, as the helpers above do.
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    Device* d = Device::from<Device>(real ? real : device);
    if (device && !d)
        std::fprintf(stderr, "[rt] d3d12: create_window_presenter: %p is neither the Xbox device proxy nor a device of "
                             "this layer; no presenter\n",
                     static_cast<void*>(device));
    if (!d || !window) return nullptr;
    const VulkanDeviceInfo& info = d->state().info;
    if (!info.presentation) {
        std::fprintf(stderr, "[rt] d3d12: the Vulkan device was created without presentation support\n");
        return nullptr;
    }
    const auto create_surface = reinterpret_cast<PFN_vkCreateWin32SurfaceKHR>(
        info.get_instance_proc(info.instance, "vkCreateWin32SurfaceKHR"));
    if (!create_surface) return nullptr;
    VkWin32SurfaceCreateInfoKHR surface_info{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
    surface_info.hinstance = GetModuleHandleW(nullptr);
    surface_info.hwnd = window;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (create_surface(info.instance, &surface_info, nullptr, &surface) != VK_SUCCESS) return nullptr;
    // PROJECTL6_PRESENT_NO_TEAR=1 keeps the swapchain FIFO-only (ImmediateThresholdPercent then does nothing).
    // Any non-empty value other than "0" turns it off.
    bool tear_allowed = true;
    {
        char* value = nullptr;
        std::size_t length = 0;
        if (pl6_env::dupenv_s(&value, &length, "PROJECTL6_PRESENT_NO_TEAR") == 0 && value) {
            tear_allowed = value[0] == '\0' || std::strcmp(value, "0") == 0;
            std::free(value);
        }
    }
    auto presenter = std::make_unique<pl6::VulkanPresenter>(*d->state().context, info.get_instance_proc,
                                                                info.instance, info.physical,
                                                                info.present_queue ? info.present_queue : info.queue,
                                                                info.queue_family, surface,  // owns the surface
                                                                info.swapchain_maintenance1 && tear_allowed,
                                                                [window]() -> VkExtent2D {
                                                                    RECT r{};
                                                                    if (GetClientRect(window, &r)) {
                                                                        return {static_cast<uint32_t>(r.right - r.left),
                                                                                static_cast<uint32_t>(r.bottom - r.top)};
                                                                    }
                                                                    return {0, 0};
                                                                },
                                                                [create_surface, hinstance = GetModuleHandleW(nullptr),
                                                                 hwnd = window, instance = info.instance]() -> VkSurfaceKHR {
                                                                    // A lost surface (display gone) is remade for the
                                                                    // same window; VulkanSwapchain never retained the
                                                                    // hwnd, this callback does.
                                                                    VkWin32SurfaceCreateInfoKHR surface_info{
                                                                        VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
                                                                    surface_info.hinstance = hinstance;
                                                                    surface_info.hwnd = hwnd;
                                                                    VkSurfaceKHR made = VK_NULL_HANDLE;
                                                                    if (create_surface(instance, &surface_info, nullptr,
                                                                                       &made) != VK_SUCCESS)
                                                                        return VK_NULL_HANDLE;
                                                                    return made;
                                                                },
                                                                info.present_queue != VK_NULL_HANDLE);
    if (!presenter->ok()) {
        std::fprintf(stderr, "[rt] d3d12: cannot present to this window from the device's queue family\n");
        return nullptr;
    }
    auto window_presenter = std::make_unique<WindowPresenter>(d->holder(), std::move(presenter));
    window_presenter->set_window(window);
    return window_presenter;
}

HRESULT register_samplers(ID3D12Device* device, std::span<const pl6::gfx10::SamplerWords> samplers) {
    if (!device) return E_INVALIDARG;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    Device* d = Device::from<Device>(real ? real : device);
    if (!d) return E_INVALIDARG;
    bool all = true;
    for (const pl6::gfx10::SamplerWords& words : samplers) all = d->bind_sampler(words) && all;
    return all ? S_OK : E_FAIL;
}

HRESULT create_dxgi_factory(ID3D12Device* device, REFIID riid, void** out) {
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!device) return E_INVALIDARG;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    Device* d = Device::from<Device>(real ? real : device);
    if (!d) return E_INVALIDARG;
    const auto& i = d->info();
    const auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(i.get_instance_proc(i.instance, "vkGetDeviceProcAddr"));
    if (!gdpa) return E_FAIL;
    return rt::dxgi::create_factory(d->context(), i.get_instance_proc, i.instance, i.physical, gdpa, i.queue,
                                    i.queue_family, riid, out);
}

