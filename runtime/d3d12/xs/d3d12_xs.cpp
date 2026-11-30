// Xbox Series D3D12 imports forwarded to the Windows D3D12 exports.
// The SDK types describe the Windows side. The measured guest ABI differs in the root-signature flag word: Xbox
// sets bits in the high byte (observed 0x03000000) and the PC serializer rejects them, so descriptors are copied
// with that byte cleared before forwarding. On a host that serializes only up to 1.1 (Windows 10's built-in
// d3d12.dll), version 1.2 descriptions are rewritten as 1.1 when no static sampler uses 1.2's flags.
// D3D12XboxCreateDevice returns an Xbox-ABI proxy (d3d12_xs_device.h) over the PC device; only the measured slots
// are overridden, the rest follow the PC vtable.
#include "../../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <cmath>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#ifdef PROJECTL6_VULKAN_DEVICE
#include "../com/d3d12_com.h"
#endif
#include "../../diag/d3d12_trace.h"
#include "d3d12_xs_device.h"
#include "d3d12_xs_rootsig.h"
#include "../../loader/shims.h"
#ifdef PROJECTL6_VULKAN_DEVICE
#include "../dxgi/xbox_present.h"
#include "../../diag/startup_timing.h"
#include "../pso/compile_memory.h"

#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <thread>
#endif

#ifdef PROJECTL6_VULKAN_DEVICE
namespace {

// The game window: its own thread creates it and pumps its messages for the life of the process.
// Borderless fullscreen: the window covers its monitor without a frame (the swapchain follows the new size). F11 or
// Alt+Enter toggles it; the windowed placement comes back when leaving.
void set_borderless(HWND hwnd, bool on) {
    static WINDOWPLACEMENT windowed{sizeof(WINDOWPLACEMENT)};
    const LONG_PTR style = GetWindowLongPtrW(hwnd, GWL_STYLE);
    if (on) {
        MONITORINFO mi{sizeof(mi)};
        if (!GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mi)) return;
        if (style & WS_OVERLAPPEDWINDOW) GetWindowPlacement(hwnd, &windowed);
        SetWindowLongPtrW(hwnd, GWL_STYLE, (style & ~WS_OVERLAPPEDWINDOW) | WS_POPUP);
        SetWindowPos(hwnd, HWND_TOP, mi.rcMonitor.left, mi.rcMonitor.top, mi.rcMonitor.right - mi.rcMonitor.left,
                     mi.rcMonitor.bottom - mi.rcMonitor.top, SWP_FRAMECHANGED | SWP_NOOWNERZORDER);
    } else {
        SetWindowLongPtrW(hwnd, GWL_STYLE, (style & ~WS_POPUP) | WS_OVERLAPPEDWINDOW);
        SetWindowPlacement(hwnd, &windowed);
        SetWindowPos(hwnd, nullptr, 0, 0, 0, 0,
                     SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER);
    }
}

bool is_borderless(HWND hwnd) { return (GetWindowLongPtrW(hwnd, GWL_STYLE) & WS_POPUP) != 0; }

LRESULT CALLBACK game_window_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if ((msg == WM_KEYDOWN && wp == VK_F11) || (msg == WM_SYSKEYDOWN && wp == VK_RETURN && (lp & (1 << 29)))) {
        if (!(lp & (1 << 30))) set_borderless(hwnd, !is_borderless(hwnd));  // not on auto-repeat
        return 0;
    }
    if (msg == WM_CLOSE) {
        ShowWindow(hwnd, SW_MINIMIZE);  // the title owns its lifetime; closing does not end the process here
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

HWND create_game_window() {
    HWND created = nullptr;
    HANDLE ready = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    std::thread([&created, ready] {
        WNDCLASSEXW wc{sizeof(wc)};
        wc.lpfnWndProc = game_window_proc;
        wc.hInstance = GetModuleHandleW(nullptr);
        wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));  // IDC_ARROW
        wc.lpszClassName = L"ProjectL6GameWindow";
        RegisterClassExW(&wc);
        // Per-monitor DPI aware, so a scaled desktop (125 %, 150 %) does not blow the window up past the screen.
        SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        // Windowed size: 1600x900, shrunk to fit the work area.
        RECT work{0, 0, 1600, 900};
        SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
        int w = 1600, h = 900;
        const int max_w = (work.right - work.left) * 9 / 10, max_h = (work.bottom - work.top) * 9 / 10;
        if (w > max_w || h > max_h) {
            const double k = (std::min)(double(max_w) / w, double(max_h) / h);
            w = int(w * k), h = int(h * k);
        }
        RECT r{0, 0, w, h};
        AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
        HWND hwnd = CreateWindowExW(0, wc.lpszClassName, L"PROJECT L6", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT,
                                    CW_USEDEFAULT, r.right - r.left, r.bottom - r.top, nullptr, nullptr,
                                    wc.hInstance, nullptr);
        if (hwnd) {
            // PROJECTL6_WINDOWED=1 keeps the frame; otherwise the game starts borderless fullscreen.
            char v[4] = {};
            std::size_t len = 0;
            const bool windowed = pl6_env::getenv_s(&len, v, "PROJECTL6_WINDOWED") == 0 && v[0] == '1';
            if (!windowed) set_borderless(hwnd, true);
            ShowWindow(hwnd, SW_SHOW);
        }
        created = hwnd;
        SetEvent(ready);
        if (!hwnd) return;
        MSG msg;
        while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }).detach();
    WaitForSingleObject(ready, 10000);
    CloseHandle(ready);
    return created;
}

std::once_flag g_presentation_once;
std::unique_ptr<rt::d3d12::XboxPresentation> g_presentation;
rt::d3d12::WindowPresenter* g_presenter = nullptr;  // owned by g_presentation
HWND g_game_window = nullptr;

// The window title shows the presents per second, averaged over the last half second or more, and the mean frame
// time: "PROJECT L6 - 29.8 FPS (33.6 ms)". SetWindowTextW sends WM_SETTEXT to the window thread; the timeout keeps a
// busy window thread from stalling the present.
std::atomic<long long> g_last_present_qpc{0};
std::atomic<unsigned long long> g_presentx_calls{0};  // every PresentX call, failed ones too

// The title's FPS line is written at presents only, so a title that stops presenting left the last value standing
// (a stale "23 FPS" while it waited minutes on shader compiles). A thread of its own, started with the first present,
// looks every 500 ms and, after a second without a present, shows how long it has been (and the compute compiles
// pending). It does nothing but SendMessageTimeout.
void start_title_watch() {
    std::thread([] {
        LARGE_INTEGER freq{};
        QueryPerformanceFrequency(&freq);
        // Every 5 s the PresentX calls per second go to the log when the rate changed (by a tenth, or to or from
        // none), so black or frozen stretches show in the log with their times.
        unsigned ticks = 0;
        unsigned long long rate_calls = g_presentx_calls.load(std::memory_order_relaxed);
        ULONGLONG rate_at = GetTickCount64();
        double logged_rate = -1.0;
        for (;;) {
            Sleep(500);
            if (++ticks % 10 == 0) {
                const unsigned long long calls = g_presentx_calls.load(std::memory_order_relaxed);
                const ULONGLONG at = GetTickCount64();
                const double rate = double(calls - rate_calls) * 1000.0 / double(std::max<ULONGLONG>(1, at - rate_at));
                const bool changed = logged_rate < 0 || (rate == 0) != (logged_rate == 0) ||
                                     std::abs(rate - logged_rate) > 0.1 * std::max(rate, logged_rate);
                if (changed) {
                    std::fprintf(stderr, "[rt] d3d12_xs: PresentX %.1f calls/s over the last %.1f s (at %.1f s, %llu in all)\n",
                                 rate, double(at - rate_at) / 1000.0, double(pl6::startup::ms()) / 1000.0, calls);
                    logged_rate = rate;
                }
                rate_calls = calls;
                rate_at = at;
            }
            const long long last = g_last_present_qpc.load(std::memory_order_relaxed);
            if (!last || !g_game_window) continue;
            LARGE_INTEGER now{};
            QueryPerformanceCounter(&now);
            const double idle = double(now.QuadPart - last) / double(freq.QuadPart);
            if (idle <= 1.0) continue;
            const int compiling = pl6::compile_memory::pending().load(std::memory_order_relaxed);
            wchar_t title[128];
            if (compiling > 0)
                swprintf_s(title, L"PROJECT L6 - waiting (no frame for %.0f s, compiling %d shaders)", idle,
                           compiling);
            else
                swprintf_s(title, L"PROJECT L6 - waiting (no frame for %.0f s)", idle);
            DWORD_PTR result = 0;
            SendMessageTimeoutW(g_game_window, WM_SETTEXT, 0, reinterpret_cast<LPARAM>(title), SMTO_ABORTIFHUNG, 50,
                                &result);
        }
    }).detach();
}

void update_fps_title() {
    static std::atomic<unsigned long long> frames{0};
    static std::atomic<long long> window_start{0};
    static std::mutex title_mutex;
    frames.fetch_add(1, std::memory_order_relaxed);
    LARGE_INTEGER now{}, freq{};
    QueryPerformanceCounter(&now);
    QueryPerformanceFrequency(&freq);
    if (!g_last_present_qpc.exchange(now.QuadPart, std::memory_order_relaxed)) start_title_watch();
    long long start = window_start.load(std::memory_order_relaxed);
    if (!start) {
        window_start.compare_exchange_strong(start, now.QuadPart);
        return;
    }
    const double elapsed = double(now.QuadPart - start) / double(freq.QuadPart);
    if (elapsed < 0.5 || !g_game_window) return;
    std::unique_lock<std::mutex> lock(title_mutex, std::try_to_lock);
    if (!lock.owns_lock() || !window_start.compare_exchange_strong(start, now.QuadPart)) return;
    const unsigned long long n = frames.exchange(0, std::memory_order_relaxed);
    const double fps = double(n) / elapsed;
    wchar_t title[96];
    swprintf_s(title, L"PROJECT L6 - %.1f FPS (%.1f ms)", fps, fps > 0 ? 1000.0 / fps : 0.0);
    DWORD_PTR result = 0;
    SendMessageTimeoutW(g_game_window, WM_SETTEXT, 0, reinterpret_cast<LPARAM>(title), SMTO_ABORTIFHUNG, 50, &result);
}
std::string g_capture_dir;                          // PROJECTL6_PRESENT_CAPTURE: the first presents as PPM files

void capture_present(unsigned index) {
    std::vector<std::uint8_t> pixels;
    VkExtent2D extent{};
    VkFormat format = VK_FORMAT_UNDEFINED;
    if (!g_presenter || !g_presenter->read_back(pixels, &extent, &format) || !extent.width || !extent.height) {
        std::fprintf(stderr, "[rt] d3d12_xs: present capture %u: nothing read back\n", index);
        return;
    }
    const bool bgra = format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_B8G8R8A8_SRGB;
    const std::size_t texel = pixels.size() / (std::size_t(extent.width) * extent.height);
    const std::string path = g_capture_dir + "\\present_" + std::to_string(index) + ".ppm";
    FILE* f = nullptr;
    if (fopen_s(&f, path.c_str(), "wb") != 0 || !f) return;
    std::fprintf(f, "P6\n%u %u\n255\n", extent.width, extent.height);
    for (std::size_t i = 0; texel >= 3 && i + texel <= pixels.size(); i += texel) {
        const std::uint8_t rgb[3] = {pixels[i + (bgra ? 2 : 0)], pixels[i + 1], pixels[i + (bgra ? 0 : 2)]};
        std::fwrite(rgb, 1, 3, f);
    }
    std::fclose(f);
    std::fprintf(stderr, "[rt] d3d12_xs: present capture %u: %ux%u format %d -> %s\n", index, extent.width,
                 extent.height, int(format), path.c_str());
}

// The startup probe (default on; PROJECTL6_STARTUP_PROBE=0 off): the presented frames are copied to host memory until
// the first one with content, and sampled every 250 ms without waiting for the GPU (VulkanPresenter::sample_lit,
// every 8th texel of every 8th row). Logged:
//   [rt] startup: first non-black present at <ms> ms (present #n, x.xx% of samples lit)
//   [rt] startup probe at <s> s: present #n, x.xx% lit            when the lit share changes (24 lines at most)
// The copies stop 20 s after the first lit frame, or at 180 s. PROJECTL6_PRESENT_CAPTURE keeps its own capture on.
// Sampled from a thread of its own, not right after a present: a present's frame is still being drawn when PresentX
// returns, and the title presents only a few frames in the boot (run 22 logged no sample at all from PresentX).
std::atomic<bool> g_startup_probe{false};
std::atomic<unsigned> g_presents{0};  // PresentX calls that succeeded

void startup_probe(unsigned present) {
    static ULONGLONG first_lit = 0;
    static unsigned lines = 0;
    static int last_permille = -1;
    const ULONGLONG now = GetTickCount64();
    const std::uint64_t at = pl6::startup::ms();
    std::uint32_t lit = 0, samples = 0;
    if (g_presenter->sample_lit(8, 24, lit, samples)) {
        const int permille = int((std::uint64_t(lit) * 1000 + samples / 2) / samples);
        const bool on = lit >= 16 || std::uint64_t(lit) * 1000 >= samples;
        if (on && !first_lit) {
            first_lit = now;
            rt::d3d12::note_startup_frame_lit();
            char detail[96];
            std::snprintf(detail, sizeof detail, "present #%u, %.2f%% of samples lit", present,
                          100.0 * double(lit) / double(samples));
            pl6::startup::milestone("first non-black present", detail);
        }
        const bool changed = last_permille < 0 || (permille == 0) != (last_permille == 0) ||
                             permille >= last_permille * 2 + 2 || permille * 2 + 2 <= last_permille;
        if (changed && lines < 24) {
            ++lines;
            last_permille = permille;
            std::fprintf(stderr, "[rt] startup probe at %.1f s: present #%u, %.2f%% lit (%u of %u samples)\n",
                         double(at) / 1000.0, present, 100.0 * double(lit) / double(samples), lit, samples);
        }
    }
    if ((first_lit && now - first_lit >= 20000) || at >= 180000) {
        g_startup_probe = false;
        if (g_capture_dir.empty()) g_presenter->disable_capture();
        std::fprintf(stderr, "[rt] startup probe: stopped at %.1f s (present #%u)%s\n", double(at) / 1000.0, present,
                     first_lit ? "" : ", no non-black present seen");
    }
}

// Queue slot 32. The device-side frame events (slots 78-80) still hand out their own tokens, which the presentation
// core never issued and would refuse, so the planes go on with the null token (presented anyway, logged once).
HRESULT present_x(ID3D12Device* device, std::uint64_t plane_count, const void* planes, const void* params) {
    std::call_once(g_presentation_once, [device] {
        const HWND hwnd = create_game_window();
        if (!hwnd) {
            std::fprintf(stderr, "[rt] d3d12_xs: PresentX: no game window (error %lu)\n", GetLastError());
            return;
        }
        auto presenter = rt::d3d12::create_window_presenter(device, hwnd);
        if (!presenter) {
            std::fprintf(stderr, "[rt] d3d12_xs: PresentX: no presenter for the game window\n");
            return;
        }
        char dir[512] = {};
        std::size_t dir_length = 0;
        if (pl6_env::getenv_s(&dir_length, dir, "PROJECTL6_PRESENT_CAPTURE") == 0 && dir[0] && presenter->enable_capture())
            g_capture_dir = dir;
        char probe[4] = {};
        std::size_t probe_length = 0;
        const bool probe_off = pl6_env::getenv_s(&probe_length, probe, "PROJECTL6_STARTUP_PROBE") == 0 && probe[0] == '0';
        if (!probe_off && pl6::startup::enabled())
            g_startup_probe = !g_capture_dir.empty() || presenter->enable_capture();
        if (g_startup_probe)
            std::thread([] {
                while (g_startup_probe.load()) {
                    Sleep(250);
                    if (g_presents.load(std::memory_order_relaxed)) startup_probe(g_presents.load());
                }
            }).detach();
        g_presenter = presenter.get();
        g_game_window = hwnd;
        g_presentation = std::make_unique<rt::d3d12::XboxPresentation>(std::move(presenter));
        std::fprintf(stderr, "[rt] d3d12_xs: PresentX: game window %p, presentation ready\n", static_cast<void*>(hwnd));
    });
    if (!g_presentation) return S_OK;  // nothing to show on; the title goes on
    if (plane_count > 2) return E_INVALIDARG;
    rt::d3d12::XboxPresentPlaneParameters copy[2]{};
    const auto* in = static_cast<const rt::d3d12::XboxPresentPlaneParameters*>(planes);
    for (std::uint64_t i = 0; i < plane_count && in; ++i) {
        copy[i] = in[i];
        copy[i].Token = 0;
    }
    PROJECTL6_STARTUP_ONCE("first PresentX", nullptr);
    g_presentx_calls.fetch_add(1, std::memory_order_relaxed);
    const HRESULT hr = g_presentation->PresentX(static_cast<UINT>(plane_count), in ? copy : nullptr,
                                                static_cast<const rt::d3d12::XboxPresentParameters*>(params));
    if (SUCCEEDED(hr)) update_fps_title();
    if (SUCCEEDED(hr)) g_presents.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<unsigned> captured{0};
    if (SUCCEEDED(hr) && !g_capture_dir.empty()) {
        const unsigned n = captured.fetch_add(1, std::memory_order_relaxed);
        static const unsigned every = [] {
            char v[16] = {};
            size_t len = 0;
            return pl6_env::getenv_s(&len, v, "PROJECTL6_PRESENT_CAPTURE_EVERY") == 0 && v[0] ? unsigned(std::atoi(v)) : 600u;
        }();
        if (n < 4 || (every && n % every == 0 && n <= 20000)) capture_present(n);  // the first four, then every Nth
    }
    static std::atomic<unsigned> logged{0};
    if (FAILED(hr) ? logged.fetch_add(1, std::memory_order_relaxed) < 8 : logged.fetch_add(1, std::memory_order_relaxed) < 2)
        std::fprintf(stderr, "[rt] d3d12_xs: PresentX(%llu) -> 0x%08lx\n", static_cast<unsigned long long>(plane_count),
                     static_cast<unsigned long>(hr));
    return hr;
}

}  // namespace
#endif

namespace {

FARPROC host(const char* name) {
    static HMODULE d3d12 = LoadLibraryExA("d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    FARPROC p = d3d12 ? GetProcAddress(d3d12, name) : nullptr;
    if (!p) std::fprintf(stderr, "[rt] d3d12_xs: host d3d12.dll has no %s\n", name);
    return p;
}

using SerializeFn = decltype(&::D3D12SerializeVersionedRootSignature);
using DeserializerFn = decltype(&::D3D12CreateRootSignatureDeserializer);
using LegacySerializeFn = decltype(&::D3D12SerializeRootSignature);
using CreateDeviceFn = decltype(&::D3D12CreateDevice);

// Asked once: does the host serializer take version 1.2 at all? An empty 1.2 description is valid everywhere 1.2 is
// supported; Windows 10's built-in d3d12.dll rejects it with E_INVALIDARG.
bool host_serializes_1_2(SerializeFn fn) {
    static const bool supported = [fn] {
        D3D12_VERSIONED_ROOT_SIGNATURE_DESC empty{};
        empty.Version = D3D_ROOT_SIGNATURE_VERSION_1_2;
        ID3DBlob* blob = nullptr;
        ID3DBlob* error = nullptr;
        const HRESULT hr = fn(&empty, &blob, &error);
        if (blob) blob->Release();
        if (error) error->Release();
        return SUCCEEDED(hr);
    }();
    return supported;
}

HRESULT WINAPI serialize_root_signature(const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* desc,
                                        ID3DBlob** blob, ID3DBlob** error) {
    static auto fn = reinterpret_cast<SerializeFn>(host("D3D12SerializeVersionedRootSignature"));
    if (!fn) return E_NOTIMPL;
    if (!desc) return fn(desc, blob, error);

    D3D12_VERSIONED_ROOT_SIGNATURE_DESC cleared{};
    if (!rt::d3d12_xs::copy_versioned_root_signature_desc_clear_xbox_flags(*desc, cleared)) {
        std::fprintf(stderr,
                     "[rt] d3d12_xs: D3D12SerializeVersionedRootSignature: unknown descriptor version %d; "
                     "forwarding unchanged (Xbox flags not cleared)\n",
                     static_cast<int>(desc->Version));
        return fn(desc, blob, error);
    }
    if (cleared.Version == D3D_ROOT_SIGNATURE_VERSION_1_2 && !host_serializes_1_2(fn)) {
        // Windows 10's d3d12.dll stops at 1.1 (d3d12_xs_rootsig.h). Rewrite as 1.1 when nothing is lost.
        std::vector<D3D12_STATIC_SAMPLER_DESC> samplers;
        D3D12_VERSIONED_ROOT_SIGNATURE_DESC v11{};
        if (!rt::d3d12_xs::downgrade_root_signature_1_2_to_1_1(cleared, samplers, v11)) {
            std::fprintf(stderr,
                         "[rt] d3d12_xs: D3D12SerializeVersionedRootSignature: version 1.2 with static sampler flags, "
                         "and the host d3d12.dll serializes only up to 1.1; refused\n");
            if (blob) *blob = nullptr;
            if (error) *error = nullptr;
            return E_INVALIDARG;
        }
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true))
            std::fprintf(stderr,
                         "[rt] d3d12_xs: the host d3d12.dll serializes root signatures only up to 1.1; version 1.2 "
                         "descriptions without static sampler flags are serialized as 1.1\n");
        return fn(&v11, blob, error);
    }
    return fn(&cleared, blob, error);
}

// The package DLLs import the versioned serializer; the legacy entry point is kept because it is trivial to forward
// with the same flag fix and the test uses it.
HRESULT WINAPI serialize_root_signature_legacy(const D3D12_ROOT_SIGNATURE_DESC* desc,
                                               D3D_ROOT_SIGNATURE_VERSION version, ID3DBlob** blob,
                                               ID3DBlob** error) {
    static auto fn = reinterpret_cast<LegacySerializeFn>(host("D3D12SerializeRootSignature"));
    if (!fn) return E_NOTIMPL;
    if (!desc) return fn(desc, version, blob, error);

    D3D12_ROOT_SIGNATURE_DESC cleared{};
    rt::d3d12_xs::copy_root_signature_desc_clear_xbox_flags(*desc, cleared);
    return fn(&cleared, version, blob, error);
}

HRESULT WINAPI create_root_signature_deserializer(const void* data, SIZE_T size, REFIID iid, void** out) {
    static auto fn = reinterpret_cast<DeserializerFn>(host("D3D12CreateRootSignatureDeserializer"));
    if (!fn) return E_NOTIMPL;

    // The host deserializer rejects a blob whose RTS0 flags carry the Xbox high
    // byte, so forward a copy with that byte cleared when present (the same fix
    // the serializer applies to descriptors).
    std::vector<uint8_t> cleared;
    if (rt::d3d12_xs::copy_rts0_blob_clear_xbox_flags(data, static_cast<size_t>(size), cleared)) {
        return fn(cleared.data(), cleared.size(), iid, out);
    }
    return fn(data, size, iid, out);
}

// Measured shape: D3D12XboxCreateDevice(adapter, params, riid, out), where params is a 24-word block that is only
// logged and not used to create the device. The struct's total size is unknown, so the log reads 24 x 32-bit words
// (96 bytes) and no more. The PC D3D12CreateDevice needs a minimum feature level instead, so 12_0 is used as the
// least restrictive floor; higher feature levels are still exposed by the created device.
HRESULT WINAPI D3D12XboxCreateDevice(IUnknown* adapter, const void* params, const IID* riid, void** out) {
    constexpr auto method = "D3D12XboxCreateDevice";
    using rt::d3d12_trace::result;
    if (!out) return result(method, E_POINTER);
    *out = nullptr;
    if (!riid) return result(method, E_POINTER);

    const bool tracing = rt::d3d12_trace::enabled();
    if (!tracing)
        std::fprintf(stderr, "[rt] d3d12_xs: D3D12XboxCreateDevice adapter=%p params=%p riid=%08lx-%04x-%04x\n",
                     adapter, params, static_cast<unsigned long>(riid->Data1), riid->Data2, riid->Data3);
    // The 24 words are the title's device parameters (docs/boot.md, question 1). Unlike the pointers above they are the
    // same on every run, so they are printed with --trace-d3d12 as well, and one traced run shows them.
    if (params) {
        const uint32_t* words = static_cast<const uint32_t*>(params);
        char line[24 * 11 + 1];
        line[0] = '\0';
        size_t used = 0;
        for (int i = 0; i < 24 && used < sizeof(line); ++i) {
            int n = std::snprintf(line + used, sizeof(line) - used, "%s%08x", i ? " " : "",
                                  static_cast<unsigned>(words[i]));
            if (n < 0) break;
            used += static_cast<size_t>(n);
        }
        std::fprintf(stderr, "[rt] d3d12_xs: D3D12XboxCreateDevice params[24] =%s\n", line);
    } else {
        std::fprintf(stderr, "[rt] d3d12_xs: D3D12XboxCreateDevice params = null\n");
    }

    static std::atomic<bool> proxy_logged{false};
    if (!proxy_logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[rt] d3d12_xs: D3D12XboxCreateDevice: wrapping the PC ID3D12Device in the Xbox-ABI proxy "
                     "(slot 62 -> CreateComputePipelineState, slot 76 -> CreateCommittedResource).\n");
    }

#ifdef PROJECTL6_VULKAN_DEVICE
    // Opt-in until the Vulkan device covers the first frame: PROJECTL6_D3D12=vulkan puts the Vulkan-backed device
    // behind the same proxy instead of the host's D3D12 device.
    char backend[16] = {};
    size_t backend_length = 0;
    if (pl6_env::getenv_s(&backend_length, backend, "PROJECTL6_D3D12") == 0 && std::strcmp(backend, "vulkan") == 0) {
        ID3D12Device* vulkan = nullptr;
        HRESULT vhr = rt::d3d12::create_vulkan_device_standalone(
            __uuidof(ID3D12Device), reinterpret_cast<void**>(&vulkan), rt::d3d12::QueueTestSettings::ignore);
        if (FAILED(vhr)) {
            std::fprintf(stderr, "[rt] d3d12_xs: D3D12XboxCreateDevice: Vulkan device failed (hr=0x%08lx)\n",
                         static_cast<unsigned long>(vhr));
            return result(method, vhr);
        }
        vhr = rt::d3d12_xs::create_device_proxy(vulkan, *riid, out);
        if (FAILED(vhr)) {
            vulkan->Release();
            std::fprintf(stderr, "[rt] d3d12_xs: D3D12XboxCreateDevice: proxy over the Vulkan device failed "
                                 "(hr=0x%08lx)\n", static_cast<unsigned long>(vhr));
            return result(method, vhr);
        }
        rt::d3d12::set_device_outer(vulkan, static_cast<IUnknown*>(*out));
        rt::d3d12_xs::set_present_x_handler(&present_x);
        rt::d3d12_xs::set_frame_present_hook(&rt::d3d12::console_frame_present);     // PROJECTL6_FRAME_LATENCY
        rt::d3d12_xs::set_frame_wait_hook(&rt::d3d12::console_frame_latency_wait);
        if (!tracing)
            std::fprintf(stderr, "[rt] d3d12_xs: D3D12XboxCreateDevice -> proxy %p (Vulkan device %p)\n", *out,
                         static_cast<void*>(vulkan));
        return result(method, S_OK);
    }
#endif

    static auto create = reinterpret_cast<CreateDeviceFn>(host("D3D12CreateDevice"));
    if (!create) return result(method, E_NOTIMPL);

    ID3D12Device* real = nullptr;
    HRESULT hr = create(adapter, D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device),
                        reinterpret_cast<void**>(&real));
    if (FAILED(hr) || !real) {
        if (real) real->Release();
        std::fprintf(stderr, "[rt] d3d12_xs: D3D12XboxCreateDevice: PC D3D12CreateDevice failed (hr=0x%08lx)\n",
                     static_cast<unsigned long>(hr));
        return result(method, FAILED(hr) ? hr : E_FAIL);
    }

    hr = rt::d3d12_xs::create_device_proxy(real, *riid, out);
    if (FAILED(hr)) {
        // create_device_proxy keeps the caller's reference on failure.
        real->Release();
        std::fprintf(stderr, "[rt] d3d12_xs: D3D12XboxCreateDevice: proxy creation failed (hr=0x%08lx)\n",
                     static_cast<unsigned long>(hr));
        return result(method, hr);
    }
    if (!tracing)
        std::fprintf(stderr, "[rt] d3d12_xs: D3D12XboxCreateDevice -> proxy %p (PC device %p)\n", *out,
                     static_cast<void*>(real));
    return result(method, S_OK);
}

static_assert(std::is_same_v<decltype(&serialize_root_signature), SerializeFn>);
static_assert(std::is_same_v<decltype(&create_root_signature_deserializer), DeserializerFn>);
static_assert(std::is_same_v<decltype(&serialize_root_signature_legacy), LegacySerializeFn>);

// Measured call (RT-5, build A): the title calls it once at startup with one pointer to a zeroed 32-byte block whose
// dword at +4 it sets (a count), and only checks the result for failure. The PC/Vulkan side owns virtual memory,
// so the policy is accepted and ignored.
HRESULT WINAPI configure_virtual_memory(void* /*desc*/) { return S_OK; }

}  // namespace

SHIM_TABLE(d3d12_xs,
    {"d3d12_xs.dll", "D3D12SerializeVersionedRootSignature", reinterpret_cast<void*>(&serialize_root_signature)},
    {"d3d12_xs.dll", "D3D12SerializeRootSignature", reinterpret_cast<void*>(&serialize_root_signature_legacy)},
    {"d3d12_xs.dll", "D3D12CreateRootSignatureDeserializer",
     reinterpret_cast<void*>(&create_root_signature_deserializer)},
    {"d3d12_xs.dll", "D3D12XboxCreateDevice", reinterpret_cast<void*>(&D3D12XboxCreateDevice)},
    {"d3d12_xs.dll", "D3D12ConfigureVirtualMemoryX", reinterpret_cast<void*>(&configure_virtual_memory)},
);
