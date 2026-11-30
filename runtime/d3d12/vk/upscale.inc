// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 16666-16876):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: FidelityFX upscale hook and DLSS (ffx_dispatch_hook).
// Preceded by: d3d12/vk/compute_preload.inc.
// ---- PROJECTL6_TDR / PROJECTL6_PREEMPTION / PROJECTL6_MESH_PROPS (once, at the first device; read only) ---------------------------
// What decides a timeout (R3_timeout_research): WDDM resets the adapter when the GPU cannot be preempted within
// TdrDelay (default 2 s). Logged: the TDR registry values (READ only; a missing value is the OS default), the
// adapter's preemption granularity (IDXGIAdapter2::GetDesc2 of the host adapter with the Vulkan device's LUID, from
// the system dxgi.dll), and the mesh-shader limits and subgroup size the hot mesh pipelines run with.
// ---- PROJECTL6_UPSCALE_STANDIN / PROJECTL6_FFX_TRACE: the title's ffxDispatch (ffx_hook.h)
// FfxApiResource and ffxDispatchDescUpscale (FidelityFX API 1.x, ffx_api_types.h / ffx_upscale.h) as the title
// passes them: x64 natural alignment, 48 and 432 bytes. The trace prints them so the layout is confirmed on the
// title's own calls before the stand-in trusts it; the stand-in also checks every pointer it uses (pointer_is_ours).
struct FfxApiResourceX {
    void* resource;
    std::uint32_t type, format, width, height, depth, mip_count, flags, usage;
    std::uint32_t state;
};
static_assert(sizeof(FfxApiResourceX) == 48);
struct FfxDispatchUpscaleX {
    std::uint64_t type;
    void* next;
    void* command_list;
    FfxApiResourceX color, depth, motion_vectors, exposure, reactive, transparency_and_composition, output;
    float jitter[2], motion_vector_scale[2];
    std::uint32_t render_size[2], upscale_size[2];
    bool enable_sharpening;
    float sharpness, frame_time_delta, pre_exposure;
    bool reset;
    float camera_near, camera_far, camera_fov_vertical, view_space_to_meters;
    std::uint32_t flags;
};
static_assert(offsetof(FfxDispatchUpscaleX, output) == 312 && offsetof(FfxDispatchUpscaleX, jitter) == 360 &&
              offsetof(FfxDispatchUpscaleX, flags) == 428 && sizeof(FfxDispatchUpscaleX) == 432);
constexpr std::uint64_t kFfxDispatchUpscale = 0x00010001u;  // FFX_API_DISPATCH_DESC_TYPE_UPSCALE
std::atomic<bool> g_dlss_ready{false};  // PROJECTL6_DLSS: NGX initialised on the device (VulkanContext::enable_dlss)

// PROJECTL6_DLSS create flags from the FidelityFX context's (ffx_hook::upscale_create_flags), auto-exposure always on;
// PROJECTL6_DLSS_FLAGS=<hex> replaces them.
std::int32_t dlss_flags() {
    if (char v[16] = {}; pl6_env::GetA("PROJECTL6_DLSS_FLAGS", v, sizeof v) && v[0])
        return std::int32_t(std::strtol(v, nullptr, 16));
    const std::int64_t ffx = rt::ffx_hook::upscale_create_flags.load(std::memory_order_relaxed);
    const std::uint32_t f = ffx < 0 ? 1u : std::uint32_t(ffx);  // unknown: HDR, render-resolution vectors
    std::int32_t out = PROJECTL6_DLSS_FLAG_AUTO_EXPOSURE;
    if (f & 1u) out |= PROJECTL6_DLSS_FLAG_HDR;
    if (!(f & 2u)) out |= PROJECTL6_DLSS_FLAG_MV_LOW_RES;
    if (f & 4u) out |= PROJECTL6_DLSS_FLAG_MV_JITTERED;
    if (f & 8u) out |= PROJECTL6_DLSS_FLAG_DEPTH_INVERTED;
    return out;
}

// A COM object of this module: readable, and its vtable inside projectl6rt's image (QueryInterface is then safe to call).
bool pointer_is_ours(const void* p) {
    static const std::pair<std::uintptr_t, std::uintptr_t> image = [] {
        const auto base = reinterpret_cast<std::uintptr_t>(GetModuleHandleW(nullptr));
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
        return std::make_pair(base, base + nt->OptionalHeader.SizeOfImage);
    }();
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 8) return false;
    MEMORY_BASIC_INFORMATION mbi{};
    if (!VirtualQuery(p, &mbi, sizeof mbi) || mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) ||
        !(mbi.Protect & (PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE |
                         PAGE_EXECUTE_WRITECOPY)) ||
        reinterpret_cast<std::uintptr_t>(p) + 8 > reinterpret_cast<std::uintptr_t>(mbi.BaseAddress) + mbi.RegionSize)
        return false;
    const std::uintptr_t vtable = *static_cast<const std::uintptr_t*>(p);
    return vtable >= image.first && vtable + 8 <= image.second;
}

Resource* ffx_resource(const FfxApiResourceX& r) {
    return pointer_is_ours(r.resource) ? Resource::from<Resource>(static_cast<IUnknown*>(r.resource)) : nullptr;
}

std::string ffx_resource_text(const char* name, const FfxApiResourceX& r) {
    char line[256];
    const Resource* ours = ffx_resource(r);
    std::snprintf(line, sizeof line, " %s{%p type %u fmt %u %ux%ux%u mips %u flags 0x%x usage 0x%x state 0x%x%s",
                  name, r.resource, r.type, r.format, r.width, r.height, r.depth, r.mip_count, r.flags, r.usage,
                  r.state, ours ? "" : (r.resource ? " NOT OURS}" : "}"));
    std::string out = line;
    if (ours) {
        const D3D12_RESOURCE_DESC& d = ours->desc();
        std::snprintf(line, sizeof line, " = dxgi %u %llux%u flags 0x%x vk %d}", unsigned(d.Format),
                      static_cast<unsigned long long>(d.Width), d.Height, unsigned(d.Flags), int(ours->format()));
        out += line;
    }
    return out;
}

bool ffx_dispatch_hook(void* context, const void* raw) {
    static const bool standin = rt::ffx_hook::env_on("PROJECTL6_UPSCALE_STANDIN");
    static std::atomic<unsigned> seen{0}, other{0}, refusals{0}, replaced{0};
    if (!raw) return false;
    std::uint64_t type = 0;
    std::memcpy(&type, raw, sizeof type);
    if (type != kFfxDispatchUpscale) {
        if (other.fetch_add(1, std::memory_order_relaxed) < 16)
            std::fprintf(stderr, "[rt] ffx: ffxDispatch(%p) type 0x%llx: not the upscale, forwarded\n", context,
                         static_cast<unsigned long long>(type));
        return false;
    }
    FfxDispatchUpscaleX d;
    std::memcpy(&d, raw, sizeof d);
    const unsigned n = seen.fetch_add(1, std::memory_order_relaxed);
    if (n < 4 || n % 600 == 0) {
        std::string text = ffx_resource_text("color", d.color) + ffx_resource_text("depth", d.depth) +
                           ffx_resource_text("mv", d.motion_vectors) + ffx_resource_text("exposure", d.exposure) +
                           ffx_resource_text("reactive", d.reactive) +
                           ffx_resource_text("tc", d.transparency_and_composition) +
                           ffx_resource_text("output", d.output);
        std::fprintf(stderr, "[rt] ffx: ffxDispatch(%p) upscale #%u: next %p list %p%s%s; jitter %.4f %.4f mv scale %.2f "
                     "%.2f render %ux%u upscale %ux%u sharpen %d %.3f dt %.3f pre-exposure %.4f reset %d near %.4g far "
                     "%.4g fov %.4f m/unit %.4g flags 0x%x\n",
                     context, n, d.next, d.command_list,
                     !pointer_is_ours(d.command_list)               ? " (list NOT OURS)"
                     : rt::d3d12_xs::is_console_list(d.command_list) ? " (console list)"
                                                                     : "",
                     text.c_str(), d.jitter[0], d.jitter[1], d.motion_vector_scale[0], d.motion_vector_scale[1],
                     d.render_size[0], d.render_size[1], d.upscale_size[0], d.upscale_size[1], int(d.enable_sharpening),
                     d.sharpness, d.frame_time_delta, d.pre_exposure, int(d.reset), d.camera_near, d.camera_far,
                     d.camera_fov_vertical, d.view_space_to_meters, d.flags);
        std::fflush(stderr);
    }
    // PROJECTL6_DLSS: DLSS in place of FSR (the bilinear stand-in is its fallback in the replay).
    static const bool dlss = rt::ffx_hook::env_on("PROJECTL6_DLSS");
    const bool use_dlss = dlss && g_dlss_ready.load(std::memory_order_acquire);
    if (dlss && !use_dlss) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "[rt] ffx: PROJECTL6_DLSS=1 but DLSS is not ready (see the dlss lines): %s\n",
                         standin ? "the bilinear stand-in runs" : "the title's FidelityFX upscale runs");
    }
    if (!standin && !use_dlss) return false;
    // The stand-in: one bilinear pass in place of every FSR pass of this dispatch. FSR's other passes (luma pyramid /
    // SPD, auto-exposure, reactive and lock masks, history) write only FSR's own context resources, which nothing
    // outside the upscaler reads; of the title's resources it writes only `output`.
    const char* why = nullptr;
    Resource* colour = ffx_resource(d.color);
    Resource* output = ffx_resource(d.output);
    // The title's lists are console lists (list_probe in diag/diag_list_probe.cpp) that forward to our PC list: the pass
    // goes into that PC list, at the same place in the stream as the title's FSR dispatches would.
    ID3D12GraphicsCommandList* list = nullptr;
    if (pointer_is_ours(d.command_list))
        list = rt::d3d12_xs::is_console_list(d.command_list)
                   ? rt::d3d12_xs::console_list_target(d.command_list)
                   : static_cast<ID3D12GraphicsCommandList*>(d.command_list);
    if (!pointer_is_ours(d.command_list)) why = "the command list is not ours";
    else if (!list) why = "the console command list forwards to no PC list (PROJECTL6_LIST_FORWARD off)";
    else if (!colour || !output) why = "the colour input or the output is not our resource";
    else if (output->desc().Format != DXGI_FORMAT_R9G9B9E5_SHAREDEXP) why = "the output is not R9G9B9E5_SHAREDEXP";
    else if (!d.render_size[0] || !d.render_size[1] || d.render_size[0] > colour->desc().Width ||
             d.render_size[1] > colour->desc().Height)
        why = "the render size is not inside the colour input";
    else if (!d.upscale_size[0] || !d.upscale_size[1] || d.upscale_size[0] > output->desc().Width ||
             d.upscale_size[1] > output->desc().Height)
        why = "the upscale size is not inside the output";
    if (!why) {
        pl6::UpscaleBlit blit;
        blit.color = colour->id();
        blit.output = output->id();
        blit.src_width = d.render_size[0];
        blit.src_height = d.render_size[1];
        blit.dst_width = d.upscale_size[0];
        blit.dst_height = d.upscale_size[1];
        if (use_dlss) {
            Resource* depth = ffx_resource(d.depth);
            Resource* motion = ffx_resource(d.motion_vectors);
            if (depth && motion) {
                blit.dlss = true;
                blit.depth = depth->id();
                blit.motion = motion->id();
                blit.jitter[0] = d.jitter[0];
                blit.jitter[1] = d.jitter[1];
                blit.mv_scale[0] = d.motion_vector_scale[0];
                blit.mv_scale[1] = d.motion_vector_scale[1];
                blit.reset = d.reset;
                blit.pre_exposure = d.pre_exposure;
                blit.frame_time_ms = d.frame_time_delta;
                blit.dlss_flags = dlss_flags();
                static std::atomic<bool> said{false};
                if (!said.exchange(true))
                    std::fprintf(stderr, "[rt] ffx: PROJECTL6_DLSS: upscales go to DLSS (create flags 0x%x from FidelityFX "
                                 "flags 0x%llx)\n", unsigned(blit.dlss_flags),
                                 static_cast<long long>(rt::ffx_hook::upscale_create_flags.load()));
            } else {
                static std::atomic<bool> said{false};
                if (!said.exchange(true))
                    std::fprintf(stderr, "[rt] ffx: PROJECTL6_DLSS: depth or motion vectors are not our resources: the "
                                 "bilinear stand-in runs\n");
            }
        }
        switch (::rt::d3d12::record_upscale_blit(list, blit)) {
        case 0: break;
        case 1: why = "the (PC) command list is not one of our D3D12 lists"; break;
        case 2: why = "the command list is a bundle"; break;
        case 3: why = "the command list is closed"; break;
        default: why = "the pass is invalid (a zero id or size, or colour == output)"; break;
        }
    }
    if (why) {
        if (refusals.fetch_add(1, std::memory_order_relaxed) < 8)
            std::fprintf(stderr, "[rt] ffx: PROJECTL6_UPSCALE_STANDIN: %s: the title's FidelityFX upscale runs instead\n", why);
        return false;
    }
    if (replaced.fetch_add(1, std::memory_order_relaxed) == 0)
        std::fprintf(stderr, "[rt] ffx: PROJECTL6_UPSCALE_STANDIN: ffxDispatch(upscale) replaced by the bilinear stand-in: "
                     "colour %ux%u of %llux%u -> output %ux%u of %llux%u (R9G9B9E5); FSR's own passes are not run\n",
                     d.render_size[0], d.render_size[1], static_cast<unsigned long long>(colour->desc().Width),
                     colour->desc().Height, d.upscale_size[0], d.upscale_size[1],
                     static_cast<unsigned long long>(output->desc().Width), output->desc().Height);
    return true;
}

