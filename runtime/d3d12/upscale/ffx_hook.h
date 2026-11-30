#pragma once
// The title's imports from its bundled FidelityFX API loader (amd_fidelityfx_loader_xbox.dll: ffxCreateContext,
// ffxDestroyContext, ffxDispatch, ffxQuery; the loader loads amd_fidelityfx_upscaler_xbox.dll, whose FSPX compute
// passes we translate). With PROJECTL6_UPSCALE_STANDIN=1, PROJECTL6_FFX_TRACE=1 or PROJECTL6_DLSS=1 the title's ffxDispatch and
// ffxCreateContext go through thunks here (pe_loader.cpp's bind_thunks, as bink_trace::wrap does): ffxDispatch asks
// `dispatch_hook` (set by the D3D12 device) first, and when the hook has handled the call (the stand-in recorded its
// pass in the title's command list) returns FFX_API_RETURN_OK without calling the loader; otherwise the call goes on
// unchanged. ffxCreateContext is traced and forwarded. Without the switches nothing is wrapped.

#include "../../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include <windows.h>

namespace rt::ffx_hook {

// ffxReturnCode_t ffxDispatch(ffxContext* context, const ffxDispatchDescHeader* desc);
using DispatchFn = std::uint32_t (*)(void* context, const void* desc);
// ffxReturnCode_t ffxCreateContext(ffxContext* context, ffxCreateContextDescHeader* desc,
//                                  const ffxAllocationCallbacks* memCb);
using CreateFn = std::uint32_t (*)(void* context, void* desc, const void* allocation);

inline constexpr std::uint32_t kReturnOk = 0;     // FFX_API_RETURN_OK
inline constexpr std::uint32_t kReturnError = 1;  // FFX_API_RETURN_ERROR

inline DispatchFn original_dispatch = nullptr;
// The flags of the last upscale context created (ffxCreateContextDescUpscale.flags: bit 0 HDR, 1 display-resolution
// motion vectors, 2 motion vectors with the jitter in them, 3 inverted depth, 4 infinite depth, 5 auto-exposure, 6
// dynamic resolution); -1 before one is created. PROJECTL6_DLSS takes its create flags from them.
inline std::atomic<std::int64_t> upscale_create_flags{-1};
inline CreateFn original_create = nullptr;

// True: the device handled the dispatch (the loader is not called). Null until a device exists.
inline std::atomic<bool (*)(void* context, const void* desc)> dispatch_hook{nullptr};

inline bool env_on(const char* name) {
    char v[8] = {};
    return pl6_env::GetA(name, v, sizeof v) && v[0] == '1';
}

inline bool enabled() {
    static const bool on = env_on("PROJECTL6_UPSCALE_STANDIN") || env_on("PROJECTL6_FFX_TRACE") || env_on("PROJECTL6_DLSS");
    return on;
}

inline std::uint32_t dispatch_thunk(void* context, const void* desc) {
    if (const auto hook = dispatch_hook.load(std::memory_order_acquire); hook && hook(context, desc)) return kReturnOk;
    return original_dispatch ? original_dispatch(context, desc) : kReturnError;
}

// The create descriptors' chain (each an ffxApiHeader {u64 type; header* next}); for the upscale context
// (FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE 0x00010000: u32 flags, maxRenderSize, maxUpscaleSize) its fields.
inline std::uint32_t create_thunk(void* context, void* desc, const void* allocation) {
    const std::uint32_t result = original_create ? original_create(context, desc, allocation) : kReturnError;
    if (desc) {
        std::uint64_t type = 0;
        std::memcpy(&type, desc, 8);
        if (type == 0x00010000u) {
            std::uint32_t flags = 0;
            std::memcpy(&flags, static_cast<const std::uint8_t*>(desc) + 16, 4);
            upscale_create_flags.store(flags, std::memory_order_relaxed);
        }
    }
    static std::atomic<unsigned> lines{0};
    if (lines.fetch_add(1, std::memory_order_relaxed) < 8) {
        std::string chain;
        const auto* at = static_cast<const std::uint8_t*>(desc);
        for (int k = 0; at && k < 8; ++k) {
            std::uint64_t type = 0;
            const void* next = nullptr;
            std::memcpy(&type, at, 8);
            std::memcpy(&next, at + 8, 8);
            char part[160];
            if (type == 0x00010000u) {
                std::uint32_t f[5] = {};
                std::memcpy(f, at + 16, sizeof f);
                std::snprintf(part, sizeof part, " 0x%llx(upscale: flags 0x%x, max render %ux%u, max upscale %ux%u)",
                              static_cast<unsigned long long>(type), f[0], f[1], f[2], f[3], f[4]);
            } else {
                std::snprintf(part, sizeof part, " 0x%llx", static_cast<unsigned long long>(type));
            }
            chain += part;
            at = static_cast<const std::uint8_t*>(next);
        }
        std::fprintf(stderr, "[rt] ffx: ffxCreateContext(%p) ->%s: result %u\n", context, chain.c_str(), result);
        std::fflush(stderr);
    }
    return result;
}

// The thunk to bind instead of `target` for an import of `dll`!`name`, or `target` itself.
inline void* wrap(const std::string& dll, const std::string& name, void* target) {
    if (!target || _stricmp(dll.c_str(), "amd_fidelityfx_loader_xbox.dll") != 0 || !enabled()) return target;
    if (name == "ffxDispatch") {
        original_dispatch = reinterpret_cast<DispatchFn>(target);
        return reinterpret_cast<void*>(&dispatch_thunk);
    }
    if (name == "ffxCreateContext") {
        original_create = reinterpret_cast<CreateFn>(target);
        return reinterpret_cast<void*>(&create_thunk);
    }
    return target;
}

}  // namespace rt::ffx_hook
