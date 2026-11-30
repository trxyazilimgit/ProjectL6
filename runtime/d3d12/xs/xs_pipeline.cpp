// Xbox-ABI device proxy (split from d3d12_xs_device.cpp): pipeline states, blend/depth from library blobs, command signatures.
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

// The Xbox slot 62 takes two more words between the description and the IID: (desc, w2, w3, riid, out). Measured
// on the package's XboxBvhBuilder.dll (its constructor passes w2 = w3 = 0 and IID_ID3D12PipelineState in the fourth
// argument), as the prior art had recorded. Their meaning is unknown; non-zero values are logged once.
HRESULT proxy_create_compute_pipeline_state(DeviceProxy* self, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
                                            std::uint64_t w2, std::uint64_t w3, const IID* riid, void** out) {
    note_slot(62);
    if (w2 || w3) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "[rt] d3d12_xs: slot 62 extra words 0x%llx 0x%llx (ignored)\n",
                         static_cast<unsigned long long>(w2), static_cast<unsigned long long>(w3));
    }
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!riid) return E_POINTER;
    return self->real->CreateComputePipelineState(desc, *riid, out);
}

// The Xbox slot 67 creates a compute pipeline from native GPU code: (desc, riid, out), named
// DeserializeComputePipelineStateX in amd_fidelityfx_upscaler_xbox.dll's messages (call at RVA 0x56d9). The desc
// passes the root signature at +0x00, followed by pointer/size pairs for the shader's FSPX entries (docs/fspx.md):
// kind 0 (dispatch state) at +0x08/+0x10, kind 1 at +0x18/+0x20, kind 6 (the RDNA2 program) at +0x28/+0x30, and
// kind 7 (records) at +0x38/+0x40. Translates the console description to a standard D3D12_COMPUTE_PIPELINE_STATE_DESC
// with CS bytecode pointing at kind 6 and routes it to CreateComputePipelineState on the PC device (slot 11), which
// on the Vulkan device resolves through the translator. The PC slot 67 is CreateProtectedResourceSession1.
HRESULT proxy_create_compute_pipeline_from_native_code(DeviceProxy* self, const void* desc,
                                                       const IID* riid, void** out) {
    note_slot(67);
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!desc) return E_INVALIDARG;
    if (!riid) return E_POINTER;

    // FSPX description layout (docs/fspx.md §How the DLL reads it):
    struct XboxNativeComputePipelineStateDesc {
        ID3D12RootSignature* root_signature;  // +0x00
        const void* kind0;                    // +0x08: dispatch state
        std::uint64_t kind0_size;             // +0x10: 28 bytes
        const void* kind1;                    // +0x18: unknown
        std::uint64_t kind1_size;             // +0x20: 20 bytes
        const void* kind6;                    // +0x28: RDNA2 program code
        std::uint64_t kind6_size;             // +0x30: program size in bytes
        const void* kind7;                    // +0x38: resource/hash records
        std::uint64_t kind7_size;             // +0x40: records size in bytes
    };
    const auto* xbox_desc = static_cast<const XboxNativeComputePipelineStateDesc*>(desc);

    D3D12_COMPUTE_PIPELINE_STATE_DESC pc_desc{};
    pc_desc.pRootSignature = xbox_desc->root_signature;
    pc_desc.CS.pShaderBytecode = xbox_desc->kind6;
    pc_desc.CS.BytecodeLength = static_cast<SIZE_T>(xbox_desc->kind6_size);
    // With kind 0 (the DLL always passes it: its reader refuses a payload without one), the four pairs go on as one
    // FSPX payload, so the device matches the program by its kind-6 and kind-0 keys (docs/fspx.md, "Build and run-time
    // lookup"): two programs with the same code and different dispatch state stay apart. Every pair is checked before
    // it is read (pl6::fspx_payload_from_parts); an inconsistent one refuses the call. Without kind 0 the kind-6
    // bytes go on alone, as before.
    std::vector<std::uint8_t> payload;
    if (xbox_desc->kind0 || xbox_desc->kind0_size) {
        const pl6::FspxPart parts[] = {{0, xbox_desc->kind0, xbox_desc->kind0_size},
                                           {1, xbox_desc->kind1, xbox_desc->kind1_size},
                                           {6, xbox_desc->kind6, xbox_desc->kind6_size},
                                           {7, xbox_desc->kind7, xbox_desc->kind7_size}};
        payload = pl6::fspx_payload_from_parts(parts);
        if (payload.empty()) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr,
                             "[rt] d3d12_xs: slot 67 refused: a pointer/size pair is inconsistent or too large "
                             "(kind0 %llu B, kind1 %llu B, kind6 %llu B, kind7 %llu B)\n",
                             static_cast<unsigned long long>(xbox_desc->kind0_size),
                             static_cast<unsigned long long>(xbox_desc->kind1_size),
                             static_cast<unsigned long long>(xbox_desc->kind6_size),
                             static_cast<unsigned long long>(xbox_desc->kind7_size));
            return E_INVALIDARG;
        }
        pc_desc.CS.pShaderBytecode = payload.data();
        pc_desc.CS.BytecodeLength = payload.size();
    }

    pc_desc.NodeMask = 0;
    pc_desc.CachedPSO = {nullptr, 0};
    pc_desc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;

    // Every failed call is logged with its number: the DLL creates its pipelines one after the other, and only the
    // first call of a slot is announced, so a miss on a later program would otherwise read as the first call's.
    static std::atomic<std::uint64_t> calls{0};
    const std::uint64_t call = calls.fetch_add(1, std::memory_order_relaxed) + 1;
    const HRESULT hr = self->real->CreateComputePipelineState(&pc_desc, *riid, out);
    if (FAILED(hr))
        std::fprintf(stderr,
                     "[rt] d3d12_xs: slot 67 call %llu failed with 0x%08lx (kind 0 %llu B, kind 1 %llu B, kind 6 %llu B, "
                     "kind 7 %llu B)\n",
                     static_cast<unsigned long long>(call), static_cast<unsigned long>(hr),
                     static_cast<unsigned long long>(xbox_desc->kind0_size),
                     static_cast<unsigned long long>(xbox_desc->kind1_size),
                     static_cast<unsigned long long>(xbox_desc->kind6_size),
                     static_cast<unsigned long long>(xbox_desc->kind7_size));
    return hr;
}

// Device slot 55: a pipeline-state creation, not the PC slot 55 (ID3D12Device4::CreateReservedResource1), to which it
// was forwarded and refused. The retail executable (RVA 0x247a5c2, in RVA 0x2479f40) passes RDX an object, R8D a
// count, R9 an array it fills on the stack, then riid = IID_ID3D12PipelineState and the output pointer. It is called
// once graphics library PSOs (slot 57) succeed. The argument layout is not decoded yet: the first calls are logged
// (arguments and the first words behind each pointer) and every call fails with E_NOTIMPL, as the refused forward
// did.
HRESULT proxy_create_pipeline_55(DeviceProxy* /*self*/, const std::uint64_t* object, std::uint32_t count,
                                 const std::uint32_t* array, const IID* /*riid*/, void** out) {
    note_slot(55);
    if (out) *out = nullptr;
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 6) {
        char line[512];
        int n = std::snprintf(line, sizeof line, "[rt] d3d12_xs: slot 55 (pipeline state, unknown layout) count %u object",
                              count);
        for (int i = 0; object && i < 8 && n < 400; ++i)
            n += std::snprintf(line + n, sizeof line - n, " %llx", static_cast<unsigned long long>(object[i]));
        n += std::snprintf(line + n, sizeof line - n, " | array");
        for (int i = 0; array && i < 16 && n < 500; ++i) n += std::snprintf(line + n, sizeof line - n, " %x", array[i]);
        std::fprintf(stderr, "%s\n", line);
    }
    return E_NOTIMPL;
}

// Device slot 86: CreatePipelineState(const D3D12_PIPELINE_STATE_STREAM_DESC*, riid, out), the PC's
// ID3D12Device2::CreatePipelineState (slot 47). Measured at the retail executable's RVA 0x2479a87: a 16-byte
// {SizeInBytes 0x2b0, stream pointer} on the stack and IID_ID3D12PipelineState. On failure the stream's subobject
// types are logged (a console subobject type the PC parser does not know shows up there).
HRESULT proxy_create_pipeline_state_stream(DeviceProxy* self, const D3D12_PIPELINE_STATE_STREAM_DESC* desc,
                                           const IID* riid, void** out) {
    note_slot(86);
    if (out) *out = nullptr;
    if (!desc || !riid || !out) return E_INVALIDARG;
    ID3D12Device2* device2 = nullptr;
    if (FAILED(self->real->QueryInterface(IID_PPV_ARGS(&device2))) || !device2) return E_NOINTERFACE;
    const HRESULT hr = device2->CreatePipelineState(desc, *riid, out);
    device2->Release();
    static std::atomic<unsigned> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8 || FAILED(hr)) {
        std::string types;
        const auto* p = static_cast<const std::uint8_t*>(desc->pPipelineStateSubobjectStream);
        for (SIZE_T off = 0; p && off + 4 <= desc->SizeInBytes && types.size() < 200;) {
            std::uint32_t type = 0;
            std::memcpy(&type, p + off, 4);
            types += std::to_string(type) + ",";
            // Each subobject is its 4-byte type, padded, then its payload, aligned to a pointer; the PC parser's
            // sizes are not repeated here, so only the first type is certain past an unknown one.
            break;
        }
        static std::atomic<bool> dumped{false};
        if (FAILED(hr) && p && desc->SizeInBytes <= 4096 && !dumped.exchange(true)) {
            std::string hexs;
            char buf[20];
            for (SIZE_T i = 0; i + 8 <= desc->SizeInBytes; i += 8) {
                std::uint64_t w = 0;
                std::memcpy(&w, p + i, 8);
                std::snprintf(buf, sizeof(buf), "%016llx ", static_cast<unsigned long long>(w));
                hexs += buf;
            }
            std::fprintf(stderr, "[rt] d3d12_xs: slot 86 stream words: %s\n", hexs.c_str());
        }
        static std::atomic<unsigned> failures{0};
        if (SUCCEEDED(hr) || failures.fetch_add(1, std::memory_order_relaxed) < 16)
            std::fprintf(stderr, "[rt] d3d12_xs: slot 86 CreatePipelineState(stream, %llu bytes, first type %s) -> "
                                 "0x%08lx\n",
                         static_cast<unsigned long long>(desc->SizeInBytes), types.c_str(),
                         static_cast<unsigned long>(hr));
    }
    return hr;
}

// Device slot 57: a pipeline-library graphics PSO, (desc, IID_ID3D12PipelineState, out). Measured on the retail
// executable (call at RVA 0x247757e): desc is the root signature at +0x00 and then pointer/size pairs that are, byte
// for byte, one shader-archive pipeline-library graphics record: the state blob, the
// input-layout blob, then per stage slot (0 pixel, 1 vertex, 2 mesh) the native program and its stage blob.
// The program bytes go to CreateGraphicsPipelineState as the stage bytecode; the Vulkan device finds their
// translation by fspx_code_sha256. The input layout is decoded from its blob (u32 count at +0x4c, then per element
// a u32 name length, the name, and the six u32 fields of D3D12_INPUT_ELEMENT_DESC after the name). The state blob
// (AMD context registers) is not decoded yet: blending off, no culling, depth off, one render target whose format
// comes from the bound target at draw time.
// The blend state of a library pipeline's state blob. The blob holds AMD context registers in a fixed order per
// kind (measured over all 25,471 graphics records of the reference library, scratch analysis of the shader archive): word 1 is
// 4 for vertex pipelines (380-420 bytes), whose CB_BLEND0..7_CONTROL are words 52-59, and 6 for mesh pipelines
// (464-520 bytes), whose are words 73-80. In every record those eight words have bit 31 (DISABLE_ROP3) set and are
// followed by 0xffffffff, and the word before them is CB_TARGET_MASK (4 bits per target). Before this, every
// library pipeline was made with blending off: the UI's text, image and fade quads (Scaleform, SRC_ALPHA /
// INV_SRC_ALPHA, CB_BLEND_CONTROL 0xe5010504) were drawn opaque: glyphs as solid boxes, transparent quads as black.
// PROJECTL6_LIBRARY_BLEND=0 keeps blending off.
static D3D12_BLEND amd_blend_factor(std::uint32_t f) {
    switch (f) {
    case 0: return D3D12_BLEND_ZERO;
    case 1: return D3D12_BLEND_ONE;
    case 2: return D3D12_BLEND_SRC_COLOR;
    case 3: return D3D12_BLEND_INV_SRC_COLOR;
    case 4: return D3D12_BLEND_SRC_ALPHA;
    case 5: return D3D12_BLEND_INV_SRC_ALPHA;
    case 6: return D3D12_BLEND_DEST_ALPHA;
    case 7: return D3D12_BLEND_INV_DEST_ALPHA;
    case 8: return D3D12_BLEND_DEST_COLOR;
    case 9: return D3D12_BLEND_INV_DEST_COLOR;
    case 10: return D3D12_BLEND_SRC_ALPHA_SAT;
    case 11: return D3D12_BLEND_SRC_ALPHA;      // BOTH_SRC_ALPHA (D3D9-era), nearest
    case 12: return D3D12_BLEND_INV_SRC_ALPHA;  // BOTH_INV_SRC_ALPHA
    case 13: return D3D12_BLEND_BLEND_FACTOR;
    case 14: return D3D12_BLEND_INV_BLEND_FACTOR;
    case 15: return D3D12_BLEND_SRC1_COLOR;
    case 16: return D3D12_BLEND_INV_SRC1_COLOR;
    case 17: return D3D12_BLEND_SRC1_ALPHA;
    case 18: return D3D12_BLEND_INV_SRC1_ALPHA;
    case 19: return D3D12_BLEND_ALPHA_FACTOR;
    case 20: return D3D12_BLEND_INV_ALPHA_FACTOR;
    default: return D3D12_BLEND_ONE;
    }
}
static D3D12_BLEND_OP amd_blend_op(std::uint32_t f) {
    switch (f) {
    case 1: return D3D12_BLEND_OP_SUBTRACT;      // SRC_MINUS_DST
    case 2: return D3D12_BLEND_OP_MIN;
    case 3: return D3D12_BLEND_OP_MAX;
    case 4: return D3D12_BLEND_OP_REV_SUBTRACT;  // DST_MINUS_SRC
    default: return D3D12_BLEND_OP_ADD;          // DST_PLUS_SRC
    }
}
// The colour factors of an alpha equation are their alpha twins in D3D12, which refuses colour factors there.
static D3D12_BLEND alpha_factor(D3D12_BLEND b) {
    switch (b) {
    case D3D12_BLEND_SRC_COLOR: return D3D12_BLEND_SRC_ALPHA;
    case D3D12_BLEND_INV_SRC_COLOR: return D3D12_BLEND_INV_SRC_ALPHA;
    case D3D12_BLEND_DEST_COLOR: return D3D12_BLEND_DEST_ALPHA;
    case D3D12_BLEND_INV_DEST_COLOR: return D3D12_BLEND_INV_DEST_ALPHA;
    case D3D12_BLEND_SRC1_COLOR: return D3D12_BLEND_SRC1_ALPHA;
    case D3D12_BLEND_INV_SRC1_COLOR: return D3D12_BLEND_INV_SRC1_ALPHA;
    case D3D12_BLEND_BLEND_FACTOR: return D3D12_BLEND_ALPHA_FACTOR;
    case D3D12_BLEND_INV_BLEND_FACTOR: return D3D12_BLEND_INV_ALPHA_FACTOR;
    default: return b;
    }
}
// PROJECTL6_LIBRARY_TARGETS (default on; =0: one render target as before). The number of render targets a library
// pipeline writes: the highest target CB_TARGET_MASK enables, plus one (the word before CB_BLEND0_CONTROL, see
// library_blend). Before this every library PSO had NumRenderTargets 1 with a placeholder format: its variants for
// the bound targets attached rt0 only, so the second output of the tile-classified lighting (lib_ps_049xx/05xxx,
// rt1 fmt42 bound by the title) was written nowhere (run 206: rt1 zero in all 180 lighting draws). The formats
// still come from the bound targets at draw time; a slot the draw leaves unbound is VK_FORMAT_UNDEFINED there.
// 0: the blob has no recognised target mask (the caller keeps one target).
static UINT library_target_count(const std::uint8_t* blob, std::uint64_t size) {
    static const bool on = [] {
        char v[8] = {};
        return !(pl6_env::GetA("PROJECTL6_LIBRARY_TARGETS", v, sizeof v) && v[0] == '0');
    }();
    if (!on || !blob || size < 8) return 0;
    std::uint32_t kind = 0;
    std::memcpy(&kind, blob + 4, 4);
    const std::size_t at = kind == 4 ? 52 : kind == 6 ? 73 : 0;
    if (!at || at + 9 > std::size_t(size / 4)) return 0;
    std::uint32_t w[10];
    std::memcpy(w, blob + 4 * (at - 1), sizeof w);
    for (int i = 1; i <= 8; ++i)
        if (!(w[i] & 0x80000000u)) return 0;
    if (w[9] != 0xffffffffu) return 0;
    UINT count = 0;
    for (UINT i = 0; i < 8; ++i)
        if ((w[0] >> (4 * i)) & 0xf) count = i + 1;
    return count;
}
// AMD CB_BLENDn_CONTROL factor codes by name (COLOR_SRCBLEND 0-4, COLOR_DESTBLEND 8-12, ALPHA_SRCBLEND 16-20,
// ALPHA_DESTBLEND 24-28).
static const char* amd_blend_name(std::uint32_t f) {
    static const char* const names[] = {"ZERO", "ONE", "SRC_COLOR", "INV_SRC_COLOR", "SRC_ALPHA", "INV_SRC_ALPHA",
                                        "DST_ALPHA", "INV_DST_ALPHA", "DST_COLOR", "INV_DST_COLOR", "SRC_ALPHA_SAT",
                                        "BOTH_SRC_ALPHA", "BOTH_INV_SRC_ALPHA", "CONSTANT_COLOR", "INV_CONSTANT_COLOR",
                                        "SRC1_COLOR", "INV_SRC1_COLOR", "SRC1_ALPHA", "INV_SRC1_ALPHA",
                                        "CONSTANT_ALPHA", "INV_CONSTANT_ALPHA"};
    return f < sizeof names / sizeof names[0] ? names[f] : "?";
}
static std::string amd_blend_text(std::uint32_t c) {
    if (!((c >> 30) & 1)) return "off";
    static const char* const ops[] = {"ADD", "SUB", "MIN", "MAX", "REVSUB", "?", "?", "?"};
    char t[160];
    const bool separate = (c >> 29) & 1;
    std::snprintf(t, sizeof t, "%s*src %s %s*dst / alpha %s*src %s %s*dst", amd_blend_name(c & 0x1f),
                  ops[(c >> 5) & 7], amd_blend_name((c >> 8) & 0x1f),
                  amd_blend_name(separate ? (c >> 16) & 0x1f : c & 0x1f), ops[separate ? (c >> 21) & 7 : (c >> 5) & 7],
                  amd_blend_name(separate ? (c >> 24) & 0x1f : (c >> 8) & 0x1f));
    return t;
}
// PROJECTL6_DUAL_SOURCE (default on; =0: as before): a blend of target 0 with SRC1 factors is dual-source. Its pixel
// shader's second export is target 0's second source (Location 0 Index 1, d3d12/vk/device_vk.cpp
// dual_source_patch_fragment), not render target 1: the pipeline has one render target.
static bool dual_source_on() {
    static const bool on = [] {
        char v[8] = {};
        return !(pl6_env::GetA("PROJECTL6_DUAL_SOURCE", v, sizeof v) && v[0] == '0');
    }();
    return on;
}
static bool dual_source(const D3D12_RENDER_TARGET_BLEND_DESC& rt) {
    const auto src1 = [](D3D12_BLEND b) {
        return b == D3D12_BLEND_SRC1_COLOR || b == D3D12_BLEND_INV_SRC1_COLOR || b == D3D12_BLEND_SRC1_ALPHA ||
               b == D3D12_BLEND_INV_SRC1_ALPHA;
    };
    return rt.BlendEnable && (src1(rt.SrcBlend) || src1(rt.DestBlend) || src1(rt.SrcBlendAlpha) || src1(rt.DestBlendAlpha));
}
// d3d12/vk/device_vk.cpp: the colour outputs of a library pixel program's translation (-1: unknown). A build
// without the Vulkan device (tests) gets -1.
extern "C" int pl6_library_ps_targets(const void* code, std::size_t size);
extern "C" int pl6_library_ps_targets_absent(const void*, std::size_t) { return -1; }
#pragma comment(linker, "/alternatename:pl6_library_ps_targets=pl6_library_ps_targets_absent")
// A library PSO's render target count. Without a PS: 0. With one: CB_TARGET_MASK's count (library_target_count),
// clamped to the colour outputs the PS's translation declares (the blob's mask is mostly 0xffffffff, which gave
// single-output shaders 8 attachments and every library PSO a new cache key: 3981 pipelines to compile again),
// at least 1 as before PROJECTL6_LIBRARY_TARGETS; 1 for a dual-source blend. So a PS with one colour output (or none, or
// an unknown translation) has exactly the state it had before; only multi-output PSs change.
// "PROJECTL6_LIBRARY_TARGETS: ..." counts them (first 4, then powers of two).
static UINT library_targets(const std::uint8_t* state, std::uint64_t state_size, const void* ps, std::uint64_t ps_size,
                            const D3D12_RENDER_TARGET_BLEND_DESC& rt0) {
    if (!ps) return 0;
    const UINT mask = library_target_count(state, state_size);
    const bool dual = dual_source_on() && dual_source(rt0);
    UINT targets = std::max<UINT>(1, mask);
    int outputs = -1;
    if (targets > 1 && !dual) {
        outputs = pl6_library_ps_targets(ps, std::size_t(ps_size));
        targets = outputs < 0 ? 1 : std::max<UINT>(1, std::min<UINT>(targets, UINT(outputs)));
    }
    if (dual) targets = 1;
    static std::atomic<unsigned> all{0}, one{0}, many{0}, duals{0}, unknown{0};
    const unsigned n = all.fetch_add(1, std::memory_order_relaxed) + 1;
    if (dual) duals.fetch_add(1, std::memory_order_relaxed);
    else if (targets > 1) many.fetch_add(1, std::memory_order_relaxed);
    else one.fetch_add(1, std::memory_order_relaxed);
    if (outputs < 0 && mask > 1 && !dual) unknown.fetch_add(1, std::memory_order_relaxed);
    if (n <= 4 || (n & (n - 1)) == 0)
        std::fprintf(stderr, "[rt] d3d12_xs: PROJECTL6_LIBRARY_TARGETS: %u library pipelines: %u with 1 target (unchanged "
                     "key), %u with k>1 targets (clamped from mask to PS outputs), %u dual-source; %u with a mask past "
                     "rt0 but no readable PS translation (kept 1)\n",
                     n, one.load(std::memory_order_relaxed), many.load(std::memory_order_relaxed),
                     duals.load(std::memory_order_relaxed), unknown.load(std::memory_order_relaxed));
    return targets;
}
// Run 206 diagnostic: the raw blend words of the depth-EQUAL, no-write library pipelines (the tile-classified
// lighting), once per distinct combination, so the frame's blend-off lighting can be checked against the blob.
static void note_equal_pipeline_blend(const std::uint8_t* blob, std::uint64_t size, const D3D12_DEPTH_STENCIL_DESC& ds,
                                      UINT targets) {
    if (!blob || size < 8 || !ds.DepthEnable || ds.DepthFunc != D3D12_COMPARISON_FUNC_EQUAL ||
        ds.DepthWriteMask != D3D12_DEPTH_WRITE_MASK_ZERO)
        return;
    std::uint32_t kind = 0;
    std::memcpy(&kind, blob + 4, 4);
    const std::size_t at = kind == 4 ? 52 : kind == 6 ? 73 : 0;
    if (!at || at + 9 > std::size_t(size / 4)) return;
    std::uint32_t w[3];
    std::memcpy(w, blob + 4 * (at - 1), sizeof w);  // CB_TARGET_MASK, CB_BLEND0_CONTROL, CB_BLEND1_CONTROL
    static std::mutex mutex;
    static std::vector<std::array<std::uint32_t, 3>> seen;
    {
        std::lock_guard lock(mutex);
        const std::array<std::uint32_t, 3> key{w[0], w[1], w[2]};
        if (seen.size() >= 32 || std::find(seen.begin(), seen.end(), key) != seen.end()) return;
        seen.push_back(key);
    }
    std::fprintf(stderr, "[rt] d3d12_xs: library depth-EQUAL (lighting) PSO blend words: CB_TARGET_MASK 0x%08x "
                 "CB_BLEND0 0x%08x (%s) CB_BLEND1 0x%08x (%s) -> %u render target(s)%s\n",
                 w[0], w[1], amd_blend_text(w[1]).c_str(), w[2], amd_blend_text(w[2]).c_str(), targets,
                 targets == 1 && dual_source_on() && ((w[1] >> 30) & 1) &&
                         (((w[1] & 0x1f) - 15u) < 4u || (((w[1] >> 8) & 0x1f) - 15u) < 4u)
                     ? " (dual-source: the second export is rt0's second source)"
                     : "");
}

static bool library_blend(const std::uint8_t* blob, std::uint64_t size, D3D12_BLEND_DESC& out) {
    static const bool on = [] {
        char v[8] = {};
        return !(pl6_env::GetA("PROJECTL6_LIBRARY_BLEND", v, sizeof v) && v[0] == '0');
    }();
    if (!on || !blob || size < 8) return false;
    const std::size_t n = std::size_t(size / 4);
    std::uint32_t kind = 0;
    std::memcpy(&kind, blob + 4, 4);
    const std::size_t at = kind == 4 ? 52 : kind == 6 ? 73 : 0;
    if (!at || at + 9 > n) return false;
    std::uint32_t w[10];
    std::memcpy(w, blob + 4 * (at - 1), sizeof w);  // CB_TARGET_MASK, CB_BLEND0..7_CONTROL, 0xffffffff
    for (int i = 1; i <= 8; ++i)
        if (!(w[i] & 0x80000000u)) return false;
    if (w[9] != 0xffffffffu) return false;
    out.AlphaToCoverageEnable = FALSE;
    out.IndependentBlendEnable = TRUE;
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t c = w[1 + i];
        auto& rt = out.RenderTarget[i];
        rt.BlendEnable = (c >> 30) & 1;
        rt.LogicOpEnable = FALSE;
        rt.LogicOp = D3D12_LOGIC_OP_NOOP;
        rt.SrcBlend = amd_blend_factor(c & 0x1f);
        rt.BlendOp = amd_blend_op((c >> 5) & 7);
        rt.DestBlend = amd_blend_factor((c >> 8) & 0x1f);
        if ((c >> 29) & 1) {  // SEPARATE_ALPHA_BLEND
            rt.SrcBlendAlpha = alpha_factor(amd_blend_factor((c >> 16) & 0x1f));
            rt.BlendOpAlpha = amd_blend_op((c >> 21) & 7);
            rt.DestBlendAlpha = alpha_factor(amd_blend_factor((c >> 24) & 0x1f));
        } else {
            rt.SrcBlendAlpha = alpha_factor(rt.SrcBlend);
            rt.BlendOpAlpha = rt.BlendOp;
            rt.DestBlendAlpha = alpha_factor(rt.DestBlend);
        }
        rt.RenderTargetWriteMask = UINT8((w[0] >> (4 * i)) & 0xf);
    }
    static std::atomic<unsigned> shown{0};
    if (shown.fetch_add(1, std::memory_order_relaxed) < 24)
        std::fprintf(stderr, "[rt] d3d12_xs: library PSO blend from its state blob (kind %u): rt0 control 0x%08x "
                     "target mask 0x%x -> enable %d src %d dst %d op %d / %d %d %d write 0x%x\n",
                     kind, w[1], w[0], int(out.RenderTarget[0].BlendEnable), int(out.RenderTarget[0].SrcBlend),
                     int(out.RenderTarget[0].DestBlend), int(out.RenderTarget[0].BlendOp),
                     int(out.RenderTarget[0].SrcBlendAlpha), int(out.RenderTarget[0].DestBlendAlpha),
                     int(out.RenderTarget[0].BlendOpAlpha), unsigned(out.RenderTarget[0].RenderTargetWriteMask));
    return true;
}

// The depth-stencil state of a library pipeline's state blob: DB_DEPTH_CONTROL, DB_STENCIL_CONTROL and
// DB_STENCILREFMASK(_BF) are the four words six before CB_TARGET_MASK's CB_BLEND0_CONTROL (words 46-49 of a vertex
// pipeline, 67-70 of a mesh one; measured over all 25,471 records of the build A library: the depth word holds
// Z_ENABLE / Z_WRITE / ZFUNC / STENCILFUNC in GFX10 layout, 0x007007f0 "all off" in 8,588 vertex records, GEQUAL with
// writes in the mesh G-buffer records, EQUAL in the tile-classified lighting's lib_vs_04924 pipelines; the refmask
// words are 0x0100ff00-like, test value, mask ff, write mask, op value 1). No record sets DEPTH_BOUNDS_ENABLE.
// Before this every library pipeline was made with the depth and stencil tests off (run 112: 3,211 draws, the
// G-buffer and the 180 lighting variants among them, each lighting variant shading all its tiles).
// PROJECTL6_LIBRARY_DEPTH=0 keeps the tests off.
static D3D12_COMPARISON_FUNC amd_compare(std::uint32_t f) {
    return D3D12_COMPARISON_FUNC(D3D12_COMPARISON_FUNC_NEVER + (f & 7));  // NEVER LESS EQUAL LEQUAL GREATER NE GE ALWAYS
}
static D3D12_STENCIL_OP amd_stencil_op(std::uint32_t op, bool& exact) {
    switch (op & 0xf) {
    case 0: return D3D12_STENCIL_OP_KEEP;
    case 1: return D3D12_STENCIL_OP_ZERO;
    case 3:   // REPLACE_TEST (the reference value)
    case 4: return D3D12_STENCIL_OP_REPLACE;  // REPLACE_OP (the op value; one reference on the PC)
    case 5: return D3D12_STENCIL_OP_INCR_SAT;
    case 6: return D3D12_STENCIL_OP_DECR_SAT;
    case 7: return D3D12_STENCIL_OP_INVERT;
    case 8: return D3D12_STENCIL_OP_INCR;
    case 9: return D3D12_STENCIL_OP_DECR;
    default: exact = false; return D3D12_STENCIL_OP_KEEP;  // ONES and the logic ops have no D3D12 twin
    }
}
static bool library_depth_stencil(const std::uint8_t* blob, std::uint64_t size, D3D12_DEPTH_STENCIL_DESC& out) {
    static const bool on = [] {
        char v[8] = {};
        return !(pl6_env::GetA("PROJECTL6_LIBRARY_DEPTH", v, sizeof v) && v[0] == '0');
    }();
    if (!on || !blob || size < 8) return false;
    const std::size_t n = std::size_t(size / 4);
    std::uint32_t kind = 0;
    std::memcpy(&kind, blob + 4, 4);
    const std::size_t at = kind == 4 ? 46 : kind == 6 ? 67 : 0;
    if (!at || at + 10 > n) return false;
    std::uint32_t w[4];
    std::memcpy(w, blob + 4 * at, sizeof w);
    std::uint32_t blend0 = 0;
    std::memcpy(&blend0, blob + 4 * (at + 6), 4);
    if (!(blend0 & 0x80000000u) || (w[0] & 0x3f800000u)) return false;  // not the layout measured
    const std::uint32_t depth = w[0], stencil = w[1], ref = w[2], ref_bf = w[3];
    bool exact = true;
    out.DepthEnable = (depth >> 1) & 1;
    out.DepthWriteMask = ((depth >> 2) & 1) ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
    out.DepthFunc = out.DepthEnable ? amd_compare(depth >> 4) : D3D12_COMPARISON_FUNC_ALWAYS;
    // PROJECTL6_DIAG_LIGHT_DEPTH_ALWAYS=1 (diagnostic, default off; agent S3): the depth EQUAL without writes of the
    // tile-classified lighting pipelines (the only library records with EQUAL) becomes ALWAYS, so every tile a
    // lighting variant keeps is shaded: tells "the EQUAL against the D16 variant mask fails" from "the pixel
    // shader writes nothing". Draws nothing less; every variant then overwrites its whole tiles (wrong picture).
    static const bool light_always = [] {
        char v[4] = {};
        return pl6_env::GetA("PROJECTL6_DIAG_LIGHT_DEPTH_ALWAYS", v, sizeof v) && v[0] == '1';
    }();
    if (light_always && out.DepthEnable && out.DepthFunc == D3D12_COMPARISON_FUNC_EQUAL &&
        out.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ZERO) {
        static std::atomic<unsigned> told{0};
        if (told.fetch_add(1, std::memory_order_relaxed) < 4)
            std::fprintf(stderr, "[rt] d3d12_xs: PROJECTL6_DIAG_LIGHT_DEPTH_ALWAYS: a library depth EQUAL (no write) made ALWAYS\n");
        out.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    }
    // DEPTH_BOUNDS_ENABLE (bit 3): not carried by D3D12_DEPTH_STENCIL_DESC; measured unset in every build A record,
    // so a record with it would lose its depth-bounds test here: said, the first 8.
    if ((depth >> 3) & 1) {
        static std::atomic<unsigned> bounds{0};
        if (bounds.fetch_add(1, std::memory_order_relaxed) < 8)
            std::fprintf(stderr, "[rt] d3d12_xs: library PSO depth control 0x%08x has DEPTH_BOUNDS_ENABLE: the test is "
                                 "NOT applied (library pipelines carry no bounds test)\n", depth);
    }
    out.StencilEnable = depth & 1;
    out.StencilReadMask = UINT8(ref >> 8);
    out.StencilWriteMask = UINT8(ref >> 16);
    out.FrontFace.StencilFunc = amd_compare(depth >> 8);
    out.FrontFace.StencilFailOp = amd_stencil_op(stencil, exact);
    out.FrontFace.StencilPassOp = amd_stencil_op(stencil >> 4, exact);
    out.FrontFace.StencilDepthFailOp = amd_stencil_op(stencil >> 8, exact);
    if ((depth >> 7) & 1) {  // BACKFACE_ENABLE
        out.BackFace.StencilFunc = amd_compare(depth >> 20);
        out.BackFace.StencilFailOp = amd_stencil_op(stencil >> 12, exact);
        out.BackFace.StencilPassOp = amd_stencil_op(stencil >> 16, exact);
        out.BackFace.StencilDepthFailOp = amd_stencil_op(stencil >> 20, exact);
    } else {
        out.BackFace = out.FrontFace;
    }
    if (out.StencilEnable && ((ref ^ ref_bf) & 0x00ffff00u)) exact = false;  // one read / write mask on the PC
    static std::atomic<unsigned> shown{0};
    if (shown.fetch_add(1, std::memory_order_relaxed) < 24 || (!exact && shown.load() < 64))
        std::fprintf(stderr, "[rt] d3d12_xs: library PSO depth-stencil from its state blob (kind %u): depth control "
                     "0x%08x stencil control 0x%08x refmask 0x%08x/0x%08x -> depth %d func %d write %d, stencil %d "
                     "func %d pass %d fail %d zfail %d masks %02x/%02x%s\n",
                     kind, depth, stencil, ref, ref_bf, int(out.DepthEnable), int(out.DepthFunc),
                     int(out.DepthWriteMask), int(out.StencilEnable), int(out.FrontFace.StencilFunc),
                     int(out.FrontFace.StencilPassOp), int(out.FrontFace.StencilFailOp),
                     int(out.FrontFace.StencilDepthFailOp), unsigned(out.StencilReadMask),
                     unsigned(out.StencilWriteMask), exact ? "" : " (not exact: an op or mask the PC lacks)");
    return true;
}

HRESULT proxy_create_library_graphics_pipeline(DeviceProxy* self, const std::uint64_t* desc, const IID* riid,
                                               void** out) {
    note_slot(57);
    if (out) *out = nullptr;
    if (!desc || !riid || !out) return E_INVALIDARG;
    struct Part {
        const std::uint8_t* p;
        std::uint64_t size;
    };
    const auto part = [&](int k) { return Part{reinterpret_cast<const std::uint8_t*>(desc[1 + 2 * k]), desc[2 + 2 * k]}; };
    const Part state = part(0), layout = part(1), ps = part(2), vs = part(4), ms = part(6);
    if (ms.p && ms.size) {
        // A mesh (+ pixel) library pipeline: made through a pipeline state stream (ID3D12Device2), with the same
        // assumed state as the vertex pipelines below (the state blob is not decoded yet).
        ID3D12Device2* device2 = nullptr;
        if (FAILED(self->real->QueryInterface(IID_PPV_ARGS(&device2))) || !device2) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr, "[rt] d3d12_xs: slot 57 mesh-shader library pipeline: no ID3D12Device2\n");
            return E_NOTIMPL;
        }
        struct alignas(void*) RootSub { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type; ID3D12RootSignature* value; };
        struct alignas(void*) CodeSub { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type; D3D12_SHADER_BYTECODE value; };
        struct alignas(void*) BlendSub { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type; D3D12_BLEND_DESC value; };
        struct alignas(void*) MaskSub { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type; UINT value; };
        struct alignas(void*) RasterSub { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type; D3D12_RASTERIZER_DESC value; };
        struct alignas(void*) DepthSub { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type; D3D12_DEPTH_STENCIL_DESC value; };
        struct alignas(void*) FormatsSub { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type; D3D12_RT_FORMAT_ARRAY value; };
        struct alignas(void*) SampleSub { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type; DXGI_SAMPLE_DESC value; };
        struct Stream {
            RootSub root{D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, nullptr};
            CodeSub mesh{D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, {}};
            CodeSub pixel{D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, {}};
            BlendSub blend{D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, {}};
            MaskSub mask{D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, UINT_MAX};
            RasterSub raster{D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, {}};
            DepthSub depth{D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, {}};
            FormatsSub formats{D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, {}};
            SampleSub samples{D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, {1, 0}};
        } s;
        s.root.value = reinterpret_cast<ID3D12RootSignature*>(desc[0]);
        s.mesh.value = {ms.p, static_cast<SIZE_T>(ms.size)};
        s.pixel.value = {ps.p, static_cast<SIZE_T>(ps.size)};
        auto& rt = s.blend.value.RenderTarget[0];
        rt.SrcBlend = rt.SrcBlendAlpha = D3D12_BLEND_ONE;
        rt.DestBlend = rt.DestBlendAlpha = D3D12_BLEND_ZERO;
        rt.BlendOp = rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        rt.LogicOp = D3D12_LOGIC_OP_NOOP;
        rt.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        library_blend(state.p, state.size, s.blend.value);
        s.raster.value.FillMode = D3D12_FILL_MODE_SOLID;
        s.raster.value.CullMode = D3D12_CULL_MODE_NONE;
        s.raster.value.DepthClipEnable = TRUE;
        s.depth.value.DepthEnable = FALSE;
        s.depth.value.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        library_depth_stencil(state.p, state.size, s.depth.value);
        const UINT mesh_targets = library_targets(state.p, state.size, ps.p, ps.size, s.blend.value.RenderTarget[0]);
        note_equal_pipeline_blend(state.p, state.size, s.depth.value, mesh_targets);
        s.formats.value.NumRenderTargets = mesh_targets;
        for (UINT i = 0; i < mesh_targets; ++i)
            s.formats.value.RTFormats[i] = DXGI_FORMAT_R8G8B8A8_UNORM;  // placeholders: the bound targets' at draw time
        const D3D12_PIPELINE_STATE_STREAM_DESC stream{sizeof s, &s};
        pl6::pso_formats_from_targets_hint = true;
        const HRESULT hr = device2->CreatePipelineState(&stream, *riid, out);
        pl6::pso_formats_from_targets_hint = false;
        device2->Release();
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 16 || FAILED(hr))
            std::fprintf(stderr, "[rt] d3d12_xs: slot 57 mesh library PSO (state %llu B, ps %llu B, ms %llu B) -> 0x%08lx\n",
                         static_cast<unsigned long long>(state.size), static_cast<unsigned long long>(ps.size),
                         static_cast<unsigned long long>(ms.size), static_cast<unsigned long>(hr));
        return hr;
    }
    // Input layout.
    std::vector<std::string> names;
    std::vector<D3D12_INPUT_ELEMENT_DESC> elements;
    if (layout.p && layout.size >= 0x50) {
        std::uint32_t count = 0;
        std::memcpy(&count, layout.p + 0x4c, 4);
        std::size_t o = 0x50;
        names.reserve(count);
        for (std::uint32_t i = 0; i < count && count <= 32; ++i) {
            std::uint32_t len = 0;
            if (o + 4 > layout.size) return E_INVALIDARG;
            std::memcpy(&len, layout.p + o, 4);
            o += 4;
            if (!len || o + len + 24 > layout.size) return E_INVALIDARG;
            names.emplace_back(reinterpret_cast<const char*>(layout.p + o), strnlen(reinterpret_cast<const char*>(layout.p + o), len));
            o += len;
            std::uint32_t f[6];
            std::memcpy(f, layout.p + o, 24);
            o += 24;
            D3D12_INPUT_ELEMENT_DESC e{};
            e.SemanticIndex = f[0];
            e.Format = static_cast<DXGI_FORMAT>(f[1]);
            e.InputSlot = f[2];
            e.AlignedByteOffset = f[3];
            e.InputSlotClass = static_cast<D3D12_INPUT_CLASSIFICATION>(f[4]);
            e.InstanceDataStepRate = f[5];
            elements.push_back(e);
        }
        for (std::size_t i = 0; i < elements.size(); ++i) elements[i].SemanticName = names[i].c_str();
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC g{};
    g.pRootSignature = reinterpret_cast<ID3D12RootSignature*>(desc[0]);
    g.VS = {vs.p, static_cast<SIZE_T>(vs.size)};
    g.PS = {ps.p, static_cast<SIZE_T>(ps.size)};
    g.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_ONE;
    g.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_ZERO;
    g.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
    g.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
    g.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ZERO;
    g.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
    g.BlendState.RenderTarget[0].LogicOp = D3D12_LOGIC_OP_NOOP;
    g.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    library_blend(state.p, state.size, g.BlendState);
    g.SampleMask = UINT_MAX;
    g.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    g.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    g.RasterizerState.DepthClipEnable = TRUE;
    g.DepthStencilState.DepthEnable = FALSE;
    g.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    library_depth_stencil(state.p, state.size, g.DepthStencilState);
    g.InputLayout = {elements.data(), static_cast<UINT>(elements.size())};
    g.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    g.NumRenderTargets = library_targets(state.p, state.size, ps.p, ps.size, g.BlendState.RenderTarget[0]);
    note_equal_pipeline_blend(state.p, state.size, g.DepthStencilState, g.NumRenderTargets);
    for (UINT i = 0; i < g.NumRenderTargets; ++i)
        g.RTVFormats[i] = DXGI_FORMAT_R8G8B8A8_UNORM;  // placeholders: the bound targets' at draw time
    g.SampleDesc = {1, 0};
    pl6::pso_formats_from_targets_hint = true;
    const HRESULT hr = self->real->CreateGraphicsPipelineState(&g, *riid, out);
    pl6::pso_formats_from_targets_hint = false;
    static std::atomic<unsigned> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 16 || FAILED(hr))
        std::fprintf(stderr, "[rt] d3d12_xs: slot 57 library PSO (state %llu B, %zu inputs, ps %llu B, vs %llu B) -> 0x%08lx\n",
                     static_cast<unsigned long long>(state.size), elements.size(),
                     static_cast<unsigned long long>(ps.size), static_cast<unsigned long long>(vs.size),
                     static_cast<unsigned long>(hr));
    return hr;
}

// Device slot 41: CreateCommandSignature (desc, root signature, riid, out), as on the PC. The retail renderer's init
// (RVA 0x2479430) makes five: DRAW (stride 16), DRAW_INDEXED (20), an argument of type 0x69 (stride 12), DISPATCH
// (12) and DISPATCH_MESH (12), and stops at the first failure. Type 0x69 is not a PC type.
// ASSUMPTION: type 0x69 is a console dispatch whose 12 argument bytes are a D3D12_DISPATCH_ARGUMENTS (its stride is
// exactly that); it is created as DISPATCH. Not measured against a command list that executes it.
constexpr UINT kXboxIndirectDispatch69 = 0x69;

HRESULT proxy_create_command_signature(DeviceProxy* self, const D3D12_COMMAND_SIGNATURE_DESC* desc,
                                       ID3D12RootSignature* root, const IID* riid, void** out) {
    note_slot(41);
    if (!desc || !riid) return E_INVALIDARG;
    std::vector<D3D12_INDIRECT_ARGUMENT_DESC> args;
    if (desc->pArgumentDescs && desc->NumArgumentDescs <= 64)
        args.assign(desc->pArgumentDescs, desc->pArgumentDescs + desc->NumArgumentDescs);
    std::string types;
    for (auto& arg : args) {
        if (!types.empty()) types += ",";
        types += std::to_string(static_cast<unsigned>(arg.Type));
        // The whole argument description (type + its 12-byte union), raw: a console type's extra fields.
        static_assert(sizeof(D3D12_INDIRECT_ARGUMENT_DESC) == 16);
        std::uint32_t w[4];
        std::memcpy(w, &arg, sizeof w);
        char raw[64];
        std::snprintf(raw, sizeof raw, " {%08x %08x %08x %08x}", w[0], w[1], w[2], w[3]);
        types += raw;
        if (static_cast<UINT>(arg.Type) == kXboxIndirectDispatch69) arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    }
    D3D12_COMMAND_SIGNATURE_DESC pc = *desc;
    pc.pArgumentDescs = args.empty() ? desc->pArgumentDescs : args.data();
    const HRESULT hr = self->real->CreateCommandSignature(&pc, root, *riid, out);
    if (SUCCEEDED(hr) && out && *out)
        for (const D3D12_INDIRECT_ARGUMENT_DESC& arg : std::vector<D3D12_INDIRECT_ARGUMENT_DESC>(
                 desc->pArgumentDescs, desc->pArgumentDescs + (desc->pArgumentDescs ? args.size() : 0)))
            if (static_cast<UINT>(arg.Type) == kXboxIndirectDispatch69) {
                // The interface pointer the title gets back, which ExecuteIndirect receives (command_list.h).
                std::lock_guard lock(pl6::console_signature_mutex);
                pl6::console_signature_types[*out] = kXboxIndirectDispatch69;
            }
    static std::atomic<unsigned> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 16 || FAILED(hr))
        std::fprintf(stderr, "[rt] d3d12_xs: slot 41 CreateCommandSignature: stride %u types [%s] -> 0x%08lx\n",
                     desc->ByteStride, types.c_str(), static_cast<unsigned long>(hr));
    return hr;
}

}  // namespace xs_impl
}  // namespace rt::d3d12_xs
