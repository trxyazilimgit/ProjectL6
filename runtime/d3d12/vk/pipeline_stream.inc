// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 12462-12785):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: pipeline keys, pipeline stream parsing.
// Preceded by: d3d12/vk/heap_rootsig.inc.
// A shader as the key sees it, without reading the whole program on every PSO: a DXBC container already carries a
// checksum of its contents (bytes 4..19), so that and the size stand for it. A container without one (all zero, as
// hand-built test containers have) or other bytecode is hashed with FNV-1a.
void key_shader(pl6::cached_pso::KeyBuilder& key, const char* stage, const D3D12_SHADER_BYTECODE& code) {
    const auto* bytes = static_cast<const std::uint8_t*>(code.pShaderBytecode);
    const std::size_t size = bytes ? code.BytecodeLength : 0;
    key.tag(stage).u32(std::uint32_t(size)).u32(std::uint32_t(std::uint64_t(size) >> 32));
    if (size >= 20 && std::memcmp(bytes, "DXBC", 4) == 0 &&
        std::any_of(bytes + 4, bytes + 20, [](std::uint8_t b) { return b != 0; })) {
        key.bytes(bytes + 4, 16);
        return;
    }
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (std::size_t i = 0; i < size; ++i) h = (h ^ bytes[i]) * 0x100000001b3ull;
    key.u32(std::uint32_t(h)).u32(std::uint32_t(h >> 32));
}

void key_root_signature(pl6::cached_pso::KeyBuilder& key, ID3D12RootSignature* signature);
void as_note_range(std::uint64_t va, std::uint64_t bytes);  // PROJECTL6_AS_DEVICE_LOCAL

// The parts of a compute description the PC runtime matches a cached PSO against (not Flags, measured).
pl6::cached_pso::Key pipeline_key(const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc) {
    pl6::cached_pso::KeyBuilder key;
    key.tag("compute");
    key_root_signature(key, desc.pRootSignature);
    key_shader(key, "cs", desc.CS);
    key.u32(desc.NodeMask);
    return pl6::sha256_hex(key.data());
}

pl6::cached_pso::Key pipeline_key(const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc) {
    pl6::cached_pso::KeyBuilder key;
    key.tag("graphics");
    key_root_signature(key, desc.pRootSignature);
    key_shader(key, "vs", desc.VS);
    key_shader(key, "ps", desc.PS);
    key_shader(key, "ds", desc.DS);
    key_shader(key, "hs", desc.HS);
    key_shader(key, "gs", desc.GS);
    const D3D12_STREAM_OUTPUT_DESC& so = desc.StreamOutput;
    key.u32(so.pSODeclaration ? so.NumEntries : 0);
    for (UINT i = 0; so.pSODeclaration && i < so.NumEntries; ++i) {
        const D3D12_SO_DECLARATION_ENTRY& e = so.pSODeclaration[i];
        key.u32(e.Stream).text(e.SemanticName).u32(e.SemanticIndex).u32(e.StartComponent).u32(e.ComponentCount);
        key.u32(e.OutputSlot);
    }
    key.u32(so.pBufferStrides ? so.NumStrides : 0);
    for (UINT i = 0; so.pBufferStrides && i < so.NumStrides; ++i) key.u32(so.pBufferStrides[i]);
    key.u32(so.RasterizedStream);
    const D3D12_BLEND_DESC& blend = desc.BlendState;
    key.u32(blend.AlphaToCoverageEnable).u32(blend.IndependentBlendEnable);
    for (const D3D12_RENDER_TARGET_BLEND_DESC& t : blend.RenderTarget)
        key.u32(t.BlendEnable).u32(t.LogicOpEnable).u32(t.SrcBlend).u32(t.DestBlend).u32(t.BlendOp).u32(t.SrcBlendAlpha)
            .u32(t.DestBlendAlpha).u32(t.BlendOpAlpha).u32(t.LogicOp).u32(t.RenderTargetWriteMask);
    key.u32(desc.SampleMask);
    const D3D12_RASTERIZER_DESC& r = desc.RasterizerState;
    std::uint32_t bias_clamp = 0, slope = 0;
    std::memcpy(&bias_clamp, &r.DepthBiasClamp, 4);
    std::memcpy(&slope, &r.SlopeScaledDepthBias, 4);
    key.u32(r.FillMode).u32(r.CullMode).u32(r.FrontCounterClockwise).u32(std::uint32_t(r.DepthBias)).u32(bias_clamp);
    key.u32(slope).u32(r.DepthClipEnable).u32(r.MultisampleEnable).u32(r.AntialiasedLineEnable);
    key.u32(r.ForcedSampleCount).u32(r.ConservativeRaster);
    const D3D12_DEPTH_STENCIL_DESC& d = desc.DepthStencilState;
    key.u32(d.DepthEnable).u32(d.DepthWriteMask).u32(d.DepthFunc).u32(d.StencilEnable).u32(d.StencilReadMask);
    key.u32(d.StencilWriteMask);
    for (const D3D12_DEPTH_STENCILOP_DESC& face : {d.FrontFace, d.BackFace})
        key.u32(face.StencilFailOp).u32(face.StencilDepthFailOp).u32(face.StencilPassOp).u32(face.StencilFunc);
    const D3D12_INPUT_LAYOUT_DESC& input = desc.InputLayout;
    key.u32(input.pInputElementDescs ? input.NumElements : 0);
    for (UINT i = 0; input.pInputElementDescs && i < input.NumElements; ++i) {
        const D3D12_INPUT_ELEMENT_DESC& e = input.pInputElementDescs[i];
        key.text(e.SemanticName).u32(e.SemanticIndex).u32(e.Format).u32(e.InputSlot).u32(e.AlignedByteOffset);
        key.u32(e.InputSlotClass).u32(e.InstanceDataStepRate);
    }
    key.u32(desc.IBStripCutValue).u32(desc.PrimitiveTopologyType).u32(desc.NumRenderTargets);
    for (const DXGI_FORMAT format : desc.RTVFormats) key.u32(format);
    key.u32(desc.DSVFormat).u32(desc.SampleDesc.Count).u32(desc.SampleDesc.Quality).u32(desc.NodeMask);
    return pl6::sha256_hex(key.data());
}

// CachedPSO as the PC runtime checks it before creating the PSO (d3d12/model/cached_pso.h has the measured answers).
HRESULT check_cached_pso(const pl6::cached_pso::Identity& identity, const pl6::cached_pso::Key& key,
                         const D3D12_CACHED_PIPELINE_STATE& cached) {
    if (!cached.pCachedBlob) return S_OK;
    if (!cached.CachedBlobSizeInBytes) return E_INVALIDARG;
    using pl6::cached_pso::Check;
    switch (pl6::cached_pso::check(identity, key,
                                       {static_cast<const std::uint8_t*>(cached.pCachedBlob), cached.CachedBlobSizeInBytes})) {
    case Check::accepted: return S_OK;
    case Check::other_adapter: return D3D12_ERROR_ADAPTER_NOT_FOUND;
    case Check::other_driver: return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
    default: return E_INVALIDARG;
    }
}

// The console's ID3D12PipelineState goes past the public interface, which ends at slot 8 (GetCachedBlob). The
// FidelityFX DLL calls slot 11 on every compute pipeline it creates (docs/d3d12_command_objects.md, "Pipeline slot 11
// sizes the compute scratch"). These three are declared here, ahead of Object's virtual destructor, so they are vtable
// slots 9, 10 and 11 under MSVC and GCC alike; declared in PipelineState itself they would come after the destructor,
// which takes one slot under MSVC and two under GCC. d3d12_fspx_compute_test calls slot 11 through the vtable.
class XboxPipelineStateStubs : public ID3D12PipelineStateStubs {
public:
    virtual HRESULT STDMETHODCALLTYPE xbox_slot9(UINT64, UINT64, UINT64) = 0;
    virtual HRESULT STDMETHODCALLTYPE xbox_slot10(UINT64, UINT64, UINT64) = 0;
    virtual HRESULT STDMETHODCALLTYPE xbox_slot11(UINT64, UINT64, void** out) = 0;
};

// A pipeline state. Compute only for now: the shader is found by the SHA-256 of its FSSM program in the
// translator's index, and the FSSM blob is copied into the arena as the shader's code base.
// A D3D12_PIPELINE_STATE_STREAM_DESC (ID3D12Device2::CreatePipelineState) as the descriptions the PSO creators take.
// The stream is a run of subobjects, each a D3D12_PIPELINE_STATE_SUBOBJECT_TYPE followed by its description at that
// description's alignment, each subobject starting at pointer alignment (the d3dx12.h layout, `alignas(void*)`). A
// subobject that is absent takes the runtime's default (the CD3DX12 defaults: depth test on with LESS, back-face
// culling, no blending, sample mask 0xFFFFFFFF, one sample). A type given twice, a truncated stream or an unknown
// type is E_INVALIDARG, as on the PC runtime; state this layer cannot honour yet is E_NOTIMPL with a log.
struct PipelineStream {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC graphics{};
    D3D12_COMPUTE_PIPELINE_STATE_DESC compute{};
    D3D12_SHADER_BYTECODE ms{};
    D3D12_SHADER_BYTECODE as{};
    bool has_cs = false;
    bool has_graphics_stage = false;  // VS, PS, DS, HS, GS, AS or MS
    bool depth_bounds = false;        // DEPTH_STENCIL1/2 with DepthBoundsTestEnable
};

// PROJECTL6_DEPTH_BOUNDS (default on; =0 drops the test as before): a stream PSO's depth-bounds test is built into
// the pipeline (depthBoundsTestEnable, the bounds as dynamic state from OMSetDepthBounds), when the device has
// the depthBounds feature.
static bool depth_bounds_on() {
    static const bool on = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_DEPTH_BOUNDS", v, sizeof v) && v[0] == '0');
    }();
    return on;
}

HRESULT parse_pipeline_stream(const D3D12_PIPELINE_STATE_STREAM_DESC& desc, PipelineStream& out) {
    if (!desc.pPipelineStateSubobjectStream || !desc.SizeInBytes) return E_INVALIDARG;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC& g = out.graphics;
    for (auto& target : g.BlendState.RenderTarget) {
        target.SrcBlend = target.SrcBlendAlpha = D3D12_BLEND_ONE;
        target.DestBlend = target.DestBlendAlpha = D3D12_BLEND_ZERO;
        target.BlendOp = target.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        target.LogicOp = D3D12_LOGIC_OP_NOOP;
        target.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    }
    g.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    g.RasterizerState.CullMode = D3D12_CULL_MODE_BACK;
    g.RasterizerState.DepthClipEnable = TRUE;
    g.DepthStencilState.DepthEnable = TRUE;
    g.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    g.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
    g.DepthStencilState.StencilReadMask = D3D12_DEFAULT_STENCIL_READ_MASK;
    g.DepthStencilState.StencilWriteMask = D3D12_DEFAULT_STENCIL_WRITE_MASK;
    g.DepthStencilState.FrontFace = g.DepthStencilState.BackFace = {
        D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_COMPARISON_FUNC_ALWAYS};
    g.SampleMask = UINT_MAX;
    g.SampleDesc = {1, 0};

    const auto* base = static_cast<const std::uint8_t*>(desc.pPipelineStateSubobjectStream);
    const std::size_t size = desc.SizeInBytes;
    const auto round_up = [](std::size_t v, std::size_t a) { return (v + a - 1) / a * a; };
    std::uint64_t seen = 0;
    std::size_t at = 0;
    while (at < size) {
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type;
        if (size - at < sizeof(type)) return E_INVALIDARG;
        std::memcpy(&type, base + at, sizeof(type));
        // The versioned depth-stencil and rasterizer subobjects describe the same state as their base type, so the
        // stream contract counts any two of one family as duplicates; the payload below still follows `type`.
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE family = type;
        if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1 ||
            type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2)
            family = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL;
        else if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1 ||
                 type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2)
            family = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER;
        if (unsigned(type) >= 64 || (seen >> unsigned(family) & 1)) return E_INVALIDARG;
        seen |= std::uint64_t(1) << unsigned(family);
        bool ok = true;
        const auto take = [&](auto& value) {
            using T = std::remove_reference_t<decltype(value)>;
            const std::size_t payload = round_up(at + sizeof(type), alignof(T));
            if (payload > size || size - payload < sizeof(T)) {
                ok = false;
                return;
            }
            std::memcpy(&value, base + payload, sizeof(T));
            at = round_up(payload + sizeof(T), sizeof(void*));
        };
        const auto stage = [&](D3D12_SHADER_BYTECODE& code) {
            take(code);
            out.has_graphics_stage = true;
        };
        switch (type) {
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE:
            take(g.pRootSignature);
            out.compute.pRootSignature = g.pRootSignature;
            break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS: stage(g.VS); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS: stage(g.PS); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS: stage(g.DS); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS: stage(g.HS); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS: stage(g.GS); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS: stage(out.as); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS: stage(out.ms); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS:
            take(out.compute.CS);
            out.has_cs = true;
            break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT: take(g.StreamOutput); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND: take(g.BlendState); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK: take(g.SampleMask); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER: take(g.RasterizerState); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL: take(g.DepthStencilState); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT: take(g.InputLayout); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE: take(g.IBStripCutValue); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY: take(g.PrimitiveTopologyType); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS: {
            D3D12_RT_FORMAT_ARRAY formats{};
            take(formats);
            if (formats.NumRenderTargets > D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT) return E_INVALIDARG;
            g.NumRenderTargets = formats.NumRenderTargets;
            std::copy(std::begin(formats.RTFormats), std::end(formats.RTFormats), std::begin(g.RTVFormats));
            break;
        }
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT: take(g.DSVFormat); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC: take(g.SampleDesc); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK:
            take(g.NodeMask);
            out.compute.NodeMask = g.NodeMask;
            break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO:
            take(g.CachedPSO);
            out.compute.CachedPSO = g.CachedPSO;
            break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS:
            take(g.Flags);
            out.compute.Flags = g.Flags;
            break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1: {
            D3D12_DEPTH_STENCIL_DESC1 d{};
            take(d);
            if (ok && d.DepthBoundsTestEnable && refuse_depth_bounds()) {
                log_once("depth-bounds tests are not supported yet; stream subobject", int(type));
                return E_NOTIMPL;
            }
            if (ok && d.DepthBoundsTestEnable && !depth_bounds_on())
                log_once("a PSO's depth-bounds test is dropped (the pipeline draws without it); stream subobject",
                         int(type));
            if (ok && d.DepthBoundsTestEnable) out.depth_bounds = true;
            g.DepthStencilState = {d.DepthEnable, d.DepthWriteMask, d.DepthFunc, d.StencilEnable, d.StencilReadMask,
                                   d.StencilWriteMask, d.FrontFace, d.BackFace};
            break;
        }
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2: {
            D3D12_DEPTH_STENCIL_DESC2 d{};
            take(d);
            if (!ok) break;
            if (d.DepthBoundsTestEnable && refuse_depth_bounds()) {
                log_once("depth-bounds tests are not supported yet; stream subobject", int(type));
                return E_NOTIMPL;
            }
            if (d.DepthBoundsTestEnable && !depth_bounds_on())
                log_once("a PSO's depth-bounds test is dropped (the pipeline draws without it); stream subobject",
                         int(type));
            if (d.DepthBoundsTestEnable) out.depth_bounds = true;
            // Separate front and back stencil masks are not modelled (one read and one write mask per PSO).
            if (d.StencilEnable && (d.FrontFace.StencilReadMask != d.BackFace.StencilReadMask ||
                                    d.FrontFace.StencilWriteMask != d.BackFace.StencilWriteMask)) {
                log_once("separate front and back stencil masks are not supported yet; stream subobject", int(type));
                return E_NOTIMPL;
            }
            const auto face = [](const D3D12_DEPTH_STENCILOP_DESC1& f) {
                return D3D12_DEPTH_STENCILOP_DESC{f.StencilFailOp, f.StencilDepthFailOp, f.StencilPassOp, f.StencilFunc};
            };
            g.DepthStencilState = {d.DepthEnable, d.DepthWriteMask, d.DepthFunc, d.StencilEnable,
                                   UINT8(d.FrontFace.StencilReadMask), UINT8(d.FrontFace.StencilWriteMask),
                                   face(d.FrontFace), face(d.BackFace)};
            break;
        }
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1:
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2: {
            // Their DepthBias is a float; the PSO path takes D3D12_RASTERIZER_DESC's integer one.
            FLOAT bias = 0;
            D3D12_RASTERIZER_DESC& r = g.RasterizerState;
            if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1) {
                D3D12_RASTERIZER_DESC1 d{};
                take(d);
                r = {d.FillMode, d.CullMode, d.FrontCounterClockwise, 0, d.DepthBiasClamp, d.SlopeScaledDepthBias,
                     d.DepthClipEnable, d.MultisampleEnable, d.AntialiasedLineEnable, d.ForcedSampleCount,
                     d.ConservativeRaster};
                bias = d.DepthBias;
            } else {
                D3D12_RASTERIZER_DESC2 d{};
                take(d);
                r = {d.FillMode, d.CullMode, d.FrontCounterClockwise, 0, d.DepthBiasClamp, d.SlopeScaledDepthBias,
                     d.DepthClipEnable, FALSE, FALSE, d.ForcedSampleCount, d.ConservativeRaster};
                bias = d.DepthBias;
            }
            r.DepthBias = INT(bias);
            if (ok && FLOAT(r.DepthBias) != bias) log_once("a fractional depth bias is truncated; bias x1000", int(bias * 1000));
            break;
        }
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING: {
            D3D12_VIEW_INSTANCING_DESC d{};
            take(d);
            if (ok && d.ViewInstanceCount) {
                log_once("view instancing is not supported yet; views", int(d.ViewInstanceCount));
                return E_NOTIMPL;
            }
            break;
        }
        default:
            log_once("unknown pipeline state stream subobject type:", int(type));
            return E_INVALIDARG;
        }
        if (!ok) return E_INVALIDARG;
    }
    if (out.has_cs && out.has_graphics_stage) return E_INVALIDARG;  // a compute stage with graphics stages
    if (!out.has_cs && !out.has_graphics_stage) return E_INVALIDARG;
    return S_OK;
}

