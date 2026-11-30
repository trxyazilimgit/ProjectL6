// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 15712-15970):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: image and sampler descriptors.
// Preceded by: d3d12/vk/pipeline_cache_shader.inc.
// The T# of a view: what the shader gets to know about it, in the structure the console's shaders read.
// False (with a log) for a view set 0 cannot show yet.
bool image_descriptor(const Resource& resource, const TextureView& view, pl6::gfx10::Image& out) {
    namespace g = pl6::gfx10;
    const D3D12_RESOURCE_DESC& desc = resource.desc();
    // Plane 1 of a depth-stencil texture is its stencil, viewed as X24_TYPELESS_G8_UINT (D24S8) or
    // X32_TYPELESS_G8X24_UINT (D32S8): eight unsigned bits in G, as D3D12 returns them. The T# is 8_UINT, the
    // format of the console's separate stencil surface, and bind_image views the stencil aspect for it.
    const bool stencil = view.plane == 1;
    if (view.plane > 1 || (stencil && !(resource.aspects() & VK_IMAGE_ASPECT_STENCIL_BIT))) {
        log_once("no such plane in this texture; plane", int(view.plane));
        return false;
    }
    // Each stencil view format belongs to its own DXGI family only, as in D3D12: the family is the texture's DXGI
    // format, not the Vulkan format behind it (a D24 texture may be D32_SFLOAT_S8_UINT underneath).
    const bool stencil_format_fits =
        (view.format == DXGI_FORMAT_X24_TYPELESS_G8_UINT &&
         (desc.Format == DXGI_FORMAT_R24G8_TYPELESS || desc.Format == DXGI_FORMAT_D24_UNORM_S8_UINT)) ||
        (view.format == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT &&
         (desc.Format == DXGI_FORMAT_R32G8X24_TYPELESS || desc.Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT)) ||
        // Xbox D16_UNORM_S8_UINT (118): its stencil plane view X16_TYPELESS_G8_UINT (120).
        (int(view.format) == 120 && int(desc.Format) == 118);
    if (stencil && !stencil_format_fits) {
        log_once("a stencil-plane view needs its texture family's stencil view format; format", int(view.format));
        return false;
    }
    const bool volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    const bool msaa = g::multisampled(view.type);
    const bool line = view.type == g::ImageType::image_1d;
    const auto dimension = line ? D3D12_RESOURCE_DIMENSION_TEXTURE1D :
                           view.type == g::ImageType::image_3d ? D3D12_RESOURCE_DIMENSION_TEXTURE3D :
                                                               D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    if (desc.Dimension != dimension || (line && view.layer_count != 1) || msaa != (desc.SampleDesc.Count > 1)) {
        log_once("view type incompatible with texture dimension or sample count; view type", int(view.type));
        return false;
    }
    if (msaa) {
        // The MS bindings expose typed colour SRVs. An MS view has one mip and can name an array slice range.
        const Format format = texture_storage_format(desc.Format, false);
        if (resource.aspects() != VK_IMAGE_ASPECT_COLOR_BIT || format.typeless ||
            (view.format != DXGI_FORMAT_UNKNOWN && view.format != desc.Format)) {
            log_once("multisample shader view requires a matching typed colour format:", int(desc.Format));
            return false;
        }
        // Four 3-bit selectors followed by D3D12's always-set bit.
        if ((view.mapping >> 12) != 1) {
            log_once("invalid multisample shader view component mapping:", int(view.mapping));
            return false;
        }
    }
    const VkFormat resource_format =
        resource.r9g9b9e5_as_r32_uint() ? VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 : resource.format();
    VkFormat named = resource_format;
    if (volume) {
        const bool compatible = vulkan_format(desc.Format, false).typeless
            ? desc.Format == DXGI_FORMAT_R8G8B8A8_TYPELESS &&
              (view.format == DXGI_FORMAT_R8G8B8A8_UNORM || view.format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)
            : view.format == DXGI_FORMAT_UNKNOWN || view.format == desc.Format;
        // PROJECTL6_R32_E5_VOLUME (default on, =0 turns it off): the same for volume textures. The view is a bit-exact
        // reinterpretation (E5B9G9R9 is in R32's 32-bit class, sampled-only usage on a mutable image made for it). Run
        // 211 lost the device with it after a 3.6 s lib_cs_03399 (CS_Accumulate) dispatch: that fault was the released-
        // texture use after free (PROJECTL6_TEXTURE_LINGER; its set-0 repair is real since 4095fe158). Run 225 refused
        // the 128x128x8 R32_UINT volume's E5 view ('unsupported volume SRV format ... 67'), so it sampled as null.
        static const bool e5_volume = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_R32_E5_VOLUME", v, sizeof v) && v[0] == '0');
        }();
        if (!compatible && !(e5_volume && view.format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP && resource.e5_views())) {
            log_once("unsupported volume SRV format for this resource:", int(view.format));
            return false;
        }
    }
    // Depth and depth-stencil textures can only be viewed through their own family's depth-plane SRV format (or
    // UNKNOWN on typed depth textures): in Vulkan a depth image's view format must equal the image's own depth
    // format (VUID-VkImageViewCreateInfo-image-01762 / 09594), so colour view formats such as R16_FLOAT on D16 or
    // R32_UINT on D32 must be rejected. Each view format belongs to its own DXGI family only, whatever format
    // backs the texture (a D24 texture may be D32_SFLOAT_S8_UINT underneath).
    const bool depth_plane = (resource.aspects() & VK_IMAGE_ASPECT_DEPTH_BIT) && !stencil;
    if (depth_plane) {
        const bool depth_format_fits =
            (desc.Format == DXGI_FORMAT_D16_UNORM &&
             (view.format == DXGI_FORMAT_UNKNOWN || view.format == DXGI_FORMAT_R16_UNORM)) ||
            (desc.Format == DXGI_FORMAT_R16_TYPELESS && view.format == DXGI_FORMAT_R16_UNORM) ||
            (desc.Format == DXGI_FORMAT_D32_FLOAT &&
             (view.format == DXGI_FORMAT_UNKNOWN || view.format == DXGI_FORMAT_R32_FLOAT)) ||
            (desc.Format == DXGI_FORMAT_R32_TYPELESS && view.format == DXGI_FORMAT_R32_FLOAT) ||
            (desc.Format == DXGI_FORMAT_D24_UNORM_S8_UINT &&
             (view.format == DXGI_FORMAT_UNKNOWN || view.format == DXGI_FORMAT_R24_UNORM_X8_TYPELESS)) ||
            (desc.Format == DXGI_FORMAT_R24G8_TYPELESS && view.format == DXGI_FORMAT_R24_UNORM_X8_TYPELESS) ||
            (desc.Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT &&
             (view.format == DXGI_FORMAT_UNKNOWN || view.format == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)) ||
            (desc.Format == DXGI_FORMAT_R32G8X24_TYPELESS && view.format == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS) ||
            // Xbox D16_UNORM_S8_UINT (118): its depth plane view R16_UNORM_X8_TYPELESS (119).
            (int(desc.Format) == 118 && (view.format == DXGI_FORMAT_UNKNOWN || int(view.format) == 119));
        if (!depth_format_fits) {
            log_once("incompatible depth shader-resource view format:", int(view.format));
            return false;
        }
    }
    if (view.format != DXGI_FORMAT_UNKNOWN && !stencil && !depth_plane) {
        if ((view.format == DXGI_FORMAT_A8_UNORM) != (desc.Format == DXGI_FORMAT_A8_UNORM)) {
            log_once("incompatible typed A8 view format:", int(view.format));
            return false;
        }
        // Only a castable-format list that names the view's format lets a view cross the two families, as WARP and
        // AMD's D3D12 driver accept (relaxed casting).
        if (alpha_unused(view.format) != alpha_unused(desc.Format) && !resource.lists_castable_format(view.format)) {
            log_once("view format from another typeless family (B8G8R8X8 and B8G8R8A8):", int(view.format));
            return false;
        }
        if ((view.format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP) != (desc.Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP) &&
            !(view.format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP && resource.e5_views())) {
            log_once("incompatible R9G9B9E5 view format:", int(view.format));
            return false;
        }
        named = texture_storage_format(view.format, false).format;
        if (g::is_depth_stencil_format(named)) {
            log_once("depth-stencil view format on a colour texture:", int(view.format));
            return false;
        }
    }
    // A 96-bit texture takes views of its own family only (and a four-channel texture none of it), and only the
    // TYPELESS one is cast between FLOAT, UINT and SINT. Its T# names the three-channel format: the swizzle below
    // then reads alpha as one, and bind_image views the RGBA32 image accordingly.
    const bool rgb96 = resource.rgb96();
    if (!stencil && !depth_plane) {
        const bool view_rgb96 = view.format != DXGI_FORMAT_UNKNOWN ? vulkan_format(view.format, false).rgb96 : rgb96;
        if (view_rgb96 != rgb96 ||
            (rgb96 && desc.Format != DXGI_FORMAT_R32G32B32_TYPELESS && named != resource.format())) {
            log_once("view format outside the texture's 96-bit family:", int(view.format));
            return false;
        }
        if (rgb96) named = rgb96_named_format(named);
    }
    if (named == VK_FORMAT_UNDEFINED || !resource.allows_view_format(named)) {
        log_once("view format not in the resource's castable list:", int(view.format));
        return false;
    }
    const std::uint32_t code = stencil ? g::stencil_format : g::format_from_vulkan(named);
    VkFormat view_format = VK_FORMAT_UNDEFINED;
    if (stencil) {
        view_format = resource.format();
    } else if (code && rgb96) {
        view_format = named;
    } else if (code) {
        view_format = g::vulkan_view_format(resource_format, code, resource.has_view_format_list());
        if (view_format == VK_FORMAT_UNDEFINED && resource.e5_views() && named == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32)
            view_format = named;  // PROJECTL6_R32_E5_VIEWS
    }
    if (view_format == VK_FORMAT_UNDEFINED) {
        log_once("view format not supported for this texture:", int(view.format));
        return false;
    }
    const UINT layers = volume ? 1 : desc.DepthOrArraySize;
    if (view.first_mip >= desc.MipLevels || view.first_layer >= layers) {
        log_once("view starts past the texture's mips or layers; first mip", int(view.first_mip));
        return false;
    }
    if (msaa && view.layer_count != UINT_MAX && view.layer_count > UINT(desc.DepthOrArraySize) - view.first_layer) {
        log_once("multisample shader view ends past the texture array; layers", int(view.layer_count));
        return false;
    }
    out = {};
    out.address = resource.image_address();
    out.format = code;
    out.type = view.type;
    out.width = std::uint32_t(desc.Width);
    out.height = desc.Height;
    out.depth = volume ? desc.DepthOrArraySize : 1;
    out.samples = desc.SampleDesc.Count;
    out.first_mip = view.first_mip;
    out.mip_count = std::min<UINT>(view.mip_count, desc.MipLevels - view.first_mip);
    out.first_layer = view.first_layer;
    out.layer_count = std::min<UINT>(view.layer_count, layers - view.first_layer);
    if (view.type == g::ImageType::cube) out.layer_count -= out.layer_count % 6;  // whole cubes
    out.resource_mips = desc.MipLevels;
    out.min_lod = view.min_lod;
    if (!out.mip_count || !out.layer_count) {
        log_once("view of no mips or no layers; type", int(view.type));
        return false;
    }
    // D3D12's component mapping picks, for each of R, G, B, A, a channel of the format or a constant; the T#
    // says the same about the hardware's channels, which the format places.
    // A stencil view's format has its eight bits in G and no R, B or A of its own (0, 0, 1 when read).
    // B8G8R8X8 has no alpha: a view in its family reads 1, and a B8G8R8A8 view of a B8G8R8X8 texture (through a
    // castable-format list) the stored byte. The view's format decides, as on WARP and AMD's D3D12 driver.
    // The T#'s format code is the same for both channel orders of a colour format (R8G8B8A8 and B8G8R8A8 are one
    // 8_8_8_8 code), and the image view keeps the image's format; a castable-format list may still ask for the other
    // order, so then the view's own format places the channels. Depth images keep their own format's channels.
    const bool other_order = view.format != DXGI_FORMAT_UNKNOWN && !stencil && !depth_plane && !rgb96 &&
                             named != view_format && !g::is_depth_stencil_format(view_format);
    g::Swizzle channels = g::format_swizzle(other_order ? named : view_format);
    if (stencil) channels = {g::select_zero, g::select_x, g::select_zero, g::select_one};
    else if (desc.Format == DXGI_FORMAT_A8_UNORM) channels = {g::select_zero, g::select_zero, g::select_zero, g::select_x};
    else if (alpha_unused(view.format != DXGI_FORMAT_UNKNOWN ? view.format : desc.Format)) channels[3] = g::select_one;
    for (UINT i = 0; i < 4; ++i) {
        const UINT from = D3D12_DECODE_SHADER_4_COMPONENT_MAPPING(i, view.mapping);
        if (msaa && from > D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_1) {
            log_once("invalid multisample shader view component selector:", from);
            return false;
        }
        out.swizzle[i] = from < 4 ? channels[from]
                                  : from == D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0 ? g::select_zero : g::select_one;
    }
    return true;
}

// The S# of a D3D12 sampler.
pl6::gfx10::Sampler sampler_descriptor(const D3D12_SAMPLER_DESC& desc, DeviceState* state = nullptr) {
    namespace g = pl6::gfx10;
    const auto address = [](D3D12_TEXTURE_ADDRESS_MODE mode) {
        switch (mode) {
        case D3D12_TEXTURE_ADDRESS_MODE_MIRROR: return g::AddressMode::mirror;
        case D3D12_TEXTURE_ADDRESS_MODE_CLAMP: return g::AddressMode::clamp_last_texel;
        case D3D12_TEXTURE_ADDRESS_MODE_BORDER: return g::AddressMode::clamp_border;
        case D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE: return g::AddressMode::mirror_once_last_texel;
        default: return g::AddressMode::wrap;
        }
    };
    const bool anisotropic = D3D12_DECODE_IS_ANISOTROPIC_FILTER(desc.Filter);
    const auto filter = [&](D3D12_FILTER_TYPE type) {
        if (anisotropic) return type == D3D12_FILTER_TYPE_LINEAR ? g::Filter::aniso_bilinear : g::Filter::aniso_point;
        return type == D3D12_FILTER_TYPE_LINEAR ? g::Filter::bilinear : g::Filter::point;
    };
    g::Sampler out{};
    out.address_u = address(desc.AddressU);
    out.address_v = address(desc.AddressV);
    out.address_w = address(desc.AddressW);
    out.mag_filter = filter(D3D12_DECODE_MAG_FILTER(desc.Filter));
    out.min_filter = filter(D3D12_DECODE_MIN_FILTER(desc.Filter));
    out.mip_filter = D3D12_DECODE_MIP_FILTER(desc.Filter) == D3D12_FILTER_TYPE_LINEAR ? g::MipFilter::linear
                                                                                    : g::MipFilter::point;
    out.max_anisotropy = anisotropic ? std::clamp<UINT>(desc.MaxAnisotropy, 1, 16) : 1;
    const D3D12_FILTER_REDUCTION_TYPE reduction = D3D12_DECODE_FILTER_REDUCTION(desc.Filter);
    // D3D12's comparison functions are 1 (NEVER) to 8 (ALWAYS); the S#'s are 0 to 7 in the same order.
    if (reduction == D3D12_FILTER_REDUCTION_TYPE_COMPARISON && desc.ComparisonFunc >= D3D12_COMPARISON_FUNC_NEVER)
        out.compare = g::CompareFunction(desc.ComparisonFunc - D3D12_COMPARISON_FUNC_NEVER);
    out.compare_never = reduction == D3D12_FILTER_REDUCTION_TYPE_COMPARISON &&
                        desc.ComparisonFunc == D3D12_COMPARISON_FUNC_NEVER;
    if (reduction == D3D12_FILTER_REDUCTION_TYPE_MINIMUM) out.filter_mode = g::FilterMode::minimum;
    if (reduction == D3D12_FILTER_REDUCTION_TYPE_MAXIMUM) out.filter_mode = g::FilterMode::maximum;
    out.min_lod = desc.MinLOD;
    out.max_lod = desc.MaxLOD;
    out.lod_bias = desc.MipLODBias;
    const FLOAT* border = desc.BorderColor;
    const bool black = border[0] == 0 && border[1] == 0 && border[2] == 0;
    if (black && border[3] == 0) {
        out.border_color = g::BorderColor::transparent_black;
    } else if (black && border[3] == 1) {
        out.border_color = g::BorderColor::opaque_black;
    } else if (border[0] == 1 && border[1] == 1 && border[2] == 1 && border[3] == 1) {
        out.border_color = g::BorderColor::opaque_white;
    } else {
        out.border_color = g::BorderColor::table;
        if (state) out.border_color_index = state->register_border_color(false, border);
    }
    return out;
}

