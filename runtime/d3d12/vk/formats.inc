// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 407-733):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: Format, vulkan_format and the DXGI format helpers, TextureCreateInfo; the rest is its own translation unit formats.cpp since phase 2a.
// Preceded by: d3d12/vk/pipeline_cache.inc.

// The VkImage a texture description becomes, with its mip count already resolved (MipLevels != 0). Shared by
// texture creation and GetResourceAllocationInfo, so the sizes reported are the sizes later allocated.
// Keeps the optional VkImageFormatListCreateInfo alongside VkImageCreateInfo so info.pNext stays valid.
// attachment_usable: the GPU can render to `format`. A UAV texture then also gets COLOR_ATTACHMENT usage, because
// ClearUnorderedAccessView* with rectangles clears through an attachment (vkCmdClearAttachments).
struct TextureCreateInfo {
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    VkImageFormatListCreateInfo format_list{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    std::array<VkFormat, 2> view_formats{};
    bool e5_views = false;  // PROJECTL6_R32_E5_VIEWS: an R32 texture its R9G9B9E5_SHAREDEXP shader views read as E5B9G9R9

    TextureCreateInfo(const D3D12_RESOURCE_DESC& desc, const Format& format, bool attachment_usable) {
        const bool volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        const bool one_d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        info.flags = format.typeless ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
        if (volume && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET))
            info.flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
        info.imageType = volume ? VK_IMAGE_TYPE_3D : one_d ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D;
        info.format = format.format;
        info.extent = {std::uint32_t(desc.Width), one_d ? 1u : desc.Height,
                       volume ? UINT(desc.DepthOrArraySize) : 1u};
        info.mipLevels = desc.MipLevels;
        info.arrayLayers = volume ? 1 : desc.DepthOrArraySize;
        info.samples = VkSampleCountFlagBits(std::max(1u, desc.SampleDesc.Count));
        info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) info.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) info.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        // No B8G8R8X8 view is ever a UAV, so its typeless family needs no storage usage (not every GPU has it for BGRA8).
        if ((desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) && !alpha_unused(desc.Format)) {
            info.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
            if (!volume && info.samples == VK_SAMPLE_COUNT_1_BIT && attachment_usable)
                info.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        }
        if (!(desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)) info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        if (format.r9g9b9e5_as_r32_uint) {
            // R32_UINT owns storage and attachment usages; E5B9G9R9 views restrict usage to SAMPLED_BIT.
            info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            view_formats = {VK_FORMAT_R32_UINT, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32};
            format_list.viewFormatCount = 2;
            format_list.pViewFormats = view_formats.data();
            info.pNext = &format_list;
        }
        // PROJECTL6_R32_E5_VIEWS (default on again; =0 off. Off since runs 211/212, which lost the device in a 3+ s lib_cs_03399
        // CS_Accumulate dispatch: that fault was the released-texture use after free PROJECTL6_TEXTURE_LINGER covers): the title writes packed RGB9E5 texels through an R32_UINT UAV and
        // reads them through an R9G9B9E5_SHAREDEXP shader view of the same texture (run 209: the 640x360 R32_UINT
        // lighting targets at s8+0xfc0 / +0x720 of the tiled deferred lighting; "incompatible R9G9B9E5 view format:
        // 67" left both T#s null). Vulkan allows that view (E5B9G9R9 is in the 32-bit class) on a mutable image;
        // its usage is limited to sampling (EXTENDED_USAGE, the view restricts itself in bind_image).
        static const bool e5_on = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_R32_E5_VIEWS", v, sizeof v) && v[0] == '0');
        }();
        if (e5_on && !format.r9g9b9e5_as_r32_uint && info.samples == VK_SAMPLE_COUNT_1_BIT &&
            (info.usage & VK_IMAGE_USAGE_SAMPLED_BIT) &&
            (desc.Format == DXGI_FORMAT_R32_UINT || desc.Format == DXGI_FORMAT_R32_TYPELESS) &&
            (format.format == VK_FORMAT_R32_UINT || format.format == VK_FORMAT_R32_SINT ||
             format.format == VK_FORMAT_R32_SFLOAT)) {
            e5_views = true;
            info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            if (!format.typeless) {  // a typeless one keeps every 32-bit view (no list)
                view_formats = {format.format, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32};
                format_list.viewFormatCount = 2;
                format_list.pViewFormats = view_formats.data();
                format_list.pNext = info.pNext;
                info.pNext = &format_list;
            }
        }
    }

    TextureCreateInfo(const TextureCreateInfo&) = delete;
    TextureCreateInfo& operator=(const TextureCreateInfo&) = delete;
};

