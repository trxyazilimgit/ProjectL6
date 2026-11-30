// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 16877-18465):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: timeout facts, OwnedRuntime, class Device: its head and creation members.
// Preceded by: d3d12/vk/upscale.inc.
static void pl6_log_timeout_facts(const VulkanDeviceInfo& info, const LUID& luid) {
    static std::once_flag once;
    std::call_once(once, [&] {
        HKEY key = nullptr;
        const auto reg = [&](const char* name, const char* fallback) -> std::string {
            DWORD value = 0, size = sizeof value, type = 0;
            if (key && RegQueryValueExA(key, name, nullptr, &type, reinterpret_cast<LPBYTE>(&value), &size) ==
                           ERROR_SUCCESS && type == REG_DWORD)
                return std::to_string(value);
            return std::string("default(") + fallback + ")";
        };
        if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, "System\\CurrentControlSet\\Control\\GraphicsDrivers", 0, KEY_READ,
                          &key) != ERROR_SUCCESS)
            key = nullptr;
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_TDR: TdrDelay %s | TdrDdiDelay %s | TdrLevel %s | TdrLimitCount %s | "
                     "TdrLimitTime %s (HKLM\\System\\CurrentControlSet\\Control\\GraphicsDrivers, read only)\n",
                     reg("TdrDelay", "2 s").c_str(), reg("TdrDdiDelay", "5 s").c_str(), reg("TdrLevel", "3").c_str(),
                     reg("TdrLimitCount", "5").c_str(), reg("TdrLimitTime", "60 s").c_str());
        if (key) RegCloseKey(key);

        static const char* const kGraphics[] = {"DMA buffer", "primitive", "triangle", "pixel", "instruction"};
        static const char* const kCompute[] = {"DMA buffer", "dispatch", "thread group", "thread", "instruction"};
        char system[MAX_PATH] = {};
        const std::string dxgi_path =
            GetSystemDirectoryA(system, MAX_PATH) ? std::string(system) + "\\dxgi.dll" : std::string("dxgi.dll");
        bool said = false;
        if (HMODULE dxgi = LoadLibraryA(dxgi_path.c_str())) {  // stays loaded: the title's DXGI use may share it
            using CreateFn = HRESULT(WINAPI*)(REFIID, void**);
            const auto create = reinterpret_cast<CreateFn>(GetProcAddress(dxgi, "CreateDXGIFactory1"));
            IDXGIFactory4* factory = nullptr;
            if (create && SUCCEEDED(create(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))) && factory) {
                IDXGIAdapter2* adapter = nullptr;
                if ((luid.LowPart || luid.HighPart) &&
                    SUCCEEDED(factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter2),
                                                         reinterpret_cast<void**>(&adapter))) &&
                    adapter) {
                    DXGI_ADAPTER_DESC2 desc{};
                    if (SUCCEEDED(adapter->GetDesc2(&desc))) {
                        const unsigned g = unsigned(desc.GraphicsPreemptionGranularity);
                        const unsigned c = unsigned(desc.ComputePreemptionGranularity);
                        char name[128] = {};
                        WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, name, int(sizeof name) - 1, nullptr,
                                            nullptr);
                        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_PREEMPTION: %s | graphics %s (%u) | compute %s (%u)\n",
                                     name, g < 5 ? kGraphics[g] : "?", g, c < 5 ? kCompute[c] : "?", c);
                        said = true;
                    }
                    adapter->Release();
                }
                factory->Release();
            }
        }
        if (!said)
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_PREEMPTION: not known (no host DXGI adapter for the Vulkan LUID)\n");

        const auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            info.get_instance_proc ? info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties2") : nullptr);
        if (!properties2 || !info.physical) return;
        VkPhysicalDeviceMeshShaderPropertiesEXT mesh{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
        VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                                                   info.mesh_shader ? static_cast<void*>(&mesh) : nullptr};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &subgroup};
        properties2(info.physical, &properties);
        if (!info.mesh_shader) {
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_MESH_PROPS: no VK_EXT_mesh_shader | subgroupSize %u\n",
                         subgroup.subgroupSize);
            return;
        }
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_MESH_PROPS: maxPreferredMeshWorkGroupInvocations %u | "
                     "maxMeshWorkGroupInvocations %u | maxMeshSharedMemorySize %u | maxMeshOutputVertices %u | "
                     "maxMeshOutputPrimitives %u | maxMeshOutputMemorySize %u | prefersLocalInvocationVertexOutput %u | "
                     "prefersLocalInvocationPrimitiveOutput %u | prefersCompactVertexOutput %u | "
                     "prefersCompactPrimitiveOutput %u | subgroupSize %u\n",
                     mesh.maxPreferredMeshWorkGroupInvocations, mesh.maxMeshWorkGroupInvocations,
                     mesh.maxMeshSharedMemorySize, mesh.maxMeshOutputVertices, mesh.maxMeshOutputPrimitives,
                     mesh.maxMeshOutputMemorySize, unsigned(mesh.prefersLocalInvocationVertexOutput),
                     unsigned(mesh.prefersLocalInvocationPrimitiveOutput), unsigned(mesh.prefersCompactVertexOutput),
                     unsigned(mesh.prefersCompactPrimitiveOutput), subgroup.subgroupSize);
    });
}

// The Vulkan objects create_vulkan_device_standalone made, destroyed with the device.
struct OwnedRuntime {
    PFN_vkDestroyDevice destroy_device = nullptr;
    PFN_vkDestroyInstance destroy_instance = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    VkInstance instance = VK_NULL_HANDLE;
};

class Device final
    : public Object<Device, ID3D12Device11Stubs, ID3D12Object, ID3D12Device, ID3D12Device1, ID3D12Device2,
                    ID3D12Device3, ID3D12Device4, ID3D12Device5, ID3D12Device6, ID3D12Device7, ID3D12Device8,
                    ID3D12Device9, ID3D12Device10, ID3D12Device11> {
public:
    // {c58e1d27-3a96-4b4f-9e72-6d0a8b5f3c61}
    static constexpr GUID kTag{0xc58e1d27, 0x3a96, 0x4b4f, {0x9e, 0x72, 0x6d, 0x0a, 0x8b, 0x5f, 0x3c, 0x61}};

    explicit Device(const VulkanDeviceInfo& info) {
        // Every Vulkan device serves Xbox device slot 133, whichever entry made it: create_vulkan_device and the
        // standalone device projectl6rt --run uses both come through here (found in review: registering only in
        // create_vulkan_device left the retail path without it).
        rt::d3d12_xs::set_placed_at_va_handler(&create_buffer_at_host_address);
        state_.info = info;
        library_preload_ = std::thread([this] { state_.library(); });
        // Diagnostic: PROJECTL6_EXIT_AFTER=<seconds> ends the run from inside once the GPU is idle. A run killed from
        // outside while work is in flight can leave the process stuck in the driver (no handles, one thread, its
        // memory held until reboot); here no submission can start after the wait, as submit_mutex stays held.
        if (char v[16] = {}; pl6_env::GetA("PROJECTL6_EXIT_AFTER", v, sizeof v) && std::atoi(v) > 0) {
            const int seconds = std::atoi(v);
            std::thread([this, seconds] {
                Sleep(static_cast<DWORD>(seconds) * 1000);
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_EXIT_AFTER=%d: waiting for the GPU, then exiting\n", seconds);
                std::fflush(stderr);
                std::thread([] {  // a hung queue never goes idle: end the run anyway
                    Sleep(15000);
                    TerminateProcess(GetCurrentProcess(), 1);
                }).detach();
                if (state_.context) {
                    state_.context->submit_mutex().lock();  // never unlocked: the process ends below
                    state_.context->vk.vkDeviceWaitIdle(state_.info.device);
                }
                std::fflush(nullptr);
                TerminateProcess(GetCurrentProcess(), 0);
            }).detach();
        }
        queue_users_.resize(info.command_queues.size(), 0);
        compute_users_.resize(info.compute_queues.size(), 0);
        copy_users_.resize(info.copy_queues.size(), 0);
        for (std::uint32_t f : {info.queue_family, info.compute_family, info.copy_family})
            if (f != UINT32_MAX && std::find(state_.families.begin(), state_.families.end(), f) == state_.families.end())
                state_.families.push_back(f);
        const auto get_device = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
            info.get_instance_proc(info.instance, "vkGetDeviceProcAddr"));
        state_.format_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(
            info.get_instance_proc(info.instance, "vkGetPhysicalDeviceFormatProperties"));
        state_.image_format_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties>(
            info.get_instance_proc(info.instance, "vkGetPhysicalDeviceImageFormatProperties"));
        state_.image_format_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
            info.get_instance_proc(info.instance, "vkGetPhysicalDeviceImageFormatProperties2"));
        if (!state_.image_format_properties2) {
            state_.image_format_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
                info.get_instance_proc(info.instance, "vkGetPhysicalDeviceImageFormatProperties2KHR"));
        }
        const auto memory_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            info.get_instance_proc(info.instance, "vkGetPhysicalDeviceMemoryProperties"));
        const auto device_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
            info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties"));
        const auto queue_families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            info.get_instance_proc(info.instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
        if (!get_device || !state_.format_properties || !state_.image_format_properties || !memory_properties ||
            !device_properties || !queue_families)
            return;
        state_.r9g9b9e5_uav_emulated = state_.probe_r9g9b9e5_uav_emulation();
        memory_properties(info.physical, &state_.memory);
        pl6::driver_calls::set_memory_properties(state_.memory);
        {
            // VK_EXT_memory_budget: only queried (vkGetPhysicalDeviceMemoryProperties2), so the physical device's
            // support is enough, as for dxgi's QueryVideoMemoryInfo.
            const auto enumerate = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
                info.get_instance_proc(info.instance, "vkEnumerateDeviceExtensionProperties"));
            state_.memory_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
                info.get_instance_proc(info.instance, "vkGetPhysicalDeviceMemoryProperties2"));
            std::uint32_t count = 0;
            if (enumerate && state_.memory_properties2 &&
                enumerate(info.physical, nullptr, &count, nullptr) == VK_SUCCESS && count) {
                std::vector<VkExtensionProperties> extensions(count);
                if (enumerate(info.physical, nullptr, &count, extensions.data()) == VK_SUCCESS)
                    for (std::uint32_t i = 0; i < count; ++i)
                        if (std::strcmp(extensions[i].extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0)
                            state_.memory_budget = true;
            }
            if (state_.memory_budget)
                pl6::driver_calls::set_budget_query(state_.memory_properties2, info.physical);
            char text[16] = {};
            size_t length = 0;
            if (pl6_env::getenv_s(&length, text, "PROJECTL6_VRAM_RESERVE_MB") == 0 && length > 1)
                state_.vram_reserve = VkDeviceSize(std::strtoull(text, nullptr, 10)) << 20;
            // PROJECTL6_VRAM_BUDGET=0: no steering; VRAM is filled until the driver refuses, as before.
            if (pl6_env::getenv_s(&length, text, "PROJECTL6_VRAM_BUDGET") == 0 && length > 1 && text[0] == '0')
                state_.memory_budget = false;
            std::fprintf(stderr, "[rt] d3d12: VK_EXT_memory_budget %s; %llu MiB of VRAM kept free for the runtime\n",
                         state_.memory_budget ? "on" : "unavailable",
                         static_cast<unsigned long long>(state_.vram_reserve >> 20));
        }
        {
            char text[4] = {};
            size_t length = 0;
            const bool sysmem = pl6_env::getenv_s(&length, text, "PROJECTL6_UPLOAD_SYSMEM") == 0 && length > 1 && text[0] != '0';
            state_.upload_in_vram = pl6::resizable_bar(state_.memory) && !sysmem;
            std::fprintf(stderr, "[rt] d3d12: upload heaps in %s\n",
                         state_.upload_in_vram ? "VRAM (DEVICE_LOCAL | HOST_VISIBLE, Resizable BAR)"
                         : sysmem             ? "system memory (PROJECTL6_UPLOAD_SYSMEM)"
                                              : "system memory (no Resizable BAR)");
        }
        for (const char* name : {"vkGetDeviceImageMemoryRequirements", "vkGetDeviceImageMemoryRequirementsKHR"})
            if (!state_.image_requirements)
                state_.image_requirements =
                    reinterpret_cast<PFN_vkGetDeviceImageMemoryRequirements>(get_device(info.device, name));

        if (info.physical && info.get_instance_proc) {
            const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties"));
            if (get_props) {
                VkPhysicalDeviceProperties props{};
                get_props(info.physical, &props);
                state_.pso_identity.vendor = props.vendorID;
                state_.pso_identity.device = props.deviceID;
                state_.pso_identity.driver = props.driverVersion;
                std::memcpy(state_.pso_identity.cache_uuid, props.pipelineCacheUUID, VK_UUID_SIZE);
                if (state_.info.max_push_constants_size == 0) {
                    state_.info.max_push_constants_size = props.limits.maxPushConstantsSize;
                    state_.info.push_constants_need_fallback = (state_.info.max_push_constants_size < 144);
                }
                // The counts D3D12 offers with no outputs are the target-independent-rasterization ones: 1, 4, 8
                // and 16 (ForcedSampleCount is 0, 1, 4, 8 or 16; DirectX-Specs VulkanOn12.md "Sample-frequency MSAA
                // with no render targets bound": a driver reports at least 0b11101). 2x is not one of them, though
                // framebufferNoAttachmentsSampleCounts has it on every GPU here; reporting it would offer a count the
                // PC runtime refuses (its hosts report 0x1d).
                constexpr VkSampleCountFlags kD3D12SampleCounts =
                    VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT | VK_SAMPLE_COUNT_8_BIT | VK_SAMPLE_COUNT_16_BIT;
                state_.no_output_sample_counts =
                    static_cast<UINT>(props.limits.framebufferNoAttachmentsSampleCounts & kD3D12SampleCounts);
            }
            if (const auto get_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
                    info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties2"))) {
                VkPhysicalDeviceDepthStencilResolveProperties resolve{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES};
                VkPhysicalDeviceConservativeRasterizationPropertiesEXT conservative{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT};
                if (info.conservative_rasterization) resolve.pNext = &conservative;
                VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &resolve};
                get_props2(info.physical, &props);
                state_.conservative_raster_tier = D3D12_CONSERVATIVE_RASTERIZATION_TIER(pl6::conservative_raster::tier(
                    info.conservative_rasterization, props.properties.limits.subPixelPrecisionBits,
                    conservative.primitiveOverestimationSize, conservative.degenerateTrianglesRasterized == VK_TRUE,
                    conservative.fullyCoveredFragmentShaderInputVariable == VK_TRUE, info.inner_coverage_abi));
                state_.conservative_post_depth_coverage = conservative.conservativeRasterizationPostDepthCoverage == VK_TRUE;
                state_.depth_resolve_modes = resolve.supportedDepthResolveModes;
                state_.stencil_resolve_modes = resolve.supportedStencilResolveModes;
                const pl6::ArenaLimits limits = pl6::query_arena_limits(get_props2, info.physical);
                if (!state_.info.max_buffer_size) state_.info.max_buffer_size = limits.max_buffer_size;
                if (!state_.info.max_memory_allocation_size)
                    state_.info.max_memory_allocation_size = limits.max_allocation_size;
            }
        }

        // The driver's one compression dictionary must come from the cache files, before the first pipeline of the
        // process is compiled (the context's own pipelines, the pool sizer below): prime_pipeline_dictionary.
        if (state_.pso_identity.vendor == 0x10DE)
            state_.dictionary_primer_handle = prime_pipeline_dictionary(
                reinterpret_cast<PFN_vkCreatePipelineCache>(get_device(info.device, "vkCreatePipelineCache")),
                info.device, state_.pso_identity, state_.dictionary_id);
        state_.context = std::make_unique<pl6::VulkanContext>(get_device, info.device,
                                                                  info.separate_depth_stencil_layouts,
                                                                  info.conditional_rendering, info.ray_tracing,
                                                                  info.xdxr_acceleration_structures &&
                                                                      info.buffer_device_address);
        if (info.physical && state_.format_properties) {
            state_.context->set_color_attachment_format(
                [physical = info.physical, get_props = state_.format_properties](VkFormat format) {
                    VkFormatProperties properties{};
                    get_props(physical, format, &properties);
                    return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0;
                });
        }
        if (info.buffer_device_address && state_.context->loaded() && !create_arena())
            std::fprintf(stderr, "[rt] d3d12: the GPU address arena could not be created\n");
        // NVIDIA: one local memory pool for the run, before any work (local_memory_pool.h). PROJECTL6_LOCAL_POOL_KB:
        // KiB per thread (default 9, above the worst journal pipeline's 8.4); 0 leaves the driver growing it.
        if (info.buffer_device_address && state_.pso_identity.vendor == 0x10DE) {
            const char* env = pl6_env::getenv("PROJECTL6_LOCAL_POOL_KB");
            const unsigned long kb = env && *env ? std::strtoul(env, nullptr, 10) : 9;
            if (kb) {
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = state_.context->presize_local_memory(std::uint32_t(kb * 1024));
                std::fprintf(stderr, "[rt] d3d12: local memory pool sized for %lu KiB per thread (%s, %.0f ms; "
                             "PROJECTL6_LOCAL_POOL_KB, about %lu MiB on 36864 resident threads)\n", kb,
                             ok ? "ok" : "FAILED", std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0).count(), kb * 36864 / 1024);
            }
        }
        if (info.conditional_rendering) {
            const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties"));
            const auto families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
                info.get_instance_proc(info.instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
            if (properties && families) {
                VkPhysicalDeviceProperties limits{};
                properties(info.physical, &limits);
                std::uint32_t count = 0;
                families(info.physical, &count, nullptr);
                std::vector<VkQueueFamilyProperties> queues(count);
                families(info.physical, &count, queues.data());
                if (info.copy_family < count && !(queues[info.copy_family].queueFlags & VK_QUEUE_COMPUTE_BIT))
                    state_.context->set_transfer_only_family(info.copy_family);
                if (info.queue_family < count && (queues[info.queue_family].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                    state_.context->configure_predication(get_device, state_.memory, limits.limits.maxStorageBufferRange, info.queue_family);
                    if (info.storage_buffer_8bit) state_.context->configure_predicated_copy(get_device, limits.limits);
                }
            }
        }
        if (info.host_image_copy) load_host_image_copy(get_device);
        if (info.host_pointer_alignment)
            state_.get_host_pointer_properties = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
                get_device(info.device, "vkGetMemoryHostPointerPropertiesEXT"));
        // PROJECTL6_UPSCALE_STANDIN / PROJECTL6_FFX_TRACE (ffx_hook.h): the title's ffxDispatch asks the device first.
        if (rt::ffx_hook::enabled()) {
            // PROJECTL6_DLSS needs the stand-in's pass too (its pack and its fallback).
            if (rt::ffx_hook::env_on("PROJECTL6_UPSCALE_STANDIN") || rt::ffx_hook::env_on("PROJECTL6_DLSS"))
                state_.context->enable_upscale_blit(get_device);
            if (rt::ffx_hook::env_on("PROJECTL6_DLSS"))
                g_dlss_ready.store(state_.context->enable_dlss(get_device, info.instance, info.physical,
                                                               info.get_instance_proc,
                                                               [this](const VkMemoryRequirements& requirements) {
                                                                   return state_.allocate(requirements, 0,
                                                                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                                                               }),
                                   std::memory_order_release);
            rt::ffx_hook::dispatch_hook.store(&ffx_dispatch_hook, std::memory_order_release);
            std::fprintf(stderr, "[rt] ffx: hook on (stand-in %s); the loader's ffxDispatch is %s\n",
                         rt::ffx_hook::env_on("PROJECTL6_UPSCALE_STANDIN") ? "on" : "off",
                         rt::ffx_hook::original_dispatch ? "wrapped" : "not imported (yet)");
        }
        // Depth <-> colour copies are staged through scratch buffers (vulkan_scratch.h), on every GPU.
        state_.context->enable_copy_scratch(get_device, [this](const VkMemoryRequirements& requirements) {
            return state_.allocate(requirements, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        });
        if (info.buffer_device_address && info.physical && info.get_instance_proc) {
            if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                    info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties"))) {
                VkPhysicalDeviceProperties props{};
                get_props(info.physical, &props);
                state_.context->configure_counted_dispatch(get_device, state_.memory, props.limits);
            }
        }
        // The copies of a D24 texture stored as D32 convert on the GPU (vulkan_depth24.h), and so do the copies of
        // a 96-bit texture, which every GPU stores as RGBA32 (D3D-62): the converter is there whether or not the
        // GPU has a native D24_UNORM_S8_UINT. It costs nothing until a copy needs it (its pipeline is made on the
        // first job, and a queue takes the tracker lock for it only when a list has such a copy).
        {
            std::uint64_t max_storage_range = 1u << 27;  // the least Vulkan allows, if the limit cannot be read
            if (info.physical && info.get_instance_proc) {
                if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                        info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties"))) {
                    VkPhysicalDeviceProperties props{};
                    get_props(info.physical, &props);
                    max_storage_range = props.limits.maxStorageBufferRange;
                }
            }
            state_.context->enable_depth24(get_device, [this](const VkMemoryRequirements& requirements) {
                return state_.allocate(requirements, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            }, max_storage_range);
        }
        if (info.bindless && state_.context->loaded() && !create_bindless(get_device))
            std::fprintf(stderr, "[rt] d3d12: the bindless set 0 could not be created\n");
        query_luid_and_clock(get_device);
        // Timestamps: what the one VkQueue every D3D12 queue submits to can write.
        VkPhysicalDeviceProperties properties{};
        device_properties(info.physical, &properties);
        state_.max_sampler_lod_bias = properties.limits.maxSamplerLodBias;
        std::uint32_t family_count = 0;
        queue_families(info.physical, &family_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(family_count);
        queue_families(info.physical, &family_count, families.data());
        if (info.queue_family < family_count) {
            const auto& family = families[info.queue_family];
            if (family.timestampValidBits)
                state_.context->set_timestamp_period(properties.limits.timestampPeriod);
            // MoltenVK (1.4.2 and 1.4.3 measured) resolves a timestamp before the write that precedes it lands, unless
            // something orders the two (docs/d3d12_vulkan.md section 4.6).
            const auto get_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
                info.get_instance_proc ? info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties2")
                                       : nullptr);
            if (family.timestampValidBits && get_props2) {
                VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
                VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
                get_props2(info.physical, &props);
                if (driver.driverID == VK_DRIVER_ID_MOLTENVK) {
                    state_.context->set_order_timestamp_copies(true);
                    log_once("timestamp resolves wait for the timestamps before them (MoltenVK); driver",
                             int(driver.driverID));
                }
            }
            if (family.queueFlags & VK_QUEUE_COMPUTE_BIT)
                state_.context->set_occlusion_resolve_memory(state_.memory);
        }
        // PROJECTL6_GPU_TIMES (gpu_times.h): the query entry points and which queue families can write timestamps.
        pl6::gpu_times::init(info.device, get_device, properties.limits.timestampPeriod, families.data(),
                                 family_count);
        pl6_log_timeout_facts(info, state_.luid);  // PROJECTL6_TDR, PROJECTL6_PREEMPTION, PROJECTL6_MESH_PROPS (once)

        if (info.debug_utils) {
            pl6::DebugLabelFunctions labels;
            const auto load = [&](auto& f, const char* name) {
                f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(info.get_instance_proc(info.instance, name));
            };
            load(labels.cmd_insert, "vkCmdInsertDebugUtilsLabelEXT");
            load(labels.cmd_begin, "vkCmdBeginDebugUtilsLabelEXT");
            load(labels.cmd_end, "vkCmdEndDebugUtilsLabelEXT");
            load(labels.queue_insert, "vkQueueInsertDebugUtilsLabelEXT");
            load(labels.queue_begin, "vkQueueBeginDebugUtilsLabelEXT");
            load(labels.queue_end, "vkQueueEndDebugUtilsLabelEXT");
            state_.context->enable_debug_labels(labels);
            if (!state_.context->debug_labels())
                std::fprintf(stderr, "[rt] d3d12: VK_EXT_debug_utils entry points missing; debug markers are off\n");
        }

        const bool sparse_aliasing = state_.context->vk.vkQueueBindSparse && info.features.sparseBinding &&
            info.features.sparseResidencyAliased && properties.sparseProperties.residencyNonResidentStrict &&
            info.queue_family < family_count && (families[info.queue_family].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT);
        state_.sparse_image_tiles = sparse_aliasing && info.features.sparseResidencyImage2D &&
                                    state_.context->vk.vkGetImageSparseMemoryRequirements;
        if (sparse_aliasing && state_.arena.memory && info.features.sparseResidencyBuffer) {
            auto& vk = state_.context->vk;
            const auto sparse_info = state_.sparse_buffer_info(pl6::tile_size_in_bytes);
            VkBuffer sample = VK_NULL_HANDLE;
            if (vk.vkCreateBuffer(info.device, &sparse_info, nullptr, &sample) == VK_SUCCESS) {
                VkMemoryRequirements requirements{};
                vk.vkGetBufferMemoryRequirements(info.device, sample, &requirements);
                vk.vkDestroyBuffer(info.device, sample, nullptr);
                if (!(pl6::tile_size_in_bytes % requirements.alignment))
                    state_.sparse_buffer_memory_types = requirements.memoryTypeBits;
            }
        }
        // Last: the warm-up needs the arena, the bindless set's layout and the device's identity (pipeline cache).
        if (state_.context->loaded()) start_pso_store();
    }

    // Set 0 of every translated shader that declares bindings: images, samplers and the descriptor hash table
    // (docs section 3.4). Each ExecuteCommandLists brings it up to date before its commands are written.
    bool create_bindless(PFN_vkGetDeviceProcAddr get_device) {
        pl6::BindlessFeatures features{};
        features.update_after_bind = true;  // VulkanDeviceInfo::bindless promises it
        features.partially_bound = state_.info.bindless_partially_bound;
        const auto get_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            state_.info.get_instance_proc(state_.info.instance, "vkGetPhysicalDeviceProperties2"));
        if (get_properties) {
            VkPhysicalDeviceVulkan12Properties indexed{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
            VkPhysicalDeviceVulkan11Properties v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES, &indexed};
            VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &v11};
            get_properties(state_.info.physical, &properties);
            features.ms_samples = {VK_SAMPLE_COUNT_4_BIT, state_.ms_fallback_samples(VK_FORMAT_R32_UINT),
                                   state_.ms_fallback_samples(VK_FORMAT_R32_SINT)};
            // Past maxPerSetDescriptors, ask the driver about the grown layout (D3D-219: Intel's Xe-LP reports 6159).
            const auto layout_support = reinterpret_cast<PFN_vkGetDescriptorSetLayoutSupport>(
                get_device(state_.info.device, "vkGetDescriptorSetLayoutSupport"));
            std::function<bool(const pl6::BindlessFeatures&)> layout_supported;
            // MoltenVK's vkGetDescriptorSetLayoutSupport compares every layout with maxPerSetDescriptors (1212, the
            // limit without argument buffers) and rejects even 1212 itself, while it creates and samples a 65536-image,
            // 4096-sampler update-after-bind set correctly (docs/d3d12_vulkan.md section 5). There size_bindings'
            // per-type update-after-bind limits, which MoltenVK takes from Metal's argument-buffer limits, decide.
            VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
            VkPhysicalDeviceProperties2 driver_properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
            get_properties(state_.info.physical, &driver_properties);
            if (driver.driverID == VK_DRIVER_ID_MOLTENVK)
                layout_supported = [](const pl6::BindlessFeatures&) { return true; };
            else if (layout_support)
                layout_supported = [&](const pl6::BindlessFeatures& candidate) {
                    const pl6::bindless::SetLayout layout(candidate);
                    VkDescriptorSetLayoutSupport support{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT};
                    layout_support(state_.info.device, &layout.info, &support);
                    return support.supported == VK_TRUE;
                };
            if (!pl6::bindless::size_bindings(features, properties.properties.limits, v11, indexed,
                                                  layout_supported))
                std::fprintf(stderr, "[rt] d3d12: the device's descriptor limits are below the bindless set's default "
                                     "sizes; it holds less\n");
        }
        namespace b = pl6::bindless;
        std::fprintf(stderr, "[rt] d3d12: bindless set: %u 2D images, %u samplers, %u 2D-array, %u 3D, %u 1D, "
                             "%u storage indices in 2D\n",
                     features.counts[b::sampled_binding(pl6::ImageDimension::dim_2d)],
                     features.counts[b::sampler_binding],
                     features.counts[b::sampled_binding(pl6::ImageDimension::dim_2d_array)],
                     features.counts[b::sampled_binding(pl6::ImageDimension::dim_3d)],
                     features.counts[b::sampled_binding(pl6::ImageDimension::dim_1d)],
                     features.counts[b::storage_binding(pl6::ImageDimension::dim_2d, 0)]);
        // D3D12 promises a shader holds a full shader-visible sampler heap. Past this many distinct S#s, CreateSampler
        // logs that the array is full and a shader reads the fallback (clamping) sampler.
        if (features.counts[b::sampler_binding] < D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE + 1)
            std::fprintf(stderr, "[rt] d3d12: the bindless set holds fewer samplers than a full shader-visible "
                                 "sampler heap (%u of %u besides the fallback): its limits or "
                                 "vkGetDescriptorSetLayoutSupport allow no more\n",
                         features.counts[b::sampler_binding] - 1, unsigned(D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE));
        state_.bindless = std::make_unique<pl6::BindlessSet>(get_device, state_.info.device, state_.memory, features);
        if (!state_.bindless->ok() || !state_.context->vk.vkCreateSampler) {
            state_.bindless.reset();
            return false;
        }
        state_.context->set_destroy_note(&DeviceState::destroy_note_thunk, &state_);  // PROJECTL6_DESTROYED
        state_.context->set_bindless_release(
            [](void* user, std::uint32_t dim, std::uint32_t idx) {
                auto* st = static_cast<DeviceState*>(user);
                std::lock_guard lock(st->descriptor_mutex);
                if (st->bindless) st->bindless->remove_image(static_cast<pl6::ImageDimension>(dim), idx);
                // PROJECTL6_BINDLESS_VIEW_AFTER_FLUSH: its views wait for the flush that writes the fallback just queued.
                const auto views = st->slot_views.find((static_cast<std::uint64_t>(dim) << 32) | idx);
                if (views != st->slot_views.end()) {
                    st->views_after_flush.insert(st->views_after_flush.end(), views->second.begin(),
                                                 views->second.end());
                    st->slot_views.erase(views);
                }
            },
            &state_);
        state_.context->set_untracked_buffer_at(
            [this](std::uint64_t va, std::uint64_t& size, VkBuffer& buffer, VkDeviceSize& offset) {
                return state_.untracked_buffer_at(va, size, buffer, offset);
            });
        state_.context->set_bindless_prepare([this](VkCommandBuffer command_buffer) {
            std::unique_lock lock(state_.descriptor_mutex);
            if (!state_.bindless->fallbacks_ready()) {
                // PROJECTL6_FALLBACK_GREY (default off; =1 on): a visibility aid, not a fix: a lookup miss samples mid-grey
                // (RGBA8 fallbacks; the integer ones stay zero) instead of black, so misses show on screen.
                char v[4] = {};
                const bool grey = pl6_env::GetA("PROJECTL6_FALLBACK_GREY", v, sizeof v) && v[0] == '1';
                std::fprintf(stderr, "[rt] d3d12: PROJECTL6_FALLBACK_GREY: %s\n",
                             grey ? "on: VISIBILITY AID, T# lookup misses sample mid-grey instead of black (not exact)"
                                  : "off (misses sample the zeroed fallback)");
                state_.bindless->record_fallback_init(command_buffer, grey);
            }
            auto& context = *state_.context;
            if (state_.bindless_legacy_idle && state_.bindless->flush_replaces_table()) {
                // The wait of before D3D-314, kept for comparing frame times: nothing that uses the set still runs
                // after it, so the generations flush() retires are free at once.
                {
                    std::lock_guard submit(context.submit_mutex());
                    context.vk.vkDeviceWaitIdle(state_.info.device);
                }
                state_.bindless_idle_waits.fetch_add(1, std::memory_order_relaxed);
                state_.bindless->release_retired();
            } else if (state_.bindless->has_retired()) {
                // Generations of the table that an earlier flush replaced: free those whose submissions are done.
                // Nothing waits; the rest stay for a later submit. completed_retire_ticket() takes submit_mutex_,
                // which comes after the resource, tracker and descriptor locks held here.
                state_.bindless->release_retired(context.completed_retire_ticket());
                // A queue whose work is stalled (a fence only the CPU signals, long async work) keeps its ticket from
                // completing, and each replacing flush adds a generation. Past the cap wait, once the oldest is in the
                // way, for the submissions up to its ticket (the queues' timelines, not the device), with the
                // descriptor lock released: the thread that signals such a fence may need it.
                constexpr std::size_t max_retired = 8;
                if (state_.bindless->retired_count() > max_retired) {
                    if (!state_.bindless_cap_logged.exchange(true))
                        std::fprintf(stderr, "[rt] d3d12: more than %zu retired bindless table generations: waiting "
                                             "for the queues that still use the oldest\n", max_retired);
                    const std::uint64_t oldest = state_.bindless->oldest_retired_ticket();
                    lock.unlock();
                    const std::uint64_t completed = context.wait_retire_ticket(oldest);
                    lock.lock();
                    state_.bindless->release_retired(completed);
                }
            }
            // Under tracker_mutex_ (held from here to the submit) no other ExecuteCommandLists has recorded work that
            // is not yet submitted, so every submission that can have bound the set being replaced has a ticket up to
            // the one read here.
            bool flushed = state_.bindless->flush(command_buffer, context.submitted_retire_ticket());
            if (!flushed && !context.is_device_lost()) {
                // The new generation did not allocate (VRAM full: an 8 GB card in the title's Series X mode). A false
                // here refuses this ExecuteCommandLists, and as the obligation stays, every later one and every
                // WriteToSubresource staging copy ("staging copy failed; replay result 10"): the title then waits
                // forever on fences for work that never ran. Instead: wait for every submission so far (the queues'
                // timelines, with the descriptor lock released as above), free all retired generations, and flush
                // again, in place if need be (BindlessSet::flush_in_place).
                if (!state_.bindless_oom_logged.exchange(true))
                    std::fprintf(stderr, "[rt] d3d12: the bindless set could not make a new table generation (out of "
                                         "memory); waiting for the queues and flushing in place. Later ones are not "
                                         "logged\n");
                const std::uint64_t everything = context.submitted_retire_ticket();
                lock.unlock();
                context.wait_retire_ticket(everything);
                lock.lock();
                flushed = state_.bindless->flush_in_place(command_buffer);
                if (!flushed && !state_.bindless_oom_fatal_logged.exchange(true))
                    std::fprintf(stderr, "[rt] d3d12: BINDLESS FLUSH FAILED EVEN IN PLACE: the descriptor table grew "
                                         "and no memory is left for it; this submission is refused (its fences "
                                         "still signal)\n");
            }
            if (flushed && state_.bindless->last_flush_replaced()) context.note_bindless_upload();
            // PROJECTL6_BINDLESS_VIEW_AFTER_FLUSH: this flush wrote the fallback descriptors of the slots released before
            // it (the lock was held from the last flush to here), so their views may go once its submission and
            // everything submitted before it are done: defer_destroy parks them behind this ExecuteCommandLists.
            if (flushed && !state_.views_after_flush.empty()) state_.views_flushed();
            return flushed;
        });
        state_.context->set_bindless_current([this]() {
            std::lock_guard lock(state_.descriptor_mutex);
            return state_.bindless ? state_.bindless->set() : VK_NULL_HANDLE;
        });
        {
            char text[8] = {};
            size_t length = 0;
            state_.bindless_legacy_idle = pl6_env::getenv_s(&length, text, "PROJECTL6_BINDLESS_IDLE_WAIT") == 0 && length > 1 &&
                                          text[0] != '0';
        }
        state_.context->set_bindless_commit([this](bool submitted) {
            std::lock_guard lock(state_.descriptor_mutex);
            if (state_.bindless) state_.bindless->table_upload_result(submitted);
        });
        return true;
    }

    // PROJECTL6_ARENA_MB sets its size (default 256, at most 4095, and no more than the device's maxBufferSize and
    // maxMemoryAllocationSize allow: vk/arena_size.h): it holds every default-heap buffer, shader-visible
    // descriptor heap and shader program. M0-M3 keep it host-visible (section 3.3, memory type policy).
    bool create_arena() {
        auto& vk = state_.context->vk;
        if (!vk.vkGetBufferDeviceAddress) return false;
        char text[16] = {};
        size_t length = 0;
        const bool set = pl6_env::getenv_s(&length, text, "PROJECTL6_ARENA_MB") == 0 && length > 1;
        const pl6::ArenaLimits limits{state_.info.max_buffer_size, state_.info.max_memory_allocation_size};
        pl6::ArenaSize size = pl6::decide_arena_size(set ? text : nullptr, limits);
        auto& arena = state_.arena;
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = size.bytes;
        info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        // Default-heap buffers live here, and any of them can be a SetPredication buffer.
        if (state_.info.conditional_rendering) info.usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
        // With ray tracing, AS result, scratch and build-input buffers are default-heap ranges of the arena.
        if (state_.info.ray_tracing)
            info.usage |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        state_.share(info);
        VkMemoryRequirements requirements{};
        const auto create_buffer = [&] {
            if (info.size <= kArenaReserved ||
                vk.vkCreateBuffer(state_.info.device, &info, nullptr, &arena.buffer) != VK_SUCCESS) {
                arena.buffer = VK_NULL_HANDLE;
                return false;
            }
            vk.vkGetBufferMemoryRequirements(state_.info.device, arena.buffer, &requirements);
            return true;
        };
        if (!create_buffer()) return false;
        // The allocation is requirements.size, which alignment can make larger than the buffer: past
        // maxMemoryAllocationSize, make the buffer smaller by that much once.
        if (limits.max_allocation_size && requirements.size > limits.max_allocation_size) {
            vk.vkDestroyBuffer(state_.info.device, arena.buffer, nullptr);
            size = pl6::decide_arena_size(set ? text : nullptr, limits, requirements.size - info.size);
            info.size = size.bytes;
            if (!create_buffer()) return false;
            if (requirements.size > limits.max_allocation_size) {
                vk.vkDestroyBuffer(state_.info.device, arena.buffer, nullptr);
                arena.buffer = VK_NULL_HANDLE;
                return false;
            }
        }
        if (size.capped)
            std::fprintf(stderr, "[rt] d3d12: GPU address arena: %llu MiB of the %llu MiB asked for, capped by the "
                                 "device's %s\n",
                         static_cast<unsigned long long>(size.bytes >> 20),
                         static_cast<unsigned long long>(size.requested >> 20), pl6::arena_cap_name(size.capped));
        arena.memory = state_.allocate(requirements,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, nullptr, true, &arena.memory_type,
                                       1.0f);  // default-heap buffers, descriptor heaps, shaders: hot, never steered
        // Its own row in the VRAM breakdown: it is host-visible, so allocate() counted it as staging/upload.
        pl6::driver_calls::tag(arena.memory, "arena (buffers, descriptor heaps, shaders)");
        void* mapped = nullptr;
        if (!arena.memory || vk.vkBindBufferMemory(state_.info.device, arena.buffer, arena.memory, 0) != VK_SUCCESS ||
            vk.vkMapMemory(state_.info.device, arena.memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
            // Without an arena every buffer keeps its own memory; a leftover handle would make them addressable
            // with heap base 0, so their VAs would be raw device addresses above 4 GiB.
            vk.vkDestroyBuffer(state_.info.device, arena.buffer, nullptr);
            if (arena.memory) vk.vkFreeMemory(state_.info.device, arena.memory, nullptr);
            arena.buffer = VK_NULL_HANDLE;
            arena.memory = VK_NULL_HANDLE;
            return false;
        }
        arena.mapped = static_cast<std::uint8_t*>(mapped);
        std::memset(arena.mapped, 0, kArenaReserved);  // the zero page unbound vertex and index buffers read
        VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        address.buffer = arena.buffer;
        arena.address = vk.vkGetBufferDeviceAddress(state_.info.device, &address);
        arena.size = info.size;
        // The arena's size as a u32 at kTitleWindowHeader + 24 (offset 0xFFF8), after the window's three u64: the
        // translated shaders' prolog (shader-recompiler "arena_limit_header") sends a heap_base + 32-bit VA at or past
        // it to the scratch page instead of past the arena (runs 94-104: device losses at heap_base + float-like VAs).
        // A zero there (an older runtime) turns the clamp off.
        {
            const std::uint32_t limit = std::uint32_t(std::min<std::uint64_t>(arena.size, 0xffffffffu));
            std::memcpy(arena.mapped + kTitleWindowHeader + 24, &limit, sizeof limit);
        }
        arena.free[kArenaReserved] = arena.size - kArenaReserved;
        arena.peak_end = kArenaReserved;
        char log[4] = {};
        length = 0;
        arena.log = pl6_env::getenv_s(&length, log, "PROJECTL6_ARENA_LOG") == 0 && length > 1 && log[0] != '0';
        state_.context->set_heap_base(arena.address);
        state_.context->set_zero_page(arena.buffer, 0, kArenaReserved);
        state_.setup_pl6_page_map();  // PROJECTL6_VA_PAGE_MAP / PROJECTL6_WITNESS: before any buffer outside the arena
        DeviceState::console.store(&state_);
        pl6::startup::milestone("first D3D device");
        // PROJECTL6_PIPELINE_CACHE_BG (default on; =0 off): the seeded pipeline cache (a ~2 GB vkCreatePipelineCache)
        // is made on a thread of its own now, not inside the title's first compute PSO on its main thread (1.4-1.7 s
        // there in runs 102/103). pipeline_cache() is call_once: an early caller waits only for what is left. The
        // console device lives as long as the process.
        {
            char v[4] = {};
            if (!(pl6_env::GetA("PROJECTL6_PIPELINE_CACHE_BG", v, sizeof v) && v[0] == '0')) {
                DeviceState* s = &state_;
                std::thread([s] { (void)s->pipeline_cache(); }).detach();
            }
        }
        hang_dump::start_main_profile();
        // Pages the title unmaps or maps again drop the title-window imports over them (invalidate_window_pages).
        rt::xmem::page_unmap_hook = [](std::uintptr_t va, std::size_t bytes) {
            if (DeviceState* d = DeviceState::console.load()) d->invalidate_window_pages(va, bytes);
        };
        rt::d3d12_xs::title_texture_hook = &Resource::watch_title_layout;
        rt::d3d12_xs::texture_replaced_hook = &Resource::texture_replaced;
        if (Resource::carry_on()) rt::d3d12_xs::texture_carry_hook = &Resource::texture_carry;  // PROJECTL6_TEXTURE_CARRY
        rt::d3d12_xs::texture_filed_hook = &Resource::filed_tick;
        rt::d3d12_xs::texture_used_hook = &Resource::used_tick;
        rt::d3d12_xs::committed_block_hook = &Resource::adopt_title_block;
        rt::d3d12_xs::texture_desc_hook = &Resource::note_xbox_desc;
        rt::d3d12_xs::gpu_pages_mapped_hook = &Resource::gpu_pages_mapped;
        rt::d3d12_xs::gpu_pages_mapped_batch_hook = &Resource::gpu_pages_mapped_batch;
        pl6::replay_draw_outcome_hook = &replay_draw_outcome;
        start_hang_dump_watch();
        start_mem_stats();
        return true;
    }

    // PROJECTL6_MEM_STATS=1 (diag/mem_stats.h): title-page usage classes every 60 s and at exit.
    void start_mem_stats() {
        if (!pl6::mem_stats::on()) return;
        DeviceState* state = &state_;
        pl6::mem_stats::Stats::get().start(
            [state](std::vector<std::pair<std::uint64_t, std::uint64_t>>& out) {
                std::lock_guard lock(state->title_window.mutex);
                for (const auto& [id, imp] : state->title_window.imports)
                    if (imp.hi > imp.lo) out.emplace_back(imp.lo, imp.hi);
            },
            [state] {
                double imported = 0;
                {
                    std::lock_guard lock(state->title_window.mutex);
                    imported = state->title_window.imported_bytes / 1048576.0;
                }
                std::fprintf(stderr, "[rt] mem stats: placement: title memory imported for the GPU (host, system "
                                     "RAM) %.1f MiB; arena %.1f MiB (in use %.1f)\n",
                             imported, state->arena.size / 1048576.0, state->arena.in_use / 1048576.0);
                if (!state->memory_properties2) return;
                VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
                VkPhysicalDeviceMemoryProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                                                             state->memory_budget ? &budget : nullptr};
                state->memory_properties2(state->info.physical, &properties);
                double vram = 0, host = 0;
                for (std::uint32_t i = 0; i < properties.memoryProperties.memoryHeapCount; ++i) {
                    const double used = state->memory_budget ? budget.heapUsage[i] / 1048576.0 : -1.0;
                    ((properties.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? vram
                                                                                                         : host) +=
                        used;
                }
                std::fprintf(stderr, "[rt] mem stats: placement: Vulkan heaps this process uses: VRAM (device-local) "
                                     "%.1f MiB, host-visible system memory %.1f MiB\n",
                             vram, host);
            });
        static bool registered = false;
        if (!registered) {
            registered = true;
            std::atexit([] { pl6::mem_stats::Stats::get().final_summary(); });
        }
    }

    // The PSO journal and warm-up (d3d12/pso/pso_store.h): every pipeline this device compiles is keyed and journaled, and
    // what earlier runs journaled is compiled again in the background, into the pipeline cache and a warm map.
    void start_pso_store() {
        pl6::compile_memory::Guard::get();  // logs its budget and floor once, at startup
        auto options = pl6::pso_store::Store::options_from_environment();
        options.keep_warm = !g_pso_precompile.load();
        {
            char v[4] = {};
            const bool given = pl6_env::GetA("PROJECTL6_PSO_RESOLVE_BY_NAME", v, sizeof v) > 0;
            options.resolve_by_name = given ? v[0] == '1' : g_pso_precompile.load();
            if (options.record_only && g_pso_precompile.load()) options.record_only = false;
            if (options.record_only)
                std::fprintf(stderr, "[rt] pso: PROJECTL6_PSO_RECORD_ONLY: graphics pipelines are journaled and not "
                             "compiled; their draws are skipped\n");
        }
        // --precompile: the journal phase is how the graphics pipelines are built ahead (the warm-up being off by
        // default in a game run does not turn it off), on every thread and without the first-lit-frame gate: no
        // frame is ever presented there (it ran on one thread for 8 minutes). PROJECTL6_PSO_WARMUP_THREADS, then
        // PROJECTL6_PRECOMPILE_THREADS, set the threads; else the hardware threads, at most 16.
        if (g_pso_precompile.load()) {
            // The PSO store's warm-up builds bypass the full-cache boot stall limiter (driver_calls.h,
        // gate::pace_deferred_compute, runs 57-72): it is off in game runs (PROJECTL6_PSO_WARMUP) and on in
        // --precompile, a separate process with no title GPU work. Turning the warm-up on in a game run with the
        // full pipeline cache bypasses the limit: re-test a full-cache boot before doing so.
        if (!pl6::pso_store::env_off("PROJECTL6_PSO_WARMUP")) options.warmup = true;
            if (!options.threads_given) {
                const unsigned given = pl6::pso_store::env_unsigned("PROJECTL6_PRECOMPILE_THREADS", 0);
                options.threads = given ? given : std::clamp(std::thread::hardware_concurrency(), 2u, 16u);
                options.threads_given = true;
            }
        }
        // PROJECTL6_PIPELINE_PRELOAD_GRAPHICS=1 (opt-in, game runs): the graphics half of PROJECTL6_PIPELINE_PRELOAD, through the
        // journal warm-up, which hands a warm pipeline to the title's own obtain() (one being built is waited for,
        // not built twice): only the journaled graphics variants whose shaders are all in used_order.txt, in that
        // order, inside the compute preload's window, cache hits only (unless PROJECTL6_PIPELINE_PRELOAD_COMPILE=1), none
        // while the title waits for pipelines, each taking a token of the deferred-compute rate limiter. Off by
        // default: the journal warm-up in a game run hung the boot in runs 53a, 53b and 55 (at its 1128th pipeline);
        // re-test a full-cache boot before turning it on by default. PROJECTL6_PIPELINE_PRELOAD_GRAPHICS_THREADS (2),
        // PROJECTL6_PIPELINE_PRELOAD_GRAPHICS_MAX (4096).
        const bool preload_graphics = [&] {
            char v[4] = {};
            if (!(pl6_env::GetA("PROJECTL6_PIPELINE_PRELOAD_GRAPHICS", v, sizeof v) && v[0] == '1')) return false;
            if (g_pso_precompile.load() || options.warmup) return false;  // the warm-up runs whole already
            if (!preload_on() || (!g_pipeline_cache_control.load() && !ComputePreload::config().compile)) {
                std::fprintf(stderr, "[rt] PROJECTL6_PIPELINE_PRELOAD_GRAPHICS: off (PROJECTL6_PIPELINE_PRELOAD off, or no cache "
                                     "lookup without compiling)\n");
                return false;
            }
            return true;
        }();
        if (preload_graphics) {
            options.warmup = true;
            options.preload = true;
            options.preload_compile = ComputePreload::config().compile;
            options.preload_max = pl6::pso_store::env_unsigned("PROJECTL6_PIPELINE_PRELOAD_GRAPHICS_MAX", 4096);
            if (!options.threads_given)
                options.threads = std::clamp(pl6::pso_store::env_unsigned("PROJECTL6_PIPELINE_PRELOAD_GRAPHICS_THREADS", 2),
                                             1u, 8u);
        }
        if (!options.journal && !options.warmup) {
            std::fprintf(stderr, "[rt] pso: PROJECTL6_PSO_JOURNAL=0 and PROJECTL6_PSO_WARMUP=0: no PSO journal or warm-up\n");
            return;
        }
        auto& vk = state_.context->vk;
        pl6::pso_store::Hooks hooks;
        hooks.device = state_.info.device;
        hooks.create_compute = vk.vkCreateComputePipelines;
        if (PipelineState::pso_create_trace() && vk.vkCreateComputePipelines) {  // pso-create-store lines
            DeviceState::trace_real_compute = vk.vkCreateComputePipelines;
            DeviceState::trace_owner.store(&state_, std::memory_order_release);
            hooks.create_compute = &DeviceState::trace_compute_hook;
        }
        hooks.create_graphics = vk.vkCreateGraphicsPipelines;
        if (state_.info.graphics_pipeline_library) {  // PROJECTL6_GPL=1: the journal's pipelines linked as well
            DeviceState::gpl_owner.store(&state_, std::memory_order_release);
            hooks.create_graphics = &DeviceState::gpl_create_hook;
        }
        hooks.destroy_pipeline = vk.vkDestroyPipeline;
        hooks.create_layout = vk.vkCreatePipelineLayout;
        hooks.destroy_layout = vk.vkDestroyPipelineLayout;
        if (!hooks.create_compute || !hooks.create_graphics || !hooks.destroy_pipeline || !hooks.create_layout ||
            !hooks.destroy_layout)
            return;
        DeviceState* state = &state_;
        hooks.cache = [state] { return state->pipeline_cache(); };
        hooks.make_module = [state](const std::vector<std::uint32_t>& words) {
            VkShaderModule module = VK_NULL_HANDLE;
            return state->create_module(words.data(), words.size(), module) == VK_SUCCESS ? module : VK_NULL_HANDLE;
        };
        hooks.release_module = [state](VkShaderModule module) { state->release_module(module); };
        hooks.use_rank = [](const std::string& name) { return used_order_rank(name); };
        // PROJECTL6_PSO_WARMUP_IDLE=1 (opt-in, game runs): the warm-up runs, one build at a time, only while the
        // title has asked for no pipeline for PROJECTL6_PSO_WARMUP_IDLE_S seconds (default 15) after its first lit
        // frame (the menu), each build taking a token of the deferred-compute rate limiter first
        // (gate::pace_deferred_compute; PROJECTL6_PIPELINE_RATE applies in the driver-call wrappers as for every
        // creation). A title request pauses it before the next build; one already under way runs to its end.
        static const bool warm_idle = [] {
            char v[4] = {};
            return pl6_env::GetA("PROJECTL6_PSO_WARMUP_IDLE", v, sizeof v) && v[0] == '1';
        }();
        if (warm_idle && !g_pso_precompile.load()) {
            options.warmup = true;
            static const ULONGLONG idle_ms =
                ULONGLONG(std::max(1u, pl6::pso_store::env_unsigned("PROJECTL6_PSO_WARMUP_IDLE_S", 15))) * 1000ull;
            std::fprintf(stderr, "[rt] pso: PROJECTL6_PSO_WARMUP_IDLE: journal warm-up while the title asks for no "
                         "pipeline for %llu s, one build at a time\n", static_cast<unsigned long long>(idle_ms / 1000));
        }
        hooks.paused = [] {
            if (g_allocations_in_flight.load(std::memory_order_relaxed) != 0) return true;
            if (!warm_idle || g_pso_precompile.load()) return false;
            static const ULONGLONG idle_ms =
                ULONGLONG(std::max(1u, pl6::pso_store::env_unsigned("PROJECTL6_PSO_WARMUP_IDLE_S", 15))) * 1000ull;
            if (!startup_frame_lit_now()) return true;
            if (GetTickCount64() - g_last_title_pipeline_ms.load(std::memory_order_relaxed) < idle_ms) return true;
            pl6::driver_calls::gate::pace_deferred_compute(nullptr);
            return GetTickCount64() - g_last_title_pipeline_ms.load(std::memory_order_relaxed) < idle_ms;
        };
        if (!options.threads_given && !g_pso_precompile.load())
            hooks.active_limit = [] { return warm_idle ? 1u : startup_frame_lit_now() ? ~0u : 1u; };
        hooks.library_words = [state](const std::string& name) -> std::shared_ptr<const std::vector<std::uint32_t>> {
            const pl6::ShaderLibrary* library = state->library();
            if (!library) return nullptr;
            pl6::ShaderEntry entry;
            entry.name = name;
            return library->spirv_shared(entry);
        };
        hooks.library_file = [state](const std::string& name, std::filesystem::path& path) -> std::uint64_t {
            const pl6::ShaderLibrary* library = state->library();
            if (!library) return 0;
            path = library->directory();
            path += "/" + name + ".spv";
            std::error_code error;
            const std::uintmax_t bytes = std::filesystem::file_size(path, error);
            return error ? 0 : std::uint64_t(bytes / 4);
        };
        hooks.bindless_layout = state_.bindless ? state_.bindless->layout() : VK_NULL_HANDLE;
        if (preload_graphics) {
            hooks.preload_admit = [](std::uint32_t rank) {
                if (pl6::wait_hold::title_waiting()) return false;
                if (rank >= ComputePreload::get().window_limit()) return false;
                pl6::driver_calls::gate::pace_deferred_compute(nullptr);
                return !pl6::wait_hold::title_waiting();
            };
            hooks.side_cache = [state] { return DeviceState::side_cache_on() ? state->side_cache() : VK_NULL_HANDLE; };
        }
        hooks.created = [state] { state->pipelines_since_save.fetch_add(1, std::memory_order_relaxed); };
        hooks.save_cache = [state] { state->save_pipeline_cache(false); };
        hooks.save_seconds = DeviceState::cache_save_seconds();
        hooks.cache_control = g_pipeline_cache_control.load();
        if (const std::filesystem::path dir = pl6::pso_store::data_dir(); !dir.empty())
            hooks.skip_file = dir / L"warmup_skip.txt";
        state_.pso_store = std::make_unique<pl6::pso_store::Store>(std::move(hooks), options);
        state_.pso_store->start();
    }

public:
    // --precompile: the deferred compute shaders of lazy_compute.txt (PROJECTL6_PRECOMPILE_ALL=1: every library compute
    // shader at or over PROJECTL6_LAZY_COMPUTE_WORDS), made as CreateComputePipelineState and build_compute make them
    // (the library's words, "main", the same subgroup request, the push-constant layout with set 0 when the module
    // declares bindings, through obtain_pipeline and the pipeline cache): the driver's cache key is the one a run
    // looks up, and the PSO journal gets their keys, so the next run's warm-up has them too. Each one's time is
    // printed: a cached one takes milliseconds. The cache is saved after every compile over a second.
    struct PrecompileCounts {
        std::size_t listed = 0, built = 0, failed = 0, missing = 0, slow = 0;
        bool relaunch = false;  // the working set stayed high after the cache was made again: run again
    };
    PrecompileCounts precompile_compute() {
        PrecompileCounts counts;
        const pl6::ShaderLibrary* library = state_.library();
        if (!library) {
            std::fprintf(stderr, "[rt] pso: --precompile: no shader library (PROJECTL6_SHADERS)\n");
            return counts;
        }
        // PROJECTL6_PRECOMPILE_LIST=<file>: these names (one a line) instead of lazy_compute.txt, for a bounded run.
        std::set<std::string> names;
        char list_path[MAX_PATH] = {};
        if (pl6_env::GetA("PROJECTL6_PRECOMPILE_LIST", list_path, sizeof list_path)) {
            std::ifstream in(list_path);
            for (std::string line; std::getline(in, line);) {
                while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
                if (!line.empty()) names.insert(line);
            }
            std::fprintf(stderr, "[rt] pso: --precompile: PROJECTL6_PRECOMPILE_LIST=%s: %zu names\n", list_path,
                         names.size());
        } else {
            names = read_lazy_compute_list();
        }
        char v[32] = {};
        const bool all = pl6_env::GetA("PROJECTL6_PRECOMPILE_ALL", v, sizeof v) && v[0] == '1';
        std::size_t lazy_words = 20000;
        if (pl6_env::GetA("PROJECTL6_LAZY_COMPUTE_WORDS", v, sizeof v))
            lazy_words = static_cast<std::size_t>(std::strtoull(v, nullptr, 10));
        // PROJECTL6_PRECOMPILE_MAX_WORDS: shaders over this many words are left out (default: none). A module of a
        // million words or more takes the driver minutes and over 10 GiB.
        std::uint64_t max_words = ~std::uint64_t(0);
        if (pl6_env::GetA("PROJECTL6_PRECOMPILE_MAX_WORDS", v, sizeof v) && std::strtoull(v, nullptr, 10))
            max_words = std::strtoull(v, nullptr, 10);
        // PROJECTL6_PRECOMPILE_ORDER=large: the largest first (the warm-up's order); default the smallest first, so an
        // hour of a list of every deferred shader (2228 after a run lists what the title creates) finishes most.
        const bool largest_first =
            pl6_env::GetA("PROJECTL6_PRECOMPILE_ORDER", v, sizeof v) && (v[0] == 'l' || v[0] == 'L');
        std::size_t over_max = 0;
        struct Target {
            const pl6::ShaderEntry* entry;
            std::uint64_t bytes;
        };
        const pl6::precompile::UsedList& used = pl6::precompile::used_list(pl6::pso_store::data_dir());
        std::size_t not_used = 0;  // listed in lazy_compute.txt, not in the used list
        std::vector<Target> targets;
        std::set<std::string> seen;
        library->for_each_entry([&](const pl6::ShaderEntry& e) {
            if (e.stage != "cs" || seen.count(e.name)) return;
            std::uint64_t bytes = 0;
            // PROJECTL6_PRECOMPILE_USED: the compute shaders of the used (and extra) list, whatever lazy_compute.txt says.
            const bool listed = used.on ? used.rank_of(e.name) != ~std::uint32_t(0) : names.count(e.name) != 0;
            if (used.on && !listed) {
                if (names.count(e.name)) ++not_used;
                return;
            }
            if (!listed && !all) return;
            library->file_stamp(e, &bytes);
            if (!listed && bytes < lazy_words * 4) return;
            if (bytes / 4 > max_words) {
                ++over_max;
                return;
            }
            if (heap_compact_native() &&
                (e.name.find("lib_cs_03141") != std::string::npos || e.name.find("lib_cs_03093") != std::string::npos))
                return;
            seen.insert(e.name);
            targets.push_back({&e, bytes});
        });
        for (const std::string& n : names)
            if (!seen.count(n) && !(used.on && used.rank_of(n) == ~std::uint32_t(0))) ++counts.missing;
        // First the ones runs used, in the order they were first bound (used_order.txt), then the never-used rest by
        // size. PROJECTL6_PRECOMPILE_ORDER=size (or =large) leaves the first-use order out.
        const bool by_size_only = pl6_env::GetA("PROJECTL6_PRECOMPILE_ORDER", v, sizeof v) &&
                                  (v[0] == 's' || v[0] == 'S' || v[0] == 'l' || v[0] == 'L');
        std::size_t ranked = 0;
        std::vector<std::uint32_t> rank(targets.size(), ~std::uint32_t(0));
        if (used.on)  // PROJECTL6_PRECOMPILE_USED: its order (used_order.txt, then PROJECTL6_PRECOMPILE_EXTRA)
            for (std::size_t i = 0; i < targets.size(); ++i) rank[i] = used.rank_of(targets[i].entry->name), ++ranked;
        else if (!by_size_only)
            for (std::size_t i = 0; i < targets.size(); ++i)
                if ((rank[i] = used_order_rank(targets[i].entry->name)) != ~std::uint32_t(0)) ++ranked;
        {
            std::vector<std::size_t> order(targets.size());
            for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                if (rank[a] != rank[b]) return rank[a] < rank[b];
                return largest_first ? targets[a].bytes > targets[b].bytes : targets[a].bytes < targets[b].bytes;
            });
            std::vector<Target> sorted;
            sorted.reserve(targets.size());
            for (std::size_t i : order) sorted.push_back(targets[i]);
            targets.swap(sorted);
        }
        counts.listed = targets.size();
        std::fprintf(stderr, "[rt] pso: --precompile: %zu deferred compute shaders (%zu listed in %ls%s, %zu of those "
                             "not in the library, %zu over PROJECTL6_PRECOMPILE_MAX_WORDS); %zu in first-use order "
                             "(%zu names in used_order.txt), then %s first\n",
                     targets.size(), names.size(),
                     list_path[0] ? std::filesystem::path(list_path).c_str() : lazy_compute_list_path().c_str(),
                     all ? "; PROJECTL6_PRECOMPILE_ALL=1: and every library one of that size" : "", counts.missing,
                     over_max, ranked, used_order_ranks().size(), largest_first ? "the largest" : "the smallest");
        if (used.on)
            std::fprintf(stderr, "[rt] pso: --precompile: PROJECTL6_PRECOMPILE_USED: %zu compute shaders of the used list, "
                                 "in its order; %zu deferred ones of the lazy list left out as never used\n",
                         targets.size(), not_used);
        {
            std::size_t giants = 0;
            for (const Target& t : targets) giants += t.bytes / 4 >= pl6::precompile::giant_words() ? 1 : 0;
            pl6::precompile::progress().begin("deferred compute", targets.size(), giants, not_used);
        }
        const auto began = std::chrono::steady_clock::now();
        if (targets.empty() || pl6::precompile::stop_requested().load()) return counts;

        auto& vk = state_.context->vk;
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pl6::ShaderUserData)};
        VkPipelineLayout layouts[2] = {};  // [declares set-0 bindings]
        for (int bound = 0; bound < 2; ++bound) {
            VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            layout_info.pushConstantRangeCount = 1;
            layout_info.pPushConstantRanges = &push;
            VkDescriptorSetLayout set0 = VK_NULL_HANDLE;
            if (bound) {
                if (!state_.bindless) continue;
                set0 = state_.bindless->layout();
                layout_info.setLayoutCount = 1;
                layout_info.pSetLayouts = &set0;
            }
            if (vk.vkCreatePipelineLayout(state_.info.device, &layout_info, nullptr, &layouts[bound]) != VK_SUCCESS)
                layouts[bound] = VK_NULL_HANDLE;
        }

        // Memory guard (d3d12/pso/compile_memory.h): a module starts only while the estimates of the compiles under way
        // plus its own stay in the budget and the free physical memory over the floor.
        using pl6::compile_memory::Guard;
        Guard& memory = Guard::get();
        const std::size_t waits_before = memory.waits();
        const auto available_physical = [] { return Guard::available_physical(); };
        const std::uint64_t mem_budget = memory.budget(), mem_floor = memory.floor();
        const auto working_set_mib = [] {
            PROCESS_MEMORY_COUNTERS pmc{};
            pmc.cb = sizeof pmc;
            if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc))
                return std::make_pair(std::uint64_t(0), std::uint64_t(0));
            return std::make_pair(std::uint64_t(pmc.WorkingSetSize >> 20), std::uint64_t(pmc.PeakWorkingSetSize >> 20));
        };
        // The process's committed private memory in MiB (what a 16 GB machine runs out of; the working set can be
        // trimmed without giving any of it back).
        const auto private_mib = [] {
            PROCESS_MEMORY_COUNTERS_EX pmc{};
            pmc.cb = sizeof pmc;
            return K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc),
                                           sizeof pmc)
                       ? std::uint64_t(pmc.PrivateUsage >> 20)
                       : std::uint64_t(0);
        };

        // Memory limit (PROJECTL6_PRECOMPILE_WS_MB; off unless set), on the
        // committed private memory: past it, when a compile ends and no other is under way, the pipeline cache is saved and made again from
        // its file; if the working set is still over three quarters of the limit, what was built is kept and
        // precompile_pipelines starts the process again (the shaders done come from the cache in milliseconds).
        std::uint64_t ws_limit_mib = 4096;
        {
            MEMORYSTATUSEX status{sizeof status};
            if (GlobalMemoryStatusEx(&status)) ws_limit_mib = std::max<std::uint64_t>(ws_limit_mib, (status.ullTotalPhys >> 20) / 4);
        }
        // Off unless PROJECTL6_PRECOMPILE_WS_MB is set: in the 1.1M-word compiles a few under way pass any such limit,
        // and waiting for them all to end (130-190 s each) left the precompile on one core for minutes while the
        // others held memory tickets behind the gate; remaking the cache never lowered the committed memory either
        // (12033 -> 12074, 8530 -> 8530, 8806 -> 8806 MiB).
        bool recycle_on = false;
        if (pl6_env::GetA("PROJECTL6_PRECOMPILE_WS_MB", v, sizeof v) && std::strtoull(v, nullptr, 10)) {
            ws_limit_mib = std::strtoull(v, nullptr, 10);
            recycle_on = true;
        }
        const std::uint64_t start_private = private_mib();
        std::shared_mutex gate;  // compiles hold it shared; the cache is made again under it exclusively
        std::atomic<bool> recycling{false}, stop{false};
        const auto recycle = [&] {
            if (recycling.exchange(true)) return;
            {
                // Only when no compile is under way: never hold the others back for it.
                std::unique_lock exclusive(gate, std::try_to_lock);
                if (!exclusive.owns_lock()) {
                    recycling.store(false);
                    return;
                }
                const auto before = private_mib();
                const auto ws_before = working_set_mib().first;
                const auto started = std::chrono::steady_clock::now();
                state_.recreate_pipeline_cache();
                const auto after = private_mib();
                std::fprintf(stderr, "[rt] pso: --precompile: committed memory %llu MiB (working set %llu) over %llu "
                                     "MiB (PROJECTL6_PRECOMPILE_WS_MB): pipeline cache saved and made again from its "
                                     "file in %.1f s: committed %llu MiB (working set %llu)\n",
                             (unsigned long long)before, (unsigned long long)ws_before,
                             (unsigned long long)ws_limit_mib,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(),
                             (unsigned long long)after, (unsigned long long)working_set_mib().first);
                // Again only for growth this run made (not a cache or a baseline over the limit from the start).
                if (after > ws_limit_mib / 4 * 3 && after > start_private + ws_limit_mib / 2) {
                    stop.store(true);
                    counts.relaunch = true;
                    std::fprintf(stderr, "[rt] pso: --precompile: the committed memory stays high: the process "
                                         "starts again after this one saves\n");
                }
            }
            recycling.store(false);
        };

        std::atomic<std::size_t> next{0};
        std::mutex counts_mutex;
        const auto work = [&] {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            for (;;) {
                if (stop.load() || pl6::precompile::stop_requested().load()) return;  // also Ctrl+C / precompile.stop
                std::shared_lock shared(gate);
                const std::size_t i = next.fetch_add(1);
                if (i >= targets.size()) return;
                const pl6::ShaderEntry& e = *targets[i].entry;
                const auto fail = [&](const char* why) {
                    std::lock_guard lock(counts_mutex);
                    ++counts.failed;
                    std::fprintf(stderr, "[rt] pso: --precompile: %s: %s\n", e.name.c_str(), why);
                };
                const VkPipelineLayout layout = layouts[e.binding_count ? 1 : 0];
                if (!layout) {
                    fail("no pipeline layout (set-0 bindings without a bindless set)");
                    continue;
                }
                const auto words = library->spirv_shared(e);
                if (!words || words->empty()) {
                    fail("its .spv is missing or not SPIR-V");
                    continue;
                }
                // A module of several MiB takes the driver minutes and much memory: the memory guard alone limits
                // how many run at once (one at a time left 45 GB idle on a 64 GB PC).
                Guard::Ticket ticket;
                memory.reserve(ticket, words->size(), e.name, nullptr);
                if (pl6::precompile::stop_requested().load()) return;  // stopped while it waited
                const bool giant = words->size() >= pl6::precompile::giant_words();
                pl6::precompile::progress().start_one(giant);
                struct Ended {
                    bool giant;
                    ~Ended() { pl6::precompile::progress().end_one(giant); }
                } ended{giant};
                VkShaderModule module = VK_NULL_HANDLE;
                if (state_.create_module(words->data(), words->size(), module) != VK_SUCCESS) {
                    fail("vkCreateShaderModule failed");
                    continue;
                }
                VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
                stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                stage.module = module;
                stage.pName = "main";
                VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required{};
                pl6::apply_subgroup_request(pl6::decide_subgroup_size(e, state_.info.subgroup), required, stage);
                VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                info.stage = stage;
                info.layout = layout;
                const pl6::pso_journal::ModuleRecord record{
                    {pl6::pso_journal::hash_words(*words), std::uint32_t(words->size())}, e.name, {}};
                const pl6::pso_journal::LayoutKey layout_key{
                    VK_SHADER_STAGE_COMPUTE_BIT, 0, std::uint32_t(sizeof(pl6::ShaderUserData)), e.binding_count != 0};
                std::optional<pl6::pso_journal::Key> key;
                if (state_.pso_keys()) key = pl6::pso_journal::capture_compute(info, record.ref, layout_key);
                const auto started = std::chrono::steady_clock::now();
                const VkPipeline pipeline = state_.obtain_pipeline(key, std::span(&record, 1), [&] {
                    VkPipeline made = VK_NULL_HANDLE;
                    const VkPipelineCache cache =
                        pl6::driver_calls::gate::compute_gets_cache(e.name, words->size()) ? state_.pipeline_cache()
                                                                                               : VK_NULL_HANDLE;
                    if (vk.vkCreateComputePipelines(state_.info.device, cache, 1, &info, nullptr,
                                                    &made) != VK_SUCCESS)
                        made = VK_NULL_HANDLE;
                    return made;
                });
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
                // PROJECTL6_PRECOMPILE_KEEP=1 (diagnostic): every pipeline stays alive to the end, as the game's do, to
                // measure what the driver's own VRAM does with all of them live (PROJECTL6_DRIVER_ATTRIB=1 prints it).
                static const bool keep = [] {
                    char k[4] = {};
                    return pl6_env::GetA("PROJECTL6_PRECOMPILE_KEEP", k, sizeof k) && k[0] == '1';
                }();
                if (pipeline && !keep) vk.vkDestroyPipeline(state_.info.device, pipeline, nullptr);
                state_.release_module(module);
                ticket.release();
                {
                    std::lock_guard lock(counts_mutex);
                    ++(pipeline ? counts.built : counts.failed);
                    if (pipeline && ms >= 1000.0) ++counts.slow;
                    std::fprintf(stderr, "[rt] pso: --precompile: %zu/%zu %s (%zu words%s): %.0f ms%s; working set "
                                         "%llu MiB, committed %llu MiB\n",
                                 counts.built + counts.failed, targets.size(), e.name.c_str(), words->size(),
                                 e.emulated() ? ", wave64-emulated" : "", ms,
                                 !pipeline ? " FAILED" : ms >= 1000.0 ? " (compiled)" : " (cached)",
                                 (unsigned long long)working_set_mib().first, (unsigned long long)private_mib());
                    // Progress every 25 shaders and at the end: done, compiled (over 1 s), from the cache, elapsed.
                    const std::size_t done = counts.built + counts.failed;
                    if (done % 25 == 0 || done == targets.size()) {
                        const auto [ws, peak] = working_set_mib();
                        const double secs =
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                        std::fprintf(stderr, "[rt] pso: --precompile: progress %zu of %zu: %zu compiled, %zu cached, "
                                             "%zu failed, %.0f s, %.1f shaders/min; working set %llu MiB (peak %llu "
                                             "MiB), committed %llu MiB, %llu MiB free\n",
                                     done, targets.size(), counts.slow, counts.built - counts.slow, counts.failed,
                                     secs, secs > 0 ? done * 60.0 / secs : 0.0, (unsigned long long)ws,
                                     (unsigned long long)peak, (unsigned long long)private_mib(),
                                     (unsigned long long)(available_physical() >> 20));
                    }
                }
                // A stopped precompile keeps what the last periodic save had (not after every compile: a cache of
                // 1.5 GB was written whole each time).
                if (pipeline && ms >= 1000.0) state_.save_pipeline_cache(false);
                shared.unlock();
                if (recycle_on && private_mib() > ws_limit_mib) recycle();
            }
        };
        // PROJECTL6_PRECOMPILE_THREADS: default half the hardware threads, at most 8 (PROJECTL6_PRECOMPILE_USED: the hardware
        // threads, at most 16), 1 to 64 when given (the memory guard limits the giants whatever the threads).
        unsigned threads = used.on ? std::clamp(std::thread::hardware_concurrency(), 1u, 16u)
                                   : std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u);
        if (pl6_env::GetA("PROJECTL6_PRECOMPILE_THREADS", v, sizeof v) && std::strtoul(v, nullptr, 10))
            threads = std::clamp(unsigned(std::strtoul(v, nullptr, 10)), 1u, 64u);
        std::fprintf(stderr, "[rt] pso: --precompile: %u threads (PROJECTL6_PRECOMPILE_THREADS), memory budget %llu MiB "
                             "(PROJECTL6_PRECOMPILE_MEM_MB), free floor %llu MiB (PROJECTL6_PRECOMPILE_FREE_MB), %llu MiB "
                             "free now\n",
                     threads, (unsigned long long)(mem_budget >> 20), (unsigned long long)(mem_floor >> 20),
                     (unsigned long long)(available_physical() >> 20));
        std::vector<std::thread> pool;
        for (unsigned t = 1; t < threads; ++t) pool.emplace_back(work);
        work();
        for (std::thread& t : pool) t.join();
        {
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            const auto peak = working_set_mib().second;
            std::fprintf(stderr, "[rt] pso: --precompile: deferred compute on %u threads: %zu in %.0f s, %.1f "
                                 "shaders/min (%zu compiled: %.1f/min); %zu waits for memory; peak working set %llu "
                                 "MiB\n",
                         threads, counts.built + counts.failed, secs,
                         secs > 0 ? (counts.built + counts.failed) * 60.0 / secs : 0.0, counts.slow,
                         secs > 0 ? counts.slow * 60.0 / secs : 0.0, memory.waits() - waits_before,
                         (unsigned long long)peak);
        }
        for (VkPipelineLayout layout : layouts)
            if (layout) vk.vkDestroyPipelineLayout(state_.info.device, layout, nullptr);
        return counts;
    }

    // --precompile-gpl (or --precompile with PROJECTL6_GPL=1): every graphics shader of the library (VS, MS, PS)
    // compiled as its pipeline part (VS and MS: pre-rasterization, PS: fragment shader) into the parts' cache, with
    // no other stage known. A part is keyed by its shader, its subgroup request and its layout only (measured on
    // NVIDIA 621: other raster, depth, stencil and multisample state and other attachment formats find the same part
    // in 0-25 ms), so a later run links any pair of them in about a millisecond. Each part is made from a template
    // pipeline as build() makes one (the same dynamic states, viewport and rendering info), split as build()'s are.
    // A shader edited for one pair at PSO creation (ps_semantic_link, f16 halves, depth24, A8 targets) has other
    // words: the journal phase before this one compiles those pairs' parts; an unjournaled pair's edited part is
    // compiled when the title creates it (a part, not a whole pipeline).
    //   PROJECTL6_PRECOMPILE_GPL_LIST=<file>: these names (one a line) only.
    //   PROJECTL6_PRECOMPILE_GPL_STAGES=vs,ms,ps: the stages (default all three).
    //   PROJECTL6_PRECOMPILE_MAX_WORDS, PROJECTL6_PRECOMPILE_THREADS, the memory guard (PROJECTL6_PRECOMPILE_MEM_MB,
    //   PROJECTL6_PRECOMPILE_FREE_MB) as for compute.
    //   PROJECTL6_PRECOMPILE_GPL_MB: committed memory growth (MiB, default a quarter of RAM, at least 4096) past which
    //   the process saves and starts again (the driver keeps memory per compile; the parts done come back from the
    //   cache in milliseconds).
    struct GplCounts {
        std::size_t listed = 0, built = 0, failed = 0, compiled = 0;
        bool relaunch = false;
    };
    GplCounts precompile_gpl() {
        GplCounts counts;
        if (!state_.info.graphics_pipeline_library) {
            std::fprintf(stderr, "[rt] gpl: --precompile-gpl: the device has no graphics pipeline libraries "
                                 "(PROJECTL6_GPL=1 and VK_EXT_graphics_pipeline_library are needed)\n");
            return counts;
        }
        const pl6::ShaderLibrary* library = state_.library();
        if (!library) {
            std::fprintf(stderr, "[rt] gpl: --precompile-gpl: no shader library (PROJECTL6_SHADERS)\n");
            return counts;
        }
        char v[MAX_PATH] = {};
        std::set<std::string> names;
        const bool listed_only = pl6_env::GetA("PROJECTL6_PRECOMPILE_GPL_LIST", v, sizeof v) > 0;
        if (listed_only) {
            std::ifstream in(v);
            for (std::string line; std::getline(in, line);) {
                while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
                if (!line.empty()) names.insert(line);
            }
        }
        std::string stages = "vs,ms,ps";
        if (pl6_env::GetA("PROJECTL6_PRECOMPILE_GPL_STAGES", v, sizeof v)) stages = v;
        std::uint64_t max_words = ~std::uint64_t(0);
        if (pl6_env::GetA("PROJECTL6_PRECOMPILE_MAX_WORDS", v, sizeof v) && std::strtoull(v, nullptr, 10))
            max_words = std::strtoull(v, nullptr, 10);
        const bool mesh_ok = state_.info.mesh_shader;
        struct Target {
            const pl6::ShaderEntry* entry;
            std::uint64_t bytes;
            std::uint32_t rank;
        };
        std::vector<Target> targets;
        std::set<std::string> seen;
        std::size_t over_max = 0;
        library->for_each_entry([&](const pl6::ShaderEntry& e) {
            if (e.stage != "vs" && e.stage != "ps" && e.stage != "ms") return;
            if (e.stage == "ms" && !mesh_ok) return;
            if (stages.find(e.stage) == std::string::npos || seen.count(e.name)) return;
            if (listed_only && !names.count(e.name)) return;
            std::uint64_t bytes = 0;
            if (!library->file_stamp(e, &bytes)) return;  // no module file
            if (bytes / 4 > max_words) {
                ++over_max;
                return;
            }
            seen.insert(e.name);
            targets.push_back({&e, bytes, used_order_rank(e.name)});
        });
        // First the shaders runs used (used_order.txt), in that order, then the rest, the smallest first.
        std::stable_sort(targets.begin(), targets.end(), [](const Target& a, const Target& b) {
            if (a.rank != b.rank) return a.rank < b.rank;
            return a.bytes < b.bytes;
        });
        counts.listed = targets.size();
        std::uint64_t total_bytes = 0;
        for (const Target& t : targets) total_bytes += t.bytes;
        std::fprintf(stderr, "[rt] gpl: --precompile-gpl: %zu graphics shaders (%s; %.0f MiB of SPIR-V, %zu over "
                             "PROJECTL6_PRECOMPILE_MAX_WORDS) into %s\n",
                     targets.size(), stages.c_str(), total_bytes / 1048576.0, over_max,
                     reinterpret_cast<const char*>(gpl_pipeline_cache_path().u8string().c_str()));
        if (targets.empty()) return counts;

        // The layouts build() can give each stage: the push range covers the whole stage table (VS or MS, GS where
        // the device has it, PS), and set 0 is there when any stage of the pair declares bindings, so a stage
        // without bindings is made with and without it (a PS with both tables).
        auto& vk = state_.context->vk;
        const VkDevice dev = state_.info.device;
        const VkShaderStageFlags gs_bit = state_.info.features.geometryShader ? VK_SHADER_STAGE_GEOMETRY_BIT : 0;
        const VkShaderStageFlags tables[2] = {VK_SHADER_STAGE_VERTEX_BIT | gs_bit | VK_SHADER_STAGE_FRAGMENT_BIT,
                                              VK_SHADER_STAGE_MESH_BIT_EXT | gs_bit | VK_SHADER_STAGE_FRAGMENT_BIT};
        VkPipelineLayout layouts[2][2] = {};  // [mesh table][set 0]
        for (int t = 0; t < 2; ++t)
            for (int bound = 0; bound < 2; ++bound) {
                if (t == 1 && !mesh_ok) continue;
                const VkPushConstantRange push{tables[t], 0, sizeof(pl6::ShaderUserData)};
                VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
                layout_info.pushConstantRangeCount = 1;
                layout_info.pPushConstantRanges = &push;
                VkDescriptorSetLayout set0 = VK_NULL_HANDLE;
                if (bound) {
                    if (!state_.bindless) continue;
                    set0 = state_.bindless->layout();
                    layout_info.setLayoutCount = 1;
                    layout_info.pSetLayouts = &set0;
                }
                if (vk.vkCreatePipelineLayout(dev, &layout_info, nullptr, &layouts[t][bound]) != VK_SUCCESS)
                    layouts[t][bound] = VK_NULL_HANDLE;
            }

        using pl6::compile_memory::Guard;
        Guard& memory = Guard::get();
        const auto private_mib = [] {
            PROCESS_MEMORY_COUNTERS_EX pmc{};
            pmc.cb = sizeof pmc;
            return K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc),
                                           sizeof pmc)
                       ? std::uint64_t(pmc.PrivateUsage >> 20)
                       : std::uint64_t(0);
        };
        std::uint64_t growth_limit = 4096;
        {
            MEMORYSTATUSEX status{sizeof status};
            if (GlobalMemoryStatusEx(&status))
                growth_limit = std::max<std::uint64_t>(growth_limit, (status.ullTotalPhys >> 20) / 4);
        }
        if (pl6_env::GetA("PROJECTL6_PRECOMPILE_GPL_MB", v, sizeof v) && std::strtoull(v, nullptr, 10))
            growth_limit = std::strtoull(v, nullptr, 10);
        const std::uint64_t start_private = private_mib();
        std::atomic<bool> stop{false};
        std::atomic<std::size_t> next{0};
        std::mutex counts_mutex;
        const auto began = std::chrono::steady_clock::now();
        // The template's state, as build() makes it (vk/graphics_pipeline_library.h keeps each part's share).
        static constexpr VkDynamicState dynamic_states[] = {
            VK_DYNAMIC_STATE_VIEWPORT,          VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY, VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE,
            VK_DYNAMIC_STATE_STENCIL_REFERENCE, VK_DYNAMIC_STATE_BLEND_CONSTANTS};
        static constexpr VkDynamicState mesh_dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                                                 VK_DYNAMIC_STATE_STENCIL_REFERENCE,
                                                                 VK_DYNAMIC_STATE_BLEND_CONSTANTS};
        const auto work = [&] {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            for (;;) {
                if (stop.load()) return;
                const std::size_t i = next.fetch_add(1);
                if (i >= targets.size()) return;
                const pl6::ShaderEntry& e = *targets[i].entry;
                const bool pixel = e.stage == "ps", mesh = e.stage == "ms";
                const auto words = library->spirv_shared(e);
                if (!words || words->empty()) {
                    std::lock_guard lock(counts_mutex);
                    ++counts.failed;
                    std::fprintf(stderr, "[rt] gpl: --precompile-gpl: %s: its .spv is missing or not SPIR-V\n",
                                 e.name.c_str());
                    continue;
                }
                Guard::Ticket ticket;
                memory.reserve(ticket, words->size(), e.name, nullptr);
                VkShaderModule module = VK_NULL_HANDLE;
                if (state_.create_module(words->data(), words->size(), module) != VK_SUCCESS) {
                    std::lock_guard lock(counts_mutex);
                    ++counts.failed;
                    std::fprintf(stderr, "[rt] gpl: --precompile-gpl: %s: vkCreateShaderModule failed\n",
                                 e.name.c_str());
                    continue;
                }
                VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
                stage.stage = pixel  ? VK_SHADER_STAGE_FRAGMENT_BIT
                              : mesh ? VK_SHADER_STAGE_MESH_BIT_EXT
                                     : VK_SHADER_STAGE_VERTEX_BIT;
                stage.module = module;
                stage.pName = "main";
                VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required{};
                pl6::apply_subgroup_request(pl6::decide_subgroup_size(e, state_.info.subgroup), required,
                                                stage);
                VkPipelineVertexInputStateCreateInfo vertex_input{
                    VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
                VkPipelineInputAssemblyStateCreateInfo assembly{
                    VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
                assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
                viewport.viewportCount = 1;
                viewport.scissorCount = 1;
                VkPipelineRasterizationStateCreateInfo raster{
                    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
                raster.polygonMode = VK_POLYGON_MODE_FILL;
                raster.cullMode = VK_CULL_MODE_NONE;
                raster.frontFace = VK_FRONT_FACE_CLOCKWISE;
                raster.lineWidth = 1.0f;
                const VkSampleMask sample_mask = ~0u;
                VkPipelineMultisampleStateCreateInfo multisample{
                    VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
                multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
                multisample.pSampleMask = &sample_mask;
                VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
                depth.depthTestEnable = VK_TRUE;
                depth.depthWriteEnable = VK_TRUE;
                depth.depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL;
                VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
                VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
                rendering.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;
                rendering.stencilAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;
                VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
                VkGraphicsPipelineCreateInfo full{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rendering};
                full.stageCount = 1;
                full.pStages = &stage;
                full.pVertexInputState = &vertex_input;
                full.pInputAssemblyState = &assembly;
                full.pViewportState = &viewport;
                full.pRasterizationState = &raster;
                full.pMultisampleState = &multisample;
                full.pDepthStencilState = &depth;
                full.pColorBlendState = &blend;
                full.pDynamicState = &dynamic;
                full.basePipelineIndex = -1;
                const auto started = std::chrono::steady_clock::now();
                std::size_t made = 0, tried = 0;
                VkResult last = VK_SUCCESS;
                // The tables this stage is in: a PS in both (when the device has mesh shaders), VS and MS in their own.
                for (int t = 0; t < 2; ++t) {
                    if (pixel ? (t == 1 && !mesh_ok) : (t == 1) != mesh) continue;
                    const bool mesh_table = t == 1;
                    dynamic.dynamicStateCount = mesh_table ? std::uint32_t(std::size(mesh_dynamic_states))
                                                           : std::uint32_t(std::size(dynamic_states));
                    dynamic.pDynamicStates = mesh_table ? mesh_dynamic_states : dynamic_states;
                    for (int bound = e.binding_count ? 1 : 0; bound < 2; ++bound) {
                        full.layout = layouts[t][bound];
                        if (!full.layout) continue;
                        const pl6::gpl::PartInfo part(full,
                                                          pixel ? pl6::gpl::kFragment : pl6::gpl::kPreRaster);
                        VkPipeline p = VK_NULL_HANDLE;
                        ++tried;
                        last = vk.vkCreateGraphicsPipelines(dev, state_.gpl_cache(), 1, &part.info(), nullptr, &p);
                        if (last == VK_SUCCESS) {
                            ++made;
                            vk.vkDestroyPipeline(dev, p, nullptr);
                        }
                    }
                }
                state_.release_module(module);
                ticket.release();
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
                if (made) state_.gpl_since_save.fetch_add(1, std::memory_order_relaxed);
                {
                    std::lock_guard lock(counts_mutex);
                    ++(made == tried && made ? counts.built : counts.failed);
                    if (made && ms >= 1000.0) ++counts.compiled;
                    const std::size_t done = counts.built + counts.failed;
                    if (made != tried || !made || ms >= 1000.0)
                        std::fprintf(stderr, "[rt] gpl: --precompile-gpl: %zu/%zu %s (%zu words): %zu of %zu parts "
                                             "in %.0f ms%s\n",
                                     done, targets.size(), e.name.c_str(), words->size(), made, tried, ms,
                                     made != tried ? " FAILED" : "");
                    if (made != tried) std::fprintf(stderr, "[rt] gpl:   last result %d\n", int(last));
                    if (done % 100 == 0 || done == targets.size()) {
                        const double secs =
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                        std::fprintf(stderr, "[rt] gpl: --precompile-gpl: progress %zu of %zu: %zu compiled, %zu "
                                             "cached, %zu failed, %.0f s, %.1f shaders/min; committed %llu MiB, "
                                             "%llu MiB free\n",
                                     done, targets.size(), counts.compiled, counts.built - counts.compiled,
                                     counts.failed, secs, secs > 0 ? done * 60.0 / secs : 0.0,
                                     (unsigned long long)private_mib(),
                                     (unsigned long long)(Guard::available_physical() >> 20));
                    }
                }
                if (made && ms >= 1000.0) state_.save_gpl_cache(false);
                if (private_mib() > start_private + growth_limit && !stop.exchange(true)) {
                    std::lock_guard lock(counts_mutex);
                    counts.relaunch = true;
                    std::fprintf(stderr, "[rt] gpl: --precompile-gpl: committed memory %llu MiB grew past "
                                         "PROJECTL6_PRECOMPILE_GPL_MB (%llu): saving, then starting again\n",
                                 (unsigned long long)private_mib(), (unsigned long long)growth_limit);
                }
            }
        };
        unsigned threads = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u);
        if (pl6_env::GetA("PROJECTL6_PRECOMPILE_THREADS", v, sizeof v) && std::strtoul(v, nullptr, 10))
            threads = std::clamp(unsigned(std::strtoul(v, nullptr, 10)), 1u, 16u);
        std::fprintf(stderr, "[rt] gpl: --precompile-gpl: %u threads (PROJECTL6_PRECOMPILE_THREADS), memory budget "
                             "%llu MiB, restart past %llu MiB of growth (PROJECTL6_PRECOMPILE_GPL_MB)\n",
                     threads, (unsigned long long)(memory.budget() >> 20), (unsigned long long)growth_limit);
        std::vector<std::thread> pool;
        for (unsigned t = 1; t < threads; ++t) pool.emplace_back(work);
        work();
        for (std::thread& t : pool) t.join();
        state_.save_gpl_cache(true);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        std::fprintf(stderr, "[rt] gpl: --precompile-gpl: %zu of %zu shaders in %.0f s (%zu compiled, %zu from the "
                             "cache, %zu failed); parts cache %zu bytes\n",
                     counts.built + counts.failed, targets.size(), secs, counts.compiled,
                     counts.built - counts.compiled, counts.failed, state_.gpl_saved_bytes);
        for (auto& row : layouts)
            for (VkPipelineLayout layout : row)
                if (layout) vk.vkDestroyPipelineLayout(dev, layout, nullptr);
        return counts;
    }

    // --precompile: the main pipeline cache to disk now (PROJECTL6_PRECOMPILE_FLUSH_S, a stop). Safe while compiles run:
    // the cache is not externally synchronized.
    void flush_pipeline_cache() { state_.save_pipeline_cache(true); }

    // --precompile: blocks until the warm-up has gone through the journal.
    pl6::pso_store::Store::Counts wait_pso_warmup() {
        if (!state_.pso_store) return {};
        state_.pso_store->wait();
        return state_.pso_store->counts();
    }

