// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 30825-32225):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: create_vulkan_device_standalone, realtime privilege; closes namespace rt::d3d12.
// Preceded by: diag/diag_fault_scan.inc.
// Creates its own Vulkan instance and a Vulkan 1.3 device, or a 1.2 device with VK_KHR_dynamic_rendering and
// VK_KHR_synchronization2 (vulkan13_features.h). PROJECTL6_VK_VALIDATION=1 adds VK_LAYER_KHRONOS_validation.
HRESULT create_vulkan_device_standalone(REFIID riid, void** out, QueueTestSettings queue_test_settings) {
    if (!out) return E_POINTER;
    *out = nullptr;
    static const HMODULE library = LoadLibraryA("vulkan-1.dll");
    const auto get = library ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(
                                   reinterpret_cast<void*>(GetProcAddress(library, "vkGetInstanceProcAddr")))
                             : nullptr;
    if (!get) {
        std::fprintf(stderr, "[rt] d3d12: vulkan-1.dll not found\n");
        return E_FAIL;
    }
    const auto create_instance = reinterpret_cast<PFN_vkCreateInstance>(get(nullptr, "vkCreateInstance"));
    const auto enum_inst_exts = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
        get(nullptr, "vkEnumerateInstanceExtensionProperties"));
    std::vector<const char*> inst_exts;
    bool surface_maintenance1_khr = false, surface_maintenance1_ext = false;  // enabled on the instance
    bool swapchain_colorspace_enabled = false;  // VK_EXT_swapchain_colorspace on the instance
    if (enum_inst_exts) {
        std::uint32_t ext_cnt = 0;
        enum_inst_exts(nullptr, &ext_cnt, nullptr);
        std::vector<VkExtensionProperties> available(ext_cnt);
        enum_inst_exts(nullptr, &ext_cnt, available.data());
        bool has_surface = false, has_win32 = false, has_caps2 = false;
        for (const auto& e : available) {
            if (!std::strcmp(e.extensionName, VK_KHR_SURFACE_EXTENSION_NAME)) has_surface = true;
            if (!std::strcmp(e.extensionName, VK_KHR_WIN32_SURFACE_EXTENSION_NAME)) has_win32 = true;
            if (!std::strcmp(e.extensionName, VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME)) has_caps2 = true;
            if (!std::strcmp(e.extensionName, "VK_KHR_surface_maintenance1")) surface_maintenance1_khr = true;
            if (!std::strcmp(e.extensionName, "VK_EXT_surface_maintenance1")) surface_maintenance1_ext = true;
        }
        if (has_surface && has_win32) {
            inst_exts.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
            inst_exts.push_back(VK_KHR_WIN32_SURFACE_EXTENSION_NAME);
            // Lists the HDR10 (ST.2084) surface formats, which a PresentX plane in HDR10 can use (xbox_present.h); without it
            // the surface only offers sRGB-nonlinear ones.
            for (const auto& e : available)
                if (!std::strcmp(e.extensionName, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME)) {
                    inst_exts.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
                    swapchain_colorspace_enabled = true;
                    break;
                }
            // The surface half of VK_*_swapchain_maintenance1 (the present modes a swapchain can switch between).
            if (has_caps2 && (surface_maintenance1_khr || surface_maintenance1_ext)) {
                inst_exts.push_back(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
                if (surface_maintenance1_khr) inst_exts.push_back("VK_KHR_surface_maintenance1");
                if (surface_maintenance1_ext) inst_exts.push_back("VK_EXT_surface_maintenance1");
            } else {
                surface_maintenance1_khr = surface_maintenance1_ext = false;
            }
        } else {
            surface_maintenance1_khr = surface_maintenance1_ext = false;
        }
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "projectl6rt";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &app;
    const char* layer = "VK_LAYER_KHRONOS_validation";
    const VkValidationFeatureEnableEXT sync_validation = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
    VkValidationFeaturesEXT validation_features{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
    validation_features.enabledValidationFeatureCount = 1;
    validation_features.pEnabledValidationFeatures = &sync_validation;
    char validation[8] = {};
    size_t length = 0;
    if (pl6_env::getenv_s(&length, validation, "PROJECTL6_VK_VALIDATION") == 0 && length > 1 && validation[0] != '0') {
        // Ask for the layer only when the loader lists it, and say so when it does not: an instance that cannot be
        // made because of a missing layer left the caller with "Vulkan unavailable" and no hint that validation was
        // the cause. Wine does not list the Linux loader's layers to the program and refuses an explicit request for
        // one, so there only VK_INSTANCE_LAYERS (which Wine keeps out of the program's environment) loads it.
        bool layer_listed = false;
        if (const auto enumerate_layers = reinterpret_cast<PFN_vkEnumerateInstanceLayerProperties>(
                get(nullptr, "vkEnumerateInstanceLayerProperties"))) {
            std::uint32_t layer_count = 0;
            enumerate_layers(&layer_count, nullptr);
            std::vector<VkLayerProperties> layers(layer_count);
            if (layer_count && enumerate_layers(&layer_count, layers.data()) >= VK_SUCCESS)
                for (std::uint32_t i = 0; i < layer_count; ++i)
                    layer_listed = layer_listed || std::strcmp(layers[i].layerName, layer) == 0;
        }
        if (layer_listed) {
            instance_info.pNext = &validation_features;
            instance_info.enabledLayerCount = 1;
            instance_info.ppEnabledLayerNames = &layer;
        } else {
            std::fprintf(stderr,
                         "[rt] d3d12: PROJECTL6_VK_VALIDATION is set but %s is not listed by the Vulkan loader "
                         "(install the Vulkan SDK; under Wine set VK_INSTANCE_LAYERS=%s instead)\n",
                         layer, layer);
            return E_FAIL;
        }
    }
    // VK_EXT_debug_utils when the loader has it, for the game's debug markers (PIX events) in RenderDoc and the like.
    const char* debug_utils = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    bool has_debug_utils = false;
    if (const auto enumerate = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
            get(nullptr, "vkEnumerateInstanceExtensionProperties"))) {
        std::uint32_t extension_count = 0;
        enumerate(nullptr, &extension_count, nullptr);
        std::vector<VkExtensionProperties> extensions(extension_count);
        enumerate(nullptr, &extension_count, extensions.data());
        for (const auto& e : extensions) has_debug_utils = has_debug_utils || std::strcmp(e.extensionName, debug_utils) == 0;
    }
    // One list: the surface extensions above (for DXGI presentation) and debug utils both go on the instance.
    const bool instance_has_surface = !inst_exts.empty();
    if (has_debug_utils) inst_exts.push_back(debug_utils);
    if (rt::ffx_hook::env_on("PROJECTL6_DLSS")) {  // the instance extensions NGX asks for (vulkan_dlss.h)
        std::vector<VkExtensionProperties> offered;
        if (const auto enumerate = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
                get(nullptr, "vkEnumerateInstanceExtensionProperties"))) {
            std::uint32_t n = 0;
            enumerate(nullptr, &n, nullptr);
            offered.resize(n);
            enumerate(nullptr, &n, offered.data());
            offered.resize(n);
        }
        pl6::dlss_instance_extensions(inst_exts, offered);
    }
    instance_info.enabledExtensionCount = static_cast<std::uint32_t>(inst_exts.size());
    instance_info.ppEnabledExtensionNames = inst_exts.empty() ? nullptr : inst_exts.data();
    OwnedRuntime owned{};
    if (create_instance(&instance_info, nullptr, &owned.instance) != VK_SUCCESS) {
        std::fprintf(stderr, "[rt] d3d12: vkCreateInstance (Vulkan 1.3) failed\n");
        return E_FAIL;
    }
    owned.destroy_instance = reinterpret_cast<PFN_vkDestroyInstance>(get(owned.instance, "vkDestroyInstance"));
    // PROJECTL6_VA_HISTORY: the messenger that receives the address-binding reports (the device enables
    // VK_EXT_device_address_binding_report below when the driver has it). It lives as long as the instance.
    static bool va_messenger = false;
    if (has_debug_utils && pl6_on("PROJECTL6_VA_HISTORY")) {
        {
            Pl6VaHistory& h = pl6_va_history();
            std::lock_guard lock(h.mutex);
            if (h.ring.empty()) h.ring.resize(Pl6VaHistory::kRing);  // before any callback: it never allocates
        }
        const auto create_messenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            get(owned.instance, "vkCreateDebugUtilsMessengerEXT"));
        VkDebugUtilsMessengerCreateInfoEXT mi{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT;
        mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT;
        mi.pfnUserCallback = pl6_va_binding;
        VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
        va_messenger = create_messenger &&
                       create_messenger(owned.instance, &mi, nullptr, &messenger) == VK_SUCCESS;
        if (!va_messenger)
            std::fprintf(stderr, "[rt] vulkan: PROJECTL6_VA_HISTORY: the debug-utils messenger could not be made\n");
    }
    const auto fail = [&](const char* why) {
        std::fprintf(stderr, "[rt] d3d12: %s\n", why);
        owned.destroy_instance(owned.instance, nullptr);
        return E_FAIL;
    };

#define PROJECTL6_INSTANCE(name) const auto name = reinterpret_cast<PFN_##name>(get(owned.instance, #name))
    PROJECTL6_INSTANCE(vkEnumeratePhysicalDevices);
    PROJECTL6_INSTANCE(vkGetPhysicalDeviceProperties);
    PROJECTL6_INSTANCE(vkGetPhysicalDeviceQueueFamilyProperties);
    PROJECTL6_INSTANCE(vkGetPhysicalDeviceFeatures2);
    PROJECTL6_INSTANCE(vkGetPhysicalDeviceProperties2);
    PROJECTL6_INSTANCE(vkEnumerateDeviceExtensionProperties);
    PROJECTL6_INSTANCE(vkCreateDevice);
    PROJECTL6_INSTANCE(vkGetDeviceProcAddr);
#undef PROJECTL6_INSTANCE
    std::uint32_t count = 0;
    vkEnumeratePhysicalDevices(owned.instance, &count, nullptr);
    std::vector<VkPhysicalDevice> physicals(count);
    vkEnumeratePhysicalDevices(owned.instance, &count, physicals.data());
    VulkanDeviceInfo info{};
    info.get_instance_proc = get;
    info.instance = owned.instance;
    info.separate_depth_stencil_layouts = true;
    info.debug_utils = has_debug_utils;
    VkPhysicalDeviceProperties chosen{};
    bool chosen_bc = false;
    VkPhysicalDeviceFeatures chosen_features{};
    VkPhysicalDeviceVulkan12Features chosen12{};
    bool chosen_draw_params = false;
    pl6::Vulkan13Features v13, candidate13;
    // The first usable device of the highest vulkan_device_rank: a native driver over Microsoft's Dozen (which says
    // it is a discrete GPU, #915), then discrete over integrated; the test harnesses (vk_device_pick.h) pick the same.
    int chosen_rank = -1;
    for (VkPhysicalDevice candidate : physicals) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(candidate, &props);
        if (!pl6::vulkan_device_wanted(props.deviceName)) continue;
        candidate13.query(candidate, props.apiVersion, vkGetPhysicalDeviceFeatures2, vkEnumerateDeviceExtensionProperties);
        if (!candidate13.usable()) continue;
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f11};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
        vkGetPhysicalDeviceFeatures2(candidate, &features);
        const bool bc = features.features.textureCompressionBC;
        const bool draw_params = f11.shaderDrawParameters;
        if (!f12.timelineSemaphore || !f12.separateDepthStencilLayouts || !f12.bufferDeviceAddress) continue;
        std::uint32_t family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, families.data());
        for (std::uint32_t i = 0; i < family_count; ++i) {
            if (!(families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
            if (const int rank = pl6::vulkan_device_rank(static_cast<int>(props.deviceType), props.vendorID);
                rank > chosen_rank) {
                chosen_rank = rank;
                info.physical = candidate;
                info.queue_family = i;
                chosen = props;
                chosen_bc = bc;
                chosen_features = features.features;
                chosen12 = f12;
                chosen_draw_params = draw_params;
                v13.choose(candidate13);
            }
            break;
        }
    }
    if (!info.physical)
        return fail(pl6::vulkan_device_filter().empty()
                        ? "no Vulkan 1.3 GPU (or 1.2 with VK_KHR_dynamic_rendering and VK_KHR_synchronization2) with "
                          "dynamicRendering, synchronization2, timelineSemaphore and separateDepthStencilLayouts"
                        : "no GPU named by PROJECTL6_VK_DEVICE has Vulkan 1.3 (or 1.2 with VK_KHR_dynamic_rendering and "
                          "VK_KHR_synchronization2) with dynamicRendering, synchronization2, timelineSemaphore and "
                          "separateDepthStencilLayouts");
    if (!v13.core)
        std::fprintf(stderr, "[rt] d3d12: Vulkan 1.2 device: dynamicRendering and synchronization2 through their KHR "
                             "extensions; %s\n",
                     v13.extended_dynamic_state ? "extended dynamic state through VK_EXT_extended_dynamic_state(2)"
                                                : "no extended dynamic state, so no graphics pipelines");

    // VK_EXT_conditional_rendering for SetPredication, VK_KHR_swapchain for DXGI presentation, and optional
    // VK_KHR_acceleration_structure + VK_KHR_ray_query for hardware BVH builds (BLAS + TLAS).
    VkPhysicalDeviceConditionalRenderingFeaturesEXT conditional{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT};
    bool has_swapchain = false;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR rq_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceMeshShaderFeaturesEXT mesh_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    {
        std::uint32_t extension_count = 0;
        vkEnumerateDeviceExtensionProperties(info.physical, nullptr, &extension_count, nullptr);
        std::vector<VkExtensionProperties> extensions(extension_count);
        vkEnumerateDeviceExtensionProperties(info.physical, nullptr, &extension_count, extensions.data());
        bool has_as = false, has_dho = false, has_rq = false;
        for (const auto& e : extensions) {
            if (!std::strcmp(e.extensionName, VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME)) {
                VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &conditional};
                vkGetPhysicalDeviceFeatures2(info.physical, &features);
                info.conditional_rendering = conditional.conditionalRendering == VK_TRUE;
            } else if (!std::strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
                has_swapchain = true;
            } else if (!std::strcmp(e.extensionName, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)) {
                has_as = true;
            } else if (!std::strcmp(e.extensionName, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)) {
                has_dho = true;
            } else if (!std::strcmp(e.extensionName, VK_KHR_RAY_QUERY_EXTENSION_NAME)) {
                has_rq = true;
            } else if (!std::strcmp(e.extensionName, VK_EXT_MESH_SHADER_EXTENSION_NAME)) {
                VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &mesh_features};
                vkGetPhysicalDeviceFeatures2(info.physical, &features);
                info.mesh_shader = mesh_features.meshShader == VK_TRUE;
            }
        }
        if (!info.mesh_shader)
            std::fprintf(stderr, "[rt] d3d12: the GPU has no VK_EXT_mesh_shader: mesh-shader PSOs are unsupported\n");
        if (has_as && has_dho && has_rq && chosen12.bufferDeviceAddress) {
            as_features.pNext = &rq_features;
            VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &as_features};
            vkGetPhysicalDeviceFeatures2(info.physical, &features);
            info.ray_tracing = as_features.accelerationStructure == VK_TRUE && rq_features.rayQuery == VK_TRUE;
        }
        // The game's translated RT shaders read XDXR BVH4 records, which a VkAccelerationStructureKHR is not
        // (docs/d3d12_vulkan.md 4.8): build those, unless PROJECTL6_RT_AS=khr asks for #743's KHR builds instead.
        char rt_as[8] = {};
        std::size_t rt_as_length = 0;
        const bool khr = pl6_env::getenv_s(&rt_as_length, rt_as, "PROJECTL6_RT_AS") == 0 && rt_as_length > 1 &&
                         std::strcmp(rt_as, "khr") == 0;
        if (!khr && chosen12.bufferDeviceAddress) {
            info.xdxr_acceleration_structures = true;
            info.ray_tracing = false;  // no KHR extensions: AS resources keep their console VAs
        }
        if (!info.conditional_rendering)
            std::fprintf(stderr, "[rt] d3d12: the GPU has no VK_EXT_conditional_rendering: SetPredication is unsupported\n");
    }
    VkPhysicalDeviceConditionalRenderingFeaturesEXT enable_conditional{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT};
    enable_conditional.conditionalRendering = VK_TRUE;
    VkPhysicalDeviceRayQueryFeaturesKHR enable_rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    enable_rq.rayQuery = VK_TRUE;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR enable_as{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    enable_as.accelerationStructure = VK_TRUE;

    // Only meshShader: the game has no amplification (task) shaders, and multiview and shading-rate mesh features
    // are not used.
    VkPhysicalDeviceMeshShaderFeaturesEXT enable_mesh{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    enable_mesh.meshShader = VK_TRUE;

    void* ext_chain = nullptr;
    if (info.mesh_shader) {
        enable_mesh.pNext = ext_chain;
        ext_chain = &enable_mesh;
    }
    if (info.ray_tracing) {
        enable_rq.pNext = ext_chain;
        enable_as.pNext = &enable_rq;
        ext_chain = &enable_as;
    }
    if (info.conditional_rendering) {
        enable_conditional.pNext = ext_chain;
        ext_chain = &enable_conditional;
    }

    // Subgroup size control: a pipeline stage asks for the size its shader was translated for (vk/subgroup_size.h).
    pl6::query_subgroup_size_caps(vkGetPhysicalDeviceProperties2, info.physical, v13.subgroup_size_control,
                                      v13.compute_full_subgroups, info.subgroup);
    // Translated vertex shaders read BaseVertex / BaseInstance (SPIR-V DrawParameters) to give v0 / v3 the
    // hardware's zero-based vertex and instance ids (docs/design.md, Inputs and outputs).
    VkPhysicalDeviceVulkan11Features enable11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                                              v13.enable(ext_chain)};
    g_pipeline_cache_control.store(v13.core && v13.pipeline_cache_control);
    enable11.shaderDrawParameters = chosen_draw_params ? VK_TRUE : VK_FALSE;
    if (!chosen_draw_params) std::fprintf(stderr, "[rt] d3d12: the GPU has no shaderDrawParameters\n");
    VkPhysicalDeviceVulkan12Features enable12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &enable11};
    enable12.timelineSemaphore = VK_TRUE;
    enable12.separateDepthStencilLayouts = VK_TRUE;
    info.buffer_device_address = chosen12.bufferDeviceAddress == VK_TRUE;
    enable12.bufferDeviceAddress = info.buffer_device_address ? VK_TRUE : VK_FALSE;
    info.storage_buffer_8bit = chosen12.storageBuffer8BitAccess == VK_TRUE;
    enable12.storageBuffer8BitAccess = info.storage_buffer_8bit;
    // Where the GPU has them: what the bindless set 0 needs (VulkanDeviceInfo::bindless), and the sampler features
    // D3D12 samplers can ask for.
    info.bindless = chosen12.runtimeDescriptorArray && chosen_features.shaderSampledImageArrayDynamicIndexing &&
                    chosen_features.shaderStorageImageArrayDynamicIndexing &&
                    chosen12.descriptorBindingSampledImageUpdateAfterBind &&
                    chosen12.descriptorBindingStorageImageUpdateAfterBind &&
                    chosen12.descriptorBindingStorageBufferUpdateAfterBind;
    info.bindless_partially_bound = info.bindless && chosen12.descriptorBindingPartiallyBound;
    info.sampler_anisotropy = chosen_features.samplerAnisotropy;
    info.sampler_mirror_clamp_to_edge = chosen12.samplerMirrorClampToEdge;
    info.sampler_filter_minmax = chosen12.samplerFilterMinmax;
    enable12.runtimeDescriptorArray = info.bindless;
    enable12.descriptorBindingSampledImageUpdateAfterBind = info.bindless;
    enable12.descriptorBindingStorageImageUpdateAfterBind = info.bindless;
    enable12.descriptorBindingStorageBufferUpdateAfterBind = info.bindless;
    enable12.descriptorBindingPartiallyBound = info.bindless_partially_bound;
    enable12.samplerMirrorClampToEdge = info.sampler_mirror_clamp_to_edge;
    enable12.samplerFilterMinmax = info.sampler_filter_minmax;
    info.shader_output_layer = chosen12.shaderOutputLayer == VK_TRUE;
    info.shader_output_viewport_index = chosen12.shaderOutputViewportIndex == VK_TRUE;
    enable12.shaderOutputLayer = info.shader_output_layer;
    enable12.shaderOutputViewportIndex = info.shader_output_viewport_index;
    if (!info.bindless)
        std::fprintf(stderr, "[rt] d3d12: the GPU lacks a descriptor-indexing feature the bindless set needs\n");
    enable12.bufferDeviceAddress = VK_TRUE;
    info.buffer_device_address = true;
    std::uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(info.physical, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(info.physical, &family_count, families.data());
    const std::uint32_t queue_cap = max_queues_per_family(queue_test_settings);
    const std::uint32_t command_queue_count = std::min(queue_cap, families[info.queue_family].queueCount);
    std::vector<float> priorities(16, 1.0f);
    std::vector<VkDeviceQueueCreateInfo> queue_infos;
    {
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = info.queue_family;
        q.queueCount = command_queue_count;
        q.pQueuePriorities = priorities.data();
        queue_infos.push_back(q);
    }
    const auto preferred = pl6::pick_queue_families(families, info.queue_family);
    // D3D12 permits UpdateTileMappings on DIRECT, COMPUTE and COPY queues. Vulkan requires
    // VK_QUEUE_SPARSE_BINDING_BIT on the VkQueue passed to vkQueueBindSparse. A dedicated
    // async family without that capability cannot implement all D3D12 queue operations;
    // fall back to the graphics family when sparse buffers are supported. QueueKind still
    // enforces the D3D12 COPY/COMPUTE stage restrictions on the more capable family.
    const bool sparse_buffers = chosen_features.sparseBinding && chosen_features.sparseResidencyBuffer &&
                                chosen_features.sparseResidencyAliased;
    auto picked = pl6::sparse_capable_queue_families(families, preferred, sparse_buffers);
    if (graphics_family_only(queue_test_settings)) picked = {info.queue_family, info.queue_family, info.queue_family};
    std::uint32_t compute_count = 0, copy_count = 0;
    if (picked.compute != info.queue_family) {
        info.compute_family = picked.compute;
        compute_count = std::min(queue_cap, families[picked.compute].queueCount);
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = picked.compute;
        q.queueCount = compute_count;
        q.pQueuePriorities = priorities.data();
        queue_infos.push_back(q);
    }
    if (picked.copy != info.queue_family) {
        info.copy_family = picked.copy;
        if (picked.copy != picked.compute) {
            copy_count = std::min(queue_cap, families[picked.copy].queueCount);
            VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
            q.queueFamilyIndex = picked.copy;
            q.queueCount = copy_count;
            q.pQueuePriorities = priorities.data();
            queue_infos.push_back(q);
        }
    }
    VkPhysicalDeviceFeatures enable{};
    enable.sparseBinding = chosen_features.sparseBinding;
    enable.sparseResidencyBuffer = chosen_features.sparseResidencyBuffer;
    enable.sparseResidencyImage2D = chosen_features.sparseResidencyImage2D;
    enable.sparseResidencyAliased = chosen_features.sparseResidencyAliased;
    info.texture_compression_bc = chosen_bc;
    enable.textureCompressionBC = chosen_bc ? VK_TRUE : VK_FALSE;  // the game's textures are BC1-7
    enable.shaderSampledImageArrayDynamicIndexing = info.bindless;
    enable.shaderStorageImageArrayDynamicIndexing = info.bindless;
    if (!chosen_features.shaderInt64)
        std::fprintf(stderr, "[rt] d3d12: the GPU has no shaderInt64; translated shaders (all declare Int64) will not load\n");
    enable.samplerAnisotropy = info.sampler_anisotropy;
    enable.occlusionQueryPrecise = chosen_features.occlusionQueryPrecise;  // exact D3D12 occlusion counts
    enable.pipelineStatisticsQuery = chosen_features.pipelineStatisticsQuery;
    info.occlusion_query_precise = chosen_features.occlusionQueryPrecise == VK_TRUE;
    info.pipeline_statistics_query = chosen_features.pipelineStatisticsQuery == VK_TRUE;
    if (!chosen_bc) std::fprintf(stderr, "[rt] d3d12: the GPU has no BC texture support\n");
    const char* conditional_extension = VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME;

    // Optional: VK_EXT_host_image_copy lets WriteToSubresource/ReadFromSubresource copy on the CPU.
    std::uint32_t extension_count = 0;
    vkEnumerateDeviceExtensionProperties(info.physical, nullptr, &extension_count, nullptr);
    std::vector<VkExtensionProperties> extensions(extension_count);
    vkEnumerateDeviceExtensionProperties(info.physical, nullptr, &extension_count, extensions.data());
    info.conservative_rasterization = std::any_of(extensions.begin(), extensions.end(), [](const auto& e) {
        return std::strcmp(e.extensionName, VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME) == 0;
    });
    const bool has_host_image_copy = std::any_of(extensions.begin(), extensions.end(), [](const auto& e) {
        return std::strcmp(e.extensionName, VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME) == 0;
    });
    VkPhysicalDeviceImageViewMinLodFeaturesEXT min_lod{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT};
    if (std::any_of(extensions.begin(), extensions.end(), [](const auto& e) {
            return std::strcmp(e.extensionName, VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME) == 0;
        })) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &min_lod};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        info.image_view_min_lod = min_lod.minLod == VK_TRUE;
        if (info.image_view_min_lod) {
            min_lod.pNext = *v13.next();
            *v13.next() = &min_lod;
        }
    }
    const char* divisor_extension = nullptr;
    for (const char* name :
         {VK_KHR_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME, VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME}) {
        if (std::any_of(extensions.begin(), extensions.end(),
                        [&](const auto& e) { return std::strcmp(e.extensionName, name) == 0; })) {
            divisor_extension = name;
            break;
        }
    }
    VkPhysicalDeviceVertexAttributeDivisorFeaturesKHR divisor_khr{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR};
    VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT divisor_ext{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT};
    if (divisor_extension) {
        const bool is_khr = std::strcmp(divisor_extension, VK_KHR_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME) == 0;
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                                        is_khr ? static_cast<void*>(&divisor_khr) : static_cast<void*>(&divisor_ext)};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        info.vertex_attribute_divisor =
            (is_khr ? divisor_khr.vertexAttributeInstanceRateDivisor : divisor_ext.vertexAttributeInstanceRateDivisor) ==
            VK_TRUE;
        if (info.vertex_attribute_divisor) {
            if (is_khr) {
                divisor_khr.pNext = *v13.next();
                *v13.next() = &divisor_khr;
            } else {
                divisor_ext.pNext = *v13.next();
                *v13.next() = &divisor_ext;
            }
        }
    }
    VkPhysicalDeviceHostImageCopyFeaturesEXT host_copy{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES_EXT};
    if (has_host_image_copy) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &host_copy};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
    }
    const char* host_image_copy_name = VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME;
    info.host_image_copy = has_host_image_copy && host_copy.hostImageCopy;
    if (info.host_image_copy) {
        host_copy.pNext = *v13.next();  // after the conditional rendering features, if any
        *v13.next() = &host_copy;
    } else {
        std::fprintf(stderr, "[rt] d3d12: no VK_EXT_host_image_copy; CPU texture copies use a staging submit\n");
    }

    // The pixel-shader extensions translated shaders can declare (VulkanDeviceInfo::fragment_shader_barycentric and
    // the two after it). Each is queried, and enabled with its feature where the GPU has it.
    const auto has_device_extension = [&](const char* name) {
        return std::any_of(extensions.begin(), extensions.end(),
                           [&](const auto& e) { return std::strcmp(e.extensionName, name) == 0; });
    };
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR barycentric{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
    if (has_device_extension(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME)) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &barycentric};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        info.fragment_shader_barycentric = barycentric.fragmentShaderBarycentric == VK_TRUE;
        if (info.fragment_shader_barycentric) {
            barycentric.pNext = *v13.next();
            *v13.next() = &barycentric;
        }
    }
    VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT interlock{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT};
    if (has_device_extension(VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME)) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &interlock};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        info.fragment_shader_interlock = interlock.fragmentShaderPixelInterlock == VK_TRUE;
        if (info.fragment_shader_interlock) {
            interlock.fragmentShaderSampleInterlock = VK_FALSE;  // the translator only declares the pixel interlock
            interlock.fragmentShaderShadingRateInterlock = VK_FALSE;
            interlock.pNext = *v13.next();
            *v13.next() = &interlock;
        }
    }
#ifdef VK_KHR_MAINTENANCE_8_EXTENSION_NAME
    VkPhysicalDeviceMaintenance8FeaturesKHR maintenance8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR};
    if (has_device_extension(VK_KHR_MAINTENANCE_8_EXTENSION_NAME)) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &maintenance8};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        info.maintenance8 = maintenance8.maintenance8 == VK_TRUE;
        if (info.maintenance8) {
            maintenance8.pNext = *v13.next();
            *v13.next() = &maintenance8;
        }
    }
#endif

#ifdef VK_KHR_SHADER_FMA_EXTENSION_NAME
    // VK_KHR_shader_fma: OpFmaKHR is a single-rounding multiply-add in SPIR-V (GLSL.std.450 Fma may round twice).
    // Translated shaders built with `rdna2spirv.py --fma khr` need it (index capability FMAKHR, feature
    // shaderFmaFloat32); when it is missing they must not be created, so use `--fma glsl` there.
    VkPhysicalDeviceShaderFmaFeaturesKHR shader_fma{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR};
    if (std::any_of(extensions.begin(), extensions.end(), [](const auto& e) {
            return std::strcmp(e.extensionName, VK_KHR_SHADER_FMA_EXTENSION_NAME) == 0;
        })) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &shader_fma};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        info.shader_fma = shader_fma.shaderFmaFloat32 == VK_TRUE;
        if (info.shader_fma) {
            shader_fma.pNext = *v13.next();
            *v13.next() = &shader_fma;
        }
    }
#endif
    VkPhysicalDeviceShaderClockFeaturesKHR shader_clock{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    if (has_device_extension(VK_KHR_SHADER_CLOCK_EXTENSION_NAME)) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &shader_clock};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        info.shader_subgroup_clock = shader_clock.shaderSubgroupClock == VK_TRUE;
        info.shader_device_clock = shader_clock.shaderDeviceClock == VK_TRUE;
        if (info.shader_subgroup_clock || info.shader_device_clock) {
            shader_clock.pNext = *v13.next();
            *v13.next() = &shader_clock;
        }
    }
    // What graphics PSOs may ask for: different blend state per render target, wireframe, a depth-bias clamp and
    // SRC1 blend factors. Enabled where the GPU has them; a PSO that needs a missing one is refused.
    enable.independentBlend = chosen_features.independentBlend;
    // Out-of-range vertex fetches and buffer descriptor reads return zero instead of reading past the buffer: a UI
    // draw (Scaleform $VTexTGCxformDither + _FTexTGCxformEAlphaDither) read past the end of its vertex buffer's
    // import into the next, unimported host region and lost the device ~30 s after the language screen
    // (VK_EXT_device_fault + VK_NV_device_diagnostic_checkpoints). PROJECTL6_ROBUST=0 turns it off.
    {
        char v[4] = {};
        const bool off = pl6_env::GetA("PROJECTL6_ROBUST", v, sizeof v) && v[0] == '0';
        enable.robustBufferAccess = off ? VK_FALSE : chosen_features.robustBufferAccess;
        if (enable.robustBufferAccess) std::fprintf(stderr, "[rt] vulkan: robustBufferAccess on\n");
    }
    enable.fillModeNonSolid = chosen_features.fillModeNonSolid;
    enable.depthBiasClamp = chosen_features.depthBiasClamp;
    enable.dualSrcBlend = chosen_features.dualSrcBlend;
    enable.logicOp = chosen_features.logicOp;
    enable.depthClamp = chosen_features.depthClamp;
    enable.depthBounds = chosen_features.depthBounds;  // PROJECTL6_DEPTH_BOUNDS (stream PSOs of slot 86)
    enable.geometryShader = chosen_features.geometryShader;  // translated geometry shaders (195 in the corpus)
    // What translated shaders declare (the index's `features`): 64-bit integers in most of the corpus (25,803 of
    // 26,503 entries), doubles, 16-bit integers, clip and cull distances in a few vertex shaders, image stores
    // without a format (StorageImageWriteWithoutFormat), gather offsets (ImageGatherExtended) and LOD-clamped samples
    // (MinLod), and the layer or viewport a vertex shader writes (above, in Vulkan 1.2). Enabled where the GPU has
    // them; without one, vkCreateShaderModule reports the capability (VUID-...-pCode-08740).
    enable.shaderInt64 = chosen_features.shaderInt64;
    enable.shaderFloat64 = chosen_features.shaderFloat64;
    enable.shaderInt16 = chosen_features.shaderInt16;
    enable.shaderClipDistance = chosen_features.shaderClipDistance;
    enable.shaderCullDistance = chosen_features.shaderCullDistance;
    enable.shaderStorageImageWriteWithoutFormat = chosen_features.shaderStorageImageWriteWithoutFormat;
    enable.shaderStorageImageReadWithoutFormat = chosen_features.shaderStorageImageReadWithoutFormat;
    enable.shaderImageGatherExtended = chosen_features.shaderImageGatherExtended;
    enable.shaderResourceMinLod = chosen_features.shaderResourceMinLod;
    // A translated pixel shader that stores to an image or does an image atomic declares that storage image without
    // NonWritable (1,018 of the corpus's 1,038 image-atomic shaders are pixel shaders), and Vulkan allows that outside
    // a compute shader only with these two features: fragmentStoresAndAtomics for the pixel stage,
    // vertexPipelineStoresAndAtomics for vertex and geometry shaders. Enabled where the GPU has them; a graphics PSO
    // whose shader needs a missing one is refused (PipelineState::create_graphics).
    enable.fragmentStoresAndAtomics = chosen_features.fragmentStoresAndAtomics;
    enable.vertexPipelineStoresAndAtomics = chosen_features.vertexPipelineStoresAndAtomics;
    info.features = enable;

    // GetClockCalibration reads both clocks at once with calibrated timestamps (KHR, or the older EXT).
    const char* calibrated = nullptr;
    for (const char* name :
         {VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME, VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME}) {
        for (const auto& extension : extensions)
            if (std::strcmp(extension.extensionName, name) == 0) calibrated = name;
        if (calibrated) break;
    }
    info.calibrated_timestamps = calibrated != nullptr;

    // Switching a vsync swapchain to IMMEDIATE or FIFO_RELAXED per present (PresentX's ImmediateThresholdPercent):
    // the KHR extension (promoted from the EXT one, same structures) with the surface extension of the same name
    // on the instance, else the EXT one. Only enabled where the instance has the surface half and the GPU the feature.
    const char* swapchain_m1_name = nullptr;
#ifdef PROJECTL6_SWAPCHAIN_MAINTENANCE1
    VkPhysicalDeviceSwapchainMaintenance1FeaturesEXT swapchain_m1{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_EXT};
    if (has_swapchain && instance_has_surface) {
        const auto device_has = [&](const char* name) {
            return std::any_of(extensions.begin(), extensions.end(),
                               [&](const auto& e) { return std::strcmp(e.extensionName, name) == 0; });
        };
        if (surface_maintenance1_khr && device_has("VK_KHR_swapchain_maintenance1"))
            swapchain_m1_name = "VK_KHR_swapchain_maintenance1";
        else if (surface_maintenance1_ext && device_has("VK_EXT_swapchain_maintenance1"))
            swapchain_m1_name = "VK_EXT_swapchain_maintenance1";
        if (swapchain_m1_name) {
            VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &swapchain_m1};
            vkGetPhysicalDeviceFeatures2(info.physical, &query);
            if (swapchain_m1.swapchainMaintenance1 == VK_TRUE) {
                swapchain_m1.pNext = *v13.next();
                *v13.next() = &swapchain_m1;
            } else {
                swapchain_m1_name = nullptr;
            }
        }
    }
#endif
    info.swapchain_maintenance1 = swapchain_m1_name != nullptr;

    // Optional: VK_EXT_custom_border_color lets samplers use custom float and integer border colours.
    const bool has_custom_border = std::any_of(extensions.begin(), extensions.end(), [](const auto& e) {
        return std::strcmp(e.extensionName, VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME) == 0;
    });
    VkPhysicalDeviceCustomBorderColorFeaturesEXT custom_border{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    if (has_custom_border) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &custom_border};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
    }
    const char* custom_border_name = VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME;
    info.custom_border_color = has_custom_border && custom_border.customBorderColors;
    info.custom_border_color_without_format = has_custom_border && custom_border.customBorderColorWithoutFormat;
    if (info.custom_border_color) {
        custom_border.pNext = *v13.next();   // where later feature structs go since #1706
        *v13.next() = &custom_border;
    } else {
        std::fprintf(stderr,
                     "[rt] d3d12: no VK_EXT_custom_border_color; custom sampler border colours fall back to transparent black\n");
    }

    // Optional: VK_EXT_external_memory_host lets OpenExistingHeapFromAddress import the caller's committed memory as
    // the heap's backing, so the GPU reads what the CPU writes there without a copy.
    if (std::any_of(extensions.begin(), extensions.end(), [](const auto& e) {
            return std::strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0;
        })) {
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_memory{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &host_memory};
        vkGetPhysicalDeviceProperties2(info.physical, &properties);
        info.host_pointer_alignment = host_memory.minImportedHostPointerAlignment;
    }

    // VK_EXT_device_fault, so a lost device reports the faulting address: on by default where the driver has it (the
    // feature costs nothing until the device is lost); PROJECTL6_DEVICE_FAULT=0 turns it off. PROJECTL6_DEVICE_FAULT=1
    // adds VK_NV_device_diagnostic_checkpoints below (a checkpoint per pipeline bind, copy and indirect command,
    // which costs a little per command).
    static VkPhysicalDeviceFaultFeaturesEXT fault_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
    bool device_fault = false;
    bool checkpoints_wanted = false;
    {
        char v[4] = {};
        const bool set = pl6_env::GetA("PROJECTL6_DEVICE_FAULT", v, sizeof v) > 0;
        checkpoints_wanted = set && v[0] == '1';
        if (!(set && v[0] == '0') &&
            std::any_of(extensions.begin(), extensions.end(), [](const auto& e) {
                return std::strcmp(e.extensionName, VK_EXT_DEVICE_FAULT_EXTENSION_NAME) == 0;
            })) {
            VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &fault_features};
            vkGetPhysicalDeviceFeatures2(info.physical, &query);
            if (fault_features.deviceFault) {
                fault_features.pNext = *v13.next();
                *v13.next() = &fault_features;
                device_fault = true;
            }
        }
    }

    // PROJECTL6_VA_HISTORY: VK_EXT_device_address_binding_report, so the messenger made with the instance hears every GPU
    // address range bound and unbound (pl6_va_binding; printed by the device-fault report).
    static VkPhysicalDeviceAddressBindingReportFeaturesEXT binding_report{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT};
    bool address_binding_report = false;
    if (va_messenger && std::any_of(extensions.begin(), extensions.end(), [](const auto& e) {
            return std::strcmp(e.extensionName, VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME) == 0;
        })) {
        binding_report.pNext = nullptr;
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &binding_report};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        if (binding_report.reportAddressBinding) {
            binding_report.pNext = *v13.next();
            *v13.next() = &binding_report;
            address_binding_report = true;
        }
    }
    std::fprintf(stderr, "[rt] vulkan: PROJECTL6_VA_HISTORY: %s\n",
                 address_binding_report ? "on (VK_EXT_device_address_binding_report; PROJECTL6_VA_HISTORY=0 off)"
                 : va_messenger         ? "off: the driver lacks VK_EXT_device_address_binding_report"
                                        : "off (no debug-utils messenger, or PROJECTL6_VA_HISTORY=0)");

    // VK_EXT_memory_priority and VK_EXT_pageable_device_local_memory (g_memory_priority above).
    static VkPhysicalDeviceMemoryPriorityFeaturesEXT priority_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
    static VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT pageable_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT};
    bool memory_priority = false, pageable_vram = false;
    {
        char v[4] = {};
        const bool off = pl6_env::GetA("PROJECTL6_PAGEABLE_VRAM", v, sizeof v) && v[0] == '0';
        const auto has = [&](const char* name) {
            return std::any_of(extensions.begin(), extensions.end(),
                               [name](const auto& e) { return std::strcmp(e.extensionName, name) == 0; });
        };
        if (!off && has(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME)) {
            VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &priority_features};
            vkGetPhysicalDeviceFeatures2(info.physical, &query);
            priority_features.pNext = nullptr;
            if (priority_features.memoryPriority) {
                priority_features.pNext = *v13.next();
                *v13.next() = &priority_features;
                memory_priority = true;
                if (has(VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME)) {
                    VkPhysicalDeviceFeatures2 query2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &pageable_features};
                    vkGetPhysicalDeviceFeatures2(info.physical, &query2);
                    pageable_features.pNext = nullptr;
                    if (pageable_features.pageableDeviceLocalMemory) {
                        pageable_features.pNext = *v13.next();
                        *v13.next() = &pageable_features;
                        pageable_vram = true;
                    }
                }
            }
        }
        std::fprintf(stderr, "[rt] d3d12: memory priorities %s, pageable VRAM %s (PROJECTL6_PAGEABLE_VRAM=0 turns them "
                             "off)\n", memory_priority ? "on" : "unavailable", pageable_vram ? "on" : "unavailable");
    }

    // PROJECTL6_GPL=1: VK_KHR_pipeline_library + VK_EXT_graphics_pipeline_library with graphicsPipelineLibrary
    // (gpl_wanted). Unset or 0: neither is enabled.
    static VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT};
    if (gpl_wanted()) {
        const auto has = [&](const char* name) {
            return std::any_of(extensions.begin(), extensions.end(),
                               [name](const auto& e) { return std::strcmp(e.extensionName, name) == 0; });
        };
        if (has(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME) && has(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME)) {
            VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &gpl_features};
            vkGetPhysicalDeviceFeatures2(info.physical, &query);
            gpl_features.pNext = nullptr;
            if (gpl_features.graphicsPipelineLibrary) {
                gpl_features.pNext = *v13.next();
                *v13.next() = &gpl_features;
                info.graphics_pipeline_library = true;
            }
        }
        std::fprintf(stderr, "[rt] gpl: PROJECTL6_GPL=1: graphics pipeline libraries %s\n",
                     info.graphics_pipeline_library ? "on (pipelines are linked from parts)"
                                                    : "unavailable on this device (pipelines are made whole)");
    }

    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &enable12};
    device_info.queueCreateInfoCount = std::uint32_t(queue_infos.size());
    device_info.pQueueCreateInfos = queue_infos.data();
    device_info.pEnabledFeatures = &enable;
    std::vector<const char*> device_extensions;
    v13.add_extensions(device_extensions);
    if (info.conservative_rasterization) device_extensions.push_back(VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME);
    if (info.image_view_min_lod) device_extensions.push_back(VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME);
    if (info.vertex_attribute_divisor) device_extensions.push_back(divisor_extension);
    if (info.conditional_rendering) device_extensions.push_back(conditional_extension);
    if (info.host_image_copy) device_extensions.push_back(host_image_copy_name);
    if (info.fragment_shader_barycentric)
        device_extensions.push_back(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
    if (info.fragment_shader_interlock) device_extensions.push_back(VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME);
#ifdef VK_KHR_MAINTENANCE_8_EXTENSION_NAME
    if (info.maintenance8) device_extensions.push_back(VK_KHR_MAINTENANCE_8_EXTENSION_NAME);
#endif
#ifdef VK_KHR_SHADER_FMA_EXTENSION_NAME
    if (info.shader_fma) device_extensions.push_back(VK_KHR_SHADER_FMA_EXTENSION_NAME);
#endif
    if (info.shader_subgroup_clock || info.shader_device_clock)
        device_extensions.push_back(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
    if (calibrated) device_extensions.push_back(calibrated);
    // VK_KHR_swapchain requires VK_KHR_surface on the instance (VUID-vkCreateDevice-ppEnabledExtensionNames-01387).
    if (has_swapchain && instance_has_surface) device_extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    if (swapchain_m1_name) device_extensions.push_back(swapchain_m1_name);
    if (info.mesh_shader) device_extensions.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
    if (info.graphics_pipeline_library) {
        device_extensions.push_back(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
        device_extensions.push_back(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME);
    }
    if (info.ray_tracing) {
        device_extensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        device_extensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        device_extensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
    }
    info.presentation = has_swapchain && instance_has_surface;
    info.swapchain_colorspace = info.presentation && swapchain_colorspace_enabled;
    if (info.custom_border_color) device_extensions.push_back(custom_border_name);
    if (info.host_pointer_alignment) device_extensions.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    if (device_fault) device_extensions.push_back(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
    if (address_binding_report) device_extensions.push_back(VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME);
    if (memory_priority) device_extensions.push_back(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
    if (pageable_vram) device_extensions.push_back(VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME);
    // With it, VK_NV_device_diagnostic_checkpoints: which pipeline was running when the device was lost.
    const bool checkpoints = checkpoints_wanted && std::any_of(extensions.begin(), extensions.end(), [](const auto& e) {
        return std::strcmp(e.extensionName, VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME) == 0;
    });
    if (checkpoints) device_extensions.push_back(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
    // And VK_AMD_buffer_marker (NVIDIA has it too): breadcrumbs a hang dump can read while the device still lives.
    const bool buffer_marker = checkpoints && std::any_of(extensions.begin(), extensions.end(), [](const auto& e) {
        return std::strcmp(e.extensionName, VK_AMD_BUFFER_MARKER_EXTENSION_NAME) == 0;
    });
    if (buffer_marker) device_extensions.push_back(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
    if (rt::ffx_hook::env_on("PROJECTL6_DLSS"))  // the device extensions NGX asks for (vulkan_dlss.h)
        pl6::dlss_device_extensions(info.instance, info.physical, info.get_instance_proc, device_extensions,
                                        extensions);
    device_info.enabledExtensionCount = std::uint32_t(device_extensions.size());
    device_info.ppEnabledExtensionNames = device_extensions.empty() ? nullptr : device_extensions.data();
    if (vkCreateDevice(info.physical, &device_info, nullptr, &owned.device) != VK_SUCCESS)
        return fail("vkCreateDevice failed");
    info.device = owned.device;
    g_memory_priority.store(memory_priority, std::memory_order_relaxed);
    g_pageable_vram.store(pageable_vram, std::memory_order_relaxed);
    if (checkpoints) {
        pl6::gpu_checkpoints::set_checkpoint =
            reinterpret_cast<PFN_vkCmdSetCheckpointNV>(vkGetDeviceProcAddr(owned.device, "vkCmdSetCheckpointNV"));
        pl6::gpu_checkpoints::get_checkpoints = reinterpret_cast<PFN_vkGetQueueCheckpointDataNV>(
            vkGetDeviceProcAddr(owned.device, "vkGetQueueCheckpointDataNV"));
        if (!pl6::gpu_checkpoints::get_checkpoints) pl6::gpu_checkpoints::set_checkpoint = nullptr;
        if (pl6::gpu_checkpoints::on())
            std::fprintf(stderr, "[rt] vulkan: VK_NV_device_diagnostic_checkpoints on (PROJECTL6_DEVICE_FAULT)\n");
        if (buffer_marker) {
            const auto memory_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
                info.get_instance_proc(info.instance, "vkGetPhysicalDeviceMemoryProperties"));
            VkPhysicalDeviceMemoryProperties memory{};
            if (memory_properties) memory_properties(info.physical, &memory);
            const bool crumbs = memory_properties &&
                                pl6::gpu_checkpoints::init_crumbs(owned.device, vkGetDeviceProcAddr, memory);
            std::fprintf(stderr, "[rt] vulkan: VK_AMD_buffer_marker breadcrumbs %s (PROJECTL6_DEVICE_FAULT)\n",
                         crumbs ? "on" : "could not be set up");
        }
    }
    if (const char* trace = pl6_env::getenv("PROJECTL6_INDIRECT_ARGS_TRACE"); trace && *trace) {
        // PROJECTL6_INDIRECT_ARGS_TRACE=<pipeline name substring>[,...] (gpu_checkpoints.h): the group counts each
        // matching dispatch-indirect really used, printed in hang dumps and on device loss.
        const auto memory_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            info.get_instance_proc(info.instance, "vkGetPhysicalDeviceMemoryProperties"));
        const auto device_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
            info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties"));
        VkPhysicalDeviceMemoryProperties memory{};
        VkPhysicalDeviceProperties props{};
        if (memory_properties) memory_properties(info.physical, &memory);
        if (device_properties) device_properties(info.physical, &props);
        const bool on = memory_properties && pl6::gpu_checkpoints::init_args_trace(
                                                 owned.device, vkGetDeviceProcAddr, memory,
                                                 props.limits.maxComputeWorkGroupCount);
        std::fprintf(stderr, "[rt] vulkan: indirect-argument trace (PROJECTL6_INDIRECT_ARGS_TRACE=%s) %s; "
                             "maxComputeWorkGroupCount %u x %u x %u\n",
                     trace, on ? "on" : "could not be set up", props.limits.maxComputeWorkGroupCount[0],
                     props.limits.maxComputeWorkGroupCount[1], props.limits.maxComputeWorkGroupCount[2]);
    }
    if (device_fault) {
        static VkDevice fault_device = VK_NULL_HANDLE;
        static PFN_vkGetDeviceFaultInfoEXT get_fault = nullptr;
        fault_device = owned.device;
        get_fault = reinterpret_cast<PFN_vkGetDeviceFaultInfoEXT>(
            vkGetDeviceProcAddr(owned.device, "vkGetDeviceFaultInfoEXT"));
        if (get_fault) {
            std::fprintf(stderr, "[rt] vulkan: VK_EXT_device_fault on (a lost device reports its fault; "
                                 "PROJECTL6_DEVICE_FAULT=0 off, =1 adds NV checkpoints)\n");
            pl6::VulkanContext::device_fault_report = [] {
                VkDeviceFaultCountsEXT counts{VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
                if (get_fault(fault_device, &counts, nullptr) != VK_SUCCESS) {
                    std::fprintf(stderr, "[rt] vulkan: device fault: no information\n");
                    return;
                }
                std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
                std::vector<VkDeviceFaultVendorInfoEXT> vendor(counts.vendorInfoCount);
                VkDeviceFaultInfoEXT fault{VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
                fault.pAddressInfos = addresses.data();
                fault.pVendorInfos = vendor.data();
                counts.vendorBinarySize = 0;
                const VkResult r = get_fault(fault_device, &counts, &fault);
                std::fprintf(stderr, "[rt] vulkan: device fault (%d): %s; %u addresses, %u vendor records\n", int(r),
                             fault.description, counts.addressInfoCount, counts.vendorInfoCount);
                static const char* kinds[] = {"none", "read invalid", "write invalid", "execute invalid",
                                              "instruction pointer unknown", "instruction pointer invalid",
                                              "instruction pointer fault"};
                for (const auto& a : addresses)
                    std::fprintf(stderr, "[rt] vulkan:   %s address 0x%llx (precision 0x%llx)\n",
                                 a.addressType < 7 ? kinds[a.addressType] : "?",
                                 static_cast<unsigned long long>(a.reportedAddress),
                                 static_cast<unsigned long long>(a.addressPrecision));
                {
                    // The kind of loss (R3_timeout_research): a data address (read/write/execute invalid) is an
                    // address fault; only instruction-pointer addresses, several of them (every wave that was running
                    // when the watchdog reset the GPU), is the TDR pattern of a timeout.
                    unsigned data = 0, ip = 0;
                    for (const auto& a : addresses) {
                        if (a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT ||
                            a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT ||
                            a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT)
                            ++data;
                        else if (a.addressType >= VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT)
                            ++ip;
                    }
                    const char* verdict = data ? "address fault (a data address is named)"
                                          : ip >= 2 ? "timeout (TDR pattern: many instruction-pointer addresses, no "
                                                      "data address)"
                                          : ip == 1 ? "probably a timeout (one instruction-pointer address, no data "
                                                      "address)"
                                                    : "unknown (no addresses)";
                    std::fprintf(stderr, "[rt] vulkan: PROJECTL6_FAULT_KIND: %s | data_addresses %u | ip_addresses %u\n",
                                 verdict, data, ip);
                }
                std::fprintf(stderr, "[rt] vulkan:   fault report: scratch dump begin\n");
                console_dump_scratch();
                std::fprintf(stderr, "[rt] vulkan:   fault report: scratch dump end\n");
                // Where the faulting address sits: an import into the title address window (and whether the title
                // still has those pages committed), the window's page table entry, or neither.
                if (DeviceState* d = DeviceState::console.load()) {
                    // PROJECTL6_WITNESS first (before the sections that have hung): what the translated shaders clamped
                    // (module, site, VA) up to the fault.
                    std::fprintf(stderr, "[rt] vulkan:   fault report: witness begin\n");
                    std::fflush(stderr);
                    d->witness_poll(true);
                    std::fprintf(stderr, "[rt] vulkan:   fault report: witness end\n");
                    std::fflush(stderr);
                    auto& w = d->title_window;
                    // The verdict for every address first (run 183's report hung in the window-table scan below,
                    // before these): the address as heap_base + VA, against the arena, the window, the VA bands and
                    // the page map (PROJECTL6_VA_BAND / PROJECTL6_VA_PAGE_MAP), and the buffers released at it
                    // (PROJECTL6_BUFFER_LIFETIME). Only short lock tries: nothing here walks the window table.
                    std::fprintf(stderr, "[rt] vulkan:   fault report: verdicts begin\n");
                    for (const auto& a : addresses) {
                        const std::uint64_t at = a.reportedAddress;
                        const bool data_address = a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT ||
                                                  a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT;
                        if (!data_address) {
                            std::fprintf(stderr, "[rt] vulkan:   0x%llx: an instruction address (no data verdict)\n",
                                         static_cast<unsigned long long>(at));
                            continue;
                        }
                        if (d->arena.address) {
                            const std::uint64_t va = at - d->arena.address;
                            std::fprintf(stderr, "[rt] vulkan:   0x%llx: arena (heap_base) 0x%llx + 0x%llx: as heap_base "
                                         "+ VA the VA would be 0x%llx (%s)\n", static_cast<unsigned long long>(at),
                                         static_cast<unsigned long long>(d->arena.address),
                                         static_cast<unsigned long long>(d->arena.size),
                                         static_cast<unsigned long long>(va),
                                         at < d->arena.address  ? "below the arena: a high-band VA if in that band"
                                         : va < d->arena.size   ? "inside the arena"
                                         : va - w.base < w.size ? "a title-window VA: a read that skipped the window"
                                                                : "past the arena, outside the window");
                        }
                        d->report_outside_va(at);
                        if (d->context) d->context->report_gpu_buffer_lifetime(at);
                        d->report_destroyed(at);  // PROJECTL6_DESTROYED
                        pl6_near_report(at);      // PROJECTL6_NEAR
                        std::fflush(stderr);
                    }
                    std::fprintf(stderr, "[rt] vulkan:   fault report: verdicts end\n");
                    std::fflush(stderr);
                    {  // PROJECTL6_FAULT_TABLES
                        std::vector<std::uint64_t> data_at;
                        for (const auto& a : addresses)
                            if (a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT ||
                                a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT)
                                data_at.push_back(a.reportedAddress);
                        console_fault_tables_report(d, data_at);
                    }
                    // A snapshot of the imports, taken under the window lock and printed without it: run 148's
                    // report hung right after its first line, walking w.imports unlocked while the title's threads
                    // kept importing (a std::map changed under the walk). The lock is tried for 2 s only (the thread
                    // that lost the device may hold it); without it the import sections are left out.
                    std::fprintf(stderr, "[rt] vulkan:   fault report: import snapshot begin\n");
                    decltype(w.imports) imports;  // an unordered_map: a rehash under an unlocked walk can loop
                    std::vector<std::decay_t<decltype(w.released_ring[0])>> released_ring;
                    {
                        bool locked = false;
                        for (int k = 0; k < 200 && !(locked = w.mutex.try_lock()); ++k) Sleep(10);
                        if (locked) {
                            imports = w.imports;
                            released_ring.assign(std::begin(w.released_ring), std::end(w.released_ring));
                            w.mutex.unlock();
                        }
                        std::fprintf(stderr, "[rt] vulkan:   fault report: import snapshot end (%s: %zu imports)\n",
                                     locked ? "taken under the window lock"
                                            : "the window lock stayed busy for 2 s, imports left out",
                                     imports.size());
                    }
                    for (const auto& a : addresses) {
                        const std::uint64_t at = a.reportedAddress;
                        // The window-table scan and PROJECTL6_VA_HISTORY are for data addresses only: run 147 matched the
                        // instruction pointer (a shader-code address) against the page table.
                        const bool data_address = a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT ||
                                                  a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT;
                        MEMORY_BASIC_INFORMATION mbi{};
                        const bool q = VirtualQuery(reinterpret_cast<const void*>(at), &mbi, sizeof mbi) != 0;
                        std::fprintf(stderr, "[rt] vulkan:   0x%llx: host %s, protect 0x%lx, region 0x%llx + 0x%llx\n",
                                     static_cast<unsigned long long>(at),
                                     !q                           ? "?"
                                     : mbi.State == MEM_COMMIT    ? "commit"
                                     : mbi.State == MEM_RESERVE   ? "reserve"
                                                                  : "free",
                                     mbi.Protect,
                                     static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(mbi.BaseAddress)),
                                     static_cast<unsigned long long>(mbi.RegionSize));
                        for (const auto& [id, imp] : imports)
                            if (at >= imp.lo && at < imp.hi)
                                std::fprintf(stderr, "[rt] vulkan:   inside import %u: 0x%llx..0x%llx\n", id,
                                             static_cast<unsigned long long>(imp.lo),
                                             static_cast<unsigned long long>(imp.hi));
                        if (w.entries && at >= w.base && at - w.base < w.size) {
                            const std::uint64_t entry = w.entries[(at - w.base) / DeviceState::kWindowPage];
                            const std::uint64_t page = at & ~std::uint64_t(DeviceState::kWindowPage - 1);
                            std::fprintf(stderr, "[rt] vulkan:   window entry for its page 0x%llx (%s)\n",
                                         static_cast<unsigned long long>(entry),
                                         w.scratch_address && entry == w.scratch_address - page
                                             ? "the scratch delta: not imported, a window read there goes to the "
                                               "scratch page, so the fault did not come through the window"
                                             : "imported");
                        }
                        // The address as a device address: the Vulkan range that holds it or lies just below it (a
                        // read run past its end): imports (live and the last 4096 released) and the arena
                        // (heap_base + VA).
                        const auto below_or_in = [&](std::uint64_t dev, std::uint64_t bytes) {
                            return at >= dev && at - dev < bytes + (std::uint64_t(64) << 20);
                        };
                        // PROJECTL6_FAULT_REPORT (default on; =0 the old list): the old list printed the first 8 imports
                        // (unordered) within 64 MiB below the address, so an import holding it could go unprinted
                        // (run 143: 8 "PAST ITS END" lines, the cap). Now every import (live or among the last 4096
                        // released) holding it is printed, with its age, the window entry of the title page it
                        // names and that page's host state, then the 8 nearest below it by distance; and the whole
                        // window table is searched for pages whose entry maps there (also 1..15 x 4 GiB off: an
                        // entry read half old, half new).
                        static const bool fault_report = pl6_on("PROJECTL6_FAULT_REPORT");
                        unsigned shown = 0;
                        const ULONGLONG now = GetTickCount64();
                        std::fprintf(stderr, "[rt] vulkan:   fault report: imports near the address begin\n");
                        if (fault_report) {
                            struct Near {
                                std::uint64_t past;  // 0: holds it, else bytes past its end + 1
                                bool live;
                                std::uint32_t id;
                                std::uint64_t lo, hi, device;
                                ULONGLONG when;
                            };
                            std::vector<Near> nearby;
                            for (const auto& [id, imp] : imports)
                                if (imp.device && below_or_in(imp.device, imp.hi - imp.lo)) {
                                    const std::uint64_t off = at - imp.device, len = imp.hi - imp.lo;
                                    nearby.push_back({off < len ? 0 : off - len + 1, true, id, imp.lo, imp.hi,
                                                    imp.device, imp.created});
                                }
                            for (const auto& r : released_ring)
                                if (r.device && below_or_in(r.device, r.hi - r.lo)) {
                                    const std::uint64_t off = at - r.device, len = r.hi - r.lo;
                                    nearby.push_back({off < len ? 0 : off - len + 1, false, 0, r.lo, r.hi, r.device,
                                                    r.at});
                                }
                            std::sort(nearby.begin(), nearby.end(),
                                      [](const Near& a, const Near& b) { return a.past < b.past; });
                            unsigned past_shown = 0;
                            for (const Near& n : nearby) {
                                if (n.past && past_shown++ >= 8) break;
                                ++shown;
                                const std::uint64_t va = n.lo + (at - n.device);
                                std::string table_text;
                                if (!n.past && w.entries && va >= w.base && va - w.base < w.size) {
                                    const std::size_t i = std::size_t((va - w.base) / DeviceState::kWindowPage);
                                    const std::uint64_t entry = w.entries[i];
                                    MEMORY_BASIC_INFORMATION q{};
                                    VirtualQuery(reinterpret_cast<const void*>(va), &q, sizeof q);
                                    const std::uint64_t page = va & ~std::uint64_t(DeviceState::kWindowPage - 1);
                                    char t[320];
                                    std::snprintf(t, sizeof t, "; title VA 0x%llx: window entry 0x%llx (%s, page owner "
                                                  "#%u, published #%u), host state 0x%lx protect 0x%lx type 0x%lx, %s",
                                                  static_cast<unsigned long long>(va),
                                                  static_cast<unsigned long long>(entry),
                                                  entry == n.device - n.lo ? "the table maps it there"
                                                  : w.scratch_address && entry == w.scratch_address - page
                                                      ? "the table has the scratch page"
                                                      : "the table maps it ELSEWHERE",
                                                  w.owner.empty() ? 0u : w.owner[i],
                                                  w.published.empty() ? 0u : w.published[i], q.State, q.Protect, q.Type,
                                                  rt::d3d12_xs::gpu_page_history(va).c_str());
                                    table_text = t;
                                }
                                std::fprintf(stderr, "[rt] vulkan:   as a device address: %s import %u (0x%llx..0x%llx "
                                             "at device 0x%llx) +0x%llx%s, %s %llu ms ago%s\n",
                                             n.live ? "live" : "released", n.id, static_cast<unsigned long long>(n.lo),
                                             static_cast<unsigned long long>(n.hi),
                                             static_cast<unsigned long long>(n.device),
                                             static_cast<unsigned long long>(at - n.device),
                                             n.past ? " PAST ITS END" : " (INSIDE)", n.live ? "made" : "released",
                                             static_cast<unsigned long long>(now - n.when), table_text.c_str());
                                // PROJECTL6_IMPORT_GEN: whether the pages under a live import holding the address had
                                // their host mapping changed after it was made (it then pins the old views).
                                if (!n.past && n.live) {
                                    const std::uint64_t page = va & ~std::uint64_t(DeviceState::kWindowPage - 1);
                                    const std::uint64_t v = rt::xmem::page_gen_word(std::uintptr_t(page)).load();
                                    const std::uint32_t made = std::uint32_t(n.when), tick = std::uint32_t(v >> 32);
                                    char relative[96] = "";
                                    if (v)
                                        std::snprintf(relative, sizeof relative, " (%lld ms relative to the import's registration)",
                                                      static_cast<long long>(std::int32_t(tick - made)));
                                    std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_IMPORT_GEN: faulting page 0x%llx: generation "
                                                 "%llu, %llu change(s) in progress, last change began %s%s%s\n",
                                                 static_cast<unsigned long long>(page),
                                                 static_cast<unsigned long long>((v >> 8) & 0xffffff),
                                                 static_cast<unsigned long long>(v & 0xff),
                                                 !v ? "never" : std::int32_t(tick - made) > 0
                                                     ? "AFTER the import was made (it is stale)"
                                                     : "before the import was made",
                                                 relative,
                                                 rt::xmem::page_gen_exact(std::uintptr_t(page))
                                                     ? "" : " (a hashed word: may be another page's)");
                                    unsigned changed = 0;
                                    std::uint64_t first_changed = 0;
                                    for (std::uint64_t p = n.lo; p < n.hi; p += DeviceState::kWindowPage) {
                                        const std::uint64_t pv = rt::xmem::page_gen_word(std::uintptr_t(p)).load();
                                        if (pv && std::int32_t(std::uint32_t(pv >> 32) - made) > 0) {
                                            if (!changed++) first_changed = p;
                                        }
                                    }
                                    std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_IMPORT_GEN: import #%u: %u of its %llu pages "
                                                 "were remapped after it was made%s0x%llx%s\n", n.id, changed,
                                                 static_cast<unsigned long long>((n.hi - n.lo) /
                                                                                 DeviceState::kWindowPage),
                                                 changed ? " (it is stale; the first at " : " (",
                                                 static_cast<unsigned long long>(changed ? first_changed : n.lo),
                                                 changed ? ")" : ": the generations say it is current)");
                                    pl6_import_region_report(n.lo, n.hi, va);  // PROJECTL6_IMPORT_REGIONS
                                }
                            }
                            std::fprintf(stderr, "[rt] vulkan:   fault report: imports near the address end; window-table scan begin\n");
                            if (w.entries && !w.owner.empty() && data_address) {
                                // Window pages whose entry maps `at` (k = 0), or maps it k x 4 GiB off.
                                // Bounded (run 183's report never got past this scan: 4 Mi entries read through
                                // the table's host mapping, which may be uncached BAR memory): owned pages only
                                // (an entry no import owns is the scratch delta), and at most 1.5 s.
                                unsigned hits = 0;
                                const std::size_t pages = std::size_t(w.size / DeviceState::kWindowPage);
                                const ULONGLONG scan_from = GetTickCount64();
                                std::size_t i = 0, owned = 0;
                                bool cut = false;
                                for (; i < pages && hits < 16; ++i) {
                                    if ((i & 0xffff) == 0 && GetTickCount64() - scan_from > 1500) {
                                        cut = true;
                                        break;
                                    }
                                    if (i >= w.owner.size() || !w.owner[i]) continue;
                                    ++owned;
                                    const std::uint64_t page = w.base + std::uint64_t(i) * DeviceState::kWindowPage;
                                    const std::uint64_t dev = w.entries[i] + page;
                                    const std::uint64_t diff = at - dev;  // the page maps [dev, dev + 64 KiB)
                                    for (int k = 0; k < 16; ++k) {
                                        const std::uint64_t d1 = diff - (std::uint64_t(k) << 32);
                                        const std::uint64_t d2 = diff + (std::uint64_t(k) << 32);
                                        if (d1 >= DeviceState::kWindowPage && d2 >= DeviceState::kWindowPage) continue;
                                        ++hits;
                                        std::fprintf(stderr, "[rt] vulkan:   window page 0x%llx (entry 0x%llx, owner #%u) "
                                                     "maps device 0x%llx..+64 KiB: %s\n",
                                                     static_cast<unsigned long long>(page),
                                                     static_cast<unsigned long long>(w.entries[i]), w.owner[i],
                                                     static_cast<unsigned long long>(dev),
                                                     k == 0 ? "THE FAULTING ADDRESS (the table names it now)"
                                                            : "the faulting address is a multiple of 4 GiB off (a "
                                                              "half-updated entry?)");
                                        break;
                                    }
                                }
                                if (!hits)
                                    std::fprintf(stderr, "[rt] vulkan:   no window page maps the faulting address now "
                                                 "(nor 1..15 x 4 GiB off)\n");
                                std::fprintf(stderr, "[rt] vulkan:   window-table scan %s: %zu of %zu pages looked at "
                                             "(%zu imported) in %llu ms\n", cut ? "CUT at 1.5 s" : "done", i, pages,
                                             owned, static_cast<unsigned long long>(GetTickCount64() - scan_from));
                            }
                            std::fprintf(stderr, "[rt] vulkan:   fault report: window-table scan end\n");
                            std::fflush(stderr);
                        } else {
                            for (const auto& [id, imp] : imports)
                                if (imp.device && below_or_in(imp.device, imp.hi - imp.lo) && shown++ < 8)
                                    std::fprintf(stderr, "[rt] vulkan:   as a device address: import %u (0x%llx..0x%llx "
                                                 "at device 0x%llx) +0x%llx%s\n", id,
                                                 static_cast<unsigned long long>(imp.lo),
                                                 static_cast<unsigned long long>(imp.hi),
                                                 static_cast<unsigned long long>(imp.device),
                                                 static_cast<unsigned long long>(at - imp.device),
                                                 at - imp.device >= imp.hi - imp.lo ? " PAST ITS END" : "");
                            for (const auto& r : released_ring)
                                if (r.device && below_or_in(r.device, r.hi - r.lo) && shown++ < 16)
                                    std::fprintf(stderr, "[rt] vulkan:   as a device address: released import "
                                                 "(0x%llx..0x%llx at device 0x%llx) +0x%llx, released %llu ms ago\n",
                                                 static_cast<unsigned long long>(r.lo),
                                                 static_cast<unsigned long long>(r.hi),
                                                 static_cast<unsigned long long>(r.device),
                                                 static_cast<unsigned long long>(at - r.device),
                                                 static_cast<unsigned long long>(now - r.at));
                        }
                        if (!shown)
                            std::fprintf(stderr, "[rt] vulkan:   as a device address: in no import (live or among the "
                                         "last 4096 released) nor up to 64 MiB past one\n");
                        std::fprintf(stderr, "[rt] vulkan:   scratch page at device 0x%llx; %llu imports released "
                                     "so far\n", static_cast<unsigned long long>(w.scratch_address),
                                     static_cast<unsigned long long>(w.released));
                        if (w.sink_address)
                            std::fprintf(stderr, "[rt] vulkan:   write sink at device 0x%llx + 0x%llx%s\n",
                                         static_cast<unsigned long long>(w.sink_address),
                                         static_cast<unsigned long long>(VkDeviceSize(0x20000)),
                                         at - w.sink_address < VkDeviceSize(0x20000)
                                             ? ": the fault is in the write sink (a clamped store or atomic)"
                                             : "");
                        // PROJECTL6_VA_HISTORY: what the driver had bound at the address, and when it was unbound.
                        if (data_address) std::fprintf(stderr, "[rt] vulkan:   fault report: VA history begin\n");
                        if (data_address) pl6_va_history_report(at, [&](std::uint64_t base, std::uint64_t bytes) -> std::string {
                            char t[160] = {};
                            for (const auto& [id, imp] : imports)
                                if (imp.device == base) {
                                    std::snprintf(t, sizeof t, "live import #%u (title 0x%llx..0x%llx)", id,
                                                  static_cast<unsigned long long>(imp.lo),
                                                  static_cast<unsigned long long>(imp.hi));
                                    return t;
                                }
                            for (const auto& r : released_ring)
                                if (r.device && r.device == base && r.hi - r.lo == bytes) {
                                    std::snprintf(t, sizeof t, "a released import (title 0x%llx..0x%llx, released "
                                                  "%llu ms ago)", static_cast<unsigned long long>(r.lo),
                                                  static_cast<unsigned long long>(r.hi),
                                                  static_cast<unsigned long long>(now - r.at));
                                    return t;
                                }
                            if (d->arena.address && base == d->arena.address) return "the arena (heap_base)";
                            if (w.scratch_address && base == w.scratch_address) return "the scratch page";
                            if (w.sink_address && base == w.sink_address) return "the write sink";
                            return {};
                        });
                        if (data_address) std::fprintf(stderr, "[rt] vulkan:   fault report: VA history end\n");
                        // PROJECTL6_BUFFER_LIFETIME: released / in grace / destroyed buffers at the address; PROJECTL6_VA_BAND:
                        // the address as a console VA against the outside-arena bands and the marker.
                        // (PROJECTL6_VA_BAND, PROJECTL6_VA_PAGE_MAP and PROJECTL6_BUFFER_LIFETIME: in the verdicts above.)
                    }
                    std::fprintf(stderr, "[rt] vulkan:   %zu imports in the title window\n", imports.size());
                    // PROJECTL6_FAULT_SCAN: the V# or pointer that led a shader to a read or write of an invalid
                    // address, in the placed descriptor heaps' arena mirrors and title copies.
                    std::fprintf(stderr, "[rt] vulkan:   fault report: fault scan begin\n");
                    // PROJECTL6_DRAW_RECORD and PROJECTL6_TABLE_DRIFT first: run 178's report stopped inside the arena-mirror
                    // scan below and never reached them.
                    {
                        std::uint64_t targets[8];
                        std::size_t target_count = 0;
                        for (const auto& a : addresses)
                            if ((a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT ||
                                 a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT) &&
                                d->arena.address && a.reportedAddress >= d->arena.address && target_count < 8)
                                targets[target_count++] =
                                    (a.reportedAddress & ~((a.addressPrecision ? a.addressPrecision : 1) - 1)) -
                                    d->arena.address;
                        draw_record_fault_report(d, targets, target_count);
                        table_drift_fault_report(d);
                        std::fflush(stderr);
                    }
                    for (const auto& a : addresses)
                        if (a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT ||
                            a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT)
                            fault_scan_address(d, a.reportedAddress, a.addressPrecision);
                    fault_scan_mirrors(d);
                    std::fprintf(stderr, "[rt] vulkan:   fault report: fault scan end\n");
                }
                std::fprintf(stderr, "[rt] vulkan:   fault report: checkpoints begin\n");
                pl6::gpu_checkpoints::report(fault_queues());
                std::fprintf(stderr, "[rt] vulkan:   fault report: checkpoints end (the report is complete)\n");
                for (const auto& v : vendor)
                    std::fprintf(stderr, "[rt] vulkan:   vendor: %s (code 0x%llx data 0x%llx)\n", v.description,
                                 static_cast<unsigned long long>(v.vendorFaultCode),
                                 static_cast<unsigned long long>(v.vendorFaultData));
            };
        }
    }
    owned.destroy_device = reinterpret_cast<PFN_vkDestroyDevice>(vkGetDeviceProcAddr(owned.device, "vkDestroyDevice"));
    info.command_queues.resize(command_queue_count);
    const auto get_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(vkGetDeviceProcAddr(owned.device, "vkGetDeviceQueue"));
    for (std::uint32_t i = 0; i < command_queue_count; ++i)
        get_queue(owned.device, info.queue_family, i, &info.command_queues[i]);
    if (compute_count) {
        // Copies on the async-compute family split its queues with the compute queues: one VkQueue per live queue.
        const bool split = info.copy_family == info.compute_family && compute_count > 1;
        const std::uint32_t for_compute = split ? compute_count / 2 : compute_count;
        for (std::uint32_t i = 0; i < compute_count; ++i) {
            VkQueue q = VK_NULL_HANDLE;
            get_queue(owned.device, info.compute_family, i, &q);
            (i < for_compute ? info.compute_queues : info.copy_queues).push_back(q);
        }
        if (info.copy_family == info.compute_family && !split) info.copy_family = UINT32_MAX;
    }
    for (std::uint32_t i = 0; i < copy_count; ++i) {
        VkQueue q = VK_NULL_HANDLE;
        get_queue(owned.device, info.copy_family, i, &q);
        info.copy_queues.push_back(q);
    }
    // The last queue of the graphics family is the presenter's own (PROJECTL6_PRESENT_OWN_QUEUE=0: shared, as before).
    {
        const char* v = pl6_env::getenv("PROJECTL6_PRESENT_OWN_QUEUE");
        if (info.command_queues.size() >= 2 && !(v && *v == '0')) {
            info.present_queue = info.command_queues.back();
            info.command_queues.pop_back();
        }
    }
    info.queue = info.command_queues[0];
    {
        auto& all = fault_queues();
        all = info.command_queues;
        if (info.present_queue) all.push_back(info.present_queue);
        all.insert(all.end(), info.compute_queues.begin(), info.compute_queues.end());
        all.insert(all.end(), info.copy_queues.begin(), info.copy_queues.end());
    }
    info.max_push_constants_size = chosen.limits.maxPushConstantsSize;
    info.push_constants_need_fallback = (info.max_push_constants_size < 144);
    std::fprintf(stderr, "[rt] d3d12: Vulkan device: %s (maxPushConstantsSize: %u bytes)\n", chosen.deviceName,
                 chosen.limits.maxPushConstantsSize);
    std::fprintf(stderr,
                 "[rt] d3d12: subgroup sizes %u..%u (default %u), requirable in stages 0x%x, subgroupSizeControl %s, "
                 "computeFullSubgroups %s\n",
                 info.subgroup.min_size, info.subgroup.max_size, info.subgroup.default_size,
                 unsigned(info.subgroup.required_stages), info.subgroup.subgroup_size_control ? "on" : "off",
                 info.subgroup.compute_full_subgroups ? "on" : "off");
    if (info.push_constants_need_fallback) {
        std::fprintf(stderr,
                     "[rt] d3d12: WARNING: GPU maxPushConstantsSize (%u bytes) is below the 144 bytes required by "
                     "the shader contract; uniform-buffer fallback required for the 16-byte tail\n",
                     chosen.limits.maxPushConstantsSize);
    }

    auto* device = new Device(info);
    device->own(owned);  // destroyed with the device from here on, even on failure
    if (!device->ok()) {
        device->Release();
        return E_FAIL;
    }
    return hand_out(device, riid, out);
}

bool has_global_realtime_privilege() {
    const int override_state = g_global_realtime_privilege_override.load(std::memory_order_relaxed);
    if (override_state >= 0) return override_state != 0;
    HANDLE token = nullptr;
    if (!OpenThreadToken(GetCurrentThread(), TOKEN_QUERY, TRUE, &token)) {
        // Fall back to the process token only when the thread is not impersonating (ERROR_NO_TOKEN); fail closed on
        // ERROR_CANT_OPEN_ANONYMOUS or any other thread-token error so an impersonated caller cannot inherit the
        // process token's privilege.
        if (GetLastError() != ERROR_NO_TOKEN || !OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token))
            return false;
    }
    LUID luid{};
    BOOL enabled = FALSE;
    if (LookupPrivilegeValueW(nullptr, L"SeIncreaseBasePriorityPrivilege", &luid)) {
        PRIVILEGE_SET set{};
        set.PrivilegeCount = 1;
        set.Control = PRIVILEGE_SET_ALL_NECESSARY;
        set.Privilege[0].Luid = luid;
        set.Privilege[0].Attributes = SE_PRIVILEGE_ENABLED;
        if (!PrivilegeCheck(token, &set, &enabled)) enabled = FALSE;
    }
    CloseHandle(token);
    return enabled != FALSE;
}

void set_global_realtime_privilege_override_for_test(int state) {
    g_global_realtime_privilege_override.store(state, std::memory_order_relaxed);
}

}  // namespace rt::d3d12
