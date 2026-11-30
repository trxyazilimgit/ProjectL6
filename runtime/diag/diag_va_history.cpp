// Translation unit of the device_vk.cpp split (phase 2a; old shims/d3d12_vulkan_device.cpp lines 1321-1921): PL6 VA history switches, image-bind records, object names, frame names, import-region report.
// Moved unchanged from device_vk.cpp's anonymous namespace into rt::d3d12::vk_tu (declared in vk_tu.h, taken in by
// device_vk.cpp's anonymous namespace with a using-directive); the only edit: "static" dropped from the
// definitions vk_tu.h declares.
#include "../d3d12/vk/device_vk_includes.h"
#include "../d3d12/vk/vk_tu.h"

namespace rt::d3d12::vk_tu {

// PL6_* switches of the slot-31 import fix (H2, run 142: mesh vertex data and table V#s in 0x458c3dxxxx, slot-31 GPU
// pages, read the scratch page). Each is on unless set to 0.
//   PROJECTL6_ROOT_VIEW_IMPORT   graphics root views (SRV/CBV/UAV root descriptors: the mesh geometry buffer at s19:s20)
//                          are imported for every draw and DispatchMesh, as compute root views were; their extent is
//                          PROJECTL6_ROOT_VIEW_IMPORT_KB (default 128) from the address.
//   PROJECTL6_TABLE_RETRY        a table V# whose pages are in the window but not imported is imported again even when
//                          its 2 MiB step is in the seen set (another V# there was imported, or its import failed
//                          before the page was mapped), at most every 100 ms per page; a scan that leaves one is not
//                          cached for longer than that.
//   PROJECTL6_SLOT31_IMPORT      pages named but not importable in the slot-31 GPU range are imported when slot 31 maps them.
//   PROJECTL6_SLOT31_REIMPORT    (with PROJECTL6_SLOT31_IMPORT) pages whose import a remap dropped, used in the last 10 s, are
//                          imported again when slot 31 maps them again.
//   PROJECTL6_VSHARP_STRICT      a table word is counted (and its miss logged) as a V# only with a FORMAT and valid DST_SELs
//                          (the garbage "V#s" 0x5b00000000 / 0x2d00000050 have FORMAT 0 and DST_SEL_X 3).
bool pl6_on(const char* name) {
    char v[4] = {};
    return !(pl6_env::GetA(name, v, sizeof v) && v[0] == '0');
}
Pl6Images& pl6_images() {
    static Pl6Images t;
    return t;
}
bool pl6_image_bind_short_on() {
    static const bool on = pl6_on("PROJECTL6_IMAGE_BIND_SHORT");
    return on;
}
std::size_t pl6_image_home(std::uint64_t handle) {
    return std::size_t(((handle >> 4) * 0x9E3779B97F4A7C15ull) >> 49) & (kPl6Images - 1);
}
bool pl6_image_of(std::uint64_t handle, Pl6ImageInfo& out) {
    if (!handle || !pl6_image_bind_short_on()) return false;
    Pl6Images& t = pl6_images();
    std::lock_guard lock(t.mutex);
    const std::size_t home = pl6_image_home(handle);
    for (std::size_t k = 0; k < 32; ++k) {
        const Pl6ImageInfo& s = t.slots[(home + k) & (kPl6Images - 1)];
        if (s.handle != handle) continue;
        out = s;
        return true;
    }
    return false;
}
// The image bound to `memory` (the dedicated memory of an image), from the table. Fault report only (a full scan).
bool pl6_image_on_memory(std::uint64_t memory, Pl6ImageInfo& out) {
    if (!memory || !pl6_image_bind_short_on()) return false;
    Pl6Images& t = pl6_images();
    std::lock_guard lock(t.mutex);
    bool found = false;
    for (const Pl6ImageInfo& s : t.slots)
        if (s.handle && s.memory == memory && (!found || s.tick > out.tick)) {
            out = s;
            found = true;
        }
    return found;
}
void pl6_note_image_bind(VkImage image, const VkImageCreateInfo& create, const VkMemoryRequirements& req,
                                VkDeviceMemory memory, VkDeviceSize memory_size, VkDeviceSize offset, const char* path) {
    if (!image || !pl6_image_bind_short_on()) return;
    Pl6ImageInfo i;
    i.handle = reinterpret_cast<std::uint64_t>(image);
    i.memory = reinterpret_cast<std::uint64_t>(memory);
    i.req_size = req.size;
    i.req_align = req.alignment;
    i.mem_size = memory_size;
    i.offset = offset;
    i.tick = GetTickCount64();
    i.width = create.extent.width;
    i.height = create.extent.height;
    i.depth = create.extent.depth;
    i.layers = create.arrayLayers;
    i.mips = create.mipLevels;
    i.format = std::uint32_t(create.format);
    i.usage = create.usage;
    i.flags = create.flags;
    i.samples = std::uint32_t(create.samples);
    i.type = std::uint32_t(create.imageType);
    i.path = path ? path : "";
    Pl6Images& t = pl6_images();
    {
        std::lock_guard lock(t.mutex);
        const std::size_t home = pl6_image_home(i.handle);
        std::size_t victim = home;
        bool put = false;
        for (std::size_t k = 0; k < 32 && !put; ++k) {
            Pl6ImageInfo& s = t.slots[(home + k) & (kPl6Images - 1)];
            if (s.handle == i.handle || !s.handle) {
                s = i;
                put = true;
            } else if (s.tick < t.slots[victim].tick) {
                victim = (home + k) & (kPl6Images - 1);
            }
        }
        if (!put) t.slots[victim] = i;
    }
    t.checked.fetch_add(1, std::memory_order_relaxed);
    const bool misaligned = req.alignment && (offset % req.alignment) != 0;
    const bool shortfall = memory_size < offset || memory_size - offset < req.size;
    if (!misaligned && !shortfall) return;
    const std::uint64_t n = t.short_binds.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 16 || (n & (n - 1)) == 0)
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_IMAGE_BIND_SHORT #%llu: image 0x%llx %ux%ux%u VkFormat %u, %u mips, %u "
                     "layers, %u samples, usage 0x%x, flags 0x%x (%s): needs %llu bytes at offset %llu (alignment %llu%s), "
                     "memory 0x%llx has %llu%s\n",
                     static_cast<unsigned long long>(n), static_cast<unsigned long long>(i.handle), i.width, i.height,
                     i.depth, i.format, i.mips, i.layers, i.samples, i.usage, i.flags, i.path,
                     static_cast<unsigned long long>(req.size), static_cast<unsigned long long>(offset),
                     static_cast<unsigned long long>(req.alignment), misaligned ? ", MISALIGNED" : "",
                     static_cast<unsigned long long>(i.memory), static_cast<unsigned long long>(memory_size),
                     shortfall ? " (SHORT)" : "");
}
void pl6_image_line(const char* lead, const Pl6ImageInfo& i, ULONGLONG now) {
    std::fprintf(stderr, "[rt] vulkan:   %sVkImage 0x%llx %ux%ux%u VkFormat %u, %u mips, %u layers, %u samples, type %u, "
                 "usage 0x%x, flags 0x%x%s%s%s: requirements.size 0x%llx (alignment 0x%llx), memory 0x%llx of 0x%llx "
                 "bytes at +0x%llx, bound %llu ms ago by %s\n",
                 lead, static_cast<unsigned long long>(i.handle), i.width, i.height, i.depth, i.format, i.mips, i.layers,
                 i.samples, i.type, i.usage, i.flags, (i.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) ? " MUTABLE" : "",
                 (i.flags & VK_IMAGE_CREATE_ALIAS_BIT) ? " ALIAS" : "",
                 (i.flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) ? " BLOCK_TEXEL_VIEW" : "",
                 static_cast<unsigned long long>(i.req_size), static_cast<unsigned long long>(i.req_align),
                 static_cast<unsigned long long>(i.memory), static_cast<unsigned long long>(i.mem_size),
                 static_cast<unsigned long long>(i.offset), static_cast<unsigned long long>(now - i.tick), i.path);
}
const char* pl6_object_type_name(std::uint32_t t) {
    switch (t) {
    case VK_OBJECT_TYPE_BUFFER: return "VkBuffer";
    case VK_OBJECT_TYPE_IMAGE: return "VkImage";
    case VK_OBJECT_TYPE_DEVICE_MEMORY: return "VkDeviceMemory";
    case VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR: return "VkAccelerationStructure";
    case VK_OBJECT_TYPE_PIPELINE: return "VkPipeline";
    case VK_OBJECT_TYPE_DESCRIPTOR_POOL: return "VkDescriptorPool";
    case VK_OBJECT_TYPE_COMMAND_POOL: return "VkCommandPool";
    case VK_OBJECT_TYPE_COMMAND_BUFFER: return "VkCommandBuffer";
    case VK_OBJECT_TYPE_QUERY_POOL: return "VkQueryPool";
    case VK_OBJECT_TYPE_DEVICE: return "VkDevice";
    case VK_OBJECT_TYPE_QUEUE: return "VkQueue";
    default: return "object";
    }
}
// PROJECTL6_VA_HISTORY_STACK: a return address as "module+0xoffset" and, when dbghelp finds one, " symbol+0xdisp". Used
// only by the fault report (after the device is lost), so it may allocate and load dbghelp.dll.
std::string pl6_frame_name(void* pc) {
    using SymInitializeFn = BOOL(WINAPI*)(HANDLE, PCSTR, BOOL);
    using SymSetOptionsFn = DWORD(WINAPI*)(DWORD);
    using SymFromAddrFn = BOOL(WINAPI*)(HANDLE, DWORD64, PDWORD64, PSYMBOL_INFO);
    static SymFromAddrFn from_addr = [] {
        HMODULE dbghelp = LoadLibraryA("dbghelp.dll");
        if (!dbghelp) return SymFromAddrFn(nullptr);
        auto set_options = reinterpret_cast<SymSetOptionsFn>(GetProcAddress(dbghelp, "SymSetOptions"));
        auto initialize = reinterpret_cast<SymInitializeFn>(GetProcAddress(dbghelp, "SymInitialize"));
        auto from = reinterpret_cast<SymFromAddrFn>(GetProcAddress(dbghelp, "SymFromAddr"));
        if (!set_options || !initialize || !from) return SymFromAddrFn(nullptr);
        set_options(SYMOPT_DEFERRED_LOADS | SYMOPT_UNDNAME | SYMOPT_FAIL_CRITICAL_ERRORS);
        return initialize(GetCurrentProcess(), nullptr, TRUE) ? from : SymFromAddrFn(nullptr);
    }();
    char out[512] = {};
    HMODULE module = nullptr;
    char path[MAX_PATH] = {};
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           static_cast<LPCSTR>(pc), &module) &&
        GetModuleFileNameA(module, path, sizeof path)) {
        const char* base = std::strrchr(path, '\\');
        std::snprintf(out, sizeof out, "%s+0x%llx", base ? base + 1 : path,
                      static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(pc) -
                                                      reinterpret_cast<std::uintptr_t>(module)));
    } else {
        std::snprintf(out, sizeof out, "0x%llx", static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(pc)));
    }
    std::string name = out;
    if (from_addr) {
        alignas(SYMBOL_INFO) char storage[sizeof(SYMBOL_INFO) + 256] = {};
        auto* symbol = reinterpret_cast<SYMBOL_INFO*>(storage);
        symbol->SizeOfStruct = sizeof(SYMBOL_INFO);
        symbol->MaxNameLen = 255;
        DWORD64 displacement = 0;
        if (from_addr(GetCurrentProcess(), reinterpret_cast<DWORD64>(pc), &displacement, symbol)) {
            std::snprintf(out, sizeof out, " %s+0x%llx", symbol->Name, static_cast<unsigned long long>(displacement));
            name += out;
        }
    }
    return name;
}

// PROJECTL6_IMPORT_REGIONS: the host regions under a title-window import [lo, hi) as VirtualQuery sees them now, one line per
// region (allocation base, state, protection, type), the one holding `fault` marked; and the working-set state
// (QueryWorkingSetEx) of the faulting page and of each of the import's 64 KiB pages (their first 4 KiB). Pages of a
// host-pointer import the driver did not keep pinned would show out of the working set after a trim. Fault report only.
void pl6_import_region_report(std::uint64_t lo, std::uint64_t hi, std::uint64_t fault) {
    unsigned regions = 0;
    for (std::uint64_t p = lo; p < hi && regions < 24;) {
        MEMORY_BASIC_INFORMATION q{};
        if (!VirtualQuery(reinterpret_cast<const void*>(p), &q, sizeof q) || !q.RegionSize) {
            std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_IMPORT_REGIONS: 0x%llx: VirtualQuery failed\n",
                         static_cast<unsigned long long>(p));
            break;
        }
        const std::uint64_t base = std::max<std::uint64_t>(reinterpret_cast<std::uint64_t>(q.BaseAddress), lo);
        const std::uint64_t end = std::min<std::uint64_t>(reinterpret_cast<std::uint64_t>(q.BaseAddress) + q.RegionSize, hi);
        ++regions;
        std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_IMPORT_REGIONS: 0x%llx..0x%llx allocation 0x%llx state 0x%lx protect "
                     "0x%lx type 0x%lx%s\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(end),
                     static_cast<unsigned long long>(reinterpret_cast<std::uint64_t>(q.AllocationBase)), q.State,
                     q.Protect, q.Type, fault >= base && fault < end ? "  <- THE FAULTING PAGE" : "");
        if (end <= p) break;
        p = end;
    }
    const std::size_t pages = std::size_t((hi - lo) >> 16);
    if (!pages || pages > (std::size_t(1) << 20)) return;
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> ws(pages + 1);
    for (std::size_t i = 0; i < pages; ++i) ws[i].VirtualAddress = reinterpret_cast<void*>(lo + (std::uint64_t(i) << 16));
    ws[pages].VirtualAddress = reinterpret_cast<void*>(fault & ~std::uint64_t(0xfff));
    if (!QueryWorkingSetEx(GetCurrentProcess(), ws.data(), DWORD(ws.size() * sizeof ws[0]))) {
        std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_IMPORT_REGIONS: %u region(s); QueryWorkingSetEx failed (%lu)\n", regions,
                     GetLastError());
        return;
    }
    std::size_t invalid = 0, locked = 0, first_invalid = pages;
    for (std::size_t i = 0; i < pages; ++i) {
        if (!ws[i].VirtualAttributes.Valid) {
            if (!invalid++) first_invalid = i;
        } else if (ws[i].VirtualAttributes.Locked) {
            ++locked;
        }
    }
    const auto& f = ws[pages].VirtualAttributes;
    std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_IMPORT_REGIONS: %u host region(s) under the import; working set: %zu of its "
                 "%zu pages not resident in it (first 0x%llx), %zu locked; the faulting 4 KiB page: valid %u, locked %u, "
                 "shared %u, share count %u (not resident: trimmed, or never touched since the import)\n",
                 regions, invalid, pages,
                 static_cast<unsigned long long>(first_invalid < pages ? lo + (std::uint64_t(first_invalid) << 16) : 0),
                 locked, unsigned(f.Valid), unsigned(f.Locked), unsigned(f.Shared), unsigned(f.ShareCount));
}

}  // namespace rt::d3d12::vk_tu
