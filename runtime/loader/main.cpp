// projectl6rt: native runtime for the Xbox Series build.
//
//   projectl6rt --dry-run <image> [--game-dir DIR] [--overlay DIR]
//       Maps the image and its bundled modules, applies relocations, binds every import, installs static TLS for
//       this thread and prints a report. No code from the mapped images
//       runs. TLS needs the runtime's own projectl6rt_tls_host.dll, which reserves the module TLS index; system DLLs are
//       loaded to resolve host imports, as before.
//
//   projectl6rt --init <image> [--game-dir DIR] [--overlay DIR]
//       The same mapping, then each loaded DLL's TLS callbacks and DllMain(DLL_PROCESS_ATTACH) are run.
//
//   projectl6rt --run <exe> [--game-dir DIR] [--overlay DIR] [--trace-d3d12] [--trace FILE] [-- game arguments...]
//       The same, then the EXE's own TLS callbacks and its entry point, on a game thread. The game's argv and
//       command line are <exe name> plus the arguments after "--"; exit/ExitProcess from the game end the run
//       (loader/process.cpp). projectl6rt prints the binding report first and returns the game's exit code.
//
//   projectl6rt --precompile (also --precompile-pipelines, or PROJECTL6_PRECOMPILE=1 with no arguments)
//       No title: makes the Vulkan device, compiles every pipeline of %LOCALAPPDATA%\ProjectL6\pso_journal.bin (what
//       earlier runs created) and every deferred compute shader of %LOCALAPPDATA%\ProjectL6\lazy_compute.txt (what
//       earlier runs' titles created, used or not; PROJECTL6_PRECOMPILE_ALL=1: every compute shader of the library at
//       or over PROJECTL6_LAZY_COMPUTE_WORDS) into %LOCALAPPDATA%\ProjectL6\pipeline_cache.bin, with each one's time,
//       and exits.
//
//   projectl6rt --precompile-gpl
//       As --precompile with PROJECTL6_GPL=1, for graphics pipeline libraries (vk/graphics_pipeline_library.h): the
//       journal's pipelines, then every VS, MS and PS of the library as its own part, into
//       %LOCALAPPDATA%\ProjectL6\pipeline_cache_gpl.bin (pipeline_cache.bin is not touched by it); deferred compute
//       is left to --precompile. Game runs with PROJECTL6_GPL=1 then link their graphics pipelines from those parts.
//
// --game-dir is also where a title's GAME: paths read from; anything it writes or deletes goes to the overlay
// (--overlay, default <game-dir>/overlay) so the package is never modified (xbox/file_system.cpp).
#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <windows.h>
#include <dbghelp.h>
#include <tlhelp32.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <intrin.h>
#include <io.h>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <map>
#include <string>
#include <system_error>
#include <vector>

#include "base_reservation.h"
#include "code_hooks.h"
#include "../diag/bink_trace.h"
#include "mods.h"
#include "pe_loader.h"
#include "../diag/startup_timing.h"
#include "../diag/frame_times.h"  // the last PresentX, for the title watchdog line
#include "../diag/d3d12_trace.h"
#include "../xbox/file_system.h"
#include "process_shim.h"
#include "shims.h"
#include "startup_trace.h"
#include "../diag/heap_trace.h"
#include "../diag/page_trace.h"
#ifdef PROJECTL6_VULKAN_DEVICE
#include "../d3d12/com/d3d12_com.h"
#include "../d3d12/xs/d3d12_xs_device.h"
#endif

namespace {

const char* binding_name(rt::Binding b) {
    switch (b) {
        case rt::Binding::Shim: return "shim";
        case rt::Binding::Host: return "host";
        case rt::Binding::Module: return "module";
        default: return "UNIMPLEMENTED";
    }
}

// Module TLS index 0 for the game's executable (rt::reserve_tls_index0), from the CRT's initializer table: .CRT$XCT
// runs after the C runtime is set up and before every C++ dynamic initializer of projectl6rt (.CRT$XCU), so before any of
// projectl6rt's code can have started a thread. The frames above it (wmainCRTStartup, __scrt_common_main_seh, _initterm)
// hold no TLS slot address. The result is read again where an image is run.
void __cdecl reserve_tls_index0_at_start() { rt::reserve_tls_index0(); }
#pragma section(".CRT$XCT", read)
extern "C" __declspec(allocate(".CRT$XCT")) void(__cdecl* const projectl6rt_reserve_tls_index0)() =
    reserve_tls_index0_at_start;
#pragma comment(linker, "/INCLUDE:projectl6rt_reserve_tls_index0")

int usage() {
    std::fprintf(stderr,
                 "usage: projectl6rt --dry-run <image> [--game-dir DIR] [--overlay DIR] [--mods DIR] [--archetype-lookup RVA[,ARG]] [--view-mode-getter RVA] [--trace FILE]\n"
                 "       projectl6rt --init <image> [--game-dir DIR] [--overlay DIR] [--mods DIR] [--archetype-lookup RVA[,ARG]] [--view-mode-getter RVA] [--trace-d3d12] [--trace FILE]\n"
                 "       projectl6rt --run <exe> [--game-dir DIR] [--overlay DIR] [--mods DIR] [--archetype-lookup RVA[,ARG]] [--view-mode-getter RVA] [--trace-d3d12] [--trace FILE] [-- game arguments...]\n"
                 "       projectl6rt --precompile | --precompile-pipelines   (or PROJECTL6_PRECOMPILE=1)\n"
                 "       projectl6rt --precompile-gpl   (graphics pipeline library parts; PROJECTL6_GPL=1 runs use them)\n");
    return 2;
}

}  // namespace


// Xbox titles may hook XMemAlloc through an exported table, __XMemAllocationHooks__ ({alloc, free, ...}; the retail
// executable exports it at RVA 0x6844380). The console's D3D12 takes a shader-visible descriptor heap's memory from
// XMemAlloc, and the title uses its hook to place the heap at an address of its own (registered per thread right
// before CreateDescriptorHeap, matched by allocator id 0x80 in attribute bits 16..23, object type 4 in bits 0..13 and
// the size), then checks that GetCPUDescriptorHandleForHeapStart returns that address. ASSUMPTION: the remaining
// attribute bits the console's D3D12 sets are unknown and passed as 0; the hook reads only these.
#ifdef PROJECTL6_VULKAN_DEVICE
namespace {
using TitleXMemAlloc = void*(__stdcall*)(SIZE_T, unsigned long long);
TitleXMemAlloc g_title_xmem_alloc = nullptr;
using TitleXMemFree = void(__stdcall*)(void*, unsigned long long);

void* place_descriptor_heap(std::size_t bytes) {
    constexpr unsigned long long kD3dHeapAttributes = (0x80ull << 16) | 4;
    void* const p = g_title_xmem_alloc(bytes, kD3dHeapAttributes);
    static int logged = 0;
    if (logged < 8) {
        ++logged;
        std::fprintf(stderr, "[rt] d3d12: shader-visible descriptor heap of %zu bytes placed by the title's XMemAlloc "
                     "hook at %p\n", bytes, p);
    }
    return p;
}
}  // namespace
#endif

// CLZERO (0F 01 FC) is an AMD instruction (the console's Zen 2 has it); the retail executable zeroes memory with it in
// eleven places (build A: RVA 0x4c81c97 and ten in the memset at 0x4e8aa70..0x4e8abb4). On a CPU without it (CPUID
// 0x80000008 EBX bit 0) each one raises STATUS_ILLEGAL_INSTRUCTION; this handler does what the instruction does --
// zero the 64-byte line RAX points into -- and steps over it.
LONG CALLBACK emulate_clzero(EXCEPTION_POINTERS* info) {
    if (!info || !info->ExceptionRecord || !info->ContextRecord ||
        info->ExceptionRecord->ExceptionCode != STATUS_ILLEGAL_INSTRUCTION)
        return EXCEPTION_CONTINUE_SEARCH;
    CONTEXT& c = *info->ContextRecord;
    const auto* ip = reinterpret_cast<const unsigned char*>(c.Rip);
    if (ip[0] != 0x0f || ip[1] != 0x01 || ip[2] != 0xfc) return EXCEPTION_CONTINUE_SEARCH;
    std::memset(reinterpret_cast<void*>(c.Rax & ~std::uint64_t{63}), 0, 64);
    c.Rip += 3;
    return EXCEPTION_CONTINUE_EXECUTION;
}

// MONITORX (0F 01 FA) and MWAITX (0F 01 FB) are AMD instructions too (CPUID 0x80000001 ECX bit 29). The retail
// executable waits on a fence's completed value with them (build A: MONITORX at RVA 0x4fb0bd7, on the address device
// fence slot 12 hands out), in a loop that reads the value again after each wait. Without them, MONITORX arms
// nothing and MWAITX yields the processor once: the same loop, polling.
LONG CALLBACK emulate_monitorx(EXCEPTION_POINTERS* info) {
    if (!info || !info->ExceptionRecord || !info->ContextRecord ||
        info->ExceptionRecord->ExceptionCode != STATUS_ILLEGAL_INSTRUCTION)
        return EXCEPTION_CONTINUE_SEARCH;
    CONTEXT& c = *info->ContextRecord;
    const auto* ip = reinterpret_cast<const unsigned char*>(c.Rip);
    if (ip[0] != 0x0f || ip[1] != 0x01 || (ip[2] != 0xfa && ip[2] != 0xfb)) return EXCEPTION_CONTINUE_SEARCH;
    if (ip[2] == 0xfb) SwitchToThread();
    c.Rip += 3;
    return EXCEPTION_CONTINUE_EXECUTION;
}

void install_monitorx_emulation() {
    int regs[4] = {};
    __cpuid(regs, static_cast<int>(0x80000001));
    if (static_cast<unsigned>(regs[2]) & (1u << 29)) return;  // the CPU has MONITORX/MWAITX
    AddVectoredExceptionHandler(1, &emulate_monitorx);
    std::fprintf(stderr, "[rt] this CPU has no MONITORX/MWAITX; the title's waits on them poll\n");
}

// INSERTQ and EXTRQ with immediates (SSE4a, CPUID 0x80000001 ECX bit 6) are AMD instructions as well; the retail
// executable packs half floats with INSERTQ in 19 places (build A: RVA 0x2e7ff1, reached once the boot passes its
// first UI page). Encodings: F2 [REX] 0F 78 /r ib ib (INSERTQ xmm1, xmm2, len, idx) and 66 [REX] 0F 78 /0 ib ib
// (EXTRQ xmm1, len, idx), register operands only. A length of 0 means 64. Only the low quadword of the destination is
// defined; the upper one is left as it is, as the hardware does.
LONG CALLBACK emulate_sse4a(EXCEPTION_POINTERS* info) {
    if (!info || !info->ExceptionRecord || !info->ContextRecord ||
        info->ExceptionRecord->ExceptionCode != STATUS_ILLEGAL_INSTRUCTION)
        return EXCEPTION_CONTINUE_SEARCH;
    CONTEXT& c = *info->ContextRecord;
    const auto* ip = reinterpret_cast<const unsigned char*>(c.Rip);
    const unsigned char prefix = ip[0];
    if (prefix != 0xf2 && prefix != 0x66) return EXCEPTION_CONTINUE_SEARCH;
    std::size_t k = 1;
    unsigned char rex = 0;
    if ((ip[k] & 0xf0) == 0x40) rex = ip[k++];
    if (ip[k] != 0x0f || ip[k + 1] != 0x78) return EXCEPTION_CONTINUE_SEARCH;
    const unsigned char modrm = ip[k + 2];
    if ((modrm >> 6) != 3) return EXCEPTION_CONTINUE_SEARCH;
    const unsigned len_field = ip[k + 3] & 63, idx = ip[k + 4] & 63;
    const unsigned len = len_field ? len_field : 64;
    const unsigned reg = ((modrm >> 3) & 7) | ((rex & 4) ? 8 : 0);
    const unsigned rm = (modrm & 7) | ((rex & 1) ? 8 : 0);
    M128A* const xmm = &c.Xmm0;
    const std::uint64_t mask = len >= 64 ? ~std::uint64_t{0} : ((std::uint64_t{1} << len) - 1);
    if (prefix == 0xf2) {  // INSERTQ xmm[reg], xmm[rm], len, idx
        const std::uint64_t src = xmm[rm].Low & mask;
        const std::uint64_t field = idx >= 64 ? 0 : (mask << idx);
        xmm[reg].Low = (xmm[reg].Low & ~field) | (idx >= 64 ? 0 : (src << idx));
    } else {  // EXTRQ xmm[rm], len, idx (the reg field is /0)
        if ((modrm >> 3) & 7) return EXCEPTION_CONTINUE_SEARCH;
        xmm[rm].Low = idx >= 64 ? 0 : ((xmm[rm].Low >> idx) & mask);
    }
    c.Rip += k + 5;
    return EXCEPTION_CONTINUE_EXECUTION;
}

void install_sse4a_emulation() {
    int regs[4] = {};
    __cpuid(regs, static_cast<int>(0x80000001));
    if (static_cast<unsigned>(regs[2]) & (1u << 6)) return;  // the CPU has SSE4a
    AddVectoredExceptionHandler(1, &emulate_sse4a);
    std::fprintf(stderr, "[rt] this CPU has no SSE4a; the title's INSERTQ/EXTRQ instructions are emulated\n");
}

void install_clzero_emulation() {
    install_monitorx_emulation();
    install_sse4a_emulation();
    int regs[4] = {};
    __cpuid(regs, static_cast<int>(0x80000000));
    if (static_cast<unsigned>(regs[0]) >= 0x80000008u) {
        __cpuid(regs, static_cast<int>(0x80000008));
        if (regs[1] & 1) return;  // the CPU has CLZERO
    }
    AddVectoredExceptionHandler(1, &emulate_clzero);
    std::fprintf(stderr, "[rt] this CPU has no CLZERO; the title's CLZERO instructions are emulated\n");
}

// A crash of the title used to leave nothing in the log (WER's APPCRASH only: c0000005 at
// title+0x2b8035, a vtable call through a null object). Two lines now:
//  - "[rt] crash:" from the unhandled-exception filter: code, where, the address and access, the registers, the
//    page's state and the unwound stack; stderr is flushed after it.
//  - "[rt] null access:" from a vectored handler for an access violation below 64 KiB in any code (the first 16,
//    then every 256th): the title may still handle it, so it is a hint, not a crash. It never handles anything.
// An MSVC C++ throw (0xE06D7363, magic 0x19930520): [1] the thrown object, [2] its ThrowInfo, [3] the thrower's image
// base (the RVAs in ThrowInfo are from it). Returns the thrown types (their decorated names, ".J" = long, an HRESULT)
// and, for a std::exception, what() (MSVC keeps the text pointer at object+8), for a 32-bit integer its value, else
// the object's first words. Every read goes through ReadProcessMemory: nothing here can fault. Empty when it is not
// such a record.
std::string cpp_throw_text(const EXCEPTION_RECORD* r) {
    if (r->ExceptionCode != 0xE06D7363 || r->NumberParameters < 4 || r->ExceptionInformation[0] != 0x19930520)
        return {};
    const std::uint64_t object = r->ExceptionInformation[1], info = r->ExceptionInformation[2],
                        base = r->ExceptionInformation[3];
    const auto read = [](std::uint64_t at, void* out, std::size_t n) {
        SIZE_T got = 0;
        return at >= 0x10000 &&
               ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(at), out, n, &got) && got == n;
    };
    const auto read_str = [&](std::uint64_t at, std::size_t max) {
        std::string s;
        char c = 0;
        while (s.size() < max && read(at + s.size(), &c, 1) && c) s += (c >= 0x20 && c < 0x7f) ? c : '?';
        return s;
    };
    std::string out = " thrown by " + rt::startup_trace::where(base) + " types";
    bool is_exception = false, is_int = false;
    std::int32_t header[4] = {};  // attributes, unwind, forward compat, catchable type array (RVAs)
    std::int32_t count = 0;
    if (base && info && read(info, header, sizeof header) && header[3] &&
        read(base + std::uint32_t(header[3]), &count, 4)) {
        for (std::int32_t i = 0; i < count && i < 8; ++i) {
            std::int32_t type_rva = 0, type[2] = {};  // CatchableType: properties, TypeDescriptor RVA
            if (!read(base + std::uint32_t(header[3]) + 4 + 4 * std::uint32_t(i), &type_rva, 4) ||
                !read(base + std::uint32_t(type_rva), type, 8))
                break;
            const std::string name = read_str(base + std::uint32_t(type[1]) + 16, 96);  // past vftable and spare
            out += " " + name;
            is_exception |= name == ".?AVexception@std@@";
            is_int |= i == 0 && (name == ".J" || name == ".H" || name == ".K" || name == ".I");
        }
    } else {
        out += " (unreadable ThrowInfo)";
    }
    char line[160];
    std::uint32_t value = 0;
    std::uint64_t w[4] = {};
    if (is_exception) {
        std::uint64_t text = 0;
        out += " what \"" + (read(object + 8, &text, 8) ? read_str(text, 240) : std::string("?")) + "\"";
    } else if (is_int && read(object, &value, 4)) {
        std::snprintf(line, sizeof line, " value 0x%08x", value);
        out += line;
    } else if (read(object, w, sizeof w)) {
        std::snprintf(line, sizeof line, " object %llx %llx %llx %llx", static_cast<unsigned long long>(w[0]),
                      static_cast<unsigned long long>(w[1]), static_cast<unsigned long long>(w[2]),
                      static_cast<unsigned long long>(w[3]));
        out += line;
    }
    return out;
}

void log_crash(const char* tag, const EXCEPTION_POINTERS* info) {
    const EXCEPTION_RECORD* r = info->ExceptionRecord;
    if (const std::string thrown = cpp_throw_text(r); !thrown.empty())
        std::fprintf(stderr, "[rt] %s: C++ exception%s\n", tag, thrown.c_str());
    const CONTEXT* c = info->ContextRecord;
    std::string access;
    if (r->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r->NumberParameters >= 2) {
        const auto at = static_cast<unsigned long long>(r->ExceptionInformation[1]);
        MEMORY_BASIC_INFORMATION m{};
        char line[192];
        const bool q = VirtualQuery(reinterpret_cast<void*>(r->ExceptionInformation[1]), &m, sizeof(m)) == sizeof(m);
        std::snprintf(line, sizeof line, " %s 0x%llx (page state 0x%lx type 0x%lx protect 0x%lx)",
                      r->ExceptionInformation[0] == 1 ? "write" : r->ExceptionInformation[0] == 8 ? "execute" : "read",
                      at, q ? m.State : 0ul, q ? m.Type : 0ul, q ? m.Protect : 0ul);
        access = line;
    }
    std::fprintf(stderr, "[rt] %s: exception 0x%08lx at %s%s thread %lu\n", tag, r->ExceptionCode,
                 rt::startup_trace::where(reinterpret_cast<uint64_t>(r->ExceptionAddress)).c_str(), access.c_str(),
                 GetCurrentThreadId());
    // The title has a GPU watchdog of its own: with no frame done for ~30 s it writes to (or calls) address 0 on
    // purpose. A write or call at 0 after over 25 s without a PresentX is named so; a read at 0, a fault while frames
    // still come, or one before the first PresentX (a boot-time call through a null pointer) is not.
    if (r->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r->NumberParameters >= 2 && r->ExceptionInformation[1] == 0 &&
        (r->ExceptionInformation[0] == 1 || r->ExceptionInformation[0] == 8)) {
        const std::uint64_t last = pl6::frame_times::g_last_present_ms.load(std::memory_order_relaxed);
        const std::uint64_t now = pl6::frame_times::steady_ms();
        const char* what = r->ExceptionInformation[0] == 1 ? "write" : "call";
        if (last && now - last > 25'000)
            std::fprintf(stderr, "[rt] %s: likely the title watchdog (a %s at 0 after %.1f s without a present)\n", tag,
                         what, double(now - last) / 1000.0);
    }
    if (c) {
        std::fprintf(stderr,
                     "[rt] %s: rax %llx rbx %llx rcx %llx rdx %llx rsi %llx rdi %llx rbp %llx rsp %llx r8 %llx r9 %llx "
                     "r10 %llx r11 %llx r12 %llx r13 %llx r14 %llx r15 %llx\n",
                     tag, c->Rax, c->Rbx, c->Rcx, c->Rdx, c->Rsi, c->Rdi, c->Rbp, c->Rsp, c->R8, c->R9, c->R10, c->R11,
                     c->R12, c->R13, c->R14, c->R15);
        std::fprintf(stderr, "[rt] %s: stack %s\n", tag, rt::startup_trace::detail::stack_from(*c).c_str());
        // A call through a null pointer (rip 0) leaves no frame to unwind ("stack []"): the caller's return address
        // is at [rsp]. The words at rsp..rsp+0x40, and the first 8 further up (to rsp+0x400) that point into
        // executable code, each as module+offset.
        std::uint64_t words[0x80] = {};
        SIZE_T got = 0;
        ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(c->Rsp), words, sizeof words, &got);
        const std::size_t count = got / sizeof(std::uint64_t);
        std::string near_rsp, code;
        int found = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const std::uint64_t w = words[i];
            if (i <= 8) near_rsp += " " + rt::startup_trace::where(w);
            if (i > 8 && found < 8 && w > 0x10000) {
                MEMORY_BASIC_INFORMATION m{};
                if (VirtualQuery(reinterpret_cast<const void*>(w), &m, sizeof m) == sizeof m && m.State == MEM_COMMIT &&
                    (m.Protect & (PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY))) {
                    char at[32];
                    std::snprintf(at, sizeof at, " [rsp+0x%zx]=", i * 8);
                    code += at + rt::startup_trace::where(w);
                    ++found;
                }
            }
        }
        std::fprintf(stderr, "[rt] %s: [rsp..rsp+0x40]%s\n", tag, near_rsp.c_str());
        if (!code.empty()) std::fprintf(stderr, "[rt] %s: code addresses further up:%s\n", tag, code.c_str());
    }
    std::fflush(stderr);
}

LPTOP_LEVEL_EXCEPTION_FILTER g_previous_filter = nullptr;

// A minidump of the crash (PROJECTL6_MINIDUMP=0 turns it off) in %USERPROFILE%\Documents\ProjectL6\scratch\
// crash_<time>.dmp: threads, stacks, modules, data sections and the memory the stacks point at (PROJECTL6_CRASH_THREADS: the
// other threads' stacks too, crash_threads), plus up to 32
// extra ranges: 4 KiB around every general register that points at readable memory and 1 KiB around the
// qword each points at (an object's vtable). The whole heap is not written: the process commits tens of GiB.
// PROJECTL6_CRASH_THREADS adds up to kThreadRanges more: the live part of every other thread's stack (crash_threads).
constexpr unsigned kRegisterRanges = 32, kThreadRanges = 512;
struct DumpRanges {
    std::uint64_t base[kRegisterRanges + kThreadRanges];
    std::uint32_t size[kRegisterRanges + kThreadRanges];
    unsigned count = 0, next = 0;
};

bool readable_range(std::uint64_t at, std::uint64_t& from, std::uint64_t& to) {
    MEMORY_BASIC_INFORMATION m{};
    if (at < 0x10000 || !VirtualQuery(reinterpret_cast<const void*>(at), &m, sizeof m) || m.State != MEM_COMMIT ||
        (m.Protect & (PAGE_NOACCESS | PAGE_GUARD)) || !m.Protect)
        return false;
    const std::uint64_t lo = reinterpret_cast<std::uint64_t>(m.BaseAddress), hi = lo + m.RegionSize;
    from = from < lo ? lo : from;
    to = to > hi ? hi : to;
    return from < to;
}

void add_dump_range(DumpRanges& r, std::uint64_t at, std::uint64_t before, std::uint64_t after) {
    if (r.count >= kRegisterRanges + kThreadRanges) return;
    std::uint64_t from = at > before ? at - before : 0, to = at + after;
    if (!readable_range(at, from, to)) return;
    r.base[r.count] = from;
    r.size[r.count] = std::uint32_t(to - from);
    ++r.count;
}

BOOL CALLBACK dump_callback(PVOID param, const PMINIDUMP_CALLBACK_INPUT input, PMINIDUMP_CALLBACK_OUTPUT output) {
    auto* r = static_cast<DumpRanges*>(param);
    if (!input || !output) return TRUE;
    if (input->CallbackType == MemoryCallback) {
        if (r->next >= r->count) return FALSE;
        output->MemoryBase = r->base[r->next];
        output->MemorySize = r->size[r->next];
        ++r->next;
        return TRUE;
    }
    return TRUE;
}

// PROJECTL6_CRASH_THREADS (default 1; 0: off, as before): at a title crash, every other thread's context and the live part
// of its stack (rsp - 0x100 up to 64 KiB above it, bounded by the stack's base) go into the minidump (the in-process
// MiniDumpWriteDump kept only the crashing thread's stack: runs 201/218), and each thread whose stack holds a return
// address on the watched path is logged with rip, its first 16 code words in the crash's title module from rsp up
// (a scan: dead locals too), its unwound frames and the title's per-thread lock id (title_tls_id):
//   [rt] crash: other thread <tid> on the watched path (rip <a>), title code words from rsp up: +0x<rva> ...
//   [rt] crash: other thread <tid> unwound: +0x<rva>|0x<host address> ... | title TLS id 0x<id>
// Addresses are named by the title image range only (no module lookup, which can wait for the loader lock).
// The watched path (PROJECTL6_CRASH_THREADS_RVAS: comma-separated RVAs or lo-hi ranges, hex, in the title module the crash
// is in) defaults to the loading unit of the 181/201/218 crashes: 2590000-25a0000, 434277a, 256fbdf, 52aa990-52aab00.
// Each thread is suspended alone, only while its context and stack are copied into a static buffer (nothing
// allocates while another thread is held); the copy is examined after the thread runs again.
struct ThreadRanges {
    std::uint64_t base[kThreadRanges];
    std::uint32_t size[kThreadRanges];
    std::atomic<unsigned> count{0};  // entries below it are complete
} g_thread_ranges;
std::atomic<bool> g_crash_scan_stop{false};  // set when the scan ran past its time (crash_threads)
DWORD g_crashing_thread = 0;  // its stack is the minidump's own; the scan (on a helper thread) skips it

// The title's per-thread owner id, which its recursive locks compare (0x140004B40): the TLS block of module index 0
// + 0x1454, filled from GetCurrentThreadId (-1 until the thread first locks). PROJECTL6_CRASH_THREADS_TLS_OFFSET (hex,
// default 1454) moves it. Read from the thread's TEB (ThreadLocalStoragePointer at +0x58, slot 0); false when
// unreadable.
bool title_tls_id(const void* teb, std::uint32_t& id) {
    static const std::uint64_t offset = [] {
        char v[24] = {};
        return pl6_env::GetA("PROJECTL6_CRASH_THREADS_TLS_OFFSET", v, sizeof v) && v[0]
                   ? std::strtoull(v, nullptr, 16)
                   : 0x1454ull;
    }();
    std::uint64_t slots = 0, block = 0;
    SIZE_T got = 0;
    const HANDLE self = GetCurrentProcess();
    return teb && ReadProcessMemory(self, static_cast<const char*>(teb) + 0x58, &slots, sizeof slots, &got) && slots &&
           ReadProcessMemory(self, reinterpret_cast<const void*>(slots), &block, sizeof block, &got) && block &&
           ReadProcessMemory(self, reinterpret_cast<const void*>(block + offset), &id, sizeof id, &got);
}

bool crash_threads_on() {
    char v[4] = {};
    return !(pl6_env::GetA("PROJECTL6_CRASH_THREADS", v, sizeof v) && v[0] == '0');
}

struct RvaRange {
    std::uint64_t lo, hi;
};

unsigned watched_rvas(RvaRange* out, unsigned cap) {
    char text[512] = {};
    const char* spec = "2590000-25a0000,434277a,256fbdf,52aa990-52aab00";
    if (pl6_env::GetA("PROJECTL6_CRASH_THREADS_RVAS", text, sizeof text) && text[0]) spec = text;
    unsigned n = 0;
    for (const char* p = spec; *p && n < cap;) {
        char* end = nullptr;
        const std::uint64_t lo = std::strtoull(p, &end, 16);
        if (end == p) break;
        std::uint64_t hi = lo + 1;
        p = end;
        if (*p == '-') {
            hi = std::strtoull(p + 1, &end, 16);
            p = end;
        }
        out[n++] = {lo, hi};
        while (*p == ',' || *p == ' ') ++p;
    }
    return n;
}

// The title module of `address` ("<module>+0x<rva>" from module_offset, not "host:..."): its name and the rva.
bool title_rva(std::uint64_t address, std::string& module, std::uint64_t& rva) {
    const std::string w = rt::startup_trace::where(address);
    const std::size_t plus = w.rfind("+0x");
    if (plus == std::string::npos || w.rfind("host:", 0) == 0) return false;
    module = w.substr(0, plus);
    rva = std::strtoull(w.c_str() + plus + 3, nullptr, 16);
    return true;
}

void crash_threads_scan(const EXCEPTION_POINTERS* info) {
    std::string crash_module;
    std::uint64_t crash_rva = 0, module_address = reinterpret_cast<std::uint64_t>(info->ExceptionRecord->ExceptionAddress);
    if (!title_rva(module_address, crash_module, crash_rva) && info->ContextRecord) {
        // A crash in a host module (a CRT memcpy): the module of the first title code address above rsp.
        std::uint64_t words[0x80] = {};
        SIZE_T got = 0;
        ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(info->ContextRecord->Rsp), words,
                          sizeof words, &got);
        for (std::size_t i = 0; i < got / 8 && crash_module.empty(); ++i)
            if (title_rva(words[i], crash_module, crash_rva)) module_address = words[i];
    }
    RvaRange watched[32];
    const unsigned watch_count = watched_rvas(watched, 32);
    // The crash module's image range: the scan below tests and names addresses by it, with no module_offset call
    // (a host address there goes to GetModuleHandleExW, which waits for the loader lock: a thread that holds it
    // and waits for the crashed thread would stop the scan).
    std::uint64_t image_lo = 0, image_hi = 0;
    if (!crash_module.empty()) {
        image_lo = module_address - crash_rva;
        IMAGE_DOS_HEADER dos{};
        IMAGE_NT_HEADERS64 nt{};
        SIZE_T got = 0;
        if (ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(image_lo), &dos, sizeof dos, &got) &&
            dos.e_magic == IMAGE_DOS_SIGNATURE &&
            ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(image_lo + dos.e_lfanew), &nt, sizeof nt,
                              &got) &&
            nt.Signature == IMAGE_NT_SIGNATURE)
            image_hi = image_lo + nt.OptionalHeader.SizeOfImage;
    }
    const auto in_image = [&](std::uint64_t a) { return a >= image_lo && a < image_hi; };
    const auto name = [&](std::uint64_t a) {
        char b[64];
        if (in_image(a)) std::snprintf(b, sizeof b, "+0x%llx", static_cast<unsigned long long>(a - image_lo));
        else std::snprintf(b, sizeof b, "0x%llx", static_cast<unsigned long long>(a));
        return std::string(b);
    };
    using QueryFn = LONG(NTAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
    const auto query =
        reinterpret_cast<QueryFn>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQueryInformationThread"));
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    static std::uint64_t stack[0x2000];  // 64 KiB: one thread at a time
    THREADENTRY32 entry{sizeof entry};
    const DWORD pid = GetCurrentProcessId(), self = GetCurrentThreadId();
    unsigned threads = 0, on_path = 0;
    for (BOOL more = Thread32First(snap, &entry); more && !g_crash_scan_stop.load(); more = Thread32Next(snap, &entry)) {
        if (entry.th32OwnerProcessID != pid || entry.th32ThreadID == self || entry.th32ThreadID == g_crashing_thread)
            continue;
        HANDLE t = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE,
                              entry.th32ThreadID);
        if (!t) continue;
        struct BasicInformation {
            LONG exit_status;
            PVOID teb;
            PVOID client_id[2];
            ULONG_PTR affinity;
            LONG priority, base_priority;
        } basic{};
        std::uint64_t tib[3] = {};  // ExceptionList, StackBase, StackLimit
        SIZE_T got = 0;
        if (!query || query(t, 0 /*ThreadBasicInformation*/, &basic, sizeof basic, nullptr) < 0 || !basic.teb ||
            !ReadProcessMemory(GetCurrentProcess(), basic.teb, tib, sizeof tib, &got) || tib[1] <= tib[2]) {
            CloseHandle(t);
            continue;
        }
        CONTEXT c{};
        c.ContextFlags = CONTEXT_FULL;
        bool have = false;
        std::uint64_t from = 0, words = 0;
        if (SuspendThread(t) != DWORD(-1)) {
            have = GetThreadContext(t, &c) != 0;
            if (have && c.Rsp >= tib[2] && c.Rsp < tib[1]) {
                from = c.Rsp - std::min<std::uint64_t>(0x100, c.Rsp - tib[2]);
                const std::uint64_t to = std::min<std::uint64_t>(tib[1], from + sizeof stack);
                got = 0;
                ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(from), stack, SIZE_T(to - from),
                                  &got);
                words = got / 8;
            }
            ResumeThread(t);
        }
        CloseHandle(t);
        if (!have) continue;
        ++threads;
        if (const unsigned n = g_thread_ranges.count.load(); words && n < kThreadRanges && !g_crash_scan_stop.load()) {
            g_thread_ranges.base[n] = from;
            g_thread_ranges.size[n] = std::uint32_t(words * 8);
            g_thread_ranges.count.store(n + 1);
        }
        if (!image_hi || !watch_count) continue;
        // Return addresses from rsp up: executable words in the crash's title module.
        std::uint64_t frames[16];
        unsigned frame_count = 0;
        bool hit = false;
        std::uint64_t exec_lo = 0, exec_hi = 0;
        for (std::uint64_t i = (c.Rsp - from) / 8; i < words; ++i) {
            const std::uint64_t w = stack[i];
            if (!in_image(w)) continue;
            if (w < exec_lo || w >= exec_hi) {
                MEMORY_BASIC_INFORMATION m{};
                if (VirtualQuery(reinterpret_cast<const void*>(w), &m, sizeof m) != sizeof m ||
                    m.State != MEM_COMMIT ||
                    !(m.Protect & (PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)))
                    continue;
                exec_lo = reinterpret_cast<std::uint64_t>(m.BaseAddress);
                exec_hi = exec_lo + m.RegionSize;
            }
            const std::uint64_t rva = w - image_lo;
            for (unsigned k = 0; k < watch_count; ++k) hit |= rva >= watched[k].lo && rva < watched[k].hi;
            if (frame_count < 16) frames[frame_count++] = w;
        }
        if (!hit) continue;
        ++on_path;
        // Addresses as +0x<rva> in the crash's title module, others as plain hex (no module lookup, see above).
        std::string line = "[rt] crash: other thread " + std::to_string(entry.th32ThreadID) +
                           " on the watched path (rip " + name(c.Rip) + "), title code words from rsp up:";
        for (unsigned k = 0; k < frame_count; ++k) line += " " + name(frames[k]);
        std::fprintf(stderr, "%s\n", line.c_str());
        // The scan also finds dead return addresses in locals; the unwind (of its stack as it is now: a waiting
        // thread has not moved) gives the live frames.
        std::string unwound;
        CONTEXT u = c;
        for (int i = 0; i < 48 && u.Rip; ++i) {
            unwound += " " + name(u.Rip);
            DWORD64 image_base = 0;
            PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry(u.Rip, &image_base, nullptr);
            if (!fn) {  // a leaf: the return address is at [rsp]
                std::uint64_t ret = 0;
                if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(u.Rsp), &ret, sizeof ret,
                                       &got) || got != sizeof ret)
                    break;
                u.Rip = ret;
                u.Rsp += 8;
                continue;
            }
            void* handler_data = nullptr;
            DWORD64 frame = 0;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, u.Rip, fn, &u, &handler_data, &frame, nullptr);
        }
        std::uint32_t tls_id = 0;
        const bool tls_ok = title_tls_id(basic.teb, tls_id);
        std::fprintf(stderr, "[rt] crash: other thread %lu unwound:%s | title TLS id 0x%x%s\n", entry.th32ThreadID,
                     unwound.c_str(), tls_id, tls_ok ? "" : " (unreadable)");
    }
    CloseHandle(snap);
    std::fprintf(stderr,
                 "[rt] crash: PROJECTL6_CRASH_THREADS: %u other threads, %u on the watched path, %u stacks for the "
                 "minidump\n",
                 threads, on_path, g_thread_ranges.count.load());
    std::fflush(stderr);
}

// On a helper thread, so a scan that blocks (run 231: the crash path stopped after its first line, with no summary
// and no minidump) cannot keep the minidump from being written: the scan gets PROJECTL6_CRASH_THREADS_MS (default 5000)
// and the minidump the stacks it finished by then.
DWORD WINAPI crash_threads_thread(void* info) {
    crash_threads_scan(static_cast<const EXCEPTION_POINTERS*>(info));
    return 0;
}

void crash_threads(const EXCEPTION_POINTERS* info) {
    if (!crash_threads_on() || !info || !info->ExceptionRecord) return;
    g_crashing_thread = GetCurrentThreadId();
    {
        std::uint32_t tls_id = 0;
        const bool tls_ok = title_tls_id(NtCurrentTeb(), tls_id);
        std::fprintf(stderr, "[rt] crash: PROJECTL6_CRASH_THREADS: crashing thread %lu, title TLS id 0x%x%s\n",
                     g_crashing_thread, tls_id, tls_ok ? "" : " (unreadable)");
        std::fflush(stderr);
    }
    char v[16] = {};
    DWORD budget = 5000;
    if (pl6_env::GetA("PROJECTL6_CRASH_THREADS_MS", v, sizeof v) && std::atoi(v) > 0) budget = DWORD(std::atoi(v));
    HANDLE t = CreateThread(nullptr, 1u << 20, &crash_threads_thread, const_cast<EXCEPTION_POINTERS*>(info), 0, nullptr);
    if (!t) return;
    if (WaitForSingleObject(t, budget) != WAIT_OBJECT_0) {
        g_crash_scan_stop.store(true);
        std::fprintf(stderr, "[rt] crash: PROJECTL6_CRASH_THREADS: the thread scan did not end in %lu ms; the minidump gets "
                     "the %u stacks it had\n", budget, g_thread_ranges.count.load());
        std::fflush(stderr);
    }
    CloseHandle(t);
}

void write_minidump(EXCEPTION_POINTERS* info) {
    char v[4] = {};
    if (pl6_env::GetA("PROJECTL6_MINIDUMP", v, sizeof v) && v[0] == '0') return;
    using WriteFn = BOOL(WINAPI*)(HANDLE, DWORD, HANDLE, MINIDUMP_TYPE, PMINIDUMP_EXCEPTION_INFORMATION,
                                  PMINIDUMP_USER_STREAM_INFORMATION, PMINIDUMP_CALLBACK_INFORMATION);
    HMODULE dbghelp = LoadLibraryW(L"dbghelp.dll");
    const auto write = dbghelp ? reinterpret_cast<WriteFn>(reinterpret_cast<void*>(
                                     GetProcAddress(dbghelp, "MiniDumpWriteDump")))
                               : nullptr;
    wchar_t profile[MAX_PATH] = {};
    if (!write || !pl6_env::GetW(L"USERPROFILE", profile, MAX_PATH)) return;
    std::wstring dir = std::wstring(profile) + L"\\Documents\\ProjectL6\\scratch";
    CreateDirectoryW(dir.c_str(), nullptr);
    SYSTEMTIME t{};
    GetLocalTime(&t);
    wchar_t name[64];
    swprintf(name, 64, L"\\crash_%04u%02u%02u_%02u%02u%02u.dmp", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute,
             t.wSecond);
    const std::wstring path = dir + name;
    HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return;
    static DumpRanges ranges;  // no allocation in a crashing process
    if (info && info->ContextRecord) {
        const CONTEXT& c = *info->ContextRecord;
        const DWORD64 regs[] = {c.Rax, c.Rbx, c.Rcx, c.Rdx, c.Rsi, c.Rdi, c.Rbp, c.R8,
                                c.R9,  c.R10, c.R11, c.R12, c.R13, c.R14, c.R15};
        for (const DWORD64 reg : regs) {
            add_dump_range(ranges, reg, 0x800, 0x800);
            std::uint64_t pointed = 0;
            SIZE_T got = 0;
            if (reg >= 0x10000 && ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(reg), &pointed,
                                                    sizeof pointed, &got) && got == sizeof pointed)
                add_dump_range(ranges, pointed, 0x100, 0x300);
        }
    }
    for (unsigned i = 0, n = g_thread_ranges.count.load(); i < n; ++i)  // PROJECTL6_CRASH_THREADS: the other threads' stacks
        add_dump_range(ranges, g_thread_ranges.base[i], 0, g_thread_ranges.size[i]);
    MINIDUMP_EXCEPTION_INFORMATION exception{GetCurrentThreadId(), info, FALSE};
    MINIDUMP_CALLBACK_INFORMATION callback{&dump_callback, &ranges};
    const auto type = MINIDUMP_TYPE(MiniDumpWithIndirectlyReferencedMemory | MiniDumpWithDataSegs |
                                    MiniDumpWithThreadInfo | MiniDumpWithUnloadedModules |
                                    MiniDumpWithProcessThreadData);
    const BOOL ok = write(GetCurrentProcess(), GetCurrentProcessId(), file, type, info ? &exception : nullptr, nullptr,
                          &callback);
    CloseHandle(file);
    std::fprintf(stderr, "[rt] crash: minidump %ls %s (%u extra ranges)\n", path.c_str(), ok ? "written" : "failed",
                 ranges.count);
    std::fflush(stderr);
}

LONG WINAPI crash_filter(EXCEPTION_POINTERS* info) {
    static std::atomic<bool> once{false};
    if (info && info->ExceptionRecord && !once.exchange(true)) {
        log_crash("crash", info);
        crash_threads(info);  // PROJECTL6_CRASH_THREADS
        rt::page_trace::dump_on_crash();
        write_minidump(info);
    }
    return g_previous_filter ? g_previous_filter(info) : EXCEPTION_CONTINUE_SEARCH;
}

LONG CALLBACK null_access_note(EXCEPTION_POINTERS* info) {
    const EXCEPTION_RECORD* r = info->ExceptionRecord;
    if (r->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r->NumberParameters < 2 || r->ExceptionInformation[1] >= 0x10000)
        return EXCEPTION_CONTINUE_SEARCH;
    static std::atomic<unsigned> seen{0};
    const unsigned n = seen.fetch_add(1, std::memory_order_relaxed) + 1;
    const bool execute = r->ExceptionInformation[0] == 8;  // a call through a null pointer: always worth a line
    if (n <= 16 || n % 256 == 0 || execute) {
        static thread_local bool inside = false;
        if (!inside) {
            inside = true;
            log_crash("null access (may yet be handled)", info);
            inside = false;
        }
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

// Every C++ throw from a title image (the thrower's image base is not a "host:" module), caught or not, with its
// types and message (cpp_throw_text): the first 32, then every 256th. Never handles anything.
LONG CALLBACK cpp_throw_note(EXCEPTION_POINTERS* info) {
    const EXCEPTION_RECORD* r = info->ExceptionRecord;
    if (r->ExceptionCode != 0xE06D7363 || r->NumberParameters < 4) return EXCEPTION_CONTINUE_SEARCH;
    const std::string thrower = rt::startup_trace::where(r->ExceptionInformation[3]);
    if (thrower.rfind("host:", 0) == 0) return EXCEPTION_CONTINUE_SEARCH;
    static std::atomic<unsigned> seen{0};
    const unsigned n = seen.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 32 || n % 256 == 0) {
        const std::string thrown = cpp_throw_text(r);
        std::fprintf(stderr, "[rt] title C++ throw #%u at %s:%s\n", n,
                     rt::startup_trace::where(reinterpret_cast<std::uint64_t>(r->ExceptionAddress)).c_str(),
                     thrown.c_str());
        std::fflush(stderr);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

// ---- PROJECTL6_POOL_WATCH: who writes the page-list link of the title's small-object pools ------------------------------
// The loading crash (runs 218-2, 236, 238) is the pool refill 0x144DAC720 reading a page node off the list at
// pool+0x68 (first node at pool+0x70) whose link [node+8] holds title data (236: a pointer written unaligned over it;
// 218-2 and 238: 0x471 / 0x288 in the high dword). PROJECTL6_POOL_WATCH=1 (default off; unset or 0 = nothing is started,
// no debug register is touched) puts a hardware write breakpoint (8 bytes, Dr0-Dr3) on [first node + 8] of up to 4
// pools in every thread of the process. A helper thread polls each pool's first node (every ms) and re-arms all
// threads when one changes (at most every PROJECTL6_POOL_WATCH_REARM_MS, default 200); threads found by a scan every 2 s
// are armed alone. It suspends a thread only around SetThreadContext, and only a thread whose registers are behind.
// A hit (single step with our Dr6 bit) by the allocator's own code (rip in PROJECTL6_POOL_WATCH_OWN, title RVA ranges,
// default 4da0000-4db0000,7b00-7d00,8ac400-8ac700,540a000-540b000,18700-18a00,4de7000-4de8000) is counted, the
// first 8 printed;
// a write by other code is a corruptor candidate when the pool still links the node and the new value is not 0, a
// 16 KiB-aligned heap address or a pool address: logged in full (thread, title TLS id, rip, old and new value, pool,
// node and where it is linked, unwound frames), the first 64, then every 1024th; other writes are counted. A node
// that is not at a 16 KiB page start (236: the node lay inside another pool's page) or is the first node of two
// watched pools is logged at arming with its page's footer words (+0x3ff0).
// Execution always continues. PROJECTL6_POOL_WATCH_POOLS: hex offsets from the first 1 GiB attribute-0x183 heap (or
// absolute addresses), default 2538,25f0,2988,2a40 (the pools of the crashes in 241, 218-2, 236, 238).
namespace pool_watch {
constexpr int kSlots = 4;
std::uintptr_t g_pool[kSlots] = {};
int g_pools = 0;
std::atomic<std::uintptr_t> g_watch[kSlots];  // the watched address (node + 8) per debug register, 0 = none
std::atomic<std::uint64_t> g_shadow[kSlots];  // its value when armed or at the last hit
std::atomic<unsigned long long> g_own_hits{0}, g_other_hits{0}, g_rearms{0};
std::uintptr_t g_image = 0, g_image_end = 0;
constexpr int kOwns = 8;
std::uint64_t g_own[kOwns][2] = {};
int g_owns = 0;
DWORD g_helper_id = 0;
std::atomic<unsigned long long> g_stale_hits{0};
std::atomic<std::uintptr_t> g_heap{0};

// Where the pool still links `node`: 0 its current page (+0x90), 1 + k the k-th node of its list at +0x68 (first at
// +0x70), 1001 + k of its list at +0x78 (first at +0x80), -1 nowhere (up to 4096 nodes per list are walked; reads go
// through ReadProcessMemory, so a broken link cannot fault here).
int listed(std::uintptr_t pool, std::uintptr_t node) {
    const auto read = [](std::uintptr_t at, std::uintptr_t& v) {
        SIZE_T got = 0;
        return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(at), &v, sizeof v, &got) &&
               got == sizeof v;
    };
    std::uintptr_t v = 0;
    if (read(pool + 0x90, v) && v == node) return 0;
    for (int list = 0; list < 2; ++list) {
        const std::uintptr_t sentinel = pool + (list ? 0x78 : 0x68);
        std::uintptr_t at = 0;
        if (!read(sentinel + 8, at)) continue;
        for (int k = 0; k < 4096 && at && at != sentinel; ++k) {
            if (at == node) return (list ? 1001 : 1) + k;
            if (!read(at + 8, at)) break;
        }
    }
    return -1;
}

bool on() {
    static const bool v = [] {
        char e[4] = {};
        return pl6_env::GetA("PROJECTL6_POOL_WATCH", e, sizeof e) && e[0] == '1';
    }();
    return v;
}

bool own_rip(std::uint64_t rip) {
    if (rip < g_image || rip >= g_image_end) return false;
    const std::uint64_t rva = rip - g_image;
    for (int i = 0; i < g_owns; ++i)
        if (rva >= g_own[i][0] && rva < g_own[i][1]) return true;
    return false;
}

void describe(std::uint64_t address, char* out, std::size_t size) {
    if (address >= g_image && address < g_image_end)
        std::snprintf(out, size, "+0x%llx", static_cast<unsigned long long>(address - g_image));
    else
        std::snprintf(out, size, "0x%llx", static_cast<unsigned long long>(address));
}

LONG CALLBACK handler(EXCEPTION_POINTERS* info) {
    const EXCEPTION_RECORD* r = info->ExceptionRecord;
    CONTEXT* c = info->ContextRecord;
    if (r->ExceptionCode != EXCEPTION_SINGLE_STEP || !c) return EXCEPTION_CONTINUE_SEARCH;
    const DWORD64 hits = c->Dr6 & 0xf;
    bool ours = false;
    for (int i = 0; i < kSlots; ++i) {
        if (!(hits & (1ull << i))) continue;
        const std::uintptr_t at = g_watch[i].load(std::memory_order_relaxed);
        if (!at) continue;
        ours = true;
        const std::uint64_t now = *reinterpret_cast<const volatile std::uint64_t*>(at);
        const std::uint64_t old = g_shadow[i].exchange(now, std::memory_order_relaxed);
        const std::uint64_t rip = c->Rip;
        if (own_rip(rip)) {
            const unsigned long long n = g_own_hits.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 8)
                std::fprintf(stderr, "[rt] PROJECTL6_POOL_WATCH: allocator write #%llu at +0x%llx: [0x%llx] 0x%llx -> 0x%llx "
                             "(pool 0x%llx)\n", n, static_cast<unsigned long long>(rip - g_image),
                             static_cast<unsigned long long>(at), static_cast<unsigned long long>(old),
                             static_cast<unsigned long long>(now), static_cast<unsigned long long>(g_pool[i]));
            continue;
        }
        // Runs 241/242: every foreign write was a page address, 0 or a pool's own list sentinel (list relinks and
        // the parent allocator reusing a released page). A corruptor candidate writes anything else: such writes are
        // printed in full when the node is still linked by the pool; the rest are counted (the first 8 printed).
        const std::uintptr_t heap = g_heap.load(std::memory_order_relaxed);
        const bool page_value = (now & 0x3fff) == 0 && now >= heap && now < heap + (std::uint64_t(2) << 30);
        const bool pool_value = now >= heap && now < heap + 0x10000;  // the pool objects and their sentinels
        const int place = listed(g_pool[i], at - 8);
        const char* linked = place == 0 ? "current page" : place > 1000 ? "list +0x78" : place > 0 ? "list +0x68"
                                                                                                   : "not linked";
        const int position = place == 0 ? 0 : place > 1000 ? place - 1000 : place;
        if (now == 0 || page_value || pool_value || place < 0) {  // a link value, or a page the pool let go
            const unsigned long long s = g_stale_hits.fetch_add(1, std::memory_order_relaxed) + 1;
            if (s <= 8) {
                char where[24];
                describe(rip, where, sizeof where);
                std::fprintf(stderr, "[rt] PROJECTL6_POOL_WATCH: write #%llu by other code (a link value, or a page the pool no longer links: counted): rip "
                             "%s [0x%llx] 0x%llx -> 0x%llx (pool 0x%llx, node %s #%d)\n", s, where,
                             static_cast<unsigned long long>(at), static_cast<unsigned long long>(old),
                             static_cast<unsigned long long>(now), static_cast<unsigned long long>(g_pool[i]), linked,
                             position);
            }
            continue;
        }
        const unsigned long long n = g_other_hits.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n > 64 && n % 1024 != 0) continue;
        // The writer's frames: unwound from a copy of its context (title and host code alike; no allocation).
        char frames[640] = {};
        std::size_t used = 0;
        CONTEXT u = *c;
        for (int k = 0; k < 14 && used + 24 < sizeof frames; ++k) {
            char one[24];
            describe(u.Rip, one, sizeof one);
            used += std::snprintf(frames + used, sizeof frames - used, " %s", one);
            DWORD64 image_base = 0;
            PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry(u.Rip, &image_base, nullptr);
            if (!fn) {  // leaf: return address at rsp
                if (!u.Rsp) break;
                u.Rip = *reinterpret_cast<const DWORD64*>(u.Rsp);
                u.Rsp += 8;
            } else {
                void* data = nullptr;
                DWORD64 frame = 0;
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, u.Rip, fn, &u, &data, &frame, nullptr);
            }
            if (!u.Rip) break;
        }
        std::uint32_t tls = 0;
        const bool tls_ok = title_tls_id(NtCurrentTeb(), tls);
        char where[24];
        describe(rip, where, sizeof where);
        std::fprintf(stderr, "[rt] PROJECTL6_POOL_WATCH corruptor candidate #%llu: thread %lu (title TLS id %s0x%x), rip %s "
                     "wrote [0x%llx] 0x%llx -> 0x%llx; pool 0x%llx, node 0x%llx (%s #%d); frames%s\n", n,
                     GetCurrentThreadId(), tls_ok ? "" : "? ", tls, where, static_cast<unsigned long long>(at),
                     static_cast<unsigned long long>(old), static_cast<unsigned long long>(now),
                     static_cast<unsigned long long>(g_pool[i]), static_cast<unsigned long long>(at - 8), linked,
                     position, frames);
        std::fflush(stderr);
    }
    if (!ours) return EXCEPTION_CONTINUE_SEARCH;
    c->Dr6 = 0;
    return EXCEPTION_CONTINUE_EXECUTION;
}

std::uint64_t read_u64(std::uintptr_t at, bool& ok) {
    std::uint64_t v = 0;
    SIZE_T got = 0;
    ok = at && ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(at), &v, sizeof v, &got) &&
         got == sizeof v;
    return v;
}

// The node each pool's breakpoint should watch: its first page node, or 0 (empty list, unreadable, odd value).
std::uintptr_t first_node(int i) {
    bool ok = false;
    const std::uintptr_t node = static_cast<std::uintptr_t>(read_u64(g_pool[i] + 0x70, ok));
    if (!ok || node == g_pool[i] + 0x68 || node < 0x10000 || (node & 7) != 0) return 0;
    return node;
}

void note_node(int i, std::uintptr_t node, const std::uintptr_t* nodes) {
    const bool off_page = (node & 0x3fff) != 0;
    int twin = -1;
    for (int k = 0; k < g_pools; ++k)
        if (k != i && nodes[k] == node) twin = k;
    if (!off_page && twin < 0) return;
    static unsigned shown = 0;
    if (++shown > 64 && shown % 1024 != 0) return;
    const std::uintptr_t footer = (node & ~std::uintptr_t(0x3fff)) + 0x3ff0;
    bool ok1 = false, ok2 = false;
    const std::uint64_t f0 = read_u64(footer, ok1), f1 = read_u64(footer + 8, ok2);
    std::fprintf(stderr, "[rt] PROJECTL6_POOL_WATCH: pool 0x%llx first node 0x%llx %s%s; page footer at 0x%llx: %016llx "
                 "%016llx%s\n", static_cast<unsigned long long>(g_pool[i]), static_cast<unsigned long long>(node),
                 off_page ? "is not at a 16 KiB page start" : "",
                 twin >= 0 ? (off_page ? " and is also the first node of another watched pool"
                                       : "is also the first node of another watched pool") : "",
                 static_cast<unsigned long long>(footer), static_cast<unsigned long long>(f0),
                 static_cast<unsigned long long>(f1), ok1 && ok2 ? "" : " (unreadable)");
}

DWORD WINAPI helper(void*) {
    std::uintptr_t heap = 0;
    while (!(heap = rt::xmem::g_first_pool_heap.load(std::memory_order_acquire))) Sleep(5);
    g_heap.store(heap, std::memory_order_relaxed);
    {
        char v[256] = {};
        const char* list = pl6_env::GetA("PROJECTL6_POOL_WATCH_POOLS", v, sizeof v) && v[0] ? v : "2538,25f0,2988,2a40";
        for (const char* p = list; *p && g_pools < kSlots;) {
            char* end = nullptr;
            const std::uint64_t x = std::strtoull(p, &end, 16);
            if (end == p) break;
            g_pool[g_pools++] = x >= 0x100000000ull ? std::uintptr_t(x) : heap + std::uintptr_t(x);
            p = end;
            while (*p == ',' || *p == ' ') ++p;
        }
    }
    const DWORD rearm_ms = [] {
        char v[16] = {};
        return pl6_env::GetA("PROJECTL6_POOL_WATCH_REARM_MS", v, sizeof v) && v[0]
                   ? DWORD(std::strtoul(v, nullptr, 10)) : DWORD(200);
    }();
    std::fprintf(stderr, "[rt] PROJECTL6_POOL_WATCH: on: heap 0x%llx, %d pool(s):", static_cast<unsigned long long>(heap),
                 g_pools);
    for (int i = 0; i < g_pools; ++i) std::fprintf(stderr, " 0x%llx", static_cast<unsigned long long>(g_pool[i]));
    std::fprintf(stderr, "; allocator code:");
    for (int i = 0; i < g_owns; ++i)
        std::fprintf(stderr, " +0x%llx..+0x%llx", static_cast<unsigned long long>(g_own[i][0]),
                     static_cast<unsigned long long>(g_own[i][1]));
    std::fprintf(stderr, "; re-armed when a first node changes, at most every %lu ms; new threads armed within 2 s\n",
                 rearm_ms);
    std::map<DWORD, std::pair<HANDLE, unsigned>> threads;  // id -> (handle, generation of the values it has)
    std::uintptr_t armed[kSlots] = {};
    DWORD64 dr[kSlots] = {};
    DWORD64 dr7 = 0;
    unsigned generation = 0;
    ULONGLONG last_scan = 0, last_rearm = 0, last_stats = GetTickCount64();
    unsigned long long failures = 0, sets = 0;
    for (;;) {
        Sleep(1);
        const ULONGLONG now = GetTickCount64();
        std::uintptr_t nodes[kSlots] = {};
        bool changed = false;
        for (int i = 0; i < g_pools; ++i) {
            nodes[i] = first_node(i);
            changed |= nodes[i] != armed[i];
        }
        const bool scan = now - last_scan >= 2000;
        const bool rearm = changed && now - last_rearm >= rearm_ms;
        if (!scan && !rearm) continue;
        if (scan) {
            last_scan = now;
            const HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if (snap != INVALID_HANDLE_VALUE) {
                THREADENTRY32 te{};
                te.dwSize = sizeof te;
                const DWORD pid = GetCurrentProcessId();
                for (BOOL more = Thread32First(snap, &te); more; more = Thread32Next(snap, &te)) {
                    if (te.th32OwnerProcessID != pid || te.th32ThreadID == g_helper_id ||
                        threads.count(te.th32ThreadID))
                        continue;
                    if (const HANDLE h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT |
                                                    THREAD_QUERY_LIMITED_INFORMATION, FALSE, te.th32ThreadID))
                        threads[te.th32ThreadID] = {h, ~0u};
                }
                CloseHandle(snap);
            }
        }
        if (rearm) {
            last_rearm = now;
            ++generation;
            dr7 = 0;
            for (int i = 0; i < g_pools; ++i) {
                if (nodes[i] != armed[i] && nodes[i]) note_node(i, nodes[i], nodes);
                armed[i] = nodes[i];
                dr[i] = 0;
                if (!nodes[i]) {
                    g_watch[i].store(0, std::memory_order_relaxed);
                    continue;
                }
                bool ok = false;
                g_shadow[i].store(read_u64(nodes[i] + 8, ok), std::memory_order_relaxed);
                g_watch[i].store(nodes[i] + 8, std::memory_order_relaxed);
                dr[i] = nodes[i] + 8;
                dr7 |= (1ull << (2 * i)) | (1ull << (16 + 4 * i)) | (2ull << (18 + 4 * i));  // local, write, 8 bytes
            }
            g_rearms.fetch_add(1, std::memory_order_relaxed);
        }
        // Only threads whose registers are behind (all after a re-arm, the new ones after a scan) are suspended.
        for (auto it = threads.begin(); it != threads.end();) {
            if (it->second.second == generation) {
                ++it;
                continue;
            }
            CONTEXT ctx{};
            ctx.ContextFlags = CONTEXT_DEBUG_REGISTERS;
            ctx.Dr0 = dr[0];
            ctx.Dr1 = dr[1];
            ctx.Dr2 = dr[2];
            ctx.Dr3 = dr[3];
            ctx.Dr7 = dr7;
            bool ok = SuspendThread(it->second.first) != DWORD(-1);
            if (ok) {
                ok = SetThreadContext(it->second.first, &ctx) != FALSE;
                ResumeThread(it->second.first);
            }
            DWORD code = 0;
            if (!ok && GetExitCodeThread(it->second.first, &code) && code != STILL_ACTIVE) {
                CloseHandle(it->second.first);
                it = threads.erase(it);
                continue;
            }
            if (!ok) ++failures;
            else ++sets;
            it->second.second = generation;
            ++it;
        }
        if (now - last_stats >= 10000) {
            last_stats = now;
            std::fprintf(stderr, "[rt] PROJECTL6_POOL_WATCH: %llu re-arms, %llu thread suspensions over %zu threads, %llu "
                         "allocator writes, %llu link writes by other code, %llu corruptor candidates, %llu "
                         "SetThreadContext failures\n", g_rearms.load(), sets, threads.size(), g_own_hits.load(),
                         g_stale_hits.load(), g_other_hits.load(), failures);
        }
    }
}

void start(const std::uint8_t* image, std::uint32_t size) {
    if (!on()) return;
    g_image = reinterpret_cast<std::uintptr_t>(image);
    g_image_end = g_image + size;
    char v[256] = {};
    const char* list = pl6_env::GetA("PROJECTL6_POOL_WATCH_OWN", v, sizeof v) && v[0] ? v : "4da0000-4db0000,7b00-7d00,8ac400-8ac700,540a000-540b000,18700-18a00,4de7000-4de8000";
    for (const char* p = list; *p && g_owns < kOwns;) {
        char* end = nullptr;
        const std::uint64_t lo = std::strtoull(p, &end, 16);
        if (end == p || *end != '-') break;
        p = end + 1;
        const std::uint64_t hi = std::strtoull(p, &end, 16);
        if (end == p) break;
        g_own[g_owns][0] = lo;
        g_own[g_owns][1] = hi;
        ++g_owns;
        p = end;
        while (*p == ',' || *p == ' ') ++p;
    }
    AddVectoredExceptionHandler(1, &handler);
    if (const HANDLE t = CreateThread(nullptr, 0, &helper, nullptr, 0, &g_helper_id)) CloseHandle(t);
}
}  // namespace pool_watch

// Last gasp: the codes that end a process before (or without) the unhandled-exception filter, one line each on
// stderr with no CRT call and little stack (a stack overflow leaves only the guarantee page): the code, the address
// and the thread. Never handles anything.
LONG CALLBACK last_gasp_note(EXCEPTION_POINTERS* info) {
    const EXCEPTION_RECORD* r = info->ExceptionRecord;
    const DWORD code = r->ExceptionCode;
    if (code != 0xC00000FDu /* STATUS_STACK_OVERFLOW */ && code != 0xC0000409u /* STACK_BUFFER_OVERRUN, fail-fast */ &&
        code != 0xC0000374u /* HEAP_CORRUPTION */ && code != 0xC0000420u /* ASSERTION_FAILURE */ &&
        code != 0xC0000602u /* FAIL_FAST_EXCEPTION */ && code != 0xC0000194u /* POSSIBLE_DEADLOCK */)
        return EXCEPTION_CONTINUE_SEARCH;
    static std::atomic<int> lines{0};
    if (lines.fetch_add(1, std::memory_order_relaxed) >= 8) return EXCEPTION_CONTINUE_SEARCH;
    char line[128];
    int n = 0;
    const auto put = [&](const char* text) { while (*text && n < 120) line[n++] = *text++; };
    const auto hex = [&](unsigned long long v) {
        put("0x");
        bool started = false;
        for (int shift = 60; shift >= 0; shift -= 4) {
            const unsigned digit = unsigned(v >> shift) & 15u;
            if (!digit && !started && shift) continue;
            started = true;
            if (n < 120) line[n++] = "0123456789abcdef"[digit];
        }
    };
    put("[rt] LAST GASP: exception ");
    hex(code);
    put(" at ");
    hex(reinterpret_cast<unsigned long long>(r->ExceptionAddress));
    put(" thread ");
    hex(GetCurrentThreadId());
    line[n++] = '\n';
    DWORD written = 0;
    WriteFile(GetStdHandle(STD_ERROR_HANDLE), line, DWORD(n), &written, nullptr);
    return EXCEPTION_CONTINUE_SEARCH;
}

void install_crash_log() {
    AddVectoredExceptionHandler(1, &last_gasp_note);
    g_previous_filter = SetUnhandledExceptionFilter(&crash_filter);
    AddVectoredExceptionHandler(0, &null_access_note);  // last: after the emulation and remap handlers
    AddVectoredExceptionHandler(0, &cpp_throw_note);
}

// The title installs its own unhandled-exception filter (it imports SetUnhandledExceptionFilter), which replaced
// crash_filter: the 02:33 crash (a call through a null pointer) wrote no "[rt] crash:" line. The title's filter is
// now kept behind crash_filter, which logs and then calls it; the title gets its previous filter back as Win32 would.
LPTOP_LEVEL_EXCEPTION_FILTER g_title_filter = nullptr;
LPTOP_LEVEL_EXCEPTION_FILTER WINAPI TitleSetUnhandledExceptionFilter(LPTOP_LEVEL_EXCEPTION_FILTER filter) {
    const LPTOP_LEVEL_EXCEPTION_FILTER previous = g_title_filter;
    g_title_filter = filter;
    g_previous_filter = filter;
    return previous;
}
SHIM_TABLE(unhandled_filter,
    {"kernel32.dll", "SetUnhandledExceptionFilter", reinterpret_cast<void*>(&TitleSetUnhandledExceptionFilter)},
    {"kernelbase.dll", "SetUnhandledExceptionFilter", reinterpret_cast<void*>(&TitleSetUnhandledExceptionFilter)},
    {"api-ms-win-core-errorhandling-l1-1-0.dll", "SetUnhandledExceptionFilter",
     reinterpret_cast<void*>(&TitleSetUnhandledExceptionFilter)},
);

void install_title_heap_placement(const rt::Module& module) {
#ifdef PROJECTL6_VULKAN_DEVICE
    const auto it = module.exports.find("__XMemAllocationHooks__");
    if (it == module.exports.end() || !it->second) return;
    auto* const table = static_cast<void* const*>(it->second);
    if (!table[0]) return;
    g_title_xmem_alloc = reinterpret_cast<TitleXMemAlloc>(table[0]);
    static TitleXMemFree title_free = nullptr;
    title_free = reinterpret_cast<TitleXMemFree>(table[1]);
    if (title_free)
        rt::d3d12_xs::title_xmem_free = [](void* block, std::uint64_t attributes) { title_free(block, attributes); };
    rt::d3d12::set_descriptor_heap_placement(&place_descriptor_heap);
    rt::d3d12_xs::set_before_execute_hook(&rt::d3d12::sync_placed_descriptor_heaps);
    rt::d3d12_xs::set_after_execute_hook(&rt::d3d12::placed_heaps_after_execute);
    rt::d3d12_xs::set_title_xmem_alloc([](std::size_t size, std::uint64_t attributes) -> void* {
        return g_title_xmem_alloc(size, attributes);
    });
    std::fprintf(stderr, "[rt] d3d12: %s exports __XMemAllocationHooks__; shader-visible descriptor heaps take their "
                 "memory from its XMemAlloc hook\n", module.name.c_str());
#else
    (void)module;
#endif
}

// Started by a double click (or a shortcut), the console window was made for this process alone and only shows the
// log: it goes to pl6.log next to the executable instead and the console is hidden, so the game window is the
// only one. Started from a terminal (other processes share the console), or with PROJECTL6_SHOW_CONSOLE=1, nothing
// changes.
void hide_own_console() {
    DWORD ids[2];
    if (GetConsoleProcessList(ids, 2) != 1) return;
    char v[4] = {};
    std::size_t len = 0;
    if (pl6_env::getenv_s(&len, v, "PROJECTL6_SHOW_CONSOLE") == 0 && v[0] == '1') return;
    wchar_t exe[MAX_PATH];
    const DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return;
    const std::wstring log = (std::filesystem::path(exe).parent_path() / L"pl6.log").wstring();
    FILE* f = nullptr;
    if (_wfreopen_s(&f, log.c_str(), L"w", stderr) != 0) return;
    _dup2(_fileno(stderr), _fileno(stdout));  // one file, one write position
    setvbuf(stderr, nullptr, _IONBF, 0);
    if (HWND console = GetConsoleWindow()) ShowWindow(console, SW_HIDE);
}

// The title's hang watchdog (build A, a thread at RVA 0x2215eca): it walks 64 heartbeat slots and, when one is older
// than its limit (vucomiss xmm7, xmm8 / jae at RVA 0x2215bdc), ends the process on purpose with a write to address 0
// (RVA 0x2215c35). On the host, loading (shader pipelines, file decompression) can stall a monitored thread past that
// limit, and the boot then dies at random about 35 s in. The jae is replaced by two NOPs, only when the bytes match
// this build, so the watchdog keeps walking but never fires. PROJECTL6_HANG_WATCHDOG=1 leaves it armed.
void disarm_hang_watchdog(std::uint8_t* base) {
    char v[4] = {};
    std::size_t len = 0;
    if (pl6_env::getenv_s(&len, v, "PROJECTL6_HANG_WATCHDOG") == 0 && v[0] == '1') return;
    constexpr std::uint32_t kBranch = 0x2215bdc, kFatal = 0x2215c35;
    static const std::uint8_t branch[] = {0x73, 0x2e};                                   // jae +0x2e
    static const std::uint8_t compare[] = {0xc5, 0x78, 0x2e, 0xc7};                      // vucomiss xmm8, xmm7
    static const std::uint8_t fatal[] = {0xc7, 0x04, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0xcc};  // mov dword [0], 0; int3
    __try {
        if (std::memcmp(base + kBranch, branch, sizeof branch) || std::memcmp(base + kBranch - 4, compare, sizeof compare) ||
            std::memcmp(base + kFatal, fatal, sizeof fatal))
            return;  // another build: leave it alone
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return;
    }
    // A second path reaches the fatal block too, so its entry (RVA 0x2215c0c, mov r14, rsi) becomes a jump to the
    // end of a scan (RVA 0x2215bf3: reload, mov r14, rsi, 30 s, back to the wait): a fired watchdog only restarts.
    constexpr std::uint32_t kFire = 0x2215c0c, kScanDone = 0x2215bf3;
    static const std::uint8_t fire[] = {0x49, 0x89, 0xf6};  // mov r14, rsi
    if (std::memcmp(base + kFire, fire, sizeof fire)) return;
    // A third check: a global progress counter (0x1471b6338) unchanged for 30 rounds of the wait ends in the same
    // fatal block (RVA 0x2215c70: dec ebp; je 0x2215c76 -> xor ebx, ebx; jmp 0x2215c16). The je becomes two NOPs:
    // the countdown wraps instead of firing.
    constexpr std::uint32_t kStall = 0x2215c70;
    static const std::uint8_t stall[] = {0x74, 0x04, 0x89, 0xeb, 0xeb, 0xcb, 0x31, 0xdb, 0xeb, 0x9c};
    if (std::memcmp(base + kStall, stall, sizeof stall)) return;
    DWORD old = 0;
    if (!VirtualProtect(base + kBranch, kStall + 2 - kBranch, PAGE_EXECUTE_READWRITE, &old)) return;
    base[kStall] = 0x90;
    base[kStall + 1] = 0x90;
    base[kBranch] = 0x90;
    base[kBranch + 1] = 0x90;
    base[kFire] = 0xeb;  // jmp rel8
    base[kFire + 1] = static_cast<std::uint8_t>(static_cast<std::int8_t>(kScanDone - (kFire + 2)));
    base[kFire + 2] = 0x90;
    VirtualProtect(base + kBranch, kStall + 2 - kBranch, old, &old);
    FlushInstructionCache(GetCurrentProcess(), base + kBranch, kStall + 2 - kBranch);
    std::fprintf(stderr, "[rt] hang watchdog at RVA 0x%X disarmed (PROJECTL6_HANG_WATCHDOG=1 keeps it)\n", kBranch);
}

int wmain(int argc, wchar_t** argv) {
    pl6_env::warn_environment();  // PROJECT L6: unknown or old switch names in the environment
    {  // startup timing (diag/startup_timing.h): ms since the process was created
        FILETIME created{}, exited{}, kernel{}, user{}, now{};
        if (GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) {
            GetSystemTimeAsFileTime(&now);
            const auto u = [](const FILETIME& f) { return (std::uint64_t(f.dwHighDateTime) << 32) | f.dwLowDateTime; };
            pl6::startup::set_origin_offset_ms(std::int64_t((u(now) - u(created)) / 10000));
        }
        pl6::startup::milestone("runtime init");
    }
    hide_own_console();
    std::filesystem::path image, game_dir, overlay_dir, mods_dir;
    uint32_t archetype_lookup_rva = 0;  // --archetype-lookup RVA[,ARG]: the game's archetype lookup by hash
    int archetype_lookup_arg = 0;
    uint32_t view_mode_getter_rva = 0;  // --view-mode-getter RVA: the game's view mode of a camera context
    bool dry_run = false, init = false, run = false, trace_d3d12 = false;
    std::vector<std::wstring> game_args;  // wide: path::string() throws on a character the code page lacks (RT-84)
    std::wstring trace_file;
    // The pipeline pre-build (PSO journal -> pipeline cache) runs no title and takes no other argument.
    if (argc == 2 && (std::wstring(argv[1]) == L"--precompile" || std::wstring(argv[1]) == L"--precompile-pipelines"))
        return rt::d3d12::precompile_pipelines();
    if (argc == 2 && std::wstring(argv[1]) == L"--precompile-gpl") {
        SetEnvironmentVariableW(L"PROJECTL6_GPL", L"1");
        SetEnvironmentVariableW(L"PROJECTL6_PRECOMPILE_GPL_ONLY", L"1");
        return rt::d3d12::precompile_pipelines();
    }
    if (argc == 1) {
        wchar_t v[4] = {};
        if (pl6_env::GetW(L"PROJECTL6_PRECOMPILE", v, 4) && v[0] == L'1') return rt::d3d12::precompile_pipelines();
    }
    for (int i = 1; i < argc; ++i) {
        std::wstring a = argv[i];
        if (a == L"--") {
            for (++i; i < argc; ++i) game_args.push_back(argv[i]);
            break;
        }
        if (a == L"--dry-run") dry_run = true;
        else if (a == L"--init") init = true;
        else if (a == L"--run") run = true;
        else if (a == L"--trace-d3d12") trace_d3d12 = true;
        else if (a == L"--trace" && i + 1 < argc) trace_file = argv[++i];
        else if (a == L"--game-dir" && i + 1 < argc) game_dir = argv[++i];
        else if (a == L"--overlay" && i + 1 < argc) overlay_dir = argv[++i];
        else if (a == L"--mods" && i + 1 < argc) mods_dir = argv[++i];
        else if (a == L"--view-mode-getter" && i + 1 < argc) {
            wchar_t* end = nullptr;
            const unsigned long rva = std::wcstoul(argv[++i], &end, 16);
            if (!end || *end || rva == 0) return usage();
            view_mode_getter_rva = static_cast<uint32_t>(rva);
        }
        else if (a == L"--archetype-lookup" && i + 1 < argc) {
            const std::wstring v = argv[++i];
            const auto comma = v.find(L',');
            wchar_t* end = nullptr;
            const unsigned long rva = std::wcstoul(v.substr(0, comma).c_str(), &end, 16);
            if (!end || *end || rva == 0) return usage();
            archetype_lookup_rva = static_cast<uint32_t>(rva);
            if (comma != std::wstring::npos) archetype_lookup_arg = v.substr(comma + 1) == L"1" ? 1 : 0;
        }
        else if (image.empty()) image = a;
        else return usage();
    }
    if (image.empty()) return usage();
    // Exactly one mode: --dry-run --run would otherwise initialise the modules and call the entry point.
    if (dry_run + init + run != 1) return usage();
    // The console folders are fixed once, as absolute paths. A bare image name (`projectl6rt --run game.exe` from the
    // game folder) has an empty parent path, which left GAME: with no root; and a relative --game-dir or --overlay
    // would follow the title's later SetCurrentDirectory. If absolute() fails the path stays as given.
    const auto absolute_or_same = [](const std::filesystem::path& p) {
        std::error_code ec;
        std::filesystem::path a = std::filesystem::absolute(p, ec);
        return ec ? p : a;
    };
    game_dir = game_dir.empty() ? absolute_or_same(image).parent_path() : absolute_or_same(game_dir);
    if (!overlay_dir.empty()) overlay_dir = absolute_or_same(overlay_dir);
    // An image without relocations whose range this process already uses (arm64 Wine on macOS) runs in a new
    // process that has the range reserved from the start (base_reservation.h); that process does not do this again.
    if (!rt::base_reservation::inherited())
        if (const auto range = rt::base_reservation::needed(image)) return rt::base_reservation::relaunch(*range);
    // GAME: paths read under --game-dir; whatever a title writes lands in the overlay, never in the package.
    if (overlay_dir.empty()) overlay_dir = game_dir / "overlay";
    rt::fs::configure(game_dir, overlay_dir);
    // Mods (docs/modding.md): <folder of projectl6rt.exe>\mods unless --mods names another. Loaded and reported here;
    // the archetype swaps take effect once the game's archetype lookup is hooked for this executable version.
    if (mods_dir.empty()) {
        std::wstring self(32768, L'\0');
        const DWORD n = GetModuleFileNameW(nullptr, self.data(), static_cast<DWORD>(self.size()));
        if (n && n < self.size()) mods_dir = std::filesystem::path(self.substr(0, n)).parent_path() / L"mods";
    }
    {
        const pl6::mods::LoadResult mods = pl6::mods::load_mods(mods_dir);
        for (const std::string& e : mods.errors) std::fprintf(stderr, "[rt] mods: skipped %s\n", e.c_str());
        for (const auto& m : mods.mods) {
            std::fprintf(stderr, "[rt] mods: %s%s\n", m.name.c_str(), m.enabled ? "" : " (disabled)");
            for (const auto& sw : m.archetype_swaps)
                std::fprintf(stderr, "[rt] mods:   archetype %s (0x%08X) -> %s (0x%08X)\n", sw.from_name.c_str(),
                             sw.from, sw.to_name.c_str(), sw.to);
        }
        pl6::mods::set_active(pl6::mods::ArchetypeSwaps(mods.mods));
        const pl6::mods::CameraView camera = pl6::mods::camera_of(mods.mods);
        pl6::mods::set_active_camera(camera);
        if (camera.first_person)
            std::fprintf(stderr, "[rt] mods: first-person view (value %u) for %s%s\n", camera.first_person_value,
                         camera.contexts.empty() ? "every context" : "the listed contexts",
                         view_mode_getter_rva ? "" : "; not applied: no --view-mode-getter RVA for this executable");
        if (pl6::mods::active().size())
            std::fprintf(stderr, archetype_lookup_rva ? "[rt] mods: %zu archetype swap(s) loaded\n"
                                 : "[rt] mods: %zu archetype swap(s) loaded; not applied: no --archetype-lookup RVA for "
                                   "this executable (docs/modding.md)\n", pl6::mods::active().size());
    }
    rt::d3d12_trace::set_enabled(trace_d3d12);
    if (int trace_error = 0; !trace_file.empty() && !rt::startup_trace::open(trace_file.c_str(), &trace_error)) {
        std::fprintf(stderr, trace_error == EEXIST ? "error: the trace file already exists; --trace only creates a new file\n"
                                                   : "error: cannot create the trace file\n");
        return 2;
    }

    try {
        rt::Loader loader(game_dir);
        rt::Module& main_module = loader.load(image);  // maps, binds and installs TLS; runs no image code
        install_title_heap_placement(main_module);
        install_clzero_emulation();
        install_crash_log();
        pool_watch::start(main_module.base, main_module.size);  // PROJECTL6_POOL_WATCH (default off)
        // An executable with TLS that did not get index 0: its /GA code would read and write the TLS in slot 0, which
        // is projectl6rt's own (or another executable's), so no code of it may run.
        const auto* main_nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(
            main_module.base + reinterpret_cast<const IMAGE_DOS_HEADER*>(main_module.base)->e_lfanew);
        const bool main_is_exe = (main_nt->FileHeader.Characteristics & IMAGE_FILE_DLL) == 0;
        if ((init || run) && main_is_exe && main_module.tls_slot != rt::kNoTlsIndex && main_module.tls_index != 0) {
            std::string why;
            if (rt::reserve_tls_index0(&why)) why = "another mapped executable holds it";
            std::fprintf(stderr,
                         "error: %s cannot have module TLS index 0 (%s); code built with /GA would read and write "
                         "another module's TLS through slot 0, so it is not run\n",
                         main_module.name.c_str(), why.c_str());
            return 1;
        }
        disarm_hang_watchdog(main_module.base);
        // The mods' archetype swaps (docs/modding.md): hooked here, before any image code runs, when the lookup's RVA
        // for this executable is given. The count of redirected calls shows whether the RVA is the real lookup.
        if (view_mode_getter_rva) {
            const auto r = pl6::hooks::hook_image_results(main_module.base, view_mode_getter_rva,
                                                              &pl6::mods::override_view_mode);
            if (r.ok)
                std::fprintf(stderr, "[rt] mods: view-mode getter at RVA 0x%X hooked: %zu direct call(s) redirected\n",
                             view_mode_getter_rva, r.redirected);
            else
                std::fprintf(stderr, "[rt] mods: view-mode getter at RVA 0x%X not hooked: %s\n", view_mode_getter_rva,
                             r.error);
        }
        // Diagnostic (PROJECTL6_TRACE_BINK=1, retail build A only): every direct call of the title's movie play at
        // RVA 0x1743c70 is logged with its first argument (the video id, passed on to the lookup at 0x51b60). The
        // calls go through a thunk that passes the argument on unchanged.
        if (rt::bink_trace::enabled()) {
            const auto r = pl6::hooks::hook_image_calls(
                main_module.base, 0x1743c70,
                [](uint32_t id) {
                    static std::atomic<unsigned> n{0};
                    const unsigned k = n.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (k <= 256 || (k & (k - 1)) == 0)
                        std::fprintf(stderr, "[rt] bink-probe movie play #%u (title+0x1743c70) id 0x%x at %llu ms\n", k,
                                     id, static_cast<unsigned long long>(GetTickCount64()));
                    return id;
                },
                0);
            std::fprintf(stderr, "[rt] bink-probe: movie play at RVA 0x1743c70 %s: %zu direct call(s) redirected%s%s\n",
                         r.ok ? "hooked" : "not hooked", r.redirected, r.ok ? "" : ": ", r.ok ? "" : r.error);
        }
        // Diagnostic (PROJECTL6_PAGE_TRACE=1, retail build A only; diag/page_trace.h): observe-only hooks on the
        // title's GPU page manager. Each function's first bytes are checked first: another build is left alone.
        if (rt::page_trace::enabled()) {
            struct Target {
                std::uint32_t rva;
                std::initializer_list<std::uint8_t> head;
                const char* what;
            };
            const Target targets[] = {
                {0xf2c460, {0x48, 0x8B, 0x41, 0x08, 0x48, 0x3B, 0x01}, "deferred page-op processor"},
                {0x55aa6a0, {0x4C, 0x8B, 0x05}, "page map"},
                {0x221ba60, {0x56, 0x48, 0x83, 0xEC, 0x20, 0xB8, 0xFF, 0xFF, 0xFF, 0xFF}, "unmap lookup"},
                {0xf7c20, {0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28}, "page-op enqueue"},
                {0xf7c90, {0x41, 0x56, 0x56, 0x57, 0x53, 0x83, 0xFA, 0x02}, "page refcount drop"},
                {0x4ffd520, {0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53}, "chunked read"},
                {0x1941b0, {0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53}, "resource read"},
                {0x10ca6d0, {0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56}, "general heap allocate"},
                {0x53ea050, {0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53}, "general heap free"},
                {0x4fd2940, {0x48, 0x83, 0xEC, 0x28, 0xE8}, "page-entry address"},
            };
            for (const auto& t : targets) {
                const bool same = main_module.base &&
                                  std::equal(t.head.begin(), t.head.end(),
                                             reinterpret_cast<const std::uint8_t*>(main_module.base) + t.rva);
                pl6::hooks::HookResult r{false, 0, "the function's bytes differ (not retail build A)"};
                if (same) {
                    auto* base = reinterpret_cast<std::uint8_t*>(main_module.base);
                    r = t.rva == 0xf2c460  ? pl6::hooks::hook_image_observe(base, t.rva, &rt::page_trace::on_process)
                        : t.rva == 0x55aa6a0 ? pl6::hooks::hook_image_observe(base, t.rva, &rt::page_trace::on_map)
                        : t.rva == 0xf7c20   ? pl6::hooks::hook_image_observe(base, t.rva, &rt::page_trace::on_enqueue)
                        : t.rva == 0xf7c90   ? pl6::hooks::hook_image_observe(base, t.rva, &rt::page_trace::on_refadj)
                        : t.rva == 0x4ffd520 ? pl6::hooks::hook_image_observe(base, t.rva,
                                                                                &rt::page_trace::on_chunk_read)
                        : t.rva == 0x1941b0  ? pl6::hooks::hook_image_observe_full(base, t.rva,
                                                                                     &rt::page_trace::on_resource_read)
                        : t.rva == 0x10ca6d0 ? pl6::hooks::hook_image_observe_args_result(base, t.rva,
                                                                                            &rt::heap_trace::on_alloc)
                        : t.rva == 0x53ea050 ? pl6::hooks::hook_image_observe(base, t.rva, &rt::heap_trace::on_free)
                        : t.rva == 0x4fd2940 ? pl6::hooks::hook_image_observe_args_result(base, t.rva,
                                                                                            &rt::page_trace::on_translate)
                                             : pl6::hooks::hook_image_observe_result(base, t.rva,
                                                                                         &rt::page_trace::on_lookup);
                }
                std::fprintf(stderr, "[rt] page-trace: %s at RVA 0x%X %s: %zu direct call(s) redirected%s%s\n", t.what,
                             t.rva, r.ok ? "hooked" : "not hooked", r.redirected, r.ok ? "" : ": ", r.ok ? "" : r.error);
            }
        }
        if (archetype_lookup_rva) {
            const auto r = pl6::hooks::hook_image_calls(
                main_module.base, archetype_lookup_rva,
                [](uint32_t hash) { return pl6::mods::active().remap(hash); }, archetype_lookup_arg);
            if (r.ok)
                std::fprintf(stderr, "[rt] mods: archetype lookup at RVA 0x%X hooked (argument %d): %zu direct "
                                     "call(s) redirected\n", archetype_lookup_rva, archetype_lookup_arg, r.redirected);
            else
                std::fprintf(stderr, "[rt] mods: archetype lookup at RVA 0x%X not hooked: %s\n", archetype_lookup_rva,
                             r.error);
        }
        if (run) rt::process::set_command_line(image.filename().wstring(), game_args);
        std::exception_ptr init_failure;
        if (init || run) {
            try {
                loader.initialise();  // TLS callbacks, then DllMain(DLL_PROCESS_ATTACH) for DLLs
                std::printf("%zu module(s) initialised\n", loader.modules().size());
            } catch (const std::exception&) {
                // Keep the mapped modules available for the binding report on an attach failure.
                init_failure = std::current_exception();
            }
        }
        int unimplemented = 0, unimplemented_hresult = 0;
        for (auto* m : loader.modules()) {
            std::map<rt::Binding, int> counts;
            for (auto& r : m->imports) counts[r.binding]++;
            std::printf("%-36s base=%p%s size=%u entry=+%#x  shim=%d host=%d module=%d unimplemented=%d\n",
                        m->name.c_str(), m->base, m->relocated ? " (relocated)" : "", m->size, m->entry_rva,
                        counts[rt::Binding::Shim], counts[rt::Binding::Host], counts[rt::Binding::Module],
                        counts[rt::Binding::Unimplemented]);
            for (auto& r : m->imports)
                if (r.binding == rt::Binding::Unimplemented || r.binding == rt::Binding::Shim) {
                    const bool missing = r.binding == rt::Binding::Unimplemented;
                    const bool hresult =
                        missing && rt::shims::classify_import(r.dll, r.name) == rt::shims::ReturnClass::HResult;
                    std::printf("    %-13s %s!%s%s\n", binding_name(r.binding), r.dll.c_str(), r.name.c_str(),
                                hresult ? "  [returns HRESULT]" : "");
                    unimplemented += missing;
                    unimplemented_hresult += hresult;
                }
        }
        std::printf("%zu module(s) mapped, %d unimplemented import(s)\n", loader.modules().size(), unimplemented);
        std::printf("unimplemented by return policy: hresult=%d other=%d\n", unimplemented_hresult,
                    unimplemented - unimplemented_hresult);
        if (init_failure) {
            std::fflush(stdout);
            std::rethrow_exception(init_failure);
        }
        if (!run) {
            rt::startup_trace::event("exit", "\"code\":0");
            return 0;
        }
        if (!main_module.entry_rva) {
            std::fprintf(stderr, "error: %s has no entry point\n", main_module.name.c_str());
            return 1;
        }
        const std::wstring paths = L"console paths: GAME: -> " + game_dir.native() + L", writes -> " + overlay_dir.native();
        const HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD mode;
        bool printed = false;
        if (GetConsoleMode(out, &mode)) {
            std::fflush(stdout);
            const std::wstring line = paths + L"\r\n";
            DWORD written;
            printed = WriteConsoleW(out, line.data(), static_cast<DWORD>(line.size()), &written, nullptr) != FALSE;
        }
        if (!printed) {
            const auto game = game_dir.u8string();
            const auto overlay = overlay_dir.u8string();
            std::printf("console paths: GAME: -> %s, writes -> %s\n",
                        reinterpret_cast<const char*>(game.c_str()), reinterpret_cast<const char*>(overlay.c_str()));
        }
        std::printf("running %s\n", main_module.name.c_str());
        std::fflush(stdout);
        rt::d3d12::prefetch_shader_library();  // the SPIR-V index loads while the title starts up
        pl6::startup::milestone("title entry");
        const int code = rt::process::run_entry(main_module.base + main_module.entry_rva);
        std::fflush(stdout);
        std::printf("game exited with code %d\n", code);
        rt::shims::report_called_unimplemented();
        rt::startup_trace::event("exit", "\"code\":" + std::to_string(code));
        std::fflush(stdout);
        std::fflush(stderr);
        // Not `return`: a normal host exit runs the CRT's atexit table, which the game shares with projectl6rt (its
        // handlers would run against a game that has stopped) and whose last word decides the exit status.
        // ExitProcess also skips atexit, so the TLS clone cleanup registered there is run here instead.
        rt::cleanup_tls_clones();
        ExitProcess(static_cast<UINT>(code));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        rt::startup_trace::event("error", "\"what\":" + rt::startup_trace::quote(e.what()));
        return 1;
    }
}
