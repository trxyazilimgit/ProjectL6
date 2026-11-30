// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 24018-24929):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: hang dump, stack sampler, memory reports.
// Preceded by: d3d12/vk/library_targets.inc.
// dstorage.cpp defines it in the runtime; the tests that link this file without it get the default below.
extern "C" const char* pl6_dstorage_state();
extern "C" const char* pl6_dstorage_state_absent() { return "DirectStorage shim not linked\n"; }
#pragma comment(linker, "/alternatename:pl6_dstorage_state=pl6_dstorage_state_absent")

namespace hang_dump {

using NtQueryInformationThreadFn = LONG(NTAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
using NtQueryObjectFn = LONG(NTAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
using NtQueryEventFn = LONG(NTAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);

std::string module_text(std::uint64_t address) {
    HMODULE module = nullptr;
    if (!address ||
        !GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(address), &module)) {
        char t[40];
        std::snprintf(t, sizeof t, "0x%llx", static_cast<unsigned long long>(address));
        // The title image is mapped by the PE loader, not LoadLibrary: name it by its fixed base.
        if (address >= 0x140000000ull && address < 0x140000000ull + 0x10000000ull)
            std::snprintf(t, sizeof t, "title+0x%llx", static_cast<unsigned long long>(address - 0x140000000ull));
        return t;
    }
    char name[MAX_PATH] = {};
    GetModuleFileNameA(module, name, sizeof name);
    const char* base = std::strrchr(name, '\\');
    char t[MAX_PATH + 32];
    std::snprintf(t, sizeof t, "%s+0x%llx", base ? base + 1 : name,
                  static_cast<unsigned long long>(address - reinterpret_cast<std::uint64_t>(module)));
    return t;
}

// A thread's stack range: [DeallocationStack or StackLimit, StackBase) from its TEB; {0, 0} when it cannot be read
// (the walk then runs unchecked, SEH-guarded). `alive` is false for a thread that has exited.
struct StackRange {
    std::uint64_t lo = 0, hi = 0;
    bool alive = true;
};

StackRange stack_range(HANDLE thread) {
    using QueryFn = LONG(NTAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
    static const auto query =
        reinterpret_cast<QueryFn>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQueryInformationThread"));
    struct BasicInformation {
        LONG exit_status;
        PVOID teb;
        PVOID client_id[2];
        ULONG_PTR affinity;
        LONG priority, base_priority;
    } info{};
    StackRange range;
    if (!query || query(thread, 0 /*ThreadBasicInformation*/, &info, sizeof info, nullptr) < 0 || !info.teb)
        return range;
    range.alive = info.exit_status == STILL_ACTIVE;
    std::uint64_t tib[3] = {};  // ExceptionList, StackBase, StackLimit
    SIZE_T got = 0;
    const auto teb = reinterpret_cast<std::uint64_t>(info.teb);
    if (!ReadProcessMemory(GetCurrentProcess(), info.teb, tib, sizeof tib, &got) || got != sizeof tib) return range;
    std::uint64_t deallocation = 0;  // TEB.DeallocationStack (x64): the reservation's bottom, below the guard page
    if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(teb + 0x1478), &deallocation,
                           sizeof deallocation, &got))
        deallocation = 0;
    if (tib[1] <= tib[2]) return range;
    range.hi = tib[1];
    range.lo = deallocation && deallocation < tib[2] ? deallocation : tib[2];
    return range;
}

// The frames of a stack walk from `c` (RIPs, innermost first). RSP must stay in [lo, hi) when that is known; the
// thread runs again while this reads its stack, so the unwinder may meet garbage: a fault ends the walk (SEH,
// and no C++ object lives in this frame). Run 68A: an AV in ntdll's unwinder from the sampler killed the process.
static int walk_frames(CONTEXT c, std::uint64_t lo, std::uint64_t hi, std::uint64_t* out, int max) {
    int n = 0;
    __try {
        while (n < max && c.Rip) {
            if (hi && (c.Rsp < lo || c.Rsp >= hi || (c.Rsp & 7))) break;
            out[n++] = c.Rip;
            DWORD64 image_base = 0;
            PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry(c.Rip, &image_base, nullptr);
            if (!fn) {
                std::uint64_t ret = 0;
                SIZE_T got = 0;
                if (!c.Rsp || !ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(c.Rsp), &ret, 8,
                                                 &got))
                    break;
                c.Rip = ret;
                c.Rsp += 8;
                continue;
            }
            void* handler_data = nullptr;
            DWORD64 frame = 0;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, c.Rip, fn, &c, &handler_data, &frame, nullptr);
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        if (n < max) out[n++] = 0;  // 0: the walk faulted here
    }
    return n;
}

std::string stack_text(const CONTEXT& c, const StackRange& range = {}) {
    std::uint64_t frames[24] = {};
    const int n = walk_frames(c, range.lo, range.hi, frames, 24);
    std::string out;
    for (int i = 0; i < n; ++i) out += (i ? " <- " : "") + (frames[i] ? module_text(frames[i]) : "(walk faulted)");
    if (!n) out = range.hi ? "(RSP outside the thread's stack)" : "(no frames)";
    return out;
}

// The export of win32u.dll or gdi32.dll that `address` is in ("win32u!NtGdiDdDDIUpdateGpuVirtualAddress"), empty
// elsewhere: a thread whose innermost frame is there is in a graphics kernel call (D3DKMT: paging queue, residency,
// GPU virtual addresses, present, waits on the GPU).
std::string graphics_kernel_call(std::uint64_t address) {
    struct Export {
        std::uint64_t at;
        std::string name;
    };
    static const std::vector<Export> exports = [] {
        std::vector<Export> out;
        for (const char* dll : {"win32u.dll", "gdi32.dll", "gdi32full.dll"}) {
            const HMODULE m = GetModuleHandleA(dll);
            if (!m) continue;
            const auto* base = reinterpret_cast<const std::uint8_t*>(m);
            const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
            const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
            const auto& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
            if (!dir.VirtualAddress) continue;
            const auto* ed = reinterpret_cast<const IMAGE_EXPORT_DIRECTORY*>(base + dir.VirtualAddress);
            const auto* names = reinterpret_cast<const DWORD*>(base + ed->AddressOfNames);
            const auto* ordinals = reinterpret_cast<const WORD*>(base + ed->AddressOfNameOrdinals);
            const auto* functions = reinterpret_cast<const DWORD*>(base + ed->AddressOfFunctions);
            std::string short_name = dll;
            short_name.resize(short_name.size() - 4);
            for (DWORD i = 0; i < ed->NumberOfNames; ++i) {
                const DWORD rva = functions[ordinals[i]];
                if (rva >= dir.VirtualAddress && rva < dir.VirtualAddress + dir.Size) continue;  // a forwarder
                out.push_back({reinterpret_cast<std::uint64_t>(base) + rva,
                               short_name + "!" + reinterpret_cast<const char*>(base + names[i])});
            }
        }
        std::sort(out.begin(), out.end(), [](const Export& a, const Export& b) { return a.at < b.at; });
        return out;
    }();
    auto it = std::upper_bound(exports.begin(), exports.end(), address,
                               [](std::uint64_t a, const Export& e) { return a < e.at; });
    if (it == exports.begin()) return {};
    --it;
    if (address - it->at > 0x400) return {};  // past the stub: not in this export
    return it->name;
}

// "Event (auto, not signalled)" and the like.
std::string handle_text(HANDLE h) {
    static const auto query_object =
        reinterpret_cast<NtQueryObjectFn>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQueryObject"));
    static const auto query_event =
        reinterpret_cast<NtQueryEventFn>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQueryEvent"));
    char t[160];
    std::snprintf(t, sizeof t, "%p", h);
    std::string out = t;
    alignas(8) std::uint8_t buffer[512] = {};
    ULONG got = 0;
    if (query_object && query_object(h, 2 /*ObjectTypeInformation*/, buffer, sizeof buffer, &got) >= 0) {
        const auto* name = reinterpret_cast<const UNICODE_STRING*>(buffer);
        std::string type;
        for (USHORT i = 0; name->Buffer && i < name->Length / 2 && i < 32; ++i) type += char(name->Buffer[i]);
        out += " " + type;
        if (type == "Event" && query_event) {
            struct { ULONG type; LONG state; } info{};
            if (query_event(h, 0 /*EventBasicInformation*/, &info, sizeof info, &got) >= 0)
            {
                out += info.type ? " (auto-reset, " : " (manual-reset, ";
                out += info.state ? "signalled)" : "not signalled)";
            }
        }
    }
    return out;
}

void threads(std::FILE* out) {
    const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    struct Wait {
        const char* name;
        std::uint64_t at;
    } waits[] = {{"NtWaitForSingleObject", 0}, {"NtWaitForMultipleObjects", 0}, {"NtWaitForAlertByThreadId", 0},
                 {"NtDelayExecution", 0}, {"NtRemoveIoCompletion", 0}, {"NtRemoveIoCompletionEx", 0},
                 {"NtSignalAndWaitForSingleObject", 0}, {"NtWaitForWorkViaWorkerFactory", 0},
                 {"NtReadFile", 0}, {"NtDeviceIoControlFile", 0}, {"NtWaitForKeyedEvent", 0}};
    for (Wait& w : waits) w.at = reinterpret_cast<std::uint64_t>(GetProcAddress(ntdll, w.name));
    const auto query_thread = reinterpret_cast<NtQueryInformationThreadFn>(
        GetProcAddress(ntdll, "NtQueryInformationThread"));
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    THREADENTRY32 entry{sizeof entry};
    const DWORD pid = GetCurrentProcessId(), self = GetCurrentThreadId();
    unsigned count = 0, in_graphics = 0;
    for (BOOL more = Thread32First(snap, &entry); more; more = Thread32Next(snap, &entry)) {
        if (entry.th32OwnerProcessID != pid || entry.th32ThreadID == self) continue;
        HANDLE t = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE,
                              entry.th32ThreadID);
        if (!t) continue;
        std::uint64_t start = 0;
        if (query_thread) query_thread(t, 9 /*ThreadQuerySetWin32StartAddress*/, &start, sizeof start, nullptr);
        wchar_t* description = nullptr;
        std::string name;
        if (SUCCEEDED(GetThreadDescription(t, &description)) && description) {
            for (const wchar_t* c = description; *c && name.size() < 40; ++c) name += char(*c);
            LocalFree(description);
        }
        const StackRange range = stack_range(t);
        if (!range.alive) {  // exited since the snapshot
            CloseHandle(t);
            continue;
        }
        CONTEXT c{};
        c.ContextFlags = CONTEXT_FULL;
        bool have = false;
        if (SuspendThread(t) != DWORD(-1)) {
            have = GetThreadContext(t, &c) != 0;
            ResumeThread(t);
        }
        std::string wait;
        if (have)
            for (const Wait& w : waits)
                if (w.at && c.Rip >= w.at && c.Rip < w.at + 0x20) {
                    wait = std::string(" WAIT ") + w.name;
                    if (w.at == waits[0].at || w.at == waits[6].at) {
                        // R10 as the thread entered the system call: the kernel does not keep it, so this is often
                        // a stale value (run 12: "0xB00 File" for an idle job worker; 0, 1, ntdll's base elsewhere).
                        wait += " on R10=" + handle_text(reinterpret_cast<HANDLE>(c.R10)) + " (may be stale)";
                    } else if (w.at == waits[1].at) {
                        const std::uint64_t n = c.R10 & 0xffffffff;
                        HANDLE handles[64] = {};
                        SIZE_T got = 0;
                        if (n && n <= 64 &&
                            ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(c.Rdx), handles,
                                              SIZE_T(n) * sizeof(HANDLE), &got)) {
                            wait += " (" + std::string(c.R8 ? "any" : "all") + ") on";
                            for (std::uint64_t i = 0; i < n && i < 8; ++i) wait += " [" + handle_text(handles[i]) + "]";
                        }
                    } else if (w.at == waits[2].at) {
                        // WaitOnAddress / SRW locks / condition variables: the address is in the caller's frames.
                        wait += " (WaitOnAddress, SRW lock or condition variable)";
                    }
                    break;
                }
        if (have)
            if (const std::string call = graphics_kernel_call(c.Rip); !call.empty()) {
                wait += " IN GRAPHICS KERNEL CALL " + call;
                ++in_graphics;
            }
        std::fprintf(out, "thread %lu%s%s start %s%s\n  %s\n", entry.th32ThreadID, name.empty() ? "" : " ",
                     name.c_str(), module_text(start).c_str(), wait.c_str(),
                     have ? stack_text(c, range).c_str() : "(no context)");
        CloseHandle(t);
        ++count;
    }
    CloseHandle(snap);
    std::fprintf(out, "%u threads, %u in a graphics kernel call (win32u/gdi32 D3DKMT)\n", count, in_graphics);
}

// Walks a thread's stack from `c` and stores its title frames (RVAs, innermost first) in `out`. The thread runs
// again while this reads its stack (it is resumed right after GetThreadContext, so a sampled thread holding the
// heap or loader lock cannot stall us), so the stack can change under the walk: RtlVirtualUnwind then reads
// garbage and may fault (run 25: an AV in ntdll under the main profile, which killed the process). Everything
// here is guarded by SEH, and no C++ object lives in this frame, so a fault just ends the walk.
static int walk_title_frames(CONTEXT c, std::uint64_t* out, int max_out, int max_frames) {
    constexpr std::uint64_t kTitle = 0x140000000ull, kTitleEnd = kTitle + 0x10000000ull;
    int n = 0;
    __try {
        for (int i = 0; i < max_frames && c.Rip && n < max_out; ++i) {
            if (c.Rip >= kTitle && c.Rip < kTitleEnd) out[n++] = c.Rip - kTitle;
            DWORD64 image_base = 0;
            PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry(c.Rip, &image_base, nullptr);
            if (!fn) {
                std::uint64_t ret = 0;
                SIZE_T got = 0;
                if (!c.Rsp ||
                    !ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(c.Rsp), &ret, 8, &got))
                    break;
                c.Rip = ret;
                c.Rsp += 8;
                continue;
            }
            void* handler_data = nullptr;
            DWORD64 frame = 0;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, c.Rip, fn, &c, &handler_data, &frame, nullptr);
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {
    }
    return n;
}

// PROJECTL6_HANG_PROFILE=<ms> (default 2000, 0 off): after the thread list, every thread that runs title code is
// sampled every 5 ms for that long. Samples in a wait (an ntdll wait entry point) are counted apart; the rest give
// each title frame (RIP or a return address, once per sample) a share, the top 24 per thread printed. A title that
// renders while it waits on a load state shows the functions its frame spends time in (the poll among them).
void profile(std::FILE* out) {
    static const DWORD ms = [] {
        char v[16] = {};
        return pl6_env::GetA("PROJECTL6_HANG_PROFILE", v, sizeof v) ? DWORD(std::strtoul(v, nullptr, 10))
                                                                             : DWORD(2000);
    }();
    if (!ms) return;
    constexpr std::uint64_t kTitle = 0x140000000ull, kTitleEnd = kTitle + 0x10000000ull;
    const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    std::vector<std::uint64_t> waits;
    for (const char* n : {"NtWaitForSingleObject", "NtWaitForMultipleObjects", "NtWaitForAlertByThreadId",
                          "NtDelayExecution", "NtRemoveIoCompletion", "NtRemoveIoCompletionEx",
                          "NtWaitForWorkViaWorkerFactory", "NtWaitForKeyedEvent", "NtSignalAndWaitForSingleObject"})
        if (auto p = GetProcAddress(ntdll, n)) waits.push_back(reinterpret_cast<std::uint64_t>(p));
    struct Thread {
        DWORD id;
        HANDLE handle;
        unsigned samples = 0, waiting = 0;
        std::map<std::uint64_t, unsigned> frames;
    };
    std::vector<Thread> threads;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    THREADENTRY32 entry{sizeof entry};
    const DWORD pid = GetCurrentProcessId(), self = GetCurrentThreadId();
    for (BOOL more = Thread32First(snap, &entry); more; more = Thread32Next(snap, &entry)) {
        if (entry.th32OwnerProcessID != pid || entry.th32ThreadID == self) continue;
        HANDLE t = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE,
                              entry.th32ThreadID);
        if (t) threads.push_back({entry.th32ThreadID, t});
    }
    CloseHandle(snap);
    std::vector<std::uint64_t> stack;
    const ULONGLONG until = GetTickCount64() + ms;
    while (GetTickCount64() < until) {
        for (Thread& th : threads) {
            CONTEXT c{};
            c.ContextFlags = CONTEXT_FULL;
            if (SuspendThread(th.handle) == DWORD(-1)) continue;
            const bool have = GetThreadContext(th.handle, &c) != 0;
            ResumeThread(th.handle);
            if (!have) continue;
            bool wait = false;
            for (std::uint64_t w : waits) wait |= c.Rip >= w && c.Rip < w + 0x20;
            std::uint64_t frames[32];
            const int nframes = walk_title_frames(c, frames, 32, 32);
            stack.assign(frames, frames + nframes);
            if (stack.empty()) continue;  // not in title code
            ++th.samples;
            if (wait) {
                ++th.waiting;
                continue;
            }
            std::sort(stack.begin(), stack.end());
            stack.erase(std::unique(stack.begin(), stack.end()), stack.end());
            for (std::uint64_t a : stack) ++th.frames[a];
        }
        Sleep(5);
    }
    std::fprintf(out, "[rt] title profile over %lu ms (5 ms samples; frames as title+RVA, share of running samples):\n",
                 static_cast<unsigned long>(ms));
    for (Thread& th : threads) {
        CloseHandle(th.handle);
        const unsigned running = th.samples - th.waiting;
        if (!th.samples || running < 4) continue;
        std::vector<std::pair<unsigned, std::uint64_t>> top;
        for (const auto& [a, n] : th.frames) top.push_back({n, a});
        std::sort(top.begin(), top.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        std::string line;
        char item[48];
        for (std::size_t i = 0; i < top.size() && i < 24; ++i) {
            std::snprintf(item, sizeof item, " 0x%llx %u%%", static_cast<unsigned long long>(top[i].second),
                          top[i].first * 100 / running);
            line += item;
        }
        std::fprintf(out, "  thread %lu: %u samples, %u waiting, %u running:%s\n", th.id, th.samples, th.waiting,
                     running, line.c_str());
    }
}

// The title's title frames of one thread's stack (RVAs), outermost last; empty when it is not in title code.
static void title_stack(HANDLE thread, std::vector<std::uint64_t>& stack, bool& waiting,
                        const std::vector<std::uint64_t>& waits) {
    constexpr std::uint64_t kTitle = 0x140000000ull, kTitleEnd = kTitle + 0x10000000ull;
    stack.clear();
    waiting = false;
    CONTEXT c{};
    c.ContextFlags = CONTEXT_FULL;
    if (SuspendThread(thread) == DWORD(-1)) return;
    const bool have = GetThreadContext(thread, &c) != 0;
    ResumeThread(thread);
    if (!have) return;
    for (std::uint64_t w : waits) waiting |= c.Rip >= w && c.Rip < w + 0x20;
    std::uint64_t frames[40];
    const int n = walk_title_frames(c, frames, 40, 40);
    stack.assign(frames, frames + n);
}

// PROJECTL6_MAIN_PROFILE (default on, =0 off): every 30 s, the title's main loop thread (the one whose stack holds
// the frame loop at title+0x23cf0ef..0x23cf3ff, build A) is sampled every 5 ms for 2 s and its 24 hottest title
// frames are printed with their share, waits apart: what the title does while it sits on a screen, without an F10.
void start_main_profile() {
    static std::atomic<bool> started{false};
    if (started.exchange(true)) return;
    {
        char v[4] = {};
        if (pl6_env::GetA("PROJECTL6_MAIN_PROFILE", v, sizeof v) && v[0] == '0') return;
    }
    std::thread([] {
        const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
        std::vector<std::uint64_t> waits;
        for (const char* n : {"NtWaitForSingleObject", "NtWaitForMultipleObjects", "NtWaitForAlertByThreadId",
                              "NtDelayExecution", "NtRemoveIoCompletion", "NtRemoveIoCompletionEx",
                              "NtWaitForWorkViaWorkerFactory", "NtWaitForKeyedEvent", "NtSignalAndWaitForSingleObject"})
            if (auto p = GetProcAddress(ntdll, n)) waits.push_back(reinterpret_cast<std::uint64_t>(p));
        const auto in_loop = [](const std::vector<std::uint64_t>& s) {
            return std::any_of(s.begin(), s.end(), [](std::uint64_t a) { return a >= 0x23cf0e0 && a < 0x23cf400; });
        };
        HANDLE main_thread = nullptr;
        DWORD main_id = 0;
        std::vector<std::uint64_t> stack;
        for (;;) {
            Sleep(30000);
            if (!main_thread) {  // find it: one pass over the process's threads
                HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
                if (snap == INVALID_HANDLE_VALUE) continue;
                THREADENTRY32 entry{sizeof entry};
                const DWORD pid = GetCurrentProcessId(), self = GetCurrentThreadId();
                for (BOOL more = Thread32First(snap, &entry); more && !main_thread; more = Thread32Next(snap, &entry)) {
                    if (entry.th32OwnerProcessID != pid || entry.th32ThreadID == self) continue;
                    HANDLE t = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE,
                                          entry.th32ThreadID);
                    if (!t) continue;
                    bool waiting = false;
                    title_stack(t, stack, waiting, waits);
                    if (in_loop(stack)) {
                        main_thread = t;
                        main_id = entry.th32ThreadID;
                    } else {
                        CloseHandle(t);
                    }
                }
                CloseHandle(snap);
                if (!main_thread) {
                    static std::atomic<int> missed{0};
                    if (missed.fetch_add(1) < 4)
                        std::fprintf(stderr, "[rt] main profile: no thread is in the title's frame loop yet\n");
                    continue;
                }
            }
            std::map<std::uint64_t, unsigned> frames;
            std::map<std::vector<std::uint64_t>, unsigned> wait_stacks;  // the title frames of waiting samples
            unsigned samples = 0, waiting_samples = 0;
            const ULONGLONG until = GetTickCount64() + 2000;
            while (GetTickCount64() < until) {
                bool waiting = false;
                title_stack(main_thread, stack, waiting, waits);
                if (!stack.empty()) {
                    ++samples;
                    if (waiting) {
                        ++waiting_samples;
                        if (stack.size() > 16) stack.resize(16);
                        ++wait_stacks[stack];
                    } else {
                        std::sort(stack.begin(), stack.end());
                        stack.erase(std::unique(stack.begin(), stack.end()), stack.end());
                        for (std::uint64_t a : stack) ++frames[a];
                    }
                }
                Sleep(5);
            }
            const unsigned running = samples - waiting_samples;
            std::vector<std::pair<unsigned, std::uint64_t>> top;
            for (const auto& [a, n] : frames) top.push_back({n, a});
            std::sort(top.begin(), top.end(), [](const auto& x, const auto& y) {
                return x.first != y.first ? x.first > y.first : x.second < y.second;
            });
            std::string line;
            char item[48];
            for (std::size_t i = 0; i < top.size() && i < 24; ++i) {
                std::snprintf(item, sizeof item, " 0x%llx %u%%", static_cast<unsigned long long>(top[i].second),
                              running ? top[i].first * 100 / running : 0);
                line += item;
            }
            std::fprintf(stderr, "[rt] main profile (thread %lu, at %llu ms): %u samples, %u waiting, %u running:%s\n",
                         static_cast<unsigned long>(main_id), static_cast<unsigned long long>(GetTickCount64()),
                         samples, waiting_samples, running, line.c_str());
            // Where it waits: its 3 most frequent title stacks among the waiting samples (innermost first).
            std::vector<std::pair<unsigned, const std::vector<std::uint64_t>*>> waits_top;
            for (const auto& [frames_of, n] : wait_stacks) waits_top.push_back({n, &frames_of});
            std::sort(waits_top.begin(), waits_top.end(), [](const auto& x, const auto& y) {
                return x.first != y.first ? x.first > y.first : *x.second < *y.second;
            });
            for (std::size_t i = 0; i < waits_top.size() && i < 3; ++i) {
                std::string where;
                for (std::uint64_t a : *waits_top[i].second) {
                    std::snprintf(item, sizeof item, " 0x%llx", static_cast<unsigned long long>(a));
                    where += item;
                }
                std::fprintf(stderr, "[rt] main profile:   waiting %u of %u samples at title frames:%s\n",
                             waits_top[i].first, waiting_samples, where.c_str());
            }
        }
    }).detach();
}

}  // namespace hang_dump

// The process's memory: working set and commit, every committed allocation by kind (the largest listed), the
// runtime's own host copies, the title address window's imports, and Vulkan's heaps (VK_EXT_memory_budget).
static void memory_report(std::FILE* out, DeviceState* device) {
    PROCESS_MEMORY_COUNTERS_EX pmc{sizeof pmc};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof pmc))
        std::fprintf(out, "process: working set %.2f GiB (peak %.2f), private commit %.2f GiB (peak %.2f)\n",
                     pmc.WorkingSetSize / 1073741824.0, pmc.PeakWorkingSetSize / 1073741824.0,
                     pmc.PrivateUsage / 1073741824.0, pmc.PeakPagefileUsage / 1073741824.0);
    struct Allocation {
        std::uint64_t base = 0, reserved = 0, committed = 0;
        DWORD type = 0, protect = 0;
    };
    std::vector<Allocation> allocations;
    std::uint64_t by_type_committed[3] = {}, by_type_reserved[3] = {};  // private, mapped, image
    auto type_index = [](DWORD type) { return type == MEM_MAPPED ? 1 : type == MEM_IMAGE ? 2 : 0; };
    MEMORY_BASIC_INFORMATION m{};
    for (std::uint64_t at = 0x10000; at < 0x7FFFFFFF0000ull &&
                                     VirtualQuery(reinterpret_cast<const void*>(at), &m, sizeof m);
         at = reinterpret_cast<std::uint64_t>(m.BaseAddress) + m.RegionSize) {
        if (m.State == MEM_FREE) continue;
        const std::uint64_t base = reinterpret_cast<std::uint64_t>(m.AllocationBase);
        if (allocations.empty() || allocations.back().base != base) {
            allocations.push_back({base, 0, 0, m.Type, m.AllocationProtect});
        }
        Allocation& a = allocations.back();
        a.reserved += m.RegionSize;
        by_type_reserved[type_index(m.Type)] += m.RegionSize;
        if (m.State == MEM_COMMIT) {
            a.committed += m.RegionSize;
            by_type_committed[type_index(m.Type)] += m.RegionSize;
        }
    }
    std::fprintf(out,
                 "address space: private %.2f GiB committed of %.2f reserved, mapped (sections) %.2f of %.2f, "
                 "image %.2f of %.2f; %zu allocations\n",
                 by_type_committed[0] / 1073741824.0, by_type_reserved[0] / 1073741824.0,
                 by_type_committed[1] / 1073741824.0, by_type_reserved[1] / 1073741824.0,
                 by_type_committed[2] / 1073741824.0, by_type_reserved[2] / 1073741824.0, allocations.size());
    std::sort(allocations.begin(), allocations.end(),
              [](const Allocation& a, const Allocation& b) { return a.committed > b.committed; });
    for (std::size_t i = 0; i < allocations.size() && i < 24; ++i) {
        const Allocation& a = allocations[i];
        std::fprintf(out, "  0x%012llx %s committed %8.1f MiB of %8.1f MiB reserved, protect 0x%lx %s\n",
                     static_cast<unsigned long long>(a.base),
                     a.type == MEM_MAPPED ? "mapped " : a.type == MEM_IMAGE ? "image  " : "private",
                     a.committed / 1048576.0, a.reserved / 1048576.0, static_cast<unsigned long>(a.protect),
                     hang_dump::module_text(a.base).c_str());
    }
    const Resource::HostCopies h = Resource::host_copies();
    std::fprintf(out,
                 "runtime host copies: %llu texture mirrors %.1f MiB, %llu shadows %.1f MiB, %llu title-page "
                 "snapshots %.1f MiB\n",
                 static_cast<unsigned long long>(h.mirrors), h.mirror_bytes / 1048576.0,
                 static_cast<unsigned long long>(h.shadows), h.shadow_bytes / 1048576.0,
                 static_cast<unsigned long long>(h.snapshots), h.snapshot_bytes / 1048576.0);
    if (!device) return;
    {
        std::lock_guard lock(device->title_window.mutex);
        std::fprintf(out,
                     "title address window: %zu imports, %.1f MiB of title memory pinned for the GPU; %u failures; "
                     "%u live device allocations counted\n",
                     device->title_window.imports.size(), device->title_window.imported_bytes / 1048576.0,
                     device->title_window.failures, device->live_allocations.load());
        // PROJECTL6_WINDOW_HOT_LOG=1: the imports lookups named most since the last report (hits reset), the
        // candidates for a device-local mirror (docs: a mirror of hot title ranges).
        static const bool hot_log = [] {
            char v[4] = {};
            return pl6_env::GetA("PROJECTL6_WINDOW_HOT_LOG", v, sizeof v) && v[0] == '1';
        }();
        if (hot_log) {
            std::vector<std::pair<std::uint64_t, std::uint32_t>> hot;
            for (const auto& [id, imp] : device->title_window.imports)
                if (imp.hits) hot.emplace_back(imp.hits, id);
            std::sort(hot.begin(), hot.end(), std::greater<>());
            std::uint64_t named_bytes = 0;
            for (const auto& [hits, id] : hot) {
                const auto& imp = device->title_window.imports.at(id);
                named_bytes += imp.hi - imp.lo;
            }
            std::fprintf(out, "title window hot imports: %zu named, %.1f MiB of them; top by lookups:\n", hot.size(),
                         named_bytes / 1048576.0);
            for (std::size_t k = 0; k < hot.size() && k < 24; ++k) {
                const auto& imp = device->title_window.imports.at(hot[k].second);
                MEMORY_BASIC_INFORMATION mbi{};
                VirtualQuery(reinterpret_cast<const void*>(imp.lo), &mbi, sizeof mbi);
                std::fprintf(out, "  #%u 0x%llx + %.2f MiB: %llu lookups, protect 0x%lx type 0x%lx\n", hot[k].second,
                             static_cast<unsigned long long>(imp.lo), (imp.hi - imp.lo) / 1048576.0,
                             static_cast<unsigned long long>(hot[k].first), mbi.Protect, mbi.Type);
            }
            for (auto& [id, imp] : device->title_window.imports) imp.hits = 0;
        }
    }
    std::fprintf(out, "arena: %.1f MiB (in use %.1f, peak %.1f)\n", device->arena.size / 1048576.0,
                 device->arena.in_use / 1048576.0, device->arena.peak_in_use / 1048576.0);
    if (device->memory_properties2) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                                                     device->memory_budget ? &budget : nullptr};
        device->memory_properties2(device->info.physical, &properties);
        for (std::uint32_t i = 0; i < properties.memoryProperties.memoryHeapCount; ++i) {
            const VkMemoryHeap& heap = properties.memoryProperties.memoryHeaps[i];
            std::fprintf(out, "vulkan heap %u (%s): size %.2f GiB, this process uses %.2f GiB, budget %.2f GiB\n", i,
                         (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? "device-local" : "system memory",
                         heap.size / 1073741824.0,
                         device->memory_budget ? budget.heapUsage[i] / 1073741824.0 : -1.0,
                         device->memory_budget ? budget.heapBudget[i] / 1073741824.0 : -1.0);
        }
        std::fputs(pl6::driver_calls::vram_report(device->memory_budget ? budget.heapUsage : nullptr,
                                                      device->memory_budget ? budget.heapBudget : nullptr).c_str(),
                   out);
    }
}

// PROJECTL6_RAM_LOG_S (default 60 s, 0 off; idea and layout: agent M's RAM audit): where the process's memory is.
// private_ws leaves out mapped views (the pool's CPU window and its GPU alias count twice in ws). Private commit by
// allocation: title (the console range 0x40'0000'0000..0x60'0000'0000), write-combined (driver mappings), big
// (512 MiB and more: heap segments, the pipeline cache's copy), mid (1-512 MiB), small. Heaps from HeapSummary.
static void ram_report(std::FILE* out, DeviceState* device) {
    PROCESS_MEMORY_COUNTERS_EX2 pmc{};
    pmc.cb = sizeof pmc;
    K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof pmc);
    MEMORYSTATUSEX ms{sizeof ms};
    GlobalMemoryStatusEx(&ms);
    constexpr std::uint64_t kTitleLo = 0x4000000000ull, kTitleHi = 0x6000000000ull;
    std::uint64_t title = 0, wc = 0, big = 0, mid = 0, small_bytes = 0, mapped = 0, cur_base = ~0ull, cur = 0;
    DWORD cur_protect = 0;
    unsigned allocations = 0, wc_count = 0;
    std::uint64_t wc_largest = 0, wc_by_size[3] = {};
    const auto flush = [&] {
        if (cur_base == ~0ull || !cur) return;
        if (cur_base >= kTitleLo && cur_base < kTitleHi) title += cur;
        else if (cur_protect & PAGE_WRITECOMBINE) {
            wc += cur;
            ++wc_count;
            wc_largest = std::max(wc_largest, cur);
            wc_by_size[cur >= (std::uint64_t(64) << 20) ? 2 : cur >= (std::uint64_t(1) << 20) ? 1 : 0] += cur;
        }
        else if (cur >= (std::uint64_t(512) << 20)) big += cur;
        else if (cur >= (std::uint64_t(1) << 20)) mid += cur;
        else small_bytes += cur;
    };
    MEMORY_BASIC_INFORMATION m{};
    for (std::uint64_t at = 0x10000;
         at < 0x7FFFFFFF0000ull && VirtualQuery(reinterpret_cast<const void*>(at), &m, sizeof m) && m.RegionSize;
         at = reinterpret_cast<std::uint64_t>(m.BaseAddress) + m.RegionSize) {
        if (m.State != MEM_COMMIT) continue;
        if (m.Type == MEM_MAPPED) {
            mapped += m.RegionSize;
            continue;
        }
        if (m.Type != MEM_PRIVATE) continue;
        const std::uint64_t base = reinterpret_cast<std::uint64_t>(m.AllocationBase);
        if (base != cur_base) {
            flush();
            cur_base = base;
            cur = 0;
            cur_protect = m.AllocationProtect;
            ++allocations;
        }
        cur += m.RegionSize;
    }
    flush();
    HANDLE heaps[128];
    const DWORD n = GetProcessHeaps(DWORD(std::size(heaps)), heaps);
    std::uint64_t crt_alloc = 0, crt_commit = 0, other_alloc = 0, other_commit = 0, top_commit = 0;
    for (DWORD i = 0; i < n && i < std::size(heaps); ++i) {
        HEAP_SUMMARY hs{};
        hs.cb = sizeof hs;
        if (!HeapSummary(heaps[i], 0, &hs)) continue;
        if (heaps[i] == GetProcessHeap()) {
            crt_alloc = hs.cbAllocated;
            crt_commit = hs.cbCommitted;
            continue;
        }
        other_alloc += hs.cbAllocated;
        other_commit += hs.cbCommitted;
        top_commit = std::max<std::uint64_t>(top_commit, hs.cbCommitted);
    }
    std::size_t modules = 0;
    if (device) {
        std::lock_guard lock(device->module_mutex);
        modules = device->shared_modules.size();
    }
    constexpr double G = 1073741824.0;
    std::fprintf(out, "[rt] ram at %.1f s: ws %.2f (private_ws %.2f), commit %.2f GiB, avail phys %.2f of %.2f; "
                 "private by allocation: title %.2f, wc %.2f, big %.2f, mid %.2f, small %.2f (%u allocations), "
                 "mapped %.2f; wc: %u allocations, largest %.1f MiB, %.2f / %.2f / %.2f GiB under 1 MiB / 1-64 "
                 "MiB / 64 MiB+; heaps: process %.2f alloc / %.2f commit, %lu others %.2f / %.2f (largest %.2f); "
                 "live shader modules %zu\n",
                 double(pl6::startup::ms()) / 1000.0, pmc.WorkingSetSize / G, pmc.PrivateWorkingSetSize / G,
                 pmc.PrivateUsage / G, ms.ullAvailPhys / G, ms.ullTotalPhys / G, title / G, wc / G, big / G, mid / G,
                 small_bytes / G, allocations, mapped / G, wc_count, wc_largest / 1048576.0, wc_by_size[0] / G,
                 wc_by_size[1] / G, wc_by_size[2] / G, crt_alloc / G, crt_commit / G,
                 static_cast<unsigned long>(n ? n - 1 : 0), other_alloc / G, other_commit / G, top_commit / G, modules);
}

static void write_hang_dump(const char* why) {
    static std::mutex m;
    std::lock_guard lock(m);
    static unsigned n = 0;
    ++n;
    std::FILE* out = stderr;
    std::fprintf(out, "[rt] ===== hang dump #%u (%s) =====\n", n, why);
    hang_dump::threads(out);
    hang_dump::profile(out);
    DeviceState* device = DeviceState::console.load();
    if (device && device->context) {
        std::fprintf(out, "device lost: %d\n", int(device->context->is_device_lost()));
        std::fputs(device->context->debug_fence_waits().c_str(), out);
        // Who holds which lock, every queue's submissions and held waits, the allocation paths and the warm-up.
        std::fputs(device->context->debug_locks().c_str(), out);
        std::fputs(device->staging_mutex.describe("staging_mutex").c_str(), out);
        if (rt::xmem::describe_lock) std::fputs(rt::xmem::describe_lock().c_str(), out);
        const ULONGLONG now = GetTickCount64();
        for (const AllocationSlot& slot : g_allocation_slots)
            if (const unsigned long tid = slot.tid.load())
                std::fprintf(out, "allocation path: tid %lu for %llu ms\n", tid,
                             static_cast<unsigned long long>(now - slot.since_ms.load()));
        std::fputs(device->context->debug_queues().c_str(), out);
        if (device->pso_store) std::fputs(device->pso_store->debug_workers().c_str(), out);
        // Where each queue's GPU work is (PROJECTL6_DEVICE_FAULT=1: a checkpoint before and after every dispatch and
        // indirect draw, named by pipeline), and the last commands recorded (PROJECTL6_GPU_TRAIL=1).
        // PROJECTL6_HANG_DUMP_CHECKPOINTS (default on; =0 asks them as before): with the device not lost the NV
        // checkpoints are not asked. They come back empty for work that is stuck but not lost (run 60: all queues
        // "no checkpoint data"; run 166a's dump #3 the same, 11 queues), and they were asked while the present thread
        // and the title's threads were submitting to those queues: run 166a ended in heap corruption (0xc0000374)
        // right after that report, before report_crumbs printed anything. Whether vkGetQueueCheckpointDataNV is the
        // culprit is not proven; this takes it out of the hang path. A lost device still reports them.
        static const bool skip_live = pl6_on("PROJECTL6_HANG_DUMP_CHECKPOINTS");
        if (pl6::gpu_checkpoints::on() && (!skip_live || device->context->is_device_lost()))
            pl6::gpu_checkpoints::report(fault_queues());
        else if (pl6::gpu_checkpoints::on())
            std::fprintf(out, "[rt] vulkan: NV checkpoints not asked: the device is not lost (PROJECTL6_HANG_DUMP_CHECKPOINTS=0 "
                         "asks them)\n");
        pl6::gpu_checkpoints::report_crumbs(out);
        pl6::gpu_checkpoints::report_trail();
    }
    std::fputs(pl6_dstorage_state(), out);
    memory_report(out, device);
    ram_report(out, device);
    std::fprintf(out, "[rt] ===== end of hang dump #%u =====\n", n);
    std::fflush(out);
}

// Startup idle dumps (default on; PROJECTL6_STARTUP_IDLE_DUMP=0 off, =<seconds> sets the idle time, default 3): after
// the first PresentX and before the first non-black present, a title that has not called ExecuteCommandLists for that
// long is waiting for something (runs 19 and 20: ~10 s with two calls, from 21 to 32 s). A hang dump then names what
// its threads wait in; at most 3, the idle time apart.
static std::atomic<std::uint64_t> g_startup_last_execute_ms{0};
static std::atomic<bool> g_startup_frame_lit{false};

static unsigned startup_idle_seconds() {
    static const unsigned seconds = [] {
        char v[16] = {};
        if (!pl6_env::GetA("PROJECTL6_STARTUP_IDLE_DUMP", v, sizeof v)) return 3u;
        return unsigned(std::strtoul(v, nullptr, 10));
    }();
    return seconds;
}

void note_execute_for_startup() {
    g_startup_last_execute_ms.store(pl6::startup::ms(), std::memory_order_relaxed);
}

void note_startup_frame_lit() { g_startup_frame_lit.store(true, std::memory_order_relaxed); }
bool startup_frame_lit_now() { return g_startup_frame_lit.load(std::memory_order_relaxed); }

// Started with the console device: F10 dumps now; PROJECTL6_HANG_DUMP=<seconds> every that many seconds (8 at most).
// PROJECTL6_DUMP_STACKS_EVERY_S=<s>: every thread's stack (hang_dump::threads) every that many seconds, in game runs
// and --precompile, to see where compiles that should run at once sit (a driver lock, a lock of ours, compiling).
void start_stack_sampler() {
    static std::once_flag once;
    std::call_once(once, [] {
        char v[16] = {};
        unsigned long every =
            pl6_env::GetA("PROJECTL6_DUMP_STACKS_EVERY_S", v, sizeof v) ? std::strtoul(v, nullptr, 10) : 0;
        if (!every)
            if (const char* e = pl6_env::getenv("PROJECTL6_DUMP_STACKS_EVERY_S")) every = std::strtoul(e, nullptr, 10);
        if (!every) return;
        std::fprintf(stderr, "[rt] stack sampler: every thread's stack every %lu s (PROJECTL6_DUMP_STACKS_EVERY_S), "
                     "stalls included\n", every);
        // A thread of its own that takes no lock of ours, so it keeps sampling whatever the queues, the presenter
        // or the hang dumps are stuck in.
        std::thread([every] {
            SetThreadDescription(GetCurrentThread(), L"pl6 stack sampler");
            for (unsigned n = 1;; ++n) {
                Sleep(DWORD(every * 1000));
                const std::uint64_t now = pl6::startup::ms();
                const std::uint64_t executed = g_startup_last_execute_ms.load(std::memory_order_relaxed);
                std::fprintf(stderr, "[rt] ===== stack sample #%u at %.1f s (submit-log clock %.0f ms; last "
                             "ExecuteCommandLists %.1f s before) =====\n", n, double(now) / 1000.0,
                             pl6::submit_log::now_ms(), executed && now >= executed ? double(now - executed) / 1000.0 : -1.0);
                hang_dump::threads(stderr);
                std::fprintf(stderr, "[rt] ===== end of stack sample #%u =====\n", n);
                std::fflush(stderr);
            }
        }).detach();
    });
}

void start_hang_dump_watch() {
    start_stack_sampler();
    static std::once_flag once;
    std::call_once(once, [] {
        char v[16] = {};
        const unsigned long period = pl6_env::GetA("PROJECTL6_HANG_DUMP", v, sizeof v) ? std::strtoul(v, nullptr, 10) : 0;
        std::thread([period] {
            bool was_down = false;
            unsigned periodic = 0, idle_dumps = 0, lit_dumps = 0;
            std::uint64_t last_idle_dump = 0, last_lit_dump = 0;
            ULONGLONG last = GetTickCount64();
            ULONGLONG last_vram = GetTickCount64();
            ULONGLONG last_lru = GetTickCount64();
            for (;;) {
                Sleep(100);
                if (GetTickCount64() - last_lru >= 500) {
                    last_lru = GetTickCount64();
                    if (DeviceState* d = DeviceState::console.load()) {
                        pipeline_lru_round(*d);
                        giant_lru_round(*d);
                    }
                }
                // Every 30 s: the device-local heaps and the VRAM breakdown (PROJECTL6_VRAM_LOG_S, 0 off).
                static const ULONGLONG vram_every = [] {
                    char t[16] = {};
                    return pl6_env::GetA("PROJECTL6_VRAM_LOG_S", t, sizeof t)
                               ? ULONGLONG(std::strtoul(t, nullptr, 10)) * 1000ull
                               : 30000ull;
                }();
                if (vram_every && GetTickCount64() - last_vram >= vram_every) {
                    last_vram = GetTickCount64();
                    if (DeviceState* d = DeviceState::console.load(); d && d->memory_properties2 && d->memory_budget) {
                        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
                            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
                        VkPhysicalDeviceMemoryProperties2 properties{
                            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &budget};
                        d->memory_properties2(d->info.physical, &properties);
                        std::fprintf(stderr, "[rt] vram at %.1f s: %s", double(pl6::startup::ms()) / 1000.0,
                                     pl6::driver_calls::vram_report(budget.heapUsage, budget.heapBudget).c_str());
                        unsigned held = 0, only = 0;
                        std::uint64_t pool_bytes = 0, held_bytes = 0, only_bytes = 0;
                        rt::d3d12_xs::placed_texture_census(held, only, pool_bytes, &held_bytes, &only_bytes);
                        std::fprintf(stderr, "[rt] vram: slot-133 texture registry holds %u textures (%.1f MiB title "
                                             "size), %u of them (%.1f MiB) only by the registry (the title released "
                                             "them); the slot-74 page pools hold %.1f MiB (64 KiB pages), against "
                                             "the 'slot-133 textures: sampled' line above\n", held,
                                     held_bytes / 1048576.0, only, only_bytes / 1048576.0, pool_bytes / 1048576.0);
                    }
                }
                static const ULONGLONG ram_every = [] {
                    char t[16] = {};
                    return pl6_env::GetA("PROJECTL6_RAM_LOG_S", t, sizeof t)
                               ? ULONGLONG(std::strtoul(t, nullptr, 10)) * 1000ull
                               : 60000ull;
                }();
                static ULONGLONG last_ram = GetTickCount64();
                if (ram_every && GetTickCount64() - last_ram >= ram_every) {
                    last_ram = GetTickCount64();
                    ram_report(stderr, DeviceState::console.load());
                }
                const bool down = (GetAsyncKeyState(VK_F10) & 0x8000) != 0;
                if (down && !was_down) write_hang_dump("F10");
                was_down = down;
                if (period && periodic < 8 && GetTickCount64() - last >= period * 1000ull) {
                    last = GetTickCount64();
                    ++periodic;
                    write_hang_dump("PROJECTL6_HANG_DUMP");
                }
                if (const unsigned idle = startup_idle_seconds(); idle && idle_dumps < 3 &&
                                                                 !g_startup_frame_lit.load(std::memory_order_relaxed)) {
                    const std::uint64_t now = pl6::startup::ms();
                    const std::uint64_t executed = g_startup_last_execute_ms.load(std::memory_order_relaxed);
                    const std::uint64_t since = std::max(executed, last_idle_dump);
                    if (executed && now < 180000 && now - since >= idle * 1000ull) {
                        ++idle_dumps;
                        last_idle_dump = now;
                        char why[96];
                        std::snprintf(why, sizeof why, "startup idle: no ExecuteCommandLists for %.1f s, at %.1f s",
                                      double(now - executed) / 1000.0, double(now) / 1000.0);
                        write_hang_dump(why);
                    }
                }
                // After the first lit frame: a title that has not called ExecuteCommandLists for 5 s is stuck
                // (runs 53b, 55: the warm-up's driver lock); 3 dumps 5 s apart, then one every 30 s up to 10 in all,
                // so a stall that lasts has its final state dumped too (run 77H: the last dump came long before the
                // stop). The count starts again once ExecuteCommandLists resumes. PROJECTL6_STARTUP_IDLE_DUMP=0 off.
                if (const std::uint64_t executed = g_startup_last_execute_ms.load(std::memory_order_relaxed);
                    executed && executed > last_lit_dump && lit_dumps) {
                    lit_dumps = 0;  // it ran again since the last dump: a new stall gets its own dumps
                }
                if (startup_idle_seconds() && lit_dumps < 10 && g_startup_frame_lit.load(std::memory_order_relaxed)) {
                    const std::uint64_t now = pl6::startup::ms();
                    const std::uint64_t executed = g_startup_last_execute_ms.load(std::memory_order_relaxed);
                    const std::uint64_t since = std::max(executed, last_lit_dump);
                    if (executed && now - since >= (lit_dumps < 3 ? 5000u : 30000u)) {
                        ++lit_dumps;
                        last_lit_dump = now;
                        char why[96];
                        std::snprintf(why, sizeof why, "idle: no ExecuteCommandLists for %.1f s, at %.1f s",
                                      double(now - executed) / 1000.0, double(now) / 1000.0);
                        write_hang_dump(why);
                    }
                }
            }
        }).detach();
    });
}

