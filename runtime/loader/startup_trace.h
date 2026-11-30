// Opt-in startup trace: projectl6rt --trace FILE.
//
// One JSON object per line, flushed per event so the file survives a crash. Off by default; every entry point is a
// single relaxed load when it is off. Events:
//   {"seq":1,"t":0.000,"kind":"trace_open"}
//   {"seq":2,"t":0.001,"kind":"tls_index0","owner":"projectl6rt.exe","moved_to":4}   (first executable mapped, once)
//   {"seq":3,"t":0.001,"kind":"map","module":"a.dll","base":"0x...","size":"0x2000","relocated":false}
//   {"seq":4,"t":0.002,"kind":"tls_callback","module":"a.dll","at":"a.dll+0x1200","reason":1}
//   {"seq":5,"t":0.002,"kind":"dllmain","module":"a.dll","result":1}
//   {"seq":6,"t":0.010,"kind":"unimplemented_call","import":"x.dll!Foo","caller":"a.dll+0x3f10"}   (first call only)
//   {"seq":7,"t":0.011,"kind":"debug_string","text":"..."}
//   {"seq":8,"t":0.020,"kind":"exception","code":"0xc0000005","at":"a.dll+0x4a00","access":"read","address":"0x0",
//        "stack":["a.dll+0x4a00","a.dll+0x2210"]}
//   {"seq":9,"t":0.030,"kind":"exit","code":0}
//
// The exception handler is vectored, logs and returns EXCEPTION_CONTINUE_SEARCH: it never changes what the process
// does (except PROJECTL6_SKIP_INT3, below).
// OutputDebugStringA/W raise DBG_PRINTEXCEPTION_C / DBG_PRINTEXCEPTION_WIDE_C when no debugger is attached, so the
// same handler records their text without a shim.
//
// The file can quote whatever the game prints: it stays on the player's machine (AGENTS.md, "No game data").
#pragma once

#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <windows.h>
#include <tlhelp32.h>
#include "../diag/page_trace.h"
#include <set>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include "shims.h"

namespace rt::startup_trace {

namespace detail {
inline std::atomic<bool> on{false};
// Intentionally immortal: vectored exception handlers or late teardown paths can still run after normal statics would
// have been destroyed.
inline std::mutex& mutex() {
    static auto* m = new std::mutex;
    return *m;
}
inline FILE* file = nullptr;
inline unsigned long long seq = 0;
inline std::chrono::steady_clock::time_point start;
inline void* veh = nullptr;
inline thread_local bool in_handler = false;
// With nothing to handle it, OutputDebugStringW's DBG_PRINTEXCEPTION_WIDE_C falls back to OutputDebugStringA on its
// own ANSI copy (ExceptionInformation[3]), a second, lossy exception for the same text. Every debug string on the
// thread resets this, so only the exception right after the wide one, with that same pointer, is skipped.
inline thread_local ULONG_PTR wide_fallback = 0;

inline void append_escaped(std::string& out, const char* s, size_t n) {
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out += hex[c >> 4];
                    out += hex[c & 15];
                } else {
                    out += static_cast<char>(c);  // UTF-8 passes through
                }
        }
    }
}
}  // namespace detail

inline bool enabled() noexcept { return detail::on.load(std::memory_order_acquire); }

// A JSON string literal, quotes included.
inline std::string quote(const std::string& s) {
    std::string out = "\"";
    detail::append_escaped(out, s.data(), s.size());
    out += '"';
    return out;
}

inline std::string hex(uint64_t v) {
    char b[24];
    std::snprintf(b, sizeof b, "0x%llx", static_cast<unsigned long long>(v));
    return b;
}

// "module+0xRVA" for a mapped image or a host module, else the bare address.
inline std::string where(uint64_t address) { return shims::module_offset(address); }

// `fields` is the rest of the object, already JSON: `"module":"a.dll","result":1`. Empty is allowed.
inline void event(const char* kind, const std::string& fields = {}) {
    if (!enabled()) return;
    const std::lock_guard lock(detail::mutex());
    if (!detail::file) return;
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - detail::start).count();
    std::fprintf(detail::file, "{\"seq\":%llu,\"t\":%.6f,\"kind\":\"%s\"%s%s}\n", ++detail::seq, t, kind,
                 fields.empty() ? "" : ",", fields.c_str());
    std::fflush(detail::file);
}

namespace detail {
constexpr DWORD kDbgPrint = 0x40010006;      // DBG_PRINTEXCEPTION_C
constexpr DWORD kDbgPrintWide = 0x4001000A;  // DBG_PRINTEXCEPTION_WIDE_C
constexpr DWORD kCppException = 0xE06D7363;  // MSVC throw: logged with its address, never its payload
inline int kMaxFrames = 16;

inline std::string stack_from(const CONTEXT& start_context) {
    CONTEXT c = start_context;
    std::string out = "[";
    for (int i = 0; i < kMaxFrames && c.Rip; ++i) {
        if (i) out += ',';
        out += quote(where(c.Rip));
        DWORD64 image_base = 0;
        PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry(c.Rip, &image_base, nullptr);
        if (!fn) {  // a leaf function: the return address is at [rsp]
            if (!c.Rsp || IsBadReadPtr(reinterpret_cast<void*>(c.Rsp), 8)) break;
            c.Rip = *reinterpret_cast<DWORD64*>(c.Rsp);
            c.Rsp += 8;
            continue;
        }
        void* handler_data = nullptr;
        DWORD64 frame = 0;
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, c.Rip, fn, &c, &handler_data, &frame, nullptr);
    }
    return out + "]";
}

inline std::string utf8_from_wide(const wchar_t* w, int len) {
    const int bytes = len > 0 ? WideCharToMultiByte(CP_UTF8, 0, w, len, nullptr, 0, nullptr, nullptr) : 0;
    std::string s(bytes > 0 ? bytes : 0, '\0');
    if (bytes > 0) WideCharToMultiByte(CP_UTF8, 0, w, len, s.data(), bytes, nullptr, nullptr);
    return s;
}

// OutputDebugStringA text is in the ANSI code page, not UTF-8: convert it, or a byte such as 0xE9 would land in the
// file as is and break the JSON lines for a strict UTF-8 reader.
inline std::string utf8_from_ansi(const char* a, int len) {
    const int chars = len > 0 ? MultiByteToWideChar(CP_ACP, 0, a, len, nullptr, 0) : 0;
    if (chars <= 0) return {};
    std::wstring w(static_cast<size_t>(chars), L'\0');
    MultiByteToWideChar(CP_ACP, 0, a, len, w.data(), chars);
    return utf8_from_wide(w.data(), chars);
}

inline std::string debug_text(const EXCEPTION_RECORD& r) {
    // Parameters: [0] length in characters including the terminator, [1] the string.
    if (r.NumberParameters < 2 || !r.ExceptionInformation[1]) return {};
    const size_t n = static_cast<size_t>(r.ExceptionInformation[0]);
    if (r.ExceptionCode == kDbgPrintWide) {
        const auto* w = reinterpret_cast<const wchar_t*>(r.ExceptionInformation[1]);
        return utf8_from_wide(w, static_cast<int>(n ? n - 1 : wcslen(w)));
    }
    const auto* a = reinterpret_cast<const char*>(r.ExceptionInformation[1]);
    return utf8_from_ansi(a, static_cast<int>(n ? n - 1 : strlen(a)));
}

// One "thread" event per other thread of this process: its id and stack, read while it is suspended.
inline void log_all_threads() {
    const DWORD self = GetCurrentThreadId();
    const DWORD pid = GetCurrentProcessId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    THREADENTRY32 entry{};
    entry.dwSize = sizeof(entry);
    for (BOOL more = Thread32First(snap, &entry); more; more = Thread32Next(snap, &entry)) {
        if (entry.th32OwnerProcessID != pid || entry.th32ThreadID == self) continue;
        HANDLE t = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE,
                              entry.th32ThreadID);
        if (!t) continue;
        if (SuspendThread(t) != static_cast<DWORD>(-1)) {
            CONTEXT c{};
            c.ContextFlags = CONTEXT_FULL;
            std::string stack = GetThreadContext(t, &c) ? stack_from(c) : std::string("[]");
            ResumeThread(t);
            event("thread", "\"id\":" + std::to_string(entry.th32ThreadID) + ",\"stack\":" + stack);
        }
        CloseHandle(t);
    }
    CloseHandle(snap);
}

inline std::uint64_t safe_word(std::uint64_t a);
inline std::string hex_bytes(std::uint64_t a, std::size_t n);
inline std::atomic<std::uint64_t> first_staging{0};
// Set by the xmem shim: every address the physical page mapped at `va` is mapped at (itself included).
inline std::vector<std::uint64_t> (*alias_query)(std::uint64_t va) = nullptr;  // the first shader-database shader's staging copy (PROJECTL6_WATCH_BINK=1)
inline std::string region_of(std::uint64_t a) {
    MEMORY_BASIC_INFORMATION m{};
    if (!VirtualQuery(reinterpret_cast<const void*>(a), &m, sizeof m)) return "?";
    return hex(reinterpret_cast<std::uint64_t>(m.AllocationBase)) + "/" + hex(reinterpret_cast<std::uint64_t>(m.BaseAddress)) +
           "+" + hex(m.RegionSize) + " state " + hex(m.State) + " type " + hex(m.Type) + " prot " + hex(m.Protect);
}
inline void log_exception(const EXCEPTION_POINTERS& info) {
    const EXCEPTION_RECORD& r = *info.ExceptionRecord;
    try {
        if (r.ExceptionCode == kDbgPrint || r.ExceptionCode == kDbgPrintWide) {
            const ULONG_PTR fallback = wide_fallback;
            const bool wide = r.ExceptionCode == kDbgPrintWide;
            wide_fallback = wide && r.NumberParameters >= 4 ? r.ExceptionInformation[3] : 0;
            if (!wide && fallback && r.NumberParameters >= 2 && r.ExceptionInformation[1] == fallback) return;
            std::string text = debug_text(r);
            while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
            event("debug_string", "\"text\":" + quote(text));
        } else {
            std::string f = "\"code\":" + quote(hex(r.ExceptionCode)) +
                            ",\"at\":" + quote(where(reinterpret_cast<uint64_t>(r.ExceptionAddress)));
            if (r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r.NumberParameters >= 2) {
                const auto op = r.ExceptionInformation[0];
                f += ",\"access\":" + quote(op == 0 ? "read" : op == 1 ? "write" : "execute") +
                     ",\"address\":" + quote(hex(r.ExceptionInformation[1]));
                // A call through a null or bad pointer leaves no frame to unwind from; the return address is the
                // word at RSP, which names the call site.
                if (op == 8 && info.ContextRecord) {
                    uint64_t ret = 0;
                    SIZE_T got = 0;
                    if (ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(info.ContextRecord->Rsp),
                                          &ret, sizeof(ret), &got) && got == sizeof(ret)) {
                        f += ",\"return_to\":" + quote(where(ret));
                    }
                }
            }
            if (r.ExceptionCode == kCppException) f += ",\"cpp\":true";
            if (info.ContextRecord) {
                const CONTEXT& c = *info.ContextRecord;
                f += ",\"regs\":" + quote("rax=" + hex(c.Rax) + " rbx=" + hex(c.Rbx) + " rcx=" + hex(c.Rcx) +
                                          " rdx=" + hex(c.Rdx) + " rsi=" + hex(c.Rsi) + " rdi=" + hex(c.Rdi) +
                                          " r8=" + hex(c.R8) + " r9=" + hex(c.R9) + " r14=" + hex(c.R14) +
                                          " r15=" + hex(c.R15) + " rsp=" + hex(c.Rsp));
            }
            if (info.ContextRecord) f += ",\"stack\":" + stack_from(*info.ContextRecord);
            if (info.ContextRecord && r.ExceptionCode == 0xC0000005) {
                // The 0x100 bytes from RSI - 0x40 (the object a corrupted vtable came from, at RVA 0x13360a3).
                std::uint64_t words[40] = {};
                SIZE_T got = 0;
                if (ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(info.ContextRecord->Rsi - 0x40),
                                      words, sizeof words, &got)) {
                    std::string s;
                    for (std::size_t k = 0; k < got / 8; ++k) s += (k ? " " : "") + hex(words[k]);
                    f += ",\"at_rsi_minus_0x40\":" + quote(s);
                }
            }
            event("exception", f);
            // Diagnostic (build A): the handle wait at RVA 0x4fb0aec calls through the object of the type table at
            // RVA 0x68929d0. Dump the type-0 record (RVA 0x75e0e98: device, flag, the fence at +0x10) and RCX.
            if (info.ContextRecord && where(reinterpret_cast<std::uint64_t>(r.ExceptionAddress)).find("+0x4fb0aec") !=
                                          std::string::npos) {
                const auto image = reinterpret_cast<std::uint64_t>(r.ExceptionAddress) - 0x4fb0aec;
                auto dump = [&](const char* name, std::uint64_t address, int words) {
                    std::string s;
                    for (int k = 0; k < words; ++k) {
                        std::uint64_t w = 0;
                        SIZE_T got = 0;
                        if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(address + 8 * k), &w,
                                               8, &got) || got != 8)
                            break;
                        if (!s.empty()) s += " ";
                        s += hex(w);
                    }
                    event("dump", "\"name\":" + quote(name) + ",\"at\":" + quote(hex(address)) + ",\"words\":" +
                                      quote(s));
                };
                dump("type_table", image + 0x68929d0, 12);
                dump("record0", image + 0x75e0e98, 8);
                dump("rcx", info.ContextRecord->Rcx, 8);
                dump("r15", info.ContextRecord->R15, 6);
            }
            // Diagnostic (build A): the main-thread draw path at RVA 0xbff9a writes through [rdi+0x18] (a cursor
            // checked against [rdi+0x28], else a call through [[rdi]+0x68]). What rdi is: its vtable and first words.
            if (info.ContextRecord && where(reinterpret_cast<std::uint64_t>(r.ExceptionAddress)).find("+0xbff9a") !=
                                          std::string::npos) {
                const std::uint64_t obj = info.ContextRecord->Rdi;
                std::string s = "rdi=" + hex(obj) + " vtable=" + where(safe_word(obj)) + " words=";
                for (int i = 0; i < 12; ++i) s += hex(safe_word(obj + 8 * i)) + " ";
                const std::uint64_t vt = safe_word(obj);
                s += " slot13=" + where(safe_word(vt + 0x68)) + " slot0=" + where(safe_word(vt));
                event("dump", "\"name\":\"draw_cursor\",\"words\":" + quote(s));
            }
            // Diagnostic (build A): the lookup at RVA 0xb5a5f8 reads a null program table. One caller (RVA
            // 0x5e50fb6) takes it from the manager at RVA 0x9dd6ef0: [mgr+0xc78][bextr([mgr+0xc68][i])].
            if (info.ContextRecord && where(reinterpret_cast<std::uint64_t>(r.ExceptionAddress)).find("+0xb5a5f8") !=
                                          std::string::npos) {
                static std::atomic<int> dumps{0};
                if (const int dump_no = dumps.fetch_add(1); dump_no < 4) {
                    if (dump_no == 0) log_all_threads();
                    const auto image = reinterpret_cast<std::uint64_t>(r.ExceptionAddress) - 0xb5a5f8;
                    auto word = [](std::uint64_t a) {
                        std::uint64_t w = 0;
                        SIZE_T got = 0;
                        return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(a), &w, 8, &got) &&
                                       got == 8
                                   ? w
                                   : ~0ull;
                    };
                    const std::uint64_t mgr = word(image + 0x9dd6ef0);
                    std::string s = "mgr=" + hex(mgr);
                    if (mgr && mgr != ~0ull) {
                        const std::uint64_t map = word(mgr + 0xc68), table = word(mgr + 0xc78);
                        s += " map=" + hex(map) + " table=" + hex(table) + " c70=" + hex(word(mgr + 0xc70)) +
                             " c80=" + hex(word(mgr + 0xc80));
                        unsigned nonnull = 0, total = 0;
                        for (unsigned i = 0; table && table != ~0ull && i < 4096; ++i) {
                            const std::uint64_t v = word(table + 8 * i);
                            if (v == ~0ull) break;
                            ++total;
                            nonnull += v != 0;
                        }
                        s += " entries_read=" + std::to_string(total) + " nonnull=" + std::to_string(nonnull);
                        // The caller at RVA 0x5e50f9b: index byte at RVA 0x6d30fe8, map word, bits 15..23.
                        std::uint8_t g = 0;
                        SIZE_T got = 0;
                        ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(image + 0x6d30fe8), &g, 1,
                                          &got);
                        const std::uint64_t mw = word(map + 4 * g) & 0xffffffffu;
                        const unsigned idx = static_cast<unsigned>((mw >> 15) & 0x1ff);
                        s += " g=" + std::to_string(g) + " mapword=" + hex(mw) + " idx=" + std::to_string(idx) +
                             " entry=" + hex(word(table + 8 * idx)) + " null_at=";
                        unsigned listed = 0;
                        for (unsigned i = 0; i < total && listed < 60; ++i)
                            if (!word(table + 8 * i)) {
                                s += std::to_string(i) + ",";
                                ++listed;
                            }
                        // The first entries: the value, the word it points at (as an image RVA when inside the image)
                        // and the next three words of the object.
                        s += " entries=";
                        for (unsigned i = 0; i < 24 && i < total; ++i) {
                            const std::uint64_t v = word(table + 8 * i);
                            s += "[" + std::to_string(i) + "]" + hex(v);
                            if (v) {
                                for (int k = 0; k < 4; ++k) {
                                    const std::uint64_t w = word(v + 8 * k);
                                    s += (k ? "," : ":") + (w - image < 0x10000000 ? "rva" + hex(w - image) : hex(w));
                                }
                            }
                            s += " ";
                        }
                    }
                    event("dump", "\"name\":\"program_manager\",\"words\":" + quote(s));
                    if (dump_no == 0 && mgr && mgr != ~0ull) {
                        // The effect's stage arrays (+0xc38..+0xc58, read by the program build at RVA 0x247c7b2):
                        // each shader object holds its bytecode pointer at +8 and its size at +0x20 (RVA 0x86f90f).
                        std::string sh;
                        for (int stage = 0; stage < 5; ++stage) {
                            const std::uint64_t arr = word(mgr + 0xc38 + 8 * stage);
                            for (int j = 0; arr && arr != ~0ull && j < 32; ++j) {
                                const std::uint64_t so = word(arr + 8 * j);
                                if (!so || so == ~0ull) break;
                                sh += "{\"stage\":" + std::to_string(stage) + ",\"obj\":" + quote(hex(so)) +
                                      ",\"code\":" + quote(hex(word(so + 8))) + ",\"code2\":" +
                                      quote(hex(word(so + 0x10))) + ",\"size\":" +
                                      quote(hex(word(so + 0x20) & 0xffffffffu)) + "},";
                            }
                        }
                        if (!sh.empty()) sh.pop_back();
                        event("effect_shaders", "\"list\":[" + sh + "]");
                        {  // The shader database stream's handle object (a static in the image, build A RVA 0x78f6a50).
                            std::string hw;
                            for (int i = 0; i < 24; ++i) hw += hex(word(image + 0x78f6a50 + 8 * i)) + " ";
                            event("shaderdb_handle", "\"words\":" + quote(hw));
                        }
                        if (const std::uint64_t p = first_staging.load()) {  // what else lives over the staging copy
                            std::string hits;
                            static std::uint8_t chunk[0x10000];
                            for (std::uint64_t base = (p - 0x400000) & ~0xffffull; base < p + 0x400000; base += sizeof chunk) {
                                SIZE_T got = 0;
                                if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(base), chunk,
                                                       sizeof chunk, &got))
                                    continue;
                                for (SIZE_T i = 0; i + 8 <= got; i += 4)
                                    if (std::memcmp(chunk + i, "SGD5Ö>û>", 8) == 0)
                                        hits += quote(hex(base + i) + " " + region_of(base + i)) + ",";
                            }
                            if (!hits.empty()) hits.pop_back();
                            std::string al;
                            if (alias_query)
                                for (const std::uint64_t x : alias_query(p & ~0xffffull)) al += quote(hex(x) + " " + region_of(x)) + ",";
                            if (!al.empty()) al.pop_back();
                            event("staging_views", "\"views\":[" + al + "]");
                            event("staging_overlap", "\"staging\":" + quote(hex(p) + " " + region_of(p)) +
                                                         ",\"head\":" + quote(hex_bytes(p, 16)) + ",\"shaderdb_at\":[" + hits + "]");
                        }
                    }
                }
            }
            // A write to address 0 is how the title's watchdog stops the process when a thread stops making progress
            // (RVA 0x2215c35). The faulting thread's stack names only the watchdog, so log every other thread's.
            if (r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r.NumberParameters >= 2 &&
                r.ExceptionInformation[0] == 1 && r.ExceptionInformation[1] == 0) {
                log_all_threads();
                // The retail watchdog (build A: the store at RVA 0x2215c35) scans 64 records of 0x48 bytes at RVA
                // 0x6844a20: a word, a count at +4 and up to 8 QPC start times at +8. Log the busy ones.
                const auto at = reinterpret_cast<std::uint64_t>(r.ExceptionAddress);
                if (where(at).find("+0x2215c35") != std::string::npos) {
                    const auto* table = reinterpret_cast<const std::uint8_t*>(at - 0x2215c35 + 0x6844a20);
                    LARGE_INTEGER now{}, freq{};
                    QueryPerformanceCounter(&now);
                    QueryPerformanceFrequency(&freq);
                    for (int i = 0; i < 64; ++i) {
                        std::uint8_t rec[0x48];
                        SIZE_T got = 0;
                        if (!ReadProcessMemory(GetCurrentProcess(), table + i * 0x48, rec, sizeof(rec), &got) ||
                            got != sizeof(rec))
                            break;
                        std::uint32_t word = 0, count = 0;
                        std::memcpy(&word, rec, 4);
                        std::memcpy(&count, rec + 4, 4);
                        if (!count) continue;
                        std::string ages;
                        for (std::uint32_t k = 0; k < count && k < 8; ++k) {
                            std::int64_t ts = 0;
                            std::memcpy(&ts, rec + 8 + k * 8, 8);
                            if (!ages.empty()) ages += ",";
                            ages += ts ? std::to_string((now.QuadPart - ts) * 1000 / freq.QuadPart) : "0";
                        }
                        event("watchdog", "\"record\":" + std::to_string(i) + ",\"word\":" + quote(hex(word)) +
                                              ",\"count\":" + std::to_string(count) + ",\"age_ms\":[" + ages + "]");
                    }
                }
            }
        }
    } catch (...) {
        // Out of memory while formatting: drop the event rather than disturb the process.
    }
}

// PROJECTL6_SKIP_INT3 (diagnostic, with --trace): an int3 in guest code is logged once per address and stepped over,
// so a boot can be followed past the title's soft asserts (an int3 followed by code that carries on). Off by default:
// a console title never reaches one in a correct run, so each skipped address is a finding, not a fix.
inline bool skip_int3(EXCEPTION_POINTERS* info) {
    static const bool skip = pl6_env::GetW(L"PROJECTL6_SKIP_INT3", nullptr, 0) != 0;
    if (!skip || info->ExceptionRecord->ExceptionCode != EXCEPTION_BREAKPOINT || !info->ContextRecord) return false;
    const auto* at = static_cast<const unsigned char*>(info->ExceptionRecord->ExceptionAddress);
    if (!at || *at != 0xCC || info->ContextRecord->Rip != reinterpret_cast<DWORD64>(at)) return false;
    static std::mutex m;
    static std::set<const void*> seen;
    bool first = false;
    {
        const std::lock_guard lock(m);
        first = seen.insert(at).second;
    }
    if (first) event("int3_skipped", "\"at\":" + quote(where(reinterpret_cast<uint64_t>(at))));
    rt::page_trace::note(rt::page_trace::int3, reinterpret_cast<std::uint64_t>(at), info->ContextRecord->Rdi,
                         info->ContextRecord->R13, info->ContextRecord->R14);
    {
        // The registers and the image return addresses on the stack: for the first 24 hits, and then
        // (PROJECTL6_INT3_CHAINS, default on; =0 the first 24 only) once for each distinct chain of the int3's address and
        // its first 8 image words on the stack (up to 256 chains), so an assert met on a new path is seen.
        const CONTEXT& c = *info->ContextRecord;
        std::uint32_t offsets[16];
        std::uint64_t words[16];
        int shown = 0;
        std::uint64_t chain = 0xcbf29ce484222325ull ^ reinterpret_cast<std::uint64_t>(at);
        for (int k = 0; k < 512 && shown < 16; ++k) {
            std::uint64_t w = 0;
            SIZE_T got = 0;
            if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(c.Rsp + 8 * k), &w, 8, &got))
                break;
            if (w > 0x140001000ull && w < 0x14c000000ull) {
                offsets[shown] = std::uint32_t(8 * k);
                words[shown] = w - 0x140000000ull;
                if (shown < 8) chain = (chain ^ words[shown]) * 0x100000001b3ull;
                ++shown;
            }
        }
        static std::mutex chains_mutex;
        static std::set<std::uint64_t> chains;
        static std::atomic<int> dumps{0};
        bool new_chain = false;
        std::size_t distinct = 0;
        {
            const std::lock_guard lock(chains_mutex);
            static const bool per_chain = [] {
                wchar_t v[4] = {};
                return !(pl6_env::GetW(L"PROJECTL6_INT3_CHAINS", v, 4) && v[0] == L'0');
            }();
            if (per_chain && chains.size() < 256) new_chain = chains.insert(chain).second;
            distinct = chains.size();
        }
        if (dumps.fetch_add(1) < 24 || new_chain) {
            std::fprintf(stderr,
                         "[rt] int3 at %s: rax %llx rbx %llx rcx %llx rdx %llx rsi %llx rdi %llx rbp %llx r8 %llx r9 %llx "
                         "r12 %llx r13 %llx r14 %llx r15 %llx (chain %016llx%s, %zu distinct so far)\n[rt]   stack:",
                         where(reinterpret_cast<uint64_t>(at)).c_str(), c.Rax, c.Rbx, c.Rcx, c.Rdx, c.Rsi, c.Rdi, c.Rbp,
                         c.R8, c.R9, c.R12, c.R13, c.R14, c.R15, static_cast<unsigned long long>(chain),
                         new_chain ? ", new" : "", distinct);
            for (int k = 0; k < shown; ++k)
                std::fprintf(stderr, " +%x:%llx", offsets[k], static_cast<unsigned long long>(words[k]));
            std::fprintf(stderr, "\n");
        }
    }
    info->ContextRecord->Rip += 1;
    return true;
}

// Diagnostic (build A, PROJECTL6_WATCH_BINK=1): hardware write watchpoints on entries 0 and 1 of the movie effect's
// table, [[image+0x9dd6ef0]+0xc78], armed on every thread as soon as the effect pointer is set (re-armed for a while so
// new threads get them too). Each hit logs the writing instruction, its stack and the value.
inline std::atomic<std::uint64_t> watch_addr[2] = {};
inline constexpr std::uint64_t kImage = 0x140000000ull;
inline std::uint64_t safe_word(std::uint64_t a) {
    std::uint64_t w = 0;
    SIZE_T got = 0;
    return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(a), &w, 8, &got) && got == 8 ? w : 0;
}
inline void arm_watch_all_threads() {
    const DWORD self = GetCurrentThreadId(), pid = GetCurrentProcessId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    THREADENTRY32 entry{};
    entry.dwSize = sizeof(entry);
    for (BOOL more = Thread32First(snap, &entry); more; more = Thread32Next(snap, &entry)) {
        if (entry.th32OwnerProcessID != pid || entry.th32ThreadID == self) continue;
        HANDLE t = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT, FALSE,
                              entry.th32ThreadID);
        if (!t) continue;
        if (SuspendThread(t) != static_cast<DWORD>(-1)) {
            CONTEXT c{};
            c.ContextFlags = CONTEXT_DEBUG_REGISTERS;
            if (GetThreadContext(t, &c)) {
                c.Dr0 = kImage + 0x2476f91;  // root signature from the program blob (0xfa09f0): RDX = blob
                c.Dr7 = 1;  // L0: execute
                SetThreadContext(t, &c);
            }
            ResumeThread(t);
        }
        CloseHandle(t);
    }
    CloseHandle(snap);
}
// The effect loader (build A RVA 0x247b530) allocates the effect at 0x247b590; at 0x247b595 RAX holds it. An
// execution breakpoint there (DR0, every thread, re-armed for new threads) arms write watches on that thread for
// the program table's entries 0 and 1 (effect+0xfd8, +0xfe0) and the table pointer (effect+0xc78).
// The effect lookup by name (build A RVA 0x1adcc20): DR0 at its entry (RCX = name), DR1 at the end of its load
// path (0x1adcd62, RSI = the loaded effect), DR2 at its found path (0x1adcd7f, RSI = base + stored offset). All
// three are execution breakpoints, re-armed on every thread every 20 ms.
// The program read path decompresses an e7dc record (RVA 0x86f9df: [src] == 0xdce7, size [src+8]) with RVA
// 0x51189f0 and stores the result at RVA 0x86fa23 (mov [rdi], rbx). An int3 there (no debug registers: suspending
// every thread to arm them trips the title's watchdog) logs the source record and the decompressed bytes, then
// performs the replaced instruction.
// int3 probes (no debug registers: suspending every thread to arm them trips the title's watchdog). Each replaces
// one instruction, logs, and performs it.
//   RVA 0x247cfec  mov [rsp+0x40], rax   effect program reader 1: RSI = in-memory base or 0, RAX = stream Tell
//   RVA 0x247d757  mov r15, rax          effect program reader 2: RDI = in-memory base or 0, RAX = stream Tell
//   RVA 0x86fa23   mov [rdi], rbx        program bytes after e7dc decompression: R15 = source, RBX = result
// Each program reader of the effect loader (build A) points a program's bytecode at base + Tell when the effect's
// bytes are already in memory: `lea dst, [base + tell]`. Each probe replaces that lea, logs, and performs it.
enum Reg : std::uint8_t { RAX, RSI, RDI, R13, R14, R15 };
struct Probe {
    std::uint64_t rva;
    std::uint8_t bytes[4];
    Reg dst, base, tell;
};
inline constexpr Probe kProbes[] = {
    // Shader object constructor (RVA 0x762ff0): mov [rsi], rdi with RDI = the new object.
    {0x76301d, {0x48, 0x89, 0x3e, 0x48}, RAX, RAX, RAX},
    // Stream seek outside the buffer (RVA 0x1fb2010): mov rcx, [rdi] with RDI = stream, RSI = target.
    {0x1fb2058, {0x48, 0x8b, 0x0f, 0x48}, RAX, RAX, RAX},
};
inline constexpr int kProbeCount = sizeof(kProbes) / sizeof(kProbes[0]);
inline DWORD64& reg(CONTEXT& c, Reg r) {
    switch (r) {
        case RAX: return c.Rax;
        case RSI: return c.Rsi;
        case RDI: return c.Rdi;
        case R13: return c.R13;
        case R14: return c.R14;
        default: return c.R15;
    }
}
inline void bink_watch_thread() {
    bool armed[kProbeCount] = {};
    for (int i = 0; i < 60000; ++i) {
        bool all = true;
        for (int k = 0; k < kProbeCount; ++k) {
            if (armed[k]) continue;
            auto* at = reinterpret_cast<std::uint8_t*>(kImage + kProbes[k].rva);
            std::uint8_t cur[4] = {};
            SIZE_T got = 0;
            if (ReadProcessMemory(GetCurrentProcess(), at, cur, 4, &got) && got == 4 &&
                std::memcmp(cur, kProbes[k].bytes, 4) == 0) {
                DWORD old = 0;
                if (VirtualProtect(at, 1, PAGE_EXECUTE_READWRITE, &old)) {
                    *at = 0xcc;
                    VirtualProtect(at, 1, old, &old);
                    FlushInstructionCache(GetCurrentProcess(), at, 1);
                    armed[k] = true;
                }
            }
            all = all && armed[k];
        }
        if (all) {
            event("probe_armed", "\"count\":" + std::to_string(kProbeCount));
            return;
        }
        Sleep(1);
    }
}
inline std::string hex_bytes(std::uint64_t a, std::size_t n) {
    std::uint8_t b[64] = {};
    SIZE_T got = 0;
    ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(a), b, n, &got);
    std::string s;
    for (std::size_t i = 0; i < got; ++i) {
        s += "0123456789abcdef"[b[i] >> 4];
        s += "0123456789abcdef"[b[i] & 15];
    }
    return s;
}
inline std::atomic<std::uint64_t> guarded_page{0};  // the first staging page, read-only between writes
inline std::atomic<std::uint64_t> guarded[8] = {};      // it and every other address its physical page is mapped at
inline thread_local bool reguard = false;
inline void guard_page(DWORD prot) {
    DWORD old = 0;
    for (auto& g : guarded)
        if (const std::uint64_t v = g.load()) VirtualProtect(reinterpret_cast<void*>(v), 0x10000, prot, &old);
}
inline bool watch_hit(EXCEPTION_POINTERS* info) {
    if (!info->ContextRecord) return false;
    CONTEXT& c = *info->ContextRecord;
    const EXCEPTION_RECORD& er = *info->ExceptionRecord;
    if (er.ExceptionCode == EXCEPTION_ACCESS_VIOLATION && er.NumberParameters >= 2 && er.ExceptionInformation[0] == 1) {
        const std::uint64_t a = er.ExceptionInformation[1];
        std::uint64_t g = 0;
        for (auto& x : guarded)
            if (const std::uint64_t v = x.load(); v && a >= v && a < v + 0x10000) g = v;
        if (g) {
            static std::atomic<int> n{0};
            const std::string st = stack_from(c);
            if (st.find("+0x247f67a") == std::string::npos && st.find("+0x247f77a") == std::string::npos &&
                n.fetch_add(1) < 600)  // not the shader database reader's own copies
                event("staging_write", "\"at\":" + quote(where(c.Rip)) + ",\"offset\":" + quote(hex(a - g)) +
                                           ",\"thread\":" + std::to_string(GetCurrentThreadId()) + ",\"head\":" +
                                           quote(hex_bytes(g, 16)) + ",\"stack\":" + st);
            guard_page(PAGE_READWRITE);
            reguard = true;
            c.EFlags |= 0x100;
            return true;
        }
    }
    if (er.ExceptionCode == EXCEPTION_SINGLE_STEP && reguard) {
        reguard = false;
        guard_page(PAGE_READONLY);
        return true;
    }
    if (info->ExceptionRecord->ExceptionCode == EXCEPTION_SINGLE_STEP) {
        if (!(c.Dr6 & 1)) return false;
        // A write to the newest shader object's bytecode pointer (+8), watched on the thread that built it.
        static std::atomic<int> n{0};
        if (n.fetch_add(1) < 3000)
            event("code_write", "\"at\":" + quote(where(c.Rip)) + ",\"obj\":" + quote(hex(c.Dr0 - 8)) + ",\"value\":" +
                                    quote(hex(safe_word(c.Dr0))) + ",\"offset\":" + quote(hex(safe_word(c.Dr0 + 0x38))) +
                                    ",\"thread\":" + std::to_string(GetCurrentThreadId()) + ",\"stack\":" + stack_from(c));
        if (const std::uint64_t v = safe_word(c.Dr0); v > 0x10000 && (v < kImage || v >= kImage + 0x10000000)) {
            std::uint64_t z = 0;
            if (first_staging.compare_exchange_strong(z, v)) {
                guarded_page = v & ~0xffffull;
                guarded[0] = v & ~0xffffull;
                std::string al;
                if (alias_query) {
                    int k = 1;
                    for (const std::uint64_t x : alias_query(v & ~0xffffull)) {
                        al += quote(hex(x)) + ",";
                        if (x != (v & ~0xffffull) && k < 8) guarded[k++] = x;
                    }
                }
                if (!al.empty()) al.pop_back();
                event("staging_aliases", "\"page\":" + quote(hex(v & ~0xffffull)) + ",\"views\":[" + al + "]");
                guard_page(PAGE_READONLY);
            }
        }
        c.Dr6 = 0;
        return true;
    }
    if (info->ExceptionRecord->ExceptionCode != EXCEPTION_BREAKPOINT) return false;
    const auto at = reinterpret_cast<std::uint64_t>(info->ExceptionRecord->ExceptionAddress);
    if (at == kImage + 0x1fb2058) {
        static std::atomic<int> n{0};
        const std::uint64_t dev = safe_word(c.Rdi), vt = safe_word(dev);
        if (n.fetch_add(1) < 400)
            event("stream_seek", "\"stream\":" + quote(hex(c.Rdi)) + ",\"device\":" + quote(hex(dev)) + ",\"vtable\":" +
                                     quote(where(vt)) + ",\"seek\":" + quote(where(safe_word(vt + 0x80))) + ",\"read\":" +
                                     quote(where(safe_word(vt + 0x50))) + ",\"handle\":" + quote(hex(safe_word(c.Rdi + 8))) +
                                     ",\"target\":" + quote(hex(c.Rsi)));
        c.Rcx = dev;
        c.Rip = at + 3;
        return true;
    }
    if (at == kImage + 0x76301d) {
        *reinterpret_cast<std::uint64_t*>(c.Rsi) = c.Rdi;
        c.Rip = at + 3;
        // DR0 = object + 8, write (RW 01), 8 bytes (LEN 10), this thread only.
        c.Dr0 = c.Rdi + 8;
        c.Dr7 = (c.Dr7 & ~0xf0003ull) | 1 | (1ull << 16) | (2ull << 18);
        static std::atomic<int> n{0};
        if (n.fetch_add(1) < 3000)
            event("shader_new", "\"obj\":" + quote(hex(c.Rdi)) + ",\"thread\":" + std::to_string(GetCurrentThreadId()) +
                                    ",\"from\":" + quote(where(safe_word(c.Rsp + 0x38))));
        static std::atomic<int> s{0};
        if (safe_word(c.R15 + 8) == kImage + 0x78f6a50 && s.fetch_add(1) < 2) {  // the caller's stream (R15 in the program readers): device, handle, buffer state
            const std::uint64_t dev = safe_word(c.R15), vt = safe_word(dev);
            std::string sw;
            for (int i = 0; i < 6; ++i) sw += hex(safe_word(c.R15 + 8 * i)) + " ";
            std::string vw;
            for (int i = 0; i < 24; ++i) vw += where(safe_word(vt + 8 * i)) + " ";
            const std::uint64_t buf = safe_word(c.R15 + 0x10);
            event("reader_stream", "\"stream\":" + quote(sw) + ",\"vtable\":" + quote(where(vt)) + ",\"head\":" +
                                       quote(hex_bytes(buf, 32)) + ",\"at2cae\":" + quote(hex_bytes(buf + 0x2cae, 32)) +
                                       ",\"at100000\":" + quote(hex_bytes(buf + 0x100000, 32)) + ",\"tail\":" +
                                       quote(hex_bytes(buf + 0x2f1a00, 32)));
        }
        return true;
    }
    for (int k = 0; k < kProbeCount; ++k) {
        if (at != kImage + kProbes[k].rva) continue;
        const std::uint64_t base = reg(c, kProbes[k].base), tell = reg(c, kProbes[k].tell);
        static std::atomic<int> hits{0};
        if (hits.fetch_add(1) < 2000)
            event("reader", "\"rva\":" + quote(hex(kProbes[k].rva)) + ",\"base\":" + quote(hex(base)) + ",\"tell\":" +
                                quote(hex(tell)) + ",\"base_head\":" + quote(hex_bytes(base, 8)) + ",\"at_head\":" +
                                quote(hex_bytes(base + tell, 16)));
        reg(c, kProbes[k].dst) = base + tell;
        c.Rip = at + 4;
        return true;
    }
    return false;
}

// Diagnostic (PROJECTL6_ENTRY_PROBES=rva,rva,...): one-shot int3 probes at title RVAs. The first time one is reached
// it is logged (thread, return address at [rsp]) and its byte restored, so each says once whether the code ran.
struct EntryProbe {
    std::uint64_t rva = 0;
    std::uint8_t saved = 0;
    std::atomic<bool> armed{false};
    std::atomic<int> hits_left{1};  // rva*N: re-armed after each hit until N hits
};
inline constexpr int kMaxEntryProbes = 1024;
inline thread_local EntryProbe* probe_rearm = nullptr;
inline EntryProbe entry_probes[kMaxEntryProbes];
inline int entry_probe_count = 0;
inline void entry_probe_thread() {
    for (int tries = 0; tries < 600000; ++tries) {
        bool all = true;
        for (int k = 0; k < entry_probe_count; ++k) {
            EntryProbe& p = entry_probes[k];
            if (p.armed.load()) continue;
            auto* at = reinterpret_cast<std::uint8_t*>(kImage + p.rva);
            MEMORY_BASIC_INFORMATION mbi{};
            if (!VirtualQuery(at, &mbi, sizeof mbi) || mbi.State != MEM_COMMIT ||
                !(mbi.Protect & (PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE))) {
                all = false;
                continue;
            }
            DWORD old = 0;
            if (VirtualProtect(at, 1, PAGE_EXECUTE_READWRITE, &old)) {
                p.saved = *at;
                *at = 0xcc;
                VirtualProtect(at, 1, old, &old);
                FlushInstructionCache(GetCurrentProcess(), at, 1);
                p.armed.store(true);
                std::fprintf(stderr, "[rt] probe: armed +0x%llx\n", static_cast<unsigned long long>(p.rva));
            }
        }
        if (all) return;
        Sleep(1);
    }
}
inline bool entry_probe_hit(EXCEPTION_POINTERS* info) {
    if (info->ExceptionRecord->ExceptionCode == EXCEPTION_SINGLE_STEP && probe_rearm && info->ContextRecord) {
        EntryProbe& p = *probe_rearm;
        probe_rearm = nullptr;
        auto* code = reinterpret_cast<std::uint8_t*>(kImage + p.rva);
        DWORD old = 0;
        if (VirtualProtect(code, 1, PAGE_EXECUTE_READWRITE, &old)) {
            *code = 0xcc;
            VirtualProtect(code, 1, old, &old);
            FlushInstructionCache(GetCurrentProcess(), code, 1);
        }
        return !(info->ContextRecord->Dr6 & 0xF);  // a DR hit on the same step is the DR watch's too
    }
    if (info->ExceptionRecord->ExceptionCode != EXCEPTION_BREAKPOINT || !info->ContextRecord) return false;
    const auto at = reinterpret_cast<std::uint64_t>(info->ExceptionRecord->ExceptionAddress);
    for (int k = 0; k < entry_probe_count; ++k) {
        EntryProbe& p = entry_probes[k];
        if (at != kImage + p.rva || !p.armed.load()) continue;
        CONTEXT& c = *info->ContextRecord;
        auto* code = reinterpret_cast<std::uint8_t*>(at);
        DWORD old = 0;
        if (VirtualProtect(code, 1, PAGE_EXECUTE_READWRITE, &old)) {
            *code = p.saved;
            VirtualProtect(code, 1, old, &old);
            FlushInstructionCache(GetCurrentProcess(), code, 1);
        }
        // Diagnostic (PROJECTL6_FORCE_MOVIE_PLAY=1 with a probe on the movie update, build A RVA 0x442f340*100000): a
        // movie that reached state 9 (opened and paused) gets its play request byte (+0x1c7) set, as the title's own
        // play call would, to test whether the boot waits only for the movie to start. Silent per hit.
        static const bool force_play = pl6_env::GetA("PROJECTL6_FORCE_MOVIE_PLAY", nullptr, 0) > 0;
        if (force_play && p.rva == 0x442f340) {
            auto* movie = reinterpret_cast<std::uint8_t*>(c.Rcx);
            static std::atomic<int> forced{0};
            if (movie[0x1c4] == 9 && movie[0x1c7] == 0) {
                movie[0x1c7] = 1;
                if (forced.fetch_add(1) < 8)
                    std::fprintf(stderr, "[rt] probe: movie %p in state 9: play request set\n", static_cast<void*>(movie));
            }
            if (p.hits_left.fetch_sub(1) > 1) {
                c.EFlags |= 0x100;
                probe_rearm = &p;
            }
            c.Rip = at;
            return true;
        }
        std::uint64_t ret = 0;
        SIZE_T got = 0;
        ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(c.Rsp), &ret, 8, &got);
        std::uint64_t q50 = 0;
        ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(c.Rbx + 0x50), &q50, 8, &got);
        std::fprintf(stderr,
                     "[rt] probe: HIT +0x%llx thread %lu from %s rcx 0x%llx rdx 0x%llx rbx 0x%llx [rbx+0x50] 0x%llx\n",
                     static_cast<unsigned long long>(p.rva), GetCurrentThreadId(),
                     (ret >= kImage && ret < kImage + 0x10000000)
                         ? ("+0x" + hex(ret - kImage).substr(2)).c_str()
                         : hex(ret).c_str(),
                     static_cast<unsigned long long>(c.Rcx), static_cast<unsigned long long>(c.Rdx),
                     static_cast<unsigned long long>(c.Rbx), static_cast<unsigned long long>(q50));
        // The stack words that look like returns into the title image (a heuristic, not an unwind).
        std::uint64_t stack[256] = {};
        ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(c.Rsp), stack, sizeof stack, &got);
        std::string chain;
        for (std::size_t k = 0, found = 0; k < got / 8 && found < 12; ++k)
            if (stack[k] >= kImage + 0x1000 && stack[k] < kImage + 0x7000000) {
                chain += " +0x" + hex(stack[k] - kImage).substr(2);
                ++found;
            }
        std::fprintf(stderr, "[rt] probe: stack%s\n", chain.c_str());
        std::uint64_t rcx10 = 0;
        ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(c.Rcx + 0x10), &rcx10, 8, &got);
        std::fprintf(stderr, "[rt] probe: rax %s r8 %s r9 0x%llx rsi 0x%llx | [rcx] %s | [[rcx+0x10]] %s | [rdx] %s\n",
                     where(c.Rax).c_str(), where(c.R8).c_str(), static_cast<unsigned long long>(c.R9),
                     static_cast<unsigned long long>(c.Rsi), hex_bytes(c.Rcx, 48).c_str(),
                     hex_bytes(rcx10, 64).c_str(), hex_bytes(c.Rdx, 32).c_str());
        if (p.hits_left.fetch_sub(1) > 1) {  // step the original instruction, then put the int3 back
            c.EFlags |= 0x100;
            probe_rearm = &p;
        }
        c.Rip = at;
        return true;
    }
    return false;
}

// Diagnostic (PROJECTL6_DR_WATCH=rva,offset[,register]): a persistent int3 at title `rva`; each time a thread reaches
// it, that thread's DR0 is set to a write watch on the 8 bytes at <register>+offset (rcx by default), so the first
// writes there after the call are logged with the writer's unwound stack. Only the reaching thread is watched.
inline std::uint64_t dr_rva = 0, dr_offset = 0;
inline int dr_reg = 1;  // 0 rax, 1 rcx, 2 rdx, 3 rbx, 4 rsi, 5 rdi
inline std::uint8_t dr_saved = 0;
inline std::atomic<bool> dr_armed{false};
inline std::atomic<int> dr_logs{0};
inline std::atomic<unsigned> dr_entries{0};
inline thread_local bool dr_rearm = false;
inline thread_local std::uint64_t dr_addr = 0;
inline void dr_patch(bool on) {
    auto* code = reinterpret_cast<std::uint8_t*>(kImage + dr_rva);
    DWORD old = 0;
    if (VirtualProtect(code, 1, PAGE_EXECUTE_READWRITE, &old)) {
        if (on && !dr_armed.load()) dr_saved = *code;
        *code = on ? 0xcc : dr_saved;
        VirtualProtect(code, 1, old, &old);
        FlushInstructionCache(GetCurrentProcess(), code, 1);
    }
}
inline void dr_watch_thread() {
    for (int tries = 0; tries < 600000; ++tries) {
        MEMORY_BASIC_INFORMATION mbi{};
        auto* at = reinterpret_cast<std::uint8_t*>(kImage + dr_rva);
        if (VirtualQuery(at, &mbi, sizeof mbi) && mbi.State == MEM_COMMIT &&
            (mbi.Protect & (PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE))) {
            dr_patch(true);
            dr_armed.store(true);
            std::fprintf(stderr, "[rt] drwatch: armed +0x%llx\n", static_cast<unsigned long long>(dr_rva));
            return;
        }
        Sleep(1);
    }
}
inline bool dr_watch_hit(EXCEPTION_POINTERS* info) {
    const DWORD code = info->ExceptionRecord->ExceptionCode;
    CONTEXT& c = *info->ContextRecord;
    const auto at = reinterpret_cast<std::uint64_t>(info->ExceptionRecord->ExceptionAddress);
    if (code == EXCEPTION_BREAKPOINT && dr_armed.load() && at == kImage + dr_rva) {
        const DWORD64 regs[] = {c.Rax, c.Rcx, c.Rdx, c.Rbx, c.Rsi, c.Rdi, c.Rsp};
        dr_addr = regs[dr_reg] + dr_offset;
        const unsigned n = dr_entries.fetch_add(1);
        if (n < 4 || n % 1000 == 0)
            std::fprintf(stderr, "[rt] drwatch: entry #%u thread %lu watch 0x%llx = %s\n", n, GetCurrentThreadId(),
                         static_cast<unsigned long long>(dr_addr), hex_bytes(dr_addr, 16).c_str());
        c.Dr0 = dr_addr;
        c.Dr7 = (c.Dr7 & ~0x000F0003ull) | 0x1ull | (0x1ull << 16) | (0x3ull << 18);  // L0, write, 8 bytes
        c.ContextFlags |= CONTEXT_DEBUG_REGISTERS;
        dr_patch(false);  // step over the original instruction, then put the int3 back
        c.EFlags |= 0x100;
        dr_rearm = true;
        c.Rip = at;
        return true;
    }
    if (code != EXCEPTION_SINGLE_STEP) return false;
    bool mine = false;
    if (dr_rearm) {
        dr_rearm = false;
        dr_patch(true);
        mine = true;
    }
    if ((c.Dr6 & 1) && c.Dr0 && c.Dr0 == dr_addr) {
        mine = true;
        c.Dr6 &= ~0xFull;
        const int k = dr_logs.fetch_add(1);
        std::uint64_t now = 0;
        SIZE_T got = 0;
        ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(dr_addr), &now, 8, &got);
        if (k < 400 || now == 0x3f8000003f800000ull) {
            std::fprintf(stderr, "[rt] drwatch: WRITE #%d thread %lu at %s to 0x%llx now 0x%llx rdi 0x%llx rcx 0x%llx r8 0x%llx\n",
                         k, GetCurrentThreadId(), where(c.Rip).c_str(), static_cast<unsigned long long>(dr_addr),
                         static_cast<unsigned long long>(now), static_cast<unsigned long long>(c.Rdi),
                         static_cast<unsigned long long>(c.Rcx), static_cast<unsigned long long>(c.R8));
            const int saved = kMaxFrames;
            kMaxFrames = 24;
            std::fprintf(stderr, "[rt] drwatch: stack %s\n", stack_from(c).c_str());
            kMaxFrames = saved;
        }
    }
    return mine;
}

inline LONG CALLBACK handler(EXCEPTION_POINTERS* info) {
    if (!info || !info->ExceptionRecord) return EXCEPTION_CONTINUE_SEARCH;
    if (entry_probe_count && entry_probe_hit(info)) return EXCEPTION_CONTINUE_EXECUTION;
    if (dr_rva && info->ContextRecord && dr_watch_hit(info)) return EXCEPTION_CONTINUE_EXECUTION;
    if (!enabled() || in_handler) return EXCEPTION_CONTINUE_SEARCH;
    if (watch_hit(info)) return EXCEPTION_CONTINUE_EXECUTION;
    if (skip_int3(info)) return EXCEPTION_CONTINUE_EXECUTION;
    in_handler = true;
#ifdef _MSC_VER
    // Under /EHsc, catch(...) does not catch SEH faults (e.g. a bad DBG_PRINTEXCEPTION_C pointer or corrupt unwind).
    // Keep the __try frame free of C++ destructors so in_handler is always reset and the exception still propagates.
    __try {
        log_exception(*info);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
    }
#else
    struct Reset {
        ~Reset() { in_handler = false; }
    } reset;
    log_exception(*info);
#endif
    in_handler = false;
    return EXCEPTION_CONTINUE_SEARCH;
}
}  // namespace detail

inline void close();

// Creates the trace file and installs the exception handler. The file must not exist yet ("x" mode): the trace is
// opened before the loader reads anything, so overwriting would let `--trace` destroy an input, such as the image
// itself. Returns false if the file exists or cannot be created; `error`, when given, receives the errno.
inline bool open(const wchar_t* path, int* error = nullptr) {
    {
        const std::lock_guard lock(detail::mutex());
        if (detail::file) return true;
        const errno_t e = _wfopen_s(&detail::file, path, L"wxb");
        if (e != 0 || !detail::file) {
            detail::file = nullptr;
            if (error) *error = e ? e : EINVAL;
            return false;
        }
        detail::start = std::chrono::steady_clock::now();
        detail::seq = 0;
        static const int atexit_registered = std::atexit(&close);
        (void)atexit_registered;
    }
    detail::veh = AddVectoredExceptionHandler(1, &detail::handler);
    detail::on.store(true, std::memory_order_release);
    event("trace_open", "\"pid\":" + std::to_string(GetCurrentProcessId()));
    {
        char v[8] = {};
        std::size_t n = 0;
        if (pl6_env::getenv_s(&n, v, "PROJECTL6_WATCH_BINK") == 0 && v[0] == '1')
            CloseHandle(CreateThread(nullptr, 0, [](void*) -> DWORD { detail::bink_watch_thread(); return 0; },
                                     nullptr, 0, nullptr));
    }
    {
        // Diagnostic (PROJECTL6_WATCH_WORDS=rva,rva,...): every 3 s, the 32 bytes at each title RVA.
        static char w[512] = {};
        std::size_t n = 0;
        if (pl6_env::getenv_s(&n, w, "PROJECTL6_WATCH_WORDS") == 0 && w[0])
            CloseHandle(CreateThread(
                nullptr, 0,
                [](void*) -> DWORD {
                    for (int t = 0; t < 400; ++t) {
                        Sleep(3000);
                        for (char* s = w; *s;) {
                            char* end = nullptr;
                            const std::uint64_t rva = std::strtoull(s, &end, 16);
                            if (end == s) break;
                            std::fprintf(stderr, "[rt] watch t=%ds +0x%llx: %s\n", (t + 1) * 3,
                                         static_cast<unsigned long long>(rva),
                                         detail::hex_bytes(detail::kImage + rva, 32).c_str());
                            s = *end ? end + 1 : end;
                        }
                    }
                    return 0;
                },
                nullptr, 0, nullptr));
    }
    {
        // PROJECTL6_ENTRY_PROBES=rva,rva,... or =@file (RVAs separated by commas, spaces or new lines).
        static std::string v;
        {
            const DWORD len = pl6_env::GetA("PROJECTL6_ENTRY_PROBES", nullptr, 0);
            if (len) {
                v.resize(len);
                pl6_env::GetA("PROJECTL6_ENTRY_PROBES", v.data(), len);
                v.resize(std::strlen(v.c_str()));
            }
            if (!v.empty() && v[0] == '@') {
                std::string text;
                if (FILE* f = std::fopen(v.c_str() + 1, "rb")) {
                    char buf[4096];
                    for (std::size_t got; (got = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, got);
                    std::fclose(f);
                }
                for (char& ch : text)
                    if (ch == '\n' || ch == '\r' || ch == ' ' || ch == '\t') ch = ',';
                v = text;
            }
        }
        if (!v.empty()) {
            for (char* s = v.data(); *s && detail::entry_probe_count < detail::kMaxEntryProbes;) {
                while (*s == ',') ++s;
                if (!*s) break;
                char* end = nullptr;
                const std::uint64_t rva = std::strtoull(s, &end, 16);
                if (end == s) break;
                int hits = 1;
                if (*end == '*') hits = static_cast<int>(std::strtol(end + 1, &end, 10));
                if (rva) {
                    detail::entry_probes[detail::entry_probe_count].hits_left = hits > 0 ? hits : 1;
                    detail::entry_probes[detail::entry_probe_count++].rva = rva;
                }
                s = *end ? end + 1 : end;
            }
            if (detail::entry_probe_count)
                CloseHandle(CreateThread(nullptr, 0, [](void*) -> DWORD { detail::entry_probe_thread(); return 0; },
                                         nullptr, 0, nullptr));
        }
    }
    {
        // Diagnostic (PROJECTL6_POKE=rva:value:sec): at `sec` seconds, the 32-bit `value` is written at title `rva`
        // (to test whether a wait on that word is the only thing holding the boot).
        static char p[128] = {};
        std::size_t n = 0;
        if (pl6_env::getenv_s(&n, p, "PROJECTL6_POKE") == 0 && p[0])
            CloseHandle(CreateThread(
                nullptr, 0,
                [](void*) -> DWORD {
                    char* end = nullptr;
                    const std::uint64_t rva = std::strtoull(p, &end, 16);
                    const std::uint32_t value = *end == ':' ? std::strtoul(end + 1, &end, 16) : 1;
                    const unsigned sec = *end == ':' ? std::strtoul(end + 1, &end, 10) : 30;
                    Sleep(sec * 1000);
                    auto* at = reinterpret_cast<std::uint32_t*>(detail::kImage + rva);
                    const std::uint32_t before = *at;
                    *at = value;
                    std::fprintf(stderr, "[rt] poke: +0x%llx 0x%x -> 0x%x at %us\n",
                                 static_cast<unsigned long long>(rva), before, value, sec);
                    return 0;
                },
                nullptr, 0, nullptr));
    }
    {
        char v[64] = {};
        std::size_t n = 0;
        if (pl6_env::getenv_s(&n, v, "PROJECTL6_DR_WATCH") == 0 && v[0]) {
            char* end = nullptr;
            detail::dr_rva = std::strtoull(v, &end, 16);
            if (*end == ',') detail::dr_offset = std::strtoull(end + 1, &end, 16);
            if (*end == ',') {
                static const char* names[] = {"rax", "rcx", "rdx", "rbx", "rsi", "rdi", "rsp"};
                for (int k = 0; k < 7; ++k)
                    if (!std::strncmp(end + 1, names[k], 3)) detail::dr_reg = k;
            }
            if (detail::dr_rva)
                CloseHandle(CreateThread(nullptr, 0, [](void*) -> DWORD { detail::dr_watch_thread(); return 0; },
                                         nullptr, 0, nullptr));
        }
    }
    {
        // Diagnostic (PROJECTL6_THREAD_DUMP=sec,sec,...): at each time, one "thread" event per thread with its stack
        // unwound through the image's unwind tables (up to 40 frames), to see where every thread waits or spins.
        static char d[256] = {};
        std::size_t n = 0;
        if (pl6_env::getenv_s(&n, d, "PROJECTL6_THREAD_DUMP") == 0 && d[0])
            CloseHandle(CreateThread(
                nullptr, 0,
                [](void*) -> DWORD {
                    unsigned long long elapsed = 0;
                    for (char* s = d; *s;) {
                        char* end = nullptr;
                        const unsigned long long at = std::strtoull(s, &end, 10);
                        if (end == s) break;
                        if (at > elapsed) Sleep(static_cast<DWORD>((at - elapsed) * 1000));
                        elapsed = at > elapsed ? at : elapsed;
                        detail::kMaxFrames = 40;
                        event("thread_dump", "\"t\":" + std::to_string(elapsed));
                        detail::log_all_threads();
                        std::fprintf(stderr, "[rt] thread dump at %llus written to the trace\n", elapsed);
                        s = *end ? end + 1 : end;
                    }
                    return 0;
                },
                nullptr, 0, nullptr));
    }
    return true;
}

// Removes the handler and closes the file (tests and process exit via atexit).
inline void close() {
    detail::on.store(false, std::memory_order_release);
    if (detail::veh) RemoveVectoredExceptionHandler(detail::veh);
    detail::veh = nullptr;
    const std::lock_guard lock(detail::mutex());
    if (detail::file) std::fclose(detail::file);
    detail::file = nullptr;
}

}  // namespace rt::startup_trace
