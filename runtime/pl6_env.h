// PROJECT L6: the single read point for environment switches (C++).
//
// Every environment read of the runtime goes through the functions below. They keep the exact signature and result
// of the OS/CRT function they stand for (GetA = GetEnvironmentVariableA, getenv = std::getenv, ...), so a call site
// only changes its function name. Before reading, a PROJECTL6_* name is checked against the registry
// (pl6_switches.h); a name that is not listed is reported once on stderr. pl6_env::warn_environment(), called at the
// start of wmain, reports PROJECTL6_* variables of the environment that no code reads and old-style names
// (another prefix in front of a registered switch's suffix), which are not read any more.
//
// No thread_local and no function-local statics: the executable's TLS block must not grow (raw data 0x5BE), and
// everything here is constant-initialised.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>

#ifdef _WIN32
// The same declarations as the Windows SDK's processenv.h, so this header does not need <windows.h>.
extern "C" {
__declspec(dllimport) unsigned long __stdcall GetEnvironmentVariableA(const char* name, char* buffer, unsigned long size);
__declspec(dllimport) unsigned long __stdcall GetEnvironmentVariableW(const wchar_t* name, wchar_t* buffer,
                                                                       unsigned long size);
__declspec(dllimport) wchar_t* __stdcall GetEnvironmentStringsW(void);
__declspec(dllimport) int __stdcall FreeEnvironmentStringsW(wchar_t* block);
}
#endif

namespace pl6_env {

inline constexpr const char* kNames[] = {
#define PROJECTL6_SWITCH(name, type, def, area, kind, status, values, desc) #name,
#include "pl6_switches.h"
#undef PROJECTL6_SWITCH
};
inline constexpr std::size_t kCount = sizeof(kNames) / sizeof(kNames[0]);
inline constexpr char kPrefix[] = "PROJECTL6_";
inline constexpr std::size_t kPrefixLength = sizeof(kPrefix) - 1;

// One "already reported" bit per hash slot: an unknown name is reported once (a rare clash only hides a repeat).
inline std::atomic<unsigned char> g_reported[256] = {};

inline bool known(const char* name) {
    for (const char* k : kNames)
        if (std::strcmp(k, name) == 0) return true;
    return false;
}

// Narrow copy of a wide name; false when it is not plain ASCII or too long (then it is not one of ours).
inline bool narrow(const wchar_t* name, char (&out)[128]) {
    std::size_t i = 0;
    for (; name[i]; ++i) {
        if (i + 1 >= sizeof out || name[i] > 0x7f) return false;
        out[i] = static_cast<char>(name[i]);
    }
    out[i] = 0;
    return true;
}

inline void report_once(const char* name, const char* what) {
    unsigned h = 2166136261u;
    for (const char* p = name; *p; ++p) h = (h ^ static_cast<unsigned char>(*p)) * 16777619u;
    if (g_reported[h & 255].exchange(1, std::memory_order_relaxed)) return;
    std::fprintf(stderr, "[rt] env: %s %s\n", name, what);
}

// A read of `name`: PROJECTL6_* names must be in the registry.
inline void note(const char* name) {
    if (!name || std::strncmp(name, kPrefix, kPrefixLength) != 0 || known(name)) return;
    report_once(name, "is read but not listed in pl6_switches.h");
}

inline void note(const wchar_t* name) {
    char n[128];
    if (name && narrow(name, n)) note(n);
}

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)  // std::getenv is what the call site used
#endif

inline char* getenv(const char* name) {
    note(name);
    return std::getenv(name);
}

#ifdef _WIN32
inline unsigned long GetA(const char* name, char* buffer, unsigned long size) {
    note(name);
    return ::GetEnvironmentVariableA(name, buffer, size);
}

inline unsigned long GetW(const wchar_t* name, wchar_t* buffer, unsigned long size) {
    note(name);
    return ::GetEnvironmentVariableW(name, buffer, size);
}
#endif

#ifdef _MSC_VER
inline int getenv_s(std::size_t* length, char* buffer, std::size_t size, const char* name) {
    note(name);
    return ::getenv_s(length, buffer, size, name);
}

template <std::size_t N>
inline int getenv_s(std::size_t* length, char (&buffer)[N], const char* name) {
    return pl6_env::getenv_s(length, buffer, N, name);
}

inline int dupenv_s(char** buffer, std::size_t* length, const char* name) {
    note(name);
    return ::_dupenv_s(buffer, length, name);
}

inline int wdupenv_s(wchar_t** buffer, std::size_t* length, const wchar_t* name) {
    note(name);
    return ::_wdupenv_s(buffer, length, name);
}

inline wchar_t* wgetenv(const wchar_t* name) {
    note(name);
    return ::_wgetenv(name);
}
#endif

#ifdef _MSC_VER
#pragma warning(pop)
#endif

// At start-up: every PROJECTL6_* variable of the environment that is not in the registry (a typo, or a switch that
// was removed), and every variable whose name is another prefix plus the suffix of a registered switch (an old name:
// only PROJECTL6_* names are read).
inline void warn_environment() {
#ifdef _WIN32
    wchar_t* block = ::GetEnvironmentStringsW();
    if (!block) return;
    for (const wchar_t* p = block; *p; p += std::wcslen(p) + 1) {
        char name[128];
        std::size_t i = 0;
        for (; p[i] && p[i] != L'=' && i + 1 < sizeof name; ++i) name[i] = p[i] > 0x7f ? '?' : static_cast<char>(p[i]);
        name[i] = 0;
        if (i == 0) continue;
        if (std::strncmp(name, kPrefix, kPrefixLength) == 0) {
            if (!known(name))
                std::fprintf(stderr, "[rt] env: %s is set but no code reads it (not in pl6_switches.h)\n", name);
            continue;
        }
        const char* underscore = std::strchr(name, '_');
        if (!underscore || underscore == name) continue;
        bool upper_prefix = true;
        for (const char* q = name; q < underscore; ++q)
            if (!((*q >= 'A' && *q <= 'Z') || (*q >= '0' && *q <= '9'))) upper_prefix = false;
        if (!upper_prefix) continue;
        for (const char* k : kNames) {
            if (std::strncmp(k, kPrefix, kPrefixLength) == 0 && std::strcmp(k + kPrefixLength, underscore + 1) == 0) {
                std::fprintf(stderr, "[rt] env: %s is an old name and is not read; set %s instead\n", name, k);
                break;
            }
        }
    }
    ::FreeEnvironmentStringsW(block);
#endif
}

}  // namespace pl6_env
