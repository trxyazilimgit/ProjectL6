#pragma once
#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include "startup_timing.h"

// Diagnostic (PROJECTL6_TRACE_BINK=1): the title's imports from Bink2Scarlett.dll go through logging thunks that print
// the call (first four arguments, the return value, the calling thread) and forward it unchanged. The first calls of
// each function are logged, then every 500th. A thunk forwards twelve integer arguments, enough for every Bink 2
// entry point the title uses; floating-point arguments (BinkSetVolume's, BinkSetPan's) are not traced, so those
// functions are left bound directly.

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <utility>

#include <windows.h>

namespace rt::bink_trace {

inline constexpr const char* kNames[] = {
    "BinkOpen", "BinkOpenWithOptions", "BinkClose", "BinkDoFrame", "BinkDoFrameAsync", "BinkDoFrameAsyncMulti",
    "BinkDoFrameAsyncWait", "BinkDoFramePlane", "BinkNextFrame", "BinkWait", "BinkShouldSkip", "BinkGetError",
    "BinkRegisterFrameBuffers", "BinkAllocateFrameBuffers", "BinkGetFrameBuffersInfo", "BinkRegisterGPUDataBuffers",
    "BinkGetGPUDataBuffersInfo", "BinkSetOSFileCallbacks", "BinkSetIO", "BinkSetIOSize", "BinkService",
    "BinkPause", "BinkGoto", "BinkGetSummary", "BinkGetPlatformInfo", "BinkSetMemory", "BinkCopyToBuffer",
    "BinkCopyToBufferRect", "BinkStartAsyncThread", "BinkRequestStopAsyncThread", "BinkWaitStopAsyncThread",
    "BinkSetSoundSystem", "BinkSetSoundSystem2", "BinkOpenXAudio2", "BinkSetSoundTrack", "BinkSetWillLoop",
    "BinkGetRects", "BinkControlBackgroundIO", "BinkSetVideoOnOff", "BinkSetSoundOnOff", "BinkGetRealtime",
    "BinkSetFrameRate", "BinkSetSimulate", "BinkGetKeyFrame", "BinkFreeGlobals", "BinkSetError"};
inline constexpr std::size_t kCount = sizeof(kNames) / sizeof(kNames[0]);

inline std::array<void*, kCount> originals{};

// Called (always, not only with PROJECTL6_TRACE_BINK=1) when Bink reports a decoded frame complete: after BinkDoFrame,
// after BinkDoFrameAsyncWait returns non-zero, and after BinkNextFrame. That is the point the title takes a frame's
// planes as ready on the console, so the D3D12 layer uploads the written mirror pages there in one consistent batch
// (set by d3d12/vk/device_vk.cpp; null before a device exists).
inline std::atomic<void (*)()> frame_ready_hook{nullptr};

inline bool enabled();
// Experiment (PROJECTL6_BINK_LOOP=1, default off; it writes title memory and calls Bink; it turns the trace on): the
// probed movie (the brightness/intro one) is kept showing: its loop flag (movie +0x1c9) is set to 1 when it is
// opened and played, and when its owner's play/show bit (+0x4f8 & 0x2) drops while the owner is active (+0x4fc),
// the bit is restored and the movie sent to frame 1 and unpaused (BinkGoto, BinkPause(0)). Every intervention logged.
inline bool loop_on() {
    static const bool on = [] {
        char v[4] = {};
        return pl6_env::GetA("PROJECTL6_BINK_LOOP", v, sizeof v) && v[0] == '1';
    }();
    return on;
}
inline void* bink_function(const char* name);
inline bool peek(std::uint64_t at, void* out, std::size_t n);
inline std::atomic<unsigned> loop_interventions{0};
inline std::atomic<std::uint64_t> loop_last_goto{0};
inline void note_loop(const char* text, std::uint64_t a, std::uint64_t b) {
    const unsigned k = loop_interventions.fetch_add(1, std::memory_order_relaxed) + 1;
    if (k <= 64 || (k & (k - 1)) == 0)
        std::fprintf(stderr, "[rt] bink-probe PROJECTL6_BINK_LOOP #%u: %s (0x%llx, 0x%llx) at %llu ms\n", k, text,
                     static_cast<unsigned long long>(a), static_cast<unsigned long long>(b),
                     static_cast<unsigned long long>(GetTickCount64()));
}
// The movie's loop flag (+0x1c9) set to 1 if it is not.
inline void keep_looping(std::uint64_t m) {
    if (!loop_on() || !m) return;
    std::uint8_t loop = 0;
    if (!peek(m + 0x1c9, &loop, 1) || loop == 1) return;
    const std::uint8_t one = 1;
    SIZE_T wrote = 0;
    if (WriteProcessMemory(GetCurrentProcess(), reinterpret_cast<void*>(m + 0x1c9), &one, 1, &wrote) && wrote == 1)
        note_loop("movie +0x1c9 loop flag 0 -> 1 (movie, old value)", m, loop);
}

constexpr std::size_t index_of(const char* name) {
    for (std::size_t k = 0; k < sizeof(kNames) / sizeof(kNames[0]); ++k) {
        const char* a = kNames[k];
        const char* b = name;
        while (*a && *a == *b) ++a, ++b;
        if (*a == *b) return k;
    }
    return ~std::size_t(0);
}
inline constexpr std::size_t kDoFrame = index_of("BinkDoFrame");
inline constexpr std::size_t kDoFrameAsyncWait = index_of("BinkDoFrameAsyncWait");
inline constexpr std::size_t kNextFrame = index_of("BinkNextFrame");
inline constexpr bool marks_ready(std::size_t k) { return k == kDoFrame || k == kDoFrameAsyncWait || k == kNextFrame; }
inline std::array<std::atomic<unsigned>, kCount> calls{};
// Calls since the last successful BinkOpen: each movie's first 24 calls of a function are logged (the counts above
// run over the whole session, so a later movie's first frames were never shown).
inline std::array<std::atomic<unsigned>, kCount> calls_since_open{};
// Brightness-screen probe: the last movie object whose frame buffers the title registered, found from the
// BINKFRAMEBUFFERS pointer it passes (object + 0x58), and a dump of the flags the title's movie draw is gated on.
inline std::atomic<std::uint64_t> probe_handle{0};
inline std::atomic<std::uint64_t> probe_object{0};

inline bool peek(std::uint64_t at, void* out, std::size_t n) {
    SIZE_T got = 0;
    return at && ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(at), out, n, &got) && got == n;
}

inline void dump_movie(const char* why, std::uint64_t handle) {
    const std::uint64_t m = probe_object.load(std::memory_order_relaxed);
    if (!m || handle != probe_handle.load(std::memory_order_relaxed)) return;
    std::uint8_t f[0x80] = {};
    if (!peek(m + 0x190, f, sizeof f)) return;
    auto b = [&](unsigned off) { return unsigned(f[off - 0x190]); };
    auto d = [&](unsigned off) { std::uint32_t v; std::memcpy(&v, f + (off - 0x190), 4); return v; };
    std::fprintf(stderr,
                 "[rt] bink-probe %s: movie 0x%llx state %u 190 %u 198 %u 1b4 %u 1b5 %u 1b6 %u 1b7 %u 1c7 %u 1c8 %u "
                 "1c9 %u 1e4 %u 1e5 %u 1ec %u 1cc %u 1d0 %u 1dc %u 1e8 %u 1f0 %u\n",
                 why, static_cast<unsigned long long>(m), b(0x1c4), b(0x190), b(0x198), b(0x1b4), b(0x1b5), b(0x1b6),
                 b(0x1b7), b(0x1c7), b(0x1c8), b(0x1c9), b(0x1e4), b(0x1e5), b(0x1ec), d(0x1cc), d(0x1d0), d(0x1dc),
                 d(0x1e8), d(0x1f0));
    // The UI video owner(s) holding this movie.
    constexpr std::uint64_t kBase = 0x140000000ull, kOwners = kBase + 0x9165b98, kCount = kBase + 0x9187418;
    int count = 0;
    peek(kCount, &count, sizeof count);
    for (int i = 0; i < count && i < 256; ++i) {
        const std::uint64_t o = kOwners + std::uint64_t(i) * 0x940;
        std::uint64_t movie = 0;
        if (!peek(o + 8, &movie, 8) || movie != m) continue;
        std::uint8_t g[0x60] = {};
        std::uint32_t id = 0, flags = 0, active = 0;
        std::uint8_t f5f2 = 0, f8ae = 0;
        peek(o + 0x4c8, &id, 4), peek(o + 0x4f8, &flags, 4), peek(o + 0x4fc, &active, 4);
        peek(o + 0x500, g, sizeof g), peek(o + 0x5f2, &f5f2, 1), peek(o + 0x8ae, &f8ae, 1);
        std::fprintf(stderr,
                     "[rt] bink-probe   owner #%d id %u 4f8 0x%x 4fc %u 50c %u 50d %u 510 %u 511 %u 514 %u 5f2 %u 8ae %u\n",
                     i, id, flags, active, g[0x0c], g[0x0d], g[0x10], g[0x11], g[0x14], f5f2, f8ae);
    }
    std::uint32_t inflight[10] = {};
    peek(kBase + 0x9187500, inflight, 32), peek(kBase + 0x9187520, inflight + 8, 8);
    std::fprintf(stderr, "[rt] bink-probe   in-flight ids %u %u %u %u %u %u %u %u | %u %u\n", inflight[0], inflight[1],
                 inflight[2], inflight[3], inflight[4], inflight[5], inflight[6], inflight[7], inflight[8], inflight[9]);
}


// Every BinkPause / BinkSetWillLoop (the title pauses the ended movie every frame): the owner's +0x4f8 word (bit
// 0x2 play/show gates decode and draw at title+0x2349780; 0x40 a stop request) is read and each change logged with
// the time and the Bink call it was seen at.
inline std::atomic<std::uint32_t> owner_4f8_last{0xffffffffu};
inline bool old_shown(std::uint32_t) {
    const std::uint32_t last = owner_4f8_last.load(std::memory_order_relaxed);
    return last != 0xffffffffu && (last & 2);
}
inline void poll_owner(const char* at, std::uint64_t handle) {
    const std::uint64_t m = probe_object.load(std::memory_order_relaxed);
    if (!m || handle != probe_handle.load(std::memory_order_relaxed)) return;
    constexpr std::uint64_t kBase = 0x140000000ull, kOwners = kBase + 0x9165b98, kCount = kBase + 0x9187418;
    int count = 0;
    peek(kCount, &count, sizeof count);
    for (int i = 0; i < count && i < 256; ++i) {
        const std::uint64_t o = kOwners + std::uint64_t(i) * 0x940;
        std::uint64_t movie = 0;
        if (!peek(o + 8, &movie, 8) || movie != m) continue;
        std::uint32_t flags = 0, active = 0;
        if (!peek(o + 0x4f8, &flags, 4)) return;
        peek(o + 0x4fc, &active, 4);
        // Experiment (PROJECTL6_BINK_FORCE_SHOW=1, default off; it writes title memory): while the movie is open
        // (state +0x1c4 == 9) and the owner active (+0x4fc != 0), the owner's play/show bit 0x2 is set.
        static const bool force_show = [] {
            char v[4] = {};
            return pl6_env::GetA("PROJECTL6_BINK_FORCE_SHOW", v, sizeof v) && v[0] == '1';
        }();
        keep_looping(m);
        if (loop_on() && active && !(flags & 2) && old_shown(flags)) {
            const std::uint32_t restored = flags | 2;
            SIZE_T wrote = 0;
            if (WriteProcessMemory(GetCurrentProcess(), reinterpret_cast<void*>(o + 0x4f8), &restored, 4, &wrote) &&
                wrote == 4) {
                note_loop("owner +0x4f8 play/show bit dropped; restored (owner, flags before)", o, flags);
                using GotoFn = std::uint64_t (*)(std::uint64_t, std::uint64_t, std::uint64_t);
                using PauseFn = std::uint64_t (*)(std::uint64_t, std::uint64_t);
                // Rewound at most once per 2 s: a title that clears the bit every frame would otherwise hold the
                // movie on frame 1.
                const std::uint64_t now = GetTickCount64();
                const bool rewind = now - loop_last_goto.load(std::memory_order_relaxed) >= 2000;
                if (rewind) loop_last_goto.store(now, std::memory_order_relaxed);
                if (auto go = !rewind ? nullptr : reinterpret_cast<GotoFn>(bink_function("BinkGoto"))) {
                    go(handle, 1, 0);
                    note_loop("BinkGoto(frame 1) (handle, frame)", handle, 1);
                }
                if (auto pause = !rewind ? nullptr : reinterpret_cast<PauseFn>(bink_function("BinkPause"))) {
                    pause(handle, 0);
                    note_loop("BinkPause(0): unpaused (handle, 0)", handle, 0);
                }
                flags = restored;
            }
        }
        if (force_show && active && !(flags & 2)) {
            std::uint8_t state = 0;
            if (peek(m + 0x1c4, &state, 1) && state == 9) {
                const std::uint32_t forced = flags | 2;
                SIZE_T wrote = 0;
                if (WriteProcessMemory(GetCurrentProcess(), reinterpret_cast<void*>(o + 0x4f8), &forced, 4, &wrote) &&
                    wrote == 4) {
                    static std::atomic<unsigned> n{0};
                    const unsigned k = n.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (k <= 16 || (k & (k - 1)) == 0)
                        std::fprintf(stderr, "[rt] bink-probe PROJECTL6_BINK_FORCE_SHOW #%u: owner #%d +0x4f8 0x%x -> 0x%x\n",
                                     k, i, flags, forced);
                    flags = forced;
                }
            }
        }
        const std::uint32_t old = owner_4f8_last.exchange(flags, std::memory_order_relaxed);
        if (old != flags)
            std::fprintf(stderr, "[rt] bink-probe owner #%d +0x4f8 0x%x -> 0x%x (+0x4fc %u) at %llu ms, seen at %s%s\n",
                         i, old, flags, active, static_cast<unsigned long long>(GetTickCount64()), at,
                         (flags & 0x40) && !(old & 0x40) && old != 0xffffffffu ? " [stop request 0x40 set]" : "");
        return;
    }
}

using Fn = std::uint64_t (*)(std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                             std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                             std::uint64_t, std::uint64_t);

template <std::size_t I>
std::uint64_t thunk(std::uint64_t a, std::uint64_t b, std::uint64_t c, std::uint64_t d, std::uint64_t e,
                    std::uint64_t f, std::uint64_t g, std::uint64_t h, std::uint64_t i, std::uint64_t j,
                    std::uint64_t k, std::uint64_t l) {
    const unsigned n = calls[I].fetch_add(1, std::memory_order_relaxed);
    const unsigned this_movie = calls_since_open[I].fetch_add(1, std::memory_order_relaxed);
    // Opens and closes are rare and are what a missing video comes down to: every one is logged.
    constexpr bool open_or_close = I == 0 || I == 1 || I == 2;
    const bool log = enabled() && (open_or_close || this_movie < 24 || n % 500 == 0);
    // BinkOpen's first argument is the file name.
    char name[96] = {};
    if (log && (I == 0 || I == 1) && a) {
        SIZE_T got = 0;
        ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(a), name, sizeof name - 1, &got);
    }
    if constexpr (I == 0 || I == 1) PROJECTL6_STARTUP_ONCE("first Bink open", nullptr);
    const std::uint64_t r = reinterpret_cast<Fn>(originals[I])(a, b, c, d, e, f, g, h, i, j, k, l);
    if constexpr (I == kDoFrame || I == kDoFrameAsyncWait) PROJECTL6_STARTUP_ONCE("first Bink frame", nullptr);
    if constexpr (I == 0 || I == 1) {
        if (r)
            for (auto& c : calls_since_open) c.store(0, std::memory_order_relaxed);
    }
    if constexpr (I == index_of("BinkRegisterFrameBuffers")) {
        if (enabled() && b) probe_handle.store(a), probe_object.store(b - 0x58), keep_looping(b - 0x58);
    }
    // Every logged BinkPause (the title pauses an ended movie every frame: 0x442f398) and BinkSetWillLoop (the first
    // call of each decode, 0x2ef109) shows the gate flags, so the next F9 run says which one keeps the draw off.
    if constexpr (I == index_of("BinkPause") || I == index_of("BinkSetWillLoop")) {
        if (log) dump_movie(kNames[I], a);
        if (enabled()) poll_owner(kNames[I], a);
    }
    if constexpr (marks_ready(I)) {
        if (I != kDoFrameAsyncWait || std::uint32_t(r) != 0)
            if (void (*hook)() = frame_ready_hook.load(std::memory_order_acquire)) hook();
    }
    // A failed open: Bink's own error text (BinkGetError, bound by the title's import or looked up in the DLL).
    if (log && (I == 0 || I == 1) && r == 0) {
        using ErrorFn = const char* (*)();
        static const auto index = index_of("BinkGetError");
        auto error = reinterpret_cast<ErrorFn>(originals[index]);
        if (!error)
            if (HMODULE bink = GetModuleHandleA("Bink2Scarlett.dll"))
                error = reinterpret_cast<ErrorFn>(reinterpret_cast<void*>(GetProcAddress(bink, "BinkGetError")));
        const char* text = error ? error() : nullptr;
        std::fprintf(stderr, "[rt] bink: %s \"%s\" FAILED: %s\n", kNames[I], name,
                     text ? text : "(BinkGetError not available)");
    }
    if (log)
        std::fprintf(stderr, "[rt] bink: %s#%u(0x%llx, 0x%llx, 0x%llx, 0x%llx)%s%s%s -> 0x%llx [tid %lu]\n", kNames[I],
                     n, static_cast<unsigned long long>(a), static_cast<unsigned long long>(b),
                     static_cast<unsigned long long>(c), static_cast<unsigned long long>(d), name[0] ? " \"" : "",
                     name, name[0] ? "\"" : "", static_cast<unsigned long long>(r), GetCurrentThreadId());
    return r;
}

template <std::size_t... I>
constexpr std::array<void*, kCount> make_thunks(std::index_sequence<I...>) {
    return {reinterpret_cast<void*>(&thunk<I>)...};
}

inline bool enabled() {
    static const bool on = [] {
        char v[8] = {};
        return (pl6_env::GetA("PROJECTL6_TRACE_BINK", v, sizeof v) && v[0] == '1') || loop_on();
    }();
    return on;
}

// A Bink entry point: the title's import (when it went through a thunk) or the DLL's export.
inline void* bink_function(const char* name) {
    const std::size_t k = index_of(name);
    if (k < kCount && originals[k]) return originals[k];
    HMODULE bink = GetModuleHandleA("Bink2Scarlett.dll");
    return bink ? reinterpret_cast<void*>(GetProcAddress(bink, name)) : nullptr;
}

// The thunk to bind instead of `target` for an import of `dll`!`name`, or `target` itself.
inline void* wrap(const std::string& dll, const std::string& name, void* target) {
    if (!target || _stricmp(dll.c_str(), "Bink2Scarlett.dll") != 0) return target;
    static const std::array<void*, kCount> thunks = make_thunks(std::make_index_sequence<kCount>{});
    // Without the trace only the frame-ready entry points go through a thunk (frame_ready_hook).
    for (std::size_t k = 0; k < kCount; ++k)
        if (name == kNames[k] && (enabled() || marks_ready(k))) {
            originals[k] = target;
            return thunks[k];
        }
    return target;
}

}  // namespace rt::bink_trace
