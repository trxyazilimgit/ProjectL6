#pragma once

// PROJECTL6_DEBUG_VIEW (diagnostic, default off): instead of the title's plane 0, PresentX shows one of the title's own render
// targets (xbox_present.cpp, through the compose pass: present_compose.comp's flag_debug), scaled to fit the window.
//
//   PROJECTL6_DEBUG_VIEW=depth          the depth-stencil target with the largest area drawn with since the previous present
//                                 (reverse-Z depth as a log2 grey ramp, 0 = dark blue)
//   PROJECTL6_DEBUG_VIEW=largest        the colour target with the most draws since the previous present (presented planes
//                                 excluded)
//   PROJECTL6_DEBUG_VIEW=rt:WxH[:n]     the n-th most recently drawn colour target of that size (rt:1280x720:0, rt:240x136)
//   PROJECTL6_DEBUG_VIEW=all            every target drawn (colour and depth), largest area first, then most draws
//   PROJECTL6_DEBUG_VIEW_SCALE=<f>      colour: value * f (default 1); negative: v * |f| * 0.5 + 0.5 (signed data);
//                                 depth: depth * |f| before the ramp
//
// Keys (polled every 15 ms by a thread of its own, only when PROJECTL6_DEBUG_VIEW is set): F7 the next candidate of the mode,
// F8 the next mode (depth, largest, all, rt (when a size was given), title = the normal image). Each change logs one
// "[rt] debug-view:" line naming what is shown, and the candidate list.
//
// Nothing is held across presents but resource ids: every present looks each id up in the resource table again
// (VulkanPresenter::debug_viewable), so a target the title destroyed simply drops out. No thread_local.

#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include "../d3d12/model/command_list.h"

#include <windows.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace pl6::debug_view {

enum class Mode : int { title = 0, depth, largest, all, rt };

struct Config {
    Mode mode = Mode::title;  // title: off
    std::uint32_t width = 0, height = 0, index = 0;  // rt:WxH:n
    float scale = 1.0f;
};

inline const Config& config() {
    static const Config c = [] {
        Config out;
        char v[64] = {};
        if (!pl6_env::GetA("PROJECTL6_DEBUG_VIEW", v, sizeof v) || !v[0] || v[0] == '0') return out;
        if (!_stricmp(v, "depth")) out.mode = Mode::depth;
        else if (!_stricmp(v, "largest")) out.mode = Mode::largest;
        else if (!_stricmp(v, "all")) out.mode = Mode::all;
        else if (!_strnicmp(v, "rt:", 3)) {
            unsigned w = 0, h = 0, n = 0;
            const int got = std::sscanf(v + 3, "%ux%u:%u", &w, &h, &n);
            if (got >= 2 && w && h) {
                out.mode = Mode::rt;
                out.width = w;
                out.height = h;
                out.index = got >= 3 ? n : 0;
            }
        }
        if (out.mode == Mode::title)
            std::fprintf(stderr, "[rt] debug-view: PROJECTL6_DEBUG_VIEW=%s is not depth, largest, all or rt:WxH[:n]: off\n", v);
        char s[32] = {};
        if (pl6_env::GetA("PROJECTL6_DEBUG_VIEW_SCALE", s, sizeof s)) {
            const float f = float(std::atof(s));
            if (f != 0.0f && f == f) out.scale = f;
        }
        return out;
    }();
    return c;
}

inline bool on() {
    static const bool v = config().mode != Mode::title;
    return v;
}

// Per target: draws since the previous present (`epoch`), and when it was last drawn with (a running sequence).
struct Entry {
    std::uint32_t draws = 0;
    std::uint64_t epoch = 0;
    std::uint64_t seq = 0;
    bool depth = false;
};
struct Table {
    std::mutex mutex;
    std::unordered_map<ResourceId, Entry> entries;
    std::uint64_t epoch = 1, seq = 0;
};
inline Table& table() {
    static Table t;
    return t;
}

// From record_draw (d3d12/com/d3d12_com.cpp): the targets a draw writes. Only called when on().
inline void note_draw(const TargetView* targets, std::uint32_t count, ResourceId depth) {
    Table& t = table();
    std::lock_guard lock(t.mutex);
    const auto note = [&](ResourceId id, bool is_depth) {
        if (!id) return;
        Entry& e = t.entries[id];
        if (e.epoch != t.epoch) {
            e.epoch = t.epoch;
            e.draws = 0;
        }
        ++e.draws;
        e.seq = ++t.seq;
        e.depth = is_depth;
    };
    for (std::uint32_t k = 0; k < count && k < 8; ++k) note(targets[k].resource, false);
    note(depth, true);
}

struct Candidate {
    ResourceId id;
    std::uint32_t draws;
    std::uint64_t seq;
    bool depth;
};

// At present: the targets drawn with since the previous present (or, when none were, those of the last present that
// had any), and a new epoch. Entries not drawn with for 1000 presents are forgotten.
inline std::vector<Candidate> take_frame() {
    Table& t = table();
    static std::vector<Candidate> last;
    std::vector<Candidate> out;
    std::lock_guard lock(t.mutex);
    for (auto it = t.entries.begin(); it != t.entries.end();) {
        if (it->second.epoch == t.epoch) out.push_back({it->first, it->second.draws, it->second.seq, it->second.depth});
        if (t.epoch - it->second.epoch > 1000) it = t.entries.erase(it);
        else ++it;
    }
    ++t.epoch;
    if (out.empty()) return last;
    last = out;
    return out;
}

// F7 / F8 presses since the start (a watcher thread, started by the first call).
struct Keys {
    std::atomic<std::uint32_t> next{0}, mode{0};
};
inline Keys& keys() {
    static Keys k;
    static const bool started = [] {
        std::thread([] {
            bool was7 = false, was8 = false;
            for (;;) {
                const bool d7 = (GetAsyncKeyState(VK_F7) & 0x8000) != 0;
                const bool d8 = (GetAsyncKeyState(VK_F8) & 0x8000) != 0;
                if (d7 && !was7) k.next.fetch_add(1);
                if (d8 && !was8) k.mode.fetch_add(1);
                was7 = d7;
                was8 = d8;
                Sleep(15);
            }
        }).detach();
        return true;
    }();
    (void)started;
    return k;
}

inline const char* mode_name(Mode m) {
    switch (m) {
    case Mode::depth: return "depth";
    case Mode::largest: return "largest";
    case Mode::all: return "all";
    case Mode::rt: return "rt";
    default: return "title";
    }
}

}  // namespace pl6::debug_view
