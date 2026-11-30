// The title's own top-level window (build A: a title-specific window class, 1920x1080, made with CreateWindowExA
// through ext-ms-win-rtcore-ntuser-window-ansi-l1-1-0 and shown with ShowWindow through
// ext-ms-win-rtcore-ntuser-window-l1-1-0). The runtime presents in its own window (ProjectL6GameWindow, d3d12_xs.cpp,
// pumped on a thread of its own), so the title's window only ever showed as a blank second window; and while the
// title's thread waits minutes for pipeline compiles, Windows ghosts it ("(Not responding)" in its caption, class Ghost) over
// the game window and offers to end the process.
//
// PROJECTL6_TITLE_WINDOW_KEEPALIVE (default on; =0 off):
//   - the title's top-level windows are created without WS_VISIBLE, as tool windows that do not activate, and its
//     ShowWindow calls on them hide them instead: never shown, so never ghosted and never in front. They still exist
//     and get their messages on the title's thread (nothing here pumps them from another thread). Input does not
//     depend on them: gameinput takes any foreground window of this process as focus (foreground_is_ours), which is
//     then ProjectL6GameWindow.
//   - DisableProcessWindowsGhosting() at startup, so a long wait ghosts no window of the process either.
#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

#include "../loader/shims.h"

namespace {

bool keepalive_on() {
    static const bool on = [] {
        char v[4] = {};
        std::size_t len = 0;
        return !(pl6_env::getenv_s(&len, v, "PROJECTL6_TITLE_WINDOW_KEEPALIVE") == 0 && v[0] == '0');
    }();
    return on;
}

std::mutex g_mutex;
std::vector<HWND>* g_title_windows = nullptr;  // never destroyed; under g_mutex

bool is_title_window(HWND hwnd) {
    std::lock_guard lock(g_mutex);
    return g_title_windows && std::find(g_title_windows->begin(), g_title_windows->end(), hwnd) != g_title_windows->end();
}

HWND WINAPI create_window_ex_a(DWORD ex_style, LPCSTR class_name, LPCSTR window_name, DWORD style, int x, int y,
                               int width, int height, HWND parent, HMENU menu, HINSTANCE instance, LPVOID param) {
    const bool top_level = !parent && !(style & WS_CHILD);
    if (!keepalive_on() || !top_level)
        return CreateWindowExA(ex_style, class_name, window_name, style, x, y, width, height, parent, menu, instance,
                               param);
    const HWND hwnd = CreateWindowExA((ex_style | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE) & ~DWORD(WS_EX_APPWINDOW),
                                      class_name, window_name, style & ~DWORD(WS_VISIBLE), x, y, width, height, parent,
                                      menu, instance, param);
    if (hwnd) {
        {
            std::lock_guard lock(g_mutex);
            if (!g_title_windows) g_title_windows = new std::vector<HWND>;
            g_title_windows->push_back(hwnd);
        }
        char name[128] = {};
        if (window_name) std::snprintf(name, sizeof name, "%s", window_name);
        std::fprintf(stderr, "[rt] window: the title's window \"%s\" (%dx%d) is kept hidden: the game shows in "
                             "ProjectL6GameWindow (PROJECTL6_TITLE_WINDOW_KEEPALIVE=0 shows it)\n",
                     name, width, height);
    }
    return hwnd;
}

BOOL WINAPI show_window(HWND hwnd, int command) {
    if (keepalive_on() && command != SW_HIDE && is_title_window(hwnd)) {
        ShowWindow(hwnd, SW_HIDE);
        return FALSE;  // "was hidden"
    }
    return ShowWindow(hwnd, command);
}

// At startup: no window of this process is ghosted while one of its threads waits.
struct NoGhosting {
    NoGhosting() {
        if (keepalive_on()) DisableProcessWindowsGhosting();
    }
} g_no_ghosting;

}  // namespace

SHIM_TABLE(title_window,
    {"ext-ms-win-rtcore-ntuser-window-ansi-l1-1-0.dll", "CreateWindowExA", reinterpret_cast<void*>(&create_window_ex_a)},
    {"ext-ms-win-rtcore-ntuser-window-l1-1-0.dll", "ShowWindow", reinterpret_cast<void*>(&show_window)},
);
