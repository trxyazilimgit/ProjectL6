// title_clock: the title's QueryPerformanceCounter and GetTickCount64 (PROJECTL6_WAIT_HOLD, xbox/wait_hold.h).
//
// The retail executable (build A) reads time through api-ms-win-core-profile-l1-1-0!QueryPerformanceCounter and
// QueryPerformanceFrequency, api-ms-win-core-sysinfo-l1-1-0!GetTickCount64, GetSystemTime, GetSystemTimeAsFileTime,
// GetLocalTime and api-ms-win-core-sysinfo-l1-2-0!GetSystemTimePreciseAsFileTime (dumpbin /imports; MFPlat's
// MFGetSystemTime besides). The two interval clocks are bound here, for every module the loader maps (the kernel32
// names too, for bundled DLLs that import them from there): real time less the time held so far, frozen during a
// hold (wait_hold::title_qpc / title_tick). The frequency and the wall-clock reads stay the host's. With
// PROJECTL6_WAIT_HOLD=0 or PROJECTL6_WAIT_HOLD_CLOCK=0 both answer the host's value unchanged.
#include <windows.h>

#include "../loader/shims.h"
#include "wait_hold.h"

namespace rt::title_clock {
namespace {

BOOL WINAPI TitleQueryPerformanceCounter(LARGE_INTEGER* out) {
    if (!out) {
        SetLastError(ERROR_NOACCESS);
        return FALSE;
    }
    out->QuadPart = pl6::wait_hold::title_qpc();
    return TRUE;
}

ULONGLONG WINAPI TitleGetTickCount64() { return pl6::wait_hold::title_tick(); }

#define ENTRY(dll, name, fn) {dll, name, reinterpret_cast<void*>(&fn)}
SHIM_TABLE(title_clock,
    ENTRY("api-ms-win-core-profile-l1-1-0.dll", "QueryPerformanceCounter", TitleQueryPerformanceCounter),
    ENTRY("kernel32.dll", "QueryPerformanceCounter", TitleQueryPerformanceCounter),
    ENTRY("kernelbase.dll", "QueryPerformanceCounter", TitleQueryPerformanceCounter),
    ENTRY("api-ms-win-core-sysinfo-l1-1-0.dll", "GetTickCount64", TitleGetTickCount64),
    ENTRY("api-ms-win-core-sysinfo-l1-2-0.dll", "GetTickCount64", TitleGetTickCount64),
    ENTRY("kernel32.dll", "GetTickCount64", TitleGetTickCount64),
    ENTRY("kernelbase.dll", "GetTickCount64", TitleGetTickCount64));
#undef ENTRY

}  // namespace
}  // namespace rt::title_clock
