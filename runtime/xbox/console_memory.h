// The memory size a title is told it has: the console's title partition, not the host's RAM.
//
// The retail executable imports GlobalMemoryStatusEx (api-ms-win-core-sysinfo-l1-1-0) and
// XMemGetWorkingSetStatistics, and the runtime used to answer both with the host's physical memory. On a 96 GB
// development PC the title then committed 58 GiB of private memory before the first load finished (hang dump
// 2026-11-26: four 4 GiB and six 2 GiB reservations of its own, nearly fully committed), where an Xbox Series X
// gives a title 13.5 GiB in all. A 16 GB PC cannot hold that. The console's figure is what the title was sized for,
// so it is reported, capped by the host's RAM: 13.5 GiB for Series X, 7776 MiB for Series S (PROJECTL6_DEVICE_TYPE=6).
// PROJECTL6_APP_MEMORY_MB=<n> overrides it (0: the host's RAM, the old behaviour).
#pragma once

#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <windows.h>

#include <cstdint>
#include <cstdlib>

namespace rt::console_memory {

inline std::uint64_t title_limit() {
    static const std::uint64_t limit = [] {
        MEMORYSTATUSEX ms{sizeof(ms)};
        const std::uint64_t host = GlobalMemoryStatusEx(&ms) && ms.ullTotalPhys ? ms.ullTotalPhys
                                                                                  : (std::uint64_t(12) << 30);
        char v[24] = {};
        if (pl6_env::GetA("PROJECTL6_APP_MEMORY_MB", v, sizeof v)) {
            const unsigned long long mb = std::strtoull(v, nullptr, 10);
            return mb ? (std::uint64_t(mb) << 20) : host;
        }
        char t[16] = {};
        const bool series_s = pl6_env::GetA("PROJECTL6_DEVICE_TYPE", t, sizeof t) && std::atoi(t) == 6;
        // Series X: 10 GiB GPU-optimal + 3.5 GiB standard; Series S: 7776 MiB standard, none GPU-optimal (the
        // figures VIctory (Marvisak) reports as the title's memory).
        const std::uint64_t console = series_s ? (std::uint64_t(7776) << 20) : (std::uint64_t(27) << 29);
        return console < host ? console : host;
    }();
    return limit;
}

}  // namespace rt::console_memory
