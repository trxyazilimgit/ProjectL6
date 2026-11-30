// Memory guard for shader pipeline compiles. The driver's peak for a compute module grows with its size (run 50:
// about 14 GB for 3.5 million words, some 4 KiB a word; a module of a million words some 4 GB for 110-160 s), so a
// compile starts only while the estimates of the ones under way plus its own stay in a budget and the free physical
// memory stays over a floor plus its estimate. One compile always runs: alone, it starts whatever its estimate.
//
//   PROJECTL6_COMPILE_MEM_MB   the budget (default three quarters of the physical memory: 12 GiB on 16 GB, 48 on 64);
//                            PROJECTL6_PRECOMPILE_MEM_MB is read too, for projectl6rt --precompile
//   PROJECTL6_COMPILE_FREE_MB  the free floor (default an eighth of the physical memory, at least 2 GiB);
//                            PROJECTL6_PRECOMPILE_FREE_MB is read too
//
// Admission is in turn (a large compile is not passed by small ones for ever), except that an urgent one (a
// submission needs it now) goes before every waiting one that is not.
//
// projectl6rt --precompile (precompile_mode() set before the guard is first used): the estimate is 2 KiB a word, not 4
// (2026-11-28 precompile of 1.2M-word modules: 10 under way held ~14.5 GB working set / 16 GB committed with ~6 GB
// of baseline, i.e. <= 1.7 KiB a word at their peak; the 4 KiB estimate filled the 48 GB budget with 10 of them
// while 34 GB stayed free), and a headroom test on measured memory is added: a compile starts only while the free
// physical memory covers the floor, its own estimate and what the compiles under way are still expected to take
// (their estimates less what the process's committed memory grew since they started). So 14-16 giants run at once
// on 64 GB, and an estimate that is too low is caught by the measured free memory.
//   PROJECTL6_COMPILE_BYTES_PER_WORD  the estimate per SPIR-V word (default 4096; 2048 in --precompile)
//   PROJECTL6_COMPILE_HEADROOM=0/1    the measured headroom test (default on in --precompile only)
#pragma once

#include "../../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

namespace pl6::compile_memory {

// Compute pipeline compiles queued or under way (LazyComputeWorkers, a submission's prebuild_compute): the window
// title shows them while the title is not presenting. A pipeline in both is counted twice: an estimate.
inline std::atomic<int>& pending() {
    static std::atomic<int> count{0};
    return count;
}

class Guard {
public:
    class Ticket {
    public:
        Ticket() = default;
        Ticket(const Ticket&) = delete;
        Ticket& operator=(const Ticket&) = delete;
        ~Ticket() { release(); }
        void release() {
            if (guard_) guard_->give_back(bytes_);
            guard_ = nullptr;
        }

    private:
        friend class Guard;
        Guard* guard_ = nullptr;
        std::uint64_t bytes_ = 0;
    };

    static Guard& get() {
        static Guard* guard = new Guard;  // never destroyed: detached compile threads use it to the end
        return *guard;
    }

    // Set by projectl6rt --precompile before the guard is first used (Guard::get()).
    static std::atomic<bool>& precompile_mode() {
        static std::atomic<bool> on{false};
        return on;
    }

    std::uint64_t estimate(std::size_t words) const {
        return std::max<std::uint64_t>(std::uint64_t(256) << 20, std::uint64_t(words) * bytes_per_word_);
    }

    static std::uint64_t available_physical() {
        MEMORYSTATUSEX status{sizeof status};
        return GlobalMemoryStatusEx(&status) ? std::uint64_t(status.ullAvailPhys) : ~std::uint64_t(0);
    }

    // The process's committed private bytes (0 when it cannot be read).
    static std::uint64_t committed() {
        PROCESS_MEMORY_COUNTERS_EX pmc{};
        pmc.cb = sizeof pmc;
        return K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc),
                                       sizeof pmc)
                   ? std::uint64_t(pmc.PrivateUsage)
                   : 0;
    }

    // What the compiles under way are still expected to take: their estimates less the committed growth since the
    // first of them started (headroom test only). Under mutex_.
    std::uint64_t unrealised_locked() {
        if (!running_) return 0;
        const std::uint64_t now = committed();
        if (now && now < base_committed_) base_committed_ = now;  // memory went back: measure from there
        const std::uint64_t grown = now > base_committed_ ? now - base_committed_ : 0;
        return in_flight_ > grown ? in_flight_ - grown : 0;
    }

    // Blocks until a compile of `words` may start. `urgent` (optional) is read again while waiting: a waiter made
    // urgent meanwhile goes first from then on.
    void reserve(Ticket& ticket, std::size_t words, const std::string& name, const std::atomic<bool>* urgent) {
        const std::uint64_t need = estimate(words);
        std::unique_lock lock(mutex_);
        const std::uint64_t turn = turn_next_++;
        bool told = false, counted_urgent = false;
        for (;;) {
            const bool now_urgent = urgent && urgent->load(std::memory_order_relaxed);
            if (now_urgent && !counted_urgent) {
                counted_urgent = true;
                ++urgent_waiting_;
            }
            const bool my_turn = now_urgent || (turn == turn_serving_ && !urgent_waiting_);
            const std::uint64_t ahead = headroom_ ? unrealised_locked() : 0;
            const bool fits =
                !running_ || (in_flight_ + need <= budget_ && available_physical() >= floor_ + need + ahead);
            if (my_turn && fits) break;
            if (my_turn && !told) {
                told = true;
                waits_.fetch_add(1, std::memory_order_relaxed);
                std::fprintf(stderr, "[rt] pso: compile of %s (%zu words, ~%llu MiB%s) waits for memory: %u under way, "
                                     "~%llu MiB of %llu MiB, %llu MiB free, ~%llu MiB still to come for those under "
                                     "way\n",
                             name.c_str(), words, (unsigned long long)(need >> 20), now_urgent ? ", needed now" : "",
                             running_, (unsigned long long)(in_flight_ >> 20), (unsigned long long)(budget_ >> 20),
                             (unsigned long long)(available_physical() >> 20), (unsigned long long)(ahead >> 20));
            }
            freed_.wait_for(lock, std::chrono::seconds(1));  // free memory changes without a notify
        }
        if (!running_) base_committed_ = committed();
        if (counted_urgent) --urgent_waiting_;
        // A non-urgent turn is used up when it is admitted; an urgent one that came early leaves its turn to be
        // skipped when it comes up.
        if (turn == turn_serving_) ++turn_serving_;
        else skipped_.push_back(turn);
        while (!skipped_.empty()) {
            const auto it = std::find(skipped_.begin(), skipped_.end(), turn_serving_);
            if (it == skipped_.end()) break;
            skipped_.erase(it);
            ++turn_serving_;
        }
        in_flight_ += need;
        ++running_;
        lock.unlock();
        freed_.notify_all();
        ticket.release();
        ticket.guard_ = this;
        ticket.bytes_ = need;
    }

    std::uint64_t budget() const { return budget_; }
    std::uint64_t bytes_per_word() const { return bytes_per_word_; }
    unsigned running() {
        std::lock_guard lock(mutex_);
        return running_;
    }
    std::uint64_t floor() const { return floor_; }
    std::size_t waits() const { return waits_.load(std::memory_order_relaxed); }

private:
    Guard() {
        // From the machine's memory: the budget three quarters of it, the floor an eighth (at least 2 GiB). The live
        // test (free physical memory over the floor plus the estimate) is what limits while the game uses memory.
        MEMORYSTATUSEX status{sizeof status};
        const std::uint64_t total =
            GlobalMemoryStatusEx(&status) ? std::uint64_t(status.ullTotalPhys) : std::uint64_t(16) << 30;
        budget_ = total / 4 * 3;
        floor_ = std::max<std::uint64_t>(std::uint64_t(2) << 30, total / 8);
        char v[32] = {};
        for (const char* name : {"PROJECTL6_PRECOMPILE_MEM_MB", "PROJECTL6_COMPILE_MEM_MB"})
            if (pl6_env::GetA(name, v, sizeof v) && std::strtoull(v, nullptr, 10))
                budget_ = std::strtoull(v, nullptr, 10) << 20;
        for (const char* name : {"PROJECTL6_PRECOMPILE_FREE_MB", "PROJECTL6_COMPILE_FREE_MB"})
            if (pl6_env::GetA(name, v, sizeof v)) floor_ = std::strtoull(v, nullptr, 10) << 20;
        const bool precompile = precompile_mode().load();
        bytes_per_word_ = precompile ? 2048 : 4096;
        if (pl6_env::GetA("PROJECTL6_COMPILE_BYTES_PER_WORD", v, sizeof v) && std::strtoull(v, nullptr, 10))
            bytes_per_word_ = std::clamp<std::uint64_t>(std::strtoull(v, nullptr, 10), 256, 65536);
        headroom_ = precompile;
        if (pl6_env::GetA("PROJECTL6_COMPILE_HEADROOM", v, sizeof v)) headroom_ = v[0] == '1';
        std::fprintf(stderr, "[rt] pso: compile memory guard: budget %llu MiB, free floor %llu MiB, of %llu MiB "
                             "physical (PROJECTL6_COMPILE_MEM_MB, PROJECTL6_COMPILE_FREE_MB); estimate %llu bytes a word "
                             "(PROJECTL6_COMPILE_BYTES_PER_WORD), measured headroom test %s (PROJECTL6_COMPILE_HEADROOM)\n",
                     (unsigned long long)(budget_ >> 20), (unsigned long long)(floor_ >> 20),
                     (unsigned long long)(total >> 20), (unsigned long long)bytes_per_word_, headroom_ ? "on" : "off");
    }
    void give_back(std::uint64_t bytes) {
        {
            std::lock_guard lock(mutex_);
            in_flight_ -= bytes;
            --running_;
        }
        freed_.notify_all();
    }

    std::mutex mutex_;
    std::condition_variable freed_;
    std::uint64_t budget_ = 0, floor_ = 0, in_flight_ = 0;
    std::uint64_t bytes_per_word_ = 4096, base_committed_ = 0;
    bool headroom_ = false;
    unsigned running_ = 0, urgent_waiting_ = 0;
    std::uint64_t turn_next_ = 0, turn_serving_ = 0;
    std::vector<std::uint64_t> skipped_;
    std::atomic<std::size_t> waits_{0};
};

}  // namespace pl6::compile_memory
