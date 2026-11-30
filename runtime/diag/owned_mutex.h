#pragma once

// A std::mutex that remembers which thread holds it and since when, for the hang dump: a dump taken while threads
// queue up on a lock names the holder (run 53b/55: the warm-up's driver lock, the title's allocations behind it).
// Same interface as std::mutex (lock_guard, unique_lock and scoped_lock take it); two relaxed stores per lock.
//
// PROJECTL6_LOCK_HOLDS (default on; =0 off): a mutex constructed with a name (title_window, xmem, staging) logs every
// hold of PROJECTL6_LOCK_HOLDS_MS (default 100) ms or more with the holder's thread and where it was taken, as an offset
// into projectl6rt.exe (symbolize with the pdb): the first 32 per mutex, then at powers of two. Nothing else changes.

#include "../pl6_env.h"  // PROJECT L6: the single read point for environment switches
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <shared_mutex>
#include <string>

#ifdef _WIN32
#include <intrin.h>
extern "C" __declspec(dllimport) unsigned long __stdcall GetCurrentThreadId(void);
extern "C" struct _IMAGE_DOS_HEADER __ImageBase;
#endif

namespace pl6 {

inline unsigned long current_thread_id() {
#ifdef _WIN32
    return GetCurrentThreadId();
#else
    return 0;
#endif
}

inline std::uint64_t owned_mutex_now_ms() {
    return std::uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count());
}

// PROJECTL6_LOCK_HOLDS: the hold, in ms, from which a named mutex logs (0: off).
inline std::uint64_t owned_mutex_hold_ms() {
    static const std::uint64_t ms = [] {
        const char* on = pl6_env::getenv("PROJECTL6_LOCK_HOLDS");
        if (on && on[0] == '0') return std::uint64_t(0);
        const char* v = pl6_env::getenv("PROJECTL6_LOCK_HOLDS_MS");
        const unsigned long n = v && *v ? std::strtoul(v, nullptr, 10) : 100ul;
        return std::uint64_t(n ? n : 100ul);
    }();
    return ms;
}

class OwnedMutex {
public:
    OwnedMutex() = default;
    explicit OwnedMutex(const char* name) : name_(name) {}
    OwnedMutex(const OwnedMutex&) = delete;
    OwnedMutex& operator=(const OwnedMutex&) = delete;

    // Not inlined, so _ReturnAddress is the caller's site (PROJECTL6_LOCK_HOLDS).
#ifdef _WIN32
    __declspec(noinline)
#endif
    void lock() {
        mutex_.lock();
        took();
#ifdef _WIN32
        if (name_) site_ = _ReturnAddress();
#endif
    }
#ifdef _WIN32
    __declspec(noinline)
#endif
    bool try_lock() {
        if (!mutex_.try_lock()) return false;
        took();
#ifdef _WIN32
        if (name_) site_ = _ReturnAddress();
#endif
        return true;
    }
    void unlock() {
        if (!name_) {
            owner_.store(0, std::memory_order_relaxed);
            mutex_.unlock();
            return;
        }
        const std::uint64_t since = since_ms_.load(std::memory_order_relaxed), now = owned_mutex_now_ms();
        const unsigned long tid = owner_.load(std::memory_order_relaxed);
        const void* site = site_;
        owner_.store(0, std::memory_order_relaxed);
        mutex_.unlock();
        const std::uint64_t limit = owned_mutex_hold_ms();
        if (limit && now >= since + limit) note_hold(now - since, tid, site);
    }

    unsigned long owner() const { return owner_.load(std::memory_order_relaxed); }

    // "name: free" or "name: held by tid T for N ms", for a dump.
    std::string describe(const char* name) const {
        const unsigned long tid = owner();
        char line[160];
        if (!tid) {
            std::snprintf(line, sizeof line, "%s: free\n", name);
        } else {
            const std::uint64_t since = since_ms_.load(std::memory_order_relaxed), now = owned_mutex_now_ms();
            std::snprintf(line, sizeof line, "%s: held by tid %lu for %llu ms\n", name, tid,
                          static_cast<unsigned long long>(now > since ? now - since : 0));
        }
        return line;
    }

private:
    void note_hold(std::uint64_t held, unsigned long tid, const void* site) {
        const unsigned n = holds_.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n > 32 && (n & (n - 1)) != 0) return;
        std::uintptr_t offset = 0;
#ifdef _WIN32
        offset = reinterpret_cast<std::uintptr_t>(site) - reinterpret_cast<std::uintptr_t>(&__ImageBase);
#endif
        std::fprintf(stderr, "[rt] PROJECTL6_LOCK_HOLDS: %s held %llu ms (#%u) by tid %lu, taken at projectl6rt+0x%llx\n", name_,
                     static_cast<unsigned long long>(held), n, tid, static_cast<unsigned long long>(offset));
    }

    void took() {
        since_ms_.store(owned_mutex_now_ms(), std::memory_order_relaxed);
        owner_.store(current_thread_id(), std::memory_order_relaxed);
    }

    std::mutex mutex_;
    std::atomic<unsigned long> owner_{0};
    std::atomic<std::uint64_t> since_ms_{0};
    const char* name_ = nullptr;   // PROJECTL6_LOCK_HOLDS: set for the mutexes whose holds are logged
    const void* site_ = nullptr;   // where the holder took it (written under the lock)
    std::atomic<unsigned> holds_{0};
};

#ifdef _WIN32
#define PROJECTL6_CALLER_SITE() _ReturnAddress()
#define PROJECTL6_NOINLINE __declspec(noinline)
#else
#define PROJECTL6_CALLER_SITE() nullptr
#define PROJECTL6_NOINLINE
#endif

inline std::uintptr_t owned_mutex_offset(const void* site) {
#ifdef _WIN32
    return site ? reinterpret_cast<std::uintptr_t>(site) - reinterpret_cast<std::uintptr_t>(&__ImageBase) : 0;
#else
    return reinterpret_cast<std::uintptr_t>(site);
#endif
}

// PROJECTL6_LOCK_HOLDS for a reader-writer lock (VulkanContext::resource_mutex_): a std::shared_mutex that remembers its
// writer and up to kReaders readers (thread, since, site). A hold of PROJECTL6_LOCK_HOLDS_MS or more is logged as for
// OwnedMutex; a contended wait of twice that is logged with the holders seen when it began (the writer, or the
// readers a queued writer waits behind). With PROJECTL6_LOCK_HOLDS=0 it is the std::shared_mutex and three stores.
class WatchedSharedMutex {
public:
    explicit WatchedSharedMutex(const char* name) : name_(name) {}
    WatchedSharedMutex(const WatchedSharedMutex&) = delete;
    WatchedSharedMutex& operator=(const WatchedSharedMutex&) = delete;

    PROJECTL6_NOINLINE void lock() {
        const void* site = PROJECTL6_CALLER_SITE();
        if (!mutex_.try_lock()) {
            Snapshot seen;
            const std::uint64_t from = watching() ? snapshot(seen) : 0;
            mutex_.lock();
            if (from) waited(from, true, site, seen);
        }
        writer_since_.store(owned_mutex_now_ms(), std::memory_order_relaxed);
        writer_site_.store(site, std::memory_order_relaxed);
        writer_.store(current_thread_id(), std::memory_order_relaxed);
    }
    PROJECTL6_NOINLINE bool try_lock() {
        if (!mutex_.try_lock()) return false;
        writer_since_.store(owned_mutex_now_ms(), std::memory_order_relaxed);
        writer_site_.store(PROJECTL6_CALLER_SITE(), std::memory_order_relaxed);
        writer_.store(current_thread_id(), std::memory_order_relaxed);
        return true;
    }
    void unlock() {
        const std::uint64_t since = writer_since_.load(std::memory_order_relaxed);
        const unsigned long tid = writer_.load(std::memory_order_relaxed);
        const void* site = writer_site_.load(std::memory_order_relaxed);
        writer_.store(0, std::memory_order_relaxed);
        mutex_.unlock();
        held(since, tid, site, true);
    }

    PROJECTL6_NOINLINE void lock_shared() {
        const void* site = PROJECTL6_CALLER_SITE();
        if (!mutex_.try_lock_shared()) {
            Snapshot seen;
            const std::uint64_t from = watching() ? snapshot(seen) : 0;
            mutex_.lock_shared();
            if (from) waited(from, false, site, seen);
        }
        enter_reader(site);
    }
    PROJECTL6_NOINLINE bool try_lock_shared() {
        if (!mutex_.try_lock_shared()) return false;
        enter_reader(PROJECTL6_CALLER_SITE());
        return true;
    }
    void unlock_shared() {
        std::uint64_t since = 0;
        const void* site = nullptr;
        const unsigned long me = watching() ? current_thread_id() : 0;
        if (me)
            for (auto& r : readers_)
                if (r.tid.load(std::memory_order_relaxed) == me) {
                    since = r.since.load(std::memory_order_relaxed);
                    site = r.site.load(std::memory_order_relaxed);
                    r.tid.store(0, std::memory_order_release);
                    break;
                }
        mutex_.unlock_shared();
        if (since) held(since, me, site, false);
    }

    unsigned long owner() const { return writer_.load(std::memory_order_relaxed); }

private:
    static constexpr int kReaders = 16;
    struct Reader {
        std::atomic<unsigned long> tid{0};
        std::atomic<std::uint64_t> since{0};
        std::atomic<const void*> site{nullptr};
    };
    struct Snapshot {
        unsigned long writer = 0;
        std::uint64_t writer_since = 0;
        const void* writer_site = nullptr;
        unsigned long reader[4] = {};
        std::uint64_t reader_since[4] = {};
        const void* reader_site[4] = {};
        int readers = 0;
    };

    static bool watching() { return owned_mutex_hold_ms() != 0; }
    void enter_reader(const void* site) {
        if (!watching()) return;
        const unsigned long me = current_thread_id();
        for (auto& r : readers_) {
            unsigned long expected = 0;
            if (r.tid.load(std::memory_order_relaxed) == 0 &&
                r.tid.compare_exchange_strong(expected, me, std::memory_order_acquire)) {
                r.since.store(owned_mutex_now_ms(), std::memory_order_relaxed);
                r.site.store(site, std::memory_order_relaxed);
                return;
            }
        }
    }
    std::uint64_t snapshot(Snapshot& s) const {
        s.writer = writer_.load(std::memory_order_relaxed);
        s.writer_since = writer_since_.load(std::memory_order_relaxed);
        s.writer_site = writer_site_.load(std::memory_order_relaxed);
        for (const auto& r : readers_) {
            const unsigned long tid = r.tid.load(std::memory_order_relaxed);
            if (!tid || s.readers >= 4) continue;
            s.reader[s.readers] = tid;
            s.reader_since[s.readers] = r.since.load(std::memory_order_relaxed);
            s.reader_site[s.readers] = r.site.load(std::memory_order_relaxed);
            ++s.readers;
        }
        return owned_mutex_now_ms() | 1;  // never 0
    }
    void waited(std::uint64_t from, bool exclusive, const void* site, const Snapshot& s) {
        const std::uint64_t now = owned_mutex_now_ms(), limit = 2 * owned_mutex_hold_ms();
        if (now < from + limit) return;
        const unsigned n = waits_.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n > 32 && (n & (n - 1)) != 0) return;
        char readers[320] = {};
        int at = 0;
        for (int i = 0; i < s.readers && at < int(sizeof readers) - 80; ++i)
            at += std::snprintf(readers + at, sizeof readers - at, " tid %lu (%llu ms, projectl6rt+0x%llx)", s.reader[i],
                                static_cast<unsigned long long>(
                                    from > s.reader_since[i] ? from - s.reader_since[i] : 0),
                                static_cast<unsigned long long>(owned_mutex_offset(s.reader_site[i])));
        std::fprintf(stderr, "[rt] PROJECTL6_LOCK_HOLDS: %s %s wait of %llu ms (#%u) by tid %lu at projectl6rt+0x%llx; when it "
                     "began: writer tid %lu (%llu ms, projectl6rt+0x%llx), readers%s\n", name_,
                     exclusive ? "exclusive" : "shared", static_cast<unsigned long long>(now - from), n,
                     current_thread_id(), static_cast<unsigned long long>(owned_mutex_offset(site)), s.writer,
                     static_cast<unsigned long long>(s.writer && from > s.writer_since ? from - s.writer_since : 0),
                     static_cast<unsigned long long>(owned_mutex_offset(s.writer_site)), s.readers ? readers : " none");
    }
    void held(std::uint64_t since, unsigned long tid, const void* site, bool exclusive) {
        const std::uint64_t limit = owned_mutex_hold_ms();
        if (!limit || !since) return;
        const std::uint64_t now = owned_mutex_now_ms();
        if (now < since + limit) return;
        const unsigned n = holds_.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n > 32 && (n & (n - 1)) != 0) return;
        std::fprintf(stderr, "[rt] PROJECTL6_LOCK_HOLDS: %s held %s %llu ms (#%u) by tid %lu, taken at projectl6rt+0x%llx\n",
                     name_, exclusive ? "exclusively" : "shared", static_cast<unsigned long long>(now - since), n, tid,
                     static_cast<unsigned long long>(owned_mutex_offset(site)));
    }

    std::shared_mutex mutex_;
    const char* name_;
    std::atomic<unsigned long> writer_{0};
    std::atomic<std::uint64_t> writer_since_{0};
    std::atomic<const void*> writer_site_{nullptr};
    Reader readers_[kReaders];
    std::atomic<unsigned> holds_{0}, waits_{0};
};

}  // namespace pl6
