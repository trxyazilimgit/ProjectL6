#pragma once
// Part of the d3d12_com translation unit: included once, by d3d12/com/d3d12_com.cpp (a pure move out of the
// former shims/d3d12_com.cpp; it relies on the includes and declarations before it there).

namespace rt::d3d12 {
namespace {

// ---- Console GPU memory waits (PROJECTL6_MEMORY_WAITS, default on; =0 drops them as before) ----------------------
// The console list's slot 74 makes the GPU wait until a word of the title's memory is >= a value, and slot 71 writes
// such words at the GPU's bottom of pipe (diag/diag_list_probe.cpp). Vulkan has no wait on memory. Here every slot-71
// write a queue submits also signals a timeline semaphore of its own (one per word and writing queue, one step per
// write), and a slot-74 wait whose value is not in memory yet, but comes from a write already recorded on some queue
// (submitted, held, or earlier in this very batch), cuts the list there: what follows waits on that write's step.
// Run 101 had lib_cs_01462 read indirect records no producer had written yet (the args read before the wait that
// guarded them). A wait whose value is in memory already, or that no recorded write gives, runs on as before, and so
// does one that would cut through an open query or predication. A wait only ever names a write recorded before it,
// and every queue keeps its order, so the waits cannot form a cycle (no hold needs a release from a later call).
namespace memory_waits {

bool on() {
    static const bool enabled = [] {
        char v[4] = {};
        return !(pl6_env::GetA("PROJECTL6_MEMORY_WAITS", v, sizeof v) && v[0] == '0');
    }();
    return enabled;
}

// The word at `va` of the title's memory (its addresses are this process's), false when it cannot be read.
bool read_word(std::uint64_t va, std::uint32_t& out) {
    __try {
        out = *reinterpret_cast<const volatile std::uint32_t*>(static_cast<std::uintptr_t>(va));
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

struct Write {
    std::uint64_t step;
    std::uint32_t value;
};
// One word as one queue writes it: the semaphore reaches `step` once the write at that step is done.
struct Writer {
    const void* queue = nullptr;
    std::unique_ptr<pl6::VulkanFence> fence;
    std::uint64_t counter = 0;
    std::deque<Write> writes;  // the last 64
};
struct State {
    std::mutex mutex;
    std::unordered_map<std::uint64_t, std::vector<std::unique_ptr<Writer>>> words;
    std::atomic<std::uint64_t> waits{0}, met{0}, chained{0}, unmatched{0}, uncut{0}, other_func{0}, writes{0};
};
// Never destroyed: the semaphores stay valid for submissions in flight at exit.
State& state() {
    static State* s = new State;
    return *s;
}

void report(bool force = false) {
    State& s = state();
    const std::uint64_t n = s.waits.load(std::memory_order_relaxed);
    if (!force && !(n && ((n & (n - 1)) == 0 || n % 8192 == 0))) return;
    std::fprintf(stderr, "[rt] d3d12: memory waits (slot 74, PROJECTL6_MEMORY_WAITS): %llu seen; %llu met in memory, "
                 "%llu chained to a recorded write (honoured), %llu with no write recorded that gives the value (run "
                 "on), %llu not cut (a query or predication open), %llu other compare functions; %llu slot-71 writes "
                 "signalled\n",
                 static_cast<unsigned long long>(n), static_cast<unsigned long long>(s.met.load()),
                 static_cast<unsigned long long>(s.chained.load()), static_cast<unsigned long long>(s.unmatched.load()),
                 static_cast<unsigned long long>(s.uncut.load()), static_cast<unsigned long long>(s.other_func.load()),
                 static_cast<unsigned long long>(s.writes.load()));
}

// The earliest recorded write to `va` that gives `value` and has not completed: its semaphore and step. State mutex
// held.
bool pending_writer(State& s, std::uint64_t va, std::uint32_t value, VkSemaphore& semaphore, std::uint64_t& step) {
    const auto it = s.words.find(va);
    if (it == s.words.end()) return false;
    bool found = false;
    for (const auto& w : it->second) {
        if (!w->fence || !w->fence->semaphore()) continue;
        const std::uint64_t done = w->fence->completed();
        for (const Write& write : w->writes) {
            if (write.step <= done || write.value < value) continue;
            // Across writers the steps are not comparable: the first writer found with one wins.
            if (!found) {
                semaphore = w->fence->semaphore();
                step = write.step;
                found = true;
            }
            break;
        }
        if (found) break;
    }
    return found;
}

}  // namespace memory_waits

}  // namespace
}  // namespace rt::d3d12
