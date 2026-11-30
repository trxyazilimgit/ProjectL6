// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 1321-1921):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: the VA history ring and range table (Pl6VaHistory has a static member, g_pl6_ranges is a global: both stay here), pl6_va_binding, pl6_near_report, pl6_va_history_report; the switches, image-bind records and name helpers are their own translation unit diag_va_history.cpp since phase 2a.
// Preceded by: d3d12/vk/texture_registry_early.inc.
struct Pl6VaHistory {
    static constexpr std::size_t kRing = std::size_t(1) << 18;  // run 189: 466k events, 131072 spanned 82 s; this ~160 s
    std::mutex mutex;
    std::vector<Pl6VaEvent> ring;
    std::uint64_t count = 0;
};
static Pl6VaHistory& pl6_va_history() {
    static Pl6VaHistory h;
    return h;
}
// PROJECTL6_DESTROYED (with PROJECTL6_VA_HISTORY): the device range of each buffer, image and memory object by its handle, from
// the same reports, so a destroy can be filed with the range it held. Fixed size (1 << 16 slots, open addressing over
// 32 probes, the oldest probed slot overwritten when all are taken), filled under the history's leaf lock: no
// allocation in the driver's callback. A handle the driver reuses is overwritten by its new bind.
struct Pl6Range {
    std::uint64_t handle, base, size;
    ULONGLONG tick;
    ULONGLONG gone = 0;           // PROJECTL6_NEAR: when its range was last unbound (0: bound now)
    std::uint32_t object_type = 0;
};
static constexpr std::size_t kPl6Ranges = std::size_t(1) << 16;
static Pl6Range g_pl6_ranges[kPl6Ranges];
static std::size_t pl6_range_home(std::uint64_t handle) {
    return std::size_t(((handle >> 4) * 0x9E3779B97F4A7C15ull) >> 48) & (kPl6Ranges - 1);
}
static void pl6_range_put_locked(std::uint64_t handle, std::uint64_t base, std::uint64_t size, ULONGLONG tick,
                                 std::uint32_t object_type = 0) {
    if (!handle) return;
    const std::size_t home = pl6_range_home(handle);
    std::size_t victim = home;
    for (std::size_t k = 0; k < 32; ++k) {
        Pl6Range& r = g_pl6_ranges[(home + k) & (kPl6Ranges - 1)];
        if (r.handle == handle || !r.handle) {
            r = {handle, base, size, tick, 0, object_type};
            return;
        }
        if (r.tick < g_pl6_ranges[victim].tick) victim = (home + k) & (kPl6Ranges - 1);
    }
    g_pl6_ranges[victim] = {handle, base, size, tick, 0, object_type};
}
// PROJECTL6_NEAR: an unbind marks the handle's range gone (kept for the fault report: what was there, and since when).
static void pl6_range_gone_locked(std::uint64_t handle, std::uint64_t base, ULONGLONG tick) {
    if (!handle) return;
    const std::size_t home = pl6_range_home(handle);
    for (std::size_t k = 0; k < 32; ++k) {
        Pl6Range& r = g_pl6_ranges[(home + k) & (kPl6Ranges - 1)];
        if (r.handle == handle && r.base == base) {
            r.gone = tick;
            return;
        }
    }
}
// The range the last bind of `handle` reported (false: none kept).
static bool pl6_range_of(std::uint64_t handle, std::uint64_t& base, std::uint64_t& size) {
    if (!handle) return false;
    Pl6VaHistory& h = pl6_va_history();
    std::lock_guard lock(h.mutex);
    const std::size_t home = pl6_range_home(handle);
    for (std::size_t k = 0; k < 32; ++k) {
        const Pl6Range& r = g_pl6_ranges[(home + k) & (kPl6Ranges - 1)];
        if (r.handle != handle) continue;
        base = r.base;
        size = r.size;
        return true;
    }
    return false;
}
static VKAPI_ATTR VkBool32 VKAPI_CALL pl6_va_binding(VkDebugUtilsMessageSeverityFlagBitsEXT,
                                                       VkDebugUtilsMessageTypeFlagsEXT types,
                                                       const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    if (!(types & VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT) || !data) return VK_FALSE;
    const VkDeviceAddressBindingCallbackDataEXT* b = nullptr;
    for (auto* p = static_cast<const VkBaseInStructure*>(data->pNext); p; p = p->pNext)
        if (p->sType == VK_STRUCTURE_TYPE_DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT) {
            b = reinterpret_cast<const VkDeviceAddressBindingCallbackDataEXT*>(p);
            break;
        }
    if (!b) return VK_FALSE;
    Pl6VaEvent e{b->baseAddress,
                       b->size,
                       data->objectCount && data->pObjects ? data->pObjects[0].objectHandle : 0,
                       GetTickCount64(),
                       data->objectCount && data->pObjects ? std::uint32_t(data->pObjects[0].objectType) : 0u,
                       std::uint8_t(b->bindingType == VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT),
                       std::uint8_t((b->flags & VK_DEVICE_ADDRESS_BINDING_INTERNAL_OBJECT_BIT_EXT) != 0)};
    // PROJECTL6_VA_HISTORY_STACK: this thread's return addresses, taken outside the lock (it walks only this stack).
    static const bool stack = pl6_on("PROJECTL6_VA_HISTORY_STACK");
    if (stack) {
        e.thread = GetCurrentThreadId();
        e.frame_count = std::uint8_t(RtlCaptureStackBackTrace(1, kPl6VaFrames, e.frames, nullptr));
    }
    // A leaf lock: the driver calls this on any thread from inside any Vulkan call, so it takes no other lock,
    // calls no Vulkan and allocates nothing (the ring is sized when the messenger is made).
    Pl6VaHistory& h = pl6_va_history();
    std::lock_guard lock(h.mutex);
    if (h.ring.empty()) return VK_FALSE;
    h.ring[std::size_t(h.count++ % Pl6VaHistory::kRing)] = e;
    if (!e.unbind && !e.internal &&
        (e.object_type == VK_OBJECT_TYPE_BUFFER || e.object_type == VK_OBJECT_TYPE_IMAGE ||
         e.object_type == VK_OBJECT_TYPE_DEVICE_MEMORY))
        pl6_range_put_locked(e.handle, e.base, e.size, e.tick, e.object_type);
    else if (e.unbind && !e.internal &&
             (e.object_type == VK_OBJECT_TYPE_BUFFER || e.object_type == VK_OBJECT_TYPE_IMAGE ||
              e.object_type == VK_OBJECT_TYPE_DEVICE_MEMORY))
        pl6_range_gone_locked(e.handle, e.base, e.tick);
    return VK_FALSE;
}
// PROJECTL6_NEAR (with PROJECTL6_VA_HISTORY and PROJECTL6_IMAGE_BIND_SHORT): for a faulting data address, every buffer, image and
// memory range the handle table holds at it (bound now or unbound, and when), and the 3 nearest bound now below it
// (by their end) and above it (by their start), with distances; an image, or the memory an image was bound to, with
// its create info and requirements. The handle table outlives the event ring (one slot per handle, not per event).
// Fault report only: copies the table (3 MiB) and may allocate.
static void pl6_near_report(std::uint64_t at) {
    std::vector<Pl6Range> table(kPl6Ranges);
    {
        Pl6VaHistory& h = pl6_va_history();
        std::lock_guard lock(h.mutex);
        if (h.ring.empty()) return;
        std::copy(std::begin(g_pl6_ranges), std::end(g_pl6_ranges), table.begin());
    }
    const ULONGLONG now = GetTickCount64();
    // T0: when the longest-running command buffer began executing (PROJECTL6_GPU_SLOW's watchdog); the faulting access was
    // at or after it, and what holds the address now may have come later.
    const std::uint64_t age = pl6::gpu_times::oldest_running_age_ms();
    const ULONGLONG t0 = age && age < now ? now - age : 0;
    const std::uint64_t recorded_age = pl6::gpu_times::oldest_running_recorded_age_ms();
    const ULONGLONG recorded = recorded_age && recorded_age < now ? now - recorded_age : 0;
    const auto rel = [&](ULONGLONG tick, char* out, std::size_t n) {
        if (!t0) out[0] = 0;
        else if (tick <= t0) std::snprintf(out, n, " (%llu ms BEFORE T0)", static_cast<unsigned long long>(t0 - tick));
        else std::snprintf(out, n, " (%llu ms AFTER T0)", static_cast<unsigned long long>(tick - t0));
    };
    if (t0)
        std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_NEAR: T0 = %llu ms before this report: the longest-running command buffer "
                     "began executing then (the fault was at or after T0)\n", static_cast<unsigned long long>(age));
    else
        std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_NEAR: T0 unknown (no command buffer the watchdog saw running; "
                     "PROJECTL6_GPU_SLOW_MS=0 or no breadcrumbs)\n");
    std::vector<const Pl6Range*> holding, below, above;
    for (const Pl6Range& r : table) {
        if (!r.handle || !r.size) continue;
        if (at >= r.base && at - r.base < r.size) holding.push_back(&r);
        else if (r.gone) continue;
        else if (r.base + r.size <= at && at - (r.base + r.size) < (std::uint64_t(1) << 32)) below.push_back(&r);
        else if (r.base > at && r.base - at < (std::uint64_t(1) << 32)) above.push_back(&r);
    }
    std::sort(below.begin(), below.end(), [](const Pl6Range* a, const Pl6Range* b) {
        return a->base + a->size > b->base + b->size;
    });
    std::sort(above.begin(), above.end(), [](const Pl6Range* a, const Pl6Range* b) { return a->base < b->base; });
    std::sort(holding.begin(), holding.end(), [](const Pl6Range* a, const Pl6Range* b) { return a->tick > b->tick; });
    const auto describe = [&](const Pl6Range& r) {
        Pl6ImageInfo i;
        if (r.object_type == VK_OBJECT_TYPE_IMAGE ? pl6_image_of(r.handle, i)
            : r.object_type == VK_OBJECT_TYPE_DEVICE_MEMORY ? pl6_image_on_memory(r.handle, i)
                                                            : false)
            pl6_image_line(r.object_type == VK_OBJECT_TYPE_IMAGE ? "PROJECTL6_NEAR:     it is " : "PROJECTL6_NEAR:     its image: ",
                           i, now);
    };
    const auto range = [&](const char* how, std::uint64_t distance, const Pl6Range& r) {
        std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_NEAR at the fault: 0x%llx is 0x%llx %s %s 0x%llx (0x%llx..0x%llx, "
                     "0x%llx bytes, bound %llu ms ago%s",
                     static_cast<unsigned long long>(at), static_cast<unsigned long long>(distance), how,
                     pl6_object_type_name(r.object_type), static_cast<unsigned long long>(r.handle),
                     static_cast<unsigned long long>(r.base), static_cast<unsigned long long>(r.base + r.size),
                     static_cast<unsigned long long>(r.size), static_cast<unsigned long long>(now - r.tick),
                     r.gone ? ", UNBOUND " : ", bound now)\n");
        if (r.gone) std::fprintf(stderr, "%llu ms ago)\n", static_cast<unsigned long long>(now - r.gone));
        if (t0) {
            char b[48], g[48];
            rel(r.tick, b, sizeof b);
            rel(r.gone, g, sizeof g);
            std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_NEAR:     at T0: %s; bound%s%s%s\n",
                         r.tick > t0                ? "NOT THERE YET (bound after T0)"
                         : r.gone && r.gone <= t0 ? "already unbound"
                                                  : "bound",
                         b, r.gone ? ", unbound" : "", r.gone ? g : "");
        }
        if (t0 && recorded &&
            (r.object_type == VK_OBJECT_TYPE_BUFFER || r.object_type == VK_OBJECT_TYPE_DEVICE_MEMORY)) {
            // PROJECTL6_IMPORT_PUBLISH_AFTER_SUBMIT's test: an object bound after the stuck command buffer was recorded
            // (it was submitted at or after that) is one queued work could reach before the driver mapped it.
            const bool after = r.tick > recorded;
            std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_NEAR:     vs the stuck command buffer: bound %llu ms %s its "
                         "recording ended (submitted at or after that; it began executing %llu ms after)%s\n",
                         static_cast<unsigned long long>(after ? r.tick - recorded : recorded - r.tick),
                         after ? "AFTER" : "BEFORE", static_cast<unsigned long long>(t0 > recorded ? t0 - recorded : 0),
                         after ? ": BOUND AFTER THE RECORDING (a window entry it reads could name it before the "
                                 "driver mapped it)"
                               : "");
        }
        describe(r);
    };
    for (std::size_t k = 0; k < holding.size() && k < 8; ++k) range("into", at - holding[k]->base, *holding[k]);
    if (holding.empty())
        std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_NEAR at the fault: 0x%llx: no buffer, image or memory range in the "
                     "handle table (%zu slots) holds it, bound or unbound\n", static_cast<unsigned long long>(at),
                     kPl6Ranges);
    for (std::size_t k = 0; k < below.size() && k < 3; ++k)
        range("past the end of", at - (below[k]->base + below[k]->size), *below[k]);
    for (std::size_t k = 0; k < above.size() && k < 3; ++k) range("below the start of", above[k]->base - at, *above[k]);
    // The event ring around T0: every bind and unbind whose range holds the address from 5 s before T0 on (newest
    // first, at most 24), and the last one before that window (what the address was then).
    if (t0) {
        Pl6VaHistory& h = pl6_va_history();
        std::lock_guard lock(h.mutex);
        const std::uint64_t kept = std::min<std::uint64_t>(h.count, Pl6VaHistory::kRing);
        const ULONGLONG from = t0 > 5000 ? t0 - 5000 : 0;
        unsigned shown = 0;
        bool before = false;
        const ULONGLONG oldest = kept ? h.ring[std::size_t((h.count - kept) % Pl6VaHistory::kRing)].tick : now;
        for (std::uint64_t k = 0; k < kept; ++k) {
            const std::uint64_t seq = h.count - 1 - k;
            const Pl6VaEvent& e = h.ring[std::size_t(seq % Pl6VaHistory::kRing)];
            if (at < e.base || at - e.base >= e.size) continue;
            if (e.tick < from) before = true;
            else if (++shown > 24) continue;
            char b[48];
            rel(e.tick, b, sizeof b);
            std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_NEAR around T0: event #%llu%s: %s %s%s 0x%llx..0x%llx (0x%llx)%s\n",
                         static_cast<unsigned long long>(seq), b, e.unbind ? "UNBIND" : "bind",
                         e.internal ? "driver-internal " : "", pl6_object_type_name(e.object_type),
                         static_cast<unsigned long long>(e.base), static_cast<unsigned long long>(e.base + e.size),
                         static_cast<unsigned long long>(e.handle),
                         e.tick < from ? "  <- the last event at the address before T0 - 5 s" : "");
            if (before) break;
        }
        char o[48];
        rel(oldest, o, sizeof o);
        if (!shown && !before)
            std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_NEAR around T0: no event in the ring (from%s) holds the address\n",
                         o);
        else if (!before)
            std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_NEAR around T0: nothing held the address before T0 - 5 s, back to "
                         "the ring's start%s\n", o);
    }
    Pl6Images& t = pl6_images();
    std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_NEAR: PROJECTL6_IMAGE_BIND_SHORT checked %llu image binds, %llu short or "
                 "misaligned; PROJECTL6_VIEW_PAST_IMAGE: %llu set-0 views past their image\n",
                 static_cast<unsigned long long>(t.checked.load()), static_cast<unsigned long long>(t.short_binds.load()),
                 static_cast<unsigned long long>(t.view_past.load()));
}

// The ring's events whose range holds `at` (newest first, at most 16) and the 8 whose range ends nearest below it
// (within 256 MiB), with the ring's span. `name` names a device range (an import, a released import).
template<typename Name>
static void pl6_va_history_report(std::uint64_t at, Name&& name) {
    Pl6VaHistory& h = pl6_va_history();
    // Copied out under the ring's own lock (no allocation, no other lock held), formatted after.
    std::vector<Pl6VaEvent> ring(Pl6VaHistory::kRing);
    std::uint64_t count = 0;
    {
        std::lock_guard lock(h.mutex);
        if (h.ring.size() == ring.size()) std::copy(h.ring.begin(), h.ring.end(), ring.begin());
        else ring.clear();
        count = h.count;
    }
    if (ring.empty() || !count) {
        std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_VA_HISTORY: no address-binding events recorded (the driver lacks "
                             "VK_EXT_device_address_binding_report, or PROJECTL6_VA_HISTORY=0)\n");
        return;
    }
    const ULONGLONG now = GetTickCount64();
    const std::uint64_t kept = std::min<std::uint64_t>(count, Pl6VaHistory::kRing);
    const Pl6VaEvent& oldest = ring[std::size_t((count - kept) % Pl6VaHistory::kRing)];
    std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_VA_HISTORY: %llu address-binding events so far, the last %llu kept "
                         "(from %llu ms ago)\n",
                 static_cast<unsigned long long>(count), static_cast<unsigned long long>(kept),
                 static_cast<unsigned long long>(now - oldest.tick));
    const auto line = [&](const Pl6VaEvent& e, std::uint64_t seq, const char* how) {
        const std::string who = name(e.base, e.size);
        std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_VA_HISTORY: %s: event #%llu %llu ms ago: %s %s%s 0x%llx..0x%llx "
                             "(+0x%llx, %s 0x%llx)%s%s\n",
                     how, static_cast<unsigned long long>(seq), static_cast<unsigned long long>(now - e.tick),
                     e.unbind ? "UNBIND" : "bind", e.internal ? "driver-internal " : "",
                     pl6_object_type_name(e.object_type), static_cast<unsigned long long>(e.base),
                     static_cast<unsigned long long>(e.base + e.size),
                     static_cast<unsigned long long>(at - e.base), pl6_object_type_name(e.object_type),
                     static_cast<unsigned long long>(e.handle), who.empty() ? "" : ": ", who.c_str());
    };
    // PROJECTL6_VA_HISTORY_STACK: who bound or unbound it (the frames inside the driver and the loader included).
    const auto frames = [&](const Pl6VaEvent& e, std::uint64_t seq) {
        if (!e.frame_count) return;
        std::string text;
        for (unsigned f = 0; f < e.frame_count && f < kPl6VaFrames; ++f) {
            if (f) text += " <- ";
            text += pl6_frame_name(e.frames[f]);
        }
        std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_VA_HISTORY_STACK: event #%llu on thread %u: %s\n",
                     static_cast<unsigned long long>(seq), e.thread, text.c_str());
    };
    unsigned holding = 0;
    bool last_known = false, last_unbind = false;
    for (std::uint64_t k = 0; k < kept && holding < 16; ++k) {
        const std::uint64_t seq = count - 1 - k;
        const Pl6VaEvent& e = ring[std::size_t(seq % Pl6VaHistory::kRing)];
        if (at < e.base || at - e.base >= e.size) continue;
        if (!last_known) {
            last_known = true;
            last_unbind = e.unbind;
        }
        line(e, seq, "holds the address");
        frames(e, seq);
        ++holding;
    }
    std::fprintf(stderr, "[rt] vulkan:   PROJECTL6_VA_HISTORY: %s\n",
                 !last_known  ? "nothing was bound at the faulting address in the kept events (an address past "
                                "every object, or bound before the ring's span)"
                 : last_unbind ? "the faulting address was UNBOUND last: a use after free of the object above"
                               : "the faulting address is still bound (the driver says so): a fault inside a live "
                                 "object (a protection or residency fault, not a stale pointer)");
    struct Below {
        std::uint64_t gap, seq;
    };
    std::vector<Below> below;
    for (std::uint64_t k = 0; k < kept; ++k) {
        const std::uint64_t seq = count - 1 - k;
        const Pl6VaEvent& e = ring[std::size_t(seq % Pl6VaHistory::kRing)];
        const std::uint64_t end = e.base + e.size;
        if (e.size && end <= at && at - end < (std::uint64_t(256) << 20)) below.push_back({at - end, seq});
    }
    std::sort(below.begin(), below.end(), [](const Below& a, const Below& b) {
        return a.gap != b.gap ? a.gap < b.gap : a.seq > b.seq;
    });
    for (std::size_t k = 0; k < below.size() && k < 8; ++k)
        line(ring[std::size_t(below[k].seq % Pl6VaHistory::kRing)], below[k].seq, "ends below it");
}
