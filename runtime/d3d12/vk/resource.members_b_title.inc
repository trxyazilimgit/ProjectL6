// Fragment of runtime/d3d12/vk/device_vk.cpp (phase 1 split of shims/d3d12_vulkan_device.cpp, old lines 10347-12114):
// not a translation unit; device_vk.cpp includes it in the original order. Holds: class Resource members (inside the class body) to its end: title textures, layouts, uploads.
// Preceded by: d3d12/vk/resource.members_a_create.inc.
    static void watch_title_layout(ID3D12Resource* texture, const void* address, std::uint32_t xbox_layout) {
        static const bool on = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_TITLE_LAYOUTS", v, sizeof v) && v[0] == '0');
        }();
        Resource* r = texture ? Resource::from<Resource>(static_cast<IUnknown*>(texture)) : nullptr;
        if (r && address && r->image_)  // PROJECTL6_TEXTURE_WB_DIAG: the GPU-writable ones (whatever PROJECTL6_TITLE_LAYOUTS)
            pl6::texture_wb::note_texture(reinterpret_cast<std::uintptr_t>(texture), address,
                                              r->title_pages_bytes_for_stats(), int(r->desc_.Format),
                                              unsigned(r->desc_.Width), r->desc_.Height, r->desc_.MipLevels,
                                              unsigned(r->desc_.Flags), xbox_layout);
        if (!on || !r || !address || !r->image_) return;
        const auto& d = r->desc_;
        const std::uint32_t mode = xbox_layout & 0xff;
        // A render target, depth or UAV texture is the GPU's to write (the title's Layout word 0x0 is seen on those:
        // the 3840x2160 targets; a texture loaded from disk carries the mode it was baked in, 0x100 | mode).
        const char* why = nullptr;
        if (d.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS |
                       D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
            why = "GPU-written";
        else if ((xbox_layout & ~0xffu) != 0x100) why = "a Layout word without 0x100";
        else if (!pl6::gfx10_swizzle::supported(mode)) why = "a swizzle mode with a pipe/bank XOR, or Z/R";
        else if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) why = "not a 2D texture";
        else if (d.MipLevels > pl6::gfx10_swizzle::kMaxMips) why = "too many mips";
        else if (d.MipLevels > 1 && mode == pl6::gfx10_swizzle::linear) why = "several mips in the linear layout";
        else if (r->binding_.samples > 1) why = "multisampled";
        static std::atomic<unsigned> shown{0}, skipped{0};
        if (why && (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) && d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D)
            console_rt_watch_add(texture, address);
        if (why) {
            const unsigned n = skipped.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 16 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: title texture %llux%ux%u mips %u format %d layout 0x%x flags 0x%x not "
                             "taken from the title's memory (#%u): %s\n", static_cast<unsigned long long>(d.Width),
                             d.Height, unsigned(d.DepthOrArraySize), unsigned(d.MipLevels), int(d.Format), xbox_layout,
                             unsigned(d.Flags), n, why);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(r->mirror_mutex_);
            // The A8 glyph path (PROJECTL6_TITLE_PAGES) reads mip 0 as linear rows: only right for a linear layout.
            if (r->title_pages_ && mode == pl6::gfx10_swizzle::linear) return;
            r->title_pages_ = nullptr;
            r->layout_address_ = static_cast<const std::uint8_t*>(address);
            r->layout_mode_ = mode;
            r->layout_stable_ = 0;
            r->layout_misses_ = 0;
            r->layout_hash_ = 0;
            r->layout_fresh_.store(true, std::memory_order_relaxed);  // PROJECTL6_LAYOUT_NEW_FIRST
            r->layout_probes_ = 0;
            r->layout_since_ = GetTickCount64();
        }
        r->layout_begin_.store(reinterpret_cast<std::uintptr_t>(address), std::memory_order_relaxed);
        {
            std::lock_guard registry(shadow_registry_mutex());
            layout_registry().insert(r);
            layout_known().insert(r);
        }
        const unsigned n = shown.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 16 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: title texture #%u %llux%u format %d layout 0x%x at %p is taken from the "
                         "title's memory\n", n, static_cast<unsigned long long>(d.Width), d.Height, int(d.Format),
                         xbox_layout, address);
    }

    // Copies `bytes` from the title's pages; false when they cannot be read. No C++ objects: __try.
    // The title's pages are write-combined (xmem keeps PAGE_WRITECOMBINE): a plain read of them is uncached, about
    // 45 MB/s. SSE4.1 streaming loads (MOVNTDQA) read write-combined memory a whole line at a time, at many times
    // that; the 16-byte-aligned middle goes that way, the ends by memcpy.
    static bool read_title_bytes(const std::uint8_t* from, std::uint8_t* to, std::size_t bytes) {
        __try {
            std::size_t head = (16 - (reinterpret_cast<std::uintptr_t>(from) & 15)) & 15;
            if (head > bytes) head = bytes;
            std::memcpy(to, from, head);
            std::size_t i = head;
            for (; i + 64 <= bytes; i += 64) {
                __m128i* src = reinterpret_cast<__m128i*>(const_cast<std::uint8_t*>(from + i));
                const __m128i a = _mm_stream_load_si128(src), b = _mm_stream_load_si128(src + 1),
                              c = _mm_stream_load_si128(src + 2), d = _mm_stream_load_si128(src + 3);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(to + i), a);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(to + i + 16), b);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(to + i + 32), c);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(to + i + 48), d);
            }
            std::memcpy(to + i, from + i, bytes - i);
            return true;
        } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER
                                                                     : EXCEPTION_CONTINUE_SEARCH) {
            return false;
        }
    }

    // Every texture watch_title_layout took, watched or no longer (guarded by shadow_registry_mutex()).
    static std::set<Resource*>& layout_known() {
        static std::set<Resource*> s;
        return s;
    }

    // PROJECTL6_LAYOUT_RECHECK (default on; =0 off: a stable texture is read again only when xmem saw its pages written
    // or slot 31 mapped them anew, as before): a title texture called stable (16 equal reads, 240 if sparse) has
    // 256 16-byte samples spread over its bytes fingerprinted; the fingerprint is taken again after 1, 4, 16 and
    // 64 s and then every 64 s for as long as the texture lives. A changed fingerprint puts the texture back on the
    // watch, where its next full read uploads it if its bytes differ from the last upload. This catches content
    // the title's CPU wrote after the texture was called stable (streaming that lands late, decompression into
    // place) that the touched-pages hook did not report. It only adds reads, and uploads of what the title wrote.
    static bool layout_recheck_on() {
        static const bool on = [] {
            const bool v = pl6_on("PROJECTL6_LAYOUT_RECHECK");
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_LAYOUT_RECHECK: %s\n",
                         v ? "on (stable title textures fingerprinted again after 1, 4, 16, 64 s, then every 64 s)"
                           : "off");
            return v;
        }();
        return on;
    }
    static constexpr unsigned kLayoutSamples = 256;
    // The fingerprint of `total` bytes at `base`: from a copy (`copy`) or read from the title's memory (false when a
    // read faults).
    static bool layout_fingerprint(const std::uint8_t* base, const std::uint8_t* copy, std::uint64_t total,
                                   std::uint64_t& out) {
        if (total < 16) return false;
        std::uint64_t h = 0xcbf29ce484222325ull ^ total;
        const std::uint64_t step = (total - 16) / (kLayoutSamples - 1);
        for (unsigned k = 0; k < kLayoutSamples; ++k) {
            const std::uint64_t at = step * k & ~std::uint64_t(15);
            std::uint8_t sample[16];
            if (copy) {
                std::memcpy(sample, copy + at, sizeof sample);
            } else if (!read_title_bytes(base + at, sample, sizeof sample)) {
                return false;
            }
            std::uint64_t a, b;
            std::memcpy(&a, sample, 8);
            std::memcpy(&b, sample + 8, 8);
            h = (h ^ a) * 0x100000001b3ull;
            h = (h ^ b) * 0x100000001b3ull;
        }
        out = h | 1;  // never 0: 0 means "no fingerprint"
        return true;
    }
    struct RecheckStats {
        std::atomic<std::uint64_t> checked{0}, changed{0}, reuploaded{0};
    };
    static RecheckStats& recheck_stats() {
        static RecheckStats s;
        return s;
    }
    // 0: nothing to do, 1: unchanged (or not readable now), 2: changed (to be watched again).
    int recheck_layout(ULONGLONG now) {
        std::lock_guard<std::mutex> lock(mirror_mutex_);
        if (!layout_address_ || !layout_check_hash_) return 0;
        const std::uintptr_t end = layout_end_.load(std::memory_order_relaxed);
        const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(layout_address_);
        if (end <= begin) return 0;
        const std::uint64_t total = end - begin;
        layout_check_step_ = std::min<std::uint32_t>(layout_check_step_ * 4, 64000);
        layout_check_at_.store(now + layout_check_step_, std::memory_order_relaxed);
        std::uint64_t h = 0;
        if (!title_bytes_mapped(layout_address_, std::size_t(total)) ||
            !layout_fingerprint(layout_address_, nullptr, total, h))
            return 1;  // pages gone: gpu_pages_mapped watches it again when they come back
        recheck_stats().checked.fetch_add(1, std::memory_order_relaxed);
        if (h == layout_check_hash_) return 1;
        layout_check_hash_ = 0;
        layout_check_at_.store(~ULONGLONG(0), std::memory_order_relaxed);
        layout_stable_ = 0;
        layout_rechecked_ = true;
        recheck_stats().changed.fetch_add(1, std::memory_order_relaxed);
        return 2;
    }
    // From upload_title_layouts (one pass at a time): the stable textures whose fingerprint is due, at most 1024 a
    // second; a changed one is watched again.
    static void recheck_stable_layouts(ULONGLONG now) {
        if (!layout_recheck_on()) return;
        static ULONGLONG last_walk = 0, last_line = 0;
        if (now - last_walk < 1000) return;
        last_walk = now;
        Held due;
        {
            std::lock_guard registry(shadow_registry_mutex());
            for (Resource* r : layout_known()) {
                if (due.list.size() >= 1024) break;
                if (r->layout_check_at_.load(std::memory_order_relaxed) > now || layout_registry().count(r)) continue;
                if (r->try_add_ref()) due.list.push_back(r);
            }
        }
        std::vector<Resource*> changed;
        for (Resource* r : due.list)
            if (r->recheck_layout(now) == 2) changed.push_back(r);
        if (!changed.empty()) {
            std::lock_guard registry(shadow_registry_mutex());
            for (Resource* r : changed)
                if (layout_known().count(r)) layout_registry().insert(r);
        }
        RecheckStats& s = recheck_stats();
        if (now - last_line >= 10000 && s.checked.load(std::memory_order_relaxed)) {
            last_line = now;
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_LAYOUT_RECHECK: %llu fingerprints of stable title textures taken "
                         "again, %llu changed (watched again), %llu re-uploaded after being called stable\n",
                         static_cast<unsigned long long>(s.checked.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(s.changed.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(s.reuploaded.load(std::memory_order_relaxed)));
        }
    }

    // PROJECTL6_UPLOAD_BEFORE_USE (default on; =0 off): a watched title texture never uploaded since it was taken
    // (layout_fresh_) that a draw's or dispatch's table scan names (stamp_table_range) is read and uploaded by the
    // title-layout thread's next tick (50 ms), ahead of the pass's tour of the ~10k watched textures, at most 32 a
    // tick and 100 ms. A bake that samples a texture in its first frames thus finds it uploaded far sooner (the
    // character bake during loading). Only the order of the uploads changes: the same read, hash and upload a pass
    // does, of the same title memory.
    static bool upload_before_use_on() {
        static const bool on = [] {
            const bool v = pl6_on("PROJECTL6_UPLOAD_BEFORE_USE");
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_UPLOAD_BEFORE_USE: %s\n",
                         v ? "on (a never-uploaded title texture a table scan names is uploaded at the next 50 ms tick)"
                           : "off");
            return v;
        }();
        return on;
    }
    struct UrgentLayouts {
        std::mutex mutex;  // leaf (taken under image_owner_mutex by stamp_table_range)
        std::vector<Resource*> list;  // each with a reference
        std::atomic<std::uint64_t> named{0}, uploaded{0}, still_zero{0}, dropped{0};
    };
    static UrgentLayouts& urgent_layouts() {
        static UrgentLayouts* u = new UrgentLayouts;
        return *u;
    }
    // From stamp_table_range, under image_owner_mutex (the owner is alive): cheap when nothing is to be done.
    void want_layout_now() const {
        if (!layout_fresh_.load(std::memory_order_relaxed) || layout_urgent_.load(std::memory_order_relaxed)) return;
        if (layout_urgent_.exchange(true, std::memory_order_relaxed)) return;
        Resource* self = const_cast<Resource*>(this);
        UrgentLayouts& u = urgent_layouts();
        u.named.fetch_add(1, std::memory_order_relaxed);
        if (!self->try_add_ref()) {
            layout_urgent_.store(false, std::memory_order_relaxed);
            return;
        }
        std::lock_guard lock(u.mutex);
        if (u.list.size() >= 4096) {  // bounded: the pass reaches the rest
            u.dropped.fetch_add(1, std::memory_order_relaxed);
            layout_urgent_.store(false, std::memory_order_relaxed);
            self->Release();  // never the last reference: the scan's owner entry holds the resource
            return;
        }
        u.list.push_back(self);
    }
    // PROJECTL6_ZERO_TEXTURES (with PROJECTL6_UPLOAD_BEFORE_USE; diagnostic, no effect on what is drawn): a title texture a table
    // scan named whose title memory was still all zero when read: once per texture, the first 64 in full, all in the
    // counts. Where its bytes should come from: its pages (xmem: a physical page mapped there, by a slot-31 GPU page
    // map, a placeholder with nothing mapped), DirectStorage writes into them (through the address or into the
    // physical page mapped there; before or after the texture was named), and whether a GPU copy wrote the resource
    // (that lands in the VkImage only: its title memory staying zero is then expected).
    struct ZeroStats {
        std::atomic<std::uint64_t> textures{0}, dstorage{0}, dstorage_before{0}, none{0}, all_mapped{0},
            part_mapped{0}, none_mapped{0}, gpu_alias{0}, copied{0}, sparse{0}, slot133{0}, compressed{0};
        std::atomic<std::uint64_t> by_size[4]{};  // < 64 KiB, < 1 MiB, < 16 MiB, more
    };
    static ZeroStats& zero_stats() {
        static ZeroStats s;
        return s;
    }
    void report_zero_layout(ULONGLONG now) {
        static const bool on = pl6_on("PROJECTL6_ZERO_TEXTURES");  // default on; =0 no report
        if (!on) return;
        if (layout_zero_seen_.exchange(true, std::memory_order_relaxed)) return;
        const std::uint8_t* at = nullptr;
        {
            std::lock_guard<std::mutex> lock(mirror_mutex_);
            at = layout_address_;
        }
        if (!at) return;
        const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(at);
        const std::uintptr_t end = std::max(begin, layout_end_.load(std::memory_order_relaxed));
        const std::uint64_t bytes = end - begin;
        rt::xmem::PageCensus pages{};
        if (rt::xmem::page_census_hook) rt::xmem::page_census_hook(begin, std::size_t(bytes), pages);
        const bool copied = was_copy_dest(static_cast<const ID3D12Resource*>(this));
        const std::uint32_t now32 = std::uint32_t(now);
        const bool written = pages.dstorage_va || pages.dstorage_page;
        const bool before = written && std::int32_t(now32 - pages.last_dstorage) >= 0;
        const bool bc = (desc_.Format >= DXGI_FORMAT_BC1_TYPELESS && desc_.Format <= DXGI_FORMAT_BC5_SNORM) ||
                        (desc_.Format >= DXGI_FORMAT_BC6H_TYPELESS && desc_.Format <= DXGI_FORMAT_BC7_UNORM_SRGB);
        ZeroStats& z = zero_stats();
        const std::uint64_t n = z.textures.fetch_add(1, std::memory_order_relaxed) + 1;
        (written ? z.dstorage : z.none).fetch_add(1, std::memory_order_relaxed);
        if (before) z.dstorage_before.fetch_add(1, std::memory_order_relaxed);
        (pages.mapped == pages.pages ? z.all_mapped : pages.mapped ? z.part_mapped : z.none_mapped)
            .fetch_add(1, std::memory_order_relaxed);
        if (pages.gpu_alias) z.gpu_alias.fetch_add(1, std::memory_order_relaxed);
        if (copied) z.copied.fetch_add(1, std::memory_order_relaxed);
        if (sparse_image_) z.sparse.fetch_add(1, std::memory_order_relaxed);
        if (title_address_) z.slot133.fetch_add(1, std::memory_order_relaxed);
        if (bc) z.compressed.fetch_add(1, std::memory_order_relaxed);
        z.by_size[bytes < (64u << 10) ? 0 : bytes < (1u << 20) ? 1 : bytes < (16u << 20) ? 2 : 3].fetch_add(
            1, std::memory_order_relaxed);
        if (n > 64) return;
        const std::string last = !written ? std::string("never")
                                 : before ? std::to_string(now32 - pages.last_dstorage) +
                                                " ms BEFORE it was named (yet zero)"
                                          : std::string("after it was named");
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_ZERO_TEXTURES #%llu: %llux%ux%u mips %u format %d flags 0x%x, %s%s, "
                     "title address %p, layout 0x%llx + 0x%llx (mode %u), named by a table scan %llu ms after it was "
                     "taken; pages %u: %u with a physical page mapped (%u by a slot-31 GPU map; first page number "
                     "0x%llx), %u in a placeholder with nothing mapped, %u neither; DirectStorage wrote %u by address "
                     "and %u by physical page, the last %s; %s\n",
                     static_cast<unsigned long long>(n), static_cast<unsigned long long>(desc_.Width), desc_.Height,
                     unsigned(desc_.DepthOrArraySize), unsigned(desc_.MipLevels), int(desc_.Format),
                     unsigned(desc_.Flags), sparse_image_ ? "reserved (sparse)" : title_address_ ? "slot-133 placed"
                                                                                                 : "placed/committed",
                     bc ? ", block-compressed" : "", static_cast<const void*>(title_address_),
                     static_cast<unsigned long long>(begin), static_cast<unsigned long long>(bytes), layout_mode_,
                     static_cast<unsigned long long>(now - layout_since_), pages.pages, pages.mapped, pages.gpu_alias,
                     static_cast<unsigned long long>(pages.first_page_number), pages.placeholder, pages.other,
                     pages.dstorage_va, pages.dstorage_page,
                     last.c_str(), copied ? "a GPU copy wrote the resource (its content is in the VkImage)"
                            : "no GPU copy into the resource seen");
    }
    static void zero_layouts_line() {
        ZeroStats& z = zero_stats();
        const auto u = [](const std::atomic<std::uint64_t>& v) {
            return static_cast<unsigned long long>(v.load(std::memory_order_relaxed));
        };
        if (!u(z.textures)) return;
        std::fprintf(stderr, "[rt] d3d12: PROJECTL6_ZERO_TEXTURES: %llu named title textures all zero when read: "
                     "DirectStorage wrote their pages for %llu (%llu of them before the texture was named), none for "
                     "%llu; pages mapped all %llu, part %llu, none %llu (slot-31 GPU maps in %llu); a GPU copy wrote "
                     "%llu; reserved %llu, slot-133 %llu, block-compressed %llu; size <64K %llu, <1M %llu, <16M %llu, "
                     "more %llu\n",
                     u(z.textures), u(z.dstorage), u(z.dstorage_before), u(z.none), u(z.all_mapped), u(z.part_mapped),
                     u(z.none_mapped), u(z.gpu_alias), u(z.copied), u(z.sparse), u(z.slot133), u(z.compressed),
                     u(z.by_size[0]), u(z.by_size[1]), u(z.by_size[2]), u(z.by_size[3]));
    }
    // The title-layout thread, every 50 ms (or the pass in ExecuteCommandLists with PROJECTL6_TITLE_LAYOUT_THREAD=0).
    static void upload_urgent_layouts() {
        if (!upload_before_use_on()) return;
        UrgentLayouts& u = urgent_layouts();
        std::vector<Resource*> take;
        {
            std::lock_guard lock(u.mutex);
            if (u.list.empty()) return;
            const std::size_t n = std::min<std::size_t>(u.list.size(), 32);
            take.assign(u.list.begin(), u.list.begin() + std::ptrdiff_t(n));
            u.list.erase(u.list.begin(), u.list.begin() + std::ptrdiff_t(n));
        }
        const ULONGLONG start = GetTickCount64();
        std::vector<Resource*> done;
        std::size_t i = 0;
        for (; i < take.size() && GetTickCount64() - start < 100; ++i) {
            Resource* r = take[i];
            bool watched;
            {
                std::lock_guard registry(shadow_registry_mutex());
                watched = layout_registry().count(r) != 0;
            }
            if (watched) {
                std::uint64_t read = 0;
                if (r->upload_title_layout(read)) done.push_back(r);
                if (r->layout_fresh_.load(std::memory_order_relaxed)) {
                    u.still_zero.fetch_add(1, std::memory_order_relaxed);
                    r->report_zero_layout(GetTickCount64());  // PROJECTL6_ZERO_TEXTURES
                } else {
                    u.uploaded.fetch_add(1, std::memory_order_relaxed);
                }
            }
            r->layout_urgent_.store(false, std::memory_order_relaxed);
        }
        if (i < take.size()) {  // out of time: the rest go first next tick
            std::lock_guard lock(u.mutex);
            u.list.insert(u.list.begin(), take.begin() + std::ptrdiff_t(i), take.end());
            take.resize(i);
        }
        if (!done.empty()) {
            std::lock_guard registry(shadow_registry_mutex());
            for (Resource* r : done) layout_registry().erase(r);
        }
        for (Resource* r : take) r->Release();
        static ULONGLONG last_line = 0;
        if (start - last_line >= 10000) {
            last_line = start;
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_UPLOAD_BEFORE_USE: %llu never-uploaded title textures named by a "
                         "table scan, %llu uploaded ahead of the pass, %llu still zero in title memory when read, "
                         "%llu left to the pass (queue full)\n",
                         static_cast<unsigned long long>(u.named.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(u.uploaded.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(u.still_zero.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(u.dropped.load(std::memory_order_relaxed)));
            zero_layouts_line();  // PROJECTL6_ZERO_TEXTURES
        }
    }


    // d3d12_xs queue slot 31 mapped pool pages at [address, address + bytes): the textures there have new bytes (a
    // pool page is reused without being cleared, so a texture may first have shown the page's old contents and
    // then been dropped as stable). They are watched again and uploaded on their next read.
    static void gpu_pages_mapped(std::uintptr_t address, std::uint64_t bytes) {
        if (DeviceState* d = DeviceState::console.load()) {
            d->window_pages_mapped();
            const std::pair<std::uintptr_t, std::uint64_t> range{address, bytes};
            d->import_pending_pages(&range, 1);  // PROJECTL6_SLOT31_IMPORT
        }
        std::lock_guard registry(shadow_registry_mutex());
        for (Resource* r : layout_known()) {
            const std::uintptr_t begin = r->layout_begin_.load(std::memory_order_relaxed);
            const std::uintptr_t end = std::max(begin + 1, r->layout_end_.load(std::memory_order_relaxed));
            if (begin < address + bytes && end > address) {
                r->layout_rearm_.store(true, std::memory_order_relaxed);
                layout_registry().insert(r);
            }
        }
    }

    // gpu_pages_mapped for sorted, merged ranges: one pass over the textures, each checked by binary search.
    static void gpu_pages_mapped_batch(const std::pair<std::uintptr_t, std::uint64_t>* ranges, std::size_t count) {
        if (!count) return;
        if (DeviceState* d = DeviceState::console.load()) {
            d->window_pages_mapped();
            d->import_pending_pages(ranges, count);  // PROJECTL6_SLOT31_IMPORT
        }
        std::lock_guard registry(shadow_registry_mutex());
        for (Resource* r : layout_known()) {
            const std::uintptr_t begin = r->layout_begin_.load(std::memory_order_relaxed);
            const std::uintptr_t end = std::max(begin + 1, r->layout_end_.load(std::memory_order_relaxed));
            // The first range that ends after `begin`; it overlaps when it starts before `end`.
            std::size_t lo = 0, hi = count;
            while (lo < hi) {
                const std::size_t mid = (lo + hi) / 2;
                if (ranges[mid].first + ranges[mid].second <= begin) lo = mid + 1;
                else hi = mid;
            }
            if (lo < count && ranges[lo].first < end) {
                r->layout_rearm_.store(true, std::memory_order_relaxed);
                layout_registry().insert(r);
            }
        }
    }

    // A texture no longer watched (its bytes stayed the same for 16 passes, or its pages stayed unmapped) is watched
    // again when any 64 KiB page under it gets new bytes: a physical page mapped there (XMemMapPhysicalPages, not only
    // the queue's slot-31 maps gpu_pages_mapped sees) or written by DirectStorage (write_physical). Before, a texture
    // that first showed a reused page's old bytes, or whose load took longer than 4 s, was dropped as stable and its
    // real bytes never reached the GPU: the language screen's 960x128 BC7 rows came out partly missing, differently
    // on every run. xmem's lock is not taken under shadow_registry_mutex() (page_unmap_hook takes the other order).
    static void rearm_touched_layouts() {
        if (!rt::xmem::take_touched_pages) return;
        static std::vector<std::uintptr_t> touched;
        const bool all = rt::xmem::take_touched_pages(touched);
        if (touched.empty() && !all) return;
        unsigned rearmed = 0;
        {
            std::lock_guard registry(shadow_registry_mutex());
            for (Resource* r : layout_known()) {
                if (layout_registry().count(r)) continue;
                const std::uintptr_t begin = r->layout_begin_.load(std::memory_order_relaxed) & ~std::uintptr_t(0xffff);
                const std::uintptr_t end =
                    std::max(begin + 0x10000, r->layout_end_.load(std::memory_order_relaxed));
                const auto it = std::lower_bound(touched.begin(), touched.end(), begin);
                if (!all && (it == touched.end() || *it >= end)) continue;
                r->layout_rearm_.store(true, std::memory_order_relaxed);
                layout_registry().insert(r);
                ++rearmed;
            }
        }
        static std::atomic<unsigned> shown{0};
        if (rearmed && shown.fetch_add(1, std::memory_order_relaxed) < 16)
            std::fprintf(stderr, "[rt] d3d12: %u title texture(s) watched again: %zu page(s) under them got new bytes%s\n",
                         rearmed, touched.size(), all ? " (more than were kept: all of them)" : "");
    }

    // Each pass reads at most 32 MiB, going on where the last pass stopped: textures whose pages are mapped but still
    // zero (not streamed in yet) are read every pass, and a scan that always started at the registry's first entry
    // never reached the ones past 32 MiB of them (the language list's rows stayed zero, half of them).
    static void upload_title_layouts(bool own_thread = false) {
        static std::atomic<ULONGLONG> last{0};
        static Resource* cursor = nullptr;  // the last texture a pass read; guarded by the compare-exchange below
        const ULONGLONG now = GetTickCount64();
        ULONGLONG before = last.load(std::memory_order_relaxed);
        if (now - before < 250 || !last.compare_exchange_strong(before, now)) return;
        rearm_touched_layouts();
        recheck_stable_layouts(now);  // PROJECTL6_LAYOUT_RECHECK
        Held held;
        {
            std::lock_guard registry(shadow_registry_mutex());
            if (layout_registry().empty()) return;
            hold(layout_registry(), held);
        }
        // On the submitting thread: at most 16 MiB read and about 6 ms a pass (a detile and upload of a changed
        // texture costs far more than reading it); the next pass goes on where this one stopped. On the pass's own
        // thread (console_upload_shadows): 64 MiB and 200 ms. An upload waits for its staged copy on the queue, 40 to
        // 300 ms, so a 6 ms limit ended every pass after one texture ("1 of 270 watched textures"): with ~270 textures
        // streaming in, the language screen's 960x128 rows were reached 26.5-30 s after they were taken (run 41).
        std::uint64_t budget = std::uint64_t(own_thread ? 64 : 16) << 20;
        LARGE_INTEGER frequency{}, t0{}, t1{};
        QueryPerformanceFrequency(&frequency);
        QueryPerformanceCounter(&t0);
        const LONGLONG limit = frequency.QuadPart * (own_thread ? 200 : 6) / 1000;
        std::vector<Resource*> done;
        const std::size_t count = held.list.size();
        const std::size_t start =
            std::size_t(std::upper_bound(held.list.begin(), held.list.end(), cursor) - held.list.begin());
        std::uint64_t total_read = 0;
        std::size_t visited = 0;
        // PROJECTL6_LAYOUT_NEW_FIRST (default on; =0 off): the textures never uploaded since they were taken or got new
        // pages (layout_hash_ 0: a texture PROJECTL6_TEXTURE_MATCH just re-created, a streamed one just mapped) are
        // visited first, with at most half the pass's bytes and time, so they need not wait a whole tour of the
        // ~10k watched textures (run 266: 364-881 visited a pass) while their image is still empty. Only the order
        // of the visits changes, and none of them is skipped: the rest of the pass goes on at the cursor as before,
        // past the ones visited here.
        static const bool new_first = [] {
            char v[4] = {};
            const bool on = !(pl6_env::GetA("PROJECTL6_LAYOUT_NEW_FIRST", v, sizeof v) && v[0] == '0');
            std::fprintf(stderr, "[rt] d3d12: PROJECTL6_LAYOUT_NEW_FIRST: %s\n",
                         on ? "on (never-uploaded title textures visited first in each title-layout pass)" : "off");
            return on;
        }();
        std::vector<bool> early;
        if (new_first) {
            early.assign(count, false);
            std::uint64_t early_budget = budget / 2;
            const LONGLONG early_limit = limit / 2;
            for (std::size_t i = 0; i < count && early_budget; ++i) {
                Resource* r = held.list[(start + i) % count];
                if (!r->layout_fresh_.load(std::memory_order_relaxed) &&
                    !r->layout_rearm_.load(std::memory_order_relaxed))
                    continue;
                early[(start + i) % count] = true;
                std::uint64_t read = 0;
                if (r->upload_title_layout(read)) done.push_back(r);
                if (own_thread && read) SwitchToThread();  // title submissions first
                early_budget = read >= early_budget ? 0 : early_budget - read;
                budget = read >= budget ? 0 : budget - read;
                total_read += read;
                ++visited;
                QueryPerformanceCounter(&t1);
                if (t1.QuadPart - t0.QuadPart >= early_limit) break;
            }
        }
        for (std::size_t i = 0; i < count && budget; ++i) {
            if (!early.empty() && early[(start + i) % count]) continue;
            Resource* r = held.list[(start + i) % count];
            std::uint64_t read = 0;
            if (r->upload_title_layout(read)) done.push_back(r);
            if (own_thread && read) SwitchToThread();  // title submissions first
            budget = read >= budget ? 0 : budget - read;
            total_read += read;
            ++visited;
            cursor = r;
            QueryPerformanceCounter(&t1);
            if (t1.QuadPart - t0.QuadPart >= limit) break;
        }
        QueryPerformanceCounter(&t1);
        const double ms = double(t1.QuadPart - t0.QuadPart) * 1000.0 / double(frequency.QuadPart);
        static std::atomic<unsigned> slow{0};
        if (ms >= 20.0) {
            const unsigned n = slow.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 16 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: title-layout pass %.1f ms (#%u): %zu of %zu watched textures, "
                             "%llu KiB read\n", ms, n, visited, count,
                             static_cast<unsigned long long>(total_read >> 10));
        }
        if (!done.empty()) {
            std::lock_guard registry(shadow_registry_mutex());
            for (Resource* r : done) layout_registry().erase(r);
        }
    }

    // True when the texture is no longer to be watched. `read`: the bytes read from the title.
    // Whether [from, from + bytes) is committed memory, without touching it: pages not mapped yet (a streaming
    // texture whose GPU pages the title maps after creating it, d3d12_xs queue slot 31) cost no exception per pass.
    static bool title_bytes_mapped(const std::uint8_t* from, std::size_t bytes) {
        for (const std::uint8_t* at = from; at < from + bytes;) {
            MEMORY_BASIC_INFORMATION m{};
            if (!VirtualQuery(at, &m, sizeof m) || m.State != MEM_COMMIT || (m.Protect & (PAGE_NOACCESS | PAGE_GUARD)))
                return false;
            at = static_cast<const std::uint8_t*>(m.BaseAddress) + m.RegionSize;
        }
        return true;
    }

    // Mips and array slices: every subresource, in the console's mip chain (gfx10_swizzle::describe_chain; one mip
    // has no mip tail), slices one chain apart. Pages not mapped yet are waited for (64 passes, 16 s).
    bool upload_title_layout(std::uint64_t& read) {
        namespace sw = pl6::gfx10_swizzle;
        std::lock_guard<std::mutex> lock(mirror_mutex_);
        if (!layout_address_) return true;
        const std::uint32_t mips = std::max<std::uint32_t>(1, desc_.MipLevels);
        const std::uint32_t slices = std::max<std::uint32_t>(1, desc_.DepthOrArraySize);
        const auto chain = std::make_unique<sw::Chain>();
        if (!console_chain(layout_mode_, *chain)) return true;
        const std::uint64_t total = chain->slice_size * slices;
        layout_end_.store(reinterpret_cast<std::uintptr_t>(layout_address_) + std::uintptr_t(total),
                          std::memory_order_relaxed);
        if (layout_rearm_.exchange(false, std::memory_order_relaxed)) {  // new pages (gpu_pages_mapped)
            layout_stable_ = 0;
            layout_misses_ = 0;
            layout_hash_ = 0;
            layout_fresh_.store(true, std::memory_order_relaxed);  // PROJECTL6_LAYOUT_NEW_FIRST
        }
        if (total > (std::uint64_t(256) << 20)) {
            log_once("a title texture is too large to read from the title's memory; MiB", int(total >> 20));
            return true;
        }
        if (!title_bytes_mapped(layout_address_, std::size_t(total))) {
            // Watched again when queue slot 31 maps its pages (gpu_pages_mapped).
            if (++layout_misses_ < 64) return false;
            log_once("a title texture's pages stayed unmapped for 16 s; watched again when they are mapped. Width",
                     int(desc_.Width));
            return true;
        }
        // A texture never uploaded yet is first sampled: 64 16-byte reads spread over it. All zero (not loaded yet:
        // most of the ~330 watched textures, some of them MiBs) costs no full read, so a pass reaches every texture
        // instead of spending its 16 MiB / 6 ms on zero pages; the language screen's 960x128 rows waited seconds
        // for their turn (run 40: title memory loaded, image still zero). Every 8th pass reads it whole anyway, for
        // a mostly-zero texture the samples miss.
        if (!layout_hash_ && total >= 64 * 1024 && (++layout_probes_ & 7) != 0) {
            std::uint8_t sample[16];
            bool any = false;
            const std::uint64_t step = (total - 16) / 63;
            for (unsigned k = 0; k < 64 && !any; ++k) {
                if (!read_title_bytes(layout_address_ + (step * k & ~std::uint64_t(15)), sample, sizeof sample)) break;
                for (std::uint8_t b : sample) any |= b != 0;
            }
            read += 64 * 16;
            if (!any) return false;
        }
        std::vector<std::uint8_t> tiled(static_cast<std::size_t>(total));
        read = total;
        if (!read_title_bytes(layout_address_, tiled.data(), tiled.size())) {
            log_once("a title texture's pages can no longer be read; it is no longer watched. Width", int(desc_.Width));
            return true;
        }
        std::uint64_t hash = 0xcbf29ce484222325ull;
        std::size_t nonzero = 0;
        for (std::size_t i = 0; i + 8 <= tiled.size(); i += 8) {
            std::uint64_t w;
            std::memcpy(&w, tiled.data() + i, 8);
            nonzero += w != 0;
            hash = (hash ^ w) * 0x100000001b3ull;
        }
        if (!nonzero) return false;  // not loaded yet
        // Mostly zero (under 1/16 of its words: the minimap preview's 512x512 BC3 was uploaded with 24 bytes of
        // 262144 set, a load still under way) is watched for 60 s before it counts as stable, not 4 s.
        const bool sparse = nonzero < tiled.size() / 8 / 16;
        if (hash == layout_hash_) {
            if (++layout_stable_ < (sparse ? 240u : 16u)) return false;
            // PROJECTL6_LAYOUT_RECHECK: its fingerprint, taken again later (recheck_stable_layouts).
            if (layout_recheck_on() && layout_fingerprint(layout_address_, tiled.data(), total, layout_check_hash_)) {
                layout_check_step_ = 1000;
                layout_check_at_.store(GetTickCount64() + 1000, std::memory_order_relaxed);
            }
            return true;
        }
        layout_hash_ = hash;
        layout_fresh_.store(false, std::memory_order_relaxed);  // PROJECTL6_LAYOUT_NEW_FIRST: uploaded
        layout_stable_ = 0;
        const HRESULT hr = upload_console_layout(*chain, tiled.data());
        if (layout_rechecked_) {  // PROJECTL6_LAYOUT_RECHECK: new bytes after it was called stable
            layout_rechecked_ = false;
            recheck_stats().reuploaded.fetch_add(1, std::memory_order_relaxed);
        }
        static std::atomic<unsigned> uploads{0}, rows{0};
        const unsigned n = uploads.fetch_add(1, std::memory_order_relaxed) + 1;
        // The language screen's rows (960x128): every upload, with how long after the texture was taken (first 64).
        if (desc_.Width == 960 && desc_.Height == 128 && rows.fetch_add(1, std::memory_order_relaxed) < 64)
            std::fprintf(stderr, "[rt] d3d12: title row texture %p 960x128 format %d at %p uploaded %llu ms after it "
                         "was taken (%u sampled-only passes, hr 0x%08lx)\n", static_cast<void*>(this),
                         int(desc_.Format), static_cast<const void*>(layout_address_),
                         static_cast<unsigned long long>(GetTickCount64() - layout_since_), layout_probes_,
                         static_cast<unsigned long>(hr));
        if (n <= 32 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[rt] d3d12: title texture %llux%ux%u mips %u format %d mode %u uploaded from the "
                         "title's memory (upload #%u, %llu bytes there, mip tail from mip %u, hr 0x%08lx)\n",
                         static_cast<unsigned long long>(desc_.Width), desc_.Height, slices, mips, int(desc_.Format),
                         layout_mode_, n, static_cast<unsigned long long>(total), chain->first_tail,
                         static_cast<unsigned long>(hr));
        return false;
    }

    void upload_title_pages_locked() {
        Region r{};
        if (!title_pages_ || !region(0, nullptr, r) || !r.rows || r.slices != 1) return;
        const std::uint64_t pitch = (r.row_bytes + 255) & ~std::uint64_t(255);  // xg_xs's kRowAlign
        const std::size_t bytes = std::size_t(pitch * r.rows);
        if (title_snapshot_.size() != bytes) title_snapshot_.assign(bytes, 0);  // zero: as the image starts
        const int changed = refresh_title_snapshot(title_pages_, title_snapshot_.data(), bytes);
        if (changed < 0) {
            log_once("a title-placed texture's pages can no longer be read; its uploads stop. Width", int(desc_.Width));
            title_pages_ = nullptr;
            return;
        }
        if (!changed) return;
        const HRESULT hr = cpu_copy(true, 0, nullptr, title_snapshot_.data(), UINT(pitch), UINT(pitch * r.rows));
        const unsigned n = ++title_uploads_;
        if ((n & (n - 1)) == 0) {
            std::size_t nonzero = 0;
            for (std::uint8_t b : title_snapshot_) nonzero += b != 0;
            std::fprintf(stderr, "[rt] d3d12: title-placed texture %llux%u format %d (%p) upload #%u from the title's "
                         "pages (hr 0x%x), %zu/%zu bytes non-zero\n",
                         static_cast<unsigned long long>(desc_.Width), desc_.Height, int(desc_.Format),
                         static_cast<void*>(this), n, unsigned(hr), nonzero, bytes);
        }
        // Debugging (PROJECTL6_DUMP_GLYPHS=1): the A8 glyph caches as the title wrote them, after the 1st, 4th, 16th
        // and 64th change, as PGM files in %TEMP% (pl6_glyphs_<resource>_<n>_<w>x<h>.pgm).
        if ((n == 1 || n == 4 || n == 16 || n == 64) && desc_.Format == DXGI_FORMAT_A8_UNORM) {
            char on[4] = {};
            char dir[MAX_PATH] = {};
            if (pl6_env::GetA("PROJECTL6_DUMP_GLYPHS", on, sizeof on) && on[0] == '1' &&
                GetTempPathA(sizeof dir, dir)) {
                char path[MAX_PATH * 2];
                std::snprintf(path, sizeof path, "%spl6_glyphs_%p_%u_%llux%u.pgm", dir, static_cast<void*>(this),
                              n, static_cast<unsigned long long>(desc_.Width), desc_.Height);
                if (std::FILE* f = std::fopen(path, "wb")) {
                    std::fprintf(f, "P5\n%llu %u\n255\n", static_cast<unsigned long long>(pitch), r.rows);
                    std::fwrite(title_snapshot_.data(), 1, bytes, f);
                    std::fclose(f);
                    std::fprintf(stderr, "[rt] d3d12: glyph cache dumped to %s\n", path);
                }
            }
        }
    }

    // Debugging (PROJECTL6_DUMP_GLYPHS=1, or =<directory>; %TEMP% for 1): a one-byte texture the title maps (the UI's A8
    // glyph caches, 2048x2048 and 1024x1024) as its three copies, after its 1st, 4th, 16th, 64th, 256th, 1024th and
    // every 4096th CPU-written mirror pass:
    //   glyphs_<res>_<n>_mirror.pgm  what the title wrote through Map (the host mirror)
    //   glyphs_<res>_<n>_image.pgm   the Vulkan image read back (before this pass's dirty rows are uploaded)
    //   glyphs_<res>_<n>_pages.pgm   the title's own pages at the address device slot 133 placed it (write-combined:
    //                                slow to read, which is why PROJECTL6_TITLE_PAGES is off)
    // and one line with, for each, the non-zero and 0xff byte counts and the rows where image and mirror differ. A
    // glyph that is a solid box in the image but not in the mirror is an upload fault; one that is a box in the
    // mirror is the title's raster; glyphs only in the pages are writes the mirror never sees.
    // Diagnostic (PROJECTL6_DUMP_A8_TARGETS=<dir>): the A8 render targets (the UI's 3840x2160 mask, which the
    // FTexTG*GradientMask shaders read) are read back about every 3 s (at most 24 dumps) to a8target_<res>_<n>.pgm,
    // with one log line of their non-zero and 0xff byte counts. A mask that stays 0 where a panel should show
    // explains a panel that stays black.
    static const std::string& a8_dump_dir() {
        static const std::string dir = [] {
            char v[MAX_PATH] = {};
            if (!pl6_env::GetA("PROJECTL6_DUMP_A8_TARGETS", v, sizeof v) || v[0] == '0') return std::string();
            std::string d(v);
            if (d == "1") {
                char temp[MAX_PATH] = {};
                d = GetTempPathA(sizeof temp, temp) ? temp : "";
            }
            if (!d.empty() && d.back() != '\\' && d.back() != '/') d += '\\';
            return d;
        }();
        return dir;
    }
    static std::mutex& a8_targets_mutex() {
        static std::mutex m;
        return m;
    }
    static std::vector<Resource*>& a8_targets() {
        static std::vector<Resource*> v;  // kept alive (AddRef) while the diagnostic is on
        return v;
    }
    static void note_a8_target(Resource* r) {
        if (!r || a8_dump_dir().empty()) return;
        std::lock_guard lock(a8_targets_mutex());
        for (Resource* k : a8_targets())
            if (k == r) return;
        r->AddRef();
        a8_targets().push_back(r);
    }
    static void dump_a8_targets() {
        if (a8_dump_dir().empty()) return;
        static std::atomic<ULONGLONG> last{0};
        static std::atomic<unsigned> pass{0};
        const ULONGLONG now = GetTickCount64();
        ULONGLONG before = last.load(std::memory_order_relaxed);
        if (now - before < 3000 || !last.compare_exchange_strong(before, now)) return;
        const unsigned n = pass.fetch_add(1, std::memory_order_relaxed);
        if (n >= 24) return;
        std::lock_guard lock(a8_targets_mutex());
        for (Resource* r : a8_targets()) {
            const UINT pitch = UINT(r->desc_.Width);
            const UINT rows = r->desc_.Height;
            std::vector<std::uint8_t> data(std::size_t(pitch) * rows, 0);
            const HRESULT hr = r->cpu_copy(false, 0, nullptr, data.data(), pitch, UINT(data.size()));
            std::size_t nonzero = 0, full = 0;
            for (std::uint8_t b : data) {
                nonzero += b != 0;
                full += b == 0xff;
            }
            char path[MAX_PATH * 2];
            std::snprintf(path, sizeof path, "%sa8target_%p_%u.pgm", a8_dump_dir().c_str(), static_cast<void*>(r), n);
            if (SUCCEEDED(hr))
                if (std::FILE* f = std::fopen(path, "wb")) {
                    std::fprintf(f, "P5\n%u %u\n255\n", pitch, rows);
                    std::fwrite(data.data(), 1, data.size(), f);
                    std::fclose(f);
                }
            std::fprintf(stderr, "[rt] d3d12: A8 target %p %ux%u dump %u (hr 0x%lx): %zu non-zero, %zu full -> %s\n",
                         static_cast<void*>(r), pitch, rows, n, static_cast<unsigned long>(hr), nonzero, full, path);
        }
    }

    template <class MirrorT>  // Mirror, declared further down
    void dump_glyph_cache(const MirrorT& m, unsigned n) {
        // A8 only: the R8 textures are Bink's planes, which used the dump budget up and read as "image all 0"
        // because a pass dumps before its own upload.
        if (desc_.Format != DXGI_FORMAT_A8_UNORM) return;
        if (m.subresource != 0) return;
        static const std::string dir = [] {
            char v[MAX_PATH] = {};
            if (!pl6_env::GetA("PROJECTL6_DUMP_GLYPHS", v, sizeof v) || v[0] == '0') return std::string();
            if (std::strcmp(v, "1") == 0) {
                char temp[MAX_PATH] = {};
                if (!GetTempPathA(sizeof temp, temp)) return std::string();
                return std::string(temp);
            }
            std::string d(v);
            if (d.back() != '\\' && d.back() != '/') d += '\\';
            return d;
        }();
        if (dir.empty()) return;
        static std::atomic<int> dumps{0};
        if (dumps.fetch_add(1, std::memory_order_relaxed) >= 96) return;
        const std::size_t bytes = std::size_t(m.pitch * m.rows);
        const auto* mirror = static_cast<const std::uint8_t*>(m.bytes);
        std::vector<std::uint8_t> image(bytes, 0);
        const HRESULT read = cpu_copy(false, 0, nullptr, image.data(), UINT(m.pitch), UINT(bytes));
        std::vector<std::uint8_t> pages;
        if (title_address_) {
            pages.assign(bytes, 0);
            if (refresh_title_snapshot(title_address_, pages.data(), bytes) < 0) pages.clear();
        }
        const auto write = [&](const char* kind, const std::uint8_t* data) {
            char path[MAX_PATH * 2];
            std::snprintf(path, sizeof path, "%sglyphs_%p_%u_%s.pgm", dir.c_str(), static_cast<void*>(this), n, kind);
            if (std::FILE* f = std::fopen(path, "wb")) {
                std::fprintf(f, "P5\n%llu %u\n255\n", static_cast<unsigned long long>(m.pitch), m.rows);
                std::fwrite(data, 1, bytes, f);
                std::fclose(f);
            }
        };
        const auto stats = [&](const std::uint8_t* data, std::size_t& nonzero, std::size_t& full) {
            nonzero = full = 0;
            for (std::size_t i = 0; i < bytes; ++i) {
                nonzero += data[i] != 0;
                full += data[i] == 0xff;
            }
        };
        write("mirror", mirror);
        if (SUCCEEDED(read)) write("image", image.data());
        if (!pages.empty()) write("pages", pages.data());
        std::size_t mz = 0, mf = 0, iz = 0, iff = 0, pz = 0, pf = 0;
        stats(mirror, mz, mf);
        if (SUCCEEDED(read)) stats(image.data(), iz, iff);
        if (!pages.empty()) stats(pages.data(), pz, pf);
        // Rows where the image differs from the mirror, as up to 8 ranges.
        const auto row_differs = [&](std::uint32_t r) {
            return std::memcmp(mirror + std::size_t(r) * m.pitch, image.data() + std::size_t(r) * m.pitch,
                               std::size_t(m.pitch)) != 0;
        };
        std::string ranges;
        unsigned differing = 0, listed = 0;
        for (std::uint32_t y = 0; SUCCEEDED(read) && y < m.rows;) {
            if (!row_differs(y)) {
                ++y;
                continue;
            }
            std::uint32_t end = y;
            while (end < m.rows && row_differs(end)) ++end;
            differing += end - y;
            if (listed++ < 8) ranges += " " + std::to_string(y) + "-" + std::to_string(end - 1);
            y = end;
        }
        std::fprintf(stderr, "[rt] d3d12: glyph dump %llux%u format %d (%p) pass %u in %s: mirror %zu non-zero %zu "
                     "full; image (hr 0x%lx) %zu non-zero %zu full, %u rows differ from the mirror%s; title pages %s "
                     "%zu non-zero %zu full\n",
                     static_cast<unsigned long long>(desc_.Width), desc_.Height, int(desc_.Format),
                     static_cast<void*>(this), n, dir.c_str(), mz, mf, static_cast<unsigned long>(read), iz, iff,
                     differing, ranges.c_str(), pages.empty() ? "unread" : "read", pz, pf);
    }

    // The mirrors written since the last pass go to `batch` (one submission for the pass, MirrorBatch) when they are
    // a single slice of an uncompressed format; only the rows of the written pages are sent. Others, or with no
    // batch, take the blocking one-by-one copy as before.
    void upload_written_mirrors(MirrorBatch* batch) {
        std::lock_guard<std::mutex> lock(mirror_mutex_);
        std::vector<void*> pages;
        for (Mirror& m : mirrors_) {
            if (!m.bytes) continue;
            pages.resize(m.size / 4096 + 2);
            ULONG_PTR count = pages.size();
            DWORD granularity = 0;
            if (GetWriteWatch(WRITE_WATCH_FLAG_RESET, m.bytes, m.size, pages.data(), &count, &granularity) != 0 ||
                !count)
                continue;
            HRESULT hr = S_OK;
            Region r{};
            const bool batchable = batch && !m.tiled && region(m.subresource, nullptr, r) && r.slices == 1 &&
                                   r.block.block == 1 && r.rows == m.rows && m.pitch <= UINT32_MAX;
            bool batched = false;
            if (batchable) {
                // The rows the written pages cover (a page may hold the end of one row and the start of the next).
                const auto* base = static_cast<const std::byte*>(m.bytes);
                std::uint64_t low = UINT64_MAX, high = 0;
                for (ULONG_PTR i = 0; i < count; ++i) {
                    const auto at = std::uint64_t(static_cast<const std::byte*>(pages[i]) - base);
                    low = std::min(low, at);
                    high = std::max(high, at + (granularity ? granularity : 4096));
                }
                const std::uint32_t first = std::uint32_t(std::min<std::uint64_t>(low / m.pitch, m.rows));
                const std::uint32_t end = std::uint32_t(std::min<std::uint64_t>((high + m.pitch - 1) / m.pitch, m.rows));
                if (first >= end) continue;  // only the room past the subresource was written
                batch->rows_skipped += m.rows - (end - first);
                const std::uint64_t size = std::uint64_t(end - first) * m.pitch;
                std::uint64_t offset = 0;
                if (batch->reserve(size, offset)) {
                    batch->jobs.push_back({this, m.subresource, base + std::uint64_t(first) * m.pitch, offset, size,
                                           first, end - first, std::uint32_t(r.row_bytes / r.block.bytes),
                                           std::uint32_t(m.pitch)});
                    batch->bytes += size;
                    batched = true;
                }
            }
            if (!batched) {
                LARGE_INTEGER a{}, b{}, f{};
                QueryPerformanceCounter(&a);
                hr = m.tiled ? upload_tiled_mirror(m.bytes, m.size)
                             : cpu_copy(true, m.subresource, nullptr, m.bytes, UINT(m.pitch), UINT(m.pitch * m.rows));
                QueryPerformanceCounter(&b);
                QueryPerformanceFrequency(&f);
                if (batch) {
                    ++batch->fallbacks;
                    batch->fallback_ms += double(b.QuadPart - a.QuadPart) * 1000.0 / double(f.QuadPart);
                }
            }
            // Each resource logs its 1st, 2nd, 4th, 8th... upload, with how many sampled bytes are non-zero (a
            // video plane that stays all zero means the decoder never filled it).
            const unsigned n = ++m.uploads;
            if (n == 1 || n == 4 || n == 16 || n == 64 || n == 256 || n == 1024 || n % 4096 == 0)
                dump_glyph_cache(m, n);
            // Debugging (PROJECTL6_DUMP_MIRRORS=<dir>): A8 glyph caches after their 4th, 16th and 64th CPU write.
            if ((n == 4 || n == 16 || n == 64) && desc_.Format == DXGI_FORMAT_A8_UNORM) {
                char dir[MAX_PATH] = {};
                if (pl6_env::GetA("PROJECTL6_DUMP_MIRRORS", dir, sizeof dir)) {
                    char path[MAX_PATH];
                    std::snprintf(path, sizeof path, "%s/glyphs_%p_%u_%llux%u.pgm", dir, static_cast<void*>(this), n,
                                  static_cast<unsigned long long>(desc_.Width), desc_.Height);
                    if (std::FILE* f = std::fopen(path, "wb")) {
                        std::fprintf(f, "P5\n%llu %llu\n255\n", static_cast<unsigned long long>(m.pitch),
                                     static_cast<unsigned long long>(m.rows));
                        std::fwrite(m.bytes, 1, std::size_t(m.pitch * m.rows), f);
                        std::fclose(f);
                    }
                }
            }
            if ((n & (n - 1)) == 0) {
                const auto* b = static_cast<const std::uint8_t*>(m.bytes);
                unsigned sampled = 0, nonzero = 0;
                for (std::size_t i = 0; i < m.size; i += 997, ++sampled) nonzero += b[i] != 0;
                std::fprintf(stderr, "[rt] d3d12: mapped texture %llux%u format %d (%p) CPU-written upload #%u (hr 0x%x), "
                             "%u/%u sampled bytes non-zero\n",
                             static_cast<unsigned long long>(desc_.Width), desc_.Height, int(desc_.Format),
                             static_cast<void*>(this), n, unsigned(hr), nonzero, sampled);
            }
        }
    }

    // PROJECTL6_SHADOW_UPLOAD (1: the shadow is linear rows; 2: GFX10 64 KiB D tiles): every shadowed texture whose
    // host pages the title wrote since the last call (Windows write watch) has mip 0 of its first layer copied to
    // its image. A diagnostic stand-in for the console's unified memory; other mips and layers are not uploaded yet.
    static void upload_dirty_shadows() {
        static const int mode = [] {
            char v[8] = {};
            return pl6_env::GetA("PROJECTL6_SHADOW_UPLOAD", v, sizeof v) ? std::atoi(v) : 0;
        }();
        if (!mode || !texture_cpu_shadow()) return;
        static std::atomic<unsigned> calls{0};
        if (calls.fetch_add(1, std::memory_order_relaxed) % 500 == 0)
            std::fprintf(stderr, "[rt] d3d12: shadow uploads: call %u, %zu shadowed textures\n", calls.load(),
                         shadow_registry().size());
        std::lock_guard registry(shadow_registry_mutex());
        for (Resource* r : shadow_registry()) r->upload_shadow(mode);
    }

    void upload_shadow(int mode) {
        static std::atomic<unsigned> probes{0};
        void* page = nullptr;
        ULONG_PTR count = 1;
        DWORD granularity = 0;
        const UINT watch = shadow_ ? GetWriteWatch(0, shadow_, SIZE_T(shadow_bytes_), &page, &count, &granularity) : 1;
        if (probes.fetch_add(1, std::memory_order_relaxed) < 40)
            std::fprintf(stderr, "[rt] d3d12: shadow probe %llux%u format %d image %d watch %u dirty %llu (err %lu)\n",
                         static_cast<unsigned long long>(desc_.Width), desc_.Height, int(desc_.Format), image_ ? 1 : 0,
                         watch, static_cast<unsigned long long>(count), watch ? GetLastError() : 0ul);
        if (!shadow_ || !image_ || watch != 0 || !count) return;
        ResetWriteWatch(shadow_, SIZE_T(shadow_bytes_));
        Region region_out{};
        if (!region(0, nullptr, region_out) || !region_out.rows) return;
        const pl6::BlockFormat block = region_out.block;
        const std::uint64_t row = region_out.row_bytes, rows = region_out.rows;
        std::vector<std::byte> linear(row * rows);
        const auto* src = static_cast<const std::byte*>(shadow_);
        bool ok = false;
        if (mode == 2) {
            ok = pl6::detile_surface_64k(std::span<const std::byte>(src, shadow_bytes_), linear,
                                             binding_.width, binding_.height, block.bytes,
                                             block.block ? block.block : 1);
        }
        if (!ok) {
            if (row * rows > shadow_bytes_) return;
            std::memcpy(linear.data(), src, row * rows);
            ok = true;
        }
        const HRESULT hr = cpu_copy(true, 0, nullptr, linear.data(), UINT(row), UINT(row * rows));
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 64)
            std::fprintf(stderr, "[rt] d3d12: shadow upload %ux%u format %d (%llu B rows x %llu, mode %d) -> 0x%08lx\n",
                         binding_.width, binding_.height, int(desc_.Format), static_cast<unsigned long long>(row),
                         static_cast<unsigned long long>(rows), mode, static_cast<unsigned long>(hr));
    }

    D3D12_GPU_VIRTUAL_ADDRESS shadow_address() {
        std::lock_guard<std::mutex> lock(shadow_mutex_);
        if (!shadow_) {
            const pl6::BlockFormat block = pl6::block_format(format_, VK_IMAGE_ASPECT_COLOR_BIT);
            const UINT64 texel = block.bytes ? block.bytes : 16;
            const UINT64 edge = block.block ? block.block : 1;
            UINT64 bytes = 0;
            const UINT mips = desc_.MipLevels ? desc_.MipLevels : 1;
            const UINT64 layers = desc_.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : desc_.DepthOrArraySize;
            for (UINT m = 0; m < mips && m < 16; ++m) {
                const UINT64 w = std::max<UINT64>(1, desc_.Width >> m), h = std::max<UINT64>(1, desc_.Height >> m);
                const UINT64 d = desc_.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
                                     ? std::max<UINT64>(1, UINT64(desc_.DepthOrArraySize) >> m)
                                     : 1;
                bytes += ((w + edge - 1) / edge) * ((h + edge - 1) / edge) * texel * d;
            }
            bytes = (bytes * layers + 0xffff) & ~UINT64(0xffff);
            // 1 MiB reserved past the end: a title write beyond the texture's size faults there instead of
            // landing in whatever the next allocation is.
            shadow_ = VirtualAlloc(nullptr, bytes + (1u << 20), MEM_RESERVE | MEM_WRITE_WATCH, PAGE_NOACCESS);
            if (shadow_ && !VirtualAlloc(shadow_, bytes, MEM_COMMIT, PAGE_READWRITE)) {
                VirtualFree(shadow_, 0, MEM_RELEASE);
                shadow_ = nullptr;
            }
            shadow_bytes_ = shadow_ ? bytes : 0;
            if (shadow_) {
                std::lock_guard registry(shadow_registry_mutex());
                shadow_registry().insert(this);
            }
            static std::atomic<unsigned> logged{0};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 96)
                std::fprintf(stderr, "[rt] d3d12: texture %llux%u format %d asked for its GPU address: %llu bytes of "
                             "host pages at %p stand in\n",
                             static_cast<unsigned long long>(desc_.Width), desc_.Height, int(desc_.Format),
                             static_cast<unsigned long long>(bytes), shadow_);
        }
        return reinterpret_cast<D3D12_GPU_VIRTUAL_ADDRESS>(shadow_);
    }

    //
    // The node masks read back as the one node of a single adapter (0 becomes 1), and the heap flags as the runtime
    // resolves them: the caller's, without the two creation-only bits (CREATE_NOT_RESIDENT, CREATE_NOT_ZEROED), plus
    // the DENY bits of the resource classes this resource is not (buffers 0xC0, textures without render-target or
    // depth use 0x44, the others 0x84). Measured on the PC runtime and WARP (d3d12_node_mask_test).
    HRESULT STDMETHODCALLTYPE GetHeapProperties(D3D12_HEAP_PROPERTIES* properties, D3D12_HEAP_FLAGS* flags) override {
        if (reserved_) return E_INVALIDARG;
        if (properties) {
            *properties = heap_;
            if (!properties->CreationNodeMask) properties->CreationNodeMask = 1;
            if (!properties->VisibleNodeMask) properties->VisibleNodeMask = 1;
        }
        if (flags) *flags = resolved_heap_flags();
        return S_OK;
    }

    D3D12_HEAP_FLAGS resolved_heap_flags() const {
        const UINT deny_buffers = D3D12_HEAP_FLAG_DENY_BUFFERS, deny_rt_ds = D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES,
                   deny_non_rt_ds = D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES;
        UINT deny = deny_buffers | deny_rt_ds;  // a texture without render-target or depth use
        if (desc_.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
            deny = deny_rt_ds | deny_non_rt_ds;
        else if (desc_.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
            deny = deny_buffers | deny_non_rt_ds;
        const UINT creation_only = D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
        // A placed resource reports its heap's flags as they are (an ALLOW_ALL heap reads back 0): the DENY bits
        // are the runtime's choice only for the implicit heap of a committed resource (d3d12_heap_properties_test).
        if (placed_) return D3D12_HEAP_FLAGS(UINT(heap_flags_) & ~creation_only);
        return D3D12_HEAP_FLAGS((UINT(heap_flags_) & ~creation_only) | deny);
    }

    // Buffers on upload and readback heaps are mapped persistently; the ranges are hints, as on D3D12, except that
    // the host runtime refuses a non-empty read range that ends past the buffer. A texture in a CPU-visible heap has
    // no pointer to give (its layout is the driver's), so D3D12 only lets it be mapped with a null pointer, before
    // WriteToSubresource/ReadFromSubresource.
    //
    // The console maps textures as well: its memory is unified and a texture's subresource has a CPU address in the
    // layout XG reports (linear here, rows 256-byte aligned). The retail title maps one to fill it on the CPU (RVA
    // 0x5121768, a 256x1 R16G16B16A16 gradient); refused, it falls back to a CPU image it sizes as 0 bytes for that
    // format and writes 4 KiB past it (heap corruption, AV at RVA 0x13360a3). A texture mapped with a pointer gets a
    // host mirror of the subresource in that layout, and Unmap uploads the mirror into the image.
    HRESULT STDMETHODCALLTYPE Map(UINT subresource, const D3D12_RANGE* read, void** data) override {
        const pl6::frame_times::OutsideScope pl6_outside{pl6::frame_times::kOutsideMap};  // PROJECTL6_FRAME_TIMES
        if (mem_stats_va_ && (!read || read->End > read->Begin))
            pl6::mem_stats::Stats::get().note_cpu_read(mem_stats_va_);
        if (image_) {
            VkImageSubresourceRange range{};
            if (subresource == pl6::all_subresources || !pl6::image_range(binding_, subresource, range))
                return E_INVALIDARG;
            if (!data) return cpu_visible() ? S_OK : E_INVALIDARG;
            *data = nullptr;
            Region r{};
            if (!region(subresource, nullptr, r) || !r.rows || !r.slices) return E_INVALIDARG;
            {
                // A texture on the title's pages maps to them, as on the console (attach_title_pages): what the
                // title writes there is uploaded at Unmap and on every submission after a change.
                std::lock_guard<std::mutex> lock(mirror_mutex_);
                if (title_pages_ && subresource == 0) {
                    *data = const_cast<std::uint8_t*>(title_pages_);
                    return S_OK;
                }
            }
            {
                // Registered first: the upload loop takes the registry lock and then mirror_mutex_, so Map must not
                // take them the other way round.
                std::lock_guard registry(shadow_registry_mutex());
                mirror_registry().insert(this);
            }
            std::lock_guard<std::mutex> lock(mirror_mutex_);
            for (Mirror& m : mirrors_)
                if (m.subresource == subresource) {
                    *data = m.bytes;
                    return S_OK;
                }
            Mirror m;
            m.subresource = subresource;
            m.pitch = (r.row_bytes + 255) & ~std::uint64_t(255);
            m.rows = r.rows;
            // Write-watched pages (zeroed by the OS), so later CPU writes are found without an Unmap.
            m.size = m.pitch * r.rows * r.slices;
            // The console title maps subresource 0 and reaches the other mips itself, at their offsets in the Xbox
            // layout (game RVA 0x5121690 adds the mip offset to the mapped pointer; the CPU depth pyramid at
            // 0x55baf60 writes every mip that way). Subresource 0's mirror spans room for the whole resource:
            // every subresource rounded to 64 KiB with padded rows, and at least the end of the read range.
            std::uint64_t whole = 0;
            if (subresource == 0) {
                for (UINT s = 0;; ++s) {
                    Region q{};
                    VkImageSubresourceRange qr{};
                    if (s > 4096 || !pl6::image_range(binding_, s, qr) || !region(s, nullptr, q)) break;
                    const std::uint64_t pitch = (q.row_bytes + 255) & ~std::uint64_t(255);
                    whole += ((pitch * ((q.rows + 63) & ~63u) * q.slices) + 0xFFFF) & ~std::uint64_t(0xFFFF);
                }
                if (read && read->End > read->Begin) whole = std::max<std::uint64_t>(whole, read->End);
            }
            std::uint64_t alloc = std::max(m.size, whole);
            if (xg_mode_) {
                // PROJECTL6_XG_TILED: the title writes the XG tiled layout of every mip and slice from subresource 0's
                // address (note_xbox_desc); uploads detile it (upload_tiled_mirror).
                const auto chain = std::make_unique<pl6::gfx10_swizzle::Chain>();
                if (subresource == 0 && console_chain(xg_mode_, *chain)) {
                    m.tiled = true;
                    alloc = std::max<std::uint64_t>(alloc,
                                                    chain->slice_size * std::max<std::uint32_t>(1, desc_.DepthOrArraySize));
                    m.size = std::size_t(alloc);
                } else {
                    log_once("a texture in an XG tiled layout is mapped at a subresource other than 0 (or has no "
                             "chain); its mirror stays linear. Subresource",
                             int(subresource));
                }
            }
            m.bytes = VirtualAlloc(nullptr, alloc, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE);
            if (!m.bytes) return E_OUTOFMEMORY;
            mirrors_.push_back(m);
            *data = m.bytes;
            static std::atomic<unsigned> logged{0};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 8)
                std::fprintf(stderr, "[rt] d3d12: texture %llux%u format %d subresource %u mapped: a %llu-byte host "
                             "mirror (row pitch %llu) is uploaded at Unmap\n",
                             static_cast<unsigned long long>(desc_.Width), desc_.Height, int(desc_.Format),
                             subresource, static_cast<unsigned long long>(mirrors_.back().size),
                             static_cast<unsigned long long>(mirrors_.back().pitch));
            return S_OK;
        }
        if (!mapped_ || subresource != 0) return E_INVALIDARG;
        if (read && read->Begin < read->End && read->End > desc_.Width) return E_INVALIDARG;
        if (data) *data = mapped_;
        return S_OK;
    }
    void STDMETHODCALLTYPE Unmap(UINT subresource, const D3D12_RANGE*) override {
        const pl6::frame_times::OutsideScope pl6_outside{pl6::frame_times::kOutsideMap};  // PROJECTL6_FRAME_TIMES
        if (!image_) return;
        std::unique_lock<std::mutex> lock(mirror_mutex_);
        if (title_pages_ && subresource == 0) {
            upload_title_pages_locked();
            return;
        }
        for (Mirror& m : mirrors_)
            if (m.subresource == subresource) {
                // Debugging (PROJECTL6_DUMP_MIRRORS=<dir>): the first Unmaps of each one-byte texture (the UI's A8 glyph
                // caches) as PGM files, to see the layout the title writes.
                static const std::string dump_dir = [] {
                    char v[MAX_PATH] = {};
                    return pl6_env::GetA("PROJECTL6_DUMP_MIRRORS", v, sizeof v) ? std::string(v) : std::string();
                }();
                if (!dump_dir.empty() && (desc_.Format == DXGI_FORMAT_A8_UNORM || desc_.Format == DXGI_FORMAT_R8_UNORM)) {
                    static std::atomic<unsigned> dumps{0};
                    const unsigned k = dumps.fetch_add(1);
                    if (k < 24) {
                        char path[MAX_PATH];
                        std::snprintf(path, sizeof path, "%s/mirror_%02u_%llux%u_f%d.pgm", dump_dir.c_str(), k,
                                      static_cast<unsigned long long>(desc_.Width), desc_.Height, int(desc_.Format));
                        if (std::FILE* f = std::fopen(path, "wb")) {
                            std::fprintf(f, "P5\n%llu %llu\n255\n", static_cast<unsigned long long>(m.pitch),
                                         static_cast<unsigned long long>(m.rows));
                            std::fwrite(m.bytes, 1, std::size_t(m.pitch * m.rows), f);
                            std::fclose(f);
                        }
                    }
                }
                // The copy waits for the GPU; it runs without mirror_mutex_ (the mirror's bytes live as long as the
                // resource, which the caller holds), so an upload pass is not held up behind it.
                if (m.tiled) {
                    const HRESULT tiled_hr = upload_tiled_mirror(m.bytes, m.size);
                    if (FAILED(tiled_hr))
                        log_once("a mapped texture's tiled mirror could not be uploaded at Unmap; HRESULT", int(tiled_hr));
                    return;
                }
                void* const bytes = m.bytes;
                const UINT pitch = UINT(m.pitch), total = UINT(m.pitch * m.rows);
                lock.unlock();
                const HRESULT hr = cpu_copy(true, subresource, nullptr, bytes, pitch, total);
                static std::atomic<unsigned> unmaps{0};
                const unsigned u = unmaps.fetch_add(1, std::memory_order_relaxed) + 1;
                if ((u & (u - 1)) == 0)
                    std::fprintf(stderr, "[rt] d3d12: Unmap #%u uploads texture %llux%u format %d\n", u,
                                 static_cast<unsigned long long>(desc_.Width), desc_.Height, int(desc_.Format));
                if (FAILED(hr)) log_once("a mapped texture's mirror could not be uploaded at Unmap; HRESULT", int(hr));
                return;
            }
    }

    // CPU copies into and out of a texture subresource. D3D12 completes them before returning and leaves it to
    // the application to keep the GPU off the subresource meanwhile, so a blocking copy is the whole contract.
    HRESULT STDMETHODCALLTYPE WriteToSubresource(UINT subresource, const D3D12_BOX* box, const void* data,
                                                 UINT row_pitch, UINT depth_pitch) override {
        return cpu_copy(true, subresource, box, const_cast<void*>(data), row_pitch, depth_pitch);
    }
    HRESULT STDMETHODCALLTYPE ReadFromSubresource(void* data, UINT row_pitch, UINT depth_pitch, UINT subresource,
                                                  const D3D12_BOX* box) override {
        return cpu_copy(false, subresource, box, data, row_pitch, depth_pitch);
    }

private:
    // One subresource region in copy units: rows of texels, or of 4x4 blocks for block-compressed formats.
    struct Region {
        VkImageSubresourceLayers layers;
        D3D12_BOX box;
        pl6::BlockFormat block;
        std::uint32_t rows;
        std::uint64_t row_bytes;
        std::uint32_t slices;
    };

    // The region a copy names, or false when D3D12 would reject it: an unknown subresource, a box whose right,
    // bottom or back edge lies past the mip's, or one that cuts a compressed block anywhere but at the mip edge.
    // An empty or inverted box that passes those checks is no copy at all: `rows` and `slices` are 0, and the host
    // runtime answers S_OK without touching a byte (d3d12_subresource_copy_test, RTX 3060 / 610.88).
    bool region(UINT subresource, const D3D12_BOX* box, Region& out) const {
        VkImageSubresourceRange range{};
        if (subresource == pl6::all_subresources || !pl6::image_range(binding_, subresource, range)) return false;
        if (binding_.samples > 1) return false;  // D3D12 has no CPU copies of multisampled textures; Vulkan neither
        const std::uint32_t mip = range.baseMipLevel;
        const std::uint32_t width = std::max(1u, binding_.width >> mip), height = std::max(1u, binding_.height >> mip);
        const std::uint32_t depth = binding_.volume ? std::max(1u, binding_.depth >> mip) : 1;
        out.box = box ? *box : D3D12_BOX{0, 0, 0, width, height, depth};
        const D3D12_BOX& b = out.box;
        if (b.right > width || b.bottom > height || b.back > depth) return false;
        out.block = pl6::copy_block_format(binding_, range.aspectMask);
        if (!out.block.bytes) return false;
        const std::uint32_t k = out.block.block;
        if (b.left % k || b.top % k || (b.right % k && b.right != width) || (b.bottom % k && b.bottom != height))
            return false;
        out.layers = {range.aspectMask, mip, range.baseArrayLayer, 1};
        if (b.left >= b.right || b.top >= b.bottom || b.front >= b.back) {
            out.rows = 0;
            out.row_bytes = 0;
            out.slices = 0;
            return true;
        }
        out.rows = (b.bottom - b.top + k - 1) / k;
        out.row_bytes = std::uint64_t((b.right - b.left + k - 1) / k) * out.block.bytes;
        out.slices = b.back - b.front;
        return true;
    }

    HRESULT cpu_copy(bool write, UINT subresource, const D3D12_BOX* box, void* data, UINT row_pitch,
                     UINT depth_pitch) {
        if (!image_ || !data) return E_INVALIDARG;
        Region r{};
        if (!region(subresource, box, r)) return E_INVALIDARG;
        if (!r.rows || !r.slices) return S_OK;  // an empty box: nothing to copy
        // The pitches are not checked, as on the host runtime: rows or slices that overlap (a pitch smaller than a
        // row, or 0) are copied in order, row by row and slice by slice, so on a read the last one wins.
        if (!cpu_visible())
            log_once(write ? "WriteToSubresource on a texture outside a CPU-visible heap; heap type"
                           : "ReadFromSubresource on a texture outside a CPU-visible heap; heap type",
                     heap_.Type);
        auto* bytes = static_cast<std::byte*>(data);
        // Between the application's pitches and `pitch`, the one a copy reads or writes.
        const auto pack = [&](std::byte* to, std::uint64_t pitch) {
            for (std::uint32_t z = 0; z < r.slices; ++z)
                for (std::uint32_t y = 0; y < r.rows; ++y)
                    std::memcpy(to + (std::uint64_t(z) * r.rows + y) * pitch,
                                bytes + std::uint64_t(z) * depth_pitch + std::uint64_t(y) * row_pitch, r.row_bytes);
        };
        const auto unpack = [&](const std::byte* from, std::uint64_t pitch) {
            for (std::uint32_t z = 0; z < r.slices; ++z)
                for (std::uint32_t y = 0; y < r.rows; ++y)
                    std::memcpy(bytes + std::uint64_t(z) * depth_pitch + std::uint64_t(y) * row_pitch,
                                from + (std::uint64_t(z) * r.rows + y) * pitch, r.row_bytes);
        };
        // On the host only while the subresource is in GENERAL: it is from creation, and stays there until a
        // barrier moves it (D3D12's COMMON is GENERAL). Any other layout goes through the staging copy, which
        // moves it as a CopyTextureRegion would.
        if (host_transfer_ && device_.context->layout(id(), subresource) == VK_IMAGE_LAYOUT_GENERAL) {
            std::vector<std::byte> packed(r.row_bytes * r.rows * r.slices);
            if (write) pack(packed.data(), r.row_bytes);
            if (!host_copy(write, r, packed.data())) return E_FAIL;
            if (!write) unpack(packed.data(), r.row_bytes);
            return S_OK;
        }
        return staged_copy(write, subresource, r, pack, unpack);
    }

    // Tightly packed `memory` to or from the region, with VK_EXT_host_image_copy.
    bool host_copy(bool write, const Region& r, void* memory) {
        const VkOffset3D offset{std::int32_t(r.box.left), std::int32_t(r.box.top), std::int32_t(r.box.front)};
        const VkExtent3D extent{r.box.right - r.box.left, r.box.bottom - r.box.top, r.slices};
        const VkDevice dev = device_.info.device;
        if (write) {
            VkMemoryToImageCopyEXT copy{VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY_EXT};
            copy.pHostPointer = memory;
            copy.imageSubresource = r.layers;
            copy.imageOffset = offset;
            copy.imageExtent = extent;
            VkCopyMemoryToImageInfoEXT info{VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO_EXT};
            info.dstImage = image_;
            info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            info.regionCount = 1;
            info.pRegions = &copy;
            return device_.copy_memory_to_image(dev, &info) == VK_SUCCESS;
        }
        VkImageToMemoryCopyEXT copy{VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY_EXT};
        copy.pHostPointer = memory;
        copy.imageSubresource = r.layers;
        copy.imageOffset = offset;
        copy.imageExtent = extent;
        VkCopyImageToMemoryInfoEXT info{VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO_EXT};
        info.srcImage = image_;
        info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.regionCount = 1;
        info.pRegions = &copy;
        return device_.copy_image_to_memory(dev, &info) == VK_SUCCESS;
    }

    // Every subresource of a new host-transfer image to GENERAL, zero-filled unless the heap said not to.
    bool host_initialize() {
        const VkDevice dev = device_.info.device;
        VkHostImageLayoutTransitionInfoEXT transition{VK_STRUCTURE_TYPE_HOST_IMAGE_LAYOUT_TRANSITION_INFO_EXT};
        transition.image = image_;
        transition.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        transition.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        transition.subresourceRange = {binding_.aspects, 0, binding_.mip_levels, 0,
                                       binding_.volume ? VK_REMAINING_ARRAY_LAYERS : binding_.array_layers};
        if (device_.transition_image_layout(dev, 1, &transition) != VK_SUCCESS) return false;
        if (binding_.not_zeroed) return true;
        const std::uint32_t planes = pl6::two_planes(binding_) ? 2 : 1;
        const std::uint32_t per_plane = binding_.mip_levels * binding_.array_layers;
        std::vector<std::byte> zero;
        for (UINT subresource = 0; subresource < planes * per_plane; ++subresource) {
            Region r{};
            if (!region(subresource, nullptr, r)) return false;
            zero.assign(r.row_bytes * r.rows * r.slices, std::byte{0});
            if (!host_copy(true, r, zero.data())) return false;
        }
        return true;
    }

    // A host-visible buffer at D3D12's footprint pitch, copied to or from the subresource by a CopyTextureRegion
    // replayed on the device's queue, then waited for. The replay handles the layout (and a first use's zero fill)
    // exactly as it does for the application's own copies.
    template<class Pack, class Unpack>
    HRESULT staged_copy(bool write, UINT subresource, const Region& r, const Pack& pack, const Unpack& unpack) {
        StagedPiece one{subresource, r, pack, unpack};
        return staged_copies(write, &one, 1);
    }

    // One subresource of a staged copy (staged_copies): its region, and how its bytes go to and from the staging
    // buffer at `pitch`.
    struct StagedPiece {
        UINT subresource;
        Region r;
        std::function<void(std::byte*, std::uint64_t)> pack;
        std::function<void(const std::byte*, std::uint64_t)> unpack;
    };

    // Several subresources in one staging buffer, one command list and one submission (PROJECTL6_STAGING_BATCH: a
    // texture's mips and slices at once; before, one submission per subresource). The staging lock is held only to
    // record and submit: room on the queue (its 64 command buffers) and a retry after a refusal are waited for
    // outside it (PROJECTL6_STAGING_WAIT_OUTSIDE, default on). Run 106: the title-layout thread waited for a free
    // command buffer, then for the GPU, holding staging_mutex, while title threads in Unmap and ExecuteCommandLists
    // waited behind it for seconds.
    HRESULT staged_copies(bool write, StagedPiece* pieces, std::size_t count) {
        // PROJECTL6_FRAME_TIMES: staging_ms (and staging_on_present_thread_ms); a read also staging_read_ms.
        const pl6::frame_times::OutsideScope timed{pl6::frame_times::kStaging, false};
        const pl6::frame_times::OutsideScope timed_read{write ? pl6::frame_times::kAllExtras
                                                                  : pl6::frame_times::kStagingRead, false};
        pl6::frame_times::count(pl6::frame_times::kStagingCopies);
        auto& vk = device_.context->vk;
        const VkDevice dev = device_.info.device;
        std::vector<std::uint64_t> pitches(count), offsets(count);
        pl6::ResourceBinding staging{};
        for (std::size_t i = 0; i < count; ++i) {
            const Region& r = pieces[i].r;
            pitches[i] = (r.row_bytes + D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1) / D3D12_TEXTURE_DATA_PITCH_ALIGNMENT *
                         D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
            staging.size = (staging.size + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1) /
                           D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT * D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
            offsets[i] = staging.size;
            staging.size += pitches[i] * r.rows * r.slices;
        }
        // PROJECTL6_STAGING_POOL: a write of up to 16 MiB takes a mapped block of its size class (DeviceState).
        const unsigned pool_class = write && DeviceState::staging_pool_on() ? DeviceState::staging_class(staging.size)
                                                                            : DeviceState::kStagingClasses;
        const bool pooled = pool_class < DeviceState::kStagingClasses;
        const std::uint64_t class_bytes = pooled ? std::uint64_t(1) << (DeviceState::kStagingMinShift + pool_class) : 0;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        void* mapped = nullptr;
        DeviceState::StagingBlock block{};
        const bool from_pool = pooled && device_.staging_pool_take(pool_class, block);
        if (from_pool) {
            staging.buffer = block.buffer;
            memory = block.memory;
            mapped = block.mapped;
            device_.staging_pool_hits.fetch_add(1, std::memory_order_relaxed);
        } else if (pooled) {
            device_.staging_pool_misses.fetch_add(1, std::memory_order_relaxed);
        } else if (write) {
            device_.staging_pool_bypass.fetch_add(1, std::memory_order_relaxed);
        }
        const auto release = [&](HRESULT hr) {
            if (pooled && mapped) {  // a whole block (taken, or made and mapped): back to the pool
                device_.staging_pool_give({staging.buffer, memory, mapped, class_bytes});
                return hr;
            }
            if (memory) vk.vkFreeMemory(dev, memory, nullptr);  // unmaps it
            vk.vkDestroyBuffer(dev, staging.buffer, nullptr);
            return hr;
        };
        if (!from_pool) {
            VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            info.size = pooled ? class_bytes : staging.size;
            info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;  // storage: D24 depth conversion
            device_.share(info);
            if (vk.vkCreateBuffer(dev, &info, nullptr, &staging.buffer) != VK_SUCCESS) return E_OUTOFMEMORY;
            VkMemoryRequirements requirements{};
            vk.vkGetBufferMemoryRequirements(dev, staging.buffer, &requirements);
            memory = device_.allocate(requirements, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                      write ? 0 : VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            if (!memory || vk.vkBindBufferMemory(dev, staging.buffer, memory, 0) != VK_SUCCESS ||
                vk.vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
                mapped = nullptr;  // not a pool block: freed
                return release(E_OUTOFMEMORY);
            }
        }
        if (write)
            for (std::size_t i = 0; i < count; ++i)
                pieces[i].pack(static_cast<std::byte*>(mapped) + offsets[i], pitches[i]);

        // The staging buffer is a resource only for the length of this call; its ID is its binding's address,
        // which no COM resource can share.
        const auto staging_id = reinterpret_cast<pl6::ResourceId>(&staging);
        pl6::CommandList list;
        for (std::size_t i = 0; i < count; ++i) {
            const Region& r = pieces[i].r;
            const std::uint32_t k = r.block.block;
            const pl6::CopyLocation texture{id(), false, pieces[i].subresource, 0, 0, 0, 0, 0};
            const pl6::CopyLocation placed{staging_id, true, 0, offsets[i],
                                               std::uint32_t(r.row_bytes / r.block.bytes) * k, r.rows * k, r.slices,
                                               std::uint32_t(pitches[i])};
            pl6::CopyTexture copy{};
            if (write) {
                copy = {texture, r.box.left, r.box.top, r.box.front, placed, false, {}};
            } else {
                copy = {placed, 0, 0, 0, texture, true,
                        {r.box.left, r.box.top, r.box.front, r.box.right, r.box.bottom, r.box.back}};
            }
            if (!list.copy_texture(copy)) return release(E_INVALIDARG);
        }
        if (!list.close()) return release(E_INVALIDARG);
        device_.context->add_resource(staging_id, staging);
        pl6::ReplayResult result = pl6::ReplayResult::unsupported;
        std::uint64_t wait_value = 0;
        // PROJECTL6_STAGING_DIRECT (default on; =0 waits as before): a write is not waited for. Every D3D12 queue
        // shares this VkQueue, so the copy runs before any work the title submits after WriteToSubresource returns,
        // and D3D12 requires that no GPU work in flight uses the subresource meanwhile; the packed data is in the
        // staging buffer already. Before, the title thread waited for every frame queued ahead of the copy (runs
        // 102/103: 20-25 s in all, 1.4 s for a 256-byte write). The staging buffer is freed once the copy is done.
        static const bool direct = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_STAGING_DIRECT", v, sizeof v) && v[0] == '0');
        }();
        static const bool wait_outside = [] {
            char v[4] = {};
            return !(pl6_env::GetA("PROJECTL6_STAGING_WAIT_OUTSIDE", v, sizeof v) && v[0] == '0');
        }();
        bool retired = false;
        const auto lock_start = std::chrono::steady_clock::now();
        double lock_wait_ms = 0;
        // A refusal with the device still there is most likely memory (VRAM full): the second try comes after
        // every queue's submitted work has finished, which frees retired descriptor-table generations and copy
        // scratch, instead of handing the title an E_FAIL for its texture upload.
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (attempt) {
                if (device_.context->is_device_lost()) break;
                if (wait_outside) device_.context->wait_retire_ticket(device_.context->submitted_retire_ticket());
            }
            std::unique_lock lock(device_.staging_mutex);
            if (!attempt) lock_wait_ms = std::chrono::duration<double, std::milli>(
                                             std::chrono::steady_clock::now() - lock_start).count();
            device_.retire_staging(false);
            if (!device_.staging_queue) {
                device_.staging_queue = std::make_unique<pl6::VulkanQueue>(*device_.context, device_.info.queue,
                                                                               device_.info.queue_family);
            }
            if (!device_.staging_queue->ok()) break;
            if (attempt && !wait_outside) device_.context->wait_retire_ticket(device_.context->submitted_retire_ticket());
            // Room on the queue, waited for with the lock released.
            for (std::uint64_t room = 0; wait_outside && !device_.staging_queue->has_room(room);) {
                lock.unlock();
                device_.staging_queue->wait_progress(room, 100'000'000ull);
                if (device_.context->is_device_lost()) break;
                lock.lock();
            }
            if (!lock.owns_lock()) break;  // device lost
            const pl6::CommandList* lists[] = {&list};
            static const bool old_idle = pl6_env::GetA("PROJECTL6_STAGING_IDLE", nullptr, 0) > 0;
            if (!old_idle && !device_.staging_fence)
                device_.staging_fence = std::make_unique<pl6::VulkanFence>(*device_.context, 0);
            // The copy and the fence's signal in one submit (PROJECTL6_STAGING_ONE_SUBMIT; =0: two, as before).
            const VkSemaphore staging_signal =
                !old_idle && device_.staging_fence ? device_.staging_fence->semaphore() : VK_NULL_HANDLE;
            bool signalled = false;
            result = device_.staging_queue->execute_signal(lists, staging_signal, device_.staging_value + 1, signalled);
            if (result == pl6::ReplayResult::success) {
                if (staging_signal && signalled) {
                    wait_value = ++device_.staging_value;
                    if (direct && write) {
                        device_.staging_retire.push_back(
                            {wait_value, staging.buffer, memory, pooled ? mapped : nullptr, class_bytes});
                        retired = true;
                        wait_value = 0;
                    }
                } else if (!device_.staging_queue->idle()) {
                    result = pl6::ReplayResult::unsupported;
                }
            }
            if (result == pl6::ReplayResult::success) break;
        }
        note_staging(count, staging.size, lock_wait_ms, device_);
        const auto wait_start = std::chrono::steady_clock::now();
        // Diagnostic only: waited in 5 s slices, each logged with the GPU queues, and then waited for still (run 78:
        // a title thread sat here for good behind a GPU-wide stall, with nothing in the log).
        if (wait_value) {
            bool reached = false;
            for (unsigned slice = 1; !reached; ++slice) {
                reached = device_.staging_fence->wait(wait_value, 5'000'000'000ull);
                if (reached || device_.context->is_device_lost()) break;
                std::string queues = device_.context->debug_queues();
                if (queues.size() > 6000) queues.resize(6000);
                std::fprintf(stderr, "[rt] d3d12: staging copy waited %u s (tid %lu, staging value %llu), GPU queues:\n%s",
                             slice * 5, GetCurrentThreadId(), static_cast<unsigned long long>(wait_value), queues.c_str());
            }
            if (!reached) result = pl6::ReplayResult::unsupported;
        }
        if (const double waited =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wait_start).count();
            waited >= 100.0) {  // the GPU queue's earlier work, finished before this copy is
            static std::atomic<unsigned> slow{0};
            const unsigned n = slow.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 16 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "[rt] d3d12: staging %s of %llu bytes waited %.1f ms for the GPU (#%u, tid %lu)\n",
                             write ? "write" : "read", static_cast<unsigned long long>(staging.size), waited, n,
                             GetCurrentThreadId());
        }
        device_.context->remove_resource(staging_id);
        if (retired) return S_OK;  // the buffer and memory are freed by retire_staging
        if (result != pl6::ReplayResult::success) {
            log_once("WriteToSubresource/ReadFromSubresource staging copy failed; replay result", int(result));
            return release(E_FAIL);
        }
        if (!write)
            for (std::size_t i = 0; i < count; ++i)
                pieces[i].unpack(static_cast<const std::byte*>(mapped) + offsets[i], pitches[i]);
        return release(S_OK);
    }

    // Staging statistics, logged every 5 s when there were submissions: how many, how many subresources, bytes,
    // and the longest wait for staging_mutex.
    static void note_staging(std::size_t pieces, std::uint64_t bytes, double lock_wait_ms, DeviceState& d) {
        static std::mutex m;
        static std::uint64_t submits = 0, subresources = 0, total = 0;
        static double longest = 0;
        static ULONGLONG since = 0;
        std::lock_guard lock(m);
        ++submits;
        subresources += pieces;
        total += bytes;
        longest = std::max(longest, lock_wait_ms);
        const ULONGLONG now = GetTickCount64();
        if (!since) since = now;
        if (now - since < 5000) return;
        std::uint64_t kept = 0;
        {
            std::lock_guard pool(d.staging_pool_mutex);
            kept = d.staging_pool_bytes;
        }
        std::fprintf(stderr, "[rt] d3d12: staging in %.1f s: %llu submissions, %llu subresources, %.1f MiB; longest "
                     "wait for the staging lock %.1f ms | PROJECTL6_STAGING_POOL %s: hits %llu, misses %llu, freed over the "
                     "cap %llu, not pooled (over 16 MiB) %llu, kept %.1f MiB\n", (now - since) / 1000.0,
                     static_cast<unsigned long long>(submits), static_cast<unsigned long long>(subresources),
                     total / 1048576.0, longest, DeviceState::staging_pool_on() ? "on" : "off",
                     static_cast<unsigned long long>(d.staging_pool_hits.exchange(0, std::memory_order_relaxed)),
                     static_cast<unsigned long long>(d.staging_pool_misses.exchange(0, std::memory_order_relaxed)),
                     static_cast<unsigned long long>(d.staging_pool_freed.exchange(0, std::memory_order_relaxed)),
                     static_cast<unsigned long long>(d.staging_pool_bypass.exchange(0, std::memory_order_relaxed)),
                     kept / 1048576.0);
        submits = subresources = total = 0;
        longest = 0;
        since = now;
    }

    bool cpu_visible() const {
        if (heap_.Type == D3D12_HEAP_TYPE_UPLOAD || heap_.Type == D3D12_HEAP_TYPE_READBACK) return true;
        return heap_.Type == D3D12_HEAP_TYPE_CUSTOM && heap_.CPUPageProperty != D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE &&
               heap_.CPUPageProperty != D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    }

    // Only these heaps hold bytes the CPU writes. READBACK is CPU-visible but GPU-written, and DEFAULT arena memory
    // is also GPU-written; both can hold stale bytes at replay time, so host_at() must not read them as inputs.
    bool cpu_writable() const {
        if (heap_.Type == D3D12_HEAP_TYPE_UPLOAD) return true;
        return heap_.Type == D3D12_HEAP_TYPE_CUSTOM &&
               (heap_.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK ||
                heap_.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE);
    }

    DeviceState& device_;
    D3D12_RESOURCE_DESC desc_;
    D3D12_HEAP_PROPERTIES heap_;
    D3D12_HEAP_FLAGS heap_flags_;
    VkImage image_ = VK_NULL_HANDLE;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkMemoryPropertyFlags memory_flags_ = 0;
    VkAccelerationStructureKHR accel_ = VK_NULL_HANDLE;
    void* mapped_ = nullptr;
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    std::vector<VkFormat> view_formats_;  // creation-time castable list; empty means no restriction
    std::vector<DXGI_FORMAT> castable_formats_;  // the same list as the application gave it
    bool r9g9b9e5_as_r32_uint_ = false;
    bool e5_views_ = false;  // PROJECTL6_R32_E5_VIEWS (TextureCreateInfo::e5_views)
    alignas(8) mutable std::uint64_t image_address_ = 0;  // what a T# names the texture by (image_address())
    // PROJECTL6_TEXTURE_REPLACE (texture_replaced): runtime image addresses of older textures the title placed at this
    // texture's title address, whose T#s now resolve to this image; and whether this texture's own address (and those)
    // went on to a newer one. image_owner_mutex().
    std::vector<std::uint64_t> inherited_addresses_;
    bool address_handed_off_ = false;
    // PROJECTL6_HOST_BUFFER_KEEP: the title pages create_host_buffer imported for this buffer ([lo, hi), 0: none). Its
    // buffer and memory then outlive the resource (DeviceState::keep_host_import) until the title unmaps the pages.
    std::uint64_t host_import_lo_ = 0, host_import_hi_ = 0;
    bool rgb96_ = false;
    VkImageAspectFlags aspects_ = 0;
    std::uint64_t buffer_va_ = 0;
    std::uint32_t window_import_ = 0;  // the title-window import a window-slice buffer keeps alive
    std::uint64_t gpu_va_ = 0;
    bool reserved_ = false;
    bool sparse_image_ = false;
    bool placed_ = false;
    pl6::ResourceBinding binding_{};  // a texture's, as registered with the context
    bool host_transfer_ = false;          // created with VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT
    struct Mirror {                       // a mapped texture subresource's host copy (Map with a pointer)
        UINT subresource = 0;
        bool tiled = false;               // in the XG tiled layout (xg_mode_): every mip and slice, detiled on upload
        std::uint64_t pitch = 0;
        std::uint32_t rows = 0;
        void* bytes = nullptr;            // VirtualAlloc'd with MEM_WRITE_WATCH; freed with the resource
        std::size_t size = 0;
        unsigned uploads = 0;             // CPU-written uploads so far (diagnostic log)
    };
    std::mutex mirror_mutex_;
    std::vector<Mirror> mirrors_;
    // A texture the title placed on its own pages (device slot 133) whose texels it writes on the CPU: those pages
    // (title_pages_, mip 0 in xg_xs's linear layout) and the last bytes uploaded from them. Guarded by mirror_mutex_.
    const std::uint8_t* title_pages_ = nullptr;
    std::uint64_t mem_stats_va_ = 0;  // registered with mem_stats (PROJECTL6_MEM_STATS=1)

    // A title-placed resource for mem_stats: its VA, size, kind and whether the GPU may write it.
    bool gpu_writable_for_stats() const {
        return (desc_.Flags & (D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                               D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
    }
    void note_mem_stats(const char* kind) {
        if (!pl6::mem_stats::on() || !va_ || mem_stats_va_) return;
        pl6::mem_stats::Stats::get().note_resource(va_, desc_.Width, kind, gpu_writable_for_stats());
        mem_stats_va_ = va_;
    }
    // About the bytes a texture on title pages covers: mip 0 with 256-byte rows, times the array, a third more for
    // the mips (the title's own layout is not known here; for the report's sizes only).
    std::uint64_t title_pages_bytes_for_stats() const {
        Region r{};
        if (!region(0, nullptr, r)) return desc_.Width;
        const std::uint64_t pitch = (r.row_bytes + 255) & ~std::uint64_t(255);
        std::uint64_t bytes = pitch * r.rows * std::max<std::uint32_t>(r.slices, 1);
        if (desc_.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D) bytes *= std::max<UINT16>(desc_.DepthOrArraySize, 1);
        if (desc_.MipLevels != 1) bytes += bytes / 3;
        return bytes;
    }
    // PROJECTL6_XG_TILED: the GFX10 swizzle mode xg_xs lays this texture out in for the title (note_xbox_desc), 0 when
    // linear. Its Map mirror holds that layout. Guarded by mirror_mutex_.
    std::uint32_t xg_mode_ = 0;
    // A title texture in its console layout (watch_title_layout), guarded by mirror_mutex_.
    const std::uint8_t* layout_address_ = nullptr;
    std::uint32_t layout_mode_ = 0;
    std::uint32_t layout_stable_ = 0;
    std::uint32_t layout_misses_ = 0;  // passes its pages were not mapped yet
    // Its range in the title's memory and "new pages there" (gpu_pages_mapped), read without mirror_mutex_.
    std::atomic<std::uintptr_t> layout_begin_{0}, layout_end_{0};
    std::atomic<bool> layout_rearm_{false};
    mutable std::atomic<std::uint64_t> filed_ms_{0};  // PROJECTL6_TEXTURE_VALIDITY: note_filed()
    mutable std::atomic<std::uint64_t> used_ms_{0};   // PROJECTL6_TEXTURE_USED: note_used()
    std::uint64_t layout_hash_ = 0;
    std::atomic<bool> layout_fresh_{false};  // PROJECTL6_LAYOUT_NEW_FIRST: layout_hash_ is 0 (never uploaded since taken)
    mutable std::atomic<bool> layout_urgent_{false};  // PROJECTL6_UPLOAD_BEFORE_USE: queued in urgent_layouts()
    std::atomic<bool> layout_zero_seen_{false};       // PROJECTL6_ZERO_TEXTURES: reported once
    // PROJECTL6_LAYOUT_RECHECK: the fingerprint taken when it was called stable (0: none), when to take it again, the
    // interval (ms), and whether the fingerprint changed (counted at the upload that follows); under mirror_mutex_.
    std::uint64_t layout_check_hash_ = 0;
    std::atomic<ULONGLONG> layout_check_at_{~ULONGLONG(0)};
    std::uint32_t layout_check_step_ = 1000;
    bool layout_rechecked_ = false;
    std::uint32_t layout_probes_ = 0;      // passes that only sampled it (never uploaded, samples all zero)
    std::uint64_t layout_since_ = 0;       // GetTickCount64() when it was taken, for the upload's latency
    const std::uint8_t* title_address_ = nullptr;  // where device slot 133 placed it (its GPU VA too)
    ID3D12Resource* ds_shadow_[2] = {};            // PROJECTL6_DS_UAV_SHADOW (set_ds_shadow)
    void* title_block_ = nullptr;  // memory from the title's XMemAlloc hook (slot 127), freed with the resource
    std::uint64_t title_block_attributes_ = 0;
    std::vector<std::uint8_t> title_snapshot_;
    unsigned title_uploads_ = 0;
    D3D12_GPU_VIRTUAL_ADDRESS va_ = 0;
    VkDeviceSize arena_offset_ = 0;
    bool in_arena_ = false;
    bool va_page_mapped_ = false;  // PROJECTL6_VA_PAGE_MAP: note_outside_va set its pages (cleared after its destroy)
    std::mutex shadow_mutex_;
    void* shadow_ = nullptr;  // texture_cpu_shadow's pages, freed with the resource
    UINT64 shadow_bytes_ = 0;
};

