// BCPack entropy layer: the interleaved rANS lane array (port of tools/bcpack.py `_Model` and `_decode_lanes_raw`).
//
// Each lane carries one symbol stream in fragments. A fragment starts with a header byte (q = bits 0..3, flush =
// bit 4, a two-byte count = bit 5, width reduction = bits 6..7) and a count byte (or two), then that many state bytes;
// a 16-bit rANS state with lower bound 2^24 is renormalised byte by byte. Every cycle the lanes share an 8-byte
// prefetch budget in lane order, and a symbol only leaves its lane when every active lane has one ready, so the
// byte order of the stream depends on this schedule. The port keeps the Python cycle structure exactly (three
// phases per cycle) because any change in it changes which byte a lane reads.

#include <bit>
#include <cstdio>
#include <string>

#include "bcpack_internal.h"

namespace pl6::bcpack::detail {
namespace {

constexpr std::int64_t kRansL = 1 << 24;
constexpr int kPrefetchBudget = 8;
constexpr int kMaxVirtualZeros = 8;
constexpr int kMaxLanes = 16;

// 16-bit rANS banded frequency model for one (symbol width, q) pair: band 0 is symbol 0, band p >= 1 covers symbols
// [2^(p-1), 2^p) at freq[p] each; the weights sum to 65536.
struct Model {
    int w = 0;
    bool valid = false;
    std::int64_t freq[tables::kMaxWidth + 1] = {};
    std::int64_t base[tables::kMaxWidth + 1] = {};

    int lookup(std::int64_t cf) const {
        int p = w;
        while (p > 0 && cf < base[p]) --p;
        if (p == 0) return 0;
        // cf - base[p] and freq[p] are below 65536: a 32-bit division is exact and much cheaper.
        return (1 << (p - 1)) + static_cast<int>(static_cast<std::uint32_t>(cf - base[p]) /
                                                 static_cast<std::uint32_t>(freq[p]));
    }

    std::int64_t advance(int s, std::int64_t x) const {
        const int p = std::bit_width(static_cast<unsigned>(s));  // s.bit_length()
        std::int64_t f = freq[p];
        std::int64_t c = base[p] + f * (s - (p == 0 ? 0 : (std::int64_t{1} << (p - 1))));
        if (c == 0) f -= 1, c = 1;
        return f * (x >> 16) + (x & 0xFFFF) - c;
    }
};

struct Models {
    Model m[tables::kMaxWidth + 1][16];
    Models() {
        for (int w = 1; w <= tables::kMaxWidth; ++w)
            for (int q = 0; q < 16; ++q) {
                const std::int32_t* freq = tables::kProb[w][q];
                if (freq[0] < 0) continue;
                Model& model = m[w][q];
                model.w = w;
                std::int64_t acc = 0;
                for (int p = 0; p <= w; ++p) {
                    model.base[p] = acc;
                    model.freq[p] = freq[p];
                    acc += std::int64_t{freq[p]} * (p == 0 ? 1 : (std::int64_t{1} << (p - 1)));
                }
                model.valid = acc == 65536;  // tools/bcpack_cpp_tables.py already refuses a table that does not
            }
    }
};

const Models& models() {
    static const Models instance;  // thread-safe one-time initialisation; read-only afterwards
    return instance;
}

enum Ctrl : std::uint8_t { HDR0, HDR1, HDR2, PROC };

}  // namespace

std::size_t decode_lanes_raw(const std::uint8_t* raw, std::size_t nraw, const std::uint8_t* widths, int nl,
                             std::size_t nsym, Lanes& out) {
    const Models& all = models();
    const std::int64_t L = kRansL;
    Ctrl ctrl[kMaxLanes];
    std::size_t out_rem[kMaxLanes];
    int w[kMaxLanes] = {}, q[kMaxLanes] = {}, vz[kMaxLanes] = {}, sym[kMaxLanes] = {}, slotval[kMaxLanes] = {};
    bool h3[kMaxLanes] = {}, flush[kMaxLanes] = {}, done[kMaxLanes], full[kMaxLanes] = {}, held[kMaxLanes] = {};
    bool slotfull[kMaxLanes] = {}, stall[kMaxLanes] = {};
    std::uint8_t inbuf[kMaxLanes] = {};
    std::int64_t in_rem[kMaxLanes] = {}, p0[kMaxLanes] = {}, p1[kMaxLanes] = {};
    const Model* model[kMaxLanes] = {};
    out.assign(static_cast<std::size_t>(nl), {});
    for (int i = 0; i < nl; ++i) {
        ctrl[i] = HDR0;
        out_rem[i] = nsym;
        done[i] = nsym == 0;
        out[i].reserve(nsym);
    }
    std::size_t pos = 0;

    const auto fail = [&](const char* msg, int lane) {
        char text[160];
        std::snprintf(text, sizeof text, "lane %d (width %d, q %d) at input byte %zu: %s", lane, w[lane], q[lane], pos,
                      msg);
        raise_error(text);
    };

    for (;;) {
        bool all_done = true;
        for (int i = 0; i < nl; ++i)
            if (!(done[i] && !slotfull[i])) {
                all_done = false;
                break;
            }
        if (all_done) return pos;

        // Phase 1: state update, prefetch arbitration (at most 8 bytes per cycle) and symbol release for lanes
        // that are not stalled.
        int left = kPrefetchBudget;
        for (int i = 0; i < nl; ++i) {
            if (done[i]) {
                stall[i] = true;
                continue;
            }
            if (held[i] && slotfull[i]) {
                stall[i] = true;
                continue;
            }
            stall[i] = false;
            if (ctrl[i] == PROC) p0[i] = held[i] ? model[i]->advance(sym[i], p1[i]) : p1[i];
            if (!full[i] && (ctrl[i] != PROC || in_rem[i] > 0)) {
                if (left == 0) {
                    stall[i] = true;
                    continue;
                }
                if (pos >= nraw) fail("input ran out", i);
                inbuf[i] = raw[pos++];
                full[i] = true;
                --left;
            }
            if (held[i]) {
                slotfull[i] = true;
                slotval[i] = sym[i];
                held[i] = false;
            }
        }

        // Phase 2: header parsing, byte merge, virtual zero fill on flush, and symbol lookup.
        for (int i = 0; i < nl; ++i) {
            if (done[i] || stall[i]) continue;
            switch (ctrl[i]) {
                case HDR0: {
                    if (!full[i]) continue;
                    const int h = inbuf[i];
                    q[i] = h & 15;
                    flush[i] = (h >> 4) & 1;
                    h3[i] = (h >> 5) & 1;
                    w[i] = widths[i] - (h >> 6);
                    full[i] = false;
                    ctrl[i] = HDR1;
                    vz[i] = 0;
                    continue;
                }
                case HDR1: {
                    if (!full[i]) continue;
                    full[i] = false;
                    const int wi = w[i];
                    if (wi < 1 || wi > tables::kMaxWidth) fail("symbol width out of range", i);
                    const Model& m = all.m[wi][q[i]];
                    if (!m.valid) fail("probability table for this width and q is not known", i);
                    model[i] = &m;
                    if (h3[i]) {
                        in_rem[i] = inbuf[i];
                        ctrl[i] = HDR2;
                    } else {
                        in_rem[i] = inbuf[i] + 1;
                        ctrl[i] = PROC;
                    }
                    continue;
                }
                case HDR2: {
                    if (!full[i]) continue;
                    in_rem[i] = ((std::int64_t{inbuf[i]} << 8) | (in_rem[i] & 0xFF)) + 257;
                    ctrl[i] = PROC;
                    full[i] = false;
                    continue;
                }
                case PROC: break;
            }
            std::int64_t st = p0[i];
            if (st < L) {
                if (in_rem[i] > 0) {
                    if (full[i]) {
                        st = (st << 8) | inbuf[i];
                        --in_rem[i];
                        full[i] = false;
                        if (in_rem[i] == 0 && flush[i])
                            while (st < L && st != 0 && vz[i] < kMaxVirtualZeros) st <<= 8, ++vz[i];
                    }
                } else if (flush[i]) {
                    if (st == 0 || vz[i] >= kMaxVirtualZeros) fail("fragment did not end at its home state", i);
                    while (st < L && st != 0 && vz[i] < kMaxVirtualZeros) st <<= 8, ++vz[i];
                } else {
                    p1[i] = st;
                    if (out_rem[i] > 0) ctrl[i] = HDR0;
                    else done[i] = true;
                    continue;
                }
            }
            const bool nxt = st > L && out_rem[i] > 0;
            if (nxt) {
                const int s = model[i]->lookup(st & 0xFFFF);
                sym[i] = s;
                --out_rem[i];
                if (s >> w[i]) fail("symbol outside its width", i);
            }
            held[i] = nxt;
            p1[i] = st;
            if (in_rem[i] == 0) {
                if (flush[i]) {
                    if (st == L) {
                        if (out_rem[i] > 0) {
                            ctrl[i] = HDR0;
                            p0[i] = 0;
                            p1[i] = 0;
                        } else {
                            done[i] = true;
                        }
                    } else if (st > L && !nxt) {
                        fail("fragment did not end at its home state", i);
                    }
                } else if (out_rem[i] == 0 && !nxt) {
                    done[i] = true;
                }
            } else if (st == L || (out_rem[i] == 0 && !nxt && st > L)) {
                fail("fragment did not end at its home state", i);
            }
        }

        // Phase 3: emit one synchronized element when every active lane has filled its slot.
        bool ready = true, anyfull = false;
        for (int i = 0; i < nl; ++i) {
            if (slotfull[i]) {
                anyfull = true;
            } else if (!(done[i] && !held[i])) {
                ready = false;
                break;
            }
        }
        if (ready && anyfull)
            for (int i = 0; i < nl; ++i)
                if (slotfull[i]) {
                    out[i].push_back(static_cast<std::uint16_t>(slotval[i]));
                    slotfull[i] = false;
                }
        for (int i = 0; i < nl; ++i)
            if (done[i] && held[i] && !slotfull[i]) {
                slotfull[i] = true;
                slotval[i] = sym[i];
                held[i] = false;
            }
    }
}

}  // namespace pl6::bcpack::detail
