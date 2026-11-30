//! PL6 (Q3) RC_ADDR_CACHE=1: a per-invocation page cache in front of `host_addr` (gen/memory.rs). Unset or 0: off,
//! no module changes.
//!
//! Every buffer / global / scalar access translates its Xbox VA to a device address: the window test, the clamp
//! (two bands, the arena limit, the page map word) and the window table entry, about 45 instructions and one or two
//! dependent loads (`host_addr_inline`). The result is VA + delta(page), page = VA >> 16, for every outcome:
//!   window, entry e != 0:  e + tw_base + (VA - tw_base)            = VA + e
//!   heap form:             heap_base + VA, or + sext48(VA)          = VA + (heap_base [+ sext48(VA) - VA])
//!   clamped read:          e0 + tw_base + (VA & 0xffff)             = VA + (e0 + tw_base - (page << 16))
//!   clamped write (sink):  sink + (VA & 0xffff)                     = VA + (sink - (page << 16))
//! and which outcome applies depends on the page only when the window base and size, the arena limit and span and
//! both bands start and end on 64 KiB boundaries (the bands are published in pages; the page map is per page). The
//! module checks that (`ok`, all their low 16 bits zero) and caches nothing otherwise.
//!
//! So per base SGPR of the access (`cur_base`, at most SLOTS of them) the invocation keeps (page, delta) of its last
//! access that was NOT clamped; an access to the same page is VA + delta. Clamped accesses are never cached: they
//! take the full path every time, so the witness (which records only clamped accesses) sees all of them, and the
//! write sink (only for clamped writes) is never bypassed; for an access that is not clamped a read and a write
//! give the same address, so reads and writes share a slot. Exact as long as the window table, the page map and
//! the header words do not change while the invocation runs (the full path reads them per access; the runtime
//! changes them between submissions).
//!
//! Not with barrier rounds or the RC_MEM_HELPERS outliner, nor without `compact` (the
//! cache is a helper function: `addr_cache_slot`).
use std::collections::BTreeMap;

use super::Gen;

/// Base registers with a slot; further bases take the full path.
pub const SLOTS: usize = 16;

/// `RC_ADDR_CACHE=1`.
pub fn enabled() -> bool {
    switch(pl6_env::var("RC_ADDR_CACHE").ok().as_deref())
}

/// The switch text: only "1" (trimmed) is on.
fn switch(v: Option<&str>) -> bool {
    matches!(v.map(str::trim), Some("1"))
}

/// The cache's translation state.
#[derive(Clone, Debug, Default)]
pub struct State {
    /// The switch applies to this program (`translate_blocks`).
    pub on: bool,
    /// A slot was used: the module declares the variables and `%_ptr_Function_ulong`.
    pub used: bool,
    /// Base SGPR -> slot.
    pub slots: BTreeMap<u32, usize>,
    /// `host_addr_inline` is asked for the clamped flag (`addr_red_note`).
    pub want_red: bool,
    /// The clamped flag of the last `host_addr_inline`.
    pub red_id: Option<String>,
    /// Accesses that went through a slot.
    pub sites: u32,
    /// Accesses whose base found no free slot.
    pub no_slot: u32,
    /// Accesses through a slot in a loop block.
    pub loop_sites: u32,
    /// Blocks in a loop (`desc_memo::loop_blocks`).
    pub in_loop: Vec<bool>,
}

impl Gen {
    /// The slot of the current access (`cur_base`), or None: switch off, barrier rounds, the outliner,
    /// all slots taken.
    pub(crate) fn addr_cache_slot(&mut self) -> Option<usize> {
        if !self.addr_cache.on || !self.compact || self.bar_rounds || self.mem_leaf() {
            return None;
        }
        let n = self.addr_cache.slots.len();
        let s = *self.addr_cache.slots.entry(self.cur_base).or_insert(n);
        if s >= SLOTS {
            self.addr_cache.slots.remove(&self.cur_base);
            self.addr_cache.no_slot += 1;
            return None;
        }
        Some(s)
    }

    /// `host_addr_inline`: with `want_red`, the clamped flag (`big` and not `inside`) for `host_addr_full`.
    pub(crate) fn addr_red_note(&mut self, inside: &str, big: &str) {
        if !self.addr_cache.want_red {
            return;
        }
        let (out, red) = (self.tmp(), self.tmp());
        self.emit(format!("{out} = OpLogicalNot %bool {inside}"));
        self.emit(format!("{red} = OpLogicalAnd %bool {big} {out}"));
        self.addr_cache.red_id = Some(red);
    }

    /// The cached translation of `xbox_va` through `slot` (module docs): `%h_host_addr_cache[_w]`, which takes the
    /// slot's page and delta variables, so its branch stays out of the caller's blocks (whose phis name them).
    pub(crate) fn addr_cache_lookup(&mut self, slot: usize, xbox_va: &str, write: bool, guard: Option<&str>) -> String {
        self.addr_cache.used = true;
        self.addr_cache.sites += 1;
        if self.addr_cache.in_loop.get(self.cur_insn.0).copied().unwrap_or(false) {
            self.addr_cache.loop_sites += 1;
        }
        self.cl(u64::MAX);
        self.cl(16);
        self.cl(0xffff);
        let (tw, types, pm, wit) = self.host_addr_args(write, guard);
        let n = tw.len();
        let mut p = vec!["%ulong"];
        p.extend_from_slice(&types);
        p.extend(["%_ptr_Function_ulong", "%_ptr_Function_ulong"]);
        let (kv, dv) = (format!("%acp{slot}"), format!("%acd{slot}"));
        let mut args = vec![xbox_va];
        args.extend(tw.iter().map(String::as_str));
        args.extend([kv.as_str(), dv.as_str()]);
        let name = if write { "host_addr_cache_w" } else { "host_addr_cache" };
        let r = self.helper_call(name, "%ulong", &p, &args, |g, p| g.addr_cache_body(p, n, write, pm, wit));
        self.host_addr_done();
        r
    }

    /// The helper's body. `p`: VA, the `n` arguments of `host_addr_inline`, the page and delta variables.
    fn addr_cache_body(&mut self, p: &[String], n: usize, write: bool, pm: bool, wit: bool) -> String {
        let (va, kp, dp) = (&p[0], &p[n + 1], &p[n + 2]);
        let tw: Vec<&str> = p[1..=n].iter().map(String::as_str).collect();
        let (c16, cffff, z) = (self.cl(16), self.cl(0xffff), self.cl(0));
        let [pg, key, hit, d, rh, nred, low, okz, keep, nk, dl, od, nd, res] = std::array::from_fn(|_| self.tmp());
        let t = self.tmp();
        let (lh, lm, le) = (format!("{t}_ac_hit"), format!("{t}_ac_miss"), format!("{t}_ac_end"));
        self.emit(format!("{pg} = OpShiftRightLogical %ulong {va} {c16}"));
        self.emit(format!("{key} = OpLoad %ulong {kp}"));
        self.emit(format!("{hit} = OpIEqual %bool {pg} {key}"));
        self.emit(format!("OpSelectionMerge {le} None"));
        self.emit(format!("OpBranchConditional {hit} {lh} {lm}"));
        self.emit(format!("{lh} = OpLabel"));
        self.emit(format!("{d} = OpLoad %ulong {dp}"));
        self.emit(format!("{rh} = OpIAdd %ulong {va} {d}"));
        self.emit(format!("OpBranch {le}"));
        self.emit(format!("{lm} = OpLabel"));
        self.addr_cache.want_red = true;
        let r = self.host_addr_inline(va, &tw, write, pm, wit);
        self.addr_cache.want_red = false;
        let red = self.addr_cache.red_id.take().expect("host_addr_inline notes the clamped flag");
        self.emit(format!("{nred} = OpLogicalNot %bool {red}"));
        // ok: every boundary the outcome depends on is 64 KiB aligned (module docs). tw: base, size, table, heap
        // base, limit, span, low band start / length, high band start / length.
        let mut acc = tw[0].to_string();
        for v in [tw[1], tw[4], tw[5], tw[6], tw[7], tw[8], tw[9]] {
            let o = self.tmp();
            self.emit(format!("{o} = OpBitwiseOr %ulong {acc} {v}"));
            acc = o;
        }
        self.emit(format!("{low} = OpBitwiseAnd %ulong {acc} {cffff}"));
        self.emit(format!("{okz} = OpIEqual %bool {low} {z}"));
        self.emit(format!("{keep} = OpLogicalAnd %bool {nred} {okz}"));
        self.emit(format!("{nk} = OpSelect %ulong {keep} {pg} {key}"));
        self.emit(format!("OpStore {kp} {nk}"));
        self.emit(format!("{dl} = OpISub %ulong {r} {va}"));
        self.emit(format!("{od} = OpLoad %ulong {dp}"));
        self.emit(format!("{nd} = OpSelect %ulong {keep} {dl} {od}"));
        self.emit(format!("OpStore {dp} {nd}"));
        // The miss path's last block (the witness, when on, is a call: no labels of its own here).
        let last = self
            .body
            .iter()
            .rev()
            .map(|l| l.trim())
            .find(|l| l.ends_with("= OpLabel"))
            .and_then(|l| l.split(" = ").next())
            .unwrap_or(&lm)
            .to_string();
        self.emit(format!("OpBranch {le}"));
        self.emit(format!("{le} = OpLabel"));
        self.emit(format!("{res} = OpPhi %ulong {rh} {lh} {r} {last}"));
        res
    }

    /// The cache's `Function` variables of `%main`: per slot the page of its last access not clamped (none: all
    /// ones, above every VA >> 16) and that access's delta.
    pub fn addr_cache_vars(&mut self, out: &mut Vec<String>) {
        if !self.addr_cache.used {
            return;
        }
        // RC_ADDR_CACHE_STATS=1: what the cache covers, once per module (its variables are made once).
        if pl6_env::var("RC_ADDR_CACHE_STATS").is_ok_and(|v| v.trim() == "1") {
            eprintln!(
                "addr_cache: {} accesses through {} slots ({} in loops), {} accesses without a slot",
                self.addr_cache.sites,
                self.addr_cache.slots.len().min(SLOTS),
                self.addr_cache.loop_sites,
                self.addr_cache.no_slot,
            );
        }
        let (none, z) = (self.cl(u64::MAX), self.cl(0));
        let n = self.addr_cache.slots.len().min(SLOTS);
        for s in 0..n {
            out.push(format!("%acp{s} = OpVariable %_ptr_Function_ulong Function {none}"));
            out.push(format!("%acd{s} = OpVariable %_ptr_Function_ulong Function {z}"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The module docs' claim, on a model of `host_addr_inline`: with aligned boundaries the result minus the VA
    /// and the clamped flag are the same for every VA of a page.
    #[test]
    fn delta_is_a_page_function() {
        struct M {
            base: u64,
            size: u64,
            heap: u64,
            limit: u64,
            span: u64,
            lo_s: u64,
            lo_n: u64,
            hi_s: u64,
            hi_n: u64,
            sink: u64,
            table: Vec<u64>,
        }
        fn sx(va: u64) -> u64 {
            ((va << 16) as i64 >> 16) as u64
        }
        fn tr(m: &M, va: u64, write: bool) -> (u64, bool) {
            let d = va.wrapping_sub(m.base);
            let inside = d < m.size;
            let s = sx(va);
            let inb = s.wrapping_sub(m.lo_s) < m.lo_n || s.wrapping_sub(m.hi_s) < m.hi_n;
            let big = va.wrapping_sub(m.limit) < m.span && !inb;
            let look = inside || big;
            let low = va & 0xffff;
            let dd = if inside { d } else { low };
            let page = (dd >> 16) as usize;
            let entry = if look { m.table.get(page).copied().unwrap_or(0) } else { 0 };
            let heap = m.heap.wrapping_add(if inb { s } else { va });
            let r0 = if look && entry != 0 { entry.wrapping_add(m.base).wrapping_add(dd) } else { heap };
            let red = big && !inside;
            let r = if write && red && m.sink != 0 { m.sink.wrapping_add(low) } else { r0 };
            (r, red)
        }
        let m = M {
            base: 0x20_0000_0000,
            size: 0x40_0000,
            heap: 0x7f00_0000_0000,
            limit: 0x1_0000_0000,
            span: 0x10_0000_0000,
            lo_s: 0x8_0000_0000,
            lo_n: 0x2_0000,
            hi_s: sx(0xffff_0000_0000),
            hi_n: 0x1_0000,
            sink: 0x6000_0000_0000,
            table: (0..64).map(|i| if i % 3 == 0 { 0 } else { 0x9000_0000_0000 + i * 0x3_0000 }).collect(),
        };
        let pages: Vec<u64> = vec![
            0x20_0000_0000, 0x20_0001_0000, 0x20_0030_0000, 0x20_003f_0000, 0x20_0040_0000, 0x1_0000_0000,
            0x8_0000_0000, 0x8_0001_0000, 0x8_0002_0000, 0xffff_0000_0000, 0xffff_ffff_0000, 0x1234_0000,
            0x10_ffff_0000, 0x11_0000_0000,
        ];
        let mut kinds = [0u32; 2];
        for p in pages {
            for write in [false, true] {
                let (r, red) = tr(&m, p, write);
                kinds[red as usize] += 1;
                let delta = r.wrapping_sub(p);
                for off in [1u64, 0x40, 0x7ffc, 0xfff0, 0xffff] {
                    let (r2, red2) = tr(&m, p + off, write);
                    assert_eq!(red2, red, "page {p:#x} + {off:#x}");
                    assert_eq!(r2.wrapping_sub(p + off), delta, "page {p:#x} + {off:#x}");
                    if !red {
                        assert_eq!(tr(&m, p + off, !write).0, r2, "read == write when not clamped");
                    }
                }
            }
        }
        assert!(kinds[0] > 0 && kinds[1] > 0, "both outcomes covered: {kinds:?}");
    }

    #[test]
    fn switch_text() {
        for (v, on) in [(Some("1"), true), (Some(" 1 "), true), (Some("0"), false), (Some(""), false), (None, false)] {
            assert_eq!(switch(v), on);
        }
    }
}
