//! Scalar memory and GPU addresses: ports of `Gen.host_addr` and `Gen.scalar_load`.

use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand, SlistItem};

/// `%tw_limit` when the window header has no arena size (dword 6 zero, a runtime that does not write it): 4 GiB,
/// past every arena VA (PROJECTL6_ARENA_MB is at most 4095: a console VA fits 32 bits).
pub(crate) const TW_LIMIT_DEFAULT: u64 = 1 << 32;

/// The prologue's page-map values host_addr takes (`assemble::title_window_entry`): map device address, low band's
/// first page and count, high band's first page and count, the high band's first word.
const PAGE_MAP_ARGS: [&str; 6] = ["%tw_map", "%tw_m2", "%tw_lo_cnt", "%tw_m4", "%tw_hi_cnt", "%tw_hi_woff"];

/// Witness ring layout (`Gen::witness_call`; the runtime's DeviceState::Witness has the same numbers): records of
/// 4 u32 from word 4, then the hit counters of 1024 buckets.
pub const WITNESS_RECORDS: u32 = 256;
/// The first bucket counter's word index.
pub const WITNESS_BUCKETS_AT: u32 = 4 + 4 * WITNESS_RECORDS;
/// A bucket stops taking atomics at this many hits (per period).
pub const WITNESS_BUCKET_CAP: u32 = 4096;

/// The witness site word of an access: the instruction's byte offset in the code (bits 0..21, saturated at
/// 0x3fffff), the first SGPR of its base (bits 22..28, 0x7f unknown) and whether it writes (bit 31). Bit 30 is set
/// at run time when the page bit was clear (in a band, page not backed) rather than outside every band.
pub fn witness_site(pc: u32, base: u32, write: bool) -> u32 {
    pc.min(0x3f_ffff) | (base & 0x7f) << 22 | u32::from(write) << 31
}

/// The witness module id: FNV-1a 32 of the program's name after its last `/` or `\` (never 0).
pub fn witness_module_id(name: &str) -> u32 {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let h = base.bytes().fold(0x811c_9dc5u32, |h, b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193));
    h.max(1)
}

/// The witness sites of a listing as text (`<name>.sites.txt`): one line per memory instruction that goes through
/// `host_addr` (buffer, tbuffer, scalar, global, flat, bvh), with the site word's pc and base register, and the
/// last instruction before it in listing order that writes that base register (where the V# / address came from:
/// e.g. `s_load_dwordx4 s[8:11], s[16:17], 0x40` = table s[16:17] + 0x40). Listing order is not control flow:
/// the writer is a hint.
pub fn witness_sites_text(name: &str, listing: &str) -> String {
    let l = crate::ir::parse_listing(name, listing);
    let mut out = format!(
        "# PL6 witness sites of {name}: module id 0x{:08x}\n# site_pc base_sgpr op operands | base written last by\n",
        witness_module_id(name)
    );
    let mem = |op: &str| {
        ["buffer_", "tbuffer_", "s_load", "s_buffer_load", "global_", "flat_", "image_bvh"]
            .iter()
            .any(|p| op.starts_with(p))
    };
    let opnd = |a: &Operand| match &a.kind {
        Kind::Sgpr { r, n: 1 } => format!("s{r}"),
        Kind::Sgpr { r, n } => format!("s[{r}:{}]", r + n - 1),
        Kind::Vgpr { r, n: 1 } => format!("v{r}"),
        Kind::Vgpr { r, n } => format!("v[{r}:{}]", r + n - 1),
        Kind::Imm(v) if *v < 0 => format!("-0x{:x}", -v),
        Kind::Imm(v) => format!("0x{v:x}"),
        Kind::Fimm(f) => format!("{f}"),
        _ => a.text().to_string(),
    };
    let text = |i: &crate::ir::Insn| {
        let args: Vec<String> = i.args.iter().map(opnd).collect();
        format!("{} {}{}{}", i.op, args.join(", "), if i.mods.is_empty() { "" } else { " " }, i.mods.join(" "))
    };
    for (k, ins) in l.insns.iter().enumerate() {
        if !mem(&ins.op) {
            continue;
        }
        let base = witness_base_sgpr(ins);
        let mut from = String::from("-");
        if base != 0x7f {
            let n = ins
                .args
                .iter()
                .skip(1)
                .find_map(|a| match a.kind {
                    Kind::Sgpr { r, n } if r == base && (n == 4 || n == 2) => Some(n),
                    _ => None,
                })
                .unwrap_or(1);
            // The last scalar load that wrote the base (the table slot), and the writes of parts of it after that
            // (a re-packed V#: base kept, stride / records / format words replaced), nearest first.
            let mut later = Vec::new();
            for w in l.insns[..k].iter().rev() {
                let hit = w.args.first().is_some_and(|d| match d.kind {
                    Kind::Sgpr { r, n: dn } => r < base + n && base < r + dn,
                    _ => false,
                });
                if !hit || w.op.starts_with("s_cmp") || w.op.starts_with("buffer_") || w.op.starts_with("s_buffer_store") {
                    continue;
                }
                if w.op.starts_with("s_load") || w.op.starts_with("s_buffer_load") {
                    from = format!("0x{:x} {}", w.pc, text(w));
                    break;
                }
                if later.len() < 4 {
                    later.push(format!("0x{:x} {}", w.pc, text(w)));
                }
            }
            if !later.is_empty() {
                from = format!("{from} ; then {}", later.join(" ; "));
            }
        }
        let b = if base == 0x7f { "-".to_string() } else { format!("s{base}") };
        out.push_str(&format!("0x{:x} {b} {} | {from}\n", ins.pc.min(0x3f_ffff), text(ins)));
    }
    out
}

/// The SGPR an access's base comes from: the first 4-register SGPR operand after the first operand (a V#: MUBUF /
/// MTBUF srsrc, s_buffer_load sbase), else the first 2-register one (s_load sbase, global saddr); 0x7f none.
pub(crate) fn witness_base_sgpr(ins: &crate::ir::Insn) -> u32 {
    let sg = |n: u32| {
        ins.args.iter().skip(1).find_map(|a| match a.kind {
            Kind::Sgpr { r, n: m } if m == n => Some(r),
            _ => None,
        })
    };
    sg(4).or_else(|| sg(2)).map_or(0x7f, |r| r.min(0x7f))
}

/// One scalar register slot of a load's base or destination: an SGPR or a VCC half.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    Sgpr(u32),
    VccLo,
    VccHi,
}

impl Slot {
    fn of(item: &SlistItem) -> Self {
        match item {
            SlistItem::Sgpr(r) => Self::Sgpr(*r),
            SlistItem::Name(n) if n == "vcc_lo" => Self::VccLo,
            SlistItem::Name(_) => Self::VccHi,
        }
    }

    fn sgpr(self) -> Option<u32> {
        match self {
            Self::Sgpr(r) => Some(r),
            _ => None,
        }
    }

    fn var(self) -> &'static str {
        if self == Self::VccLo {
            "%vcc"
        } else {
            "%vcc_hi"
        }
    }
}

impl Gen {
    fn load_slot(&mut self, slot: Slot) -> String {
        match slot {
            Slot::Sgpr(r) => self.load_reg(File::Sgpr, r),
            _ => {
                let t = self.tmp();
                self.emit(format!("{t} = OpLoad %uint {}", slot.var()));
                t
            }
        }
    }

    fn store_slot(&mut self, slot: Slot, val: &str) {
        match slot {
            Slot::Sgpr(r) => self.store_reg(File::Sgpr, r, val),
            _ => self.emit(format!("OpStore {} {val}", slot.var())),
        }
    }

    /// Xbox GPU virtual address (a `%ulong` id) -> host buffer device address (`host_addr`): an address in the
    /// title window whose page has an entry is entry + VA; an arena address (below `%tw_limit`) heap base + VA.
    ///
    /// Anything else (outside the window and at or above `%tw_limit`, e.g. a 32-bit pointer read from float data)
    /// cannot be a buffer the runtime made: heap base + VA would land past the arena and lose the device ("read
    /// invalid address", runs 94/99/103/104). Such a VA reads window page 0 at offset `VA & 0xffff` instead, whose
    /// entry is the runtime's scratch page (window base sits 128 GiB below the title's first range), so the access
    /// becomes scratch + (VA & 0xffff), inside the 128 KiB scratch buffer. With a zero entry it keeps heap base + VA.
    /// `%tw_limit` comes from the window header (`title_window_entry`).
    ///
    /// The clamp spares the runtime's own VAs outside the arena: with the VA bands published (header 0xFFD0..0xFFDF),
    /// a VA in the low or high band keeps heap base + its sign-extended 48 bits (a high-band V# base holds 2^48 - d
    /// for the buffer at heap_base - d) and every other VA from the limit up is clamped; without them, those below
    /// the dword-7 marker are (assemble.rs `title_window_entry`).
    pub fn host_addr(&mut self, xbox_va: &str) -> String {
        self.host_addr_kind(xbox_va, false, None)
    }

    /// `host_addr` for a store or an atomic: a clamped VA goes to the runtime's write sink (header 0xFFC8, 64-bit
    /// device address) at `VA & 0xffff` when one is published, so stray writes do not land in the scratch page that
    /// pages not imported read; without one, the scratch page as `host_addr`.
    pub fn host_addr_w(&mut self, xbox_va: &str) -> String {
        self.host_addr_kind(xbox_va, true, None)
    }

    /// `host_addr` / `host_addr_w` whose access happens only under `guard` (a `%bool` of the caller): the witness
    /// records a clamp only then. Without the witness this is `host_addr` / `host_addr_w`. The other forms take the
    /// lane's EXEC bit (`active_b`) as the guard.
    pub fn host_addr_g(&mut self, xbox_va: &str, write: bool, guard: &str) -> String {
        self.host_addr_kind(xbox_va, write, Some(guard))
    }

    fn host_addr_kind(&mut self, xbox_va: &str, write: bool, guard: Option<&str>) -> String {
        // PL6 (Q3) RC_ADDR_RUNS=1: the run cache (`addr_runs`), shared by every access.
        if self.addr_runs_on() {
            return self.addr_runs_lookup(xbox_va, write, guard);
        }
        // PL6 (Q3) RC_ADDR_CACHE=1: the page cache (`addr_cache`) in front of the full translation.
        if let Some(slot) = self.addr_cache_slot() {
            return self.addr_cache_lookup(slot, xbox_va, write, guard);
        }
        let (tw, types, pm, wit) = self.host_addr_args(write, guard);
        // PL6 (C3) RC_MEM_HELPERS=1: inline in a compute shader, so the instruction's range has no call and the
        // outliner can share it as a leaf function (`mem_helpers`).
        let r = if self.compact && !self.mem_leaf() {
            let mut p = vec!["%ulong"];
            p.extend_from_slice(&types);
            let mut args = vec![xbox_va];
            args.extend(tw.iter().map(String::as_str));
            let name = if write { "host_addr_w" } else { "host_addr" };
            self.helper_call(name, "%ulong", &p, &args, |g, p| {
                let refs: Vec<&str> = p[1..].iter().map(String::as_str).collect();
                g.host_addr_inline(&p[0], &refs, write, pm, wit)
            })
        } else {
            let refs: Vec<&str> = tw.iter().map(String::as_str).collect();
            self.host_addr_inline(xbox_va, &refs, write, pm, wit)
        };
        self.host_addr_done();
        r
    }

    /// The constants every translation needs, requested once it is made (before the constants are written).
    pub(crate) fn host_addr_done(&mut self) {
        self.uses_heap = true;
        self.cu(0);
        self.cu(1);
        self.cu(2);
    }

    /// The arguments of `host_addr_inline` after the VA (and their types), whether the page map and the witness
    /// are on: `%main`'s window, band and sink values, the page map's, the witness site word and guard.
    pub(crate) fn host_addr_args(&mut self, write: bool, guard: Option<&str>) -> (Vec<String>, Vec<&'static str>, bool, bool) {
        // The prologue's `%tw_limit` constants, requested here (before the constants are written).
        self.cl(TW_LIMIT_DEFAULT);
        self.cl(u64::MAX);
        self.cl(0);
        self.cl(16);
        self.cu(7);
        let base = [
            "%tw_base", "%tw_size", "%tw_table", "%heap_base", "%tw_limit", "%tw_span", "%tw_lo_s", "%tw_lo_n",
            "%tw_hi_s", "%tw_hi_n", "%tw_wsink", "%tw_ws_on",
        ];
        let ntw = if write { 12 } else { 10 };
        let mut tw: Vec<String> = base[..ntw].iter().map(|s| (*s).to_string()).collect();
        let mut types: Vec<&'static str> = vec!["%ulong"; ntw];
        if write {
            types[11] = "%bool";
        }
        let (pm, wit) = (self.page_map, self.witness);
        if pm {
            // The prologue's page-map constants (`title_window_entry`).
            self.cu(crate::assemble::PAGE_MAP_HEADER);
            for k in 0..6 {
                self.cu(k);
            }
            self.cu(31);
            self.cu(5);
            tw.extend(PAGE_MAP_ARGS.iter().map(|s| (*s).to_string()));
            types.extend(["%ulong", "%uint", "%uint", "%uint", "%uint", "%uint"]);
        }
        if wit {
            let site = self.cu(witness_site(self.cur_pc, self.cur_base, write));
            let g = match guard {
                Some(g) => g.to_string(),
                None => self.active_b(),
            };
            tw.push(site);
            tw.push(g);
            types.extend(["%uint", "%bool"]);
        }
        (tw, types, pm, wit)
    }

    /// `tw`: window base, size, table, heap base, limit, span, low band start / length, high band start / length,
    /// for a write the write sink and whether it is published, with `pm` the page map (`PAGE_MAP_ARGS`), with `wit`
    /// the witness site word and guard.
    pub(crate) fn host_addr_inline(&mut self, xbox_va: &str, tw: &[&str], write: bool, pm: bool, wit: bool) -> String {
        let (tw_base, tw_size, tw_table, heap_base, tw_limit, tw_span) = (tw[0], tw[1], tw[2], tw[3], tw[4], tw[5]);
        let (lo_s, lo_n, hi_s, hi_n) = (tw[6], tw[7], tw[8], tw[9]);
        let mut k = if write { 12 } else { 10 };
        let pmv: Option<Vec<String>> = pm.then(|| {
            k += 6;
            tw[k - 6..k].iter().map(|s| (*s).to_string()).collect()
        });
        let wv: Option<(String, String)> = wit.then(|| (tw[k].to_string(), tw[k + 1].to_string()));
        let tw = &tw[..if write { 12 } else { 10 }];
        let t: Vec<String> = (0..16).map(|_| self.tmp()).collect();
        let [d, inside, page, page32, idx, table, arr, plo, phi, lo, hi, lo64, hi64, hish, entry, use_] =
            <[String; 16]>::try_from(t).expect("16 ids");
        let (heap, title, r0) = (self.tmp(), self.tmp(), self.tmp());
        let (big, look, low, dd, tbase, rel) =
            (self.tmp(), self.tmp(), self.tmp(), self.tmp(), self.tmp(), self.tmp());
        let [sx0, sx, rl, il, rh, ih, inb, nb, big0, hva] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{d} = OpISub %ulong {xbox_va} {tw_base}"));
        self.emit(format!("{inside} = OpULessThan %bool {d} {tw_size}"));
        // The clamp: VA in [limit, limit + span) (past the arena; below the dword-7 marker, or everything when the
        // bands are published: assemble.rs `%tw_span`) and in neither band: two subtracts and compares per band on
        // the VA's sign-extended 48 bits, one select (plus the page-0 offset and the lookup flag).
        let c16 = self.cl(16);
        self.emit(format!("{sx0} = OpShiftLeftLogical %ulong {xbox_va} {c16}"));
        self.emit(format!("{sx} = OpShiftRightArithmetic %ulong {sx0} {c16}"));
        self.emit(format!("{rl} = OpISub %ulong {sx} {lo_s}"));
        self.emit(format!("{il} = OpULessThan %bool {rl} {lo_n}"));
        self.emit(format!("{rh} = OpISub %ulong {sx} {hi_s}"));
        self.emit(format!("{ih} = OpULessThan %bool {rh} {hi_n}"));
        self.emit(format!("{inb} = OpLogicalOr %bool {il} {ih}"));
        self.emit(format!("{nb} = OpLogicalNot %bool {inb}"));
        self.emit(format!("{rel} = OpISub %ulong {xbox_va} {tw_limit}"));
        self.emit(format!("{big0} = OpULessThan %bool {rel} {tw_span}"));
        let (nb, clr) = match &pmv {
            Some(p) => {
                let (nbp, clr) = self.page_map_test(&sx, &il, &inb, &big0, &nb, p, heap_base);
                (nbp, Some(clr))
            }
            None => (nb, None),
        };
        self.emit(format!("{big} = OpLogicalAnd %bool {big0} {nb}"));
        self.emit(format!("{look} = OpLogicalOr %bool {inside} {big}"));
        // A band VA's heap form: heap base + its sign-extended 48 bits (heap_base - d for a high-band buffer).
        self.emit(format!("{hva} = OpSelect %ulong {inb} {sx} {xbox_va}"));
        let cffff = self.cl(0xffff);
        self.emit(format!("{low} = OpBitwiseAnd %ulong {xbox_va} {cffff}"));
        self.emit(format!("{dd} = OpSelect %ulong {inside} {d} {low}"));
        let c16 = self.cl(16);
        self.emit(format!("{page} = OpShiftRightLogical %ulong {dd} {c16}"));
        if self.tw64 {
            // table[page] as one u64: the address table + 8 * page (page 0 when not looked up, as the two-load
            // form's safe index), loaded Aligned 8.
            let (safe, off, at, p64) = (self.tmp(), self.tmp(), self.tmp(), self.tmp());
            let (z, c3) = (self.cl(0), self.cl(3));
            self.emit(format!("{safe} = OpSelect %ulong {look} {page} {z}"));
            self.emit(format!("{off} = OpShiftLeftLogical %ulong {safe} {c3}"));
            self.emit(format!("{table} = OpSelect %ulong {look} {tw_table} {heap_base}"));
            self.emit(format!("{at} = OpIAdd %ulong {table} {off}"));
            self.emit(format!("{p64} = OpConvertUToPtr %_ptr_PSB_ulong {at}"));
            self.emit(format!("{entry} = OpLoad %ulong {p64} Aligned 8"));
            self.uses_psb_ulong = true;
            let nz = self.tmp();
            self.emit(format!("{nz} = OpINotEqual %bool {entry} {z}"));
            self.emit(format!("{use_} = OpLogicalAnd %bool {look} {nz}"));
            self.emit(format!("{heap} = OpIAdd %ulong {heap_base} {hva}"));
            self.emit(format!("{tbase} = OpIAdd %ulong {entry} {tw_base}"));
            self.emit(format!("{title} = OpIAdd %ulong {tbase} {dd}"));
            self.emit(format!("{r0} = OpSelect %ulong {use_} {title} {heap}"));
            let _ = (&page32, &idx, &arr, &plo, &phi, &lo, &hi, &lo64, &hi64, &hish);
            self.addr_red_note(&inside, &big);
            let r = self.host_addr_sink(&r0, write, tw, &inside, &big, &low);
            self.witness_after(wv.as_ref(), xbox_va, heap_base, &inside, &big, clr.as_deref());
            return r;
        }
        self.emit(format!("{page32} = OpUConvert %uint {page}"));
        let c1 = self.cu(1);
        self.emit(format!("{idx} = OpShiftLeftLogical %uint {page32} {c1}"));
        self.emit(format!(
            "{table} = OpSelect %ulong {look} {tw_table} {heap_base}"
        ));
        self.emit(format!("{arr} = OpConvertUToPtr %_ptr_PSB_arr {table}"));
        let idx_hi = self.tmp();
        let safe_idx = self.tmp();
        let c0 = self.cu(0);
        self.emit(format!("{safe_idx} = OpSelect %uint {look} {idx} {c0}"));
        let c1 = self.cu(1);
        self.emit(format!("{idx_hi} = OpIAdd %uint {safe_idx} {c1}"));
        self.emit(format!(
            "{plo} = OpAccessChain %_ptr_PSB_uint {arr} {safe_idx}"
        ));
        self.emit(format!(
            "{phi} = OpAccessChain %_ptr_PSB_uint {arr} {idx_hi}"
        ));
        self.emit(format!("{lo} = OpLoad %uint {plo} Aligned 4"));
        self.emit(format!("{hi} = OpLoad %uint {phi} Aligned 4"));
        self.emit(format!("{lo64} = OpUConvert %ulong {lo}"));
        self.emit(format!("{hi64} = OpUConvert %ulong {hi}"));
        self.emit(format!("{hish} = OpShiftLeftLogical %ulong {hi64} %c64_32"));
        self.emit(format!("{entry} = OpBitwiseOr %ulong {hish} {lo64}"));
        let nz = self.tmp();
        let z = self.cl(0);
        self.emit(format!("{nz} = OpINotEqual %bool {entry} {z}"));
        self.emit(format!("{use_} = OpLogicalAnd %bool {look} {nz}"));
        self.emit(format!("{heap} = OpIAdd %ulong {heap_base} {hva}"));
        self.emit(format!("{tbase} = OpIAdd %ulong {entry} {tw_base}"));
        self.emit(format!("{title} = OpIAdd %ulong {tbase} {dd}"));
        self.emit(format!("{r0} = OpSelect %ulong {use_} {title} {heap}"));
        self.addr_red_note(&inside, &big);
        let r = self.host_addr_sink(&r0, write, tw, &inside, &big, &low);
        self.witness_after(wv.as_ref(), xbox_va, heap_base, &inside, &big, clr.as_deref());
        r
    }

    /// The page-map refinement of the band test (`Gen::page_map`): a VA past the arena (`big0`) in a band (`inb`;
    /// `il` the low one) whose page lies in that band's map and has its bit clear is not spared. Returns the new
    /// "not spared by a band" flag (`nb` or that) and the "page not backed" flag. `p`: `PAGE_MAP_ARGS`. One map word
    /// load per access, from heap base + 0 when the page is not looked up (no map, outside it, not a band VA).
    #[allow(clippy::too_many_arguments)]
    fn page_map_test(
        &mut self,
        sx: &str,
        il: &str,
        inb: &str,
        big0: &str,
        nb: &str,
        p: &[String],
        heap_base: &str,
    ) -> (String, String) {
        let (map, lo_org, lo_cnt, hi_org, hi_cnt, hi_woff) = (&p[0], &p[1], &p[2], &p[3], &p[4], &p[5]);
        let [pg64, pg, org, cnt, woff, idx, inm, nd0, need, wi0, wi, ws, w64, off, mb, at, ptr, word, bi, sh, bit,
            z, clr, nbp] = std::array::from_fn(|_| self.tmp());
        let (c16, c0, c5, c2l, c31, c1) = (self.cl(16), self.cu(0), self.cu(5), self.cl(2), self.cu(31), self.cu(1));
        self.emit(format!("{pg64} = OpShiftRightLogical %ulong {sx} {c16}"));
        self.emit(format!("{pg} = OpUConvert %uint {pg64}"));
        self.emit(format!("{org} = OpSelect %uint {il} {lo_org} {hi_org}"));
        self.emit(format!("{cnt} = OpSelect %uint {il} {lo_cnt} {hi_cnt}"));
        self.emit(format!("{woff} = OpSelect %uint {il} {c0} {hi_woff}"));
        self.emit(format!("{idx} = OpISub %uint {pg} {org}"));
        self.emit(format!("{inm} = OpULessThan %bool {idx} {cnt}"));
        self.emit(format!("{nd0} = OpLogicalAnd %bool {inm} {inb}"));
        self.emit(format!("{need} = OpLogicalAnd %bool {nd0} {big0}"));
        self.emit(format!("{wi0} = OpShiftRightLogical %uint {idx} {c5}"));
        self.emit(format!("{wi} = OpIAdd %uint {woff} {wi0}"));
        self.emit(format!("{ws} = OpSelect %uint {need} {wi} {c0}"));
        self.emit(format!("{w64} = OpUConvert %ulong {ws}"));
        self.emit(format!("{off} = OpShiftLeftLogical %ulong {w64} {c2l}"));
        self.emit(format!("{mb} = OpSelect %ulong {need} {map} {heap_base}"));
        self.emit(format!("{at} = OpIAdd %ulong {mb} {off}"));
        self.emit(format!("{ptr} = OpConvertUToPtr %_ptr_PSB_uint {at}"));
        self.emit(format!("{word} = OpLoad %uint {ptr} Aligned 4"));
        self.emit(format!("{bi} = OpBitwiseAnd %uint {idx} {c31}"));
        self.emit(format!("{sh} = OpShiftRightLogical %uint {word} {bi}"));
        self.emit(format!("{bit} = OpBitwiseAnd %uint {sh} {c1}"));
        self.emit(format!("{z} = OpIEqual %bool {bit} {c0}"));
        self.emit(format!("{clr} = OpLogicalAnd %bool {need} {z}"));
        self.emit(format!("{nbp} = OpLogicalOr %bool {nb} {clr}"));
        self.uses_psb = true;
        (nbp, clr)
    }

    /// The witness of one access (`Gen::witness`): when it is clamped (`big`, not `inside` the window) and its guard
    /// holds, `%h_pl6_witness` appends a record to the runtime's ring (`witness_call`).
    fn witness_after(
        &mut self,
        wv: Option<&(String, String)>,
        xbox_va: &str,
        heap_base: &str,
        inside: &str,
        big: &str,
        clr: Option<&str>,
    ) {
        let Some((site, guard)) = wv else { return };
        let [out, red, hit] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{out} = OpLogicalNot %bool {inside}"));
        self.emit(format!("{red} = OpLogicalAnd %bool {big} {out}"));
        self.emit(format!("{hit} = OpLogicalAnd %bool {red} {guard}"));
        let clr = clr.unwrap_or("%false").to_string();
        self.witness_call(&hit, xbox_va, heap_base, site, &clr);
    }

    /// Calls `%h_pl6_witness(hit, va, heap_base, site, page_clear)`, made on first use. Under `hit` it reads the
    /// ring's device address at heap + WITNESS_HEADER (0xFFA8; 0 = none, nothing written) and, ring layout (u32
    /// words, the runtime's DeviceState::Witness):
    ///   [0] records appended this period (atomic)   [1..3] reserved
    ///   [4 + 4i .. 4 + 4i + 3], i < WITNESS_RECORDS: module id, site word (| 1 << 30 when the page bit was clear),
    ///     VA lo, VA hi
    ///   [WITNESS_BUCKETS_AT + b], b < 1024: hits of bucket b = (site * 0x9e3779b1 ^ module id) >> 22
    /// A bucket's first hit of the period (its atomic add returns 0) appends a record; a bucket at 4096 hits takes
    /// no more atomics (the runtime zeroes the buckets and [0] after reading). Plain loads first, so a clamped
    /// access in a hot loop costs one load per lane once its bucket is full.
    fn witness_call(&mut self, hit: &str, va: &str, heap_base: &str, site: &str, clr: &str) {
        let mid = self.module_id;
        let args = [hit, va, heap_base, site, clr];
        let _ = self.helper_call(
            "pl6_witness",
            "%bool",
            &["%bool", "%ulong", "%ulong", "%uint", "%bool"],
            &args,
            |g, p| {
                let (hit, va, hb, site, clr) = (&p[0], &p[1], &p[2], &p[3], &p[4]);
                let l: Vec<String> = (0..10).map(|i| format!("{}_w{i}", g.tmp())).collect();
                let c = |g: &mut Gen, v: u32| g.cu(v);
                let (c0, c1, c2, c4) = (c(g, 0), c(g, 1), c(g, 2), c(g, 4));
                let [roff, ra, rap, rp0, r0, rp1, r1, r0l, r1l, r1s, ring, on, rr, sm, x, b, bi, bp, bc, lt, old,
                    first, cp, i, ok, i4, rb, sf, fl, vlo, vsh, vhi] = std::array::from_fn(|_| g.tmp());
                g.emit(format!("OpSelectionMerge {} None", l[1]));
                g.emit(format!("OpBranchConditional {hit} {} {}", l[0], l[1]));
                g.emit(format!("{} = OpLabel", l[0]));
                let hdr = c(g, crate::assemble::WITNESS_HEADER);
                g.emit(format!("{roff} = OpUConvert %ulong {hdr}"));
                g.emit(format!("{ra} = OpIAdd %ulong {hb} {roff}"));
                g.emit(format!("{rap} = OpConvertUToPtr %_ptr_PSB_arr {ra}"));
                g.emit(format!("{rp0} = OpAccessChain %_ptr_PSB_uint {rap} {c0}"));
                g.emit(format!("{r0} = OpLoad %uint {rp0} Aligned 4"));
                g.emit(format!("{rp1} = OpAccessChain %_ptr_PSB_uint {rap} {c1}"));
                g.emit(format!("{r1} = OpLoad %uint {rp1} Aligned 4"));
                g.emit(format!("{r0l} = OpUConvert %ulong {r0}"));
                g.emit(format!("{r1l} = OpUConvert %ulong {r1}"));
                g.emit(format!("{r1s} = OpShiftLeftLogical %ulong {r1l} %c64_32"));
                g.emit(format!("{ring} = OpBitwiseOr %ulong {r1s} {r0l}"));
                let z64 = g.cl(0);
                g.emit(format!("{on} = OpINotEqual %bool {ring} {z64}"));
                g.emit(format!("OpSelectionMerge {} None", l[3]));
                g.emit(format!("OpBranchConditional {on} {} {}", l[2], l[3]));
                g.emit(format!("{} = OpLabel", l[2]));
                g.emit(format!("{rr} = OpConvertUToPtr %_ptr_PSB_arr {ring}"));
                let (ck, cm, c22, cb) = (c(g, 0x9e37_79b1), c(g, mid), c(g, 22), c(g, WITNESS_BUCKETS_AT));
                g.emit(format!("{sm} = OpIMul %uint {site} {ck}"));
                g.emit(format!("{x} = OpBitwiseXor %uint {sm} {cm}"));
                g.emit(format!("{b} = OpShiftRightLogical %uint {x} {c22}"));
                g.emit(format!("{bi} = OpIAdd %uint {b} {cb}"));
                g.emit(format!("{bp} = OpAccessChain %_ptr_PSB_uint {rr} {bi}"));
                g.emit(format!("{bc} = OpLoad %uint {bp} Aligned 4"));
                let cap = c(g, WITNESS_BUCKET_CAP);
                g.emit(format!("{lt} = OpULessThan %bool {bc} {cap}"));
                g.emit(format!("OpSelectionMerge {} None", l[5]));
                g.emit(format!("OpBranchConditional {lt} {} {}", l[4], l[5]));
                g.emit(format!("{} = OpLabel", l[4]));
                g.emit(format!("{old} = OpAtomicIAdd %uint {bp} {c1} {c0} {c1}"));
                g.emit(format!("{first} = OpIEqual %bool {old} {c0}"));
                g.emit(format!("OpSelectionMerge {} None", l[7]));
                g.emit(format!("OpBranchConditional {first} {} {}", l[6], l[7]));
                g.emit(format!("{} = OpLabel", l[6]));
                g.emit(format!("{cp} = OpAccessChain %_ptr_PSB_uint {rr} {c0}"));
                g.emit(format!("{i} = OpAtomicIAdd %uint {cp} {c1} {c0} {c1}"));
                let nrec = c(g, WITNESS_RECORDS);
                g.emit(format!("{ok} = OpULessThan %bool {i} {nrec}"));
                g.emit(format!("OpSelectionMerge {} None", l[9]));
                g.emit(format!("OpBranchConditional {ok} {} {}", l[8], l[9]));
                g.emit(format!("{} = OpLabel", l[8]));
                g.emit(format!("{i4} = OpShiftLeftLogical %uint {i} {c2}"));
                g.emit(format!("{rb} = OpIAdd %uint {i4} {c4}"));
                let cclr = c(g, 1 << 30);
                g.emit(format!("{sf} = OpBitwiseOr %uint {site} {cclr}"));
                g.emit(format!("{fl} = OpSelect %uint {clr} {sf} {site}"));
                g.emit(format!("{vlo} = OpUConvert %uint {va}"));
                g.emit(format!("{vsh} = OpShiftRightLogical %ulong {va} %c64_32"));
                g.emit(format!("{vhi} = OpUConvert %uint {vsh}"));
                for (k, v) in [cm.clone(), fl, vlo, vhi].iter().enumerate() {
                    let (ix, pk) = (g.tmp(), g.tmp());
                    let ck = c(g, k as u32);
                    g.emit(format!("{ix} = OpIAdd %uint {rb} {ck}"));
                    g.emit(format!("{pk} = OpAccessChain %_ptr_PSB_uint {rr} {ix}"));
                    g.emit(format!("OpStore {pk} {v} Aligned 4"));
                }
                for (body, end) in [(8, 9), (6, 7), (4, 5), (2, 3), (0, 1)] {
                    let _ = body;
                    g.emit(format!("OpBranch {}", l[end]));
                    g.emit(format!("{} = OpLabel", l[end]));
                }
                g.uses_psb = true;
                hit.clone()
            },
        );
    }

    /// A write's clamped address: the write sink + (VA & 0xffff) when published (`tw[10]`, `tw[11]`), else `r0`.
    fn host_addr_sink(&mut self, r0: &str, write: bool, tw: &[&str], inside: &str, big: &str, low: &str) -> String {
        if !write {
            return r0.to_string();
        }
        let [out, cw0, cw, at, r] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{out} = OpLogicalNot %bool {inside}"));
        self.emit(format!("{cw0} = OpLogicalAnd %bool {big} {out}"));
        self.emit(format!("{cw} = OpLogicalAnd %bool {cw0} {}", tw[11]));
        self.emit(format!("{at} = OpIAdd %ulong {} {low}", tw[10]));
        self.emit(format!("{r} = OpSelect %ulong {cw} {at} {r0}"));
        r
    }

    /// `s_load_dwordxN` / `s_buffer_load_dwordxN` (`scalar_load`).
    pub fn scalar_load(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        let n: u32 = if op.ends_with("dword") {
            1
        } else {
            op.rsplit('x')
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| Unsupported(format!("{op} width")))?
        };
        let (d, base) = (&a[0], &a[1]);
        let single_special = (n == 1
            && matches!(&d.kind, Kind::Special(t) if matches!(t.as_str(), "vcc_lo" | "vcc" | "m0" | "vcc_hi")))
            || (n == 2 && matches!(&d.kind, Kind::Special(t) if t == "vcc"));
        let slist_dst = matches!(&d.kind, Kind::Slist(r) if r.len() == n as usize);
        let base_slots: Option<Vec<Slot>> = match &base.kind {
            Kind::Sgpr { r, n } => Some((*r..r + n).map(Slot::Sgpr).collect()),
            Kind::Slist(items) => Some(items.iter().map(Slot::of).collect()),
            // Beyond Python: VCC as a 64-bit pointer (compilers park a reloaded pointer there, v_readlane vcc_lo /
            // vcc_hi), read as data like a [vcc_lo, vcc_hi] list.
            Kind::Special(t) if t == "vcc" => Some(vec![Slot::VccLo, Slot::VccHi]),
            _ => None,
        };
        let Some(base_slots) = base_slots
            .filter(|_| matches!(d.kind, Kind::Sgpr { .. }) || single_special || slist_dst)
        else {
            return Err(Unsupported(format!("{op} operands")));
        };
        let sbuf = op.starts_with("s_buffer");
        if sbuf && base_slots.len() != 4 {
            return Err(Unsupported("s_buffer_load without V#".into()));
        }
        if !sbuf && base_slots.len() != 2 {
            return Err(Unsupported("s_load without 64-bit pointer".into()));
        }
        let lo = self.load_slot(base_slots[0]);
        let mut hi = self.load_slot(base_slots[1]);
        let word1 = hi.clone();
        if sbuf {
            let m = self.tmp();
            let c = self.cu(0xFFFF);
            self.emit(format!("{m} = OpBitwiseAnd %uint {hi} {c}"));
            hi = m;
        }
        let zero = Operand {
            kind: Kind::Imm(0),
            neg: None,
            abs: None,
            sext: None,
            f64_literal: false,
            sdwa_sel: None,
            sdwa_dst: None,
        };
        let off = a.get(2).unwrap_or(&zero);
        let inst: Vec<&str> = mods
            .iter()
            .filter_map(|m| m.strip_prefix("offset:"))
            .collect();
        let off_is_imm = matches!(off.kind, Kind::Imm(_));
        if a.len() > 3 || inst.len() > 1 || (!inst.is_empty() && off_is_imm) {
            return Err(Unsupported(format!("{op} offset form")));
        }
        let mut imm: i128 = 0;
        if let Some(text) = inst.first() {
            imm = parse_int(text).ok_or_else(|| Unsupported(format!("{op} offset:{text}")))?;
        }
        let mut reg = None;
        let mut const_off = None;
        let off_val = self.imm_val(off);
        if let Kind::Imm(v) = off.kind {
            imm = v;
        } else if let Some(v) = off_val {
            const_off = Some(i128::from(v & 0xFFFF_FFFC));
        } else {
            reg = Some(self.src_u(off)?);
        }
        if sbuf {
            imm &= 0xFFFF_FFFF;
        } else {
            imm = ((imm & 0x1F_FFFF) ^ 0x10_0000) - 0x10_0000;
        }
        imm &= !3;
        if let Some(c) = const_off {
            imm += c;
        }
        let o64 = match &reg {
            Some(reg) => {
                let (r4, r64) = (self.tmp(), self.tmp());
                let c = self.cu(0xFFFF_FFFC);
                self.emit(format!("{r4} = OpBitwiseAnd %uint {reg} {c}"));
                self.emit(format!("{r64} = OpUConvert %ulong {r4}"));
                if imm != 0 {
                    let o64 = self.tmp();
                    let c = self.cl(imm as u64);
                    self.emit(format!("{o64} = OpIAdd %ulong {r64} {c}"));
                    o64
                } else {
                    r64
                }
            }
            None => self.cl(imm as u64),
        };
        let ids: Vec<String> = (0..6).map(|_| self.tmp()).collect();
        let [lo4, l64, h64, sh, addr, full] = <[String; 6]>::try_from(ids).expect("6 ids");
        let c = self.cu(0xFFFF_FFFC);
        self.emit(format!("{lo4} = OpBitwiseAnd %uint {lo} {c}"));
        self.emit(format!("{l64} = OpUConvert %ulong {lo4}"));
        self.emit(format!("{h64} = OpUConvert %ulong {hi}"));
        self.emit(format!("{sh} = OpShiftLeftLogical %ulong {h64} %c64_32"));
        self.emit(format!("{addr} = OpBitwiseOr %ulong {sh} {l64}"));
        self.emit(format!("{full} = OpIAdd %ulong {addr} {o64}"));
        let ptr = self.tmp();
        // A scalar load happens whatever EXEC holds.
        let host = if self.witness { self.host_addr_g(&full, false, "%true") } else { self.host_addr(&full) };
        self.emit(format!("{ptr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));
        self.uses_psb = true;
        let mut lim = None;
        let mut lim_val: Option<i128> = None;
        if sbuf {
            let lit = |g: &Self, s: Slot| s.sgpr().and_then(|r| g.sgpr_imm.get(&r).copied());
            let (lit1, lit2) = (lit(self, base_slots[1]), lit(self, base_slots[2]));
            if let (Some(l1), Some(l2)) = (lit1, lit2) {
                let stride = (l1 >> 16) & 0x3FFF;
                let v = if stride == 0 {
                    i128::from(l2)
                } else {
                    i128::from(l2) * i128::from(stride)
                };
                lim_val = Some(v);
                lim = Some(self.cl(v as u64));
            } else {
                let ids: Vec<String> = (0..6).map(|_| self.tmp()).collect();
                let [stride, nr64, st64, prod, raw, l] =
                    <[String; 6]>::try_from(ids).expect("6 ids");
                let nr = self.load_slot(base_slots[2]);
                let (c16, c14) = (self.cu(16), self.cu(14));
                self.emit(format!(
                    "{stride} = OpBitFieldUExtract %uint {word1} {c16} {c14}"
                ));
                self.emit(format!("{nr64} = OpUConvert %ulong {nr}"));
                self.emit(format!("{st64} = OpUConvert %ulong {stride}"));
                self.emit(format!("{prod} = OpIMul %ulong {nr64} {st64}"));
                let z = self.cu(0);
                self.emit(format!("{raw} = OpIEqual %bool {stride} {z}"));
                self.emit(format!("{l} = OpSelect %ulong {raw} {nr64} {prod}"));
                lim = Some(l);
            }
        }
        let mut guarded: Vec<Option<String>> = vec![None; n as usize];
        if let Some(lim) = lim
            .as_ref()
            .filter(|_| !(lim_val.is_some() && reg.is_none()))
        {
            let mut oks = Vec::new();
            // dword i is in range when lim >= o64 + 4i + 4, i.e. lim >= o64 and (lim - o64) / 4 > i (4i + 4 is a
            // multiple of 4; o64 < 2^34, so o64 + 4i + 4 never wraps): avail = lim >= o64 ? min((lim - o64) >> 2,
            // n) : 0 once, then ok_i = avail > i in 32 bits.
            // PL6 (C3) RC_SBOUND_IMM=1: also for an immediate offset (o64 is then a constant), so the n per-dword
            // compares share small %uint constants instead of n distinct 64-bit ones.
            let sbound_imm = pl6_env::var_os("RC_SBOUND_IMM").is_some();
            let avail = if self.sbound && n > 1 && (reg.is_some() || sbound_imm) {
                let ids: Vec<String> = (0..6).map(|_| self.tmp()).collect();
                let [ge, diff, q, qn, q32, av] = <[String; 6]>::try_from(ids).expect("6 ids");
                let (c2, cn, z) = (self.cl(2), self.cl(u64::from(n)), self.cu(0));
                self.emit(format!("{ge} = OpUGreaterThanEqual %bool {lim} {o64}"));
                self.emit(format!("{diff} = OpISub %ulong {lim} {o64}"));
                self.emit(format!("{q} = OpShiftRightLogical %ulong {diff} {c2}"));
                self.emit(format!("{qn} = OpExtInst %ulong %glsl UMin {q} {cn}"));
                self.emit(format!("{q32} = OpUConvert %uint {qn}"));
                self.emit(format!("{av} = OpSelect %uint {ge} {q32} {z}"));
                Some(av)
            } else {
                None
            };
            for i in 0..n {
                if let Some(av) = &avail {
                    let (ok, ci) = (self.tmp(), self.cu(i));
                    self.emit(format!("{ok} = OpUGreaterThan %bool {av} {ci}"));
                    oks.push(ok);
                    continue;
                }
                let (mut end, ok) = (self.tmp(), self.tmp());
                if reg.is_some() {
                    let c = self.cl(u64::from(4 * i + 4));
                    self.emit(format!("{end} = OpIAdd %ulong {o64} {c}"));
                } else {
                    end = self.cl((imm + i128::from(4 * i + 4)) as u64);
                }
                self.emit(format!("{ok} = OpUGreaterThanEqual %bool {lim} {end}"));
                oks.push(ok);
            }
            let (lbl_do, lbl_end) = (format!("{}_do", self.tmp()), format!("{}_end", self.tmp()));
            let pre = self.current_label_placeholder()?;
            self.emit(format!("OpSelectionMerge {lbl_end} None"));
            self.emit(format!("OpBranchConditional {} {lbl_do} {lbl_end}", oks[0]));
            self.emit(format!("{lbl_do} = OpLabel"));
            let mut got_in = Vec::new();
            for i in 0..n {
                let ids: Vec<String> = (0..4).map(|_| self.tmp()).collect();
                let [mut idx, p, got, mut val] = <[String; 4]>::try_from(ids).expect("4 ids");
                if i == 0 {
                    idx = self.cu(0);
                } else {
                    let (ci, z) = (self.cu(i), self.cu(0));
                    self.emit(format!(
                        "{idx} = OpSelect %uint {} {ci} {z}",
                        oks[i as usize]
                    ));
                }
                self.emit(format!("{p} = OpAccessChain %_ptr_PSB_uint {ptr} {idx}"));
                self.emit(format!("{got} = OpLoad %uint {p} Aligned 4"));
                if i == 0 {
                    val = got;
                } else {
                    let z = self.cu(0);
                    self.emit(format!(
                        "{val} = OpSelect %uint {} {got} {z}",
                        oks[i as usize]
                    ));
                }
                got_in.push(val);
            }
            self.emit(format!("OpBranch {lbl_end}"));
            self.emit(format!("{lbl_end} = OpLabel"));
            for (i, g) in got_in.iter().enumerate() {
                let v = self.tmp();
                let z = self.cu(0);
                self.emit(format!("{v} = OpPhi %uint {g} {lbl_do} {z} {pre}"));
                guarded[i] = Some(v);
            }
        }
        for i in 0..n {
            let (p, mut v) = (self.tmp(), self.tmp());
            if let Some(g) = &guarded[i as usize] {
                v = g.clone();
            } else if lim.is_none() || lim_val.is_some_and(|l| l >= imm + i128::from(4 * i + 4)) {
                let ci = self.cu(i);
                self.emit(format!("{p} = OpAccessChain %_ptr_PSB_uint {ptr} {ci}"));
                self.emit(format!("{v} = OpLoad %uint {p} Aligned 4"));
            } else {
                v = self.cu(0);
            }
            if single_special {
                if n == 2 {
                    let var = if i == 0 { "%vcc" } else { "%vcc_hi" };
                    self.emit(format!("OpStore {var} {v}"));
                } else {
                    self.dst(d, &v)?;
                }
            } else if let Kind::Slist(items) = &d.kind {
                self.store_slot(Slot::of(&items[i as usize]), &v);
            } else {
                let r = d.reg().expect("sgpr destination");
                self.store_reg(File::Sgpr, r + i, &v);
            }
        }
        Ok(())
    }

    /// The label of the SPIR-V block the next line goes into (`current_label_placeholder`).
    pub fn current_label_placeholder(&mut self) -> Result<String, Unsupported> {
        let from = self.x.marks.last().map_or(0, |m| m.0);
        let found = self.body[from..].iter().rev().find_map(|line| {
            let s = line.trim();
            s.ends_with("= OpLabel")
                .then(|| s.split(" = ").next().unwrap_or_default().to_string())
        });
        Ok(found.unwrap_or_else(|| self.block_label.clone()))
    }
}

/// An integer literal as Python's `int(text, 0)` reads it.
pub fn parse_int(text: &str) -> Option<i128> {
    let (neg, t) = match text.strip_prefix('-') {
        Some(t) => (true, t),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let t = t.replace('_', "");
    let v = if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        i128::from_str_radix(h, 16).ok()?
    } else if let Some(b) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
        i128::from_str_radix(b, 2).ok()?
    } else if let Some(o) = t.strip_prefix("0o").or_else(|| t.strip_prefix("0O")) {
        i128::from_str_radix(o, 8).ok()?
    } else {
        if t.len() > 1 && t.starts_with('0') && t.chars().any(|c| c != '0') {
            return None;
        }
        t.parse().ok()?
    };
    Some(if neg { -v } else { v })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Kind, Operand};

    #[test]
    fn vcc_is_a_pointer_base() {
        let mut g = Gen::new("cs", false, false);
        g.cs = Some(super::super::CsInfo { user: 2, tgid: vec![0], tid: 0, size: [32, 1, 1], tg_size: false });
        g.scalar_load(
            "s_load_dwordx4",
            &[
                Operand::new(Kind::Sgpr { r: 24, n: 4 }),
                Operand::new(Kind::Special("vcc".into())),
                Operand::new(Kind::Imm(0xf60)),
            ],
            &[],
        )
        .expect("vcc base");
        let body = g.body.join("\n");
        assert!(body.contains("OpLoad %uint %vcc\n") || body.contains("OpLoad %uint %vcc"), "{body}");
        assert!(body.contains("OpLoad %uint %vcc_hi"), "{body}");
    }

    /// Runs `host_addr`'s straight-line SPIR-V on the CPU: `mem` is the device memory its table loads read (u32 words
    /// by byte address), the window is `[base, base + size)` with its table at `table`.
    fn eval_host_addr(tw64: bool, va: u64, hdr: [u64; 4], mem: &std::collections::HashMap<u64, u32>) -> u64 {
        eval_with_out(tw64, va, hdr, 0, mem)
    }

    /// `eval_host_addr` with header dword 7 (the runtime's lowest VA outside the arena, in 64 KiB units) = `out`.
    /// The prologue (`title_window_entry`) runs too, on a header at heap + 0xFFE0: `hdr` is window base, size,
    /// table and the limit (`TW_LIMIT_DEFAULT` stands for dword 6 zero).
    fn eval_with_out(
        tw64: bool,
        va: u64,
        hdr: [u64; 4],
        out: u32,
        mem: &std::collections::HashMap<u64, u32>,
    ) -> u64 {
        eval_full(tw64, va, hdr, out, [0; 4], 0, false, mem)
    }

    /// `eval_with_out` with the VA bands at heap + 0xFFD0 (`bands`: low first, low end, high first, high end, in
    /// 64 KiB pages of VA mod 2^48), the write sink at heap + 0xFFC8 (`sink`, 0 = none) and the store form
    /// (`host_addr_w`) when `write`.
    #[allow(clippy::too_many_arguments)]
    fn eval_full(
        tw64: bool,
        va: u64,
        hdr: [u64; 4],
        out: u32,
        bands: [u32; 4],
        sink: u64,
        write: bool,
        mem: &std::collections::HashMap<u64, u32>,
    ) -> u64 {
        eval_ext(tw64, va, hdr, out, bands, sink, write, None, false, mem).0
    }

    /// `eval_full` with the page map (`pm`: `Gen::page_map`; `map`: its device address and the low first / count,
    /// high first / count words at heap + 0xFFB0, None = all zero) and the witness (`wit`): also returns each
    /// `%h_pl6_witness` call as (hit, va, site, page clear).
    #[allow(clippy::too_many_arguments)]
    fn eval_ext(
        tw64: bool,
        va: u64,
        hdr: [u64; 4],
        out: u32,
        bands: [u32; 4],
        sink: u64,
        write: bool,
        map: Option<(u64, [u32; 4])>,
        pmw: bool,
        mem: &std::collections::HashMap<u64, u32>,
    ) -> (u64, Vec<[u64; 4]>) {
        let [base, size, table, limit] = hdr;
        let mut mem = mem.clone();
        let mat = HEAP + u64::from(crate::assemble::PAGE_MAP_HEADER);
        let (maddr, mw) = map.unwrap_or((0, [0; 4]));
        for (k, w) in [maddr as u32, (maddr >> 32) as u32, mw[0], mw[1], mw[2], mw[3]].into_iter().enumerate() {
            mem.insert(mat + 4 * k as u64, w);
        }
        let at = HEAP + u64::from(crate::assemble::TITLE_WINDOW_HEADER);
        let d6 = if limit == TW_LIMIT_DEFAULT || size == 0 { 0 } else { limit as u32 };
        for (k, w) in [base as u32, (base >> 32) as u32, size as u32, (size >> 32) as u32, table as u32,
            (table >> 32) as u32, d6, out].into_iter().enumerate()
        {
            mem.insert(at + 4 * k as u64, w);
        }
        let bat = HEAP + u64::from(crate::assemble::VA_BAND_HEADER);
        for (k, w) in [sink as u32, (sink >> 32) as u32, bands[0], bands[1], bands[2], bands[3]].into_iter().enumerate() {
            mem.insert(bat + 4 * k as u64, w);
        }
        let mut g = Gen::new("cs", false, false);
        g.tw64 = tw64;
        g.page_map = pmw;
        g.witness = pmw;
        g.exec_static_true = true;
        let mut v: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
        v.insert("%va".into(), va);
        v.insert("%heap_base".into(), HEAP);
        v.insert("%c64_32".into(), 32);
        v.insert("%true".into(), 1);
        v.insert("%false".into(), 0);
        let r = if write { g.host_addr_w("%va") } else { g.host_addr("%va") };
        let host = std::mem::take(&mut g.body);
        let mut lines = crate::assemble::title_window_entry(&mut g);
        lines.extend(host);
        let mut calls = Vec::new();
        let mem = &mem;
        let get = |v: &std::collections::HashMap<String, u64>, k: &str| -> u64 {
            if let Some(x) = v.get(k) {
                return *x;
            }
            let h = k.strip_prefix("%cl").or_else(|| k.strip_prefix("%c")).unwrap_or_else(|| panic!("unknown {k}"));
            u64::from_str_radix(h, 16).unwrap_or_else(|_| panic!("unknown {k}"))
        };
        let rd32 = |a: u64| -> u64 { u64::from(*mem.get(&a).unwrap_or_else(|| panic!("read of unmapped 0x{a:x}"))) };
        for line in &lines {
            let w: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(w[1], "=", "{line}");
            let a = |i: usize| get(&v, w[i]);
            let x = match w[2] {
                "OpISub" if w[3] == "%uint" => a(4).wrapping_sub(a(5)) & 0xffff_ffff,
                "OpISub" => a(4).wrapping_sub(a(5)),
                "OpIAdd" if w[3] == "%uint" => (a(4) + a(5)) & 0xffff_ffff,
                "OpIAdd" => a(4).wrapping_add(a(5)),
                "OpULessThan" => u64::from(a(4) < a(5)),
                "OpUGreaterThanEqual" => u64::from(a(4) >= a(5)),
                "OpUGreaterThan" => u64::from(a(4) > a(5)),
                "OpIEqual" => u64::from(a(4) == a(5)),
                "OpCopyObject" => a(4),
                "OpLogicalOr" => a(4) | a(5),
                "OpLogicalAnd" => a(4) & a(5),
                "OpBitwiseAnd" => a(4) & a(5),
                "OpBitwiseOr" => a(4) | a(5),
                "OpShiftRightLogical" => a(4) >> a(5),
                "OpShiftRightArithmetic" => ((a(4) as i64) >> a(5)) as u64,
                "OpLogicalNot" => a(4) ^ 1,
                "OpShiftLeftLogical" if w[3] == "%uint" => (a(4) << a(5)) & 0xffff_ffff,
                "OpShiftLeftLogical" => a(4) << a(5),
                "OpSelect" => if a(4) != 0 { a(5) } else { a(6) },
                "OpINotEqual" => u64::from(a(4) != a(5)),
                "OpUConvert" if w[3] == "%uint" => a(4) & 0xffff_ffff,
                "OpUConvert" | "OpConvertUToPtr" => a(4),
                "OpAccessChain" => a(4) + 4 * a(5),
                "OpLoad" if w[3] == "%ulong" => rd32(a(4)) | (rd32(a(4) + 4) << 32),
                "OpLoad" => rd32(a(4)),
                "OpFunctionCall" if w[4] == "%h_pl6_witness" => {
                    // (hit, va, heap_base, site, page clear)
                    assert_eq!(a(7), HEAP, "{line}");
                    calls.push([a(5), a(6), a(8), a(9)]);
                    a(5)
                }
                op => panic!("op {op} in {line}"),
            };
            v.insert(w[0].to_string(), x);
        }
        (v[&r], calls)
    }

    const HEAP: u64 = 0x2_7ff1_0000;
    const BASE: u64 = 0x28_b6b1_0000;
    const TABLE: u64 = 0x7_0000_0000;
    const SCRATCH: u64 = 0x9_0000_0000;
    const ARENA: u64 = 512 << 20;

    /// A window with page 0 on the scratch page (as the runtime leaves pages not imported) and page 5 imported at
    /// `0x1234_0000`.
    fn window() -> std::collections::HashMap<u64, u32> {
        let mut m = std::collections::HashMap::new();
        let mut put = |page: u64, entry: u64| {
            m.insert(TABLE + 8 * page, entry as u32);
            m.insert(TABLE + 8 * page + 4, (entry >> 32) as u32);
        };
        put(0, SCRATCH.wrapping_sub(BASE));
        put(5, 0x1234_0000u64.wrapping_sub(BASE + 5 * 0x10000));
        // Reads the outside form makes of the heap (its safe index 0, the table select's heap base).
        m.insert(HEAP, 0);
        m.insert(HEAP + 4, 0);
        m
    }

    fn hdr(limit: u64) -> [u64; 4] {
        [BASE, 1 << 38, TABLE, limit]
    }

    #[test]
    fn host_addr_arena_and_window_unchanged() {
        let m = window();
        for tw64 in [true, false] {
            for va in [0x10000u64, 0x1234_5678, ARENA - 16] {
                assert_eq!(eval_host_addr(tw64, va, hdr(ARENA), &m), HEAP + va, "tw64 {tw64} va 0x{va:x}");
                assert_eq!(eval_host_addr(tw64, va, hdr(TW_LIMIT_DEFAULT), &m), HEAP + va);
            }
            let va = BASE + 5 * 0x10000 + 0x44;
            assert_eq!(eval_host_addr(tw64, va, hdr(ARENA), &m), 0x1234_0044, "tw64 {tw64}");
            assert_eq!(eval_host_addr(tw64, BASE + 0x80, hdr(ARENA), &m), SCRATCH + 0x80);
        }
    }

    #[test]
    fn host_addr_garbage_va_reads_scratch() {
        let m = window();
        for tw64 in [true, false] {
            // Runs 94/99/103's VAs (float bit patterns) past a 512 MiB arena, and 64-bit garbage below and above the
            // window. (Run 104's V# bases 0x5affa3a3a3 .. 0x3000000000 are inside this window: their own entries.)
            for va in [0x3f5f_a000u64, 0x4107_f000, 0x4068_a000, ARENA, 0x1_0000_0000, 0x70_0000_0000, !0xffff] {
                let got = eval_host_addr(tw64, va, hdr(ARENA), &m);
                assert_eq!(got, SCRATCH + (va & 0xffff), "tw64 {tw64} va 0x{va:x}");
                assert!(got + 16 <= SCRATCH + 0x20000, "inside the 128 KiB scratch buffer");
            }
            // Without the arena size in the header the limit is 4 GiB: 64-bit garbage is still caught.
            let va = 0x70_0000_1230u64;
            assert_eq!(eval_host_addr(tw64, va, hdr(TW_LIMIT_DEFAULT), &m), SCRATCH + (va & 0xffff));
            assert_eq!(eval_host_addr(tw64, 0x4068_a000, hdr(TW_LIMIT_DEFAULT), &m), HEAP + 0x4068_a000);
        }
    }

    /// Runs 158/159 (FSR upscaler xbox_17 / xbox_09 hung the GPU): their constant buffer is an upload buffer, whose
    /// console VA is its device address minus heap_base, past the arena. The clamp sent it to the scratch page, so
    /// the clear loop's stride read 0 and never ended. With the runtime's lowest outside-arena VA in header dword 7,
    /// such VAs keep heap_base + VA; garbage between the arena and that VA still reads the scratch page.
    #[test]
    fn host_addr_upload_buffers_past_the_arena_keep_heap_form() {
        let m = window();
        for tw64 in [true, false] {
            // Upload buffers 4 GiB+ past the arena (dword 7 = 0x3_0000_0000 >> 16).
            for va in [0x3_0000_0000u64, 0x3_1234_5678, 0x9_ffff_0000] {
                assert_eq!(eval_with_out(tw64, va, hdr(ARENA), 0x3_0000, &m), HEAP + va, "tw64 {tw64} va 0x{va:x}");
            }
            for va in [0x3f5f_a000u64, 0x4068_a000, ARENA, 0x2_ffff_fff0] {
                assert_eq!(eval_with_out(tw64, va, hdr(ARENA), 0x3_0000, &m), SCRATCH + (va & 0xffff), "va 0x{va:x}");
            }
            // Upload buffers right past the arena (lowest at 0x2010_0000): float-like VAs above them are theirs.
            assert_eq!(eval_with_out(tw64, 0x2010_0040, hdr(ARENA), 0x2010, &m), HEAP + 0x2010_0040);
            assert_eq!(eval_with_out(tw64, 0x2000_8000, hdr(ARENA), 0x2010, &m), SCRATCH + 0x8000);
            // Arena and window addresses are unchanged by dword 7.
            assert_eq!(eval_with_out(tw64, 0x1234_5678, hdr(ARENA), 0x3_0000, &m), HEAP + 0x1234_5678);
            let va = BASE + 5 * 0x10000 + 0x44;
            assert_eq!(eval_with_out(tw64, va, hdr(ARENA), 0x3_0000, &m), 0x1234_0044);
            // A dword 7 inside the arena (not a VA the runtime hands out) clamps nothing.
            assert_eq!(eval_with_out(tw64, 0x4068_a000, hdr(ARENA), 0x10, &m), HEAP + 0x4068_a000);
            // Not published (an older runtime): unchanged, every VA from the arena size up is clamped.
            assert_eq!(eval_with_out(tw64, 0x3_1234_5678, hdr(ARENA), 0, &m), SCRATCH + 0x5678);
        }
    }

    /// Run 176's bands (PROJECTL6_VA_BAND: low [0x3d8d, 0x407b8), high [0xfffd8ab6, 0xfffd8aed)) and marker 0x3d8d.
    const BANDS: [u32; 4] = [0x3d8d, 0x407b8, 0xfffd_8ab6, 0xfffd_8aed];
    const MARKER: u32 = 0x3d8d;
    const SINK: u64 = 0xc_0000_0000;

    fn eval_bands(tw64: bool, va: u64, bands: [u32; 4], m: &std::collections::HashMap<u64, u32>) -> u64 {
        eval_full(tw64, va, hdr(ARENA), MARKER, bands, 0, false, m)
    }

    /// The high band's buffer for a 48-bit V# base `va48` (>= 2^47): heap base + its sign extension.
    fn high(va48: u64) -> u64 {
        HEAP.wrapping_add(va48 | 0xffff_0000_0000_0000)
    }

    /// Run 176: garbage VAs above the marker reached the GPU unclamped and lost the device (VA48 0x425675000, outside
    /// the arena and both bands). With the bands published, only the arena, the window and the bands keep their
    /// address; everything else past the arena reads the scratch page.
    #[test]
    fn host_addr_va_bands() {
        let m = window();
        for tw64 in [true, false] {
            let ev = |va: u64| eval_bands(tw64, va, BANDS, &m);
            // Low band: both edges, the FSR constant buffer of run 165, and a VA whose upper 16 bits are garbage.
            for va in [0x3d8d_0000u64, 0x3d8d_0004, 0x3_b5d8_0800, 0x4_07b7_fff0, 0x4_07b7_fffc] {
                assert_eq!(ev(va), HEAP + va, "tw64 {tw64} low band va 0x{va:x}");
            }
            assert_eq!(ev(0xabcd_0000_3d8d_0100), HEAP + 0x3d8d_0100, "upper bits dropped");
            // Just outside the low band, below and above it (run 176's fault VA is above it).
            for va in [0x3d8c_fff0u64, 0x3d8c_0000, 0x4_07b8_0000, 0x4_07b8_fff0, 0x4_2567_5000] {
                assert_eq!(ev(va), SCRATCH + (va & 0xffff), "tw64 {tw64} past the low band va 0x{va:x}");
            }
            // Between the arena's end and the low band.
            for va in [ARENA, ARENA + 0x40, 0x3000_1234, 0x3d00_0000] {
                assert_eq!(ev(va), SCRATCH + (va & 0xffff), "tw64 {tw64} below the low band va 0x{va:x}");
            }
            // Between the bands (both sides of 2^47) and above the high band.
            for va in [0x7000_0000_0000u64, 0x7fff_ffff_fff0, 0x8000_0000_0000, 0xfffd_8ab5_fff0, 0xfffd_8aed_0000,
                0xffff_ffff_fff0]
            {
                assert_eq!(ev(va), SCRATCH + (va & 0xffff), "tw64 {tw64} outside the bands va 0x{va:x}");
            }
            // High band (VA >= 2^47 as the 48-bit value; heap_base - d): both edges, and the 64-bit form.
            for va in [0xfffd_8ab6_0000u64, 0xfffd_8ab6_0040, 0xfffd_8aec_fff0] {
                assert_eq!(ev(va), high(va), "tw64 {tw64} high band va 0x{va:x}");
                assert_eq!(ev(va | 0xffff_0000_0000_0000), high(va), "tw64 {tw64} 64-bit high band va 0x{va:x}");
            }
            assert_eq!(ev(0xfffd_8ab6_0040), HEAP - 0x2_7549_ffc0, "the buffer below heap_base");
            // A saturated high end covers up to 2^48.
            let sat = [BANDS[0], BANDS[1], BANDS[2], 0xffff_ffff];
            assert_eq!(eval_bands(tw64, 0xffff_ffff_fff0, sat, &m), high(0xffff_ffff_fff0));
            // Arena and window addresses are unchanged by the bands.
            for va in [0x10000u64, 0x1234_5678, ARENA - 16] {
                assert_eq!(ev(va), HEAP + va, "tw64 {tw64} arena va 0x{va:x}");
            }
            assert_eq!(ev(BASE + 5 * 0x10000 + 0x44), 0x1234_0044);
            assert_eq!(ev(BASE + 0x80), SCRATCH + 0x80);
            // Only the high band published: the low band's VAs are clamped too.
            let hi_only = [0, 0, BANDS[2], BANDS[3]];
            assert_eq!(eval_bands(tw64, 0x3_b5d8_0800, hi_only, &m), SCRATCH + 0x0800);
            assert_eq!(eval_bands(tw64, 0xfffd_8ab6_0040, hi_only, &m), high(0xfffd_8ab6_0040));
        }
    }

    /// Bands all zero (an older runtime, or nothing handed out yet): the dword-7 marker rule of 7171c627d.
    #[test]
    fn host_addr_no_bands_keeps_the_marker_rule() {
        let m = window();
        for tw64 in [true, false] {
            let ev = |va: u64| eval_bands(tw64, va, [0; 4], &m);
            for va in [0x3d8d_0000u64, 0x3_b5d8_0800, 0x4_2567_5000, 0x7000_0000_0000, 0xfffd_8ab6_0040] {
                assert_eq!(ev(va), HEAP.wrapping_add(va), "tw64 {tw64} at or above the marker va 0x{va:x}");
            }
            for va in [ARENA, 0x3000_1234, 0x3d8c_fff0] {
                assert_eq!(ev(va), SCRATCH + (va & 0xffff), "tw64 {tw64} below the marker va 0x{va:x}");
            }
            assert_eq!(ev(0x1234_5678), HEAP + 0x1234_5678);
            assert_eq!(ev(BASE + 5 * 0x10000 + 0x44), 0x1234_0044);
        }
    }

    /// Stores and atomics (`host_addr_w`): a clamped VA goes to the published write sink at VA & 0xffff, not the
    /// scratch page that pages not imported read; band, arena and window addresses are those of `host_addr`.
    #[test]
    fn host_addr_w_clamped_writes_go_to_the_sink() {
        let m = window();
        for tw64 in [true, false] {
            let w = |va: u64, sink: u64, bands: [u32; 4]| eval_full(tw64, va, hdr(ARENA), MARKER, bands, sink, true, &m);
            for va in [0x4_2567_5000u64, ARENA + 0x40, 0x7000_0000_fffc, 0xfffd_8aed_0010] {
                assert_eq!(w(va, SINK, BANDS), SINK + (va & 0xffff), "tw64 {tw64} va 0x{va:x}");
                assert!((va & 0xffff) + 16 <= 0x20000, "inside a 128 KiB sink");
                // No sink: the scratch page, as before; reads never use the sink.
                assert_eq!(w(va, 0, BANDS), SCRATCH + (va & 0xffff));
                assert_eq!(eval_full(tw64, va, hdr(ARENA), MARKER, BANDS, SINK, false, &m), SCRATCH + (va & 0xffff));
            }
            // Marker mode (no bands) clamps below the marker into the sink too.
            assert_eq!(w(0x3000_1234, SINK, [0; 4]), SINK + 0x1234);
            // Not clamped: unchanged.
            assert_eq!(w(0x3_b5d8_0800, SINK, BANDS), HEAP + 0x3_b5d8_0800);
            assert_eq!(w(0xfffd_8ab6_0040, SINK, BANDS), high(0xfffd_8ab6_0040));
            assert_eq!(w(0x1234_5678, SINK, BANDS), HEAP + 0x1234_5678);
            assert_eq!(w(BASE + 5 * 0x10000 + 0x44, SINK, BANDS), 0x1234_0044);
            assert_eq!(w(BASE + 0x80, SINK, BANDS), SCRATCH + 0x80, "a window page not imported: its own entry");
        }
        // PROJECTL6_WINDOW_SCRATCH=0 (page 0's entry zero): a clamped write still reaches the sink, not heap + VA.
        let mut z = window();
        z.insert(TABLE, 0);
        z.insert(TABLE + 4, 0);
        for tw64 in [true, false] {
            assert_eq!(eval_full(tw64, 0x4_2567_5000, hdr(ARENA), MARKER, BANDS, SINK, true, &z), SINK + 0x5000);
        }
    }

    const MAP: u64 = 0xa_0000_0000;
    /// The page map's band words: low first page / count, high first page / count.
    const MAPW: [u32; 4] = [0x3d00, 0x4_0000, 0xfffd_8a00, 0x100];

    /// Window memory plus a page map at MAP with `set` pages' bits set, and the words the tests read present.
    fn mapped(set: &[u64], read: &[u64]) -> std::collections::HashMap<u64, u32> {
        let mut m = window();
        let woff = (u64::from(MAPW[1]) + 31) >> 5;
        let at = |p: u64| -> (u64, u32) {
            let (rel, w0) = if p >= 1 << 31 { (p - u64::from(MAPW[2]), woff) } else { (p - u64::from(MAPW[0]), 0) };
            (MAP + 4 * (w0 + (rel >> 5)), 1u32 << (rel & 31))
        };
        for &p in set.iter().chain(read) {
            m.entry(at(p).0).or_insert(0);
        }
        for &p in set {
            let (a, b) = at(p);
            *m.get_mut(&a).expect("word") |= b;
        }
        m
    }

    /// PL6 page map: inside a band, only pages whose bit is set keep their address; a clear bit clamps like a VA
    /// outside the bands (reads: scratch page, writes: the sink). No map published (address 0): the band rule.
    /// A page outside the band's map: the band rule. Arena and window: unchanged.
    #[test]
    fn host_addr_page_map() {
        // Pages: the FSR CB (run 165), the low band's first page, a high-band page; run 168's fault VA (page clear).
        let (fsr, first, hi) = (0x3_b5d8_0800u64, 0x3d8d_0010u64, 0xfffd_8ab6_0040u64);
        let wild = 0x1_c56f_e000u64;
        let m = mapped(&[fsr >> 16, first >> 16, hi >> 16], &[wild >> 16, 0x1de1f, 0x253c0]);
        for tw64 in [true, false] {
            for write in [false, true] {
                let ev = |va: u64, map: Option<(u64, [u32; 4])>| {
                    eval_ext(tw64, va, hdr(ARENA), MARKER, BANDS, SINK, write, map, true, &m)
                };
                let pm = Some((MAP, MAPW));
                let clamped = |va: u64| if write { SINK + (va & 0xffff) } else { SCRATCH + (va & 0xffff) };
                // Bit set: the real address, no witness hit.
                for va in [fsr, first] {
                    let (got, calls) = ev(va, pm);
                    assert_eq!(got, HEAP + va, "tw64 {tw64} write {write} set va 0x{va:x}");
                    assert_eq!(calls.len(), 1);
                    assert_eq!(calls[0][0], 0, "no hit");
                }
                assert_eq!(ev(hi, pm).0, high(hi));
                // Bit clear inside the low band (runs 168-172's VAs): clamped, witnessed with the page-clear flag.
                for va in [wild, 0x1_de1f_3000, 0x2_53c0_e000] {
                    let (got, calls) = ev(va, pm);
                    assert_eq!(got, clamped(va), "tw64 {tw64} write {write} clear va 0x{va:x}");
                    assert_eq!(calls, vec![[1, va, witness_site(0, 0, write) as u64, 1]]);
                    // No map (address 0): the band rule, nothing witnessed.
                    let (got0, calls0) = ev(va, None);
                    assert_eq!(got0, HEAP + va, "no map va 0x{va:x}");
                    assert_eq!(calls0[0][0], 0);
                    // A map whose address is 0 but whose counts are published: still the band rule.
                    assert_eq!(ev(va, Some((0, MAPW))).0, HEAP + va);
                }
                // Outside the band's map (count too small to reach the page): the band rule.
                let small = Some((MAP, [0x3d00, 0x100, MAPW[2], MAPW[3]]));
                assert_eq!(ev(wild, small).0, HEAP + wild);
                // Outside both bands: clamped as before, witnessed without the page-clear flag.
                let (got, calls) = ev(0x4_2567_5000, pm);
                assert_eq!(got, clamped(0x4_2567_5000));
                assert_eq!(calls, vec![[1, 0x4_2567_5000, witness_site(0, 0, write) as u64, 0]]);
                // Arena and window: unchanged, not witnessed.
                for va in [0x10000u64, 0x1234_5678] {
                    let (got, calls) = ev(va, pm);
                    assert_eq!(got, HEAP + va);
                    assert_eq!(calls[0][0], 0);
                }
                let (got, calls) = ev(BASE + 5 * 0x10000 + 0x44, pm);
                assert_eq!(got, 0x1234_0044);
                assert_eq!(calls[0][0], 0, "a window VA is not a clamp");
            }
            // A module without the page map (an old one) ignores a published map: the band rule.
            assert_eq!(eval_ext(tw64, wild, hdr(ARENA), MARKER, BANDS, 0, false, Some((MAP, MAPW)), false, &m).0,
                HEAP + wild);
        }
    }

    #[test]
    fn witness_ids_and_sites() {
        assert_eq!(witness_module_id("lib_ms_11105"), witness_module_id("libgfx/lib_ms_11105"));
        assert_eq!(witness_module_id("a"), 0xe40c_292c);
        assert_ne!(witness_module_id("lib_ms_11105"), witness_module_id("lib_ms_11826"));
        assert_eq!(witness_site(0x1a4, 8, false), 0x1a4 | 8 << 22);
        assert_eq!(witness_site(0x7fff_ffff, 0x7f, true), 0x3f_ffff | 0x7f << 22 | 1 << 31);
    }

    #[test]
    fn window_prologue_reads_the_va_bands_and_the_sink() {
        let mut g = Gen::new("cs", false, false);
        let lines = crate::assemble::title_window_entry(&mut g).join("\n");
        assert!(lines.contains(&format!("%tw_boff = OpUConvert %ulong %c{:x}", 0xffc8)), "{lines}");
        for k in 0..6 {
            assert!(lines.contains(&format!("%tw_b{k} = OpLoad %uint %tw_bp{k}")), "{lines}");
        }
        assert!(lines.contains("%tw_span = OpSelect %ulong %tw_none %cl0 %tw_span_b"), "{lines}");
    }

    #[test]
    fn window_prologue_reads_the_outside_arena_start() {
        let mut g = Gen::new("cs", false, false);
        let lines = crate::assemble::title_window_entry(&mut g).join("\n");
        assert!(lines.contains("%tw_d7 = OpLoad %uint %tw_p7"), "{lines}");
        assert!(lines.contains("%tw_span = OpSelect %ulong %tw_none"), "{lines}");
    }

    #[test]
    fn host_addr_no_window_never_reads_the_table() {
        // No window (header zero): the prologue's limit is all ones, so nothing reads table address 0.
        let mut m = std::collections::HashMap::new();
        m.insert(HEAP, 0);
        m.insert(HEAP + 4, 0);
        for tw64 in [true, false] {
            let va = 0x5a_ffa3_a3a3u64;
            assert_eq!(eval_host_addr(tw64, va, [0, 0, 0, u64::MAX], &m), HEAP + va);
        }
    }

    #[test]
    fn host_addr_zero_page0_entry_keeps_heap_form() {
        // PROJECTL6_WINDOW_SCRATCH=0: page 0's entry is zero, so the old heap form is kept (no new address).
        let mut m = window();
        m.insert(TABLE, 0);
        m.insert(TABLE + 4, 0);
        for tw64 in [true, false] {
            assert_eq!(eval_host_addr(tw64, 0x4068_a000, hdr(ARENA), &m), HEAP + 0x4068_a000);
        }
    }

    #[test]
    fn window_prologue_reads_the_arena_limit() {
        let mut g = Gen::new("cs", false, false);
        let lines = crate::assemble::title_window_entry(&mut g).join("\n");
        assert!(lines.contains("%tw_d6 = OpLoad %uint %tw_p6"), "{lines}");
        assert!(lines.contains("%tw_limit = OpSelect %ulong %tw_none"), "{lines}");
    }
}
