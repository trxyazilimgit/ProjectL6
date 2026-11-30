//! PL6 (Q3) RC_ADDR_RUNS=1: design (B) of the Q3 notes, "base check once per buffer": a per-invocation cache of
//! address ranges in front of `host_addr` (gen/memory.rs) for every stage. Unset or 0: off, no module changes.
//!
//! RC_ADDR_CACHE (`addr_cache`) keeps, per base SGPR, one 64 KiB page whose translation is VA + delta. This keeps
//! RUNS: whole ranges of the title window whose pages share one table entry (one import of the title's memory),
//! published by the runtime, so one translation serves every access to a buffer, across pages.
//!
//! The ranges. The window table entry of page p is the delta of that page: an access inside the window whose entry
//! e is not zero translates to VA + e (`addr_cache` docs). The runtime publishes, next to the table, run_end[p]: the
//! first page after p whose entry differs from p's (`Q3_addr_runs_runtime.patch`). So every VA in
//! [page_start(VA), tw_base + run_end[p] * 64 KiB) translates to VA + e, and none of them is clamped (they are in the
//! window and e != 0: the full path takes the window entry there).
//!
//! The table at heap + RUNS_HEADER (u64 device address; 0 = none, then only page claims are made): u32 words
//!   [0] generation (a seqlock: odd while the runtime rewrites entries / run ends)   [1] pages   [2..3] 0
//!   [4 + p] run_end[p], an exclusive page index (0 = no run: the page is not imported)
//! A claim from the table is made only when the generation read before and after the entry and the run end is the
//! same even value (atomic loads with acquire semantics), and when the entry equals the delta the full path has
//! just produced for this access, so the claim's delta is the one this access used.
//!
//! The cache. CLAIMS entries of (lo, length, delta), shared by every access of the invocation (no per-site slot,
//! so the outliner still sees equal ranges: every stage). An access in an entry's range is VA + its delta; on a miss
//! the full path runs (clamp, page map, witness) and, when the access was not clamped and the boundaries are 64 KiB
//! aligned (the `addr_cache` check), its claim replaces the entries round-robin: the run when the table gives one,
//! else the access's page (exact by the `addr_cache` argument). A clamped access is never claimed, so the witness
//! and the write sink see all of them, and inside a claim reads and writes translate alike.
//!
//! Assumption, as for RC_ADDR_CACHE: the claims live for one invocation; the runtime changes entries between and
//! during submissions, and the seqlock keeps a claim from mixing two versions of the table.
use super::Gen;

/// Heap offset of the run table's device address (u64): below the loop probe's (0xFFA0).
pub const RUNS_HEADER: u32 = 0xFF98;
/// Cache entries per invocation.
pub const CLAIMS: usize = 4;

/// `RC_ADDR_RUNS=1`.
pub fn enabled() -> bool {
    switch(pl6_env::var("RC_ADDR_RUNS").ok().as_deref())
}

fn switch(v: Option<&str>) -> bool {
    matches!(v.map(str::trim), Some("1"))
}

/// The cache's translation state.
#[derive(Clone, Debug, Default)]
pub struct State {
    /// The switch applies to this program.
    pub on: bool,
    /// An access went through the cache: the module declares its variables.
    pub used: bool,
    /// Accesses through the cache.
    pub sites: u32,
}

/// The names of the cache's `Function` variables: per claim lo, length, delta; then the round-robin index.
fn vars() -> Vec<String> {
    let mut v: Vec<String> = (0..CLAIMS)
        .flat_map(|j| [format!("%arl{j}"), format!("%arn{j}"), format!("%ard{j}")])
        .collect();
    v.push("%arx".into());
    v
}

impl Gen {
    /// Whether the access being translated goes through the run cache: the switch, and helpers (`compact`) whose
    /// branches stay out of the caller's blocks; not the RC_MEM_HELPERS outliner (it wants `host_addr` inline).
    pub(crate) fn addr_runs_on(&self) -> bool {
        self.addr_runs.on && self.compact && !self.mem_leaf()
    }

    /// The cached translation of `xbox_va`: `%h_host_addr_runs[_w]`, taking the cache variables.
    pub(crate) fn addr_runs_lookup(&mut self, xbox_va: &str, write: bool, guard: Option<&str>) -> String {
        self.addr_runs.used = true;
        self.addr_runs.sites += 1;
        self.uses_heap = true;
        self.uses_psb = true;
        for v in [16u64, 0xffff, 0, u64::MAX] {
            self.cl(v);
        }
        for v in [0u32, 1, 2, 3, 4, 0x42, RUNS_HEADER] {
            self.cu(v);
        }
        let (tw, types, pm, wit) = self.host_addr_args(write, guard);
        let n = tw.len();
        let mut p = vec!["%ulong"];
        p.extend_from_slice(&types);
        let mut args = vec![xbox_va];
        args.extend(tw.iter().map(String::as_str));
        let name = if write { "host_addr_runs_w" } else { "host_addr_runs" };
        let r = self.helper_call(name, "%ulong", &p, &args, |g, p| g.addr_runs_body(p, n, write, pm, wit));
        self.host_addr_done();
        r
    }

    /// The helper's body. `p`: VA and the `n` arguments of `host_addr_inline`; the cache is `Private` (`vars`).
    fn addr_runs_body(&mut self, p: &[String], n: usize, write: bool, pm: bool, wit: bool) -> String {
        let va = p[0].clone();
        let tw: Vec<String> = p[1..=n].to_vec();
        let cv = vars();
        let (cffff, z) = (self.cl(0xffff), self.cl(0));
        let t = self.tmp();
        let (lh, lm, le) = (format!("{t}_ar_hit"), format!("{t}_ar_miss"), format!("{t}_ar_end"));
        // Hit: the first claim whose range holds VA (claims never overlap in delta: equal deltas, any order).
        let mut any = "%false".to_string();
        let mut delta = z.clone();
        for j in (0..CLAIMS).rev() {
            let [lo, len, d, rel, inr, a, ds] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{lo} = OpLoad %ulong {}", cv[3 * j]));
            self.emit(format!("{len} = OpLoad %ulong {}", cv[3 * j + 1]));
            self.emit(format!("{d} = OpLoad %ulong {}", cv[3 * j + 2]));
            self.emit(format!("{rel} = OpISub %ulong {va} {lo}"));
            self.emit(format!("{inr} = OpULessThan %bool {rel} {len}"));
            self.emit(format!("{a} = OpLogicalOr %bool {any} {inr}"));
            self.emit(format!("{ds} = OpSelect %ulong {inr} {d} {delta}"));
            any = a;
            delta = ds;
        }
        let rh = self.tmp();
        self.emit(format!("OpSelectionMerge {le} None"));
        self.emit(format!("OpBranchConditional {any} {lh} {lm}"));
        self.emit(format!("{lh} = OpLabel"));
        self.emit(format!("{rh} = OpIAdd %ulong {va} {delta}"));
        self.emit(format!("OpBranch {le}"));
        self.emit(format!("{lm} = OpLabel"));
        self.addr_cache.want_red = true;
        let refs: Vec<&str> = tw.iter().map(String::as_str).collect();
        let r = self.host_addr_inline(&va, &refs, write, pm, wit);
        self.addr_cache.want_red = false;
        let red = self.addr_cache.red_id.take().expect("host_addr_inline notes the clamped flag");
        let [nred, acc0, low, okz, keep, dl, pstart] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{nred} = OpLogicalNot %bool {red}"));
        // ok: the boundaries are 64 KiB aligned (`addr_cache`). tw: base, size, table, heap base, limit, span, bands.
        let mut acc = tw[0].clone();
        for v in [&tw[1], &tw[4], &tw[5], &tw[6], &tw[7], &tw[8], &tw[9]] {
            let o = self.tmp();
            self.emit(format!("{o} = OpBitwiseOr %ulong {acc} {v}"));
            acc = o;
        }
        self.emit(format!("{acc0} = OpCopyObject %ulong {acc}"));
        self.emit(format!("{low} = OpBitwiseAnd %ulong {acc0} {cffff}"));
        self.emit(format!("{okz} = OpIEqual %bool {low} {z}"));
        self.emit(format!("{keep} = OpLogicalAnd %bool {nred} {okz}"));
        self.emit(format!("{dl} = OpISub %ulong {r} {va}"));
        let mask = self.tmp();
        self.emit(format!("{mask} = OpNot %ulong {cffff}"));
        self.emit(format!("{pstart} = OpBitwiseAnd %ulong {va} {mask}"));
        // The run of the access's page, from the runtime's table (module docs).
        let (tw_base, tw_size, tw_table, heap_base) = (&tw[0], &tw[1], &tw[2], &tw[3]);
        let run_len = self.addr_runs_claim(&va, &pstart, &dl, tw_base, tw_size, tw_table, heap_base);
        // The claim: the run, else the page (length 64 KiB); none when the access was clamped or not aligned.
        let [plen, len0, len, k] = std::array::from_fn(|_| self.tmp());
        let c64k = self.cl(0x1_0000);
        self.emit(format!("{plen} = OpCopyObject %ulong {c64k}"));
        let has_run = self.addr_runs_has_run();
        self.emit(format!("{len0} = OpSelect %ulong {has_run} {run_len} {plen}"));
        self.emit(format!("{len} = OpSelect %ulong {keep} {len0} {z}"));
        // Round-robin slot k: lo / length / delta written through selects (no dynamic variable index).
        self.emit(format!("{k} = OpLoad %ulong {}", cv[3 * CLAIMS]));
        for j in 0..CLAIMS {
            let cj = self.cl(j as u64);
            let [is, ol, on, od, sl, sn, sd, take] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{is} = OpIEqual %bool {k} {cj}"));
            self.emit(format!("{take} = OpLogicalAnd %bool {is} {keep}"));
            self.emit(format!("{ol} = OpLoad %ulong {}", cv[3 * j]));
            self.emit(format!("{on} = OpLoad %ulong {}", cv[3 * j + 1]));
            self.emit(format!("{od} = OpLoad %ulong {}", cv[3 * j + 2]));
            self.emit(format!("{sl} = OpSelect %ulong {take} {pstart} {ol}"));
            self.emit(format!("{sn} = OpSelect %ulong {take} {len} {on}"));
            self.emit(format!("{sd} = OpSelect %ulong {take} {dl} {od}"));
            self.emit(format!("OpStore {} {sl}", cv[3 * j]));
            self.emit(format!("OpStore {} {sn}", cv[3 * j + 1]));
            self.emit(format!("OpStore {} {sd}", cv[3 * j + 2]));
        }
        let (cmask, one) = (self.cl(CLAIMS as u64 - 1), self.cl(1));
        let [k1, k2, k3] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{k1} = OpIAdd %ulong {k} {one}"));
        self.emit(format!("{k2} = OpBitwiseAnd %ulong {k1} {cmask}"));
        self.emit(format!("{k3} = OpSelect %ulong {keep} {k2} {k}"));
        self.emit(format!("OpStore {} {k3}", cv[3 * CLAIMS]));
        let last = self.last_label(&lm);
        self.emit(format!("OpBranch {le}"));
        self.emit(format!("{le} = OpLabel"));
        let res = self.tmp();
        self.emit(format!("{res} = OpPhi %ulong {rh} {lh} {r} {last}"));
        res
    }

    /// The id of "the table gave a run" from the last `addr_runs_claim`.
    fn addr_runs_has_run(&mut self) -> String {
        self.addr_runs_run_ok.take().expect("addr_runs_claim ran")
    }

    /// The run length from VA's page start, from the run table under its seqlock (module docs), and sets
    /// `addr_runs_run_ok` (a run was read consistently and its entry is the access's delta `dl`). Straight-line:
    /// the table address is 0 -> heap base is read instead (a valid address) and the flag is false.
    #[allow(clippy::too_many_arguments)]
    fn addr_runs_claim(
        &mut self,
        va: &str,
        pstart: &str,
        dl: &str,
        tw_base: &str,
        tw_size: &str,
        tw_table: &str,
        heap_base: &str,
    ) -> String {
        let (c16, z, c3l) = (self.cl(16), self.cl(0), self.cl(3));
        let (u0, u1, u4, sem, hdr) = (self.cu(0), self.cu(1), self.cu(4), self.cu(0x42), self.cu(RUNS_HEADER));
        let [hoff, ha, hp, h0p, h0, h1p, h1, h0l, h1l, h1s, tab, on, d, inside, pg] =
            std::array::from_fn(|_| self.tmp());
        self.emit(format!("{hoff} = OpUConvert %ulong {hdr}"));
        self.emit(format!("{ha} = OpIAdd %ulong {heap_base} {hoff}"));
        self.emit(format!("{hp} = OpConvertUToPtr %_ptr_PSB_arr {ha}"));
        self.emit(format!("{h0p} = OpAccessChain %_ptr_PSB_uint {hp} {u0}"));
        self.emit(format!("{h0} = OpLoad %uint {h0p} Aligned 4"));
        self.emit(format!("{h1p} = OpAccessChain %_ptr_PSB_uint {hp} {u1}"));
        self.emit(format!("{h1} = OpLoad %uint {h1p} Aligned 4"));
        self.emit(format!("{h0l} = OpUConvert %ulong {h0}"));
        self.emit(format!("{h1l} = OpUConvert %ulong {h1}"));
        self.emit(format!("{h1s} = OpShiftLeftLogical %ulong {h1l} %c64_32"));
        self.emit(format!("{tab} = OpBitwiseOr %ulong {h1s} {h0l}"));
        self.emit(format!("{on} = OpINotEqual %bool {tab} {z}"));
        self.emit(format!("{d} = OpISub %ulong {va} {tw_base}"));
        self.emit(format!("{inside} = OpULessThan %bool {d} {tw_size}"));
        self.emit(format!("{pg} = OpShiftRightLogical %ulong {d} {c16}"));
        // Read only when the table exists and VA is in the window: else page 0 of heap base (valid, ignored).
        let [look, base, pgs, words] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{look} = OpLogicalAnd %bool {on} {inside}"));
        self.emit(format!("{base} = OpSelect %ulong {look} {tab} {heap_base}"));
        self.emit(format!("{pgs} = OpSelect %ulong {look} {pg} {z}"));
        self.emit(format!("{words} = OpConvertUToPtr %_ptr_PSB_arr {base}"));
        // Seqlock: generation, then the entry and the run end, then the generation again.
        let [g1, e64p, ent, ri, rip, rend, g2, same, even0, even, c] = std::array::from_fn(|_| self.tmp());
        let gp = self.tmp();
        self.emit(format!("{gp} = OpAccessChain %_ptr_PSB_uint {words} {u0}"));
        self.emit(format!("{g1} = OpAtomicLoad %uint {gp} {u1} {sem}"));
        let (eoff, eat) = (self.tmp(), self.tmp());
        let tsel = self.tmp();
        self.emit(format!("{tsel} = OpSelect %ulong {look} {tw_table} {heap_base}"));
        self.emit(format!("{eoff} = OpShiftLeftLogical %ulong {pgs} {c3l}"));
        self.emit(format!("{eat} = OpIAdd %ulong {tsel} {eoff}"));
        self.emit(format!("{e64p} = OpConvertUToPtr %_ptr_PSB_ulong {eat}"));
        self.uses_psb_ulong = true;
        self.emit(format!("{ent} = OpLoad %ulong {e64p} Aligned 8"));
        let pg32 = self.tmp();
        self.emit(format!("{pg32} = OpUConvert %uint {pgs}"));
        self.emit(format!("{ri} = OpIAdd %uint {pg32} {u4}"));
        self.emit(format!("{rip} = OpAccessChain %_ptr_PSB_uint {words} {ri}"));
        self.emit(format!("{rend} = OpLoad %uint {rip} Aligned 4"));
        self.emit(format!("{g2} = OpAtomicLoad %uint {gp} {u1} {sem}"));
        self.emit(format!("{same} = OpIEqual %bool {g1} {g2}"));
        self.emit(format!("{even0} = OpBitwiseAnd %uint {g1} {u1}"));
        self.emit(format!("{even} = OpIEqual %bool {even0} {u0}"));
        self.emit(format!("{c} = OpLogicalAnd %bool {same} {even}"));
        // The run: [page start, tw_base + run_end << 16), when run_end lies past the page and the entry is the delta.
        let [re64, resh, hi, pnext, past, eq, nz, o1, o2, o3, o4, len] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{re64} = OpUConvert %ulong {rend}"));
        self.emit(format!("{resh} = OpShiftLeftLogical %ulong {re64} {c16}"));
        self.emit(format!("{hi} = OpIAdd %ulong {tw_base} {resh}"));
        self.emit(format!("{pnext} = OpISub %ulong {hi} {pstart}"));
        let c64k = self.cl(0x1_0000);
        self.emit(format!("{past} = OpUGreaterThanEqual %bool {pnext} {c64k}"));
        self.emit(format!("{eq} = OpIEqual %bool {ent} {dl}"));
        self.emit(format!("{nz} = OpINotEqual %bool {ent} {z}"));
        self.emit(format!("{o1} = OpLogicalAnd %bool {look} {c}"));
        self.emit(format!("{o2} = OpLogicalAnd %bool {o1} {past}"));
        self.emit(format!("{o3} = OpLogicalAnd %bool {o2} {eq}"));
        self.emit(format!("{o4} = OpLogicalAnd %bool {o3} {nz}"));
        // A run end past the window (a corrupt table) is no run.
        let [wend, inw, ok] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{wend} = OpIAdd %ulong {tw_base} {tw_size}"));
        self.emit(format!("{inw} = OpULessThanEqual %bool {hi} {wend}"));
        self.emit(format!("{ok} = OpLogicalAnd %bool {o4} {inw}"));
        self.emit(format!("{len} = OpCopyObject %ulong {pnext}"));
        self.addr_runs_run_ok = Some(ok);
        len
    }

    /// The label of the block the next line goes into, `first` when the body has none since.
    fn last_label(&self, first: &str) -> String {
        self.body
            .iter()
            .rev()
            .map(|l| l.trim())
            .find(|l| l.ends_with("= OpLabel"))
            .and_then(|l| l.split(" = ").next())
            .unwrap_or(first)
            .to_string()
    }

    /// The cache's `Private` variables (`vars`, one set per invocation, visible to the helper and to outlined
    /// functions): lengths 0, so nothing hits before a claim. With RC_ADDR_RUNS_STATS=1 the coverage is printed.
    pub fn addr_runs_globals(&mut self, types: &mut Vec<String>, gvars: &mut Vec<String>) {
        if !self.addr_runs.used {
            return;
        }
        if pl6_env::var("RC_ADDR_RUNS_STATS").is_ok_and(|v| v.trim() == "1") {
            eprintln!("addr_runs: {} accesses through the run cache", self.addr_runs.sites);
        }
        let z = self.cl(0);
        types.push("%_ptr_Private_ulong = OpTypePointer Private %ulong".into());
        for v in vars() {
            gvars.push(format!("{v} = OpVariable %_ptr_Private_ulong Private {z}"));
        }
    }

    /// The cache's variables for the entry point's interface.
    pub fn addr_runs_iface(&self) -> Vec<String> {
        if self.addr_runs.used {
            vars()
        } else {
            Vec::new()
        }
    }
}

/// A model of the runtime's run ends (`Q3_addr_runs_runtime.patch`, `runs_repair_locked`, same constants): end[p]
/// is a page past p such that every page in [p, end) has p's entry (0 where the entry is 0); never more than CAP
/// pages; not decreasing along a run. `set` writes one entry and repairs: page p from p + 1, then back: pages of
/// the same entry follow (at most EXTEND of them), pages of another entry whose run reached past p stop at p.
#[cfg(test)]
pub(crate) struct Runs {
    pub entries: Vec<u64>,
    pub ends: Vec<u32>,
}

#[cfg(test)]
impl Runs {
    pub const CAP: usize = 4096;
    pub const EXTEND: usize = 256;
    pub fn new(entries: Vec<u64>) -> Self {
        let n = entries.len();
        let mut r = Self { entries, ends: vec![0; n] };
        for p in (0..n).rev() {
            r.ends[p] = r.end_of(p);
        }
        r
    }
    fn end_of(&self, i: usize) -> u32 {
        let e = self.entries[i];
        if e == 0 {
            0
        } else if i + 1 < self.entries.len() && self.entries[i + 1] == e {
            (self.ends[i + 1] as usize).min(i + Self::CAP) as u32
        } else {
            (i + 1) as u32
        }
    }
    pub fn set(&mut self, i: usize, e: u64) {
        self.entries[i] = e;
        self.ends[i] = self.end_of(i);
        let mut extended = 0;
        for k in (0..i).rev() {
            if e != 0 && self.entries[k] == e {
                let v = self.end_of(k);
                extended += 1;
                if v == self.ends[k] || extended > Self::EXTEND {
                    break;
                }
                self.ends[k] = v;
            } else if self.ends[k] as usize > i {
                self.ends[k] = i as u32;
            } else {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The invariant the shader's claims rest on, and that runs are not cut short needlessly where they were
    /// published descending or from scratch.
    fn check(r: &Runs) {
        for p in 0..r.entries.len() {
            let e = r.entries[p];
            if e == 0 {
                assert_eq!(r.ends[p], 0, "page {p}");
                continue;
            }
            let end = r.ends[p] as usize;
            assert!(end > p && end <= r.entries.len() && end - p <= Runs::CAP, "page {p}: end {end}");
            assert!((p..end).all(|q| r.entries[q] == e), "the claim of page {p} holds one entry");
            if p + 1 < r.entries.len() && r.entries[p + 1] == e {
                assert!(r.ends[p] <= r.ends[p + 1], "not decreasing along the run at {p}");
            }
        }
    }

    #[test]
    fn run_ends_stay_exact() {
        let mut r = Runs::new(vec![0; 64]);
        check(&r);
        // An import over pages 8..40 published descending, a page remapped and back, a neighbour of the same
        // delta, a release, then scratch-style entries (one delta per page).
        for p in (8..40).rev() {
            r.set(p, 0x1000);
            check(&r);
        }
        assert_eq!(r.ends[8], 40);
        r.set(20, 0x2000);
        check(&r);
        assert_eq!((r.ends[8], r.ends[20], r.ends[21]), (20, 21, 40));
        r.set(20, 0x1000);
        check(&r);
        assert_eq!(r.ends[8], 40);
        for p in 40..48 {
            r.set(p, 0x1000);
            check(&r);
        }
        assert_eq!(r.ends[8], 48);
        for p in 8..48 {
            r.set(p, 0);
            check(&r);
        }
        for p in 0..64 {
            r.set(p, 0x9000 - p as u64 * 0x10000);
        }
        check(&r);
        assert!((0..64).all(|p| r.ends[p] as usize == p + 1));
    }

    #[test]
    fn long_and_random_runs() {
        // Ascending publish of a run longer than EXTEND and CAP: exact, capped, and every page claims at least
        // EXTEND pages (or to the run's end).
        let n = 6000;
        let mut r = Runs::new(vec![0; n]);
        for p in 0..5000 {
            r.set(p, 0x7000);
        }
        check(&r);
        assert!((0..5000).all(|p| r.ends[p] as usize >= (p + 1 + Runs::EXTEND).min(5000)));
        // Pseudo-random changes (a few entry values, so runs merge and split).
        let mut x: u64 = 0x2545_f491_4f6c_dd1d;
        for _ in 0..20000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let p = (x % 300) as usize + 4800;
            r.set(p, [0, 0x7000, 0x8000][(x >> 20) as usize % 3]);
        }
        check(&r);
    }

    #[test]
    fn switch_text() {
        for (v, on) in [(Some("1"), true), (Some(" 1"), true), (Some("0"), false), (None, false)] {
            assert_eq!(switch(v), on);
        }
    }
}
