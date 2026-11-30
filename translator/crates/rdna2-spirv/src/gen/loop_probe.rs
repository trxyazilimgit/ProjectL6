//! PL6 (Q3) RC_LOOP_PROBE=1|2: a diagnostic that counts how often each native loop's header runs and reports, at
//! each exit, the trip count into the runtime's loop-probe table. 1: outermost loops only; 2: every loop. Unset or
//! 0: off, no module changes. Compute: native, wave64-emulated or lane-local (not barrier rounds). Emulated, every
//! invocation (one lane of the wave) reports, as there are no subgroup operations: exits count per lane.
//! It changes no result: it reads nothing the program computes except its own counter, and writes only the table.
//!
//! What it answers: does a loop run to a cap (lib_cs_01903's march: 10000 steps) because an input is wrong?
//!
//! Counting. Loops are the natural loops of the block graph's back edges (the graph is reducible after
//! `structure::split_irreducible`). Every invocation keeps one counter per instrumented loop (a `Function`
//! variable): +1 at the start of the header block, and at the start of a block outside the loop that a loop block
//! branches to, a non-zero counter is reported and cleared. In this translation every invocation walks the same
//! block sequence (the branches go on wave-uniform SGPR/EXEC state), so the counter is the wave's trip count; the
//! report is made by one elected invocation per exit.
//!
//! The table (runtime side, not part of this crate): its device address is a u64 at heap + LOOP_PROBE_HEADER
//! (0xFFA0 lo / 0xFFA4 hi); 0 = none, nothing is written. u32 words:
//!   [0] slots S (a power of two, written by the runtime)   [1] reports that found no slot (atomic)   [2..3] 0
//!   slot j at 4 + 8 j: [0] key (claimed by compare-exchange from 0), [1] module id, [2] site word,
//!                      [3] max trips (atomic umax), [4] exits (atomic add), [5] total trips (atomic add, wraps),
//!                      [6] trips of the last exit (plain store), [7] 0
//!   key = (site * 0x9e3779b1) ^ module id, never 0 (| 1); slot = key & (S - 1), then up to 3 more in turn.
//!   Site word: the header's byte offset in the code (bits 0..21) | 1 << 29 (a loop, not a witness access).
//! The runtime reads and zeroes the slots each period and prints per (module, site) the max, the exits and the mean.
use std::collections::BTreeSet;

use super::Gen;

/// Heap offset of the table's device address (u64).
pub const LOOP_PROBE_HEADER: u32 = 0xFFA0;
/// Slots tried per report.
pub const PROBES: u32 = 4;
/// The site word's loop tag.
pub const SITE_LOOP: u32 = 1 << 29;

/// `RC_LOOP_PROBE`: 0 off (unset), 1 outermost loops, 2 every loop.
pub fn mode() -> u32 {
    match pl6_env::var("RC_LOOP_PROBE").ok().as_deref().map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// One natural loop: its header block, the blocks of its body (header included) and the blocks outside it that a
/// body block branches to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Loop {
    /// Header block.
    pub header: usize,
    /// Body blocks.
    pub body: BTreeSet<usize>,
    /// Exit targets (outside the body).
    pub exits: BTreeSet<usize>,
    /// No other loop's body holds this header.
    pub outermost: bool,
}

/// The natural loops of `succ` from block 0, by header (back edges found by an iterative DFS).
pub fn natural_loops(succ: &[Vec<usize>]) -> Vec<Loop> {
    let n = succ.len();
    if n == 0 {
        return Vec::new();
    }
    let mut pred = vec![Vec::new(); n];
    for (u, s) in succ.iter().enumerate() {
        for &v in s {
            if v < n {
                pred[v].push(u);
            }
        }
    }
    // DFS: 0 unseen, 1 on the stack, 2 done.
    let mut state = vec![0u8; n];
    let mut back: Vec<(usize, usize)> = Vec::new();
    let mut work = vec![(0usize, 0usize)];
    state[0] = 1;
    while let Some(&mut (v, ref mut i)) = work.last_mut() {
        if let Some(&w) = succ[v].get(*i) {
            *i += 1;
            if w >= n {
                continue;
            }
            match state[w] {
                0 => {
                    state[w] = 1;
                    work.push((w, 0));
                }
                1 => back.push((v, w)),
                _ => {}
            }
            continue;
        }
        state[v] = 2;
        work.pop();
    }
    let mut loops: Vec<Loop> = Vec::new();
    for (u, h) in back {
        let mut body = BTreeSet::from([h]);
        let mut stack = vec![u];
        while let Some(x) = stack.pop() {
            if body.insert(x) {
                stack.extend(pred[x].iter().copied());
            }
        }
        match loops.iter_mut().find(|l| l.header == h) {
            Some(l) => l.body.extend(body),
            None => loops.push(Loop { header: h, body, exits: BTreeSet::new(), outermost: true }),
        }
    }
    let bodies: Vec<(usize, BTreeSet<usize>)> = loops.iter().map(|l| (l.header, l.body.clone())).collect();
    for l in &mut loops {
        l.exits = l
            .body
            .iter()
            .flat_map(|&b| succ[b].iter().copied())
            .filter(|s| *s < n && !l.body.contains(s))
            .collect();
        l.outermost = !bodies.iter().any(|(h, b)| *h != l.header && b.contains(&l.header));
    }
    loops.sort_by_key(|l| l.header);
    loops
}

/// PL6 (Q3) RC_LOOP_CAPTURE: the register values of the invocations still in one loop after a given trip count, for
/// finding the input that keeps a loop running to its cap. `[<program>@]<header pc>:<trip>:<reg>,<reg>,...`, e.g.
/// `lib_cs_01903@0x860:10001:v24,v36,v33,s54`: in the program (base name; any program when left out) whose loop
/// with that header is probed (RC_LOOP_PROBE=1|2), every active invocation at the header's start on trip `trip`
/// (1 = the first entry; the header of a loop capped at N steps runs N + 1 times) writes one record with the
/// registers' values then and at its trip 1. At most CAPTURE_REGS registers (`v<n>` or `s<n>`).
///
/// Records go to the table's capture area (runtime side): table word [2] = its word offset A, 0 = none (the record
/// is not written; old runtimes leave the word 0). Area words: [A] records written (atomic, also past the end),
/// [A+1] capacity C, [A+2..A+3] 0, record r at A + 4 + CAPTURE_WORDS r: [0] module id, [1] site word, [2] trips,
/// [3] local id x | y << 8 | z << 16, [4] workgroup id x, [5] workgroup id y, [6] register count N, [7] 0,
/// [8..20) register ids (u16 each, two per word, low first: index | 0x100 for an SGPR), [20..44) value at trip 1,
/// [44..68) value at `trip`. The runtime prints the records and zeroes the count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capture {
    /// Program base name the capture applies to (None: any).
    pub program: Option<String>,
    /// Header pc.
    pub pc: u32,
    /// Trip number at which the record is written.
    pub trip: u32,
    /// Registers: (is SGPR, index).
    pub regs: Vec<(bool, u32)>,
}

/// Registers per capture record.
pub const CAPTURE_REGS: usize = 24;
/// Words per capture record.
pub const CAPTURE_WORDS: u32 = 8 + 12 + 2 * CAPTURE_REGS as u32;

impl Capture {
    /// Parses the RC_LOOP_CAPTURE text (`Capture` docs); None when malformed.
    pub fn parse(text: &str) -> Option<Self> {
        let text = text.trim();
        let (program, rest) = match text.split_once('@') {
            Some((p, r)) => (Some(p.trim().rsplit(['/', '\\']).next()?.to_string()), r),
            None => (None, text),
        };
        let mut it = rest.splitn(3, ':');
        let num = |s: &str| {
            let s = s.trim();
            s.strip_prefix("0x").map_or_else(|| s.parse().ok(), |h| u32::from_str_radix(h, 16).ok())
        };
        let pc = num(it.next()?)?;
        let trip = num(it.next()?)?;
        let regs: Option<Vec<(bool, u32)>> = it
            .next()?
            .split(',')
            .map(|r| {
                let r = r.trim();
                let (s, n) = (r.starts_with('s'), r.get(1..)?.parse().ok()?);
                (r.starts_with('s') || r.starts_with('v')).then_some((s, n))
            })
            .collect();
        let regs = regs?;
        (trip > 0 && !regs.is_empty() && regs.len() <= CAPTURE_REGS).then_some(Self { program, pc, trip, regs })
    }

    /// The register id word pair entry (`Capture` docs).
    pub fn reg_id(&(sgpr, n): &(bool, u32)) -> u32 {
        (n & 0xff) | if sgpr { 0x100 } else { 0 }
    }
}

/// RC_LOOP_CAPTURE for the program of module id `module` (`memory::witness_module_id`; None: unset, malformed
/// or another program).
pub fn capture_for(module: u32) -> Option<Capture> {
    let c = Capture::parse(&pl6_env::var("RC_LOOP_CAPTURE").ok()?)?;
    let ours = c.program.as_deref().is_none_or(|p| super::memory::witness_module_id(p) == module);
    ours.then_some(c)
}

/// PL6 (Q3) RC_LOOP_PROBE_HEAD: header reports for loops that may never exit. `[<program>@]<pc>[,<pc>...]`, several
/// groups separated by ';' (e.g. `lib_cs_02016@0x13e8,0x5cbc`; no program: any). At a listed probed header every
/// invocation reports its running trip count when it reaches trip 2, 4, 8, 16, ... (powers of two), into the
/// loop-probe table at the site of `pc + HEAD_SITE`: the runtime prints it as a loop at `#pc 0x2<pc>` whose "exits"
/// are those reports and whose max is the highest trip count reached. A lane stuck in the loop shows a growing max;
/// a loop never entered twice shows no line. Off (unset): no module change.
pub fn parse_heads(text: &str, ours: impl Fn(&str) -> bool) -> BTreeSet<u32> {
    let mut out = BTreeSet::new();
    for group in text.split(';') {
        let (prog, pcs) = match group.split_once('@') {
            Some((p, r)) => (Some(p.trim().rsplit(['/', '\\']).next().unwrap_or_default()), r),
            None => (None, group),
        };
        if prog.is_some_and(|p| !ours(p)) {
            continue;
        }
        for pc in pcs.split(',') {
            let s = pc.trim();
            let v = s.strip_prefix("0x").map_or_else(|| s.parse().ok(), |h| u32::from_str_radix(h, 16).ok());
            if let Some(v) = v {
                out.insert(v);
            }
        }
    }
    out
}

/// The site offset of a header report (`parse_heads`).
pub const HEAD_SITE: u32 = 0x20_0000;

/// RC_LOOP_PROBE_HEAD for the program of module id `module` (`memory::witness_module_id`).
pub fn heads_for(module: u32) -> BTreeSet<u32> {
    let ours = |p: &str| super::memory::witness_module_id(p) == module;
    pl6_env::var("RC_LOOP_PROBE_HEAD").map_or_else(|_| BTreeSet::new(), |t| parse_heads(&t, ours))
}

/// The probe plan: loops to count (mode 1: outermost, 2: all) with the header's code offset.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    /// (loop, header pc).
    pub loops: Vec<(Loop, u32)>,
    /// RC_LOOP_CAPTURE: the index in `loops` of the captured loop, and the capture.
    pub capture: Option<(usize, Capture)>,
    /// RC_LOOP_PROBE_HEAD: the header pcs whose running trip count is reported at the header (`heads_for`).
    pub heads: BTreeSet<u32>,
}

impl Plan {
    /// The plan for `mode` over blocks whose first instruction offsets are `pcs`.
    pub fn new(mode: u32, succ: &[Vec<usize>], pcs: &[u32]) -> Option<Self> {
        if mode == 0 {
            return None;
        }
        let loops: Vec<(Loop, u32)> = natural_loops(succ)
            .into_iter()
            .filter(|l| mode == 2 || l.outermost)
            .map(|l| {
                let pc = pcs.get(l.header).copied().unwrap_or(0);
                (l, pc)
            })
            .collect();
        (!loops.is_empty()).then_some(Self { loops, capture: None, heads: BTreeSet::new() })
    }

    /// Attaches `c` to the probed loop whose header is at `c.pc` (none such: nothing, with a note).
    pub fn set_capture(&mut self, c: Option<Capture>) {
        let Some(c) = c else { return };
        match self.loops.iter().position(|(_, pc)| *pc == c.pc) {
            Some(k) => self.capture = Some((k, c)),
            None => eprintln!("RC_LOOP_CAPTURE: no probed loop header at pc {:#x}", c.pc),
        }
    }
}

/// The slot key of a report (`Plan` docs): never 0.
pub fn probe_key(module: u32, site: u32) -> u32 {
    (site.wrapping_mul(0x9e37_79b1) ^ module) | 1
}

/// The site word of a loop header at code offset `pc`.
pub fn probe_site(pc: u32) -> u32 {
    pc.min(0x3f_ffff) | SITE_LOOP
}

impl Gen {
    /// The probe counters (`Function` variables of `%main`).
    pub fn loop_probe_vars(&self, out: &mut Vec<String>) {
        let Some(p) = &self.loop_probe else { return };
        for k in 0..p.loops.len() {
            out.push(format!("%lpc{k} = OpVariable %_ptr_Function_uint Function %c0"));
        }
        if let Some((_, c)) = &p.capture {
            for i in 0..c.regs.len() {
                out.push(format!("%lpe{i} = OpVariable %_ptr_Function_uint Function %c0"));
            }
        }
    }

    /// At the start of block `n` (`translate_block_loop`): reports of the loops `n` exits, then the counts of the
    /// loops `n` heads.
    pub fn loop_probe_block(&mut self, n: usize) {
        let Some(p) = self.loop_probe.clone() else { return };
        for (k, (l, pc)) in p.loops.iter().enumerate() {
            if l.exits.contains(&n) {
                self.loop_probe_report(k, *pc);
            }
        }
        for (k, (l, pc)) in p.loops.iter().enumerate() {
            if l.header == n {
                let (v, w) = (self.tmp(), self.tmp());
                let c1 = self.cu(1);
                self.emit(format!("{v} = OpLoad %uint %lpc{k}"));
                self.emit(format!("{w} = OpIAdd %uint {v} {c1}"));
                self.emit(format!("OpStore %lpc{k} {w}"));
                if p.heads.contains(pc) {
                    // Trip 2, 4, 8, ...: w > 1 and w & (w - 1) == 0; every invocation reports.
                    let [wm, an, p2, gt, go] = std::array::from_fn(|_| self.tmp());
                    let c0 = self.cu(0);
                    self.emit(format!("{wm} = OpISub %uint {w} {c1}"));
                    self.emit(format!("{an} = OpBitwiseAnd %uint {w} {wm}"));
                    self.emit(format!("{p2} = OpIEqual %bool {an} {c0}"));
                    self.emit(format!("{gt} = OpUGreaterThan %bool {w} {c1}"));
                    self.emit(format!("{go} = OpLogicalAnd %bool {p2} {gt}"));
                    self.loop_probe_emit(&go, &w, pc.wrapping_add(HEAD_SITE));
                }
                if let Some((ck, c)) = &p.capture {
                    if *ck == k {
                        self.loop_capture(c, &w);
                    }
                }
            }
        }
    }

    /// RC_LOOP_CAPTURE at the captured header, after its count `w`: on trip 1 the registers are kept (`%lpe<i>`,
    /// by selects: no new blocks in the caller), on trip `c.trip` an active invocation writes its record
    /// (`%h_pl6_loop_capture`).
    fn loop_capture(&mut self, c: &Capture, w: &str) {
        let (c1, ct) = (self.cu(1), self.cu(c.trip));
        let (first, at) = (self.tmp(), self.tmp());
        self.emit(format!("{first} = OpIEqual %bool {w} {c1}"));
        self.emit(format!("{at} = OpIEqual %bool {w} {ct}"));
        let mut now = Vec::new();
        let mut entry = Vec::new();
        for (i, r) in c.regs.iter().enumerate() {
            let file = if r.0 { super::File::Sgpr } else { super::File::Vgpr };
            let v = self.load_reg(file, r.1);
            let (old, new) = (self.tmp(), self.tmp());
            self.emit(format!("{old} = OpLoad %uint %lpe{i}"));
            self.emit(format!("{new} = OpSelect %uint {first} {v} {old}"));
            self.emit(format!("OpStore %lpe{i} {new}"));
            now.push(v);
            entry.push(new);
        }
        let act = self.active_b();
        let go = self.tmp();
        self.emit(format!("{go} = OpLogicalAnd %bool {at} {act}"));
        // Local id x | y << 8 | z << 16 and the workgroup's x and y (plain uints: the helper types come before
        // the vector types in the module).
        let (lid, wid) = (self.tmp(), self.tmp());
        self.emit(format!("{lid} = OpLoad %v3uint %local_id"));
        self.emit(format!("{wid} = OpLoad %v3uint %wg_id"));
        let [lx0, ly0, lz0, ly8, lz16, lxy, lpk, wx, wy] = std::array::from_fn(|_| self.tmp());
        let (c8, c16) = (self.cu(8), self.cu(16));
        self.emit(format!("{lx0} = OpCompositeExtract %uint {lid} 0"));
        self.emit(format!("{ly0} = OpCompositeExtract %uint {lid} 1"));
        self.emit(format!("{lz0} = OpCompositeExtract %uint {lid} 2"));
        self.emit(format!("{ly8} = OpShiftLeftLogical %uint {ly0} {c8}"));
        self.emit(format!("{lz16} = OpShiftLeftLogical %uint {lz0} {c16}"));
        self.emit(format!("{lxy} = OpBitwiseOr %uint {lx0} {ly8}"));
        self.emit(format!("{lpk} = OpBitwiseOr %uint {lxy} {lz16}"));
        self.emit(format!("{wx} = OpCompositeExtract %uint {wid} 0"));
        self.emit(format!("{wy} = OpCompositeExtract %uint {wid} 1"));
        self.uses_heap = true;
        self.uses_psb = true;
        let n = c.regs.len();
        let mut ids = vec![0u32; CAPTURE_REGS / 2];
        for (i, r) in c.regs.iter().enumerate() {
            ids[i / 2] |= Capture::reg_id(r) << (16 * (i % 2));
        }
        let mut head = vec![self.cu(self.module_id), self.cu(probe_site(c.pc)), w.to_string()];
        head.extend([lpk, wx, wy]);
        let mut args: Vec<String> = vec![go.clone(), "%heap_base".into()];
        args.extend(head);
        for &id in &ids {
            args.push(self.cu(id));
        }
        args.extend(entry);
        args.extend(now);
        let mut params: Vec<&str> = vec!["%bool", "%ulong"];
        params.extend(std::iter::repeat_n("%uint", 6 + CAPTURE_REGS / 2 + 2 * n));
        let a: Vec<&str> = args.iter().map(String::as_str).collect();
        let _ = self.helper_call("pl6_loop_capture", "%bool", &params, &a, |g, p| g.loop_capture_body(p, n, None));
    }

    /// The capture helper's body (`Capture` docs): under `go` and a capture area, claim a record and fill it.
    /// `count`: the id of the record's register-count word (None: the constant `n`). Also the body of
    /// `value_capture` records (same layout).
    pub(crate) fn loop_capture_body(&mut self, p: &[String], n: usize, count: Option<&str>) -> String {
        let (go, hb) = (p[0].clone(), p[1].clone());
        let l: Vec<String> = (0..6).map(|i| format!("{}_lq{i}", self.tmp())).collect();
        let c = |g: &mut Gen, v: u32| g.cu(v);
        let (c0, c1, c2) = (c(self, 0), c(self, 1), c(self, 2));
        self.emit(format!("OpSelectionMerge {} None", l[1]));
        self.emit(format!("OpBranchConditional {go} {} {}", l[0], l[1]));
        self.emit(format!("{} = OpLabel", l[0]));
        let hdr = c(self, LOOP_PROBE_HEADER);
        let [roff, ra, rap, rp0, r0, rp1, r1, r0l, r1l, r1s, ring, on] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{roff} = OpUConvert %ulong {hdr}"));
        self.emit(format!("{ra} = OpIAdd %ulong {hb} {roff}"));
        self.emit(format!("{rap} = OpConvertUToPtr %_ptr_PSB_arr {ra}"));
        self.emit(format!("{rp0} = OpAccessChain %_ptr_PSB_uint {rap} {c0}"));
        self.emit(format!("{r0} = OpLoad %uint {rp0} Aligned 4"));
        self.emit(format!("{rp1} = OpAccessChain %_ptr_PSB_uint {rap} {c1}"));
        self.emit(format!("{r1} = OpLoad %uint {rp1} Aligned 4"));
        self.emit(format!("{r0l} = OpUConvert %ulong {r0}"));
        self.emit(format!("{r1l} = OpUConvert %ulong {r1}"));
        self.emit(format!("{r1s} = OpShiftLeftLogical %ulong {r1l} %c64_32"));
        self.emit(format!("{ring} = OpBitwiseOr %ulong {r1s} {r0l}"));
        let z64 = self.cl(0);
        self.emit(format!("{on} = OpINotEqual %bool {ring} {z64}"));
        self.emit(format!("OpSelectionMerge {} None", l[3]));
        self.emit(format!("OpBranchConditional {on} {} {}", l[2], l[3]));
        self.emit(format!("{} = OpLabel", l[2]));
        // The capture area's offset (table word 2), its count and capacity.
        let [rr, ap, area, has] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{rr} = OpConvertUToPtr %_ptr_PSB_arr {ring}"));
        self.emit(format!("{ap} = OpAccessChain %_ptr_PSB_uint {rr} {c2}"));
        self.emit(format!("{area} = OpLoad %uint {ap} Aligned 4"));
        self.emit(format!("{has} = OpINotEqual %bool {area} {c0}"));
        self.emit(format!("OpSelectionMerge {} None", l[5]));
        self.emit(format!("OpBranchConditional {has} {} {}", l[4], l[5]));
        self.emit(format!("{} = OpLabel", l[4]));
        let [cp, idx, capo, capp, cap, fits] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{cp} = OpAccessChain %_ptr_PSB_uint {rr} {area}"));
        self.emit(format!("{idx} = OpAtomicIAdd %uint {cp} {c1} {c0} {c1}"));
        self.emit(format!("{capo} = OpIAdd %uint {area} {c1}"));
        self.emit(format!("{capp} = OpAccessChain %_ptr_PSB_uint {rr} {capo}"));
        self.emit(format!("{cap} = OpLoad %uint {capp} Aligned 4"));
        self.emit(format!("{fits} = OpULessThan %bool {idx} {cap}"));
        let (lw, lx) = (format!("{}_lqw", self.tmp()), format!("{}_lqx", self.tmp()));
        self.emit(format!("OpSelectionMerge {lx} None"));
        self.emit(format!("OpBranchConditional {fits} {lw} {lx}"));
        self.emit(format!("{lw} = OpLabel"));
        let (cw, c4) = (c(self, CAPTURE_WORDS), c(self, 4));
        let [rm, rb0, rb] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{rm} = OpIMul %uint {idx} {cw}"));
        self.emit(format!("{rb0} = OpIAdd %uint {area} {c4}"));
        self.emit(format!("{rb} = OpIAdd %uint {rb0} {rm}"));
        // Word values: module, site, trips, local id packed, workgroup x, y, n, 0, ids, entry, now.
        let cn = count.map_or_else(|| c(self, n as u32), str::to_string);
        let mut words: Vec<String> = p[2..8].to_vec();
        words.extend([cn, c0.clone()]);
        words.extend(p[8..8 + CAPTURE_REGS / 2].iter().cloned());
        let (e0, n0) = (8 + CAPTURE_REGS / 2, 8 + CAPTURE_REGS / 2 + n);
        for (base, from) in [(8 + CAPTURE_REGS / 2, e0), (8 + CAPTURE_REGS / 2 + CAPTURE_REGS, n0)] {
            while words.len() < base {
                words.push(c0.clone());
            }
            words.extend(p[from..from + n].iter().cloned());
        }
        for (off, val) in words.iter().enumerate() {
            let (o, q) = (self.tmp(), self.tmp());
            let co = c(self, off as u32);
            self.emit(format!("{o} = OpIAdd %uint {rb} {co}"));
            self.emit(format!("{q} = OpAccessChain %_ptr_PSB_uint {rr} {o}"));
            self.emit(format!("OpStore {q} {val} Aligned 4"));
        }
        self.emit(format!("OpBranch {lx}"));
        self.emit(format!("{lx} = OpLabel"));
        for i in [5usize, 3, 1] {
            self.emit(format!("OpBranch {}", l[i]));
            self.emit(format!("{} = OpLabel", l[i]));
        }
        go
    }

    /// A non-zero counter `k` is cleared and reported by one elected invocation (`%h_pl6_loop_probe`).
    fn loop_probe_report(&mut self, k: usize, pc: u32) {
        let c0 = self.cu(0);
        let (v, nz, el, go) = (self.tmp(), self.tmp(), self.tmp(), self.tmp());
        self.emit(format!("{v} = OpLoad %uint %lpc{k}"));
        self.emit(format!("{nz} = OpINotEqual %bool {v} {c0}"));
        self.emit(format!("OpStore %lpc{k} {c0}"));
        // One elected invocation per subgroup; the wave64 emulation has no subgroup operations, so there every
        // invocation (one lane of the wave) reports: exits count per lane, max and mean hold.
        if self.x.on {
            self.emit(format!("{el} = OpCopyObject %bool %true"));
        } else {
            let c3 = self.cu(3);
            self.emit(format!("{el} = OpGroupNonUniformElect %bool {c3}"));
            self.uses_vote = true;
        }
        self.emit(format!("{go} = OpLogicalAnd %bool {nz} {el}"));
        self.loop_probe_emit(&go, &v, pc);
    }

    /// A report of `v` trips at the site of `pc` under `go` (`%h_pl6_loop_probe`).
    fn loop_probe_emit(&mut self, go: &str, v: &str, pc: u32) {
        let site = probe_site(pc);
        let key = probe_key(self.module_id, site);
        let (cs, ck) = (self.cu(site), self.cu(key));
        self.uses_heap = true;
        self.uses_psb = true;
        self.cu(1);
        self.cu(2);
        let mid = self.module_id;
        let _ = self.helper_call(
            "pl6_loop_probe",
            "%bool",
            &["%bool", "%uint", "%uint", "%uint", "%ulong"],
            &[go, v, &cs, &ck, "%heap_base"],
            |g, p| g.loop_probe_body(mid, p),
        );
    }

    /// The helper's body: under `go`, find the slot (claim it) and add the trip count.
    fn loop_probe_body(&mut self, module: u32, p: &[String]) -> String {
        let (go, trips, site, key, hb) = (&p[0], &p[1], &p[2], &p[3], &p[4]);
        let l: Vec<String> = (0..6).map(|i| format!("{}_lp{i}", self.tmp())).collect();
        let c = |g: &mut Gen, v: u32| g.cu(v);
        let (c0, c1, c3, c4) = (c(self, 0), c(self, 1), c(self, 3), c(self, 4));
        // if (go) { ring = *(u64*)(heap + 0xFFA0); if (ring) { ... } }
        self.emit(format!("OpSelectionMerge {} None", l[1]));
        self.emit(format!("OpBranchConditional {go} {} {}", l[0], l[1]));
        self.emit(format!("{} = OpLabel", l[0]));
        let hdr = c(self, LOOP_PROBE_HEADER);
        let [roff, ra, rap, rp0, r0, rp1, r1, r0l, r1l, r1s, ring, on, rr, sp, slots, mask] =
            std::array::from_fn(|_| self.tmp());
        self.emit(format!("{roff} = OpUConvert %ulong {hdr}"));
        self.emit(format!("{ra} = OpIAdd %ulong {hb} {roff}"));
        self.emit(format!("{rap} = OpConvertUToPtr %_ptr_PSB_arr {ra}"));
        self.emit(format!("{rp0} = OpAccessChain %_ptr_PSB_uint {rap} {c0}"));
        self.emit(format!("{r0} = OpLoad %uint {rp0} Aligned 4"));
        self.emit(format!("{rp1} = OpAccessChain %_ptr_PSB_uint {rap} {c1}"));
        self.emit(format!("{r1} = OpLoad %uint {rp1} Aligned 4"));
        self.emit(format!("{r0l} = OpUConvert %ulong {r0}"));
        self.emit(format!("{r1l} = OpUConvert %ulong {r1}"));
        self.emit(format!("{r1s} = OpShiftLeftLogical %ulong {r1l} %c64_32"));
        self.emit(format!("{ring} = OpBitwiseOr %ulong {r1s} {r0l}"));
        let z64 = self.cl(0);
        self.emit(format!("{on} = OpINotEqual %bool {ring} {z64}"));
        self.emit(format!("OpSelectionMerge {} None", l[3]));
        self.emit(format!("OpBranchConditional {on} {} {}", l[2], l[3]));
        self.emit(format!("{} = OpLabel", l[2]));
        self.emit(format!("{rr} = OpConvertUToPtr %_ptr_PSB_arr {ring}"));
        self.emit(format!("{sp} = OpAccessChain %_ptr_PSB_uint {rr} {c0}"));
        self.emit(format!("{slots} = OpLoad %uint {sp} Aligned 4"));
        self.emit(format!("{mask} = OpISub %uint {slots} {c1}"));
        // Up to PROBES slots, unrolled: the first that holds `key` or is claimed from 0 takes the report
        // (`%lp_done`, a variable of the helper).
        self.body.insert(0, "         %lp_done = OpVariable %_ptr_Function_bool Function %false".into());
        for t in 0..PROBES {
            let ct = c(self, t);
            let [sum, slot, sh, base, kp, old, mine, free, ok, d, nd] = std::array::from_fn(|_| self.tmp());
            let (lt, lm) = (format!("{}_lt{t}", self.tmp()), format!("{}_lm{t}", self.tmp()));
            let (la, lb) = (format!("{}_la{t}", self.tmp()), format!("{}_lb{t}", self.tmp()));
            self.emit(format!("{d} = OpLoad %bool %lp_done"));
            self.emit(format!("{nd} = OpLogicalNot %bool {d}"));
            self.emit(format!("OpSelectionMerge {lm} None"));
            self.emit(format!("OpBranchConditional {nd} {lt} {lm}"));
            self.emit(format!("{lt} = OpLabel"));
            self.emit(format!("{sum} = OpIAdd %uint {key} {ct}"));
            self.emit(format!("{slot} = OpBitwiseAnd %uint {sum} {mask}"));
            self.emit(format!("{sh} = OpShiftLeftLogical %uint {slot} {c3}"));
            self.emit(format!("{base} = OpIAdd %uint {sh} {c4}"));
            self.emit(format!("{kp} = OpAccessChain %_ptr_PSB_uint {rr} {base}"));
            self.emit(format!("{old} = OpAtomicCompareExchange %uint {kp} {c1} {c0} {c0} {key} {c0}"));
            self.emit(format!("{mine} = OpIEqual %bool {old} {key}"));
            self.emit(format!("{free} = OpIEqual %bool {old} {c0}"));
            self.emit(format!("{ok} = OpLogicalOr %bool {mine} {free}"));
            self.emit(format!("OpSelectionMerge {lb} None"));
            self.emit(format!("OpBranchConditional {ok} {la} {lb}"));
            self.emit(format!("{la} = OpLabel"));
            let mid = c(self, module);
            for (off, val) in [(1u32, mid), (2, site.clone()), (6, trips.clone())] {
                let (o, q) = (self.tmp(), self.tmp());
                let co = c(self, off);
                self.emit(format!("{o} = OpIAdd %uint {base} {co}"));
                self.emit(format!("{q} = OpAccessChain %_ptr_PSB_uint {rr} {o}"));
                self.emit(format!("OpStore {q} {val} Aligned 4"));
            }
            for (off, op, val) in
                [(3u32, "OpAtomicUMax", trips.clone()), (4, "OpAtomicIAdd", c1.clone()), (5, "OpAtomicIAdd", trips.clone())]
            {
                let (o, q, r) = (self.tmp(), self.tmp(), self.tmp());
                let co = c(self, off);
                self.emit(format!("{o} = OpIAdd %uint {base} {co}"));
                self.emit(format!("{q} = OpAccessChain %_ptr_PSB_uint {rr} {o}"));
                self.emit(format!("{r} = {op} %uint {q} {c1} {c0} {val}"));
            }
            self.emit("OpStore %lp_done %true");
            self.emit(format!("OpBranch {lb}"));
            self.emit(format!("{lb} = OpLabel"));
            self.emit(format!("OpBranch {lm}"));
            self.emit(format!("{lm} = OpLabel"));
        }
        // No slot: count it.
        let (d, miss, np) = (self.tmp(), self.tmp(), self.tmp());
        let (lx, ly) = (format!("{}_lx", self.tmp()), format!("{}_ly", self.tmp()));
        self.emit(format!("{d} = OpLoad %bool %lp_done"));
        self.emit(format!("{miss} = OpLogicalNot %bool {d}"));
        self.emit(format!("OpSelectionMerge {ly} None"));
        self.emit(format!("OpBranchConditional {miss} {lx} {ly}"));
        self.emit(format!("{lx} = OpLabel"));
        let q = self.tmp();
        self.emit(format!("{q} = OpAccessChain %_ptr_PSB_uint {rr} {c1}"));
        self.emit(format!("{np} = OpAtomicIAdd %uint {q} {c1} {c0} {c1}"));
        self.emit(format!("OpBranch {ly}"));
        self.emit(format!("{ly} = OpLabel"));
        self.emit(format!("OpBranch {}", l[3]));
        self.emit(format!("{} = OpLabel", l[3]));
        self.emit(format!("OpBranch {}", l[1]));
        self.emit(format!("{} = OpLabel", l[1]));
        go.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loops_of_a_nest() {
        // 0 -> 1 (outer header) -> 2 (inner header) -> 3 -> 2 | 4 -> 1 | 5 (exit).
        let succ = vec![vec![1], vec![2], vec![3], vec![2, 4], vec![1, 5], vec![]];
        let l = natural_loops(&succ);
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].header, 1);
        assert_eq!(l[0].body, BTreeSet::from([1, 2, 3, 4]));
        assert_eq!(l[0].exits, BTreeSet::from([5]));
        assert!(l[0].outermost);
        assert_eq!(l[1].header, 2);
        assert_eq!(l[1].body, BTreeSet::from([2, 3]));
        assert_eq!(l[1].exits, BTreeSet::from([4]));
        assert!(!l[1].outermost);
        let p = Plan::new(1, &succ, &[0, 0x10, 0x20, 0x30, 0x40, 0x50]).expect("plan");
        assert_eq!(p.loops.len(), 1);
        assert_eq!(p.loops[0].1, 0x10);
        assert_eq!(Plan::new(2, &succ, &[0; 6]).expect("plan").loops.len(), 2);
        assert!(Plan::new(0, &succ, &[0; 6]).is_none());
    }

    #[test]
    fn self_loop_and_none() {
        let succ = vec![vec![1], vec![1, 2], vec![]];
        let l = natural_loops(&succ);
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].body, BTreeSet::from([1]));
        assert_eq!(l[0].exits, BTreeSet::from([2]));
        assert!(natural_loops(&[vec![1], vec![]]).is_empty());
        assert!(Plan::new(1, &[vec![1], vec![]], &[0, 4]).is_none());
    }

    #[test]
    fn capture_text() {
        let c = Capture::parse("libgfx/lib_cs_01903@0x860:10001:v24, v36,s54").expect("parses");
        assert_eq!(c.program.as_deref(), Some("lib_cs_01903"));
        assert_eq!((c.pc, c.trip), (0x860, 10001));
        assert_eq!(c.regs, vec![(false, 24), (false, 36), (true, 54)]);
        assert_eq!(Capture::reg_id(&(true, 54)), 0x136);
        assert_eq!(Capture::parse("2160:5:v1").expect("decimal").pc, 2160);
        assert!(Capture::parse("0x860:0:v1").is_none());
        assert!(Capture::parse("0x860:5:").is_none());
        assert!(Capture::parse("0x860:5:x3").is_none());
        let many = (0..25).map(|i| format!("v{i}")).collect::<Vec<_>>().join(",");
        assert!(Capture::parse(&format!("0x860:5:{many}")).is_none());
        assert_eq!(CAPTURE_WORDS, 68);
    }

    #[test]
    fn head_text() {
        let is = |n: &'static str| move |p: &str| p == n;
        let t = "lib/lib_cs_02016@0x13e8, 0x5cbc;lib_cs_00001@0x10;0x20";
        assert_eq!(parse_heads(t, is("lib_cs_02016")), BTreeSet::from([0x13e8, 0x5cbc, 0x20]));
        assert_eq!(parse_heads(t, is("lib_cs_00001")), BTreeSet::from([0x10, 0x20]));
        assert_eq!(parse_heads("x@1;bad", is("y")), BTreeSet::new());
        assert_eq!(probe_site(0x5cbc + HEAD_SITE) & 0x3f_ffff, 0x205cbc);
    }

    #[test]
    fn keys_and_sites() {
        assert_eq!(probe_site(0x1234), 0x1234 | SITE_LOOP);
        assert_eq!(probe_site(u32::MAX) & 0x3f_ffff, 0x3f_ffff);
        assert_ne!(probe_key(0, 0), 0);
        assert_eq!(probe_key(7, 0) & 1, 1);
    }
}
