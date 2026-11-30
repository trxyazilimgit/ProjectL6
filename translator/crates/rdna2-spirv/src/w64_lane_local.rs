//! Lane-local lowering of wave64 compute shaders (`--wave64-lane-local`, beyond Python).
//!
//! The wave64 emulation (`emulate.rs`) keeps the 64 lanes of a wave in step: every cross-lane result (a vote of
//! `s_cbranch_execz`, the SCC of a mask op, `v_readfirstlane_b32`) costs an exchange round, one barrier of the
//! whole workgroup. Most of those results do not need the other lanes at all:
//!
//! * a vote only decides whether the lanes that are *off* run a region masked or jump over it, and
//! * a `v_readfirstlane_b32` of a value every lane holds returns the lane's own value.
//!
//! [`prove`] finds the programs in which that holds for every cross-lane result. Such a program is translated
//! with the native block translator and each invocation runs alone, as a wave of one lane: a vote is the lane's
//! own bit, a first-lane read its own value, and an `s_barrier` is the only barrier left. No subgroup operation
//! and no exchange buffer is in the module, so it is the same on every subgroup size.
//!
//! # What is proved
//!
//! Write W for the wave's run on hardware and L for one lane's run alone. L is W with some stretches left out,
//! and the claim is that at every instruction L runs, the state the lane can still observe (its VGPRs, its EXEC
//! bit, its bit of every lane mask, the scalars that are live) is the one W has there.
//!
//! * **Votes.** A vote is the OR of one bit per lane. L and W part only when the lane's bit is 0 and another
//!   lane's is 1: W takes the "some lane" edge N, L the "no lane" edge Z. [`Prover::skip_safe`] follows every
//!   path W can take from N until it reaches Z's block ([`Prover::walk`]), knowing only that the lane's bit of
//!   the voted mask is 0 (`Zs`, the registers whose bit for this lane is known to be 0), and checks that
//!   - every instruction that acts on active lanes (vector ops, memory, LDS) runs with the lane's EXEC bit
//!     known 0, so the lane's VGPRs and memory are untouched,
//!   - no instruction on the path acts whatever EXEC is (`s_barrier`, `v_writelane_b32`, mode writes, ...),
//!   - where the wave can end on the path, the lane does nothing either from Z's block to its own end, and
//!   - every scalar the path writes is dead at Z's block, or is a lane mask whose bit for this lane is 0 both
//!     there and where the lane left (so the lane's own, unwritten copy agrees), or is read there only by a
//!     mask op that gives the lane the same bit whatever it holds ([`Prover::taint_dies`]: the compiler's
//!     `mask | ~EXEC` merge of a mask with the lanes that skipped).
//!
//!   The SCC of a mask op is a vote only through the `s_cbranch_scc0/1` that ends its block; any other reader
//!   of a voted SCC is refused. A VCC vote on a compare whose operands every lane agrees on is no vote
//!   ([`Prover::vcc_vote`]).
//! * **First-lane reads.** [`Prover::u_solve`] is a forward must-analysis of the VGPRs that hold the same value
//!   in every lane of the wave, active or not (written with all lanes on, by a pure op of immediates, scalars
//!   and such VGPRs, or loaded from such an address), and of those that hold it in every *active* lane. A read
//!   of the first kind is the lane's own value. A read of the second kind is too where a lane that runs alone
//!   is known to be active (`Us::on`): the wave then reads an active lane.
//! * Everything else that crosses lanes (ballot words, `v_readlane_b32`, DPP, `v_permlane`, `ds_swizzle`, half
//!   masks) is not lowered: the translation is refused when a subgroup operation or an unapproved vote is left
//!   (`Gen::ll_vote`, [`finish`]), and the caller falls back to the emulation.
//!
//! # What is assumed
//!
//! Memory order between lanes. On hardware every lane's access of one instruction comes before every lane's
//! access of the next; the emulation keeps that with a round between conflicting accesses
//! (`Gen::x_memory_order`). Lanes that run alone do not: lane A may store before lane B has loaded. The lowering
//! is therefore exact only for programs in which, between two `s_barrier`s, no lane reads or overwrites a
//! location another lane of its wave writes (no data race between the threads of a group, which HLSL leaves
//! undefined). [`Proof::mem_conflicts`] counts the places where the emulation would have ordered memory;
//! [`Memory::Ordered`] refuses a program that has any.

use crate::ir::{base_op, Insn, Kind, Operand, SlistItem};
use crate::lane_masks::{Analysis, MaskReg};
use crate::w64_emulate_opt::{self as opt, MaskChk, Pos, Sb};
use std::collections::{BTreeMap, BTreeSet};

/// How much of the hardware's memory order between the lanes of a wave the lowering must keep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Memory {
    /// Lane-local only when no two accesses of a barrier interval can conflict (the emulation would not have
    /// ordered anything either).
    #[default]
    Ordered,
    /// Lane-local whenever the votes and first-lane reads are proved: the program is taken to have no data race
    /// between the lanes of a wave.
    RaceFree,
}

/// Where the generator is: the instruction or the block terminator a vote belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    /// Instruction (block, index).
    Insn(usize, usize),
    /// The branch ending a block.
    Branch(usize),
}

/// What [`prove`] approved.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Proof {
    /// Mask ops (block, index) whose SCC vote is the lane's own bit.
    pub votes: BTreeSet<Pos>,
    /// Blocks whose voted branch (`s_cbranch_execz/execnz/vccz/vccnz`) tests the lane's own bit.
    pub branches: BTreeSet<usize>,
    /// `v_readfirstlane_b32` instructions whose source is the same in every lane.
    pub rfl: BTreeSet<Pos>,
    /// `v_readfirstlane_b32` instructions that read the mesh shader's thread index with every lane on: the wave's
    /// first lane holds the lane's own value less its lane number. (Proved, not lowered yet: a mesh shader stays
    /// emulated.)
    pub rfl_thread: BTreeSet<Pos>,
    /// Accesses that conflict with an earlier one of the same barrier interval (`Gen::x_memory_order`'s rule
    /// along the wave's paths).
    pub mem_conflicts: usize,
    /// PL6 (C3, P7, RC_W64_OWN_BITS=1): gathers whose walk serializes the lanes (`w64_own_bits::prove`): the
    /// lane takes its own bit in place of the wave's.
    pub own_bits: BTreeSet<Pos>,
}

/// The lane-local state of one translation (`Gen::ll`).
#[derive(Debug, Default)]
pub struct LaneLocal {
    /// The program is being translated lane-local.
    pub on: bool,
    /// What the prover approved.
    pub proof: Proof,
    /// The instruction or branch being translated.
    pub site: Option<Site>,
    /// Why the translation cannot be lane-local after all (the first reason).
    pub fail: Option<String>,
    /// PL6 (Y2, RC_MS_LANE_LOCAL): a wave64 mesh program translated per lane, on the prover's approval
    /// (`prove_from` with the mesh thread index in v5, `Memory::Ordered`) as for compute. First-lane reads are
    /// also allowed where `uniform_rfl_whole_wave` finds the source the same in every lane (`ms_rfl`) or the
    /// thread index with every lane on (`ms_rfl_tid`).
    pub ms: bool,
    /// The `v_readfirstlane_b32` positions with one value in every lane (`uniform_rfl_whole_wave`), for `ms`.
    pub ms_rfl: BTreeSet<Pos>,
    /// The mesh thread-index reads with every lane on, for `ms`: the lane's value less its lane number.
    pub ms_rfl_tid: BTreeSet<Pos>,
    /// PL6 (Y2) RC_MS_LANE_LOCAL=2, "assumed": no prover; the rules of `stage_vsms::ms_lane_local` decide each
    /// vote and first-lane read, and every rule that is not exact by itself is listed in `assume`.
    pub level2: bool,
    /// The assumptions used ("kind@pc"), in translation order, for the index entry.
    pub assume: Vec<String>,
    /// Branch blocks whose `s_cbranch_execz` runs in the fall-through form (never taken: the lane runs the region
    /// with its own EXEC bit, as the console does whenever any lane of the wave is active).
    pub fall: BTreeSet<usize>,
    /// First-lane reads exchanged through workgroup memory (EXEC full, a block every invocation runs once):
    /// position -> slot. Each lane stores its value, one barrier, each reads its wave's lane 0.
    pub xch: BTreeMap<Pos, u32>,
    /// Invocations per workgroup (the exchange array is `xch.len()` times this).
    pub threads: u32,
    /// First-lane reads of a `ds_read` at a constant address in the same block: position -> LDS byte address.
    /// The lane reads the address again itself (the value every console lane would have read).
    pub lds_rfl: BTreeMap<Pos, u32>,
    /// First-lane reads compared with their source right after (`v_cmp_ne/eq s, v`: the uniform-test idiom).
    pub idiom_rfl: BTreeSet<Pos>,
    /// Byte pcs for the assumption list: instruction positions, and (block, usize::MAX) for a block's branch.
    pub pcs: BTreeMap<Pos, usize>,
    /// The cross-lane steps of a wave reduction with an idempotent op (`v_min/max/and/or_dpp v, v, v`, the
    /// `v_permlane(x)16` and `v_readlane` of its result): over the lane's own value alone ("own bits", e.g. the
    /// light-list walk that takes the wave's smallest next light). The DPP step is dropped (op(own, own) = own),
    /// the permlane is a copy and the readlane reads the lane's own value.
    pub red: BTreeSet<Pos>,
    /// PL6 (Y2) RC_MS_LANE_LOCAL=3, "assume all": level 2 plus the lane's own value for what level 2 refuses (a
    /// lane mask used as data, half-wave votes, whole-mask compares, other DPP / permlane / readlane), each
    /// recorded. Only ever installed where every capture matches the emulation.
    pub level3: bool,
    /// Every refusal of a mesh lane-local translation (`ll_fail`), for the index entry: one pass gives the whole
    /// picture.
    pub fails: Vec<String>,
    /// No LDS write and no first-lane exchange: no data crosses lanes through workgroup memory, so `s_barrier`
    /// emits nothing (RC_MS_LL_KEEP_BARRIERS=1 keeps them).
    pub drop_barriers: bool,
    /// RC_MS_LL_MIN_BARRIERS=1: the `s_barrier`s (block, index) that guard no LDS dependence between lanes
    /// (`stage_vsms::ms_min_barriers`) and emit nothing.
    pub drop_at: BTreeSet<Pos>,
    /// RC_MS_LL_LOCAL32_LIST=<file>: this program is listed (or no list is set).
    pub local32_listed: bool,
    /// RC_MS_LL_MIN_BARRIERS=1: exchanges later in the same block whose source is unchanged since an earlier
    /// exchange share its barrier: leader position -> (slot, source) of each follower stored with the leader's.
    pub xch_follow: BTreeMap<Pos, Vec<(u32, Operand)>>,
    /// The followers: they only read their slot.
    pub xch_nobar: BTreeSet<Pos>,
    /// What `ms_min_barriers` found, for the index entry.
    pub barrier_note: String,
}

/// Registers whose bit for the lane under study is known to be 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Zs {
    exec: bool,
    vcc: bool,
    s: u128,
    /// SGPR words whose bit for the lane is what it was when the lane left its wave (`skip_safe`): written since
    /// only by ops that keep it.
    kept: u128,
}

impl Zs {
    fn meet(self, o: Zs) -> Zs {
        Zs {
            exec: self.exec && o.exec,
            vcc: self.vcc && o.vcc,
            s: self.s & o.s,
            kept: self.kept & o.kept,
        }
    }

    fn pair(self, r: u32) -> bool {
        r < 127 && self.s >> r & 3 == 3
    }
}

fn special(x: &Operand) -> Option<&str> {
    match &x.kind {
        Kind::Special(t) => Some(t),
        _ => None,
    }
}

/// Whether the lane's bit of the 64-bit operand `x` is known 0.
fn zero(z: &Zs, x: &Operand) -> bool {
    match &x.kind {
        Kind::Special(t) if t == "exec" => z.exec,
        Kind::Special(t) if t == "vcc" => z.vcc,
        Kind::Sgpr { r, n: 2 } => z.pair(*r),
        Kind::Imm(0) => true,
        _ => false,
    }
}

/// Records what a write of the 64-bit destination `d` leaves: `v` = the lane's bit is 0. A destination that is
/// not a whole 64-bit register is no longer known.
fn put(z: &mut Zs, d: &Operand, v: bool) {
    match &d.kind {
        Kind::Special(t) if t == "exec" => z.exec = v,
        Kind::Special(t) if t.starts_with("exec") => z.exec = false,
        Kind::Special(t) if t == "vcc" => z.vcc = v,
        Kind::Special(t) if t.starts_with("vcc") => z.vcc = false,
        Kind::Sgpr { r, n } => {
            for i in *r..(r + n).min(128) {
                z.s &= !(1u128 << i);
            }
            if v && *n == 2 && *r < 127 {
                z.s |= 3u128 << r;
            }
        }
        Kind::Slist(items) => {
            for it in items {
                match it {
                    SlistItem::Sgpr(i) if *i < 128 => z.s &= !(1u128 << i),
                    SlistItem::Name(s) if s.starts_with("vcc") => z.vcc = false,
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

/// A compare's mask destination in wave64: `vcc_lo` and a single SGPR are printed for the whole 64-bit register.
fn put_cmp(z: &mut Zs, d: &Operand, v: bool) {
    match &d.kind {
        Kind::Special(t) if t.starts_with("vcc") => z.vcc = v,
        Kind::Sgpr { r, n: 1 } if *r < 127 => {
            z.s &= !(3u128 << r);
            if v {
                z.s |= 3u128 << r;
            }
        }
        _ => put(z, d, v),
    }
}

fn writes_exec(ins: &Insn, op: &str) -> bool {
    op.contains("saveexec")
        || op.contains("wrexec")
        || op.starts_with("v_cmpx")
        || ins.args.first().and_then(special).is_some_and(|t| t.starts_with("exec"))
}

fn reads_exec(ins: &Insn, op: &str) -> bool {
    !op.starts_with("s_")
        || op.contains("saveexec")
        || op.contains("wrexec")
        || op.starts_with("s_cbranch_exec")
        || ins
            .args
            .iter()
            .skip(1)
            .any(|x| special(x).is_some_and(|t| t.starts_with("exec")))
        // A no-destination scalar op (s_cmp, s_bitcmp) reads every operand.
        || ((op.starts_with("s_cmp") || op.starts_with("s_bitcmp"))
            && ins.args.first().and_then(special).is_some_and(|t| t.starts_with("exec")))
}

/// What the path a lane jumps over wrote.
#[derive(Clone, Copy, Default)]
struct Written {
    s: Sb,
    exec: bool,
}

struct Prover<'a> {
    active: Vec<&'a [Insn]>,
    raw_edges: &'a [Vec<usize>],
    succ: &'a [Vec<usize>],
    lanes: &'a Analysis,
    scc_live: &'a BTreeSet<Pos>,
    /// Scalars (SGPRs, VCC, SCC, M0) live into each block.
    live_in: Vec<Sb>,
    /// EXEC is live into each block.
    exec_live: Vec<bool>,
    /// The uniform VGPRs at the entry of each reached block.
    u_entry: Vec<Option<Us>>,
    /// The VGPR a mesh shader's thread index starts in.
    thread_index: Option<u32>,
    /// The survey: every refusal, where a proof stops at the first.
    all: Option<std::cell::RefCell<Vec<String>>>,
    /// Gathers the own-bits proof holds for (`w64_own_bits::proven`; empty unless RC_W64_OWN_BITS=1).
    own_bits: BTreeSet<Pos>,
}

/// The state of the uniform-VGPR analysis.
#[derive(Clone, PartialEq)]
struct Us {
    /// EXEC is every lane of the wave.
    full: bool,
    /// VGPRs with one value in all lanes, active or not.
    v: BTreeSet<u32>,
    /// VGPRs with one value in the lanes that are active.
    va: BTreeSet<u32>,
    /// A lane that runs alone is active when it is here: it came in with every lane on, or over the "some lane"
    /// edge of an EXEC vote (which it takes on its own bit), and EXEC has not changed since.
    on: bool,
    /// SGPR words of a mask with every lane of the wave on (a copy of EXEC taken when it was).
    fm: u128,
    /// VGPRs holding the thread index a mesh shader starts with (a wave-wide base plus the lane number).
    tid: BTreeSet<u32>,
}

fn vregs(x: &Operand) -> Option<std::ops::Range<u32>> {
    match x.kind {
        Kind::Vgpr { r, n } => Some(r..r + n),
        _ => None,
    }
}

/// The scalar registers `ins` reads, may write and kills, with the 64-bit registers wave64 prints as one SGPR
/// (a compare's destination, a mask operand of a vector op) counted whole.
fn scalar_rw(ins: &Insn, m: &opt::Meta, masks: &opt::Masks) -> (Sb, Sb, Sb) {
    let (mut rd, mut may_w, mut kill) = opt::scalar_rw(ins, m);
    let op = m.op;
    if op.starts_with("v_") {
        // A select or carry-in whose mask is printed as an SGPR does not read VCC.
        if matches!(ins.args.last().map(|x| &x.kind), Some(Kind::Sgpr { .. }))
            && (op == "v_cndmask_b32" || op.contains("_co_ci_") || op.starts_with("v_addc") || op.starts_with("v_subb"))
            && !ins.args.iter().skip(1).any(|x| special(x).is_some_and(|t| t.starts_with("vcc")))
        {
            rd.hi &= !1;
        }
        let cmp = op.starts_with("v_cmp") && !op.starts_with("v_cmpx");
        if cmp && ins.args.len() > 2 && ins.args.first().and_then(special).is_some_and(|t| t.starts_with("vcc")) {
            // An e32 compare is printed with vcc_lo and writes all of VCC.
            kill |= Sb::bit(opt::BIT_VCC);
        }
        for (i, x) in ins.args.iter().enumerate() {
            if let Kind::Sgpr { r, n: 1 } = x.kind {
                if r >= 127 {
                    continue;
                }
                if cmp && i == 0 && ins.args.len() > 2 {
                    may_w |= Sb::bit(r + 1);
                    kill |= Sb::bit(r + 1);
                } else if i > 0 && masks.contains_key(&MaskReg::Sgpr(r)) {
                    rd |= Sb::bit(r + 1);
                }
            }
        }
    }
    (rd, may_w, kill)
}

/// The two edges of a voted branch: (N, taken when some lane's bit is set; Z, taken when none is).
fn vote_edges(op: &str, edges: &[usize]) -> Option<(usize, usize)> {
    let [tgt, fall] = *edges else {
        return None;
    };
    match op {
        "s_cbranch_execz" | "s_cbranch_vccz" | "s_cbranch_scc0" => Some((fall, tgt)),
        "s_cbranch_execnz" | "s_cbranch_vccnz" | "s_cbranch_scc1" => Some((tgt, fall)),
        _ => None,
    }
}

impl<'a> Prover<'a> {
    fn new(
        blocks: &'a [Vec<Insn>],
        raw_edges: &'a [Vec<usize>],
        succ: &'a [Vec<usize>],
        lanes: &'a Analysis,
        scc_live: &'a BTreeSet<Pos>,
        thread_index: Option<u32>,
    ) -> Self {
        let n = blocks.len();
        let active: Vec<&[Insn]> = blocks.iter().map(|b| &b[..opt::active_len(b)]).collect();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (b, ss) in succ.iter().enumerate().take(n) {
            for &s in ss {
                preds[s].push(b);
            }
        }
        let (mut use_, mut kill) = (vec![Sb::default(); n], vec![Sb::default(); n]);
        let (mut e_use, mut e_kill) = (vec![false; n], vec![false; n]);
        for (b, insns) in active.iter().enumerate() {
            let (mut u, mut k) = (Sb::default(), Sb::default());
            for (i, ins) in insns.iter().enumerate() {
                let m = opt::meta(&ins.op);
                let (rd, _, mk) = scalar_rw(ins, &m, &lanes.masks[b][i]);
                u |= rd & !k;
                k |= mk;
                if !e_use[b] && !e_kill[b] {
                    if reads_exec(ins, m.op) {
                        e_use[b] = true;
                    } else if ins.args.first().and_then(special) == Some("exec") {
                        e_kill[b] = true;
                    }
                }
            }
            use_[b] = u;
            kill[b] = k;
        }
        let live_in = opt::solve_scalar_liveness(&use_, &kill, &preds);
        let mut exec_live = e_use.clone();
        let mut work: Vec<usize> = (0..n).filter(|&b| exec_live[b]).collect();
        while let Some(b) = work.pop() {
            for &p in &preds[b] {
                if !exec_live[p] && !e_kill[p] {
                    exec_live[p] = true;
                    work.push(p);
                }
            }
        }
        let mut p = Prover {
            active,
            raw_edges,
            succ,
            lanes,
            scc_live,
            live_in,
            exec_live,
            u_entry: Vec::new(),
            thread_index,
            all: None,
            own_bits: BTreeSet::new(),
        };
        p.own_bits = crate::w64_own_bits::proven(&p.active, raw_edges, succ, lanes);
        p.u_entry = p.u_solve();
        p
    }

    /// One instruction of the wave's run while the lane under study is elsewhere (`w` given: the lane has
    /// jumped over this instruction) or still with it (`w` = `None`: only `z` is updated).
    fn step(
        &self,
        b: usize,
        i: usize,
        ins: &Insn,
        z: &mut Zs,
        w: Option<&mut Written>,
    ) -> Result<(), String> {
        let m = opt::meta(&ins.op);
        let op = m.op;
        let a = &ins.args;
        let on_path = w.is_some();
        let (_, may_w, _) = scalar_rw(ins, &m, &self.lanes.masks[b][i]);
        {
            // d = d | x, d ^ x or d & ~x with the lane's bit of x 0 leaves the lane's bit of d as it was (how a
            // loop collects the lanes that broke out): for this lane d is not written.
            let same = |x: &Operand, y: &Operand| matches!((&x.kind, &y.kind),
                (Kind::Sgpr { r: p, n: 2 }, Kind::Sgpr { r: q, n: 2 }) if p == q);
            let kept = match (op, a.len()) {
                ("s_or_b64" | "s_xor_b64", 3) => {
                    (same(&a[0], &a[1]) && zero(z, &a[2])) || (same(&a[0], &a[2]) && zero(z, &a[1]))
                }
                ("s_andn2_b64", 3) => same(&a[0], &a[1]) && zero(z, &a[2]),
                _ => false,
            };
            let mut wrote = may_w;
            if let (true, Some(Kind::Sgpr { r, n: 2 })) = (kept, a.first().map(|x| &x.kind)) {
                if *r < 127 {
                    wrote.lo &= !(3u128 << r);
                }
            }
            z.kept &= !wrote.lo;
            if let Some(w) = w {
                w.s |= wrote;
                w.exec |= writes_exec(ins, op);
            }
        }
        let refuse =
            |why: &str| Err(format!("{} at 0x{:x} on a path the lane jumps over: {why}", ins.op, ins.pc));
        // What the scalar writes leave when no rule below knows better.
        let forget = |z: &mut Zs| {
            z.s &= !may_w.lo;
            if may_w.hi & 1 != 0 {
                z.vcc = false;
            }
        };
        if op.starts_with("s_") {
            if on_path && (op == "s_barrier" || m.flags & opt::F_FORBIDDEN_FOLD != 0) {
                return refuse("it acts whatever EXEC is");
            }
            let saveexec = op.strip_prefix("s_").and_then(|r| r.strip_suffix("_saveexec_b64"));
            let wrexec = op.strip_prefix("s_").and_then(|r| r.strip_suffix("_wrexec_b64"));
            if let (Some(kind), true) = (saveexec, a.len() == 2) {
                let (e, s) = (z.exec, zero(z, &a[1]));
                forget(z);
                put(z, &a[0], e);
                z.exec = match kind {
                    "and" => s || e,
                    "andn1" => e,
                    "andn2" => s,
                    "or" | "xor" => s && e,
                    _ => false,
                };
            } else if let (Some(kind), true) = (wrexec, a.len() == 2) {
                let ne = match kind {
                    "andn1" => z.exec,
                    "andn2" => zero(z, &a[1]),
                    _ => false,
                };
                forget(z);
                put(z, &a[0], ne);
                z.exec = ne;
            } else {
                let v = match (op, a.len()) {
                    ("s_mov_b64", 2) => Some(zero(z, &a[1])),
                    ("s_and_b64", 3) => Some(zero(z, &a[1]) || zero(z, &a[2])),
                    ("s_andn2_b64", 3) => Some(zero(z, &a[1])),
                    ("s_or_b64" | "s_xor_b64" | "s_cselect_b64", 3) => {
                        Some(zero(z, &a[1]) && zero(z, &a[2]))
                    }
                    _ => None,
                };
                forget(z);
                if writes_exec(ins, op) {
                    z.exec = false;
                }
                match (v, a.first()) {
                    (Some(v), Some(d)) => put(z, d, v),
                    (None, Some(d)) if !m.is_term && may_w.any() => put(z, d, false),
                    _ => {}
                }
            }
            return Ok(());
        }
        if op.starts_with("v_cmpx") {
            // EXEC &= compare: a lane that is off stays off; nothing else is written.
            return Ok(());
        }
        if op.starts_with("v_cmp") {
            // The destination's bit of a lane that is off is 0.
            let e = z.exec;
            forget(z);
            if a.len() > 2 {
                put_cmp(z, &a[0], e);
            } else {
                z.vcc = e;
            }
            return Ok(());
        }
        if op == "v_readfirstlane_b32" || op == "v_readlane_b32" {
            forget(z);
            return Ok(());
        }
        if on_path {
            // An export is a vector op: nothing leaves a lane that is off.
            if m.flags & opt::F_FORBIDDEN_FOLD != 0 && !op.starts_with("exp") {
                return refuse("it acts whatever EXEC is");
            }
            if !z.exec {
                return refuse("the lane may be active");
            }
        }
        forget(z);
        Ok(())
    }

    /// The mask a block's `s_cbranch_scc0/1` votes on: the 64-bit SGPR pair its last SCC writer, a plain mask op,
    /// wrote, when nothing after it writes the pair.
    fn scc_vote_mask(&self, u: usize) -> Option<u32> {
        let insns = self.active[u];
        let term = insns.last().map(|l| base_op(&l.op))?;
        if !matches!(term, "s_cbranch_scc0" | "s_cbranch_scc1") {
            return None;
        }
        let mut later = Sb::default();
        for (i, ins) in insns[..insns.len() - 1].iter().enumerate().rev() {
            let m = opt::meta(&ins.op);
            let (_, may_w, _) = scalar_rw(ins, &m, &self.lanes.masks[u][i]);
            if may_w.hi & 2 == 0 {
                later |= may_w;
                continue;
            }
            let plain = matches!(m.mask_chk, MaskChk::SccVote)
                && m.op.ends_with("_b64")
                && !m.op.contains("exec");
            return match ins.args.first().map(|x| &x.kind) {
                Some(Kind::Sgpr { r, n: 2 }) if plain && *r < 127 && later.lo >> r & 3 == 0 => Some(*r),
                _ => None,
            };
        }
        None
    }

    /// The blocks the wave can run from `from` before `stop`, with what is known of the lane at the entry of
    /// each (`z0` at `from`): every instruction is checked with [`Prover::step`] as one the lane is not at.
    /// Returns what was written, what is known where the wave arrives at `stop` (`None`: it never does) and
    /// whether the wave can end on the way.
    ///
    /// With `other`, the wave is not followed over the "no lane" edge of a vote on a mask whose bit for the lane
    /// is still what it was at the start: the edge is recorded instead (its target, the mask, what is known
    /// there). Taking it tells that the lane's bit of that mask is 0 ([`Prover::skip_safe`]).
    fn walk(
        &self,
        z0: Zs,
        from: usize,
        stop: Option<usize>,
        mut other: Option<&mut Vec<(usize, u32, Zs)>>,
    ) -> Result<(Written, Option<Zs>, bool), String> {
        let mut entry: BTreeMap<usize, Zs> = BTreeMap::from([(from, z0)]);
        let mut work = vec![from];
        let mut zq: Option<Zs> = None;
        let mut w = Written::default();
        let mut ends = false;
        while let Some(u) = work.pop() {
            let mut z = entry[&u];
            for (i, ins) in self.active[u].iter().enumerate() {
                if opt::meta(&ins.op).is_term {
                    break;
                }
                self.step(u, i, ins, &mut z, Some(&mut w))?;
            }
            if self.succ[u].is_empty() {
                ends = true;
            }
            let no_lane_edge = self
                .scc_vote_mask(u)
                .filter(|r| z.kept >> r & 3 == 3)
                .zip(self.active[u].last().and_then(|l| vote_edges(base_op(&l.op), &self.raw_edges[u])))
                .filter(|(_, (n2, q2))| n2 != q2)
                .map(|(r, (_, q2))| (q2, r));
            for &s in &self.succ[u] {
                if Some(s) == stop {
                    zq = Some(zq.map_or(z, |o| o.meet(z)));
                    continue;
                }
                if let (Some(other), Some((q2, r))) = (other.as_deref_mut(), no_lane_edge) {
                    if s == q2 {
                        other.push((s, r, z));
                        continue;
                    }
                }
                let new = entry.get(&s).map_or(z, |o| o.meet(z));
                if entry.get(&s) != Some(&new) {
                    entry.insert(s, new);
                    work.push(s);
                }
            }
        }
        Ok((w, zq, ends))
    }

    /// Whether the scalars in `t` (and VCC with `tv`), whose bit for the lane may differ between the two runs at
    /// the entry of block `q`, are never observed by it: each is overwritten in `q` before it is read, or read only
    /// by a mask op whose result bit for the lane does not depend on it (`s_orn2_b64 d, t, exec` with the lane off
    /// is 1 whatever `t` holds: how the compiler merges a mask with "the lanes that skipped"), and none is live
    /// out of `q`. `known` holds in both runs.
    fn taint_dies(&self, q: usize, mut t: u128, mut tv: bool, mut known: Zs) -> bool {
        known.s &= !t;
        known.vcc &= !tv;
        for (i, ins) in self.active[q].iter().enumerate() {
            let m = opt::meta(&ins.op);
            if m.is_term {
                break;
            }
            let (rd, _, kill) = scalar_rw(ins, &m, &self.lanes.masks[q][i]);
            if rd.lo & t != 0 || (tv && rd.hi & 1 != 0) {
                let a = &ins.args;
                let tainted = |x: &Operand| match &x.kind {
                    Kind::Sgpr { r, n } => (*r..(r + n).min(128)).any(|s| t >> s & 1 != 0),
                    Kind::Special(s) if s.starts_with("vcc") => tv,
                    _ => false,
                };
                let clean_zero = |x: &Operand| !tainted(x) && zero(&known, x);
                let ok = match (m.op, a.len()) {
                    // A | ~B, B's bit 0: 1.
                    ("s_orn2_b64", 3) => clean_zero(&a[2]),
                    // A & B with one bit 0: 0.
                    ("s_and_b64", 3) => clean_zero(&a[1]) || clean_zero(&a[2]),
                    // A & ~B, A's bit 0: 0.
                    ("s_andn2_b64", 3) => clean_zero(&a[1]),
                    _ => false,
                };
                if !ok {
                    return false;
                }
            }
            t &= !kill.lo;
            if kill.hi & 1 != 0 {
                tv = false;
            }
            if self.step(q, i, ins, &mut known, None).is_err() {
                return false;
            }
            known.s &= !t;
            known.vcc &= !tv;
            if t == 0 && !tv {
                return true;
            }
        }
        self.succ[q]
            .iter()
            .all(|&s| self.live_in[s].lo & t == 0 && !(tv && self.live_in[s].hi & 1 != 0))
    }

    /// The lane and its wave meet again at block `at`: `w` is what either wrote since they parted, `both` what is
    /// known of the lane in both runs there. Every scalar written and read after `at` must be the same for the lane
    /// in both runs (its bit 0 in both), or never observed by it.
    fn rejoin(&self, at: usize, w: Written, both: Zs) -> Result<(), String> {
        let live = self.live_in[at];
        if w.s.hi & live.hi & 6 != 0 {
            return Err("scc or m0 written on a path the lane jumps over is live after it".into());
        }
        if w.exec && self.exec_live[at] && !both.exec {
            return Err("EXEC written on a path the lane jumps over is live after it".into());
        }
        let t = w.s.lo & live.lo & !both.s;
        let tv = w.s.hi & live.hi & 1 != 0 && !both.vcc;
        if (t != 0 || tv) && !self.taint_dies(at, t, tv, both) {
            return Err(if t != 0 {
                format!(
                    "s{} written on a path the lane jumps over is live after it",
                    t.trailing_zeros()
                )
            } else {
                "vcc written on a path the lane jumps over is live after it".into()
            });
        }
        Ok(())
    }

    /// Whether a lane whose bit of the vote is 0 (`z0` holds at the branch) may jump from the branch to `q` while
    /// its wave takes the edge to `n` (see the module documentation).
    ///
    /// The wave may also pass `q` by: an if/else whose then-part ends with "no lane left for the else part:
    /// jump over it". That jump is the "no lane" edge of a vote on a mask the then-part only narrowed for other
    /// lanes, so it tells that this lane's bit of the mask is 0; with that, the lane must do nothing from `q` to
    /// the jump's target, where the two meet instead.
    fn skip_safe(&self, mut z0: Zs, n: usize, q: usize) -> Result<(), String> {
        if n == q {
            return Ok(());
        }
        z0.kept = u128::MAX;
        let mut other = Vec::new();
        let (w, zq, ends) = self.walk(z0, n, Some(q), Some(&mut other))?;
        if ends {
            // The wave ends without coming back: the lane, at `q` alone, must do nothing until it ends too.
            self.walk(z0, q, None, None)
                .map_err(|e| format!("the wave can end while the lane runs on: {e}"))?;
        }
        for (r, mask, z_edge) in &other {
            let mut alone = z0;
            alone.s |= 3u128 << mask;
            let (w2, zr, ends2) = self
                .walk(alone, q, Some(*r), None)
                .map_err(|e| format!("the wave can pass the join by while the lane runs it: {e}"))?;
            let Some(zr) = zr.filter(|_| !ends2) else {
                return Err("the wave can pass the join by to where the lane does not come".into());
            };
            let both = Written {
                s: Sb {
                    lo: w.s.lo | w2.s.lo,
                    hi: w.s.hi | w2.s.hi,
                },
                exec: w.exec || w2.exec,
            };
            self.rejoin(*r, both, z_edge.meet(zr))?;
        }
        let Some(zq) = zq else {
            return if ends || !other.is_empty() {
                Ok(())
            } else {
                Err("the path the lane jumps over never comes back".into())
            };
        };
        self.rejoin(q, w, zq.meet(z0))
    }

    /// A refusal: the end of the proof, or one more line of the survey ([`blockers`]).
    fn bad(&self, e: String) -> Result<(), String> {
        match &self.all {
            Some(all) => {
                all.borrow_mut().push(e);
                Ok(())
            }
            None => Err(e),
        }
    }

    /// The voted branch ending block `b`: `Ok` when a lane may take it on its own bit.
    fn branch_vote(&self, b: usize) -> Result<(), String> {
        let insns = self.active[b];
        let last = insns.last().expect("terminator");
        let term = opt::meta(&last.op);
        let t = insns.len() - 1;
        let at = |e: String| format!("{} of block {b} (0x{:x}): {e}", term.op, last.pc);
        let z0 = match term.op {
            "s_cbranch_execz" | "s_cbranch_execnz" => Some(Zs {
                exec: true,
                ..Zs::default()
            }),
            "s_cbranch_vccz" | "s_cbranch_vccnz" if self.lanes.masks[b][t].contains_key(&MaskReg::Vcc) => {
                self.vcc_vote(b, t)
            }
            // VCC as data is one value for the wave: the vote of equal bits is the lane's own.
            _ => None,
        };
        if let Some(z0) = z0 {
            let (n, q) = vote_edges(term.op, &self.raw_edges[b])
                .ok_or_else(|| at("the branch has no fall-through".into()))?;
            self.skip_safe(z0, n, q).map_err(at)?;
        }
        Ok(())
    }

    /// Instruction (`b`, `i`): `Ok(true)` when it is a mask op whose SCC vote a lane may take from its own bit,
    /// `Ok(false)` when it votes on nothing that is read.
    fn scc_vote(&self, b: usize, i: usize) -> Result<bool, String> {
        let insns = self.active[b];
        let ins = &insns[i];
        let m = opt::meta(&ins.op);
        let lm = &self.lanes.masks[b][i];
        if self.lanes.gathers_at(b, i) && !self.own_bits.contains(&(b, i)) {
            return Err(format!("{} at 0x{:x} writes a lane mask the wave walks as bits", ins.op, ins.pc));
        }
        match m.mask_chk {
            MaskChk::None => return Ok(false),
            MaskChk::SccVote => {}
            // A whole mask read as a number: a ballot.
            _ => {
                if opt::mask_check(&m, ins, lm, true) {
                    return Err(format!("{} at 0x{:x} reads a whole lane mask", ins.op, ins.pc));
                }
                return Ok(false);
            }
        }
        if !self.scc_live.contains(&(b, i)) || !opt::mask_check(&m, ins, lm, true) {
            return Ok(false);
        }
        let term = opt::meta(&insns.last().expect("instruction").op);
        let at = |e: String| format!("SCC vote of {} at 0x{:x}: {e}", ins.op, ins.pc);
        // The lane's bit of the result is 0 where it parts from its wave.
        let mut z = Zs::default();
        let Some(d) = ins.args.first() else {
            return Err(at("no destination".into()));
        };
        if !m.op.ends_with("_b64") {
            return Err(at("not a 64-bit mask op".into()));
        }
        put(&mut z, d, true);
        if m.op.contains("wrexec") {
            z.exec = true;
        } else if m.op.contains("saveexec") {
            // D = the old EXEC (unknown), the vote is on the new EXEC.
            z = Zs {
                exec: true,
                ..Zs::default()
            };
        }
        if z == Zs::default() {
            return Err(at("the voted mask is not a 64-bit register".into()));
        }
        // The only reader of the vote must be the s_cbranch_scc0/1 ending the block.
        for (j, later) in insns.iter().enumerate().skip(i + 1) {
            let lm2 = opt::meta(&later.op);
            if lm2.is_term {
                break;
            }
            let reads = lm2.scc_imp_read || later.args.iter().any(opt::is_scc_operand);
            let (_, may_w, _) = opt::scalar_rw(later, &lm2);
            if reads || may_w.hi & 2 != 0 {
                return Err(at(format!("{} reads or rewrites SCC before the branch", later.op)));
            }
            self.step(b, j, later, &mut z, None)?;
        }
        if !matches!(term.op, "s_cbranch_scc0" | "s_cbranch_scc1") {
            return Err(at("the voted SCC is not consumed by the block's branch".into()));
        }
        let (n, q) = vote_edges(term.op, &self.raw_edges[b])
            .ok_or_else(|| at("the branch has no fall-through".into()))?;
        if self.live_in[q].hi & 2 != 0 {
            return Err(at("the voted SCC is live after the branch".into()));
        }
        self.skip_safe(z, n, q).map_err(at)?;
        Ok(true)
    }

    /// Every vote of the program: the approved mask-op votes and voted branches, or the first one refused.
    fn votes(&self, proof: &mut Proof) -> Result<(), String> {
        for (b, insns) in self.active.iter().enumerate() {
            let Some(last) = insns.last() else { continue };
            if opt::meta(&last.op).is_term {
                match self.branch_vote(b) {
                    Ok(()) => {
                        proof.branches.insert(b);
                    }
                    Err(e) => self.bad(e)?,
                }
            }
            for i in 0..insns.len() {
                match self.scc_vote(b, i) {
                    Ok(true) => {
                        proof.votes.insert((b, i));
                    }
                    Ok(false) => {}
                    Err(e) => self.bad(e)?,
                }
            }
        }
        Ok(())
    }

    /// What is known of a lane whose VCC bit is 0 at the `s_cbranch_vccz/vccnz` at (`b`, `t`) while another
    /// lane's is 1; `None` when that cannot happen. A compare of operands that are the same in every lane gives
    /// every active lane the same bit: with all lanes on no lane differs, otherwise the lane that differs is off.
    fn vcc_vote(&self, b: usize, t: usize) -> Option<Zs> {
        let mut z = Zs {
            vcc: true,
            ..Zs::default()
        };
        let insns = self.active[b];
        let Some(u0) = self.u_entry[b].clone() else {
            return Some(z);
        };
        // The compare that wrote VCC, when nothing after it wrote VCC or EXEC.
        let mut def = None;
        for (i, ins) in insns[..t].iter().enumerate().rev() {
            let m = opt::meta(&ins.op);
            let (_, may_w, _) = scalar_rw(ins, &m, &self.lanes.masks[b][i]);
            if writes_exec(ins, m.op) {
                return Some(z);
            }
            if may_w.hi & 1 != 0 {
                def = Some(i);
                break;
            }
        }
        let Some(d) = def else {
            return Some(z);
        };
        let mut u = u0;
        for (i, ins) in insns[..d].iter().enumerate() {
            self.u_transfer(b, i, ins, &mut u);
        }
        let ins = &insns[d];
        let op = base_op(&ins.op);
        let cmp = op.starts_with("v_cmp")
            && !op.starts_with("v_cmpx")
            && !op.contains("class")
            && !ins.op.ends_with("_dpp")
            && ins.args.len() == 3
            && ins.args.first().and_then(special).is_some_and(|s| s.starts_with("vcc"));
        if u.full && cmp && ins.args.iter().skip(1).all(|x| self.u_src(b, d, x, &u, false)) {
            return None;
        }
        if cmp && ins.args.iter().skip(1).all(|x| self.u_src(b, d, x, &u, true)) {
            if u.on {
                // Every active lane has the same bit, and a lane that is here alone is active: it has the bit its
                // wave votes.
                return None;
            }
            // The lane whose bit is 0 while another's is 1 is off.
            z.exec = true;
        }
        Some(z)
    }

    /// Whether the source operand `x` of instruction (`b`, `i`) is the same in every lane of the wave; with
    /// `active`, in every active lane.
    fn u_src(&self, b: usize, i: usize, x: &Operand, u: &Us, active: bool) -> bool {
        let lm = &self.lanes.masks[b][i];
        let has = |v: &u32| u.v.contains(v) || (active && u.va.contains(v));
        match &x.kind {
            Kind::Vgpr { r, n } => (*r..r + n).all(|v| has(&v)),
            // A scalar register is one value for the wave; one that holds a lane mask is a bit per lane here.
            Kind::Sgpr { r, n } => !(*r..r + n).any(|s| lm.contains_key(&MaskReg::Sgpr(s))),
            Kind::Imm(_) | Kind::Fimm(_) => true,
            Kind::Vlist(vs) => vs.iter().all(has),
            _ => false,
        }
    }

    /// One instruction of the uniform-VGPR analysis.
    fn u_transfer(&self, b: usize, i: usize, ins: &Insn, u: &mut Us) {
        let m = opt::meta(&ins.op);
        let op = m.op;
        let a = &ins.args;
        if op.starts_with("v_movrel") || op.starts_with("v_swaprel") {
            u.v.clear();
        }
        let dpp = ins.op.ends_with("_dpp") || ins.op.ends_with("_dpp8");
        let dst = a.first().and_then(vregs);
        let pure = UNIFORM_OPS.iter().any(|p| op.starts_with(p)) && !dpp;
        let keeps = ins.mods.iter().any(|md| md.ends_with("UNUSED_PRESERVE"));
        let ok_of = |active: bool| {
            pure && dst.is_some()
                && a.iter().skip(1).all(|x| self.u_src(b, i, x, u, active))
                && (!keeps || self.u_src(b, i, &a[0], u, active))
        };
        let (ok, ok_active) = (u.full && ok_of(false), ok_of(true));
        let no_vgpr_dst = op.starts_with("s_")
            || op.starts_with("v_cmp")
            || op.contains("store")
            || op.starts_with("ds_write")
            || op == "v_readfirstlane_b32"
            || op == "v_readlane_b32";
        if !no_vgpr_dst {
            // Whatever VGPR an op that is not understood names may be written.
            let all: Vec<u32> = if pure {
                dst.clone().map(Iterator::collect).unwrap_or_default()
            } else {
                a.iter().filter_map(vregs).flatten().collect()
            };
            let copies_tid = op == "v_mov_b32"
                && !dpp
                && ins.mods.is_empty()
                && u.full
                && matches!(a.get(1).map(|x| &x.kind), Some(Kind::Vgpr { r, n: 1 }) if u.tid.contains(r));
            for v in all {
                u.v.remove(&v);
                u.va.remove(&v);
                u.tid.remove(&v);
            }
            if let Some(d) = dst {
                if copies_tid {
                    u.tid.extend(d.clone());
                }
                if ok {
                    u.v.extend(d.clone());
                }
                if ok_active {
                    u.va.extend(d);
                }
            }
        }
        // Masks with every lane on: copies of EXEC taken while it was, and what restores EXEC from them.
        let full_src = |x: &Operand, u: &Us| match &x.kind {
            Kind::Special(t) if t == "exec" => u.full,
            Kind::Imm(-1) => true,
            Kind::Sgpr { r, n: 2 } => *r < 127 && u.fm >> r & 3 == 3,
            _ => false,
        };
        let saveexec = op.strip_prefix("s_").and_then(|r| r.strip_suffix("_saveexec_b64"));
        // (the destination's mask is full, EXEC is full afterwards when the op writes it)
        let fulls: Option<(bool, Option<bool>)> = match (op, a.len()) {
            ("s_mov_b64", 2) => Some((full_src(&a[1], u), None)),
            ("s_or_b64", 3) => Some((full_src(&a[1], u) || full_src(&a[2], u), None)),
            ("s_and_b64", 3) => Some((full_src(&a[1], u) && full_src(&a[2], u), None)),
            _ => match (saveexec, a.len()) {
                (Some("or"), 2) => Some((u.full, Some(u.full || full_src(&a[1], u)))),
                (Some("and"), 2) => Some((u.full, Some(u.full && full_src(&a[1], u)))),
                (Some(_), 2) => Some((u.full, Some(false))),
                _ => None,
            },
        };
        let (_, may_w, _) = scalar_rw(ins, &m, &self.lanes.masks[b][i]);
        u.fm &= !may_w.lo;
        let mut exec_full = None;
        if let (Some((d_full, e_full)), Some(d)) = (fulls, a.first()) {
            exec_full = e_full;
            match &d.kind {
                Kind::Sgpr { r, n: 2 } if d_full && *r < 127 => u.fm |= 3u128 << r,
                Kind::Special(t) if t == "exec" => exec_full = Some(d_full),
                _ => {}
            }
        }
        if writes_exec(ins, op) {
            let is_exec = |k: usize| a.get(k).and_then(special) == Some("exec");
            u.full = exec_full == Some(true);
            // EXEC only loses lanes: the ones left still hold the value they shared.
            let narrows = op.starts_with("v_cmpx")
                || op == "s_and_saveexec_b64"
                || (op == "s_and_b64" && is_exec(0) && (is_exec(1) || is_exec(2)))
                || (op == "s_andn2_b64" && is_exec(0) && is_exec(1));
            if !narrows {
                u.va.clear();
            }
            u.on = u.full;
        }
    }

    /// The uniform-VGPR state at the entry of each reached block (a forward must-analysis).
    fn u_solve(&self) -> Vec<Option<Us>> {
        let n = self.active.len();
        let mut entry: Vec<Option<Us>> = vec![None; n];
        if n == 0 {
            return entry;
        }
        entry[0] = Some(Us {
            full: true,
            v: BTreeSet::new(),
            va: BTreeSet::new(),
            on: true,
            fm: 0,
            tid: self.thread_index.into_iter().collect(),
        });
        let mut work = vec![0];
        while let Some(b) = work.pop() {
            let mut u = entry[b].clone().expect("reached");
            for (i, ins) in self.active[b].iter().enumerate() {
                self.u_transfer(b, i, ins, &mut u);
            }
            // A lane alone takes the "some lane" edge of an EXEC vote when it is active, the other when it is not.
            let exec_vote = self.active[b]
                .last()
                .map(|l| base_op(&l.op))
                .filter(|op| matches!(*op, "s_cbranch_execz" | "s_cbranch_execnz"))
                .and_then(|op| vote_edges(op, &self.raw_edges[b]))
                .filter(|(n, q)| n != q);
            for &s in &self.succ[b] {
                let mut u = u.clone();
                if let Some((n, _)) = exec_vote {
                    u.on = s == n;
                }
                let new = match &entry[s] {
                    None => u.clone(),
                    Some(o) => Us {
                        full: o.full && u.full,
                        v: o.v.intersection(&u.v).copied().collect(),
                        va: o.va.intersection(&u.va).copied().collect(),
                        on: o.on && u.on,
                        fm: o.fm & u.fm,
                        tid: o.tid.intersection(&u.tid).copied().collect(),
                    },
                };
                if entry[s].as_ref() != Some(&new) {
                    entry[s] = Some(new);
                    work.push(s);
                }
            }
        }
        entry
    }

    /// The `v_readfirstlane_b32` whose source VGPR holds one value in every lane of the wave (see the module
    /// documentation); the first one that does not is refused.
    fn uniform(&self, proof: &mut Proof) -> Result<(), String> {
        for (b, insns) in self.active.iter().enumerate() {
            let Some(mut u) = self.u_entry[b].clone() else {
                continue;
            };
            for (i, ins) in insns.iter().enumerate() {
                if base_op(&ins.op) == "v_readfirstlane_b32" {
                    let src = ins.args.get(1);
                    let mask = src.and_then(vregs).is_some_and(|mut r| {
                        r.any(|v| self.lanes.masks[b][i].contains_key(&MaskReg::V(v)))
                    });
                    // Every lane holds it; or every active lane does and a lane that is here alone is active (its
                    // wave then reads an active lane, with the same value).
                    let uni = src.and_then(vregs).is_some_and(|mut r| {
                        r.all(|v| u.v.contains(&v) || (u.on && u.va.contains(&v)))
                    });
                    // The thread index with every lane on: lane 0 of the wave holds this lane's less its number.
                    let thread = u.full
                        && matches!(src.map(|x| &x.kind), Some(Kind::Vgpr { r, n: 1 }) if u.tid.contains(r));
                    if uni {
                        proof.rfl.insert((b, i));
                    } else if thread {
                        proof.rfl_thread.insert((b, i));
                    } else if !mask {
                        self.bad(format!(
                            "v_readfirstlane_b32 at 0x{:x}: the source is not known to be the same in every lane",
                            ins.pc
                        ))?;
                    }
                }
                self.u_transfer(b, i, ins, &mut u);
            }
        }
        Ok(())
    }

    /// The accesses that conflict with an earlier one of the same barrier interval on some path of the wave
    /// (`Gen::x_memory_order`'s rule, with only `s_barrier` ordering memory).
    fn mem_conflicts(&self) -> usize {
        let n = self.active.len();
        let mut dirty_in = vec![0u8; n];
        let mut reached = vec![false; n];
        let mut found: BTreeSet<Pos> = BTreeSet::new();
        if n == 0 {
            return 0;
        }
        reached[0] = true;
        let mut work = vec![0];
        while let Some(b) = work.pop() {
            let mut d = dirty_in[b];
            for (i, ins) in self.active[b].iter().enumerate() {
                let m = opt::meta(&ins.op);
                if m.op == "s_barrier" {
                    d = 0;
                    continue;
                }
                let acc = m.x_mem.map(|(lds, r, w)| {
                    if lds {
                        (opt::LDS_R, opt::LDS_W, r, w)
                    } else {
                        (opt::MEM_R, opt::MEM_W, r, w)
                    }
                });
                let acc = acc.or(m.scratch.map(|(r, w)| (opt::MEM_R, opt::MEM_W, r, w)));
                if let Some((r_bit, w_bit, reads, writes)) = acc {
                    if d & w_bit != 0 || (writes && d & r_bit != 0) {
                        found.insert((b, i));
                    }
                    if reads {
                        d |= r_bit;
                    }
                    if writes {
                        d |= w_bit;
                    }
                }
            }
            for &s in &self.succ[b] {
                if !reached[s] || dirty_in[s] | d != dirty_in[s] {
                    reached[s] = true;
                    dirty_in[s] |= d;
                    work.push(s);
                }
            }
        }
        found.len()
    }
}

/// PL6 (Y2): the `v_readfirstlane_b32` the uniform-VGPR analysis proves for a wave that runs whole (the wave64
/// exchange emulation, where every invocation also takes the result): (the source holds one value in every lane
/// of the wave, or in every active lane with every lane on; the mesh thread index with every lane on).
pub fn uniform_rfl_whole_wave(
    blocks: &[Vec<Insn>],
    raw_edges: &[Vec<usize>],
    succ: &[Vec<usize>],
    lanes: &Analysis,
    scc_live: &BTreeSet<Pos>,
    thread_index: Option<u32>,
) -> (BTreeSet<Pos>, BTreeSet<Pos>) {
    let p = Prover::new(blocks, raw_edges, succ, lanes, scc_live, thread_index);
    let (mut uni, mut thread) = (BTreeSet::new(), BTreeSet::new());
    for (b, insns) in p.active.iter().enumerate() {
        let Some(mut u) = p.u_entry[b].clone() else {
            continue;
        };
        for (i, ins) in insns.iter().enumerate() {
            if base_op(&ins.op) == "v_readfirstlane_b32" {
                let src = ins.args.get(1);
                let mask = src.and_then(vregs).is_some_and(|mut r| {
                    r.any(|v| p.lanes.masks[b][i].contains_key(&MaskReg::V(v)))
                });
                let all = src.and_then(vregs).is_some_and(|mut r| {
                    r.all(|v| u.v.contains(&v) || (u.full && u.va.contains(&v)))
                });
                let tid = u.full
                    && matches!(src.map(|x| &x.kind), Some(Kind::Vgpr { r, n: 1 }) if u.tid.contains(r));
                if !mask && all {
                    uni.insert((b, i));
                } else if !mask && tid {
                    thread.insert((b, i));
                }
            }
            p.u_transfer(b, i, ins, &mut u);
        }
    }
    (uni, thread)
}

/// PL6 (Y2): the `v_readfirstlane_b32` positions reached with every lane of the wave on (the uniform analysis of
/// [`uniform_rfl_whole_wave`], thread index in `thread_index`).
pub fn rfl_exec_full(
    blocks: &[Vec<Insn>],
    raw_edges: &[Vec<usize>],
    succ: &[Vec<usize>],
    lanes: &Analysis,
    scc_live: &BTreeSet<Pos>,
    thread_index: Option<u32>,
) -> BTreeSet<Pos> {
    let p = Prover::new(blocks, raw_edges, succ, lanes, scc_live, thread_index);
    let mut full = BTreeSet::new();
    for (b, insns) in p.active.iter().enumerate() {
        let Some(mut u) = p.u_entry[b].clone() else {
            continue;
        };
        for (i, ins) in insns.iter().enumerate() {
            if base_op(&ins.op) == "v_readfirstlane_b32" && u.full {
                full.insert((b, i));
            }
            p.u_transfer(b, i, ins, &mut u);
        }
    }
    full
}

/// Everything that stands between a program and [`prove`] (with `Memory::RaceFree`): one line per vote or
/// first-lane read the prover refuses, where `prove` stops at the first. Empty when the program is proved. For
/// measuring which generalisation of the prover or which point emulation would free the most programs.
pub fn blockers(
    blocks: &[Vec<Insn>],
    raw_edges: &[Vec<usize>],
    succ: &[Vec<usize>],
    lanes: &Analysis,
    scc_live: &BTreeSet<Pos>,
    thread_index: Option<u32>,
) -> Vec<String> {
    let mut p = Prover::new(blocks, raw_edges, succ, lanes, scc_live, thread_index);
    p.all = Some(Default::default());
    let mut proof = Proof::default();
    let _ = p.votes(&mut proof);
    let _ = p.uniform(&mut proof);
    p.all.take().map(std::cell::RefCell::into_inner).unwrap_or_default()
}

/// The last check of a lane-local translation, before the module is assembled: no line may still ask the subgroup
/// (a ballot, a shuffle, a vote the generator emitted on its own, the subgroup lane). The capability flags the
/// native generator set along the way are cleared: the module declares no subgroup capability.
pub(crate) fn finish(g: &mut crate::gen::Gen) -> Result<(), crate::gen::Unsupported> {
    let left = g
        .blocks
        .iter()
        .chain(g.x.segs.values())
        .chain(std::iter::once(&g.body))
        .flatten()
        .find(|l| l.contains("OpGroupNonUniform") || l.contains("%sg_lane"));
    if let Some(l) = left {
        let what = l.trim().split(" = ").last().unwrap_or_default();
        return Err(crate::gen::Unsupported(format!(
            "lane-local: a subgroup operation is left ({})",
            what.split(' ').next().unwrap_or_default()
        )));
    }
    g.uses_subgroup = false;
    g.uses_vote = false;
    g.uses_ballot = false;
    g.uses_wave_bits = false;
    g.ps.uses_quad = false;
    g.uses_bcast_first = false;
    Ok(())
}

/// Ops that give one value in every lane when all lanes run them on operands that are the same in every lane:
/// pure functions of their explicit sources, and loads (one instruction reads one address once per lane).
const UNIFORM_OPS: [&str; 63] = [
    "v_mov_b32",
    "v_cvt_",
    "v_rcp_",
    "v_rsq_",
    "v_sqrt_",
    "v_mul_f",
    "v_mul_lo_",
    "v_mul_hi_",
    "v_mul_u32_u24",
    "v_mul_i32_i24",
    "v_add_nc_u32",
    "v_sub_nc_u32",
    "v_subrev_nc_u32",
    "v_add_f",
    "v_sub_f",
    "v_subrev_f",
    "v_and_b32",
    "v_or_b32",
    "v_xor_b32",
    "v_xnor_b32",
    "v_not_b32",
    "v_lshl_b32",
    "v_lshr_b32",
    "v_ashr_i32",
    "v_lshlrev_b32",
    "v_lshrrev_b32",
    "v_ashrrev_i32",
    "v_bfe_u32",
    "v_bfe_i32",
    "v_bfi_b32",
    "v_bfm_b32",
    "v_min_",
    "v_max_",
    "v_min3_",
    "v_max3_",
    "v_med3_",
    "v_floor_",
    "v_ceil_",
    "v_trunc_",
    "v_rndne_",
    "v_fract_",
    "v_add3_u32",
    "v_lshl_add_u32",
    "v_add_lshl_u32",
    "v_or3_b32",
    "v_xor3_b32",
    "v_and_or_b32",
    "v_xad_u32",
    "v_fma_f",
    "v_mad_i32_i24",
    "v_mad_u32_u24",
    "v_mad_f32",
    "v_pack_b32_f16",
    "v_sin_",
    "v_cos_",
    "v_exp_",
    "v_log_",
    "v_frexp_",
    "v_ldexp_",
    "v_bcnt_u32_b32",
    "buffer_load_",
    "tbuffer_load_",
    "image_load",
];

/// Proves that the program over `blocks` (with `raw_edges` = branch target then fall-through, `succ` their
/// deduplicated successors) runs the same with each lane alone as with its lanes in 64-lane waves, up to the
/// memory order `memory` allows. `Err` names the first thing that needs the other lanes.
pub fn prove(
    blocks: &[Vec<Insn>],
    raw_edges: &[Vec<usize>],
    succ: &[Vec<usize>],
    lanes: &Analysis,
    scc_live: &BTreeSet<Pos>,
    memory: Memory,
) -> Result<Proof, String> {
    prove_from(blocks, raw_edges, succ, lanes, scc_live, memory, None)
}

/// [`prove`] for a program that starts with its thread index (a wave-wide base plus the lane number) in VGPR
/// `thread_index`, as a mesh shader does in v5 (`assemble_vsms`).
pub fn prove_from(
    blocks: &[Vec<Insn>],
    raw_edges: &[Vec<usize>],
    succ: &[Vec<usize>],
    lanes: &Analysis,
    scc_live: &BTreeSet<Pos>,
    memory: Memory,
    thread_index: Option<u32>,
) -> Result<Proof, String> {
    let p = Prover::new(blocks, raw_edges, succ, lanes, scc_live, thread_index);
    let mut proof = Proof::default();
    p.votes(&mut proof)?;
    p.uniform(&mut proof)?;
    proof.mem_conflicts = p.mem_conflicts();
    proof.own_bits = p.own_bits.clone();
    if memory == Memory::Ordered && proof.mem_conflicts != 0 {
        return Err(format!(
            "{} memory accesses the wave orders between its lanes",
            proof.mem_conflicts
        ));
    }
    Ok(proof)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_line;
    use crate::lane_masks;
    use crate::w64_emulate_opt::scc_live_outs;

    /// Blocks from listing lines, with `raw_edges` as (branch target, fall-through).
    fn run(blocks: &[&[&str]], raw_edges: &[&[usize]], memory: Memory) -> Result<Proof, String> {
        run_from(blocks, raw_edges, memory, None)
    }

    fn run_from(
        blocks: &[&[&str]],
        raw_edges: &[&[usize]],
        memory: Memory,
        thread_index: Option<u32>,
    ) -> Result<Proof, String> {
        let mut pc = 0;
        let blocks: Vec<Vec<Insn>> = blocks
            .iter()
            .map(|b| {
                b.iter()
                    .map(|l| {
                        let mut i = parse_line(&format!("\t{l}")).expect("instruction");
                        i.pc = pc;
                        pc += 4;
                        i
                    })
                    .collect()
            })
            .collect();
        let raw: Vec<Vec<usize>> = raw_edges.iter().map(|e| e.to_vec()).collect();
        let succ: Vec<Vec<usize>> = raw
            .iter()
            .map(|e| {
                let mut v = e.clone();
                v.dedup();
                v
            })
            .collect();
        let refs: Vec<&[Insn]> = blocks.iter().map(Vec::as_slice).collect();
        let lanes = lane_masks::analyse(&refs, &succ, true);
        let live = scc_live_outs(&blocks, &succ);
        prove_from(&blocks, &raw, &succ, &lanes, &live, memory, thread_index)
    }

    const LOOP_HEAD: [&str; 5] = [
        "v_and_b32_e32 v5, 7, v0",
        "s_mov_b32 s11, 0",
        "s_mov_b64 s[20:21], exec",
        "s_mov_b64 s[24:25], exec",
        "v_mov_b32_e32 v4, v0",
    ];
    const LOOP_BODY: [&str; 6] = [
        "s_mov_b64 exec, s[24:25]",
        "v_add_nc_u32_e32 v4, 3, v4",
        "s_add_u32 s11, s11, 1",
        "v_cmpx_gt_u32_e32 s11, v5",
        "s_andn2_b64 s[24:25], s[24:25], exec",
        "s_cbranch_scc1 65530",
    ];

    #[test]
    fn a_loop_that_runs_while_a_lane_is_left_is_each_lanes_own_loop() {
        let exit = ["s_mov_b64 exec, s[20:21]", "v_add_nc_u32_e32 v4, 1, v4", "s_endpgm"];
        let p = run(&[&LOOP_HEAD, &LOOP_BODY, &exit], &[&[1], &[1, 2], &[]], Memory::Ordered).expect("proved");
        assert_eq!(p.votes, BTreeSet::from([(1, 4)]));
        assert_eq!(p.mem_conflicts, 0);
    }

    #[test]
    fn the_mask_a_loop_collects_its_leavers_in_keeps_the_bit_of_a_lane_that_left() {
        // s[26:27] |= (lanes leaving now): read after the loop. A lane that left earlier is off in the later
        // trips, so its bit stays what it was when it left.
        let head = ["s_mov_b64 s[26:27], 0", "s_mov_b64 s[20:21], exec", "s_mov_b64 s[24:25], exec", "s_mov_b32 s11, 0"];
        let body = [
            "s_mov_b64 exec, s[24:25]",
            "s_add_u32 s11, s11, 1",
            "v_cmpx_gt_u32_e32 s11, v5",
            "s_or_b64 s[26:27], s[26:27], exec",
            "s_andn2_b64 s[24:25], s[24:25], exec",
            "s_cbranch_scc1 65530",
        ];
        let exit = ["s_mov_b64 exec, s[20:21]", "v_cndmask_b32_e64 v4, 1, 2, s26", "s_endpgm"];
        run(&[&head, &body, &exit], &[&[1], &[1, 2], &[]], Memory::Ordered).expect("proved");
        // Overwritten each trip: the wave's last value, not the lane's.
        let body = [
            "s_mov_b64 exec, s[24:25]",
            "s_add_u32 s11, s11, 1",
            "v_cmpx_gt_u32_e32 s11, v5",
            "s_mov_b64 s[26:27], s[24:25]",
            "s_andn2_b64 s[24:25], s[24:25], exec",
            "s_cbranch_scc1 65530",
        ];
        let e = run(&[&head, &body, &exit], &[&[1], &[1, 2], &[]], Memory::Ordered).unwrap_err();
        assert!(e.contains("s26 written"), "{e}");
    }

    #[test]
    fn an_else_part_the_wave_jumps_over_is_run_by_the_lane_doing_nothing() {
        // if (c) { then } else { else }: the lanes that fail c jump to the else part at once. Their wave runs the
        // then part and jumps over the else part when no lane is left for it; a lane that is there alone (it was
        // off before the if) has its bit of s[18:19] 0 and runs the else part masked.
        let head = [
            "v_cmp_lt_f32_e64 s[18:19], 0, v13",
            "s_and_saveexec_b64 s[18:19], s[18:19]",
            "s_cbranch_execz 3",
        ];
        let then = [
            "v_min3_f32 v23, v23, v13, v11",
            "s_andn2_b64 s[18:19], s[18:19], exec",
            "s_cbranch_scc0 2",
        ];
        let els = ["s_mov_b64 exec, s[18:19]", "v_max_f32_e32 v19, v19, v14"];
        let after = ["s_mov_b64 exec, -1", "v_min_f32_e32 v23, s2, v23", "s_endpgm"];
        let edges: [&[usize]; 4] = [&[2, 1], &[3, 2], &[3], &[]];
        run(&[&head, &then, &els, &after], &edges, Memory::Ordered).expect("proved");
        // The else part sets a scalar read after it: the wave that jumped over it has the old one.
        let els = ["s_mov_b64 exec, s[18:19]", "s_mov_b32 s2, 7", "v_max_f32_e32 v19, v19, v14"];
        let e = run(&[&head, &then, &els, &after], &edges, Memory::Ordered).unwrap_err();
        assert!(e.contains("s2 written"), "{e}");
        // The then part rewrites the mask: its bit for the lane is no longer the one the lane holds.
        let then = [
            "v_min3_f32 v23, v23, v13, v11",
            "v_cmp_lt_f32_e64 s[18:19], 0, v11",
            "s_andn2_b64 s[18:19], s[18:19], exec",
            "s_cbranch_scc0 2",
        ];
        let els = ["s_mov_b64 exec, s[18:19]", "v_max_f32_e32 v19, v19, v14"];
        assert!(run(&[&head, &then, &els, &after], &edges, Memory::Ordered).is_err());
    }

    #[test]
    fn the_waves_trip_count_read_after_the_loop_needs_the_other_lanes() {
        // s11 is the longest lane's count: a lane that left early would hold its own.
        let exit = ["s_mov_b64 exec, s[20:21]", "v_add_nc_u32_e32 v4, s11, v4", "s_endpgm"];
        let e = run(&[&LOOP_HEAD, &LOOP_BODY, &exit], &[&[1], &[1, 2], &[]], Memory::Ordered).unwrap_err();
        assert!(e.contains("s11 written on a path the lane jumps over is live after it"), "{e}");
    }

    #[test]
    fn a_lane_left_on_by_the_exit_keeps_running_only_with_exec_restored() {
        // The lane that leaves is the one v_cmpx kept on; without the restore the wave has it off afterwards.
        let exit = ["v_add_nc_u32_e32 v4, 1, v4", "s_endpgm"];
        let e = run(&[&LOOP_HEAD, &LOOP_BODY, &exit], &[&[1], &[1, 2], &[]], Memory::Ordered).unwrap_err();
        assert!(e.contains("EXEC written on a path the lane jumps over is live after it"), "{e}");
    }

    #[test]
    fn an_if_region_is_skipped_by_the_lanes_that_are_off() {
        let head = [
            "v_cmp_gt_u32_e64 s[6:7], 9, v0",
            "s_and_saveexec_b64 s[8:9], s[6:7]",
            "s_cbranch_execz 2",
        ];
        let then = ["s_mov_b32 s16, 5", "v_add_nc_u32_e32 v4, s16, v4"];
        let join = ["s_or_b64 exec, exec, s[8:9]", "v_add_nc_u32_e32 v4, 1, v4", "s_endpgm"];
        let p = run(&[&head, &then, &join], &[&[2, 1], &[2], &[]], Memory::Ordered).expect("proved");
        assert!(p.branches.contains(&0));
        // The scalar the region wrote, read after it: the wave's value where one lane ran the region.
        let join = ["s_or_b64 exec, exec, s[8:9]", "v_add_nc_u32_e32 v4, s16, v4", "s_endpgm"];
        let e = run(&[&head, &then, &join], &[&[2, 1], &[2], &[]], Memory::Ordered).unwrap_err();
        assert!(e.contains("s16 written"), "{e}");
    }

    #[test]
    fn a_mask_merged_with_the_lanes_that_skipped_is_not_read_by_them() {
        // The compiler's merge of a mask computed in the region with "true" for the lanes that were off:
        // s[12:13] | ~EXEC. A lane that jumped over the region holds something else in s[12:13] and gets 1 too.
        let head = ["s_mov_b64 s[8:9], exec", "v_cmpx_gt_u32_e32 s2, v0", "s_cbranch_execz 2"];
        let region = ["v_cmp_ge_f32_e64 s12, 0, v12"];
        let join = [
            "s_orn2_b64 s[12:13], s[12:13], exec",
            "s_mov_b64 exec, s[8:9]",
            "v_cndmask_b32_e64 v0, 1, 2, s12",
            "s_endpgm",
        ];
        run(&[&head, &region, &join], &[&[2, 1], &[2], &[]], Memory::Ordered).expect("proved");
        // Read as it is, the lane's bit matters.
        let join = ["s_mov_b64 exec, s[8:9]", "v_cndmask_b32_e64 v0, 1, 2, s12", "s_endpgm"];
        let e = run(&[&head, &region, &join], &[&[2, 1], &[2], &[]], Memory::Ordered).unwrap_err();
        assert!(e.contains("s12 written"), "{e}");
    }

    #[test]
    fn an_early_exit_ends_the_lane_only_when_the_rest_leaves_it_off() {
        let head = ["v_cmpx_gt_u32_e32 s2, v0", "s_cbranch_execz 2"];
        let rest = ["v_add_nc_u32_e32 v4, 1, v4", "s_endpgm"];
        let end = ["s_endpgm"];
        run(&[&head, &rest, &end], &[&[2, 1], &[], &[]], Memory::Ordered).expect("proved");
        // The exit block turns every lane on again: the lane alone would run it, its wave never does.
        let end = ["s_mov_b64 exec, -1", "v_add_nc_u32_e32 v4, 1, v4", "s_endpgm"];
        let e = run(&[&head, &rest, &end], &[&[2, 1], &[], &[]], Memory::Ordered).unwrap_err();
        assert!(e.contains("the wave can end while the lane runs on"), "{e}");
    }

    #[test]
    fn a_first_lane_read_is_the_lanes_own_value_when_every_lane_holds_it() {
        let ok = [
            "v_mov_b32_e32 v1, s10",
            "buffer_load_format_xyzw v[4:7], v1, s[16:19], 0 idxen",
            "v_readfirstlane_b32 s11, v4",
            "v_cvt_f32_u32_e32 v2, s11",
            "v_readfirstlane_b32 s12, v2",
            "s_endpgm",
        ];
        let p = run(&[&ok], &[&[]], Memory::Ordered).expect("proved");
        assert_eq!(p.rfl, BTreeSet::from([(0, 2), (0, 4)]));
        // A lane's own value (v0 is the thread index).
        let e = run(&[&["v_readfirstlane_b32 s11, v0", "s_endpgm"]], &[&[]], Memory::Ordered).unwrap_err();
        assert!(e.contains("not known to be the same in every lane"), "{e}");
        // Written with some lanes off: the others keep what they had.
        let partial = [
            "v_cmpx_gt_u32_e32 s2, v0",
            "v_mov_b32_e32 v1, s10",
            "s_mov_b64 exec, -1",
            "v_readfirstlane_b32 s11, v1",
            "s_endpgm",
        ];
        let e = run(&[&partial], &[&[]], Memory::Ordered).unwrap_err();
        assert!(e.contains("not known to be the same in every lane"), "{e}");
        // Keeps part of what the register held.
        let keep = [
            "v_mov_b32_sdwa v1, s10 dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:WORD_0",
            "v_readfirstlane_b32 s11, v1",
            "s_endpgm",
        ];
        assert!(run(&[&keep], &[&[]], Memory::Ordered).is_err());
    }

    #[test]
    fn exec_restored_from_a_copy_taken_with_every_lane_on_is_every_lane_on() {
        let p = [
            "s_mov_b64 s[20:21], exec",
            "v_cmpx_gt_u32_e32 s2, v0",
            "v_add_nc_u32_e32 v4, 1, v4",
            "s_mov_b64 exec, s[20:21]",
            "v_mov_b32_e32 v1, s10",
            "v_readfirstlane_b32 s11, v1",
            "s_endpgm",
        ];
        let proof = run(&[&p], &[&[]], Memory::Ordered).expect("proved");
        assert_eq!(proof.rfl, BTreeSet::from([(0, 5)]));
        // The copy was overwritten: EXEC is whatever s[20:21] holds now.
        let p = [
            "s_mov_b64 s[20:21], exec",
            "v_cmpx_gt_u32_e32 s2, v0",
            "s_mov_b32 s20, 1",
            "s_mov_b64 exec, s[20:21]",
            "v_mov_b32_e32 v1, s10",
            "v_readfirstlane_b32 s11, v1",
            "s_endpgm",
        ];
        assert!(run(&[&p], &[&[]], Memory::Ordered).is_err());
    }

    #[test]
    fn a_first_lane_read_inside_a_region_reads_an_active_lane() {
        // The lanes that are off jumped over the region; the ones in it hold the value they all just wrote.
        let head = ["v_cmpx_gt_u32_e32 s2, v0", "s_cbranch_execz 3"];
        let region = ["v_cvt_f32_u32_e32 v1, s10", "v_readfirstlane_b32 s8, v1", "v_add_nc_u32_e32 v4, s8, v4"];
        let end = ["s_endpgm"];
        let p = run(&[&head, &region, &end], &[&[2, 1], &[2], &[]], Memory::Ordered).expect("proved");
        assert_eq!(p.rfl, BTreeSet::from([(1, 1)]));
        // Without the branch the lanes that are off are here too, with what they had in v1.
        let line = [
            "v_cmpx_gt_u32_e32 s2, v0",
            "v_cvt_f32_u32_e32 v1, s10",
            "v_readfirstlane_b32 s8, v1",
            "s_endpgm",
        ];
        assert!(run(&[&line], &[&[]], Memory::Ordered).is_err());
    }

    #[test]
    fn a_mesh_shaders_thread_index_read_with_every_lane_on_is_proved_apart() {
        let p = ["s_mov_b64 exec, -1", "v_readfirstlane_b32 s0, v5", "s_endpgm"];
        let proof = run_from(&[&p], &[&[]], Memory::Ordered, Some(5)).expect("proved");
        assert_eq!(proof.rfl_thread, BTreeSet::from([(0, 1)]));
        assert!(proof.rfl.is_empty());
        // Not a mesh shader: v5 is a lane's own value.
        assert!(run(&[&p], &[&[]], Memory::Ordered).is_err());
        // Changed, or read with some lanes off.
        let p = ["v_add_nc_u32_e32 v5, 1, v5", "v_readfirstlane_b32 s0, v5", "s_endpgm"];
        assert!(run_from(&[&p], &[&[]], Memory::Ordered, Some(5)).is_err());
        let p = ["v_cmpx_gt_u32_e32 s2, v0", "v_readfirstlane_b32 s0, v5", "s_endpgm"];
        assert!(run_from(&[&p], &[&[]], Memory::Ordered, Some(5)).is_err());
    }

    #[test]
    fn a_vcc_branch_on_a_compare_every_lane_agrees_on_is_no_vote() {
        // if (constant-buffer flag) { ... }: VCC is the same bit in every lane, so no lane parts from its wave,
        // whatever the block does.
        let head = [
            "v_mov_b32_e32 v1, s10",
            "v_cmp_eq_u32_e32 vcc_lo, 0, v1",
            "s_cbranch_vccnz 2",
        ];
        let then = ["v_add_nc_u32_e32 v4, 1, v4"];
        let join = ["v_add_nc_u32_e32 v4, 2, v4", "s_endpgm"];
        run(&[&head, &then, &join], &[&[2, 1], &[2], &[]], Memory::Ordered).expect("proved");
        // A compare of the lane's own value: the lanes that fail it would run the block's ops with their wave.
        let head = ["v_cmp_eq_u32_e32 vcc_lo, 0, v0", "s_cbranch_vccnz 2"];
        let e = run(&[&head, &then, &join], &[&[2, 1], &[2], &[]], Memory::Ordered).unwrap_err();
        assert!(e.contains("the lane may be active"), "{e}");
    }

    #[test]
    fn what_the_emulation_would_order_between_lanes_is_counted() {
        let p = [
            "buffer_load_format_x v1, v0, s[16:19], 0 idxen",
            "buffer_store_format_x v1, v0, s[20:23], 0 idxen",
            "s_endpgm",
        ];
        let e = run(&[&p], &[&[]], Memory::Ordered).unwrap_err();
        assert!(e.contains("1 memory accesses the wave orders between its lanes"), "{e}");
        assert_eq!(run(&[&p], &[&[]], Memory::RaceFree).expect("proved").mem_conflicts, 1);
        // The title's own barrier orders them.
        let p = [
            "buffer_load_format_x v1, v0, s[16:19], 0 idxen",
            "s_barrier",
            "buffer_store_format_x v1, v0, s[20:23], 0 idxen",
            "s_endpgm",
        ];
        assert_eq!(run(&[&p], &[&[]], Memory::Ordered).expect("proved").mem_conflicts, 0);
    }

    #[test]
    fn a_ballot_and_a_voted_select_need_the_other_lanes() {
        let ballot = ["v_cmp_gt_u32_e64 s[6:7], 9, v0", "s_bcnt1_i32_b64 s16, s[6:7]", "s_endpgm"];
        let e = run(&[&ballot], &[&[]], Memory::RaceFree).unwrap_err();
        assert!(e.contains("reads a whole lane mask"), "{e}");
        let select = [
            "v_cmp_gt_u32_e64 s[6:7], 9, v0",
            "s_and_b64 s[8:9], s[6:7], exec",
            "s_cselect_b32 s16, 5, 9",
            "s_endpgm",
        ];
        let e = run(&[&select], &[&[]], Memory::RaceFree).unwrap_err();
        assert!(e.contains("reads or rewrites SCC before the branch"), "{e}");
    }

    /// PL6 (Q3) RC_X_UNIFORM_RFL_CS (compute, no thread index): a readfirstlane of a VGPR filled from an SGPR is
    /// proved, one of the lane id is not. NOT BUILT when written (2026-11-30).
    #[test]
    fn the_compute_form_proves_a_scalar_copy_and_not_the_lane_id() {
        let src = [
            "s_mov_b32 s4, 7",
            "v_mov_b32_e32 v1, s4",
            "v_readfirstlane_b32 s2, v1",
            "v_readfirstlane_b32 s3, v0",
            "s_endpgm",
        ];
        let blocks: Vec<Vec<Insn>> = vec![src
            .iter()
            .enumerate()
            .map(|(k, l)| {
                let mut i = parse_line(&format!("\t{l}")).expect("instruction");
                i.pc = 4 * k;
                i
            })
            .collect()];
        let raw: Vec<Vec<usize>> = vec![vec![]];
        let refs: Vec<&[Insn]> = blocks.iter().map(Vec::as_slice).collect();
        let lanes = lane_masks::analyse(&refs, &raw, true);
        let live = scc_live_outs(&blocks, &raw);
        let (uni, tid) = uniform_rfl_whole_wave(&blocks, &raw, &raw, &lanes, &live, None);
        assert!(uni.contains(&(0, 2)), "{uni:?}");
        assert!(!uni.contains(&(0, 3)), "{uni:?}");
        assert!(tid.is_empty(), "{tid:?}");
    }
}

/// PL6 (Y2) the rule of a lane-local mesh assumption entry (`LaneLocal::assume`): `rfl-exchange@0xb8` -> `rfl-exchange`.
pub fn ll_rule(entry: &str) -> &str {
    let r = entry.split(['@', ':']).next().unwrap_or(entry);
    r.trim()
}

/// PL6 (Y2) the level 2 rules that are exact by construction (any input): the rest are assumptions.
/// execz-fallthrough: a lane with EXEC off runs a plain forward region doing nothing (its writes are EXEC-masked);
/// rfl-exchange: EXEC full in a run-once block, the wave's lane 0 value read from workgroup memory;
/// rfl-lds-const-order: the first lane's value of an LDS read at a constant address with no LDS write in between
/// (every lane reads the same word); rfl-uniform-test-idiom: a waterfall loop (each lane serves its own value);
/// bfm-constant: the same bits as the hardware; xch-shared-barrier, min-barriers (the note), local32-x4: layout.
pub const LL_EXACT_RULES: &[&str] = &[
    "execz-fallthrough",
    "rfl-exchange",
    "rfl-lds-const-order",
    "rfl-uniform-test-idiom",
    "bfm-constant",
    "vopc-sdst64",
    "xch-shared-barrier",
    "min-barriers",
    "local32-x4",
    // Not a rule: RC_MS_LL_LOCAL32 did not apply (the module is plain level 2).
    "local32-refused",
];
