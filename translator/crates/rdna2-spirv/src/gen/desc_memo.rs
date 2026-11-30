//! PL6 (Q3) RC_DESC_MEMO=1: a per-invocation memo of descriptor lookups (`desc_lookup`) whose T# or S# came from a
//! scalar load `s_load_dword{x4,x8,x16} s[d..], s[b:b+1], <imm>` in the same basic block.
//!
//! A lookup is the FNV-1a hash of the 8 descriptor words plus up to 8 probes of 9 loads each in the runtime's
//! descriptor map (binding 2). The giants call it inside their loops for descriptors the loop reloads every
//! iteration from the same table address: libgfx/lib_cs_01903 does 55 lookups per march step.
//!
//! The memo key is (base SGPR pair, byte offset, dwords), not the words. Exactness:
//! - The words in the registers at the lookup are the ones the load read at `base + offset` (the planner refuses a
//!   site when the destination or the base is written between the load and the lookup).
//! - The memo remembers the base value it was filled under; a different base value clears every key of that base
//!   (checked at each use, so no write of the base anywhere needs to be found).
//! - The bytes at `base + offset` do not change during the dispatch: the program has no buffer, global, flat,
//!   scratch or scalar store, no atomic and no cache invalidate (`writes_memory`). Image stores are allowed: they
//!   write images, not the descriptor tables the scalar loads read. (Another dispatch writing the table while this
//!   one runs is a race the console's scalar cache does not see either.)
//! - The descriptor map does not change during a dispatch (the runtime updates it between submissions; binding 2
//!   is `NonWritable`).
//!
//! Register keys (a descriptor not loaded in the lookup's block, e.g. an S# the loop reloads in another block)
//! are keyed by the words themselves: the memo keeps the words of its last lookup and hits when all of them are
//! equal (the lookup is a function of the words and the descriptor map, which does not change during the
//! dispatch). No store of the SGPRs needs to be tracked, and this holds for the wave64 emulation too.
//!
//! So a hit returns what the lookup would return. Only keys worth it get a memo: one looked up in a loop block, or
//! at two sites or more. Off (unset), no module changes.
use std::collections::{BTreeMap, HashMap};

use crate::ir::{base_op, Insn, Kind};

/// The most memo keys of one base pair (one validity word each).
pub const KEYS_PER_BASE: usize = 32;

/// One memoised descriptor: `n` dwords loaded from `base` SGPR pair + `off` bytes.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key {
    /// First SGPR of the base pair.
    pub base: u32,
    /// Byte offset of the descriptor's first dword.
    pub off: u64,
    /// Dwords looked up: 8 (T#) or 4 (S#).
    pub n: u32,
}

/// The planner's result.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    /// Memo keys, in order of first site: (key, base group, bit in the group's validity word).
    pub keys: Vec<(Key, usize, u32)>,
    /// Base SGPR pairs, one group each.
    pub bases: Vec<u32>,
    /// (block, instruction index, first SGPR, dwords) of a lookup -> index into `keys`.
    pub sites: HashMap<(usize, usize, u32, u32), usize>,
    /// Lookup sites seen (with a descriptor loaded in the same block).
    pub seen: usize,
    /// Of `seen`, those in loop blocks.
    pub in_loops: usize,
    /// Keys dropped by `KEYS_PER_BASE`.
    pub dropped: usize,
    /// Register keys: (first SGPR, dwords) of a descriptor not loaded in the lookup's block, keyed by the words
    /// (`%dmw<k>_<i>`); bit `k % 32` of validity word `k / 32` says the words are filled.
    pub reg_keys: Vec<(u32, u32)>,
    /// (block, instruction index, first SGPR, dwords) of a lookup -> index into `reg_keys`.
    pub reg_sites: HashMap<(usize, usize, u32, u32), usize>,
    /// PL6 (Q3) RC_DESC_MEMO_REG_DIRTY=1 (`set_reg_dirty`): SGPR -> the register keys that hold it. Every store to
    /// such an SGPR (`Gen::store_reg`) clears those keys' valid bits, so a hit is the valid bit alone, with no
    /// compare of the words (a loop-invariant key costs a bit test per trip). Empty: off (the word compare).
    pub reg_dirty: HashMap<u32, Vec<usize>>,
}

/// `RC_DESC_MEMO_REG_DIRTY=1`: register keys invalidated at each store to their SGPRs instead of compared word by
/// word (`Plan::reg_dirty`). NOT BUILT when written (2026-11-30).
pub fn reg_dirty_enabled() -> bool {
    pl6_env::var_os("RC_DESC_MEMO_REG_DIRTY").is_some_and(|v| v == "1")
}

/// Fills `p.reg_dirty` when every SGPR write of the program is one `store_reg` sees: no `s_movrel*` (a computed
/// register index) and no call or jump through a register (`may_write` gives `None` for those). The prologue's
/// stores of the user SGPRs come before any lookup, while every valid bit is still 0.
pub fn set_reg_dirty(p: &mut Plan, blocks: &[Vec<Insn>]) {
    if p.reg_keys.is_empty() || blocks.iter().flatten().any(|i| may_write(i).is_none()) {
        return;
    }
    for (k, &(first, n)) in p.reg_keys.iter().enumerate() {
        for r in first..first + n {
            p.reg_dirty.entry(r).or_default().push(k);
        }
    }
}

/// `RC_DESC_MEMO_ROUNDS=1`: the memo (address keys) for barrier-round programs too (`translate::plan_desc_memo`).
pub fn rounds_enabled() -> bool {
    pl6_env::var_os("RC_DESC_MEMO_ROUNDS").is_some_and(|v| v == "1")
}

/// `RC_DESC_MEMO`: unset or 0 off, anything else on.
pub fn enabled() -> bool {
    pl6_env::var("RC_DESC_MEMO").is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0")
}

/// An instruction that writes memory a scalar load could read, or makes a later scalar load see new data.
pub fn writes_memory(op: &str) -> bool {
    let op = base_op(op);
    const STORES: [&str; 9] = [
        "buffer_store",
        "tbuffer_store",
        "global_store",
        "flat_store",
        "scratch_store",
        "s_store",
        "s_buffer_store",
        "s_scratch_store",
        "s_atc",
    ];
    const INVALIDATES: [&str; 6] =
        ["s_dcache_inv", "s_dcache_wb", "s_gl1_inv", "buffer_gl0_inv", "buffer_gl1_inv", "buffer_wbinvl1"];
    STORES.iter().chain(INVALIDATES.iter()).any(|p| op.starts_with(p))
        || op.contains("atomic")
        || op.starts_with("s_dcache_discard")
}

/// Blocks on a cycle of `succ` (a strongly connected component with an edge inside it).
pub fn loop_blocks(succ: &[Vec<usize>]) -> Vec<bool> {
    // Iterative Tarjan.
    let n = succ.len();
    let (mut index, mut low, mut on) = (vec![usize::MAX; n], vec![0; n], vec![false; n]);
    let (mut stack, mut next, mut out) = (Vec::new(), 0usize, vec![false; n]);
    for root in 0..n {
        if index[root] != usize::MAX {
            continue;
        }
        let mut work = vec![(root, 0usize)];
        while let Some(&mut (v, ref mut i)) = work.last_mut() {
            if *i == 0 && index[v] == usize::MAX {
                index[v] = next;
                low[v] = next;
                next += 1;
                stack.push(v);
                on[v] = true;
            }
            if let Some(&w) = succ[v].get(*i) {
                *i += 1;
                if w >= n {
                    continue;
                }
                if index[w] == usize::MAX {
                    work.push((w, 0));
                } else if on[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }
            work.pop();
            if let Some(&(p, _)) = work.last() {
                low[p] = low[p].min(low[v]);
            }
            if low[v] == index[v] {
                let mut comp = Vec::new();
                loop {
                    let w = stack.pop().expect("tarjan stack");
                    on[w] = false;
                    comp.push(w);
                    if w == v {
                        break;
                    }
                }
                let cyclic = comp.len() > 1 || succ[v].contains(&v);
                for w in comp {
                    out[w] = cyclic;
                }
            }
        }
    }
    out
}

/// The byte offset of a scalar load's immediate (`null` or absent = 0); `None` for an SGPR offset.
fn load_offset(ins: &Insn) -> Option<u64> {
    match ins.args.get(2).map(|a| &a.kind) {
        None => Some(0),
        Some(Kind::Imm(v)) if *v >= 0 => Some(*v as u64),
        Some(Kind::Special(s)) if s == "null" => Some(0),
        _ => None,
    }
}

/// Dwords of `s_load_dword[xN]`.
fn load_dwords(op: &str) -> Option<u32> {
    let rest = op.strip_prefix("s_load_dword")?;
    match rest {
        "" => Some(1),
        "x2" => Some(2),
        "x4" => Some(4),
        "x8" => Some(8),
        "x16" => Some(16),
        _ => None,
    }
}

/// VOP3b forms whose operand 1 is an SGPR destination (carry out, `v_div_scale`'s VCC, 64-bit mad carry).
fn sdst_in_operand1(op: &str) -> bool {
    op.contains("_co_") || op.starts_with("v_div_scale") || op.starts_with("v_mad_u64") || op.starts_with("v_mad_i64")
}

/// SGPRs an instruction may write: operand 0's SGPRs, and operand 1's for the VOP3b forms (`sdst_in_operand1`);
/// every SGPR destination in the ISA is one of these (SOP*, SMEM, v_readlane, VOPC e64). `None` for "any"
/// (`s_movreld`, calls).
fn may_write(ins: &Insn) -> Option<Vec<u32>> {
    let op = base_op(&ins.op);
    if op.starts_with("s_movrel") || op.starts_with("s_swappc") || op.starts_with("s_setpc") || op.starts_with("s_call")
    {
        return None;
    }
    let mut out = Vec::new();
    let dsts = if sdst_in_operand1(op) { 2 } else { 1 };
    for a in ins.args.iter().take(dsts) {
        if let Kind::Sgpr { r, n } = a.kind {
            out.extend(r..r + n);
        }
    }
    Some(out)
}

/// The memo plan of a program's blocks; `None` when it has no key. Address keys need a program that does not write
/// memory (`writes_memory`); register keys need no `s_movrel*` (an SGPR write `emit` could not see by name).
pub fn plan(blocks: &[Vec<Insn>], succ: &[Vec<usize>]) -> Option<Plan> {
    let all = || blocks.iter().flatten();
    let address_ok = !all().any(|i| writes_memory(&i.op));
    let looped = loop_blocks(succ);
    // (block, index, first, n, address key, in loop)
    let mut found: Vec<(usize, usize, u32, u32, Option<Key>, bool)> = Vec::new();
    for (b, blk) in blocks.iter().enumerate() {
        // SGPR -> (base, byte offset of this dword), from a load earlier in this block.
        let mut def: HashMap<u32, (u32, u64)> = HashMap::new();
        for (k, ins) in blk.iter().enumerate() {
            let op = base_op(&ins.op);
            if op.starts_with("image_") {
                for a in ins.args.iter().skip(2) {
                    let Kind::Sgpr { r, n } = a.kind else { continue };
                    // `desc_lookup_sgpr` asks 8 dwords of a T# and 4 of an S#.
                    let want = if n >= 8 { 8u32 } else { 4 };
                    if n < want {
                        continue;
                    }
                    let key = def.get(&r).copied().and_then(|(base, off)| {
                        let whole = (0..want).all(|i| def.get(&(r + i)) == Some(&(base, off + 4 * u64::from(i))));
                        (whole && address_ok).then_some(Key { base, off, n: want })
                    });
                    found.push((b, k, r, want, key, looped[b]));
                }
            }
            let Some(writes) = may_write(ins) else {
                def.clear();
                continue;
            };
            def.retain(|r, (base, _)| !writes.iter().any(|w| w == r || *w == *base || *w == *base + 1));
            if let (Some(n), Some(off), Some(Kind::Sgpr { r: base, n: 2 }), Some(Kind::Sgpr { r: d, .. })) = (
                load_dwords(op),
                load_offset(ins),
                ins.args.get(1).map(|a| a.kind.clone()),
                ins.args.first().map(|a| a.kind.clone()),
            ) {
                // A load into its own base: the words came from the old base value.
                if !(d..d + n).any(|x| x == base || x == base + 1) {
                    for i in 0..n {
                        def.insert(d + i, (base, off + 4 * u64::from(i)));
                    }
                }
            }
        }
    }
    let mut plan = Plan {
        seen: found.iter().filter(|f| f.4.is_some()).count(),
        in_loops: found.iter().filter(|f| f.4.is_some() && f.5).count(),
        ..Plan::default()
    };
    // Worth a memo: looked up in a loop block, or at two sites or more.
    let mut uses: BTreeMap<(Option<Key>, u32, u32), (usize, bool)> = BTreeMap::new();
    let ukey = |f: &(usize, usize, u32, u32, Option<Key>, bool)| match &f.4 {
        Some(k) => (Some(k.clone()), 0, 0),
        None => (None, f.2, f.3),
    };
    for f in &found {
        let u = uses.entry(ukey(f)).or_default();
        u.0 += 1;
        u.1 |= f.5;
    }
    let mut ids: HashMap<Key, usize> = HashMap::new();
    let mut reg_ids: HashMap<(u32, u32), usize> = HashMap::new();
    let mut per_base: HashMap<u32, (usize, u32)> = HashMap::new();
    for f in &found {
        let (count, in_loop) = uses[&ukey(f)];
        if !(in_loop || count >= 2) {
            continue;
        }
        let Some(key) = &f.4 else {
            let id = *reg_ids.entry((f.2, f.3)).or_insert_with(|| {
                plan.reg_keys.push((f.2, f.3));
                plan.reg_keys.len() - 1
            });
            plan.reg_sites.insert((f.0, f.1, f.2, f.3), id);
            continue;
        };
        let id = if let Some(&id) = ids.get(key) {
            id
        } else {
            let next_group = plan.bases.len();
            let g = per_base.entry(key.base).or_insert((next_group, 0));
            if g.0 == next_group {
                plan.bases.push(key.base);
            }
            if g.1 as usize >= KEYS_PER_BASE {
                plan.dropped += 1;
                ids.insert(key.clone(), usize::MAX);
                continue;
            }
            let (group, bit) = (g.0, g.1);
            g.1 += 1;
            plan.keys.push((key.clone(), group, bit));
            ids.insert(key.clone(), plan.keys.len() - 1);
            plan.keys.len() - 1
        };
        if id != usize::MAX {
            plan.sites.insert((f.0, f.1, f.2, f.3), id);
        }
    }
    (!plan.keys.is_empty() || !plan.reg_keys.is_empty()).then_some(plan)
}

/// A memo site: an address key (index into `Plan::keys`) or a register key (index into `Plan::reg_keys`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Memo {
    /// Keyed by the load's base pair and offset.
    Address(usize),
    /// Keyed by the SGPRs holding the descriptor.
    Register(usize),
}

impl super::Gen {
    /// The memo's `Function` variables: per base group the base value and validity word, per address key its
    /// index; per 32 register keys a validity word, per register key its index and its words.
    pub fn desc_memo_vars(&self, out: &mut Vec<String>) {
        let Some(p) = &self.desc_memo else { return };
        for g in 0..p.bases.len() {
            out.push(format!("%dmb_lo{g} = OpVariable %_ptr_Function_uint Function %c0"));
            out.push(format!("%dmb_hi{g} = OpVariable %_ptr_Function_uint Function %c0"));
            out.push(format!("%dmv{g} = OpVariable %_ptr_Function_uint Function %c0"));
        }
        for k in 0..p.keys.len() {
            out.push(format!("%dmk{k} = OpVariable %_ptr_Function_uint Function %c0"));
        }
        for w in 0..p.reg_keys.len().div_ceil(32) {
            out.push(format!("%dmrv{w} = OpVariable %_ptr_Function_uint Function %c0"));
        }
        for (k, &(_, n)) in p.reg_keys.iter().enumerate() {
            out.push(format!("%dmr{k} = OpVariable %_ptr_Function_uint Function %c0"));
            for i in 0..n {
                out.push(format!("%dmw{k}_{i} = OpVariable %_ptr_Function_uint Function %c0"));
            }
        }
    }

    /// The memo of the lookup of `n` dwords at SGPR `r` by the instruction being translated.
    pub(super) fn desc_memo_key(&self, r: u32, n: u32) -> Option<Memo> {
        let p = self.desc_memo.as_ref()?;
        let (b, i) = self.cur_insn;
        p.sites
            .get(&(b, i, r, n))
            .map(|&k| Memo::Address(k))
            .or_else(|| p.reg_sites.get(&(b, i, r, n)).map(|&k| Memo::Register(k)))
    }

    /// RC_DESC_MEMO_REG_DIRTY: a store to SGPR `r` clears the valid bits of the register keys holding it.
    pub(super) fn desc_memo_dirty(&mut self, r: u32) {
        let Some(keys) = self.desc_memo.as_ref().and_then(|p| p.reg_dirty.get(&r)).cloned() else { return };
        let mut words: BTreeMap<usize, u32> = BTreeMap::new();
        for k in keys {
            *words.entry(k / 32).or_default() |= 1u32 << (k % 32);
        }
        for (w, bits) in words {
            let (old, new) = (self.tmp(), self.tmp());
            let keep = self.cu(!bits);
            self.emit(format!("{old} = OpLoad %uint %dmrv{w}"));
            self.emit(format!("{new} = OpBitwiseAnd %uint {old} {keep}"));
            self.emit(format!("OpStore %dmrv{w} {new}"));
        }
    }

    /// The memoised lookup (`desc_memo_key`); the miss path runs `desc_lookup_raw` on the words in SGPRs `r..r+n`
    /// (padded to 8 with `0xFFFFFFFF`). The invocation's own result: the caller makes it the wave's.
    pub(super) fn desc_memo_lookup(&mut self, memo: Memo, r: u32, n: u32) -> String {
        self.desc_memo_used = true;
        let c0 = self.cu(0);
        // (validity variable, validity value, result variable, bit, the words and their memo variables when the
        // key is the words)
        let (valid_var, vm2, res_var, bit, by_words) = match memo {
            Memo::Address(k) => {
                let (key, group, bit) = self.desc_memo.as_ref().expect("plan").keys[k].clone();
                let blo = self.load_reg(super::File::Sgpr, key.base);
                let bhi = self.load_reg(super::File::Sgpr, key.base + 1);
                let (mlo, mhi, slo, shi, same, vm, vm2) =
                    (self.tmp(), self.tmp(), self.tmp(), self.tmp(), self.tmp(), self.tmp(), self.tmp());
                self.emit(format!("{mlo} = OpLoad %uint %dmb_lo{group}"));
                self.emit(format!("{mhi} = OpLoad %uint %dmb_hi{group}"));
                self.emit(format!("{slo} = OpIEqual %bool {blo} {mlo}"));
                self.emit(format!("{shi} = OpIEqual %bool {bhi} {mhi}"));
                self.emit(format!("{same} = OpLogicalAnd %bool {slo} {shi}"));
                self.emit(format!("{vm} = OpLoad %uint %dmv{group}"));
                // Another base value: every key of this base is stale.
                self.emit(format!("{vm2} = OpSelect %uint {same} {vm} {c0}"));
                self.emit(format!("OpStore %dmb_lo{group} {blo}"));
                self.emit(format!("OpStore %dmb_hi{group} {bhi}"));
                (format!("%dmv{group}"), vm2, format!("%dmk{k}"), bit, None)
            }
            Memo::Register(k) => {
                // RC_DESC_MEMO_REG_DIRTY: the valid bit alone (cleared by `store_reg`); the words load on a miss.
                let dirty = !self.desc_memo.as_ref().expect("plan").reg_dirty.is_empty();
                let words: Option<Vec<String>> =
                    (!dirty).then(|| (0..n).map(|i| self.load_reg(super::File::Sgpr, r + i)).collect());
                let vm = self.tmp();
                self.emit(format!("{vm} = OpLoad %uint %dmrv{}", k / 32));
                (format!("%dmrv{}", k / 32), vm, format!("%dmr{k}"), (k % 32) as u32, words.map(|w| (k, w)))
            }
        };
        let cbit = self.cu(1 << bit);
        let (and, valid) = (self.tmp(), self.tmp());
        self.emit(format!("{and} = OpBitwiseAnd %uint {vm2} {cbit}"));
        self.emit(format!("{valid} = OpINotEqual %bool {and} {c0}"));
        // A register key hits only when every word equals the one its last lookup used.
        let hit = match &by_words {
            None => valid,
            Some((k, words)) => {
                let mut acc = valid;
                for (i, w) in words.iter().enumerate() {
                    let (m, e, a) = (self.tmp(), self.tmp(), self.tmp());
                    self.emit(format!("{m} = OpLoad %uint %dmw{k}_{i}"));
                    self.emit(format!("{e} = OpIEqual %bool {w} {m}"));
                    self.emit(format!("{a} = OpLogicalAnd %bool {acc} {e}"));
                    acc = a;
                }
                acc
            }
        };
        let (miss, merge) = (format!("{}_dm_miss", self.tmp()), format!("{}_dm_end", self.tmp()));
        self.emit(format!("OpSelectionMerge {merge} None"));
        self.emit(format!("OpBranchConditional {hit} {merge} {miss}"));
        self.emit(format!("{miss} = OpLabel"));
        let mut words: Vec<String> = match &by_words {
            Some((_, w)) => w.clone(),
            None => (0..n).map(|i| self.load_reg(super::File::Sgpr, r + i)).collect(),
        };
        if let Some((k, _)) = &by_words {
            for (i, w) in words.iter().enumerate() {
                self.emit(format!("OpStore %dmw{k}_{i} {w}"));
            }
        }
        while words.len() < 8 {
            words.push(self.cu(0xFFFF_FFFF));
        }
        let idx = self.desc_lookup_raw(&words);
        self.emit(format!("OpStore {res_var} {idx}"));
        let set = self.tmp();
        self.emit(format!("{set} = OpBitwiseOr %uint {vm2} {cbit}"));
        self.emit(format!("OpStore {valid_var} {set}"));
        self.emit(format!("OpBranch {merge}"));
        self.emit(format!("{merge} = OpLabel"));
        let res = self.tmp();
        self.emit(format!("{res} = OpLoad %uint {res_var}"));
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_line;

    fn block(lines: &[&str]) -> Vec<Insn> {
        lines.iter().map(|l| parse_line(l).unwrap_or_else(|| panic!("parse {l}"))).collect()
    }

    #[test]
    fn switch_text() {
        // Read through the environment only; the parse rule is the one `enabled` uses.
        let on = |v: &str| !v.trim().is_empty() && v.trim() != "0";
        assert!(on("1") && on("yes") && !on("0") && !on(" "));
    }

    #[test]
    fn memory_writers() {
        for op in ["buffer_store_dword", "global_store_dwordx4", "s_store_dword", "buffer_atomic_add",
            "image_atomic_add", "global_atomic_cmpswap_x2", "s_dcache_inv", "buffer_gl1_inv", "s_buffer_store_dword"]
        {
            assert!(writes_memory(op), "{op}");
        }
        for op in ["image_store", "image_sample_lz", "s_load_dwordx8", "ds_write_b32", "buffer_load_dword",
            "v_add_f32_e32"]
        {
            assert!(!writes_memory(op), "{op}");
        }
    }

    #[test]
    fn loops() {
        // 0 -> 1 -> 2 -> 1, 2 -> 3; 3 -> 3 (self loop); 4 alone.
        let succ = vec![vec![1], vec![2], vec![1, 3], vec![3, 4], vec![]];
        assert_eq!(loop_blocks(&succ), vec![false, true, true, true, false]);
        assert_eq!(loop_blocks(&[vec![]]), vec![false]);
    }

    const LOAD_T: &str = "s_load_dwordx8 s[80:87], s[10:11], 0x540";
    const LOAD_S: &str = "s_load_dwordx4 s[48:51], s[8:9], null";
    const SAMPLE: &str = "image_sample_lz v[97:99], v[80:81], s[80:87], s[48:51] dmask:0x7 dim:SQ_RSRC_IMG_2D";

    #[test]
    fn loop_site_gets_a_key() {
        let blocks = vec![block(&[LOAD_S]), block(&[LOAD_T, SAMPLE]), block(&["s_endpgm"])];
        let succ = vec![vec![1], vec![1, 2], vec![]];
        let p = plan(&blocks, &succ).expect("plan");
        // T# from the loop block: an address key. The S# was loaded in another block: a register key.
        assert_eq!(p.keys, vec![(Key { base: 10, off: 0x540, n: 8 }, 0, 0)]);
        assert_eq!(p.sites.get(&(1, 1, 80, 8)), Some(&0));
        assert_eq!(p.sites.len(), 1);
        assert_eq!((p.seen, p.in_loops), (1, 1));
        assert_eq!(p.reg_keys, vec![(48, 4)]);
        assert_eq!(p.reg_sites.get(&(1, 1, 48, 4)), Some(&0));
    }

    #[test]
    fn straight_line_needs_two_sites() {
        let one = vec![block(&[LOAD_T, LOAD_S, SAMPLE, "s_endpgm"])];
        assert!(plan(&one, &[vec![]]).is_none());
        let two = vec![block(&[LOAD_T, LOAD_S, SAMPLE, "s_mov_b32 s80, 0", LOAD_T, SAMPLE, "s_endpgm"])];
        let p = plan(&two, &[vec![]]).expect("plan");
        // The T# twice (same key), the S# twice (still loaded): two keys, four sites.
        assert_eq!(p.keys.len(), 2);
        assert_eq!(p.sites.len(), 4);
        assert_eq!(p.bases, vec![10, 8]);
        assert!(p.reg_keys.is_empty());
        // Twice from registers loaded elsewhere, outside loops: a register key.
        let b = vec![block(&[LOAD_T, LOAD_S]), block(&[SAMPLE]), block(&[SAMPLE, "s_endpgm"])];
        let p = plan(&b, &[vec![1], vec![2], vec![]]).expect("plan");
        assert_eq!(p.reg_keys, vec![(80, 8), (48, 4)]);
        assert_eq!(p.reg_sites.len(), 4);
    }

    /// The address keys of a one-block loop `[LOAD_T, between, SAMPLE]`.
    fn address_keys(between: &str) -> usize {
        let b = vec![block(&[LOAD_T, between, SAMPLE])];
        plan(&b, &[vec![0]]).map_or(0, |p| p.keys.len())
    }

    #[test]
    fn writes_between_load_and_use_refuse() {
        // The descriptor register itself.
        assert_eq!(address_keys("s_mov_b32 s83, 0"), 0);
        // The base pair.
        assert_eq!(address_keys("s_add_u32 s10, s10, 16"), 0);
        // A VOP3b SGPR destination in operand 1.
        assert_eq!(address_keys("v_add_co_u32 v1, s[84:85], v1, v2"), 0);
        // s_movreld: any SGPR. The words still key a register memo (compared at the use).
        assert_eq!(address_keys("s_movreld_b32 s0, s1"), 0);
        let b = vec![block(&[LOAD_T, "s_movreld_b32 s0, s1", SAMPLE])];
        assert_eq!(plan(&b, &[vec![0]]).expect("plan").reg_keys.len(), 2);
        // A read is fine, and so is a write elsewhere.
        assert_eq!(address_keys("v_mul_f32_e32 v1, s80, v1"), 1);
        assert_eq!(address_keys("s_mov_b32 s12, 0"), 1);
    }

    #[test]
    fn stores_refuse_address_keys() {
        let b = vec![block(&[LOAD_T, SAMPLE, "buffer_store_dword v1, off, s[0:3], 0"])];
        let p = plan(&b, &[vec![0]]).expect("plan");
        assert!(p.keys.is_empty());
        // The registers still key a memo: (80, 8) and (48, 4).
        assert_eq!(p.reg_keys.len(), 2);
        let b = vec![block(&[LOAD_T, SAMPLE, "image_store v[1:4], v[5:6], s[80:87] dmask:0xf dim:SQ_RSRC_IMG_2D"])];
        assert_eq!(plan(&b, &[vec![0]]).expect("plan").keys.len(), 1);
    }

    #[test]
    fn x16_load_and_offset_inside() {
        let b = vec![block(&[
            "s_load_dwordx16 s[72:87], s[8:9], 0x160",
            "image_store v[68:70], [v5, v6, v61], s[80:87] dmask:0x7 dim:SQ_RSRC_IMG_3D unorm",
            "image_store v[64:67], [v5, v6, v61], s[72:79] dmask:0xf dim:SQ_RSRC_IMG_3D unorm",
        ])];
        let p = plan(&b, &[vec![0]]).expect("plan");
        let keys: Vec<&Key> = p.keys.iter().map(|k| &k.0).collect();
        assert!(keys.contains(&&Key { base: 8, off: 0x180, n: 8 }));
        assert!(keys.contains(&&Key { base: 8, off: 0x160, n: 8 }));
    }

    #[test]
    fn load_into_own_base_is_no_source() {
        let b = vec![block(&["s_load_dwordx8 s[8:15], s[8:9], 0x0", SAMPLE.replace("s[80:87]", "s[8:15]").as_str()])];
        assert!(plan(&b, &[vec![0]]).expect("plan").keys.is_empty());
    }

    #[test]
    fn keys_per_base_cap() {
        let mut lines: Vec<String> = Vec::new();
        for i in 0..(KEYS_PER_BASE as u32 + 3) {
            lines.push(format!("s_load_dwordx8 s[80:87], s[10:11], {:#x}", 0x100 + 0x20 * i));
            lines.push("image_load v1, v[2:3], s[80:87] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm".into());
        }
        let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
        let p = plan(&[block(&refs)], &[vec![0]]).expect("plan");
        assert_eq!(p.keys.len(), KEYS_PER_BASE);
        assert_eq!(p.dropped, 3);
        assert_eq!(p.sites.len(), KEYS_PER_BASE);
    }

    /// PL6 (Q3) RC_DESC_MEMO_REG_DIRTY: every SGPR of a register key maps to it; a computed register write (s_movrel)
    /// leaves the map empty (the word compare stays). NOT BUILT when written (2026-11-30).
    #[test]
    fn reg_dirty_maps_each_key_register() {
        let b = vec![block(&[LOAD_T, LOAD_S]), block(&[SAMPLE]), block(&[SAMPLE, "s_endpgm"])];
        let mut p = plan(&b, &[vec![1], vec![2], vec![]]).expect("plan");
        set_reg_dirty(&mut p, &b);
        assert_eq!(p.reg_dirty.len(), 12);
        assert_eq!(p.reg_dirty.get(&80), Some(&vec![0]));
        assert_eq!(p.reg_dirty.get(&87), Some(&vec![0]));
        assert_eq!(p.reg_dirty.get(&51), Some(&vec![1]));
        assert!(p.reg_dirty.get(&88).is_none());
        let m = vec![block(&[LOAD_T, LOAD_S, "s_movreld_b32 s0, s1"]), block(&[SAMPLE]), block(&[SAMPLE, "s_endpgm"])];
        let mut p = plan(&m, &[vec![1], vec![2], vec![]]).expect("plan");
        set_reg_dirty(&mut p, &m);
        assert!(p.reg_dirty.is_empty());
    }
}
