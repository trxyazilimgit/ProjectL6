//! Beyond Python: shared functions for repeated instruction expansions (`translate::Options::outline`).
//!
//! The generator brackets the lines of every source instruction with the marker comments [`BEGIN`] and [`END`]
//! (`Gen::outline_marks`). This pass looks at each bracketed range of `%main` and, when the same range (up to the
//! names of its values and of the registers it touches) occurs at several places, moves one copy into a module
//! function and replaces every occurrence with a call:
//!
//! * a value of `%main` the range reads (an SSA id defined before it) becomes a parameter;
//! * a register (a `Function`-storage pointer of `%main`, e.g. `%reg_v12`, only ever loaded and stored in the range)
//!   becomes a local variable of the function: its old value is passed in (unless the range's first, unconditional
//!   access stores it) and its final value is returned and stored back after the call;
//! * a value the range defines and later code reads is returned, under its old name;
//! * the label of the range's last block, which later `OpPhi`s may name as a predecessor, is renamed to the label
//!   of the block the range starts in (where the call now is).
//!
//! The function's body is the range's own text with renamed ids, so it computes the same values in the same order:
//! registers are private to the invocation, and every memory access, image access and helper call stays in program
//! order. Ranges that branch out, return, kill, synchronise, use subgroup or atomic operations, touch workgroup
//! memory, declare variables or would pass pointers or image handles are left alone. Only ranges of at least
//! `min_insns` instructions that occur twice or more and save words overall become functions.
//!
//! The pass ends with no marker left in the text, whether it outlined anything or not ([`strip_marks`]).

use std::collections::{HashMap, HashSet};

/// The comment line the generator emits before an instruction's lines.
pub const BEGIN: &str = "; @x";

fn is_begin(t: &str) -> bool {
    t.starts_with(BEGIN)
}
/// The comment line the generator emits after an instruction's lines.
pub const END: &str = "; @e";

/// The text without the marker lines.
pub fn strip_marks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for (i, line) in text.split('\n').enumerate() {
        let t = line.trim();
        if is_begin(t) || t == END {
            continue;
        }
        if i > 0 && !out.is_empty() {
            out.push('\n');
        }
        out.push_str(line);
    }
    out
}

/// One parsed instruction line.
#[derive(Clone, Debug, Default)]
struct Line<'a> {
    res: Option<&'a str>,
    op: &'a str,
    /// Operands after the opcode (the result type first, when the instruction has one).
    ops: Vec<&'a str>,
}

fn parse(line: &str) -> Option<Line<'_>> {
    let t = line.trim();
    if t.is_empty() || t.starts_with(';') {
        return None;
    }
    let mut it = t.split_whitespace();
    let first = it.next()?;
    let (res, op) = if first.starts_with('%') {
        if it.next() != Some("=") {
            return None;
        }
        (Some(first), it.next()?)
    } else {
        (None, first)
    };
    Some(Line { res, op, ops: it.collect() })
}

/// Opcodes a shared function may not contain (control leaving the range, synchronisation, cross-invocation
/// operations, declarations).
fn forbidden(op: &str) -> bool {
    matches!(
        op,
        "OpReturn"
            | "OpReturnValue"
            | "OpKill"
            | "OpTerminateInvocation"
            | "OpDemoteToHelperInvocation"
            | "OpDemoteToHelperInvocationEXT"
            | "OpUnreachable"
            | "OpControlBarrier"
            | "OpMemoryBarrier"
            | "OpVariable"
            | "OpFunctionParameter"
            | "OpFunction"
            | "OpFunctionEnd"
            | "OpEmitVertex"
            | "OpEndPrimitive"
            | "OpEmitStreamVertex"
            | "OpEndStreamPrimitive"
            | "OpSetMeshOutputsEXT"
            | "OpEmitMeshTasksEXT"
            | "OpBeginInvocationInterlockEXT"
            | "OpEndInvocationInterlockEXT"
            | "OpIsHelperInvocationEXT"
            | "OpReadClockKHR"
            | "OpCopyMemory"
            | "OpCopyMemorySized"
            | "OpLifetimeStart"
            | "OpLifetimeStop"
    ) || op.starts_with("OpRayQuery")
        || op.starts_with("OpTrace")
        || op.starts_with("OpCooperative")
}

/// Cross-invocation or atomic operations: allowed in a shared function, which then asks to be inlined
/// (`Inline`, so `passes::dont_inline` leaves it to the driver and the machine code stays as before).
fn cross_invocation(op: &str) -> bool {
    op.starts_with("OpAtomic") || op.starts_with("OpGroup") || op.starts_with("OpSubgroup")
}

/// Operand `pos` of `op` is a plain value, which a function parameter may supply instead of a constant (not a
/// type, an index into a struct, a scope, memory semantics or an image-operand constant).
fn value_operand(op: &str, pos: usize) -> bool {
    match op {
        "OpStore" => pos == 1,
        "OpFunctionCall" => pos >= 2,
        "OpPhi" => pos >= 1 && pos % 2 == 1,
        "OpExtInst" => pos >= 3,
        "OpSelect" | "OpCompositeConstruct" | "OpBitFieldInsert" | "OpBitFieldUExtract" | "OpBitFieldSExtract"
        | "OpBitcast" | "OpVectorExtractDynamic" | "OpVectorInsertDynamic" => pos >= 1,
        _ => {
            pos >= 1
                && (crate::regfwd::pure_arith(op)
                    || op.starts_with("OpConvert")
                    || matches!(op, "OpUConvert" | "OpSConvert" | "OpFConvert"))
        }
    }
}


/// Opcodes whose operands name labels (all `%` operands of these are labels, except the condition / selector).
fn branch_like(op: &str) -> bool {
    matches!(
        op,
        "OpBranch" | "OpBranchConditional" | "OpSwitch" | "OpSelectionMerge" | "OpLoopMerge"
    )
}

/// What the module header says about an id.
#[derive(Default)]
struct Header<'a> {
    /// Every result id defined before `%main`.
    globals: HashSet<&'a str>,
    /// Pointer types: id -> (storage class, pointee).
    ptr: HashMap<&'a str, (&'a str, &'a str)>,
    /// Image, sampler, sampled-image and other handle types.
    opaque: HashSet<&'a str>,
    /// Module variables in workgroup storage.
    workgroup: HashSet<&'a str>,
    /// `OpTypeFunction` operand lists -> id.
    fn_types: HashMap<String, &'a str>,
    /// `OpDecorate` lines by target id (line indices).
    decos: HashMap<&'a str, Vec<usize>>,
    /// Index of the last annotation line.
    last_deco: Option<usize>,
    /// Index of the first `OpFunction` line.
    first_fn: Option<usize>,
    /// Scalar constants (`OpConstant`, `OpConstantTrue/False`) -> type.
    consts: HashMap<&'a str, &'a str>,
}

/// A range's register: a `Function` pointer of `%main`.
#[derive(Clone, Debug)]
struct Slot<'a> {
    ptr: &'a str,
    ptr_ty: &'a str,
    pointee: &'a str,
    need_in: bool,
    stored: bool,
}

/// A value the range returns.
#[derive(Clone, Debug)]
enum Out<'a> {
    /// A value it defines, read later under this name.
    Local(&'a str),
    /// A register it stores (index into the slots).
    Slot(usize),
}

/// One bracketed range that can become a call.
struct Site<'a> {
    /// Content lines `s..e` of the text (the markers are at `s - 1` and `e`).
    s: usize,
    e: usize,
    /// Template index.
    tpl: usize,
    params: Vec<&'a str>,
    slots: Vec<Slot<'a>>,
    outs: Vec<Out<'a>>,
    /// Ids the range defines (their decorations leave `%main`).
    defs: Vec<&'a str>,
    /// (last label, first label): later `OpPhi`s name the call's block.
    relabel: Option<(&'a str, &'a str)>,
    words: usize,
    /// The constants at the generalisable operand positions, in order (`Template::glines`).
    consts: Vec<&'a str>,
}

/// The shared function of identical ranges.
struct Template {
    /// Canonical lines (`%@L<n>` locals, `%@P<n>` parameters, `%@S<n>` registers, `%@E` the entry label).
    lines: Vec<String>,
    param_tys: Vec<String>,
    /// (pointer type, pointee type, need_in, stored) per register.
    slots: Vec<(String, String, bool, bool)>,
    /// (canonical value, type) per returned value.
    outs: Vec<(String, String)>,
    /// (canonical id, decoration operands) of the body's decorations.
    decos: Vec<(String, String)>,
    insns: usize,
    words: usize,
    /// The body has a cross-invocation or atomic operation.
    cross: bool,
    /// `lines` with every generalisable constant operand as `%@K<n>` (`value_operand`), and the key of that
    /// form: ranges that differ only in such constants share a function that takes the differing ones as
    /// parameters.
    glines: Vec<String>,
    gkey: String,
    sites: Vec<usize>,
}

fn stat(m: &mut HashMap<(String, String), (usize, usize)>, op: &str, why: &str, w: usize) {
    if pl6_env::var_os("RC_OUTLINE_STATS").is_none() {
        return;
    }
    let e = m.entry((op.to_string(), why.to_string())).or_default();
    e.0 += 1;
    e.1 += w;
}

fn bump<'a>(m: &mut HashMap<&'a str, (usize, usize)>, k: &'a str, i: usize) {
    let e = m.entry(k).or_insert((i, i));
    e.0 = e.0.min(i);
    e.1 = e.1.max(i);
}

/// A function's registers as SSA values where that is trivial: a register whose loads and stores all lie in the
/// entry block or the last block (which every path reaches, after the entry) is tracked in program order, so its
/// loads become the value last stored (or the incoming parameter `%@I<k>`) and its final value is returned
/// directly. Returns the body without those loads and stores and, per register, its final value (`None`: it keeps
/// its variable), and the removed loads -> the values they read.
fn ssa_slots(lines: &[String], nslots: usize) -> (Vec<String>, Vec<Option<String>>, HashMap<String, String>) {
    let slot_of = |tok: &str| tok.strip_prefix("%@S").and_then(|k| k.parse::<usize>().ok());
    let nblocks = lines.iter().filter(|l| l.ends_with("= OpLabel")).count();
    let mut ok = vec![true; nslots];
    let mut block = 0usize;
    for l in lines {
        if l.ends_with("= OpLabel") {
            block += 1;
            continue;
        }
        for tok in l.split(' ') {
            if let Some(k) = slot_of(tok) {
                if k < nslots && block != 0 && block != nblocks {
                    ok[k] = false;
                }
            }
        }
    }
    let mut cur: Vec<String> = (0..nslots).map(|k| format!("%@I{k}")).collect();
    let mut rename: HashMap<String, String> = HashMap::new();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    for l in lines {
        let toks: Vec<&str> = l.split(' ').collect();
        // `%r = OpLoad %T %@Sk` / `OpStore %@Sk %v`
        if toks.len() >= 5 && toks[2] == "OpLoad" {
            if let Some(k) = slot_of(toks[4]) {
                if ok[k] {
                    rename.insert(toks[0].to_string(), cur[k].clone());
                    continue;
                }
            }
        }
        if toks.len() >= 3 && toks[0] == "OpStore" {
            if let Some(k) = slot_of(toks[1]) {
                if ok[k] {
                    cur[k] = rename.get(toks[2]).cloned().unwrap_or_else(|| toks[2].to_string());
                    continue;
                }
            }
        }
        if rename.is_empty() {
            out.push(l.clone());
        } else {
            out.push(toks.iter().map(|t| rename.get(*t).map_or(*t, String::as_str)).collect::<Vec<_>>().join(" "));
        }
    }
    let last = (0..nslots).map(|k| ok[k].then(|| cur[k].clone())).collect();
    (out, last, rename)
}

/// Words a template saves over its sites (each passing `extra` more arguments), less the function's own words.
fn profit(t: &Template, sites: &[Site], extra: usize) -> isize {
    let mut saved: isize = 0;
    for &si in &t.sites {
        let st = &sites[si];
        let nin = st.slots.iter().filter(|s| s.need_in).count();
        let nst = st.slots.iter().filter(|s| s.stored).count();
        let mut call = 4 + st.params.len() + extra + nin + 4 * nin + 3 * nst;
        if st.outs.len() > 1 {
            call += 5 * st.outs.len();
        }
        saved += st.words as isize + 3 * t.decos.len() as isize - call as isize;
    }
    let cost = t.words + 3 * t.decos.len() + 3 * t.param_tys.len() + 11 * t.slots.len() + 16;
    saved - cost as isize
}

fn words_of(l: &Line) -> usize {
    1 + l.res.is_some() as usize + l.ops.len()
}

/// The outlining pass (see the module documentation). `min_insns`: the fewest instructions a shared function
/// has. Returns the text without markers; unchanged otherwise when nothing qualifies.
pub fn outline(text: &str, min_insns: usize) -> String {
    outline_with(text, min_insns, false)
}

/// [`outline`]; with `calls_stay`, ranges that call a function stay in `%main`. For modules whose helpers are
/// real calls (`passes::dont_inline`): the driver inlines a `DontInline` helper anyway when its caller is an
/// inlined function (exab2, lib_cs_00907: driver binary 254464 -> 333056 bytes, the size with every helper
/// inlined).
pub fn outline_with(text: &str, min_insns: usize, calls_stay: bool) -> String {
    outline_only(text, min_insns, calls_stay, &|_| true)
}

/// PL6 (C3, P3 `RC_MEM_HELPERS`): [`outline_with`] over only the ranges whose source opcode (the [`BEGIN`] marker's
/// text) `keep` accepts; the other ranges stay in `%main` as they are.
pub fn outline_only(text: &str, min_insns: usize, calls_stay: bool, keep: &dyn Fn(&str) -> bool) -> String {
    if !text.contains(BEGIN) {
        return text.to_string();
    }
    match outline_inner(text, min_insns, calls_stay, keep) {
        Some(t) => t,
        None => strip_marks(text),
    }
}

fn outline_inner(text: &str, min_insns: usize, calls_stay: bool, keep: &dyn Fn(&str) -> bool) -> Option<String> {
    let lines: Vec<&str> = text.split('\n').collect();
    let main_start = lines.iter().position(|l| l.trim_start().starts_with("%main = OpFunction "))?;
    let main_end = main_start + lines[main_start..].iter().position(|l| l.trim() == "OpFunctionEnd")?;
    if lines.iter().any(|l| l.contains("%zo")) {
        return None;
    }

    // ---- header ----
    let mut h = Header::default();
    for (i, raw) in lines[..main_start].iter().enumerate() {
        let Some(l) = parse(raw) else { continue };
        if let Some(r) = l.res {
            h.globals.insert(r);
        }
        match l.op {
            "OpDecorate" | "OpMemberDecorate" | "OpDecorateId" | "OpDecorateString" => {
                h.last_deco = Some(i);
                if l.op == "OpDecorate" {
                    if let Some(t) = l.ops.first() {
                        h.decos.entry(t).or_default().push(i);
                    }
                }
            }
            "OpTypePointer" if l.ops.len() >= 2 => {
                h.ptr.insert(l.res?, (l.ops[0], l.ops[1]));
            }
            "OpTypeImage" | "OpTypeSampler" | "OpTypeSampledImage" | "OpTypeAccelerationStructureKHR"
            | "OpTypeRayQueryKHR" => {
                h.opaque.insert(l.res?);
            }
            "OpTypeFunction" => {
                h.fn_types.entry(l.ops.join(" ")).or_insert(l.res?);
            }
            "OpVariable" if l.ops.get(1) == Some(&"Workgroup") => {
                h.workgroup.insert(l.res?);
            }
            "OpFunction" => {
                h.first_fn.get_or_insert(i);
            }
            "OpConstant" | "OpConstantTrue" | "OpConstantFalse" => {
                if let (Some(r), Some(t)) = (l.res, l.ops.first()) {
                    h.consts.insert(r, t);
                }
            }
            _ => {}
        }
    }
    let first_fn = h.first_fn.unwrap_or(main_start);

    // ---- %main ----
    let n = lines.len();
    let mut parsed: Vec<Option<Line>> = vec![None; n];
    let mut def: HashMap<&str, usize> = HashMap::new();
    let mut ty: HashMap<&str, &str> = HashMap::new();
    // Uses outside phi-predecessor position (min, max line) and as a phi predecessor (min, max line).
    let mut uses: HashMap<&str, (usize, usize)> = HashMap::new();
    let mut phi_uses: HashMap<&str, (usize, usize)> = HashMap::new();
    let mut label_at: Vec<&str> = vec![""; n];
    let mut cur = "";
    for i in main_start + 1..main_end {
        let Some(l) = parse(lines[i]) else {
            label_at[i] = cur;
            continue;
        };
        if let Some(r) = l.res {
            def.insert(r, i);
            if l.op == "OpLabel" {
                cur = r;
            } else if let Some(t) = l.ops.first() {
                ty.insert(r, t);
            }
        }
        label_at[i] = cur;
        for (k, t) in l.ops.iter().enumerate() {
            if !t.starts_with('%') {
                continue;
            }
            if l.op == "OpPhi" && k >= 2 && k % 2 == 0 {
                bump(&mut phi_uses, *t, i);
            } else {
                bump(&mut uses, *t, i);
            }
        }
        parsed[i] = Some(l);
    }

    // ---- ranges ----
    let stats_on = pl6_env::var_os("RC_OUTLINE_STATS").is_some();
    let mut stats: HashMap<(String, String), (usize, usize)> = HashMap::new();
    let mut site_op: Vec<&str> = Vec::new();
    let mut sites: Vec<Site> = Vec::new();
    let mut tpls: Vec<Template> = Vec::new();
    let mut by_key: HashMap<String, usize> = HashMap::new();
    let mut i = main_start + 1;
    while i < main_end {
        if !is_begin(lines[i].trim()) {
            i += 1;
            continue;
        }
        let s = i + 1;
        let mut e = s;
        while e < main_end && lines[e].trim() != END && !is_begin(lines[e].trim()) {
            e += 1;
        }
        if e >= main_end || lines[e].trim() != END {
            i = e;
            continue;
        }
        i = e + 1;
        let op = lines[s - 1].trim()[BEGIN.len()..].trim();
        let w: usize = (s..e).filter_map(|k| parsed[k].as_ref()).map(words_of).sum();
        if !keep(op) {
            stat(&mut stats, op, "kept", w);
            continue;
        }
        match analyze(&lines, &parsed, &h, &def, &ty, &uses, &phi_uses, &label_at, s, e, calls_stay) {
            Ok((site, key, tpl)) => {
                if tpl.insns < min_insns {
                    stat(&mut stats, op, "short", w);
                    continue;
                }
                let idx = *by_key.entry(key).or_insert_with(|| {
                    tpls.push(tpl);
                    tpls.len() - 1
                });
                tpls[idx].sites.push(sites.len());
                site_op.push(op);
                sites.push(Site { tpl: idx, ..site });
            }
            Err(why) => stat(&mut stats, op, &format!("L{why}"), w),
        }
    }

    // ---- choose ----
    let mut chosen = vec![false; tpls.len()];
    for k in 0..tpls.len() {
        chosen[k] = tpls[k].sites.len() >= 2 && profit(&tpls[k], &sites, 0) > 0;
    }
    // Templates that are not worth a function alone but differ from others only in constants at value positions:
    // one function with the differing constants as extra parameters.
    // Ordered by key: the merged functions (and their types) come out in the same order on every run.
    let mut groups: std::collections::BTreeMap<&str, Vec<usize>> = std::collections::BTreeMap::new();
    for (k, t) in tpls.iter().enumerate() {
        if !chosen[k] {
            groups.entry(t.gkey.as_str()).or_default().push(k);
        }
    }
    let mut merged: Vec<(Vec<usize>, Template)> = Vec::new();
    for (_, ks) in groups {
        let all: Vec<usize> = ks.iter().flat_map(|&k| tpls[k].sites.iter().copied()).collect();
        if ks.len() < 2 || all.len() < 2 {
            continue;
        }
        let t0 = &tpls[ks[0]];
        let nk = sites[all[0]].consts.len();
        let varying: Vec<usize> = (0..nk)
            .filter(|&i| all.iter().any(|&si| sites[si].consts[i] != sites[all[0]].consts[i]))
            .collect();
        if varying.is_empty() || varying.len() > 32 {
            continue;
        }
        let np = t0.param_tys.len();
        let mut subst: HashMap<String, String> = HashMap::new();
        for i in 0..nk {
            let to = match varying.iter().position(|&v| v == i) {
                Some(j) => format!("%@P{}", np + j),
                None => sites[all[0]].consts[i].to_string(),
            };
            subst.insert(format!("%@K{i}"), to);
        }
        let lines: Vec<String> = t0
            .glines
            .iter()
            .map(|l| {
                l.split(' ')
                    .map(|tok| subst.get(tok).map_or(tok, String::as_str))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let mut param_tys = t0.param_tys.clone();
        for &i in &varying {
            let c = sites[all[0]].consts[i];
            param_tys.push(h.consts.get(c).map_or("%uint", |t| t).to_string());
        }
        let t = Template {
            lines,
            param_tys,
            slots: t0.slots.clone(),
            outs: t0.outs.clone(),
            decos: t0.decos.clone(),
            insns: t0.insns,
            words: t0.words,
            cross: t0.cross,
            glines: Vec::new(),
            gkey: String::new(),
            sites: all,
        };
        if profit(&t, &sites, varying.len()) > 0 {
            merged.push((varying, t));
        }
    }
    for (varying, t) in merged {
        let k = tpls.len();
        for &si in &t.sites {
            let extra: Vec<&str> = varying.iter().map(|&i| sites[si].consts[i]).collect();
            sites[si].params.extend(extra);
            sites[si].tpl = k;
        }
        tpls.push(t);
        chosen.push(true);
    }
    if stats_on {
        for (si, st) in sites.iter().enumerate() {
            let what = if chosen[st.tpl] { "outlined" } else { "unprofitable" };
            stat(&mut stats, site_op[si], what, st.words);
        }
        let mut tot: HashMap<&str, usize> = HashMap::new();
        for ((_, why), (_, w)) in &stats {
            *tot.entry(why.as_str()).or_default() += w;
        }
        eprintln!("RC_OUTLINE_STATS totals {tot:?}");
        let mut v: Vec<_> = stats.into_iter().collect();
        v.sort_by_key(|x| std::cmp::Reverse((x.1).1));
        for ((op, why), (cnt, w)) in v.iter().take(60) {
            eprintln!("RC_OUTLINE_STATS {w:9} words {cnt:7} ranges {op} {why}");
        }
    }
    if !chosen.iter().any(|c| *c) {
        return None;
    }

    // ---- rewrite ----
    let mut new_types: Vec<String> = Vec::new();
    let mut struct_types: HashMap<String, String> = HashMap::new();
    let mut fn_types: HashMap<String, String> =
        h.fn_types.iter().map(|(k, v)| (k.clone(), v.to_string())).collect();
    let mut new_decos: Vec<String> = Vec::new();
    let mut helpers: Vec<String> = Vec::new();
    let mut ret_ty: Vec<String> = vec![String::new(); tpls.len()];
    for (k, t) in tpls.iter().enumerate() {
        if !chosen[k] {
            continue;
        }
        let ret = match t.outs.len() {
            0 => "%void".to_string(),
            1 => t.outs[0].1.clone(),
            _ => {
                let members: Vec<&str> = t.outs.iter().map(|o| o.1.as_str()).collect();
                let key = members.join(" ");
                let nst = struct_types.len();
                struct_types
                    .entry(key.clone())
                    .or_insert_with(|| {
                        let id = format!("%zost{nst}");
                        new_types.push(format!("{id} = OpTypeStruct {key}"));
                        id
                    })
                    .clone()
            }
        };
        let mut ptys: Vec<&str> = t.param_tys.iter().map(String::as_str).collect();
        ptys.extend(t.slots.iter().filter(|s| s.2).map(|s| s.1.as_str()));
        let sig = std::iter::once(ret.as_str()).chain(ptys.iter().copied()).collect::<Vec<_>>().join(" ");
        let nft = fn_types.len();
        let fty = fn_types
            .entry(sig.clone())
            .or_insert_with(|| {
                let id = format!("%zofn{nft}");
                new_types.push(format!("{id} = OpTypeFunction {sig}"));
                id
            })
            .clone();
        let f = format!("%zo{k}");
        let pre = format!("%zo{k}_");
        let ren = |s: &str| s.replace("%@", &pre);
        // Always `Inline` (so passes::dont_inline leaves it alone): the functions only shrink the module; the
        // driver inlines them back and builds the same code. As real calls (DontInline) a 1.4M-word compute
        // module's driver build went from 136 s to more than 13 minutes (exab2, lib_cs_01634).
        let ctl = "Inline";
        helpers.push(format!("{f} = OpFunction {ret} {ctl} {fty}"));
        for (p, pt) in t.param_tys.iter().enumerate() {
            helpers.push(format!("{pre}P{p} = OpFunctionParameter {pt}"));
        }
        for (si, s) in t.slots.iter().enumerate() {
            if s.2 {
                helpers.push(format!("{pre}I{si} = OpFunctionParameter {}", s.1));
            }
        }
        helpers.push(format!("{pre}E = OpLabel"));
        let (body, last_val, loaded) = ssa_slots(&t.lines, t.slots.len());
        for (si, s) in t.slots.iter().enumerate() {
            if last_val[si].is_none() {
                helpers.push(format!("{pre}S{si} = OpVariable {} Function", s.0));
            }
        }
        for (si, s) in t.slots.iter().enumerate() {
            if s.2 && last_val[si].is_none() {
                helpers.push(format!("OpStore {pre}S{si} {pre}I{si}"));
            }
        }
        for l in &body {
            helpers.push(ren(l));
        }
        let mut rv: Vec<String> = Vec::new();
        for (o, (v, oty)) in t.outs.iter().enumerate() {
            if let Some(si) = v.strip_prefix("%@S") {
                let k: usize = si.parse().unwrap_or(0);
                match &last_val[k] {
                    Some(val) => rv.push(ren(val)),
                    None => {
                        helpers.push(format!("{pre}R{o} = OpLoad {oty} {pre}S{si}"));
                        rv.push(format!("{pre}R{o}"));
                    }
                }
            } else {
                // An escaping value that was a register load is now the value that load would read.
                rv.push(ren(loaded.get(v.as_str()).map_or(v.as_str(), String::as_str)));
            }
        }
        match rv.len() {
            0 => helpers.push("OpReturn".into()),
            1 => helpers.push(format!("OpReturnValue {}", rv[0])),
            _ => {
                helpers.push(format!("{pre}RV = OpCompositeConstruct {ret} {}", rv.join(" ")));
                helpers.push(format!("OpReturnValue {pre}RV"));
            }
        }
        helpers.push("OpFunctionEnd".into());
        for (id, d) in &t.decos {
            if loaded.contains_key(id.as_str()) {
                continue;
            }
            new_decos.push(format!("OpDecorate {} {d}", ren(id)));
        }
        ret_ty[k] = ret;
    }

    // Decorations that leave %main: those of the outlined ranges' ids (an escaping value keeps all but
    // NoContraction, which belongs to the arithmetic now in the function).
    let mut drop_line: HashSet<usize> = HashSet::new();
    let mut relabel: HashMap<&str, &str> = HashMap::new();
    let mut site_at: HashMap<usize, usize> = HashMap::new();
    for (si, st) in sites.iter().enumerate() {
        if !chosen[st.tpl] {
            continue;
        }
        site_at.insert(st.s, si);
        let escaping: HashSet<&str> = st
            .outs
            .iter()
            .filter_map(|o| if let Out::Local(v) = o { Some(*v) } else { None })
            .collect();
        for d in &st.defs {
            if let Some(ls) = h.decos.get(d) {
                for &li in ls {
                    if !escaping.contains(d) || lines[li].contains(" NoContraction") {
                        drop_line.insert(li);
                    }
                }
            }
        }
        if let Some((from, to)) = st.relabel {
            relabel.insert(from, to);
        }
    }
    let resolve = |x0: &str| -> String {
        let mut x: String = x0.to_string();
        for _ in 0..1_000_000 {
            match relabel.get(x.as_str()) {
                Some(y) => x = y.to_string(),
                None => break,
            }
        }
        x
    };

    let mut out: Vec<String> = Vec::with_capacity(n);
    for (li, raw) in lines.iter().enumerate().take(main_start) {
        if li == first_fn {
            out.extend(new_types.iter().cloned());
        }
        let t = raw.trim();
        if !drop_line.contains(&li) && !is_begin(t) && t != END {
            out.push(raw.to_string());
        }
        if Some(li) == h.last_deco {
            out.extend(new_decos.iter().cloned());
        }
    }
    if first_fn == main_start {
        out.extend(new_types.iter().cloned());
    }
    if h.last_deco.is_none() {
        // No annotation section: decorations go before the first type (after the debug/mode lines).
        let at = out.iter().position(|l| l.contains(" = OpType")).unwrap_or(0);
        for (k, d) in new_decos.iter().enumerate() {
            out.insert(at + k, d.clone());
        }
    }
    out.extend(helpers);
    let mut li = main_start;
    while li < n {
        let raw = lines[li];
        let t = raw.trim();
        if is_begin(t) || t == END {
            li += 1;
            continue;
        }
        if li > main_start && li < main_end {
            if let Some(&si) = site_at.get(&li) {
                let st = &sites[si];
                emit_call(&mut out, si, st, &ret_ty[st.tpl], &format!("%zo{}", st.tpl), &ty, &h);
                li = st.e;
                continue;
            }
            if !relabel.is_empty() {
                if let Some(l) = &parsed[li] {
                    if l.op == "OpPhi" {
                        let mut s = String::from("         ");
                        if let Some(r) = l.res {
                            s.push_str(r);
                            s.push_str(" = ");
                        }
                        s.push_str(l.op);
                        for (k, tok) in l.ops.iter().enumerate() {
                            s.push(' ');
                            if k >= 2 && k % 2 == 0 {
                                s.push_str(&resolve(tok));
                            } else {
                                s.push_str(tok);
                            }
                        }
                        out.push(s);
                        li += 1;
                        continue;
                    }
                }
            }
        }
        out.push(raw.to_string());
        li += 1;
    }
    Some(out.join("\n"))
}

fn emit_call(
    out: &mut Vec<String>,
    si: usize,
    st: &Site,
    ret: &str,
    f: &str,
    ty: &HashMap<&str, &str>,
    h: &Header,
) {
    let mut args: Vec<String> = st.params.iter().map(|p| p.to_string()).collect();
    for (k, s) in st.slots.iter().enumerate() {
        if s.need_in {
            let q = format!("%zoq{si}_{k}");
            out.push(format!("         {q} = OpLoad {} {}", s.pointee, s.ptr));
            args.push(q);
        }
    }
    let call = |res: &str| format!("         {res} = OpFunctionCall {ret} {f} {}", args.join(" "));
    match st.outs.len() {
        0 => out.push(call(&format!("%zoc{si}"))),
        1 => match &st.outs[0] {
            Out::Local(v) => out.push(call(v)),
            Out::Slot(k) => {
                let c = format!("%zoc{si}");
                out.push(call(&c));
                out.push(format!("         OpStore {} {c}", st.slots[*k].ptr));
            }
        },
        _ => {
            let c = format!("%zoc{si}");
            out.push(call(&c));
            for (o, v) in st.outs.iter().enumerate() {
                match v {
                    Out::Local(id) => {
                        let t = ty.get(id).copied().unwrap_or("%uint");
                        out.push(format!("         {id} = OpCompositeExtract {t} {c} {o}"));
                    }
                    Out::Slot(k) => {
                        let s = &st.slots[*k];
                        let x = format!("%zox{si}_{o}");
                        out.push(format!("         {x} = OpCompositeExtract {} {c} {o}", s.pointee));
                        out.push(format!("         OpStore {} {x}", s.ptr));
                    }
                }
            }
        }
    }
    let _ = h;
}

/// Checks the range `s..e` and builds its canonical form: `None` when it cannot become a call.
#[allow(clippy::too_many_arguments)]
fn analyze<'a>(
    lines: &[&'a str],
    parsed: &[Option<Line<'a>>],
    h: &Header<'a>,
    def: &HashMap<&'a str, usize>,
    ty: &HashMap<&'a str, &'a str>,
    uses: &HashMap<&'a str, (usize, usize)>,
    phi_uses: &HashMap<&'a str, (usize, usize)>,
    label_at: &[&'a str],
    s: usize,
    e: usize,
    calls_stay: bool,
) -> Result<(Site<'a>, String, Template), u32> {
    let _ = lines;
    let entry = label_at[s.saturating_sub(1)];
    if entry.is_empty() {
        return Err(line!());
    }
    let body: Vec<(usize, &Line)> = (s..e).filter_map(|i| parsed[i].as_ref().map(|l| (i, l))).collect();
    if body.is_empty() {
        return Err(line!());
    }
    let mut defs: HashSet<&str> = HashSet::new();
    let mut labels: Vec<&str> = Vec::new();
    for (_, l) in &body {
        if forbidden(l.op) || (calls_stay && l.op == "OpFunctionCall") {
            return Err(line!());
        }
        if let Some(r) = l.res {
            defs.insert(r);
            if l.op == "OpLabel" {
                labels.push(r);
            }
        }
    }
    let last = labels.last().copied().unwrap_or(entry);
    let first_label_line = body.iter().find(|(_, l)| l.op == "OpLabel").map(|(i, _)| *i).unwrap_or(e);

    // Canonical names.
    let mut local: HashMap<&str, usize> = HashMap::new();
    let mut params: Vec<&str> = Vec::new();
    let mut param_ix: HashMap<&str, usize> = HashMap::new();
    let mut slots: Vec<Slot> = Vec::new();
    let mut slot_ix: HashMap<&str, usize> = HashMap::new();
    let mut slot_keys: HashSet<String> = HashSet::new();
    let mut canon: Vec<String> = Vec::with_capacity(body.len());
    let mut gcanon: Vec<String> = Vec::with_capacity(body.len());
    let mut consts: Vec<&str> = Vec::new();
    let mut words = 0usize;
    let mut insns = 0usize;
    for &(li, l) in &body {
        words += words_of(l);
        if l.op != "OpLabel" {
            insns += 1;
        }
        let mut c = String::new();
        let mut kpos: Vec<(usize, usize, usize)> = Vec::new();
        if let Some(r) = l.res {
            let k = local.len();
            let k = *local.entry(r).or_insert(k);
            c.push_str(&format!("%@L{k} = "));
        }
        c.push_str(l.op);
        for (pos, tok) in l.ops.iter().enumerate() {
            c.push(' ');
            if !tok.starts_with('%') {
                c.push_str(tok);
                continue;
            }
            if h.consts.contains_key(tok) && value_operand(l.op, pos) {
                let at = c.len();
                c.push_str(tok);
                kpos.push((at, c.len(), consts.len()));
                consts.push(tok);
                continue;
            }
            if defs.contains(tok) {
                let k = local.len();
                let k = *local.entry(tok).or_insert(k);
                c.push_str(&format!("%@L{k}"));
                continue;
            }
            if h.globals.contains(tok) {
                if h.workgroup.contains(tok) {
                    return Err(line!());
                }
                c.push_str(tok);
                continue;
            }
            if *tok == entry {
                // Only as a phi predecessor (the function's entry block).
                if l.op == "OpPhi" && pos >= 2 && pos % 2 == 0 {
                    c.push_str("%@E");
                    continue;
                }
                return Err(line!());
            }
            let d = *def.get(tok).ok_or(line!())?;
            if d >= s {
                return Err(line!());
            }
            let t = *ty.get(tok).ok_or(line!())?;
            if branch_like(l.op) && !(l.op == "OpBranchConditional" && pos == 0) && !(l.op == "OpSwitch" && pos == 0)
            {
                return Err(line!());
            }
            if let Some(&(sc, pointee)) = h.ptr.get(t) {
                if sc != "Function" {
                    return Err(line!());
                }
                let is_load_ptr = l.op == "OpLoad" && pos == 1;
                let is_store_ptr = l.op == "OpStore" && pos == 0;
                if !is_load_ptr && !is_store_ptr {
                    return Err(line!());
                }
                let k = match slot_ix.get(tok) {
                    Some(&k) => k,
                    None => {
                        // Two pointers to the same element would alias: the defining text must be unique.
                        let key = lines[d].split_once(" = ").map(|x| x.1.trim().to_string()).unwrap_or_default();
                        if key.starts_with("OpAccessChain") && !slot_keys.insert(key) {
                            return Err(line!());
                        }
                        let need_in = !(is_store_ptr && li < first_label_line);
                        slots.push(Slot { ptr: tok, ptr_ty: t, pointee, need_in, stored: false });
                        slot_ix.insert(tok, slots.len() - 1);
                        slots.len() - 1
                    }
                };
                if is_store_ptr {
                    slots[k].stored = true;
                }
                c.push_str(&format!("%@S{k}"));
                continue;
            }
            if h.opaque.contains(t) {
                return Err(line!());
            }
            let k = match param_ix.get(tok) {
                Some(&k) => k,
                None => {
                    params.push(tok);
                    param_ix.insert(tok, params.len() - 1);
                    params.len() - 1
                }
            };
            c.push_str(&format!("%@P{k}"));
        }
        // The generalised line: the constants at value positions as placeholders.
        let mut gc = String::with_capacity(c.len());
        let mut last = 0;
        for (a, b, k) in &kpos {
            gc.push_str(&c[last..*a]);
            gc.push_str(&format!("%@K{k}"));
            last = *b;
        }
        gc.push_str(&c[last..]);
        gcanon.push(gc);
        canon.push(c);
    }
    if params.len() + slots.len() > 200 {
        return Err(line!());
    }

    // Values used after (or before) the range.
    let mut outs: Vec<Out> = Vec::new();
    let mut out_canon: Vec<(String, String)> = Vec::new();
    let mut ordered: Vec<(&str, usize)> = local.iter().map(|(k, v)| (*k, *v)).collect();
    ordered.sort_by_key(|x| x.1);
    for (id, k) in &ordered {
        let outside = |m: &HashMap<&str, (usize, usize)>| m.get(id).is_some_and(|&(lo, hi)| lo < s || hi >= e);
        if labels.contains(id) {
            if outside(uses) {
                return Err(line!());
            }
            if outside(phi_uses) && *id != last {
                return Err(line!());
            }
            continue;
        }
        if outside(uses) || outside(phi_uses) {
            let t = *ty.get(id).ok_or(line!())?;
            if h.ptr.contains_key(t) || h.opaque.contains(t) {
                return Err(line!());
            }
            outs.push(Out::Local(id));
            out_canon.push((format!("%@L{k}"), t.to_string()));
        }
    }
    for (k, sl) in slots.iter().enumerate() {
        if sl.stored {
            outs.push(Out::Slot(k));
            out_canon.push((format!("%@S{k}"), sl.pointee.to_string()));
        }
    }

    // Decorations of the range's ids.
    let mut decos: Vec<(String, String)> = Vec::new();
    for (id, k) in &ordered {
        if let Some(ls) = h.decos.get(id) {
            for &dl in ls {
                let rest = lines[dl].trim().strip_prefix("OpDecorate ").ok_or(line!())?;
                let rest = rest.split_once(' ').map(|x| x.1).unwrap_or("");
                decos.push((format!("%@L{k}"), rest.to_string()));
            }
        }
    }

    let param_tys: Vec<String> = params.iter().map(|p| ty.get(p).map(|t| t.to_string())).collect::<Option<_>>().ok_or(line!())?;
    let tslots: Vec<(String, String, bool, bool)> =
        slots.iter().map(|s| (s.ptr_ty.to_string(), s.pointee.to_string(), s.need_in, s.stored)).collect();
    let mut suffix = String::from("\n#p ");
    suffix.push_str(&param_tys.join(" "));
    for s in &tslots {
        suffix.push_str(&format!("\n#s {} {} {} {}", s.0, s.1, s.2, s.3));
    }
    for o in &out_canon {
        suffix.push_str(&format!("\n#o {} {}", o.0, o.1));
    }
    for d in &decos {
        suffix.push_str(&format!("\n#d {} {}", d.0, d.1));
    }
    let key = canon.join("\n") + &suffix;
    let gkey = gcanon.join("\n") + &suffix;
    let relabel = (last != entry).then_some((last, entry));
    let defs_v: Vec<&str> = ordered.iter().map(|x| x.0).collect();
    let tpl = Template {
        lines: canon,
        param_tys,
        slots: tslots,
        outs: out_canon,
        decos,
        insns,
        words,
        cross: body.iter().any(|(_, l)| cross_invocation(l.op)),
        glines: gcanon,
        gkey,
        sites: Vec::new(),
    };
    Ok((
        Site { s, e, tpl: 0, params, slots, outs, defs: defs_v, relabel, words, consts },
        key,
        tpl,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: &str = "OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main \"main\"
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%bool = OpTypeBool
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%c2 = OpConstant %uint 2
%c3 = OpConstant %uint 3
%c4 = OpConstant %uint 4
%arr = OpTypeArray %uint %c4
%_ptr_Function_arr = OpTypePointer Function %arr
%_ptr_Function_uint = OpTypePointer Function %uint
";

    fn module(body: &str) -> String {
        format!(
            "{HEAD}%main = OpFunction %void None %fn
%entry = OpLabel
%v = OpVariable %_ptr_Function_arr Function
%r0 = OpAccessChain %_ptr_Function_uint %v %c0
%r1 = OpAccessChain %_ptr_Function_uint %v %c1
%r2 = OpAccessChain %_ptr_Function_uint %v %c2
%r3 = OpAccessChain %_ptr_Function_uint %v %c3
{body}OpReturn
OpFunctionEnd
"
        )
    }

    fn site(n: usize, src: &str, dst: &str, cond: &str) -> String {
        format!(
            "; @x
%x{n} = OpLoad %uint {src}
%f{n} = OpBitcast %float %x{n}
%a{n} = OpFMul %float %f{n} %f{n}
%b{n} = OpFAdd %float %a{n} %f{n}
%u{n} = OpBitcast %uint %b{n}
OpSelectionMerge %m{n} None
OpBranchConditional {cond} %t{n} %m{n}
%t{n} = OpLabel
OpStore {dst} %u{n}
OpBranch %m{n}
%m{n} = OpLabel
%p{n} = OpPhi %uint %u{n} %t{n} %x{n} %entry{n}
; @e
"
        )
    }

    #[test]
    fn identical_ranges_share_one_function() {
        // Eight ranges, each starting in the block the previous one ends in.
        let regs = ["%r0", "%r1", "%r2", "%r3"];
        let mut body = String::from("%cnd = OpIEqual %bool %c0 %c1
");
        let mut decos = String::new();
        for n in 1..=8usize {
            let prev = if n == 1 { "%entry".to_string() } else { format!("%m{}", n - 1) };
            body.push_str(&site(n, regs[n % 4], regs[(n + 1) % 4], "%cnd").replace(&format!("%entry{n}"), &prev));
            decos.push_str(&format!("OpDecorate %a{n} NoContraction
OpDecorate %b{n} NoContraction
"));
        }
        body.push_str("%s1 = OpIAdd %uint %p1 %c0
");
        for n in 2..=8 {
            body.push_str(&format!("%s{n} = OpIAdd %uint %s{} %p{n}
", n - 1));
        }
        let text = module(&body).replacen("%void = OpTypeVoid", &format!("{decos}%void = OpTypeVoid"), 1);
        let out = outline(&text, 3);
        assert!(!out.contains("; @"), "{out}");
        assert_eq!(out.matches(" = OpFunctionCall ").count(), 8, "{out}");
        assert_eq!(out.matches("%zo0 = OpFunction ").count(), 1, "{out}");
        // The escaping phis keep their names; the stores go back to the registers.
        assert!(out.contains("OpStore %r2 "), "{out}");
        assert!(out.contains("%p1 = OpCompositeExtract %uint"), "{out}");
        // Later phis name the call's block, decorations moved to the function.
        assert!(!out.contains("OpDecorate %a1 "), "{out}");
        assert!(out.contains("OpDecorate %zo0_L2 NoContraction"), "{out}");
        assert!(!out.contains("%m1"), "{out}");
        let words = crate::asm::assemble_words(&out, "vulkan1.3").expect("assembles");
        assert!(words.len() > 5);
    }

    #[test]
    fn ranges_that_differ_in_constants_share_one_function() {
        // Five copies of a 6-instruction range, each adding another constant (alone, none is worth a function).
        let mut body = String::new();
        for n in 0..5usize {
            let k = format!("%c{n}");
            body.push_str(&format!(
                "; @x\n%a{n} = OpLoad %uint %r0\n%b{n} = OpIAdd %uint %a{n} {k}\n%c{n}x = OpIMul %uint %b{n} %b{n}\n\
                 %d{n} = OpBitwiseXor %uint %c{n}x %a{n}\n%e{n} = OpShiftLeftLogical %uint %d{n} %c1\n\
                 %f{n} = OpBitwiseOr %uint %e{n} %b{n}\nOpStore %r1 %f{n}\n; @e\n"
            ));
        }
        let out = outline(&module(&body), 3);
        assert_eq!(out.matches(" = OpFunctionCall ").count(), 5, "{out}");
        assert_eq!(out.matches(" = OpFunction ").count(), 2, "{out}");
        // The function adds its parameter; the call sites pass the constants.
        assert!(out.contains("OpFunctionCall %uint %zo5 %c0 %zoq0_0"), "{out}");
        assert!(out.contains("OpFunctionCall %uint %zo5 %c3 %zoq3_0"), "{out}");
        assert!(out.contains("%zo5_L1 = OpIAdd %uint %zo5_I0 %zo5_P0"), "{out}");
        crate::asm::assemble_words(&out, "vulkan1.3").expect("assembles");
    }

    #[test]
    fn branch_out_is_left_alone() {
        let s1 = "; @x\n%q = OpIAdd %uint %c0 %c1\nOpBranch %out\n; @e\n%out = OpLabel\n";
        let text = module(&format!("{s1}{s1}").replace("%out", "%o1"));
        let out = outline(&text, 1);
        assert!(!out.contains("OpFunctionCall"));
        assert!(!out.contains("; @"));
    }
}
