//! One listing to SPIR-V assembly text: a port of `translate()` in `tools/rdna2spirv.py`.
//!
//! The preparation (re-anchoring listings with undecodable words, encoding checks, wave size, stage system
//! state) follows Python step for step. Only the straight-line compute form is translated so far; any other
//! program is refused with an `Unsupported` whose text starts with `rust:` when Python would go on.

use crate::assemble::{assemble, MAX_SHARED_BYTES};
use crate::cfg::{fold_far_branches, reachable_code, BRANCHES};
use crate::encoding::{
    mix_literal, mix_literal_inlined, restore_mix_literal, same_encoding, VOP3_TWO_DESTS,
};
use crate::gen::export::exec_changes_after_vm;
use crate::gen::{parse_int, CsInfo, Gen, Unsupported};
use crate::inputs::{Sources, Stages};
use crate::ir::{base_op, parse_listing, Insn, Kind};
use crate::lane_masks::{self, MaskReg};
use crate::structure;
use fancy_regex::Regex;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::LazyLock;

/// Wave64 markers in the instruction text (`WAVE64_RE`).
static WAVE64_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"exec_hi|v_mbcnt_hi_u32_b32|_saveexec_b64|_wrexec_b64|s_bcnt[01]_i32_b64|s_ff[01]_i32_b64|s_wqm_b64|s_bfm_b64",
    )
    .expect("regex")
});
/// Wave32-only EXEC mask ops (`WAVE32_RE`).
static WAVE32_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"_(?:saveexec|wrexec)_b32\b").expect("regex"));

fn found(re: &Regex, s: &str) -> bool {
    re.is_match(s).unwrap_or(false)
}

/// Whether an instruction can change EXEC (`writes_exec`).
pub fn writes_exec(ins: &Insn) -> bool {
    let op = base_op(&ins.op);
    let a = &ins.args;
    if op.starts_with("v_cmpx") || op.contains("saveexec") || op.contains("wrexec") {
        return true;
    }
    if op.starts_with("s_cmp_") || op.starts_with("s_cmpk_") || op.starts_with("s_bitcmp") {
        return false;
    }
    let is_exec = |i: usize| matches!(a.get(i).map(|x| &x.kind), Some(Kind::Special(t)) if t.starts_with("exec"));
    is_exec(0) || (VOP3_TWO_DESTS.contains(&op) && a.len() > 1 && is_exec(1))
}

/// Dwords from LDS address 0 to the end of a DS instruction's constant-offset access (`ds_const_extent`).
fn ds_const_extent(op: &str, key: &str, value: i128) -> i128 {
    let (size, start) = if key == "offset" {
        let size = if op.contains("b128") {
            16
        } else if op.contains("b96") {
            12
        } else if op.contains("b64") {
            8
        } else if ["_u16", "_i16", "_b16"].iter().any(|s| op.contains(s)) {
            2
        } else if ["_u8", "_i8", "_b8"].iter().any(|s| op.contains(s)) {
            1
        } else {
            4
        };
        (size, value)
    } else {
        let size = if op.ends_with("_b64") { 8 } else { 4 };
        (
            size,
            value * size * if op.contains("st64") { 64 } else { 1 },
        )
    };
    (start + size - 1).div_euclid(4) + 1
}

/// The dwords of LDS the constant offsets of `insns` reach, at least `need`.
pub(crate) fn lds_need(insns: &[Insn], mut need: i128) -> i128 {
    for ins in insns {
        let op = ins.op.as_str();
        if !op.starts_with("ds_")
            || ["ds_swizzle", "ds_bpermute", "ds_permute"]
                .iter()
                .any(|p| op.starts_with(p))
        {
            continue;
        }
        for m in &ins.mods {
            let (k, v) = m.split_once(':').unwrap_or((m, ""));
            if !v.starts_with(|c: char| c.is_ascii_digit()) {
                continue;
            }
            if matches!(k, "offset" | "offset0" | "offset1") {
                if let Some(v) = parse_int(v) {
                    need = need.max(ds_const_extent(op, k, v));
                }
            }
        }
    }
    need
}

/// Re-anchors a listing with undecodable words to the blob offsets of its instructions and keeps the reachable
/// code (the `info["invalid"]` branch of `translate`).
fn reanchor(
    src: &Sources,
    code_start: usize,
    code_end: Option<usize>,
    insns: Vec<Insn>,
) -> Result<Vec<Insn>, Unsupported> {
    let blob = src
        .native_blob()
        .map_err(|e| Unsupported(format!("native blob: {e}")))?;
    let mut pos = code_start;
    let mut normalized = BTreeSet::new();
    let mut out = Vec::with_capacity(insns.len());
    for mut ins in insns {
        let enc = ins.enc.clone().unwrap_or_default();
        let (op, count) = (ins.op.clone(), ins.args.len());
        let mut at = Some(pos);
        let mut skipped = 0;
        loop {
            let p = at.expect("position");
            let raw = blob.get(p..(p + enc.len()).min(blob.len())).unwrap_or(&[]);
            if same_encoding(raw, &enc, &op, count) {
                break;
            }
            if let Some(lit) = mix_literal(raw, &enc, base_op(&op)) {
                let raw = raw.to_vec();
                restore_mix_literal(&mut ins, &raw, lit);
                break;
            }
            skipped += 4;
            at = Some(p + 4);
            if skipped > 4096 || p + 4 >= blob.len() {
                at = None;
                break;
            }
        }
        let at = match at {
            Some(at) => at,
            None => {
                if pos + enc.len() > blob.len() {
                    return Err(Unsupported("undecodable words (cannot re-anchor)".into()));
                }
                normalized.insert(pos);
                pos
            }
        };
        ins.pc = at;
        pos = at + enc.len();
        out.push(ins);
    }
    // Beyond Python: a kind-6 program can open with a shorter digest prologue than the 36 bytes fspx_unpack looks
    // for (2 groups of 3 words instead of 3), so its listing starts at 0 in the prologue. Each group opens with a
    // VOP3 word of opcode 0x180 (0xD580xxxx), which gfx10 cannot execute: the entry is past the groups.
    let entry = code_start + digest_prologue(&blob, code_start);
    let mut out = out;
    if entry > code_start {
        out.retain(|i| i.pc >= entry);
    }
    let out = fold_far_branches(out);
    let out = reachable_code(&out, code_end)?;
    if out.iter().any(|i| normalized.contains(&i.pc)) {
        return Err(Unsupported(
            "reachable instruction with normalized encoding".into(),
        ));
    }
    Ok(out)
}

/// Beyond Python: `s_sethalt 0` (resume) does nothing, and `s_sethalt` right before `s_endpgm` (the library's error
/// programs store a marker, halt, end) ends the wave as the `s_endpgm` does: on the host a halted wave would only
/// keep the dispatch from finishing. Both become `s_nop 0` (same offset, so branch targets stay); any other halt is
/// still refused.
fn quiet_halts(insns: &mut [Insn]) {
    for i in 0..insns.len() {
        if base_op(&insns[i].op) != "s_sethalt" {
            continue;
        }
        let off = matches!(insns[i].args.first().map(|a| &a.kind), Some(Kind::Imm(0)));
        let ends = insns
            .get(i + 1)
            .is_some_and(|n| base_op(&n.op) == "s_endpgm");
        if off || ends {
            insns[i].op = "s_nop".into();
            insns[i].args = vec![crate::ir::Operand::new(Kind::Imm(0))];
        }
    }
}

/// Bytes of a digest prologue at `at`: groups of 3 words, each `0xD580xxxx`, a v_cndmask_b32 to v255 and a data word.
fn digest_prologue(blob: &[u8], at: usize) -> usize {
    let word = |p: usize| {
        blob.get(p..p + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let mut n = 0;
    while let (Some(a), Some(b), Some(_)) = (word(at + n), word(at + n + 4), word(at + n + 8)) {
        if a >> 16 != 0xD580 || b & 0xFFFE_0000 != 0x03FE_0000 {
            break;
        }
        n += 12;
    }
    n
}

/// Refuses an instruction whose printed encoding is not the bytes at its offset (`check_printed_encodings`).
fn check_printed_encodings(
    src: &Sources,
    code_start: usize,
    code_end: Option<usize>,
    insns: &mut [Insn],
) -> Result<(), Unsupported> {
    let Some(end) = code_end.filter(|&e| e > code_start) else {
        return Ok(());
    };
    if !src.has_native() {
        return Ok(());
    }
    let Ok(blob) = src.native_blob() else {
        return Ok(());
    };
    if end > blob.len() {
        return Ok(());
    }
    for ins in insns.iter_mut() {
        let Some(enc) = ins.enc.clone().filter(|e| !e.is_empty()) else {
            continue;
        };
        let raw = blob
            .get(ins.pc..(ins.pc + enc.len()).min(blob.len()))
            .unwrap_or(&[])
            .to_vec();
        if same_encoding(&raw, &enc, &ins.op, ins.args.len()) {
            continue;
        }
        if let Some(lit) = mix_literal(&raw, &enc, base_op(&ins.op)) {
            restore_mix_literal(ins, &raw, lit);
            continue;
        }
        if mix_literal_inlined(&blob, ins.pc, &enc, base_op(&ins.op)) {
            continue;
        }
        return Err(Unsupported(format!(
            "{} at 0x{:x}: the blob holds {}, LLVM printed {} (a field the disassembler dropped)",
            ins.op,
            ins.pc,
            hex(&raw),
            hex(&enc)
        )));
    }
    Ok(())
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Translation options beyond Python's defaults.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Wave64 vertex, pixel and geometry shaders exact on narrower subgroups, as partially filled waves (`gen::lanes`).
    pub wave64_graphics_emulate: bool,
    /// Wave64 compute and mesh shaders exact on any subgroup size (`--wave64-emulate`, Python's `g.emulate`): the
    /// 64-lane wave runs in workgroup-memory exchange rounds (`gen::emulate`).
    pub wave64_emulate: bool,
    /// Beyond Python, with `wave64_emulate`: a wave64 compute shader whose lanes provably do not need each other
    /// (`w64_lane_local::prove`) runs every lane alone, with no exchange rounds; the others stay emulated.
    /// `Memory::Ordered` takes only programs with nothing the emulation would order between lanes,
    /// `Memory::RaceFree` assumes the lanes of a wave do not race on memory. `None`: always the emulation.
    pub wave64_lane_local: Option<crate::w64_lane_local::Memory>,
    /// With `wave64_lane_local`: a program whose `s_barrier` is inside control flow may become a lane-local
    /// barrier-round dispatcher although its emulated form is structured (one wave per group, barriers in place).
    /// Off, such a program stays emulated: a working structured module is not turned into a dispatcher.
    pub wave64_lane_local_dispatcher: bool,
    /// Beyond Python: smaller modules with the same semantics (`gen::compact`): typed float constants and helper
    /// functions for the repeated idioms. `check-xlate` leaves it off to compare with Python's text.
    pub compact: bool,
    /// Beyond Python: the title window's page-table entry read as one 64-bit load (`host_addr_inline`) instead of
    /// two 32-bit loads and the 64-bit combine. Same value (the table is a buffer device address, 8-byte aligned,
    /// each entry one little-endian u64). `RC_NO_TW64=1` (translate) keeps the two loads.
    pub tw64: bool,
    /// Beyond Python: an `s_buffer_load_dwordxN` (N > 1) with a register offset checks its dwords against the V#
    /// size once (`avail` = how many fit, 64-bit math once) and then per dword with a 32-bit compare, instead of a
    /// 64-bit add and compare per dword. Same results. `RC_NO_SBOUND=1` (translate) keeps the per-dword form.
    pub sbound: bool,
    /// Beyond Python: in a compute shader without workgroup memory, every helper function (all but `%main`) gets
    /// the `DontInline` function control (`passes::dont_inline`), so the driver keeps one copy of e.g. the
    /// run-time format decode instead of one per call site. A hint only: the same semantics. `RC_NO_NOINLINE=1`
    /// (translate) leaves the controls as before.
    pub noinline: bool,
    /// Beyond Python: instruction expansions that repeat (up to value and register names) become one module
    /// function each, called from every place (`outline::outline`): the same instructions in the same order, so the
    /// same semantics. `RC_NO_OUTLINE=1` (translate) keeps them inline.
    pub outline: bool,
    /// Beyond Python: block-local register forwarding in `%main` (`regfwd::forward`): known register values replace
    /// their loads, overwritten stores and dead pure instructions go. `RC_NO_FORWARD=1` (translate) keeps them.
    pub forward: bool,
}

/// The fewest instructions an outlined function has (`RC_OUTLINE_MIN`, default 3): short expansions stay
/// inline, where a call would cost more than it saves.
fn outline_min_insns() -> usize {
    pl6_env::var("RC_OUTLINE_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(3)
}

/// Translates the listing at `path` to SPIR-V assembly text (`translate`). `stages` is the root's carve index.
pub fn translate(path: &Path, stages: &Stages) -> Result<String, Unsupported> {
    translate_with(path, stages, &Options::default())
}

/// [`translate`] with [`Options`].
pub fn translate_with(path: &Path, stages: &Stages, opts: &Options) -> Result<String, Unsupported> {
    translate_full(path, stages, opts).map(|t| t.text)
}

/// A translation and what the caller may want to know about it.
#[derive(Clone, Debug)]
pub struct Translated {
    /// SPIR-V assembly text.
    pub text: String,
    /// The program's stage.
    pub stage: String,
    /// The program runs in 64-lane waves.
    pub wave64: bool,
    /// The wave64 graphics emulation (`gen::lanes`) is in the module.
    pub wave64_graphics_emulated: bool,
}

impl Translated {
    fn of(g: &Gen, text: String) -> Self {
        Self {
            text,
            stage: g.stage.clone(),
            wave64: g.wave64,
            wave64_graphics_emulated: g.ps.w64.enabled,
        }
    }
}

/// [`translate_with`], with the facts of [`Translated`].
pub fn translate_full(
    path: &Path,
    stages: &Stages,
    opts: &Options,
) -> Result<Translated, Unsupported> {
    let text = std::fs::read(path).map_err(|e| Unsupported(format!("{}: {e}", path.display())))?;
    let src = Sources::of_listing(path);
    let mut g = Gen::default();
    let text = translate_into(&mut g, &src, &String::from_utf8_lossy(&text), stages, opts)?;
    Ok(Translated::of(&g, text))
}

/// A translated program: the module's assembly text and the generator state the index metadata is read from.
#[derive(Debug)]
pub struct Program {
    /// SPIR-V assembly text.
    pub asm: String,
    /// The generator after assembly (`translate.last_gen`).
    pub gen: Gen,
}

/// Translates a listing held in memory. `src` names the program and the root its inputs (`fspx/`, `fssm/`,
/// `.dxbc`) are read from, as for a listing at `<src.root>/disasm/<src.name>.s`.
pub fn translate_program(
    src: &Sources,
    text: &str,
    stages: &Stages,
    opts: &Options,
) -> Result<Program, Unsupported> {
    let mut gen = Gen::default();
    let asm = translate_into(&mut gen, src, text, stages, opts)?;
    Ok(Program { asm, gen })
}

/// The body of `translate`: leaves the generator in `g`. (`g` is rebound mutably so the body's `&mut g` calls read
/// as before the split.)
fn translate_into(
    g: &mut Gen,
    src: &Sources,
    text: &str,
    stages: &Stages,
    opts: &Options,
) -> Result<String, Unsupported> {
    let asm = translate_into_raw(g, src, text, stages, opts)?;
    // Compute only, and only without workgroup memory: mesh shaders grew 2.6-3.3x with calls (NVIDIA), and a
    // non-inlined call next to workgroup atomics changed results in the offline A/B harness.
    let workgroup = asm
        .lines()
        .any(|l| l.contains(" = OpVariable ") && l.trim_end().ends_with(" Workgroup"));
    let real_calls = opts.noinline && g.stage == "cs" && !workgroup;
    // Not where the helpers are real calls: even with the calls left in %main the driver binary grew (exab2,
    // lib_cs_00907: 254464 -> 270336 bytes; with the calls outlined too 333056). RC_OUTLINE_REAL_CALLS=1 outlines
    // there anyway, keeping the calls in %main.
    // PL6 (C3) RC_MEM_HELPERS=1|2 (P3): compute without workgroup memory outlines its memory-instruction ranges
    // (`gen::mem_helpers::plan`).
    let mem = crate::gen::mem_helpers::plan(g.stage == "cs" && !workgroup, real_calls);
    let asm = if let Some(p) = mem.filter(|_| opts.outline) {
        crate::outline::outline_only(&asm, p.min_insns, p.calls_stay, &|op| p.keep(op))
    } else if opts.outline && (!real_calls || pl6_env::var_os("RC_OUTLINE_REAL_CALLS").is_some()) {
        crate::outline::outline_with(&asm, outline_min_insns(), real_calls)
    } else {
        crate::outline::strip_marks(&asm)
    };
    let asm = if opts.forward { crate::regfwd::forward(&asm) } else { asm };
    Ok(if real_calls {
        // PL6 Q3 RC_DESC_LOOKUP_INLINE=1: the descriptor lookup stays a plain function (the driver may inline it).
        if pl6_env::var_os("RC_DESC_LOOKUP_INLINE").is_some_and(|v| v == "1") {
            crate::passes::dont_inline_but(&asm, &["%desc_lookup_fn"])
        } else {
            crate::passes::dont_inline(&asm)
        }
    } else {
        asm
    })
}

fn translate_into_raw(
    g: &mut Gen,
    src: &Sources,
    text: &str,
    stages: &Stages,
    opts: &Options,
) -> Result<String, Unsupported> {
    let ms_ll = pl6_env::var_os("RC_MS_LANE_LOCAL").is_some();
    if !(opts.wave64_emulate && (opts.wave64_lane_local.is_some() || ms_ll)) {
        return translate_into_mode(g, src, text, stages, opts, &mut None);
    }
    // Lane-local first; a program the prover or the generator refuses is translated again, emulated.
    let mut refused = Some(None);
    match translate_into_mode(g, src, text, stages, opts, &mut refused) {
        Err(_) if matches!(refused, Some(Some(_))) => {}
        r => return r,
    }
    let r = translate_into_mode(g, src, text, stages, opts, &mut None);
    g.ll.fail = refused.flatten();
    r
}

/// The body of [`translate_into_raw`]. `lane_local`: `Some` = try the lane-local lowering of a wave64 compute
/// shader; it is set to the reason when that lowering (and nothing before it) fails.
#[allow(clippy::needless_borrow)]
fn translate_into_mode(
    g: &mut Gen,
    src: &Sources,
    text: &str,
    stages: &Stages,
    opts: &Options,
    lane_local: &mut Option<Option<String>>,
) -> Result<String, Unsupported> {
    let mut g = g;
    let listing = parse_listing(&src.name, text);
    let stage = stages.stage_of(&src.name);
    if !["vs", "ps", "cs", "ms", "gs"].contains(&stage.as_str()) {
        return Err(Unsupported(format!("stage {stage}")));
    }
    let mut insns = listing.insns;
    if insns.is_empty() {
        return Err(Unsupported(
            "no instructions (nothing tab-indented?)".into(),
        ));
    }
    if listing.invalid > 0 {
        insns = reanchor(src, listing.code_start, listing.code_end, insns)?;
    } else {
        check_printed_encodings(src, listing.code_start, listing.code_end, &mut insns)?;
    }
    quiet_halts(&mut insns);
    *g = Gen::new(&stage, true, true);
    g.compact = opts.compact;
    g.tw64 = opts.tw64;
    // PL6 page map and witness (RC_NO_VA_PAGE_MAP=1 / RC_NO_WITNESS=1: off, the module as before them).
    g.page_map = crate::assemble::page_map_on();
    g.witness = crate::assemble::witness_on();
    // PL6 (Q3) RC_ADDR_RUNS=1 (`gen::addr_runs`): every stage.
    g.addr_runs.on = crate::gen::addr_runs::enabled();
    g.module_id = crate::gen::memory::witness_module_id(&src.name);
    if pl6_env::var_os("RC_HI_LANE_REPORT").is_some() {
        eprintln!("hi_lane_module {:08x} {}", g.module_id, src.name);
    }
    // PL6 (Q3) RC_VALUE_CAPTURE (`gen::value_capture`): pixel shaders.
    if stage == "ps" {
        g.value_capture = crate::gen::value_capture::Plan::from_env(g.module_id);
    }
    g.sbound = opts.sbound;
    g.outline_marks = opts.outline;
    g.exec_static_true = !insns.iter().any(writes_exec);
    g.round_mode = insns.iter().any(|i| {
        i.op == "s_round_mode"
            || (i.op.starts_with("s_setreg")
                && i.args
                    .first()
                    .is_some_and(|a| a.text().contains("HW_REG_MODE")))
    });
    let marks: BTreeSet<&str> = insns
        .iter()
        .filter(|i| {
            let mut s = i.op.clone();
            for x in &i.args {
                s.push(' ');
                s.push_str(x.text());
            }
            found(&WAVE64_RE, &s)
        })
        .map(|i| base_op(&i.op))
        .collect();
    let strict_w64 = !marks.is_empty();
    let code_w64 = strict_w64
        || insns.iter().any(|i| {
            base_op(&i.op).ends_with("_b64")
                && i.args
                    .iter()
                    .any(|x| matches!(&x.kind, Kind::Special(t) if t == "exec" || t == "vcc"))
        });
    let code_w32 = insns.iter().any(|i| found(&WAVE32_RE, &i.op));
    let fssm_ws = src.fssm_wave_size();
    let fspx_ws = if fssm_ws.is_none() {
        src.fspx_wave_size()
    } else {
        None
    };
    if let Some(ws) = fssm_ws {
        if ws == 32 && code_w64 {
            return Err(Unsupported(
                "FSSM wave32 header contradicts wave64 code".into(),
            ));
        }
        if ws == 64 && code_w32 {
            return Err(Unsupported(
                "FSSM wave64 header contradicts wave32 code".into(),
            ));
        }
        g.wave64 = ws == 64;
    } else if let Some(ws) = fspx_ws {
        if ws == 32 && marks.iter().any(|m| *m != "s_bfm_b64") {
            return Err(Unsupported(
                "FSPX wave32 dispatch state contradicts wave64 code".into(),
            ));
        }
        if ws == 64 && code_w32 {
            return Err(Unsupported(
                "FSPX wave64 dispatch state contradicts wave32 code".into(),
            ));
        }
        g.wave64 = ws == 64;
    } else {
        // Beyond Python: with no header, a wave32-only EXEC op (s_*_saveexec_b32) outweighs the weak wave64 hints,
        // a 64-bit SALU op on exec/vcc and s_bfm_b64 (wave32 code moves 64-bit data through the vcc pair and
        // builds 64-bit bit masks too, as the FSPX check above allows); the other wave64 markers win over it.
        let strong_w64 = marks.iter().any(|m| *m != "s_bfm_b64");
        g.wave64 = strong_w64 || (code_w64 && !code_w32) || stage == "ms";
    }
    // A wave64 listing written before the native decoder named lane-mask SGPR pairs (llvm-mc's, an exe root's
    // disasm\*.s) gets the pairs here; RC_WAVE64_SDST32=1 keeps the one-SGPR text (as the decoder's switch does),
    // RC_NO_W64_TEXT_PAIRS=1 turns off only this pass.
    if g.wave64 && pl6_env::var_os("RC_WAVE64_SDST32").is_none() && pl6_env::var_os("RC_NO_W64_TEXT_PAIRS").is_none() {
        crate::ir::widen_wave64_lane_masks(&mut insns);
    }
    if stage == "vs" || stage == "ms" || stage == "gs" {
        let insns = crate::stage_vsms::prepare(&mut g, &src, insns)?;
        // PL6 (Y2) RC_MS_LANE_LOCAL: a wave64 mesh program per lane first (`stage_vsms::finish`).
        g.ll.ms = lane_local.is_some() && pl6_env::var_os("RC_MS_LANE_LOCAL").is_some() && ms_ll_listed(&src.name, "RC_MS_LANE_LOCAL_LIST");
        g.ll.local32_listed = ms_ll_listed(&src.name, "RC_MS_LL_LOCAL32_LIST");
        let level = pl6_env::var("RC_MS_LANE_LOCAL").unwrap_or_default();
        g.ll.level2 = g.ll.ms && (level == "2" || level == "3");
        g.ll.level3 = g.ll.ms && level == "3";
        return crate::stage_vsms::finish(&mut g, insns, opts).map_err(|e| {
            if g.ll.ms {
                *lane_local = Some(Some(e.0.clone()));
            }
            e
        });
    }
    if stage == "ps" {
        crate::gen::stage_ps::setup(&mut g, &src, &insns)?;
    } else if stage != "cs" {
        return Err(Unsupported(format!("rust: stage {stage}")));
    }
    if stage == "cs" {
        setup_cs(&mut g, &src, &insns)?;
    }
    if opts.wave64_emulate && g.wave64 && stage == "cs" {
        if lane_local.is_some() && opts.wave64_lane_local.is_some() {
            g.ll.on = true;
        } else {
            let [x, y, z] = g.cs.as_ref().expect("cs").size;
            g.x.on = true;
            g.x.lanes = (x * y * z).div_ceil(64) * 64;
        }
    }
    let insns = fold_far_branches(insns);
    let is_branch = |i: &Insn| BRANCHES.contains(&base_op(&i.op));
    if stage == "ps" {
        crate::gen::stage_ps::after_fold(&mut g, &insns, insns.iter().any(is_branch))?;
    }
    if g.wave64 && opts.wave64_graphics_emulate && ["vs", "ps"].contains(&stage.as_str()) {
        g.ps.w64 = crate::gen::lanes::Wave64Gfx::new(&insns);
    }
    if g.wave64
        && !g.ps.w64.enabled
        && ["vs", "ps", "gs"].contains(&stage.as_str())
        && insns
            .iter()
            .any(|i| matches!(base_op(&i.op), "v_readlane_b32" | "v_writelane_b32"))
    {
        // wave64_halves.analyse decides how these lower on 32-wide subgroups (not ported).
        return Err(Unsupported(
            "rust: wave64 graphics readlane/writelane".into(),
        ));
    }
    if insns.iter().any(|i| is_branch(i) && i.is_empty()) {
        return Err(Unsupported("branch without encoding".into()));
    }
    if g.x.on {
        crate::emulate::translate_emulated(&mut g, &insns)?;
        return assemble(&mut g);
    }
    if g.ll.on {
        let memory = opts.wave64_lane_local.unwrap_or_default();
        let dispatcher = opts.wave64_lane_local_dispatcher;
        return translate_lane_local(&mut g, &insns, memory, dispatcher).map_err(|e| {
            *lane_local = Some(Some(e.0.clone()));
            e
        });
    }
    if insns.iter().any(is_branch) {
        translate_blocks(&mut g, &insns)?;
        return assemble(&mut g);
    }
    g.exp.vm_latch = g.stage == "ps" && exec_changes_after_vm(&[&insns[..]], &[vec![]]);
    park_masks(&mut g, &[&insns[..]], &[vec![]]);
    // PL6 (Q3): one block, no successors.
    plan_q3(&mut g, &insns, &[insns.to_vec()], &[vec![]]);
    fit_shared_memory(&mut g);
    let end = insns
        .iter()
        .position(|i| base_op(&i.op) == "s_endpgm")
        .unwrap_or(insns.len());
    g.exec_changes = insns[..end].iter().any(Gen::may_write_exec);
    g.insns(0, &insns[..end])?;
    assemble(&mut g)
}

/// Compute system registers and LDS from the dispatch state (the `stage == "cs"` part of `translate`).
fn setup_cs(g: &mut Gen, src: &Sources, insns: &[Insn]) -> Result<(), Unsupported> {
    let [rsrc2, lx, ly, lz] = src.cs_dispatch_state()?;
    let threads = u64::from(lx) * u64::from(ly) * u64::from(lz);
    if !(1..=1024).contains(&threads) {
        return Err(Unsupported("CS group size".into()));
    }
    let user = (rsrc2 >> 1) & 31;
    g.cs = Some(CsInfo {
        user,
        tgid: (0..3).filter(|c| (rsrc2 >> (7 + c)) & 1 != 0).collect(),
        tid: (rsrc2 >> 11) & 3,
        size: [lx, ly, lz],
        tg_size: (rsrc2 >> 10) & 1 != 0,
    });
    let declared = ((rsrc2 >> 15) & 0x1FF) * 128;
    let need = lds_need(insns, i128::from(declared));
    g.lds_declared = declared;
    g.lds_need = need as u32;
    if need > i128::from(declared) {
        g.lds_dwords = declared;
        g.lds_bound = Some(declared);
        g.cu(declared);
    } else {
        let mut n = 16i128;
        while n < need {
            n *= 2;
        }
        g.lds_dwords = n.min(16384) as u32;
    }
    let lds = g.lds_dwords.max(1);
    g.cu(lds);
    g.cu(lds - 1);
    for i in user..user + 3 {
        g.cu(i);
    }
    Ok(())
}

/// A branch's byte target (`target` in `translate`).
fn branch_target(ins: &Insn) -> Result<usize, Unsupported> {
    if let Some(t) = ins.target {
        return Ok(t);
    }
    let v = ins
        .args
        .iter()
        .find_map(|a| match a.kind {
            Kind::Imm(v) => Some((v & 0xFFFF) as i64),
            _ => None,
        })
        .ok_or_else(|| Unsupported("branch without offset".into()))?;
    let off = if v & 0x8000 != 0 { v - 0x10000 } else { v };
    usize::try_from((ins.pc + ins.len()) as i64 + 4 * off)
        .map_err(|_| Unsupported("branch target outside code".into()))
}

/// Splits the program into basic blocks, translates each one, and leaves the blocks and their successors in `g`
/// for `assemble` to place (the branchy half of `translate`, without wave64 emulation or barrier rounds).
pub(crate) fn translate_blocks(g: &mut Gen, insns: &[Insn]) -> Result<(), Unsupported> {
    let is_branch = |i: &Insn| BRANCHES.contains(&base_op(&i.op));
    let (blocks, raw_edges, succ) = build_blocks(g, insns)?;
    let refs: Vec<&[Insn]> = blocks.iter().map(Vec::as_slice).collect();
    g.exp.vm_latch = g.stage == "ps" && exec_changes_after_vm(&refs, &succ);
    park_masks(g, &refs, &succ);
    // PL6 (C3) RC_W32_SCC_DEAD=1: a native wave32 compute shader skips the subgroup vote that gives a lane-mask op
    // its SCC where no reader can see that SCC (`w64_emulate_opt::scc_live_outs`, the analysis the emulation and
    // lane-local forms already use for the same skip). libgfx/lib_cs_01659: 1834 OpGroupNonUniformAny, most dead.
    if g.stage == "cs"
        && !g.wave64
        && !g.x.on
        && !g.ll.on
        && pl6_env::var_os("RC_W32_SCC_DEAD").is_some()
    {
        g.x.scc_live = Some(crate::w64_emulate_opt::scc_live_outs(&blocks, &succ));
        g.w32_scc_dead = true;
    }
    g.bar_rounds = needs_barrier_rounds(g, &blocks, &succ);
    plan_q3(g, insns, &blocks, &succ);
    fit_shared_memory(g);
    g.exec_changes = blocks.iter().flatten().any(Gen::may_write_exec);
    let end = blocks.len() as u32;
    g.x.seg = end + 1;
    translate_block_loop(g, &blocks, &raw_edges, &succ, end, is_branch)
}

/// PL6 (Q3): the plans of RC_DESC_MEMO, RC_ADDR_CACHE and RC_LOOP_PROBE, for the native and the emulated
/// (`emulate::translate_emulated`) translation of the same blocks.
pub(crate) fn plan_q3(g: &mut Gen, insns: &[Insn], blocks: &[Vec<Insn>], succ: &[Vec<usize>]) {
    plan_desc_memo(g, blocks, succ);
    // RC_ADDR_CACHE=1 (`gen::addr_cache`): compute without workgroup memory only, where the outliner does not run
    // (`translate_into`): elsewhere the slot arguments would keep equal ranges from being shared.
    g.addr_cache.on = crate::gen::addr_cache::enabled()
        && g.stage == "cs"
        && !insns.iter().any(|i| i.op.starts_with("ds_"));
    if g.addr_cache.on {
        g.addr_cache.in_loop = crate::gen::desc_memo::loop_blocks(succ);
    }
    // RC_LOOP_PROBE=1|2 (`gen::loop_probe`): compute (native, emulated, lane-local), not in barrier rounds.
    if g.stage == "cs" && !g.bar_rounds {
        let pcs: Vec<u32> = blocks.iter().map(|b| b.first().map_or(0, |i| i.pc as u32)).collect();
        g.loop_probe = crate::gen::loop_probe::Plan::new(crate::gen::loop_probe::mode(), succ, &pcs);
        let capture = crate::gen::loop_probe::capture_for(g.module_id);
        if let Some(p) = &mut g.loop_probe {
            p.set_capture(capture);
            p.heads = crate::gen::loop_probe::heads_for(g.module_id);
        }
    }
}

/// PL6 (Q3) RC_DESC_MEMO=1: the descriptor-lookup memo plan (`gen::desc_memo`), not with barrier rounds. The
/// wave64 emulation is fine: the memo lives in `Function` variables, which a segment boundary does not cut, and its
/// keys are values (base pair, words), not register stores. RC_DESC_MEMO_STATS=1 prints the counts.
pub(crate) fn plan_desc_memo(g: &mut Gen, blocks: &[Vec<Insn>], succ: &[Vec<usize>]) {
    // PL6 (Q3) RC_DESC_MEMO_ROUNDS=1 (with RC_DESC_MEMO=1): barrier-round programs too (mesh lib_ms_08058: 28 T#
    // loads at 14 (base, offset) keys), address keys only. An address key is checked against the base pair's value
    // at each use and the program writes no memory, so it does not depend on how the rounds restore registers;
    // register keys do (every SGPR store must clear them) and are dropped. NOT BUILT when written (2026-11-30):
    // spirv-val in the dry-run is the check that the round scheduler's outlined functions do not reach the memo's
    // `Function` variables (a module that fails falls back).
    let rounds = g.bar_rounds && crate::gen::desc_memo::rounds_enabled();
    if !crate::gen::desc_memo::enabled() || (g.bar_rounds && !rounds) {
        return;
    }
    g.desc_memo = crate::gen::desc_memo::plan(blocks, succ);
    if rounds {
        if let Some(p) = &mut g.desc_memo {
            p.reg_keys.clear();
            p.reg_sites.clear();
        }
        if g.desc_memo.as_ref().is_some_and(|p| p.keys.is_empty()) {
            g.desc_memo = None;
        }
    } else if crate::gen::desc_memo::reg_dirty_enabled() {
        // PL6 (Q3) RC_DESC_MEMO_REG_DIRTY=1: register keys by a valid bit cleared at each SGPR store (NOT BUILT).
        if let Some(p) = &mut g.desc_memo {
            crate::gen::desc_memo::set_reg_dirty(p, blocks);
        }
    }
    if pl6_env::var_os("RC_DESC_MEMO_STATS").is_some() {
        let lookups = blocks.iter().flatten().filter(|i| base_op(&i.op).starts_with("image_")).count();
        let looped = crate::gen::desc_memo::loop_blocks(succ);
        let in_loop = blocks
            .iter()
            .enumerate()
            .filter(|(b, _)| looped[*b])
            .map(|(_, blk)| blk.iter().filter(|i| base_op(&i.op).starts_with("image_")).count())
            .sum::<usize>();
        let writes = blocks.iter().flatten().any(|i| crate::gen::desc_memo::writes_memory(&i.op));
        match &g.desc_memo {
            Some(p) => eprintln!(
                "desc_memo: {} image ops ({} in loops) | loaded-descriptor sites {} ({} in loops) | address keys {} \
                 sites {} bases {} dropped {} | register keys {} sites {}",
                lookups,
                in_loop,
                p.seen,
                p.in_loops,
                p.keys.len(),
                p.sites.len(),
                p.bases.len(),
                p.dropped,
                p.reg_keys.len(),
                p.reg_sites.len()
            ),
            None => eprintln!(
                "desc_memo: {} image ops ({} in loops) | no plan ({})",
                lookups,
                in_loop,
                if writes { "writes memory" } else { "no key" }
            ),
        }
    }
}

/// A wave64 compute shader with every lane running alone (`w64_lane_local`): the prover's approval, the native
/// block translation with each vote and first-lane read taken from the lane itself, and the check that nothing
/// in the module still asks the subgroup. Any `Err` sends the program to the emulation.
fn translate_lane_local(
    g: &mut Gen,
    insns: &[Insn],
    memory: crate::w64_lane_local::Memory,
    dispatcher: bool,
) -> Result<String, Unsupported> {
    use crate::w64_emulate_opt as opt;
    let is_branch = |i: &Insn| BRANCHES.contains(&base_op(&i.op));
    let (blocks, raw_edges, succ) = build_blocks(g, insns)?;
    let refs: Vec<&[Insn]> = blocks.iter().map(Vec::as_slice).collect();
    park_masks(g, &refs, &succ);
    let scc_live = opt::scc_live_outs(&blocks, &succ);
    g.ll.proof = crate::w64_lane_local::prove(&blocks, &raw_edges, &succ, &g.lanes, &scc_live, memory).map_err(
        |e| {
            if pl6_env::var_os("RC_W64_LL_SURVEY").is_none() {
                return Unsupported(format!("lane-local: {e}"));
            }
            // The survey: everything the prover refuses, not only the first.
            let all = crate::w64_lane_local::blockers(&blocks, &raw_edges, &succ, &g.lanes, &scc_live, None);
            Unsupported(format!("lane-local: {e} ;; all: {}", all.join(" ;; ")))
        },
    )?;
    g.bar_rounds = needs_barrier_rounds(g, &blocks, &succ);
    if g.bar_rounds && !dispatcher {
        // The emulation's own plan for this program (`emulate::translate_emulated`): structured or not.
        let [x, y, z] = g.cs.as_ref().expect("cs").size;
        let lanes = (x * y * z).div_ceil(64) * 64;
        let (folds, chain, absorbed) = opt::find_local_exec_folds(&blocks, &raw_edges, &succ, &g.lanes, &scc_live);
        let plan = opt::plan_structured_emulation(
            &blocks, &raw_edges, &succ, &folds, &chain, &absorbed, &g.lanes, &scc_live, lanes,
        );
        if plan.is_some() {
            return Err(Unsupported(
                "lane-local: proved, but it would turn a structured emulated module into a barrier-round \
                 dispatcher (only for a listed program)"
                    .into(),
            ));
        }
    }
    g.x.scc_live = Some(scc_live);
    plan_q3(g, insns, &blocks, &succ);
    fit_shared_memory(g);
    g.exec_changes = blocks.iter().flatten().any(Gen::may_write_exec);
    if blocks.len() == 1 && !insns.iter().any(is_branch) {
        // Straight line, as `translate` does it.
        let end = insns
            .iter()
            .position(|i| base_op(&i.op) == "s_endpgm")
            .unwrap_or(insns.len());
        g.insns(0, &insns[..end])?;
    } else {
        let end = blocks.len() as u32;
        g.x.seg = end + 1;
        translate_block_loop(g, &blocks, &raw_edges, &succ, end, is_branch)?;
    }
    let text = assemble(g)?;
    match g.ll.fail.take() {
        Some(why) => Err(Unsupported(format!("lane-local: {why}"))),
        None => Ok(text),
    }
}

/// The basic blocks of a program (`translate`'s leaders, edges and node splitting): (blocks, raw edges,
/// successors).
#[allow(clippy::type_complexity)]
pub(crate) fn build_blocks(
    g: &mut Gen,
    insns: &[Insn],
) -> Result<(Vec<Vec<Insn>>, Vec<Vec<usize>>, Vec<Vec<usize>>), Unsupported> {
    let is_branch = |i: &Insn| BRANCHES.contains(&base_op(&i.op));
    let mut leaders = BTreeSet::from([insns[0].pc]);
    let mut targets = Vec::new();
    for ins in insns.iter().filter(|i| is_branch(i)) {
        let t = branch_target(ins)?;
        leaders.insert(t);
        leaders.insert(ins.pc + ins.len());
        targets.push(t);
    }
    let pcs: BTreeSet<usize> = insns.iter().map(|i| i.pc).collect();
    let starts: Vec<usize> = leaders.into_iter().filter(|p| pcs.contains(p)).collect();
    let index: HashMap<usize, usize> = starts.iter().enumerate().map(|(n, &p)| (p, n)).collect();
    if targets.iter().any(|t| !index.contains_key(t)) {
        return Err(Unsupported("branch target outside code".into()));
    }
    let mut blocks: Vec<Vec<Insn>> = vec![Vec::new(); starts.len()];
    for n in 0..=blocks.len() {
        g.cu(n as u32);
    }
    let mut cur = 0;
    for ins in insns {
        if let Some(&n) = index.get(&ins.pc) {
            cur = n;
        }
        blocks[cur].push(ins.clone());
    }
    let mut raw_edges: Vec<Vec<usize>> = Vec::with_capacity(blocks.len());
    for (n, blk) in blocks.iter().enumerate() {
        let last = blk
            .iter()
            .find(|i| base_op(&i.op) == "s_endpgm" || is_branch(i));
        let fall: Vec<usize> = if n + 1 < blocks.len() {
            vec![n + 1]
        } else {
            vec![]
        };
        raw_edges.push(match last {
            None => fall,
            Some(i) if base_op(&i.op) == "s_endpgm" => vec![],
            Some(i) if base_op(&i.op) == "s_branch" => vec![index[&branch_target(i)?]],
            Some(i) => [vec![index[&branch_target(i)?]], fall].concat(),
        });
    }
    if let Some((edges, orig_of)) = structure::split_irreducible(&raw_edges) {
        if edges.len() > blocks.len() {
            blocks = orig_of.iter().map(|&o| blocks[o].clone()).collect();
            for n in 0..=blocks.len() {
                g.cu(n as u32);
            }
            raw_edges = edges;
        }
    }
    let succ: Vec<Vec<usize>> = raw_edges
        .iter()
        .map(|e| {
            let mut seen = Vec::new();
            for &x in e {
                if !seen.contains(&x) {
                    seen.push(x);
                }
            }
            seen
        })
        .collect();
    Ok((blocks, raw_edges, succ))
}

/// PL6 (Y2) RC_MS_LANE_LOCAL_LIST=<file>: RC_MS_LANE_LOCAL applies only to the programs named in the file (one per
/// line, e.g. `libgfx/lib_ms_12985`; matched on the file stem, `lib_ms_12985`). Unset: all. Unreadable: none.
fn ms_ll_listed(name: &str, var: &str) -> bool {
    let Some(path) = pl6_env::var_os(var) else {
        return true;
    };
    let Ok(text) = std::fs::read_to_string(&path) else {
        eprintln!("{var}: cannot read {}", path.to_string_lossy());
        return false;
    };
    let stem = |n: &str| {
        let n = n.rsplit(['/', '\\']).next().unwrap_or(n);
        n.split('.').next().unwrap_or(n).to_string()
    };
    let me = stem(name);
    text.lines().map(str::trim).filter(|l| !l.is_empty()).any(|l| stem(l) == me)
}

/// [`translate_block_loop`] for `stage_vsms::ms_lane_local`.
pub(crate) fn translate_block_loop_pub(
    g: &mut Gen,
    blocks: &[Vec<Insn>],
    raw_edges: &[Vec<usize>],
    succ: &[Vec<usize>],
    end: u32,
    is_branch: impl Fn(&Insn) -> bool,
) -> Result<(), Unsupported> {
    translate_block_loop(g, blocks, raw_edges, succ, end, is_branch)
}

fn translate_block_loop(
    g: &mut Gen,
    blocks: &[Vec<Insn>],
    raw_edges: &[Vec<usize>],
    succ: &[Vec<usize>],
    end: u32,
    is_branch: impl Fn(&Insn) -> bool,
) -> Result<(), Unsupported> {
    for (n, blk) in blocks.iter().enumerate() {
        g.start_block(format!("%blk{n}"));
        g.loop_probe_block(n);
        g.x.marks.clear();
        let mut term = None;
        let mut body = &blk[..];
        for (k, ins) in blk.iter().enumerate() {
            let op = base_op(&ins.op);
            if op == "s_endpgm" || is_branch(ins) {
                term = Some(op);
                body = &blk[..k];
                break;
            }
        }
        g.insns(n, body)?;
        let edges = &raw_edges[n];
        match term {
            None | Some("s_endpgm") => {
                let nxt = if term.is_none() {
                    edges.first().copied()
                } else {
                    None
                };
                let c = g.cu(nxt.map_or(end, |x| x as u32));
                g.emit(format!("OpStore %pc {c}"));
                if nxt.is_none() {
                    g.emit("OpStore %done %true");
                }
            }
            Some("s_branch") => {
                let c = g.cu(edges[0] as u32);
                g.emit(format!("OpStore %pc {c}"));
            }
            Some(op) => {
                let fall = edges.get(1).copied();
                g.ll.site = Some(crate::w64_lane_local::Site::Branch(n));
                let cond = g.branch_condition(op);
                let alt = g.cu(fall.map_or(end, |x| x as u32));
                let r = g.tmp();
                let tgt = g.cu(edges[0] as u32);
                g.emit(format!("{r} = OpSelect %uint {cond} {tgt} {alt}"));
                g.emit(format!("OpStore %pc {r}"));
            }
        }
        let lines: Vec<String> = g.body.iter().map(|l| l.trim().to_string()).collect();
        if g.x.marks.is_empty() {
            g.blocks.push(lines);
        } else {
            let mut cuts = vec![0];
            cuts.extend(g.x.marks.iter().map(|m| m.0));
            cuts.push(lines.len());
            let parts = cuts.windows(2).map(|w| lines[w[0]..w[1]].to_vec()).collect();
            let mut parts = crate::gen::rounds::x_spill(g, parts)?.into_iter();
            g.blocks.push(parts.next().expect("first segment"));
            let segs: Vec<u32> = g.x.marks.iter().map(|m| m.1).collect();
            for (seg, part) in segs.into_iter().zip(parts) {
                g.x.segs.insert(seg, part);
            }
        }
        g.succ.push(succ[n].clone());
    }
    g.body.clear();
    Ok(())
}

/// Whether a native wave32 compute shader has a barrier outside the top level of its structured tree, so that it
/// would have to run in barrier rounds (`needs_barrier_rounds`).
fn needs_barrier_rounds(g: &Gen, blocks: &[Vec<Insn>], succ: &[Vec<usize>]) -> bool {
    if g.stage != "cs" || (g.wave64 && !g.ll.on) {
        return false;
    }
    let with_barrier: BTreeSet<usize> = blocks
        .iter()
        .enumerate()
        .filter(|(_, blk)| {
            blk.iter()
                .map(|i| base_op(&i.op))
                .take_while(|op| *op != "s_endpgm" && !BRANCHES.contains(op))
                .any(|op| op == "s_barrier")
        })
        .map(|(n, _)| n)
        .collect();
    if with_barrier.is_empty() {
        return false;
    }
    let top: BTreeSet<usize> = capped_tree(succ)
        .0
        .map(|t| {
            t.iter()
                .filter_map(|it| match it {
                    structure::Item::Block(b) => Some(*b),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();
    !with_barrier.is_subset(&top)
}

/// `MAX_STRUCTURED_DEPTH`.
const MAX_STRUCTURED_DEPTH: usize = 64;

/// The structured tree `assemble` places and its depth; no tree when the graph is irreducible or nests deeper
/// than `MAX_STRUCTURED_DEPTH` (`capped_tree`).
pub fn capped_tree(succ: &[Vec<usize>]) -> (Option<Vec<structure::Item>>, Option<usize>) {
    match structure::structure(succ) {
        None => (None, None),
        Some(t) => {
            let d = structure::depth(&t);
            if d > MAX_STRUCTURED_DEPTH {
                (None, Some(d))
            } else {
                (Some(t), Some(d))
            }
        }
    }
}

/// PL6 (C3): `RC_W32_SLOT_SPILLS=1` and a native wave32 compute shader (no emulation, not lane-local).
fn w32_slot_spills(g: &Gen) -> bool {
    g.stage == "cs" && !g.wave64 && !g.x.on && !g.ll.on && pl6_env::var_os("RC_W32_SLOT_SPILLS").is_some()
}

/// The lane-mask analysis, and a spare SGPR slot for every VGPR lane a mask is fetched back from (`park_masks`).
pub(crate) fn park_masks(g: &mut Gen, blocks: &[&[Insn]], succ: &[Vec<usize>]) {
    g.meta_program = (blocks.iter().map(|b| b.to_vec()).collect(), succ.to_vec());
    g.lanes = lane_masks::analyse(blocks, succ, g.wave64);
    g.ever_mask = g
        .lanes
        .masks
        .iter()
        .flatten()
        .flat_map(|m| m.keys())
        .filter_map(|r| match r {
            MaskReg::Sgpr(s) => Some(*s),
            _ => None,
        })
        .collect();
    let slots = lane_masks::parked(blocks, &g.lanes);
    g.parked = slots
        .into_iter()
        .enumerate()
        .map(|(i, s)| (s, Gen::SGPRS + i as u32))
        .collect();
    let w64_vsgs = g.wave64 && (g.stage == "vs" || g.stage == "gs");
    // PL6 (Y2): also under the wave64 exchange emulation ("emulated wave64 rounds"). There every invocation runs
    // the whole scalar stream on its own SGPR copy (v_writelane is not predicated by EXEC), so a pure spill slot
    // kept as a per-invocation scalar is exact, and its v_readlane needs no exchange round. Before, each such
    // v_readlane cost a workgroup barrier round: lib_ms_13011 (340 spill reads) took ~75 ms per mesh group.
    // RC_NO_X_SCALAR_SPILLS=1: the emulation as before (shuffled through the exchange rounds). Mesh shaders only
    // (the ones replayed on the GPU); emulated compute shaders keep the exchange unless RC_X_SCALAR_SPILLS_CS=1
    // (36 programs of the used set would change with it, 20 of them compute, none GPU-checked yet).
    let x_stage_ok = g.stage == "ms" || pl6_env::var_os("RC_X_SCALAR_SPILLS_CS").is_some();
    let x_spills = !g.x.on || (x_stage_ok && pl6_env::var_os("RC_NO_X_SCALAR_SPILLS").is_none());
    // PL6 (Y2): a lane-local mesh program (`ll.ms`) keeps its spills per lane like the emulation does.
    let ll_ok = !g.ll.on || g.ll.ms;
    if w64_vsgs || (x_spills && ll_ok && pl6_env::var_os("RC_NO_SCALAR_SPILLS").is_none()) {
        // halves_analysis: the pure spill slots of wave64_halves.py join the parked slots. Beyond Python, in every
        // stage that runs on the host subgroup (not the exchange emulation, not lane-local): a VGPR only ever
        // written by v_writelane of a scalar and read by v_readlane at constant lanes is per-wave scalar state,
        // so the value does not depend on the subgroup holding lane k (or on how its lanes are numbered).
        // PL6 (C3) RC_W32_SLOT_SPILLS=1: a native wave32 compute shader also judges its spill slots one by one (and
        // reads the rest flow-sensitively, below), as the emulation does. The whole-VGPR judge loses every slot of a
        // VGPR that also parks a lane mask (libgfx/lib_cs_01659: 834 of its 975 v_readlane read v125, each a ballot
        // + shuffle of ~21 instructions). Exact for the same reason as there: v_writelane ignores EXEC and every
        // invocation runs the whole scalar stream, so a slot kept as a per-invocation scalar is the wave's value.
        let w32 = w32_slot_spills(g);
        let slots = if (g.x.on || g.ll.ms) && !w64_vsgs {
            crate::w64_spills::scalar_spill_slots(blocks, succ, &g.lanes)
        } else if w32 {
            let mut s: std::collections::BTreeSet<(u32, u32)> =
                crate::w64_spills::scalar_spills(blocks, succ, &g.lanes).into_iter().collect();
            s.extend(crate::w64_spills::scalar_spill_slots(blocks, succ, &g.lanes));
            s.into_iter().collect()
        } else {
            crate::w64_spills::scalar_spills(blocks, succ, &g.lanes)
        };
        for slot in slots {
            if !g.parked.contains_key(&slot) {
                let n = Gen::SGPRS + g.parked.len() as u32;
                g.parked.insert(slot, n);
            }
            g.w64_spills.insert(slot);
        }
        // PL6 (Y2) RC_X_FLOW_SPILLS=1: the rest of the spill reads, flow-sensitively (`flow_spill_reads`).
        if (g.x.on && pl6_env::var_os("RC_X_FLOW_SPILLS").is_some() || g.ll.ms || w32) && !w64_vsgs {
            g.w32_flow = w32;
            let (park, reads) = crate::w64_spills::flow_spill_reads(blocks, succ, &g.lanes);
            for slot in park {
                if !g.parked.contains_key(&slot) {
                    let n = Gen::SGPRS + g.parked.len() as u32;
                    g.parked.insert(slot, n);
                }
            }
            g.w64_flow_reads = reads;
        }
    }
    if w64_vsgs {
        g.w64_never_uniform = crate::w64_spills::never_uniform(blocks);
    }
    if !g.x.on && !g.ll.on && pl6_env::var_os("RC_NO_WAVE_REDUCE").is_none() {
        g.red = crate::reduce::plan(blocks, succ, g.wave64);
    } else if g.x.on && g.wave64 && crate::reduce::x_red_enabled() {
        // PL6 (Q3) RC_X_RED=1: the group-lowered (integer) chains under the exchange emulation (`gen::reduce`).
        g.red = crate::reduce::plan(blocks, succ, g.wave64);
    }
}

/// Shrinks a compute shader's LDS array to its allocation when the power of two would not fit
/// (`fit_shared_memory`).
pub(crate) fn fit_shared_memory(g: &mut Gen) {
    if g.cs.is_none() {
        return;
    }
    let x = if g.bar_counts_in_lds(Some(true)) { 0 } else { g.x_buf_bytes() };
    let room = (MAX_SHARED_BYTES - x) / 4;
    if g.lds_bound.is_none() && g.lds_dwords > room && room >= g.lds_declared.max(1) {
        g.lds_dwords = g.lds_declared;
        g.lds_bound = Some(g.lds_declared);
        g.cu(g.lds_declared);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Operand;

    fn ins(op: &str, args: Vec<Operand>) -> Insn {
        Insn {
            op: op.into(),
            args,
            mods: Vec::new(),
            enc: None,
            pc: 0,
            target: None,
        }
    }

    #[test]
    fn halts_before_endpgm_and_resumes_become_nops() {
        let imm = |v| Operand::new(Kind::Imm(v));
        let mut insns = vec![
            ins("s_sethalt", vec![imm(0)]),
            ins("s_sethalt", vec![imm(1)]),
            ins("s_mov_b32", vec![Operand::new(Kind::Sgpr { r: 0, n: 1 }), imm(1)]),
            ins("s_sethalt", vec![imm(1)]),
            ins("s_endpgm", vec![]),
        ];
        quiet_halts(&mut insns);
        let ops: Vec<&str> = insns.iter().map(|i| i.op.as_str()).collect();
        assert_eq!(ops, ["s_nop", "s_sethalt", "s_mov_b32", "s_nop", "s_endpgm"]);
    }
}
