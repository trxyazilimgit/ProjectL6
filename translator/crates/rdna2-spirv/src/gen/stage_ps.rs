//! The pixel-shader stage: system inputs, attribute interpolation (`v_interp_*`) and the analyses `translate`
//! runs on a PS before emission. A port of the `stage == "ps"` parts of `translate`, `Gen.attribute`,
//! `Gen.interp_pair_src`, `Gen.interp_weights`, `interp_copy_sources`, `interp_ij_analysis` and
//! `read_before_write_vgprs` in `tools/rdna2spirv.py`.
//!
//! Python annotates instruction dicts (`ins["seq"]`, `ins["ij"]`); here they are keyed by the instruction's byte
//! offset, which is unique and in program order once far branches are folded.

use super::{Gen, Unsupported};
use crate::inputs::{self, Sources};
use crate::ir::{base_op, Insn, Kind, Operand};
use indexmap::IndexMap;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// A VGPR the hardware fills at PS entry (`Gen.frag_inputs` values).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FragInput {
    /// A FragCoord component (0..3).
    Coord(u32),
    /// The front-facing sign (+1.0 / -1.0).
    Front,
    /// The barycentric I (BaryCoordKHR.y).
    BaryI,
    /// The barycentric J (BaryCoordKHR.z).
    BaryJ,
    /// PL6 (Q3) POS_FIXED_PT: the integer pixel position, x in bits 0-15, y in bits 16-31
    /// (`uint(FragCoord.x) | uint(FragCoord.y) << 16`).
    FixedPos,
}

impl FragInput {
    /// Python's value (`0`..`3`, `front`, `bary_i`, `bary_j`), as the index's `ps_system_inputs` lists it.
    pub fn name(&self) -> String {
        match self {
            Self::Coord(c) => c.to_string(),
            Self::Front => "front".into(),
            Self::BaryI => "bary_i".into(),
            Self::BaryJ => "bary_j".into(),
            Self::FixedPos => "pos_fixed".into(),
        }
    }

    /// Whether this is a barycentric weight.
    pub fn is_bary(&self) -> bool {
        matches!(self, Self::BaryI | Self::BaryJ)
    }

    fn bary(r: u32) -> Self {
        if r == 0 {
            Self::BaryI
        } else {
            Self::BaryJ
        }
    }
}

/// A computed-I/J `v_interp` site (`ins["ij"]`): which op of the pair, the pair's key (p1 vdst, attribute,
/// channel) and the I and J VGPRs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IjTag {
    /// The p1 of the pair (else the p2).
    pub p1: bool,
    /// (p1 vdst, attribute, channel).
    pub key: (u32, u32, u32),
    /// The p1's I register.
    pub i_reg: u32,
    /// The p2's J register.
    pub j_reg: u32,
}

/// The pixel-shader state of a translation.
#[derive(Clone, Debug, Default)]
pub struct PsState {
    /// VGPR -> what the hardware loads into it at entry (`frag_inputs`), in Python's insertion order.
    pub frag_inputs: IndexMap<u32, FragInput>,
    /// Input variables -> location (`inputs`).
    pub inputs: IndexMap<String, u32>,
    /// Inputs read through v_interp_p1/p2 (`interpolated`); the rest are Flat.
    pub interpolated: BTreeSet<String>,
    /// Attributes read per vertex (PerVertexKHR) (`per_vertex`).
    pub per_vertex: BTreeSet<u32>,
    /// `(count, fp16 mask)` of the FSSM pixel-input table (`pixel_interpolants`).
    pub pixel_interpolants: Option<(usize, u64)>,
    /// Table positions read through v_interp_mov (`pixel_flat`).
    pub pixel_flat: Vec<usize>,
    /// VGPR -> (root v0/v1, pc of its one write) for plain copies of the barycentrics (`v_interp_copy`).
    pub v_interp_copy: HashMap<u32, (u32, usize)>,
    /// Computed-I/J sites by pc (`ins["ij"]`).
    pub ij: HashMap<usize, IjTag>,
    /// The I a computed pair's p1 loaded, by pair key (`ij_capture`).
    pub ij_capture: HashMap<(u32, u32, u32), String>,
    /// Quad operations are used (`uses_quad`; also set in compute).
    pub uses_quad: bool,
    /// The wave64 graphics emulation (`lanes.rs`; off unless asked for).
    pub w64: super::lanes::Wave64Gfx,
    /// (Function variable, pointer type) a subgroup op's result is stored to (`eager_vars`; any stage).
    pub eager_vars: Vec<(String, String)>,
}

/// Instructions whose VGPR operands are all sources (`VGPR_READ_ONLY_PREFIXES`).
const VGPR_READ_ONLY_PREFIXES: [&str; 9] = [
    "exp",
    "buffer_store",
    "tbuffer_store",
    "image_store",
    "v_cmp",
    "ds_write",
    "global_store",
    "flat_store",
    "scratch_store",
];

/// Ops that also read their VGPR destination.
const READS_DST: [&str; 13] = [
    "v_swap_b32",
    "v_fmac_f32",
    "v_mac_f32",
    "v_mac_legacy_f32",
    "v_fmac_f16",
    "v_dot4c_i32_i8",
    "v_pk_fmac_f16",
    "v_dot2c_f32_f16",
    "v_dot2c_i32_i16",
    "v_dot2c_u32_u16",
    "v_dot4c_u32_u8",
    "v_dot8c_i32_i4",
    "v_dot8c_u32_u4",
];

fn read_only(op: &str) -> bool {
    VGPR_READ_ONLY_PREFIXES.iter().any(|p| op.starts_with(p))
}

/// Register numbers written by a VGPR-destination instruction (`vgpr_dest_registers`).
fn vgpr_dest_registers(op: &str, args: &[&Operand], extra: u32) -> Vec<u32> {
    if base_op(op) == "v_swap_b32" {
        return args
            .iter()
            .take(2)
            .filter_map(|a| match a.kind {
                Kind::Vgpr { r, .. } => Some(r),
                _ => None,
            })
            .collect();
    }
    match args.first().map(|a| &a.kind) {
        Some(Kind::Vgpr { r, n }) => (*r..*r + *n + extra).collect(),
        _ => Vec::new(),
    }
}

/// A byte or word insert with UNUSED_PRESERVE reads the rest of its destination (`sdwa_reads_dst`).
fn sdwa_reads_dst(op: &str, mods: &[String]) -> bool {
    op.ends_with("_sdwa")
        && mods.iter().any(|m| m == "dst_unused:UNUSED_PRESERVE")
        && mods
            .iter()
            .any(|m| m.starts_with("dst_sel:BYTE_") || m.starts_with("dst_sel:WORD_"))
}

fn vgprs_of(x: &Operand, out: &mut Vec<u32>) {
    match &x.kind {
        Kind::Vgpr { r, n } => out.extend(*r..*r + *n),
        Kind::Vlist(l) => out.extend(l.iter().copied()),
        _ => {}
    }
}

/// The VGPRs one instruction reads and writes, by `read_before_write_vgprs`' conventions. `args` are the
/// operands left after the caller's filter; `d16_half` adds the d16 load's kept half.
fn reads_writes(ins: &Insn, args: &[&Operand], d16_half: bool) -> (Vec<u32>, Vec<u32>) {
    let op = ins.op.as_str();
    if args.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let reads_all = read_only(op)
        || (d16_half && op.starts_with("global_atomic_") && !ins.mods.iter().any(|m| m == "glc"));
    let mut regs = Vec::new();
    let srcs = if reads_all || sdwa_reads_dst(op, &ins.mods) {
        args
    } else {
        &args[1..]
    };
    for x in srcs {
        vgprs_of(x, &mut regs);
    }
    let d16 = d16_half
        && (op.starts_with("global_load_") || op.starts_with("buffer_load_"))
        && op.contains("_d16")
        && !op.contains("format");
    if READS_DST.contains(&base_op(op)) || d16 {
        if let Kind::Vgpr { r, .. } = args[0].kind {
            regs.push(r);
        }
    }
    let written = if !reads_all && matches!(args[0].kind, Kind::Vgpr { .. }) {
        vgpr_dest_registers(op, args, 0)
    } else {
        Vec::new()
    };
    (regs, written)
}

/// VGPRs a shader reads before writing them (`read_before_write_vgprs`), with `keep` filtering each
/// instruction's operands first.
pub fn read_before_write_vgprs<'a>(
    insns: impl IntoIterator<Item = &'a Insn>,
    keep: impl Fn(&Insn, usize, &Operand) -> bool,
) -> BTreeSet<u32> {
    let mut written = BTreeSet::new();
    let mut first = BTreeSet::new();
    for ins in insns {
        let args: Vec<&Operand> = ins
            .args
            .iter()
            .enumerate()
            .filter(|(k, x)| keep(ins, *k, x))
            .map(|(_, x)| x)
            .collect();
        let (regs, w) = reads_writes(ins, &args, true);
        for r in regs {
            if !written.contains(&r) {
                first.insert(r);
            }
        }
        written.extend(w);
    }
    first
}

/// (VGPRs read, VGPRs written) over a slice of instructions (`reg_reads_writes`).
fn reg_reads_writes(insns: &[Insn]) -> (BTreeSet<u32>, BTreeSet<u32>) {
    let (mut rr, mut ww) = (BTreeSet::new(), BTreeSet::new());
    for ins in insns {
        let args: Vec<&Operand> = ins.args.iter().collect();
        let (r, w) = reads_writes(ins, &args, false);
        rr.extend(r);
        ww.extend(w);
    }
    (rr, ww)
}

/// Whether `k`-th operand of a `v_interp` is a barycentric VGPR source (Python's `no_bary` filter drops it).
fn interp_bary_operand(ins: &Insn, k: usize, x: &Operand) -> bool {
    ins.op.starts_with("v_interp") && matches!(x.kind, Kind::Vgpr { .. }) && k != 0
}

pub(super) fn attr_of(ins: &Insn) -> Option<(u32, u32)> {
    ins.args.iter().find_map(|x| match x.kind {
        Kind::Attr { a, c } => Some((a, c)),
        _ => None,
    })
}

/// The PS part of `translate` before far branches are folded: system-input layout, per-vertex attributes, the
/// FSSM pixel-input table and the colour targets.
pub fn setup(g: &mut Gen, src: &Sources, insns: &[Insn]) -> Result<(), Unsupported> {
    let container = src.container()?;
    let sig = inputs::input_signature_full(&container);
    let used = sig
        .iter()
        .find(|(sv, _, _)| *sv == 1)
        .map_or(0, |(_, _, rw)| *rw);
    let mut layout: IndexMap<u32, FragInput> = IndexMap::new();
    let mut nxt = 2;
    for c in 0..4 {
        if (used >> c) & 1 != 0 {
            layout.insert(nxt, FragInput::Coord(c));
            nxt += 1;
        }
    }
    if sig.iter().any(|(sv, _, _)| *sv == 9) {
        layout.insert(nxt, FragInput::Front);
        nxt += 1;
    }
    let reads = read_before_write_vgprs(insns, |i, k, x| !interp_bary_operand(i, k, x));
    // PL6 (Q3) RC_PS_INPUT_ADDR: the program's own SPI_PS_INPUT_ADDR word (pipeline library state), exact.
    let addr = ps_input_addr(&src.name);
    if let Some(addr) = addr {
        let (exact, unnamed) =
            layout_from_addr(addr).map_err(|w| Unsupported(format!("PS input ADDR {addr:#x}: {w}")))?;
        let bary_pair = addr & 2 != 0;
        if let Some(r) = reads
            .iter()
            .find(|r| unnamed.contains(r) || (**r < 2 && !bary_pair && !exact.contains_key(*r)))
        {
            return Err(Unsupported(format!("PS input ADDR {addr:#x}: v{r} (an input with no value here) is read")));
        }
        // Cross-check with the inference (a disagreement is logged; the ADDR layout is used).
        let inferred = fixed_pos_input(insns, &reads, sv_pos_used(&sig));
        let want = exact.iter().find(|(_, c)| **c == FragInput::FixedPos).map(|(r, _)| *r);
        let agree = match &inferred {
            Ok(Some(f)) => want == Some(*f),
            Ok(None) => want.is_none_or(|w| !reads.contains(&w)),
            Err(_) => false,
        };
        if !agree {
            eprintln!("PS_INPUT_ADDR_DISAGREE {} addr {addr:#x}: exact {want:?}, inferred {inferred:?}", src.name);
        }
        nxt = exact.keys().chain(unnamed.iter()).max().map_or(0, |m| m + 1).max(if bary_pair { 2 } else { 0 });
        layout = exact;
    } else if let Some(f) = fixed_pos_input(insns, &reads, sv_pos_used(&sig))? {
        // PL6 (Q3) POS_FIXED_PT: a code that reads an input VGPR as a packed 16-bit pixel position.
        layout.clear();
        layout.insert(f, FragInput::FixedPos);
        nxt = f + 1;
    }
    for r in [0, 1] {
        if reads.contains(&r) && !layout.contains_key(&r) && addr.is_none_or(|a| a & 2 != 0) {
            layout.insert(r, FragInput::bary(r));
        }
    }
    if reads.iter().any(|r| *r < nxt && !layout.contains_key(r)) {
        return Err(Unsupported("PS system inputs".into()));
    }
    let mut attr_reads: BTreeMap<&str, BTreeSet<u32>> = BTreeMap::new();
    for ins in insns {
        let op = base_op(&ins.op);
        if op.starts_with("v_interp_") {
            let set = attr_reads.entry(op).or_default();
            for x in &ins.args {
                if let Kind::Attr { a, .. } = x.kind {
                    set.insert(a);
                }
            }
        }
    }
    let get = |k: &str| attr_reads.get(k).cloned().unwrap_or_default();
    let f16_read: BTreeSet<u32> = get("v_interp_p1ll_f16")
        .into_iter()
        .chain(get("v_interp_p1lv_f16"))
        .chain(get("v_interp_p2_f16"))
        .collect();
    let interp_f32: BTreeSet<u32> = get("v_interp_p1_f32")
        .into_iter()
        .chain(get("v_interp_p2_f32"))
        .collect();
    let mixed_f32: BTreeSet<u32> = get("v_interp_mov_f32")
        .intersection(&interp_f32)
        .copied()
        .collect();
    let mut mov_delta = BTreeSet::new();
    for ins in insns {
        if base_op(&ins.op) != "v_interp_mov_f32" {
            continue;
        }
        if !ins
            .args
            .iter()
            .any(|x| matches!(&x.kind, Kind::Interp(t) if t == "p10" || t == "p20"))
        {
            continue;
        }
        if let Some((a, _)) = attr_of(ins) {
            mov_delta.insert(a);
        }
    }
    g.ps.per_vertex = f16_read
        .into_iter()
        .chain(mixed_f32)
        .chain(mov_delta)
        .collect();
    for r in layout.keys().copied().collect::<Vec<_>>() {
        g.cu(r);
    }
    // PL6 (Q3) RC_PS_INPUTS_LOG=1: the system-input VGPRs each PS was given (stderr), for the census.
    if pl6_env::var("RC_PS_INPUTS_LOG").is_ok_and(|v| v == "1") {
        let t: Vec<String> = layout.iter().map(|(r, c)| format!("v{r}={}", c.name())).collect();
        eprintln!("PS_INPUTS {} reads {:?}: {}", src.name, reads, t.join(" "));
    }
    g.ps.frag_inputs = layout;
    let flags = src.fssm_pixel_flags().unwrap_or_default();
    let (count, fp16) = inputs::interpolants(&flags);
    let methods = inputs::read_methods(&flags);
    check_read_methods(&methods, insns)?;
    if count > 0 {
        g.ps.pixel_interpolants = Some((count, fp16));
        g.ps.pixel_flat = methods
            .iter()
            .enumerate()
            .filter(|(_, m)| **m == READ_MOV)
            .map(|(n, _)| n)
            .collect();
        for n in 0..count as u32 {
            g.ps.inputs.entry(format!("%in_attr{n}")).or_insert(n);
        }
    }
    let mut mrt: BTreeSet<u32> = BTreeSet::new();
    for (_, sem, sysv, _, _) in inputs::output_signature_full(Some(&container)) {
        if sysv == 64 {
            mrt.insert(sem);
        }
    }
    g.exp.mrt_targets = mrt.into_iter().collect();
    Ok(())
}

/// PL6 (Q3) RC_PS_INPUT_ADDR=<file>: lines `<program name>\t<SPI_PS_INPUT_ADDR hex>[\t...]`, read once (the
/// pipeline library's state blobs hold the word; agents/Q3_ps_input_addr.tsv). The word of program `name`.
fn ps_input_addr(name: &str) -> Option<u32> {
    static T: std::sync::OnceLock<HashMap<String, u32>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let Ok(p) = pl6_env::var("RC_PS_INPUT_ADDR") else {
            return HashMap::new();
        };
        let text = std::fs::read_to_string(&p).unwrap_or_else(|e| {
            eprintln!("RC_PS_INPUT_ADDR: {p}: {e}");
            String::new()
        });
        text.lines()
            .filter_map(|l| {
                let mut f = l.split('\t');
                let n = f.next()?.trim().to_string();
                let v = u32::from_str_radix(f.next()?.trim().trim_start_matches("0x"), 16).ok()?;
                Some((n, v))
            })
            .collect()
    })
    .get(name)
    .copied()
}

/// The VGPRs SPI_PS_INPUT_ADDR `addr` gives (hardware order, densely from v0: PERSP_SAMPLE, PERSP_CENTER,
/// PERSP_CENTROID 2 each, PERSP_PULL_MODEL 3, LINEAR_SAMPLE / CENTER / CENTROID 2 each, then one each:
/// LINE_STIPPLE, POS_X..W_FLOAT, FRONT_FACE, ANCILLARY, SAMPLE_COVERAGE, POS_FIXED_PT). Returns the inputs with
/// a value (PERSP_CENTER's pair is left to the barycentric code, which needs it at v0-1) and the VGPRs of the
/// enabled inputs that get none (LINE_STIPPLE). Err: an input this translation has no value for.
fn layout_from_addr(addr: u32) -> Result<(IndexMap<u32, FragInput>, BTreeSet<u32>), String> {
    const SIZE: [u32; 16] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    let (mut out, mut unnamed, mut n) = (IndexMap::new(), BTreeSet::new(), 0);
    for (b, size) in SIZE.iter().enumerate() {
        if (addr >> b) & 1 == 0 {
            continue;
        }
        match b {
            1 if n == 0 => {}
            7 => {
                unnamed.insert(n);
            }
            8..=11 => {
                out.insert(n, FragInput::Coord(b as u32 - 8));
            }
            12 => {
                out.insert(n, FragInput::Front);
            }
            15 => {
                out.insert(n, FragInput::FixedPos);
            }
            _ => return Err(format!("input bit {b} at v{n}")),
        }
        n += size;
    }
    Ok((out, unnamed))
}

/// The input signature has an SV_Position (system value 1).
fn sv_pos_used(sig: &[(u32, u8, u8)]) -> bool {
    sig.iter().any(|(sv, _, _)| *sv == 1)
}

/// PL6 (Q3) RC_NO_PS_FIXED_POS=1: off (every PS as before: its read-before-written v0 / v1 are barycentrics).
fn fixed_pos_on() -> bool {
    pl6_env::var("RC_NO_PS_FIXED_POS").map_or(true, |v| v != "1")
}

/// Whether `ins` reads VGPR `f` as a packed 16-bit pair: the whole address of an `a16` image op, a
/// `v_bfe_u32 f, 0|16, 16`, a `v_and_b32 0xffff`, a `v_lshrrev_b32 16` or an SDWA WORD_1 source.
fn packed_use(ins: &Insn, f: u32) -> bool {
    let is_f = |x: &Operand| matches!(x.kind, Kind::Vgpr { r, n: 1 } if r == f);
    let imm = |x: &Operand, v: i128| matches!(x.kind, Kind::Imm(i) if i == v);
    let op = base_op(&ins.op);
    let a = &ins.args;
    if op.starts_with("image_") && ins.mods.iter().any(|m| m == "a16") {
        return a.get(1).is_some_and(is_f);
    }
    if !a.iter().skip(1).any(is_f) {
        return false;
    }
    if ins.mods.iter().any(|m| m.starts_with("src") && m.ends_with("_sel:WORD_1")) {
        return true;
    }
    match op {
        "v_bfe_u32" => a.len() == 4 && is_f(&a[1]) && (imm(&a[2], 0) || imm(&a[2], 16)) && imm(&a[3], 16),
        "v_and_b32" => a.iter().skip(1).any(|x| imm(x, 0xffff)),
        "v_lshrrev_b32" => a.get(1).is_some_and(|x| imm(x, 16)),
        _ => false,
    }
}

/// PL6 (Q3): the VGPR the hardware's POS_FIXED_PT input fills, inferred from the code (the pipeline's
/// SPI_PS_INPUT_ENA is not in the shader files). The inputs are packed densely from v0 in the order PERSP_SAMPLE,
/// PERSP_CENTER, PERSP_CENTROID, PERSP_PULL_MODEL, LINEAR_*, LINE_STIPPLE, POS_X..W_FLOAT, FRONT_FACE, ANCILLARY,
/// SAMPLE_COVERAGE, POS_FIXED_PT, so it is the last input. A read-before-written VGPR used as a packed 16-bit
/// pair (`packed_use`) is it. None: no such use. Refused (the PS falls back): more than one candidate, no
/// SV_Position in the signature, a candidate below v2 with barycentric interpolation (v0-1 are then the
/// barycentrics), or another input VGPR read below it (an input this inference cannot name).
fn fixed_pos_input(insns: &[Insn], reads: &BTreeSet<u32>, sv_pos: bool) -> Result<Option<u32>, Unsupported> {
    if !fixed_pos_on() {
        return Ok(None);
    }
    let mut cands = BTreeSet::new();
    for &f in reads {
        for ins in insns {
            if packed_use(ins, f) {
                cands.insert(f);
                break;
            }
            let args: Vec<&Operand> = ins.args.iter().collect();
            if reads_writes(ins, &args, true).1.contains(&f) {
                break;
            }
        }
    }
    let Some(&f) = cands.iter().next() else {
        return Ok(None);
    };
    let why = if cands.len() > 1 {
        Some(format!("several packed-position candidates {cands:?}"))
    } else if !sv_pos {
        Some("a packed-position read without SV_Position".to_string())
    } else if f < 2 && insns.iter().any(|i| i.op.starts_with("v_interp_p")) {
        Some(format!("a packed position in v{f} with barycentric interpolation"))
    } else if let Some(r) = reads.iter().find(|&&r| r < f && !(f >= 2 && r < 2)) {
        Some(format!("input v{r} below the packed position v{f}"))
    } else {
        None
    };
    match why {
        Some(w) => Err(Unsupported(format!("PS system inputs: {w}"))),
        None => Ok(Some(f)),
    }
}

/// FSSM read method: v_interp_mov_f32 (`fssm_header.READ_MOV`).
const READ_MOV: u8 = 1;
/// FSSM read method: v_interp_p1/p2 or the f16 forms (`fssm_header.READ_INTERP`).
const READ_INTERP: u8 = 2;

/// Refuses a PS whose FSSM read methods disagree with its code (`check_read_methods`).
fn check_read_methods(methods: &[u8], insns: &[Insn]) -> Result<(), Unsupported> {
    for ins in insns {
        let op = base_op(&ins.op);
        if !op.starts_with("v_interp_") {
            continue;
        }
        let Some((a, _)) = attr_of(ins) else {
            continue;
        };
        let Some(&m) = methods.get(a as usize) else {
            continue;
        };
        let want = if op == "v_interp_mov_f32" {
            READ_MOV
        } else {
            READ_INTERP
        };
        if m != want {
            return Err(Unsupported(format!(
                "PS input {a} read method {m} read by {op}"
            )));
        }
    }
    Ok(())
}

/// The PS part of `translate` after far branches are folded: plain copies of the barycentrics, computed-I/J
/// pairs, and the barycentric inputs those pairs load.
pub fn after_fold(g: &mut Gen, insns: &[Insn], branchy: bool) -> Result<(), Unsupported> {
    g.ps.v_interp_copy = interp_copy_sources(insns);
    let attrs = interp_ij_analysis(insns, g)?;
    g.ps.per_vertex.extend(attrs);
    if !g.ps.ij.is_empty() {
        let ij = &g.ps.ij;
        let ij_reads = read_before_write_vgprs(insns, |i, k, x| {
            !(i.op.starts_with("v_interp")
                && !ij.contains_key(&i.pc)
                && matches!(x.kind, Kind::Vgpr { .. })
                && k != 0)
        });
        let conditional = branchy || insns.iter().any(crate::translate::writes_exec);
        for r in [0, 1] {
            if (ij_reads.contains(&r) || conditional) && !g.ps.frag_inputs.contains_key(&r) {
                g.ps.frag_inputs.insert(r, FragInput::bary(r));
                g.cu(r);
            }
        }
    }
    Ok(())
}

const STORE_PREFIXES: [&str; 6] = [
    "buffer_store",
    "tbuffer_store",
    "scratch_store",
    "global_store",
    "image_store",
    "ds_write",
];

/// VGPRs a v_interp may name as its I/J source besides v0/v1: `{vgpr: (root v0/v1, pc of its one write)}`
/// (`interp_copy_sources`).
fn interp_copy_sources(insns: &[Insn]) -> HashMap<u32, (u32, usize)> {
    let mut writes: BTreeMap<u32, Vec<&Insn>> = BTreeMap::new();
    let mut order: Vec<u32> = Vec::new();
    for ins in insns {
        let a = &ins.args;
        if !matches!(a.first().map(|x| &x.kind), Some(Kind::Vgpr { .. }))
            || STORE_PREFIXES
                .iter()
                .any(|p| base_op(&ins.op).starts_with(p))
        {
            continue;
        }
        let args: Vec<&Operand> = a.iter().collect();
        let tfe = u32::from(ins.mods.iter().any(|m| m == "tfe"));
        for r in vgpr_dest_registers(&ins.op, &args, tfe) {
            if !writes.contains_key(&r) {
                order.push(r);
            }
            writes.entry(r).or_default().push(ins);
        }
    }
    let mut copies: HashMap<u32, (u32, usize)> = HashMap::new();
    let mut grew = true;
    while grew {
        grew = false;
        for &r in &order {
            let ws = &writes[&r];
            if copies.contains_key(&r) || ws.len() != 1 {
                continue;
            }
            let ins = ws[0];
            let a = &ins.args;
            let Some(s) = a.get(1) else { continue };
            let plain = base_op(&ins.op) == "v_mov_b32"
                && ins.mods.is_empty()
                && a[0].count() == 1
                && a[0].sdwa_dst.is_none()
                && matches!(s.kind, Kind::Vgpr { n: 1, .. })
                && s.neg != Some(true)
                && s.abs != Some(true)
                && s.sdwa_sel.is_none();
            if !plain {
                continue;
            }
            let sr = s.reg().expect("vgpr");
            let ok_root = sr <= 1
                && !writes
                    .get(&sr)
                    .is_some_and(|w| w.iter().any(|w| w.pc < ins.pc));
            let ok_chain = copies.get(&sr).is_some_and(|c| c.1 < ins.pc);
            if ok_root || ok_chain {
                let root = if sr <= 1 { sr } else { copies[&sr].0 };
                copies.insert(r, (root, ins.pc));
                grew = true;
            }
        }
    }
    copies
}

const P1: [&str; 3] = ["v_interp_p1_f32", "v_interp_p1ll_f16", "v_interp_p1lv_f16"];

struct Site {
    n: usize,
    op: &'static str,
    vdst: u32,
    src: u32,
    partial: Option<u32>,
    attr: u32,
    chan: u32,
    computed: bool,
}

fn static_op(op: &str) -> Option<&'static str> {
    [
        "v_interp_p1_f32",
        "v_interp_p1ll_f16",
        "v_interp_p1lv_f16",
        "v_interp_p2_f32",
        "v_interp_p2_f16",
    ]
    .into_iter()
    .find(|o| *o == op)
}

/// SHADER-177: annotates computed-I/J `v_interp` pairs in `g.ps.ij` and returns the attributes they need per
/// vertex (`interp_ij_analysis`).
fn interp_ij_analysis(insns: &[Insn], g: &mut Gen) -> Result<BTreeSet<u32>, Unsupported> {
    let mut writes: HashMap<u32, Vec<usize>> = HashMap::new();
    for (n, ins) in insns.iter().enumerate() {
        let a = &ins.args;
        if a.is_empty() {
            continue;
        }
        if !read_only(&ins.op) && matches!(a[0].kind, Kind::Vgpr { .. }) {
            let args: Vec<&Operand> = a.iter().collect();
            for r in vgpr_dest_registers(&ins.op, &args, 0) {
                writes.entry(r).or_default().push(n);
            }
        }
    }
    let mut sites: Vec<Site> = Vec::new();
    for (n, ins) in insns.iter().enumerate() {
        let Some(op) = static_op(base_op(&ins.op)) else {
            continue;
        };
        let a = &ins.args;
        let Some((attr, chan)) = attr_of(ins) else {
            continue;
        };
        if a.len() < 2 {
            continue;
        }
        let (Kind::Vgpr { r: vdst, .. }, Kind::Vgpr { r: src, .. }) = (&a[0].kind, &a[1].kind)
        else {
            continue;
        };
        let partial = match (op, a.get(3).map(|x| &x.kind)) {
            ("v_interp_p2_f16", Some(Kind::Vgpr { r, .. })) => Some(*r),
            _ => None,
        };
        sites.push(Site {
            n,
            op,
            vdst: *vdst,
            src: *src,
            partial,
            attr,
            chan,
            computed: false,
        });
    }
    if sites.is_empty() {
        return Ok(BTreeSet::new());
    }
    // Blocks by translate's leader rule.
    let next_pc = |i: &Insn| i.pc + if i.is_empty() { 4 } else { i.len() };
    let branch_target = |i: &Insn| -> usize {
        if let Some(t) = i.target {
            return t;
        }
        let v = i
            .args
            .iter()
            .find_map(|x| match x.kind {
                Kind::Imm(v) => Some((v & 0xFFFF) as i64),
                _ => None,
            })
            .unwrap_or(0);
        let off = if v & 0x8000 != 0 { v - 0x10000 } else { v };
        (next_pc(i) as i64 + 4 * off) as usize
    };
    let is_branch = |i: &Insn| crate::cfg::BRANCHES.contains(&base_op(&i.op));
    let mut leaders = BTreeSet::from([insns[0].pc]);
    for i in insns {
        if is_branch(i) || base_op(&i.op) == "s_endpgm" {
            leaders.insert(branch_target(i));
            leaders.insert(next_pc(i));
        }
    }
    let mut blk: Vec<usize> = Vec::with_capacity(insns.len());
    let mut block_of_pc: HashMap<usize, usize> = HashMap::new();
    let (mut cur, mut prev) = (0usize, None);
    for (k, i) in insns.iter().enumerate() {
        if leaders.contains(&i.pc) && Some(i.pc) != prev {
            cur = k;
        }
        prev = Some(i.pc);
        blk.push(cur);
        block_of_pc.insert(i.pc, cur);
    }
    let mut last_of: BTreeMap<usize, usize> = BTreeMap::new();
    for (k, &b) in blk.iter().enumerate() {
        last_of.insert(b, k);
    }
    let mut preds: HashMap<usize, BTreeSet<usize>> = HashMap::new();
    for (&b, &last) in &last_of {
        let op = base_op(&insns[last].op);
        if op == "s_endpgm" {
            continue;
        }
        let mut tgts = Vec::new();
        if crate::cfg::BRANCHES.contains(&op) {
            let t = block_of_pc
                .get(&branch_target(&insns[last]))
                .ok_or_else(|| Unsupported("branch target outside code".into()))?;
            tgts.push(*t);
        }
        if op != "s_branch" && last + 1 < insns.len() {
            tgts.push(blk[last + 1]);
        }
        for t in tgts {
            preds.entry(t).or_default().insert(b);
        }
    }
    let reaching_write = |reg: u32, sn: usize| -> bool {
        let Some(ws) = writes.get(&reg).filter(|w| !w.is_empty()) else {
            return false;
        };
        let b = blk[sn];
        if ws.iter().any(|&w| w < sn && blk[w] == b) {
            return true;
        }
        let write_blocks: BTreeSet<usize> = ws.iter().map(|&w| blk[w]).collect();
        let mut seen = BTreeSet::new();
        let mut work = vec![b];
        while let Some(x) = work.pop() {
            for &p in preds.get(&x).into_iter().flatten() {
                if seen.insert(p) {
                    if write_blocks.contains(&p) {
                        return true;
                    }
                    work.push(p);
                }
            }
        }
        false
    };
    for s in &mut sites {
        if s.src <= 1 {
            s.computed = reaching_write(s.src, s.n);
        } else if reaching_write(s.src, s.n) && !g.ps.v_interp_copy.contains_key(&s.src) {
            s.computed = true;
        }
        if s.computed && s.op.ends_with("_f32") {
            if let Some((_, fp16)) = g.ps.pixel_interpolants {
                if (fp16 >> s.attr) & 1 != 0 {
                    return Err(Unsupported(
                        "computed I/J on 16-bit interpolant through v_interp_*_f32".into(),
                    ));
                }
            }
        }
    }
    // Sites by (op, anchor register, attribute, channel), in program order.
    let mut by_key: HashMap<(&str, u32, u32, u32), Vec<usize>> = HashMap::new();
    for (k, t) in sites.iter().enumerate() {
        let anchor = if t.op == "v_interp_p2_f16" {
            t.partial.unwrap_or(u32::MAX)
        } else {
            t.vdst
        };
        if t.op == "v_interp_p2_f16" && t.partial.is_none() {
            // Python keys it by None, which no lookup matches.
            continue;
        }
        by_key
            .entry((t.op, anchor, t.attr, t.chan))
            .or_default()
            .push(k);
    }
    let partner = |sites: &[Site], s: &Site| -> Option<usize> {
        let (want, anchor): (&[&str], Option<u32>) = if P1.contains(&s.op) {
            let w: &[&str] = match s.op {
                "v_interp_p1_f32" => &["v_interp_p2_f32"],
                _ => &["v_interp_p2_f16"],
            };
            (w, Some(s.vdst))
        } else if s.op == "v_interp_p2_f32" {
            (&["v_interp_p1_f32"], Some(s.vdst))
        } else {
            (&["v_interp_p1ll_f16", "v_interp_p1lv_f16"], s.partial)
        };
        let anchor = anchor?;
        let mut found: Vec<usize> = Vec::new();
        for op in want {
            let Some(ts) = by_key.get(&(*op, anchor, s.attr, s.chan)) else {
                continue;
            };
            if P1.contains(&s.op) {
                let i = ts.partition_point(|&t| sites[t].n <= s.n);
                if i < ts.len() {
                    found.push(ts[i]);
                }
            } else {
                let i = ts.partition_point(|&t| sites[t].n < s.n);
                if i > 0 {
                    found.push(ts[i - 1]);
                }
            }
        }
        if P1.contains(&s.op) {
            found.into_iter().min_by_key(|&t| sites[t].n)
        } else {
            found.into_iter().max_by_key(|&t| sites[t].n)
        }
    };
    let mut pair_of: Vec<Option<usize>> = vec![None; sites.len()];
    for k in 0..sites.len() {
        let m = partner(&sites, &sites[k]);
        pair_of[k] = m;
        if let Some(m) = m {
            if sites[k].computed || sites[m].computed {
                sites[k].computed = true;
                sites[m].computed = true;
            }
        }
    }
    let mut attrs = BTreeSet::new();
    for k in 0..sites.len() {
        let s = &sites[k];
        if !s.computed {
            continue;
        }
        let m = pair_of[k];
        let mut why: Option<String> = None;
        match m {
            None => {
                why = Some(format!(
                    "{} without its {} partner",
                    s.op,
                    if P1.contains(&s.op) { "p2" } else { "p1" }
                ));
            }
            Some(m) => {
                let m = &sites[m];
                let (lo, hi) = (s.n.min(m.n), s.n.max(m.n));
                let p1 = if P1.contains(&s.op) { s } else { m };
                let kr = p1.vdst;
                if blk[lo] != blk[hi] {
                    why = Some("the pair's ops are not in one basic block".into());
                } else {
                    let between = &insns[lo + 1..hi];
                    let (rr, ww) = reg_reads_writes(between);
                    if ww.contains(&kr) {
                        why = Some("the p1 partial is rewritten between the ops".into());
                    } else if rr.contains(&kr) {
                        for t in between {
                            let (r, _) = reg_reads_writes(std::slice::from_ref(t));
                            let p2_partial = base_op(&t.op) == "v_interp_p2_f16"
                                && matches!(t.args.get(3).map(|x| &x.kind), Some(Kind::Vgpr { r, .. }) if *r == kr);
                            if r.contains(&kr) && !p2_partial {
                                why = Some("the p1 partial is read between the ops".into());
                                break;
                            }
                        }
                    }
                }
            }
        }
        if let Some(why) = why {
            return Err(Unsupported(format!("computed I/J pair: {why}")));
        }
        let m = &sites[m.expect("partner")];
        let (p1, p2) = if P1.contains(&s.op) { (s, m) } else { (m, s) };
        g.ps.ij.insert(
            insns[s.n].pc,
            IjTag {
                p1: P1.contains(&s.op),
                key: (p1.vdst, p1.attr, p1.chan),
                i_reg: p1.src,
                j_reg: p2.src,
            },
        );
        if s.src <= 1 {
            g.ps.frag_inputs.insert(s.src, FragInput::bary(s.src));
        }
        attrs.insert(s.attr);
    }
    Ok(attrs)
}

impl Gen {
    /// SHADER-177: refuses a v_interp_p1/p2 whose I/J source is not its own barycentric coordinate or a plain
    /// copy of it (`interp_pair_src`).
    pub(super) fn interp_pair_src(
        &self,
        op: &str,
        a: &[Operand],
        ins: &Insn,
    ) -> Result<(), Unsupported> {
        if self.ps.ij.contains_key(&ins.pc) {
            return Ok(());
        }
        let (want, role) = if op.starts_with("v_interp_p1") {
            (0, "I")
        } else {
            (1, "J")
        };
        let s = a.get(1);
        let ok = match s.map(|x| &x.kind) {
            Some(Kind::Vgpr { r, n: 1 }) => {
                *r == want
                    || self
                        .ps
                        .v_interp_copy
                        .get(r)
                        .is_some_and(|c| c.0 == want && c.1 < ins.pc)
            }
            _ => false,
        };
        if ok {
            return Ok(());
        }
        let what = match s.map(|x| &x.kind) {
            Some(Kind::Vgpr { r, .. }) => format!("v{r}"),
            _ => "operand".into(),
        };
        Err(Unsupported(format!(
            "{op} {role} source {what}: only v{want} (or a plain v_mov copy of it) is modelled"
        )))
    }

    /// The (i, j) weights of a computed-I/J site, or `None` for an untouched one (`interp_weights`).
    pub(super) fn interp_weights(
        &mut self,
        ins: &Insn,
    ) -> Result<Option<(String, String)>, Unsupported> {
        let Some(tag) = self.ps.ij.get(&ins.pc).cloned() else {
            return Ok(None);
        };
        if tag.p1 {
            let i = self.pair_value(tag.i_reg);
            let j = self.pair_value(tag.j_reg);
            self.ps.ij_capture.insert(tag.key, i.clone());
            return Ok(Some((i, j)));
        }
        let Some(cap) = self.ps.ij_capture.get(&tag.key).cloned() else {
            return Err(Unsupported(
                "computed I/J pair: p2 emitted before its p1".into(),
            ));
        };
        let j = self.pair_value(tag.j_reg);
        Ok(Some((cap, j)))
    }

    /// The f32 VGPR `r` holds now (`pair_value`).
    fn pair_value(&mut self, r: u32) -> String {
        let u = self.load_reg(super::File::Vgpr, r);
        let t = self.tmp();
        self.emit(format!("{t} = OpBitcast %float {u}"));
        t
    }

    /// Component `comp` of fragment input attribute `n` (`attribute`, without `--f16-interp-fallback`).
    pub(super) fn attribute(
        &mut self,
        n: u32,
        comp: u32,
        flat: bool,
        half: Option<u32>,
        ij: Option<(String, String)>,
        vertex_delta: Option<usize>,
    ) -> String {
        let name = format!("%in_attr{n}");
        self.ps.inputs.insert(name.clone(), n);
        if !flat {
            self.ps.interpolated.insert(name.clone());
        }
        if !self.ps.per_vertex.contains(&n) {
            let (p, v) = (self.tmp(), self.tmp());
            let c = self.cu(comp);
            self.emit(format!("{p} = OpAccessChain %_ptr_Input_float {name} {c}"));
            self.emit(format!("{v} = OpLoad %float {p}"));
            return v;
        }
        self.cu(3);
        let mut pv = Vec::new();
        for k in 0..if flat { 1 } else { 3 } {
            let (p, v) = (self.tmp(), self.tmp());
            let (ck, cc) = (self.cu(k), self.cu(comp));
            self.emit(format!(
                "{p} = OpAccessChain %_ptr_Input_float {name} {ck} {cc}"
            ));
            self.emit(format!("{v} = OpLoad %float {p}"));
            let mut v = v;
            if let Some(h) = half {
                let (h2, w) = (self.tmp(), self.tmp());
                let u = self.tou(&v);
                self.emit(format!(
                    "{h2} = OpExtInst %v2float %glsl UnpackHalf2x16 {u}"
                ));
                self.emit(format!("{w} = OpCompositeExtract %float {h2} {h}"));
                v = w;
            }
            pv.push(v);
        }
        if flat {
            return pv.swap_remove(0);
        }
        if let Some(d) = vertex_delta {
            let r = self.tmp();
            self.emit(format!("{r} = OpFSub %float {} {}", pv[d], pv[0]));
            return r;
        }
        let (i, j) = match ij {
            Some(ij) => ij,
            None => {
                let bc = self.tmp();
                self.emit(format!("{bc} = OpLoad %v3float %bary"));
                let (i, j) = (self.tmp(), self.tmp());
                self.emit(format!("{i} = OpCompositeExtract %float {bc} 1"));
                self.emit(format!("{j} = OpCompositeExtract %float {bc} 2"));
                (i, j)
            }
        };
        let [d1, d2, m1, m2, s, r] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{d1} = OpFSub %float {} {}", pv[1], pv[0]));
        self.emit(format!("{d2} = OpFSub %float {} {}", pv[2], pv[0]));
        self.emit(format!("{m1} = OpFMul %float {d1} {i}"));
        self.emit(format!("{s} = OpFAdd %float {} {m1}", pv[0]));
        self.emit(format!("{m2} = OpFMul %float {d2} {j}"));
        self.emit(format!("{r} = OpFAdd %float {s} {m2}"));
        r
    }

    /// `v_interp_p1_f32`, `v_interp_p2_f32`, `v_interp_mov_f32`.
    pub(super) fn interp_f32(&mut self, op: &str, ins: &Insn) -> Result<(), Unsupported> {
        let a = &ins.args;
        let Some((an, ac)) = attr_of(ins).filter(|_| self.stage == "ps") else {
            return Err(Unsupported(format!("{op} form")));
        };
        let mut vsel = "p0".to_string();
        if op == "v_interp_mov_f32" {
            vsel = match a.get(1).map(|x| &x.kind) {
                Some(Kind::Interp(t)) => t.clone(),
                _ => "operand".into(),
            };
            if !["p0", "p10", "p20"].contains(&vsel.as_str()) {
                return Err(Unsupported(format!("{op} vertex select {vsel}")));
            }
        } else {
            self.interp_pair_src(op, a, ins)?;
        }
        let half16 = self
            .ps
            .pixel_interpolants
            .is_some_and(|(_, m)| (m >> an) & 1 != 0);
        let mut f = if vsel != "p0" {
            if !self.ps.per_vertex.contains(&an) {
                return Err(Unsupported(format!(
                    "{op} vertex select {vsel} without per-vertex inputs"
                )));
            }
            if half16 {
                return Err(Unsupported(format!(
                    "{op} vertex select {vsel} of a 16-bit interpolant"
                )));
            }
            let d = if vsel == "p10" { 1 } else { 2 };
            self.attribute(an, ac, false, None, None, Some(d))
        } else {
            let ij = self.interp_weights(ins)?;
            self.attribute(an, ac, op == "v_interp_mov_f32", None, ij, None)
        };
        if half16 && vsel == "p0" {
            // A 16-bit interpolant read through a 32-bit op: only f16 precision is stored (`f16_roundtrip`).
            let r = self.tmp();
            self.emit(format!("{r} = OpQuantizeToF16 %float {f}"));
            f = r;
        }
        if op == "v_interp_p2_f32" || op == "v_interp_mov_f32" {
            f = self.clamp_mods(&f, &ins.mods, true);
        }
        let u = self.tou(&f);
        self.dst(&a[0], &u)
    }
}

/// `OpDecorate`s of the output variables (Location from the target's number, or BuiltIn Position) and of the
/// fragment inputs (Location, then PerVertexKHR or Flat), as `assemble` writes them.
pub fn output_input_decorations(g: &Gen, dec: &mut Vec<String>) {
    for (name, tgt) in &g.exp.outputs {
        if name == "%out_pos" {
            dec.push("OpDecorate %out_pos BuiltIn Position".into());
        } else {
            let n: String = tgt.chars().filter(char::is_ascii_digit).collect();
            let n: u64 = n.parse().unwrap_or(0);
            dec.push(format!("OpDecorate {name} Location {n}"));
        }
    }
    for (name, n) in &g.ps.inputs {
        dec.push(format!("OpDecorate {name} Location {n}"));
        if g.ps.per_vertex.contains(n) {
            dec.push(format!("OpDecorate {name} PerVertexKHR"));
        } else if !g.ps.interpolated.contains(name) {
            dec.push(format!("OpDecorate {name} Flat"));
        }
    }
}

/// The fragment built-ins (FragCoord, FrontFacing, BaryCoordKHR), the depth output and the attribute inputs:
/// their decorations, types and variables (`assemble`).
pub fn frag_globals(
    g: &mut Gen,
    bary: bool,
    tex: bool,
    dec: &mut Vec<String>,
    types: &mut Vec<String>,
    gvars: &mut Vec<String>,
) {
    if !g.ps.frag_inputs.is_empty() || bary || g.value_capture.is_some() {
        dec.push("OpDecorate %frag_coord BuiltIn FragCoord".into());
        gvars.push("%frag_coord = OpVariable %_ptr_Input_v4 Input".into());
        if g.ps.frag_inputs.values().any(|c| *c == FragInput::Front) {
            types.push("%_ptr_Input_bool = OpTypePointer Input %bool".into());
            dec.push("OpDecorate %front_facing BuiltIn FrontFacing".into());
            gvars.push("%front_facing = OpVariable %_ptr_Input_bool Input".into());
        }
        if bary {
            if !tex {
                types.push("%v3float = OpTypeVector %float 3".into());
            }
            types.push("%_ptr_Input_v3f = OpTypePointer Input %v3float".into());
            dec.push("OpDecorate %bary BuiltIn BaryCoordKHR".into());
            gvars.push("%bary = OpVariable %_ptr_Input_v3f Input".into());
        }
    }
    if g.exp.writes_depth {
        types.push("%_ptr_Output_float = OpTypePointer Output %float".into());
        dec.push("OpDecorate %out_depth BuiltIn FragDepth".into());
        gvars.push("%out_depth = OpVariable %_ptr_Output_float Output".into());
    }
    if !g.ps.per_vertex.is_empty() {
        let c3 = g.cu(3);
        types.push(format!("%arr_pv4 = OpTypeArray %v4float {c3}"));
        types.push("%_ptr_Input_pv4 = OpTypePointer Input %arr_pv4".into());
    }
    for (name, n) in &g.ps.inputs {
        let ptr = if g.ps.per_vertex.contains(n) {
            "%_ptr_Input_pv4"
        } else {
            "%_ptr_Input_v4"
        };
        gvars.push(format!("{name} = OpVariable {ptr} Input"));
    }
}

/// The entry block's stores of the system VGPRs: FragCoord components, the front-facing sign and the
/// barycentrics (`assemble`).
pub fn frag_prologue(g: &mut Gen, bary: bool, fn_: &mut Vec<String>) {
    if g.ps.frag_inputs.is_empty() {
        return;
    }
    fn_.push("%fc = OpLoad %v4float %frag_coord".into());
    if bary {
        fn_.push("%bc = OpLoad %v3float %bary".into());
    }
    for (r, c) in g.ps.frag_inputs.clone() {
        let cr = g.cu(r);
        match c {
            FragInput::BaryI | FragInput::BaryJ => {
                let k = if c == FragInput::BaryI { 1 } else { 2 };
                fn_.push(format!("%bc{k} = OpCompositeExtract %float %bc {k}"));
                fn_.push(format!("%bcu{k} = OpBitcast %uint %bc{k}"));
                fn_.push(format!(
                    "%bcp{k} = OpAccessChain %_ptr_Function_uint %vgpr {cr}"
                ));
                fn_.push(format!("OpStore %bcp{k} %bcu{k}"));
            }
            FragInput::Front => {
                fn_.extend(
                    [
                        "%ff = OpLoad %bool %front_facing",
                        "%ffm1 = OpFNegate %float %f1",
                        "%ffv = OpSelect %float %ff %f1 %ffm1",
                        "%ffu = OpBitcast %uint %ffv",
                    ]
                    .map(String::from),
                );
                fn_.push(format!(
                    "%ffp = OpAccessChain %_ptr_Function_uint %vgpr {cr}"
                ));
                fn_.push("OpStore %ffp %ffu".into());
            }
            FragInput::FixedPos => {
                fn_.extend(
                    [
                        "%fpx = OpCompositeExtract %float %fc 0",
                        "%fpy = OpCompositeExtract %float %fc 1",
                        "%fpxu = OpConvertFToU %uint %fpx",
                        "%fpyu = OpConvertFToU %uint %fpy",
                    ]
                    .map(String::from),
                );
                let c16 = g.cu(16);
                fn_.push(format!("%fpys = OpShiftLeftLogical %uint %fpyu {c16}"));
                fn_.push("%fpv = OpBitwiseOr %uint %fpxu %fpys".into());
                fn_.push(format!("%fpp = OpAccessChain %_ptr_Function_uint %vgpr {cr}"));
                fn_.push("OpStore %fpp %fpv".into());
            }
            FragInput::Coord(c) => {
                fn_.push(format!("%fc{c} = OpCompositeExtract %float %fc {c}"));
                fn_.push(format!("%fcu{c} = OpBitcast %uint %fc{c}"));
                fn_.push(format!(
                    "%fcp{c} = OpAccessChain %_ptr_Function_uint %vgpr {cr}"
                ));
                fn_.push(format!("OpStore %fcp{c} %fcu{c}"));
            }
        }
    }
}

/// The end of `%main`: a PS that wrote EXEC kills the pixels whose lane ended off (or, with `vm_latch`, was
/// off at the last `vm` / colour export); everything else returns (`assemble`).
pub fn kill_tail(g: &Gen) -> String {
    if !(g.uses_active && g.stage == "ps") {
        return "         OpReturn\n         OpFunctionEnd\n".into();
    }
    let mut keep = "%act_end";
    let mut latched = String::new();
    if g.exp.vm_latch {
        keep = "%vm_keep";
        latched.push_str(
            "         %vm_was_set = OpLoad %bool %vm_set\n\
             \x20        %vm_exec = OpLoad %bool %vm_mask\n\
             \x20        %vm_part = OpSelect %bool %vm_was_set %vm_exec %true\n\
             \x20        %no_col = OpSelect %bool %vm_was_set %true %act_end\n",
        );
        let (mut any_set, mut any_on) = ("%false".to_string(), "%false".to_string());
        for t in &g.exp.col_latched {
            latched.push_str(&format!(
                "         %col_was_set_{t} = OpLoad %bool %col_set_{t}\n\
                 \x20        %col_exec_{t} = OpLoad %bool %col_mask_{t}\n\
                 \x20        %col_on_{t} = OpLogicalAnd %bool %col_was_set_{t} %col_exec_{t}\n\
                 \x20        %col_any_set_{t} = OpLogicalOr %bool {any_set} %col_was_set_{t}\n\
                 \x20        %col_any_on_{t} = OpLogicalOr %bool {any_on} %col_on_{t}\n"
            ));
            any_set = format!("%col_any_set_{t}");
            any_on = format!("%col_any_on_{t}");
        }
        latched.push_str(&format!(
            "         %col_part = OpSelect %bool {any_set} {any_on} %no_col\n\
             \x20        %vm_keep = OpLogicalAnd %bool %vm_part %col_part\n"
        ));
    }
    format!(
        "         %act_end = OpLoad %bool %active\n{latched}\
         \x20        OpSelectionMerge %live None\n\
         \x20        OpBranchConditional {keep} %live %dead\n\
         %dead = OpLabel\n         OpKill\n\
         %live = OpLabel\n         OpReturn\n         OpFunctionEnd\n"
    )
}

#[cfg(test)]
mod fixed_pos_tests {
    use super::*;
    use crate::ir::parse_line;

    fn lines(t: &[&str]) -> Vec<Insn> {
        t.iter().enumerate().map(|(k, l)| {
            let mut i = parse_line(l).expect("parses");
            i.pc = 4 * k;
            i
        }).collect()
    }

    #[test]
    fn input_addr_layouts() {
        let l = |a| layout_from_addr(a).expect("known");
        // lib_ps_04923: LINE_STIPPLE v0, POS_FIXED_PT v1.
        let (m, u) = l(0x8080);
        assert_eq!((m.get(&1), u.iter().copied().collect::<Vec<_>>()), (Some(&FragInput::FixedPos), vec![0]));
        // PERSP_CENTER v0-1, POS_Z v2, POS_W v3, POS_FIXED_PT v4; FRONT_FACE after the pair.
        let (m, _) = l(0x8c02);
        assert_eq!(m.into_iter().collect::<Vec<_>>(), vec![(2, FragInput::Coord(2)), (3, FragInput::Coord(3)), (4, FragInput::FixedPos)]);
        assert_eq!(l(0x9002).0.into_iter().collect::<Vec<_>>(), vec![(2, FragInput::Front), (3, FragInput::FixedPos)]);
        // No value for a centroid pair or a second pair.
        assert!(layout_from_addr(0x4).is_err());
        assert!(layout_from_addr(0x3).is_err());
    }

    #[test]
    fn packed_position_inputs() {
        // lib_ps_04923's entry: v1 = POS_FIXED_PT (v0 is not an input that is read).
        let ps = lines(&[
            "image_load v0, v1, s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm a16",
            "v_bfe_u32 v2, v1, 0, 16",
            "v_cvt_f32_u32_sdwa v5, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1",
        ]);
        let reads = read_before_write_vgprs(&ps, |i, k, x| !interp_bary_operand(i, k, x));
        assert_eq!(fixed_pos_input(&ps, &reads, true).expect("named"), Some(1));
        assert!(fixed_pos_input(&ps, &reads, false).is_err());
        // With barycentric interpolation in v0-1 it is v2.
        let ps = lines(&["v_interp_p1_f32_e32 v7, v0, attr0.z", "v_bfe_u32 v27, v2, 0, 16"]);
        let reads = read_before_write_vgprs(&ps, |i, k, x| !interp_bary_operand(i, k, x));
        assert_eq!(fixed_pos_input(&ps, &reads, true).expect("named"), Some(2));
        // A float use only: none; two candidates: refused.
        let ps = lines(&["v_mul_f32_e32 v4, v2, v3"]);
        let reads = read_before_write_vgprs(&ps, |i, k, x| !interp_bary_operand(i, k, x));
        assert_eq!(fixed_pos_input(&ps, &reads, true).expect("none"), None);
        let ps = lines(&["v_bfe_u32 v4, v1, 0, 16", "v_bfe_u32 v5, v2, 0, 16"]);
        let reads = read_before_write_vgprs(&ps, |i, k, x| !interp_bary_operand(i, k, x));
        assert!(fixed_pos_input(&ps, &reads, true).is_err());
    }
}
