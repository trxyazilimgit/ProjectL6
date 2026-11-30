//! The listing model the translator works on: a port of `tools/shader_ir.py`.
//!
//! A `.s` listing (from llvm-mc or `rdna2-decode`) is read into instructions with a mnemonic, operands,
//! modifiers, encoding bytes and byte offset, exactly as the Python parser reads it, so a translation from this
//! model sees the same program. [`Operand::to_json`] gives the Python dictionary form for parity checks.

use fancy_regex::Regex;
use serde_json::{json, Map, Value};
use std::sync::LazyLock;

/// What an operand is.
#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// `s5`, `s[4:7]`.
    Sgpr {
        /// First register.
        r: u32,
        /// Register count.
        n: u32,
    },
    /// `v3`, `v[0:3]`.
    Vgpr {
        /// First register.
        r: u32,
        /// Register count.
        n: u32,
    },
    /// `vcc`, `exec_lo`, `m0`, `hwreg(...)`, `vmcnt(0)`, ...
    Special(String),
    /// An integer constant.
    Imm(i128),
    /// A float constant (`1.0`, `0.15915494`).
    Fimm(f64),
    /// NSA image address list `[v1, v4, v2]`.
    Vlist(Vec<u32>),
    /// Scalar register list `[s100,...,vcc_lo,vcc_hi]`.
    Slist(Vec<SlistItem>),
    /// `ttmp5`, `ttmp[2:3]` (the text).
    Ttmp(String),
    /// `attr3.y`.
    Attr {
        /// Attribute.
        a: u32,
        /// Channel (x = 0).
        c: u32,
    },
    /// `p0`, `p10`, `p20`.
    Interp(String),
    /// Export target `pos0`, `mrt1`, `param5`.
    Target(String),
    /// Anything else, as written.
    Raw(String),
}

/// An entry of a scalar register list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlistItem {
    /// `s100`.
    Sgpr(u32),
    /// `vcc_lo` / `vcc_hi`.
    Name(String),
}

/// One operand with its modifiers. `None` modifiers are keys the Python dictionary does not have.
#[derive(Clone, Debug, PartialEq)]
pub struct Operand {
    /// What it is.
    pub kind: Kind,
    /// VOP3 negation (`-x`, `neg(c)`).
    pub neg: Option<bool>,
    /// Absolute value (`|x|`, `abs(x)`).
    pub abs: Option<bool>,
    /// SDWA sign extension (`sext(x)`).
    pub sext: Option<bool>,
    /// An f64 source printed as a separate literal dword.
    pub f64_literal: bool,
    /// SDWA source select (`BYTE_0` ... `WORD_1`, `DWORD` under `sext`), set from the instruction's modifiers.
    pub sdwa_sel: Option<String>,
    /// SDWA destination select and unused-bits rule (`dst_sel`, `dst_unused`).
    pub sdwa_dst: Option<(String, String)>,
}

impl Operand {
    /// An operand of this kind with no modifiers.
    pub fn new(kind: Kind) -> Self {
        Self {
            kind,
            neg: None,
            abs: None,
            sext: None,
            f64_literal: false,
            sdwa_sel: None,
            sdwa_dst: None,
        }
    }

    fn with(kind: Kind, neg: bool, abs: bool) -> Self {
        Self {
            kind,
            neg: Some(neg),
            abs: Some(abs),
            sext: None,
            f64_literal: false,
            sdwa_sel: None,
            sdwa_dst: None,
        }
    }

    /// A named special register operand without modifiers (`{"k": "special", "t": t}`).
    pub fn special(t: &str) -> Self {
        Self::new(Kind::Special(t.to_string()))
    }

    /// A single VGPR operand without modifiers (`{"k": "vgpr", "r": r, "n": 1}`).
    pub fn vgpr(r: u32) -> Self {
        Self::new(Kind::Vgpr { r, n: 1 })
    }

    /// The register number of an SGPR or VGPR operand.
    pub fn reg(&self) -> Option<u32> {
        match self.kind {
            Kind::Sgpr { r, .. } | Kind::Vgpr { r, .. } => Some(r),
            _ => None,
        }
    }

    /// The register count of an SGPR or VGPR operand (`a.get("n", 1)`).
    pub fn count(&self) -> u32 {
        match self.kind {
            Kind::Sgpr { n, .. } | Kind::Vgpr { n, .. } => n,
            _ => 1,
        }
    }

    /// The text of a special/raw/ttmp/interp/target operand (`a.get("t", "")`).
    pub fn text(&self) -> &str {
        match &self.kind {
            Kind::Special(t) | Kind::Raw(t) | Kind::Ttmp(t) | Kind::Interp(t) | Kind::Target(t) => {
                t
            }
            _ => "",
        }
    }

    fn is_constant(&self) -> bool {
        matches!(self.kind, Kind::Imm(_) | Kind::Fimm(_))
    }

    /// The operand as `tools/shader_ir.py` represents it.
    pub fn to_json(&self) -> Value {
        let mut m = Map::new();
        let (k, fields): (&str, Vec<(&str, Value)>) = match &self.kind {
            Kind::Sgpr { r, n } => ("sgpr", vec![("r", json!(r)), ("n", json!(n))]),
            Kind::Vgpr { r, n } => ("vgpr", vec![("r", json!(r)), ("n", json!(n))]),
            Kind::Special(t) => ("special", vec![("t", json!(t))]),
            Kind::Imm(v) => ("imm", vec![("v", int_json(*v))]),
            Kind::Fimm(v) => ("fimm", vec![("v", json!(v))]),
            Kind::Vlist(r) => ("vlist", vec![("r", json!(r))]),
            Kind::Slist(items) => {
                let r: Vec<Value> = items
                    .iter()
                    .map(|i| match i {
                        SlistItem::Sgpr(n) => json!(n),
                        SlistItem::Name(s) => json!(s),
                    })
                    .collect();
                (
                    "slist",
                    vec![("r", Value::Array(r)), ("n", json!(items.len()))],
                )
            }
            Kind::Ttmp(t) => ("ttmp", vec![("t", json!(t))]),
            Kind::Attr { a, c } => ("attr", vec![("a", json!(a)), ("c", json!(c))]),
            Kind::Interp(t) => ("interp", vec![("t", json!(t))]),
            Kind::Target(t) => ("target", vec![("t", json!(t))]),
            Kind::Raw(t) => ("raw", vec![("t", json!(t))]),
        };
        m.insert("k".into(), json!(k));
        for (key, v) in fields {
            m.insert(key.into(), v);
        }
        for (key, v) in [("neg", self.neg), ("abs", self.abs), ("sext", self.sext)] {
            if let Some(b) = v {
                m.insert(key.into(), json!(b));
            }
        }
        if self.f64_literal {
            m.insert("f64_literal".into(), json!(true));
        }
        Value::Object(m)
    }
}

fn int_json(v: i128) -> Value {
    i64::try_from(v).map_or_else(|_| json!(v as f64), |v| json!(v))
}

macro_rules! re {
    ($name:ident, $pat:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).expect("valid regex"));
    };
}

/// SGPR number of `vcc_lo` (`vcc_hi` is the next one).
const VCC_SGPR: u32 = 106;

/// Whether SGPR ranges running into VCC become lists with its names (off with `RC_NO_VCC_RANGE=1`).
fn vcc_ranges() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| pl6_env::var_os("RC_NO_VCC_RANGE").is_none());
    *ON
}

re!(NEG, r"^neg\((.+)\)$");
re!(ABS, r"^abs\((.+)\)$");
re!(SEXT, r"^sext\((.+)\)$");
re!(REG_RANGE, r"^([sv])\[(\d+):(\d+)\]$");
re!(TTMP, r"^(?:ttmp(\d+)|ttmp\[(\d+):(\d+)\])$");
re!(VLIST, r"^\[(v\d+(?:,\s*v\d+)+)\]$");
re!(
    SLIST,
    r"^\[((?:s\d+|vcc_lo|vcc_hi)(?:\s*,\s*(?:s\d+|vcc_lo|vcc_hi))+)\]$"
);
re!(ATTR, r"^attr(\d+)\.([xyzw])$");
re!(TARGET, r"^(?:pos|param|mrt|mrtz|null|prim)(\d*)$");
re!(INT, r"^-?(0x[0-9a-fA-F]+|\d+)$");
re!(FLOAT, r"^-?\d+\.\d+(e[+-]?\d+)?$");
re!(
    LIT,
    r"lit\((-?(?:0x[0-9a-fA-F]+|\d+(?:\.\d+(?:e[+-]?\d+)?)?))\)"
);
re!(ENC, r";\s*encoding:\s*\[([^\]]*)\]");
re!(HDR, r"^;\s*(\S+)\s+code 0x([0-9a-f]+)\.\.0x([0-9a-f]+)");
re!(SENDMSG, r"sendmsg\([^)]*\)");
re!(
    MODWORDS,
    concat!(
        r"\b(offset:(?:swizzle\([^)]*\)|\S+)|offen|idxen|glc|slc|dlc|lds|tfe|unorm|da|d16|a16|nv|r128|lwe|clamp|",
        r"mul:\d+|div:\d+|op_sel(?:_hi)?:\[[^\]]*\]|neg_lo:\[[^\]]*\]|neg_hi:\[[^\]]*\]|",
        r"dmask:\S+|dim:\S+|format:\S+|done|vm|compr|row_mask:\S+|bank_mask:\S+|",
        r"bound_ctrl:\S+|fi:\S+|offset0:\S+|offset1:\S+|gds|inst_offset:\S+|",
        r"dst_sel:\S+|dst_unused:\S+|src0_sel:\S+|src1_sel:\S+|high|dpp8:\[[^\]]*\]|",
        r"row_mirror|row_half_mirror|row_shl:\d+|row_shr:\d+|row_ror:\d+|row_share:\d+|",
        r"row_xmask:\d+|quad_perm:\[[^\]]*\])(?=\s|,|$)"
    )
);

const SPECIAL: [&str; 26] = [
    "vcc",
    "vcc_lo",
    "vcc_hi",
    "exec",
    "exec_lo",
    "exec_hi",
    "m0",
    "scc",
    "null",
    "off",
    "src_scc",
    "src_execz",
    "src_vccz",
    "src_lds_direct",
    "src_shared_base",
    "src_shared_limit",
    "src_private_base",
    "src_private_limit",
    "src_pops_exiting_wave_id",
    "lds",
    "flat_scratch",
    "flat_scratch_lo",
    "flat_scratch_hi",
    "ttmp",
    "tba",
    "tma",
];

fn cap<'a>(re: &Regex, s: &'a str) -> Option<fancy_regex::Captures<'a>> {
    re.captures(s).ok().flatten()
}

fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// The neg/abs rule shared by `neg(...)` and `abs(...)`: an outer `|...|` or `abs` sets abs; a constant without
/// negation carries no neg key, a register carries neg = false.
fn absorb(mut inner: Operand, neg: bool) -> Operand {
    inner.abs = Some(true);
    if neg {
        inner.neg = Some(true);
    } else if inner.is_constant() {
        inner.neg = None;
    } else {
        inner.neg = Some(false);
    }
    inner
}

/// Integer, absolute-valued integer, or negated integer, as `shader_ir.operand` builds them.
fn imm(v: i128, neg: bool, absm: bool) -> Operand {
    if absm {
        let mut o = Operand::new(Kind::Imm(v));
        o.abs = Some(true);
        if neg {
            o.neg = Some(true);
        }
        o
    } else {
        Operand::new(Kind::Imm(if neg { -v } else { v }))
    }
}

/// Parses one operand (`shader_ir.operand`).
pub fn operand(tok: &str) -> Operand {
    let mut t = tok.trim().to_string();
    if t.contains("lit(") {
        // lit(V) is the constant V; a leading '-' on it is the VOP3 neg modifier.
        t = LIT.replace_all(&t, "$1").into_owned();
        if let Some(rest) = t.strip_prefix('-') {
            t = format!("neg({rest})");
        }
    }
    let neg = t.starts_with('-');
    let mut core: &str = if neg { &t[1..] } else { &t };
    let absm = core.len() > 2 && core.starts_with('|') && core.ends_with('|');
    if absm {
        core = &core[1..core.len() - 1];
    }
    let b = core.as_bytes();
    if b.len() > 1 && (b[0] == b's' || b[0] == b'v') && is_digits(&core[1..]) {
        let r = core[1..].parse().unwrap_or(u32::MAX);
        let kind = if b[0] == b's' {
            Kind::Sgpr { r, n: 1 }
        } else {
            Kind::Vgpr { r, n: 1 }
        };
        return Operand::with(kind, neg, absm);
    }
    if SPECIAL.contains(&core) {
        return Operand::with(Kind::Special(core.to_string()), neg, absm);
    }
    if is_digits(core) {
        return imm(core.parse().unwrap_or(0), neg, absm);
    }
    if core.contains('(') {
        if let Some(m) = cap(&NEG, core) {
            let mut inner = operand(&m[1]);
            if absm {
                // Outer |...| absorbs the inner neg; an outer '-' negates the result.
                return absorb(inner, neg);
            }
            if !neg {
                // neg on a constant is the sign-bit modifier, not integer negation.
                let new_neg = !inner.neg.unwrap_or(false);
                inner.neg = if !new_neg && inner.is_constant() {
                    None
                } else {
                    Some(new_neg)
                };
            }
            return inner;
        }
        if let Some(m) = cap(&ABS, core) {
            return absorb(operand(&m[1]), neg);
        }
        if let Some(m) = cap(&SEXT, core) {
            let mut inner = operand(&m[1]);
            inner.sext = Some(true);
            if absm {
                inner.abs = Some(true);
            }
            inner.neg = Some(inner.neg.unwrap_or(false) || neg);
            return inner;
        }
    }
    if core.contains('[') {
        if let Some(m) = cap(&REG_RANGE, core) {
            let (lo, hi): (u32, u32) = (m[2].parse().unwrap_or(0), m[3].parse().unwrap_or(0));
            let n = (i64::from(hi) - i64::from(lo) + 1) as u32;
            if &m[1] == "s" && hi >= VCC_SGPR && lo < VCC_SGPR && !neg && !absm && vcc_ranges() {
                // Beyond Python: the native decoder prints an SGPR range running into s106/s107 (VCC) as
                // `s[92:107]` (llvm-mc cannot print it). s106/s107 are VCC, so the range is the list llvm-mc would
                // write, `[s92,...,s105,vcc_lo,vcc_hi]`: its VCC words are %vcc / %vcc_hi for every pass, not
                // %sgpr elements that `vcc_lo` / `vcc_hi` never read (`RC_NO_VCC_RANGE=1`: the plain range).
                let items = (lo..=hi)
                    .map(|r| match r {
                        VCC_SGPR => SlistItem::Name("vcc_lo".into()),
                        r if r == VCC_SGPR + 1 => SlistItem::Name("vcc_hi".into()),
                        r => SlistItem::Sgpr(r),
                    })
                    .collect();
                return Operand::new(Kind::Slist(items));
            }
            let kind = if &m[1] == "s" {
                Kind::Sgpr { r: lo, n }
            } else {
                Kind::Vgpr { r: lo, n }
            };
            return Operand::with(kind, neg, absm);
        }
        if let Some(m) = cap(&VLIST, core) {
            let r = m[1]
                .split(',')
                .map(|x| x.trim()[1..].parse().unwrap_or(0))
                .collect();
            return Operand::new(Kind::Vlist(r));
        }
        if let Some(m) = cap(&SLIST, core) {
            let items = m[1]
                .split(',')
                .map(str::trim)
                .map(|x| match x.strip_prefix('s') {
                    Some(n) => SlistItem::Sgpr(n.parse().unwrap_or(0)),
                    None => SlistItem::Name(x.to_string()),
                })
                .collect();
            return Operand::new(Kind::Slist(items));
        }
    }
    if core.starts_with("ttmp") && cap(&TTMP, core).is_some() {
        return Operand::new(Kind::Ttmp(core.to_string()));
    }
    if core.starts_with("attr") {
        if let Some(m) = cap(&ATTR, core) {
            let c = "xyzw".find(&m[2]).unwrap_or(0) as u32;
            return Operand::new(Kind::Attr {
                a: m[1].parse().unwrap_or(0),
                c,
            });
        }
    }
    if matches!(core, "p0" | "p10" | "p20") {
        return Operand::new(Kind::Interp(core.to_string()));
    }
    if core != "null" && cap(&TARGET, core).is_some() {
        return Operand::new(Kind::Target(core.to_string()));
    }
    if cap(&INT, core).is_some() {
        let (neg_core, digits) = match core.strip_prefix('-') {
            Some(d) => (true, d),
            None => (false, core),
        };
        let v = match digits.get(..2) {
            Some(p) if p.eq_ignore_ascii_case("0x") => {
                i128::from_str_radix(&digits[2..], 16).unwrap_or(0)
            }
            _ => digits.parse().unwrap_or(0),
        };
        return imm(if neg_core { -v } else { v }, neg, absm);
    }
    if cap(&FLOAT, core).is_some() {
        let v: f64 = core.parse().unwrap_or(0.0);
        let mut o = Operand::new(Kind::Fimm(if absm || !neg { v } else { -v }));
        o.abs = Some(absm);
        if absm && neg {
            o.neg = Some(true);
        }
        return o;
    }
    const SPECIAL_PREFIXES: [&str; 13] = [
        "hwreg(",
        "sendmsg(",
        "vmcnt(",
        "expcnt(",
        "lgkmcnt(",
        "vscnt(",
        "depctr",
        "instid",
        "quad_perm",
        "row_",
        "dpp",
        "sel:",
        "(",
    ];
    if SPECIAL_PREFIXES[..12].iter().any(|p| core.starts_with(p)) || core.contains('(') {
        return Operand::new(Kind::Special(core.to_string()));
    }
    Operand::new(Kind::Raw(t))
}

/// `shader_ir.split_args`: top-level commas.
fn split_args(s: &str) -> Vec<String> {
    if !s.contains('(') && !s.contains('[') {
        let mut parts: Vec<String> = s.split(',').map(str::to_string).collect();
        if parts.last().is_some_and(|p| p.trim().is_empty()) {
            parts.pop();
        }
        return parts;
    }
    let (mut out, mut depth, mut cur) = (Vec::new(), 0i32, String::new());
    for ch in s.chars() {
        match ch {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            _ => {}
        }
        if ch == ',' && depth == 0 {
            out.push(std::mem::take(&mut cur));
        } else {
            cur.push(ch);
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

/// One instruction of a listing.
#[derive(Clone, Debug, PartialEq)]
pub struct Insn {
    /// Mnemonic.
    pub op: String,
    /// Operands.
    pub args: Vec<Operand>,
    /// Modifier words (`offen`, `dmask:0xf`, ...).
    pub mods: Vec<String>,
    /// The encoding bytes.
    pub enc: Option<Vec<u8>>,
    /// Byte offset in the code file.
    pub pc: usize,
    /// A branch's byte target when it is not the immediate's (a folded far branch).
    pub target: Option<usize>,
}

impl Insn {
    /// The encoding's length in bytes (0 without encoding bytes).
    pub fn len(&self) -> usize {
        self.enc.as_ref().map_or(0, Vec::len)
    }

    /// Whether the instruction has no encoding bytes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The mnemonic without its `_e32`/`_e64`/`_sdwa`/`_dpp` suffix (`base_op`).
    pub fn base_op(&self) -> &str {
        base_op(&self.op)
    }
}

/// A mnemonic without its encoding suffix: `v_add_f32_e64` -> `v_add_f32`.
pub fn base_op(op: &str) -> &str {
    ["_e32", "_e64", "_sdwa", "_dpp"]
        .iter()
        .find_map(|s| op.strip_suffix(s))
        .unwrap_or(op)
}

/// Wave64: the scalar operands that stand for a lane mask are SGPR pairs, as the native decoder names them since
/// d385e2f78 (`rdna2_decode::listing`, `wave64_lane_mask_operands`): the destination of a VOP3 `v_cmp*_e64` and of
/// a VOPC SDWA compare, the VOP3b carry-out (`v_*_co_u32_e64`, `v_*_co_ci_u32_e64`, `v_div_scale_*`,
/// `v_mad_*64_*32`), and the mask source of `v_cndmask_b32_e64` / `v_*_co_ci_u32_e64`. A listing written before
/// that (llvm-mc's, or a `disasm\*.s` file of an exe root) names one SGPR, so the translator stored the low half
/// only and a 64-bit reader took lanes 32-63 from a stale high SGPR (;MSNC_VS_CascadeShadows_drawskinnedTexture
/// ~41: a waterfall `v_cmp_eq_u64_e64 s6` + `s_and_saveexec_b64 s[6:7]` never retired lanes 32-63, the GPU hang).
/// Already-paired operands are left alone, so a native listing does not change. Returns the operands widened.
pub fn widen_wave64_lane_masks(insns: &mut [Insn]) -> usize {
    fn widen(a: &mut Operand, vcc_lo: bool) -> usize {
        match &a.kind {
            Kind::Sgpr { r, n: 1 } => {
                a.kind = Kind::Sgpr { r: r & !1, n: 2 };
                1
            }
            Kind::Special(s) if vcc_lo && s == "vcc_lo" => {
                a.kind = Kind::Special("vcc".into());
                1
            }
            _ => 0,
        }
    }
    let mut count = 0;
    for i in insns.iter_mut() {
        let op = i.op.as_str();
        let vop3 = op.ends_with("_e64");
        let base = base_op(op);
        let mut slots: [Option<(usize, bool)>; 2] = [None, None];
        if base.starts_with("v_cmp_") && vop3 {
            slots[0] = Some((0, true));
        } else if base.starts_with("v_cmp_") && op.ends_with("_sdwa") {
            slots[0] = Some((0, false));
        } else if (vop3 && (base.ends_with("_co_u32") || base.ends_with("_co_ci_u32")))
            // gfx10 has v_{add,sub,subrev}_co_u32 only as VOP3b, and LLVM (and the native decoder) write it
            // without a suffix: `v_add_co_u32 v66, s6, v73, s64`. Left as one SGPR, the carry of lanes 32-63
            // came from a stale s7 in the `v_add_co_ci_u32_e64 ..., s6` that reads the pair (run 180, a14f0f80~30:
            // global_load VA 0x1_0b92_aa30, the high word 1 instead of 0).
            || (op == base && base.ends_with("_co_u32"))
            || base.starts_with("v_div_scale_")
            || base == "v_mad_u64_u32"
            || base == "v_mad_i64_i32"
        {
            slots[0] = Some((1, true));
            if vop3 && base.ends_with("_co_ci_u32") {
                slots[1] = Some((4, true));
            }
        } else if op == "v_cndmask_b32_e64" {
            slots[0] = Some((3, true));
        }
        for (k, vcc_lo) in slots.into_iter().flatten() {
            if let Some(a) = i.args.get_mut(k) {
                count += widen(a, vcc_lo);
            }
        }
    }
    count
}

/// f64 instructions whose sources are checked for a separate literal dword.
const F64_LITERAL_OPS: [&str; 11] = [
    "v_add_f64",
    "v_cvt_f32_f64",
    "v_rcp_f64",
    "v_rsq_f64",
    "v_sqrt_f64",
    "v_frexp_mant_f64",
    "v_frexp_exp_i32_f64",
    "v_trunc_f64",
    "v_ceil_f64",
    "v_rndne_f64",
    "v_floor_f64",
];

/// Parses one listing line (`shader_ir.parse_line`); `None` for a line without code.
pub fn parse_line(line: &str) -> Option<Insn> {
    let (code, comment) = line.split_once(';').unwrap_or((line, ""));
    let mut enc = None;
    if comment.contains("encoding") {
        if let Some(m) = cap(&ENC, line) {
            let bytes: Vec<u8> = m[1]
                .split(',')
                .filter(|x| !x.trim().is_empty())
                .map(|x| {
                    let x = x.trim();
                    u8::from_str_radix(x.strip_prefix("0x").unwrap_or(x), 16).unwrap_or(0)
                })
                .collect();
            if !bytes.is_empty() {
                enc = Some(bytes);
            }
        }
    }
    let code = code.trim();
    if code.is_empty() {
        return None;
    }
    let (op, rest) = match code.find(char::is_whitespace) {
        Some(i) => (&code[..i], code[i..].trim_start()),
        None => (code, ""),
    };
    let mut rest = rest.to_string();
    if rest.contains("sendmsg(") {
        rest = SENDMSG
            .replace_all(&rest, |c: &fancy_regex::Captures| {
                c[0].replace(", ", "|").replace(',', "|")
            })
            .into_owned();
    }
    let mut mods = Vec::new();
    if !rest.is_empty() {
        let mut out = String::with_capacity(rest.len());
        let mut last = 0;
        for m in MODWORDS.captures_iter(&rest).flatten() {
            let whole = m.get(0).expect("match");
            out.push_str(&rest[last..whole.start()]);
            mods.push(m[1].to_string());
            last = whole.end();
        }
        out.push_str(&rest[last..]);
        rest = out;
    }
    let mut parts: Vec<String> = split_args(&rest)
        .into_iter()
        .filter(|a| !a.trim().is_empty())
        .collect();
    if op == "s_waitcnt" || op == "s_waitcnt_depctr" {
        parts = parts
            .iter()
            .flat_map(|p| p.split_whitespace().map(str::to_string).collect::<Vec<_>>())
            .collect();
    } else if parts
        .first()
        .is_some_and(|p| p.split_whitespace().count() == 2)
    {
        let mut first: Vec<String> = parts[0].split_whitespace().map(str::to_string).collect();
        first.extend(parts.drain(1..));
        parts = first;
    }
    let mut args: Vec<Operand> = parts.iter().map(|p| operand(p)).collect();
    if F64_LITERAL_OPS.iter().any(|o| op.starts_with(o)) {
        for (src, spelling) in args.iter_mut().zip(&parts).skip(1) {
            // LLVM prints inline integers in decimal and the separate literal dword in hex.
            if let Kind::Imm(v) = src.kind {
                if spelling.contains("0x") || !(-16..=64).contains(&v) {
                    src.f64_literal = true;
                }
            }
        }
    }
    Some(Insn {
        op: op.to_string(),
        args,
        mods,
        enc,
        pc: 0,
        target: None,
    })
}

/// A parsed listing (`shader_ir.parse_file`).
#[derive(Clone, Debug, PartialEq)]
pub struct Listing {
    /// Program name (the file stem).
    pub name: String,
    /// Offset of the first instruction (from the header).
    pub code_start: usize,
    /// End of the code range the header declares.
    pub code_end: Option<usize>,
    /// The instructions.
    pub insns: Vec<Insn>,
    /// Count of "invalid instruction encoding" messages.
    pub invalid: usize,
}

/// Parses a listing's text.
pub fn parse_listing(name: &str, text: &str) -> Listing {
    let lines: Vec<&str> = text.lines().collect();
    let hdr = lines.first().and_then(|l| cap(&HDR, l));
    let hex = |s: &str| usize::from_str_radix(s, 16).unwrap_or(0);
    let mut pc = hdr.as_ref().map_or(0, |m| hex(&m[2]));
    let code_start = pc;
    let code_end = hdr.as_ref().map(|m| hex(&m[3]));
    let start = usize::from(lines.first().is_some_and(|l| !l.starts_with('\t')));
    let mut insns = Vec::new();
    for ln in lines.iter().skip(start) {
        if ln.starts_with("; ---") {
            break;
        }
        if !ln.starts_with('\t') || ln.trim_start().starts_with('.') {
            continue;
        }
        let Some(mut ins) = parse_line(ln) else {
            continue;
        };
        ins.pc = pc;
        if let Some(e) = &ins.enc {
            pc += e.len();
        }
        insns.push(ins);
    }
    Listing {
        name: name.to_string(),
        code_start,
        code_end,
        insns,
        invalid: text.matches("invalid instruction encoding").count(),
    }
}

impl Listing {
    /// The listing as `tools/shader_ir.py` returns it (with `enc` as hex text).
    pub fn to_json(&self) -> Value {
        let insns: Vec<Value> = self
            .insns
            .iter()
            .map(|i| {
                json!({
                    "op": i.op,
                    "args": i.args.iter().map(Operand::to_json).collect::<Vec<_>>(),
                    "mods": i.mods,
                    "enc": i.enc.as_ref().map(|e| e.iter().map(|b| format!("{b:02x}")).collect::<String>()),
                    "pc": i.pc,
                })
            })
            .collect();
        json!({"name": self.name, "insns": insns, "invalid": self.invalid,
               "code_start": self.code_start, "code_end": self.code_end})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn j(tok: &str) -> Value {
        operand(tok).to_json()
    }

    #[test]
    fn registers_and_constants() {
        assert_eq!(
            j("v3"),
            json!({"k": "vgpr", "r": 3, "n": 1, "neg": false, "abs": false})
        );
        assert_eq!(
            j("-|s[4:5]|"),
            json!({"k": "sgpr", "r": 4, "n": 2, "neg": true, "abs": true})
        );
        assert_eq!(j("-1"), json!({"k": "imm", "v": -1}));
        assert_eq!(j("0x3f800000"), json!({"k": "imm", "v": 0x3f80_0000}));
        assert_eq!(j("-0.5"), json!({"k": "fimm", "v": -0.5, "abs": false}));
        assert_eq!(j("neg(0)"), json!({"k": "imm", "v": 0, "neg": true}));
        assert_eq!(
            j("neg(v1)"),
            json!({"k": "vgpr", "r": 1, "n": 1, "neg": true, "abs": false})
        );
        assert_eq!(j("|neg(1.0)|"), json!({"k": "fimm", "v": 1.0, "abs": true}));
        assert_eq!(j("lit(0x42200000)"), json!({"k": "imm", "v": 0x4220_0000}));
        assert_eq!(
            j("sext(v2)"),
            json!({"k": "vgpr", "r": 2, "n": 1, "neg": false, "abs": false, "sext": true})
        );
    }

    #[test]
    fn lists_and_names() {
        assert_eq!(j("[v1, v4]"), json!({"k": "vlist", "r": [1, 4]}));
        assert_eq!(
            j("[s104,s105,vcc_lo,vcc_hi]"),
            json!({"k": "slist", "r": [104, 105, "vcc_lo", "vcc_hi"], "n": 4})
        );
        // The native decoder's range into VCC reads as llvm-mc's list.
        assert_eq!(
            j("s[104:107]"),
            json!({"k": "slist", "r": [104, 105, "vcc_lo", "vcc_hi"], "n": 4})
        );
        let list: Vec<String> = (92..106).map(|r| format!("s{r}")).chain(["vcc_lo".into(), "vcc_hi".into()]).collect();
        assert_eq!(operand("s[92:107]").kind, operand(&format!("[{}]", list.join(","))).kind);
        assert_eq!(operand("s[100:105]").kind, Kind::Sgpr { r: 100, n: 6 });
        assert_eq!(j("attr2.y"), json!({"k": "attr", "a": 2, "c": 1}));
        assert_eq!(j("mrtz"), json!({"k": "target", "t": "mrtz"}));
        assert_eq!(
            j("hwreg(HW_REG_MODE)"),
            json!({"k": "special", "t": "hwreg(HW_REG_MODE)"})
        );
        assert_eq!(
            j("vcc_lo"),
            json!({"k": "special", "t": "vcc_lo", "neg": false, "abs": false})
        );
        assert_eq!(j("foo"), json!({"k": "raw", "t": "foo"}));
    }

    #[test]
    fn lines_and_listing() {
        let text = "; lib_ps_00001  code 0x24..0x30 (fspx), gfx1013, 0 invalid words\n\
            \tbuffer_load_dword v1, v2, s[4:7], 0 offen offset:16 ; encoding: [0x10,0x10,0x30,0xe0,0x02,0x01,0x01,0x80]\n\
            \ts_waitcnt vmcnt(0) lgkmcnt(0)           ; encoding: [0x70,0x00,0x8c,0xbf]\n\
            \texp mrt0 v0, v1, off, off done vm       ; encoding: [0x03,0x18,0x00,0xf8,0x00,0x01,0x00,0x00]\n";
        let l = parse_listing("lib_ps_00001", text);
        assert_eq!(l.code_start, 0x24);
        assert_eq!(l.code_end, Some(0x30));
        assert_eq!(l.insns[0].mods, ["offen", "offset:16"]);
        assert_eq!(l.insns[0].args.len(), 4);
        assert_eq!(l.insns[1].pc, 0x2c);
        assert_eq!(l.insns[1].args.len(), 2);
        assert_eq!(l.insns[2].args[0].kind, Kind::Target("mrt0".into()));
        assert_eq!(l.insns[2].mods, ["done", "vm"]);
    }
}

#[cfg(test)]
mod wave64_pairs {
    use super::*;

    fn text(i: &Insn) -> String {
        i.args.iter().map(|a| format!("{:?}", a.kind)).collect::<Vec<_>>().join(" | ")
    }

    /// ;MSNC_VS_CascadeShadows_drawskinnedTexture_a14f0f80_Wrapped~41 (exe_retr_b disasm listing, wave64): the
    /// waterfall compare names s6, the saveexec reads s[6:7].
    #[test]
    fn one_sgpr_lane_masks_become_pairs() {
        let src = "; t  code 0x0..0x40 (header), gfx1013, 0 invalid words\n\
\tv_cmp_eq_u64_e64 s6, s[30:31], v[78:79] ; encoding: [0x06,0x00,0xe2,0xd4,0x1e,0x9c,0x02,0x00]\n\
\tv_cmp_eq_i32_sdwa s22, s29, v92 src0_sel:DWORD src1_sel:BYTE_0 ; encoding: [0xf9,0xb8,0x04,0x7d,0x1d,0x96,0x86,0x00]\n\
\tv_cndmask_b32_e64 v18, v18, v17, s30 ; encoding: [0x12,0x00,0x01,0xd5,0x12,0x23,0x7a,0x00]\n\
\tv_subrev_co_ci_u32_e64 v16, s24, -1, v16, s18 ; encoding: [0x10,0x18,0x2a,0xd5,0xc1,0x20,0x4a,0x00]\n\
\tv_cmp_lt_f32_e64 vcc_lo, 0, v35 ; encoding: [0x6a,0x00,0x01,0xd4,0x80,0x46,0x02,0x00]\n\
\tv_cmp_le_f32_e32 vcc_lo, 0, v16 ; encoding: [0x80,0x20,0x06,0x7c]\n\
\tv_cmp_ne_i32_e64 s[24:25], -1, v14 ; encoding: [0x18,0x00,0x85,0xd4,0xc1,0x1c,0x02,0x00]\n\
\tv_cmpx_eq_u32_e32 s0, v34 ; encoding: [0x00,0x44,0xa4,0x7d]\n\
\tv_cmpx_lt_i32_sdwa s22, v48 src0_sel:DWORD src1_sel:DWORD ; encoding: [0xf9,0x60,0x22,0x7d,0x16,0x00,0x86,0x06]\n\
\tv_add_co_u32 v66, s6, v73, s64 ; encoding: [0x42,0x06,0x0f,0xd7,0x49,0x81,0x00,0x00]\n";
        let mut l = parse_listing("t", src);
        assert_eq!(widen_wave64_lane_masks(&mut l.insns), 7);
        let t: Vec<String> = l.insns.iter().map(text).collect();
        assert!(t[0].starts_with("Sgpr { r: 6, n: 2 }"), "{}", t[0]);
        assert!(t[1].starts_with("Sgpr { r: 22, n: 2 }"), "{}", t[1]);
        assert!(t[2].ends_with("Sgpr { r: 30, n: 2 }"), "{}", t[2]);
        assert!(t[3].contains("Sgpr { r: 24, n: 2 }") && t[3].ends_with("Sgpr { r: 18, n: 2 }"), "{}", t[3]);
        assert!(t[4].starts_with("Special(\"vcc\")"), "{}", t[4]);
        assert!(t[5].starts_with("Special(\"vcc_lo\")"), "{}", t[5]);
        assert!(t[7].starts_with("Sgpr { r: 0, n: 1 }"), "{}", t[7]);
        // v_cmpx SDWA has no SGPR destination: s22 is its first source.
        assert!(t[8].starts_with("Sgpr { r: 22, n: 1 }"), "{}", t[8]);
        // VOP3b-only v_add_co_u32 has no suffix in the text; its carry-out is the pair (run 180, a14f0f80~30).
        assert!(t[9].contains("Sgpr { r: 6, n: 2 }"), "{}", t[9]);
        // Idempotent: a native (already paired) listing does not change.
        assert_eq!(widen_wave64_lane_masks(&mut l.insns), 0);
    }
}
