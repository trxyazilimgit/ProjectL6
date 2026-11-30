//! The `index.json` entry of a translated module: a port of `shader_meta()` in `tools/rdna2spirv.py` and of
//! `tools/shader_meta.py` (the build metadata: content hashes, the DXBC input signature, user-SGPR roles,
//! descriptor strides and literal samplers).
//!
//! The runtime (`runtime/d3d12/pso/shader_library.h`) creates a pipeline from these fields without inspecting the
//! module: `stage`, the `fssm_sha256` / `fspx_code_sha256` / `fspx_state_sha256` lookup keys, `bindings`,
//! `push_constant_bytes`, `lds_bytes`, `local_size`, `uses_code_base`, `wave64`, `subgroup_size`,
//! `wave64_exchange`, `input_signature`, `inputs`, `outputs`, `f16_halves`, `literal_samplers`, `max_vertices`
//! and `max_primitives`. The rest is diagnosis. Fields of stages the Rust translator does not emit yet (vertex
//! inputs, pixel interpolants, mesh/geometry limits, clip/cull counts) are added here as their generator state
//! lands.

use crate::assemble::USER_SGPRS;
use crate::gen::Gen;
use crate::inputs::Sources;
use crate::ir::{base_op, Insn, Kind, Operand, SlistItem};
use crate::translate::capped_tree;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// Capability -> Vulkan feature (`feats` in `shader_meta`).
const FEATURES: &[(&str, &str)] = &[
    ("FragmentBarycentricKHR", "fragmentShaderBarycentric"),
    (
        "FragmentShaderPixelInterlockEXT",
        "fragmentShaderPixelInterlock",
    ),
    ("MeshShadingEXT", "meshShader"),
    ("Geometry", "geometryShader"),
    ("Float64", "shaderFloat64"),
    ("Int64", "shaderInt64"),
    (
        "StorageImageWriteWithoutFormat",
        "shaderStorageImageWriteWithoutFormat",
    ),
    (
        "StorageImageReadWithoutFormat",
        "shaderStorageImageReadWithoutFormat",
    ),
    ("PhysicalStorageBufferAddresses", "bufferDeviceAddress"),
    ("RuntimeDescriptorArray", "runtimeDescriptorArray"),
    ("ImageGatherExtended", "shaderImageGatherExtended"),
    (
        "SampledImageArrayDynamicIndexing",
        "shaderSampledImageArrayDynamicIndexing",
    ),
    (
        "StorageImageArrayDynamicIndexing",
        "shaderStorageImageArrayDynamicIndexing",
    ),
    ("MinLod", "shaderResourceMinLod"),
    ("Image1D", "shaderImage1D? (core)"),
    ("Sampled1D", "core"),
    ("ClipDistance", "shaderClipDistance"),
    ("CullDistance", "shaderCullDistance"),
    ("ShaderLayer", "shaderOutputLayer"),
    ("ShaderViewportIndex", "shaderOutputViewportIndex"),
    ("DrawParameters", "shaderDrawParameters"),
    ("FMAKHR", "shaderFmaFloat32"),
];

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The `\w+` run at the start of `s`.
fn word(s: &str) -> &str {
    &s[..s.find(|c: char| !is_word(c)).unwrap_or(s.len())]
}

/// The leading digits of `s`.
fn digits(s: &str) -> &str {
    &s[..s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len())]
}

/// What follows every occurrence of `needle`. (The Python regular expressions are matched by scanning: on a
/// megabyte module, fancy-regex's `captures_iter` took minutes.)
fn after<'a>(text: &'a str, needle: &'a str) -> impl Iterator<Item = &'a str> + 'a {
    text.match_indices(needle).map(move |(i, _)| &text[i + needle.len()..])
}

/// `OpCapability (\w+)`.
fn capabilities(asm: &str) -> BTreeSet<String> {
    after(asm, "OpCapability ")
        .map(word)
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// `OpExtension "([^"]+)"`.
fn extensions(asm: &str) -> BTreeSet<String> {
    after(asm, "OpExtension \"")
        .filter_map(|r| r.find('"').map(|e| &r[..e]))
        .filter(|e| !e.is_empty())
        .map(str::to_string)
        .collect()
}

/// `OpDecorate %(?!pc_tail\b)\w+ Binding (\d+)`.
fn bindings(asm: &str) -> BTreeSet<u64> {
    after(asm, "OpDecorate %")
        .filter_map(|r| {
            let name = word(r);
            if name.is_empty() || name == "pc_tail" {
                return None;
            }
            let d = digits(r[name.len()..].strip_prefix(" Binding ")?);
            d.parse().ok()
        })
        .collect()
}

/// `OpImageSample\w+ [^\n]*Offset`.
fn samples_with_offset(asm: &str) -> bool {
    after(asm, "OpImageSample").any(|r| {
        let w = word(r);
        !w.is_empty()
            && r[w.len()..].starts_with(' ')
            && r[w.len()..].split('\n').next().unwrap_or("").contains("Offset")
    })
}

/// `OpExecutionMode %main SignedZeroInfNanPreserve (\d+)`.
fn signed_zero_widths(asm: &str) -> BTreeSet<u32> {
    after(asm, "OpExecutionMode %main SignedZeroInfNanPreserve ")
        .filter_map(|r| digits(r).parse().ok())
        .collect()
}

/// Hex SHA-256 of some bytes.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut s = String::with_capacity(64);
    for b in Sha256::digest(data) {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn sha256_file(path: &std::path::Path) -> Option<String> {
    std::fs::read(path).ok().map(|d| sha256_hex(&d))
}

/// How the module's control flow was emitted (`gen.control_flow`, set by `assemble`).
pub fn control_flow(g: &Gen) -> &'static str {
    if g.ll.on {
        return if g.bar_rounds {
            "lane-local wave64 barrier rounds"
        } else if g.blocks.is_empty() {
            "lane-local wave64 straight line"
        } else if capped_tree(&g.succ).0.is_some() {
            "lane-local wave64 structured"
        } else {
            "lane-local wave64 dispatch loop"
        };
    }
    if g.x.on {
        return if g.x.plan.0.is_some() {
            "emulated wave64 structured"
        } else {
            "emulated wave64 rounds"
        };
    }
    if g.bar_rounds {
        return "barrier rounds";
    }
    if g.blocks.is_empty() {
        "straight line"
    } else if capped_tree(&g.succ).0.is_some() {
        "structured"
    } else {
        "dispatch loop"
    }
}

/// The index entry for a module (`shader_meta(g, asm, src_path)`): `listing` is the `.s` text it was translated
/// from (its SHA-256 is `src_sha256`), `src` the program's inputs. The ABI fields are not included
/// ([`crate::abi::fields`]).
pub fn shader_meta(g: &Gen, asm: &str, listing: Option<&[u8]>, src: &Sources) -> Map<String, Value> {
    let caps = capabilities(asm);
    let exts = extensions(asm);
    let binds = bindings(asm);
    let features: BTreeSet<&str> = caps
        .iter()
        .filter_map(|c| FEATURES.iter().find(|(k, _)| k == c).map(|(_, f)| *f))
        .filter(|f| !f.starts_with("core") && !f.starts_with("shaderImage1D"))
        .collect();
    // Python's `g.emulate`: the compute/mesh wave64 emulation through workgroup memory (%x_buf).
    let emulate = g.x.on;
    let mut m = Map::new();
    m.insert("stage".into(), json!(g.stage));
    m.insert("wave64".into(), json!(g.wave64));
    m.insert("control_flow".into(), json!(control_flow(g)));
    m.insert("fma".into(), json!("glsl"));
    m.insert("capabilities".into(), json!(caps));
    m.insert("extensions".into(), json!(exts));
    m.insert("features".into(), json!(features));
    m.insert("bindings".into(), json!(binds));
    m.insert("push_constant_bytes".into(), json!(4 * USER_SGPRS + 16));
    m.insert(
        "subgroup_size".into(),
        json!(if g.wave64 { 64 } else { 32 }),
    );
    m.insert(
        "wave64_emulated".into(),
        json!(g.wave64 && (["vs", "ps", "gs"].contains(&g.stage.as_str()) || emulate)),
    );
    if emulate {
        // Exact on any subgroup size: no subgroup operation, cross-lane data in %x_buf (workgroup memory).
        m.insert("wave64_exchange".into(), json!("workgroup"));
        m.insert("subgroup_size".into(), Value::Null);
    }
    if g.ll.on {
        // Every lane runs alone (`w64_lane_local`): no subgroup operation and nothing exchanged, so no subgroup
        // size is asked for either (the runtime asks for none when `wave64_exchange` is there).
        m.insert("wave64_emulated".into(), json!(true));
        m.insert("wave64_exchange".into(), json!("none"));
        m.insert("subgroup_size".into(), Value::Null);
        if g.ll.level2 {
            // PL6 (Y2) RC_MS_LANE_LOCAL=2: lane-local on assumptions, listed (checked against the emulation).
            // "proven": every rule used is exact by construction (`w64_lane_local::LL_EXACT_RULES`).
            let mut rules: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
            for a in &g.ll.assume {
                *rules.entry(crate::w64_lane_local::ll_rule(a).to_string()).or_default() += 1;
            }
            let exact = rules.keys().all(|r| crate::w64_lane_local::LL_EXACT_RULES.contains(&r.as_str()));
            m.insert("wave64_lane_local".into(), json!(if exact { "proven" } else { "assumed" }));
            m.insert("wave64_lane_local_rules".into(), json!(rules));
            m.insert("wave64_lane_local_assumptions".into(), json!(g.ll.assume));
        } else {
            m.insert("wave64_lane_local".into(), json!(true));
        }
        m.insert("wave64_lane_local_mem_conflicts".into(), json!(g.ll.proof.mem_conflicts));
    } else if let Some(why) = &g.ll.fail {
        m.insert("wave64_lane_local_refused".into(), json!(why));
    }
    if asm.contains("Offset ") && samples_with_offset(asm) {
        m.insert("needs_maintenance8".into(), json!(true));
    }
    if caps.contains("SignedZeroInfNanPreserve") {
        let widths = signed_zero_widths(asm);
        let mut fc: Vec<String> = widths
            .iter()
            .map(|w| format!("shaderSignedZeroInfNanPreserveFloat{w}"))
            .collect();
        if caps.contains("DenormPreserve") {
            fc.push("shaderDenormPreserveFloat16".into());
        }
        m.insert("float_controls".into(), json!(fc));
    }
    if g.uses_codebase {
        m.insert("uses_code_base".into(), json!(true));
    }
    // Wave reductions lowered for partial host subgroups (`crate::reduce`, `gen::reduce`): chains as one subgroup
    // operation per half, chains as the exact present-lane tree, chains whose identity select was not found (the
    // neutral element stands in), and lane fetches outside any chain guarded against a missing lane.
    let (group, tree) = g.red.counts();
    if group + tree > 0 || g.red_guarded > 0 {
        let unknown = g.red.chains.iter().filter(|c| c.id.is_none()).count();
        m.insert(
            "wave_reduce".into(),
            json!({"group": group, "tree": tree, "identity_unknown": unknown, "guarded_fetches": g.red_guarded}),
        );
    }
    if !g.w64_spills.is_empty() && !(g.wave64 && matches!(g.stage.as_str(), "vs" | "gs")) {
        m.insert("scalar_spill_slots".into(), json!(g.w64_spills.len()));
    }
    if g.mask_gathers > 0 {
        // Lane masks a loop walks as bits, gathered into real bits where written (lane_masks module doc).
        m.insert("lane_mask_gathers".into(), json!(g.mask_gathers));
    }
    if let Some(cs) = &g.cs {
        m.insert("local_size".into(), json!(cs.size));
        m.insert("user_sgprs".into(), json!(cs.user));
    }
    if let Some(ms) = &g.vsms.ms {
        m.insert("local_size".into(), json!(ms.size));
        m.insert("max_vertices".into(), json!(ms.maxv));
        m.insert("max_primitives".into(), json!(ms.maxp));
        m.insert("params".into(), json!(g.vsms.ms_params));
        // SGPR 16 + k reads push dword 16 + k - shift (assemble_vsms::mesh_user_shift): 8 = the pixel stage's layout.
        m.insert("mesh_user_data_shift".into(), json!(crate::assemble_vsms::mesh_user_shift()));
    }
    if let Some(gs) = &g.vsms.gs {
        m.insert("max_vertices".into(), json!(gs.maxv));
        let regs = |v: &[(u32, u32)]| -> Vec<u32> { v.iter().map(|(r, _)| *r).collect() };
        let locs = |v: &[(u32, u32)]| -> Vec<u32> {
            let mut l: Vec<u32> = v.iter().filter(|(_, sv)| *sv != 1).map(|(r, _)| *r).collect();
            l.sort_unstable();
            l
        };
        m.insert("gs_inputs".into(), json!(regs(&gs.ins)));
        m.insert("gs_outputs".into(), json!(regs(&gs.outs)));
        m.insert("gs_input_locations".into(), json!(locs(&gs.ins)));
        m.insert("gs_output_locations".into(), json!(locs(&gs.outs)));
    }
    // LDS + %x_buf (barrier rounds or the wave64 exchange) + a mesh shader's counts.
    let lds = if g.uses_lds { 4 * g.lds_dwords } else { 0 }
        + if g.cs.is_some() || g.x.on { g.x_buf_bytes() } else { 0 }
        + if g.stage == "ms" { 4 } else { 0 };
    if lds != 0 {
        m.insert("lds_bytes".into(), json!(lds));
    }
    if g.dynamic_format {
        m.insert("dynamic_format".into(), json!(true));
    }
    if !g.fixed_format_codes.is_empty() {
        m.insert("fixed_format_codes".into(), json!(g.fixed_format_codes));
    }
    if let Some(text) = listing {
        m.insert("src_sha256".into(), json!(sha256_hex(text)));
    }
    graphics_meta(g, &mut m);
    let user_limit = g.cs.as_ref().map_or(USER_SGPRS, |c| c.user);
    let system: &[u32] = if ["ms", "gs"].contains(&g.stage.as_str()) {
        &[3]
    } else {
        &[]
    };
    let (blocks, succ) = &g.meta_program;
    for (k, v) in collect(src, blocks, succ, user_limit, system) {
        m.insert(k, v);
    }
    m
}

/// The vertex, pixel and mesh fields of `shader_meta`: vertex inputs, outputs, clip/cull counts, depth, the
/// pixel inputs and interpolants. `--f16-interp-fallback` (`f16_halves`) is off in the Python default and not
/// ported. A wave64 VS/PS/GS with the Rust-only wave64 graphics emulation gets `wave64_graphics_emulated`
/// (Python's `wave64_graphics` tier comes from `wave64_halves.analyse`, which is not ported).
fn graphics_meta(g: &Gen, m: &mut Map<String, Value>) {
    let vs_ms = matches!(g.stage.as_str(), "vs" | "ms" | "gs");
    if g.ps.w64.enabled {
        m.insert("wave64_graphics_emulated".into(), json!(true));
    }
    let v = &g.vsms;
    if !v.vertex_inputs.is_empty() {
        let vi: Vec<Value> = v
            .vertex_inputs
            .iter()
            .map(|&(r, t)| {
                let ty = match t {
                    1 => "uint",
                    2 => "sint",
                    _ => "float",
                };
                json!({"location": r, "type": ty})
            })
            .collect();
        m.insert("vertex_inputs".into(), json!(vi));
    }
    if !v.vertex_signature.is_empty() {
        let sig: Vec<Value> = v
            .vertex_signature
            .iter()
            .map(|&(reg, mask, sv, ct)| {
                json!({"register": reg, "mask": mask, "system_value": sv, "component_type": ct})
            })
            .collect();
        m.insert("vertex_input_signature".into(), json!(sig));
    }
    if !g.ps.frag_inputs.is_empty() {
        let sys: BTreeSet<String> = g.ps.frag_inputs.values().map(|c| c.name()).collect();
        m.insert("ps_system_inputs".into(), json!(sys));
    }
    if let Some((count, fp16)) = g.ps.pixel_interpolants {
        m.insert("ps_interpolants".into(), json!(count));
        let f16: Vec<usize> = (0..count).filter(|n| (fp16 >> n) & 1 != 0).collect();
        m.insert("ps_fp16_interpolants".into(), json!(f16));
        m.insert("ps_flat_interpolants".into(), json!(g.ps.pixel_flat));
    }
    let outputs = if vs_ms { &v.outputs } else { &g.exp.outputs };
    let mut outs: Vec<u64> = outputs
        .values()
        .filter(|t| !t.starts_with("pos"))
        .map(|t| {
            let d: String = t.chars().filter(char::is_ascii_digit).collect();
            d.parse().unwrap_or(0)
        })
        .collect();
    outs.sort_unstable();
    if !outs.is_empty() {
        m.insert("outputs".into(), json!(outs));
    }
    let (uses_clip, clip, uses_cull, cull) = if vs_ms {
        (v.uses_clip, v.clip_count, v.uses_cull, v.cull_count)
    } else {
        (g.exp.uses_clip, g.exp.clip_count, g.exp.uses_cull, g.exp.cull_count)
    };
    if g.stage == "vs" && uses_clip {
        m.insert("clip_distance_count".into(), json!(clip));
    }
    if g.stage == "vs" && uses_cull {
        m.insert("cull_distance_count".into(), json!(cull));
    }
    if g.exp.writes_depth {
        m.insert("writes_depth".into(), json!(true));
    }
    if !g.ps.inputs.is_empty() {
        let mut ins: Vec<u32> = g.ps.inputs.values().copied().collect();
        ins.sort_unstable();
        m.insert("inputs".into(), json!(ins));
    }
}

// ---- tools/shader_meta.py ----

/// Instructions whose operands are all sources (no SGPR destination).
const NO_SGPR_DST: &[&str] = &[
    "exp",
    "s_cmp_",
    "s_cmpk_",
    "s_bitcmp",
    "s_set",
    "s_rfe",
    "s_sendmsg",
    "s_branch",
    "s_cbranch",
    "s_endpgm",
    "s_waitcnt",
    "s_nop",
    "s_sleep",
    "s_barrier",
    "s_clause",
    "s_delay_alu",
    "s_setprio",
    "s_inst_prefetch",
    "s_dcache_",
    "s_icache_",
    "s_store_",
    "s_buffer_store_",
    "buffer_store",
    "buffer_atomic",
    "global_store",
    "global_atomic",
    "flat_store",
    "flat_atomic",
    "tbuffer_store",
    "image_store",
    "image_atomic",
    "ds_write",
];

/// Scalar instructions that read and write `a[0]`.
const SGPR_RMW: &[&str] = &[
    "s_addk_i32",
    "s_mulk_i32",
    "s_cmovk_i32",
    "s_cmov_b32",
    "s_cmov_b64",
    "s_bitset0_b32",
    "s_bitset1_b32",
    "s_bitset0_b64",
    "s_bitset1_b64",
];

/// Image instructions whose fourth operand is an S#.
const SAMPLER_IMAGE_OPS: &[&str] = &["image_sample", "image_gather4", "image_get_lod"];

fn lshl_add_shift(op: &str) -> Option<u32> {
    match op {
        "s_lshl1_add_u32" => Some(1),
        "s_lshl2_add_u32" => Some(2),
        "s_lshl3_add_u32" => Some(3),
        "s_lshl4_add_u32" => Some(4),
        _ => None,
    }
}

fn starts_any(op: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| op.starts_with(p))
}

/// The role a user SGPR plays, weakest first (`KIND_PRIORITY`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Role {
    Const32,
    Ptr32Lo,
    Ptr64Lo,
    Ptr64Hi,
    Vsharp,
    Tsharp,
    Ssharp,
}

impl Role {
    fn priority(self) -> u8 {
        match self {
            Role::Const32 => 0,
            Role::Ptr32Lo => 1,
            Role::Ptr64Lo | Role::Ptr64Hi => 2,
            Role::Vsharp | Role::Tsharp | Role::Ssharp => 3,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Role::Const32 => "const32",
            Role::Ptr32Lo => "ptr32_lo",
            Role::Ptr64Lo => "ptr64_lo",
            Role::Ptr64Hi => "ptr64_hi",
            Role::Vsharp => "vsharp",
            Role::Tsharp => "tsharp",
            Role::Ssharp => "ssharp",
        }
    }
}

/// The symbolic origin of an SGPR's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tag {
    User(u32),
    UserOff(u32),
    Const(u32),
}

fn user_of(t: Option<Tag>) -> Option<u32> {
    match t {
        Some(Tag::User(u) | Tag::UserOff(u)) => Some(u),
        _ => None,
    }
}

type Sym = BTreeMap<u32, Tag>;
type Sets = BTreeMap<u32, BTreeSet<u32>>;

/// The 32-bit value of an `imm`/`fimm` operand (`_imm_u32`).
fn imm_u32(a: &Operand) -> Option<u32> {
    let mut v = match a.kind {
        Kind::Imm(v) => (v & 0xFFFF_FFFF) as u32,
        Kind::Fimm(f) => {
            let x = f as f32;
            if f.is_finite() && x.is_infinite() {
                return None;
            }
            x.to_bits()
        }
        _ => return None,
    };
    if a.abs == Some(true) {
        v &= 0x7FFF_FFFF;
    }
    if a.neg == Some(true) {
        v ^= 0x8000_0000;
    }
    Some(v)
}

fn sgpr_regs(a: &Operand) -> Vec<u32> {
    match &a.kind {
        Kind::Sgpr { r, n } => (*r..*r + *n).collect(),
        Kind::Slist(items) => items
            .iter()
            .filter_map(|i| match i {
                SlistItem::Sgpr(r) => Some(*r),
                SlistItem::Name(_) => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// `n` scalar slots (an SGPR number, or `None` for a named register), or `None` (`_sgpr_slots`).
fn sgpr_slots(a: &Operand, n: u32, exact: bool) -> Option<Vec<Option<u32>>> {
    match &a.kind {
        Kind::Sgpr { r, n: count } => {
            let ok = if exact { *count == n } else { *count >= n };
            ok.then(|| (*r..*r + n).map(Some).collect())
        }
        Kind::Slist(items) => {
            let len = items.len() as u32;
            let ok = if exact { len == n } else { len >= n };
            ok.then(|| {
                items[..n as usize]
                    .iter()
                    .map(|i| match i {
                        SlistItem::Sgpr(r) => Some(*r),
                        SlistItem::Name(_) => None,
                    })
                    .collect()
            })
        }
        _ => None,
    }
}

fn slot_tag(sym: &Sym, slot: Option<u32>) -> Option<Tag> {
    slot.and_then(|s| sym.get(&s).copied())
}

/// A single SGPR operand's register.
fn sgpr1(a: &Operand) -> Option<u32> {
    match a.kind {
        Kind::Sgpr { r, n: 1 } => Some(r),
        _ => None,
    }
}

/// Any SGPR operand's first register (`a["r"] if a["k"] == "sgpr"`).
fn sgpr_any(a: &Operand) -> Option<u32> {
    match a.kind {
        Kind::Sgpr { r, .. } => Some(r),
        _ => None,
    }
}

fn vgpr1(a: &Operand) -> Option<u32> {
    match a.kind {
        Kind::Vgpr { r, n: 1 } => Some(r),
        _ => None,
    }
}

fn const_of(sym: &Sym, a: &Operand) -> Option<u32> {
    if let Some(v) = imm_u32(a) {
        return Some(v);
    }
    if let Some(r) = sgpr1(a) {
        if let Some(Tag::Const(c)) = sym.get(&r) {
            return Some(*c);
        }
    }
    if matches!(&a.kind, Kind::Special(t) if t == "null") {
        return Some(0);
    }
    None
}

fn imm16(a: &Operand) -> Option<i32> {
    match a.kind {
        Kind::Imm(v) => Some(i32::from((v & 0xFFFF) as u16 as i16)),
        _ => None,
    }
}

/// `(reads, writes)`: the SGPRs an instruction reads and writes (`_split_operands`).
fn split_operands(ins: &Insn) -> (Vec<u32>, Vec<u32>) {
    let op = base_op(&ins.op);
    let a = &ins.args;
    if a.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let all = |xs: &[Operand]| xs.iter().flat_map(sgpr_regs).collect::<Vec<_>>();
    if starts_any(op, NO_SGPR_DST) {
        return (all(a), Vec::new());
    }
    if op.starts_with("v_cmpx_") || op.starts_with("v_cmp_") {
        if a.len() <= 2 {
            return (all(a), Vec::new());
        }
        return (all(&a[1..]), sgpr_regs(&a[0]));
    }
    if SGPR_RMW.contains(&op) {
        return (all(a), sgpr_regs(&a[0]));
    }
    if (op.starts_with("v_") && op.contains("_co_"))
        || [
            "v_mad_u64_u32",
            "v_mad_i64_i32",
            "v_div_scale_f32",
            "v_div_scale_f64",
        ]
        .contains(&op)
    {
        let mut writes = sgpr_regs(&a[0]);
        if a.len() > 1 {
            writes.extend(sgpr_regs(&a[1]));
        }
        let reads = if a.len() > 2 { all(&a[2..]) } else { Vec::new() };
        return (reads, writes);
    }
    (all(&a[1..]), sgpr_regs(&a[0]))
}

fn fold_scalar_alu(op: &str, x: u32, y: u32) -> Option<u32> {
    Some(match op {
        "s_add_u32" | "s_add_i32" => x.wrapping_add(y),
        "s_sub_u32" | "s_sub_i32" => x.wrapping_sub(y),
        "s_and_b32" => x & y,
        "s_or_b32" => x | y,
        "s_xor_b32" => x ^ y,
        "s_andn2_b32" => x & !y,
        "s_orn2_b32" => x | !y,
        "s_nand_b32" => !(x & y),
        "s_nor_b32" => !(x | y),
        "s_xnor_b32" => !(x ^ y),
        "s_lshl_b32" => x << (y & 31),
        "s_lshr_b32" => x >> (y & 31),
        "s_mul_i32" => x.wrapping_mul(y),
        "s_ashr_i32" => ((x as i32) >> (y & 31)) as u32,
        "s_bfm_b32" => ((((1u64 << (x & 31)) - 1) << (y & 31)) & 0xFFFF_FFFF) as u32,
        "s_bfe_u32" => {
            let offset = y & 31;
            let width = ((y >> 16) & 0x7F).min(32 - offset);
            ((u64::from(x) >> offset) & ((1u64 << width) - 1)) as u32
        }
        "s_min_u32" => x.min(y),
        "s_max_u32" => x.max(y),
        _ => return None,
    })
}

fn valid_stride(n: Option<i64>) -> bool {
    n.is_some_and(|n| (4..=4096).contains(&n) && n % 4 == 0)
}

/// Pointer, descriptor, stride and literal-sampler observations.
#[derive(Default)]
struct Events {
    ptr64: BTreeSet<(u32, u32)>,
    ptr64_lo_only: BTreeSet<u32>,
    ptr32_lo: BTreeSet<u32>,
    vsharp: BTreeSet<u32>,
    tsharp: BTreeSet<u32>,
    ssharp: BTreeSet<u32>,
    strides: BTreeSet<u32>,
    literal_samplers: BTreeSet<[u32; 4]>,
    table_loads: bool,
    truncates_high: bool,
}

fn record_ptr_pair(ev: &mut Events, sym: &Sym, slots: &[Option<u32>], desc: bool) {
    let (lo_t, hi_t) = (slot_tag(sym, slots[0]), slot_tag(sym, slots[1]));
    let (u_lo, u_hi) = (user_of(lo_t), user_of(hi_t));
    match (u_lo, u_hi) {
        (Some(lo), Some(hi)) => {
            ev.ptr64.insert((lo, hi));
        }
        (Some(lo), None) if hi_t == Some(Tag::Const(0)) => {
            ev.ptr32_lo.insert(lo);
            ev.truncates_high = true;
        }
        (Some(lo), None) => {
            ev.ptr64_lo_only.insert(lo);
        }
        _ => return,
    }
    if desc {
        ev.table_loads = true;
    }
}

/// The symbolic state of one point of the program.
#[derive(Clone, Default, PartialEq)]
struct State {
    sym: Sym,
    scale: Sets,
    pstride: Sets,
    vscale: Sets,
}

fn all_user(tags: &[Option<Tag>]) -> Option<Vec<u32>> {
    tags.iter()
        .map(|t| match t {
            Some(Tag::User(u)) => Some(*u),
            _ => None,
        })
        .collect()
}

/// Advances the symbolic state by one instruction (`_step_state`).
#[allow(clippy::unnecessary_unwrap)] // mirrors the Python conditions one for one
fn step_state(st: &mut State, ins: &Insn, mut events: Option<&mut Events>) {
    let op = base_op(&ins.op);
    let a = &ins.args;
    if a.is_empty() {
        return;
    }
    if let Some(ev) = events.as_mut() {
        observe(st, ins, op, ev);
    }
    // VGPR index scaling (v_lshlrev_b32 -> v_readfirstlane_b32 -> s_load_dwordx8).
    if let Kind::Vgpr { r: vd, n: vn } = a[0].kind {
        if !starts_any(op, NO_SGPR_DST) && !op.starts_with("v_cmp") {
            let mut new_vs = BTreeSet::new();
            if vn == 1 {
                if op == "v_lshlrev_b32" && a.len() >= 3 {
                    if let Some(sh) = imm_u32(&a[1]).filter(|s| (2..=12).contains(s)) {
                        new_vs = BTreeSet::from([1 << sh]);
                    }
                } else if ["v_mul_lo_u32", "v_mul_u32_u24", "v_mul_i32_i24"].contains(&op)
                    && a.len() >= 3
                {
                    let c = imm_u32(&a[1]).or_else(|| imm_u32(&a[2]));
                    if valid_stride(c.map(i64::from)) {
                        new_vs = BTreeSet::from([c.expect("stride")]);
                    }
                } else if op == "v_mov_b32" && a.len() >= 2 {
                    if let Some(s) = vgpr1(&a[1]) {
                        new_vs = st.vscale.get(&s).cloned().unwrap_or_default();
                    }
                } else if op == "v_add_nc_u32" && a.len() >= 3 {
                    let vr = |x: &Operand| match x.kind {
                        Kind::Vgpr { r, .. } => Some(r),
                        _ => None,
                    };
                    if let (Some(r), Some(_)) = (vr(&a[1]), imm_u32(&a[2])) {
                        new_vs = st.vscale.get(&r).cloned().unwrap_or_default();
                    } else if let (Some(r), Some(_)) = (vr(&a[2]), imm_u32(&a[1])) {
                        new_vs = st.vscale.get(&r).cloned().unwrap_or_default();
                    }
                }
            }
            for r in vd..vd + vn {
                if r == vd && !new_vs.is_empty() {
                    st.vscale.insert(r, new_vs.clone());
                } else {
                    st.vscale.remove(&r);
                }
            }
        }
    }
    let (_, writes) = split_operands(ins);
    if writes.is_empty() {
        return;
    }
    let mut new_sym: Sym = BTreeMap::new();
    let mut new_scale: Sets = BTreeMap::new();
    let mut new_pstride: Sets = BTreeMap::new();
    let sym = &st.sym;
    let scale = &st.scale;
    let pstride = &st.pstride;
    let get_set = |m: &Sets, r: Option<u32>| r.and_then(|r| m.get(&r).cloned()).unwrap_or_default();
    let d0 = sgpr1(&a[0]);
    let is_sgpr0 = matches!(a[0].kind, Kind::Sgpr { .. });
    if op == "s_mov_b32" && a.len() >= 2 && d0.is_some() {
        let d = d0.expect("sgpr");
        if let Some(c) = const_of(sym, &a[1]) {
            new_sym.insert(d, Tag::Const(c));
        } else if let Some(s) = sgpr1(&a[1]) {
            if let Some(t) = sym.get(&s) {
                new_sym.insert(d, *t);
            }
            if let Some(v) = scale.get(&s) {
                new_scale.insert(d, v.clone());
            }
            if let Some(v) = pstride.get(&s) {
                new_pstride.insert(d, v.clone());
            }
        }
    } else if op == "s_brev_b32" && a.len() >= 2 && d0.is_some() {
        if let Some(c) = const_of(sym, &a[1]) {
            new_sym.insert(d0.expect("sgpr"), Tag::Const(c.reverse_bits()));
        }
    } else if op == "s_movk_i32" && a.len() >= 2 && d0.is_some() && imm16(&a[1]).is_some() {
        new_sym.insert(
            d0.expect("sgpr"),
            Tag::Const(imm16(&a[1]).expect("imm") as u32),
        );
    } else if op == "s_mov_b64" && a.len() >= 2 && matches!(a[0].kind, Kind::Sgpr { n: 2, .. }) {
        let d = sgpr_any(&a[0]).expect("sgpr");
        if let Kind::Imm(v) = a[1].kind {
            let v = (v & 0xFFFF_FFFF_FFFF_FFFF) as u64;
            new_sym.insert(d, Tag::Const(v as u32));
            new_sym.insert(d + 1, Tag::Const((v >> 32) as u32));
        } else if let Kind::Sgpr { r: s, n: 2 } = a[1].kind {
            for i in 0..2 {
                if let Some(t) = sym.get(&(s + i)) {
                    new_sym.insert(d + i, *t);
                }
                if let Some(v) = pstride.get(&(s + i)) {
                    new_pstride.insert(d + i, v.clone());
                }
            }
        }
    } else if op == "s_not_b32" && a.len() >= 2 && d0.is_some() {
        if let Some(c) = const_of(sym, &a[1]) {
            new_sym.insert(d0.expect("sgpr"), Tag::Const(!c));
        }
    } else if op == "s_abs_i32" && a.len() >= 2 && d0.is_some() {
        if let Some(c) = const_of(sym, &a[1]) {
            new_sym.insert(d0.expect("sgpr"), Tag::Const((c as i32).unsigned_abs()));
        }
    } else if op == "v_readfirstlane_b32" && a.len() >= 2 && d0.is_some() {
        if let Some(v) = vgpr1(&a[1]).and_then(|r| st.vscale.get(&r)) {
            new_scale.insert(d0.expect("sgpr"), v.clone());
        }
    } else if let Some(shift) = lshl_add_shift(op).filter(|_| a.len() >= 3 && d0.is_some()) {
        let d = d0.expect("sgpr");
        let stride = 1u32 << shift;
        let base = sgpr1(&a[2]);
        let base_tag = base.and_then(|r| sym.get(&r).copied());
        if let Some(u) = user_of(base_tag) {
            new_sym.insert(d, Tag::UserOff(u));
            if valid_stride(Some(i64::from(stride))) {
                let mut s = get_set(pstride, base);
                s.insert(stride);
                new_pstride.insert(d, s);
            }
        } else if let (Some(cx), Some(cy)) = (const_of(sym, &a[1]), const_of(sym, &a[2])) {
            new_sym.insert(d, Tag::Const((cx << shift).wrapping_add(cy)));
        }
    } else if ["s_add_u32", "s_add_i32", "s_sub_u32", "s_sub_i32"].contains(&op)
        && a.len() >= 3
        && is_sgpr0
    {
        let d = sgpr_any(&a[0]).expect("sgpr");
        let (cx, cy) = (const_of(sym, &a[1]), const_of(sym, &a[2]));
        if let (Some(x), Some(y)) = (cx, cy) {
            new_sym.insert(d, Tag::Const(fold_scalar_alu(op, x, y).expect("alu")));
        } else {
            let tx = sgpr1(&a[1]).and_then(|r| sym.get(&r).copied());
            let ty = sgpr1(&a[2]).and_then(|r| sym.get(&r).copied());
            let (ux, uy) = (user_of(tx), user_of(ty));
            let sx = get_set(scale, sgpr_any(&a[1]));
            let sy = get_set(scale, sgpr_any(&a[2]));
            let psx = get_set(pstride, sgpr_any(&a[1]));
            let psy = get_set(pstride, sgpr_any(&a[2]));
            let add = op.starts_with("s_add");
            if let (Some(u), None) = (ux, uy) {
                new_sym.insert(d, Tag::UserOff(u));
                if !psx.is_empty() || !sy.is_empty() {
                    new_pstride.insert(d, psx.union(&sy).copied().collect());
                }
            } else if let (true, Some(u), None) = (add, uy, ux) {
                new_sym.insert(d, Tag::UserOff(u));
                if !psy.is_empty() || !sx.is_empty() {
                    new_pstride.insert(d, psy.union(&sx).copied().collect());
                }
            } else if !sx.is_empty() && cy.is_some() {
                new_scale.insert(d, sx);
            } else if add && !sy.is_empty() && cx.is_some() {
                new_scale.insert(d, sy);
            }
        }
    } else if ["s_addc_u32", "s_subb_u32"].contains(&op) && a.len() >= 3 && is_sgpr0 {
        let d = sgpr_any(&a[0]).expect("sgpr");
        let tx = sgpr1(&a[1]).and_then(|r| sym.get(&r).copied());
        let ty = sgpr1(&a[2]).and_then(|r| sym.get(&r).copied());
        if let Some(u) = user_of(tx) {
            new_sym.insert(d, Tag::UserOff(u));
        } else if let (true, Some(u)) = (op == "s_addc_u32", user_of(ty)) {
            new_sym.insert(d, Tag::UserOff(u));
        } else if const_of(sym, &a[1]) == Some(0) && const_of(sym, &a[2]) == Some(0) {
            new_sym.insert(d, Tag::Const(0));
        }
    } else if [
        "s_lshl_b32",
        "s_lshr_b32",
        "s_mul_i32",
        "s_and_b32",
        "s_or_b32",
        "s_xor_b32",
        "s_andn2_b32",
        "s_orn2_b32",
        "s_nand_b32",
        "s_nor_b32",
        "s_xnor_b32",
        "s_ashr_i32",
        "s_bfm_b32",
        "s_bfe_u32",
        "s_min_u32",
        "s_max_u32",
    ]
    .contains(&op)
        && a.len() >= 3
        && is_sgpr0
    {
        let d = sgpr_any(&a[0]).expect("sgpr");
        let (cx, cy) = (const_of(sym, &a[1]), const_of(sym, &a[2]));
        if let (Some(x), Some(y)) = (cx, cy) {
            new_sym.insert(d, Tag::Const(fold_scalar_alu(op, x, y).expect("alu")));
        } else if let (true, Some(y)) = (op == "s_lshl_b32", cy.filter(|y| (2..=12).contains(y))) {
            new_scale.insert(d, BTreeSet::from([1 << y]));
        } else if op == "s_mul_i32" {
            let c = cy.or(cx);
            if valid_stride(c.map(i64::from)) {
                new_scale.insert(d, BTreeSet::from([c.expect("stride")]));
            }
        }
    } else if op == "s_addk_i32" && a.len() >= 2 && d0.is_some() && imm16(&a[1]).is_some() {
        let d = d0.expect("sgpr");
        let v = imm16(&a[1]).expect("imm");
        let old = sym.get(&d).copied();
        if let Some(Tag::Const(c)) = old {
            new_sym.insert(d, Tag::Const(c.wrapping_add(v as u32)));
        } else if let Some(u) = user_of(old) {
            new_sym.insert(d, Tag::UserOff(u));
            if let Some(p) = pstride.get(&d) {
                new_pstride.insert(d, p.clone());
            }
        } else if let Some(s) = scale.get(&d) {
            new_scale.insert(d, s.clone());
        }
    } else if op == "s_mulk_i32" && a.len() >= 2 && d0.is_some() && imm16(&a[1]).is_some() {
        let d = d0.expect("sgpr");
        let v = imm16(&a[1]).expect("imm");
        if let Some(Tag::Const(c)) = sym.get(&d).copied() {
            new_sym.insert(d, Tag::Const(c.wrapping_mul(v as u32)));
        } else if valid_stride(Some(i64::from(v))) {
            new_scale.insert(d, BTreeSet::from([v as u32]));
        }
    }
    for r in writes {
        match new_sym.get(&r) {
            Some(t) => {
                st.sym.insert(r, *t);
            }
            None => {
                st.sym.remove(&r);
            }
        }
        match new_scale.get(&r) {
            Some(t) => {
                st.scale.insert(r, t.clone());
            }
            None => {
                st.scale.remove(&r);
            }
        }
        match new_pstride.get(&r) {
            Some(t) => {
                st.pstride.insert(r, t.clone());
            }
            None => {
                st.pstride.remove(&r);
            }
        }
    }
}

/// The observations `_step_state` records before an instruction's writes.
fn observe(st: &State, ins: &Insn, op: &str, ev: &mut Events) {
    let a = &ins.args;
    let sym = &st.sym;
    let wide = |op: &str, ops: &[&str]| ops.contains(&op);
    if (op.starts_with("s_load_dword") || op.starts_with("s_store_dword")) && a.len() >= 2 {
        if let Some(slots) = sgpr_slots(&a[1], 2, true) {
            let desc = wide(op, &["s_load_dwordx4", "s_load_dwordx8", "s_load_dwordx16"]);
            record_ptr_pair(ev, sym, &slots, desc);
            if desc {
                if let Some(s) = slots[0].and_then(|s| st.pstride.get(&s)) {
                    ev.strides.extend(s);
                }
                if let Some(s) = a.get(2).and_then(sgpr1).and_then(|r| st.scale.get(&r)) {
                    ev.strides.extend(s);
                }
            }
        }
    } else if (op.starts_with("s_buffer_load_dword") || op.starts_with("s_buffer_store_dword"))
        && a.len() >= 2
    {
        if let Some(slots) = sgpr_slots(&a[1], 4, true) {
            let tags: Vec<_> = slots.iter().map(|s| slot_tag(sym, *s)).collect();
            if let Some(us) = all_user(&tags) {
                ev.vsharp.extend(us);
            }
            if wide(
                op,
                &[
                    "s_buffer_load_dwordx4",
                    "s_buffer_load_dwordx8",
                    "s_buffer_load_dwordx16",
                ],
            ) {
                if let Some(s) = a.get(2).and_then(sgpr1).and_then(|r| st.scale.get(&r)) {
                    ev.strides.extend(s);
                }
            }
        }
    } else if (op.starts_with("global_load") || op.starts_with("global_store")) && a.len() >= 3 {
        if let Some(slots) = sgpr_slots(&a[2], 2, true) {
            record_ptr_pair(ev, sym, &slots, false);
        }
    } else if op.starts_with("global_atomic_") {
        let saddr = if ins.mods.iter().any(|m| m == "glc") { 3 } else { 2 };
        if let Some(slots) = a.get(saddr).and_then(|x| sgpr_slots(x, 2, true)) {
            record_ptr_pair(ev, sym, &slots, false);
        }
    } else if starts_any(op, &["buffer_load", "buffer_store", "buffer_atomic", "tbuffer_"])
        && a.len() >= 3
    {
        if let Some(slots) = sgpr_slots(&a[2], 4, true) {
            let tags: Vec<_> = slots.iter().map(|s| slot_tag(sym, *s)).collect();
            if let Some(us) = all_user(&tags) {
                ev.vsharp.extend(us);
            }
        }
    } else if op.starts_with("image_") && a.len() >= 3 {
        if let Some(slots) = sgpr_slots(&a[2], 8, false) {
            let tags: Vec<_> = slots.iter().map(|s| slot_tag(sym, *s)).collect();
            if let Some(us) = all_user(&tags) {
                ev.tsharp.extend(us);
            }
        }
        if starts_any(op, SAMPLER_IMAGE_OPS) && a.len() >= 4 {
            if let Some(slots) = sgpr_slots(&a[3], 4, false) {
                let tags: Vec<_> = slots.iter().map(|s| slot_tag(sym, *s)).collect();
                let consts: Option<Vec<u32>> = tags
                    .iter()
                    .map(|t| match t {
                        Some(Tag::Const(c)) => Some(*c),
                        _ => None,
                    })
                    .collect();
                if let Some(c) = consts {
                    ev.literal_samplers.insert([c[0], c[1], c[2], c[3]]);
                } else if let Some(us) = all_user(&tags) {
                    ev.ssharp.extend(us);
                }
            }
        }
    }
}

fn merge_sets(dst: &Sets, src: &Sets) -> Sets {
    let mut out = dst.clone();
    for (k, v) in src {
        out.entry(*k).or_default().extend(v);
    }
    out
}

/// What `analyse_instructions` finds.
#[derive(Debug, Default, PartialEq)]
pub struct Analysis {
    /// `user_sgpr_reads` rows.
    pub user_sgpr_reads: Vec<Value>,
    /// Descriptor byte strides.
    pub descriptor_strides: Vec<u32>,
    /// Literal S# values.
    pub literal_samplers: Vec<[u32; 4]>,
    /// 4/8/16-dword descriptors loaded through a user-SGPR pointer.
    pub table_loads: bool,
    /// A user-SGPR pointer has its high word forced to 0.
    pub truncates_high: bool,
}

/// User-SGPR reads and roles, descriptor strides and literal samplers of the reachable blocks
/// (`analyse_instructions`).
pub fn analyse_instructions(
    blocks: &[Vec<Insn>],
    succ: &[Vec<usize>],
    user_sgpr_limit: u32,
    system_sgprs: &[u32],
) -> Analysis {
    let nblk = blocks.len();
    if nblk == 0 {
        return Analysis::default();
    }
    let user_range: BTreeSet<u32> = (0..user_sgpr_limit)
        .filter(|r| !system_sgprs.contains(r))
        .collect();
    let mut entry_written: Vec<Option<BTreeSet<u32>>> = vec![None; nblk];
    let mut entry: Vec<Option<State>> = vec![None; nblk];
    entry_written[0] = Some(BTreeSet::new());
    entry[0] = Some(State {
        sym: user_range.iter().map(|&r| (r, Tag::User(r))).collect(),
        ..State::default()
    });
    let mut work = vec![0usize];
    while let Some(b) = work.pop() {
        let mut written = entry_written[b].clone().expect("visited");
        let mut st = entry[b].clone().expect("visited");
        for ins in &blocks[b] {
            if base_op(&ins.op) == "s_endpgm" {
                break;
            }
            let (_, writes) = split_operands(ins);
            step_state(&mut st, ins, None);
            written.extend(writes);
        }
        for &s in succ.get(b).map(Vec::as_slice).unwrap_or(&[]) {
            let (mw, ms) = match (&entry_written[s], &entry[s]) {
                (Some(ew), Some(es)) => (
                    ew.intersection(&written).copied().collect(),
                    State {
                        sym: es
                            .sym
                            .iter()
                            .filter(|(k, v)| st.sym.get(k) == Some(v))
                            .map(|(k, v)| (*k, *v))
                            .collect(),
                        scale: merge_sets(&es.scale, &st.scale),
                        pstride: merge_sets(&es.pstride, &st.pstride),
                        vscale: merge_sets(&es.vscale, &st.vscale),
                    },
                ),
                _ => (written.clone(), st.clone()),
            };
            if entry_written[s].as_ref() != Some(&mw) || entry[s].as_ref() != Some(&ms) {
                entry_written[s] = Some(mw);
                entry[s] = Some(ms);
                work.push(s);
            }
        }
    }
    let mut rbw = BTreeSet::new();
    let mut ev = Events::default();
    for b in 0..nblk {
        let (Some(w), Some(s)) = (&entry_written[b], &entry[b]) else {
            continue;
        };
        let mut written = w.clone();
        let mut st = s.clone();
        for ins in &blocks[b] {
            if base_op(&ins.op) == "s_endpgm" {
                break;
            }
            let (reads, writes) = split_operands(ins);
            for r in reads {
                if user_range.contains(&r) && !written.contains(&r) {
                    rbw.insert(r);
                }
            }
            step_state(&mut st, ins, Some(&mut ev));
            written.extend(writes);
        }
    }
    let mut kinds: BTreeMap<u32, Role> = rbw.iter().map(|&r| (r, Role::Const32)).collect();
    let mut pairs: BTreeMap<u32, [u32; 2]> = BTreeMap::new();
    let promote = |kinds: &mut BTreeMap<u32, Role>, r: u32, kind: Role| {
        if let Some(k) = kinds.get_mut(&r) {
            if kind.priority() > k.priority() {
                *k = kind;
            }
        }
    };
    for &(lo, hi) in &ev.ptr64 {
        if kinds.contains_key(&lo) && kinds.contains_key(&hi) {
            promote(&mut kinds, lo, Role::Ptr64Lo);
            promote(&mut kinds, hi, Role::Ptr64Hi);
            pairs.insert(lo, [lo, hi]);
            pairs.insert(hi, [lo, hi]);
        }
    }
    for &lo in &ev.ptr64_lo_only {
        promote(&mut kinds, lo, Role::Ptr64Lo);
    }
    for &lo in &ev.ptr32_lo {
        promote(&mut kinds, lo, Role::Ptr32Lo);
    }
    for (set, role) in [
        (&ev.vsharp, Role::Vsharp),
        (&ev.tsharp, Role::Tsharp),
        (&ev.ssharp, Role::Ssharp),
    ] {
        for &r in set {
            promote(&mut kinds, r, role);
        }
    }
    let user_sgpr_reads = rbw
        .iter()
        .map(|r| {
            let kind = kinds[r];
            let mut row = Map::new();
            row.insert("sgpr".into(), json!(r));
            row.insert("kind".into(), json!(kind.name()));
            if let (Some(p), Role::Ptr64Lo | Role::Ptr64Hi) = (pairs.get(r), kind) {
                row.insert("pair".into(), json!(p));
            }
            Value::Object(row)
        })
        .collect();
    Analysis {
        user_sgpr_reads,
        descriptor_strides: ev.strides.into_iter().collect(),
        literal_samplers: ev.literal_samplers.into_iter().collect(),
        table_loads: ev.table_loads,
        truncates_high: ev.truncates_high,
    }
}

/// `SFI0` flags.
const SFI0_RESOURCE_DESCRIPTOR_HEAP_INDEXING: u64 = 1 << 25;
const SFI0_SAMPLER_DESCRIPTOR_HEAP_INDEXING: u64 = 1 << 26;

/// The ISG1 input signature and SFI0 heap-indexing flags of a DXBC container (`read_dxbc_meta`).
pub fn read_dxbc_meta(data: &[u8]) -> Map<String, Value> {
    let mut out = Map::new();
    let u32_at = |d: &[u8], o: usize| {
        d.get(o..o + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4")))
    };
    if data.len() < 32 || &data[..4] != b"DXBC" {
        return out;
    }
    let cnt = u32_at(data, 28).expect("header") as usize;
    if 32 + 4 * cnt > data.len() {
        return out;
    }
    let mut parts: BTreeMap<[u8; 4], &[u8]> = BTreeMap::new();
    for k in 0..cnt {
        let off = u32_at(data, 32 + 4 * k).expect("offset") as usize;
        if off + 8 > data.len() {
            continue;
        }
        let fourcc: [u8; 4] = data[off..off + 4].try_into().expect("4");
        let plen = u32_at(data, off + 4).expect("len") as usize;
        if off + 8 + plen <= data.len() {
            parts.insert(fourcc, &data[off + 8..off + 8 + plen]);
        }
    }
    if let Some(p) = parts.get(b"ISG1").copied().filter(|p| p.len() >= 8) {
        let ecnt = u32_at(p, 0).expect("count") as usize;
        let eo = u32_at(p, 4).expect("offset") as usize;
        let strings = eo + 32 * ecnt;
        if 8 <= eo && strings <= p.len() {
            let mut elems = Vec::new();
            for i in 0..ecnt {
                let base = eo + 32 * i;
                let w = |k: usize| u32_at(p, base + 4 * k).expect("element");
                let (noff, sidx, sysv, ctype, reg) =
                    (w(1) as usize, w(2), w(3), w(4), w(5));
                let (mask, rw_mask) = (p[base + 24], p[base + 25]);
                if !(strings <= noff && noff < p.len()) {
                    break;
                }
                let Some(len) = p[noff..].iter().position(|&b| b == 0).filter(|&l| l > 0) else {
                    break;
                };
                let semantic: String = p[noff..noff + len]
                    .iter()
                    .map(|&b| if b.is_ascii() { b as char } else { '\u{FFFD}' })
                    .collect();
                let component = match ctype {
                    1 => "uint".to_string(),
                    2 => "sint".to_string(),
                    3 => "float".to_string(),
                    n => n.to_string(),
                };
                elems.push(json!({
                    "semantic": semantic,
                    "semantic_index": sidx,
                    "register": reg,
                    "mask": mask,
                    "rw_mask": rw_mask,
                    "system_value": sysv,
                    "component_type": component,
                }));
            }
            if !elems.is_empty() && elems.len() == ecnt {
                out.insert("input_signature".into(), Value::Array(elems));
            }
        }
    }
    if let Some(p) = parts.get(b"SFI0").filter(|p| p.len() >= 8) {
        let flags = u64::from_le_bytes(p[..8].try_into().expect("8"));
        out.insert(
            "sfi0_resource_heap_directly_indexed".into(),
            json!(flags & SFI0_RESOURCE_DESCRIPTOR_HEAP_INDEXING != 0),
        );
        out.insert(
            "sfi0_sampler_heap_directly_indexed".into(),
            json!(flags & SFI0_SAMPLER_DESCRIPTOR_HEAP_INDEXING != 0),
        );
    }
    out
}

/// The build metadata of one program (`shader_meta.collect`): content hashes, the input signature, the
/// instruction analysis and descriptor access.
pub fn collect(
    src: &Sources,
    blocks: &[Vec<Insn>],
    succ: &[Vec<usize>],
    user_sgpr_limit: u32,
    system_sgprs: &[u32],
) -> Map<String, Value> {
    let mut meta = Map::new();
    let fssm = src.fssm_path();
    if let Some(d) = fssm.is_file().then(|| sha256_file(&fssm)).flatten() {
        meta.insert("fssm_sha256".into(), json!(d));
    } else if let Some(d) = (!fssm.is_file())
        .then(|| sha256_file(&src.fspx_code_path()))
        .flatten()
    {
        meta.insert("fspx_code_sha256".into(), json!(d));
        let state = src.root.join("fspx").join(format!("{}.state", src.name));
        if let Some(s) = sha256_file(&state) {
            meta.insert("fspx_state_sha256".into(), json!(s));
        }
    }
    let dxbc = src
        .container()
        .map(|d| read_dxbc_meta(&d))
        .unwrap_or_default();
    if let Some(sig) = dxbc.get("input_signature") {
        meta.insert("input_signature".into(), sig.clone());
    }
    let info = analyse_instructions(blocks, succ, user_sgpr_limit, system_sgprs);
    if crate::mem_writes::enabled() {
        meta.insert("memory_writes".into(), crate::mem_writes::memory_writes(blocks, succ, user_sgpr_limit));
    }
    if !info.user_sgpr_reads.is_empty() {
        meta.insert("user_sgpr_reads".into(), json!(info.user_sgpr_reads));
    }
    if !info.descriptor_strides.is_empty() {
        meta.insert("descriptor_strides".into(), json!(info.descriptor_strides));
    }
    if !info.literal_samplers.is_empty() {
        meta.insert("literal_samplers".into(), json!(info.literal_samplers));
    }
    let has_sfi0 = dxbc.contains_key("sfi0_resource_heap_directly_indexed");
    if has_sfi0 || info.table_loads || info.truncates_high {
        let mut access = Map::new();
        access.insert("table_loads".into(), json!(info.table_loads));
        access.insert(
            "truncates_table_ptr_high".into(),
            json!(info.truncates_high),
        );
        if has_sfi0 {
            access.insert(
                "resource_heap_directly_indexed".into(),
                dxbc["sfi0_resource_heap_directly_indexed"].clone(),
            );
            access.insert(
                "sampler_heap_directly_indexed".into(),
                dxbc["sfi0_sampler_heap_directly_indexed"].clone(),
            );
        }
        meta.insert("descriptor_access".into(), Value::Object(access));
    }
    meta
}

/// A JSON document as Python's `json.dump(v, f, indent=0, sort_keys=True)` writes it (the translator's
/// `write_index`): one member per line, no indentation, keys sorted, non-ASCII escaped.
pub fn python_json(v: &Value) -> String {
    let mut s = String::new();
    write_value(&mut s, v);
    s
}

fn write_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7E => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_value(out: &mut String, v: &Value) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(f) = n.as_f64().filter(|_| n.is_f64()) {
                // Python's repr of a float: integral values keep their ".0".
                if f.fract() == 0.0 && f.abs() < 1e16 {
                    let _ = write!(out, "{f:.1}");
                } else {
                    let _ = write!(out, "{f}");
                }
            } else {
                let _ = write!(out, "{n}");
            }
        }
        Value::String(s) => write_str(out, s),
        Value::Array(a) => {
            if a.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push_str("[\n");
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(",\n");
                }
                write_value(out, x);
            }
            out.push_str("\n]");
        }
        Value::Object(m) => {
            if m.is_empty() {
                out.push_str("{}");
                return;
            }
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            out.push_str("{\n");
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(",\n");
                }
                write_str(out, k);
                out.push_str(": ");
                write_value(out, &m[k.as_str()]);
            }
            out.push_str("\n}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_line;

    fn insns(lines: &[&str]) -> Vec<Insn> {
        lines
            .iter()
            .map(|l| parse_line(&format!("\t{l}")).expect("instruction"))
            .collect()
    }

    #[test]
    fn scans_like_the_python_patterns() {
        let asm = "OpCapability Shader\nOpCapability Int64\nOpExtension \"SPV_KHR_x\"\n\
                   OpDecorate %pc_tail Binding 0\nOpDecorate %pc_tail2 Binding 3\nOpDecorate %img Binding 1\n\
                   %t1 = OpImageSampleExplicitLod %v4float %s %c Lod|ConstOffset %z %o\n\
                   OpExecutionMode %main SignedZeroInfNanPreserve 32\n";
        assert_eq!(capabilities(asm), BTreeSet::from(["Int64".into(), "Shader".into()]));
        assert_eq!(extensions(asm), BTreeSet::from(["SPV_KHR_x".into()]));
        assert_eq!(bindings(asm), BTreeSet::from([1, 3]));
        assert!(samples_with_offset(asm));
        assert!(!samples_with_offset("OpImageSampleImplicitLod %a\nOffset"));
        assert_eq!(signed_zero_widths(asm), BTreeSet::from([32]));
    }

    #[test]
    fn python_json_layout() {
        let v = json!({"b": [1, 2], "a": {"y": true, "x": "\u{e9}"}, "c": [], "d": {}});
        assert_eq!(
            python_json(&v),
            "{\n\"a\": {\n\"x\": \"\\u00e9\",\n\"y\": true\n},\n\"b\": [\n1,\n2\n],\n\"c\": [],\n\"d\": {}\n}"
        );
    }

    #[test]
    fn literal_sampler_and_table_pointer() {
        let blocks = vec![insns(&[
            "s_load_dwordx8 s[8:15], s[0:1], 0x0",
            "s_mov_b32 s16, 0",
            "s_mov_b32 s17, 0",
            "s_mov_b32 s18, 0",
            "s_mov_b32 s19, 0x80000000",
            "image_sample v[0:3], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
            "s_endpgm",
        ])];
        let a = analyse_instructions(&blocks, &[vec![]], 4, &[]);
        assert_eq!(a.literal_samplers, vec![[0, 0, 0, 0x8000_0000]]);
        assert!(a.table_loads);
        assert_eq!(
            a.user_sgpr_reads,
            vec![
                json!({"sgpr": 0, "kind": "ptr64_lo", "pair": [0, 1]}),
                json!({"sgpr": 1, "kind": "ptr64_hi", "pair": [0, 1]})
            ]
        );
    }
}
