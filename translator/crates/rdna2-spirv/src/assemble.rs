//! The module around the translated body: a port of `assemble()` in `tools/rdna2spirv.py`.
//!
//! Capabilities, extensions, the entry point and its interface, decorations, types, constants, globals, helper
//! functions and the entry block's prologue are written in the order Python writes them, from the same `Gen`
//! flags, so the module text is identical. Only what the ported instruction families can set is handled; the
//! straight-line compute form is the one ported so far.

use crate::gen::memory::TW_LIMIT_DEFAULT;
use crate::gen::stage_ps::{self, FragInput};
use crate::gen::{int_format_masks, sampled_binding, store_dim_by_index, File, Gen, Unsupported};
use crate::passes::{dedupe_types, no_contraction};
use crate::structure::Item;
use crate::translate::capped_tree;

/// User SGPRs initialised from push constants (`USER_SGPRS`).
pub const USER_SGPRS: u32 = 32;
/// The title window's header offset in the heap (`TITLE_WINDOW_HEADER`).
pub(crate) const TITLE_WINDOW_HEADER: u32 = 0x10000 - 32;
/// The most Workgroup memory a compute shader may declare (`MAX_SHARED_BYTES`).
pub const MAX_SHARED_BYTES: u32 = 65536;

pub(crate) const HEAP_BASE_ENTRY: [&str; 6] = [
    "%heap_base_lo = OpLoad %uint %ud_base_lo_p",
    "%heap_base_hi = OpLoad %uint %ud_base_hi_p",
    "%heap_base_lo64 = OpUConvert %ulong %heap_base_lo",
    "%heap_base_hi64 = OpUConvert %ulong %heap_base_hi",
    "%heap_base_hi_sh = OpShiftLeftLogical %ulong %heap_base_hi64 %c64_32",
    "%heap_base = OpBitwiseOr %ulong %heap_base_hi_sh %heap_base_lo64",
];

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| (*x).to_string()).collect()
}

/// Entry-block instructions defining `%tw_base`, `%tw_size` and `%tw_table` (`title_window_entry`).
pub(crate) fn title_window_entry(g: &mut Gen) -> Vec<String> {
    let mut out = vec![
        format!("%tw_off = OpUConvert %ulong {}", g.cu(TITLE_WINDOW_HEADER)),
        "%tw_addr = OpIAdd %ulong %heap_base %tw_off".into(),
        "%tw_p = OpConvertUToPtr %_ptr_PSB_arr %tw_addr".into(),
    ];
    for k in 0..6 {
        out.push(format!(
            "%tw_p{k} = OpAccessChain %_ptr_PSB_uint %tw_p {}",
            g.cu(k)
        ));
        out.push(format!("%tw_d{k} = OpLoad %uint %tw_p{k} Aligned 4"));
    }
    for (name, k) in [("base", 0), ("size", 2), ("table", 4)] {
        out.push(format!("%tw_{name}_lo = OpUConvert %ulong %tw_d{k}"));
        out.push(format!("%tw_{name}_hi = OpUConvert %ulong %tw_d{}", k + 1));
        out.push(format!(
            "%tw_{name}_sh = OpShiftLeftLogical %ulong %tw_{name}_hi %c64_32"
        ));
        out.push(format!(
            "%tw_{name} = OpBitwiseOr %ulong %tw_{name}_sh %tw_{name}_lo"
        ));
    }
    // `%tw_limit` (gen/memory.rs host_addr): the arena size from header dword 6 (byte 0xFFF8, zero until a runtime
    // writes it), 4 GiB when it is zero; never (all ones) when there is no window (size 0), whose table is not a
    // buffer to read.
    let (c0, lim, never) = (g.cu(0), g.cl(TW_LIMIT_DEFAULT), g.cl(u64::MAX));
    out.extend([
        format!("%tw_p6 = OpAccessChain %_ptr_PSB_uint %tw_p {}", g.cu(6)),
        "%tw_d6 = OpLoad %uint %tw_p6 Aligned 4".into(),
        "%tw_arena = OpUConvert %ulong %tw_d6".into(),
        format!("%tw_arena_z = OpIEqual %bool %tw_d6 {c0}"),
        format!("%tw_lim_a = OpSelect %ulong %tw_arena_z {lim} %tw_arena"),
        format!("%tw_none = OpIEqual %bool %tw_size {}", g.cl(0)),
        format!("%tw_limit = OpSelect %ulong %tw_none {never} %tw_lim_a"),
    ]);
    // `%tw_span` (host_addr's clamp is `VA - %tw_limit < %tw_span`): the clamped VAs end where the runtime's own
    // VAs outside the arena begin. Upload, readback and sparse buffers are not in the arena: their console VA is
    // their device address minus heap_base, so heap_base + VA is them (runtime create_buffer). Header dword 7
    // (byte 0xFFFC) is the lowest such VA in 64 KiB units (0: not published, an older runtime: every VA from the
    // limit up is clamped, as before). FSR's constant buffers are upload buffers: clamped, they read the scratch
    // page and the upscaler's loops never end (runs 158/159). RC_NO_ARENA_CLAMP=1: no clamp at all.
    let (z64, c16) = (g.cl(0), g.cl(16));
    out.extend([
        format!("%tw_p7 = OpAccessChain %_ptr_PSB_uint %tw_p {}", g.cu(7)),
        "%tw_d7 = OpLoad %uint %tw_p7 Aligned 4".into(),
        "%tw_out64 = OpUConvert %ulong %tw_d7".into(),
        format!("%tw_out = OpShiftLeftLogical %ulong %tw_out64 {c16}"),
        format!("%tw_out_z = OpIEqual %bool %tw_d7 {c0}"),
        format!("%tw_all = OpISub %ulong {z64} %tw_lim_a"),
        "%tw_out_gt = OpUGreaterThan %bool %tw_out %tw_lim_a".into(),
        "%tw_out_d = OpISub %ulong %tw_out %tw_lim_a".into(),
        format!("%tw_pub = OpSelect %ulong %tw_out_gt %tw_out_d {z64}"),
        "%tw_span_a = OpSelect %ulong %tw_out_z %tw_all %tw_pub".into(),
    ]);
    // The reserved words below the header (heap + VA_BAND_HEADER = 0xFFC8; runtime DeviceState::note_outside_va):
    //   0xFFC8 / 0xFFCC  the write sink's device address, lo / hi (0: none; `%tw_wsink`, gen/memory.rs host_addr_w)
    //   0xFFD0 / 0xFFD4  the low band's first page and end page (exclusive): VAs below 2^47 the runtime hands out
    //                    outside the arena (VRAM / BAR upload buffers, sparse buffers)
    //   0xFFD8 / 0xFFDC  the high band's first and end page (exclusive, saturated): VAs at or above 2^47 (system-memory
    //                    upload / readback buffers, device address below heap_base)
    // Pages are 64 KiB units of VA mod 2^48; all zero = nothing published. With a band published, host_addr clamps
    // every VA outside the window, the arena and both bands (`%tw_span` = all from the limit up) instead of only those
    // below the marker (dword 7): garbage VAs above the lowest upload buffer lost the device (run 176, VA48
    // 0x425675000 between the bands). With none, the marker rule above stays. A VA is in a band when its
    // sign-extended 48 bits minus `%tw_{lo,hi}_s` are below `%tw_{lo,hi}_n` (the band's length in bytes; 0 = none).
    // RC_NO_VA_BANDS=1: the band words are not read (the marker rule only).
    let bands = !no_va_bands();
    let nwords = if bands { 6 } else { 2 };
    out.extend([
        format!("%tw_boff = OpUConvert %ulong {}", g.cu(VA_BAND_HEADER)),
        "%tw_baddr = OpIAdd %ulong %heap_base %tw_boff".into(),
        "%tw_bp = OpConvertUToPtr %_ptr_PSB_arr %tw_baddr".into(),
    ]);
    for k in 0..nwords {
        out.push(format!("%tw_bp{k} = OpAccessChain %_ptr_PSB_uint %tw_bp {}", g.cu(k)));
        out.push(format!("%tw_b{k} = OpLoad %uint %tw_bp{k} Aligned 4"));
    }
    out.extend([
        "%tw_ws_lo = OpUConvert %ulong %tw_b0".into(),
        "%tw_ws_hi = OpUConvert %ulong %tw_b1".into(),
        "%tw_ws_sh = OpShiftLeftLogical %ulong %tw_ws_hi %c64_32".into(),
        "%tw_wsink = OpBitwiseOr %ulong %tw_ws_sh %tw_ws_lo".into(),
        format!("%tw_ws_on = OpINotEqual %bool %tw_wsink {z64}"),
    ]);
    if bands {
        for (n, f, e) in [("lo", 2, 3), ("hi", 4, 5)] {
            out.extend([
                // sext48(first << 16) = (first << 32) >> 16, arithmetic.
                format!("%tw_{n}_f64 = OpUConvert %ulong %tw_b{f}"),
                format!("%tw_{n}_fsh = OpShiftLeftLogical %ulong %tw_{n}_f64 %c64_32"),
                format!("%tw_{n}_s = OpShiftRightArithmetic %ulong %tw_{n}_fsh {c16}"),
                format!("%tw_{n}_gt = OpUGreaterThan %bool %tw_b{e} %tw_b{f}"),
                // A saturated end (0xffffffff: the band reaches 2^48) is page 2^32.
                format!("%tw_{n}_e64 = OpUConvert %ulong %tw_b{e}"),
                format!("%tw_{n}_sat = OpIEqual %bool %tw_b{e} {}", g.cu(u32::MAX)),
                format!("%tw_{n}_e = OpSelect %ulong %tw_{n}_sat {lim} %tw_{n}_e64"),
                format!("%tw_{n}_d64 = OpISub %ulong %tw_{n}_e %tw_{n}_f64"),
                format!("%tw_{n}_dsh = OpShiftLeftLogical %ulong %tw_{n}_d64 {c16}"),
                format!("%tw_{n}_n = OpSelect %ulong %tw_{n}_gt %tw_{n}_dsh {z64}"),
            ]);
        }
        out.extend([
            format!("%tw_lo_pub = OpINotEqual %bool %tw_b3 {c0}"),
            format!("%tw_hi_pub = OpINotEqual %bool %tw_b5 {c0}"),
            "%tw_bands = OpLogicalOr %bool %tw_lo_pub %tw_hi_pub".into(),
            "%tw_span_b = OpSelect %ulong %tw_bands %tw_all %tw_span_a".into(),
        ]);
    } else {
        for n in ["lo_s", "lo_n", "hi_s", "hi_n"] {
            out.push(format!("%tw_{n} = OpCopyObject %ulong {z64}"));
        }
        out.push("%tw_span_b = OpCopyObject %ulong %tw_span_a".into());
    }
    if no_arena_clamp() {
        out.push(format!("%tw_span = OpCopyObject %ulong {z64}"));
    } else {
        out.push(format!("%tw_span = OpSelect %ulong %tw_none {z64} %tw_span_b"));
    }
    // PL6 page map (`Gen::page_map`; runtime PROJECTL6_VA_PAGE_MAP): six u32 at heap + PAGE_MAP_HEADER (0xFFB0):
    //   0xFFB0 / 0xFFB4  the map's device address, lo / hi (0: no map, every band page counts as backed)
    //   0xFFB8 / 0xFFBC  the low band's map: first page, page count (pages of VA mod 2^48 >> 16)
    //   0xFFC0 / 0xFFC4  the high band's map: first page, page count
    // The map is one bit per page (bit p & 31 of word p >> 5, little-endian u32), the low band's words first, the
    // high band's from word (low count + 31) >> 5. A page outside a band's map counts as backed (the band rule).
    // host_addr clamps a band VA past the arena whose bit is clear like a VA outside the bands.
    if g.page_map {
        out.extend([
            format!("%tw_moff = OpUConvert %ulong {}", g.cu(PAGE_MAP_HEADER)),
            "%tw_maddr = OpIAdd %ulong %heap_base %tw_moff".into(),
            "%tw_mp = OpConvertUToPtr %_ptr_PSB_arr %tw_maddr".into(),
        ]);
        for k in 0..6 {
            out.push(format!("%tw_mp{k} = OpAccessChain %_ptr_PSB_uint %tw_mp {}", g.cu(k)));
            out.push(format!("%tw_m{k} = OpLoad %uint %tw_mp{k} Aligned 4"));
        }
        let (c31, c5) = (g.cu(31), g.cu(5));
        out.extend([
            "%tw_map_lo = OpUConvert %ulong %tw_m0".into(),
            "%tw_map_hi = OpUConvert %ulong %tw_m1".into(),
            "%tw_map_sh = OpShiftLeftLogical %ulong %tw_map_hi %c64_32".into(),
            "%tw_map = OpBitwiseOr %ulong %tw_map_sh %tw_map_lo".into(),
            format!("%tw_map_on = OpINotEqual %bool %tw_map {z64}"),
            format!("%tw_lo_cnt = OpSelect %uint %tw_map_on %tw_m3 {c0}"),
            format!("%tw_hi_cnt = OpSelect %uint %tw_map_on %tw_m5 {c0}"),
            format!("%tw_hw0 = OpIAdd %uint %tw_m3 {c31}"),
            format!("%tw_hi_woff = OpShiftRightLogical %uint %tw_hw0 {c5}"),
        ]);
    }
    out
}

/// The page map words below the write sink (0xFFB0..0xFFC7), see `title_window_entry`.
pub(crate) const PAGE_MAP_HEADER: u32 = VA_BAND_HEADER - 24;

/// The witness ring's device address (u64, 0xFFA8 lo / 0xFFAC hi; 0 = none), see `gen::memory::witness_call`.
pub(crate) const WITNESS_HEADER: u32 = PAGE_MAP_HEADER - 8;

/// The page map (`Gen::page_map`): on unless RC_NO_VA_PAGE_MAP=1, RC_NO_VA_BANDS=1 or RC_NO_ARENA_CLAMP=1 (the
/// map refines the band test; without bands or a clamp it has nothing to refine).
pub fn page_map_on() -> bool {
    pl6_env::var_os("RC_NO_VA_PAGE_MAP").is_none() && !no_va_bands() && !no_arena_clamp()
}

/// The witness (`Gen::witness`): on unless RC_NO_WITNESS=1 or RC_NO_ARENA_CLAMP=1 (nothing is clamped then).
pub fn witness_on() -> bool {
    pl6_env::var_os("RC_NO_WITNESS").is_none() && !no_arena_clamp()
}

/// The reserved words below the window header that host_addr reads: the write sink (0xFFC8) and the VA bands
/// (0xFFD0..0xFFDF), see `title_window_entry`.
pub(crate) const VA_BAND_HEADER: u32 = TITLE_WINDOW_HEADER - 24;

/// RC_NO_VA_BANDS=1: the band words are not read; host_addr clamps by the dword-7 marker only (7171c627d).
pub(crate) fn no_va_bands() -> bool {
    pl6_env::var_os("RC_NO_VA_BANDS").is_some()
}

/// RC_NO_ARENA_CLAMP=1: host_addr never sends a VA to the scratch page (`%tw_span` 0), heap_base + VA as before
/// 0f9423a3a.
pub(crate) fn no_arena_clamp() -> bool {
    pl6_env::var_os("RC_NO_ARENA_CLAMP").is_some()
}

/// Defines the `%uint` constants requested after the constant dump, right after the last written one
/// (`insert_late_constants`).
pub(crate) fn insert_late_constants(g: &Gen, out: &mut Vec<String>, written: &[u32]) {
    let mut late: Vec<u32> = g
        .consts
        .keys()
        .copied()
        .filter(|v| !written.contains(v))
        .collect();
    // `compact`: the typed float constants follow the %uint ones.
    let floats = g.float_constant_lines();
    if late.is_empty() && floats.is_empty() {
        return;
    }
    late.sort_unstable();
    let last = *written.iter().max().expect("written constants");
    let line = format!("{} = OpConstant %uint {last}", g.consts[&last]);
    let at = out.iter().position(|l| *l == line).expect("last constant") + 1;
    let mut lines: Vec<String> = late
        .iter()
        .map(|v| format!("{} = OpConstant %uint {v}", g.consts[v]))
        .collect();
    lines.extend(floats);
    out.splice(at..at, lines);
}

/// Assembles the module text of a straight-line program (`assemble`).
pub fn assemble(g: &mut Gen) -> Result<String, Unsupported> {
    let cs = g.stage == "cs";
    let ps = g.stage == "ps";
    if !cs && !ps {
        return Err(Unsupported(format!("rust: assemble stage {}", g.stage)));
    }
    if g.x.on {
        crate::emulate::prelude(g)?;
    }
    if g.ll.on {
        crate::w64_lane_local::finish(g)?;
    }
    if cs && g.bar_rounds {
        let [sx, sy, _] = g.cs.clone().expect("compute dispatch state").size;
        for v in [0, 1, 2, 3, 0x108, sx, sx * sy] {
            g.cu(v);
        }
    }
    let model = if ps { "Fragment" } else { "GLCompute" };
    let mut iface: Vec<String> = g.exp.outputs.keys().cloned().collect();
    iface.extend(g.ps.inputs.keys().cloned());
    if cs {
        iface.extend(s(&["%wg_id", "%local_id"]));
    }
    if g.uses_lds {
        iface.push("%lds".into());
    }
    if g.x.on || g.bar_rounds && !g.bar_counts_in_lds(None) {
        iface.push("%x_buf".into());
    }
    let st_or_fetch = !g.uses_store_views.is_empty() || !g.uses_int_fetch.is_empty();
    if st_or_fetch {
        iface.extend(s(&["%fmt_uint_mask", "%fmt_sint_mask"]));
    }
    if g.uses_d16_image {
        iface.extend(s(&["%fmt_norm_mask", "%fmt_f32_mask"]));
    }
    let st_types = st_or_fetch || g.uses_d16_image;
    if g.uses_fmt_size {
        iface.push("%fmt_size_tab".into());
    }
    iface.extend(g.addr_runs_iface());
    iface.extend(g.value_capture_iface());
    for d in &g.uses_store_views {
        for c in 0..3 {
            iface.push(format!("%stv{c}_{d}"));
        }
    }
    for d in &g.uses_int_fetch {
        for c in [1, 2] {
            iface.push(format!("%itx{c}_{d}"));
        }
    }
    let (psb, tex) = (g.uses_psb, g.uses_tex);
    if tex {
        iface.extend(s(&["%images", "%samplers", "%desc_map"]));
        if g.uses_tex_array {
            iface.push("%images_arr".into());
        }
        if g.uses_storage {
            iface.push("%simages".into());
        }
        if g.uses_tex_1d {
            iface.push("%images_1d".into());
        }
        if g.uses_tex_3d {
            iface.push("%images_3d".into());
        }
        if g.uses_storage3d {
            iface.push("%simages3d".into());
        }
    }
    let sg = g.uses_subgroup;
    if sg {
        iface.push("%sg_lane".into());
    }
    if g.exp.writes_depth {
        iface.push("%out_depth".into());
    }
    iface.push("%user_data".into());
    let bary = g.ps.frag_inputs.values().any(FragInput::is_bary) || !g.ps.per_vertex.is_empty();
    if !g.ps.frag_inputs.is_empty() || bary || g.value_capture.is_some() {
        iface.push("%frag_coord".into());
        if g.ps.frag_inputs.values().any(|c| *c == FragInput::Front) {
            iface.push("%front_facing".into());
        }
        if bary {
            iface.push("%bary".into());
        }
    }
    for i in 0..USER_SGPRS {
        g.cu(i);
    }
    let mut caps = vec!["Shader".to_string()];
    if psb {
        caps.extend(s(&["Int64", "PhysicalStorageBufferAddresses"]));
    }
    if tex {
        caps.push("RuntimeDescriptorArray".into());
    }
    if sg {
        caps.extend(s(&["GroupNonUniform", "GroupNonUniformShuffle"]));
    }
    if g.uses_query {
        caps.push("ImageQuery".into());
    }
    if g.uses_tex_1d {
        caps.push("Sampled1D".into());
    }
    if g.uses_minlod {
        caps.push("MinLod".into());
    }
    if g.uses_img_offset {
        caps.push("ImageGatherExtended".into());
    }
    if bary {
        caps.push("FragmentBarycentricKHR".into());
    }
    if g.uses_vote {
        for c in ["GroupNonUniform", "GroupNonUniformVote"] {
            if !caps.iter().any(|x| x == c) {
                caps.push(c.into());
            }
        }
    }
    if g.uses_ballot || g.uses_bcast_first {
        for c in ["GroupNonUniform", "GroupNonUniformBallot"] {
            if !caps.iter().any(|x| x == c) {
                caps.push(c.into());
            }
        }
    }
    if g.uses_wave_bits {
        for c in ["GroupNonUniform", "GroupNonUniformArithmetic"] {
            if !caps.iter().any(|x| x == c) {
                caps.push(c.into());
            }
        }
    }
    if g.ps.uses_quad {
        for c in ["GroupNonUniform", "GroupNonUniformQuad"] {
            if !caps.iter().any(|x| x == c) {
                caps.push(c.into());
            }
        }
    }
    if g.uses_f64 {
        caps.push("Float64".into());
    }
    if g.uses_dynamic_sampled_index {
        caps.push("SampledImageArrayDynamicIndexing".into());
    }
    if g.uses_dynamic_storage_index {
        caps.push("StorageImageArrayDynamicIndexing".into());
    }
    if !g.uses_store_views.is_empty() {
        caps.push("StorageImageWriteWithoutFormat".into());
        if g.reads_store_views {
            caps.push("StorageImageReadWithoutFormat".into());
        }
        if g.uses_store_views.contains(&3) {
            caps.push("Image1D".into());
        }
    }
    caps.extend(s(&["SignedZeroInfNanPreserve", "DenormPreserve"]));
    let pops = g.uses_pops && ps;
    let mut exts = Vec::new();
    if psb {
        exts.push("SPV_KHR_physical_storage_buffer");
    }
    if tex {
        exts.push("SPV_EXT_descriptor_indexing");
    }
    if bary {
        exts.push("SPV_KHR_fragment_shader_barycentric");
    }
    if pops {
        caps.push("FragmentShaderPixelInterlockEXT".into());
        exts.push("SPV_EXT_fragment_shader_interlock");
    }
    let mut hdr: Vec<String> = caps.iter().map(|c| format!("OpCapability {c}")).collect();
    hdr.extend(exts.iter().map(|e| format!("OpExtension \"{e}\"")));
    hdr.push("%glsl = OpExtInstImport \"GLSL.std.450\"".into());
    hdr.push(format!(
        "OpMemoryModel {} GLSL450",
        if psb {
            "PhysicalStorageBuffer64"
        } else {
            "Logical"
        }
    ));
    hdr.push(format!(
        "OpEntryPoint {model} %main \"main\" {}",
        iface.join(" ")
    ));
    if let Some(cs_info) = &g.cs {
        let [sx, sy, sz] = cs_info.size;
        hdr.push(format!("OpExecutionMode %main LocalSize {sx} {sy} {sz}"));
    }
    if ps {
        hdr.push("OpExecutionMode %main OriginUpperLeft".into());
        if pops {
            hdr.push("OpExecutionMode %main PixelInterlockOrderedEXT".into());
        }
        if g.exp.writes_depth {
            hdr.push("OpExecutionMode %main DepthReplacing".into());
        }
    }
    hdr.push("OpExecutionMode %main SignedZeroInfNanPreserve 32".into());
    if g.uses_f64 {
        // SHADER-597: the same for doubles, only in modules that declare Float64.
        hdr.push("OpExecutionMode %main SignedZeroInfNanPreserve 64".into());
    }
    hdr.push("OpExecutionMode %main DenormPreserve 16".into());

    let mut dec = if cs {
        s(&[
            "OpDecorate %wg_id BuiltIn WorkgroupId",
            "OpDecorate %local_id BuiltIn LocalInvocationId",
        ])
    } else {
        Vec::new()
    };
    stage_ps::output_input_decorations(g, &mut dec);
    let n_sgprs = Gen::SGPRS + g.parked.len() as u32;
    let mut types = s(&[
        "%void = OpTypeVoid",
        "%fn = OpTypeFunction %void",
        "%bool = OpTypeBool",
        "%uint = OpTypeInt 32 0",
        "%int = OpTypeInt 32 1",
        "%float = OpTypeFloat 32",
        "%v4float = OpTypeVector %float 4",
        "%v2float = OpTypeVector %float 2",
        "%umul = OpTypeStruct %uint %uint",
        "%smul = OpTypeStruct %int %int",
        "%n256 = OpConstant %uint 256",
    ]);
    types.push(format!("%n_sgprs = OpConstant %uint {n_sgprs}"));
    types.extend(s(&[
        "%arr_v = OpTypeArray %uint %n256",
        "%arr_s = OpTypeArray %uint %n_sgprs",
        "%null_v = OpConstantNull %arr_v",
        "%null_s = OpConstantNull %arr_s",
        "%_ptr_Function_arr_v = OpTypePointer Function %arr_v",
        "%_ptr_Function_arr_s = OpTypePointer Function %arr_s",
        "%_ptr_Function_uint = OpTypePointer Function %uint",
        "%_ptr_Output_v4 = OpTypePointer Output %v4float",
        "%_ptr_Input_int = OpTypePointer Input %int",
        "%_ptr_Input_v4 = OpTypePointer Input %v4float",
        "%_ptr_Input_float = OpTypePointer Input %float",
        "%f0 = OpConstant %float 0",
        "%f1 = OpConstant %float 1",
        "%true = OpConstantTrue %bool",
        "%false = OpConstantFalse %bool",
        "%_ptr_Function_bool = OpTypePointer Function %bool",
    ]));
    if psb {
        types.extend(s(&[
            "%ulong = OpTypeInt 64 0",
            "%c64_32 = OpConstant %ulong 32",
            "%long = OpTypeInt 64 1",
            "%rt_uint = OpTypeRuntimeArray %uint",
            "%_ptr_PSB_arr = OpTypePointer PhysicalStorageBuffer %rt_uint",
            "%_ptr_PSB_uint = OpTypePointer PhysicalStorageBuffer %uint",
        ]));
        if g.uses_psb_ulong {
            types.push("%_ptr_PSB_ulong = OpTypePointer PhysicalStorageBuffer %ulong".into());
        }
        if g.addr_cache.used {
            types.push("%_ptr_Function_ulong = OpTypePointer Function %ulong".into());
        }
        dec.push("OpDecorate %rt_uint ArrayStride 4".into());
        let mut l: Vec<(&u64, &String)> = g.lconsts.iter().collect();
        l.sort();
        types.extend(
            l.iter()
                .map(|(v, n)| format!("{n} = OpConstant %ulong {v}")),
        );
    }
    if tex {
        types.extend(s(&[
            "%img2d = OpTypeImage %float 2D 0 0 0 1 Unknown",
            "%smp = OpTypeSampler",
            "%simg2d = OpTypeSampledImage %img2d",
            "%v2int = OpTypeVector %int 2",
            "%rt_img = OpTypeRuntimeArray %img2d",
            "%rt_smp = OpTypeRuntimeArray %smp",
            "%_ptr_UC_rt_img = OpTypePointer UniformConstant %rt_img",
            "%_ptr_UC_rt_smp = OpTypePointer UniformConstant %rt_smp",
            "%_ptr_UC_img = OpTypePointer UniformConstant %img2d",
            "%_ptr_UC_smp = OpTypePointer UniformConstant %smp",
            "%rt_map = OpTypeRuntimeArray %uint",
            "%DescMap = OpTypeStruct %rt_map",
            "%_ptr_SB_DescMap = OpTypePointer StorageBuffer %DescMap",
            "%_ptr_SB_uint = OpTypePointer StorageBuffer %uint",
        ]));
        dec.extend(s(&[
            "OpDecorate %images DescriptorSet 0",
            "OpDecorate %images Binding 0",
            "OpDecorate %samplers DescriptorSet 0",
            "OpDecorate %samplers Binding 1",
            "OpDecorate %desc_map DescriptorSet 0",
            "OpDecorate %desc_map Binding 2",
            "OpDecorate %DescMap Block",
            "OpMemberDecorate %DescMap 0 Offset 0",
            "OpDecorate %rt_map ArrayStride 4",
            "OpDecorate %desc_map NonWritable",
        ]));
        types.extend(s(&[
            "%v3float = OpTypeVector %float 3",
            "%v3int = OpTypeVector %int 3",
        ]));
        if g.uses_tex_array {
            types.extend(s(&[
                "%img2da = OpTypeImage %float 2D 0 1 0 1 Unknown",
                "%simg2da = OpTypeSampledImage %img2da",
                "%rt_imga = OpTypeRuntimeArray %img2da",
                "%_ptr_UC_rt_imga = OpTypePointer UniformConstant %rt_imga",
                "%_ptr_UC_imga = OpTypePointer UniformConstant %img2da",
            ]));
            dec.extend(s(&[
                "OpDecorate %images_arr DescriptorSet 0",
                "OpDecorate %images_arr Binding 3",
            ]));
        }
        if g.uses_storage3d {
            types.extend(s(&[
                "%simg3d_u = OpTypeImage %uint 3D 0 0 0 2 R32ui",
                "%rt_simg3 = OpTypeRuntimeArray %simg3d_u",
                "%_ptr_UC_rt_simg3 = OpTypePointer UniformConstant %rt_simg3",
                "%_ptr_UC_simg3 = OpTypePointer UniformConstant %simg3d_u",
            ]));
            if !g.uses_storage {
                types.push("%_ptr_Image_uint = OpTypePointer Image %uint".into());
            }
            dec.extend(s(&[
                "OpDecorate %simages3d DescriptorSet 0",
                "OpDecorate %simages3d Binding 7",
            ]));
        }
        if g.uses_tex_3d {
            types.extend(s(&[
                "%img3d = OpTypeImage %float 3D 0 0 0 1 Unknown",
                "%simg3d = OpTypeSampledImage %img3d",
                "%rt_img3 = OpTypeRuntimeArray %img3d",
                "%_ptr_UC_rt_img3 = OpTypePointer UniformConstant %rt_img3",
                "%_ptr_UC_img3 = OpTypePointer UniformConstant %img3d",
            ]));
            dec.extend(s(&[
                "OpDecorate %images_3d DescriptorSet 0",
                "OpDecorate %images_3d Binding 6",
            ]));
        }
        if g.uses_tex_1d {
            types.extend(s(&[
                "%img1d = OpTypeImage %float 1D 0 0 0 1 Unknown",
                "%simg1d = OpTypeSampledImage %img1d",
                "%rt_img1 = OpTypeRuntimeArray %img1d",
                "%_ptr_UC_rt_img1 = OpTypePointer UniformConstant %rt_img1",
                "%_ptr_UC_img1 = OpTypePointer UniformConstant %img1d",
            ]));
            dec.extend(s(&[
                "OpDecorate %images_1d DescriptorSet 0",
                "OpDecorate %images_1d Binding 5",
            ]));
        }
        if g.uses_storage {
            types.extend(s(&[
                "%simg2d_u = OpTypeImage %uint 2D 0 0 0 2 R32ui",
                "%rt_simg = OpTypeRuntimeArray %simg2d_u",
                "%_ptr_UC_rt_simg = OpTypePointer UniformConstant %rt_simg",
                "%_ptr_UC_simg = OpTypePointer UniformConstant %simg2d_u",
                "%_ptr_Image_uint = OpTypePointer Image %uint",
                "%v4uint = OpTypeVector %uint 4",
            ]));
            dec.extend(s(&[
                "OpDecorate %simages DescriptorSet 0",
                "OpDecorate %simages Binding 4",
            ]));
        }
    }
    if sg {
        types.push("%_ptr_Input_uint = OpTypePointer Input %uint".into());
        dec.push("OpDecorate %sg_lane BuiltIn SubgroupLocalInvocationId".into());
        if ps {
            dec.push("OpDecorate %sg_lane Flat".into());
        }
        g.consts.entry(3).or_insert_with(|| "%c3".into());
    }
    if g.uses_fmt_size {
        g.cu(128);
        for c in 0..128 {
            if let Some(f) = crate::gen::format::format(c) {
                g.cu(f.0);
            }
        }
    }
    let (umask, smask) = int_format_masks();
    if st_or_fetch {
        g.cu(16);
        for w in umask.iter().chain(smask) {
            g.cu(*w);
        }
    }
    g.consts.entry(0).or_insert_with(|| "%c0".into());
    let mut sorted: Vec<(u32, String)> = g.consts.iter().map(|(v, n)| (*v, n.clone())).collect();
    sorted.sort();
    types.extend(
        sorted
            .iter()
            .map(|(v, n)| format!("{n} = OpConstant %uint {v}")),
    );
    let written: Vec<u32> = sorted.iter().map(|(v, _)| *v).collect();
    if g.desc_fn.is_some() {
        types.push(format!(
            "%fn_desc_lookup = OpTypeFunction %uint {}",
            ["%uint"; 8].join(" ")
        ));
    }
    if !g.tbuffer_norm_fns.is_empty() || g.fmt_enc_fn.is_some() {
        types.push("%fn_tbuffer_norm = OpTypeFunction %uint %uint".into());
    }
    if g.fmt_fn.is_some() || g.fmt_enc_fn.is_some() {
        types.push("%v4uint_fmt = OpTypeVector %uint 4".into());
    }
    if g.fmt_fn.is_some() {
        types.push(format!(
            "%fn_fmt_decode = OpTypeFunction %v4uint_fmt {}",
            ["%uint"; 5].join(" ")
        ));
    }
    if g.fmt_enc_fn.is_some() {
        types.push(format!(
            "%fn_fmt_encode = OpTypeFunction %v4uint_fmt {}",
            ["%uint"; 29].join(" ")
        ));
    }
    types.extend(g.helper_type_lines());
    for (arity, fn_type) in &g.x.round_fn_types {
        types.push(format!(
            "{fn_type} = OpTypeFunction %uint {}",
            vec!["%uint"; *arity].join(" ")
        ));
    }
    // dedupe_types keeps the first uvec4 it meets, so with the typed-image types the ballot type follows them.
    if g.uses_ballot && !st_types {
        types.push("%v4uint_bal = OpTypeVector %uint 4".into());
    }
    if g.uses_bvh && !types.iter().any(|t| t.starts_with("%v3float = ")) {
        types.push("%v3float = OpTypeVector %float 3".into());
    }
    if !g.exp.partial_color_outputs.is_empty() {
        types.push("%initial_mrt = OpConstantNull %v4float".into());
    }
    let mut gvars: Vec<String> = g
        .exp
        .outputs
        .keys()
        .map(|n| {
            let init = if g.exp.partial_color_outputs.contains(n) {
                " %initial_mrt"
            } else {
                ""
            };
            format!("{n} = OpVariable %_ptr_Output_v4 Output{init}")
        })
        .collect();
    types.extend(s(&[
        "%n_ud = OpConstant %uint 32",
        "%arr_ud = OpTypeArray %uint %n_ud",
        "%UserData = OpTypeStruct %arr_ud %uint %uint %uint %uint",
        "%_ptr_PC_UserData = OpTypePointer PushConstant %UserData",
        "%_ptr_PC_uint = OpTypePointer PushConstant %uint",
    ]));
    dec.extend(s(&[
        "OpDecorate %arr_ud ArrayStride 4",
        "OpDecorate %UserData Block",
        "OpMemberDecorate %UserData 0 Offset 0",
    ]));
    for k in 0..4 {
        dec.push(format!(
            "OpMemberDecorate %UserData {} Offset {}",
            k + 1,
            4 * USER_SGPRS + 4 * k
        ));
    }
    gvars.push("%user_data = OpVariable %_ptr_PC_UserData PushConstant".into());
    if g.uses_fhalf {
        types.push("%fhalf_g = OpConstant %float 0.5".into());
    }
    if g.uses_f64 {
        types.push("%double = OpTypeFloat 64".into());
        types.push("%v2uint_d = OpTypeVector %uint 2".into());
    }
    if g.uses_ballot && !st_types {
        types.push("%v4uint_bal = OpTypeVector %uint 4".into());
    }
    g.addr_runs_globals(&mut types, &mut gvars);
    if g.uses_fmt_size {
        let sizes: Vec<String> = (0..128)
            .map(|c| g.cu(crate::gen::format::format(c).map_or(0, |f| f.0)))
            .collect();
        types.push(format!("%fmt_size_arr = OpTypeArray %uint {}", g.cu(128)));
        types.push("%_ptr_Private_fmt_size = OpTypePointer Private %fmt_size_arr".into());
        if !st_types {
            types.push("%_ptr_Private_uint = OpTypePointer Private %uint".into());
        }
        types.push(format!(
            "%fmt_size_init = OpConstantComposite %fmt_size_arr {}",
            sizes.join(" ")
        ));
        gvars.push(
            "%fmt_size_tab = OpVariable %_ptr_Private_fmt_size Private %fmt_size_init".into(),
        );
    }
    if st_types {
        types.extend(s(&[
            "%v4uint_st = OpTypeVector %uint 4",
            "%v4int_st = OpTypeVector %int 4",
        ]));
        if g.uses_ballot {
            types.push("%v4uint_bal = OpTypeVector %uint 4".into());
        }
        types.push(format!("%fmt_mask_arr = OpTypeArray %uint {}", g.cu(16)));
        types.extend(s(&[
            "%_ptr_Private_fmt = OpTypePointer Private %fmt_mask_arr",
            "%_ptr_Private_uint = OpTypePointer Private %uint",
        ]));
        let (nmask, fmask) = crate::gen::float_format_masks();
        let mut tables = vec![("uint", umask), ("sint", smask)];
        if g.uses_d16_image {
            tables.extend([("norm", nmask), ("f32", fmask)]);
        }
        for (nm, words) in tables {
            let ids: Vec<String> = words.iter().map(|w| g.cu(*w)).collect();
            types.push(format!(
                "%fmt_{nm}_init = OpConstantComposite %fmt_mask_arr {}",
                ids.join(" ")
            ));
            gvars.push(format!(
                "%fmt_{nm}_mask = OpVariable %_ptr_Private_fmt Private %fmt_{nm}_init"
            ));
        }
        for &di in &g.uses_int_fetch.clone() {
            let (_, sdim, arr, _) = store_dim_by_index(di);
            for (cls, st) in [(1, "%uint"), (2, "%int")] {
                types.push(format!(
                    "%itximg{cls}_{di} = OpTypeImage {st} {sdim} 0 {arr} 0 1 Unknown"
                ));
                types.push(format!(
                    "%rt_itx{cls}_{di} = OpTypeRuntimeArray %itximg{cls}_{di}"
                ));
                types.push(format!(
                    "%_ptr_UC_rt_itx{cls}_{di} = OpTypePointer UniformConstant %rt_itx{cls}_{di}"
                ));
                types.push(format!(
                    "%_ptr_UC_itx{cls}_{di} = OpTypePointer UniformConstant %itximg{cls}_{di}"
                ));
                if g.uses_int_sampler && di == 0 {
                    types.push(format!(
                        "%itxsamp{cls}_{di} = OpTypeSampledImage %itximg{cls}_{di}"
                    ));
                }
                dec.push(format!("OpDecorate %itx{cls}_{di} DescriptorSet 0"));
                dec.push(format!(
                    "OpDecorate %itx{cls}_{di} Binding {}",
                    sampled_binding(di)
                ));
                gvars.push(format!(
                    "%itx{cls}_{di} = OpVariable %_ptr_UC_rt_itx{cls}_{di} UniformConstant"
                ));
            }
        }
        for &di in &g.uses_store_views.clone() {
            let (_, sdim, arr, _) = store_dim_by_index(di);
            for (cls, st) in ["%float", "%uint", "%int"].iter().enumerate() {
                types.push(format!(
                    "%stimg{cls}_{di} = OpTypeImage {st} {sdim} 0 {arr} 0 2 Unknown"
                ));
                types.push(format!(
                    "%rt_stv{cls}_{di} = OpTypeRuntimeArray %stimg{cls}_{di}"
                ));
                types.push(format!(
                    "%_ptr_UC_rt_stv{cls}_{di} = OpTypePointer UniformConstant %rt_stv{cls}_{di}"
                ));
                types.push(format!(
                    "%_ptr_UC_stv{cls}_{di} = OpTypePointer UniformConstant %stimg{cls}_{di}"
                ));
                dec.push(format!("OpDecorate %stv{cls}_{di} DescriptorSet 0"));
                dec.push(format!(
                    "OpDecorate %stv{cls}_{di} Binding {}",
                    8 + 3 * di + cls as u32
                ));
                if g.coherent_images {
                    dec.push(format!("OpDecorate %stv{cls}_{di} Coherent"));
                }
                gvars.push(format!(
                    "%stv{cls}_{di} = OpVariable %_ptr_UC_rt_stv{cls}_{di} UniformConstant"
                ));
            }
        }
    }
    if g.x.on {
        let n = g.cu(g.x_sizes().3 + 1);
        types.push(format!("%x_arr = OpTypeArray %uint {n}"));
        types.extend(s(&[
            "%_ptr_WG_x_arr = OpTypePointer Workgroup %x_arr",
            "%_ptr_WG_uint_x = OpTypePointer Workgroup %uint",
        ]));
        gvars.push("%x_buf = OpVariable %_ptr_WG_x_arr Workgroup".into());
    } else if g.bar_rounds && !g.bar_counts_in_lds(None) {
        // Barrier rounds: one count of the invocations not done per round, 3 slots by round mod 3.
        let n3 = g.cu(3);
        types.push(format!("%x_arr = OpTypeArray %uint {n3}"));
        types.extend(s(&[
            "%_ptr_WG_x_arr = OpTypePointer Workgroup %x_arr",
            "%_ptr_WG_uint_x = OpTypePointer Workgroup %uint",
        ]));
        gvars.push("%x_buf = OpVariable %_ptr_WG_x_arr Workgroup".into());
    }
    if cs {
        types.extend(s(&[
            "%v3uint = OpTypeVector %uint 3",
            "%_ptr_Input_v3u = OpTypePointer Input %v3uint",
        ]));
        gvars.extend(s(&[
            "%wg_id = OpVariable %_ptr_Input_v3u Input",
            "%local_id = OpVariable %_ptr_Input_v3u Input",
        ]));
    }
    if g.uses_lds && cs {
        let n = g.cu(g.lds_dwords.max(1));
        types.push(format!("%lds_arr = OpTypeArray %uint {n}"));
        types.extend(s(&[
            "%_ptr_WG_lds = OpTypePointer Workgroup %lds_arr",
            "%_ptr_WG_uint = OpTypePointer Workgroup %uint",
        ]));
        gvars.push("%lds = OpVariable %_ptr_WG_lds Workgroup".into());
    }
    let xb = g.x_buf_bytes();
    // SHADER-309: the LDS counts at its RSRC2 allocation when that is larger than the array.
    let lds_b = if g.uses_lds {
        4 * g.lds_dwords.max(g.lds_declared).max(1)
    } else {
        0
    };
    if cs && lds_b + xb > MAX_SHARED_BYTES {
        let what = if g.x.on { "wave64 exchange" } else { "barrier rounds" };
        return Err(Unsupported(format!(
            "CS workgroup memory {} B (LDS {lds_b} B + {what} {xb} B) over maxComputeSharedMemorySize {MAX_SHARED_BYTES} B",
            lds_b + xb
        )));
    }
    stage_ps::frag_globals(g, bary, tex, &mut dec, &mut types, &mut gvars);
    crate::gen::lanes::w64_types(g, &mut types);
    if sg {
        gvars.push("%sg_lane = OpVariable %_ptr_Input_uint Input".into());
    }
    if tex {
        gvars.extend(s(&[
            "%images = OpVariable %_ptr_UC_rt_img UniformConstant",
            "%samplers = OpVariable %_ptr_UC_rt_smp UniformConstant",
            "%desc_map = OpVariable %_ptr_SB_DescMap StorageBuffer",
        ]));
        if g.uses_tex_array {
            gvars.push("%images_arr = OpVariable %_ptr_UC_rt_imga UniformConstant".into());
        }
        if g.uses_storage {
            gvars.push("%simages = OpVariable %_ptr_UC_rt_simg UniformConstant".into());
        }
        if g.uses_tex_1d {
            gvars.push("%images_1d = OpVariable %_ptr_UC_rt_img1 UniformConstant".into());
        }
        if g.uses_tex_3d {
            gvars.push("%images_3d = OpVariable %_ptr_UC_rt_img3 UniformConstant".into());
        }
        if g.uses_storage3d {
            gvars.push("%simages3d = OpVariable %_ptr_UC_rt_simg3 UniformConstant".into());
        }
    }
    let mut fn_ = s(&[
        "%main = OpFunction %void None %fn",
        "%entry = OpLabel",
        "%vgpr = OpVariable %_ptr_Function_arr_v Function %null_v",
        "%sgpr = OpVariable %_ptr_Function_arr_s Function %null_s",
        "%vcc = OpVariable %_ptr_Function_uint Function %c0",
        "%m0 = OpVariable %_ptr_Function_uint Function %c0",
        "%vcc_hi = OpVariable %_ptr_Function_uint Function %c0",
        "%scc = OpVariable %_ptr_Function_uint Function %c0",
    ]);
    if g.round_mode {
        fn_.push("%mode_r16 = OpVariable %_ptr_Function_uint Function %c0".into());
    }
    fn_.push("%active = OpVariable %_ptr_Function_bool Function %true".into());
    for (var, ptr) in &g.ps.eager_vars {
        fn_.push(format!("{var} = OpVariable {ptr} Function"));
    }
    crate::gen::lanes::w64_vars(g, &mut fn_);
    if g.exp.vm_latch {
        fn_.extend(s(&[
            "%vm_mask = OpVariable %_ptr_Function_bool Function %true",
            "%vm_set = OpVariable %_ptr_Function_bool Function %false",
        ]));
        for t in &g.exp.col_latched {
            fn_.push(format!(
                "%col_mask_{t} = OpVariable %_ptr_Function_bool Function %true"
            ));
            fn_.push(format!(
                "%col_set_{t} = OpVariable %_ptr_Function_bool Function %false"
            ));
        }
    }
    crate::emulate::fn_vars(g, &mut fn_);
    g.desc_memo_vars(&mut fn_);
    g.loop_probe_vars(&mut fn_);
    g.addr_cache_vars(&mut fn_);
    if g.bar_rounds && !g.x.on {
        fn_.push("%x_it = OpVariable %_ptr_Function_uint Function %c0".into());
        fn_.push("%x_bar = OpVariable %_ptr_Function_bool Function %false".into());
        if g.bar_counts_in_lds(None) {
            fn_.push("%xb_save = OpVariable %_ptr_Function_uint Function %c0".into());
        }
        for (var, ptr) in &g.x.spills {
            fn_.push(format!("{var} = OpVariable {ptr} Function"));
        }
    }
    if g.uses_heap {
        g.consts.entry(1).or_insert_with(|| "%c1".into());
        g.consts.entry(2).or_insert_with(|| "%c2".into());
        let (c1, c2) = (g.cu(1), g.cu(2));
        fn_.push(format!(
            "%ud_base_lo_p = OpAccessChain %_ptr_PC_uint %user_data {c1}"
        ));
        fn_.push(format!(
            "%ud_base_hi_p = OpAccessChain %_ptr_PC_uint %user_data {c2}"
        ));
        fn_.extend(s(&HEAP_BASE_ENTRY));
        fn_.extend(title_window_entry(g));
    }
    if g.uses_codebase {
        let (c3, c4) = (g.cu(3), g.cu(4));
        fn_.push(format!(
            "%ud_code_lo_p = OpAccessChain %_ptr_PC_uint %user_data {c3}"
        ));
        fn_.push(format!(
            "%ud_code_hi_p = OpAccessChain %_ptr_PC_uint %user_data {c4}"
        ));
    }
    for i in 0..USER_SGPRS {
        let c = g.cu(i);
        fn_.push(format!(
            "%ud{i}p = OpAccessChain %_ptr_PC_uint %user_data %c0 {c}"
        ));
        fn_.push(format!("%ud{i} = OpLoad %uint %ud{i}p"));
        fn_.push(format!(
            "%ud{i}s = OpAccessChain %_ptr_Function_uint %sgpr {c}"
        ));
        fn_.push(format!("OpStore %ud{i}s %ud{i}"));
    }
    if let Some(cs_info) = g.cs.clone() {
        fn_.extend(s(&[
            "%wgi = OpLoad %v3uint %wg_id",
            "%lci = OpLoad %v3uint %local_id",
        ]));
        for (k, c) in cs_info.tgid.iter().enumerate() {
            let r = cs_info.user + k as u32;
            fn_.push(format!("%wg{c} = OpCompositeExtract %uint %wgi {c}"));
            fn_.push(format!(
                "%wgp{c} = OpAccessChain %_ptr_Function_uint %sgpr {}",
                g.cu(r)
            ));
            fn_.push(format!("OpStore %wgp{c} %wg{c}"));
        }
        if cs_info.tg_size {
            // TG_SIZE (rust-only): wave count [5:0] | wave index in the group [11:6], as RADV unpacks it
            // (load_num_subgroups, load_subgroup_id). The wave index is the flattened local index / wave size.
            let r = cs_info.user + cs_info.tgid.len() as u32;
            let [sx, sy, sz] = cs_info.size;
            let wave = if g.wave64 { 64 } else { 32 };
            let waves = (sx * sy * sz).div_ceil(wave);
            let (csx, csxy, csh, c6, cw, cr) = (
                g.cu(sx),
                g.cu(sx * sy),
                g.cu(wave.trailing_zeros()),
                g.cu(6),
                g.cu(waves),
                g.cu(r),
            );
            fn_.extend([
                "%tg_x = OpCompositeExtract %uint %lci 0".to_string(),
                "%tg_y = OpCompositeExtract %uint %lci 1".to_string(),
                "%tg_z = OpCompositeExtract %uint %lci 2".to_string(),
                format!("%tg_t1 = OpIMul %uint %tg_y {csx}"),
                format!("%tg_t2 = OpIMul %uint %tg_z {csxy}"),
                "%tg_a = OpIAdd %uint %tg_x %tg_t1".to_string(),
                "%tg_li = OpIAdd %uint %tg_a %tg_t2".to_string(),
                format!("%tg_w = OpShiftRightLogical %uint %tg_li {csh}"),
                format!("%tg_ws = OpShiftLeftLogical %uint %tg_w {c6}"),
                format!("%tg_v = OpBitwiseOr %uint %tg_ws {cw}"),
                format!("%tgp = OpAccessChain %_ptr_Function_uint %sgpr {cr}"),
                "OpStore %tgp %tg_v".to_string(),
            ]);
        }
        for c in 0..=cs_info.tid {
            fn_.push(format!("%li{c} = OpCompositeExtract %uint %lci {c}"));
            fn_.push(format!(
                "%lip{c} = OpAccessChain %_ptr_Function_uint %vgpr {}",
                g.cu(c)
            ));
            fn_.push(format!("OpStore %lip{c} %li{c}"));
        }
    }
    stage_ps::frag_prologue(g, bary, &mut fn_);
    let ptrs: Vec<((File, u32), String)> =
        g.reg_ptrs.iter().map(|(k, p)| (*k, p.clone())).collect();
    for ((file, r), p) in ptrs {
        let arr = if file == File::Vgpr { "%vgpr" } else { "%sgpr" };
        fn_.push(format!(
            "{p} = OpAccessChain %_ptr_Function_uint {arr} {}",
            g.cu(r)
        ));
    }
    for (t, ptr) in &g.x.ptr_types {
        types.push(format!("{ptr} = OpTypePointer Function {t}"));
    }
    let mut helpers = g.desc_fn.clone().unwrap_or_default();
    helpers.extend(g.fmt_fn.clone().unwrap_or_default());
    helpers.extend(g.fmt_enc_fn.clone().unwrap_or_default());
    for (_, f) in &g.tbuffer_norm_fns {
        helpers.extend(f.iter().cloned());
    }
    for f in g.x.round_fns.values() {
        helpers.extend(f.iter().cloned());
    }
    helpers.extend(g.helper_lines());
    if g.x.on {
        let (vars, flow) = crate::emulate::place(g);
        insert_flow(g, &mut fn_, vars, flow);
    } else if !g.blocks.is_empty() {
        place_blocks(g, &mut fn_);
    }
    if pops {
        fn_.push("OpBeginInvocationInterlockEXT".into());
    }
    g.value_capture_globals(&mut types, &mut gvars);
    let mut out: Vec<String> = hdr;
    out.extend(dec);
    out.extend(types);
    out.extend(gvars);
    out.extend(helpers);
    out.extend(fn_);
    let end_lock = if pops {
        "         OpEndInvocationInterlockEXT\n"
    } else {
        ""
    };
    let tail = end_lock.to_string() + &stage_ps::kill_tail(g);
    insert_late_constants(g, &mut out, &written);
    let head: Vec<String> = out
        .iter()
        .map(|l| {
            if !l.starts_with('%') || !l.contains(" = ") {
                format!("         {l}")
            } else {
                l.clone()
            }
        })
        .collect();
    let text = format!("{}\n{}\n{tail}", head.join("\n"), g.body.join("\n"));
    Ok(no_contraction(&dedupe_types(&text)))
}

/// Places the translated blocks: as the structured tree (loops and guards on `%pc`) when the graph has one, as a
/// dispatch loop around a switch otherwise. `%pc` and `%done` go after the entry block's other variables.
pub(crate) fn place_blocks(g: &mut Gen, fn_: &mut Vec<String>) {
    let (tree, _) = capped_tree(&g.succ);
    let vars = vec![
        "%pc = OpVariable %_ptr_Function_uint Function %c0".to_string(),
        "%done = OpVariable %_ptr_Function_bool Function %false".to_string(),
    ];
    let mut flow = Vec::new();
    let mut body = Vec::new();
    let mut vars = vars;
    if g.bar_rounds {
        let mut lines = crate::gen::rounds::bar_scheduler(g);
        vars = lines.drain(..2).collect();
        flow = lines;
        let mut ids: Vec<u32> = (0..g.blocks.len() as u32).chain(g.x.segs.keys().copied()).collect();
        ids.sort_unstable();
        for i in ids {
            body.push(format!("%blk{i} = OpLabel"));
            let blines = if (i as usize) < g.blocks.len() { &g.blocks[i as usize] } else { &g.x.segs[&i] };
            body.extend(blines.iter().cloned());
            body.push("OpBranch %sw_merge".into());
        }
        body.extend(crate::gen::rounds::bar_scheduler_tail(g));
    } else if let Some(tree) = tree {
        place_structured(g, &tree, &mut body);
    } else {
        let n = g.blocks.len();
        let cases: Vec<String> = (0..n).map(|i| format!("{i} %blk{i}")).collect();
        flow.extend(
            [
                "OpBranch %loop_head",
                "%loop_head = OpLabel",
                "OpLoopMerge %loop_exit %loop_cont None",
                "OpBranch %dispatch",
                "%dispatch = OpLabel",
                "%pcv = OpLoad %uint %pc",
                "OpSelectionMerge %sw_merge None",
            ]
            .map(String::from),
        );
        flow.push(format!("OpSwitch %pcv %sw_default {}", cases.join(" ")));
        for (i, lines) in g.blocks.iter().enumerate() {
            body.push(format!("%blk{i} = OpLabel"));
            body.extend(lines.iter().cloned());
            body.push("OpBranch %sw_merge".into());
        }
        body.extend(
            [
                "%sw_default = OpLabel",
                "OpStore %done %true",
                "OpBranch %sw_merge",
                "%sw_merge = OpLabel",
                "OpBranch %loop_cont",
                "%loop_cont = OpLabel",
                "%dn = OpLoad %bool %done",
                "OpBranchConditional %dn %loop_exit %loop_head",
                "%loop_exit = OpLabel",
            ]
            .map(String::from),
        );
    }
    insert_flow(g, fn_, vars, flow.into_iter().chain(body).collect());
}

/// `%pc`/`%done` after the entry block's other variables, and the flow as the function body.
pub(crate) fn insert_flow(g: &mut Gen, fn_: &mut Vec<String>, vars: Vec<String>, flow: Vec<String>) {
    let last_var = fn_
        .iter()
        .rposition(|l| l.contains(" = OpVariable "))
        .expect("entry variables");
    fn_.splice(last_var + 1..last_var + 1, vars);
    g.body = flow
        .into_iter()
        .map(|l| {
            if l.starts_with('%') && l.contains(" = OpLabel") {
                l
            } else {
                format!("         {l}")
            }
        })
        .collect();
}

enum Step<'a> {
    Items(&'a [Item]),
    Item(&'a Item),
    GuardEnd(String),
    LoopEnd(usize, [String; 5]),
}

/// The structured tree as SPIR-V (`place_structured`).
fn place_structured(g: &mut Gen, items: &[Item], body: &mut Vec<String>) {
    place_structured_count(g, items, body, &mut 0);
}

/// [`place_structured`] with the label counter shared across calls (the emulated plan's steps).
pub(crate) fn place_structured_count(g: &mut Gen, items: &[Item], body: &mut Vec<String>, count: &mut u32) {
    let mut label = |prefix: &str| {
        *count += 1;
        format!("%{prefix}{count}")
    };
    let mut stack = vec![Step::Items(items)];
    while let Some(step) = stack.pop() {
        match step {
            Step::Items(items) => stack.extend(items.iter().rev().map(Step::Item)),
            Step::Item(Item::Block(b)) => {
                body.push(format!("OpBranch %blk{b}"));
                body.push(format!("%blk{b} = OpLabel"));
                body.extend(g.blocks[*b].iter().cloned());
            }
            Step::Item(Item::Guard(b, sub)) => {
                let (v, c, d, e) = (label("g_pc"), label("g_is"), label("g_do"), label("g_end"));
                let k = g.cu(*b as u32);
                body.extend([
                    format!("{v} = OpLoad %uint %pc"),
                    format!("{c} = OpIEqual %bool {v} {k}"),
                    format!("OpSelectionMerge {e} None"),
                    format!("OpBranchConditional {c} {d} {e}"),
                    format!("{d} = OpLabel"),
                ]);
                stack.push(Step::GuardEnd(e));
                stack.push(Step::Items(sub));
            }
            Step::Item(Item::Loop(b, sub)) => {
                let (head, top, cont, end) = (
                    label("l_head"),
                    label("l_body"),
                    label("l_cont"),
                    label("l_end"),
                );
                let (v, again) = (label("l_pc"), label("l_again"));
                body.extend([
                    format!("OpBranch {head}"),
                    format!("{head} = OpLabel"),
                    format!("OpLoopMerge {end} {cont} None"),
                    format!("OpBranch {top}"),
                    format!("{top} = OpLabel"),
                ]);
                stack.push(Step::LoopEnd(*b, [head, cont, end, v, again]));
                stack.push(Step::Items(sub));
            }
            Step::GuardEnd(e) => {
                body.push(format!("OpBranch {e}"));
                body.push(format!("{e} = OpLabel"));
            }
            Step::LoopEnd(b, [head, cont, end, v, again]) => {
                let k = g.cu(b as u32);
                body.extend([
                    format!("OpBranch {cont}"),
                    format!("{cont} = OpLabel"),
                    format!("{v} = OpLoad %uint %pc"),
                    format!("{again} = OpIEqual %bool {v} {k}"),
                    format!("OpBranchConditional {again} {head} {end}"),
                    format!("{end} = OpLabel"),
                ]);
            }
        }
    }
}
