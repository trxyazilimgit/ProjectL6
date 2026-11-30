//! The module around a vertex or mesh shader's body: the `vs` and `ms` paths of `assemble()` in
//! `tools/rdna2spirv.py` (without `--mesh-compute`, `--pc-tail-ubo`, `--f16-interp-fallback` or wave64
//! emulation, which are options off by default).
//!
//! Lines are written in the order Python writes them, from the same `Gen` flags, so the text is identical. The
//! parts shared with compute (resource types, format tables, user data) follow `assemble.rs`.
//!
//! * Vertex: `OpEntryPoint Vertex`, BuiltIn VertexIndex/InstanceIndex/BaseVertex/BaseInstance (DrawParameters),
//!   v0 = VertexIndex - BaseVertex and v3 = InstanceIndex - BaseInstance at entry, Output `%out_pos` /
//!   `%out_paramN` (Location N), ClipDistance/CullDistance arrays, Layer and ViewportIndex.
//! * Mesh: `OpEntryPoint MeshEXT` with LocalSize from PSV0, OutputVertices/OutputPrimitivesEXT and triangles;
//!   v5 and s3 seeded at entry; at the end a barrier, `OpSetMeshOutputsEXT` with the counts the ALLOC_REQ stored,
//!   then each thread writes the vertex and the primitive it exported.

use crate::gen::gs::{gs_in_var, gs_out_var};
use crate::assemble::{
    insert_late_constants, place_blocks, title_window_entry, HEAP_BASE_ENTRY, USER_SGPRS,
};
use crate::gen::{int_format_masks, sampled_binding, store_dim_by_index, File, Gen, Unsupported};
use crate::passes::{dedupe_types, no_contraction};

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| (*x).to_string()).collect()
}

fn add_caps(caps: &mut Vec<String>, more: &[&str]) {
    for c in more {
        if !caps.iter().any(|x| x == c) {
            caps.push((*c).to_string());
        }
    }
}

/// How many dwords below its SGPR a mesh shader's user data sits in the push block: 8 (`RC_MS_USER_SHIFT=0`: none).
///
/// On the console a mesh (NGG) wave has 8 system SGPRs first, so user-data dword i arrives in s(8 + i); a pixel or
/// vertex wave gets it in s(i). The title's data starts at user-data dword 8 in both: the pixel shader reads its root
/// arguments from s8, the mesh shader the same dwords from s16 (all 7498 libgfx mesh programs read s16..s24 and
/// nothing in s4..s15). Both stages read one push block, which holds the dwords at the pixel stage's positions, so
/// the mesh module reads its SGPR 16 + k from push dword 8 + k: the same root arguments, and the descriptor heap
/// bases that follow them (s23 / s24 in the mesh stage are s15 / s16 in the pixel stage), with no copy. The index
/// entry says so (`mesh_user_data_shift`); a runtime that copies dwords 8.. to 16.. for mesh draws must not, or it
/// overwrites the pixel stage's dwords 16 and up.
pub(crate) fn mesh_user_shift() -> u32 {
    match pl6_env::var("RC_MS_USER_SHIFT").ok().as_deref() {
        Some("0") => 0,
        _ => 8,
    }
}

/// `RC_MS_COUNTS=<heap offset>` (decimal or 0x hex; `1` means 0xFFC0): the harness variant of a mesh module that
/// records its declared counts (`ms_epilogue`). Off by default and never for the game: the dwords are the arena's.
fn ms_counts_at() -> Option<u32> {
    let v = pl6_env::var("RC_MS_COUNTS").ok()?;
    let v = v.trim();
    let n = if let Some(h) = v.strip_prefix("0x") { u32::from_str_radix(h, 16).ok()? } else { v.parse().ok()? };
    match n {
        0 => None,
        1 => Some(0xFFC0),
        n => Some(n & !3),
    }
}

/// The mesh epilogue: wait for the ALLOC_REQ write, declare the counts, write this thread's vertex and primitive.
fn ms_epilogue(
    g: &mut Gen,
    ms_blk: bool,
    clip_member: Option<u32>,
    cull_member: Option<u32>,
) -> String {
    let psv = g.vsms.ms.expect("mesh PSV0");
    let mut c = |v: u32| g.cu(v);
    let mut l: Vec<String> = vec![
        format!("OpControlBarrier %c2 %c2 {}", c(0x108)),
        "%msc = OpLoad %uint %ms_counts".into(),
        format!("%msv0 = OpBitwiseAnd %uint %msc {}", c(0xFFF)),
        format!("%msp1 = OpShiftRightLogical %uint %msc {}", c(12)),
        format!("%msp0 = OpBitwiseAnd %uint %msp1 {}", c(0xFFF)),
        format!("%msv = OpExtInst %uint %glsl UMin %msv0 {}", c(psv.maxv)),
        format!("%msp = OpExtInst %uint %glsl UMin %msp0 {}", c(psv.maxp)),
        "OpSetMeshOutputsEXT %msv %msp".into(),
        "%mli = OpLoad %uint %local_index".into(),
    ];
    if let Some(at) = ms_counts_at() {
        // RC_MS_COUNTS (an offline-harness variant, never for the game): invocation 0 of each group adds what it
        // declared to five dwords at heap_base + `at`: groups, vertices, primitives, the largest vertex count and
        // the largest primitive count (tools/meshreplay reads them back).
        // Only %uint constants here: the epilogue is written after the constants (insert_late_constants adds the
        // late %uint ones), so the 64-bit offsets are converted in the function.
        let (c1, c0, cat) = (g.cu(1), g.cu(0), g.cu(at));
        l.extend([
            format!("%mc_first = OpIEqual %bool %mli {c0}"),
            "OpSelectionMerge %ms_cnt_end None".into(),
            "OpBranchConditional %mc_first %ms_cnt_do %ms_cnt_end".into(),
            "%ms_cnt_do = OpLabel".into(),
            format!("%mc_at = OpUConvert %ulong {cat}"),
            "%mc_a0 = OpIAdd %ulong %heap_base %mc_at".into(),
        ]);
        for (k, op, val) in [
            (0u32, "OpAtomicIAdd", c1.clone()),
            (4, "OpAtomicIAdd", "%msv".to_string()),
            (8, "OpAtomicIAdd", "%msp".to_string()),
            (12, "OpAtomicUMax", "%msv".to_string()),
            (16, "OpAtomicUMax", "%msp".to_string()),
        ] {
            let ck = g.cu(k);
            l.extend([
                format!("%mc_k{k} = OpUConvert %ulong {ck}"),
                format!("%mc_a{k}x = OpIAdd %ulong %mc_a0 %mc_k{k}"),
                format!("%mc_p{k} = OpConvertUToPtr %_ptr_PSB_uint %mc_a{k}x"),
                format!("%mc_r{k} = {op} %uint %mc_p{k} {c1} {c0} {val}"),
            ]);
        }
        l.extend(["OpBranch %ms_cnt_end".into(), "%ms_cnt_end = OpLabel".into()]);
    }
    l.extend([
        "%mhv = OpLoad %bool %ms_has_vtx".into(),
        "%mvi = OpULessThan %bool %mli %msv".into(),
        "%mwv = OpLogicalAnd %bool %mhv %mvi".into(),
        "OpSelectionMerge %ms_vend None".into(),
        "OpBranchConditional %mwv %ms_vdo %ms_vend".into(),
        "%ms_vdo = OpLabel".into(),
        "%mpv = OpLoad %v4float %ms_pos".into(),
        if ms_blk {
            "%mpp = OpAccessChain %_ptr_Out_v4_ms %ms_out_vtx %mli %c0".into()
        } else {
            "%mpp = OpAccessChain %_ptr_Out_v4_ms %ms_out_pos %mli".into()
        },
        "OpStore %mpp %mpv".into(),
    ]);
    // Clip and cull distances one float at a time (SPIRV-Cross turns a whole-array store into a C array
    // assignment that Metal rejects; SHADER-155).
    if g.vsms.uses_clip {
        let m = clip_member.expect("clip member");
        for i in 0..g.vsms.clip_count {
            let (ci, cm) = (g.cu(i), g.cu(m));
            l.extend([
                format!("%mcs{i} = OpAccessChain %_ptr_Function_float %ms_clip {ci}"),
                format!("%mcv{i} = OpLoad %float %mcs{i}"),
                format!("%mcvp{i} = OpAccessChain %_ptr_Out_float_ms %ms_out_vtx %mli {cm} {ci}"),
                format!("OpStore %mcvp{i} %mcv{i}"),
            ]);
        }
    }
    if g.vsms.uses_cull {
        let m = cull_member.expect("cull member");
        for i in 0..g.vsms.cull_count {
            let (ci, cm) = (g.cu(i), g.cu(m));
            l.extend([
                format!("%mks{i} = OpAccessChain %_ptr_Function_float %ms_cull_dist {ci}"),
                format!("%mkv{i} = OpLoad %float %mks{i}"),
                format!("%mkvp{i} = OpAccessChain %_ptr_Out_float_ms %ms_out_vtx %mli {cm} {ci}"),
                format!("OpStore %mkvp{i} %mkv{i}"),
            ]);
        }
    }
    for n in g.vsms.ms_params.clone() {
        l.extend([
            format!("%mq{n} = OpLoad %v4float %ms_param{n}"),
            format!("%mqp{n} = OpAccessChain %_ptr_Out_v4_ms %ms_out_param{n} %mli"),
            format!("OpStore %mqp{n} %mq{n}"),
        ]);
    }
    let mut c = |v: u32| g.cu(v);
    l.extend([
        "OpBranch %ms_vend".into(),
        "%ms_vend = OpLabel".into(),
        "%mhp = OpLoad %bool %ms_has_prim".into(),
        "%mpi = OpULessThan %bool %mli %msp".into(),
        // Every primitive slot below the declared count is written: one that no lane exported is culled (index
        // word 0x80000000: indices 0, the null bit), never left undefined (an unwritten slot can rasterize any
        // triangle); and no index points past the declared vertices (undefined in Vulkan).
        "OpSelectionMerge %ms_pend None".into(),
        "OpBranchConditional %mpi %ms_pdo %ms_pend".into(),
        "%ms_pdo = OpLabel".into(),
        "%mpr0 = OpLoad %uint %ms_prim".into(),
        format!("%mpr = OpSelect %uint %mhp %mpr0 {}", c(0x8000_0000)),
        format!("%mvl = OpISub %uint %msv {}", c(1)),
        format!("%mi0r = OpBitwiseAnd %uint %mpr {}", c(0x1FF)),
        format!("%mr1 = OpShiftRightLogical %uint %mpr {}", c(10)),
        format!("%mi1r = OpBitwiseAnd %uint %mr1 {}", c(0x1FF)),
        format!("%mr2 = OpShiftRightLogical %uint %mpr {}", c(20)),
        format!("%mi2r = OpBitwiseAnd %uint %mr2 {}", c(0x1FF)),
        "%mi0 = OpExtInst %uint %glsl UMin %mi0r %mvl".into(),
        "%mi1 = OpExtInst %uint %glsl UMin %mi1r %mvl".into(),
        "%mi2 = OpExtInst %uint %glsl UMin %mi2r %mvl".into(),
        "%mix = OpCompositeConstruct %v3uint %mi0 %mi1 %mi2".into(),
        "%mixp = OpAccessChain %_ptr_Out_v3u_ms %ms_prim_idx %mli".into(),
        "OpStore %mixp %mix".into(),
        format!("%mnb = OpShiftRightLogical %uint %mpr {}", c(31)),
        "%mnull = OpINotEqual %bool %mnb %c0".into(),
        format!(
            "%mcp = OpAccessChain %_ptr_Out_bool_ms %ms_cull %mli {}",
            c(0)
        ),
        // CullPrimitiveEXT gets a constant on each side of a branch (SHADER-575).
        "OpSelectionMerge %ms_cend None".into(),
        "OpBranchConditional %mnull %ms_cull1 %ms_cull0".into(),
        "%ms_cull1 = OpLabel".into(),
        "OpStore %mcp %true".into(),
        "OpBranch %ms_cend".into(),
        "%ms_cull0 = OpLabel".into(),
        "OpStore %mcp %false".into(),
        "OpBranch %ms_cend".into(),
        "%ms_cend = OpLabel".into(),
        "OpBranch %ms_pend".into(),
        "%ms_pend = OpLabel".into(),
    ]);
    l.iter()
        .map(|x| {
            if x.contains(" = OpLabel") {
                format!("{x}\n")
            } else {
                format!("         {x}\n")
            }
        })
        .collect()
}

/// PL6 (Y2) RC_MS_LL_LOCAL32=1: a lane-local mesh module as a 32-wide workgroup. Each invocation runs the program
/// for console lanes k*32 + LocalInvocationIndex, k = 0..threads/32, one after the other (a loop around the
/// program; the Function variables start again from their initialisers). Valid because a lane-local module only
/// passes data from lower to higher console lanes (lane 0 of a wave, wave 0's ALLOC_REQ) through workgroup memory,
/// and every barrier inside an iteration is reached by the 32 invocations together. OpSetMeshOutputsEXT runs once,
/// after iteration 0 (wave 0's ALLOC_REQ is in it); each iteration then writes its own vertex and primitive.
fn ms_local32(g: &mut Gen, out: &mut Vec<String>, end_lock: &str) -> Result<String, String> {
    let psv = g.vsms.ms.ok_or("no PSV0")?;
    let threads: u32 = psv.size.iter().product();
    if threads <= 32 || threads % 32 != 0 {
        return Err(format!("{threads} threads"));
    }
    if g.body.iter().any(|l| l.contains("OpReturn") || l.contains("OpKill") || l.contains("OpTerminateInvocation")) {
        return Err("the program returns early".into());
    }
    let iters = threads / 32;
    let (c0, c1, c32, cn) = (g.cu(0), g.cu(1), g.cu(32), g.cu(iters));
    // LocalSize
    let ls = out
        .iter()
        .position(|l| l.trim_start().starts_with("OpExecutionMode %main LocalSize"))
        .ok_or("no LocalSize")?;
    out[ls] = "OpExecutionMode %main LocalSize 32 1 1".into();
    // Function variables: the entry block's OpVariable run.
    let main = out.iter().position(|l| l.starts_with("%main = OpFunction")).ok_or("no main")?;
    let last_var = out
        .iter()
        .enumerate()
        .skip(main)
        .filter(|(_, l)| l.contains(" = OpVariable "))
        .map(|(i, _)| i)
        .last()
        .ok_or("no variables")?;
    let mut inits = Vec::new();
    for l in &out[main..=last_var] {
        let w: Vec<&str> = l.split_whitespace().collect();
        // %X = OpVariable %P Function %init
        if w.len() == 6 && w[2] == "OpVariable" && w[4] == "Function" {
            inits.push(format!("OpStore {} {}", w[0], w[5]));
        }
    }
    let rd = |l: &str| l.replace("OpLoad %uint %local_index", "OpLoad %uint %ll_lidx");
    for l in out.iter_mut().skip(last_var + 1) {
        *l = rd(l);
    }
    for l in g.body.iter_mut() {
        *l = rd(l);
    }
    let mut head = vec![
        "%ll_lidx = OpVariable %_ptr_Function_uint Function %c0".to_string(),
        "%ll_k = OpVariable %_ptr_Function_uint Function %c0".into(),
        "%ll_msv = OpVariable %_ptr_Function_uint Function %c0".into(),
        "%ll_msp = OpVariable %_ptr_Function_uint Function %c0".into(),
        "OpBranch %llA_head".into(),
        "%llA_head = OpLabel".into(),
        "OpLoopMerge %llA_exit %llA_cont None".into(),
        "OpBranch %llA_body".into(),
        "%llA_body = OpLabel".into(),
        "%ll_k0 = OpLoad %uint %ll_k".into(),
        "%ll_li0 = OpLoad %uint %local_index".into(),
        format!("%ll_kk = OpIMul %uint %ll_k0 {c32}"),
        "%ll_li = OpIAdd %uint %ll_kk %ll_li0".into(),
        "OpStore %ll_lidx %ll_li".into(),
    ];
    head.extend(inits);
    out.splice(last_var + 1..last_var + 1, head);
    // The epilogue: declaring part (up to OpSetMeshOutputsEXT) once, the writing part every iteration.
    let lines: Vec<&str> = end_lock.lines().collect();
    let set = lines.iter().position(|l| l.contains("OpSetMeshOutputsEXT")).ok_or("no OpSetMeshOutputsEXT")?;
    let mli = lines.iter().position(|l| l.contains("%mli = OpLoad %uint %local_index")).ok_or("no %mli")?;
    if mli != set + 1 {
        return Err("epilogue layout".into());
    }
    let ren = |l: &str| {
        l.split(' ')
            .map(|t| match t {
                "%msv" => "%llmsv",
                "%msp" => "%llmsp",
                t => t,
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    let ind = |l: &str| if l.trim_start().starts_with('%') && l.contains(" = OpLabel") { l.trim().to_string() } else { format!("         {}", l.trim()) };
    let mut t: Vec<String> = vec![
        format!("%ll_first = OpIEqual %bool %ll_k0 {c0}"),
        "OpSelectionMerge %ll_p1_end None".into(),
        "OpBranchConditional %ll_first %ll_p1 %ll_p1_end".into(),
        "%ll_p1 = OpLabel".into(),
    ];
    t.extend(lines[..=set].iter().map(|l| l.trim().to_string()));
    t.extend([
        "OpStore %ll_msv %msv".into(),
        "OpStore %ll_msp %msp".into(),
        "OpBranch %ll_p1_end".into(),
        "%ll_p1_end = OpLabel".into(),
        "%llmsv = OpLoad %uint %ll_msv".into(),
        "%llmsp = OpLoad %uint %ll_msp".into(),
        "%mli = OpLoad %uint %ll_lidx".into(),
    ]);
    t.extend(lines[mli + 1..].iter().map(|l| ren(l.trim())));
    t.extend([
        "OpBranch %llA_cont".into(),
        "%llA_cont = OpLabel".into(),
        format!("%ll_k1 = OpIAdd %uint %ll_k0 {c1}"),
        "OpStore %ll_k %ll_k1".into(),
        format!("%ll_more = OpULessThan %bool %ll_k1 {cn}"),
        "OpBranchConditional %ll_more %llA_head %llA_exit".into(),
        "%llA_exit = OpLabel".into(),
        "OpReturn".into(),
        "OpFunctionEnd".into(),
    ]);
    g.ll.assume.push(format!("local32-x{iters}"));
    Ok(t.iter().map(|l| format!("{}\n", ind(l))).collect())
}

/// Assembles the module text of a vertex or mesh shader (`assemble` for `vs` / `ms`).
pub fn assemble(g: &mut Gen) -> Result<String, Unsupported> {
    let vs = g.stage == "vs";
    let ms = g.stage == "ms";
    let gsx = g.stage == "gs";
    let gs = g.vsms.gs.clone().unwrap_or_default();
    if !vs && !ms && !gsx {
        return Err(Unsupported(format!(
            "rust: assemble_vsms stage {}",
            g.stage
        )));
    }
    if g.x.on {
        crate::emulate::prelude(g)?;
    }
    let model = if vs {
        "Vertex"
    } else if ms {
        "MeshEXT"
    } else {
        "Geometry"
    };
    let (uses_clip, uses_cull) = (g.vsms.uses_clip, g.vsms.uses_cull);
    let ms_blk = ms && (uses_clip || uses_cull);
    let ms_params: Vec<u32> = g.vsms.ms_params.iter().copied().collect();
    let outputs: Vec<(String, String)> = g
        .vsms
        .outputs
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let st_or_fetch = !g.uses_store_views.is_empty() || !g.uses_int_fetch.is_empty();

    let mut iface: Vec<String> = outputs.iter().map(|(k, _)| k.clone()).collect();
    if vs {
        iface.extend(s(&[
            "%vertex_index",
            "%instance_index",
            "%base_vertex",
            "%base_instance",
        ]));
    }
    if g.uses_lds {
        iface.push("%lds".into());
    }
    if ms {
        iface.extend(s(&["%wg_id", "%num_wg", "%local_index", "%ms_counts"]));
        iface.push(if ms_blk { "%ms_out_vtx" } else { "%ms_out_pos" }.into());
        iface.extend(s(&["%ms_prim_idx", "%ms_cull"]));
        iface.extend(ms_params.iter().map(|n| format!("%ms_out_param{n}")));
    }
    if g.x.on {
        iface.push("%x_buf".into());
    }
    if !g.ll.xch.is_empty() {
        iface.push("%ll_xch".into());
    }
    if gsx {
        iface.extend(gs.ins.iter().map(|&(r, sv)| gs_in_var(r, sv)));
        iface.extend(gs.outs.iter().map(|&(r, sv)| gs_out_var(r, sv)));
    }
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
    let (psb, tex, sg) = (g.uses_psb, g.uses_tex, g.uses_subgroup);
    if tex {
        iface.extend(s(&["%images", "%samplers", "%desc_map"]));
        if g.uses_tex_array {
            iface.push("%images_arr".into());
        }
        if g.uses_tex_1d {
            iface.push("%images_1d".into());
        }
        if g.uses_tex_3d {
            iface.push("%images_3d".into());
        }
    }
    if sg {
        iface.push("%sg_lane".into());
    }
    if vs {
        if uses_clip {
            iface.push("%out_clip".into());
        }
        if uses_cull {
            iface.push("%out_cull".into());
        }
        if g.vsms.uses_layer {
            iface.push("%out_layer".into());
        }
        if g.vsms.uses_viewport {
            iface.push("%out_viewport".into());
        }
    }
    let vertex_inputs = g.vsms.vertex_inputs.clone();
    iface.extend(vertex_inputs.iter().map(|(r, _)| format!("%vin{r}")));
    iface.push("%user_data".into());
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
    if g.uses_tex_1d {
        caps.push("Sampled1D".into());
    }
    if g.uses_vote {
        add_caps(&mut caps, &["GroupNonUniform", "GroupNonUniformVote"]);
    }
    if g.uses_ballot || g.uses_bcast_first {
        add_caps(&mut caps, &["GroupNonUniform", "GroupNonUniformBallot"]);
    }
    if g.uses_wave_bits {
        add_caps(&mut caps, &["GroupNonUniform", "GroupNonUniformArithmetic"]);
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
    if vs {
        caps.push("DrawParameters".into());
    }
    if gsx {
        caps.push("Geometry".into());
    }
    if ms {
        caps.push("MeshShadingEXT".into());
    }
    if uses_clip {
        caps.push("ClipDistance".into());
    }
    if uses_cull {
        caps.push("CullDistance".into());
    }
    if g.vsms.uses_layer {
        caps.push("ShaderLayer".into());
    }
    if g.vsms.uses_viewport {
        caps.push("ShaderViewportIndex".into());
    }
    caps.extend(s(&["SignedZeroInfNanPreserve", "DenormPreserve"]));
    let mut exts = Vec::new();
    if psb {
        exts.push("SPV_KHR_physical_storage_buffer");
    }
    if tex {
        exts.push("SPV_EXT_descriptor_indexing");
    }
    if ms {
        exts.push("SPV_EXT_mesh_shader");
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
    if gsx {
        hdr.extend(s(&[
            "OpExecutionMode %main Triangles",
            "OpExecutionMode %main Invocations 1",
            "OpExecutionMode %main OutputTriangleStrip",
        ]));
        hdr.push(format!("OpExecutionMode %main OutputVertices {}", gs.maxv));
    }
    if ms {
        let psv = g.vsms.ms.expect("mesh PSV0");
        let [sx, sy, sz] = psv.size;
        hdr.push(format!("OpExecutionMode %main LocalSize {sx} {sy} {sz}"));
        hdr.push(format!("OpExecutionMode %main OutputVertices {}", psv.maxv));
        hdr.push(format!(
            "OpExecutionMode %main OutputPrimitivesEXT {}",
            psv.maxp
        ));
        hdr.push("OpExecutionMode %main OutputTrianglesEXT".into());
    }
    hdr.push("OpExecutionMode %main SignedZeroInfNanPreserve 32".into());
    if g.uses_f64 {
        // SHADER-597: the same for doubles, only in modules that declare Float64.
        hdr.push("OpExecutionMode %main SignedZeroInfNanPreserve 64".into());
    }
    hdr.push("OpExecutionMode %main DenormPreserve 16".into());

    let mut dec: Vec<String> = Vec::new();
    if vs {
        dec.extend(s(&[
            "OpDecorate %vertex_index BuiltIn VertexIndex",
            "OpDecorate %instance_index BuiltIn InstanceIndex",
            "OpDecorate %base_vertex BuiltIn BaseVertex",
            "OpDecorate %base_instance BuiltIn BaseInstance",
        ]));
    }
    if gsx {
        for &(r, sv) in &gs.ins {
            dec.push(if sv == 1 {
                "OpDecorate %gs_in_pos BuiltIn Position".to_string()
            } else {
                format!("OpDecorate %gs_in{r} Location {r}")
            });
        }
        for &(r, sv) in &gs.outs {
            dec.push(if sv == 1 {
                "OpDecorate %gs_out_pos BuiltIn Position".to_string()
            } else {
                format!("OpDecorate %gs_out{r} Location {r}")
            });
        }
    }
    let (mut clip_member, mut cull_member) = (None, None);
    if ms {
        dec.extend(s(&[
            "OpDecorate %wg_id BuiltIn WorkgroupId",
            "OpDecorate %num_wg BuiltIn NumWorkgroups",
            "OpDecorate %local_index BuiltIn LocalInvocationIndex",
        ]));
        if ms_blk {
            dec.extend(s(&[
                "OpDecorate %ms_vtx_blk Block",
                "OpMemberDecorate %ms_vtx_blk 0 BuiltIn Position",
            ]));
            let mut mi = 1;
            if uses_clip {
                dec.push(format!(
                    "OpMemberDecorate %ms_vtx_blk {mi} BuiltIn ClipDistance"
                ));
                clip_member = Some(mi);
                mi += 1;
            }
            if uses_cull {
                dec.push(format!(
                    "OpMemberDecorate %ms_vtx_blk {mi} BuiltIn CullDistance"
                ));
                cull_member = Some(mi);
            }
        } else {
            dec.push("OpDecorate %ms_out_pos BuiltIn Position".into());
        }
        dec.extend(s(&[
            "OpDecorate %ms_prim_idx BuiltIn PrimitiveTriangleIndicesEXT",
            "OpDecorate %ms_cull_blk Block",
            "OpMemberDecorate %ms_cull_blk 0 BuiltIn CullPrimitiveEXT",
            "OpMemberDecorate %ms_cull_blk 0 PerPrimitiveEXT",
        ]));
        dec.extend(
            ms_params
                .iter()
                .map(|n| format!("OpDecorate %ms_out_param{n} Location {n}")),
        );
    }
    if vs {
        if uses_clip {
            dec.push("OpDecorate %out_clip BuiltIn ClipDistance".into());
        }
        if uses_cull {
            dec.push("OpDecorate %out_cull BuiltIn CullDistance".into());
        }
        if g.vsms.uses_layer {
            dec.push("OpDecorate %out_layer BuiltIn Layer".into());
        }
        if g.vsms.uses_viewport {
            dec.push("OpDecorate %out_viewport BuiltIn ViewportIndex".into());
        }
    }
    for (name, tgt) in &outputs {
        if name == "%out_pos" {
            dec.push("OpDecorate %out_pos BuiltIn Position".into());
        } else {
            let loc: String = tgt.chars().filter(char::is_ascii_digit).collect();
            let loc: u64 = loc.parse().unwrap_or(0);
            dec.push(format!("OpDecorate {name} Location {loc}"));
        }
    }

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
    }
    if sg {
        types.push("%_ptr_Input_uint = OpTypePointer Input %uint".into());
        dec.push("OpDecorate %sg_lane BuiltIn SubgroupLocalInvocationId".into());
        g.consts.entry(3).or_insert_with(|| "%c3".into());
    }
    if vs {
        g.consts.entry(3).or_insert_with(|| "%c3".into());
    }
    if uses_clip {
        g.cu(g.vsms.clip_count);
    }
    if uses_cull {
        g.cu(g.vsms.cull_count);
    }
    if ms_blk {
        g.cu(0);
        if let Some(m) = clip_member {
            g.cu(m);
        }
        if let Some(m) = cull_member {
            g.cu(m);
        }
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
    if !g.ps.w64.upper.is_empty() {
        g.cu(64); // the wave64 graphics emulation's unlaunched-lane array length (`w64_types`)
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
    if !g.tbuffer_norm_fns.is_empty() {
        types.push("%fn_tbuffer_norm = OpTypeFunction %uint %uint".into());
    }
    if g.fmt_fn.is_some() {
        types.push("%v4uint_fmt = OpTypeVector %uint 4".into());
        types.push(format!(
            "%fn_fmt_decode = OpTypeFunction %v4uint_fmt {}",
            ["%uint"; 5].join(" ")
        ));
    }
    types.extend(g.helper_type_lines());
    for (arity, fn_type) in &g.x.round_fn_types {
        types.push(format!(
            "{fn_type} = OpTypeFunction %uint {}",
            vec!["%uint"; *arity].join(" ")
        ));
    }
    if g.uses_ballot && !st_types {
        types.push("%v4uint_bal = OpTypeVector %uint 4".into());
    }
    let mut gvars: Vec<String> = outputs
        .iter()
        .map(|(n, _)| format!("{n} = OpVariable %_ptr_Output_v4 Output"))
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
            // The d16 image loads/stores read the T# format class from these tables, as in compute.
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
    if gsx {
        let nst = gs.maxv * gs.nreg;
        let (c3, cn) = (g.cu(3), g.cu(nst));
        types.extend([
            format!("%gs_arr_in = OpTypeArray %v4float {c3}"),
            "%_ptr_Input_gs_arr = OpTypePointer Input %gs_arr_in".into(),
            "%_ptr_Output_v4_gs = OpTypePointer Output %v4float".into(),
            format!("%gs_stage_arr = OpTypeArray %v4float {cn}"),
            "%_ptr_Function_gs_stage = OpTypePointer Function %gs_stage_arr".into(),
            "%_ptr_Function_v4_gs = OpTypePointer Function %v4float".into(),
            "%null_gs_stage = OpConstantNull %gs_stage_arr".into(),
        ]);
        gvars.extend(
            gs.ins
                .iter()
                .map(|&(r, sv)| format!("{} = OpVariable %_ptr_Input_gs_arr Input", gs_in_var(r, sv))),
        );
        gvars.extend(
            gs.outs
                .iter()
                .map(|&(r, sv)| format!("{} = OpVariable %_ptr_Output_v4_gs Output", gs_out_var(r, sv))),
        );
    }
    if ms {
        let psv = g.vsms.ms.expect("mesh PSV0");
        let (maxv, maxp) = (g.cu(psv.maxv), g.cu(psv.maxp));
        types.extend([
            "%v3uint = OpTypeVector %uint 3".to_string(),
            "%_ptr_Input_v3u = OpTypePointer Input %v3uint".into(),
            "%_ptr_Input_uint_ms = OpTypePointer Input %uint".into(),
            "%_ptr_WG_uint_ms = OpTypePointer Workgroup %uint".into(),
            format!("%ms_arr_v4 = OpTypeArray %v4float {maxv}"),
            "%_ptr_Out_ms_arr_v4 = OpTypePointer Output %ms_arr_v4".into(),
            "%_ptr_Out_v4_ms = OpTypePointer Output %v4float".into(),
            format!("%ms_arr_idx = OpTypeArray %v3uint {maxp}"),
            "%_ptr_Out_ms_arr_idx = OpTypePointer Output %ms_arr_idx".into(),
            "%_ptr_Out_v3u_ms = OpTypePointer Output %v3uint".into(),
            "%ms_cull_blk = OpTypeStruct %bool".into(),
            format!("%ms_arr_cull = OpTypeArray %ms_cull_blk {maxp}"),
            "%_ptr_Out_ms_arr_cull = OpTypePointer Output %ms_arr_cull".into(),
            "%_ptr_Out_bool_ms = OpTypePointer Output %bool".into(),
            "%_ptr_Function_v4_ms = OpTypePointer Function %v4float".into(),
            "%_ptr_Function_bool_ms = OpTypePointer Function %bool".into(),
            "%null_v4_ms = OpConstantNull %v4float".into(),
        ]);
        if uses_clip || uses_cull {
            types.extend(s(&[
                "%_ptr_Function_float = OpTypePointer Function %float",
                "%_ptr_Out_float_ms = OpTypePointer Output %float",
            ]));
            let mut fields = vec!["%v4float"];
            if uses_clip {
                types.push(format!(
                    "%ms_arr_clip = OpTypeArray %float {}",
                    g.cu(g.vsms.clip_count)
                ));
                types.extend(s(&[
                    "%_ptr_Fn_ms_clip = OpTypePointer Function %ms_arr_clip",
                    "%null_ms_clip = OpConstantNull %ms_arr_clip",
                ]));
                fields.push("%ms_arr_clip");
            }
            if uses_cull {
                types.push(format!(
                    "%ms_arr_cull_d = OpTypeArray %float {}",
                    g.cu(g.vsms.cull_count)
                ));
                types.extend(s(&[
                    "%_ptr_Fn_ms_cull_d = OpTypePointer Function %ms_arr_cull_d",
                    "%null_ms_cull_d = OpConstantNull %ms_arr_cull_d",
                ]));
                fields.push("%ms_arr_cull_d");
            }
            types.push(format!("%ms_vtx_blk = OpTypeStruct {}", fields.join(" ")));
            types.push(format!("%ms_arr_vtx_blk = OpTypeArray %ms_vtx_blk {maxv}"));
            types.push("%_ptr_Out_ms_arr_vtx_blk = OpTypePointer Output %ms_arr_vtx_blk".into());
        }
        gvars.extend(s(&[
            "%wg_id = OpVariable %_ptr_Input_v3u Input",
            "%num_wg = OpVariable %_ptr_Input_v3u Input",
            "%local_index = OpVariable %_ptr_Input_uint_ms Input",
            "%ms_counts = OpVariable %_ptr_WG_uint_ms Workgroup",
        ]));
        gvars.push(if ms_blk {
            "%ms_out_vtx = OpVariable %_ptr_Out_ms_arr_vtx_blk Output".into()
        } else {
            "%ms_out_pos = OpVariable %_ptr_Out_ms_arr_v4 Output".into()
        });
        gvars.extend(s(&[
            "%ms_prim_idx = OpVariable %_ptr_Out_ms_arr_idx Output",
            "%ms_cull = OpVariable %_ptr_Out_ms_arr_cull Output",
        ]));
        gvars.extend(
            ms_params
                .iter()
                .map(|n| format!("%ms_out_param{n} = OpVariable %_ptr_Out_ms_arr_v4 Output")),
        );
        if g.uses_lds {
            types.push(format!(
                "%lds_arr = OpTypeArray %uint {}",
                g.cu(g.lds_dwords)
            ));
            types.extend(s(&[
                "%_ptr_WG_lds = OpTypePointer Workgroup %lds_arr",
                "%_ptr_WG_uint = OpTypePointer Workgroup %uint",
            ]));
            gvars.push("%lds = OpVariable %_ptr_WG_lds Workgroup".into());
        }
    } else if g.uses_lds {
        return Err(Unsupported("rust: LDS in a vertex shader".into()));
    }
    if g.x.on {
        let n = g.cu(g.x_sizes().3 + 1);
        types.push(format!("%x_arr = OpTypeArray %uint {n}"));
        types.extend(s(&[
            "%_ptr_WG_x_arr = OpTypePointer Workgroup %x_arr",
            "%_ptr_WG_uint_x = OpTypePointer Workgroup %uint",
        ]));
        gvars.push("%x_buf = OpVariable %_ptr_WG_x_arr Workgroup".into());
    }
    if !g.ll.xch.is_empty() {
        // PL6 (Y2): the lane-local first-lane exchange (`LaneLocal::xch`), one word per invocation and site.
        let n = g.cu(g.ll.xch.len() as u32 * g.ll.threads);
        types.push(format!("%ll_arr = OpTypeArray %uint {n}"));
        types.extend(s(&[
            "%_ptr_WG_ll_arr = OpTypePointer Workgroup %ll_arr",
            "%_ptr_WG_uint_ll = OpTypePointer Workgroup %uint",
        ]));
        gvars.push("%ll_xch = OpVariable %_ptr_WG_ll_arr Workgroup".into());
    }
    if !vertex_inputs.is_empty() {
        types.extend(s(&[
            "%v4uint_in = OpTypeVector %uint 4",
            "%v4int_in = OpTypeVector %int 4",
            "%_ptr_Input_v4u = OpTypePointer Input %v4uint_in",
            "%_ptr_Input_v4i = OpTypePointer Input %v4int_in",
        ]));
        for (reg, _) in &vertex_inputs {
            dec.push(format!("OpDecorate %vin{reg} Location {reg}"));
        }
    }
    if vs {
        if uses_clip || uses_cull {
            types.push("%_ptr_Output_float = OpTypePointer Output %float".into());
        }
        if uses_clip {
            types.push(format!(
                "%arr_clip = OpTypeArray %float {}",
                g.cu(g.vsms.clip_count)
            ));
            types.push("%_ptr_Out_arr_clip = OpTypePointer Output %arr_clip".into());
            gvars.push("%out_clip = OpVariable %_ptr_Out_arr_clip Output".into());
        }
        if uses_cull {
            types.push(format!(
                "%arr_cull = OpTypeArray %float {}",
                g.cu(g.vsms.cull_count)
            ));
            types.push("%_ptr_Out_arr_cull = OpTypePointer Output %arr_cull".into());
            gvars.push("%out_cull = OpVariable %_ptr_Out_arr_cull Output".into());
        }
        if g.vsms.uses_layer || g.vsms.uses_viewport {
            types.push("%_ptr_Output_int = OpTypePointer Output %int".into());
            if g.vsms.uses_layer {
                gvars.push("%out_layer = OpVariable %_ptr_Output_int Output".into());
            }
            if g.vsms.uses_viewport {
                gvars.push("%out_viewport = OpVariable %_ptr_Output_int Output".into());
            }
        }
    }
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
        if g.uses_tex_1d {
            gvars.push("%images_1d = OpVariable %_ptr_UC_rt_img1 UniformConstant".into());
        }
        if g.uses_tex_3d {
            gvars.push("%images_3d = OpVariable %_ptr_UC_rt_img3 UniformConstant".into());
        }
    }
    if vs {
        gvars.extend(s(&[
            "%vertex_index = OpVariable %_ptr_Input_int Input",
            "%instance_index = OpVariable %_ptr_Input_int Input",
            "%base_vertex = OpVariable %_ptr_Input_int Input",
            "%base_instance = OpVariable %_ptr_Input_int Input",
        ]));
    }
    for (reg, ctype) in &vertex_inputs {
        let ptr = match ctype {
            1 => "%_ptr_Input_v4u",
            2 => "%_ptr_Input_v4i",
            _ => "%_ptr_Input_v4",
        };
        gvars.push(format!("%vin{reg} = OpVariable {ptr} Input"));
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
    // A subgroup op's result stored and loaded back (`eager`, e.g. a DPP source read in every lane).
    for (var, ptr) in &g.ps.eager_vars {
        fn_.push(format!("{var} = OpVariable {ptr} Function"));
    }
    crate::gen::lanes::w64_vars(g, &mut fn_);
    crate::emulate::fn_vars(g, &mut fn_);
    g.desc_memo_vars(&mut fn_);
    g.loop_probe_vars(&mut fn_);
    g.addr_cache_vars(&mut fn_);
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
        fn_.push(format!("%ud_code_lo_p = OpAccessChain %_ptr_PC_uint %user_data {c3}"));
        fn_.push(format!("%ud_code_hi_p = OpAccessChain %_ptr_PC_uint %user_data {c4}"));
    }
    // A mesh shader's SGPR 16 + k is user-data dword 8 + k (`mesh_user_shift`): the pixel stage's layout.
    let shift = if g.vsms.ms.is_some() { mesh_user_shift() } else { 0 };
    for i in 0..USER_SGPRS {
        let c = g.cu(i);
        let from = if i >= 16 { g.cu(i - shift) } else { c.clone() };
        fn_.push(format!(
            "%ud{i}p = OpAccessChain %_ptr_PC_uint %user_data %c0 {from}"
        ));
        fn_.push(format!("%ud{i} = OpLoad %uint %ud{i}p"));
        fn_.push(format!(
            "%ud{i}s = OpAccessChain %_ptr_Function_uint %sgpr {c}"
        ));
        fn_.push(format!("OpStore %ud{i}s %ud{i}"));
    }
    if vs {
        // The hardware's VS input VGPRs are zero-based: v0 = vertex id - BaseVertex, v3 = instance id -
        // BaseInstance (Mesa: load_vertex_id_zero_base, load_instance_id).
        fn_.extend(s(&[
            "%vi = OpLoad %int %vertex_index",
            "%bv = OpLoad %int %base_vertex",
            "%vz = OpISub %int %vi %bv",
            "%viu = OpBitcast %uint %vz",
            "%v0p = OpAccessChain %_ptr_Function_uint %vgpr %c0",
            "OpStore %v0p %viu",
            "%ii = OpLoad %int %instance_index",
            "%bi = OpLoad %int %base_instance",
            "%iz = OpISub %int %ii %bi",
            "%iiu = OpBitcast %uint %iz",
        ]));
        fn_.push(format!(
            "%v3p = OpAccessChain %_ptr_Function_uint %vgpr {}",
            g.cu(3)
        ));
        fn_.push("OpStore %v3p %iiu".into());
    }
    if gsx {
        fn_.splice(
            2..2,
            s(&[
                "%gs_stage = OpVariable %_ptr_Function_gs_stage Function %null_gs_stage",
                "%gs_emitted = OpVariable %_ptr_Function_uint Function %c0",
            ]),
        );
        // Input vertex i at dword 64*i (v0 = vtx0 | vtx1 << 16, v1 = vtx2); s3[15:8] = 64 lanes of work.
        let (c0, cv0, c1, cv1, c3, cs3) = (
            g.cu(0),
            g.cu(64 << 16),
            g.cu(1),
            g.cu(128),
            g.cu(3),
            g.cu(0x4000),
        );
        fn_.extend([
            format!("%gv0p = OpAccessChain %_ptr_Function_uint %vgpr {c0}"),
            format!("OpStore %gv0p {cv0}"),
            format!("%gv1p = OpAccessChain %_ptr_Function_uint %vgpr {c1}"),
            format!("OpStore %gv1p {cv1}"),
            format!("%gs3p = OpAccessChain %_ptr_Function_uint %sgpr {c3}"),
            format!("OpStore %gs3p {cs3}"),
        ]);
    }
    if ms {
        let mut vars = s(&[
            "%ms_pos = OpVariable %_ptr_Function_v4_ms Function %null_v4_ms",
            "%ms_prim = OpVariable %_ptr_Function_uint Function %c0",
            "%ms_has_vtx = OpVariable %_ptr_Function_bool_ms Function %false",
            "%ms_has_prim = OpVariable %_ptr_Function_bool_ms Function %false",
        ]);
        if uses_clip {
            vars.push("%ms_clip = OpVariable %_ptr_Fn_ms_clip Function %null_ms_clip".into());
        }
        if uses_cull {
            vars.push(
                "%ms_cull_dist = OpVariable %_ptr_Fn_ms_cull_d Function %null_ms_cull_d".into(),
            );
        }
        vars.extend(ms_params.iter().map(|n| {
            format!("%ms_param{n} = OpVariable %_ptr_Function_v4_ms Function %null_v4_ms")
        }));
        fn_.splice(2..2, vars);
        // v5 = linear group index * NumThreads + local index; s3 = merged-wave info, wave id in [27:24].
        let psv = g.vsms.ms.expect("mesh PSV0");
        fn_.extend(s(&[
            "%wgi = OpLoad %v3uint %wg_id",
            "%nwg = OpLoad %v3uint %num_wg",
            "%lidx = OpLoad %uint %local_index",
            "%wgx = OpCompositeExtract %uint %wgi 0",
            "%wgy = OpCompositeExtract %uint %wgi 1",
            "%wgz = OpCompositeExtract %uint %wgi 2",
            "%nwx = OpCompositeExtract %uint %nwg 0",
            "%nwy = OpCompositeExtract %uint %nwg 1",
            "%nxy = OpIMul %uint %nwx %nwy",
            "%wz = OpIMul %uint %wgz %nxy",
            "%wy = OpIMul %uint %wgy %nwx",
            "%wyz = OpIAdd %uint %wy %wz",
            "%wlin = OpIAdd %uint %wgx %wyz",
        ]));
        fn_.push(format!("%wbase = OpIMul %uint %wlin {}", g.cu(psv.threads)));
        fn_.push("%v5v = OpIAdd %uint %wbase %lidx".into());
        fn_.push(format!(
            "%v5p = OpAccessChain %_ptr_Function_uint %vgpr {}",
            g.cu(5)
        ));
        fn_.push("OpStore %v5p %v5v".into());
        fn_.push(format!(
            "%wave = OpShiftRightLogical %uint %lidx {}",
            g.cu(6)
        ));
        fn_.push(format!(
            "%mwi = OpShiftLeftLogical %uint %wave {}",
            g.cu(24)
        ));
        fn_.push(format!(
            "%s3p = OpAccessChain %_ptr_Function_uint %sgpr {}",
            g.cu(3)
        ));
        fn_.push("OpStore %s3p %mwi".into());
    }
    for (reg, ctype) in &vertex_inputs {
        let (vt, st) = match ctype {
            1 => ("%v4uint_in", "%uint"),
            2 => ("%v4int_in", "%int"),
            _ => ("%v4float", "%float"),
        };
        fn_.push(format!("%vinv{reg} = OpLoad {vt} %vin{reg}"));
        for c in 0..4 {
            let vg = 4 + 4 * reg + c;
            fn_.push(format!(
                "%vinc{reg}_{c} = OpCompositeExtract {st} %vinv{reg} {c}"
            ));
            fn_.push(if *ctype != 1 {
                format!("%vinb{reg}_{c} = OpBitcast %uint %vinc{reg}_{c}")
            } else {
                format!("%vinb{reg}_{c} = OpCopyObject %uint %vinc{reg}_{c}")
            });
            fn_.push(format!(
                "%vinp{reg}_{c} = OpAccessChain %_ptr_Function_uint %vgpr {}",
                g.cu(vg)
            ));
            fn_.push(format!("OpStore %vinp{reg}_{c} %vinb{reg}_{c}"));
        }
    }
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
    for (_, f) in &g.tbuffer_norm_fns {
        helpers.extend(f.iter().cloned());
    }
    for f in g.x.round_fns.values() {
        helpers.extend(f.iter().cloned());
    }
    helpers.extend(g.helper_lines());
    if g.x.on {
        let (vars, flow) = crate::emulate::place(g);
        crate::assemble::insert_flow(g, &mut fn_, vars, flow);
    } else if !g.blocks.is_empty() {
        place_blocks(g, &mut fn_);
    }
    g.value_capture_globals(&mut types, &mut gvars);
    let mut out: Vec<String> = hdr;
    out.extend(dec);
    out.extend(types);
    out.extend(gvars);
    out.extend(helpers);
    out.extend(fn_);
    let end_lock = if ms {
        ms_epilogue(g, ms_blk, clip_member, cull_member)
    } else {
        String::new()
    };
    let mut tail = format!("{end_lock}         OpReturn\n         OpFunctionEnd\n");
    if ms && g.ll.on && g.ll.ms && pl6_env::var("RC_MS_LL_LOCAL32").is_ok_and(|v| v == "1") && g.ll.local32_listed {
        match ms_local32(g, &mut out, &end_lock) {
            Ok(t) => tail = t,
            Err(why) => g.ll.assume.push(format!("local32-refused: {why}")),
        }
    }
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
