//! The translator's emission core: a port of the base of `Gen` in `tools/rdna2spirv.py`.
//!
//! The translator writes SPIR-V assembly text. This module holds what every instruction family builds on: fresh
//! ids (`%tN`), the `%uint` constant pool (`%c<hex>`), the bitcast memo that makes `tof(tou(x))` give back `x`,
//! register access through `%vgpr`/`%sgpr` (or hoisted `%reg_v3` pointers), EXEC as a value, and 32-bit sources
//! with their VOP3 `abs`/`neg` modifiers. Text and id numbering follow the Python code exactly (including the
//! order in which a line's ids are allocated), so the instruction families ported on top produce the same module.

use crate::ir::{Kind, Operand};
use crate::lane_masks::{self, MaskKind, MaskReg};
use indexmap::IndexMap;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

mod atomic;
pub mod compact;
mod alu_vsms;
mod buffer;
mod buffer_sub;
mod bvh;
mod cmov;
mod compare;
pub mod export_vs;
mod dpp;
pub mod emulate;
pub mod export;
mod flow;
pub mod format;
mod global;
mod image;
pub mod e5;
mod half;
mod image_misc;
mod image_op;
mod f64;
pub mod insn;
mod int16;
mod cube;
mod dot4;
pub mod desc_memo;
pub mod addr_cache;
pub mod addr_runs;
pub mod value_capture;
pub mod loop_probe;
pub(crate) mod mem_helpers;
mod f16_vsms;
mod f16_ops;
pub mod gs;
mod vcc_half;
mod interp16;
pub mod lanes;
mod lds;
mod mask;
mod mask64;
pub(crate) mod memory;
pub use memory::{witness_module_id, witness_sites_text};
mod mode;
mod norm_ops;
mod pk16;
mod quad;
mod reduce;
mod salu;
mod sdwa;
mod store_format;
pub mod stage_ps;
pub(crate) mod rounds;
mod valu;
mod valu_more;

pub use image::{float_format_masks, int_format_masks, sampled_binding, store_dim_by_index};
pub use insn::NOOPS;
pub use memory::parse_int;

/// A register file of the `%vgpr`/`%sgpr` arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum File {
    /// `%vgpr`.
    Vgpr,
    /// `%sgpr`.
    Sgpr,
}

/// A program the translator refuses (`Unsupported` in Python).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unsupported(pub String);

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unsupported {}

/// Compute-stage dispatch state from COMPUTE_PGM_RSRC2 and the thread-group size (`Gen.cs`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CsInfo {
    /// User SGPR count.
    pub user: u32,
    /// Enabled workgroup-id components.
    pub tgid: Vec<u32>,
    /// TIDIG_COMP_CNT.
    pub tid: u32,
    /// Thread-group size.
    pub size: [u32; 3],
    /// TG_SIZE_EN: the SGPR after the workgroup ids holds the group's wave count [5:0] and this wave's index
    /// in the group [11:6] (rust-only: the Python translator refuses it).
    pub tg_size: bool,
}

/// The emission state of one translation.
#[derive(Debug, Default)]
pub struct Gen {
    /// The stage (`ps`, `vs`, `cs`, `ms`, `gs`).
    pub stage: String,
    /// One `OpAccessChain` per register in `%entry` instead of one per access.
    pub hoist_reg_ptrs: bool,
    /// Hoisted register pointers in order of first use.
    pub reg_ptrs: IndexMap<(File, u32), String>,
    /// Keep EXEC's `%active` load in an SSA value until the next label or store.
    pub cache_active: bool,
    /// EXEC is known to be all ones (no `%active` variable).
    pub exec_static_true: bool,
    active_ssa: Option<String>,
    /// The function body's lines.
    pub body: Vec<String>,
    /// Identity of `body` for `desc_cache_ok` (bumped when another body is swapped in).
    body_id: u64,
    next_body_id: u64,
    /// `desc_cache_ok`'s scan: (body id, lines seen, open merge labels).
    scan: (u64, usize, Vec<String>),
    /// `%uint` constants by value, in order of first use.
    pub consts: IndexMap<u32, String>,
    /// `%ulong` constants by value.
    pub lconsts: IndexMap<u64, String>,
    /// tof/tou results and the id they were bitcast from.
    bitcast_from: HashMap<String, String>,
    /// The last id number handed out.
    pub n: u32,
    /// SGPRs an `s_mov_b32` put a literal in earlier in this block.
    pub sgpr_imm: HashMap<u32, u32>,
    /// Descriptor-lookup results by (first SGPR, dwords) in the current block.
    pub desc_cache: IndexMap<(u32, u32), String>,
    /// PL6 (Q3) RC_ADDR_CACHE=1: the per-invocation page cache of `host_addr` (`addr_cache::State`).
    pub addr_cache: addr_cache::State,
    /// PL6 (Q3) RC_ADDR_RUNS=1: the run cache of `host_addr` (`addr_runs::State`).
    pub addr_runs: addr_runs::State,
    /// The "the table gave a run" flag of the last `addr_runs_claim`.
    pub addr_runs_run_ok: Option<String>,
    /// PL6 (Q3) RC_VALUE_CAPTURE: the pixel-shader value capture (`value_capture::Plan`), set by `translate`.
    pub value_capture: Option<value_capture::Plan>,
    /// PL6 (Q3) RC_LOOP_PROBE=1|2: the loops whose trips are reported (`loop_probe::Plan`), set by `translate_blocks`.
    pub loop_probe: Option<loop_probe::Plan>,
    /// PL6 (Q3) RC_DESC_MEMO=1: the descriptor-lookup memo plan (`desc_memo::plan`), set by `translate_blocks`.
    pub desc_memo: Option<desc_memo::Plan>,
    /// A memo site was emitted (its variables go into `%main`).
    pub desc_memo_used: bool,
    /// (block, index) of the instruction being translated (`insn_body`), for `desc_memo_key`.
    pub cur_insn: (usize, usize),
    /// Compiled for 64-lane waves.
    pub wave64: bool,
    /// Registers holding a lane mask at the current instruction.
    pub cur_masks: BTreeMap<MaskReg, MaskKind>,
    /// Registers holding a constant 0 / -1 at the current instruction.
    pub cur_either: BTreeSet<MaskReg>,
    /// VCC holds 64-bit data in %vcc / %vcc_hi on every path to the current instruction (`lane_masks::vcc_data`).
    pub cur_vcc_data: bool,
    /// The lane-mask analysis of the program's blocks.
    pub lanes: lane_masks::Analysis,
    /// SGPRs that held a lane mask anywhere in the shader.
    pub ever_mask: BTreeSet<u32>,
    /// `(vgpr, lane)` slots a mask is parked in -> the spare SGPR slot that keeps it per lane.
    pub parked: BTreeMap<(u32, u32), u32>,
    /// Wave64 VS spill slots moved to `parked` (`w64_scalar_spills`, tools/wave64_halves.py).
    pub w64_spills: BTreeSet<(u32, u32)>,
    /// PL6 (Y2, RC_X_FLOW_SPILLS): `v_readlane_b32` positions (block, index) under the exchange emulation whose
    /// slot only data writes reach (`w64_spills::flow_spill_reads`): read from the parked SGPR.
    pub w64_flow_reads: BTreeSet<(usize, usize)>,
    /// PL6 (C3, RC_W32_SLOT_SPILLS): `w64_flow_reads` also holds the flow-sensitive spill reads of a native wave32
    /// compute shader (`x.pos` is then kept for every instruction).
    pub w32_flow: bool,
    /// PL6 (C3, RC_W32_SCC_DEAD): a native wave32 compute shader whose `x.scc_live` drops dead mask-op SCC votes.
    pub w32_scc_dead: bool,
    /// Wave64 VS/GS VGPRs wave64_halves can never prove uniform (`w64_spills::never_uniform`).
    pub w64_never_uniform: BTreeSet<u32>,
    /// The current instruction writes a lane mask to a VGPR in every lane.
    pub write_all_lanes: bool,
    /// A wave64 vcc_lo / vcc_hi write of the current instruction keeps VCC a lane mask (`vcc_half_keeps_mask`).
    pub vcc_half_mask: bool,
    /// Inside `insns`' `if (active)` around a run of lane-local VALU instructions.
    pub active_run: bool,
    /// Some instruction may write EXEC.
    pub exec_changes: bool,
    /// A DPP instruction's per-lane write guard.
    pub dpp_guard: Option<String>,
    /// The shader reads `src_pops_exiting_wave_id`.
    pub uses_pops: bool,
    /// The shader writes EXEC (`%active`).
    pub uses_active: bool,
    /// The program writes MODE.FP_ROUND (f16/f64 rounding).
    pub round_mode: bool,
    /// Physical storage buffer pointers are used.
    pub uses_psb: bool,
    /// The heap base and title window are read.
    pub uses_heap: bool,
    /// A native wave32 compute shader with an s_barrier outside uniform control flow runs in barrier rounds
    /// (`bar_rounds`, `needs_barrier_rounds`).
    pub bar_rounds: bool,
    /// wave32: a lane mask was written to vcc_hi (rust-only), so a mask read of vcc_hi takes `%vcc_hi`.
    pub vcc_hi_lane: bool,
    /// Beyond Python: VCC holds a 64-bit data value in %vcc / %vcc_hi (written by `s_getpc_b64 vcc`, then only by
    /// data writes of vcc_lo / vcc_hi in this block), not a lane mask. Any other VCC write and a new block clear it.
    pub vcc_data: bool,
    /// `s_getpc_b64` reads the code base (push-constant tail members 3-4) (`uses_codebase`).
    pub uses_codebase: bool,
    /// Images / descriptor lookups are used.
    pub uses_tex: bool,
    /// 2D-array (and cube) sampled images are used.
    pub uses_tex_array: bool,
    /// 1D sampled images are used.
    pub uses_tex_1d: bool,
    /// 3D sampled images are used.
    pub uses_tex_3d: bool,
    /// `OpGroupNonUniformBroadcastFirst` is used.
    pub uses_bcast_first: bool,
    /// A whole lane mask gathered from the wave with OpGroupNonUniformBitwiseOr (`uses_wave_bits`).
    pub uses_wave_bits: bool,
    /// A sampled array is indexed at run time.
    pub uses_dynamic_sampled_index: bool,
    /// A storage array is indexed at run time.
    pub uses_dynamic_storage_index: bool,
    /// Storage views used by `image_store` (STORE_DIMS index).
    pub uses_store_views: BTreeSet<u32>,
    /// Typed `image_load` dims (uint/sint sampled aliases).
    pub uses_int_fetch: BTreeSet<u32>,
    /// 2D typed sampled-image types for sampling and gathering (`uses_int_sampler`).
    pub uses_int_sampler: bool,
    /// A d16 image result is narrowed.
    pub uses_d16_image: bool,
    /// A coherent image_load reads a storage view.
    pub reads_store_views: bool,
    /// A glc image access: the storage views are decorated Coherent.
    pub coherent_images: bool,
    /// The descriptor-lookup function, once an instruction needs it.
    pub desc_fn: Option<Vec<String>>,
    /// The typed-buffer format-decode function, once a run-time-format load needs it (`fmt_fn`).
    pub fmt_fn: Option<Vec<String>>,
    /// The format-encode and element-size functions, once a typed store needs them (`fmt_enc_fn`).
    pub fmt_enc_fn: Option<Vec<String>>,
    /// 2D r32ui storage images (`%simages`, binding 4) for image atomics (`uses_storage`).
    pub uses_storage: bool,
    /// 3D r32ui storage images (`%simages3d`, binding 7) for image atomics (`uses_storage3d`).
    pub uses_storage3d: bool,
    /// ImageQuery: resinfo, levels, sizes, gather LOD (`uses_query`).
    pub uses_query: bool,
    /// MinLod image operands (`uses_minlod`).
    pub uses_minlod: bool,
    /// Texel offsets on samples and gathers: ImageGatherExtended (`uses_img_offset`).
    pub uses_img_offset: bool,
    /// The `%fhalf_g` 0.5 constant (`uses_fhalf`).
    pub uses_fhalf: bool,
    /// `%double` and `%v2uint_d` (Float64, `uses_f64`).
    pub uses_f64: bool,
    /// BVH intersect-ray emulation (`uses_bvh`).
    pub uses_bvh: bool,
    /// The fixed-format quotient functions by magnitude width, in creation order (`tbuffer_norm_fns`).
    pub tbuffer_norm_fns: Vec<(u32, Vec<String>)>,
    /// Beyond Python (`--compact`, the default of `shader-recompiler translate`): smaller modules with the same
    /// semantics. Float constants are typed `OpConstant %float` (`fconsts`) instead of a bitcast per use, and the
    /// large repeated idioms (`flush_f32`, `host_addr`, `f16_in`) are module functions (`helper_fns`) instead of
    /// inline copies. Off for `check-xlate`, which compares with Python's text.
    pub compact: bool,
    /// `translate::Options::tw64`: the title-window entry as one `%ulong` load (`host_addr_inline`).
    pub tw64: bool,
    /// `translate::Options::sbound`: one bounds computation per scalar buffer load (`scalar_load`).
    pub sbound: bool,
    /// `translate::Options::outline`: every instruction's lines are bracketed by `outline::BEGIN`/`END` comments.
    pub outline_marks: bool,
    /// `%_ptr_PSB_ulong` is used (declared only then, so a module without it keeps its words).
    pub uses_psb_ulong: bool,
    /// PL6 page map (`assemble::page_map_on`, RC_NO_VA_PAGE_MAP=1 off): a band VA past the arena whose 64 KiB page
    /// bit is clear in the runtime's page map (header 0xFFB0) is clamped like a VA outside the bands (`host_addr`).
    pub page_map: bool,
    /// PL6 witness (`assemble::witness_on`, RC_NO_WITNESS=1 off): every clamped access appends a record to the
    /// runtime's witness ring (header 0xFFA8): module id, site word, VA (`host_addr`, `witness_call`).
    pub witness: bool,
    /// The witness module id: FNV-1a 32 of the program name (`memory::witness_module_id`).
    pub module_id: u32,
    /// The witness site of the instruction being translated: its byte offset in the code (`cur_pc`) and the first
    /// SGPR of its base (V# or address pair; 0x7f unknown: `cur_base`), set per instruction (`insn_body`).
    pub cur_pc: u32,
    /// See `cur_pc`.
    pub cur_base: u32,
    /// `compact`: float constants by bits -> id (`%fk<hex>`).
    pub fconsts: BTreeMap<u32, String>,
    /// `compact`: helper functions by name, in creation order (lines from `OpFunction` to `OpFunctionEnd`).
    pub helper_fns: IndexMap<String, Vec<String>>,
    /// `compact`: the `OpTypeFunction` lines the helpers need, in creation order.
    pub helper_types: IndexMap<String, String>,
    /// `%fmt_size_tab` (byte size per FORMAT code) is used.
    pub uses_fmt_size: bool,
    /// A buffer load decoded a run-time V# FORMAT (`dynamic_format`).
    pub dynamic_format: bool,
    /// Compute dispatch state.
    pub cs: Option<CsInfo>,
    /// LDS array size in dwords.
    pub lds_dwords: u32,
    /// Dwords the program needs.
    pub lds_need: u32,
    /// Dwords RSRC2 LDS_SIZE allocates.
    pub lds_declared: u32,
    /// Bounds-checked LDS size in dwords.
    pub lds_bound: Option<u32>,
    /// The LDS is used.
    pub uses_lds: bool,
    /// Label of the SPIR-V block the current instruction starts in.
    pub block_label: String,
    /// Subgroup Any/All votes are used (`uses_vote`).
    pub uses_vote: bool,
    /// Subgroup operations that need `%sg_lane` and the shuffle capability (`uses_subgroup`).
    pub uses_subgroup: bool,
    /// Subgroup ballots (`uses_ballot`).
    pub uses_ballot: bool,
    /// The translated basic blocks' lines, in block order (`blocks`); empty for a straight-line program.
    pub blocks: Vec<Vec<String>>,
    /// Each block's successors, for the structured tree (`succ`).
    pub succ: Vec<Vec<usize>>,
    /// Static MTBUF format codes the program decodes (`fixed_format_codes`, index metadata).
    pub fixed_format_codes: BTreeSet<u32>,
    /// The blocks and successors the lane-mask analysis ran on, kept for the index metadata's instruction
    /// analysis (`_shader_meta.collect(blocks, succ)`).
    pub meta_program: (Vec<Vec<crate::ir::Insn>>, Vec<Vec<usize>>),
    /// Vertex and mesh shader state (exports, mesh PSV0, vertex inputs).
    pub vsms: export_vs::VsMs,
    /// What `exp` wrote (outputs, depth, VS position layout; `export.rs`).
    pub exp: export::Exports,
    /// Pixel-shader inputs and interpolation state (`stage_ps.rs`).
    pub ps: stage_ps::PsState,
    /// The wave64 compute/mesh emulation (`--wave64-emulate`, `emulate.rs`).
    pub x: emulate::XState,
    /// The lane-local lowering of a wave64 compute shader (`--wave64-lane-local`, `w64_lane_local.rs`).
    pub ll: crate::w64_lane_local::LaneLocal,
    /// Wave reduction chains (`crate::reduce`), found by `park_masks`.
    pub red: crate::reduce::Plan,
    /// A group-lowered chain's two half reductions, in Function variables (`gen::reduce`).
    pub red_vars: BTreeMap<usize, (String, String)>,
    /// The fetch of the current tree-lowered DPP step: (aligned block size, value of an absent block).
    pub red_sub: Option<(u32, u32)>,
    /// Lane fetches outside any chain guarded against a lane the subgroup does not hold (`gen::reduce`).
    pub red_guarded: u32,
    /// Lane masks gathered into real bits after their write (`lane_masks::Analysis::gather`).
    pub mask_gathers: u32,
}

impl Gen {
    /// Size of the `%sgpr` array without the parking slots (`Gen.SGPRS`).
    pub const SGPRS: u32 = 128;

    /// A fresh generator for `stage`.
    pub fn new(stage: &str, hoist_reg_ptrs: bool, cache_active: bool) -> Self {
        Self {
            stage: stage.to_string(),
            hoist_reg_ptrs,
            cache_active,
            lds_dwords: 16384,
            block_label: "%entry".into(),
            uses_vote: false,
            blocks: Vec::new(),
            succ: Vec::new(),
            ..Self::default()
        }
    }

    /// Starts a basic block: a new body under `label`, with the values cached from earlier code forgotten.
    pub fn start_block(&mut self, label: String) {
        self.body = Vec::new();
        // A new body list in Python: desc_cache_ok's scan starts over.
        self.next_body_id += 1;
        self.body_id = self.next_body_id;
        self.block_label = label;
        self.desc_cache.clear();
        self.active_ssa = None;
        self.sgpr_imm.clear();
        self.vcc_data = false;
    }

    /// Runs `f` with an empty body in place of the current one and returns the lines it emitted.
    pub fn with_body(&mut self, f: impl FnOnce(&mut Self)) -> Vec<String> {
        let saved = std::mem::take(&mut self.body);
        let saved_id = self.body_id;
        self.next_body_id += 1;
        self.body_id = self.next_body_id;
        f(self);
        self.body_id = saved_id;
        std::mem::replace(&mut self.body, saved)
    }

    /// True when the next instruction is emitted at the top level of the basic block, outside any construct an
    /// earlier instruction opened and has not reached the merge label of (`desc_cache_ok`).
    pub fn desc_cache_ok(&mut self) -> bool {
        let (id, mut seen, mut open) = std::mem::take(&mut self.scan);
        if id != self.body_id {
            seen = 0;
            open.clear();
        }
        for line in &self.body[seen.min(self.body.len())..] {
            let s = line.trim();
            if s.starts_with("OpSelectionMerge ") || s.starts_with("OpLoopMerge ") {
                open.push(s.split_whitespace().nth(1).unwrap_or_default().to_string());
            } else if s.ends_with("= OpLabel") {
                let name = s.split_whitespace().next().unwrap_or_default();
                if let Some(k) = open.iter().position(|o| o == name) {
                    open.truncate(k);
                }
            }
        }
        let ok = open.is_empty();
        self.scan = (self.body_id, self.body.len(), open);
        ok
    }

    /// The `%ulong` constant `v` (interned, `cl`).
    pub fn cl(&mut self, v: u64) -> String {
        self.uses_psb = true;
        self.lconsts
            .entry(v)
            .or_insert_with(|| format!("%cl{v:x}"))
            .clone()
    }

    /// A fresh `%tN` id.
    pub fn tmp(&mut self) -> String {
        self.n += 1;
        format!("%t{}", self.n)
    }

    /// The `%uint` constant `v` (interned).
    pub fn cu(&mut self, v: u32) -> String {
        self.consts
            .entry(v)
            .or_insert_with(|| format!("%c{v:x}"))
            .clone()
    }

    /// Appends a body line.
    pub fn emit(&mut self, s: impl Into<String>) {
        let s = s.into();
        if let Some(rest) = s.strip_prefix("OpStore %active ") {
            assert!(
                !self.exec_static_true,
                "OpStore %active emitted with exec_static_true: {s}"
            );
            self.active_ssa = rest.split_whitespace().next().map(str::to_string);
        } else if s.ends_with("= OpLabel") {
            self.active_ssa = None;
        }
        if s.starts_with("OpStore %vcc ") || s.starts_with("OpStore %vcc_hi ") {
            self.vcc_data = false;
        }
        if self.x.on {
            if let Some(rest) = s
                .strip_prefix("OpStore %vcc ")
                .map(|r| ("%vcc", r))
                .or_else(|| s.strip_prefix("OpStore %vcc_hi ").map(|r| ("%vcc_hi", r)))
                .or_else(|| s.strip_prefix("OpStore %active ").map(|r| ("%active", r)))
            {
                let val = rest.1.split_whitespace().next().unwrap_or_default();
                self.x.tok.insert(rest.0.to_string(), val.to_string());
            } else if s.ends_with("= OpLabel") {
                self.x.gen += 1;
            }
        }
        self.body.push(format!("         {s}"));
    }

    /// A pointer to element `r` of `%vgpr` or `%sgpr`.
    pub fn reg_ptr(&mut self, file: File, r: u32) -> String {
        if self.hoist_reg_ptrs {
            if let Some(p) = self.reg_ptrs.get(&(file, r)) {
                return p.clone();
            }
            self.cu(r);
            let p = format!("%reg_{}{r}", if file == File::Vgpr { 'v' } else { 's' });
            self.reg_ptrs.insert((file, r), p.clone());
            return p;
        }
        let arr = if file == File::Vgpr { "%vgpr" } else { "%sgpr" };
        let p = self.tmp();
        let c = self.cu(r);
        self.emit(format!("{p} = OpAccessChain %_ptr_Function_uint {arr} {c}"));
        p
    }

    /// Loads a register.
    pub fn load_reg(&mut self, file: File, r: u32) -> String {
        let p = self.reg_ptr(file, r);
        let t = self.tmp();
        self.emit(format!("{t} = OpLoad %uint {p}"));
        t
    }

    /// Stores a register, forgetting what was known about an SGPR.
    pub fn store_reg(&mut self, file: File, r: u32, val: &str) {
        if file == File::Sgpr {
            self.sgpr_imm.remove(&r);
            self.x.tok.insert(format!("s{r}"), val.to_string());
            self.desc_cache
                .retain(|&(first, n), _| !(first <= r && r < first + n));
            self.desc_memo_dirty(r);
        }
        let p = self.reg_ptr(file, r);
        self.emit(format!("OpStore {p} {val}"));
    }

    /// The `%float` with the bits of `%uint` `u` (a bitcast of a `tou` result gives back its argument).
    pub fn tof(&mut self, u: &str) -> String {
        if let Some(f) = self.bitcast_from.get(u) {
            return f.clone();
        }
        if let Some(f) = self.const_float(u) {
            self.bitcast_from.insert(f.clone(), u.to_string());
            return f;
        }
        let f = self.tmp();
        self.emit(format!("{f} = OpBitcast %float {u}"));
        self.bitcast_from.insert(f.clone(), u.to_string());
        f
    }

    /// The `%uint` with the bits of `%float` `f`.
    pub fn tou(&mut self, f: &str) -> String {
        if let Some(u) = self.bitcast_from.get(f) {
            return u.clone();
        }
        let u = self.tmp();
        self.emit(format!("{u} = OpBitcast %uint {f}"));
        self.bitcast_from.insert(u.clone(), f.to_string());
        u
    }

    /// The `%uint` bits of `%int` `i` (not memoized: `tof` must not hand the `%int` back as a float).
    pub fn int_bits(&mut self, i: &str) -> String {
        let u = self.tmp();
        self.emit(format!("{u} = OpBitcast %uint {i}"));
        u
    }

    /// A `%float` constant.
    pub fn fconst(&mut self, x: f32) -> String {
        let c = self.cu(x.to_bits());
        self.tof(&c)
    }

    /// This lane's EXEC bit as a `%bool`.
    pub fn active_b(&mut self) -> String {
        if self.exec_static_true {
            return "%true".into();
        }
        if self.cache_active {
            if let Some(b) = &self.active_ssa {
                return b.clone();
            }
        }
        let b = self.tmp();
        self.emit(format!("{b} = OpLoad %bool %active"));
        if self.cache_active {
            self.active_ssa = Some(b.clone());
        }
        b
    }

    /// EXEC as this invocation's lane mask: all ones when active, else 0.
    pub fn exec_value(&mut self) -> String {
        if self.exec_static_true {
            return self.cu(0xFFFF_FFFF);
        }
        // Python evaluates the f-string left to right: the result id first, then the operands.
        let r = self.tmp();
        let b = self.active_b();
        let (ones, zero) = (self.cu(0xFFFF_FFFF), self.cu(0));
        self.emit(format!("{r} = OpSelect %uint {b} {ones} {zero}"));
        r
    }

    /// A `%bool` that is `v != 0` (`tmp_bool_nz`).
    pub fn tmp_bool_nz(&mut self, v: &str) -> String {
        let b = self.tmp();
        let z = self.cu(0);
        self.emit(format!("{b} = OpINotEqual %bool {v} {z}"));
        b
    }

    /// The `%int` bitcast of `u` (`as_int`).
    pub fn as_int(&mut self, u: &str) -> String {
        let i = self.tmp();
        self.emit(format!("{i} = OpBitcast %int {u}"));
        i
    }

    /// EXEC from a lane mask word (`set_exec`).
    pub fn set_exec(&mut self, mask_u: &str) {
        let b = self.tmp_bool_nz(mask_u);
        self.emit(format!("OpStore %active {b}"));
        self.uses_active = true;
    }

    /// Writes a 32-bit result to a destination operand (`dst`, without `eager`).
    pub fn dst(&mut self, a: &Operand, val: &str) -> Result<(), Unsupported> {
        self.dst_with(a, val, false)
    }

    /// `dst` with `eager`: the VGPR merge is done with mask arithmetic instead of a select.
    pub fn dst_with(&mut self, a: &Operand, val: &str, eager: bool) -> Result<(), Unsupported> {
        let sdwa;
        let val = match (&a.sdwa_dst, &a.kind) {
            (Some((sel, unused)), Kind::Vgpr { r, .. }) => {
                sdwa = self.sdwa_dst(*r, val, sel, unused);
                sdwa.as_str()
            }
            _ => val,
        };
        match &a.kind {
            Kind::Special(t) if t == "null" => Ok(()),
            Kind::Special(t) if self.wave64 && (t == "exec_lo" || t == "exec_hi") => {
                let half = if t == "exec_hi" {
                    mask::Half::Hi
                } else {
                    mask::Half::Lo
                };
                self.exec_half_write(half, val, None)
            }
            Kind::Special(t) if t == "exec_lo" || t == "exec" => {
                self.set_exec(val);
                Ok(())
            }
            Kind::Vgpr { r, n: 1 } => {
                let r = *r;
                if self.write_all_lanes
                    || ((self.active_run || self.exec_static_true) && self.dpp_guard.is_none())
                {
                    self.store_reg(File::Vgpr, r, val);
                    return Ok(());
                }
                let p = self.reg_ptr(File::Vgpr, r);
                let (old, res) = (self.tmp(), self.tmp());
                self.emit(format!("{old} = OpLoad %uint {p}"));
                if eager {
                    let mut mask = self.exec_value();
                    if let Some(guard) = self.dpp_guard.clone() {
                        let g = self.tmp();
                        let z = self.cu(0);
                        self.emit(format!("{g} = OpSelect %uint {guard} {mask} {z}"));
                        mask = g;
                    }
                    let (keep, write, preserve) = (self.tmp(), self.tmp(), self.tmp());
                    self.emit(format!("{keep} = OpNot %uint {mask}"));
                    self.emit(format!("{write} = OpBitwiseAnd %uint {val} {mask}"));
                    self.emit(format!("{preserve} = OpBitwiseAnd %uint {old} {keep}"));
                    self.emit(format!("{res} = OpBitwiseOr %uint {write} {preserve}"));
                } else {
                    let mut active = self.active_b();
                    if let Some(guard) = self.dpp_guard.clone() {
                        let g = self.tmp();
                        self.emit(format!("{g} = OpLogicalAnd %bool {active} {guard}"));
                        active = g;
                    }
                    self.emit(format!("{res} = OpSelect %uint {active} {val} {old}"));
                }
                self.emit(format!("OpStore {p} {res}"));
                Ok(())
            }
            Kind::Sgpr { r, n: 1 } => {
                self.store_reg(File::Sgpr, *r, val);
                Ok(())
            }
            Kind::Special(t)
                if self.wave64
                    && (t == "vcc_lo" || t == "vcc_hi")
                    && self.vcc_half_mask =>
            {
                self.vcc_half_write(a, val)
            }
            Kind::Special(t) => {
                let var = match t.as_str() {
                    "vcc_lo" | "vcc" => "%vcc",
                    "m0" => "%m0",
                    "vcc_hi" => "%vcc_hi",
                    "scc" => "%scc",
                    other => return Err(Unsupported(format!("destination {other}"))),
                };
                // A data write of one VCC half keeps the pair data (`s_add_u32 vcc_lo, vcc_lo, K` on an address).
                let keep = self.vcc_data && (t == "vcc_lo" || t == "vcc_hi");
                self.emit(format!("OpStore {var} {val}"));
                self.vcc_data = keep;
                Ok(())
            }
            other => Err(Unsupported(format!("destination {}", kind_name(other)))),
        }
    }

    /// The integer value of an immediate or of an SGPR holding a known literal (`imm_val`).
    pub fn imm_val(&self, a: &Operand) -> Option<u32> {
        if a.abs == Some(true) || a.neg == Some(true) {
            return None;
        }
        match &a.kind {
            Kind::Imm(v) => Some(*v as u32),
            Kind::Sgpr { r, n: 1 } => self.sgpr_imm.get(r).copied(),
            Kind::Special(t) if t == "null" => Some(0),
            _ => None,
        }
    }

    /// A 32-bit source as `%uint`, with VOP3 `abs`/`neg` applied (`src_u`).
    pub fn src_u(&mut self, a: &Operand) -> Result<String, Unsupported> {
        let v = match &a.kind {
            Kind::Vgpr { r, n } | Kind::Sgpr { r, n } => {
                if *n != 1 {
                    return Err(Unsupported("64-bit operand".into()));
                }
                let file = if matches!(a.kind, Kind::Vgpr { .. }) {
                    File::Vgpr
                } else {
                    File::Sgpr
                };
                self.load_reg(file, *r)
            }
            Kind::Special(t) => match t.as_str() {
                "null" => self.cu(0),
                "exec_lo" | "exec" | "exec_hi" => self.exec_value(),
                "m0" => self.load_var("%m0"),
                "vcc_hi" => {
                    // wave64: vcc_hi is the upper half of a lane mask held in %vcc; otherwise an SGPR.
                    let var = if self.wave64 && self.cur_masks.contains_key(&MaskReg::Vcc) {
                        "%vcc"
                    } else {
                        "%vcc_hi"
                    };
                    self.load_var(var)
                }
                "scc" | "src_scc" => self.load_var("%scc"),
                "src_pops_exiting_wave_id" => {
                    // Ordering comes from fragment-shader interlock, so the id reads as 0.
                    self.uses_pops = true;
                    self.cu(0)
                }
                "vcc_lo" | "vcc" => self.load_var("%vcc"),
                other => return Err(Unsupported(format!("operand {other}"))),
            },
            Kind::Imm(v) => self.cu(*v as u32),
            Kind::Fimm(v) => self.cu((*v as f32).to_bits()),
            // A value already in SSA form (DPP's shuffled source, `dpp_insn`).
            Kind::Raw(t) if t.starts_with('%') => t.clone(),
            Kind::Raw(t) | Kind::Ttmp(t) | Kind::Interp(t) | Kind::Target(t) => {
                return Err(Unsupported(format!("operand {t}")))
            }
            other => return Err(Unsupported(format!("operand {}", kind_name(other)))),
        };
        let v = match &a.sdwa_sel {
            Some(sel) => self.sdwa_src(&v, sel, a.sext == Some(true)),
            None => v,
        };
        Ok(self.modify(&v, a))
    }

    fn load_var(&mut self, var: &str) -> String {
        let v = self.tmp();
        self.emit(format!("{v} = OpLoad %uint {var}"));
        v
    }

    /// Applies VOP3 `abs`/`neg` to a `%uint` as float operations.
    pub fn modify(&mut self, v: &str, a: &Operand) -> String {
        let (abs, neg) = (a.abs == Some(true), a.neg == Some(true));
        if !abs && !neg {
            return v.to_string();
        }
        let mut f = self.tof(v);
        if abs {
            let g = self.tmp();
            self.emit(format!("{g} = OpExtInst %float %glsl FAbs {f}"));
            f = g;
        }
        if neg {
            let g = self.tmp();
            self.emit(format!("{g} = OpFNegate %float {f}"));
            f = g;
        }
        self.tou(&f)
    }

    /// A 32-bit source as `%float` (`src_f`).
    pub fn src_f(&mut self, a: &Operand) -> Result<String, Unsupported> {
        let u = self.src_u(a)?;
        Ok(self.tof(&u))
    }
}

/// The Python operand kind name (`a["k"]`).
fn kind_name(k: &Kind) -> &'static str {
    match k {
        Kind::Sgpr { .. } => "sgpr",
        Kind::Vgpr { .. } => "vgpr",
        Kind::Special(_) => "special",
        Kind::Imm(_) => "imm",
        Kind::Fimm(_) => "fimm",
        Kind::Vlist(_) => "vlist",
        Kind::Slist(_) => "slist",
        Kind::Ttmp(_) => "ttmp",
        Kind::Attr { .. } => "attr",
        Kind::Interp(_) => "interp",
        Kind::Target(_) => "target",
        Kind::Raw(_) => "raw",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::operand;

    /// The same calls as a reference run of the Python `Gen` (outputs recorded from tools/rdna2spirv.py).
    #[test]
    fn matches_the_python_generator() {
        let mut g = Gen::new("ps", true, true);
        let a = g.src_u(&operand("-|v3|")).unwrap();
        let b = g.src_u(&operand("-1")).unwrap();
        let c = g.src_u(&operand("0.5")).unwrap();
        let d = g.src_u(&operand("exec_lo")).unwrap();
        let e = g.src_u(&operand("exec_lo")).unwrap();
        g.store_reg(File::Sgpr, 7, &a);
        let f = g.fconst(2.0);
        let cf = g.tof(&c);
        let h = g.tou(&cf);
        assert_eq!(
            [a, b, c, d, e, f, h],
            [
                "%t5",
                "%cffffffff",
                "%c3f000000",
                "%t6",
                "%t8",
                "%t9",
                "%c3f000000"
            ]
            .map(String::from)
        );
        let body: Vec<&str> = g.body.iter().map(|l| l.trim_start()).collect();
        assert_eq!(
            body,
            [
                "%t1 = OpLoad %uint %reg_v3",
                "%t2 = OpBitcast %float %t1",
                "%t3 = OpExtInst %float %glsl FAbs %t2",
                "%t4 = OpFNegate %float %t3",
                "%t5 = OpBitcast %uint %t4",
                "%t7 = OpLoad %bool %active",
                "%t6 = OpSelect %uint %t7 %cffffffff %c0",
                "%t8 = OpSelect %uint %t7 %cffffffff %c0",
                "OpStore %reg_s7 %t5",
                "%t9 = OpBitcast %float %c40000000",
                "%t10 = OpBitcast %float %c3f000000",
            ]
        );
        let consts: Vec<u32> = g.consts.keys().copied().collect();
        assert_eq!(consts, [3, 0xffff_ffff, 0x3f00_0000, 0, 7, 0x4000_0000]);
    }

    #[test]
    fn inline_register_chains() {
        let mut g = Gen::new("cs", false, false);
        let x = g.load_reg(File::Vgpr, 5);
        g.store_reg(File::Vgpr, 6, &x);
        let body: Vec<&str> = g.body.iter().map(|l| l.trim_start()).collect();
        assert_eq!(
            body,
            [
                "%t1 = OpAccessChain %_ptr_Function_uint %vgpr %c5",
                "%t2 = OpLoad %uint %t1",
                "%t3 = OpAccessChain %_ptr_Function_uint %vgpr %c6",
                "OpStore %t3 %t2",
            ]
        );
    }

    #[test]
    fn immediate_values() {
        let g = Gen::new("cs", false, false);
        assert_eq!(g.imm_val(&operand("-2")), Some(0xffff_fffe));
        assert_eq!(g.imm_val(&operand("null")), Some(0));
        assert_eq!(g.imm_val(&operand("neg(1)")), None);
        assert!(Gen::new("cs", false, false)
            .src_u(&operand("s[4:5]"))
            .is_err());
    }
}
