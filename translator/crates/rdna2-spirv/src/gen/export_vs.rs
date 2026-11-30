//! Vertex and mesh shader outputs: ports of `Gen.export` (the VS half) and `Gen.ms_export` of
//! `tools/rdna2spirv.py`, and the mesh shader's `s_sendmsg MSG_GS_ALLOC_REQ`.
//!
//! A vertex shader writes its `exp pos0` / `exp paramN` straight to Output variables (`%out_pos`,
//! `%out_paramN`); pos1..pos3 carry the misc vector (Layer, ViewportIndex) and the clip and cull distances that
//! `pos_export_layout` maps from the OSG1 signature. A mesh shader (NGG) stages each thread's vertex and primitive
//! in Function variables, written to the mesh outputs at the end of the shader (`assemble_vsms`).
//!
//! Inactive lanes keep the previous value in every case: an export from a lane with EXEC off does not happen.

use super::{Gen, Unsupported};
use crate::inputs::MeshPsv;
use crate::ir::{Insn, Kind, Operand};
use indexmap::IndexMap;
use std::collections::{BTreeMap, BTreeSet};

/// Where a pos1..pos3 export component goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Dist {
    /// ClipDistance slot.
    Clip,
    /// CullDistance slot.
    Cull,
}

/// The VS/MS state of a translation (the `Gen` fields Python keeps for these stages).
#[derive(Clone, Debug, Default)]
pub struct VsMs {
    /// pos export index -> component -> (clip or cull, distance index) (`pos_map`).
    pub pos_map: BTreeMap<u32, BTreeMap<u32, (Dist, u32)>>,
    /// Misc system values in pos1 (4 = Layer, 5 = ViewportIndex, 23 = shading rate) (`pos_misc`).
    pub pos_misc: BTreeSet<u32>,
    /// ClipDistance array size.
    pub clip_count: u32,
    /// CullDistance array size.
    pub cull_count: u32,
    /// A pos export wrote a ClipDistance slot.
    pub uses_clip: bool,
    /// A pos export wrote a CullDistance slot.
    pub uses_cull: bool,
    /// The misc vector wrote Layer.
    pub uses_layer: bool,
    /// The misc vector wrote ViewportIndex.
    pub uses_viewport: bool,
    /// Output variable -> export target, in order of first export (`outputs`).
    pub outputs: IndexMap<String, String>,
    /// Mesh PSV0 (`Gen.ms`).
    pub ms: Option<MeshPsv>,
    /// Mesh param exports used (`ms_params`).
    pub ms_params: BTreeSet<u32>,
    /// `s_sendmsg MSG_GS_ALLOC_REQ` seen (`ms_alloc`).
    pub ms_alloc: bool,
    /// Vertex inputs replacing a fetch call: (register, component type) (`vertex_inputs`).
    pub vertex_inputs: Vec<(u32, u32)>,
    /// The fetch shader's ISG1 (system value 0): (register, mask, system value, component type) (`vertex_signature`).
    pub vertex_signature: Vec<(u32, u8, u32, u32)>,
    /// Geometry shader signature and limits (`Gen.gs`).
    pub gs: Option<super::gs::GsInfo>,
}

fn is_off(x: &Operand) -> bool {
    matches!(&x.kind, Kind::Special(t) if t == "off")
}

impl Gen {
    /// The lowest set bit of a subgroup ballot from its four words with FindILsb (`ballot_lsb_by_words`): vertex
    /// shaders use it instead of `OpGroupNonUniformBallotFindLSB`, which MoltenVK lowers to an input a vertex
    /// function can't declare. Meaningless for an empty ballot, as the op is.
    pub(super) fn ballot_lsb_by_words(&mut self, bal: &str) -> String {
        let mut r: Option<String> = None;
        for k in [3u32, 2, 1, 0] {
            let (w, mut lsb) = (self.tmp(), self.tmp());
            self.emit(format!("{w} = OpCompositeExtract %uint {bal} {k}"));
            self.emit(format!("{lsb} = OpExtInst %uint %glsl FindILsb {w}"));
            if k != 0 {
                let at = self.tmp();
                let c = self.cu(32 * k);
                self.emit(format!("{at} = OpIAdd %uint {lsb} {c}"));
                lsb = at;
            }
            r = Some(match r {
                None => lsb,
                Some(prev) => {
                    let (nz, pick) = (self.tmp(), self.tmp());
                    let z = self.cu(0);
                    self.emit(format!("{nz} = OpINotEqual %bool {w} {z}"));
                    self.emit(format!("{pick} = OpSelect %uint {nz} {lsb} {prev}"));
                    pick
                }
            });
        }
        r.expect("four words")
    }

    /// `s_sendmsg` in a vertex or mesh shader: the mesh shader's ALLOC_REQ stores the vertex and primitive
    /// counts from M0 (invocation 0 only; every invocation meets at the barrier before the outputs). `None`
    /// when the message is not one of these stages' (the caller refuses it).
    pub fn sendmsg_vsms(&mut self, a: &[Operand]) -> Option<Result<(), Unsupported>> {
        let t = a.first()?.text().to_string();
        if t.contains("MSG_GS_ALLOC_REQ") && self.stage == "ms" {
            let m = self.tmp();
            self.emit(format!("{m} = OpLoad %uint %m0"));
            let li = match self.local_index() {
                Ok(li) => li,
                Err(e) => return Some(Err(e)),
            };
            let is_lead = self.tmp();
            let z = self.cu(0);
            self.emit(format!("{is_lead} = OpIEqual %bool {li} {z}"));
            let (do_lbl, end_lbl) = (
                format!("{}_alloc_do", self.tmp()),
                format!("{}_alloc_end", self.tmp()),
            );
            self.emit(format!("OpSelectionMerge {end_lbl} None"));
            self.emit(format!("OpBranchConditional {is_lead} {do_lbl} {end_lbl}"));
            self.emit(format!("{do_lbl} = OpLabel"));
            self.emit(format!("OpStore %ms_counts {m}"));
            self.emit(format!("OpBranch {end_lbl}"));
            self.emit(format!("{end_lbl} = OpLabel"));
            self.vsms.ms_alloc = true;
            return Some(Ok(()));
        }
        if t.contains("MSG_ORDERED_PS_DONE") {
            return Some(Ok(()));
        }
        None
    }

    /// `exp` in a vertex or mesh shader (`export` without the pixel-shader parts).
    pub fn export_vsms(&mut self, ins: &Insn) -> Result<(), Unsupported> {
        let a = &ins.args;
        let tgt = match a.first().map(|x| &x.kind) {
            Some(Kind::Target(t)) | Some(Kind::Special(t)) => t.clone(),
            _ => return Ok(()),
        };
        if tgt == "null" {
            return Ok(());
        }
        let compr = ins.mods.iter().any(|m| m == "compr");
        let srcs: Vec<&Operand> = a.iter().skip(1).take(4).collect();
        if self.stage == "ms" {
            return self.ms_export(&tgt, &srcs, compr);
        }
        if tgt.starts_with("pos") && tgt != "pos0" {
            return self.vs_pos_export(&tgt, &srcs);
        }
        let mut comps: Vec<Option<String>> = Vec::new();
        if compr {
            // Two registers, each two f16 values; LLVM prints each register twice, so the pair is slots 1 and 3.
            let regs: Vec<&Operand> = if srcs.len() >= 3 {
                vec![srcs[0], srcs[2]]
            } else {
                srcs.iter().take(1).copied().collect()
            };
            for x in regs {
                if is_off(x) {
                    comps.extend([None, None]);
                    continue;
                }
                let u = self.src_u(x)?;
                let v2 = self.tmp();
                self.emit(format!(
                    "{v2} = OpExtInst %v2float %glsl UnpackHalf2x16 {u}"
                ));
                for c in 0..2 {
                    let f = self.tmp();
                    self.emit(format!("{f} = OpCompositeExtract %float {v2} {c}"));
                    comps.push(Some(f));
                }
            }
        } else {
            for x in &srcs {
                comps.push(if is_off(x) {
                    None
                } else {
                    Some(self.src_f(x)?)
                });
            }
        }
        comps.resize(4, None);
        comps.truncate(4);
        let v = self.tmp();
        let name = if tgt == "pos0" {
            "%out_pos".to_string()
        } else if let Some(n) = tgt.strip_prefix("param") {
            let n: u32 = n
                .parse()
                .map_err(|_| Unsupported(format!("export {tgt}")))?;
            format!("%out_param{n}")
        } else {
            return Err(Unsupported(format!("export {tgt}")));
        };
        self.vsms.outputs.insert(name.clone(), tgt);
        let (old, sel) = (self.tmp(), self.tmp());
        self.emit(format!("{old} = OpLoad %v4float {name}"));
        let parts: Vec<&str> = comps
            .iter()
            .map(|c| c.as_deref().unwrap_or("%f0"))
            .collect();
        self.emit(format!(
            "{v} = OpCompositeConstruct %v4float {}",
            parts.join(" ")
        ));
        let act = self.active_b();
        self.emit(format!("{sel} = OpSelect %v4float {act} {v} {old}"));
        self.emit(format!("OpStore {name} {sel}"));
        Ok(())
    }

    /// pos1..pos3 of a vertex shader: the misc vector (Layer, ViewportIndex) or clip/cull distances.
    fn vs_pos_export(&mut self, tgt: &str, srcs: &[&Operand]) -> Result<(), Unsupported> {
        if srcs.iter().all(|x| is_off(x)) {
            return Ok(());
        }
        let pidx: u32 = tgt[3..]
            .parse()
            .map_err(|_| Unsupported(format!("export {tgt}")))?;
        let act = self.active_b();
        if pidx == 1 && !self.vsms.pos_misc.is_empty() {
            // GFX9+ misc vector at pos1: z[10:0] = Layer, z[19:16] = ViewportIndex.
            if srcs.len() >= 3 && !is_off(srcs[2]) {
                let z = self.src_u(srcs[2])?;
                if self.vsms.pos_misc.contains(&4) {
                    self.vsms.uses_layer = true;
                    let [lu, li, old, sel] = std::array::from_fn(|_| self.tmp());
                    let m = self.cu(0x7FF);
                    self.emit(format!("{lu} = OpBitwiseAnd %uint {z} {m}"));
                    self.emit(format!("{li} = OpBitcast %int {lu}"));
                    self.emit(format!("{old} = OpLoad %int %out_layer"));
                    self.emit(format!("{sel} = OpSelect %int {act} {li} {old}"));
                    self.emit(format!("OpStore %out_layer {sel}"));
                }
                if self.vsms.pos_misc.contains(&5) {
                    self.vsms.uses_viewport = true;
                    let [vs, vu, vi, old, sel] = std::array::from_fn(|_| self.tmp());
                    let c16 = self.cu(16);
                    self.emit(format!("{vs} = OpShiftRightLogical %uint {z} {c16}"));
                    let cf = self.cu(0xF);
                    self.emit(format!("{vu} = OpBitwiseAnd %uint {vs} {cf}"));
                    self.emit(format!("{vi} = OpBitcast %int {vu}"));
                    self.emit(format!("{old} = OpLoad %int %out_viewport"));
                    self.emit(format!("{sel} = OpSelect %int {act} {vi} {old}"));
                    self.emit(format!("OpStore %out_viewport {sel}"));
                }
            }
            return Ok(());
        }
        let Some(mapping) = self.vsms.pos_map.get(&pidx).cloned() else {
            return Ok(());
        };
        for (comp, (kind, idx)) in mapping {
            let Some(x) = srcs.get(comp as usize) else {
                continue;
            };
            if is_off(x) {
                continue;
            }
            let fval = self.src_f(x)?;
            let var = if kind == Dist::Clip {
                self.vsms.uses_clip = true;
                "%out_clip"
            } else {
                self.vsms.uses_cull = true;
                "%out_cull"
            };
            let [ptr, old, sel] = std::array::from_fn(|_| self.tmp());
            let ci = self.cu(idx);
            self.emit(format!(
                "{ptr} = OpAccessChain %_ptr_Output_float {var} {ci}"
            ));
            self.emit(format!("{old} = OpLoad %float {ptr}"));
            self.emit(format!("{sel} = OpSelect %float {act} {fval} {old}"));
            self.emit(format!("OpStore {ptr} {sel}"));
        }
        Ok(())
    }

    fn ms_has(&mut self, var: &str, act: &str) {
        let (h, s) = (self.tmp(), self.tmp());
        self.emit(format!("{h} = OpLoad %bool {var}"));
        self.emit(format!("{s} = OpLogicalOr %bool {h} {act}"));
        self.emit(format!("OpStore {var} {s}"));
    }

    /// NGG export in a mesh shader (`ms_export`): thread t exports vertex t (pos/param) and primitive t (prim).
    /// Exports whose operands are all `off` are the dummy exports of a wave with no vertices: they write nothing.
    fn ms_export(&mut self, tgt: &str, srcs: &[&Operand], compr: bool) -> Result<(), Unsupported> {
        if srcs.iter().all(|x| is_off(x)) {
            return Ok(());
        }
        let act = self.active_b();
        if tgt == "prim" {
            // Packed: v0 [8:0], v1 [18:10], v2 [28:20], null primitive [31].
            let u = self.src_u(srcs[0])?;
            let (old, sel) = (self.tmp(), self.tmp());
            self.emit(format!("{old} = OpLoad %uint %ms_prim"));
            self.emit(format!("{sel} = OpSelect %uint {act} {u} {old}"));
            self.emit(format!("OpStore %ms_prim {sel}"));
            self.ms_has("%ms_has_prim", &act);
            return Ok(());
        }
        if tgt.starts_with("pos") && tgt != "pos0" {
            if compr {
                return Err(Unsupported("mesh compressed export".into()));
            }
            let pidx: u32 = tgt[3..]
                .parse()
                .map_err(|_| Unsupported(format!("mesh export {tgt}")))?;
            let Some(mapping) = self.vsms.pos_map.get(&pidx).cloned() else {
                return Ok(());
            };
            let mut wrote = false;
            for (comp, (kind, idx)) in mapping {
                let Some(x) = srcs.get(comp as usize) else {
                    continue;
                };
                if is_off(x) {
                    continue;
                }
                let fval = self.src_f(x)?;
                let var = if kind == Dist::Clip {
                    self.vsms.uses_clip = true;
                    "%ms_clip"
                } else {
                    self.vsms.uses_cull = true;
                    "%ms_cull_dist"
                };
                let [ptr, old, sel] = std::array::from_fn(|_| self.tmp());
                let ci = self.cu(idx);
                self.emit(format!(
                    "{ptr} = OpAccessChain %_ptr_Function_float {var} {ci}"
                ));
                self.emit(format!("{old} = OpLoad %float {ptr}"));
                self.emit(format!("{sel} = OpSelect %float {act} {fval} {old}"));
                self.emit(format!("OpStore {ptr} {sel}"));
                wrote = true;
            }
            if wrote {
                self.ms_has("%ms_has_vtx", &act);
            }
            return Ok(());
        }
        let param = tgt.strip_prefix("param").map(|n| {
            n.parse::<u32>()
                .map_err(|_| Unsupported(format!("mesh export {tgt}")))
        });
        if !(tgt == "pos0" || param.is_some()) {
            return Err(Unsupported(format!("mesh export {tgt}")));
        }
        if compr {
            return Err(Unsupported("mesh compressed export".into()));
        }
        let mut comps = Vec::new();
        for x in srcs {
            comps.push(if is_off(x) {
                "%f0".to_string()
            } else {
                self.src_f(x)?
            });
        }
        comps.resize(4, "%f0".into());
        let v = self.tmp();
        self.emit(format!(
            "{v} = OpCompositeConstruct %v4float {}",
            comps[..4].join(" ")
        ));
        let var = match param {
            None => "%ms_pos".to_string(),
            Some(n) => {
                let n = n?;
                self.vsms.ms_params.insert(n);
                format!("%ms_param{n}")
            }
        };
        let (old, sel) = (self.tmp(), self.tmp());
        self.emit(format!("{old} = OpLoad %v4float {var}"));
        self.emit(format!("{sel} = OpSelect %v4float {act} {v} {old}"));
        self.emit(format!("OpStore {var} {sel}"));
        self.ms_has("%ms_has_vtx", &act);
        Ok(())
    }
}
