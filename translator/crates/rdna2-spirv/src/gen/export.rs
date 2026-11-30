//! `exp`: a port of `Gen.export` in `tools/rdna2spirv.py`, for every stage that exports (PS colour and depth, VS
//! position, clip/cull distances, layer/viewport and parameters). Mesh-shader exports (`ms_export`) are not
//! ported here.
//!
//! The export state (`outputs`, `partial_color_outputs`, `writes_depth`, the VS position layout, ...) lives in
//! [`Exports`], one field of `Gen`, so stages that share `exp` share it too.

use super::{Gen, Unsupported};
use crate::ir::{base_op, Insn, Kind, Operand};
use indexmap::IndexMap;
use std::collections::{BTreeMap, BTreeSet};

/// What the exports of a program wrote, and what they need from the stage (`Gen.outputs` and friends).
#[derive(Clone, Debug, Default)]
pub struct Exports {
    /// Output variables in order of first export -> their export target (`outputs`: `%out_mrt0` -> `mrt0`).
    pub outputs: IndexMap<String, String>,
    /// Colour outputs some export leaves components of (`partial_color_outputs`): initialised to zero.
    pub partial_color_outputs: BTreeSet<String>,
    /// PS: `exp mrtz` wrote a depth (`writes_depth`).
    pub writes_depth: bool,
    /// PS: the declared SV_Target indices in order (OSG1); export k goes to the k-th (`mrt_targets`).
    pub mrt_targets: Vec<u32>,
    /// PS: EXEC can change after a `vm` or colour export, so EXEC at those is kept (`vm_latch`).
    pub vm_latch: bool,
    /// PS with `vm_latch`: the colour targets whose export EXEC is kept, in order of first export (`col_latched`).
    pub col_latched: Vec<String>,
    /// VS: position export index -> component -> (`"clip"` or `"cull"`, distance index) (`pos_map`).
    pub pos_map: BTreeMap<u32, BTreeMap<u32, (String, u32)>>,
    /// VS: what the misc vector at pos1 carries (4 = layer, 5 = viewport index) (`pos_misc`).
    pub pos_misc: BTreeSet<u32>,
    /// VS: clip distances declared (`clip_count`).
    pub clip_count: u32,
    /// VS: cull distances declared (`cull_count`).
    pub cull_count: u32,
    /// VS: a clip distance was exported (`uses_clip`).
    pub uses_clip: bool,
    /// VS: a cull distance was exported (`uses_cull`).
    pub uses_cull: bool,
    /// VS: the layer was exported (`uses_layer`).
    pub uses_layer: bool,
    /// VS: the viewport index was exported (`uses_viewport`).
    pub uses_viewport: bool,
}

fn is_off(x: &Operand) -> bool {
    matches!(&x.kind, Kind::Special(t) if t == "off")
}

/// An `exp` to a colour target (mrt0-mrt7; not mrtz, null or a position / parameter) (`is_color_export`).
pub fn is_color_export(ins: &Insn) -> bool {
    base_op(&ins.op) == "exp"
        && export_target(ins).is_some_and(|t| {
            t.strip_prefix("mrt")
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        })
}

/// The target of an `exp` (its first operand when that is a target or a special word).
fn export_target(ins: &Insn) -> Option<&str> {
    match ins.args.first().map(|a| &a.kind) {
        Some(Kind::Target(t) | Kind::Special(t)) => Some(t),
        _ => None,
    }
}

impl Gen {
    /// `exp` (`export`).
    pub(super) fn export(&mut self, ins: &Insn) -> Result<(), Unsupported> {
        let a = &ins.args;
        let mut tgt = export_target(ins).map(str::to_string);
        let has = |m: &str| ins.mods.iter().any(|x| x == m);
        if self.exp.vm_latch && has("vm") {
            let act = self.active_b();
            self.emit(format!("OpStore %vm_mask {act}"));
            self.emit("OpStore %vm_set %true");
        }
        if self.exp.vm_latch && is_color_export(ins) {
            let t = tgt.clone().expect("colour target");
            if !self.exp.col_latched.contains(&t) {
                self.exp.col_latched.push(t.clone());
            }
            let act = self.active_b();
            self.emit(format!("OpStore %col_mask_{t} {act}"));
            self.emit(format!("OpStore %col_set_{t} %true"));
        }
        let Some(t) = tgt.clone().filter(|t| t != "null") else {
            return Ok(());
        };
        if self.stage == "ms" {
            return Err(Unsupported("rust: mesh export".into()));
        }
        if t.starts_with("pos") && t != "pos0" && self.stage == "vs" {
            return self.export_pos_misc(&t, a);
        }
        if t == "mrtz" && self.stage == "ps" {
            // Depth: x of an uncompressed export; a compressed mrtz never holds Z, and x off exports none.
            let x = a.get(1);
            if has("compr") || x.map_or(true, is_off) {
                return Ok(());
            }
            self.exp.writes_depth = true;
            let (old, sel) = (self.tmp(), self.tmp());
            self.emit(format!("{old} = OpLoad %float %out_depth"));
            let act = self.active_b();
            let v = self.src_f(x.expect("depth"))?;
            self.emit(format!("{sel} = OpSelect %float {act} {v} {old}"));
            self.emit("OpStore %out_depth ".to_string() + &sel);
            return Ok(());
        }
        let srcs = &a[1.min(a.len())..a.len().min(5)];
        let mut comps: Vec<Option<String>> = Vec::new();
        if has("compr") {
            // Two registers of two f16 each; LLVM lists each twice, so the pair is slots 1 and 3.
            let regs: Vec<&Operand> = if srcs.len() >= 3 {
                vec![&srcs[0], &srcs[2]]
            } else {
                srcs.iter().take(1).collect()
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
            for x in srcs {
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
        let name = if t == "pos0" {
            "%out_pos".to_string()
        } else if let (Some(n), "vs") = (t.strip_prefix("param"), self.stage.as_str()) {
            let n: u32 = n.parse().map_err(|_| Unsupported(format!("export {t}")))?;
            format!("%out_param{n}")
        } else if t.starts_with("mrt") && t != "mrtz" && self.stage == "ps" {
            // Colour exports are packed: exp mrtK writes the K-th declared SV_Target.
            let k: usize = t[3..]
                .parse()
                .map_err(|_| Unsupported(format!("export {t}")))?;
            let mt = &self.exp.mrt_targets;
            if !mt.is_empty() && k >= mt.len() {
                return Err(Unsupported(format!(
                    "export mrt{k} past the {} declared SV_Target outputs",
                    mt.len()
                )));
            }
            let rt = if mt.is_empty() { k as u32 } else { mt[k] };
            tgt = Some(format!("mrt{rt}"));
            format!("%out_mrt{rt}")
        } else if t.starts_with("pos") {
            return Ok(());
        } else {
            return Err(Unsupported(format!("export {t}")));
        };
        let tgt = tgt.expect("target");
        self.exp.outputs.insert(name.clone(), tgt.clone());
        let (old, sel) = (self.tmp(), self.tmp());
        self.emit(format!("{old} = OpLoad %v4float {name}"));
        if self.stage == "ps" && tgt.starts_with("mrt") && comps.iter().any(Option::is_none) {
            // EN gates each component: keep the previous export in off slots.
            self.exp.partial_color_outputs.insert(name.clone());
            for (i, comp) in comps.iter_mut().enumerate() {
                if comp.is_none() {
                    let c = self.tmp();
                    self.emit(format!("{c} = OpCompositeExtract %float {old} {i}"));
                    *comp = Some(c);
                }
            }
        }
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

    /// VS `exp pos1..3`: clip and cull distances, or the misc vector's layer and viewport index.
    fn export_pos_misc(&mut self, t: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let srcs = &a[1.min(a.len())..a.len().min(5)];
        if srcs.iter().all(is_off) {
            return Ok(());
        }
        let pidx: u32 = t[3..]
            .parse()
            .map_err(|_| Unsupported(format!("export {t}")))?;
        let act = self.active_b();
        if pidx == 1 && !self.exp.pos_misc.is_empty() {
            // GFX9+ misc vector at pos1: z[10:0] = Layer, z[19:16] = ViewportIndex.
            if srcs.len() >= 3 && !is_off(&srcs[2]) {
                let z = self.src_u(&srcs[2])?;
                if self.exp.pos_misc.contains(&4) {
                    self.exp.uses_layer = true;
                    let [lu, li, old, sel] = std::array::from_fn(|_| self.tmp());
                    let m = self.cu(0x7FF);
                    self.emit(format!("{lu} = OpBitwiseAnd %uint {z} {m}"));
                    self.emit(format!("{li} = OpBitcast %int {lu}"));
                    self.emit(format!("{old} = OpLoad %int %out_layer"));
                    self.emit(format!("{sel} = OpSelect %int {act} {li} {old}"));
                    self.emit(format!("OpStore %out_layer {sel}"));
                }
                if self.exp.pos_misc.contains(&5) {
                    self.exp.uses_viewport = true;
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
        let Some(mapping) = self.exp.pos_map.get(&pidx).cloned() else {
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
            let var = if kind == "clip" {
                self.exp.uses_clip = true;
                "%out_clip"
            } else {
                self.exp.uses_cull = true;
                "%out_cull"
            };
            let [ptr, old, sel] = std::array::from_fn(|_| self.tmp());
            let c = self.cu(idx);
            self.emit(format!(
                "{ptr} = OpAccessChain %_ptr_Output_float {var} {c}"
            ));
            self.emit(format!("{old} = OpLoad %float {ptr}"));
            self.emit(format!("{sel} = OpSelect %float {act} {fval} {old}"));
            self.emit(format!("OpStore {ptr} {sel}"));
        }
        Ok(())
    }
}

/// Whether some path writes EXEC after an `exp ... vm` or after a colour export (`exec_changes_after_vm`): only
/// then does a PS need EXEC at those exports kept.
pub fn exec_changes_after_vm(blocks: &[&[Insn]], succ: &[Vec<usize>]) -> bool {
    let is_end = |op: &str| op == "s_endpgm" || crate::cfg::BRANCHES.contains(&op);
    let mut after: Vec<usize> = Vec::new();
    for (n, blk) in blocks.iter().enumerate() {
        let mut seen_vm = false;
        for ins in blk.iter() {
            let op = base_op(&ins.op);
            if is_end(op) {
                break;
            }
            if seen_vm && crate::translate::writes_exec(ins) {
                return true;
            }
            if op == "exp" && (ins.mods.iter().any(|m| m == "vm") || is_color_export(ins)) {
                seen_vm = true;
            }
        }
        if seen_vm {
            after.extend(succ[n].iter().copied());
        }
    }
    let mut reached = BTreeSet::new();
    while let Some(n) = after.pop() {
        if n >= blocks.len() || !reached.insert(n) {
            continue;
        }
        for ins in blocks[n] {
            let op = base_op(&ins.op);
            if is_end(op) {
                break;
            }
            if crate::translate::writes_exec(ins) {
                return true;
            }
        }
        after.extend(succ[n].iter().copied());
    }
    false
}
