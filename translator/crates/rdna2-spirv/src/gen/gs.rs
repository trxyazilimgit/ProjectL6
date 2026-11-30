//! The legacy (merged ES/GS) geometry shader on LDS rings: ports of `Gen.gs_when_active`, `Gen.gs_ds`,
//! `Gen.gs_emit` and the GS branch of `s_sendmsg` in `tools/rdna2spirv.py`.
//!
//! Inputs: input vertex i sits at the dword offset the system VGPRs give (v0 lo/hi, v1 lo); the entry sets them to
//! 64*i, so an LDS read at byte address A + offset is vertex A >> 8, dword ((offset/4) mod 64) = 4*reg + comp of
//! the GS input signature register. Outputs: every LDS write goes to the per-lane GSVS area: emitted vertex k is
//! dwords [k*4*nreg, (k+1)*4*nreg), dword = 4*reg + comp of the output signature. EMIT copies slot <emit count>
//! to the outputs and emits; CUT ends the strip.

use super::{Gen, Unsupported};
use crate::ir::{Kind, Operand};

/// The GS signature and limits (`Gen.gs`).
#[derive(Clone, Debug, Default)]
pub struct GsInfo {
    /// Input registers with their system value (1 = position).
    pub ins: Vec<(u32, u32)>,
    /// Output registers with their system value.
    pub outs: Vec<(u32, u32)>,
    /// Output registers per emitted vertex (highest output register + 1).
    pub nreg: u32,
    /// Emitted vertices (the number of `GS_OP_EMIT` messages).
    pub maxv: u32,
}

const GS_VTX_DW: i128 = 64;

/// The input variable of register `r` with system value `sv`.
pub fn gs_in_var(r: u32, sv: u32) -> String {
    if sv == 1 {
        "%gs_in_pos".into()
    } else {
        format!("%gs_in{r}")
    }
}

/// The output variable of register `r` with system value `sv`.
pub fn gs_out_var(r: u32, sv: u32) -> String {
    if sv == 1 {
        "%gs_out_pos".into()
    } else {
        format!("%gs_out{r}")
    }
}

impl Gen {
    fn gs_info(&self) -> GsInfo {
        self.vsms.gs.clone().expect("GS signature")
    }

    fn gs_when_active(&mut self, instr: &str) {
        let act = self.active_b();
        let (d, e) = (self.tmp() + "_do", self.tmp() + "_end");
        self.emit(format!("OpSelectionMerge {e} None"));
        self.emit(format!("OpBranchConditional {act} {d} {e}"));
        self.emit(format!("{d} = OpLabel"));
        self.emit(instr.to_string());
        self.emit(format!("OpBranch {e}"));
        self.emit(format!("{e} = OpLabel"));
    }

    /// `s_sendmsg` in a geometry shader.
    pub(super) fn gs_sendmsg(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let Some(x) = a.first() else {
            return Ok(());
        };
        let t = x.text().to_string();
        if t.contains("GS_OP_EMIT") {
            self.gs_emit(t.contains("GS_OP_EMIT_CUT"));
        } else if t.contains("GS_OP_CUT") {
            self.gs_when_active("OpEndPrimitive");
        } else if !t.contains("MSG_GS_DONE") {
            return Err(Unsupported(format!("gs sendmsg {t}")));
        }
        Ok(())
    }

    /// LDS reads of the input ring and writes to the output staging (`gs_ds`).
    pub(super) fn gs_ds(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let gs = self.gs_info();
        let nreg = gs.nreg;
        let mi = super::lds::mod_int;
        if matches!(
            op,
            "ds_read_b32" | "ds_read_b64" | "ds_read2_b32" | "ds_read_b128" | "ds_read_b96"
        ) {
            let dws: Vec<i128> = if op == "ds_read2_b32" {
                vec![mi(mods, "offset0", 0)?, mi(mods, "offset1", 0)?]
            } else {
                let n = match op {
                    "ds_read_b32" => 1,
                    "ds_read_b64" => 2,
                    "ds_read_b96" => 3,
                    _ => 4,
                };
                let base = mi(mods, "offset", 0)?;
                if base % 4 != 0 {
                    return Err(Unsupported("gs lds read alignment".into()));
                }
                (0..n).map(|k| base / 4 + k).collect()
            };
            let addr = self.src_u(&a[1])?;
            let vtx = self.tmp();
            let c8 = self.cu(8);
            self.emit(format!("{vtx} = OpShiftRightLogical %uint {addr} {c8}"));
            let Kind::Vgpr { r: d0, .. } = a[0].kind else {
                return Err(Unsupported(format!("{op} destination")));
            };
            for (k, dw) in dws.into_iter().enumerate() {
                let dw = dw.rem_euclid(GS_VTX_DW) as u32;
                let (reg, comp) = (dw / 4, dw % 4);
                let val = match gs.ins.iter().find(|(r, _)| *r == reg) {
                    Some(&(_, sv)) => {
                        let var = gs_in_var(reg, sv);
                        let [pp, v4, c] = std::array::from_fn(|_| self.tmp());
                        self.emit(format!("{pp} = OpAccessChain %_ptr_Input_v4 {var} {vtx}"));
                        self.emit(format!("{v4} = OpLoad %v4float {pp}"));
                        self.emit(format!("{c} = OpCompositeExtract %float {v4} {comp}"));
                        self.tou(&c)
                    }
                    None => self.cu(0),
                };
                self.dst(&Operand::vgpr(d0 + k as u32), &val)?;
            }
            return Ok(());
        }
        if matches!(op, "ds_write_b32" | "ds_write2_b32" | "ds_write_b64") {
            let items: Vec<(i128, Operand)> = match op {
                "ds_write2_b32" => vec![
                    (mi(mods, "offset0", 0)?, a[1].clone()),
                    (mi(mods, "offset1", 0)?, a[2].clone()),
                ],
                "ds_write_b64" => {
                    let base = mi(mods, "offset", 0)?.div_euclid(4);
                    let Kind::Vgpr { r, .. } = a[1].kind else {
                        return Err(Unsupported(format!("{op} data")));
                    };
                    vec![(base, Operand::vgpr(r)), (base + 1, Operand::vgpr(r + 1))]
                }
                _ => vec![(mi(mods, "offset", 0)?.div_euclid(4), a[1].clone())],
            };
            for (dw, src) in items {
                let per = i128::from(4 * nreg);
                let (slot, rem) = (dw.div_euclid(per), dw.rem_euclid(per));
                if slot >= i128::from(gs.maxv) {
                    return Err(Unsupported("gs output slot".into()));
                }
                let (slot, rem) = (slot as u32, rem as u32);
                let (reg, comp) = (rem / 4, rem % 4);
                let u = self.src_u(&src)?;
                let v = self.tof(&u);
                let [pp, old, new, sel] = std::array::from_fn(|_| self.tmp());
                let c = self.cu(slot * nreg + reg);
                self.emit(format!("{pp} = OpAccessChain %_ptr_Function_v4_gs %gs_stage {c}"));
                self.emit(format!("{old} = OpLoad %v4float {pp}"));
                self.emit(format!("{new} = OpCompositeInsert %v4float {v} {old} {comp}"));
                let act = self.active_b();
                self.emit(format!("{sel} = OpSelect %v4float {act} {new} {old}"));
                self.emit(format!("OpStore {pp} {sel}"));
            }
            return Ok(());
        }
        Err(Unsupported(format!("{op} in gs")))
    }

    fn gs_emit(&mut self, end_primitive: bool) {
        let gs = self.gs_info();
        let act = self.active_b();
        let (d, e) = (self.tmp() + "_do", self.tmp() + "_end");
        self.emit(format!("OpSelectionMerge {e} None"));
        self.emit(format!("OpBranchConditional {act} {d} {e}"));
        self.emit(format!("{d} = OpLabel"));
        let (k, base) = (self.tmp(), self.tmp());
        self.emit(format!("{k} = OpLoad %uint %gs_emitted"));
        let cn = self.cu(gs.nreg);
        self.emit(format!("{base} = OpIMul %uint {k} {cn}"));
        for &(reg, sv) in &gs.outs {
            let [i, pp, v] = std::array::from_fn(|_| self.tmp());
            let cr = self.cu(reg);
            self.emit(format!("{i} = OpIAdd %uint {base} {cr}"));
            self.emit(format!("{pp} = OpAccessChain %_ptr_Function_v4_gs %gs_stage {i}"));
            self.emit(format!("{v} = OpLoad %v4float {pp}"));
            self.emit(format!("OpStore {} {v}", gs_out_var(reg, sv)));
        }
        self.emit("OpEmitVertex".to_string());
        if end_primitive {
            self.emit("OpEndPrimitive".to_string());
        }
        let k2 = self.tmp();
        let c1 = self.cu(1);
        self.emit(format!("{k2} = OpIAdd %uint {k} {c1}"));
        self.emit(format!("OpStore %gs_emitted {k2}"));
        self.emit(format!("OpBranch {e}"));
        self.emit(format!("{e} = OpLabel"));
    }
}
