//! The 16-bit integer VALU ops on register halves: `v_lshrrev_b16` ... `v_min_i16` and the VOP3-only
//! `v_add_nc_u16` family (port of that branch of `Gen._insn` in `tools/rdna2spirv.py`).

use super::{File, Gen, Unsupported};
use crate::ir::{Insn, Kind};

/// The ops this file translates.
pub(super) fn is_int16(op: &str) -> bool {
    matches!(
        op,
        "v_lshrrev_b16"
            | "v_lshlrev_b16"
            | "v_ashrrev_i16"
            | "v_add_u16"
            | "v_sub_u16"
            | "v_mul_lo_u16"
            | "v_max_u16"
            | "v_min_u16"
            | "v_max_i16"
            | "v_min_i16"
            | "v_add_nc_u16"
            | "v_sub_nc_u16"
            | "v_add_nc_i16"
            | "v_sub_nc_i16"
    )
}

impl Gen {
    /// 16-bit integer ops on the low halves (op_sel picks high halves in the VOP3 form). The opsel-capable VOP3
    /// (`_e64`) forms keep the destination's high half; the VOP2 (`_e32`) forms define the whole register (Mesa
    /// ACO can_use_opsel). `v_add_nc_*16` / `v_sub_nc_*16` are the VOP3-only GFX10 names.
    pub(super) fn int16(&mut self, ins: &Insn, op: &str) -> Result<(), Unsupported> {
        let a = &ins.args;
        let mods = &ins.mods;
        let (op, forced_e64) = match op {
            "v_add_nc_u16" => ("v_add_u16", true),
            "v_sub_nc_u16" => ("v_sub_u16", true),
            "v_add_nc_i16" => ("v_add_i16", true),
            "v_sub_nc_i16" => ("v_sub_i16", true),
            o => (o, false),
        };
        // VOP3 has bits [31:26] = 0b110101 (0x35) and is at least 8 bytes; LLVM prints it without `_e64`.
        let e64 = forced_e64
            || ins.op.ends_with("_e64")
            || ins
                .enc
                .as_ref()
                .is_some_and(|e| e.len() >= 8 && e[3] >> 2 == 0x35);
        let mut sb = vec![0u32; 3];
        if let Some(sel) = mods.iter().find_map(|m| m.strip_prefix("op_sel:")) {
            let v: Vec<u32> = sel
                .trim_start_matches('[')
                .trim_end_matches(']')
                .split(',')
                .map(|x| x.trim().parse().unwrap_or(0))
                .collect();
            for (i, b) in v.into_iter().take(3).enumerate() {
                sb[i] = b;
            }
        }
        if !e64 && sb != [0, 0, 0] {
            return Err(Unsupported(format!("{op} op_sel")));
        }
        let mut r = self.tmp();
        match op {
            "v_lshrrev_b16" | "v_lshlrev_b16" | "v_ashrrev_i16" => {
                let s0 = self.src_u(&a[1])?;
                let x = self.u16_half(&s0, sb[0] != 0);
                let sh = self.tmp();
                let c = self.cu(15);
                self.emit(format!("{sh} = OpBitwiseAnd %uint {x} {c}"));
                let s1 = self.src_u(&a[2])?;
                if op == "v_ashrrev_i16" {
                    let yi = self.i16_half(&s1, sb[1] != 0);
                    let ri = self.tmp();
                    self.emit(format!("{ri} = OpShiftRightArithmetic %int {yi} {sh}"));
                    self.emit(format!("{r} = OpBitcast %uint {ri}"));
                } else {
                    let y = self.u16_half(&s1, sb[1] != 0);
                    let k = if op == "v_lshrrev_b16" { "OpShiftRightLogical" } else { "OpShiftLeftLogical" };
                    self.emit(format!("{r} = {k} %uint {y} {sh}"));
                }
            }
            "v_add_i16" | "v_sub_i16" | "v_max_i16" | "v_min_i16" => {
                let s0 = self.src_u(&a[1])?;
                let xi = self.i16_half(&s0, sb[0] != 0);
                let s1 = self.src_u(&a[2])?;
                let yi = self.i16_half(&s1, sb[1] != 0);
                let ri = self.tmp();
                match op {
                    "v_add_i16" => self.emit(format!("{ri} = OpIAdd %int {xi} {yi}")),
                    "v_sub_i16" => self.emit(format!("{ri} = OpISub %int {xi} {yi}")),
                    _ => {
                        let f = if op.contains("max") { "SMax" } else { "SMin" };
                        self.emit(format!("{ri} = OpExtInst %int %glsl {f} {xi} {yi}"));
                    }
                }
                self.emit(format!("{r} = OpBitcast %uint {ri}"));
            }
            _ => {
                let s0 = self.src_u(&a[1])?;
                let x = self.u16_half(&s0, sb[0] != 0);
                let s1 = self.src_u(&a[2])?;
                let y = self.u16_half(&s1, sb[1] != 0);
                match op {
                    "v_add_u16" => self.emit(format!("{r} = OpIAdd %uint {x} {y}")),
                    "v_sub_u16" => self.emit(format!("{r} = OpISub %uint {x} {y}")),
                    "v_mul_lo_u16" => self.emit(format!("{r} = OpIMul %uint {x} {y}")),
                    _ => {
                        let f = if op.contains("max") { "UMax" } else { "UMin" };
                        self.emit(format!("{r} = OpExtInst %uint %glsl {f} {x} {y}"));
                    }
                }
            }
        }
        if mods.iter().any(|m| m == "clamp") {
            // VOP3 clamp saturates the add/sub (docs/design.md, "Integer clamp"); other 16-bit ops are refused.
            if matches!(op, "v_add_i16" | "v_sub_i16") {
                let sat = self.tmp();
                let (lo, hi) = (self.cu(0xFFFF_8000), self.cu(0x7FFF));
                self.emit(format!("{sat} = OpExtInst %uint %glsl SClamp {r} {lo} {hi}"));
                r = sat;
            } else if !matches!(op, "v_add_u16" | "v_sub_u16") {
                return Err(Unsupported(format!("{op} clamp")));
            }
            if matches!(op, "v_add_u16" | "v_sub_u16") {
                let (ov, sat) = (self.tmp(), self.tmp());
                let c = self.cu(0xFFFF);
                self.emit(format!("{ov} = OpUGreaterThan %bool {r} {c}"));
                let v = self.cu(if op.contains("sub") { 0 } else { 0xFFFF });
                self.emit(format!("{sat} = OpSelect %uint {ov} {v} {r}"));
                r = sat;
            }
        }
        let lo = self.tmp();
        let c = self.cu(0xFFFF);
        self.emit(format!("{lo} = OpBitwiseAnd %uint {r} {c}"));
        if e64 && sb[2] != 0 {
            // op_sel destination bit: the result goes to the high half, the low half is kept.
            let Kind::Vgpr { r: dr, .. } = a[0].kind else {
                return Err(Unsupported("op_sel destination".into()));
            };
            let [old, keep, sh16, v] = std::array::from_fn(|_| self.tmp());
            let cur = self.load_reg(File::Vgpr, dr);
            self.emit(format!("{old} = OpCopyObject %uint {cur}"));
            let c = self.cu(0xFFFF);
            self.emit(format!("{keep} = OpBitwiseAnd %uint {old} {c}"));
            let c = self.cu(16);
            self.emit(format!("{sh16} = OpShiftLeftLogical %uint {lo} {c}"));
            self.emit(format!("{v} = OpBitwiseOr %uint {keep} {sh16}"));
            self.dst(&a[0], &v)
        } else if e64 {
            self.write_lo16(&a[0], &lo)
        } else {
            self.dst(&a[0], &lo)
        }
    }

    /// `v_xnor_b32`: !(S0 ^ S1).
    pub(super) fn xnor(&mut self, a: &[crate::ir::Operand]) -> Result<(), Unsupported> {
        let x = self.src_u(&a[1])?;
        let y = self.src_u(&a[2])?;
        let (t, r) = (self.tmp(), self.tmp());
        self.emit(format!("{t} = OpBitwiseXor %uint {x} {y}"));
        self.emit(format!("{r} = OpNot %uint {t}"));
        self.dst(&a[0], &r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_line;

    fn run(line: &str) -> Result<String, Unsupported> {
        let mut g = Gen::new("ps", false, false);
        let ins = parse_line(line).expect("parses");
        g.semantics(&ins)?;
        Ok(g.body.join("\n"))
    }

    /// VOP2 defines the whole register; the VOP3 form (opsel-capable) keeps the high half.
    #[test]
    fn vop2_writes_the_register_vop3_keeps_the_high_half() {
        let vop2 = run("v_lshrrev_b16_e32 v1, 4, v2 ; encoding: [0x84,0x04,0x02,0x58]").unwrap();
        assert!(vop2.contains("OpShiftRightLogical"), "{vop2}");
        assert!(!vop2.contains("OpCopyObject"), "{vop2}");
        let vop3 = run("v_add_nc_u16 v1, v2, v3 ; encoding: [0x01,0x00,0x03,0xd7,0x02,0x07,0x02,0x00]").unwrap();
        assert!(vop3.contains("OpIAdd %uint"), "{vop3}");
        assert!(vop3.contains("OpCopyObject"), "{vop3}");
        let hi = run("v_add_nc_u16 v1, v2, v3 op_sel:[1,0,1] ; encoding: [0x01,0x48,0x03,0xd7,0x02,0x07,0x02,0x00]")
            .unwrap();
        assert!(hi.contains("OpShiftLeftLogical"), "{hi}");
    }

    #[test]
    fn xnor_is_not_of_xor() {
        let b = run("v_xnor_b32_e32 v1, v2, v3 ; encoding: [0x02,0x07,0x02,0x3c]").unwrap();
        assert!(b.contains("OpBitwiseXor") && b.contains("OpNot"), "{b}");
    }
}
