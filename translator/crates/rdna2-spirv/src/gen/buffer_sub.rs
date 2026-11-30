//! Port of `Gen.buffer_sub`: the d16 8/16-bit MUBUF loads and the 8/16-bit stores (`BUFFER_SUB16`).

use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};

/// (bytes, store, signed, half: None for a whole register) of a `BUFFER_SUB16` op.
pub(super) fn buffer_sub16(op: &str) -> Option<(u32, bool, bool, Option<u32>)> {
    Some(match op {
        "buffer_load_ubyte_d16" => (1, false, false, Some(0)),
        "buffer_load_ubyte_d16_hi" => (1, false, false, Some(1)),
        "buffer_load_sbyte_d16" => (1, false, true, Some(0)),
        "buffer_load_sbyte_d16_hi" => (1, false, true, Some(1)),
        "buffer_load_short_d16" => (2, false, false, Some(0)),
        "buffer_load_short_d16_hi" => (2, false, false, Some(1)),
        "buffer_store_byte" => (1, true, false, None),
        "buffer_store_byte_d16_hi" => (1, true, false, Some(1)),
        "buffer_store_short" => (2, true, false, None),
        "buffer_store_short_d16_hi" => (2, true, false, Some(1)),
        _ => return None,
    })
}

impl Gen {
    /// `buffer_sub`.
    pub(super) fn buffer_sub(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        if mods.iter().any(|m| m == "lds" || m == "tfe") {
            return Err(Unsupported(format!("{op} form")));
        }
        let (nbytes, store, signed, half) = buffer_sub16(op).expect("BUFFER_SUB16 op");
        let Kind::Vgpr { r: vr, n: 1 } = a[0].kind else {
            return Err(Unsupported(format!("{op} data")));
        };
        let acc = self.buffer_address_fmt(a, mods, Some(if nbytes == 1 { 1 } else { 7 }))?;
        let (addr, in_b, step) = (acc.addr.clone(), acc.in_b.clone(), acc.step.clone());
        let old = self.load_reg(File::Vgpr, vr);
        let cond = self.tmp();
        let act = self.active_b();
        self.emit(format!("{cond} = OpLogicalAnd %bool {act} {in_b}"));
        let lbl_do = format!("{}_do", self.tmp());
        let lbl_end = format!("{}_end", self.tmp());
        let pre = self.current_label_placeholder()?;
        self.emit(format!("OpSelectionMerge {lbl_end} None"));
        self.emit(format!("OpBranchConditional {cond} {lbl_do} {lbl_end}"));
        self.emit(format!("{lbl_do} = OpLabel"));
        let mut value: Option<String> = None;
        for k in 0..nbytes {
            let mut va = addr.clone();
            if k != 0 {
                va = self.tmp();
                let ck = self.cl(u64::from(k));
                self.emit(format!("{va} = OpIAdd %ulong {addr} {ck}"));
                if let Some(step) = &step {
                    let [lo, b3, cross, s64, far, sel] = std::array::from_fn(|_| self.tmp());
                    self.emit(format!("{lo} = OpUConvert %uint {addr}"));
                    let c3 = self.cu(3);
                    self.emit(format!("{b3} = OpBitwiseAnd %uint {lo} {c3}"));
                    self.emit(format!("{cross} = OpIEqual %bool {b3} {c3}"));
                    self.emit(format!("{s64} = OpUConvert %ulong {step}"));
                    self.emit(format!("{far} = OpIAdd %ulong {addr} {s64}"));
                    let f2 = self.tmp();
                    let l3 = self.cl(3);
                    self.emit(format!("{f2} = OpISub %ulong {far} {l3}"));
                    self.emit(format!("{sel} = OpSelect %ulong {cross} {f2} {va}"));
                    va = sel;
                }
            }
            let (p, sh) = self.global_byte_ptr(&va, store);
            if store {
                let [byte, mk, inv, vs, t1, t2] = std::array::from_fn(|_| self.tmp());
                let (cb, c8) = (self.cu(16 * half.unwrap_or(0) + 8 * k), self.cu(8));
                self.emit(format!("{byte} = OpBitFieldUExtract %uint {old} {cb} {c8}"));
                let cff = self.cu(0xFF);
                self.emit(format!("{mk} = OpShiftLeftLogical %uint {cff} {sh}"));
                self.emit(format!("{inv} = OpNot %uint {mk}"));
                self.emit(format!("{vs} = OpShiftLeftLogical %uint {byte} {sh}"));
                let (c1, c0) = (self.cu(1), self.cu(0));
                self.emit(format!("{t1} = OpAtomicAnd %uint {p} {c1} {c0} {inv}"));
                self.emit(format!("{t2} = OpAtomicOr %uint {p} {c1} {c0} {vs}"));
            } else {
                let (w, b) = (self.tmp(), self.tmp());
                self.emit(format!("{w} = OpLoad %uint {p} Aligned 4"));
                let c8 = self.cu(8);
                self.emit(format!("{b} = OpBitFieldUExtract %uint {w} {sh} {c8}"));
                value = Some(match value {
                    None => b,
                    Some(v) => {
                        let (hi8, v2) = (self.tmp(), self.tmp());
                        self.emit(format!("{hi8} = OpShiftLeftLogical %uint {b} {c8}"));
                        self.emit(format!("{v2} = OpBitwiseOr %uint {v} {hi8}"));
                        v2
                    }
                });
            }
        }
        if !store && signed {
            let sx = self.tmp();
            let (c0, cn) = (self.cu(0), self.cu(8 * nbytes));
            self.emit(format!(
                "{sx} = OpBitFieldSExtract %uint {} {c0} {cn}",
                value.as_deref().expect("loaded value")
            ));
            value = Some(sx);
        }
        self.emit(format!("OpBranch {lbl_end}"));
        self.emit(format!("{lbl_end} = OpLabel"));
        if store {
            return Ok(());
        }
        let got = self.tmp();
        let c0 = self.cu(0);
        self.emit(format!(
            "{got} = OpPhi %uint {} {lbl_do} {c0} {pre}",
            value.as_deref().expect("loaded value")
        ));
        match half {
            None => self.dst(&a[0], &got),
            Some(h) => {
                let new = self.tmp();
                let (ch, c16) = (self.cu(16 * h), self.cu(16));
                self.emit(format!("{new} = OpBitFieldInsert %uint {old} {got} {ch} {c16}"));
                self.dst(&a[0], &new)
            }
        }
    }
}
