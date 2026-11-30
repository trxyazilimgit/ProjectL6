//! `s_cmov_b32` / `s_cmovk_i32`: D = SCC ? S0 : D, SCC read and not written (that branch of `Gen._insn` in
//! `tools/rdna2spirv.py`).

use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};

impl Gen {
    pub(super) fn cmov_b32(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let Kind::Sgpr { r: dr, .. } = a[0].kind else {
            return Err(Unsupported(format!("{op} destination")));
        };
        let x = if op == "s_cmovk_i32" {
            let Kind::Imm(v) = a[1].kind else {
                return Err(Unsupported(format!("{op} immediate")));
            };
            let v = (v & 0xFFFF) as u32;
            self.cu(if v & 0x8000 != 0 { v | 0xFFFF_0000 } else { v })
        } else {
            self.src_u(&a[1])?
        };
        let [old, c, r] = std::array::from_fn(|_| self.tmp());
        let cur = self.load_reg(File::Sgpr, dr);
        self.emit(format!("{old} = OpCopyObject %uint {cur}"));
        self.emit(format!("{c} = OpLoad %uint %scc"));
        let b = self.tmp_bool_nz(&c);
        self.emit(format!("{r} = OpSelect %uint {b} {x} {old}"));
        self.dst(&a[0], &r)
    }
}
