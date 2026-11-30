//! One 32-bit half of a wave64 VCC that stays a lane mask (`vcc_half_keeps_mask` and its uses in `dst` and
//! `_store_b32_mask_dst`): the half's lanes take the new bit, the other half's lanes keep theirs (`put_mask`),
//! and `%vcc_hi` still gets the word for a later read of it as data.

use super::{Gen, Unsupported};
use crate::ir::{Insn, Kind, Operand};
use crate::lane_masks::{self, MaskKind, MaskReg};

impl Gen {
    /// Whether the current instruction's wave64 vcc_lo / vcc_hi write keeps VCC a lane mask, rather than
    /// replacing it with plain scalar data (`vcc_half_keeps_mask`). Worked out once per instruction in `insn`.
    pub(super) fn vcc_half_keeps_mask(&self, ins: &Insn) -> bool {
        if !self.cur_masks.contains_key(&MaskReg::Vcc) {
            return false;
        }
        let mut st = self.cur_masks.clone();
        for x in ins.args.iter().skip(1) {
            if let Kind::Sgpr { r, n: 1 } = x.kind {
                if !st.contains_key(&MaskReg::Sgpr(r))
                    && matches!(self.sgpr_imm.get(&r), Some(0 | 0xFFFF_FFFF))
                {
                    st.insert(MaskReg::Sgpr(r), MaskKind::Either);
                }
            }
        }
        lane_masks::step(&mut st, ins, true);
        st.get(&MaskReg::Vcc).is_some_and(|k| *k != MaskKind::Either)
    }

    /// `put_mask` on vcc_lo / vcc_hi, plus the `%vcc_hi` word for vcc_hi.
    pub(super) fn vcc_half_write(&mut self, d: &Operand, val: &str) -> Result<(), Unsupported> {
        self.put_mask(d, val)?;
        if matches!(&d.kind, Kind::Special(t) if t == "vcc_hi") {
            self.emit(format!("OpStore %vcc_hi {val}"));
        }
        Ok(())
    }
}
