//! The 16-bit interpolation ops (`v_interp_p1ll_f16`, `v_interp_p1lv_f16`, `v_interp_p2_f16`): ports of those branches of `Gen._insn` in `tools/rdna2spirv.py`,
//! on the f16 helpers of `half.rs`.

use super::{Gen, Unsupported};
use crate::ir::Insn;

impl Gen {
    /// `v_interp_p1ll_f16` / `v_interp_p1lv_f16` (the f32 intermediate) and `v_interp_p2_f16` (the f16 result, high
    /// half of vdst kept). `high` reads the upper f16 of the packed channel on both ops of the pair.
    pub(super) fn interp_f16(&mut self, op: &str, ins: &Insn) -> Result<(), Unsupported> {
        let a = &ins.args;
        let Some((an, ac)) = super::stage_ps::attr_of(ins).filter(|_| self.stage == "ps") else {
            return Err(Unsupported(format!("{op} form")));
        };
        self.interp_pair_src(op, a, ins)?;
        let half = u32::from(ins.mods.iter().any(|m| m == "high"));
        let ij = self.interp_weights(ins)?;
        let f = self.attribute(an, ac, false, Some(half), ij, None);
        if op == "v_interp_p2_f16" {
            let c = self.clamp_mods(&f, &ins.mods, false);
            let h = self.f16_res(&c);
            self.write_lo16(&a[0], &h)
        } else {
            let u = self.tou(&f);
            self.dst(&a[0], &u)
        }
    }
}
