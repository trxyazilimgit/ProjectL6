//! 64-bit lane-mask compares that pixel shaders use to test for an empty wave: `s_cmp_eq_u64` / `s_cmp_lg_u64`
//! and the vote they build on (`wave_equal`). Ports of those branches of `Gen._insn` in `tools/rdna2spirv.py`
//! (native waves only, no `--wave64-emulate`).

use super::mask::Half;
use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};
use crate::lane_masks::{MaskKind, MaskReg};

impl Gen {
    /// s_cmp_eq / s_cmp_lg of a lane mask: the lanes vote on `mine` (`wave_equal`).
    pub(super) fn wave_equal(
        &mut self,
        mine: &str,
        equal: bool,
        half: Option<Half>,
    ) -> Result<String, Unsupported> {
        self.uses_vote = true;
        if self.ll.on {
            if self.ll.level3 {
                let pc = self.ll_pc();
                self.ll.assume.push(format!("mask-compare-own@{pc:#x}"));
            } else {
                self.ll_fail("a compare of a whole lane mask".into());
            }
        }
        let mut mine = mine.to_string();
        if let Some(h) = half {
            let lane = self.wave_lane()?;
            let in_h = self.tmp();
            let op = if h == Half::Lo {
                "OpULessThan"
            } else {
                "OpUGreaterThanEqual"
            };
            let c32 = self.cu(32);
            self.emit(format!("{in_h} = {op} %bool {lane} {c32}"));
            let eff = self.tmp();
            if equal {
                self.emit(format!("{eff} = OpSelect %bool {in_h} {mine} %true"));
            } else {
                self.emit(format!("{eff} = OpLogicalAnd %bool {in_h} {mine}"));
            }
            mine = eff;
        }
        let r = self.tmp();
        self.g_vote(&r, if equal { "All" } else { "Any" }, &mine);
        Ok(r)
    }

    pub(super) fn is_full_wave_mask(&self, s: &Operand) -> bool {
        match &s.kind {
            Kind::Special(t) => {
                t == "exec" || (t == "vcc" && self.cur_masks.contains_key(&MaskReg::Vcc))
            }
            Kind::Sgpr { r, n: 2 } if self.wave64 => {
                self.cur_masks.get(&MaskReg::Sgpr(*r)) == Some(&MaskKind::Lo)
                    && self.cur_masks.get(&MaskReg::Sgpr(r + 1)) == Some(&MaskKind::Hi)
            }
            _ => false,
        }
    }

    pub(super) fn u64_halves(&mut self, s: &Operand, full: bool) -> Result<(String, String), Unsupported> {
        if full {
            return self.wave_mask(s);
        }
        match &s.kind {
            Kind::Sgpr { r, n: 2 } => {
                let mut words = Vec::new();
                for i in 0..2 {
                    let reg = r + i;
                    match self.cur_masks.get(&MaskReg::Sgpr(reg)).copied() {
                        Some(rk) => {
                            let (lo, hi) =
                                self.wave_mask(&Operand::new(Kind::Sgpr { r: reg, n: 1 }))?;
                            words.push(if self.wave64 && rk == MaskKind::Hi {
                                hi
                            } else {
                                lo
                            });
                        }
                        None => words.push(self.load_reg(File::Sgpr, reg)),
                    }
                }
                let hi = words.pop().expect("hi");
                Ok((words.pop().expect("lo"), hi))
            }
            Kind::Imm(v) => {
                let v = *v as u64;
                let lo = self.cu(v as u32);
                Ok((lo, self.cu((v >> 32) as u32)))
            }
            Kind::Special(t) if t == "null" => Ok((self.cu(0), self.cu(0))),
            _ if self.holds_lane_mask(s) => self.wave_mask(s),
            Kind::Special(t) if t == "vcc" => {
                let (lo, hi) = (self.tmp(), self.tmp());
                self.emit(format!("{lo} = OpLoad %uint %vcc"));
                self.emit(format!("{hi} = OpLoad %uint %vcc_hi"));
                Ok((lo, hi))
            }
            _ => {
                let m = self.mask_src(s, true)?;
                Ok((m.clone(), m))
            }
        }
    }

    /// `s_cmp_eq_u64` / `s_cmp_lg_u64`: a vote when both sides are whole-wave masks (or one is 0), else the two
    /// words compared.
    pub(super) fn s_cmp_u64(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let zero = |s: &Operand| matches!(s.kind, Kind::Imm(v) if v as u64 == 0);
        let (f0, f1) = (self.is_full_wave_mask(&a[0]), self.is_full_wave_mask(&a[1]));
        let use_vote = (f0 && f1) || (f0 && zero(&a[1])) || (f1 && zero(&a[0]));
        let mut eq;
        if use_vote {
            let x = if f0 {
                self.mask_src(&a[0], true)?
            } else {
                self.cu(0)
            };
            let y = if f1 {
                self.mask_src(&a[1], true)?
            } else {
                self.cu(0)
            };
            eq = self.tmp();
            self.emit(format!("{eq} = OpIEqual %bool {x} {y}"));
            eq = self.wave_equal(&eq, true, None)?;
        } else {
            let (x0, x1) = self.u64_halves(&a[0], f0)?;
            let (y0, y1) = self.u64_halves(&a[1], f1)?;
            let [e0, e1, e] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{e0} = OpIEqual %bool {x0} {y0}"));
            self.emit(format!("{e1} = OpIEqual %bool {x1} {y1}"));
            self.emit(format!("{e} = OpLogicalAnd %bool {e0} {e1}"));
            eq = e;
        }
        if op == "s_cmp_lg_u64" {
            let ne = self.tmp();
            self.emit(format!("{ne} = OpLogicalNot %bool {eq}"));
            eq = ne;
        }
        let r = self.tmp();
        let (c1, c0) = (self.cu(1), self.cu(0));
        self.emit(format!("{r} = OpSelect %uint {eq} {c1} {c0}"));
        self.emit(format!("OpStore %scc {r}"));
        Ok(())
    }
}
