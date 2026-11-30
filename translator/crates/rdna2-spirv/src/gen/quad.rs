//! Whole-quad mode and the pixel-shader lane helpers: `s_wqm_b32` / `s_wqm_b64` (`Gen.wqm`, `quad_any`,
//! `wqm_word`) and the subgroup lane accessors fragment shaders read lanes through (`subgroup_lane`,
//! `wave_source_lane`, `wave32_ballot_word`).

use super::mask::Half;
use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};

impl Gen {
    /// This invocation's lane within its Vulkan subgroup (`subgroup_lane`).
    pub fn subgroup_lane(&mut self) -> String {
        self.uses_subgroup = true;
        let r = self.tmp();
        self.emit(format!("{r} = OpLoad %uint %sg_lane"));
        r
    }

    /// A wave32 pixel shader's logical lane as this invocation's physical subgroup lane (`wave_source_lane`).
    pub fn wave_source_lane(&mut self, lane: &str) -> String {
        if !(self.stage == "ps" && !self.wave64) {
            return lane.to_string();
        }
        let [half, local, source] = std::array::from_fn(|_| self.tmp());
        let sl = self.subgroup_lane();
        let c32 = self.cu(32);
        self.emit(format!("{half} = OpBitwiseAnd %uint {sl} {c32}"));
        let c31 = self.cu(31);
        self.emit(format!("{local} = OpBitwiseAnd %uint {lane} {c31}"));
        self.emit(format!("{source} = OpBitwiseOr %uint {half} {local}"));
        source
    }

    /// This wave32 fragment's 32-bit word of a subgroup ballot (`wave32_ballot_word`).
    pub fn wave32_ballot_word(&mut self, ballot: &str) -> String {
        let (lo, hi) = (self.tmp(), self.tmp());
        let [half, upper, word] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{lo} = OpCompositeExtract %uint {ballot} 0"));
        self.emit(format!("{hi} = OpCompositeExtract %uint {ballot} 1"));
        let lane = self.subgroup_lane();
        let c32 = self.cu(32);
        self.emit(format!("{half} = OpBitwiseAnd %uint {lane} {c32}"));
        let z = self.cu(0);
        self.emit(format!("{upper} = OpINotEqual %bool {half} {z}"));
        self.emit(format!("{word} = OpSelect %uint {upper} {hi} {lo}"));
        word
    }

    /// The lowest running lane of this wave32 fragment's 32-lane half, 0 if the word is empty
    /// (`wave32_first_running_lane`).
    pub fn wave32_first_running_lane(&mut self) -> String {
        let [ballot, any, lsb, first] = std::array::from_fn(|_| self.tmp());
        let c3 = self.cu(3);
        self.emit(format!(
            "{ballot} = OpGroupNonUniformBallot %v4uint_bal {c3} %true"
        ));
        let word = self.wave32_ballot_word(&ballot);
        let z = self.cu(0);
        self.emit(format!("{any} = OpINotEqual %bool {word} {z}"));
        self.emit(format!("{lsb} = OpExtInst %uint %glsl FindILsb {word}"));
        self.emit(format!("{first} = OpSelect %uint {any} {lsb} {z}"));
        self.uses_subgroup = true;
        self.uses_ballot = true;
        first
    }

    /// This lane's value after whole-quad mode: all ones if any lane of its quad has `v` non-zero (`quad_any`).
    fn quad_any(&mut self, v: &str) -> Result<String, Unsupported> {
        let b = self.tmp();
        let nz = self.tmp_bool_nz(v);
        let (c1, c0) = (self.cu(1), self.cu(0));
        self.emit(format!("{b} = OpSelect %uint {nz} {c1} {c0}"));
        if self.x.on {
            // The four lanes' values through the exchange buffer.
            let lane = self.wave_lane()?;
            let base = self.tmp();
            let cm = self.cu(0xFFFF_FFFC);
            self.emit(format!("{base} = OpBitwiseAnd %uint {lane} {cm}"));
            let (rd, _) = self.x_round(Some(&b), None);
            let mut acc: Option<String> = None;
            for k in 0..4 {
                let i = self.tmp();
                let ck = self.cu(k);
                self.emit(format!("{i} = OpIAdd %uint {base} {ck}"));
                let w = self.x_read(&rd, &i);
                acc = Some(match acc {
                    None => w,
                    Some(a) => {
                        let o = self.tmp();
                        self.emit(format!("{o} = OpBitwiseOr %uint {a} {w}"));
                        o
                    }
                });
            }
            let acc = acc.expect("four lanes");
            let r = self.tmp();
            let nz = self.tmp_bool_nz(&acc);
            let (all, z) = (self.cu(0xFFFF_FFFF), self.cu(0));
            self.emit(format!("{r} = OpSelect %uint {nz} {all} {z}"));
            return Ok(r);
        }
        if self.stage != "ps" && self.stage != "cs" {
            return Err(Unsupported("rust: quad_any outside ps/cs".into()));
        }
        self.uses_subgroup = true;
        self.ps.uses_quad = true;
        let mut acc = b;
        for d in 0..2 {
            let (sw, o) = (self.tmp(), self.tmp());
            let (c3, cd) = (self.cu(3), self.cu(d));
            self.emit(format!(
                "{sw} = OpGroupNonUniformQuadSwap %uint {c3} {acc} {cd}"
            ));
            self.emit(format!("{o} = OpBitwiseOr %uint {acc} {sw}"));
            acc = o;
        }
        let r = self.tmp();
        let nz = self.tmp_bool_nz(&acc);
        let (all, z) = (self.cu(0xFFFF_FFFF), self.cu(0));
        self.emit(format!("{r} = OpSelect %uint {nz} {all} {z}"));
        Ok(r)
    }

    /// `s_wqm` on 32 bits of plain data: each group of 4 bits becomes 1111 if any is set (`wqm_word`).
    fn wqm_word(&mut self, w: &str) -> String {
        let mut acc = w.to_string();
        for k in 1..4 {
            let (x, o) = (self.tmp(), self.tmp());
            let ck = self.cu(k);
            self.emit(format!("{x} = OpShiftRightLogical %uint {w} {ck}"));
            self.emit(format!("{o} = OpBitwiseOr %uint {acc} {x}"));
            acc = o;
        }
        let (m, r) = (self.tmp(), self.tmp());
        let c = self.cu(0x1111_1111);
        self.emit(format!("{m} = OpBitwiseAnd %uint {acc} {c}"));
        let c15 = self.cu(15);
        self.emit(format!("{r} = OpIMul %uint {m} {c15}"));
        r
    }

    /// `put_mask` with Python's `half` argument: only a wave64 half destination keeps the other half.
    pub(super) fn put_mask_half(
        &mut self,
        d: &Operand,
        v: &str,
        half: Option<Half>,
    ) -> Result<(), Unsupported> {
        let is_half = matches!(&d.kind, Kind::Special(t)
            if matches!(t.as_str(), "exec_lo" | "exec_hi" | "vcc_lo" | "vcc_hi"));
        if half.is_some() && is_half {
            self.put_mask(d, v)
        } else {
            self.mask_dst(d, v)
        }
    }

    /// `s_wqm_b32` / `s_wqm_b64` (`wqm`).
    pub(super) fn wqm(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let half = if self.wave64 && op.ends_with("b32") {
            self.mask_half(&a[1]).or_else(|| self.mask_half(&a[0]))
        } else {
            None
        };
        if self.holds_lane_mask(&a[1]) {
            let m = self.mask_src(&a[1], true)?;
            let r = self.quad_any(&m)?;
            self.put_mask_half(&a[0], &r, half)?;
            return self.scc_any_half(&r, half);
        }
        let b64 = op.ends_with("b64");
        let words: Vec<String> = match &a[1].kind {
            Kind::Sgpr { r, n: 2 } if b64 => {
                let lo = self.load_reg(File::Sgpr, *r);
                vec![lo, self.load_reg(File::Sgpr, r + 1)]
            }
            Kind::Imm(v) if b64 => {
                let v = *v as u64;
                let lo = self.cu(v as u32);
                vec![lo, self.cu((v >> 32) as u32)]
            }
            _ => {
                let mut w = vec![self.src_u(&a[1])?];
                if b64 {
                    w.push(self.cu(0));
                }
                w
            }
        };
        let res: Vec<String> = words.iter().map(|w| self.wqm_word(w)).collect();
        if let Kind::Sgpr { r, .. } = &a[0].kind {
            self.store_reg(File::Sgpr, *r, &res[0]);
            if res.len() == 2 {
                self.store_reg(File::Sgpr, r + 1, &res[1]);
            }
        } else {
            let lane = self.wave_lane()?;
            let [sh, b, pick] = std::array::from_fn(|_| self.tmp());
            let c31 = self.cu(31);
            self.emit(format!("{sh} = OpBitwiseAnd %uint {lane} {c31}"));
            let mut word = res[0].clone();
            if res.len() == 2 {
                let (hi, w) = (self.tmp(), self.tmp());
                let c32 = self.cu(32);
                self.emit(format!("{hi} = OpUGreaterThanEqual %bool {lane} {c32}"));
                self.emit(format!("{w} = OpSelect %uint {hi} {} {}", res[1], res[0]));
                word = w;
            }
            let c1 = self.cu(1);
            self.emit(format!("{b} = OpBitFieldUExtract %uint {word} {sh} {c1}"));
            let nz = self.tmp_bool_nz(&b);
            let (all, z) = (self.cu(0xFFFF_FFFF), self.cu(0));
            self.emit(format!("{pick} = OpSelect %uint {nz} {all} {z}"));
            self.put_mask_half(&a[0], &pick, half)?;
        }
        let mut nz = res[0].clone();
        if res.len() == 2 {
            nz = self.tmp();
            self.emit(format!("{nz} = OpBitwiseOr %uint {} {}", res[0], res[1]));
        }
        self.scc_nonzero(&nz);
        Ok(())
    }
}
