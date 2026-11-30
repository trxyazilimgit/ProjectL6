//! Wave-wide votes and branch conditions (`Gen.g_vote`, `branch_condition`).

use super::Gen;
use crate::lane_masks::MaskReg;

impl Gen {
    /// `r` = a subgroup Any/All vote of the `%bool` `b` over the wave (`g_vote`, native waves only).
    pub fn g_vote(&mut self, r: &str, kind: &str, b: &str) {
        if self.x.on {
            return self.x_vote(r, kind, b);
        }
        if self.ll.on {
            return self.ll_vote(r, kind, b);
        }
        if self.stage == "ps" && !self.wave64 {
            // A wave32 fragment votes in its 32-lane half of a wider subgroup: its word of a ballot.
            let mut b = b.to_string();
            if kind == "All" {
                let inv = self.tmp();
                self.emit(format!("{inv} = OpLogicalNot %bool {b}"));
                b = inv;
            }
            let (ballot, any) = (self.tmp(), self.tmp());
            let c3 = self.cu(3);
            self.emit(format!(
                "{ballot} = OpGroupNonUniformBallot %v4uint_bal {c3} {b}"
            ));
            let word = self.wave32_ballot_word(&ballot);
            let z = self.cu(0);
            self.emit(format!("{any} = OpINotEqual %bool {word} {z}"));
            if kind == "Any" {
                self.emit(format!("{r} = OpCopyObject %bool {any}"));
            } else {
                self.emit(format!("{r} = OpLogicalNot %bool {any}"));
            }
            self.uses_subgroup = true;
            self.uses_ballot = true;
            return;
        }
        let c3 = self.cu(3);
        self.emit(format!("{r} = OpGroupNonUniform{kind} %bool {c3} {b}"));
    }

    /// A vote of a lane that runs alone (`w64_lane_local`): its own bit, where the prover approved the site.
    fn ll_vote(&mut self, r: &str, kind: &str, b: &str) {
        use crate::w64_lane_local::Site;
        if self.ll.level2 {
            // PL6 (Y2) RC_MS_LANE_LOCAL=2: the fall-through form where chosen, else the lane's own bit.
            let pc = self.ll_pc();
            if matches!(self.ll.site, Some(Site::Branch(n)) if self.ll.fall.contains(&n)) {
                self.ll.assume.push(format!("execz-fallthrough@{pc:#x}"));
                self.emit(format!("{r} = OpCopyObject %bool %true"));
                return;
            }
            let what = if matches!(self.ll.site, Some(Site::Branch(_))) { "branch-own-bit" } else { "scc-own-bit" };
            self.ll.assume.push(format!("{what}-{kind}@{pc:#x}"));
            self.emit(format!("{r} = OpCopyObject %bool {b}"));
            return;
        }
        let ok = kind == "Any"
            && match self.ll.site {
                Some(Site::Insn(blk, i)) => self.ll.proof.votes.contains(&(blk, i)),
                Some(Site::Branch(blk)) => self.ll.proof.branches.contains(&blk),
                None => false,
            };
        if !ok {
            self.ll_fail(format!("an unproved {kind} vote at {:?}", self.ll.site));
        }
        self.emit(format!("{r} = OpCopyObject %bool {b}"));
    }

    /// The translation cannot be lane-local (`w64_lane_local`): the caller falls back to the emulation.
    /// The byte pc of the lane-local site (`LaneLocal::pcs`; 0 when unknown).
    pub fn ll_pc(&self) -> usize {
        use crate::w64_lane_local::Site;
        let key = match self.ll.site {
            Some(Site::Insn(b, i)) => (b, i),
            Some(Site::Branch(n)) => (n, usize::MAX),
            None => return 0,
        };
        self.ll.pcs.get(&key).copied().unwrap_or(0)
    }

    pub fn ll_fail(&mut self, why: String) {
        if self.ll.ms && !self.ll.fails.contains(&why) {
            self.ll.fails.push(why.clone());
        }
        if self.ll.fail.is_none() {
            self.ll.fail = Some(why);
        }
    }

    /// Whether a conditional branch is taken (`branch_condition`). VCC and EXEC are wave-wide, so their tests are
    /// voted across the subgroup; SCC is the same in every lane.
    pub fn branch_condition(&mut self, op: &str) -> String {
        if op == "s_cbranch_scc0" || op == "s_cbranch_scc1" {
            let s = self.tmp();
            self.emit(format!("{s} = OpLoad %uint %scc"));
            let b = self.tmp();
            let k = if op.ends_with('0') {
                "OpIEqual"
            } else {
                "OpINotEqual"
            };
            let z = self.cu(0);
            self.emit(format!("{b} = {k} %bool {s} {z}"));
            return b;
        }
        let lane = if op == "s_cbranch_vccz" || op == "s_cbranch_vccnz" {
            let s = self.tmp();
            self.emit(format!("{s} = OpLoad %uint %vcc"));
            let mut lane = self.tmp();
            let z = self.cu(0);
            self.emit(format!("{lane} = OpINotEqual %bool {s} {z}"));
            if self.wave64 && !self.cur_masks.contains_key(&MaskReg::Vcc) {
                // VCC holds data: VCCZ tests all 64 bits.
                let hi = self.tmp();
                self.emit(format!("{hi} = OpLoad %uint %vcc_hi"));
                let hi_nz = self.tmp();
                self.emit(format!("{hi_nz} = OpINotEqual %bool {hi} {z}"));
                let both = self.tmp();
                self.emit(format!("{both} = OpLogicalOr %bool {lane} {hi_nz}"));
                lane = both;
            }
            lane
        } else {
            self.active_b()
        };
        let any = self.tmp();
        self.g_vote(&any, "Any", &lane);
        self.uses_vote = true;
        if op == "s_cbranch_vccnz" || op == "s_cbranch_execnz" {
            return any;
        }
        let b = self.tmp();
        self.emit(format!("{b} = OpLogicalNot %bool {any}"));
        b
    }
}
