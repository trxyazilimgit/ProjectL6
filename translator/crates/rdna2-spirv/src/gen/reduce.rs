//! The lowering of wave reduction chains (`crate::reduce`) and the guard on lane fetches outside them: a fetch
//! from a lane the host subgroup does not hold never reads an undefined value.

use super::{Gen, Unsupported};
use crate::ir::{Insn, Kind, Operand};
use crate::reduce::Role;

impl Gen {
    /// The chains are lowered here: not in the wave64 exchange emulation (exact already) nor lane-local.
    fn red_on(&self) -> bool {
        !self.x.on && !self.ll.on
    }

    /// `%bool`: this invocation is in the upper 32-lane half of its subgroup (a wave32 pixel shader's second wave
    /// in a 64-wide subgroup; a wave64's lanes 32..63).
    fn red_upper(&mut self) -> String {
        let sl = self.subgroup_lane();
        let [h, up] = std::array::from_fn(|_| self.tmp());
        let c32 = self.cu(32);
        self.emit(format!("{h} = OpBitwiseAnd %uint {sl} {c32}"));
        let z = self.cu(0);
        self.emit(format!("{up} = OpINotEqual %bool {h} {z}"));
        up
    }

    /// `v` of subgroup lane `phys`, or, when that invocation is not there, of the lowest present invocation of the
    /// aligned block of `size` lanes (1, 2, 4, 8, 16, 32) that holds `phys`; `fill` when the block has none.
    pub(super) fn red_fetch(&mut self, v: &str, phys: &str, size: u32, fill: &str) -> String {
        self.uses_subgroup = true;
        self.uses_ballot = true;
        let [bal, wi, w, pos, sh, bit, present, bits, any, lsb, base, pick, alt, src, got, r] =
            std::array::from_fn(|_| self.tmp());
        let c3 = self.cu(3);
        self.emit(format!("{bal} = OpGroupNonUniformBallot %v4uint_bal {c3} %true"));
        let (c5, c31, c1, z) = (self.cu(5), self.cu(31), self.cu(1), self.cu(0));
        self.emit(format!("{wi} = OpShiftRightLogical %uint {phys} {c5}"));
        self.emit(format!("{w} = OpVectorExtractDynamic %uint {bal} {wi}"));
        self.emit(format!("{pos} = OpBitwiseAnd %uint {phys} {c31}"));
        self.emit(format!("{sh} = OpShiftRightLogical %uint {w} {pos}"));
        self.emit(format!("{bit} = OpBitwiseAnd %uint {sh} {c1}"));
        self.emit(format!("{present} = OpINotEqual %bool {bit} {z}"));
        if size >= 32 {
            self.emit(format!("{bits} = OpCopyObject %uint {w}"));
        } else {
            let (start, mask) = (self.tmp(), self.tmp());
            let cb = self.cu(!(size - 1));
            self.emit(format!("{start} = OpBitwiseAnd %uint {pos} {cb}"));
            let cm = self.cu((1u32 << size) - 1);
            self.emit(format!("{mask} = OpShiftLeftLogical %uint {cm} {start}"));
            self.emit(format!("{bits} = OpBitwiseAnd %uint {w} {mask}"));
        }
        self.emit(format!("{any} = OpINotEqual %bool {bits} {z}"));
        self.emit(format!("{lsb} = OpExtInst %uint %glsl FindILsb {bits}"));
        let cm = self.cu(!31);
        self.emit(format!("{base} = OpBitwiseAnd %uint {phys} {cm}"));
        self.emit(format!("{pick} = OpBitwiseOr %uint {base} {lsb}"));
        // A lane of the block when there is one, else this invocation (the value is not used then).
        let own = self.subgroup_lane();
        self.emit(format!("{alt} = OpSelect %uint {any} {pick} {own}"));
        self.emit(format!("{src} = OpSelect %uint {present} {phys} {alt}"));
        self.emit(format!("{got} = OpGroupNonUniformShuffle %uint {c3} {v} {src}"));
        self.emit(format!("{r} = OpSelect %uint {any} {got} {fill}"));
        r
    }

    /// The role of the current instruction in a reduction chain, handled here when it is one (`insn_inner`).
    pub(super) fn red_insn(&mut self, block: usize, index: usize, ins: &Insn) -> Option<Result<(), Unsupported>> {
        // PL6 (Q3) RC_X_RED=1: under the exchange emulation only the group-lowered chains (`crate::reduce::plan`
        // runs there only with the switch).
        let x_red = self.x.on && !self.ll.on;
        if !self.red_on() && !x_red {
            return None;
        }
        let role = self.red.role(block, index)?;
        let c = match role {
            Role::Step(c, _) | Role::Perm(c) | Role::Comb(c) | Role::Read(c) | Role::Cross(c, _) => c,
        };
        let chain = self.red.chains[c].clone();
        if x_red && !chain.group {
            return None;
        }
        if let Role::Cross(_, sx) = role {
            return Some(self.red_cross_read(c, sx, ins));
        }
        if chain.group {
            return Some(match role {
                Role::Step(_, 0) => self.red_group(c),
                Role::Step(..) | Role::Perm(_) | Role::Comb(_) => Ok(()),
                Role::Read(_) => self.red_group_read(c, ins),
                Role::Cross(..) => unreachable!("handled above"),
            });
        }
        let fill = self.cu(chain.fill());
        Some(match role {
            Role::Cross(..) => unreachable!("handled above"),
            Role::Step(_, k) => {
                // The DPP translation with the block fetch (`dpp_insn` reads `red_sub`).
                let prev = self.red_sub.replace((1 << k, chain.fill()));
                let r = self.dpp_insn(ins);
                self.red_sub = prev;
                r
            }
            Role::Perm(_) => (|| {
                // EXEC is all lanes: every lane takes the other 16-lane row's value (any of its lanes holds it).
                let v = self.src_u(&ins.args[1])?;
                let [lane, other] = std::array::from_fn(|_| self.tmp());
                self.sub_lane(&lane)?;
                let c16 = self.cu(16);
                self.emit(format!("{other} = OpBitwiseXor %uint {lane} {c16}"));
                let phys = self.wave_source_lane(&other);
                let r = self.red_fetch(&v, &phys, 16, &fill);
                let r = self.eager("%uint", &r);
                self.dst(&ins.args[0], &r)
            })(),
            Role::Comb(_) => self.semantics(ins),
            Role::Read(_) => (|| {
                let v = self.src_u(&ins.args[1])?;
                let ln = self.src_u(&ins.args[2])?;
                let [m] = std::array::from_fn(|_| self.tmp());
                let k = self.cu(if self.wave64 { 63 } else { 31 });
                self.emit(format!("{m} = OpBitwiseAnd %uint {ln} {k}"));
                let phys = self.wave_source_lane(&m);
                let r = self.red_fetch(&v, &phys, 32, &fill);
                self.dst(&ins.args[0], &r)
            })(),
        })
    }

    /// Step 0 of a group-lowered chain: both halves' reductions (kept in variables for the reads) and every lane's
    /// result, its own half's.
    fn red_group(&mut self, c: usize) -> Result<(), Unsupported> {
        let chain = self.red.chains[c].clone();
        let op = chain.op.group_op().expect("an integer chain");
        if self.x.on {
            return self.red_group_x(c);
        }
        self.uses_subgroup = true;
        self.uses_wave_bits = true; // GroupNonUniformArithmetic
        let reg = Operand::new(Kind::Vgpr { r: chain.r, n: 1 });
        let v = self.src_u(&reg)?;
        let up = self.red_upper();
        let id = self.cu(chain.op.neutral());
        let [lo_in, hi_in, lo, hi, own] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{lo_in} = OpSelect %uint {up} {id} {v}"));
        self.emit(format!("{hi_in} = OpSelect %uint {up} {v} {id}"));
        let c3 = self.cu(3);
        self.emit(format!("{lo} = {op} %uint {c3} Reduce {lo_in}"));
        self.emit(format!("{hi} = {op} %uint {c3} Reduce {hi_in}"));
        let (lv, hv) = (self.red_var(), self.red_var());
        self.emit(format!("OpStore {lv} {lo}"));
        self.emit(format!("OpStore {hv} {hi}"));
        self.red_vars.insert(c, (lv, hv));
        self.emit(format!("{own} = OpSelect %uint {up} {hi} {lo}"));
        self.dst(&reg, &own)
    }

    /// PL6 (Q3) RC_X_RED=1, step 0 of a group-lowered chain under the wave64 exchange emulation: one exchange of
    /// the chain's input (every lane of the wave is an invocation there, EXEC is all lanes in the chain and lanes
    /// that were off hold the neutral element), then each half's reduction from its 32 slots, in lane order. The
    /// operation is an integer one (`group_op`), so the order does not change the result. Kept in variables for
    /// the reads; every lane's result is its own half's, as after the DPP tree, permlanex16 and combine.
    fn red_group_x(&mut self, c: usize) -> Result<(), Unsupported> {
        let chain = self.red.chains[c].clone();
        let reg = Operand::new(Kind::Vgpr { r: chain.r, n: 1 });
        let v = self.src_u(&reg)?;
        let (rd, _) = self.x_round(Some(&v), None);
        let mut halves = Vec::new();
        for h in 0..2u32 {
            let k0 = self.cu(32 * h);
            let mut acc = self.x_read(&rd, &k0);
            for k in 1..32u32 {
                let lane = self.cu(32 * h + k);
                let x = self.x_read(&rd, &lane);
                acc = self.red_scalar(chain.op, &acc, &x)?;
            }
            halves.push(acc);
        }
        let (lo, hi) = (halves[0].clone(), halves[1].clone());
        let (lv, hv) = (self.red_var(), self.red_var());
        self.emit(format!("OpStore {lv} {lo}"));
        self.emit(format!("OpStore {hv} {hi}"));
        self.red_vars.insert(c, (lv, hv));
        let wl = self.wave_lane()?;
        let [h32, up, own] = std::array::from_fn(|_| self.tmp());
        let (c32, z) = (self.cu(32), self.cu(0));
        self.emit(format!("{h32} = OpBitwiseAnd %uint {wl} {c32}"));
        self.emit(format!("{up} = OpINotEqual %bool {h32} {z}"));
        self.emit(format!("{own} = OpSelect %uint {up} {hi} {lo}"));
        self.dst(&reg, &own)
    }

    /// `v_readlane_b32 sD, vR, k` of a group-lowered chain's result: k's half (a wave32 wave is its own half).
    fn red_group_read(&mut self, c: usize, ins: &Insn) -> Result<(), Unsupported> {
        let Some((lv, hv)) = self.red_vars.get(&c).cloned() else {
            return Err(Unsupported("reduction read before its chain".into()));
        };
        let k = match ins.args[2].kind {
            Kind::Imm(k) => k as u32,
            _ => return Err(Unsupported("reduction read lane".into())),
        };
        let [lo, hi, r] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{lo} = OpLoad %uint {lv}"));
        self.emit(format!("{hi} = OpLoad %uint {hv}"));
        if self.wave64 {
            let pick = if k & 32 != 0 { &hi } else { &lo };
            self.emit(format!("{r} = OpCopyObject %uint {pick}"));
        } else {
            let up = self.red_upper();
            self.emit(format!("{r} = OpSelect %uint {up} {hi} {lo}"));
        }
        self.dst(&ins.args[0], &r)
    }

    /// RC_RED_CROSS=1: `v_readlane_b32 sD, vR, k` (k in 32..63) after the cross-half combine `v_<op> vR, sX, vR`:
    /// lane k holds op(sX, its half's reduction). Group-lowered: the upper half's reduction from its variable. Tree:
    /// the lane's own value when the subgroup holds its 32-lane block, else op(sX, the chain's fill), what console
    /// lanes that were never launched hold after the combine.
    fn red_cross_read(&mut self, c: usize, sx: u32, ins: &Insn) -> Result<(), Unsupported> {
        let chain = self.red.chains[c].clone();
        let s = self.src_u(&Operand::new(Kind::Sgpr { r: sx, n: 1 }))?;
        let r = if chain.group {
            let Some((_, hv)) = self.red_vars.get(&c).cloned() else {
                return Err(Unsupported("reduction read before its chain".into()));
            };
            let hi = self.tmp();
            self.emit(format!("{hi} = OpLoad %uint {hv}"));
            self.red_scalar(chain.op, &s, &hi)?
        } else {
            let fill = self.cu(chain.fill());
            let f = self.red_scalar(chain.op, &s, &fill)?;
            let v = self.src_u(&ins.args[1])?;
            let ln = self.src_u(&ins.args[2])?;
            let m = self.tmp();
            let k = self.cu(63);
            self.emit(format!("{m} = OpBitwiseAnd %uint {ln} {k}"));
            let phys = self.wave_source_lane(&m);
            self.red_fetch(&v, &phys, 32, &f)
        };
        self.dst(&ins.args[0], &r)
    }

    /// op(a, b) of an integer chain operation on two `%uint` values.
    fn red_scalar(&mut self, op: crate::reduce::RedOp, a: &str, b: &str) -> Result<String, Unsupported> {
        use crate::reduce::RedOp as O;
        let r = self.tmp();
        let line = match op {
            O::UMin => format!("{r} = OpExtInst %uint %glsl UMin {a} {b}"),
            O::UMax => format!("{r} = OpExtInst %uint %glsl UMax {a} {b}"),
            O::SMin => format!("{r} = OpExtInst %uint %glsl SMin {a} {b}"),
            O::SMax => format!("{r} = OpExtInst %uint %glsl SMax {a} {b}"),
            O::Or => format!("{r} = OpBitwiseOr %uint {a} {b}"),
            O::And => format!("{r} = OpBitwiseAnd %uint {a} {b}"),
            O::Xor => format!("{r} = OpBitwiseXor %uint {a} {b}"),
            O::IAdd => format!("{r} = OpIAdd %uint {a} {b}"),
            O::FAdd | O::FMin | O::FMax => return Err(Unsupported("cross-half float reduction".into())),
        };
        self.emit(line);
        Ok(r)
    }

    /// A Function variable for one half's reduction.
    fn red_var(&mut self) -> String {
        let var = format!("%eager{}", self.ps.eager_vars.len());
        self.ps.eager_vars.push((var.clone(), "%_ptr_Function_uint".into()));
        var
    }

    /// The value a guarded fetch (`dpp_insn` fi:1, `v_readlane_b32`) takes from a lane that is not there: the DPP
    /// operation's neutral element, else the reading lane's own value.
    pub(super) fn red_guard_fill(&mut self, op: &str, own: &str) -> String {
        match crate::reduce::RedOp::of(op) {
            Some(o) => self.cu(o.neutral()),
            None => own.to_string(),
        }
    }

    /// Whether a fetch outside any chain gets the missing-lane guard.
    pub(super) fn red_guards(&self) -> bool {
        self.red_on() && !self.ps.w64.enabled
    }
}

#[cfg(test)]
mod tests {
    use crate::gen::Gen;
    use crate::reduce::tests::{lines, MIN_CHAIN};

    fn translate(stage: &str, wave64: bool, src: &[&str]) -> String {
        let p = lines(src);
        let mut g = Gen::new(stage, true, true);
        g.wave64 = wave64;
        if stage == "cs" {
            g.cs = Some(crate::gen::CsInfo { user: 2, tgid: vec![0], tid: 0, size: [64, 1, 1], tg_size: false });
        }
        crate::translate::park_masks(&mut g, &[&p], &[vec![]]);
        g.exec_changes = p.iter().any(Gen::may_write_exec);
        g.insns(0, &p).expect("translates");
        g.body.iter().map(|l| l.trim()).collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn a_wave32_min_reduction_is_one_umin_per_half_and_lane_31_is_never_shuffled() {
        let b = translate("ps", false, &MIN_CHAIN);
        assert_eq!(b.matches("OpGroupNonUniformUMin %uint %c3 Reduce").count(), 2, "{b}");
        assert!(!b.contains("OpGroupNonUniformShuffle"), "{b}");
        // the read takes this wave's half
        let read = b.rsplit("OpLoad %uint %eager").next().unwrap();
        assert!(read.contains("OpSelect %uint"), "{b}");
    }

    #[test]
    fn a_float_sum_keeps_the_tree_and_fetches_only_present_lanes() {
        let f: Vec<String> =
            MIN_CHAIN.iter().map(|l| l.replace("min_u32", "add_f32").replace("-1, v66", "0, v66")).collect();
        let b = translate("ps", false, &f.iter().map(String::as_str).collect::<Vec<_>>());
        assert!(!b.contains("Reduce"), "{b}");
        // 4 steps + permlane + read: each fetch is guarded by a ballot of the invocations present
        assert_eq!(b.matches("OpGroupNonUniformBallot %v4uint_bal %c3 %true").count(), 6, "{b}");
        assert_eq!(b.matches("FindILsb").count(), 6, "{b}");
        // the blocks: 1, 2, 4, 8 lanes (masks 1, 3, 15, 255), the row (0xffff); the read takes the whole word
        for m in ["%c1 ", "%c3 ", "%cf ", "%cff ", "%cffff "] {
            assert!(b.lines().any(|l| l.contains("OpShiftLeftLogical %uint") && l.contains(m)), "{m} {b}");
        }
    }

    #[test]
    fn a_dpp_fetch_outside_a_chain_takes_the_neutral_element_from_a_missing_lane() {
        let b = translate("cs", false, &["v_max_u32_dpp v2, v2, v2 row_shr:1 row_mask:0xf bank_mask:0xf fi:1"]);
        assert!(b.contains("OpGroupNonUniformBallot %v4uint_bal %c3 %true"), "{b}");
        let last_select = b.lines().filter(|l| l.contains("OpSelect %uint") && l.ends_with(" %c0")).count();
        assert!(last_select >= 1, "{b}");
    }

    #[test]
    fn a_readlane_of_lane_31_outside_a_chain_reads_the_own_value_when_lane_31_is_missing() {
        let b = translate("ps", false, &["v_readlane_b32 s4, v7, 31"]);
        let shuffle = b.lines().find(|l| l.contains("OpGroupNonUniformShuffle")).expect("a shuffle");
        let got = shuffle.split(" = ").next().unwrap();
        assert!(b.lines().any(|l| l.contains("OpSelect %uint") && l.contains(&format!(" {got} "))), "{b}");
    }

    #[test]
    fn a_spilled_scalar_is_a_scalar_in_a_wave32_pixel_shader() {
        let b = translate("ps", false, &["v_writelane_b32 v40, s9, 5", "s_mov_b32 s9, 0", "v_readlane_b32 s10, v40, 5"]);
        assert!(!b.contains("OpGroupNonUniformShuffle"), "{b}");
        assert!(!b.contains("OpGroupNonUniformBallot"), "{b}");
    }

    #[test]
    fn the_cross_half_combine_gives_lane_63_the_wave_minimum() {
        // lib_ps_09457 (light-list waterfall): readlane 0, v_min_u32 vR, s, vR under EXEC = all, readlane 63. Without
        // RC_RED_CROSS the read of lane 63 is a shuffle from a lane a 32-wide subgroup does not hold (0).
        let src = [
            "s_or_saveexec_b64 s[38:39], -1",
            "v_cndmask_b32_e64 v54, -1, v14, s[38:39]",
            "v_min_u32_dpp v54, v54, v54 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf fi:1",
            "v_min_u32_dpp v54, v54, v54 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf fi:1",
            "v_min_u32_dpp v54, v54, v54 row_half_mirror row_mask:0xf bank_mask:0xf fi:1",
            "v_min_u32_dpp v54, v54, v54 row_mirror row_mask:0xf bank_mask:0xf fi:1",
            "v_permlanex16_b32 v55, v54, 0, 0",
            "v_min_u32_e32 v54, v54, v55",
            "v_readlane_b32 s11, v54, 0",
            "v_min_u32_e32 v54, s11, v54",
            "s_mov_b64 exec, s[38:39]",
            "v_readlane_b32 s11, v54, 63",
        ];
        let _env = crate::reduce::tests::ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let run = |on: bool| {
            if on {
                std::env::set_var("RC_RED_CROSS", "1");
            }
            let mut g = Gen::new("ps", true, true);
            g.wave64 = true;
            g.ps.w64 = crate::gen::lanes::Wave64Gfx { enabled: true, upper: Default::default() };
            let p = lines(&src);
            crate::translate::park_masks(&mut g, &[&p], &[vec![]]);
            std::env::remove_var("RC_RED_CROSS");
            g.exec_changes = true;
            g.insns(0, &p).expect("translates");
            g.body.join("\n")
        };
        let off = run(false);
        assert!(off.contains("OpGroupNonUniformShuffle"), "{off}");
        let on = run(true);
        assert_eq!(on.matches("OpGroupNonUniformUMin %uint %c3 Reduce").count(), 2, "{on}");
        assert!(!on.contains("OpGroupNonUniformShuffle"), "{on}");
        assert_eq!(on.matches("%glsl UMin").count(), 2, "the combine and the cross read: {on}");
    }

    /// PL6 (Q3) RC_X_RED=1: under the exchange emulation an integer chain is one exchange (64 slot reads, 62
    /// UMin) instead of one per DPP step, permlane and readlane; without the switch no plan is made there.
    #[test]
    fn an_integer_chain_under_the_exchange_emulation_is_one_exchange() {
        let src = [
            "s_or_saveexec_b64 s[38:39], -1",
            "v_cndmask_b32_e64 v54, -1, v14, s[38:39]",
            "v_min_u32_dpp v54, v54, v54 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf fi:1",
            "v_min_u32_dpp v54, v54, v54 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf fi:1",
            "v_min_u32_dpp v54, v54, v54 row_half_mirror row_mask:0xf bank_mask:0xf fi:1",
            "v_min_u32_dpp v54, v54, v54 row_mirror row_mask:0xf bank_mask:0xf fi:1",
            "v_permlanex16_b32 v55, v54, 0, 0",
            "v_min_u32_e32 v54, v54, v55",
            "v_readlane_b32 s11, v54, 0",
            "v_min_u32_e32 v54, s11, v54",
            "s_mov_b64 exec, s[38:39]",
            "v_readlane_b32 s11, v54, 63",
        ];
        let _env = crate::reduce::tests::ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let run = |on: bool| {
            if on {
                std::env::set_var("RC_X_RED", "1");
                std::env::set_var("RC_RED_CROSS", "1");
            }
            let mut g = Gen::new("cs", true, true);
            g.wave64 = true;
            g.cs = Some(crate::gen::CsInfo { user: 2, tgid: vec![0], tid: 0, size: [64, 1, 1], tg_size: false });
            g.x.on = true;
            g.x.inline = true;
            g.x.lanes = 64;
            let p = lines(&src);
            crate::translate::park_masks(&mut g, &[&p], &[vec![]]);
            std::env::remove_var("RC_X_RED");
            std::env::remove_var("RC_RED_CROSS");
            g.exec_changes = true;
            g.insns(0, &p).expect("translates");
            g.body.join("\n")
        };
        let off = run(false);
        let on = run(true);
        let barriers = |t: &str| t.matches("OpControlBarrier").count();
        // One round for s_or_saveexec (the old EXEC is a vote) in both; the chain is one round instead of seven.
        assert_eq!(barriers(&on), 2, "{on}");
        assert!(barriers(&off) >= barriers(&on) + 5, "a round per step, permlane and read: {off}");
        // 62 for the two halves, the combine with s11 and the cross read.
        assert_eq!(on.matches("%glsl UMin").count(), 62 + 2, "{on}");
        assert!(!on.contains("OpGroupNonUniformUMin"), "{on}");
    }

    #[test]
    fn the_wave64_reads_of_lanes_31_and_63_take_the_two_halves() {
        let src = [
            "s_or_saveexec_b64 s[12:13], -1",
            "v_cndmask_b32_e64 v22, 0, v0, s[12:13]",
            "v_or_b32_dpp v22, v22, v22 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf fi:1",
            "v_or_b32_dpp v22, v22, v22 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf fi:1",
            "v_or_b32_dpp v22, v22, v22 row_half_mirror row_mask:0xf bank_mask:0xf fi:1",
            "v_or_b32_dpp v22, v22, v22 row_mirror row_mask:0xf bank_mask:0xf fi:1",
            "v_permlanex16_b32 v23, v22, 0, 0",
            "v_or_b32_e32 v22, v23, v22",
            "v_readlane_b32 s4, v22, 31",
            "s_mov_b64 exec, s[12:13]",
            "v_readlane_b32 s5, v22, 63",
        ];
        let mut g = Gen::new("ps", true, true);
        g.wave64 = true;
        g.ps.w64 = crate::gen::lanes::Wave64Gfx { enabled: true, upper: Default::default() };
        let p = lines(&src);
        crate::translate::park_masks(&mut g, &[&p], &[vec![]]);
        g.exec_changes = true;
        g.insns(0, &p).expect("translates");
        let b = g.body.join("\n");
        assert_eq!(b.matches("OpGroupNonUniformBitwiseOr %uint %c3 Reduce").count(), 2, "{b}");
        assert!(!b.contains("OpGroupNonUniformShuffle"), "{b}");
    }
}

#[cfg(test)]
mod wave64_compare_pairs {
    /// lib_ms_11456: a wave64 compare into an SGPR pair (as the listing names it now) writes both halves, so the
    /// 64-bit reader (EXEC from s[22:23]) finds lanes 32-63 in s23, not a stale counter.
    #[test]
    fn a_wave64_compare_into_a_pair_writes_both_halves() {
        for l in ["v_cmp_eq_i32_sdwa s[22:23], s29, v92 src0_sel:DWORD src1_sel:BYTE_0", "v_cmp_ne_i32_e64 s[22:23], -1, v14"] {
            let p = crate::reduce::tests::lines(&[l, "s_and_b64 exec, s[22:23], exec"]);
            let mut g = crate::gen::Gen::new("cs", true, true);
            g.wave64 = true;
            g.cs = Some(crate::gen::CsInfo { user: 2, tgid: vec![0], tid: 0, size: [64, 1, 1], tg_size: false });
            crate::translate::park_masks(&mut g, &[&p], &[vec![]]);
            g.exec_changes = true;
            g.insns(0, &p).expect("translates");
            let b = g.body.join("
");
            assert!(b.contains("OpStore %reg_s22") && b.contains("OpStore %reg_s23"), "{l}
{b}");
        }
    }
}
