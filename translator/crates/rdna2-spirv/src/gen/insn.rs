//! Instruction dispatch: ports of `Gen.insns`, `Gen.insn` and the `Gen._insn` chain of `tools/rdna2spirv.py`.
//!
//! `_insn` is one long `if`/`elif` chain in Python. Only the families ported so far are matched here; every
//! other instruction is refused, so a program is either translated exactly as Python does or not at all. A family
//! is ported with the guards Python tests before it in the chain, so the same instructions reach it.

use super::{File, Gen, Unsupported};
use crate::ir::{base_op, Insn, Kind, Operand};

/// Instructions that do nothing here (`NOOPS`).
pub const NOOPS: [&str; 27] = [
    "s_sleep",
    "v_nop",
    "v_pipeflush",
    "s_nop",
    "s_inst_prefetch",
    "s_endpgm",
    "s_setprio",
    "s_clause",
    "s_delay_alu",
    "s_waitcnt",
    "s_waitcnt_vscnt",
    "s_waitcnt_vmcnt",
    "s_waitcnt_expcnt",
    "s_waitcnt_lgkmcnt",
    "s_waitcnt_depctr",
    "s_icache_inv",
    "s_ttracedata",
    "s_ttracedata_imm",
    "s_code_end",
    "s_version",
    "ds_nop",
    "v_clrexcp",
    "s_atc_probe",
    "s_atc_probe_buffer",
    "s_incperflevel",
    "s_decperflevel",
    "s_wakeup",
];

/// VALU ops that are not lane-local (`NOT_LANE_LOCAL`).
const NOT_LANE_LOCAL: [&str; 10] = [
    "v_cmp",
    "v_readlane",
    "v_readfirstlane",
    "v_writelane",
    "v_permlane",
    "v_mbcnt",
    "v_interp",
    "v_div_scale",
    "v_mad_u64_u32",
    "v_mad_i64_i32",
];

/// DPP modifier prefixes (`DPP_MODS`).
const DPP_MODS: [&str; 7] = [
    "quad_perm",
    "row_",
    "wave_",
    "dpp8",
    "bank_mask",
    "bound_ctrl",
    "fi:",
];

/// The shortest run of lane-local instructions worth one `if (active)` (`MIN_ACTIVE_RUN`).
const MIN_ACTIVE_RUN: usize = 2;

/// What a lane-local instruction may not emit inside an active run (`RUN_FORBIDDEN`).
const RUN_FORBIDDEN: [&str; 15] = [
    "OpGroup",
    "OpControlBarrier",
    "OpMemoryBarrier",
    "OpImage",
    "OpDPd",
    "OpFwidth",
    "OpAtomic",
    "OpKill",
    "OpTerminateInvocation",
    "OpDemoteToHelperInvocation",
    "OpEmit",
    "OpEndPrimitive",
    "OpReturn",
    "OpFunctionCall",
    "OpLoopMerge",
];

/// Binary f32 ops (`F2`).
fn f2(op: &str) -> Option<&'static str> {
    Some(match op {
        "v_add_f32" => "OpFAdd",
        "v_sub_f32" => "OpFSub",
        "v_mul_f32" => "OpFMul",
        "v_max_f32" => "max",
        "v_min_f32" => "min",
        _ => return None,
    })
}

/// Unary f32 ops (`F1`).
fn f1(op: &str) -> Option<&'static str> {
    Some(match op {
        "v_rcp_f32" => "rcp",
        "v_rsq_f32" => "InverseSqrt",
        "v_sqrt_f32" => "Sqrt",
        "v_exp_f32" => "Exp2",
        "v_log_f32" => "Log2",
        "v_floor_f32" => "Floor",
        "v_fract_f32" => "Fract",
        "v_ceil_f32" => "Ceil",
        "v_trunc_f32" => "Trunc",
        _ => return None,
    })
}

impl Gen {
    /// True when `ins` only reads and writes this invocation's own registers (`lane_local`).
    fn lane_local(&self, ins: &Insn, block: usize, index: usize) -> bool {
        let op = base_op(&ins.op);
        op.starts_with("v_")
            && !NOOPS.contains(&op)
            && !NOT_LANE_LOCAL.iter().any(|p| op.starts_with(p))
            && !op.contains("_co_")
            && !ins.op.ends_with("_dpp")
            && !ins
                .mods
                .iter()
                .any(|m| DPP_MODS.iter().any(|p| m.starts_with(p)))
            && matches!(ins.args.first().map(|a| &a.kind), Some(Kind::Vgpr { .. }))
            && !self.lanes.writes[block][index]
            && !self.lanes.gathers_at(block, index)
    }

    /// Whether `ins` can change EXEC (`may_write_exec`).
    pub fn may_write_exec(ins: &Insn) -> bool {
        let op = base_op(&ins.op);
        op.contains("saveexec")
            || op.starts_with("v_cmpx")
            || ins
                .args
                .iter()
                .any(|x| matches!(&x.kind, Kind::Special(t) if t.starts_with("exec")))
    }

    /// Fails loudly if a lane-local instruction emitted something an active run can't hold (`check_lane_local`).
    fn check_lane_local(&self, ins: &Insn, start: usize) {
        let mut vgpr_ptrs: Vec<&str> = self
            .reg_ptrs
            .iter()
            .filter(|((f, _), _)| *f == File::Vgpr)
            .map(|(_, p)| p.as_str())
            .collect();
        for line in &self.body[start..] {
            let s = line.trim();
            let words: Vec<&str> = s.split_whitespace().collect();
            if words.len() > 4 && words[2] == "OpAccessChain" && words[4] == "%vgpr" {
                vgpr_ptrs.push(words[0]);
            }
            let rhs = s.rsplit(" = ").next().unwrap_or(s);
            // `compact` helpers (`%h_*`) are pure lane-local computations.
            let helper = rhs.starts_with("OpFunctionCall") && rhs.split_whitespace().nth(2).is_some_and(|f| f.starts_with("%h_"));
            let bad = (RUN_FORBIDDEN.iter().any(|f| rhs.starts_with(f)) && !helper)
                || (s.starts_with("OpStore ") && !vgpr_ptrs.contains(&words[1]));
            assert!(
                !bad,
                "{} is not lane-local inside an active run: {s}",
                ins.op
            );
        }
    }

    /// Translates a straight run of instructions of block `block` (`insns`): runs of lane-local VALU instructions
    /// share one `if (active)`.
    pub fn insns(&mut self, block: usize, seq: &[Insn]) -> Result<(), Unsupported> {
        let local: Vec<bool> = seq
            .iter()
            .enumerate()
            // RC_VALUE_CAPTURE sites stay outside active runs (their record is not lane-local code).
            .map(|(i, ins)| {
                self.exec_changes && !self.x.on && !self.value_capture_here(ins.pc as u32) && self.lane_local(ins, block, i)
            })
            .collect();
        let mut i = 0;
        while i < seq.len() {
            let mut j = i;
            while j < seq.len() && local[j] {
                j += 1;
            }
            if j - i < MIN_ACTIVE_RUN {
                self.insn(block, i, &seq[i])?;
                i += 1;
                continue;
            }
            let act = self.active_b();
            let (run, end) = (format!("{}_run", self.tmp()), format!("{}_end", self.tmp()));
            self.emit(format!("OpSelectionMerge {end} None"));
            self.emit(format!("OpBranchConditional {act} {run} {end}"));
            self.emit(format!("{run} = OpLabel"));
            self.active_run = true;
            for (k, ins) in seq.iter().enumerate().take(j).skip(i) {
                let start = self.body.len();
                self.insn(block, k, ins)?;
                self.check_lane_local(ins, start);
            }
            self.active_run = false;
            self.emit(format!("OpBranch {end}"));
            self.emit(format!("{end} = OpLabel"));
            i = j;
        }
        Ok(())
    }

    /// One instruction (`insn`). With `RC_OPSTATS` set, the lines each opcode emitted into the body are summed
    /// (`opstats`): which instructions make a module large.
    pub fn insn(&mut self, block: usize, index: usize, ins: &Insn) -> Result<(), Unsupported> {
        self.value_capture_at(ins.pc as u32);
        if self.outline_marks {
            self.body.push(format!("{} {}", crate::outline::BEGIN, ins.op));
            let r = self.insn_counted(block, index, ins);
            self.body.push(crate::outline::END.into());
            return r;
        }
        self.insn_counted(block, index, ins)
    }

    fn insn_counted(&mut self, block: usize, index: usize, ins: &Insn) -> Result<(), Unsupported> {
        if !opstats::on() {
            return self.insn_inner(block, index, ins);
        }
        let start = self.body.len();
        let r = self.insn_inner(block, index, ins);
        if self.ll.ms && self.ll.fail.is_none() {
            // The first instruction that still asks the subgroup names the refusal (`w64_lane_local::finish`).
            let sg = self.body[start..].iter().any(|l| l.contains("OpGroupNonUniform") || l.contains("%sg_lane"));
            if sg {
                self.ll_fail(format!("a subgroup operation for {} at {:#x}", ins.op, ins.pc));
            }
        }
        let cost: u64 = self.body[start..].iter().map(|l| opstats::cost(l)).sum();
        opstats::add(&ins.op, self.body.len().saturating_sub(start), cost);
        r
    }

    fn insn_inner(&mut self, block: usize, index: usize, ins: &Insn) -> Result<(), Unsupported> {
        self.insn_body(block, index, ins)?;
        let g = self.lanes.gather.get(block).and_then(|b| b.get(index));
        match g {
            Some(g) if !g.is_empty() => {
                let g = g.clone();
                self.mask_gather(&g)
            }
            _ => Ok(()),
        }
    }

    fn insn_body(&mut self, block: usize, index: usize, ins: &Insn) -> Result<(), Unsupported> {
        if self.witness {
            self.cur_pc = u32::try_from(ins.pc).unwrap_or(u32::MAX);
            self.cur_base = super::memory::witness_base_sgpr(ins);
        }
        self.cur_insn = (block, index);
        self.cur_masks = self.lanes.masks[block][index].clone();
        self.write_all_lanes = self.lanes.writes[block][index];
        self.cur_either = self.lanes.either[block][index].clone();
        self.cur_vcc_data = self.lanes.vcc_data_at(block, index);
        self.x.cur_scc_dead = (self.x.on || self.ll.on || self.w32_scc_dead)
            && self
                .x
                .scc_live
                .as_ref()
                .is_some_and(|l| !l.contains(&(block, index)));
        if self.ll.on {
            self.ll.site = Some(crate::w64_lane_local::Site::Insn(block, index));
            self.x.pos = (block, index);
            if self.ll.level2 && self.ll.red.contains(&(block, index)) {
                // PL6 (Y2) RC_MS_LANE_LOCAL=2: a reduction step over the lane's own value (`LaneLocal::red`).
                let pc = self.ll_pc();
                self.ll.assume.push(format!("reduce-own@{pc:#x}"));
                let op = base_op(&ins.op);
                if ins.op.ends_with("_dpp") {
                    return Ok(());
                }
                if op.starts_with("v_permlane") || op == "v_readlane_b32" {
                    let v = self.src_u(&ins.args[1])?;
                    return self.dst(&ins.args[0], &v);
                }
            }
            if self.ll.level3 && !self.ll.red.contains(&(block, index)) {
                let pc = self.ll_pc();
                if base_op(&ins.op).starts_with("v_permlane") {
                    // PL6 (Y2) RC_MS_LANE_LOCAL=3: the lane's own value.
                    self.ll.assume.push(format!("permlane-own@{pc:#x}"));
                    let v = self.src_u(&ins.args[1])?;
                    return self.dst(&ins.args[0], &v);
                }
                if let Some(plain) = ins.op.strip_suffix("_dpp") {
                    // PL6 (Y2) RC_MS_LANE_LOCAL=3: the op on the lane's own src0 (no lane shuffle).
                    self.ll.assume.push(format!("dpp-own@{pc:#x}"));
                    let dpp_mod = |m: &String| {
                        ["quad_perm", "row_", "bank_mask", "fi:", "bound_ctrl", "dpp8"].iter().any(|k| m.starts_with(k))
                    };
                    let mut own = ins.clone();
                    own.op = format!("{plain}_e32");
                    own.mods.retain(|m| !dpp_mod(m));
                    return self.insn_body(block, index, &own);
                }
            }
        }
        if self.x.on {
            self.x.pos = (block, index);
            self.x_memory_order(base_op(&ins.op));
        } else if self.w32_flow {
            self.x.pos = (block, index);
        }
        self.vcc_half_mask = self.wave64
            && ins.args.first().is_some_and(
                |d| matches!(&d.kind, Kind::Special(t) if t == "vcc_lo" || t == "vcc_hi"),
            )
            && self.vcc_half_keeps_mask(ins);
        if let Some(r) = self.red_insn(block, index, ins) {
            return r;
        }
        if ins.op.ends_with("_dpp") {
            return self.dpp_insn(ins);
        }
        if !ins.op.ends_with("_sdwa") {
            return self.semantics(ins);
        }
        // SDWA: each source narrowed to src<i>_sel before the op, a VGPR result placed at dst_sel.
        let op = base_op(&ins.op);
        let sel = |key: &str, default: &str| {
            ins.mods
                .iter()
                .find_map(|m| m.strip_prefix(key).and_then(|v| v.strip_prefix(':')))
                .unwrap_or(default)
                .to_string()
        };
        let mut sdwa = ins.clone();
        let first = usize::from(!op.starts_with("v_cmpx"));
        for (i, key) in ["src0_sel", "src1_sel"].iter().enumerate() {
            let j = first + i;
            if let Some(arg) = sdwa.args.get_mut(j) {
                let s = sel(key, "DWORD");
                if s != "DWORD" || arg.sext.is_some_and(|x| x) {
                    arg.sdwa_sel = Some(s);
                }
            }
        }
        if !op.starts_with("v_cmp") {
            if let Some(d) = sdwa.args.first_mut() {
                d.sdwa_dst = Some((sel("dst_sel", "DWORD"), sel("dst_unused", "UNUSED_PAD")));
            }
        }
        self.semantics(&sdwa)
    }

    /// The instruction's semantics (`_insn`).
    pub(super) fn semantics(&mut self, ins: &Insn) -> Result<(), Unsupported> {
        let op = base_op(&ins.op);
        let a = &ins.args;
        let mods = &ins.mods;
        if NOOPS.contains(&op) || op.starts_with("s_waitcnt") {
            return Ok(());
        }
        let refuse = || Err(Unsupported(format!("rust: {op}")));
        if let Some(r) = self.alu_vsms(ins, op) {
            return r;
        }
        if let Some(r) = self.f16_ops(ins, op) {
            return r;
        }
        match op {
            "s_sendmsg" if matches!(self.stage.as_str(), "vs" | "ms") => {
                self.sendmsg_vsms(a).unwrap_or_else(refuse)
            }
            "exp" if matches!(self.stage.as_str(), "vs" | "ms") => self.export_vsms(ins),
            // End of the POPS ordered section: the interlock already ends at shader exit.
            "s_sendmsg"
                if a.first()
                    .is_some_and(|x| x.text().contains("MSG_ORDERED_PS_DONE")) =>
            {
                Ok(())
            }
            "v_interp_p1_f32" | "v_interp_p2_f32" | "v_interp_mov_f32" => self.interp_f32(op, ins),
            "v_interp_p1ll_f16" | "v_interp_p1lv_f16" | "v_interp_p2_f16" => {
                self.interp_f16(op, ins)
            }
            "exp" => self.export(ins),
            "s_wqm_b64" | "s_wqm_b32" => self.wqm(op, a),
            "v_readlane_b32" => self.readlane(a),
            "v_permlane16_b32" | "v_permlanex16_b32" => self.permlane16(op, a, mods),
            "v_writelane_b32" => self.writelane(a),
            "s_cmp_eq_u64" | "s_cmp_lg_u64" => self.s_cmp_u64(op, a),
            "s_setreg_imm32_b32" | "s_setreg_b32" => self.mode_write(op, a),
            "s_round_mode" => self.round_mode_op(op, a),
            "s_cmov_b32" | "s_cmovk_i32" => self.cmov_b32(op, a),
            "s_sendmsg" => refuse(),
            "s_getpc_b64" => self.s_getpc(ins),
            "ds_bpermute_b32" => self.ds_bpermute(a, mods),
            "ds_swizzle_b32" => self.ds_swizzle(a, mods),
            "v_xnor_b32" => self.xnor(a),
            "v_add_f64" | "v_cvt_f32_f64" => self.f64_op(op, a, mods),
            _ if super::int16::is_int16(op) => self.int16(ins, op),
            "s_denorm_mode" => Err(Unsupported(format!(
                "{op}: denormal mode writes are not modelled"
            ))),
            "s_mov_b32" if matches!(&a[0].kind, Kind::Special(t) if t == "exec_lo" || t == "exec_hi") =>
            {
                if self.mov_exec_half(a)? {
                    return Ok(());
                }
                let v = self.src_u(&a[1])?;
                self.dst(&a[0], &v)
            }
            "v_sin_f32" | "v_cos_f32" => self.sin_cos(op, a, mods),
            "v_sin_f16" | "v_cos_f16" => self.sin_cos_f16(op, a, mods),
            "s_not_b32" => self.s_not(a),
            "v_mad_u32_u16" | "v_mad_i32_i16" => self.mad_u16(op, a, mods),
            _ if op.ends_with("_saveexec_b64") || op.ends_with("_saveexec_b32") => {
                self.saveexec(op, a).unwrap_or_else(refuse)
            }
            "v_bfrev_b32" => {
                let x = self.src_u(&a[1])?;
                let r = self.tmp();
                self.emit(format!("{r} = OpBitReverse %uint {x}"));
                self.dst(&a[0], &r)
            }
            "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                let n = u32::from(op.as_bytes()[op.len() - 1] - b'0');
                let x = self.src_u(&a[1])?;
                let [s, m, r] = std::array::from_fn(|_| self.tmp());
                let (c, ff) = (self.cu(8 * n), self.cu(0xFF));
                self.emit(format!("{s} = OpShiftRightLogical %uint {x} {c}"));
                self.emit(format!("{m} = OpBitwiseAnd %uint {s} {ff}"));
                self.emit(format!("{r} = OpConvertUToF %float {m}"));
                let r = self.clamp_mods(&r, mods, true);
                let u = self.tou(&r);
                self.dst(&a[0], &u)
            }
            "v_max3_f32" | "v_min3_f32" => {
                let (x, y, z) = (self.src_f(&a[1])?, self.src_f(&a[2])?, self.src_f(&a[3])?);
                let f = if op.contains("max") { "NMax" } else { "NMin" };
                let m = self.nminmax_f32(f, &x, &y, &a[2]);
                let r = self.nminmax_f32(f, &m, &z, &a[3]);
                let r = self.clamp_mods(&r, mods, true);
                let u = self.tou(&r);
                self.dst(&a[0], &u)
            }
            "v_mov_b32" | "s_mov_b32" => {
                let mut lit_val = None;
                if op == "s_mov_b32"
                    && matches!(a[0].kind, Kind::Sgpr { .. })
                    && self.desc_cache_ok()
                {
                    lit_val = match a[1].kind {
                        Kind::Imm(v) => Some(v as u32),
                        Kind::Sgpr { r, .. } => self.sgpr_imm.get(&r).copied(),
                        _ => None,
                    };
                }
                let v = self.src_u(&a[1])?;
                self.dst(&a[0], &v)?;
                if let (Some(lit), Some(r)) = (lit_val, a[0].reg()) {
                    self.sgpr_imm.insert(r, lit);
                }
                Ok(())
            }
            "v_lshl_or_b32" | "v_lshl_add_u32" | "v_add_lshl_u32" | "v_or3_b32" | "v_xor3_b32"
            | "v_add3_u32" => self.three_source_int(op, a),
            _ if op.starts_with("s_load_dword") || op.starts_with("s_buffer_load_dword") => {
                self.scalar_load(op, a, mods)
            }
            "s_bitreplicate_b64_b32" => self.s_bitreplicate(a),
            "v_rndne_f32" => {
                let x = self.src_f(&a[1])?;
                let r = self.tmp();
                self.emit(format!("{r} = OpExtInst %float %glsl RoundEven {x}"));
                let r = self.clamp_mods(&r, mods, true);
                let u = self.tou(&r);
                self.dst(&a[0], &u)
            }
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => self.mbcnt(op, a),
            "v_cvt_f32_f16" => self.cvt_f32_f16(a, mods),
            "v_cvt_f16_f32" => self.cvt_f16_f32(a, mods),
            "s_andn2_wrexec_b64" | "s_andn2_wrexec_b32" | "s_andn1_wrexec_b64"
            | "s_andn1_wrexec_b32" => self.wrexec(op, a),
            "s_bfm_b64" => self.s_bfm_b64(a),
            "s_not_b64" => self.s_not_b64(a),
            "s_ff1_i32_b32" if !self.holds_lane_mask(&a[1]) => self.ffb(op, a),
            "v_ffbl_b32" | "v_ffbh_u32" | "s_flbit_i32_b32" => self.ffb(op, a),
            "s_ff1_i32_b64" | "s_ff1_i32_b32" | "s_ff0_i32_b64" | "s_ff0_i32_b32" => {
                self.s_ff(op, a)
            }
            "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => self.shift64(op, a),
            "v_bfi_b32" => self.v_bfi(a),
            "s_absdiff_i32" => self.s_absdiff(a),
            "s_flbit_i32_b64" | "s_flbit_i32_i64" => self.s_flbit64(op, a),
            "v_ffbh_i32" | "s_flbit_i32" => self.ffbh_i32(op, a),
            "s_sext_i32_i8" | "s_sext_i32_i16" => self.s_sext(op, a),
            "v_bfm_b32" => self.v_bfm(a),
            "v_cvt_pk_u8_f32" => self.cvt_pk_u8(a),
            "v_mul_i32_i24" | "v_mad_i32_i24" => self.mul_i24(op, a),
            "v_mul_hi_i32" => self.mul_hi_i32(a),
            "v_cvt_pk_u16_u32" | "v_cvt_pk_i16_i32" => self.cvt_pk_16(op, a, mods),
            "v_alignbit_b32" => self.alignbit(a),
            "v_pk_add_f16" | "v_pk_mul_f16" | "v_pk_fma_f16" => self.pk_f16(op, a, mods),
            "v_dot4_i32_i8" | "v_dot4c_i32_i8" if self.dot4_i8_helper(op, a, mods)? => Ok(()),
            "v_dot4_i32_i8" | "v_dot4c_i32_i8" => self.dot4_i8(op, a, mods),
            "v_pack_b32_f16" => self.pack_b32_f16(a, mods),
            "v_frexp_mant_f32" | "v_frexp_exp_i32_f32" | "v_ldexp_f32" => self.frexp_ldexp(op, a, mods),
            "v_add_nc_i32" | "v_sub_nc_i32" => self.add_nc_clamp(op, a, mods),
            _ if (op.starts_with("v_cmp_") || op.starts_with("v_cmpx_"))
                && (op.ends_with("_u64") || op.ends_with("_i64"))
                && !op.contains("class") =>
            {
                self.cmp64(op, a)
            }
            "s_min_i32" | "s_max_i32" => self.s_minmax_i32(op, a),
            "s_abs_i32" => self.s_abs_i32(a),
            "s_bitset0_b32" | "s_bitset1_b32" => self.s_bitset_b32(op, a),
            "v_not_b32" => self.v_not(a),
            "v_mul_legacy_f32" => self.mul_legacy(a, mods),
            "v_cvt_pkrtz_f16_f32" => self.cvt_pkrtz(a),
            "v_cvt_pknorm_i16_f32" | "v_cvt_pknorm_u16_f32" => self.cvt_pknorm_f32(op, a, mods),
            "v_cvt_u16_f16" | "v_cvt_i16_f16" => self.cvt_16_f16(op, a, mods),
            "s_brev_b64" => self.s_brev64(op, a),
            "v_mad_u64_u32" | "v_mad_i64_i32" => self.mad_64_32(op, a, mods),
            "s_bcnt1_i32_b64" | "s_bcnt1_i32_b32" | "s_bcnt0_i32_b64" | "s_bcnt0_i32_b32" => self.s_bcnt(op, a),
            "v_fma_mix_f32" => self.fma_mix_f32(a, mods),
            "v_med3_f32" => self.med3_f32(a, mods),
            "v_swap_b32" | "s_brev_b32" | "s_ashr_i32" => self.misc_small(op, a),
            "s_barrier" => {
                if self.stage != "cs" && self.stage != "ms" {
                    return Err(Unsupported("s_barrier outside compute".into()));
                }
                let at = match self.ll.site {
                    Some(crate::w64_lane_local::Site::Insn(b, i)) => Some((b, i)),
                    _ => None,
                };
                if self.ll.ms && (self.ll.drop_barriers || at.is_some_and(|p| self.ll.drop_at.contains(&p))) {
                    // PL6 (Y2): a lane-local mesh program with no data crossing lanes in workgroup memory.
                    return Ok(());
                }
                if self.x.inline {
                    let (c2, sem) = (self.cu(2), self.cu(0x948));
                    self.emit(format!("OpControlBarrier {c2} {c2} {sem}"));
                    self.x.dirty = 0;
                    return Ok(());
                }
                if self.x.on || self.bar_rounds {
                    // The wave waits in the scheduler until every wave not done waits too (assemble).
                    self.emit("OpStore %x_bar %true");
                    self.x_split();
                    return Ok(());
                }
                let (c2, sem) = (self.cu(2), self.cu(0x108));
                self.emit(format!("OpControlBarrier {c2} {c2} {sem}"));
                Ok(())
            }
            _ if op.starts_with("ds_")
                && !matches!(op, "ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32") =>
            {
                self.lds_op(op, a, mods)
            }
            "image_sample_o" | "image_sample_lz_o" | "image_sample_l_o" | "image_sample_b_o"
            | "image_sample_c_lz_o" | "image_sample_c_o" | "image_sample_c_b_o" | "image_sample_cl_o"
            | "image_sample_b_cl_o" | "image_sample_c_cl_o" | "image_sample_c_b_cl_o" | "image_sample"
            | "image_sample_lz" | "image_sample_l" | "image_sample_b" | "image_sample_c_lz"
            | "image_sample_c_l" | "image_sample_c" | "image_sample_c_b" | "image_sample_cl"
            | "image_sample_b_cl" | "image_sample_c_cl" | "image_sample_c_b_cl" | "image_sample_d"
            | "image_sample_d_cl" | "image_load" | "image_gather4_lz" | "image_gather4_l"
            | "image_gather4_lz_o" | "image_gather4_l_o" => self.image_op(op, a, mods),
            "image_get_lod" => self.image_get_lod(a, mods),
            "image_bvh_intersect_ray" | "image_bvh64_intersect_ray" => self.image_bvh(op, a, mods),
            _ if super::image_misc::is_image_misc(op) => self.image_misc(op, a, mods),
            "image_store" => {
                if a.first()
                    .is_some_and(|x| !matches!(x.kind, Kind::Vgpr { .. }))
                {
                    return Err(Unsupported(format!("{op} data")));
                }
                let dim = mods
                    .iter()
                    .find(|m| m.starts_with("dim:"))
                    .map_or("dim:SQ_RSRC_IMG_2D", String::as_str);
                self.image_store(a, mods, dim)
            }
            "s_movk_i32" => self.s_movk(a),
            "s_mulk_i32" | "s_addk_i32" => self.s_opk(op, a),
            "v_readfirstlane_b32" => self.readfirstlane(a),
            "v_add_co_u32" | "v_add_co_ci_u32" | "v_sub_co_u32" | "v_sub_co_ci_u32"
            | "v_subrev_co_u32" | "v_subrev_co_ci_u32" => self.add_co(op, a, mods),
            "v_min3_i32" | "v_min3_u32" | "v_max3_i32" | "v_max3_u32" | "v_med3_i32"
            | "v_med3_u32" => self.minmax3(op, a),
            "buffer_load_format_x"
            | "buffer_load_format_xy"
            | "buffer_load_format_xyz"
            | "buffer_load_format_xyzw"
            | "buffer_load_format_d16_x"
            | "buffer_load_format_d16_xy"
            | "buffer_load_format_d16_xyz"
            | "buffer_load_format_d16_xyzw" => self.buffer_load_format(op, a, mods, None),
            "tbuffer_load_format_x"
            | "tbuffer_load_format_xy"
            | "tbuffer_load_format_xyz"
            | "tbuffer_load_format_xyzw"
            | "tbuffer_load_format_d16_x"
            | "tbuffer_load_format_d16_xy"
            | "tbuffer_load_format_d16_xyz"
            | "tbuffer_load_format_d16_xyzw" => {
                let code = self.mtbuf_format(op, mods)?;
                self.buffer_load_format(&op[1..], a, mods, Some(code))
            }
            "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64"
            | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" | "s_cselect_b64" => self.logic_b64(op, a),
            "v_and_or_b32" | "v_mad_u32_u24" | "v_mul_hi_u32" | "v_subrev_f32" => {
                self.valu_misc(op, a, mods)
            }
            "v_cmp_class_f32" | "v_cmpx_class_f32" | "v_cmp_class_f16" | "v_cmpx_class_f16" => {
                self.cmp_class_f32(a, op.starts_with("v_cmpx_"), op.ends_with("f16"), mods)
            }
            "s_mul_hi_u32" => self.s_mul_hi_u32(a),
            "v_bfe_u32" | "v_bfe_i32" => self.v_bfe(op, a),
            _ if op.starts_with("s_bitcmp") => self.bitcmp(op, a),
            "buffer_store_format_x"
            | "buffer_store_format_xy"
            | "buffer_store_format_xyz"
            | "buffer_store_format_xyzw"
            | "buffer_store_format_d16_x"
            | "buffer_store_format_d16_xy"
            | "buffer_store_format_d16_xyz"
            | "buffer_store_format_d16_xyzw" => self.buffer_store_format(op, a, mods, None),
            "tbuffer_store_format_x"
            | "tbuffer_store_format_xy"
            | "tbuffer_store_format_xyz"
            | "tbuffer_store_format_xyzw"
            | "tbuffer_store_format_d16_x"
            | "tbuffer_store_format_d16_xy"
            | "tbuffer_store_format_d16_xyz"
            | "tbuffer_store_format_d16_xyzw" => {
                let code = self.mtbuf_format(op, mods)?;
                self.buffer_store_format(&op[1..], a, mods, Some(code))
            }
            _ if op.starts_with("buffer_atomic_") => self.buffer_atomic(op, a, mods),
            _ if op.starts_with("global_") => self.global_op(op, a, mods),
            _ if op.starts_with("buffer_store_dword") => self.buffer_store_raw(op, a, mods),
            _ if op.starts_with("buffer_load_dword") => self.buffer_load(op, a, mods),
            _ if super::buffer_sub::buffer_sub16(op).is_some() => self.buffer_sub(op, a, mods),
            "buffer_load_ubyte" | "buffer_load_sbyte" | "buffer_load_ushort"
            | "buffer_load_sshort" => self.buffer_load_sub(op, a, mods),
            "v_mul_lo_u32" | "v_min_u32" | "v_max_u32" | "v_min_i32" | "v_max_i32" => {
                self.int_minmax_mul(op, a)
            }
            "s_pack_ll_b32_b16" | "s_pack_lh_b32_b16" | "s_pack_hh_b32_b16" => self.s_pack(op, a),
            "v_cndmask_b32" => self.cndmask(a),
            _ if (op.starts_with("v_cmp_") && !op.starts_with("v_cmp_class"))
                || (op.starts_with("v_cmpx_") && !op.starts_with("v_cmpx_class"))
                || op.starts_with("s_cmp_")
                || op.starts_with("s_cmpk_") =>
            {
                self.compare_op(op, a, mods)
            }
            "v_fma_f32" | "v_fmac_f32" | "v_fmaak_f32" | "v_fmamk_f32" => self.fma_f32(op, a, mods),
            "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => self.shift_rev_b64(op, a),
            "s_bfe_u32" | "s_bfe_i32" => self.s_bfe(op, a),
            "s_mov_b64" => self.mov64(&a[0], &a[1]),
            "s_bfm_b32" => self.s_bfm_b32(a),
            "s_add_u32" | "s_addc_u32" | "s_sub_u32" | "s_subb_u32" => self.s_add_carry(op, a),
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                self.s_lshl_add(op, a)
            }
            "s_add_i32" | "s_sub_i32" | "s_min_u32" | "s_max_u32" | "s_xor_b32" | "s_andn2_b32"
            | "s_cselect_b32" | "s_orn2_b32" | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" => {
                self.sop2_misc(op, a)
            }
            "v_cvt_f32_u32" | "v_cvt_f32_i32" => self.cvt_f32_int(op, a, mods),
            "v_cvt_u32_f32" | "v_cvt_i32_f32" => self.cvt_int_f32(op, a),
            "v_add_nc_u32" | "v_sub_nc_u32" | "v_subrev_nc_u32"
                if mods.iter().any(|m| m == "clamp") =>
            {
                self.add_nc_clamp(op, a, mods)
            }
            "v_subrev_nc_u32" => self.valu_misc(op, a, mods),
            "v_add_nc_u32" | "v_sub_nc_u32" | "v_and_b32" | "v_or_b32" | "v_xor_b32"
            | "v_mul_u32_u24" => self.u2_s2(op, a, false),
            "s_and_b32" | "s_or_b32" | "s_lshl_b32" | "s_lshr_b32" | "s_mul_i32" => {
                self.u2_s2(op, a, true)
            }
            _ if super::valu::shift_rev(op).is_some() => {
                self.shift_rev(super::valu::shift_rev(op).expect("shift"), a)
            }
            _ if f2(op).is_some() => {
                let (x, y) = (self.src_f(&a[1])?, self.src_f(&a[2])?);
                let k = f2(op).expect("F2");
                let mut r = self.tmp();
                if k == "max" || k == "min" {
                    let g = if k == "max" { "NMax" } else { "NMin" };
                    r = self.nminmax_f32(g, &x, &y, &a[2]);
                } else {
                    self.emit(format!("{r} = {k} %float {x} {y}"));
                }
                let r = self.clamp_mods(&r, mods, true);
                let u = self.tou(&r);
                self.dst(&a[0], &u)
            }
            _ if f1(op).is_some() => {
                let k = f1(op).expect("F1");
                let x = self.src_f(&a[1])?;
                let mut r = self.tmp();
                if matches!(k, "Floor" | "Ceil" | "Fract") {
                    r = self.round_f32_flushed(k, &x);
                } else if k == "rcp" {
                    self.emit(format!("{r} = OpFDiv %float %f1 {x}"));
                } else {
                    self.emit(format!("{r} = OpExtInst %float %glsl {k} {x}"));
                }
                let r = self.clamp_mods(&r, mods, true);
                let u = self.tou(&r);
                self.dst(&a[0], &u)
            }
            _ => refuse(),
        }
    }

    /// `v_lshl_or_b32`, `v_lshl_add_u32`, `v_add_lshl_u32`, `v_or3_b32`, `v_xor3_b32`, `v_add3_u32`.
    fn three_source_int(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let x = self.src_u(&a[1])?;
        let y = self.src_u(&a[2])?;
        let z = self.src_u(&a[3])?;
        let r = self.tmp();
        match op {
            "v_lshl_or_b32" | "v_lshl_add_u32" => {
                let (s, m) = (self.tmp(), self.tmp());
                let c31 = self.cu(31);
                self.emit(format!("{m} = OpBitwiseAnd %uint {y} {c31}"));
                self.emit(format!("{s} = OpShiftLeftLogical %uint {x} {m}"));
                let k = if op == "v_lshl_or_b32" {
                    "OpBitwiseOr"
                } else {
                    "OpIAdd"
                };
                self.emit(format!("{r} = {k} %uint {s} {z}"));
            }
            "v_add_lshl_u32" => {
                let (s, m) = (self.tmp(), self.tmp());
                self.emit(format!("{s} = OpIAdd %uint {x} {y}"));
                let c31 = self.cu(31);
                self.emit(format!("{m} = OpBitwiseAnd %uint {z} {c31}"));
                self.emit(format!("{r} = OpShiftLeftLogical %uint {s} {m}"));
            }
            _ => {
                let k = match op {
                    "v_or3_b32" => "OpBitwiseOr",
                    "v_xor3_b32" => "OpBitwiseXor",
                    _ => "OpIAdd",
                };
                let s = self.tmp();
                self.emit(format!("{s} = {k} %uint {x} {y}"));
                self.emit(format!("{r} = {k} %uint {s} {z}"));
            }
        }
        self.dst(&a[0], &r)
    }

    /// VOP3 output modifiers on an f32 result: omod, then clamp (`clamp_mods`).
    pub fn clamp_mods(&mut self, v: &str, mods: &[String], allow_omod: bool) -> String {
        let mut v = v.to_string();
        if allow_omod {
            for m in mods {
                let k = match m.as_str() {
                    "mul:2" => 2.0,
                    "mul:4" => 4.0,
                    "div:2" => 0.5,
                    _ => continue,
                };
                let c = self.fconst(k);
                let g = self.tmp();
                self.emit(format!("{g} = OpFMul %float {v} {c}"));
                v = g;
            }
        }
        if mods.iter().any(|m| m == "clamp") {
            let g = self.tmp();
            self.clamp01("%float", &g, &v, "%f0", "%f1");
            return g;
        }
        v
    }

    /// `g` = the clamp output modifier of `v` to [lo, hi] (`ty` float, double or v2float). FClamp; with
    /// RC_CLAMP_NAN=1 NMin(NMax(v, lo), hi): the console's DX10 clamp gives 0 for NaN, FClamp(NaN) is undefined
    /// (NVIDIA keeps the NaN under SignedZeroInfNanPreserve). NMax/NMin return the non-NaN operand.
    pub(super) fn clamp01(&mut self, ty: &str, g: &str, v: &str, lo: &str, hi: &str) {
        if clamp_nan() {
            let n = self.tmp();
            self.emit(format!("{n} = OpExtInst {ty} %glsl NMax {v} {lo}"));
            self.emit(format!("{g} = OpExtInst {ty} %glsl NMin {n} {hi}"));
        } else {
            self.emit(format!("{g} = OpExtInst {ty} %glsl FClamp {v} {lo} {hi}"));
        }
    }
}

/// RC_CLAMP_NAN=1: the VOP3 clamp modifier maps NaN to 0 (`Gen::clamp01`). Unset: FClamp, no module changes.
pub fn clamp_nan() -> bool {
    pl6_env::var_os("RC_CLAMP_NAN").is_some_and(|v| v == "1")
}

impl Gen {
    /// `s_getpc_b64`: the address of the next instruction, code base (push constants 34-35) + its offset.
    fn s_getpc(&mut self, ins: &Insn) -> Result<(), Unsupported> {
        // Beyond Python: code also parks the address in the vcc pair (data in %vcc / %vcc_hi). In wave64 too:
        // the write leaves VCC plain data (lane_masks drops it from the masks), the form `s_add_u32 vcc_lo`,
        // `s_mov_b64 s[a:b], vcc` and the memory operands read back from %vcc / %vcc_hi.
        let to_vcc = matches!(&ins.args[0].kind, Kind::Special(t) if t == "vcc");
        let r = match ins.args[0].kind {
            Kind::Sgpr { r, n: 2 } => r,
            _ if to_vcc => 0,
            _ => return Err(Unsupported("s_getpc_b64 destination".into())),
        };
        let Some(enc) = &ins.enc else {
            return Err(Unsupported("s_getpc_b64 without encoding".into()));
        };
        let nxt = (ins.pc + enc.len()) as u32;
        let [lo, hi, s, rlo, c, rhi] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{lo} = OpLoad %uint %ud_code_lo_p"));
        self.emit(format!("{hi} = OpLoad %uint %ud_code_hi_p"));
        let cn = self.cu(nxt);
        self.emit(format!("{s} = OpIAddCarry %umul {lo} {cn}"));
        self.emit(format!("{rlo} = OpCompositeExtract %uint {s} 0"));
        self.emit(format!("{c} = OpCompositeExtract %uint {s} 1"));
        self.emit(format!("{rhi} = OpIAdd %uint {hi} {c}"));
        if to_vcc {
            self.emit(format!("OpStore %vcc {rlo}"));
            self.emit(format!("OpStore %vcc_hi {rhi}"));
            self.vcc_data = true;
        } else {
            self.store_reg(File::Sgpr, r, &rlo);
            self.store_reg(File::Sgpr, r + 1, &rhi);
        }
        self.uses_codebase = true;
        self.cu(3);
        self.cu(4);
        Ok(())
    }
}

/// `RC_OPSTATS`: body lines emitted per opcode, summed over the process (printed by `opstats::print`).
pub mod opstats {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    pub fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| pl6_env::var_os("RC_OPSTATS").is_some())
    }

    fn table() -> &'static Mutex<HashMap<String, (u64, u64, u64)>> {
        static T: OnceLock<Mutex<HashMap<String, (u64, u64, u64)>>> = OnceLock::new();
        T.get_or_init(Default::default)
    }

    pub fn add(op: &str, lines: usize, cost: u64) {
        let mut t = table().lock().unwrap();
        let e = t.entry(op.to_string()).or_default();
        e.0 += 1;
        e.1 += lines as u64;
        e.2 += cost;
    }

    /// A rough machine-code weight of one emitted line (`RC_OPSTATS`'s "cost" column, a static proxy for the
    /// driver's ISA size): register-file loads/stores, bitcasts, labels and merges are free after the driver's
    /// mem2reg; a memory access, image op, subgroup op or helper call is several instructions; 64-bit integer
    /// arithmetic two.
    pub fn cost(line: &str) -> u64 {
        let t = line.trim_start();
        let op = t
            .split_whitespace()
            .find(|w| w.starts_with("Op"))
            .unwrap_or("");
        match op {
            "" | "OpLabel" | "OpSelectionMerge" | "OpLoopMerge" | "OpBranch" | "OpBitcast" | "OpCopyObject"
            | "OpPhi" | "OpCompositeExtract" | "OpCompositeConstruct" | "OpUndef" => 0,
            "OpLoad" | "OpStore" => {
                if t.contains("Aligned") || t.contains("PSB") {
                    3
                } else {
                    0
                }
            }
            "OpAccessChain" | "OpInBoundsAccessChain" => {
                if t.contains("_PSB_") || t.contains("PhysicalStorage") {
                    2
                } else {
                    0
                }
            }
            "OpConvertUToPtr" => 1,
            "OpFunctionCall" => {
                if t.contains("%h_host_addr ") {
                    24
                } else if t.contains("%h_flush_f32 ") {
                    5
                } else {
                    10
                }
            }
            "OpBranchConditional" | "OpSwitch" => 2,
            _ if op.starts_with("OpImage") => 6,
            _ if op.starts_with("OpGroupNonUniform") => 3,
            _ if op.starts_with("OpAtomic") => 4,
            "OpExtInst" => 2,
            _ => {
                if t.contains(" %ulong ") || t.contains(" %long ") || t.contains(" %double ") {
                    2
                } else {
                    1
                }
            }
        }
    }

    /// The opcodes by lines emitted, largest first: (op, count, lines, cost).
    pub fn snapshot() -> Vec<(String, u64, u64, u64)> {
        let t = table().lock().unwrap();
        let mut v: Vec<_> = t.iter().map(|(k, (c, l, w))| (k.clone(), *c, *l, *w)).collect();
        v.sort_by(|a, b| b.3.cmp(&a.3));
        v
    }
}

#[cfg(test)]
mod clamp_nan_tests {
    /// RC_CLAMP_NAN=1: the clamp modifier is NMin(NMax(x, 0), 1). Reference semantics (NMax/NMin return the
    /// non-NaN operand): NaN -> 0, +Inf -> 1, -Inf -> 0, -0 -> +0 or -0 (a zero), a denormal stays (DenormPreserve).
    fn reference(x: f32) -> f32 {
        let nmax = |a: f32, b: f32| if a.is_nan() { b } else if b.is_nan() { a } else { a.max(b) };
        let nmin = |a: f32, b: f32| if a.is_nan() { b } else if b.is_nan() { a } else { a.min(b) };
        nmin(nmax(x, 0.0), 1.0)
    }

    #[test]
    fn the_clamp_modifier_maps_nan_to_zero() {
        assert_eq!(reference(f32::NAN), 0.0);
        assert_eq!(reference(f32::INFINITY), 1.0);
        assert_eq!(reference(f32::NEG_INFINITY), 0.0);
        assert_eq!(reference(-0.0), 0.0);
        assert_eq!(reference(f32::from_bits(1)).to_bits(), 1);
        assert_eq!(reference(0.5), 0.5);
        let src = crate::reduce::tests::lines(&["v_add_f32_e64 v0, v1, v2 clamp"]);
        let body = |on: bool| {
            if on {
                std::env::set_var("RC_CLAMP_NAN", "1");
            }
            let mut g = crate::gen::Gen::new("ps", true, true);
            crate::translate::park_masks(&mut g, &[&src], &[vec![]]);
            g.insns(0, &src).expect("translates");
            std::env::remove_var("RC_CLAMP_NAN");
            g.body.join("\n")
        };
        let off = body(false);
        assert!(off.contains("FClamp") && !off.contains("NMax"), "{off}");
        let on = body(true);
        assert!(!on.contains("FClamp") && on.contains("NMax") && on.contains("NMin"), "{on}");
    }
}
