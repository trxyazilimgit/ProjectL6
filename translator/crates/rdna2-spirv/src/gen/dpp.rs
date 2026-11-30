//! DPP (data-parallel primitives) on a VOP1/VOP2/VOPC src0 (`Gen.dpp_insn` in `tools/rdna2spirv.py`, native
//! waves only): quad_perm, row_shl/shr/ror/share/xmask/mirror/half_mirror and dpp8, then row_mask / bank_mask
//! and bound_ctrl / fi decide which lanes update. DPP16/8 never reaches beyond its 16/8-lane group, so the source
//! lane is always in the reading lane's own subgroup: exact on any subgroup at least 16 wide, and under the
//! partial-wave model of the wave64 graphics emulation (`lanes.rs`) as well.

use super::{Gen, Unsupported};
use crate::ir::{base_op, Insn, Kind, Operand};

fn number(mods: &[String], key: &str, default: u32) -> Result<u32, Unsupported> {
    for m in mods {
        if let Some(v) = m.strip_prefix(key).and_then(|v| v.strip_prefix(':')) {
            return parse_int(v).ok_or_else(|| Unsupported(format!("DPP {key}")));
        }
    }
    Ok(default)
}

fn parse_int(v: &str) -> Option<u32> {
    let v = v.trim();
    if let Some(h) = v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        u32::from_str_radix(h, 16).ok()
    } else {
        v.parse().ok()
    }
}

fn selectors(
    mods: &[String],
    key: &str,
    count: usize,
    limit: u32,
) -> Result<Option<Vec<u32>>, Unsupported> {
    for m in mods {
        if m.starts_with(&format!("{key}:")) {
            let bad = || Unsupported(format!("DPP {key}"));
            let inner = m.split_once('[').ok_or_else(bad)?.1.trim_end_matches(']');
            let vals: Option<Vec<u32>> = inner.split(',').map(parse_int).collect();
            let vals = vals.ok_or_else(bad)?;
            if vals.len() != count || vals.iter().any(|v| *v >= limit) {
                return Err(bad());
            }
            return Ok(Some(vals));
        }
    }
    Ok(None)
}

impl Gen {
    /// `r` stored to a Function variable of its own and loaded back, so every lane runs the subgroup op (`eager`).
    pub(super) fn eager(&mut self, ty: &str, val: &str) -> String {
        let ptr = if ty == "%bool" {
            "%_ptr_Function_bool"
        } else {
            "%_ptr_Function_uint"
        };
        let var = format!("%eager{}", self.ps.eager_vars.len());
        self.ps.eager_vars.push((var.clone(), ptr.to_string()));
        self.emit(format!("OpStore {var} {val}"));
        let r = self.tmp();
        self.emit(format!("{r} = OpLoad {ty} {var}"));
        r
    }

    /// One `_dpp` instruction (`dpp_insn`).
    pub(super) fn dpp_insn(&mut self, ins: &Insn) -> Result<(), Unsupported> {
        if ins.op.contains("_sdwa") {
            return Err(Unsupported("DPP with SDWA".into()));
        }
        let mods = &ins.mods;
        let dpp8 = selectors(mods, "dpp8", 8, 8)?;
        let quad = selectors(mods, "quad_perm", 4, 4)?;
        let mut ctrl: Option<(&str, u32)> = None;
        for m in mods {
            if m == "row_mirror" || m == "row_half_mirror" {
                if ctrl.is_some() {
                    return Err(Unsupported("DPP controls".into()));
                }
                ctrl = Some((m.as_str(), 0));
                continue;
            }
            for key in ["row_shl", "row_shr", "row_ror", "row_share", "row_xmask"] {
                if let Some(v) = m.strip_prefix(key).and_then(|v| v.strip_prefix(':')) {
                    if ctrl.is_some() {
                        return Err(Unsupported("DPP controls".into()));
                    }
                    let value = parse_int(v).ok_or_else(|| Unsupported(format!("DPP {key}")))?;
                    if value > 15 || (!matches!(key, "row_share" | "row_xmask") && value == 0) {
                        return Err(Unsupported(format!("DPP {key}")));
                    }
                    ctrl = Some((key, value));
                    break;
                }
            }
        }
        if dpp8.is_some() && (quad.is_some() || ctrl.is_some()) {
            return Err(Unsupported("DPP controls".into()));
        }
        if quad.is_some() && ctrl.is_some() {
            return Err(Unsupported("DPP controls".into()));
        }
        if dpp8.is_none() && quad.is_none() && ctrl.is_none() {
            return Err(Unsupported("DPP control".into()));
        }
        let fi = number(mods, "fi", 0)?;
        let bound = number(mods, "bound_ctrl", 0)?;
        if fi > 1 || bound > 1 {
            return Err(Unsupported("DPP flag".into()));
        }
        let (fi, bound) = (fi == 1, bound == 1);
        let row_mask = number(mods, "row_mask", 0xF)?;
        let bank_mask = number(mods, "bank_mask", 0xF)?;
        if row_mask > 0xF || bank_mask > 0xF {
            return Err(Unsupported("DPP mask".into()));
        }
        let mut args = ins.args.clone();
        if args.len() < 2 {
            return Err(Unsupported("DPP operands".into()));
        }
        let vopc = base_op(&ins.op).starts_with("v_cmp_")
            && matches!(&args[0].kind, Kind::Special(t) if t == "vcc" || t == "vcc_lo");
        if !vopc && !matches!(args[0].kind, Kind::Vgpr { n: 1, .. }) {
            return Err(Unsupported("DPP destination".into()));
        }
        if matches!(args[1].kind, Kind::Vgpr { n, .. } | Kind::Sgpr { n, .. } if n != 1) {
            return Err(Unsupported("DPP 64-bit source".into()));
        }
        let src = args[1].clone();
        let src_val = self.src_u(&src)?;

        let lane = self.wave_lane()?;
        let group_bits: u32 = if dpp8.is_some() { 7 } else { 15 };
        let local = self.tmp();
        let cg = self.cu(group_bits);
        self.emit(format!("{local} = OpBitwiseAnd %uint {lane} {cg}"));
        let mut in_bounds: Option<String> = None;
        let src_local = if let Some(d8) = &dpp8 {
            let packed: u32 = d8.iter().enumerate().map(|(i, v)| v << (3 * i)).sum();
            let sh = self.tmp();
            let c3 = self.cu(3);
            self.emit(format!("{sh} = OpIMul %uint {local} {c3}"));
            let p = self.tmp();
            let cp = self.cu(packed);
            self.emit(format!("{p} = OpShiftRightLogical %uint {cp} {sh}"));
            let s = self.tmp();
            let c7 = self.cu(7);
            self.emit(format!("{s} = OpBitwiseAnd %uint {p} {c7}"));
            s
        } else if let Some(q) = &quad {
            let packed: u32 = q.iter().enumerate().map(|(i, v)| v << (2 * i)).sum();
            let qq = self.tmp();
            let c3 = self.cu(3);
            self.emit(format!("{qq} = OpBitwiseAnd %uint {local} {c3}"));
            let sh = self.tmp();
            let c1 = self.cu(1);
            self.emit(format!("{sh} = OpShiftLeftLogical %uint {qq} {c1}"));
            let p = self.tmp();
            let cp = self.cu(packed);
            self.emit(format!("{p} = OpShiftRightLogical %uint {cp} {sh}"));
            let perm = self.tmp();
            self.emit(format!("{perm} = OpBitwiseAnd %uint {p} {c3}"));
            let base = self.tmp();
            let cm = self.cu(0xFFFF_FFFC);
            self.emit(format!("{base} = OpBitwiseAnd %uint {local} {cm}"));
            let s = self.tmp();
            self.emit(format!("{s} = OpBitwiseOr %uint {base} {perm}"));
            s
        } else {
            let (kind, value) = ctrl.expect("control");
            match kind {
                "row_shl" => {
                    let s = self.tmp();
                    let cv = self.cu(value);
                    self.emit(format!("{s} = OpIAdd %uint {local} {cv}"));
                    let ib = self.tmp();
                    let c16 = self.cu(16);
                    self.emit(format!("{ib} = OpULessThan %bool {s} {c16}"));
                    in_bounds = Some(ib);
                    s
                }
                "row_shr" => {
                    let ib = self.tmp();
                    let cv = self.cu(value);
                    self.emit(format!("{ib} = OpUGreaterThanEqual %bool {local} {cv}"));
                    in_bounds = Some(ib);
                    let s = self.tmp();
                    self.emit(format!("{s} = OpISub %uint {local} {cv}"));
                    s
                }
                "row_ror" => {
                    let t = self.tmp();
                    let cv = self.cu(value);
                    self.emit(format!("{t} = OpISub %uint {local} {cv}"));
                    let s = self.tmp();
                    let c15 = self.cu(15);
                    self.emit(format!("{s} = OpBitwiseAnd %uint {t} {c15}"));
                    s
                }
                "row_share" => self.cu(value),
                "row_xmask" => {
                    let s = self.tmp();
                    let cv = self.cu(value);
                    self.emit(format!("{s} = OpBitwiseXor %uint {local} {cv}"));
                    s
                }
                "row_mirror" => {
                    let s = self.tmp();
                    let c15 = self.cu(15);
                    self.emit(format!("{s} = OpISub %uint {c15} {local}"));
                    s
                }
                _ => {
                    let hi = self.tmp();
                    let c8 = self.cu(8);
                    self.emit(format!("{hi} = OpBitwiseAnd %uint {local} {c8}"));
                    let lo = self.tmp();
                    let c7 = self.cu(7);
                    self.emit(format!("{lo} = OpBitwiseAnd %uint {local} {c7}"));
                    let inv = self.tmp();
                    self.emit(format!("{inv} = OpISub %uint {c7} {lo}"));
                    let s = self.tmp();
                    self.emit(format!("{s} = OpBitwiseOr %uint {hi} {inv}"));
                    s
                }
            }
        };

        let (src_ok, shuffled) = if self.x.on {
            // One workgroup exchange per DPP: every lane publishes src_val and its active bit, and the next round
            // reads the selected lane.
            let global_group = self.tmp();
            let cng = self.cu(!group_bits);
            self.emit(format!("{global_group} = OpBitwiseAnd %uint {lane} {cng}"));
            let src_g = self.tmp();
            self.emit(format!("{src_g} = OpBitwiseOr %uint {global_group} {src_local}"));
            let safe_g = match &in_bounds {
                Some(ib) => {
                    let s = self.tmp();
                    let z = self.cu(0);
                    self.emit(format!("{s} = OpSelect %uint {ib} {src_g} {z}"));
                    s
                }
                None => src_g,
            };
            if fi {
                let (rd, _) = self.x_round(Some(&src_val), None);
                let shuffled = self.x_read(&rd, &safe_g);
                (in_bounds.clone().unwrap_or_else(|| "%true".into()), shuffled)
            } else {
                let act = self.active_b();
                let (lo_bit, hi_bit) = self.lane_bits(&act)?;
                let (rd, res) = self.x_round(Some(&src_val), Some((Some(&lo_bit), Some(&hi_bit))));
                let (lo_word, hi_word) = res.expect("x_round bits");
                let hi_word = hi_word.expect("both words");
                let shuffled = self.x_read(&rd, &safe_g);
                let is_low = self.tmp();
                let c32 = self.cu(32);
                self.emit(format!("{is_low} = OpULessThan %bool {safe_g} {c32}"));
                let word = self.tmp();
                self.emit(format!("{word} = OpSelect %uint {is_low} {lo_word} {hi_word}"));
                let sh = self.tmp();
                let c31 = self.cu(31);
                self.emit(format!("{sh} = OpBitwiseAnd %uint {safe_g} {c31}"));
                let bit = self.tmp();
                self.emit(format!("{bit} = OpShiftRightLogical %uint {word} {sh}"));
                let one = self.tmp();
                let c1 = self.cu(1);
                self.emit(format!("{one} = OpBitwiseAnd %uint {bit} {c1}"));
                let mut active = self.tmp();
                let z = self.cu(0);
                self.emit(format!("{active} = OpINotEqual %bool {one} {z}"));
                if let Some(ib) = &in_bounds {
                    let both = self.tmp();
                    self.emit(format!("{both} = OpLogicalAnd %bool {ib} {active}"));
                    active = both;
                }
                (active, shuffled)
            }
        } else {
        let sgl = self.subgroup_lane();
            let sg_group = self.tmp();
            let cng = self.cu(!group_bits);
            self.emit(format!("{sg_group} = OpBitwiseAnd %uint {sgl} {cng}"));
            let src_sg = self.tmp();
            self.emit(format!(
                "{src_sg} = OpBitwiseOr %uint {sg_group} {src_local}"
            ));
            let safe_sg = match &in_bounds {
                Some(ib) => {
                    let s = self.tmp();
                    let z = self.cu(0);
                    self.emit(format!("{s} = OpSelect %uint {ib} {src_sg} {z}"));
                    s
                }
                None => src_sg,
            };
            let src_ok = if fi {
                in_bounds.clone().unwrap_or_else(|| "%true".into())
            } else {
                let ballot = self.tmp();
                let c3 = self.cu(3);
                let act = self.active_b();
                self.emit(format!(
                    "{ballot} = OpGroupNonUniformBallot %v4uint_bal {c3} {act}"
                ));
                self.uses_ballot = true;
                let bit = self.tmp();
                self.emit(format!(
                    "{bit} = OpGroupNonUniformBallotBitExtract %bool {c3} {ballot} {safe_sg}"
                ));
                let mut active = self.eager("%bool", &bit);
                if let Some(ib) = &in_bounds {
                    let both = self.tmp();
                    self.emit(format!("{both} = OpLogicalAnd %bool {ib} {active}"));
                    active = both;
                }
                active
            };
            // A fetch regardless of EXEC (fi:1) can name a lane the subgroup does not hold: in a reduction chain the
            // block fetch (`gen::reduce`), elsewhere the neutral element / own value (a quad_perm of a pixel shader
            // stays in its quad, which the host always launches whole).
            let quad_ps = quad.is_some() && self.stage == "ps";
            let guard = fi && self.red_guards() && !quad_ps;
            let shuffled = if let (Some((size, fill)), Kind::Vgpr { .. }) = (self.red_sub, &src.kind) {
                let fill = self.cu(fill);
                let r = self.red_fetch(&src_val, &safe_sg, size, &fill);
                self.eager("%uint", &r)
            } else if let (true, Kind::Vgpr { .. }) = (guard, &src.kind) {
                self.red_guarded += 1;
                let fill = self.red_guard_fill(base_op(&ins.op), &src_val);
                let r = self.red_fetch(&src_val, &safe_sg, 1, &fill);
                self.eager("%uint", &r)
            } else if matches!(src.kind, Kind::Vgpr { .. }) {
                self.uses_subgroup = true;
                let sh_val = self.tmp();
                let c3 = self.cu(3);
                self.emit(format!(
                    "{sh_val} = OpGroupNonUniformShuffle %uint {c3} {src_val} {safe_sg}"
                ));
                self.eager("%uint", &sh_val)
            } else {
                src_val
            };
            (src_ok, shuffled)
        };

        let row = self.tmp();
        let c4 = self.cu(4);
        self.emit(format!("{row} = OpShiftRightLogical %uint {lane} {c4}"));
        let row_bit = self.tmp();
        let crm = self.cu(row_mask);
        self.emit(format!("{row_bit} = OpShiftRightLogical %uint {crm} {row}"));
        let row_one = self.tmp();
        let c1 = self.cu(1);
        self.emit(format!("{row_one} = OpBitwiseAnd %uint {row_bit} {c1}"));
        let row_on = self.tmp();
        let z = self.cu(0);
        self.emit(format!("{row_on} = OpINotEqual %bool {row_one} {z}"));
        let bank_sh = self.tmp();
        let c2 = self.cu(2);
        self.emit(format!("{bank_sh} = OpShiftRightLogical %uint {lane} {c2}"));
        let bank = self.tmp();
        let c3 = self.cu(3);
        self.emit(format!("{bank} = OpBitwiseAnd %uint {bank_sh} {c3}"));
        let bank_bit = self.tmp();
        let cbm = self.cu(bank_mask);
        self.emit(format!(
            "{bank_bit} = OpShiftRightLogical %uint {cbm} {bank}"
        ));
        let bank_one = self.tmp();
        self.emit(format!("{bank_one} = OpBitwiseAnd %uint {bank_bit} {c1}"));
        let bank_on = self.tmp();
        self.emit(format!("{bank_on} = OpINotEqual %bool {bank_one} {z}"));
        let enabled = self.tmp();
        self.emit(format!("{enabled} = OpLogicalAnd %bool {row_on} {bank_on}"));

        let src0 = self.tmp();
        self.emit(format!("{src0} = OpSelect %uint {src_ok} {shuffled} {z}"));
        let write = if dpp8.is_some() || bound {
            enabled
        } else {
            let w = self.tmp();
            self.emit(format!("{w} = OpLogicalAnd %bool {enabled} {src_ok}"));
            w
        };
        args[1] = Operand::new(Kind::Raw(src0));
        let previous = self.dpp_guard.replace(write);
        let r = self.semantics(&Insn {
            args,
            ..ins.clone()
        });
        self.dpp_guard = previous;
        r
    }
}
