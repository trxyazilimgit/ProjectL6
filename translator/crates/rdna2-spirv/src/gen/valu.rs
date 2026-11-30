//! Lane-local VALU families of `Gen._insn` on 32-bit integers: reversed-operand shifts and the int/float
//! conversions with RDNA2's saturation.

use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};

/// `v_lshlrev_b32`-style shifts: `D = S1 op (S0 & 31)` (`SHIFT_REV`).
pub(super) fn shift_rev(op: &str) -> Option<&'static str> {
    Some(match op {
        "v_lshlrev_b32" => "OpShiftLeftLogical",
        "v_lshrrev_b32" => "OpShiftRightLogical",
        "v_ashrrev_i32" => "OpShiftRightArithmetic",
        _ => return None,
    })
}

fn tmps<const N: usize>(g: &mut Gen) -> [String; N] {
    std::array::from_fn(|_| g.tmp())
}

impl Gen {
    pub(super) fn shift_rev(&mut self, k: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let m = match self.imm_val(&a[1]) {
            Some(v) => self.cu(v & 31),
            None => {
                let sh = self.src_u(&a[1])?;
                let m = self.tmp();
                let c31 = self.cu(31);
                self.emit(format!("{m} = OpBitwiseAnd %uint {sh} {c31}"));
                m
            }
        };
        let x = self.src_u(&a[2])?;
        let r = self.tmp();
        self.emit(format!("{r} = {k} %uint {x} {m}"));
        self.dst(&a[0], &r)
    }

    /// `v_cvt_f32_u32`, `v_cvt_f32_i32`.
    pub(super) fn cvt_f32_int(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        let x = self.src_u(&a[1])?;
        let r = self.tmp();
        if op.ends_with("u32") {
            self.emit(format!("{r} = OpConvertUToF %float {x}"));
        } else {
            let i = self.as_int(&x);
            self.emit(format!("{r} = OpConvertSToF %float {i}"));
        }
        let r = self.clamp_mods(&r, mods, true);
        let u = self.tou(&r);
        self.dst(&a[0], &u)
    }

    /// `v_cvt_u32_f32`, `v_cvt_i32_f32`: the binary32 word is range-checked before converting, and out-of-range
    /// values saturate as on RDNA2.
    pub(super) fn cvt_int_f32(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let bits = self.src_u(&a[1])?;
        let zero = self.cu(0);
        let past_inf = self.cu(0x7F80_0001);
        let [in_range, saturated, safe, converted, result] = tmps(self);
        let unsigned = op == "v_cvt_u32_f32";
        if unsigned {
            let positive = self.tmp();
            let top = self.cu(0x4F80_0000);
            self.emit(format!("{in_range} = OpULessThan %bool {bits} {top}"));
            self.emit(format!("{positive} = OpULessThan %bool {bits} {past_inf}"));
            let all = self.cu(0xFFFF_FFFF);
            self.emit(format!(
                "{saturated} = OpSelect %uint {positive} {all} {zero}"
            ));
        } else {
            let [magnitude, negative, not_nan, bound] = tmps(self);
            let m = self.cu(0x7FFF_FFFF);
            self.emit(format!("{magnitude} = OpBitwiseAnd %uint {bits} {m}"));
            let top = self.cu(0x4F00_0000);
            self.emit(format!("{in_range} = OpULessThan %bool {magnitude} {top}"));
            self.emit(format!("{negative} = OpINotEqual %bool {bits} {magnitude}"));
            self.emit(format!(
                "{not_nan} = OpULessThan %bool {magnitude} {past_inf}"
            ));
            let min = self.cu(0x8000_0000);
            self.emit(format!("{bound} = OpSelect %uint {negative} {min} {m}"));
            self.emit(format!(
                "{saturated} = OpSelect %uint {not_nan} {bound} {zero}"
            ));
        }
        self.emit(format!("{safe} = OpSelect %uint {in_range} {bits} {zero}"));
        let x = self.tof(&safe);
        if unsigned {
            self.emit(format!("{converted} = OpConvertFToU %uint {x}"));
        } else {
            let signed = self.tmp();
            self.emit(format!("{signed} = OpConvertFToS %int {x}"));
            self.emit(format!("{converted} = OpBitcast %uint {signed}"));
        }
        self.emit(format!(
            "{result} = OpSelect %uint {in_range} {converted} {saturated}"
        ));
        self.dst(&a[0], &result)
    }
}

impl Gen {
    /// `v_fma_f32`, `v_fmac_f32`, `v_fmaak_f32`, `v_fmamk_f32` (GLSL `Fma`, the default `--fma` mode). In print order
    /// fmaak and fmamk are `fma(a[1], a[2], a[3])` like v_fma_f32; fmac accumulates into its destination.
    pub(super) fn fma_f32(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        let (x, y, z) = if op == "v_fmac_f32" {
            (self.src_f(&a[1])?, self.src_f(&a[2])?, self.src_f(&a[0])?)
        } else {
            (self.src_f(&a[1])?, self.src_f(&a[2])?, self.src_f(&a[3])?)
        };
        let r = self.tmp();
        self.emit(format!("{r} = OpExtInst %float %glsl Fma {x} {y} {z}"));
        let r = self.clamp_mods(&r, mods, true);
        let u = self.tou(&r);
        self.dst(&a[0], &u)
    }

    /// `v_lshlrev_b64`, `v_lshrrev_b64`, `v_ashrrev_i64`: `v[d:d+1] = v[s:s+1] op (S0 & 63)`.
    pub(super) fn shift_rev_b64(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let refuse = || Unsupported(format!("{op} operands"));
        let (Some(d), true) = (a[0].reg(), a[0].count() == 2) else {
            return Err(refuse());
        };
        let (sh, src) = (&a[1], &a[2]);
        let (lo, hi) = match src.kind {
            Kind::Vgpr { r, n: 2 } => (
                self.load_reg(File::Vgpr, r),
                self.load_reg(File::Vgpr, r + 1),
            ),
            Kind::Sgpr { r, n: 2 } => (
                self.load_reg(File::Sgpr, r),
                self.load_reg(File::Sgpr, r + 1),
            ),
            Kind::Imm(v) => {
                let v = v as u64;
                (self.cu(v as u32), self.cu((v >> 32) as u32))
            }
            _ => return Err(refuse()),
        };
        let s = self.src_u(sh)?;
        let [l64, h64, x, sh64, m, res, rlo, rhi, t] = tmps(self);
        self.emit(format!("{l64} = OpUConvert %ulong {lo}"));
        self.emit(format!("{h64} = OpUConvert %ulong {hi}"));
        self.emit(format!("{t} = OpShiftLeftLogical %ulong {h64} %c64_32"));
        self.emit(format!("{x} = OpBitwiseOr %ulong {t} {l64}"));
        let c63 = self.cu(63);
        self.emit(format!("{m} = OpBitwiseAnd %uint {s} {c63}"));
        self.emit(format!("{sh64} = OpUConvert %ulong {m}"));
        let k = match op {
            "v_lshlrev_b64" => "OpShiftLeftLogical",
            "v_lshrrev_b64" => "OpShiftRightLogical",
            _ => "OpShiftRightArithmetic",
        };
        self.emit(format!("{res} = {k} %ulong {x} {sh64}"));
        self.emit(format!("{rlo} = OpUConvert %uint {res}"));
        let hs = self.tmp();
        self.emit(format!("{hs} = OpShiftRightLogical %ulong {res} %c64_32"));
        self.emit(format!("{rhi} = OpUConvert %uint {hs}"));
        self.uses_psb = true;
        self.dst(&Operand::vgpr(d), &rlo)?;
        self.dst(&Operand::vgpr(d + 1), &rhi)
    }

    /// A bitfield-extract width cut to `32 - off` (`bfe_width`).
    pub(super) fn bfe_width(&mut self, off: &str, wid: &str) -> String {
        let [room, fits, w] = tmps(self);
        let c32 = self.cu(32);
        self.emit(format!("{room} = OpISub %uint {c32} {off}"));
        self.emit(format!("{fits} = OpULessThan %bool {wid} {room}"));
        self.emit(format!("{w} = OpSelect %uint {fits} {wid} {room}"));
        w
    }

    /// `s_bfe_u32`, `s_bfe_i32`: S1 packs the offset in bits 4:0 and the width in bits 22:16; SCC = D != 0.
    pub(super) fn s_bfe(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let unsigned = op == "s_bfe_u32";
        let extract = |g: &mut Gen, x: &str, off: &str, wid: &str, r: &str| {
            if unsigned {
                g.emit(format!("{r} = OpBitFieldUExtract %uint {x} {off} {wid}"));
            } else {
                let xi = g.as_int(x);
                let ri = g.tmp();
                g.emit(format!("{ri} = OpBitFieldSExtract %int {xi} {off} {wid}"));
                g.emit(format!("{r} = OpBitcast %uint {ri}"));
            }
        };
        let r = if let Some(ctl) = self.imm_val(&a[2]) {
            let off_c = ctl & 31;
            let wid_c = ((ctl >> 16) & 0x7F).min(32 - off_c);
            if let Some(x) = self.imm_val(&a[1]) {
                let val = if wid_c == 0 {
                    0
                } else {
                    let raw = ((u64::from(x) >> off_c) & ((1u64 << wid_c) - 1)) as u32;
                    if unsigned {
                        raw
                    } else {
                        let sign = 1u32 << (wid_c - 1);
                        (raw ^ sign).wrapping_sub(sign)
                    }
                };
                let r = self.cu(val);
                self.dst(&a[0], &r)?;
                if let Kind::Sgpr { r, n: 1 } = a[0].kind {
                    self.sgpr_imm.insert(r, val);
                }
                let c = self.cu(u32::from(val != 0));
                self.emit(format!("OpStore %scc {c}"));
                return Ok(());
            }
            let (off, wid) = (self.cu(off_c), self.cu(wid_c));
            let x = self.src_u(&a[1])?;
            let r = self.tmp();
            extract(self, &x, &off, &wid, &r);
            r
        } else {
            let (x, ctl) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
            let [off, wid, r] = tmps(self);
            let c31 = self.cu(31);
            self.emit(format!("{off} = OpBitwiseAnd %uint {ctl} {c31}"));
            let (c16, c7) = (self.cu(16), self.cu(7));
            self.emit(format!("{wid} = OpBitFieldUExtract %uint {ctl} {c16} {c7}"));
            let wid = self.bfe_width(&off, &wid);
            extract(self, &x, &off, &wid, &r);
            r
        };
        self.dst(&a[0], &r)?;
        let z = self.tmp();
        let b = self.tmp_bool_nz(&r);
        let (one, zero) = (self.cu(1), self.cu(0));
        self.emit(format!("{z} = OpSelect %uint {b} {one} {zero}"));
        self.emit(format!("OpStore %scc {z}"));
        Ok(())
    }
}

impl Gen {
    /// `v_mul_lo_u32`, `v_min/max_u32`, `v_min/max_i32`.
    pub(super) fn int_minmax_mul(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let (x, y) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
        let r = self.tmp();
        if op == "v_mul_lo_u32" {
            self.emit(format!("{r} = OpIMul %uint {x} {y}"));
        } else {
            let f = match op {
                "v_min_u32" => "UMin",
                "v_max_u32" => "UMax",
                "v_min_i32" => "SMin",
                _ => "SMax",
            };
            self.emit(format!("{r} = OpExtInst %uint %glsl {f} {x} {y}"));
        }
        self.dst(&a[0], &r)
    }

    /// A 32-bit source with VOP3 abs/neg as sign-bit moves on the raw bits (`src_u_sign_mods`).
    fn src_u_sign_mods(&mut self, a: &Operand) -> Result<String, Unsupported> {
        let plain = Operand {
            abs: None,
            neg: None,
            ..a.clone()
        };
        let mut u = self.src_u(&plain)?;
        if a.abs == Some(true) {
            let g = self.tmp();
            let m = self.cu(0x7FFF_FFFF);
            self.emit(format!("{g} = OpBitwiseAnd %uint {u} {m}"));
            u = g;
        }
        if a.neg == Some(true) {
            let g = self.tmp();
            let m = self.cu(0x8000_0000);
            self.emit(format!("{g} = OpBitwiseXor %uint {u} {m}"));
            u = g;
        }
        Ok(u)
    }

    /// `v_cndmask_b32`: `D = mask ? S1 : S0`, the mask VCC or the e64 form's fourth operand.
    pub(super) fn cndmask(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        let (x, y) = (self.src_u_sign_mods(&a[1])?, self.src_u_sign_mods(&a[2])?);
        let c = match a.get(3) {
            Some(m) => self.mask_src(m, true)?,
            None => self.mask_src(&Operand::special("vcc"), true)?,
        };
        let (b, r) = (self.tmp(), self.tmp());
        let z = self.cu(0);
        self.emit(format!("{b} = OpINotEqual %bool {c} {z}"));
        self.emit(format!("{r} = OpSelect %uint {b} {y} {x}"));
        self.dst(&a[0], &r)
    }
}

impl Gen {
    /// `v_readfirstlane_b32`: the value of the first active lane (lane 0 if none is), by ballot and shuffle.
    pub(super) fn readfirstlane(&mut self, a: &[Operand]) -> Result<(), Unsupported> {
        if let Kind::Vgpr { r, .. } = a[1].kind {
            if self
                .cur_masks
                .keys()
                .any(|k| matches!(k, crate::lane_masks::MaskReg::V(v) if *v == r))
            {
                // A lane mask that went through the vector unit: each lane's copy is its own bit.
                let v = self.src_u(&a[1])?;
                return self.dst(&a[0], &v);
            }
        }
        if self.stage == "ps" && !self.wave64 {
            // A wave32 fragment: the first active lane of this invocation's 32-lane half.
            self.uses_subgroup = true;
            self.uses_ballot = true;
            let v = self.src_u(&a[1])?;
            let act = self.active_b();
            let [ballot, any, lsb, first, r] = tmps(self);
            let c3 = self.cu(3);
            self.emit(format!(
                "{ballot} = OpGroupNonUniformBallot %v4uint_bal {c3} {act}"
            ));
            let word = self.wave32_ballot_word(&ballot);
            let z = self.cu(0);
            self.emit(format!("{any} = OpINotEqual %bool {word} {z}"));
            self.emit(format!("{lsb} = OpExtInst %uint %glsl FindILsb {word}"));
            self.emit(format!("{first} = OpSelect %uint {any} {lsb} {z}"));
            let src = self.wave_source_lane(&first);
            self.emit(format!(
                "{r} = OpGroupNonUniformShuffle %uint %c3 {v} {src}"
            ));
            return self.dst(&a[0], &r);
        }
        if self.x.on && self.x.rfl_uni.contains(&self.x.pos) {
            // PL6 (Y2): one value in every lane (`w64_lane_local::uniform_rfl_whole_wave`): the lane's own.
            let v = self.src_u(&a[1])?;
            return self.dst(&a[0], &v);
        }
        if self.x.on && self.x.rfl_tid.contains(&self.x.pos) {
            // PL6 (Y2): the thread index with every lane on: lane 0 of the wave holds this lane's less its number.
            let v = self.src_u(&a[1])?;
            let lane = self.wave_lane()?;
            let r = self.tmp();
            self.emit(format!("{r} = OpISub %uint {v} {lane}"));
            return self.dst(&a[0], &r);
        }
        if self.x.on {
            // The wave's active lanes as two mask words and every lane's value, in one round.
            let v = self.src_u(&a[1])?;
            let act = self.active_b();
            let (lo_in, hi_in) = self.lane_bits(&act)?;
            let (rd, res) = self.x_round(Some(&v), Some((Some(&lo_in), Some(&hi_in))));
            let (lo, hi) = res.expect("x_round bits");
            let hi = hi.expect("both words");
            let [lz, hz, l, h, h32, fh, first] = std::array::from_fn(|_| self.tmp());
            let z = self.cu(0);
            self.emit(format!("{lz} = OpINotEqual %bool {lo} {z}"));
            self.emit(format!("{hz} = OpINotEqual %bool {hi} {z}"));
            self.emit(format!("{l} = OpExtInst %uint %glsl FindILsb {lo}"));
            self.emit(format!("{h} = OpExtInst %uint %glsl FindILsb {hi}"));
            let c32 = self.cu(32);
            self.emit(format!("{h32} = OpIAdd %uint {h} {c32}"));
            self.emit(format!("{fh} = OpSelect %uint {hz} {h32} {z}"));
            self.emit(format!("{first} = OpSelect %uint {lz} {l} {fh}"));
            let r = self.x_read(&rd, &first);
            self.dst(&a[0], &r)?;
            if let (true, Kind::Vgpr { r: src, .. }) =
                (self.x.uni_rfl.contains(&self.x.pos), &a[1].kind)
            {
                // Beyond Python (`emulate::uniform_lds_reads`): the lanes that read the first lane's LDS address
                // take its value, as one hardware ds_read would have given them.
                if let Some(key) = self.x.lds_keys.get(src).cloned() {
                    let (rd2, _) = self.x_round(Some(&key), None);
                    let fk = self.x_read(&rd2, &first);
                    let [same, take, old, new] = std::array::from_fn(|_| self.tmp());
                    self.emit(format!("{same} = OpIEqual %bool {key} {fk}"));
                    let act = self.active_b();
                    self.emit(format!("{take} = OpLogicalAnd %bool {act} {same}"));
                    let src = *src;
                    let o = self.load_reg(File::Vgpr, src);
                    self.emit(format!("{old} = OpCopyObject %uint {o}"));
                    self.emit(format!("{new} = OpSelect %uint {take} {r} {old}"));
                    self.store_reg(File::Vgpr, src, &new);
                }
            }
            return Ok(());
        }
        if !matches!(self.stage.as_str(), "cs" | "ms" | "vs" | "ps") {
            return Err(Unsupported(
                "rust: v_readfirstlane_b32 outside compute".into(),
            ));
        }
        if self.ll.on {
            // A lane that runs alone (`w64_lane_local`): the source is the same in every lane of its wave.
            use crate::w64_lane_local::Site;
            if self.ll.ms {
                if let Some(Site::Insn(b, i)) = self.ll.site {
                    if self.ll.ms_rfl_tid.contains(&(b, i)) {
                        // PL6 (Y2): the thread index with every lane on: lane 0 holds this lane's less its number.
                        let v = self.src_u(&a[1])?;
                        let lane = self.wave_lane()?;
                        let r = self.tmp();
                        self.emit(format!("{r} = OpISub %uint {v} {lane}"));
                        return self.dst(&a[0], &r);
                    }
                    let exact = self.ll.ms_rfl.contains(&(b, i)) || self.ll.proof.rfl.contains(&(b, i));
                    if !exact && self.ll.level2 {
                        let pc = self.ll_pc();
                        if let Some(&slot) = self.ll.xch.get(&(b, i)) {
                            // PL6 (Y2): EXEC full in a block every invocation runs once: each lane stores its value,
                            // one workgroup barrier, each lane reads its wave's lane 0 (exact).
                            let v = self.src_u(&a[1])?;
                            let li = self.local_index()?;
                            let t = self.ll.threads;
                            let (cbase, c6) = (self.cu(slot * t), self.cu(6));
                            let [own, p, wv, wb, idx, q, r] = tmps(self);
                            if !self.ll.xch_nobar.contains(&(b, i)) {
                                self.emit(format!("{own} = OpIAdd %uint {cbase} {li}"));
                                self.emit(format!("{p} = OpAccessChain %_ptr_WG_uint_ll %ll_xch {own}"));
                                self.emit(format!("OpStore {p} {v}"));
                                // Followers sharing this barrier (`LaneLocal::xch_follow`).
                                for (fs, fsrc) in self.ll.xch_follow.get(&(b, i)).cloned().unwrap_or_default() {
                                    let fv = self.src_u(&fsrc)?;
                                    let fb = self.cu(fs * t);
                                    let (fo, fp) = (self.tmp(), self.tmp());
                                    self.emit(format!("{fo} = OpIAdd %uint {fb} {li}"));
                                    self.emit(format!("{fp} = OpAccessChain %_ptr_WG_uint_ll %ll_xch {fo}"));
                                    self.emit(format!("OpStore {fp} {fv}"));
                                }
                                let (c2, sem) = (self.cu(2), self.cu(0x108));
                                self.emit(format!("OpControlBarrier {c2} {c2} {sem}"));
                            }
                            self.emit(format!("{wv} = OpShiftRightLogical %uint {li} {c6}"));
                            self.emit(format!("{wb} = OpShiftLeftLogical %uint {wv} {c6}"));
                            self.emit(format!("{idx} = OpIAdd %uint {cbase} {wb}"));
                            self.emit(format!("{q} = OpAccessChain %_ptr_WG_uint_ll %ll_xch {idx}"));
                            self.emit(format!("{r} = OpLoad %uint {q}"));
                            self.ll.assume.push(format!("rfl-exchange@{pc:#x}"));
                            return self.dst(&a[0], &r);
                        }
                        if let Some(&addr) = self.ll.lds_rfl.get(&(b, i)) {
                            // PL6 (Y2): a ds_read at a constant address: the lane reads it again itself.
                            let c = self.cu(addr);
                            let r = self.lds_load(&c, 0, None)?;
                            self.ll.assume.push(format!("rfl-lds-const-order@{pc:#x}"));
                            return self.dst(&a[0], &r);
                        }
                        let kind = if self.ll.idiom_rfl.contains(&(b, i)) { "rfl-uniform-test-idiom" } else { "rfl-own" };
                        self.ll.assume.push(format!("{kind}@{pc:#x}"));
                    } else if !exact {
                        self.ll_fail(format!("a v_readfirstlane_b32 of a value not the same in every lane at {:?}", self.ll.site));
                    }
                }
            } else if !matches!(self.ll.site, Some(Site::Insn(b, i)) if self.ll.proof.rfl.contains(&(b, i))) {
                self.ll_fail(format!("an unproved v_readfirstlane_b32 at {:?}", self.ll.site));
            }
            let v = self.src_u(&a[1])?;
            return self.dst(&a[0], &v);
        }
        self.uses_subgroup = true;
        self.uses_ballot = true;
        self.uses_vote = true;
        let v = self.src_u(&a[1])?;
        let act = self.active_b();
        let [bal, lsb, any, first, r] = tmps(self);
        let c3 = self.cu(3);
        self.emit(format!(
            "{bal} = OpGroupNonUniformBallot %v4uint_bal {c3} {act}"
        ));
        let lsb = if self.stage == "vs" {
            self.ballot_lsb_by_words(&bal)
        } else {
            self.emit(format!(
                "{lsb} = OpGroupNonUniformBallotFindLSB %uint {c3} {bal}"
            ));
            lsb
        };
        self.emit(format!("{any} = OpGroupNonUniformAny %bool {c3} {act}"));
        let z = self.cu(0);
        self.emit(format!("{first} = OpSelect %uint {any} {lsb} {z}"));
        self.emit(format!(
            "{r} = OpGroupNonUniformShuffle %uint %c3 {v} {first}"
        ));
        self.dst(&a[0], &r)
    }

    /// `v_bfe_u32`, `v_bfe_i32`: offset and width mod 32, the width cut at bit 31.
    pub(super) fn v_bfe(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let (o_val, w_val) = (self.imm_val(&a[2]), self.imm_val(&a[3]));
        let (om, wc) = if let (Some(o), Some(w)) = (o_val, w_val) {
            let off = o & 31;
            let wid = (w & 31).min(32 - off);
            if let Some(x) = self.imm_val(&a[1]) {
                let val = if wid == 0 {
                    0
                } else {
                    let raw = ((u64::from(x) >> off) & ((1u64 << wid) - 1)) as u32;
                    if op == "v_bfe_u32" {
                        raw
                    } else {
                        let sign = 1u32 << (wid - 1);
                        (raw ^ sign).wrapping_sub(sign)
                    }
                };
                let c = self.cu(val);
                return self.dst(&a[0], &c);
            }
            (self.cu(off), self.cu(wid))
        } else {
            let om = match o_val {
                Some(o) => self.cu(o & 31),
                None => {
                    let o = self.src_u(&a[2])?;
                    let m = self.tmp();
                    let c = self.cu(31);
                    self.emit(format!("{m} = OpBitwiseAnd %uint {o} {c}"));
                    m
                }
            };
            let wm = match w_val {
                Some(w) => self.cu(w & 31),
                None => {
                    let w = self.src_u(&a[3])?;
                    let m = self.tmp();
                    let c = self.cu(31);
                    self.emit(format!("{m} = OpBitwiseAnd %uint {w} {c}"));
                    m
                }
            };
            let wc = self.bfe_width(&om, &wm);
            (om, wc)
        };
        let x = self.src_u(&a[1])?;
        let r = self.tmp();
        let f = if op.ends_with("i32") {
            "OpBitFieldSExtract"
        } else {
            "OpBitFieldUExtract"
        };
        self.emit(format!("{r} = {f} %uint {x} {om} {wc}"));
        self.dst(&a[0], &r)
    }
}

impl Gen {
    /// `v_and_or_b32`, `v_mad_u32_u24`, `v_mul_hi_u32`, `v_subrev_f32`.
    pub(super) fn valu_misc(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        match op {
            "v_and_or_b32" => {
                let (x, y, z) = (self.src_u(&a[1])?, self.src_u(&a[2])?, self.src_u(&a[3])?);
                let (m, r) = (self.tmp(), self.tmp());
                self.emit(format!("{m} = OpBitwiseAnd %uint {x} {y}"));
                self.emit(format!("{r} = OpBitwiseOr %uint {m} {z}"));
                self.dst(&a[0], &r)
            }
            "v_mad_u32_u24" => {
                let (x, y, z) = (self.src_u(&a[1])?, self.src_u(&a[2])?, self.src_u(&a[3])?);
                let [xm, ym, p, r] = tmps(self);
                let m = self.cu(0xFF_FFFF);
                self.emit(format!("{xm} = OpBitwiseAnd %uint {x} {m}"));
                self.emit(format!("{ym} = OpBitwiseAnd %uint {y} {m}"));
                self.emit(format!("{p} = OpIMul %uint {xm} {ym}"));
                self.emit(format!("{r} = OpIAdd %uint {p} {z}"));
                self.dst(&a[0], &r)
            }
            "v_subrev_nc_u32" => {
                let (x, y) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
                let r = self.tmp();
                self.emit(format!("{r} = OpISub %uint {y} {x}"));
                self.dst(&a[0], &r)
            }
            "v_mul_hi_u32" => {
                let (x, y) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
                let (s, r) = (self.tmp(), self.tmp());
                self.emit(format!("{s} = OpUMulExtended %umul {x} {y}"));
                self.emit(format!("{r} = OpCompositeExtract %uint {s} 1"));
                self.dst(&a[0], &r)
            }
            _ => {
                let (x, y) = (self.src_f(&a[1])?, self.src_f(&a[2])?);
                let r = self.tmp();
                self.emit(format!("{r} = OpFSub %float {y} {x}"));
                let r = self.clamp_mods(&r, mods, true);
                let u = self.tou(&r);
                self.dst(&a[0], &u)
            }
        }
    }
}

impl Gen {
    /// `v_add/sub/subrev_co(_ci)_u32`: carry in and out through lane masks (VCC or named).
    pub(super) fn add_co(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        let vcc = Operand::special("vcc");
        let long: Vec<Operand>;
        let a = if op.ends_with("ci_u32") && a.len() == 3 {
            long = vec![
                a[0].clone(),
                vcc.clone(),
                a[1].clone(),
                a[2].clone(),
                vcc.clone(),
            ];
            &long[..]
        } else {
            a
        };
        let (vd, cd, srcs) = (&a[0], &a[1], &a[2..]);
        let (mut x, mut y) = (self.src_u(&srcs[0])?, self.src_u(&srcs[1])?);
        if op.starts_with("v_subrev_co") {
            std::mem::swap(&mut x, &mut y);
        }
        let sub = op.contains("sub");
        let cin = if op.ends_with("ci_u32") {
            let m = self.mask_src(srcs.get(2).unwrap_or(&vcc), true)?;
            let cin = self.tmp();
            let nz = self.tmp_bool_nz(&m);
            let (c1, c0) = (self.cu(1), self.cu(0));
            self.emit(format!("{cin} = OpSelect %uint {nz} {c1} {c0}"));
            cin
        } else {
            self.cu(0)
        };
        let [s1, c1, s2, c2, r0, carry] = tmps(self);
        let k = if sub { "OpISubBorrow" } else { "OpIAddCarry" };
        self.emit(format!("{s1} = {k} %umul {x} {y}"));
        let r1 = self.tmp();
        self.emit(format!("{r1} = OpCompositeExtract %uint {s1} 0"));
        self.emit(format!("{c1} = OpCompositeExtract %uint {s1} 1"));
        self.emit(format!("{s2} = {k} %umul {r1} {cin}"));
        self.emit(format!("{r0} = OpCompositeExtract %uint {s2} 0"));
        self.emit(format!("{c2} = OpCompositeExtract %uint {s2} 1"));
        self.emit(format!("{carry} = OpBitwiseOr %uint {c1} {c2}"));
        let carry_nz = self.tmp_bool_nz(&carry);
        let mut r = r0;
        if mods.iter().any(|m| m == "clamp") {
            let clamped = self.tmp();
            let sat = self.cu(if sub { 0 } else { 0xFFFF_FFFF });
            self.emit(format!("{clamped} = OpSelect %uint {carry_nz} {sat} {r}"));
            r = clamped;
        }
        self.dst(vd, &r)?;
        if !matches!(&cd.kind, Kind::Special(t) if t == "null") {
            let (cm, m) = (self.tmp(), self.tmp());
            let act = self.active_b();
            self.emit(format!("{cm} = OpLogicalAnd %bool {carry_nz} {act}"));
            let (all, z) = (self.cu(0xFFFF_FFFF), self.cu(0));
            self.emit(format!("{m} = OpSelect %uint {cm} {all} {z}"));
            self.mask_dst(cd, &m)?;
        }
        Ok(())
    }

    /// `v_min3/max3/med3_i32/u32`.
    pub(super) fn minmax3(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let (x, y, z) = (self.src_u(&a[1])?, self.src_u(&a[2])?, self.src_u(&a[3])?);
        let s = if op.ends_with("i32") { "S" } else { "U" };
        if op.starts_with("v_med3") {
            let [lo, hi, r] = tmps(self);
            self.emit(format!("{lo} = OpExtInst %uint %glsl {s}Min {x} {y}"));
            self.emit(format!("{hi} = OpExtInst %uint %glsl {s}Max {x} {y}"));
            self.emit(format!(
                "{r} = OpExtInst %uint %glsl {s}Clamp {z} {lo} {hi}"
            ));
            return self.dst(&a[0], &r);
        }
        let f = format!("{s}{}", if op.contains("min") { "Min" } else { "Max" });
        let (m, r) = (self.tmp(), self.tmp());
        self.emit(format!("{m} = OpExtInst %uint %glsl {f} {x} {y}"));
        self.emit(format!("{r} = OpExtInst %uint %glsl {f} {m} {z}"));
        self.dst(&a[0], &r)
    }
}

/// Whether an operand is statically a NaN f32 (`_f32_const_nan`); `None` at run time.
fn f32_const_nan(s: &Operand) -> Option<bool> {
    if s.sdwa_sel.is_some() {
        return None;
    }
    match s.kind {
        Kind::Fimm(v) => Some(v.is_nan()),
        Kind::Imm(v) => {
            let u = v as u32;
            Some(u & 0x7F80_0000 == 0x7F80_0000 && u & 0x7F_FFFF != 0)
        }
        _ => None,
    }
}

impl Gen {
    /// `NMin`/`NMax` giving `x` whenever `y` is NaN (`nminmax_f32`).
    pub(super) fn nminmax_f32(&mut self, k: &str, x: &str, y: &str, y_src: &Operand) -> String {
        let r = self.tmp();
        self.emit(format!("{r} = OpExtInst %float %glsl {k} {x} {y}"));
        match f32_const_nan(y_src) {
            Some(false) => r,
            Some(true) => x.to_string(),
            None => {
                let n = self.tmp();
                self.emit(format!("{n} = OpIsNan %bool {y}"));
                let sel = self.tmp();
                self.emit(format!("{sel} = OpSelect %float {n} {x} {r}"));
                sel
            }
        }
    }

    /// `v_floor/ceil/fract_f32` with denormals read as zero and NaN passed through (`round_f32_flushed`).
    pub(super) fn round_f32_flushed(&mut self, k: &str, x: &str) -> String {
        let [bits, mag, exp, den, sgn, sz, xf, r0] = tmps(self);
        self.emit(format!("{bits} = OpBitcast %uint {x}"));
        let c = self.cu(0x7FFF_FFFF);
        self.emit(format!("{mag} = OpBitwiseAnd %uint {bits} {c}"));
        let cinf = self.cu(0x7F80_0000);
        self.emit(format!("{exp} = OpBitwiseAnd %uint {bits} {cinf}"));
        let z = self.cu(0);
        self.emit(format!("{den} = OpIEqual %bool {exp} {z}"));
        let cs = self.cu(0x8000_0000);
        self.emit(format!("{sgn} = OpBitwiseAnd %uint {bits} {cs}"));
        self.emit(format!("{sz} = OpSelect %uint {den} {sgn} {bits}"));
        self.emit(format!("{xf} = OpBitcast %float {sz}"));
        self.emit(format!("{r0} = OpExtInst %float %glsl {k} {xf}"));
        let mut r = r0;
        if k == "Fract" {
            let (one, below) = (self.tmp(), self.tmp());
            self.emit(format!("{one} = OpFOrdEqual %bool {r} %f1"));
            let c = self.cu(0x3F7F_FFFF);
            let f = self.tof(&c);
            self.emit(format!("{below} = OpSelect %float {one} {f} {r}"));
            r = below;
        }
        let [nan, inf, rb, keep0, out] = tmps(self);
        self.emit(format!("{rb} = OpBitcast %uint {r}"));
        self.emit(format!("{nan} = OpUGreaterThan %bool {mag} {cinf}"));
        self.emit(format!("{keep0} = OpSelect %uint {nan} {bits} {rb}"));
        let mut keep = keep0;
        if k == "Fract" {
            let fixed = self.tmp();
            self.emit(format!("{inf} = OpIEqual %bool {mag} {cinf}"));
            let q = self.cu(0xFFC0_0000);
            self.emit(format!("{fixed} = OpSelect %uint {inf} {q} {keep}"));
            keep = fixed;
        }
        self.emit(format!("{out} = OpBitcast %float {keep}"));
        out
    }
}

impl Gen {
    /// `v_sin_f32`, `v_cos_f32`: the angle in turns, reduced before scaling by 2 pi (`turn_angle`,
    /// `trig_exact_zero`).
    pub(super) fn sin_cos(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        let x = self.src_f(&a[1])?;
        let arg = self.turn_angle(&x);
        let r = self.tmp();
        let k = if op.contains("sin") { "Sin" } else { "Cos" };
        self.emit(format!("{r} = OpExtInst %float %glsl {k} {arg}"));
        let out = self.trig_exact_zero(op, &x, &r);
        let r = self.clamp_mods(&out, mods, true);
        let u = self.tou(&r);
        self.dst(&a[0], &u)
    }

    /// `v_sin_f16`, `v_cos_f16`: the f16 operand widened, then as the f32 ops; the low half gets the result (the
    /// high half is kept). sin ignores MODE rounding on hardware (RX 6800, SHADER-35); cos is assumed like it.
    pub(super) fn sin_cos_f16(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        let u = self.src_h(&a[1])?;
        let [v2, f, r] = tmps(self);
        self.emit(format!("{v2} = OpExtInst %v2float %glsl UnpackHalf2x16 {u}"));
        self.emit(format!("{f} = OpCompositeExtract %float {v2} 0"));
        let fu = self.tou(&f);
        let m = self.modify(&fu, &a[1]);
        let f = self.tof(&m);
        let t = self.turn_angle(&f);
        let k = if op.contains("sin") { "Sin" } else { "Cos" };
        self.emit(format!("{r} = OpExtInst %float %glsl {k} {t}"));
        let r = self.trig_exact_zero(op, &f, &r);
        let r = self.clamp_mods(&r, mods, false);
        let lo = self.f16_bits(&r, false, false, None);
        self.write_lo16(&a[0], &lo)
    }

    /// A turn count reduced to [-0.5, 0.5] and scaled by 2 pi (`turn_angle`, SHADER-88); a zero keeps its sign.
    fn turn_angle(&mut self, x: &str) -> String {
        let [rnd, d, zero, t, arg] = tmps(self);
        self.emit(format!("{rnd} = OpExtInst %float %glsl RoundEven {x}"));
        self.emit(format!("{d} = OpFSub %float {x} {rnd}"));
        let f0 = self.fconst(0.0);
        self.emit(format!("{zero} = OpFOrdEqual %bool {x} {f0}"));
        self.emit(format!("{t} = OpSelect %float {zero} {x} {d}"));
        let tau = self.fconst(std::f32::consts::TAU);
        self.emit(format!("{arg} = OpFMul %float {t} {tau}"));
        arg
    }

    /// +0 where the hardware gives an exact zero: sin at an odd half turn, cos at an odd quarter turn
    /// (`trig_exact_zero`, SHADER-134).
    fn trig_exact_zero(&mut self, op: &str, x: &str, r: &str) -> String {
        let [rnd, d, ad, hit, out] = tmps(self);
        self.emit(format!("{rnd} = OpExtInst %float %glsl RoundEven {x}"));
        self.emit(format!("{d} = OpFSub %float {x} {rnd}"));
        self.emit(format!("{ad} = OpExtInst %float %glsl FAbs {d}"));
        let q = self.fconst(if op.contains("sin") { 0.5 } else { 0.25 });
        self.emit(format!("{hit} = OpFOrdEqual %bool {ad} {q}"));
        self.emit(format!("{out} = OpSelect %float {hit} %f0 {r}"));
        out
    }
}

/// The VOP3 `op_sel:[...]` bits of an op with `nsrc` sources -> (source selects, destination bit) (`opsel_bits`).
pub(super) fn opsel_bits(mods: &[String], nsrc: usize) -> (Vec<u32>, u32) {
    let Some(sel) = mods.iter().find_map(|m| m.strip_prefix("op_sel:")) else {
        return (vec![0; nsrc], 0);
    };
    let mut bits: Vec<u32> = sel
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .filter_map(|x| x.trim().parse().ok())
        .collect();
    bits.resize(bits.len() + nsrc + 1, 0);
    (bits[..nsrc].to_vec(), bits[nsrc])
}

impl Gen {
    /// `v_mad_u32_u16`, `v_mad_i32_i16`: S0.half * S1.half + S2, op_sel and clamp as measured on gfx1036.
    pub(super) fn mad_u16(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        let (sel, dhi) = opsel_bits(mods, 3);
        let signed = op == "v_mad_i32_i16";
        let ext = if signed {
            "OpBitFieldSExtract"
        } else {
            "OpBitFieldUExtract"
        };
        let mut hs = Vec::new();
        for (i, src) in a[1..3].iter().enumerate() {
            let h = self.tmp();
            let v = self.src_u(src)?;
            let (o, w) = (self.cu(16 * sel[i]), self.cu(16));
            self.emit(format!("{h} = {ext} %uint {v} {o} {w}"));
            hs.push(h);
        }
        let mut c = self.src_u(&a[3])?;
        if sel[2] != 0 {
            let c2 = self.tmp();
            let c16 = self.cu(16);
            self.emit(format!("{c2} = OpShiftRightLogical %uint {c} {c16}"));
            c = c2;
        }
        let (m, r0) = (self.tmp(), self.tmp());
        self.emit(format!("{m} = OpIMul %uint {} {}", hs[0], hs[1]));
        self.emit(format!("{r0} = OpIAdd %uint {m} {c}"));
        let mut r = r0;
        if mods.iter().any(|x| x == "clamp") {
            let [ov, sat0, rs] = tmps(self);
            let sat = if signed {
                let [x1, x2, both, neg] = tmps(self);
                self.emit(format!("{x1} = OpBitwiseXor %uint {r} {m}"));
                self.emit(format!("{x2} = OpBitwiseXor %uint {r} {c}"));
                self.emit(format!("{both} = OpBitwiseAnd %uint {x1} {x2}"));
                let bi = self.as_int(&both);
                let z = self.cu(0);
                let zi = self.as_int(&z);
                self.emit(format!("{ov} = OpSLessThan %bool {bi} {zi}"));
                let ci = self.as_int(&c);
                let zi = self.as_int(&z);
                self.emit(format!("{neg} = OpSLessThan %bool {ci} {zi}"));
                let (lo, hi) = (self.cu(0x8000_0000), self.cu(0x7FFF_FFFF));
                self.emit(format!("{sat0} = OpSelect %uint {neg} {lo} {hi}"));
                sat0
            } else {
                self.emit(format!("{ov} = OpULessThan %bool {r} {m}"));
                self.cu(0xFFFF_FFFF)
            };
            self.emit(format!("{rs} = OpSelect %uint {ov} {sat} {r}"));
            r = rs;
        }
        if dhi != 0 {
            let rd = self.tmp();
            let c16 = self.cu(16);
            self.emit(format!("{rd} = OpShiftLeftLogical %uint {r} {c16}"));
            r = rd;
        }
        self.dst(&a[0], &r)
    }
}

impl Gen {
    /// `v_dot4_i32_i8 D, S0, S1, S2` (VOP3P) and `v_dot4c_i32_i8 D, S0, S1` (VOP2, adds to D): the four products of
    /// the sign-extended bytes of two dwords, summed, plus the addend, modulo 2^32; VOP3P `clamp` saturates to
    /// signed 32-bit. `op_sel[k]` picks the 16-bit half of source k for byte pairs 0..1, `op_sel_hi[k]` for byte
    /// pairs 2..3 (defaults [0,0,0] / [1,1,1]); a non-default addend half, a set `neg_lo`/`neg_hi` bit (measured:
    /// they flip bits 15/31 like float negation) and any modifier on the VOP2 form are refused. As
    /// `tools/rdna2spirv.py` (measured on gfx1036: docs/design.md, "Signed-byte dot products";
    /// tests/semantic/test_alu_dot4_i8.py).
    pub(super) fn dot4_i8(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let vop3p = op == "v_dot4_i32_i8";
        let bits = |name: &str, default: [u32; 3]| -> Result<[u32; 3], Unsupported> {
            let key = format!("{name}:");
            let Some(m) = mods.iter().find(|m| m.starts_with(&key)) else {
                return Ok(default);
            };
            let body = m[key.len()..].trim_start_matches('[').trim_end_matches(']');
            let v: Vec<u32> = body.split(',').map(|x| x.trim().parse().unwrap_or(9)).collect();
            match v.as_slice() {
                [x, y, z] if v.iter().all(|&b| b <= 1) => Ok([*x, *y, *z]),
                _ => Err(Unsupported(format!("{op} {m}"))),
            }
        };
        for m in mods {
            let known = m == "clamp" || ["op_sel:", "op_sel_hi:", "neg_lo:", "neg_hi:"].iter().any(|k| m.starts_with(k));
            if !vop3p || !known {
                return Err(Unsupported(format!("{op} {m}")));
            }
        }
        if bits("neg_lo", [0; 3])? != [0; 3] || bits("neg_hi", [0; 3])? != [0; 3] {
            return Err(Unsupported(format!("{op} neg")));
        }
        let sel = bits("op_sel", [0; 3])?;
        let selhi = bits("op_sel_hi", [1; 3])?;
        if sel[2] != 0 || selhi[2] != 1 {
            return Err(Unsupported(format!("{op} op_sel")));
        }
        let (x, y) = (self.src_u(&a[1])?, self.src_u(&a[2])?);
        let acc = if vop3p { self.src_u(&a[3])? } else { self.src_u(&a[0])? };
        let offs = |k: usize| [16 * sel[k], 16 * sel[k] + 8, 16 * selhi[k], 16 * selhi[k] + 8];
        let (xo, yo) = (offs(0), offs(1));
        let c8 = self.cu(8);
        let mut dot: Option<String> = None;
        for p in 0..4 {
            let [xb, yb, prod] = std::array::from_fn(|_| self.tmp());
            let (cx, cy) = (self.cu(xo[p]), self.cu(yo[p]));
            self.emit(format!("{xb} = OpBitFieldSExtract %uint {x} {cx} {c8}"));
            self.emit(format!("{yb} = OpBitFieldSExtract %uint {y} {cy} {c8}"));
            self.emit(format!("{prod} = OpIMul %uint {xb} {yb}"));
            dot = Some(match dot {
                None => prod,
                Some(d) => {
                    let s = self.tmp();
                    self.emit(format!("{s} = OpIAdd %uint {d} {prod}"));
                    s
                }
            });
        }
        let dot = dot.unwrap_or_default();
        let mut total = self.tmp();
        self.emit(format!("{total} = OpIAdd %uint {acc} {dot}"));
        if mods.iter().any(|m| m == "clamp") {
            // dot is in [-65024, 65536]: acc + dot overflows at most once, iff acc and dot share the sign bit and
            // the sum has the other one.
            let [same, not_same, diff, ov_bits, ov_sign, is_ov, acc_neg, sat, clamped] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{same} = OpBitwiseXor %uint {acc} {dot}"));
            self.emit(format!("{not_same} = OpNot %uint {same}"));
            self.emit(format!("{diff} = OpBitwiseXor %uint {acc} {total}"));
            self.emit(format!("{ov_bits} = OpBitwiseAnd %uint {not_same} {diff}"));
            let sign = self.cu(0x8000_0000);
            self.emit(format!("{ov_sign} = OpBitwiseAnd %uint {ov_bits} {sign}"));
            let z = self.cu(0);
            self.emit(format!("{is_ov} = OpINotEqual %bool {ov_sign} {z}"));
            let (ai, zi) = (self.as_int(&acc), self.as_int(&z));
            self.emit(format!("{acc_neg} = OpSLessThan %bool {ai} {zi}"));
            let max = self.cu(0x7FFF_FFFF);
            self.emit(format!("{sat} = OpSelect %uint {acc_neg} {sign} {max}"));
            self.emit(format!("{clamped} = OpSelect %uint {is_ov} {sat} {total}"));
            total = clamped;
        }
        self.dst(&a[0], &total)
    }
}
