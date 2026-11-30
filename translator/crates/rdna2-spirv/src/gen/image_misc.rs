//! Ports of `Gen.image_misc` (image_get_resinfo, image_load_mip, the r32ui storage-image atomics),
//! `resinfo_words` and `emit_image_atomic_extra`.

use super::image::mod_value;
use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};

/// The standard image atomics and their SPIR-V instruction (`IMG_ATOMICS`).
fn img_atomic(op: &str) -> Option<&'static str> {
    Some(match op {
        "image_atomic_umin" => "OpAtomicUMin",
        "image_atomic_umax" => "OpAtomicUMax",
        "image_atomic_smin" => "OpAtomicSMin",
        "image_atomic_smax" => "OpAtomicSMax",
        "image_atomic_or" => "OpAtomicOr",
        "image_atomic_xor" => "OpAtomicXor",
        "image_atomic_and" => "OpAtomicAnd",
        "image_atomic_add" => "OpAtomicIAdd",
        "image_atomic_sub" => "OpAtomicISub",
        _ => return None,
    })
}

/// The CAS-loop image atomics (`IMG_ATOMICS_EXTRA`).
fn img_atomic_extra(op: &str) -> bool {
    matches!(
        op,
        "image_atomic_swap"
            | "image_atomic_inc"
            | "image_atomic_dec"
            | "image_atomic_fmin"
            | "image_atomic_fmax"
            | "image_atomic_fcmpswap"
    )
}

/// Whether `image_misc` handles `op` (the `_insn` dispatch test).
pub(super) fn is_image_misc(op: &str) -> bool {
    matches!(op, "image_get_resinfo" | "image_load_mip" | "image_atomic_cmpswap")
        || img_atomic(op).is_some()
        || img_atomic_extra(op)
}

fn has(mods: &[String], m: &str) -> bool {
    mods.iter().any(|x| x == m)
}

impl Gen {
    /// [width, height, depth, levels] of image_get_resinfo at uint mip `level` (`resinfo_words`).
    fn resinfo_words(&mut self, img: &str, level: &str, array_query: bool, word3: &str) -> Vec<String> {
        let c0 = self.cu(0);
        let zero = self.as_int(&c0);
        let [lv, lvu, ok, safe, sz] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{lv} = OpImageQueryLevels %int {img}"));
        self.emit(format!("{lvu} = OpBitcast %uint {lv}"));
        self.emit(format!("{ok} = OpULessThan %bool {level} {lvu}"));
        let lod = self.as_int(level);
        self.emit(format!("{safe} = OpSelect %int {ok} {lod} {zero}"));
        let ty = if array_query { "%v3int" } else { "%v2int" };
        self.emit(format!("{sz} = OpImageQuerySizeLod {ty} {img} {safe}"));
        let mut vals = Vec::new();
        for axis in 0..if array_query { 3 } else { 2 } {
            let extent = self.tmp();
            self.emit(format!("{extent} = OpCompositeExtract %int {sz} {axis}"));
            vals.push(extent);
        }
        if array_query {
            let [base, shift, layers, mini, at_least] = std::array::from_fn(|_| self.tmp());
            let (c12, c4) = (self.cu(12), self.cu(4));
            self.emit(format!("{base} = OpBitFieldUExtract %uint {word3} {c12} {c4}"));
            self.emit(format!("{shift} = OpIAdd %uint {base} {level}"));
            self.emit(format!("{layers} = OpBitcast %uint {}", vals[2]));
            self.emit(format!("{mini} = OpShiftRightLogical %uint {layers} {shift}"));
            let c1 = self.cu(1);
            self.emit(format!("{at_least} = OpExtInst %uint %glsl UMax {mini} {c1}"));
            vals[2] = self.as_int(&at_least);
        } else {
            vals.push(zero.clone());
        }
        for i in 0..3 {
            if i < 2 || array_query {
                let kept = self.tmp();
                self.emit(format!("{kept} = OpSelect %int {ok} {} {zero}", vals[i]));
                vals[i] = kept;
            }
        }
        vals.push(lv);
        vals
    }

    /// The CAS-loop and exchange image atomics on an r32ui storage image (`emit_image_atomic_extra`).
    #[allow(clippy::too_many_arguments)]
    fn emit_image_atomic_extra(
        &mut self,
        op: &str,
        ptr_ty: &str,
        arr_var: &str,
        idx: &str,
        iv: &str,
        vdata: &Operand,
        mods: &[String],
    ) -> Result<(), Unsupported> {
        let need_n = if op == "image_atomic_fcmpswap" { 2 } else { 1 };
        let Kind::Vgpr { r: vr, n } = vdata.kind else {
            return Err(Unsupported(format!("{op} operands")));
        };
        if n != need_n {
            return Err(Unsupported(format!("{op} operands")));
        }
        let val = self.load_reg(File::Vgpr, vr);
        let cmpv = if op == "image_atomic_fcmpswap" {
            Some(self.load_reg(File::Vgpr, vr + 1))
        } else {
            None
        };
        let act = self.active_b();
        let lbl_do = format!("{}_do", self.tmp());
        let lbl_end = format!("{}_end", self.tmp());
        self.emit(format!("OpSelectionMerge {lbl_end} None"));
        self.emit(format!("OpBranchConditional {act} {lbl_do} {lbl_end}"));
        self.emit(format!("{lbl_do} = OpLabel"));
        let (ip, tp) = (self.tmp(), self.tmp());
        self.dynamic_storage_access(&ip, ptr_ty, arr_var, idx);
        let c0 = self.cu(0);
        self.emit(format!("{tp} = OpImageTexelPointer %_ptr_Image_uint {ip} {iv} {c0}"));
        let (sc, sem) = (self.cu(1), self.cu(0));
        let glc = has(mods, "glc");
        if op == "image_atomic_swap" {
            let old = self.tmp();
            self.emit(format!("{old} = OpAtomicExchange %uint {tp} {sc} {sem} {val}"));
            if glc {
                self.dst(&Operand::vgpr(vr), &old)?;
            }
        } else if op == "image_atomic_fcmpswap" {
            let cmpv = cmpv.expect("fcmpswap compare");
            let (abs_cmp, nan_cmp, init) = (self.tmp(), self.tmp(), self.tmp());
            let m = self.cu(0x7FFF_FFFF);
            self.emit(format!("{abs_cmp} = OpBitwiseAnd %uint {cmpv} {m}"));
            let inf = self.cu(0x7F80_0000);
            self.emit(format!("{nan_cmp} = OpUGreaterThan %bool {abs_cmp} {inf}"));
            self.emit(format!("{init} = OpAtomicLoad %uint {tp} {sc} {sem}"));
            let [lbl_hdr, lbl_try, lbl_after, lbl_cont, lbl_exit] = ["_hdr", "_try", "_after", "_cont", "_exit"]
                .map(|s| format!("{}{s}", self.tmp()));
            self.emit(format!("OpBranch {lbl_hdr}"));
            self.emit(format!("{lbl_hdr} = OpLabel"));
            let [cur, got, abs_cur, nan_cur, any_nan, not_nan, same_bits, or_abs, both_zero, eq_val, eq_f] =
                std::array::from_fn(|_| self.tmp());
            self.emit(format!("{cur} = OpPhi %uint {init} {lbl_do} {got} {lbl_cont}"));
            self.emit(format!("{abs_cur} = OpBitwiseAnd %uint {cur} {m}"));
            self.emit(format!("{nan_cur} = OpUGreaterThan %bool {abs_cur} {inf}"));
            self.emit(format!("{any_nan} = OpLogicalOr %bool {nan_cur} {nan_cmp}"));
            self.emit(format!("{not_nan} = OpLogicalNot %bool {any_nan}"));
            self.emit(format!("{same_bits} = OpIEqual %bool {cur} {cmpv}"));
            self.emit(format!("{or_abs} = OpBitwiseOr %uint {abs_cur} {abs_cmp}"));
            self.emit(format!("{both_zero} = OpIEqual %bool {or_abs} {c0}"));
            self.emit(format!("{eq_val} = OpLogicalOr %bool {same_bits} {both_zero}"));
            self.emit(format!("{eq_f} = OpLogicalAnd %bool {not_nan} {eq_val}"));
            self.emit(format!("OpLoopMerge {lbl_exit} {lbl_cont} None"));
            self.emit(format!("OpBranchConditional {eq_f} {lbl_try} {lbl_exit}"));
            self.emit(format!("{lbl_try} = OpLabel"));
            self.emit(format!(
                "{got} = OpAtomicCompareExchange %uint {tp} {sc} {sem} {sem} {val} {cur}"
            ));
            let done = self.tmp();
            self.emit(format!("{done} = OpIEqual %bool {got} {cur}"));
            self.emit(format!("OpSelectionMerge {lbl_after} None"));
            self.emit(format!("OpBranchConditional {done} {lbl_exit} {lbl_after}"));
            self.emit(format!("{lbl_after} = OpLabel"));
            self.emit(format!("OpBranch {lbl_cont}"));
            self.emit(format!("{lbl_cont} = OpLabel"));
            self.emit(format!("OpBranch {lbl_hdr}"));
            self.emit(format!("{lbl_exit} = OpLabel"));
            if glc {
                self.dst(&Operand::vgpr(vr), &cur)?;
            }
        } else {
            let mut val_f = None;
            if matches!(op, "image_atomic_fmin" | "image_atomic_fmax") {
                let v = self.tmp();
                self.emit(format!("{v} = OpBitcast %float {val}"));
                val_f = Some(v);
            }
            let init = self.tmp();
            self.emit(format!("{init} = OpAtomicLoad %uint {tp} {sc} {sem}"));
            let [lbl_hdr, lbl_cont, lbl_exit] = ["_hdr", "_cont", "_exit"].map(|s| format!("{}{s}", self.tmp()));
            self.emit(format!("OpBranch {lbl_hdr}"));
            self.emit(format!("{lbl_hdr} = OpLabel"));
            let (cur, got) = (self.tmp(), self.tmp());
            self.emit(format!("{cur} = OpPhi %uint {init} {lbl_do} {got} {lbl_cont}"));
            let new_u;
            if op == "image_atomic_inc" {
                let [wrap, step, nu] = std::array::from_fn(|_| self.tmp());
                self.emit(format!("{wrap} = OpUGreaterThanEqual %bool {cur} {val}"));
                let c1 = self.cu(1);
                self.emit(format!("{step} = OpIAdd %uint {cur} {c1}"));
                self.emit(format!("{nu} = OpSelect %uint {wrap} {c0} {step}"));
                new_u = nu;
            } else if op == "image_atomic_dec" {
                let [is_z, gt, wrap, step, nu] = std::array::from_fn(|_| self.tmp());
                self.emit(format!("{is_z} = OpIEqual %bool {cur} {c0}"));
                self.emit(format!("{gt} = OpUGreaterThan %bool {cur} {val}"));
                self.emit(format!("{wrap} = OpLogicalOr %bool {is_z} {gt}"));
                let c1 = self.cu(1);
                self.emit(format!("{step} = OpISub %uint {cur} {c1}"));
                self.emit(format!("{nu} = OpSelect %uint {wrap} {val} {step}"));
                new_u = nu;
            } else {
                let [cur_f, new_f, nu] = std::array::from_fn(|_| self.tmp());
                self.emit(format!("{cur_f} = OpBitcast %float {cur}"));
                let glsl_op = if op == "image_atomic_fmin" { "NMin" } else { "NMax" };
                self.emit(format!(
                    "{new_f} = OpExtInst %float %glsl {glsl_op} {cur_f} {}",
                    val_f.as_deref().expect("float value")
                ));
                self.emit(format!("{nu} = OpBitcast %uint {new_f}"));
                new_u = nu;
            }
            let done = self.tmp();
            self.emit(format!(
                "{got} = OpAtomicCompareExchange %uint {tp} {sc} {sem} {sem} {new_u} {cur}"
            ));
            self.emit(format!("{done} = OpIEqual %bool {got} {cur}"));
            self.emit(format!("OpLoopMerge {lbl_exit} {lbl_cont} None"));
            self.emit(format!("OpBranchConditional {done} {lbl_exit} {lbl_cont}"));
            self.emit(format!("{lbl_cont} = OpLabel"));
            self.emit(format!("OpBranch {lbl_hdr}"));
            self.emit(format!("{lbl_exit} = OpLabel"));
            if glc {
                self.dst(&Operand::vgpr(vr), &cur)?;
            }
        }
        self.emit(format!("OpBranch {lbl_end}"));
        self.emit(format!("{lbl_end} = OpLabel"));
        Ok(())
    }

    /// image_get_resinfo, image_load_mip and the storage-image atomics (`image_misc`, without image_store).
    pub(super) fn image_misc(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        if a.first().is_some_and(|x| !matches!(x.kind, Kind::Vgpr { .. })) {
            return Err(Unsupported(format!("{op} data")));
        }
        let dim = mods
            .iter()
            .find(|m| m.starts_with("dim:"))
            .map_or("dim:SQ_RSRC_IMG_2D", String::as_str);
        let array_query = op == "image_get_resinfo" && dim == "dim:SQ_RSRC_IMG_2D_ARRAY";
        let is_atomic = img_atomic(op).is_some() || op == "image_atomic_cmpswap" || img_atomic_extra(op);
        let is3d_atomic = dim == "dim:SQ_RSRC_IMG_3D" && is_atomic;
        let (a16, d16) = (has(mods, "a16"), has(mods, "d16"));
        let status = has(mods, "tfe") || has(mods, "lwe");
        if op == "image_load_mip" && has(mods, "glc") {
            return Err(Unsupported("image_load_mip glc".into()));
        }
        let Some(desc) = a.get(2) else {
            return Err(Unsupported(format!("rust: {op} operands")));
        };
        if op == "image_load_mip" && dim == "dim:SQ_RSRC_IMG_3D" && !a16 {
            if d16 && status {
                return Err(Unsupported("image_load_mip d16 status".into()));
            }
            let vdata = &a[0];
            let addr = Self::addr_regs(&a[1])?;
            if addr.len() < 4 {
                return Err(Unsupported("image_load_mip coords".into()));
            }
            let idx = self.desc_lookup_sgpr(desc, 8)?;
            self.uses_tex_3d = true;
            let (ip, img, iv) = (self.tmp(), self.tmp(), self.tmp());
            self.dynamic_sampled_access(&ip, "%_ptr_UC_img3", "%images_3d", &idx);
            self.emit(format!("{img} = OpLoad %img3d {ip}"));
            let xs: Vec<String> = addr[..4]
                .iter()
                .map(|&r| {
                    let v = self.load_reg(File::Vgpr, r);
                    self.as_int(&v)
                })
                .collect();
            self.emit(format!(
                "{iv} = OpCompositeConstruct %v3int {} {} {}",
                xs[0], xs[1], xs[2]
            ));
            let dmask = mod_value(mods, "dmask:", "dmask:0x1")?;
            let t1 = self.sgpr_word(desc, 1)?;
            return self.image_load_typed(dim, &t1, &iv, &img, &idx, dmask, vdata, &xs[3], d16);
        }
        let packed_mip = op == "image_load_mip" && !status;
        if (dim != "dim:SQ_RSRC_IMG_2D" && !(is3d_atomic || array_query))
            || (a16 && !(is_atomic || packed_mip))
            || (d16 && op != "image_load_mip")
        {
            return Err(Unsupported(format!(
                "{op} {}",
                dim.rsplit("SQ_RSRC_IMG_").next().unwrap_or(dim)
            )));
        }
        let vdata = &a[0];
        let addr = Self::addr_regs(&a[1])?;
        let idx = self.desc_lookup_sgpr(desc, 8)?;
        if is_atomic {
            let atomic_coords = |g: &mut Self, nc: usize| -> Result<Vec<String>, Unsupported> {
                let mut raw: Vec<String> = addr.iter().map(|&r| g.load_reg(File::Vgpr, r)).collect();
                if a16 {
                    let mut halves = Vec::new();
                    for c in &raw {
                        let (lo, hi) = (g.tmp(), g.tmp());
                        let m = g.cu(0xFFFF);
                        g.emit(format!("{lo} = OpBitwiseAnd %uint {c} {m}"));
                        let c16 = g.cu(16);
                        g.emit(format!("{hi} = OpShiftRightLogical %uint {c} {c16}"));
                        halves.push(lo);
                        halves.push(hi);
                    }
                    raw = halves;
                }
                if raw.len() < nc {
                    return Err(Unsupported(format!("{op} coords")));
                }
                Ok(raw[..nc].iter().map(|c| g.as_int(c)).collect())
            };
            let (iv, ptr_ty, arr_var);
            if is3d_atomic {
                self.uses_storage3d = true;
                let coords = atomic_coords(self, 3)?;
                iv = self.tmp();
                self.emit(format!(
                    "{iv} = OpCompositeConstruct %v3int {} {} {}",
                    coords[0], coords[1], coords[2]
                ));
                (ptr_ty, arr_var) = ("%_ptr_UC_simg3", "%simages3d");
            } else {
                self.uses_storage = true;
                let coords = atomic_coords(self, 2)?;
                iv = self.tmp();
                self.emit(format!("{iv} = OpCompositeConstruct %v2int {} {}", coords[0], coords[1]));
                (ptr_ty, arr_var) = ("%_ptr_UC_simg", "%simages");
            }
            if img_atomic_extra(op) {
                return self.emit_image_atomic_extra(op, ptr_ty, arr_var, &idx, &iv, vdata, mods);
            }
            let Kind::Vgpr { r: vr, n } = vdata.kind else {
                return Err(Unsupported(format!("{op} data")));
            };
            if op == "image_atomic_cmpswap" && n != 2 {
                return Err(Unsupported(format!("{op} data")));
            }
            let val = self.load_reg(File::Vgpr, vr);
            let cmpv = if op == "image_atomic_cmpswap" {
                Some(self.load_reg(File::Vgpr, vr + 1))
            } else {
                None
            };
            let act = self.active_b();
            let lbl_do = format!("{}_do", self.tmp());
            let end = format!("{}_end", self.tmp());
            self.emit(format!("OpSelectionMerge {end} None"));
            self.emit(format!("OpBranchConditional {act} {lbl_do} {end}"));
            self.emit(format!("{lbl_do} = OpLabel"));
            let (ip, tp, old) = (self.tmp(), self.tmp(), self.tmp());
            self.dynamic_storage_access(&ip, ptr_ty, arr_var, &idx);
            let c0 = self.cu(0);
            self.emit(format!("{tp} = OpImageTexelPointer %_ptr_Image_uint {ip} {iv} {c0}"));
            let c1 = self.cu(1);
            if let Some(cmpv) = cmpv {
                self.emit(format!(
                    "{old} = OpAtomicCompareExchange %uint {tp} {c1} {c0} {c0} {val} {cmpv}"
                ));
            } else {
                let spv = img_atomic(op).expect("standard image atomic");
                self.emit(format!("{old} = {spv} %uint {tp} {c1} {c0} {val}"));
            }
            if has(mods, "glc") {
                self.dst(&Operand::vgpr(vr), &old)?;
            }
            self.emit(format!("OpBranch {end}"));
            self.emit(format!("{end} = OpLabel"));
            return Ok(());
        }
        let (ip, img) = (self.tmp(), self.tmp());
        if array_query {
            self.uses_tex_array = true;
            self.dynamic_sampled_access(&ip, "%_ptr_UC_imga", "%images_arr", &idx);
            self.emit(format!("{img} = OpLoad %img2da {ip}"));
        } else {
            self.dynamic_sampled_access(&ip, "%_ptr_UC_img", "%images", &idx);
            self.emit(format!("{img} = OpLoad %img2d {ip}"));
        }
        let dmask = mod_value(mods, "dmask:", "dmask:0x1")?;
        self.uses_query = true;
        let vbase = vdata.reg().expect("vgpr");
        if op == "image_get_resinfo" {
            let Kind::Sgpr { r: sr, .. } = desc.kind else {
                return Err(Unsupported(format!("rust: {op} descriptor list")));
            };
            let level = self.load_reg(File::Vgpr, addr[0]);
            let w3 = self.load_reg(File::Sgpr, sr + 3);
            let vals = self.resinfo_words(&img, &level, array_query, &w3);
            let mut out = 0;
            for (c, v) in vals.iter().enumerate() {
                if dmask >> c & 1 != 0 {
                    let u = self.tmp();
                    self.emit(format!("{u} = OpBitcast %uint {v}"));
                    self.dst(&Operand::vgpr(vbase + out), &u)?;
                    out += 1;
                }
            }
            return Ok(());
        }
        if addr.len() < if a16 { 2 } else { 3 } {
            return Err(Unsupported("image_load_mip coords".into()));
        }
        let xs: Vec<String> = if a16 {
            let words: Vec<String> = addr[..2].iter().map(|&r| self.load_reg(File::Vgpr, r)).collect();
            let un = self.unpack_image_a16_uints(&words);
            un[..3.min(un.len())].iter().map(|c| self.as_int(c)).collect()
        } else {
            addr[..3]
                .iter()
                .map(|&r| {
                    let v = self.load_reg(File::Vgpr, r);
                    self.as_int(&v)
                })
                .collect()
        };
        if xs.len() < 3 {
            return Err(Unsupported("rust: image_load_mip coords".into()));
        }
        let iv = self.tmp();
        self.emit(format!("{iv} = OpCompositeConstruct %v2int {} {}", xs[0], xs[1]));
        let t1 = self.sgpr_word(desc, 1)?;
        self.image_load_typed(dim, &t1, &iv, &img, &idx, dmask, vdata, &xs[2], d16)
    }

    /// image_get_lod vD, vaddr, T#, S#: (clamped, unclamped) LOD of a PS 2D / 2D-array query (`image_get_lod`).
    pub(super) fn image_get_lod(&mut self, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let dim = mods
            .iter()
            .find(|m| m.starts_with("dim:"))
            .map_or("dim:SQ_RSRC_IMG_2D", String::as_str);
        if !matches!(dim, "dim:SQ_RSRC_IMG_2D" | "dim:SQ_RSRC_IMG_2D_ARRAY") || self.stage != "ps" {
            return Err(Unsupported("image_get_lod form".into()));
        }
        let a16 = has(mods, "a16");
        if a16 && (has(mods, "tfe") || has(mods, "lwe")) {
            return Err(Unsupported("image_get_lod form".into()));
        }
        let arr = dim.ends_with("_ARRAY");
        if arr {
            self.uses_tex_array = true;
        }
        let dmask = mod_value(mods, "dmask:", "dmask:0x3")?;
        let Kind::Vgpr { r: vr, .. } = a[0].kind else {
            return Err(Unsupported("image_get_lod destination".into()));
        };
        let addr = Self::addr_regs(&a[1])?;
        let img_idx = self.desc_lookup_sgpr(&a[2], 8)?;
        let smp_idx = self.desc_lookup_sgpr(&a[3], 4)?;
        let [ip, img, sp, smp, si] = std::array::from_fn(|_| self.tmp());
        let (pt, av) = if arr { ("%_ptr_UC_imga", "%images_arr") } else { ("%_ptr_UC_img", "%images") };
        self.dynamic_sampled_access(&ip, pt, av, &img_idx);
        self.emit(format!("{img} = OpLoad {} {ip}", if arr { "%img2da" } else { "%img2d" }));
        self.dynamic_sampled_access(&sp, "%_ptr_UC_smp", "%samplers", &smp_idx);
        self.emit(format!("{smp} = OpLoad %smp {sp}"));
        self.emit(format!(
            "{si} = OpSampledImage {} {img} {smp}",
            if arr { "%simg2da" } else { "%simg2d" }
        ));
        let uv;
        if a16 {
            let packed = self.load_reg(File::Vgpr, addr[0]);
            uv = self.tmp();
            self.emit(format!("{uv} = OpExtInst %v2float %glsl UnpackHalf2x16 {packed}"));
        } else {
            if addr.len() < 2 {
                return Err(Unsupported("rust: image_get_lod coords".into()));
            }
            let f: Vec<String> = addr[..2]
                .iter()
                .map(|&r| {
                    let v = self.load_reg(File::Vgpr, r);
                    self.tof(&v)
                })
                .collect();
            uv = self.tmp();
            self.emit(format!("{uv} = OpCompositeConstruct %v2float {} {}", f[0], f[1]));
        }
        let lod = self.tmp();
        self.emit(format!("{lod} = OpImageQueryLod %v2float {si} {uv}"));
        self.uses_query = true;
        let mut out = 0;
        for c in 0..2 {
            if dmask >> c & 1 != 0 {
                let comp = self.tmp();
                self.emit(format!("{comp} = OpCompositeExtract %float {lod} {c}"));
                let u = self.tou(&comp);
                self.dst(&Operand::vgpr(vr + out), &u)?;
                out += 1;
            }
        }
        Ok(())
    }
}
