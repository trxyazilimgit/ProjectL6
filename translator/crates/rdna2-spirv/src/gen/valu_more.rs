//! `ds_bpermute_b32` (port of that branch of `Gen._insn` in `tools/rdna2spirv.py`). v_mul_hi_i32 / v_alignbit_b32
//! are pk16.rs, the f16 add/sub/mul/fma ops f16_ops.rs.

use super::{Gen, Unsupported};
use crate::ir::Operand;

impl Gen {
    /// `ds_bpermute_b32`: vD = vData of lane ((vAddr + offset) / 4) mod 32 (of this half of a wave64), a subgroup
    /// shuffle; an inactive or absent source lane reads 0 (`ds_lane_read`).
    pub(super) fn ds_bpermute(&mut self, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let ad = self.src_u(&a[1])?;
        let dat = self.src_u(&a[2])?;
        let off = super::lds::mod_int(mods, "offset", 0)?;
        let [s1, ln, src0, lane] = std::array::from_fn(|_| self.tmp());
        let c = self.cu(off as u32);
        self.emit(format!("{s1} = OpIAdd %uint {ad} {c}"));
        let c = self.cu(2);
        self.emit(format!("{ln} = OpShiftRightLogical %uint {s1} {c}"));
        let c = self.cu(31);
        self.emit(format!("{src0} = OpBitwiseAnd %uint {ln} {c}"));
        self.sub_lane(&lane)?;
        let mut src = src0;
        if self.wave64 {
            let (half, full) = (self.tmp(), self.tmp());
            let c = self.cu(32);
            self.emit(format!("{half} = OpBitwiseAnd %uint {lane} {c}"));
            self.emit(format!("{full} = OpBitwiseOr %uint {half} {src}"));
            src = full;
        }
        self.ds_lane_read(&a[0], &dat, &src, &lane)
    }

    /// DS swizzle and backward permute read zero from an inactive or absent source lane (`ds_lane_read`).
    fn ds_lane_read(&mut self, d: &Operand, dat: &str, src: &str, lane: &str) -> Result<(), Unsupported> {
        let (value, result) = (self.tmp(), self.tmp());
        let act = self.active_b();
        let z = self.cu(0);
        self.emit(format!("{value} = OpSelect %uint {act} {dat} {z}"));
        if self.x.on {
            self.g_shuffle(&result, &value, src);
            return self.dst_with(d, &result, false);
        }
        let [ballot, present, safe_src, shuffled, mask] = std::array::from_fn(|_| self.tmp());
        let physical = self.wave_source_lane(&src);
        self.emit(format!("{ballot} = OpGroupNonUniformBallot %v4uint_bal %c3 %true"));
        self.emit(format!(
            "{present} = OpGroupNonUniformBallotBitExtract %bool %c3 {ballot} {physical}"
        ));
        self.emit(format!("{safe_src} = OpSelect %uint {present} {src} {lane}"));
        let ps = self.wave_source_lane(&safe_src);
        self.emit(format!("{shuffled} = OpGroupNonUniformShuffle %uint %c3 {value} {ps}"));
        let (all, z) = (self.cu(0xFFFF_FFFF), self.cu(0));
        self.emit(format!("{mask} = OpSelect %uint {present} {all} {z}"));
        self.emit(format!("{result} = OpBitwiseAnd %uint {shuffled} {mask}"));
        self.uses_subgroup = true;
        self.uses_ballot = true;
        self.dst_with(d, &result, true)
    }

    /// `ds_swizzle_b32 vD, vS offset:swizzle(...)` or a raw `offset:N`: a subgroup shuffle within each group of 32
    /// lanes (`swizzle`).
    pub(super) fn ds_swizzle(&mut self, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let bad = || Unsupported("ds_swizzle pattern".into());
        let text = mods.join(" ");
        let (mut and_m, mut or_m, mut xor_m) = (0u32, 0u32, 0u32);
        let kind: String;
        let mut args: Vec<u32> = Vec::new();
        if let Some(p) = text.find("swizzle(") {
            let body = &text[p + 8..text[p..].find(')').map(|e| p + e).ok_or_else(bad)?];
            let parts: Vec<&str> = body.split(',').map(str::trim).collect();
            kind = parts[0].to_string();
            if kind == "BITMASK_PERM" {
                let pat = parts.get(1).map(|x| x.trim_matches('"')).ok_or_else(bad)?;
                if pat.len() != 5 || !pat.chars().all(|c| "01pi".contains(c)) {
                    return Err(bad());
                }
                // One character per lane-index bit, bit 4 first: p = keep, i = invert, 0 / 1 = force.
                for (k, ch) in pat.chars().enumerate() {
                    let bit = 1 << (4 - k);
                    if ch == 'p' || ch == 'i' {
                        and_m |= bit;
                    }
                    if ch == 'i' {
                        xor_m |= bit;
                    }
                    if ch == '1' {
                        or_m |= bit;
                    }
                }
            } else {
                for x in &parts[1..] {
                    args.push(x.parse().map_err(|_| bad())?);
                }
            }
        } else {
            // A raw offset: 0x0000..0x7FFF is bitmask mode, 0x8000..0xBFFF QDMode; 0xC000.. is another mode.
            if a.len() != 2 || mods.len() > 1 || mods.iter().any(|m| !m.starts_with("offset:")) {
                return Err(bad());
            }
            let off = match mods.first() {
                Some(m) => super::parse_int(&m[7..]).ok_or_else(bad)?,
                None => 0,
            };
            if !(0..=0xBFFF).contains(&off) {
                return Err(Unsupported("ds_swizzle offset".into()));
            }
            let off = off as u32;
            if off & 0x8000 != 0 {
                kind = "QUAD_PERM".into();
                args = (0..4).map(|i| (off >> (2 * i)) & 3).collect();
            } else {
                kind = "BITMASK_PERM".into();
                (and_m, or_m, xor_m) = (off & 0x1F, (off >> 5) & 0x1F, (off >> 10) & 0x1F);
            }
        }
        let need = match kind.as_str() {
            "QUAD_PERM" => 4,
            "SWAP" | "REVERSE" => 1,
            "BROADCAST" => 2,
            "BITMASK_PERM" => 0,
            _ => return Err(Unsupported(format!("ds_swizzle {kind}"))),
        };
        if args.len() < need {
            return Err(bad());
        }
        self.uses_subgroup = true;
        let lane = self.tmp();
        self.sub_lane(&lane)?;
        let src = match kind.as_str() {
            "BITMASK_PERM" => {
                let [t1, t2, src] = std::array::from_fn(|_| self.tmp());
                let c = self.cu(and_m | 0xFFFF_FFE0);
                self.emit(format!("{t1} = OpBitwiseAnd %uint {lane} {c}"));
                let c = self.cu(or_m);
                self.emit(format!("{t2} = OpBitwiseOr %uint {t1} {c}"));
                let c = self.cu(xor_m);
                self.emit(format!("{src} = OpBitwiseXor %uint {t2} {c}"));
                src
            }
            "QUAD_PERM" => {
                let (sel, base) = (self.tmp(), self.tmp());
                let c = self.cu(3);
                self.emit(format!("{sel} = OpBitwiseAnd %uint {lane} {c}"));
                let c = self.cu(0xFFFF_FFFC);
                self.emit(format!("{base} = OpBitwiseAnd %uint {lane} {c}"));
                let mut pick = self.cu(args[0]);
                for i in 1..4u32 {
                    let (e, nxt) = (self.tmp(), self.tmp());
                    let ci = self.cu(i);
                    self.emit(format!("{e} = OpIEqual %bool {sel} {ci}"));
                    let ca = self.cu(args[i as usize]);
                    self.emit(format!("{nxt} = OpSelect %uint {e} {ca} {pick}"));
                    pick = nxt;
                }
                let src = self.tmp();
                self.emit(format!("{src} = OpBitwiseOr %uint {base} {pick}"));
                src
            }
            "SWAP" | "REVERSE" => {
                let src = self.tmp();
                let k = if kind == "SWAP" { args[0] } else { args[0].wrapping_sub(1) };
                let c = self.cu(k);
                self.emit(format!("{src} = OpBitwiseXor %uint {lane} {c}"));
                src
            }
            _ => {
                let (src, keep) = (self.tmp(), self.tmp());
                let c = self.cu(!(args[0].wrapping_sub(1)));
                self.emit(format!("{keep} = OpBitwiseAnd %uint {lane} {c}"));
                let c = self.cu(args[1]);
                self.emit(format!("{src} = OpBitwiseOr %uint {keep} {c}"));
                src
            }
        };
        let dat = self.src_u(&a[1])?;
        self.ds_lane_read(&a[0], &dat, &src, &lane)
    }
}

#[cfg(test)]
mod tests {
    use super::super::CsInfo;
    use super::*;
    use crate::ir::Kind;
    use crate::lane_masks::{MaskKind, MaskReg};

    fn cs() -> Gen {
        let mut g = Gen::new("cs", false, false);
        g.cs = Some(CsInfo { user: 2, tgid: vec![0], tid: 0, size: [32, 1, 1], tg_size: false });
        g
    }

    #[test]
    fn alignbit_by_a_constant_is_two_shifts() {
        let mut g = cs();
        g.alignbit(&[
            Operand::new(Kind::Vgpr { r: 0, n: 1 }),
            Operand::new(Kind::Vgpr { r: 1, n: 1 }),
            Operand::new(Kind::Vgpr { r: 2, n: 1 }),
            Operand::new(Kind::Imm(8)),
        ])
        .expect("alignbit");
        let body = g.body.join("\n");
        assert!(body.contains("OpShiftRightLogical %uint") && body.contains("OpShiftLeftLogical %uint"), "{body}");
    }

    #[test]
    fn bitcmp_of_a_lane_mask_gathers_the_wave() {
        let mut g = cs();
        g.cur_masks.insert(MaskReg::Sgpr(4), MaskKind::Mask);
        g.bitcmp(
            "s_bitcmp1_b32",
            &[Operand::new(Kind::Sgpr { r: 4, n: 1 }), Operand::new(Kind::Imm(3))],
        )
        .expect("bitcmp");
        let body = g.body.join("\n");
        assert!(body.contains("OpGroupNonUniformBitwiseOr"), "{body}");
        assert!(body.contains("OpStore %scc"), "{body}");
    }

    fn swizzle_body(m: &str) -> Result<String, Unsupported> {
        let mut g = cs();
        let a = [Operand::new(Kind::Vgpr { r: 0, n: 1 }), Operand::new(Kind::Vgpr { r: 1, n: 1 })];
        g.ds_swizzle(&a, &[m.to_string()])?;
        Ok(g.body.join("
"))
    }

    /// The named forms and the raw offsets they encode give the same code.
    #[test]
    fn swizzle_named_and_raw_offsets_agree() {
        // "pippi": and = 0x1F (bits 4..0 all p or i), xor = bits 3 and 0 (the i's), or = 0.
        let named = swizzle_body("offset:swizzle(BITMASK_PERM,\"pippi\")").unwrap();
        let raw = swizzle_body(&format!("offset:{}", 0x1F | (9 << 10))).unwrap();
        assert_eq!(named, raw);
        let named = swizzle_body("offset:swizzle(QUAD_PERM,1,2,3,0)").unwrap();
        let raw = swizzle_body(&format!("offset:{}", 0x8000 | 1 | (2 << 2) | (3 << 4))).unwrap();
        assert_eq!(named, raw);
        assert!(named.contains("OpGroupNonUniformShuffle"), "{named}");
        assert!(named.contains("OpGroupNonUniformBallotBitExtract"), "{named}");
    }

    #[test]
    fn swizzle_refuses_what_it_cannot_read() {
        assert!(swizzle_body("offset:swizzle(ROTATE,1)").is_err());
        assert!(swizzle_body(&format!("offset:{}", 0xC000)).is_err());
        assert!(swizzle_body("offset:swizzle(BITMASK_PERM,\"pipx0\")").is_err());
        assert!(swizzle_body("offset:swizzle(BROADCAST,4)").is_err());
        assert!(swizzle_body("offset:swizzle(SWAP,16)").is_ok());
        assert!(swizzle_body("offset:swizzle(REVERSE,8)").is_ok());
        assert!(swizzle_body("offset:swizzle(BROADCAST,4,2)").is_ok());
    }
}
