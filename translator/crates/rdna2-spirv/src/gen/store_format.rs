//! Typed buffer stores: the format half of `Gen.buffer_store` (`buffer_store_format_*`, incl. d16, and
//! `tbuffer_store_format_*` with the instruction's own format), with `encode_format`, `encode_norm_bits`,
//! `ufloat_encode_bits`, `format_encode_call` (one module function for a run-time FORMAT, plus the element-size
//! function) and the f16 helpers they need (`mem_f16`, `u16_half`, `i16_half`; `f16_bits` is in `half.rs`).

use super::format::{format, FmtKind, FORMATS};
use super::{File, Gen, Unsupported};
use crate::ir::Operand;

impl Gen {
    /// f32 `f` -> f16 bits as the buffer unit narrows a float (`mem_f16`).
    pub(super) fn mem_f16(&mut self, f: &str) -> String {
        let h = self.f16_bits(f, true, false, None);
        let [x, mag, nan, top, one, keep, sg, nb, out] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{x} = OpBitcast %uint {f}"));
        let c = self.cu(0x7FFF_FFFF);
        self.emit(format!("{mag} = OpBitwiseAnd %uint {x} {c}"));
        let c = self.cu(0x7F80_0000);
        self.emit(format!("{nan} = OpUGreaterThan %bool {mag} {c}"));
        let (c13, c10) = (self.cu(13), self.cu(10));
        self.emit(format!("{top} = OpBitFieldUExtract %uint {x} {c13} {c10}"));
        let c0 = self.cu(0);
        self.emit(format!("{one} = OpIEqual %bool {top} {c0}"));
        let c1 = self.cu(1);
        self.emit(format!("{keep} = OpSelect %uint {one} {c1} {top}"));
        let c = self.cu(16);
        self.emit(format!("{sg} = OpShiftRightLogical %uint {x} {c}"));
        let sgm = self.tmp();
        let c = self.cu(0x8000);
        self.emit(format!("{sgm} = OpBitwiseAnd %uint {sg} {c}"));
        let kn = self.tmp();
        let c = self.cu(0x7C00);
        self.emit(format!("{kn} = OpBitwiseOr %uint {keep} {c}"));
        self.emit(format!("{nb} = OpBitwiseOr %uint {sgm} {kn}"));
        self.emit(format!("{out} = OpSelect %uint {nan} {nb} {h}"));
        out
    }

    /// The zero-extended 16-bit half of `u` (`u16_half`).
    pub(super) fn u16_half(&mut self, u: &str, hi: bool) -> String {
        let h = self.tmp();
        if hi {
            let c = self.cu(16);
            self.emit(format!("{h} = OpShiftRightLogical %uint {u} {c}"));
        } else {
            let c = self.cu(0xFFFF);
            self.emit(format!("{h} = OpBitwiseAnd %uint {u} {c}"));
        }
        h
    }

    /// The sign-extended 16-bit half of `u` as `%int` (`i16_half`).
    pub(super) fn i16_half(&mut self, u: &str, hi: bool) -> String {
        let h = self.tmp();
        let i = self.as_int(u);
        if hi {
            let c = self.cu(16);
            self.emit(format!("{h} = OpShiftRightArithmetic %int {i} {c}"));
        } else {
            let (c0, c16) = (self.cu(0), self.cu(16));
            self.emit(format!("{h} = OpBitFieldSExtract %int {i} {c0} {c16}"));
        }
        h
    }

    /// Single-rounded UNORM/SNORM channel bits of f32 bits `u` (`encode_norm_bits`).
    fn encode_norm_bits(&mut self, u: &str, w: u32, signed: bool) -> String {
        let scale: u32 = if signed {
            (1 << (w - 1)) - 1
        } else {
            ((1u64 << w) - 1) as u32
        };
        let [sign, neg, a] = std::array::from_fn(|_| self.tmp());
        let c = self.cu(31);
        self.emit(format!("{sign} = OpShiftRightLogical %uint {u} {c}"));
        let c = self.cu(0);
        self.emit(format!("{neg} = OpINotEqual %bool {sign} {c}"));
        let c = self.cu(0x7FFF_FFFF);
        self.emit(format!("{a} = OpBitwiseAnd %uint {u} {c}"));
        let [small, ge1, exp_, ec, ec2, shift, sh64, sh1, sh1_64] = std::array::from_fn(|_| self.tmp());
        let c = self.cu(0x3700_0000);
        self.emit(format!("{small} = OpULessThan %bool {a} {c}"));
        let c = self.cu(0x3F80_0000);
        self.emit(format!("{ge1} = OpUGreaterThanEqual %bool {a} {c}"));
        let c = self.cu(23);
        self.emit(format!("{exp_} = OpShiftRightLogical %uint {a} {c}"));
        let c = self.cu(110);
        self.emit(format!("{ec} = OpExtInst %uint %glsl UMax {exp_} {c}"));
        let c = self.cu(126);
        self.emit(format!("{ec2} = OpExtInst %uint %glsl UMin {ec} {c}"));
        let c = self.cu(150);
        self.emit(format!("{shift} = OpISub %uint {c} {ec2}"));
        self.emit(format!("{sh64} = OpUConvert %ulong {shift}"));
        let c = self.cu(1);
        self.emit(format!("{sh1} = OpISub %uint {shift} {c}"));
        self.emit(format!("{sh1_64} = OpUConvert %ulong {sh1}"));
        let [mant, m, m64, p, half, ps, q64, q, mag1, mag] = std::array::from_fn(|_| self.tmp());
        let c = self.cu(0x7F_FFFF);
        self.emit(format!("{mant} = OpBitwiseAnd %uint {a} {c}"));
        let c = self.cu(0x80_0000);
        self.emit(format!("{m} = OpBitwiseOr %uint {mant} {c}"));
        self.emit(format!("{m64} = OpUConvert %ulong {m}"));
        let c = self.cl(u64::from(scale));
        self.emit(format!("{p} = OpIMul %ulong {m64} {c}"));
        let c = self.cl(1);
        self.emit(format!("{half} = OpShiftLeftLogical %ulong {c} {sh1_64}"));
        self.emit(format!("{ps} = OpIAdd %ulong {p} {half}"));
        self.emit(format!("{q64} = OpShiftRightLogical %ulong {ps} {sh64}"));
        self.emit(format!("{q} = OpUConvert %uint {q64}"));
        let c = self.cu(0);
        self.emit(format!("{mag1} = OpSelect %uint {small} {c} {q}"));
        let c = self.cu(scale);
        self.emit(format!("{mag} = OpSelect %uint {ge1} {c} {mag1}"));
        let res = self.tmp();
        if signed {
            let nmag = self.tmp();
            let c = self.cu(0);
            self.emit(format!("{nmag} = OpISub %uint {c} {mag}"));
            self.emit(format!("{res} = OpSelect %uint {neg} {nmag} {mag}"));
        } else {
            let c = self.cu(0);
            self.emit(format!("{res} = OpSelect %uint {neg} {c} {mag}"));
        }
        res
    }

    /// The w-bit unsigned float of f32 bits `x`, toward zero (`ufloat_encode_bits`).
    fn ufloat_encode_bits(&mut self, x: &str, w: u32) -> String {
        let mb = w - 5;
        let [a, ex, sg, sig, hid, sh0, _sh, shc, dn, nr0, nr, nm, nm1, nz, nmant, nanb, isnan, isinf, big, norm, r0, r1, r2, neg, ng, r3, snan] =
            std::array::from_fn(|_| self.tmp());
        let c = self.cu(0x7FFF_FFFF);
        self.emit(format!("{a} = OpBitwiseAnd %uint {x} {c}"));
        let c = self.cu(31);
        self.emit(format!("{sg} = OpShiftRightLogical %uint {x} {c}"));
        let c = self.cu(23);
        self.emit(format!("{ex} = OpShiftRightLogical %uint {a} {c}"));
        let c = self.cu(0x7F_FFFF);
        self.emit(format!("{hid} = OpBitwiseAnd %uint {a} {c}"));
        let c = self.cu(0x80_0000);
        self.emit(format!("{sig} = OpBitwiseOr %uint {hid} {c}"));
        let c = self.cu(136 - mb);
        self.emit(format!("{sh0} = OpISub %uint {c} {ex}"));
        let c = self.cu(31);
        self.emit(format!("{shc} = OpExtInst %uint %glsl UMin {sh0} {c}"));
        self.emit(format!("{dn} = OpShiftRightLogical %uint {sig} {shc}"));
        let c = self.cu(112 << 23);
        self.emit(format!("{nr0} = OpISub %uint {a} {c}"));
        let c = self.cu(23 - mb);
        self.emit(format!("{nr} = OpShiftRightLogical %uint {nr0} {c}"));
        let c = self.cu(23 - mb);
        self.emit(format!("{nm} = OpShiftRightLogical %uint {a} {c}"));
        let c = self.cu((1 << mb) - 1);
        self.emit(format!("{nm1} = OpBitwiseAnd %uint {nm} {c}"));
        let c = self.cu(0);
        self.emit(format!("{nz} = OpIEqual %bool {nm1} {c}"));
        let c = self.cu(1);
        self.emit(format!("{nmant} = OpSelect %uint {nz} {c} {nm1}"));
        let c = self.cu(31 << mb);
        self.emit(format!("{nanb} = OpBitwiseOr %uint {nmant} {c}"));
        let c = self.cu(0x7F80_0000);
        self.emit(format!("{isnan} = OpUGreaterThan %bool {a} {c}"));
        let c = self.cu(0x7F80_0000);
        self.emit(format!("{isinf} = OpIEqual %bool {a} {c}"));
        let c = self.cu(0x4780_0000);
        self.emit(format!("{big} = OpUGreaterThanEqual %bool {a} {c}"));
        let c = self.cu(0x3880_0000);
        self.emit(format!("{norm} = OpUGreaterThanEqual %bool {a} {c}"));
        self.emit(format!("{r0} = OpSelect %uint {norm} {nr} {dn}"));
        let c = self.cu((30 << mb) | ((1 << mb) - 1));
        self.emit(format!("{r1} = OpSelect %uint {big} {c} {r0}"));
        let c = self.cu(31 << mb);
        self.emit(format!("{r2} = OpSelect %uint {isinf} {c} {r1}"));
        self.emit(format!("{r3} = OpSelect %uint {isnan} {nanb} {r2}"));
        let c = self.cu(0);
        self.emit(format!("{neg} = OpINotEqual %bool {sg} {c}"));
        self.emit(format!("{snan} = OpLogicalNot %bool {isnan}"));
        self.emit(format!("{ng} = OpLogicalAnd %bool {neg} {snan}"));
        let res = self.tmp();
        let c = self.cu(0);
        self.emit(format!("{res} = OpSelect %uint {ng} {c} {r3}"));
        res
    }

    /// One element of format `code` -> whole dwords (`encode_format`).
    fn encode_format(
        &mut self,
        fcomps: &[String],
        icomps: &[String],
        code: u32,
    ) -> Result<Vec<String>, Unsupported> {
        let Some((size, kind, widths)) = format(code) else {
            return Err(Unsupported(format!("format {code} (not in FORMATS)")));
        };
        match kind {
            FmtKind::F32 => return Ok(fcomps[..widths.len()].to_vec()),
            FmtKind::U32 | FmtKind::I32 => return Ok(icomps[..widths.len()].to_vec()),
            _ => {}
        }
        let z = self.cu(0);
        let mut words = vec![z; ((size + 3) / 4).max(1) as usize];
        let mut bit = 0u32;
        for (c, &w) in widths.iter().enumerate() {
            let field = match kind {
                FmtKind::F16 => {
                    let f = self.tof(&fcomps[c]);
                    self.mem_f16(&f)
                }
                FmtKind::Unorm | FmtKind::Uscaled => self.encode_norm_bits(&fcomps[c], w, false),
                FmtKind::Snorm | FmtKind::Sscaled => self.encode_norm_bits(&fcomps[c], w, true),
                FmtKind::Sint => {
                    let (clamped, field) = (self.tmp(), self.tmp());
                    let clo = self.cu(((-(1i64 << (w - 1))) as u64 & 0xFFFF_FFFF) as u32);
                    let lo = self.as_int(&clo);
                    let chi = self.cu((1u32 << (w - 1)) - 1);
                    let hi = self.as_int(&chi);
                    let x = self.as_int(&icomps[c]);
                    self.emit(format!("{clamped} = OpExtInst %int %glsl SClamp {x} {lo} {hi}"));
                    self.emit(format!("{field} = OpBitcast %uint {clamped}"));
                    field
                }
                FmtKind::Ufloat => self.ufloat_encode_bits(&fcomps[c], w),
                _ => {
                    let field = self.tmp();
                    let cm = self.cu(((1u64 << w) - 1) as u32);
                    self.emit(format!("{field} = OpExtInst %uint %glsl UMin {} {cm}", icomps[c]));
                    field
                }
            };
            let wi = (bit / 32) as usize;
            let ins = self.tmp();
            let (cb, cw) = (self.cu(bit % 32), self.cu(w));
            self.emit(format!(
                "{ins} = OpBitFieldInsert %uint {} {field} {cb} {cw}",
                words[wi]
            ));
            words[wi] = ins;
            bit += w;
        }
        Ok(words)
    }

    /// The 4 words a typed store writes per the run-time FORMAT and the element size (`format_encode_call`).
    #[allow(clippy::too_many_arguments)]
    fn format_encode_call(
        &mut self,
        fmt: &str,
        fc: &[String],
        normalized: &[String],
        unorm_view: &[String],
        ic: &[String],
        signed_ic: &[String],
        two: &[String],
    ) -> Result<(Vec<String>, String), Unsupported> {
        if self.fmt_enc_fn.is_none() {
            let mut names = vec!["%fe_fmt".to_string()];
            for g in ['f', 'n', 'v', 'i', 's'] {
                names.extend((0..4).map(|i| format!("%fe_{g}{i}")));
            }
            names.extend((0..8).map(|i| format!("%fe_t{i}")));
            let params = names[1..21].to_vec();
            let tw = names[21..29].to_vec();
            let lists: Vec<Vec<String>> = (0..5).map(|g| params[4 * g..4 * g + 4].to_vec()).collect();
            let mut err = None;
            let lines = self.with_body(|g| {
                // One OpSwitch on the code (each case returns; the default and the merge return zero): the format's
                // own encode runs after one dispatch instead of a compare per earlier format.
                let labels: Vec<String> = FORMATS.iter().map(|f| format!("%fe_case{}", f.0)).collect();
                let cases: Vec<String> =
                    FORMATS.iter().zip(&labels).map(|(f, l)| format!("{} {l}", f.0)).collect();
                g.emit("OpSelectionMerge %fe_merge None");
                g.emit(format!("OpSwitch {} %fe_merge {}", names[0], cases.join(" ")));
                for (&(code, _size, kind, widths), ld) in FORMATS.iter().zip(&labels) {
                    g.emit(format!("{ld} = OpLabel"));
                    let normish = matches!(
                        kind,
                        FmtKind::Unorm | FmtKind::Snorm | FmtKind::Uscaled | FmtKind::Sscaled
                    );
                    let mut source = if normish { &lists[1] } else { &lists[0] };
                    if code == 50 || code == 56 {
                        source = &lists[2];
                    }
                    let signedish = matches!(kind, FmtKind::I32 | FmtKind::Sint);
                    let mut integer_source = if signedish { &lists[4] } else { &lists[3] };
                    let two_f: Vec<String>;
                    let two_i: Vec<String>;
                    if widths.len() == 2 {
                        two_f = if normish { tw[0..2].to_vec() } else { tw[2..4].to_vec() };
                        two_i = if signedish { tw[6..8].to_vec() } else { tw[4..6].to_vec() };
                        source = &two_f;
                        integer_source = &two_i;
                    }
                    let z = g.cu(0);
                    let mut fs: Vec<String> = source[..widths.len()].to_vec();
                    fs.extend(std::iter::repeat_n(z.clone(), 4));
                    let mut is: Vec<String> = integer_source[..widths.len()].to_vec();
                    is.extend(std::iter::repeat_n(z.clone(), 4));
                    let mut words = match g.encode_format(&fs, &is, code) {
                        Ok(w) => w,
                        Err(e) => {
                            err = Some(e);
                            return;
                        }
                    };
                    words.extend(std::iter::repeat_n(z, 4));
                    words.truncate(4);
                    let res = g.tmp();
                    g.emit(format!(
                        "{res} = OpCompositeConstruct %v4uint_fmt {}",
                        words.join(" ")
                    ));
                    g.emit(format!("OpReturnValue {res}"));
                }
                g.emit("%fe_merge = OpLabel");
                let zero = g.tmp();
                let z = g.cu(0);
                g.emit(format!(
                    "{zero} = OpCompositeConstruct %v4uint_fmt {z} {z} {z} {z}"
                ));
                g.emit(format!("OpReturnValue {zero}"));
            });
            if let Some(e) = err {
                return Err(e);
            }
            let mut f =
                vec!["%fmt_encode_fn = OpFunction %v4uint_fmt None %fn_fmt_encode".to_string()];
            f.extend(
                names
                    .iter()
                    .map(|q| format!("{q} = OpFunctionParameter %uint")),
            );
            f.push("%fe_entry = OpLabel".into());
            f.extend(lines);
            f.push("OpFunctionEnd".into());
            self.fmt_enc_fn = Some(f);
        }
        let r = self.tmp();
        let mut args = vec![fmt.to_string()];
        for l in [fc, normalized, unorm_view, ic, signed_ic, two] {
            args.extend(l.iter().cloned());
        }
        self.emit(format!(
            "{r} = OpFunctionCall %v4uint_fmt %fmt_encode_fn {}",
            args.join(" ")
        ));
        // The element size: the FORMAT code's entry of `%fmt_size_tab` (the same sizes, 0 outside FORMATS; `fmt`
        // is the 7-bit V# field).
        let size = self.fmt_size_of(fmt);
        let words = (0..4)
            .map(|c| {
                let x = self.tmp();
                self.emit(format!("{x} = OpCompositeExtract %uint {r} {c}"));
                x
            })
            .collect();
        Ok((words, size))
    }

    /// Merges a 1- or 2-byte element into its dword with atomics (the small-element tail of `buffer_store`).
    /// `mask` is the literal mask, or `None` for the run-time `size == 1 ? 0xFF : 0xFFFF`.
    fn store_small_element(&mut self, addr: &str, size: &str, word0: &str, mask: Option<u32>) {
        let n = if mask.is_some() { 11 } else { 12 };
        let ids: Vec<String> = (0..n).map(|_| self.tmp()).collect();
        let (al, sh, sh8, ap, mk, mks, inv, val, vs, t1, t2) = (
            &ids[0], &ids[1], &ids[2], &ids[3], &ids[4], &ids[5], &ids[6], &ids[7], &ids[8], &ids[9],
            &ids[10],
        );
        self.emit(format!("{sh} = OpUConvert %uint {addr}"));
        let (lo3, lo64) = (self.tmp(), self.tmp());
        let c3 = self.cu(3);
        self.emit(format!("{lo3} = OpBitwiseAnd %uint {sh} {c3}"));
        self.emit(format!("{lo64} = OpUConvert %ulong {lo3}"));
        self.emit(format!("{al} = OpISub %ulong {addr} {lo64}"));
        let c3 = self.cu(3);
        self.emit(format!("{sh8} = OpShiftLeftLogical %uint {sh} {c3}"));
        let sh24 = self.tmp();
        let c24 = self.cu(24);
        self.emit(format!("{sh24} = OpBitwiseAnd %uint {sh8} {c24}"));
        let dword_arr = self.tmp();
        let host = self.host_addr_w(al);
        self.emit(format!("{dword_arr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));
        let c0 = self.cu(0);
        self.emit(format!("{ap} = OpAccessChain %_ptr_PSB_uint {dword_arr} {c0}"));
        match mask {
            Some(m) => {
                let c = self.cu(m);
                self.emit(format!("{mk} = OpCopyObject %uint {c}"));
            }
            None => {
                let one = &ids[11];
                let c1 = self.cu(1);
                self.emit(format!("{one} = OpIEqual %bool {size} {c1}"));
                let (cff, cffff) = (self.cu(0xFF), self.cu(0xFFFF));
                self.emit(format!("{mk} = OpSelect %uint {one} {cff} {cffff}"));
            }
        }
        self.emit(format!("{mks} = OpShiftLeftLogical %uint {mk} {sh24}"));
        self.emit(format!("{inv} = OpNot %uint {mks}"));
        self.emit(format!("{val} = OpBitwiseAnd %uint {word0} {mk}"));
        self.emit(format!("{vs} = OpShiftLeftLogical %uint {val} {sh24}"));
        let (c1, c0) = (self.cu(1), self.cu(0));
        self.emit(format!("{t1} = OpAtomicAnd %uint {ap} {c1} {c0} {inv}"));
        let (c1, c0) = (self.cu(1), self.cu(0));
        self.emit(format!("{t2} = OpAtomicOr %uint {ap} {c1} {c0} {vs}"));
    }

    /// `buffer_store_format_*` (`fixed` = None, the V# FORMAT at run time) and `tbuffer_store_format_*` (the
    /// instruction's format): the typed half of `buffer_store`.
    pub(super) fn buffer_store_format(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
        fixed: Option<u32>,
    ) -> Result<(), Unsupported> {
        if mods.iter().any(|m| m == "lds" || m == "tfe" || m == "d16") {
            return Err(Unsupported(format!("{op} form")));
        }
        let d16 = op.contains("_d16_");
        let Some(vr) = a[0].reg().filter(|_| matches!(a[0].kind, crate::ir::Kind::Vgpr { .. }))
        else {
            return Err(Unsupported(format!("rust: {op} data")));
        };
        let acc = self.buffer_address_fmt(a, mods, fixed)?;
        let (addr, d3, mut in_b, step) = (acc.addr.clone(), acc.d3.clone(), acc.in_b.clone(), acc.step.clone());
        let n = op.rsplit('_').next().map_or(1, str::len);
        let mut regs = Vec::new();
        let (comps, icomps): (Vec<String>, Vec<String>) = if d16 {
            regs = (0..n.div_ceil(2) as u32).map(|i| self.load_reg(File::Vgpr, vr + i)).collect();
            let (mut comps, mut icomps) = (Vec::new(), Vec::new());
            for i in 0..n {
                let r = regs[i / 2].clone();
                let iv = self.u16_half(&r, i % 2 == 1);
                let (v2, f) = (self.tmp(), self.tmp());
                self.emit(format!(
                    "{v2} = OpExtInst %v2float %glsl UnpackHalf2x16 {iv}"
                ));
                self.emit(format!("{f} = OpCompositeExtract %float {v2} 0"));
                comps.push(self.tou(&f));
                icomps.push(iv);
            }
            (comps, icomps)
        } else {
            let c: Vec<String> = (0..n as u32).map(|i| self.load_reg(File::Vgpr, vr + i)).collect();
            (c.clone(), c)
        };
        let fmt = if fixed.is_some() {
            None
        } else {
            let fmt = self.tmp();
            let (c12, c7) = (self.cu(12), self.cu(7));
            self.emit(format!("{fmt} = OpBitFieldUExtract %uint {d3} {c12} {c7}"));
            Some(fmt)
        };
        let mut fl: Vec<String> = comps.iter().map(|c| self.tof(c)).collect();
        while fl.len() < 4 {
            fl.push("%f0".into());
        }
        if fixed.is_some() {
            let [vf, valid, ok] = std::array::from_fn(|_| self.tmp());
            let (c12, c7) = (self.cu(12), self.cu(7));
            self.emit(format!("{vf} = OpBitFieldUExtract %uint {d3} {c12} {c7}"));
            let c0 = self.cu(0);
            self.emit(format!("{valid} = OpINotEqual %bool {vf} {c0}"));
            self.emit(format!("{ok} = OpLogicalAnd %bool {in_b} {valid}"));
            in_b = ok;
        }
        let act = self.tmp();
        let ab = self.active_b();
        self.emit(format!("{act} = OpLogicalAnd %bool {ab} {in_b}"));
        let (lbl_do, lbl_end) = (format!("{}_do", self.tmp()), format!("{}_end", self.tmp()));
        self.emit(format!("OpSelectionMerge {lbl_end} None"));
        self.emit(format!("OpBranchConditional {act} {lbl_do} {lbl_end}"));
        self.emit(format!("{lbl_do} = OpLabel"));
        let ptr = self.tmp();
        let host = self.host_addr_w(&addr);
        self.emit(format!("{ptr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));
        let pad = |g: &mut Self, xs: &[String]| -> Vec<String> {
            let mut v = xs.to_vec();
            while v.len() < 4 {
                v.push(g.cu(0));
            }
            v
        };
        let fc = pad(self, &comps);
        let ic = pad(self, &icomps);
        let mut normalized = Vec::new();
        for (component, float_value) in comps.iter().zip(&fl) {
            let (nan, value) = (self.tmp(), self.tmp());
            self.emit(format!("{nan} = OpIsNan %bool {float_value}"));
            let c0 = self.cu(0);
            self.emit(format!("{value} = OpSelect %uint {nan} {c0} {component}"));
            normalized.push(value);
        }
        let unorm_rgba = pad(self, &normalized);
        let [selectors, bgra, red, blue] = std::array::from_fn(|_| self.tmp());
        let c = self.cu(0xfff);
        self.emit(format!("{selectors} = OpBitwiseAnd %uint {d3} {c}"));
        let c = self.cu(0xf2e);
        self.emit(format!("{bgra} = OpIEqual %bool {selectors} {c}"));
        self.emit(format!(
            "{red} = OpSelect %uint {bgra} {} {}",
            unorm_rgba[2], unorm_rgba[0]
        ));
        self.emit(format!(
            "{blue} = OpSelect %uint {bgra} {} {}",
            unorm_rgba[0], unorm_rgba[2]
        ));
        let unorm_view = vec![red, unorm_rgba[1].clone(), blue, unorm_rgba[3].clone()];
        let mut signed_ic = ic.clone();
        if d16 {
            let mut s = Vec::new();
            for i in 0..n {
                let h = self.i16_half(&regs[i / 2], i % 2 == 1);
                s.push(self.int_bits(&h));
            }
            signed_ic = pad(self, &s);
        }
        let mut two = Vec::new();
        if fixed.is_none() {
            let [sx, sy, sz] = std::array::from_fn(|_| self.tmp());
            for (id, off) in [(&sx, 0), (&sy, 3), (&sz, 6)] {
                let (co, c3) = (self.cu(off), self.cu(3));
                self.emit(format!("{id} = OpBitFieldUExtract %uint {d3} {co} {c3}"));
            }
            let [sy_reg, sz_reg, sz_const, use_y] = std::array::from_fn(|_| self.tmp());
            let c4 = self.cu(4);
            self.emit(format!("{sy_reg} = OpUGreaterThanEqual %bool {sy} {c4}"));
            let c4 = self.cu(4);
            self.emit(format!("{sz_reg} = OpUGreaterThanEqual %bool {sz} {c4}"));
            self.emit(format!("{sz_const} = OpLogicalNot %bool {sz_reg}"));
            self.emit(format!("{use_y} = OpLogicalAnd %bool {sy_reg} {sz_const}"));
            let [sx_ne4, yz_reg, rev2] = std::array::from_fn(|_| self.tmp());
            let c4 = self.cu(4);
            self.emit(format!("{sx_ne4} = OpINotEqual %bool {sx} {c4}"));
            self.emit(format!("{yz_reg} = OpLogicalOr %bool {sy_reg} {sz_reg}"));
            self.emit(format!("{rev2} = OpLogicalAnd %bool {sx_ne4} {yz_reg}"));
            let swiz2 = |g: &mut Self, arr: &[String]| -> Vec<String> {
                let [sec, c0, c1] = std::array::from_fn(|_| g.tmp());
                g.emit(format!("{sec} = OpSelect %uint {use_y} {} {}", arr[1], arr[3]));
                g.emit(format!("{c0} = OpSelect %uint {rev2} {sec} {}", arr[0]));
                g.emit(format!("{c1} = OpSelect %uint {rev2} {} {sec}", arr[0]));
                vec![c0, c1]
            };
            let norm2 = swiz2(self, &unorm_rgba);
            let fc2 = swiz2(self, &fc);
            let ic2 = swiz2(self, &ic);
            let signed_ic2 = if d16 { swiz2(self, &signed_ic) } else { ic2.clone() };
            two = [norm2, fc2, ic2, signed_ic2].concat();
        }
        if let Some(code) = fixed {
            let (size, kind, widths) = format(code).expect("an MTBUF format in FORMATS");
            let ncomp = widths.len().min(n);
            let normish = matches!(
                kind,
                FmtKind::Unorm | FmtKind::Snorm | FmtKind::Uscaled | FmtKind::Sscaled
            );
            let source = if normish { &normalized } else { &fc };
            let z = self.cu(0);
            let mut fcs: Vec<String> = source[..ncomp].to_vec();
            fcs.extend(std::iter::repeat_n(z.clone(), widths.len() - ncomp));
            if code == 50 || code == 56 {
                fcs = unorm_view.clone();
            }
            let integer_source = if matches!(kind, FmtKind::I32 | FmtKind::Sint) {
                &signed_ic
            } else {
                &ic
            };
            let mut ics: Vec<String> = integer_source[..ncomp].to_vec();
            ics.extend(std::iter::repeat_n(z.clone(), widths.len() - ncomp));
            fcs.extend(std::iter::repeat_n(z.clone(), 4));
            ics.extend(std::iter::repeat_n(z, 4));
            let words = self.encode_format(&fcs, &ics, code)?;
            if size >= 4 {
                for (k, w) in words.iter().take((size / 4) as usize).enumerate() {
                    let ck = self.cu(k as u32);
                    let pp = self.buf_dword_ptr(&ptr, &host, step.as_deref(), &ck, k == 0, false);
                    self.emit(format!("OpStore {pp} {w} Aligned 4"));
                }
            } else {
                let mask = ((1u64 << (8 * size)) - 1) as u32;
                self.store_small_element(&addr, "", &words[0], Some(mask));
            }
        } else {
            let fmt = fmt.expect("run-time format");
            let p4 = |g: &mut Self, xs: &[String]| -> Vec<String> {
                let mut v = xs.to_vec();
                v.extend((0..4).map(|_| g.cu(0)));
                v.truncate(4);
                v
            };
            let (a1, a2, a3, a4, a5) = (
                p4(self, &fc),
                p4(self, &normalized),
                p4(self, &unorm_view),
                p4(self, &ic),
                p4(self, &signed_ic),
            );
            let (words, size) = self.format_encode_call(&fmt, &a1, &a2, &a3, &a4, &a5, &two)?;
            for (k, w) in words.iter().enumerate() {
                let big = self.tmp();
                let (lk, le) = (format!("{}_s", self.tmp()), format!("{}_se", self.tmp()));
                let c = self.cu(4 * (k as u32 + 1));
                self.emit(format!("{big} = OpUGreaterThanEqual %bool {size} {c}"));
                self.emit(format!("OpSelectionMerge {le} None"));
                self.emit(format!("OpBranchConditional {big} {lk} {le}"));
                self.emit(format!("{lk} = OpLabel"));
                let ck = self.cu(k as u32);
                let pp = self.buf_dword_ptr(&ptr, &host, step.as_deref(), &ck, k == 0, false);
                self.emit(format!("OpStore {pp} {w} Aligned 4"));
                self.emit(format!("OpBranch {le}"));
                self.emit(format!("{le} = OpLabel"));
            }
            let small = self.tmp();
            let (ld, le) = (format!("{}_s", self.tmp()), format!("{}_se", self.tmp()));
            let sm1 = self.tmp();
            let c1 = self.cu(1);
            self.emit(format!("{sm1} = OpISub %uint {size} {c1}"));
            let c2 = self.cu(2);
            self.emit(format!("{small} = OpULessThan %bool {sm1} {c2}"));
            self.emit(format!("OpSelectionMerge {le} None"));
            self.emit(format!("OpBranchConditional {small} {ld} {le}"));
            self.emit(format!("{ld} = OpLabel"));
            self.store_small_element(&addr, &size, &words[0], None);
            self.emit(format!("OpBranch {le}"));
            self.emit(format!("{le} = OpLabel"));
        }
        self.emit(format!("OpBranch {lbl_end}"));
        self.emit(format!("{lbl_end} = OpLabel"));
        Ok(())
    }
}
