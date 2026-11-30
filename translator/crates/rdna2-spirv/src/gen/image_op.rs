//! MIMG reads: ports of `Gen.image_op` (image_load, every image_sample form Python handles, image_gather4_lz/_l and
//! their `_o` forms, d16 results), `image_read_typed` (with d16 and the coherent storage view), `image_load_coherent`,
//! the gather emulation helpers (`gather_addr_modes`, `gather_addr`, `gather_border_one`, `clamp_gather_lod`,
//! `store_gather_taps`) and the d16 helpers (`fmt_float_flags`, `saturate_int16`, `d16_norm_f16`, `write_lo16`,
//! `pack_f16_pair_int`).

use super::image::{mod_value, store_dim};
use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};

/// A read through one view: `(image, class 0 float / 1 uint / 2 sint, result type)` -> the 4-vector id.
pub(super) type ReadFn<'a> = dyn Fn(&mut Gen, &str, u32, &str) -> String + 'a;
/// The image of a class (`view` of `image_read_typed`).
pub(super) type ViewFn<'a> = dyn Fn(&mut Gen, u32) -> String + 'a;

/// The f32 values whose f16 is 1 ulp high through f32 (`D16_NORM_HALFWAY`).
const D16_NORM_HALFWAY: [u32; 2] = [0x3F7F_F000, 0x3F7F_B000];

/// An address mode: a literal S# field or a run-time uint id.
#[derive(Clone)]
enum Mode {
    Lit(u32),
    Id(String),
}

/// A border-colour channel value: literal or a run-time bool id.
#[derive(Clone)]
enum Border {
    Lit(bool),
    Id(String),
}

fn has(mods: &[String], m: &str) -> bool {
    mods.iter().any(|x| x == m)
}

impl Gen {
    /// (is UNORM/SNORM, is a 32-bit-channel float format) of a T# word 1 (`fmt_float_flags`).
    pub(super) fn fmt_float_flags(&mut self, word1: &str) -> (String, String) {
        let (n, f) = super::float_format_masks();
        self.cu(16);
        for w in n.iter().chain(f) {
            self.cu(*w);
        }
        let (fmt, word, bit) = (self.tmp(), self.tmp(), self.tmp());
        let (c20, c9) = (self.cu(20), self.cu(9));
        self.emit(format!("{fmt} = OpBitFieldUExtract %uint {word1} {c20} {c9}"));
        let c5 = self.cu(5);
        self.emit(format!("{word} = OpShiftRightLogical %uint {fmt} {c5}"));
        let c31 = self.cu(31);
        self.emit(format!("{bit} = OpBitwiseAnd %uint {fmt} {c31}"));
        let mut flags = Vec::new();
        for mask in ["%fmt_norm_mask", "%fmt_f32_mask"] {
            let [ptr, w, b, nz] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{ptr} = OpAccessChain %_ptr_Private_uint {mask} {word}"));
            self.emit(format!("{w} = OpLoad %uint {ptr}"));
            let c1 = self.cu(1);
            self.emit(format!("{b} = OpBitFieldUExtract %uint {w} {bit} {c1}"));
            let c0 = self.cu(0);
            self.emit(format!("{nz} = OpINotEqual %bool {b} {c0}"));
            flags.push(nz);
        }
        let f32f = flags.pop().expect("f32");
        (flags.pop().expect("norm"), f32f)
    }

    /// The saturated 16-bit integer in the low half of a uint (`saturate_int16`).
    pub(super) fn saturate_int16(&mut self, bits: &str, signed: bool) -> String {
        let half = self.tmp();
        if signed {
            let value = self.as_int(bits);
            let (clamped, raw) = (self.tmp(), self.tmp());
            let c = self.cu(0xFFFF_8000);
            let lo = self.as_int(&c);
            let c = self.cu(0x7FFF);
            let hi = self.as_int(&c);
            self.emit(format!("{clamped} = OpExtInst %int %glsl SClamp {value} {lo} {hi}"));
            self.emit(format!("{raw} = OpBitcast %uint {clamped}"));
            let c = self.cu(0xFFFF);
            self.emit(format!("{half} = OpBitwiseAnd %uint {raw} {c}"));
        } else {
            let c = self.cu(0xFFFF);
            self.emit(format!("{half} = OpExtInst %uint %glsl UMin {bits} {c}"));
        }
        half
    }

    /// The f16 bits of a d16 typed component from its decoded f32 bits (`d16_norm_f16`).
    pub(super) fn d16_norm_f16(&mut self, bits: &str, is_norm: &str, is_f32: Option<&str>) -> String {
        let f = self.tof(bits);
        let mut h = self.f16_bits(&f, false, false, None);
        if let Some(is_f32) = is_f32 {
            let (hz, sel) = (self.tmp(), self.tmp());
            let f = self.tof(bits);
            let m = self.mem_f16(&f);
            self.emit(format!("{hz} = OpCopyObject %uint {m}"));
            self.emit(format!("{sel} = OpSelect %uint {is_f32} {hz} {h}"));
            h = sel;
        }
        let [mag, a, b, hit, both, dn, out] = std::array::from_fn(|_| self.tmp());
        let c = self.cu(0x7FFF_FFFF);
        self.emit(format!("{mag} = OpBitwiseAnd %uint {bits} {c}"));
        let c = self.cu(D16_NORM_HALFWAY[0]);
        self.emit(format!("{a} = OpIEqual %bool {mag} {c}"));
        let c = self.cu(D16_NORM_HALFWAY[1]);
        self.emit(format!("{b} = OpIEqual %bool {mag} {c}"));
        self.emit(format!("{hit} = OpLogicalOr %bool {a} {b}"));
        self.emit(format!("{both} = OpLogicalAnd %bool {hit} {is_norm}"));
        let c = self.cu(1);
        self.emit(format!("{dn} = OpISub %uint {h} {c}"));
        self.emit(format!("{out} = OpSelect %uint {both} {dn} {h}"));
        out
    }

    /// A 16-bit result into the low half of VGPR `r`, keeping the high half (`write_lo16`).
    pub(super) fn write_lo16_vgpr(&mut self, r: u32, lo16: &str) -> Result<(), Unsupported> {
        let [old, keep, res] = std::array::from_fn(|_| self.tmp());
        let v = self.load_reg(File::Vgpr, r);
        self.emit(format!("{old} = OpCopyObject %uint {v}"));
        let c = self.cu(0xFFFF_0000);
        self.emit(format!("{keep} = OpBitwiseAnd %uint {old} {c}"));
        self.emit(format!("{res} = OpBitwiseOr %uint {keep} {lo16}"));
        self.dst(&Operand::vgpr(r), &res)
    }

    /// Two f32 values -> one u32 of two f16, nearest even (`pack_f16_pair_int`).
    fn pack_f16_pair_int(&mut self, f0: &str, f1: &str) -> String {
        let lo = self.f16_bits(f0, false, false, None);
        let hi = self.f16_bits(f1, false, false, None);
        let (hi_s, out) = (self.tmp(), self.tmp());
        let c = self.cu(16);
        self.emit(format!("{hi_s} = OpShiftLeftLogical %uint {hi} {c}"));
        self.emit(format!("{out} = OpBitwiseOr %uint {lo} {hi_s}"));
        out
    }

    /// Four gather taps, two per VGPR for d16 (`store_gather_taps`).
    fn store_gather_taps(&mut self, first: u32, taps: &[String], d16: bool) -> Result<(), Unsupported> {
        let words = if d16 {
            vec![
                self.pack_f16_pair_int(&taps[0], &taps[1]),
                self.pack_f16_pair_int(&taps[2], &taps[3]),
            ]
        } else {
            taps.iter().map(|t| self.tou(t)).collect()
        };
        for (i, w) in words.iter().enumerate() {
            self.dst(&Operand::vgpr(first + i as u32), w)?;
        }
        Ok(())
    }

    /// `image_load_typed`: a typed fetch at `lod`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn image_load_typed(
        &mut self,
        dim: &str,
        t1: &str,
        iv: &str,
        img: &str,
        idx: &str,
        dmask: u32,
        vdata: &Operand,
        lod: &str,
        d16: bool,
    ) -> Result<(), Unsupported> {
        let (iv, lod) = (iv.to_string(), lod.to_string());
        let fetch = move |g: &mut Gen, image: &str, _cls: u32, ty: &str| {
            let res = g.tmp();
            g.emit(format!("{res} = OpImageFetch {ty} {image} {iv} Lod {lod}"));
            res
        };
        self.image_read_typed(dim, t1, img, idx, dmask, vdata, d16, &fetch, None)
    }

    /// image_load with glc: a coherent read through the storage view (`image_load_coherent`).
    #[allow(clippy::too_many_arguments)]
    fn image_load_coherent(
        &mut self,
        dim: &str,
        t1: &str,
        iv: &str,
        idx: &str,
        dmask: u32,
        vdata: &Operand,
        d16: bool,
    ) -> Result<(), Unsupported> {
        let di = store_dim(dim).ok_or_else(|| Unsupported(format!("image dim {dim}")))?.0;
        self.uses_store_views.insert(di);
        self.reads_store_views = true;
        self.coherent_images = true;
        let idx_s = idx.to_string();
        let view = move |g: &mut Gen, cls: u32| {
            let (ip, im) = (g.tmp(), g.tmp());
            g.dynamic_storage_access(
                &ip,
                &format!("%_ptr_UC_stv{cls}_{di}"),
                &format!("%stv{cls}_{di}"),
                &idx_s,
            );
            g.emit(format!("{im} = OpLoad %stimg{cls}_{di} {ip}"));
            im
        };
        let iv = iv.to_string();
        let read = move |g: &mut Gen, image: &str, _cls: u32, ty: &str| {
            let res = g.tmp();
            g.emit(format!("{res} = OpImageRead {ty} {image} {iv}"));
            res
        };
        self.image_read_typed(dim, t1, "", idx, dmask, vdata, d16, &read, Some(&view))
    }

    /// Reads an image through the component type T# word 1 FORMAT selects (`image_read_typed`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn image_read_typed(
        &mut self,
        dim: &str,
        t1: &str,
        img: &str,
        idx: &str,
        dmask: u32,
        vdata: &Operand,
        d16: bool,
        read: &ReadFn,
        view: Option<&ViewFn>,
    ) -> Result<(), Unsupported> {
        let di = store_dim(dim).ok_or_else(|| Unsupported(format!("image dim {dim}")))?.0;
        let default_view;
        let storage = view.is_some();
        let view: &ViewFn = match view {
            Some(v) => v,
            None => {
                self.uses_int_fetch.insert(di);
                let (img, idx) = (img.to_string(), idx.to_string());
                default_view = move |g: &mut Gen, cls: u32| {
                    if cls == 0 {
                        return img.clone();
                    }
                    let (ip, im) = (g.tmp(), g.tmp());
                    g.dynamic_sampled_access(
                        &ip,
                        &format!("%_ptr_UC_itx{cls}_{di}"),
                        &format!("%itx{cls}_{di}"),
                        &idx,
                    );
                    g.emit(format!("{im} = OpLoad %itximg{cls}_{di} {ip}"));
                    im
                };
                &default_view
            }
        };
        let (is_u, is_s) = self.fmt_int_flags(t1);
        if d16 {
            self.uses_d16_image = true;
        }
        let (is_norm, is_f32) = if d16 {
            let (n, f) = self.fmt_float_flags(t1);
            (Some(n), Some(f))
        } else {
            (None, None)
        };
        let hit = self.tmp();
        let z = self.cu(0);
        self.emit(format!("{hit} = OpINotEqual %bool {idx} {z}"));
        let (use_u, use_s) = (self.tmp(), self.tmp());
        self.emit(format!("{use_u} = OpLogicalAnd %bool {is_u} {hit}"));
        self.emit(format!("{use_s} = OpLogicalAnd %bool {is_s} {hit}"));
        let label = |g: &mut Self, k: &str| format!("{}_{k}", g.tmp());
        let (l_s, l_rest, l_e2, l_u, l_f, l_e3) = (
            label(self, "s"),
            label(self, "rest"),
            label(self, "e2"),
            label(self, "u"),
            label(self, "f"),
            label(self, "e3"),
        );
        let Some(vbase) = vdata.reg() else {
            return Err(Unsupported("image destination".into()));
        };
        let write = |g: &mut Self, v4u: &str, cls: u32| -> Result<(), Unsupported> {
            let mut xs = Vec::new();
            for c in 0..4 {
                if dmask >> c & 1 != 0 {
                    let mut x = g.tmp();
                    g.emit(format!("{x} = OpCompositeExtract %uint {v4u} {c}"));
                    if d16 && cls != 0 {
                        x = g.saturate_int16(&x, cls == 2);
                    }
                    xs.push(x);
                }
            }
            if !d16 {
                for (k, x) in xs.iter().enumerate() {
                    g.dst(&Operand::vgpr(vbase + k as u32), x)?;
                }
                return Ok(());
            }
            let (norm, f32f) = (is_norm.as_deref().expect("d16"), is_f32.as_deref());
            let mut i = 0;
            while i < xs.len() {
                let dest = vbase + (i / 2) as u32;
                if i + 1 == xs.len() {
                    let lo = if cls == 0 {
                        g.d16_norm_f16(&xs[i], norm, f32f)
                    } else {
                        xs[i].clone()
                    };
                    g.write_lo16_vgpr(dest, &lo)?;
                    i += 2;
                    continue;
                }
                let (hi_s, w) = (g.tmp(), g.tmp());
                if cls == 0 {
                    let h1 = g.d16_norm_f16(&xs[i + 1], norm, f32f);
                    let c16 = g.cu(16);
                    g.emit(format!("{hi_s} = OpShiftLeftLogical %uint {h1} {c16}"));
                    let h0 = g.d16_norm_f16(&xs[i], norm, f32f);
                    g.emit(format!("{w} = OpBitwiseOr %uint {h0} {hi_s}"));
                } else {
                    let c16 = g.cu(16);
                    g.emit(format!("{hi_s} = OpShiftLeftLogical %uint {} {c16}", xs[i + 1]));
                    g.emit(format!("{w} = OpBitwiseOr %uint {} {hi_s}", xs[i]));
                }
                g.dst(&Operand::vgpr(dest), &w)?;
                i += 2;
            }
            Ok(())
        };
        self.emit(format!("OpSelectionMerge {l_e2} None"));
        self.emit(format!("OpBranchConditional {use_s} {l_s} {l_rest}"));
        self.emit(format!("{l_s} = OpLabel"));
        for (cls, ty, after) in [(2, "%v4int_st", &l_e2), (1, "%v4uint_st", &l_e3)] {
            if cls == 1 {
                self.emit(format!("{l_rest} = OpLabel"));
                self.emit(format!("OpSelectionMerge {l_e3} None"));
                self.emit(format!("OpBranchConditional {use_u} {l_u} {l_f}"));
                self.emit(format!("{l_u} = OpLabel"));
            }
            let im = view(self, cls);
            let b = self.tmp();
            let r = read(self, &im, cls, ty);
            self.emit(format!("{b} = OpBitcast %v4uint_st {r}"));
            write(self, &b, cls)?;
            self.emit(format!("OpBranch {after}"));
        }
        self.emit(format!("{l_f} = OpLabel"));
        // PL6 (Q3) RC_E5_STORAGE=1: a storage read of a 5_9_9_9 T# loads the R32_UINT word and unpacks it
        // (`gen::e5`); sampled reads keep the float view.
        let e5 = if storage && super::e5::enabled() {
            let is_e5 = self.fmt_is_e5(t1);
            let (l_e, l_n, l_e4) = (label(self, "e5"), label(self, "n5"), label(self, "e4"));
            self.emit(format!("OpSelectionMerge {l_e4} None"));
            self.emit(format!("OpBranchConditional {is_e5} {l_e} {l_n}"));
            self.emit(format!("{l_e} = OpLabel"));
            let im = view(self, 1);
            let r = read(self, &im, 1, "%v4uint_st");
            let w = self.tmp();
            self.emit(format!("{w} = OpCompositeExtract %uint {r} 0"));
            let [cr, cg, cb] = self.e5_unpack(&w);
            let (v, b) = (self.tmp(), self.tmp());
            let one = self.fconst(1.0);
            self.emit(format!("{v} = OpCompositeConstruct %v4float {cr} {cg} {cb} {one}"));
            self.emit(format!("{b} = OpBitcast %v4uint_st {v}"));
            write(self, &b, 0)?;
            self.emit(format!("OpBranch {l_e4}"));
            self.emit(format!("{l_n} = OpLabel"));
            Some(l_e4)
        } else {
            None
        };
        let im = view(self, 0);
        let res = read(self, &im, 0, "%v4float");
        let b = self.tmp();
        self.emit(format!("{b} = OpBitcast %v4uint_st {res}"));
        write(self, &b, 0)?;
        if let Some(l_e4) = e5 {
            self.emit(format!("OpBranch {l_e4}"));
            self.emit(format!("{l_e4} = OpLabel"));
        }
        self.emit(format!("OpBranch {l_e3}"));
        self.emit(format!("{l_e3} = OpLabel"));
        self.emit(format!("OpBranch {l_e2}"));
        self.emit(format!("{l_e2} = OpLabel"));
        Ok(())
    }

    /// The (x, y) address modes of an S# for the gather emulation (`gather_addr_modes`).
    fn gather_addr_modes(&mut self, s_op: &Operand) -> Result<(Mode, Mode), Unsupported> {
        let Kind::Sgpr { r, n } = s_op.kind else {
            return Err(Unsupported("descriptor operand".into()));
        };
        if n < 4 {
            return Err(Unsupported("descriptor operand".into()));
        }
        if let Some(&lit) = self.sgpr_imm.get(&r) {
            if lit & 0x8000 != 0 {
                return Err(Unsupported("image_gather4_l with FORCE_UNNORMALIZED".into()));
            }
            let m = (lit & 7, lit >> 3 & 7);
            for mode in [m.0, m.1] {
                if mode == 4 || mode == 5 {
                    return Err(Unsupported(format!(
                        "image_gather4_l address mode {mode} (half border)"
                    )));
                }
            }
            return Ok((Mode::Lit(m.0), Mode::Lit(m.1)));
        }
        let w0 = self.load_reg(File::Sgpr, r);
        let mut out = Vec::new();
        for k in 0..2 {
            let m = self.tmp();
            let (ck, c3) = (self.cu(3 * k), self.cu(3));
            self.emit(format!("{m} = OpBitFieldUExtract %uint {w0} {ck} {c3}"));
            out.push(Mode::Id(m));
        }
        let y = out.pop().expect("y");
        Ok((out.pop().expect("x"), y))
    }

    /// Whether channel `ch` of the S# border colour is 1 (`gather_border_one`).
    fn gather_border_one(&mut self, s_op: &Operand, ch: u32) -> Result<Border, Unsupported> {
        let r = s_op.reg().expect("sgpr");
        if let Some(&lit) = self.sgpr_imm.get(&(r + 3)) {
            let kind = lit >> 30 & 3;
            if kind == 3 {
                return Err(Unsupported(
                    "image_gather4_l border colour from the table (BORDER_COLOR_TYPE 3)".into(),
                ));
            }
            return Ok(Border::Lit(kind == 2 || (kind == 1 && ch == 3)));
        }
        let (kind, white) = (self.tmp(), self.tmp());
        let w3 = self.load_reg(File::Sgpr, r + 3);
        let c30 = self.cu(30);
        self.emit(format!("{kind} = OpShiftRightLogical %uint {w3} {c30}"));
        let c2 = self.cu(2);
        self.emit(format!("{white} = OpIEqual %bool {kind} {c2}"));
        if ch != 3 {
            return Ok(Border::Id(white));
        }
        let (black, one) = (self.tmp(), self.tmp());
        let c1 = self.cu(1);
        self.emit(format!("{black} = OpIEqual %bool {kind} {c1}"));
        self.emit(format!("{one} = OpLogicalOr %bool {white} {black}"));
        Ok(Border::Id(one))
    }

    /// The gather LOD clamped to the S# MIN_LOD / MAX_LOD (`clamp_gather_lod`).
    fn clamp_gather_lod(&mut self, lod: &str, word_reg: u32) -> String {
        if let Some(&lit) = self.sgpr_imm.get(&word_reg) {
            let limits: Vec<String> = [0, 12]
                .iter()
                .map(|bit| self.fconst(((lit >> bit) & 0xfff) as f32 / 256.0))
                .collect();
            let clamped = self.tmp();
            self.emit(format!(
                "{clamped} = OpExtInst %float %glsl FClamp {lod} {} {}",
                limits[0], limits[1]
            ));
            return clamped;
        }
        let word = self.load_reg(File::Sgpr, word_reg);
        let scale = self.fconst(1.0 / 256.0);
        let mut limits = Vec::new();
        for bit in [0, 12] {
            let [raw, value, scaled] = std::array::from_fn(|_| self.tmp());
            let (cb, c12) = (self.cu(bit), self.cu(12));
            self.emit(format!("{raw} = OpBitFieldUExtract %uint {word} {cb} {c12}"));
            self.emit(format!("{value} = OpConvertUToF %float {raw}"));
            self.emit(format!("{scaled} = OpFMul %float {value} {scale}"));
            limits.push(scaled);
        }
        let lower = self.tmp();
        self.emit(format!(
            "{lower} = OpExtInst %float %glsl FMax {lod} {}",
            limits[0]
        ));
        let clamped = self.tmp();
        self.emit(format!(
            "{clamped} = OpExtInst %float %glsl FMin {lower} {}",
            limits[1]
        ));
        clamped
    }

    /// A texel coordinate through an address mode: (coordinate, outside the image for a border mode)
    /// (`gather_addr`).
    fn gather_addr(&mut self, c: &str, n: &str, mode: &Mode) -> (String, Option<String>) {
        let c0 = self.cu(0);
        let zero = self.as_int(&c0);
        let c1 = self.cu(1);
        let one = self.as_int(&c1);
        let base = match mode {
            Mode::Lit(6) => Some(2),
            Mode::Lit(7) => Some(3),
            Mode::Lit(m) if *m <= 3 => Some(*m),
            Mode::Lit(_) => Some(2),
            Mode::Id(_) => None,
        };
        let want = |k: u32| base.is_none_or(|b| b == k);
        let nm1 = self.tmp();
        self.emit(format!("{nm1} = OpISub %int {n} {one}"));
        let modulo = |g: &mut Self, x: &str, m: &str| {
            let [r, neg, up, out] = std::array::from_fn(|_| g.tmp());
            g.emit(format!("{r} = OpSRem %int {x} {m}"));
            g.emit(format!("{neg} = OpSLessThan %bool {r} {zero}"));
            g.emit(format!("{up} = OpIAdd %int {r} {m}"));
            g.emit(format!("{out} = OpSelect %int {neg} {up} {r}"));
            out
        };
        let mut res: [Option<String>; 4] = Default::default();
        let mut pre3 = None;
        if want(2) {
            let r = self.tmp();
            self.emit(format!("{r} = OpExtInst %int %glsl SClamp {c} {zero} {nm1}"));
            res[2] = Some(r);
        }
        if want(0) {
            res[0] = Some(modulo(self, c, n));
        }
        if want(1) {
            let [n2, hi, rf, lt, r1] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{n2} = OpIAdd %int {n} {n}"));
            let p = modulo(self, c, &n2);
            self.emit(format!("{hi} = OpISub %int {n2} {one}"));
            self.emit(format!("{rf} = OpISub %int {hi} {p}"));
            self.emit(format!("{lt} = OpSLessThan %bool {p} {n}"));
            self.emit(format!("{r1} = OpSelect %int {lt} {p} {rf}"));
            res[1] = Some(r1);
        }
        if want(3) {
            let [neg, refl, ge, mo, r3] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{neg} = OpISub %int {zero} {c}"));
            self.emit(format!("{refl} = OpISub %int {neg} {one}"));
            self.emit(format!("{ge} = OpSGreaterThanEqual %bool {c} {zero}"));
            self.emit(format!("{mo} = OpSelect %int {ge} {c} {refl}"));
            self.emit(format!("{r3} = OpExtInst %int %glsl SClamp {mo} {zero} {nm1}"));
            res[3] = Some(r3);
            pre3 = Some(mo);
        }
        let pre2 = c.to_string();
        let outside = |g: &mut Self, v: &str| {
            let [lo, hi, out] = std::array::from_fn(|_| g.tmp());
            g.emit(format!("{lo} = OpSLessThan %bool {v} {zero}"));
            g.emit(format!("{hi} = OpSGreaterThan %bool {v} {nm1}"));
            g.emit(format!("{out} = OpLogicalOr %bool {lo} {hi}"));
            out
        };
        let mode_id = match mode {
            Mode::Lit(m) => {
                let b = base.expect("literal mode") as usize;
                let o = if *m == 6 || *m == 7 {
                    let pre = if b == 3 { pre3.clone().expect("pre3") } else { pre2 };
                    Some(outside(self, &pre))
                } else {
                    None
                };
                return (res[b].clone().expect("mode result"), o);
            }
            Mode::Id(id) => id.clone(),
        };
        let mut r = res[2].clone().expect("clamp");
        for val in [3, 1, 0] {
            let (eq, nr) = (self.tmp(), self.tmp());
            let cv = self.cu(val);
            self.emit(format!("{eq} = OpIEqual %bool {mode_id} {cv}"));
            self.emit(format!(
                "{nr} = OpSelect %int {eq} {} {r}",
                res[val as usize].as_deref().expect("mode result")
            ));
            r = nr;
        }
        let (eq7, r7) = (self.tmp(), self.tmp());
        let c7 = self.cu(7);
        self.emit(format!("{eq7} = OpIEqual %bool {mode_id} {c7}"));
        self.emit(format!(
            "{r7} = OpSelect %int {eq7} {} {r}",
            res[3].as_deref().expect("mirror once")
        ));
        let [is6, b6, b7, out] = std::array::from_fn(|_| self.tmp());
        let o6 = outside(self, &pre2);
        let o7 = outside(self, pre3.as_deref().expect("pre3"));
        let c6 = self.cu(6);
        self.emit(format!("{is6} = OpIEqual %bool {mode_id} {c6}"));
        self.emit(format!("{b6} = OpLogicalAnd %bool {is6} {o6}"));
        self.emit(format!("{b7} = OpLogicalAnd %bool {eq7} {o7}"));
        self.emit(format!("{out} = OpLogicalOr %bool {b6} {b7}"));
        (r7, Some(out))
    }

    /// The MIMG reads of `_insn`'s image_op list (`image_op`).
    pub fn image_op(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let (a16, d16) = (has(mods, "a16"), has(mods, "d16"));
        let dim = mods
            .iter()
            .find(|m| m.starts_with("dim:"))
            .map_or("dim:SQ_RSRC_IMG_2D", String::as_str);
        let (itype, iarr, stype, ncoord, iptr): (&str, &str, &str, i32, &str) = match dim {
            "dim:SQ_RSRC_IMG_2D" => ("img2d", "%images", "simg2d", 2, "_ptr_UC_img"),
            "dim:SQ_RSRC_IMG_2D_ARRAY" | "dim:SQ_RSRC_IMG_CUBE" => {
                ("img2da", "%images_arr", "simg2da", 3, "_ptr_UC_imga")
            }
            "dim:SQ_RSRC_IMG_1D" => ("img1d", "%images_1d", "simg1d", 1, "_ptr_UC_img1"),
            "dim:SQ_RSRC_IMG_3D" => ("img3d", "%images_3d", "simg3d", -3, "_ptr_UC_img3"),
            _ => {
                return Err(Unsupported(format!(
                    "{op} {}",
                    dim.rsplit("SQ_RSRC_IMG_").next().unwrap_or(dim)
                )))
            }
        };
        let is3d = ncoord == -3;
        let ncoord = if is3d { 3 } else { ncoord as usize };
        if is3d {
            self.uses_tex_3d = true;
        } else if ncoord == 3 {
            self.uses_tex_array = true;
        }
        if ncoord == 1 {
            self.uses_tex_1d = true;
        }
        if is3d
            && matches!(op, "image_sample_d" | "image_sample_d_cl")
            && (has(mods, "tfe") || has(mods, "lwe"))
        {
            return Err(Unsupported(format!("{op} 3D gradient status")));
        }
        let grad_width = if is3d { 3 } else { ncoord.min(2) };
        let view_dim = if dim == "dim:SQ_RSRC_IMG_CUBE" {
            "dim:SQ_RSRC_IMG_2D_ARRAY"
        } else {
            dim
        };
        let coherent = has(mods, "glc");
        if coherent && (op != "image_load" || store_dim(view_dim).is_none()) {
            return Err(Unsupported(format!(
                "{op} glc {}",
                dim.rsplit("SQ_RSRC_IMG_").next().unwrap_or(dim)
            )));
        }
        let dm = mods
            .iter()
            .find(|m| m.starts_with("dmask:"))
            .map_or("dmask:0x1", String::as_str);
        let dmask = mod_value(mods, "dmask:", "dmask:0x1")?;
        let vdata = &a[0];
        if !matches!(vdata.kind, Kind::Vgpr { .. }) {
            return Err(Unsupported(format!("{op} destination")));
        }
        let vbase = vdata.reg().expect("vgpr");
        let addr = Self::addr_regs(&a[1])?;
        if op == "image_sample_c_l"
            && (dim != "dim:SQ_RSRC_IMG_2D"
                || dmask != 1
                || addr.len() != if a16 { 3 } else { 4 }
                || mods
                    .iter()
                    .any(|m| m != dim && m != dm && m != "a16" && m != "d16"))
        {
            return Err(Unsupported(format!("{op} needs scalar 2D depth comparison")));
        }
        let img_idx = self.desc_lookup_sgpr(&a[2], 8)?;
        let mut img = String::new();
        if !coherent {
            let (ip, im) = (self.tmp(), self.tmp());
            self.dynamic_sampled_access(&ip, &format!("%{iptr}"), iarr, &img_idx);
            self.emit(format!("{im} = OpLoad %{itype} {ip}"));
            img = im;
        }
        let mut coords: Vec<String> = addr.iter().map(|&r| self.load_reg(File::Vgpr, r)).collect();
        if a16 {
            let extras = op.strip_prefix("image_sample").unwrap_or("");
            let w_off = usize::from(op.ends_with("_o"));
            let extras = if w_off == 1 {
                &extras[..extras.len().saturating_sub(2)]
            } else {
                extras
            };
            let extras = extras.strip_suffix("_cl").unwrap_or(extras);
            let w_bias = usize::from(matches!(extras, "_b" | "_c_b"));
            let w_grad = if matches!(extras, "_d" | "_d_cl") {
                2 * grad_width
            } else {
                0
            };
            let whole = w_off + w_bias + usize::from(extras.starts_with("_c")) + w_grad;
            let mut unpacked = Vec::new();
            for (i, c) in coords.iter().enumerate() {
                if i < whole && !(w_off..w_off + w_bias).contains(&i) {
                    unpacked.push(c.clone());
                    continue;
                }
                let v2 = self.tmp();
                self.emit(format!("{v2} = OpExtInst %v2float %glsl UnpackHalf2x16 {c}"));
                for k in if i < whole { 0..1 } else { 0..2 } {
                    let f = self.tmp();
                    self.emit(format!("{f} = OpCompositeExtract %float {v2} {k}"));
                    unpacked.push(self.tou(&f));
                }
            }
            coords = unpacked;
            if op == "image_load" {
                let words: Vec<String> = addr.iter().map(|&r| self.load_reg(File::Vgpr, r)).collect();
                coords = self.unpack_image_a16_uints(&words);
            }
        }
        if op == "image_load" {
            if coords.len() < ncoord {
                return Err(Unsupported("image_load coords".into()));
            }
            let ints: Vec<String> = coords[..ncoord].iter().map(|c| self.as_int(c)).collect();
            let iv = if ncoord == 1 {
                ints[0].clone()
            } else {
                let iv = self.tmp();
                let ty = if ncoord == 2 { "%v2int" } else { "%v3int" };
                self.emit(format!("{iv} = OpCompositeConstruct {ty} {}", ints.join(" ")));
                iv
            };
            let t1 = self.sgpr_word(&a[2], 1)?;
            if coherent {
                return self.image_load_coherent(view_dim, &t1, &iv, &img_idx, dmask, vdata, d16);
            }
            let lod = self.cu(0);
            return self.image_load_typed(view_dim, &t1, &iv, &img, &img_idx, dmask, vdata, &lod, d16);
        }
        let Some(s_op) = a.get(3) else {
            return Err(Unsupported(format!("rust: {op} sampler")));
        };
        let smp_idx = self.desc_lookup_sgpr(s_op, 4)?;
        let (sp, smp, si) = (self.tmp(), self.tmp(), self.tmp());
        self.dynamic_sampled_access(&sp, "%_ptr_UC_smp", "%samplers", &smp_idx);
        self.emit(format!("{smp} = OpLoad %smp {sp}"));
        let is_2d = dim == "dim:SQ_RSRC_IMG_2D";
        let typed_implicit = op == "image_sample" && self.stage == "ps" && is_2d;
        let typed_sample =
            typed_implicit || (matches!(op, "image_sample_l" | "image_sample_lz") && is_2d);
        let sampled_image = {
            let (smp, stype) = (smp.clone(), stype.to_string());
            move |g: &mut Gen, image: &str, cls: u32| {
                let sampled = g.tmp();
                let ty = if cls != 0 {
                    format!("itxsamp{cls}_0")
                } else {
                    stype.clone()
                };
                g.emit(format!("{sampled} = OpSampledImage %{ty} {image} {smp}"));
                sampled
            }
        };
        if !typed_sample
            && !matches!(
                op,
                "image_gather4_lz" | "image_gather4_lz_o" | "image_gather4_l" | "image_gather4_l_o"
            )
        {
            self.emit(format!("{si} = OpSampledImage %{stype} {img} {smp}"));
        }
        let mut f: Vec<String> = coords.iter().map(|c| self.tof(c)).collect();
        let mut goff = None;
        let mut op = op;
        if matches!(op, "image_gather4_lz_o" | "image_gather4_l_o") {
            if a16 && (has(mods, "tfe") || has(mods, "lwe")) {
                return Err(Unsupported(format!("{op} a16 status")));
            }
            let mut parts = Vec::new();
            for k in 0..2 {
                let (u, i) = (self.tmp(), self.tmp());
                let (ck, c6) = (self.cu(8 * k), self.cu(6));
                self.emit(format!("{u} = OpBitFieldSExtract %uint {} {ck} {c6}", coords[0]));
                self.emit(format!("{i} = OpBitcast %int {u}"));
                parts.push(i);
            }
            let g = self.tmp();
            self.emit(format!("{g} = OpCompositeConstruct %v2int {} {}", parts[0], parts[1]));
            goff = Some(g);
            if !f.is_empty() {
                f.remove(0);
            }
            op = &op[..op.len() - 2];
            self.uses_img_offset = true;
        }
        let t1_of = |g: &mut Self| g.sgpr_word(&a[2], 1);
        if op == "image_gather4_l" {
            if dmask.count_ones() != 1 || ncoord != 2 || f.len() < 3 {
                return Err(Unsupported("image_gather4_l form".into()));
            }
            let modes = self.gather_addr_modes(s_op)?;
            self.uses_query = true;
            let ch = 31 - dmask.leading_zeros();
            let [lv, lvm, rl, mi, mc, mz, sz, uvf, szf, st, half, flo, mut i0, one2, i1] =
                std::array::from_fn(|_| self.tmp());
            self.emit(format!("{lv} = OpImageQueryLevels %int {img}"));
            let c1 = self.cu(1);
            let i1c = self.as_int(&c1);
            self.emit(format!("{lvm} = OpISub %int {lv} {i1c}"));
            let lod = self.clamp_gather_lod(&f[2], s_op.reg().expect("sgpr") + 1);
            let [fr, up, fl, inc] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{rl} = OpExtInst %float %glsl Floor {lod}"));
            self.emit(format!("{fr} = OpFSub %float {lod} {rl}"));
            self.emit(format!("{up} = OpFOrdGreaterThanEqual %bool {fr} %fhalf_g"));
            self.emit(format!("{fl} = OpConvertFToS %int {rl}"));
            let c1 = self.cu(1);
            let a1 = self.as_int(&c1);
            let c0 = self.cu(0);
            let a0 = self.as_int(&c0);
            self.emit(format!("{inc} = OpSelect %int {up} {a1} {a0}"));
            self.emit(format!("{mi} = OpIAdd %int {fl} {inc}"));
            let c0 = self.cu(0);
            let a0 = self.as_int(&c0);
            self.emit(format!("{mz} = OpExtInst %int %glsl SMax {mi} {a0}"));
            self.emit(format!("{mc} = OpExtInst %int %glsl SMin {mz} {lvm}"));
            self.emit(format!("{sz} = OpImageQuerySizeLod %v2int {img} {mc}"));
            self.emit(format!("{uvf} = OpCompositeConstruct %v2float {} {}", f[0], f[1]));
            self.emit(format!("{szf} = OpConvertSToF %v2float {sz}"));
            self.emit(format!("{st} = OpFMul %v2float {uvf} {szf}"));
            self.emit(format!("{half} = OpCompositeConstruct %v2float %fhalf_g %fhalf_g"));
            let sub = self.tmp();
            self.emit(format!("{sub} = OpFSub %v2float {st} {half}"));
            self.emit(format!("{flo} = OpExtInst %v2float %glsl Floor {sub}"));
            self.emit(format!("{i0} = OpConvertFToS %v2int {flo}"));
            if let Some(goff) = &goff {
                let i0o = self.tmp();
                self.emit(format!("{i0o} = OpIAdd %v2int {i0} {goff}"));
                i0 = i0o;
            }
            let c1 = self.cu(1);
            let c1 = self.as_int(&c1);
            self.emit(format!("{one2} = OpCompositeConstruct %v2int {c1} {c1}"));
            self.emit(format!("{i1} = OpIAdd %v2int {i0} {one2}"));
            let [x0, y0, x1, y1] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{x0} = OpCompositeExtract %int {i0} 0"));
            self.emit(format!("{y0} = OpCompositeExtract %int {i0} 1"));
            self.emit(format!("{x1} = OpCompositeExtract %int {i1} 0"));
            self.emit(format!("{y1} = OpCompositeExtract %int {i1} 1"));
            let (szx, szy) = (self.tmp(), self.tmp());
            self.emit(format!("{szx} = OpCompositeExtract %int {sz} 0"));
            self.emit(format!("{szy} = OpCompositeExtract %int {sz} 1"));
            let ax = [
                self.gather_addr(&x0, &szx, &modes.0),
                self.gather_addr(&x1, &szx, &modes.0),
            ];
            let ay = [
                self.gather_addr(&y0, &szy, &modes.1),
                self.gather_addr(&y1, &szy, &modes.1),
            ];
            let mut texels = Vec::new();
            let mut outs: Vec<Option<String>> = Vec::new();
            for ((xx, ox), (yy, oy)) in [(&ax[0], &ay[1]), (&ax[1], &ay[1]), (&ax[1], &ay[0]), (&ax[0], &ay[0])] {
                let cc = self.tmp();
                self.emit(format!("{cc} = OpCompositeConstruct %v2int {xx} {yy}"));
                texels.push(cc);
                match (ox, oy) {
                    (Some(ox), Some(oy)) => {
                        let both = self.tmp();
                        self.emit(format!("{both} = OpLogicalOr %bool {ox} {oy}"));
                        outs.push(Some(both));
                    }
                    (Some(o), None) | (None, Some(o)) => outs.push(Some(o.clone())),
                    (None, None) => outs.push(None),
                }
            }
            let border_one = if outs.iter().any(Option::is_some) {
                Some(self.gather_border_one(s_op, ch)?)
            } else {
                None
            };
            let gather_mip = move |g: &mut Gen, image: &str, cls: u32, ty: &str| {
                let scalar = ["%float", "%uint", "%int"][cls as usize];
                let mut border_v = String::new();
                if let Some(b) = &border_one {
                    let (zero_v, one_v) = match cls {
                        0 => (g.fconst(0.0), g.fconst(1.0)),
                        1 => (g.cu(0), g.cu(1)),
                        _ => {
                            let (c0, c1) = (g.cu(0), g.cu(1));
                            (g.as_int(&c0), g.as_int(&c1))
                        }
                    };
                    border_v = match b {
                        Border::Lit(true) => one_v,
                        Border::Lit(false) => zero_v,
                        Border::Id(id) => {
                            let v = g.tmp();
                            g.emit(format!("{v} = OpSelect {scalar} {id} {one_v} {zero_v}"));
                            v
                        }
                    };
                }
                let mut taps = Vec::new();
                for (cc, out) in texels.iter().zip(&outs) {
                    let (tx, mut comp) = (g.tmp(), g.tmp());
                    g.emit(format!("{tx} = OpImageFetch {ty} {image} {cc} Lod {mc}"));
                    g.emit(format!("{comp} = OpCompositeExtract {scalar} {tx} {ch}"));
                    if let Some(out) = out {
                        let sel = g.tmp();
                        g.emit(format!("{sel} = OpSelect {scalar} {out} {border_v} {comp}"));
                        comp = sel;
                    }
                    taps.push(comp);
                }
                let result = g.tmp();
                g.emit(format!("{result} = OpCompositeConstruct {ty} {}", taps.join(" ")));
                result
            };
            let t1 = t1_of(self)?;
            self.image_read_typed(dim, &t1, &img, &img_idx, 0xf, vdata, d16, &gather_mip, None)?;
            self.uses_fhalf = true;
            return Ok(());
        }
        if op == "image_gather4_lz" {
            if dmask.count_ones() != 1 || !(2..=3).contains(&ncoord) || is3d || f.len() < ncoord {
                return Err(Unsupported("image_gather4_lz form".into()));
            }
            if dim == "dim:SQ_RSRC_IMG_CUBE" {
                f = self.cube_coords(&f);
            }
            let uv = self.tmp();
            if ncoord == 3 {
                self.emit(format!(
                    "{uv} = OpCompositeConstruct %v3float {} {} {}",
                    f[0], f[1], f[2]
                ));
            } else {
                self.emit(format!("{uv} = OpCompositeConstruct %v2float {} {}", f[0], f[1]));
            }
            let component = self.cu(31 - dmask.leading_zeros());
            let offset = goff.as_ref().map_or(String::new(), |g| format!(" Offset {g}"));
            let gather = move |g: &mut Gen, image: &str, cls: u32, ty: &str| {
                let sampled = sampled_image(g, image, cls);
                let res = g.tmp();
                g.emit(format!(
                    "{res} = OpImageGather {ty} {sampled} {uv} {component}{offset}"
                ));
                res
            };
            if is_2d {
                self.uses_int_sampler = true;
                let t1 = t1_of(self)?;
                return self.image_read_typed(dim, &t1, &img, &img_idx, 0xf, vdata, d16, &gather, None);
            }
            let res = gather(self, &img, 0, "%v4float");
            let comps: Vec<String> = (0..4)
                .map(|c| {
                    let comp = self.tmp();
                    self.emit(format!("{comp} = OpCompositeExtract %float {res} {c}"));
                    comp
                })
                .collect();
            return self.store_gather_taps(vbase, &comps, d16);
        }
        let Some(mut kind) = op.strip_prefix("image_sample") else {
            return Err(Unsupported(op.into()));
        };
        let mut off = None;
        if let Some(k) = kind.strip_suffix("_o") {
            kind = k;
            let raw = coords[0].clone();
            if !f.is_empty() {
                f.remove(0);
            }
            let n_off = if is3d {
                3
            } else if ncoord == 1 {
                1
            } else {
                2
            };
            let mut parts = Vec::new();
            for k in 0..n_off {
                let (u, i) = (self.tmp(), self.tmp());
                let (ck, c6) = (self.cu(8 * k), self.cu(6));
                self.emit(format!("{u} = OpBitFieldSExtract %uint {raw} {ck} {c6}"));
                self.emit(format!("{i} = OpBitcast %int {u}"));
                parts.push(i);
            }
            off = Some(if n_off == 1 {
                parts[0].clone()
            } else {
                let o = self.tmp();
                let ty = if n_off == 3 { "%v3int" } else { "%v2int" };
                self.emit(format!("{o} = OpCompositeConstruct {ty} {}", parts.join(" ")));
                o
            });
            self.uses_img_offset = true;
        }
        let mut minlod = None;
        let clamp = kind.ends_with("_cl");
        if clamp {
            kind = &kind[..kind.len() - 3];
            if !matches!(kind, "" | "_b" | "_c" | "_c_b" | "_d") {
                return Err(Unsupported(op.into()));
            }
            self.uses_minlod = true;
        }
        let mut bias = None;
        if matches!(kind, "_b" | "_c_b") {
            if f.is_empty() {
                return Err(Unsupported(format!("rust: {op} coords")));
            }
            bias = Some(f.remove(0));
        }
        let mut dref = None;
        if kind.starts_with("_c") {
            if f.is_empty() {
                return Err(Unsupported(format!("rust: {op} coords")));
            }
            dref = Some(f.remove(0));
        }
        let mut grads = None;
        if kind == "_d" {
            if f.len() < 2 * grad_width + ncoord {
                return Err(Unsupported(format!("{op} coords")));
            }
            if grad_width == 1 {
                grads = Some((f[0].clone(), f[1].clone()));
            } else {
                let (gx, gy) = (self.tmp(), self.tmp());
                self.emit(format!(
                    "{gx} = OpCompositeConstruct %v{grad_width}float {}",
                    f[..grad_width].join(" ")
                ));
                self.emit(format!(
                    "{gy} = OpCompositeConstruct %v{grad_width}float {}",
                    f[grad_width..2 * grad_width].join(" ")
                ));
                grads = Some((gx, gy));
            }
            f.drain(..2 * grad_width);
        }
        if clamp {
            if f.len() <= ncoord {
                return Err(Unsupported(format!("{op} coords")));
            }
            minlod = Some(f[ncoord].clone());
            f.truncate(ncoord);
        }
        if f.len() < ncoord {
            return Err(Unsupported(format!("{op} coords")));
        }
        if dim == "dim:SQ_RSRC_IMG_CUBE" {
            f = self.cube_coords(&f);
        }
        let uv = if ncoord == 1 {
            f[0].clone()
        } else {
            let uv = self.tmp();
            let ty = if ncoord == 3 { "%v3float" } else { "%v2float" };
            self.emit(format!("{uv} = OpCompositeConstruct {ty} {}", f[..ncoord].join(" ")));
            uv
        };
        let lod = if kind == "_l" && f.len() > ncoord {
            f[ncoord].clone()
        } else {
            "%f0".to_string()
        };
        if typed_sample {
            let mut operands = format!("Lod {lod}");
            if typed_implicit {
                let (dx, dy) = (self.tmp(), self.tmp());
                self.emit(format!("{dx} = OpDPdx %v2float {uv}"));
                self.emit(format!("{dy} = OpDPdy %v2float {uv}"));
                operands = format!("Grad {dx} {dy}");
            }
            let sample = move |g: &mut Gen, image: &str, cls: u32, ty: &str| {
                let sampled = sampled_image(g, image, cls);
                let result = g.tmp();
                g.emit(format!(
                    "{result} = OpImageSampleExplicitLod {ty} {sampled} {uv} {operands}"
                ));
                result
            };
            self.uses_int_sampler = true;
            let t1 = t1_of(self)?;
            return self.image_read_typed(dim, &t1, &img, &img_idx, dmask, vdata, d16, &sample, None);
        }
        let res = self.tmp();
        if off.is_some() && !matches!(kind, "" | "_lz" | "_l" | "_b" | "_c_lz" | "_c" | "_c_b") {
            return Err(Unsupported(op.into()));
        }
        let ps = self.stage == "ps";
        let implicit = matches!(kind, "" | "_b" | "_c" | "_c_b") && ps;
        let mut lod_zero = "%f0".to_string();
        if let Some(ml) = &minlod {
            if !implicit && !matches!(kind, "_d" | "_b" | "_c_b") {
                lod_zero = self.tmp();
                self.emit(format!("{lod_zero} = OpExtInst %float %glsl FMax %f0 {ml}"));
            }
        }
        let mut bias_lod = bias.clone();
        if matches!(kind, "_b" | "_c_b") && !implicit {
            if let Some(ml) = &minlod {
                let b = self.tmp();
                self.emit(format!(
                    "{b} = OpExtInst %float %glsl FMax {} {ml}",
                    bias.as_deref().expect("bias")
                ));
                bias_lod = Some(b);
            }
        }
        let opnd = |mask: &str, args: &str| -> String {
            let (mut masks, mut vals): (Vec<&str>, Vec<&str>) = if mask.is_empty() {
                (vec![], vec![])
            } else {
                (vec![mask], vec![args])
            };
            if let Some(o) = &off {
                masks.push("Offset");
                vals.push(o);
            }
            if let Some(ml) = &minlod {
                if (mask.is_empty() || mask == "Bias") && implicit {
                    masks.push("MinLod");
                    vals.push(ml);
                }
            }
            if masks.is_empty() {
                String::new()
            } else {
                format!(" {} {}", masks.join("|"), vals.join(" "))
            }
        };
        match kind {
            "_d" => {
                let (gx, gy) = grads.expect("gradients");
                if let Some(ml) = &minlod {
                    self.emit(format!(
                        "{res} = OpImageSampleExplicitLod %v4float {si} {uv} Grad|MinLod {gx} {gy} {ml}"
                    ));
                } else {
                    self.emit(format!(
                        "{res} = OpImageSampleExplicitLod %v4float {si} {uv} Grad {gx} {gy}"
                    ));
                }
            }
            "" => {
                let line = if ps {
                    format!("{res} = OpImageSampleImplicitLod %v4float {si} {uv}{}", opnd("", ""))
                } else {
                    format!(
                        "{res} = OpImageSampleExplicitLod %v4float {si} {uv}{}",
                        opnd("Lod", &lod_zero)
                    )
                };
                self.emit(line);
            }
            "_lz" | "_l" => {
                let line = format!(
                    "{res} = OpImageSampleExplicitLod %v4float {si} {uv}{}",
                    opnd("Lod", &lod)
                );
                self.emit(line);
            }
            "_b" => {
                let line = if ps {
                    format!(
                        "{res} = OpImageSampleImplicitLod %v4float {si} {uv}{}",
                        opnd("Bias", bias.as_deref().expect("bias"))
                    )
                } else {
                    format!(
                        "{res} = OpImageSampleExplicitLod %v4float {si} {uv}{}",
                        opnd("Lod", bias_lod.as_deref().expect("bias"))
                    )
                };
                self.emit(line);
            }
            "_c_lz" | "_c_l" | "_c" | "_c_b" => {
                let d = self.tmp();
                let r = dref.expect("z-compare");
                let line = if matches!(kind, "_c_lz" | "_c_l") || (!ps && matches!(kind, "_c" | "_c_b")) {
                    let d_lod = if kind == "_c_l" {
                        f.get(ncoord)
                            .cloned()
                            .ok_or_else(|| Unsupported(format!("rust: {op} lod")))?
                    } else if kind == "_c_b" {
                        bias_lod.clone().expect("bias")
                    } else {
                        lod_zero.clone()
                    };
                    format!(
                        "{d} = OpImageSampleDrefExplicitLod %float {si} {uv} {r}{}",
                        opnd("Lod", &d_lod)
                    )
                } else if kind == "_c_b" {
                    format!(
                        "{d} = OpImageSampleDrefImplicitLod %float {si} {uv} {r}{}",
                        opnd("Bias", bias.as_deref().expect("bias"))
                    )
                } else {
                    format!(
                        "{d} = OpImageSampleDrefImplicitLod %float {si} {uv} {r}{}",
                        opnd("", "")
                    )
                };
                self.emit(line);
                let w = if d16 {
                    self.f16_bits(&d, false, false, None)
                } else {
                    self.tou(&d)
                };
                return self.dst(&Operand::vgpr(vbase), &w);
            }
            _ => return Err(Unsupported(op.into())),
        }
        let ncomp = dmask.count_ones() as usize;
        let mut comps = Vec::new();
        for c in 0..4 {
            if dmask >> c & 1 != 0 {
                let comp = self.tmp();
                self.emit(format!("{comp} = OpCompositeExtract %float {res} {c}"));
                comps.push(comp);
            }
        }
        if comps.len() != ncomp {
            return Err(Unsupported("dmask".into()));
        }
        if d16 {
            for i in (0..comps.len()).step_by(2) {
                let second = comps.get(i + 1).cloned().unwrap_or_else(|| "%f0".into());
                let p = self.pack_f16_pair_int(&comps[i], &second);
                self.dst(&Operand::vgpr(vbase + (i / 2) as u32), &p)?;
            }
        } else {
            for (i, comp) in comps.iter().enumerate() {
                let w = self.tou(comp);
                self.dst(&Operand::vgpr(vbase + i as u32), &w)?;
            }
        }
        Ok(())
    }
}
