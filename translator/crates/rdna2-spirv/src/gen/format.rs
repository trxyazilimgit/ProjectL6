//! Typed buffer formats: the GFX10 FORMAT table (`Gen.FORMATS`), the per-format decode (`decode_format`, run through
//! one module function for a run-time FORMAT), and `buffer_load_format`.

use super::{Gen, Unsupported};
use crate::ir::{Kind, Operand};

/// How a format's channels convert (`FORMATS` kinds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FmtKind {
    /// Full-width f32.
    F32,
    /// Full-width u32.
    U32,
    /// Full-width i32.
    I32,
    /// Half floats.
    F16,
    /// Unsigned normalized.
    Unorm,
    /// Signed normalized.
    Snorm,
    /// Narrow unsigned integer.
    Uint,
    /// Narrow signed integer.
    Sint,
    /// Unsigned integer converted to float.
    Uscaled,
    /// Signed integer converted to float.
    Sscaled,
    /// The unsigned 5-bit-exponent 10/11-bit float.
    Ufloat,
}

/// code, byte size, kind, channel widths from bit 0, in the Python dictionary's order (GFX10, Mesa gfx10-rsrc.json).
pub const FORMATS: &[(u32, u32, FmtKind, &[u32])] = &[
    (22, 4, FmtKind::F32, &[32]),
    (64, 8, FmtKind::F32, &[32, 32]),
    (74, 12, FmtKind::F32, &[32, 32, 32]),
    (77, 16, FmtKind::F32, &[32, 32, 32, 32]),
    (20, 4, FmtKind::U32, &[32]),
    (62, 8, FmtKind::U32, &[32, 32]),
    (72, 12, FmtKind::U32, &[32, 32, 32]),
    (75, 16, FmtKind::U32, &[32, 32, 32, 32]),
    (21, 4, FmtKind::I32, &[32]),
    (63, 8, FmtKind::I32, &[32, 32]),
    (73, 12, FmtKind::I32, &[32, 32, 32]),
    (76, 16, FmtKind::I32, &[32, 32, 32, 32]),
    (13, 2, FmtKind::F16, &[16]),
    (29, 4, FmtKind::F16, &[16, 16]),
    (71, 8, FmtKind::F16, &[16, 16, 16, 16]),
    (1, 1, FmtKind::Unorm, &[8]),
    (5, 1, FmtKind::Uint, &[8]),
    (14, 2, FmtKind::Unorm, &[8, 8]),
    (56, 4, FmtKind::Unorm, &[8, 8, 8, 8]),
    (57, 4, FmtKind::Snorm, &[8, 8, 8, 8]),
    (60, 4, FmtKind::Uint, &[8, 8, 8, 8]),
    (7, 2, FmtKind::Unorm, &[16]),
    (23, 4, FmtKind::Unorm, &[16, 16]),
    (24, 4, FmtKind::Snorm, &[16, 16]),
    (65, 8, FmtKind::Unorm, &[16, 16, 16, 16]),
    (66, 8, FmtKind::Snorm, &[16, 16, 16, 16]),
    (44, 4, FmtKind::Unorm, &[2, 10, 10, 10]),
    (50, 4, FmtKind::Unorm, &[10, 10, 10, 2]),
    (69, 8, FmtKind::Uint, &[16, 16, 16, 16]),
    (27, 4, FmtKind::Uint, &[16, 16]),
    (2, 1, FmtKind::Snorm, &[8]),
    (8, 2, FmtKind::Snorm, &[16]),
    (15, 2, FmtKind::Snorm, &[8, 8]),
    (3, 1, FmtKind::Uscaled, &[8]),
    (4, 1, FmtKind::Sscaled, &[8]),
    (6, 1, FmtKind::Sint, &[8]),
    (9, 2, FmtKind::Uscaled, &[16]),
    (10, 2, FmtKind::Sscaled, &[16]),
    (11, 2, FmtKind::Uint, &[16]),
    (12, 2, FmtKind::Sint, &[16]),
    (16, 2, FmtKind::Uscaled, &[8, 8]),
    (17, 2, FmtKind::Sscaled, &[8, 8]),
    (18, 2, FmtKind::Uint, &[8, 8]),
    (19, 2, FmtKind::Sint, &[8, 8]),
    (25, 4, FmtKind::Uscaled, &[16, 16]),
    (26, 4, FmtKind::Sscaled, &[16, 16]),
    (28, 4, FmtKind::Sint, &[16, 16]),
    (36, 4, FmtKind::Ufloat, &[11, 11, 10]),
    (43, 4, FmtKind::Ufloat, &[10, 11, 11]),
    (45, 4, FmtKind::Snorm, &[2, 10, 10, 10]),
    (46, 4, FmtKind::Uscaled, &[2, 10, 10, 10]),
    (47, 4, FmtKind::Sscaled, &[2, 10, 10, 10]),
    (48, 4, FmtKind::Uint, &[2, 10, 10, 10]),
    (49, 4, FmtKind::Sint, &[2, 10, 10, 10]),
    (51, 4, FmtKind::Snorm, &[10, 10, 10, 2]),
    (52, 4, FmtKind::Uscaled, &[10, 10, 10, 2]),
    (53, 4, FmtKind::Sscaled, &[10, 10, 10, 2]),
    (54, 4, FmtKind::Uint, &[10, 10, 10, 2]),
    (55, 4, FmtKind::Sint, &[10, 10, 10, 2]),
    (58, 4, FmtKind::Uscaled, &[8, 8, 8, 8]),
    (59, 4, FmtKind::Sscaled, &[8, 8, 8, 8]),
    (61, 4, FmtKind::Sint, &[8, 8, 8, 8]),
    (67, 8, FmtKind::Uscaled, &[16, 16, 16, 16]),
    (68, 8, FmtKind::Sscaled, &[16, 16, 16, 16]),
    (70, 8, FmtKind::Sint, &[16, 16, 16, 16]),
    (30, 4, FmtKind::Unorm, &[11, 11, 10]),
    (31, 4, FmtKind::Snorm, &[11, 11, 10]),
    (32, 4, FmtKind::Uscaled, &[11, 11, 10]),
    (33, 4, FmtKind::Sscaled, &[11, 11, 10]),
    (34, 4, FmtKind::Uint, &[11, 11, 10]),
    (35, 4, FmtKind::Sint, &[11, 11, 10]),
    (37, 4, FmtKind::Unorm, &[10, 11, 11]),
    (38, 4, FmtKind::Snorm, &[10, 11, 11]),
    (39, 4, FmtKind::Uscaled, &[10, 11, 11]),
    (40, 4, FmtKind::Sscaled, &[10, 11, 11]),
    (41, 4, FmtKind::Uint, &[10, 11, 11]),
    (42, 4, FmtKind::Sint, &[10, 11, 11]),
];

/// GFX10 format names (`GFX10_FORMAT_<name>`) of the FORMATS codes, for MTBUF `format:[BUF_FMT_<name>]`.
const MTBUF_NAMES: &[(&str, u32)] = &[
    ("8_UNORM", 1),
    ("8_SNORM", 2),
    ("8_USCALED", 3),
    ("8_SSCALED", 4),
    ("8_UINT", 5),
    ("8_SINT", 6),
    ("16_UNORM", 7),
    ("16_SNORM", 8),
    ("16_USCALED", 9),
    ("16_SSCALED", 10),
    ("16_UINT", 11),
    ("16_SINT", 12),
    ("16_FLOAT", 13),
    ("8_8_UNORM", 14),
    ("8_8_SNORM", 15),
    ("8_8_USCALED", 16),
    ("8_8_SSCALED", 17),
    ("8_8_UINT", 18),
    ("8_8_SINT", 19),
    ("32_UINT", 20),
    ("32_SINT", 21),
    ("32_FLOAT", 22),
    ("16_16_UNORM", 23),
    ("16_16_SNORM", 24),
    ("16_16_USCALED", 25),
    ("16_16_SSCALED", 26),
    ("16_16_UINT", 27),
    ("16_16_SINT", 28),
    ("16_16_FLOAT", 29),
    ("10_11_11_UNORM", 30),
    ("10_11_11_SNORM", 31),
    ("10_11_11_USCALED", 32),
    ("10_11_11_SSCALED", 33),
    ("10_11_11_UINT", 34),
    ("10_11_11_SINT", 35),
    ("10_11_11_FLOAT", 36),
    ("11_11_10_UNORM", 37),
    ("11_11_10_SNORM", 38),
    ("11_11_10_USCALED", 39),
    ("11_11_10_SSCALED", 40),
    ("11_11_10_UINT", 41),
    ("11_11_10_SINT", 42),
    ("11_11_10_FLOAT", 43),
    ("10_10_10_2_UNORM", 44),
    ("10_10_10_2_SNORM", 45),
    ("10_10_10_2_USCALED", 46),
    ("10_10_10_2_SSCALED", 47),
    ("10_10_10_2_UINT", 48),
    ("10_10_10_2_SINT", 49),
    ("2_10_10_10_UNORM", 50),
    ("2_10_10_10_SNORM", 51),
    ("2_10_10_10_USCALED", 52),
    ("2_10_10_10_SSCALED", 53),
    ("2_10_10_10_UINT", 54),
    ("2_10_10_10_SINT", 55),
    ("8_8_8_8_UNORM", 56),
    ("8_8_8_8_SNORM", 57),
    ("8_8_8_8_USCALED", 58),
    ("8_8_8_8_SSCALED", 59),
    ("8_8_8_8_UINT", 60),
    ("8_8_8_8_SINT", 61),
    ("32_32_UINT", 62),
    ("32_32_SINT", 63),
    ("32_32_FLOAT", 64),
    ("16_16_16_16_UNORM", 65),
    ("16_16_16_16_SNORM", 66),
    ("16_16_16_16_USCALED", 67),
    ("16_16_16_16_SSCALED", 68),
    ("16_16_16_16_UINT", 69),
    ("16_16_16_16_SINT", 70),
    ("16_16_16_16_FLOAT", 71),
    ("32_32_32_UINT", 72),
    ("32_32_32_SINT", 73),
    ("32_32_32_FLOAT", 74),
    ("32_32_32_32_UINT", 75),
    ("32_32_32_32_SINT", 76),
    ("32_32_32_32_FLOAT", 77),
];

/// Per 32-code group, the FORMAT codes whose DST_SEL=1 reads 1.0 (float, normalized and scaled; `_FLOAT_FMT_MASKS`).
const FLOAT_FMT_MASKS: [u32; 3] = [0xe7c3_e79e, 0x0f3c_f9f3, 0x249f];

/// The table entry of `code`.
pub fn format(code: u32) -> Option<(u32, FmtKind, &'static [u32])> {
    FORMATS
        .iter()
        .find(|f| f.0 == code)
        .map(|f| (f.1, f.2, f.3))
}

impl Gen {
    /// f32 bits of `m / (2^n - 1)`, correctly rounded, by integer ops (`norm_bits`).
    fn norm_bits(&mut self, m: &str, n: u32) -> String {
        let rep: u64 = (0..64 / n).map(|k| 1u64 << (64 - n * (k + 1))).sum();
        let [m64, t, h64, hi, pi, p, s, s64, q64, q, s1, s164, r64, rb, e, eb, b0, b1, b2, z, one, b3, b4] =
            std::array::from_fn(|_| self.tmp());
        let crep = self.cl(rep);
        self.emit(format!("{m64} = OpUConvert %ulong {m}"));
        self.emit(format!("{t} = OpIMul %ulong {m64} {crep}"));
        let c32 = self.cl(32);
        self.emit(format!("{h64} = OpShiftRightLogical %ulong {t} {c32}"));
        self.emit(format!("{hi} = OpUConvert %uint {h64}"));
        self.emit(format!("{pi} = OpExtInst %int %glsl FindUMsb {hi}"));
        self.emit(format!("{p} = OpBitcast %uint {pi}"));
        let c9 = self.cu(9);
        self.emit(format!("{s} = OpIAdd %uint {p} {c9}"));
        self.emit(format!("{s64} = OpUConvert %ulong {s}"));
        self.emit(format!("{q64} = OpShiftRightLogical %ulong {t} {s64}"));
        self.emit(format!("{q} = OpUConvert %uint {q64}"));
        let c1 = self.cu(1);
        self.emit(format!("{s1} = OpISub %uint {s} {c1}"));
        self.emit(format!("{s164} = OpUConvert %ulong {s1}"));
        self.emit(format!("{r64} = OpShiftRightLogical %ulong {t} {s164}"));
        self.emit(format!("{rb} = OpUConvert %uint {r64}"));
        let c95 = self.cu(95);
        self.emit(format!("{e} = OpIAdd %uint {p} {c95}"));
        let c23 = self.cu(23);
        self.emit(format!("{eb} = OpShiftLeftLogical %uint {e} {c23}"));
        let ch = self.cu(0x80_0000);
        self.emit(format!("{b0} = OpISub %uint {q} {ch}"));
        self.emit(format!("{b1} = OpIAdd %uint {eb} {b0}"));
        self.emit(format!("{b2} = OpBitwiseAnd %uint {rb} {c1}"));
        self.emit(format!("{b3} = OpIAdd %uint {b1} {b2}"));
        let c0 = self.cu(0);
        self.emit(format!("{z} = OpIEqual %bool {m} {c0}"));
        let cmax = self.cu((1 << n) - 1);
        self.emit(format!("{one} = OpIEqual %bool {m} {cmax}"));
        let f1 = self.cu(0x3F80_0000);
        self.emit(format!("{b4} = OpSelect %uint {one} {f1} {b3}"));
        let res = self.tmp();
        self.emit(format!("{res} = OpSelect %uint {z} {c0} {b4}"));
        res
    }

    /// f32 bits of the `w`-bit unsigned float in the low bits of `f` (`ufloat_decode_bits`).
    fn ufloat_decode_bits(&mut self, f: &str, w: u32) -> String {
        let mb = w - 5;
        let [e, m, eb, es, ms, nrm, p, pi, pb, db, _ds, dm, dsh, dmk, dn, _nzm, isz, dres, inf, mz, r0, r1, r2] =
            std::array::from_fn(|_| self.tmp());
        let (cmb, c5, c0) = (self.cu(mb), self.cu(5), self.cu(0));
        self.emit(format!("{e} = OpBitFieldUExtract %uint {f} {cmb} {c5}"));
        self.emit(format!("{m} = OpBitFieldUExtract %uint {f} {c0} {cmb}"));
        let c112 = self.cu(112);
        self.emit(format!("{eb} = OpIAdd %uint {e} {c112}"));
        let c23 = self.cu(23);
        self.emit(format!("{es} = OpShiftLeftLogical %uint {eb} {c23}"));
        let csh = self.cu(23 - mb);
        self.emit(format!("{ms} = OpShiftLeftLogical %uint {m} {csh}"));
        self.emit(format!("{nrm} = OpBitwiseOr %uint {es} {ms}"));
        self.emit(format!("{pi} = OpExtInst %int %glsl FindUMsb {m}"));
        self.emit(format!("{p} = OpBitcast %uint {pi}"));
        let cb = self.cu(113 - mb);
        self.emit(format!("{pb} = OpIAdd %uint {p} {cb}"));
        self.emit(format!("{db} = OpShiftLeftLogical %uint {pb} {c23}"));
        self.emit(format!("{dsh} = OpISub %uint {c23} {p}"));
        self.emit(format!("{dm} = OpShiftLeftLogical %uint {m} {dsh}"));
        let cm = self.cu(0x7F_FFFF);
        self.emit(format!("{dmk} = OpBitwiseAnd %uint {dm} {cm}"));
        self.emit(format!("{dn} = OpBitwiseOr %uint {db} {dmk}"));
        self.emit(format!("{mz} = OpIEqual %bool {m} {c0}"));
        self.emit(format!("{dres} = OpSelect %uint {mz} {c0} {dn}"));
        self.emit(format!("{isz} = OpIEqual %bool {e} {c0}"));
        self.emit(format!("{r0} = OpSelect %uint {isz} {dres} {nrm}"));
        let c31 = self.cu(31);
        self.emit(format!("{inf} = OpIEqual %bool {e} {c31}"));
        let cinf = self.cu(0x7F80_0000);
        self.emit(format!("{r1} = OpBitwiseOr %uint {ms} {cinf}"));
        self.emit(format!("{r2} = OpSelect %uint {inf} {r1} {r0}"));
        r2
    }

    /// The format an MTBUF instruction encodes (`mtbuf_format`; LLVM omits the default BUF_FMT_8_UNORM).
    pub(super) fn mtbuf_format(&mut self, op: &str, mods: &[String]) -> Result<u32, Unsupported> {
        let fm = mods
            .iter()
            .find(|m| m.starts_with("format:"))
            .map_or("format:[BUF_FMT_8_UNORM]", String::as_str);
        let name = fm
            .rsplit("BUF_FMT_")
            .next()
            .unwrap_or_default()
            .trim_end_matches(']');
        MTBUF_NAMES
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, c)| *c)
            .ok_or_else(|| Unsupported(format!("{op} GFX10_FORMAT_{name}")))
            .inspect(|&code| {
                self.fixed_format_codes.insert(code);
            })
    }

    /// The shared fixed-format quotient, one module function per magnitude width (`tbuffer_norm_bits`).
    fn tbuffer_norm_bits(&mut self, magnitude: &str, width: u32) -> String {
        let function = format!("%tbuffer_norm_{width}");
        if !self.tbuffer_norm_fns.iter().any(|(w, _)| *w == width) {
            let parameter = format!("{function}_m");
            let mut result = String::new();
            let lines = self.with_body(|g| result = g.norm_bits(&parameter, width));
            let mut f = vec![
                format!("{function} = OpFunction %uint Pure %fn_tbuffer_norm"),
                format!("{parameter} = OpFunctionParameter %uint"),
                format!("{function}_entry = OpLabel"),
            ];
            f.extend(lines);
            f.push(format!("OpReturnValue {result}"));
            f.push("OpFunctionEnd".into());
            self.tbuffer_norm_fns.push((width, f));
        }
        let result = self.tmp();
        self.emit(format!(
            "{result} = OpFunctionCall %uint {function} {magnitude}"
        ));
        result
    }

    fn normalize(&mut self, m: &str, n: u32, fixed: bool) -> String {
        if fixed {
            self.tbuffer_norm_bits(m, n)
        } else {
            self.norm_bits(m, n)
        }
    }

    /// One element of format `code` from raw dwords: 4 uint ids of f32 or integer bits (`decode_format`).
    fn decode_format(&mut self, words: &[String], code: u32, fixed: bool) -> Vec<String> {
        let (_, kind, widths) = format(code).expect("a FORMATS code");
        if matches!(kind, FmtKind::F32 | FmtKind::U32 | FmtKind::I32) {
            let n = widths.len();
            let mut vals: Vec<String> = words[..n].to_vec();
            while vals.len() < 4 {
                vals.push(vals[vals.len() % n].clone());
            }
            return vals;
        }
        let mut out = Vec::new();
        let mut bit = 0u32;
        for &w in widths {
            let src = words[(bit / 32) as usize].clone();
            let f = self.tmp();
            let (cb, cw) = (self.cu(bit % 32), self.cu(w));
            self.emit(format!("{f} = OpBitFieldUExtract %uint {src} {cb} {cw}"));
            match kind {
                FmtKind::F16 => {
                    let (v2, x) = (self.tmp(), self.tmp());
                    self.emit(format!(
                        "{v2} = OpExtInst %v2float %glsl UnpackHalf2x16 {f}"
                    ));
                    self.emit(format!("{x} = OpCompositeExtract %float {v2} 0"));
                    let [mag, is_nan, sg, sgsh, fr, mant, nan0, nan_bits, xb, res] =
                        std::array::from_fn(|_| self.tmp());
                    let c = self.cu(0x7FFF);
                    self.emit(format!("{mag} = OpBitwiseAnd %uint {f} {c}"));
                    let c = self.cu(0x7C00);
                    self.emit(format!("{is_nan} = OpUGreaterThan %bool {mag} {c}"));
                    let c = self.cu(0x8000);
                    self.emit(format!("{sg} = OpBitwiseAnd %uint {f} {c}"));
                    let c = self.cu(16);
                    self.emit(format!("{sgsh} = OpShiftLeftLogical %uint {sg} {c}"));
                    let c = self.cu(0x3FF);
                    self.emit(format!("{fr} = OpBitwiseAnd %uint {f} {c}"));
                    let c = self.cu(13);
                    self.emit(format!("{mant} = OpShiftLeftLogical %uint {fr} {c}"));
                    let c = self.cu(0x7F80_0000);
                    self.emit(format!("{nan0} = OpBitwiseOr %uint {sgsh} {c}"));
                    self.emit(format!("{nan_bits} = OpBitwiseOr %uint {nan0} {mant}"));
                    self.emit(format!("{xb} = OpBitcast %uint {x}"));
                    self.emit(format!("{res} = OpSelect %uint {is_nan} {nan_bits} {xb}"));
                    out.push(res);
                }
                FmtKind::Unorm => out.push(self.normalize(&f, w, fixed)),
                FmtKind::Uscaled => {
                    let x = self.tmp();
                    self.emit(format!("{x} = OpConvertUToF %float {f}"));
                    out.push(self.tou(&x));
                }
                FmtKind::Sscaled | FmtKind::Sint => {
                    let si = self.tmp();
                    let s = self.as_int(&src);
                    let (cb, cw) = (self.cu(bit % 32), self.cu(w));
                    self.emit(format!("{si} = OpBitFieldSExtract %int {s} {cb} {cw}"));
                    if kind == FmtKind::Sint {
                        let u = self.tmp();
                        self.emit(format!("{u} = OpBitcast %uint {si}"));
                        out.push(u);
                    } else {
                        let x = self.tmp();
                        self.emit(format!("{x} = OpConvertSToF %float {si}"));
                        out.push(self.tou(&x));
                    }
                }
                FmtKind::Ufloat => out.push(self.ufloat_decode_bits(&f, w)),
                FmtKind::Snorm => {
                    let [si, neg, ab, au, sg, sel, lo, res] = std::array::from_fn(|_| self.tmp());
                    let s = self.as_int(&src);
                    let (cb, cw) = (self.cu(bit % 32), self.cu(w));
                    self.emit(format!("{si} = OpBitFieldSExtract %int {s} {cb} {cw}"));
                    let c0 = self.cu(0);
                    let z = self.as_int(&c0);
                    self.emit(format!("{neg} = OpSLessThan %bool {si} {z}"));
                    self.emit(format!("{ab} = OpExtInst %int %glsl SAbs {si}"));
                    self.emit(format!("{au} = OpBitcast %uint {ab}"));
                    let mag = self.normalize(&au, w - 1, fixed);
                    let c = self.cu(0x8000_0000);
                    self.emit(format!("{sg} = OpBitwiseOr %uint {mag} {c}"));
                    self.emit(format!("{sel} = OpSelect %uint {neg} {sg} {mag}"));
                    let c = self.cu(1 << (w - 1));
                    self.emit(format!("{lo} = OpULessThan %bool {au} {c}"));
                    let c = self.cu(0xBF80_0000);
                    self.emit(format!("{res} = OpSelect %uint {lo} {sel} {c}"));
                    out.push(res);
                }
                _ => out.push(f),
            }
            bit += w;
        }
        let n = out.len();
        while out.len() < 4 {
            out.push(out[out.len() % n].clone());
        }
        out
    }

    /// The element decoded per the run-time FORMAT through one module function (`format_decode_call`).
    fn format_decode_call(&mut self, fmt: &str, words: &[String]) -> Vec<String> {
        if self.fmt_fn.is_none() {
            let params: Vec<String> = std::iter::once("%fd_fmt".to_string())
                .chain((0..4).map(|i| format!("%fd_w{i}")))
                .collect();
            let lines = self.with_body(|g| {
                let mut codes: Vec<u32> = FORMATS.iter().map(|f| f.0).collect();
                codes.sort_unstable();
                codes.dedup();
                // One OpSwitch on the code; each case returns its element, the default (a code outside FORMATS)
                // returns zero.
                let cases: Vec<String> = codes.iter().map(|c| format!("{c} %fd_case{c}")).collect();
                g.emit("OpSelectionMerge %fd_merge None");
                g.emit(format!("OpSwitch {} %fd_merge {}", params[0], cases.join(" ")));
                for &c in &codes {
                    g.emit(format!("%fd_case{c} = OpLabel"));
                    let dec = g.decode_format(&params[1..], c, false);
                    let res = g.tmp();
                    g.emit(format!("{res} = OpCompositeConstruct %v4uint_fmt {}", dec.join(" ")));
                    g.emit(format!("OpReturnValue {res}"));
                }
                g.emit("%fd_merge = OpLabel");
                let z = g.cu(0);
                let zero = g.tmp();
                g.emit(format!("{zero} = OpCompositeConstruct %v4uint_fmt {z} {z} {z} {z}"));
                g.emit(format!("OpReturnValue {zero}"));
            });
            let mut f =
                vec!["%fmt_decode_fn = OpFunction %v4uint_fmt None %fn_fmt_decode".to_string()];
            f.extend(
                params
                    .iter()
                    .map(|q| format!("{q} = OpFunctionParameter %uint")),
            );
            f.push("%fd_entry = OpLabel".into());
            f.extend(lines);
            f.push("OpFunctionEnd".into());
            self.fmt_fn = Some(f);
        }
        let r = self.tmp();
        self.emit(format!(
            "{r} = OpFunctionCall %v4uint_fmt %fmt_decode_fn {fmt} {}",
            words[..4].join(" ")
        ));
        (0..4)
            .map(|c| {
                let x = self.tmp();
                self.emit(format!("{x} = OpCompositeExtract %uint {r} {c}"));
                x
            })
            .collect()
    }

    /// Byte size of the 7-bit FORMAT code `fmt`, 0 outside FORMATS: one load from `%fmt_size_tab` (`fmt_size_of`).
    pub(super) fn fmt_size_of(&mut self, fmt: &str) -> String {
        self.uses_fmt_size = true;
        self.cu(128);
        self.cu(0);
        for f in FORMATS {
            self.cu(f.1);
        }
        let (ptr, size) = (self.tmp(), self.tmp());
        self.emit(format!(
            "{ptr} = OpAccessChain %_ptr_Private_uint %fmt_size_tab {fmt}"
        ));
        self.emit(format!("{size} = OpLoad %uint {ptr}"));
        size
    }

    /// `buffer_load_format_x/xy/xyz/xyzw` with the V# FORMAT and DST_SEL swizzle (`buffer_load_format`, MUBUF).
    pub(super) fn buffer_load_format(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
        fixed: Option<u32>,
    ) -> Result<(), Unsupported> {
        if fixed.is_none() {
            self.dynamic_format = true;
        }
        if mods.iter().any(|m| m == "lds" || m == "tfe" || m == "d16") {
            return Err(Unsupported(format!("{op} form")));
        }
        let d16 = op.contains("_d16_");
        let ncomp = op.rsplit('_').next().map_or(1, str::len) as u32;
        let Kind::Vgpr { r: vd, .. } = a[0].kind else {
            return Err(Unsupported(format!("{op} destination")));
        };
        let acc = self.buffer_address_fmt(a, mods, fixed)?;
        let (addr, mut d3, mut in_b) = (acc.addr.clone(), acc.d3.clone(), acc.in_b.clone());
        let (c12, c7) = (self.cu(12), self.cu(7));
        let fmt = if let Some(code) = fixed {
            // An INVALID V# format denotes an unbound resource, even for an explicit MTBUF format.
            let [descriptor_format, bound, accessible] = std::array::from_fn(|_| self.tmp());
            self.emit(format!(
                "{descriptor_format} = OpBitFieldUExtract %uint {d3} {c12} {c7}"
            ));
            let z = self.cu(0);
            self.emit(format!(
                "{bound} = OpINotEqual %bool {descriptor_format} {z}"
            ));
            self.emit(format!("{accessible} = OpLogicalAnd %bool {in_b} {bound}"));
            in_b = accessible;
            self.cu(code)
        } else {
            let fmt = self.tmp();
            self.emit(format!("{fmt} = OpBitFieldUExtract %uint {d3} {c12} {c7}"));
            fmt
        };
        let [alo, bsh, al64, aligned, b3] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{alo} = OpUConvert %uint {addr}"));
        let c3 = self.cu(3);
        self.emit(format!("{b3} = OpBitwiseAnd %uint {alo} {c3}"));
        let c8 = self.cu(8);
        self.emit(format!("{bsh} = OpIMul %uint {b3} {c8}"));
        self.emit(format!("{al64} = OpUConvert %ulong {b3}"));
        self.emit(format!("{aligned} = OpISub %ulong {addr} {al64}"));
        let c0 = self.cu(0);
        let c1 = self.cu(1);
        let need = if let Some(code) = fixed {
            let (size, _, _) = format(code).expect("an MTBUF format in FORMATS");
            let (sum, need) = (self.tmp(), self.tmp());
            let cs = self.cu(size + 3);
            self.emit(format!("{sum} = OpIAdd %uint {b3} {cs}"));
            let c2 = self.cu(2);
            self.emit(format!("{need} = OpShiftRightLogical %uint {sum} {c2}"));
            need
        } else {
            let size = self.fmt_size_of(&fmt);
            let [known, sum, sum3, n2, need] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{known} = OpINotEqual %bool {size} {c0}"));
            self.emit(format!("{sum} = OpIAdd %uint {b3} {size}"));
            self.emit(format!("{sum3} = OpIAdd %uint {sum} {c3}"));
            let c2 = self.cu(2);
            self.emit(format!("{n2} = OpShiftRightLogical %uint {sum3} {c2}"));
            self.emit(format!("{need} = OpSelect %uint {known} {n2} {c1}"));
            need
        };
        let cond = self.tmp();
        let act = self.active_b();
        self.emit(format!("{cond} = OpLogicalAnd %bool {act} {in_b}"));
        let lbl_do = format!("{}_do", self.tmp());
        let lbl_end = format!("{}_end", self.tmp());
        let pre = self.current_label_placeholder()?;
        self.emit(format!("OpSelectionMerge {lbl_end} None"));
        self.emit(format!("OpBranchConditional {cond} {lbl_do} {lbl_end}"));
        self.emit(format!("{lbl_do} = OpLabel"));
        let ptr = self.tmp();
        let host = self.host_addr(&aligned);
        self.emit(format!("{ptr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));
        let mut loaded = Vec::new();
        for i in 0..5 {
            let (ok, idx, v) = (self.tmp(), self.tmp(), self.tmp());
            let ci = self.cu(i);
            self.emit(format!("{ok} = OpULessThan %bool {ci} {need}"));
            self.emit(format!("{idx} = OpSelect %uint {ok} {ci} {c0}"));
            let p = self.buf_dword_ptr(&ptr, &host, None, &idx, i == 0, false);
            self.emit(format!("{v} = OpLoad %uint {p} Aligned 4"));
            loaded.push(v);
        }
        self.emit(format!("OpBranch {lbl_end}"));
        self.emit(format!("{lbl_end} = OpLabel"));
        let mut words = Vec::new();
        for v_do in &loaded {
            let v = self.tmp();
            self.emit(format!("{v} = OpPhi %uint {v_do} {lbl_do} {c0} {pre}"));
            words.push(v);
        }
        let mut packed = Vec::new();
        for i in 0..4 {
            let [w0s, w1sh0, w1sh, w1s, nz, merged, bw] = std::array::from_fn(|_| self.tmp());
            let (wi, wn) = (words[i].clone(), words[i + 1].clone());
            self.emit(format!("{w0s} = OpShiftRightLogical %uint {wi} {bsh}"));
            let c32 = self.cu(32);
            self.emit(format!("{w1sh0} = OpISub %uint {c32} {bsh}"));
            let c31 = self.cu(31);
            self.emit(format!("{w1sh} = OpBitwiseAnd %uint {w1sh0} {c31}"));
            self.emit(format!("{w1s} = OpShiftLeftLogical %uint {wn} {w1sh}"));
            self.emit(format!("{nz} = OpINotEqual %bool {bsh} {c0}"));
            self.emit(format!("{merged} = OpBitwiseOr %uint {w0s} {w1s}"));
            self.emit(format!("{bw} = OpSelect %uint {nz} {merged} {wi}"));
            packed.push(bw);
        }
        let comps = if let Some(code) = fixed {
            // MTBUF takes its identity selectors (X000 ... XYZW) from the instruction too.
            let comps = self.decode_format(&packed, code, true);
            let n = format(code).expect("FORMATS").2.len() as u32;
            d3 = self.cu((0..n).map(|c| (4 + c) << (3 * c)).sum());
            comps
        } else {
            self.format_decode_call(&fmt, &packed)
        };
        let (grp, bit) = (self.tmp(), self.tmp());
        let mut fmask = self.cu(0);
        let c5 = self.cu(5);
        self.emit(format!("{grp} = OpShiftRightLogical %uint {fmt} {c5}"));
        let c31 = self.cu(31);
        self.emit(format!("{bit} = OpBitwiseAnd %uint {fmt} {c31}"));
        for (g_idx, mask_val) in FLOAT_FMT_MASKS.iter().enumerate() {
            let (eq, nxt) = (self.tmp(), self.tmp());
            let cg = self.cu(g_idx as u32);
            self.emit(format!("{eq} = OpIEqual %bool {grp} {cg}"));
            let cm = self.cu(*mask_val);
            self.emit(format!("{nxt} = OpSelect %uint {eq} {cm} {fmask}"));
            fmask = nxt;
        }
        let (fsh, fbit, is_int_fmt) = (self.tmp(), self.tmp(), self.tmp());
        self.emit(format!("{fsh} = OpShiftRightLogical %uint {fmask} {bit}"));
        self.emit(format!("{fbit} = OpBitwiseAnd %uint {fsh} {c1}"));
        self.emit(format!("{is_int_fmt} = OpIEqual %bool {fbit} {c0}"));
        let mut is_signed = "%false".to_string();
        if d16 {
            for &(code_v, _, ref kind, _) in FORMATS {
                if matches!(kind, FmtKind::I32 | FmtKind::Sint) {
                    let (e, signed) = (self.tmp(), self.tmp());
                    let cv = self.cu(code_v);
                    self.emit(format!("{e} = OpIEqual %bool {fmt} {cv}"));
                    self.emit(format!("{signed} = OpLogicalOr %bool {is_signed} {e}"));
                    is_signed = signed;
                }
            }
        }
        let dst1 = self.tmp();
        let f1 = self.cu(0x3F80_0000);
        self.emit(format!("{dst1} = OpSelect %uint {is_int_fmt} {c1} {f1}"));
        let mut bounded = Vec::new();
        for comp in &comps {
            let cb = self.tmp();
            self.emit(format!("{cb} = OpSelect %uint {in_b} {comp} {c0}"));
            bounded.push(cb);
        }
        let mut outs = Vec::new();
        for c in 0..ncomp {
            let sel = self.tmp();
            let cs = self.cu(3 * c);
            self.emit(format!("{sel} = OpBitFieldUExtract %uint {d3} {cs} {c3}"));
            let mut r = self.cu(0);
            for (code_v, src) in [
                (1, &dst1),
                (4, &bounded[0]),
                (5, &bounded[1]),
                (6, &bounded[2]),
                (7, &bounded[3]),
            ] {
                let (e, s) = (self.tmp(), self.tmp());
                let cv = self.cu(code_v);
                self.emit(format!("{e} = OpIEqual %bool {sel} {cv}"));
                self.emit(format!("{s} = OpSelect %uint {e} {src} {r}"));
                r = s;
            }
            if d16 {
                outs.push(r);
            } else {
                self.dst(&Operand::vgpr(vd + c), &r)?;
            }
        }
        if d16 {
            let int_half = |g: &mut Self, word: &str| {
                let unsigned = g.saturate_int16(word, false);
                let signed = g.saturate_int16(word, true);
                let half = g.tmp();
                g.emit(format!("{half} = OpSelect %uint {is_signed} {signed} {unsigned}"));
                half
            };
            let (mut is_norm, mut is_f32) = ("%false".to_string(), "%false".to_string());
            for &(code_v, _, ref kind, _) in FORMATS {
                if matches!(kind, FmtKind::Unorm | FmtKind::Snorm | FmtKind::F32)
                    && fixed.is_none_or(|f| f == code_v)
                {
                    let (e, o) = (self.tmp(), self.tmp());
                    let cv = self.cu(code_v);
                    self.emit(format!("{e} = OpIEqual %bool {fmt} {cv}"));
                    let f32k = matches!(kind, FmtKind::F32);
                    let acc = if f32k { &is_f32 } else { &is_norm };
                    self.emit(format!("{o} = OpLogicalOr %bool {acc} {e}"));
                    if f32k {
                        is_f32 = o;
                    } else {
                        is_norm = o;
                    }
                }
            }
            let mut i = 0;
            while i < outs.len() {
                let dest = vd + (i / 2) as u32;
                let lo = outs[i].clone();
                let il = int_half(self, &lo);
                let r = self.tmp();
                if i + 1 == outs.len() {
                    let fl = self.d16_norm_f16(&lo, &is_norm, Some(&is_f32));
                    self.emit(format!("{r} = OpSelect %uint {is_int_fmt} {il} {fl}"));
                    self.write_lo16_vgpr(dest, &r)?;
                    i += 2;
                    continue;
                }
                let hi = outs[i + 1].clone();
                let (ph, fh_s) = (self.tmp(), self.tmp());
                let h = self.d16_norm_f16(&hi, &is_norm, Some(&is_f32));
                let c16 = self.cu(16);
                self.emit(format!("{fh_s} = OpShiftLeftLogical %uint {h} {c16}"));
                let l = self.d16_norm_f16(&lo, &is_norm, Some(&is_f32));
                self.emit(format!("{ph} = OpBitwiseOr %uint {l} {fh_s}"));
                let (ih, pi) = (self.tmp(), self.tmp());
                let high_half = int_half(self, &hi);
                self.emit(format!("{ih} = OpShiftLeftLogical %uint {high_half} {c16}"));
                self.emit(format!("{pi} = OpBitwiseOr %uint {il} {ih}"));
                self.emit(format!("{r} = OpSelect %uint {is_int_fmt} {pi} {ph}"));
                self.dst(&Operand::vgpr(dest), &r)?;
                i += 2;
            }
        }
        Ok(())
    }
}
