//! PL6 (Q3) RC_E5_STORAGE=1: storage access to a GFX10 5_9_9_9 (R9G9B9E5_SHAREDEXP) image. Vulkan has no
//! E5B9G9R9 storage format, so the runtime keeps such a target as an R32_UINT image and, with PROJECTL6_E5_STORAGE, puts
//! that view at the uint storage binding of the T#. An `image_store` whose T# FORMAT is 5_9_9_9 packs its RGB into
//! the shared-exponent word and writes it through the uint view; a storage read (`image_load` glc) loads the word
//! and unpacks it. Sampled reads keep the float sampled view (E5B9G9R9). Unset: no module changes.
//!
//! The packing is the runtime's `rgb9e5_pack` (EXT_texture_shared_exponent, N = 9, B = 15): each channel clamped to
//! [0, 65408] (NaN to 0), exponent max(-16, floor(log2(max))) + 16 from the float bits, mantissas floor(c * 2^(24 -
//! exp) + 0.5), the exponent raised by one when the largest channel rounds to 512. [`pack_ref`] is the same steps on
//! the CPU, for the tests.

use super::Gen;

/// The GFX10 FORMAT code of 5_9_9_9_FLOAT (`data/gfx10_formats.json`).
pub const FORMAT_5_9_9_9: u32 = 132;

/// RC_E5_STORAGE=1.
pub fn enabled() -> bool {
    pl6_env::var_os("RC_E5_STORAGE").is_some_and(|v| v == "1")
}

/// The packing on the CPU, step for step as [`Gen::e5_pack`] emits it.
pub fn pack_ref(r: f32, g: f32, b: f32) -> u32 {
    let clamp = |v: f32| if v > 0.0 { v.min(65408.0) } else { 0.0 };
    let (rc, gc, bc) = (clamp(r), clamp(g), clamp(b));
    let maxc = rc.max(gc).max(bc);
    let exp_p = (maxc.to_bits() >> 23).max(111) - 111;
    let mut mult = f32::from_bits((151 - exp_p) << 23);
    let round = |v: f32| (v + 0.5) as u32;
    let mut exp_s = exp_p;
    if round(maxc * mult) == 512 {
        exp_s += 1;
        mult *= 0.5;
    }
    round(rc * mult) | round(gc * mult) << 9 | round(bc * mult) << 18 | exp_s << 27
}

/// The unpacking on the CPU, as [`Gen::e5_unpack`] emits it.
pub fn unpack_ref(w: u32) -> [f32; 3] {
    let scale = f32::from_bits(((w >> 27) + 103) << 23);
    [0, 9, 18].map(|s| (w >> s & 0x1ff) as f32 * scale)
}

impl Gen {
    /// `%bool`: T# word 1 FORMAT is 5_9_9_9.
    pub(super) fn fmt_is_e5(&mut self, word1: &str) -> String {
        let (fmt, is) = (self.tmp(), self.tmp());
        let (c20, c9, k) = (self.cu(20), self.cu(9), self.cu(FORMAT_5_9_9_9));
        self.emit(format!("{fmt} = OpBitFieldUExtract %uint {word1} {c20} {c9}"));
        self.emit(format!("{is} = OpIEqual %bool {fmt} {k}"));
        is
    }

    /// The RGB9E5 word of three `%float` channels (`pack_ref`).
    pub(super) fn e5_pack(&mut self, rgb: [&str; 3]) -> String {
        let (zero, top) = (self.fconst(0.0), self.fconst(65408.0));
        let ch: Vec<String> = rgb
            .iter()
            .map(|v| {
                let (pos, lo, c) = (self.tmp(), self.tmp(), self.tmp());
                self.emit(format!("{pos} = OpFOrdGreaterThan %bool {v} {zero}"));
                self.emit(format!("{lo} = OpExtInst %float %glsl FMin {v} {top}"));
                self.emit(format!("{c} = OpSelect %float {pos} {lo} {zero}"));
                c
            })
            .collect();
        let (m1, maxc) = (self.tmp(), self.tmp());
        self.emit(format!("{m1} = OpExtInst %float %glsl FMax {} {}", ch[0], ch[1]));
        self.emit(format!("{maxc} = OpExtInst %float %glsl FMax {m1} {}", ch[2]));
        let [bits, biased, bmax, exp_p, e, mb, mult] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{bits} = OpBitcast %uint {maxc}"));
        let c23 = self.cu(23);
        self.emit(format!("{biased} = OpShiftRightLogical %uint {bits} {c23}"));
        let c111 = self.cu(111);
        self.emit(format!("{bmax} = OpExtInst %uint %glsl UMax {biased} {c111}"));
        self.emit(format!("{exp_p} = OpISub %uint {bmax} {c111}"));
        let c151 = self.cu(151);
        self.emit(format!("{e} = OpISub %uint {c151} {exp_p}"));
        self.emit(format!("{mb} = OpShiftLeftLogical %uint {e} {c23}"));
        self.emit(format!("{mult} = OpBitcast %float {mb}"));
        let half = self.fconst(0.5);
        let round = |g: &mut Gen, v: &str, m: &str| {
            let (p, a, u) = (g.tmp(), g.tmp(), g.tmp());
            g.emit(format!("{p} = OpFMul %float {v} {m}"));
            g.emit(format!("{a} = OpFAdd %float {p} {half}"));
            g.emit(format!("{u} = OpConvertFToU %uint {a}"));
            u
        };
        let maxs = round(self, &maxc, &mult);
        let [carry, one, exp_s, m2, mult2] = std::array::from_fn(|_| self.tmp());
        let c512 = self.cu(512);
        self.emit(format!("{carry} = OpIEqual %bool {maxs} {c512}"));
        let (c1, c0) = (self.cu(1), self.cu(0));
        self.emit(format!("{one} = OpSelect %uint {carry} {c1} {c0}"));
        self.emit(format!("{exp_s} = OpIAdd %uint {exp_p} {one}"));
        self.emit(format!("{m2} = OpFMul %float {mult} {half}"));
        self.emit(format!("{mult2} = OpSelect %float {carry} {m2} {mult}"));
        let mut word = self.tmp();
        let c27 = self.cu(27);
        self.emit(format!("{word} = OpShiftLeftLogical %uint {exp_s} {c27}"));
        for (k, c) in ch.iter().enumerate() {
            let m = round(self, c, &mult2);
            let (sh, w) = (self.tmp(), self.tmp());
            let cs = self.cu(9 * k as u32);
            self.emit(format!("{sh} = OpShiftLeftLogical %uint {m} {cs}"));
            self.emit(format!("{w} = OpBitwiseOr %uint {word} {sh}"));
            word = w;
        }
        word
    }

    /// The three `%float` channels of an RGB9E5 word (`unpack_ref`): mantissa * 2^(exp - 24).
    pub(super) fn e5_unpack(&mut self, w: &str) -> [String; 3] {
        let [e, eb, sb, scale] = std::array::from_fn(|_| self.tmp());
        let (c27, c103, c23) = (self.cu(27), self.cu(103), self.cu(23));
        self.emit(format!("{e} = OpShiftRightLogical %uint {w} {c27}"));
        self.emit(format!("{eb} = OpIAdd %uint {e} {c103}"));
        self.emit(format!("{sb} = OpShiftLeftLogical %uint {eb} {c23}"));
        self.emit(format!("{scale} = OpBitcast %float {sb}"));
        [0u32, 9, 18].map(|s| {
            let (m, f, r) = (self.tmp(), self.tmp(), self.tmp());
            let (cs, c9) = (self.cu(s), self.cu(9));
            self.emit(format!("{m} = OpBitFieldUExtract %uint {w} {cs} {c9}"));
            self.emit(format!("{f} = OpConvertUToF %float {m}"));
            self.emit(format!("{r} = OpFMul %float {f} {scale}"));
            r
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{pack_ref, unpack_ref};

    #[test]
    fn known_words() {
        assert_eq!(pack_ref(1.0, 1.0, 1.0), 0x8402_0100);
        assert_eq!(pack_ref(65408.0, 0.0, 0.0), 0xf800_01ff);
        assert_eq!(pack_ref(1e6, f32::INFINITY, -1.0), 0xf803_ffff);
        assert_eq!(pack_ref(0.0001, 0.0, 0.0), 0x1000_01a3);
        let w = pack_ref(0.02, 0.0, 0.0);
        assert_eq!(w >> 27, 10);
        // 0.02 * 2^14 = 327.68: rounds to 328, as rgb9e5_pack does.
        assert_eq!(w & 0x1ff, 328);
        assert_eq!(pack_ref(f32::NAN, 0.0, 0.0), 0);
        assert_eq!(pack_ref(0.0, 0.0, 0.0), 0);
    }

    #[test]
    fn carry_raises_the_exponent() {
        // 511.75 * 2^0 rounds to 512 at exp 24: exp 25, mantissa 256.
        let w = pack_ref(511.75, 0.0, 0.0);
        assert_eq!((w >> 27, w & 0x1ff), (25, 256));
    }

    #[test]
    fn round_trip_within_one_mantissa_step() {
        // 1e-4 .. 6e4, log spaced: unpack(pack(v)) is within one mantissa step 2^(exp - 24) of v (half a step from
        // the rounding, a whole one where the 512 carry halves the scale), and pack(unpack(w)) gives w back.
        let mut v = 1e-4f32;
        while v <= 6e4 {
            for rgb in [[v, 0.0, 0.0], [0.0, v, 0.0], [v, v * 0.5, v * 0.25]] {
                let w = pack_ref(rgb[0], rgb[1], rgb[2]);
                let step = f32::from_bits(((w >> 27) + 103) << 23);
                let u = unpack_ref(w);
                for c in 0..3 {
                    assert!((u[c] - rgb[c]).abs() <= step, "{rgb:?} -> {w:#x} -> {u:?}");
                }
                assert_eq!(pack_ref(u[0], u[1], u[2]), w, "{rgb:?}");
            }
            v *= 1.01;
        }
    }

    #[test]
    fn unpack_inverts_pack_on_representable_values() {
        for &(r, g, b) in &[(1.0f32, 0.5, 0.25), (0.0001, 2.0, 300.0), (65408.0, 0.0, 1.0)] {
            let w = pack_ref(r, g, b);
            assert_eq!(pack_ref(unpack_ref(w)[0], unpack_ref(w)[1], unpack_ref(w)[2]), w);
        }
        assert_eq!(unpack_ref(0x8402_0100), [1.0, 1.0, 1.0]);
    }
}
