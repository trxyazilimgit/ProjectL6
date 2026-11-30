//! Instruction encodings and how to tell them apart from the first dword.
//!
//! The encoding is in the top bits of the first dword (RDNA2 ISA reference, "Microcode Formats"):
//!
//! | bits 31..       | encoding |
//! |-----------------|----------|
//! | `0`             | VOP2 (`0111111` VOP1, `0111110` VOPC) |
//! | `10` + 7-bit op | SOP2 (op < 0x60) |
//! | `1011`          | SOPK (op < 0x1d), else `101111101` SOP1, `101111110` SOPC, `101111111` SOPP |
//! | `110010`        | VINTRP |
//! | `110011`        | VOP3P |
//! | `110101`        | VOP3 (and VOP3B) |
//! | `110110`        | DS |
//! | `110111`        | FLAT / SCRATCH / GLOBAL |
//! | `111000`        | MUBUF |
//! | `111010`        | MTBUF |
//! | `111100`        | MIMG |
//! | `111101`        | SMEM |
//! | `111110`        | EXP |

use std::fmt;

/// An instruction encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Encoding {
    /// Scalar ALU, two sources.
    Sop2,
    /// Scalar ALU with a 16-bit immediate.
    Sopk,
    /// Scalar ALU, one source.
    Sop1,
    /// Scalar compare.
    Sopc,
    /// Scalar program control.
    Sopp,
    /// Scalar memory.
    Smem,
    /// Vector ALU, one source.
    Vop1,
    /// Vector ALU, two sources.
    Vop2,
    /// Vector compare.
    Vopc,
    /// Vector ALU, three sources (also VOP1/VOP2/VOPC in their 64-bit form).
    Vop3,
    /// Packed-math vector ALU.
    Vop3p,
    /// Parameter interpolation.
    Vintrp,
    /// Local/global data share.
    Ds,
    /// Untyped buffer memory.
    Mubuf,
    /// Typed buffer memory.
    Mtbuf,
    /// Image memory.
    Mimg,
    /// Flat, scratch and global memory.
    Flat,
    /// Export.
    Exp,
}

impl Encoding {
    /// Classifies an instruction by its first dword. `None` for the reserved encodings.
    pub fn of(w0: u32) -> Option<Self> {
        if w0 >> 31 == 0 {
            return Some(match w0 >> 25 {
                0x3f => Self::Vop1,
                0x3e => Self::Vopc,
                _ => Self::Vop2,
            });
        }
        if w0 >> 30 == 0b10 {
            return Some(match w0 >> 23 {
                0b1_0111_1101 => Self::Sop1,
                0b1_0111_1110 => Self::Sopc,
                0b1_0111_1111 => Self::Sopp,
                _ if w0 >> 28 == 0b1011 => Self::Sopk,
                _ => Self::Sop2,
            });
        }
        Some(match w0 >> 26 {
            0x32 => Self::Vintrp,
            0x33 => Self::Vop3p,
            0x35 => Self::Vop3,
            0x36 => Self::Ds,
            0x37 => Self::Flat,
            0x38 => Self::Mubuf,
            0x3a => Self::Mtbuf,
            0x3c => Self::Mimg,
            0x3d => Self::Smem,
            0x3e => Self::Exp,
            _ => return None,
        })
    }

    /// The encoding's size in bytes without a literal or NSA address dwords.
    pub fn base_size(self) -> usize {
        match self {
            Self::Sop2 | Self::Sopk | Self::Sop1 | Self::Sopc | Self::Sopp => 4,
            Self::Vop1 | Self::Vop2 | Self::Vopc | Self::Vintrp => 4,
            _ => 8,
        }
    }

    /// The short name used in reports (`SOP2`, `VOP3P`, ...).
    pub fn name(self) -> &'static str {
        match self {
            Self::Sop2 => "SOP2",
            Self::Sopk => "SOPK",
            Self::Sop1 => "SOP1",
            Self::Sopc => "SOPC",
            Self::Sopp => "SOPP",
            Self::Smem => "SMEM",
            Self::Vop1 => "VOP1",
            Self::Vop2 => "VOP2",
            Self::Vopc => "VOPC",
            Self::Vop3 => "VOP3",
            Self::Vop3p => "VOP3P",
            Self::Vintrp => "VINTRP",
            Self::Ds => "DS",
            Self::Mubuf => "MUBUF",
            Self::Mtbuf => "MTBUF",
            Self::Mimg => "MIMG",
            Self::Flat => "FLAT",
            Self::Exp => "EXP",
        }
    }
}

impl fmt::Display for Encoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Bits `lo..lo + len` of `w`.
#[inline]
pub(crate) const fn bits(w: u32, lo: u32, len: u32) -> u32 {
    (w >> lo) & ((1 << len) - 1)
}

/// Bit `n` of `w`.
#[inline]
pub(crate) const fn bit(w: u32, n: u32) -> bool {
    (w >> n) & 1 != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_each_encoding() {
        assert_eq!(Encoding::of(0xbfa0_0003), Some(Encoding::Sopp)); // s_inst_prefetch 0x3
        assert_eq!(Encoding::of(0xbe88_0309), Some(Encoding::Sop1)); // s_mov_b32 s8, s9
        assert_eq!(Encoding::of(0x8a0a_1e14), Some(Encoding::Sop2)); // s_sub_u32 s10, s20, s30
        assert_eq!(Encoding::of(0xb00a_1234), Some(Encoding::Sopk)); // s_movk_i32
        assert_eq!(Encoding::of(0xbf0a_1e14), Some(Encoding::Sopc));
        assert_eq!(Encoding::of(0x7e00_02f2), Some(Encoding::Vop1));
        assert_eq!(Encoding::of(0x7c00_0000), Some(Encoding::Vopc));
        assert_eq!(Encoding::of(0x3404_0484), Some(Encoding::Vop2));
        assert_eq!(Encoding::of(0xc80a_0802), Some(Encoding::Vintrp));
        assert_eq!(Encoding::of(0xd541_000a), Some(Encoding::Vop3));
        assert_eq!(Encoding::of(0xcc22_4017), Some(Encoding::Vop3p));
        assert_eq!(Encoding::of(0xf408_0204), Some(Encoding::Smem));
        assert_eq!(Encoding::of(0xf800_0000), Some(Encoding::Exp));
        assert_eq!(Encoding::of(0xe030_1040), Some(Encoding::Mubuf));
        assert_eq!(Encoding::of(0xe800_0000), Some(Encoding::Mtbuf));
        assert_eq!(Encoding::of(0xf080_0f08), Some(Encoding::Mimg));
        assert_eq!(Encoding::of(0xdc30_0000), Some(Encoding::Flat));
        assert_eq!(Encoding::of(0xd800_0000), Some(Encoding::Ds));
        assert_eq!(Encoding::of(0xe400_0000), None);
    }

    #[test]
    fn bit_helpers() {
        assert_eq!(bits(0xabcd_1234, 8, 8), 0x12);
        assert!(bit(0x8000_0000, 31));
        assert!(!bit(0x7fff_ffff, 31));
    }
}
