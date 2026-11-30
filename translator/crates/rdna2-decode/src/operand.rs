//! Operands: registers, special registers, constants and the source modifiers applied to them.

use crate::tables::Ty;

/// A special scalar register or read-only source, by the name LLVM gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Special {
    /// SGPR 106.
    VccLo,
    /// SGPR 107.
    VccHi,
    /// SGPRs 106..107.
    Vcc,
    /// SGPR 124.
    M0,
    /// SGPR 125: reads as zero, writes are discarded.
    Null,
    /// SGPR 126.
    ExecLo,
    /// SGPR 127.
    ExecHi,
    /// SGPRs 126..127.
    Exec,
    /// Source 235: the LDS aperture base.
    SharedBase,
    /// Source 236: the LDS aperture limit.
    SharedLimit,
    /// Source 237: the scratch aperture base.
    PrivateBase,
    /// Source 238: the scratch aperture limit.
    PrivateLimit,
    /// Source 239.
    PopsExitingWaveId,
    /// Source 251: VCC is zero.
    Vccz,
    /// Source 252: EXEC is zero.
    Execz,
    /// Source 253: the SCC bit.
    Scc,
    /// Source 254: LDS direct read.
    LdsDirect,
}

impl Special {
    /// The name LLVM prints.
    pub fn name(self) -> &'static str {
        match self {
            Self::VccLo => "vcc_lo",
            Self::VccHi => "vcc_hi",
            Self::Vcc => "vcc",
            Self::M0 => "m0",
            Self::Null => "null",
            Self::ExecLo => "exec_lo",
            Self::ExecHi => "exec_hi",
            Self::Exec => "exec",
            Self::SharedBase => "src_shared_base",
            Self::SharedLimit => "src_shared_limit",
            Self::PrivateBase => "src_private_base",
            Self::PrivateLimit => "src_private_limit",
            Self::PopsExitingWaveId => "src_pops_exiting_wave_id",
            Self::Vccz => "src_vccz",
            Self::Execz => "src_execz",
            Self::Scc => "src_scc",
            Self::LdsDirect => "src_lds_direct",
        }
    }
}

/// What an operand names.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Value {
    /// `count` SGPRs from `index` (0..=107; a range may run into VCC, which LLVM cannot print).
    Sgpr {
        /// First register.
        index: u8,
        /// Number of registers.
        count: u8,
    },
    /// `count` VGPRs from `index`.
    Vgpr {
        /// First register.
        index: u8,
        /// Number of registers.
        count: u8,
    },
    /// `count` trap temporaries from `index`.
    Ttmp {
        /// First register.
        index: u8,
        /// Number of registers.
        count: u8,
    },
    /// A special register or read-only source.
    Special(Special),
    /// An inline constant, by its source code: 128..=192 are 0..64, 193..=208 are -1..-16, 240..=248 are
    /// 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0 and 1/(2*pi) in the operand's float type.
    Inline(u8),
    /// A 32-bit literal dword following the instruction.
    Literal(u32),
    /// An immediate field of the instruction (offsets, SOPK/SOPP immediates, SMEM immediate data).
    Imm(u32),
    /// Non-contiguous image address VGPRs (MIMG NSA).
    VgprList(Vec<u8>),
    /// An interpolation attribute channel (`attr3.y`).
    Attr {
        /// Attribute number.
        index: u8,
        /// Channel 0..=3 (x, y, z, w).
        chan: u8,
    },
    /// `off`: an unused address operand.
    Off,
    /// An operand the opcode implies, printed verbatim.
    Fixed(&'static str),
    /// A `v_interp_mov` parameter other than p10/p20/p0 (LLVM prints `invalid_param_N`).
    InvalidParam(u8),
    /// A reserved source code (209..=234, 249, 250, or 255 without a literal): the word is not an instruction.
    Reserved(u16),
}

impl Value {
    /// Decodes an 8-bit scalar or 9-bit vector-ALU source field naming `count` registers.
    ///
    /// Codes 249 (SDWA), 250 (DPP), 233 and 234 (DPP8) and 255 (literal) are resolved by the caller; here they
    /// decode as `Imm(code)`.
    ///
    /// SGPR and TTMP tuples are aligned down as LLVM's decoder (and the hardware) reads them: pairs to an even
    /// register, larger tuples to a multiple of four.
    pub fn from_source(code: u32, count: u8) -> Self {
        let code = match (code, count) {
            (0..=123, 2) => code & !1,
            (0..=123, 3..) => code & !3,
            // m0 and exec_hi have no 64-bit form: LLVM rejects the word.
            (124 | 127, 2..) => return Value::Reserved(code as u16),
            _ => code,
        };
        match code {
            106 if count == 1 => Value::Special(Special::VccLo),
            107 if count == 1 => Value::Special(Special::VccHi),
            106 if count == 2 => Value::Special(Special::Vcc),
            0..=107 => Value::Sgpr {
                index: code as u8,
                count,
            },
            108..=123 => Value::Ttmp {
                index: (code - 108) as u8,
                count,
            },
            124 => Value::Special(Special::M0),
            125 => Value::Special(Special::Null),
            126 if count == 2 => Value::Special(Special::Exec),
            126 => Value::Special(Special::ExecLo),
            127 => Value::Special(Special::ExecHi),
            128..=208 | 240..=248 => Value::Inline(code as u8),
            235 => Value::Special(Special::SharedBase),
            236 => Value::Special(Special::SharedLimit),
            237 => Value::Special(Special::PrivateBase),
            238 => Value::Special(Special::PrivateLimit),
            239 => Value::Special(Special::PopsExitingWaveId),
            251 => Value::Special(Special::Vccz),
            252 => Value::Special(Special::Execz),
            253 => Value::Special(Special::Scc),
            254 => Value::Special(Special::LdsDirect),
            256..=511 => Value::Vgpr {
                index: (code - 256) as u8,
                count,
            },
            _ => Value::Reserved(code as u16),
        }
    }

    /// A VGPR field.
    pub fn vgpr(index: u32, count: u8) -> Self {
        Value::Vgpr {
            index: index as u8,
            count,
        }
    }

    /// The integer an inline constant code stands for, if it is an integer one.
    pub fn inline_int(code: u8) -> Option<i64> {
        match code {
            128..=192 => Some(i64::from(code) - 128),
            193..=208 => Some(192 - i64::from(code)),
            _ => None,
        }
    }
}

/// Source modifiers: VOP3 `neg`/`abs`, SDWA `sext`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SrcMods {
    /// Negate (float sign flip).
    pub neg: bool,
    /// Absolute value.
    pub abs: bool,
    /// SDWA: sign-extend the selected integer bits.
    pub sext: bool,
}

/// One operand of a decoded instruction.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Operand {
    /// What it names.
    pub value: Value,
    /// How a constant in it is typed (`Ty::None` for register-only fields).
    pub ty: Ty,
    /// Source modifiers.
    pub mods: SrcMods,
}

impl Operand {
    /// An operand without modifiers.
    pub fn new(value: Value, ty: Ty) -> Self {
        Self {
            value,
            ty,
            mods: SrcMods::default(),
        }
    }

    /// True if the operand is a constant (inline or literal).
    pub fn is_constant(&self) -> bool {
        matches!(self.value, Value::Inline(_) | Value::Literal(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_codes() {
        assert_eq!(Value::from_source(5, 1), Value::Sgpr { index: 5, count: 1 });
        assert_eq!(Value::from_source(106, 2), Value::Special(Special::Vcc));
        assert_eq!(
            Value::from_source(104, 4),
            Value::Sgpr {
                index: 104,
                count: 4
            }
        );
        assert_eq!(Value::from_source(126, 2), Value::Special(Special::Exec));
        assert_eq!(Value::from_source(124, 1), Value::Special(Special::M0));
        assert_eq!(
            Value::from_source(110, 2),
            Value::Ttmp { index: 2, count: 2 }
        );
        assert_eq!(Value::from_source(0x80, 1), Value::Inline(0x80));
        assert_eq!(
            Value::from_source(0x114, 2),
            Value::Vgpr {
                index: 20,
                count: 2
            }
        );
        assert_eq!(Value::from_source(253, 1), Value::Special(Special::Scc));
    }

    #[test]
    fn vcc_halves() {
        assert_eq!(Value::from_source(106, 1), Value::Special(Special::VccLo));
        assert_eq!(Value::from_source(107, 1), Value::Special(Special::VccHi));
    }

    #[test]
    fn inline_integers() {
        assert_eq!(Value::inline_int(128), Some(0));
        assert_eq!(Value::inline_int(192), Some(64));
        assert_eq!(Value::inline_int(193), Some(-1));
        assert_eq!(Value::inline_int(208), Some(-16));
        assert_eq!(Value::inline_int(242), None);
    }
}
