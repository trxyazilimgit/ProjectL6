//! Decoding one instruction from machine code.
//!
//! [`decode`] classifies the first dword ([`Encoding::of`]), finds the opcode in its table and reads the operands
//! the table lists. Instruction lengths follow the gfx10 rules: 4 or 8 bytes by encoding, plus a literal dword when
//! a source field is 255 (and always for `v_madmk`/`v_madak`/`v_fmamk`/`v_fmaak` and `s_setreg_imm32_b32`), plus
//! the SDWA/DPP dword of VOP1/VOP2/VOPC, plus MIMG NSA address dwords. The length rules match `insn_len` in the
//! ProjectL6 scratch tool `disasm_blob.py`, which re-anchored llvm-mc listings on instruction boundaries.

mod ds;
mod export;
mod flat;
mod image;
mod interp;
mod mubuf;
mod scalar;
mod smem;
mod vop;
mod vop3;

use crate::encoding::Encoding;
use crate::instruction::Instruction;
use crate::operand::{Operand, Value};
use crate::tables::{Field, OpInfo, Slot};
use std::fmt;

/// Why an instruction could not be decoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// The code ends inside the instruction.
    Truncated {
        /// Offset of the instruction.
        pc: usize,
    },
    /// The first dword is in a reserved encoding.
    UnknownEncoding {
        /// Offset of the instruction.
        pc: usize,
        /// The first dword.
        word: u32,
    },
    /// An operand field holds a reserved source code: the word is data, not an instruction.
    ReservedOperand {
        /// Offset of the instruction.
        pc: usize,
        /// The encoding.
        encoding: Encoding,
        /// The source code.
        code: u16,
    },
    /// The opcode is not one this decoder (or LLVM) knows in this encoding.
    UnknownOpcode {
        /// Offset of the instruction.
        pc: usize,
        /// The encoding.
        encoding: Encoding,
        /// The opcode field value.
        opcode: u16,
        /// The instruction's length by the encoding rules, so a caller can step over it.
        size: usize,
    },
}

impl DecodeError {
    /// Offset of the instruction that failed.
    pub fn pc(&self) -> usize {
        match *self {
            Self::Truncated { pc }
            | Self::UnknownEncoding { pc, .. }
            | Self::ReservedOperand { pc, .. }
            | Self::UnknownOpcode { pc, .. } => pc,
        }
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { pc } => write!(f, "code ends inside the instruction at 0x{pc:x}"),
            Self::UnknownEncoding { pc, word } => {
                write!(f, "reserved encoding at 0x{pc:x} ({word:08x})")
            }
            Self::ReservedOperand { pc, encoding, code } => {
                write!(f, "reserved {encoding} source code {code} at 0x{pc:x}")
            }
            Self::UnknownOpcode {
                pc,
                encoding,
                opcode,
                ..
            } => {
                write!(f, "unknown {encoding} opcode 0x{opcode:x} at 0x{pc:x}")
            }
        }
    }
}

impl std::error::Error for DecodeError {}

/// Little-endian dwords of the code from one instruction's offset.
#[derive(Clone, Copy)]
pub(crate) struct Words<'a> {
    code: &'a [u8],
    pc: usize,
}

impl<'a> Words<'a> {
    /// Dword `i` of the instruction, or a truncation error.
    pub(crate) fn get(&self, i: usize) -> Result<u32, DecodeError> {
        let at = self.pc + 4 * i;
        self.code
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .ok_or(DecodeError::Truncated { pc: self.pc })
    }

    /// The instruction's offset.
    pub(crate) fn pc(&self) -> usize {
        self.pc
    }
}

/// Decodes the instruction at byte offset `pc` of `code`.
pub fn decode(code: &[u8], pc: usize) -> Result<Instruction, DecodeError> {
    let w = Words { code, pc };
    let w0 = w.get(0)?;
    let encoding = Encoding::of(w0).ok_or(DecodeError::UnknownEncoding { pc, word: w0 })?;
    let ins = match encoding {
        Encoding::Sop2 | Encoding::Sopk | Encoding::Sop1 | Encoding::Sopc | Encoding::Sopp => {
            scalar::decode(encoding, &w)
        }
        Encoding::Smem => smem::decode(&w),
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc => vop::decode(encoding, &w),
        Encoding::Vop3 => vop3::decode_vop3(&w),
        Encoding::Vop3p => vop3::decode_vop3p(&w),
        Encoding::Vintrp => interp::decode(&w),
        Encoding::Ds => ds::decode(&w),
        Encoding::Mubuf | Encoding::Mtbuf => mubuf::decode(encoding, &w),
        Encoding::Mimg => image::decode(&w),
        Encoding::Flat => flat::decode(&w),
        Encoding::Exp => export::decode(&w),
    }?;
    if let Some(code) = ins.operands.iter().find_map(|o| match o.value {
        Value::Reserved(c) => Some(c),
        _ => None,
    }) {
        return Err(DecodeError::ReservedOperand { pc, encoding, code });
    }
    Ok(ins)
}

/// The opcode's table entry, or an [`DecodeError::UnknownOpcode`] that still gives the instruction's size.
pub(crate) fn find(
    table: &'static [OpInfo],
    encoding: Encoding,
    opcode: u32,
    w: &Words<'_>,
    size: usize,
) -> Result<&'static OpInfo, DecodeError> {
    // gfx103x opcodes the generated (gfx1013) tables lack: empty slots on gfx1013 (tables::extra).
    let extra: &'static [OpInfo] = match encoding {
        Encoding::Vop2 => crate::tables::VOP2_GFX103,
        Encoding::Vop3p => crate::tables::VOP3P_GFX103,
        _ => &[],
    };
    crate::tables::lookup(table, opcode as u16)
        .or_else(|| crate::tables::lookup(extra, opcode as u16))
        .ok_or(DecodeError::UnknownOpcode {
        pc: w.pc(),
        encoding,
        opcode: opcode as u16,
        size,
    })
}

/// Builds the operands of `info` in its printed order, asking `value` for each field.
pub(crate) fn operands(info: &OpInfo, mut value: impl FnMut(&Slot) -> Value) -> Vec<Operand> {
    info.operands
        .iter()
        .map(|slot| match slot.field {
            Field::Fixed(text) => Operand::new(Value::Fixed(text), slot.ty),
            _ => Operand::new(value(slot), slot.ty),
        })
        .collect()
}

/// A source field's value: the literal dword for code 255, else [`Value::from_source`].
pub(crate) fn source(code: u32, regs: u8, literal: Option<u32>) -> Value {
    match (code, literal) {
        (255, Some(lit)) => Value::Literal(lit),
        _ => Value::from_source(code, regs),
    }
}

#[cfg(test)]
mod tests;
