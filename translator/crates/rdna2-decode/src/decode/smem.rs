//! Scalar memory (SMEM).
//!
//! Dword 0: `sbase` 5:0 (in register pairs), `sdata` 12:6, `dlc` 14, `glc` 16, `op` 25:18.
//! Dword 1: `offset` 20:0, `soffset` 31:25 (125, `null`, when unused).

use super::{find, operands, DecodeError, Words};
use crate::encoding::{bit, bits, Encoding};
use crate::instruction::{Form, Instruction, Modifiers};
use crate::operand::Value;
use crate::tables::{self, Field};

/// Decodes an SMEM instruction. The `Offset` operand holds the immediate; the scalar offset register is in
/// [`Modifiers::Smem`], and the printer combines the two the way LLVM does.
pub(super) fn decode(w: &Words<'_>) -> Result<Instruction, DecodeError> {
    let (w0, w1) = (w.get(0)?, w.get(1)?);
    let opcode = bits(w0, 18, 8);
    let info = find(tables::SMEM, Encoding::Smem, opcode, w, 8)?;
    let ops = operands(info, |slot| match slot.field {
        Field::Sdata => Value::from_source(bits(w0, 6, 7), slot.regs),
        Field::SdataImm => Value::Imm(bits(w0, 6, 7)),
        Field::Sbase => Value::from_source(bits(w0, 0, 6) * 2, slot.regs),
        _ => Value::Imm(bits(w1, 0, 21)),
    });
    Ok(Instruction {
        encoding: Encoding::Smem,
        opcode: opcode as u16,
        info,
        size: 8,
        form: Form::Plain,
        operands: ops,
        mods: Modifiers::Smem {
            glc: bit(w0, 16),
            dlc: bit(w0, 14),
            soffset: bits(w1, 25, 7) as u8,
        },
    })
}
