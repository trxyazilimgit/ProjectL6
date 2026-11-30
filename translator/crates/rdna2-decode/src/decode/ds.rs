//! Local/global data share (DS).
//!
//! Dword 0: `offset0` 7:0, `offset1` 15:8, `gds` 17, `op` 25:18. Dword 1: `addr` 7:0, `data0` 15:8, `data1` 23:16,
//! `vdst` 31:24. Most opcodes use one 16-bit offset (`offset1:offset0`); the `*2*` opcodes use two 8-bit ones.

use super::{find, operands, DecodeError, Words};
use crate::encoding::{bit, bits, Encoding};
use crate::instruction::{Form, Instruction, Modifiers};
use crate::operand::Value;
use crate::tables::{self, Field};

/// Decodes a DS instruction.
pub(super) fn decode(w: &Words<'_>) -> Result<Instruction, DecodeError> {
    let (w0, w1) = (w.get(0)?, w.get(1)?);
    let opcode = bits(w0, 18, 8);
    let info = find(tables::DS, Encoding::Ds, opcode, w, 8)?;
    let ops = operands(info, |slot| match slot.field {
        Field::Vdst => Value::vgpr(bits(w1, 24, 8), slot.regs),
        Field::Vaddr => Value::vgpr(bits(w1, 0, 8), slot.regs),
        Field::Vdata => Value::vgpr(bits(w1, 8, 8), slot.regs),
        Field::Data1 => Value::vgpr(bits(w1, 16, 8), slot.regs),
        _ => Value::Imm(0),
    });
    Ok(Instruction {
        encoding: Encoding::Ds,
        opcode: opcode as u16,
        info,
        size: 8,
        form: Form::Plain,
        operands: ops,
        mods: Modifiers::Ds {
            offset0: bits(w0, 0, 8) as u8,
            offset1: bits(w0, 8, 8) as u8,
            gds: bit(w0, 17),
        },
    })
}
