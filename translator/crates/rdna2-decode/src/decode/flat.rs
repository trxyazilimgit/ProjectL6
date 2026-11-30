//! FLAT, SCRATCH and GLOBAL memory.
//!
//! Dword 0: `offset` 11:0 (12-bit signed for scratch and global; flat uses 11 bits unsigned), `dlc` 12, `lds` 13,
//! `seg` 15:14 (0 flat, 1 scratch, 2 global), `glc` 16, `slc` 17, `op` 24:18. Dword 1: `addr` 7:0, `data` 15:8,
//! `saddr` 22:16 (125, `off`, when unused), `vdst` 31:24.
//!
//! With a scalar address, global takes a 32-bit VGPR offset and scratch none; without one, global and flat take a
//! 64-bit VGPR address and scratch a 32-bit one.

use super::{find, operands, DecodeError, Words};
use crate::encoding::{bit, bits, Encoding};
use crate::instruction::{Flat, Form, Instruction, Modifiers};
use crate::operand::Value;
use crate::tables::{self, Field};

const SADDR_OFF: u32 = 0x7d;

/// Decodes a FLAT, SCRATCH or GLOBAL instruction.
pub(super) fn decode(w: &Words<'_>) -> Result<Instruction, DecodeError> {
    let (w0, w1) = (w.get(0)?, w.get(1)?);
    let seg = bits(w0, 14, 2);
    let table = match seg {
        0 => tables::FLAT,
        1 => tables::SCRATCH,
        _ => tables::GLOBAL,
    };
    let opcode = bits(w0, 18, 7);
    let info = find(table, Encoding::Flat, opcode, w, 8)?;
    let raw = bits(w0, 0, 12);
    let offset = if seg == 0 {
        (raw & 0x7ff) as i16
    } else {
        ((raw << 4) as i16) >> 4
    };
    let saddr = bits(w1, 16, 7);
    let has_saddr = saddr != SADDR_OFF && seg != 0;
    let ops = operands(info, |slot| match slot.field {
        Field::Vdst => Value::vgpr(bits(w1, 24, 8), slot.regs),
        Field::Vdata => Value::vgpr(bits(w1, 8, 8), slot.regs),
        Field::Vaddr => match (seg, has_saddr) {
            (1, true) => Value::Off,
            (2, true) => Value::vgpr(bits(w1, 0, 8), 1),
            _ => Value::vgpr(bits(w1, 0, 8), slot.regs),
        },
        Field::Saddr if has_saddr => Value::from_source(saddr, if seg == 1 { 1 } else { 2 }),
        Field::Saddr => Value::Off,
        _ => Value::Imm(0),
    });
    Ok(Instruction {
        encoding: Encoding::Flat,
        opcode: opcode as u16,
        info,
        size: 8,
        form: Form::Plain,
        operands: ops,
        mods: Modifiers::Flat(Flat {
            seg: seg as u8,
            offset,
            glc: bit(w0, 16),
            slc: bit(w0, 17),
            dlc: bit(w0, 12),
            lds: bit(w0, 13),
        }),
    })
}
