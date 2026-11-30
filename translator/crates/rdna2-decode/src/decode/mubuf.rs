//! Buffer memory: MUBUF (untyped) and MTBUF (typed).
//!
//! MUBUF dword 0: `offset` 11:0, `offen` 12, `idxen` 13, `glc` 14, `dlc` 15, `lds` 16, `op` 24:18 with op bit 7 in
//! bit 25. MTBUF dword 0: `offset` 11:0, `offen` 12, `idxen` 13, `glc` 14, `dlc` 15, `op` 18:16, `format` 25:19.
//! Dword 1 (both): `vaddr` 7:0, `vdata` 15:8, `srsrc` 20:16 (in quads), MTBUF op bit 3 in bit 21, `slc` 22,
//! `tfe` 23, `soffset` 31:24.

use super::{find, operands, DecodeError, Words};
use crate::encoding::{bit, bits, Encoding};
use crate::instruction::{Buffer, Form, Instruction, Modifiers};
use crate::operand::Value;
use crate::tables::{self, Field};

/// Decodes a MUBUF or MTBUF instruction.
pub(super) fn decode(encoding: Encoding, w: &Words<'_>) -> Result<Instruction, DecodeError> {
    let (w0, w1) = (w.get(0)?, w.get(1)?);
    let (table, opcode, format) = if encoding == Encoding::Mubuf {
        (
            tables::MUBUF,
            bits(w0, 18, 7) | (bits(w0, 25, 1) << 7),
            None,
        )
    } else {
        (
            tables::MTBUF,
            bits(w0, 16, 3) | (bits(w1, 21, 1) << 3),
            Some(bits(w0, 19, 7) as u8),
        )
    };
    let info = find(table, encoding, opcode, w, 8)?;
    let buf = Buffer {
        offset: bits(w0, 0, 12) as u16,
        offen: bit(w0, 12),
        idxen: bit(w0, 13),
        glc: bit(w0, 14),
        dlc: bit(w0, 15),
        lds: encoding == Encoding::Mubuf && bit(w0, 16),
        slc: bit(w1, 22),
        tfe: bit(w1, 23),
        format,
    };
    let ops = operands(info, |slot| match slot.field {
        Field::Vdata => Value::vgpr(bits(w1, 8, 8), slot.regs + u8::from(buf.tfe)),
        Field::Vaddr => match (buf.offen, buf.idxen) {
            (false, false) => Value::Off,
            (true, true) => Value::vgpr(bits(w1, 0, 8), 2),
            _ => Value::vgpr(bits(w1, 0, 8), 1),
        },
        Field::Srsrc => Value::from_source(bits(w1, 16, 5) * 4, slot.regs),
        Field::Soffset => Value::from_source(bits(w1, 24, 8), 1),
        _ => Value::Imm(0),
    });
    Ok(Instruction {
        encoding,
        opcode: opcode as u16,
        info,
        size: 8,
        form: Form::Plain,
        operands: ops,
        mods: Modifiers::Buffer(buf),
    })
}
