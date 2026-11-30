//! Scalar ALU: SOP2, SOPK, SOP1, SOPC, SOPP.
//!
//! | encoding | fields |
//! |----------|--------|
//! | SOP2 | `ssrc0` 7:0, `ssrc1` 15:8, `sdst` 22:16, `op` 29:23 |
//! | SOPK | `simm16` 15:0, `sdst` 22:16, `op` 27:23 |
//! | SOP1 | `ssrc0` 7:0, `op` 15:8, `sdst` 22:16 |
//! | SOPC | `ssrc0` 7:0, `ssrc1` 15:8, `op` 22:16 |
//! | SOPP | `simm16` 15:0, `op` 22:16 |

use super::{find, operands, source, DecodeError, Words};
use crate::encoding::{bits, Encoding};
use crate::instruction::{Form, Instruction, Modifiers};
use crate::operand::Value;
use crate::tables::{self, Field};

/// SOPK `s_setreg_imm32_b32`: the only SOPK opcode with a literal.
const S_SETREG_IMM32_B32: u32 = 0x15;

/// Decodes a scalar ALU instruction.
pub(super) fn decode(encoding: Encoding, w: &Words<'_>) -> Result<Instruction, DecodeError> {
    let w0 = w.get(0)?;
    let (table, opcode, srcs) = match encoding {
        Encoding::Sop2 => (
            tables::SOP2,
            bits(w0, 23, 7),
            [bits(w0, 0, 8), bits(w0, 8, 8)],
        ),
        Encoding::Sopk => (tables::SOPK, bits(w0, 23, 5), [0, 0]),
        Encoding::Sop1 => (tables::SOP1, bits(w0, 8, 8), [bits(w0, 0, 8), 0]),
        Encoding::Sopc => (
            tables::SOPC,
            bits(w0, 16, 7),
            [bits(w0, 0, 8), bits(w0, 8, 8)],
        ),
        _ => (tables::SOPP, bits(w0, 16, 7), [0, 0]),
    };
    let has_literal = match encoding {
        Encoding::Sopk => opcode == S_SETREG_IMM32_B32,
        Encoding::Sopp => false,
        _ => srcs.contains(&255),
    };
    let size = if has_literal { 8 } else { 4 };
    let literal = if has_literal { Some(w.get(1)?) } else { None };
    let info = find(table, encoding, opcode, w, size)?;
    let mut ops = operands(info, |slot| match slot.field {
        Field::Sdst => Value::from_source(bits(w0, 16, 7), slot.regs),
        Field::Ssrc0 => source(srcs[0], slot.regs, literal),
        Field::Ssrc1 => source(srcs[1], slot.regs, literal),
        Field::Simm16 => Value::Imm(bits(w0, 0, 16)),
        Field::Simm32 => Value::Literal(literal.unwrap_or(0)),
        _ => Value::Imm(0),
    });
    if info.name == "s_endpgm" && bits(w0, 0, 16) == 0 {
        ops.clear(); // LLVM prints s_endpgm's immediate only when it is not zero.
    }
    Ok(Instruction {
        encoding,
        opcode: opcode as u16,
        info,
        size,
        form: Form::Plain,
        operands: ops,
        mods: Modifiers::None,
    })
}
