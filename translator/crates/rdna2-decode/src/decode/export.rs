//! Export (EXP).
//!
//! Dword 0: `en` 3:0, `target` 9:4, `compr` 10, `done` 11, `vm` 12, `111110` 31:26. Dword 1: `vsrc0`..`vsrc3`,
//! one byte each. A disabled channel prints `off`; with `compr` the channel pairs (0,1) and (2,3) take
//! `vsrc0` and `vsrc1`.

use super::{DecodeError, Words};
use crate::encoding::{bit, bits, Encoding};
use crate::instruction::{Export, Form, Instruction, Modifiers};
use crate::operand::{Operand, Value};
use crate::tables::{OpInfo, Ty};

/// The export instruction's single opcode.
static EXP: OpInfo = OpInfo {
    opcode: 0,
    name: "exp",
    operands: &[],
    flags: 0,
};

/// Decodes an export.
pub(super) fn decode(w: &Words<'_>) -> Result<Instruction, DecodeError> {
    let (w0, w1) = (w.get(0)?, w.get(1)?);
    let exp = Export {
        target: bits(w0, 4, 6) as u8,
        en: bits(w0, 0, 4) as u8,
        compr: bit(w0, 10),
        done: bit(w0, 11),
        vm: bit(w0, 12),
    };
    let operands = (0..4)
        .map(|i| {
            let enabled = exp.en >> i & 1 != 0;
            let reg = if exp.compr {
                bits(w1, 8 * (i / 2), 8)
            } else {
                bits(w1, 8 * i, 8)
            };
            Operand::new(
                if enabled {
                    Value::vgpr(reg, 1)
                } else {
                    Value::Off
                },
                Ty::None,
            )
        })
        .collect();
    Ok(Instruction {
        encoding: Encoding::Exp,
        opcode: 0,
        info: &EXP,
        size: 8,
        form: Form::Plain,
        operands,
        mods: Modifiers::Export(exp),
    })
}
