//! Parameter interpolation (VINTRP).
//!
//! Dword 0: `vsrc` 7:0, `attrchan` 9:8, `attr` 15:10, `op` 17:16, `vdst` 25:18, `110010` 31:26.
//! The opcodes are `v_interp_p1_f32` (0), `v_interp_p2_f32` (1) and `v_interp_mov_f32` (2), whose source is the
//! parameter (`p10`, `p20`, `p0`) instead of a VGPR.

use super::{DecodeError, Words};
use crate::encoding::{bits, Encoding};
use crate::instruction::{Form, Instruction, Modifiers};
use crate::operand::{Operand, Value};
use crate::tables::{Field, OpInfo, Slot, Ty};

const VDST: Slot = Slot {
    field: Field::Vdst,
    regs: 1,
    ty: Ty::None,
};
const VSRC: Slot = Slot {
    field: Field::Src0,
    regs: 1,
    ty: Ty::None,
};
const ATTR: Slot = Slot {
    field: Field::Fixed("attr"),
    regs: 0,
    ty: Ty::None,
};

/// The three VINTRP opcodes.
static VINTRP: [OpInfo; 3] = [
    OpInfo {
        opcode: 0,
        name: "v_interp_p1_f32_e32",
        operands: &[VDST, VSRC, ATTR],
        flags: 0,
    },
    OpInfo {
        opcode: 1,
        name: "v_interp_p2_f32_e32",
        operands: &[VDST, VSRC, ATTR],
        flags: 0,
    },
    OpInfo {
        opcode: 2,
        name: "v_interp_mov_f32_e32",
        operands: &[VDST, VSRC, ATTR],
        flags: 0,
    },
];

/// The parameters `v_interp_mov_f32` reads, by `vsrc` value.
const PARAMS: [&str; 3] = ["p10", "p20", "p0"];

/// Decodes a VINTRP instruction.
pub(super) fn decode(w: &Words<'_>) -> Result<Instruction, DecodeError> {
    let w0 = w.get(0)?;
    let opcode = bits(w0, 16, 2);
    let info = VINTRP
        .get(opcode as usize)
        .ok_or(DecodeError::UnknownOpcode {
            pc: w.pc(),
            encoding: Encoding::Vintrp,
            opcode: opcode as u16,
            size: 4,
        })?;
    let vsrc = bits(w0, 0, 8);
    let src = if opcode == 2 {
        PARAMS
            .get(vsrc as usize)
            .map_or(Value::InvalidParam(vsrc as u8), |p| Value::Fixed(p))
    } else {
        Value::vgpr(vsrc, 1)
    };
    let attr = Value::Attr {
        index: bits(w0, 10, 6) as u8,
        chan: bits(w0, 8, 2) as u8,
    };
    Ok(Instruction {
        encoding: Encoding::Vintrp,
        opcode: opcode as u16,
        info,
        size: 4,
        form: Form::Plain,
        operands: vec![
            Operand::new(Value::vgpr(bits(w0, 18, 8), 1), Ty::None),
            Operand::new(src, Ty::None),
            Operand::new(attr, Ty::None),
        ],
        mods: Modifiers::None,
    })
}
