//! VOP1, VOP2 and VOPC, with their SDWA, DPP16 and DPP8 forms.
//!
//! | encoding | fields |
//! |----------|--------|
//! | VOP1 | `src0` 8:0, `op` 16:9, `vdst` 24:17, `0111111` 31:25 |
//! | VOP2 | `src0` 8:0, `vsrc1` 16:9, `vdst` 24:17, `op` 30:25 |
//! | VOPC | `src0` 8:0, `vsrc1` 16:9, `op` 24:17, `0111110` 31:25 |
//!
//! `src0` 249 is SDWA, 250 DPP16, 233/234 DPP8 (234 with fetch-inactive): a second dword holds the real source 0
//! and the controls. `src0` 255 is a literal. `v_madmk`/`v_madak`/`v_fmamk`/`v_fmaak` always have a constant
//! dword `K`.

use super::{find, operands, source, DecodeError, Words};
use crate::encoding::{bit, bits, Encoding};
use crate::instruction::{Dpp, Form, Instruction, Modifiers, Sdwa};
use crate::operand::{SrcMods, Value};
use crate::tables::{self, Field};

const SDWA: u32 = 249;
const DPP: u32 = 250;
const DPP8: u32 = 233;
const DPP8_FI: u32 = 234;
const LITERAL: u32 = 255;

/// Decodes a VOP1, VOP2 or VOPC instruction.
pub(super) fn decode(encoding: Encoding, w: &Words<'_>) -> Result<Instruction, DecodeError> {
    let w0 = w.get(0)?;
    let src0 = bits(w0, 0, 9);
    let (table, opcode) = match encoding {
        Encoding::Vop1 => (tables::VOP1, bits(w0, 9, 8)),
        Encoding::Vop2 => (tables::VOP2, bits(w0, 25, 6)),
        _ => (tables::VOPC, bits(w0, 17, 8)),
    };
    // v_madmk/v_madak/v_fmamk/v_fmaak (VOP2 0x20, 0x21, 0x2c, 0x2d, 0x37, 0x38) carry a constant dword K.
    let has_k = tables::lookup(table, opcode as u16)
        .is_some_and(|i| i.operands.iter().any(|s| s.field == Field::LiteralK));
    let extra = matches!(src0, SDWA | DPP | DPP8 | DPP8_FI | LITERAL) || has_k;
    let size = if extra { 8 } else { 4 };
    let info = find(table, encoding, opcode, w, size)?;
    let w1 = if extra { Some(w.get(1)?) } else { None };
    let form = match src0 {
        SDWA => Form::Sdwa,
        DPP => Form::Dpp,
        DPP8 | DPP8_FI => Form::Dpp8,
        _ => Form::Plain,
    };
    let ext = w1.unwrap_or(0);
    let vsrc1 = bits(w0, 9, 8);
    let mut ops = operands(info, |slot| match slot.field {
        Field::Vdst => Value::vgpr(bits(w0, 17, 8), slot.regs),
        Field::SdstVdst => Value::from_source(bits(w0, 17, 8), slot.regs),
        Field::Src0 => match form {
            Form::Plain => source(src0, slot.regs, w1),
            Form::Sdwa if bit(ext, 23) => Value::from_source(bits(ext, 0, 8), slot.regs),
            _ => Value::vgpr(bits(ext, 0, 8), slot.regs),
        },
        Field::Vsrc1 if form == Form::Sdwa && bit(ext, 31) => Value::from_source(vsrc1, slot.regs),
        Field::Vsrc1 => Value::vgpr(vsrc1, slot.regs),
        Field::LiteralK => Value::Literal(ext),
        _ => Value::Imm(0),
    });
    let mods = match form {
        Form::Plain => Modifiers::None,
        Form::Sdwa => {
            set_mods(
                &mut ops,
                info,
                Field::Src0,
                bit(ext, 20),
                bit(ext, 21),
                bit(ext, 19),
            );
            set_mods(
                &mut ops,
                info,
                Field::Vsrc1,
                bit(ext, 28),
                bit(ext, 29),
                bit(ext, 27),
            );
            if encoding == Encoding::Vopc && bit(ext, 15) {
                // VOPC SDWA with SD set writes the scalar destination in bits 14:8 instead of VCC.
                if let Some(i) = info
                    .operands
                    .iter()
                    .position(|s| matches!(s.field, Field::Fixed(_)))
                {
                    ops[i].value = Value::from_source(bits(ext, 8, 7), 1);
                }
            }
            // VOPC SDWA (SDWAB) has the scalar destination where VOP1/VOP2 have dst_sel, clamp and omod.
            let vopc = encoding == Encoding::Vopc;
            Modifiers::Sdwa(Sdwa {
                dst_sel: if vopc { 6 } else { bits(ext, 8, 3) as u8 },
                dst_unused: if vopc { 0 } else { bits(ext, 11, 2) as u8 },
                clamp: !vopc && bit(ext, 13),
                omod: if vopc { 0 } else { bits(ext, 14, 2) as u8 },
                src0_sel: bits(ext, 16, 3) as u8,
                src1_sel: bits(ext, 24, 3) as u8,
            })
        }
        Form::Dpp => {
            set_mods(
                &mut ops,
                info,
                Field::Src0,
                bit(ext, 20),
                bit(ext, 21),
                false,
            );
            set_mods(
                &mut ops,
                info,
                Field::Vsrc1,
                bit(ext, 22),
                bit(ext, 23),
                false,
            );
            Modifiers::Dpp(Dpp {
                ctrl: bits(ext, 8, 9) as u16,
                fi: bit(ext, 18),
                bound_ctrl: bit(ext, 19),
                bank_mask: bits(ext, 24, 4) as u8,
                row_mask: bits(ext, 28, 4) as u8,
            })
        }
        Form::Dpp8 => {
            let mut sel = [0u8; 8];
            for (i, s) in sel.iter_mut().enumerate() {
                *s = bits(ext, 8 + 3 * i as u32, 3) as u8;
            }
            Modifiers::Dpp8 {
                sel,
                fi: src0 == DPP8_FI,
            }
        }
    };
    Ok(Instruction {
        encoding,
        opcode: opcode as u16,
        info,
        size,
        form,
        operands: ops,
        mods,
    })
}

/// Sets the source modifiers of the operand read from `field`.
fn set_mods(
    ops: &mut [crate::operand::Operand],
    info: &tables::OpInfo,
    field: Field,
    neg: bool,
    abs: bool,
    sext: bool,
) {
    if let Some(i) = info.operands.iter().position(|s| s.field == field) {
        ops[i].mods = SrcMods { neg, abs, sext };
    }
}
