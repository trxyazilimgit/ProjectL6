//! VOP3 (with VOP3B) and VOP3P.
//!
//! VOP3 dword 0: `vdst` 7:0, `abs` 10:8, `op_sel` 14:11, `clamp` 15, `op` 25:16 (VOP3B: `sdst` 14:8 instead of
//! `abs` and `op_sel`). Dword 1: `src0` 8:0, `src1` 17:9, `src2` 26:18, `omod` 28:27, `neg` 31:29.
//!
//! VOP3P dword 0: `vdst` 7:0, `neg_hi` 10:8, `op_sel` 13:11, `op_sel_hi[2]` 14, `clamp` 15, `op` 22:16.
//! Dword 1: `src0`, `src1`, `src2` as VOP3, `op_sel_hi[1:0]` 28:27, `neg_lo` 31:29.
//!
//! A source field of 255 adds a literal dword. VOP3 opcodes 0..0xff are VOPC, 0x100..0x13f VOP2 and 0x180..0x1ff
//! VOP1 in their 64-bit form; the rest are VOP3-only.

use super::{find, operands, source, DecodeError, Words};
use crate::encoding::{bit, bits, Encoding};
use crate::instruction::{Form, Instruction, Modifiers};
use crate::operand::{Operand, Value};
use crate::tables::{self, mods, Field, OpInfo};

/// The three source fields of dword 1.
fn sources(w1: u32) -> [u32; 3] {
    [bits(w1, 0, 9), bits(w1, 9, 9), bits(w1, 18, 9)]
}

/// The literal dword, if a source field asks for one, and the instruction size.
fn literal(w: &Words<'_>, srcs: [u32; 3]) -> Result<(Option<u32>, usize), DecodeError> {
    if srcs.contains(&255) {
        Ok((Some(w.get(2)?), 12))
    } else {
        Ok((None, 8))
    }
}

/// Reads the operands of a VOP3/VOP3P instruction.
fn read_operands(info: &OpInfo, w0: u32, srcs: [u32; 3], lit: Option<u32>) -> Vec<Operand> {
    operands(info, |slot| match slot.field {
        Field::Vdst => Value::vgpr(bits(w0, 0, 8), slot.regs),
        Field::SdstVdst => Value::from_source(bits(w0, 0, 8), slot.regs),
        Field::Sdst => Value::from_source(bits(w0, 8, 7), slot.regs),
        Field::Src0 => source(srcs[0], slot.regs, lit),
        Field::Src1 => source(srcs[1], slot.regs, lit),
        Field::Src2 => source(srcs[2], slot.regs, lit),
        Field::Attr => Value::Attr {
            index: bits(srcs[0], 0, 6) as u8,
            chan: bits(srcs[0], 6, 2) as u8,
        },
        _ => Value::Imm(0),
    })
}

/// Applies per-source bit masks (bit i for source i) as `neg` and `abs` modifiers.
fn source_mods(ops: &mut [Operand], info: &OpInfo, neg: u32, abs: u32) {
    for (slot, op) in info.operands.iter().zip(ops.iter_mut()) {
        let i = match slot.field {
            Field::Src0 => 0,
            Field::Src1 => 1,
            Field::Src2 => 2,
            _ => continue,
        };
        op.mods.neg = neg >> i & 1 != 0;
        op.mods.abs = abs >> i & 1 != 0;
    }
}

/// True if the opcode's template has a VOP3B scalar destination.
fn is_vop3b(info: &OpInfo) -> bool {
    info.operands.iter().any(|s| s.field == Field::Sdst)
}

/// Decodes a VOP3 instruction.
pub(super) fn decode_vop3(w: &Words<'_>) -> Result<Instruction, DecodeError> {
    let (w0, w1) = (w.get(0)?, w.get(1)?);
    let srcs = sources(w1);
    let (lit, size) = literal(w, srcs)?;
    let opcode = bits(w0, 16, 10);
    let info = find(tables::VOP3, Encoding::Vop3, opcode, w, size)?;
    let mut ops = read_operands(info, w0, srcs, lit);
    let vop3b = is_vop3b(info);
    let abs = if vop3b { 0 } else { bits(w0, 8, 3) };
    source_mods(&mut ops, info, bits(w1, 29, 3), abs);
    let mut op_sel = if vop3b { 0 } else { bits(w0, 11, 4) as u8 };
    if info.operands.iter().any(|s| s.field == Field::Attr) {
        // v_interp_*_f16: bit 8 of the attribute field selects the high half (`high`), not op_sel.
        op_sel = (op_sel & !8) | (u8::from(bit(srcs[0], 8)) << 3);
    }
    Ok(Instruction {
        encoding: Encoding::Vop3,
        opcode: opcode as u16,
        info,
        size,
        form: Form::Plain,
        operands: ops,
        mods: Modifiers::Vop3 {
            clamp: bit(w0, 15),
            omod: bits(w1, 27, 2) as u8,
            op_sel,
        },
    })
}

/// Decodes a VOP3P instruction.
pub(super) fn decode_vop3p(w: &Words<'_>) -> Result<Instruction, DecodeError> {
    let (w0, w1) = (w.get(0)?, w.get(1)?);
    let srcs = sources(w1);
    let (lit, size) = literal(w, srcs)?;
    let opcode = bits(w0, 16, 7);
    let info = find(tables::VOP3P, Encoding::Vop3p, opcode, w, size)?;
    let mut ops = read_operands(info, w0, srcs, lit);
    // The mix opcodes take float input modifiers: neg_lo is neg and neg_hi is abs.
    if info.flags & mods::ABS_NEG != 0 {
        source_mods(&mut ops, info, bits(w1, 29, 3), bits(w0, 8, 3));
    }
    Ok(Instruction {
        encoding: Encoding::Vop3p,
        opcode: opcode as u16,
        info,
        size,
        form: Form::Plain,
        operands: ops,
        mods: Modifiers::Vop3p {
            clamp: bit(w0, 15),
            op_sel: bits(w0, 11, 3) as u8,
            op_sel_hi: (bits(w1, 27, 2) | (bits(w0, 14, 1) << 2)) as u8,
            neg_lo: bits(w1, 29, 3) as u8,
            neg_hi: bits(w0, 8, 3) as u8,
        },
    })
}
