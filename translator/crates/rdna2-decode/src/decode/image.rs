//! Image memory (MIMG).
//!
//! Dword 0: op bit 7 in bit 0, `nsa` 2:1 (NSA address dwords), `dim` 5:3, `dlc` 7, `dmask` 11:8, `unorm` 12,
//! `glc` 13, `r128` 15, `tfe` 16, `lwe` 17, `op` 24:18, `slc` 25. Dword 1: `vaddr` 7:0, `vdata` 15:8, `srsrc` 20:16
//! (in quads), `ssamp` 25:21 (in quads), `a16` 30, `d16` 31. NSA dwords hold four more address VGPRs each.

use super::{find, operands, DecodeError, Words};
use crate::encoding::{bit, bits, Encoding};
use crate::instruction::{Form, Image, Instruction, Modifiers};
use crate::operand::Value;
use crate::tables::{self, memflags, Field, ImageAddr};

/// Decodes a MIMG instruction.
pub(super) fn decode(w: &Words<'_>) -> Result<Instruction, DecodeError> {
    let (w0, w1) = (w.get(0)?, w.get(1)?);
    let nsa = bits(w0, 1, 2) as usize;
    let size = 8 + 4 * nsa;
    let opcode = bits(w0, 18, 7) | (bits(w0, 0, 1) << 7);
    let info = find(tables::MIMG, Encoding::Mimg, opcode, w, size)?;
    let img = Image {
        dmask: bits(w0, 8, 4) as u8,
        dim: bits(w0, 3, 3) as u8,
        unorm: bit(w0, 12),
        glc: bit(w0, 13),
        dlc: bit(w0, 7),
        slc: bit(w0, 25),
        r128: bit(w0, 15),
        tfe: bit(w0, 16),
        lwe: bit(w0, 17),
        a16: bit(w1, 30),
        d16: bit(w1, 31),
        nsa: nsa as u8,
    };
    let addr = tables::MIMG_ADDR
        .binary_search_by_key(&(opcode as u16), |a| a.opcode)
        .ok()
        .map(|i| &tables::MIMG_ADDR[i]);
    let mut extra = Vec::with_capacity(4 * nsa);
    for k in 0..nsa {
        extra.extend(w.get(2 + k)?.to_le_bytes());
    }
    let ops = operands(info, |slot| match slot.field {
        Field::Vdata => Value::vgpr(bits(w1, 8, 8), data_regs(info.flags, &img)),
        Field::Vaddr => address(bits(w1, 0, 8) as u8, &extra, addr, &img),
        Field::Srsrc => {
            Value::from_source(bits(w1, 16, 5) * 4, if img.r128 { 4 } else { slot.regs })
        }
        Field::Ssamp => Value::from_source(bits(w1, 21, 5) * 4, slot.regs),
        _ => Value::Imm(0),
    });
    Ok(Instruction {
        encoding: Encoding::Mimg,
        opcode: opcode as u16,
        info,
        size,
        form: Form::Plain,
        operands: ops,
        mods: Modifiers::Image(img),
    })
}

/// Data registers: one per dmask channel (four for gather4), halved and rounded up with d16, plus one with
/// tfe or lwe. The BVH intersect-ray opcodes always return four.
fn data_regs(flags: u8, img: &Image) -> u8 {
    if flags & memflags::BVH != 0 {
        return 4;
    }
    let mut n = if flags & memflags::GATHER != 0 {
        4
    } else {
        img.dmask.count_ones().max(1) as u8
    };
    if img.d16 {
        n = n.div_ceil(2);
    }
    n + u8::from(img.tfe || img.lwe)
}

/// The address operand: a register tuple, or the NSA list of `vaddr` and the address dwords.
fn address(vaddr: u8, extra: &[u8], table: Option<&ImageAddr>, img: &Image) -> Value {
    let idx = usize::from(img.dim) + if img.a16 { 8 } else { 0 };
    if img.nsa == 0 {
        let count = table.map_or(1, |a| a.contiguous[idx]).max(1);
        return Value::Vgpr {
            index: vaddr,
            count,
        };
    }
    let count = table.map_or(0, |a| a.nsa[idx]).max(1) as usize;
    let mut list = vec![vaddr];
    list.extend(extra.iter().copied().take(count.saturating_sub(1)));
    Value::VgprList(list)
}
