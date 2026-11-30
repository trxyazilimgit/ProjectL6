//! Printing instructions in LLVM's AMDGPU assembly syntax, as `llvm-mc --disassemble --mcpu=gfx1013` does.
//!
//! The text matches LLVM's for every instruction LLVM decodes correctly, so listings made here feed the existing
//! Python translator unchanged. Where LLVM 21 misreads console code the text is what LLVM's syntax would be for
//! the real instruction, in the forms ProjectL6's repair scripts (`fix_listing.py`) already wrote:
//!
//! * SGPR ranges that run into s106/s107 print as `s[104:107]` (LLVM rejects them).
//! * A VOP3P literal prints as its 32-bit value (LLVM 21 prints the inline constant 0 and drops it).
//! * VOPC with DPP prints as `v_cmp_*_dpp vcc_lo, ...` (LLVM's gfx10 decoder skips these words); a wave64
//!   listing ([`crate::listing::Header::wave64`]) names it `vcc`.

mod constant;
mod names;

use crate::encoding::Encoding;
use crate::instruction::{Form, Instruction, Modifiers};
use crate::operand::{Operand, Value};
use crate::tables::{memflags, mods, Field, BUF_FORMATS};
use std::fmt::{self, Write};

pub use constant::format as format_constant;

/// Prints an operand's value (without source modifiers).
fn value(op: &Operand, out: &mut String) {
    match &op.value {
        Value::Sgpr { index, count } => range(out, "s", *index, *count),
        Value::Vgpr { index, count } => range(out, "v", *index, *count),
        Value::Ttmp { index, count } => range(out, "ttmp", *index, *count),
        Value::Special(s) => out.push_str(s.name()),
        Value::Inline(_) | Value::Literal(_) => {
            out.push_str(&constant::format(&op.value, op.ty).unwrap_or_default())
        }
        Value::Imm(v) => write!(out, "{v}").unwrap(),
        Value::VgprList(list) => {
            out.push('[');
            for (i, r) in list.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write!(out, "v{r}").unwrap();
            }
            out.push(']');
        }
        Value::Attr { index, chan } => write!(
            out,
            "attr{index}.{}",
            ['x', 'y', 'z', 'w'][usize::from(*chan)]
        )
        .unwrap(),
        Value::Off => out.push_str("off"),
        Value::Fixed(t) => out.push_str(t),
        Value::Reserved(c) => write!(out, "{c}").unwrap(),
        Value::InvalidParam(n) => write!(out, "invalid_param_{n}").unwrap(),
    }
}

/// `s5`, `v[4:7]`, `ttmp[2:3]`.
fn range(out: &mut String, file: &str, index: u8, count: u8) {
    if count <= 1 {
        write!(out, "{file}{index}").unwrap();
    } else {
        write!(
            out,
            "{file}[{index}:{}]",
            u32::from(index) + u32::from(count) - 1
        )
        .unwrap();
    }
}

/// Prints an operand with its source modifiers: `-x`, `|x|`, `-|x|`, `neg(c)` for a negated constant, `sext(x)`.
fn operand(op: &Operand, out: &mut String) {
    let m = op.mods;
    if m.sext {
        out.push_str("sext(");
    }
    let neg_call = m.neg && !m.abs && op.is_constant();
    if m.neg {
        out.push_str(if neg_call { "neg(" } else { "-" });
    }
    if m.abs {
        out.push('|');
    }
    value(op, out);
    if m.abs {
        out.push('|');
    }
    if neg_call {
        out.push(')');
    }
    if m.sext {
        out.push(')');
    }
}

/// The SOPK/SOPP 16-bit immediate in the opcode's style.
fn simm16(ins: &Instruction, v: u32, out: &mut String) {
    match ins.info.name {
        "s_waitcnt_depctr" => return out.push_str(&names::depctr(v)),
        "s_sendmsg" | "s_sendmsghalt" => return out.push_str(&names::sendmsg(v)),
        _ => {}
    }
    match ins.info.flags {
        2 => write!(out, "0x{v:x}").unwrap(),
        4 if v > 64 => write!(out, "0x{v:x}").unwrap(),
        3 => out.push_str(&match ins.info.name {
            "s_waitcnt" => names::waitcnt(v),
            "s_sendmsg" | "s_sendmsghalt" => names::sendmsg(v),
            n if n.contains("etreg") => names::hwreg(v),
            _ => format!("0x{v:x}"),
        }),
        _ => write!(out, "{v}").unwrap(),
    }
}

/// The comma-separated operand list.
fn operand_list(ins: &Instruction, out: &mut String) {
    let mut first = true;
    for (slot, op) in ins.info.operands.iter().zip(&ins.operands) {
        if !first {
            out.push_str(", ");
        }
        first = false;
        match (ins.encoding, slot.field, &op.value) {
            (Encoding::Sopk | Encoding::Sopp, Field::Simm16, Value::Imm(v)) => simm16(ins, *v, out),
            (Encoding::Smem, Field::Offset, Value::Imm(v)) => smem_offset(ins, *v, out),
            (Encoding::Smem, Field::SdataImm, Value::Imm(v)) => write!(out, "0x{v:x}").unwrap(),
            _ => operand(op, out),
        }
    }
}

/// SMEM offsets: the immediate (`0x40`), the offset register (`s5`), or both (`s5 offset:0x40`).
fn smem_offset(ins: &Instruction, imm: u32, out: &mut String) {
    let Modifiers::Smem { soffset, .. } = ins.mods else {
        return;
    };
    let reg = Operand::new(
        Value::from_source(u32::from(soffset), 1),
        crate::tables::Ty::None,
    );
    match (soffset == 125, imm) {
        (true, 0) => value(&reg, out),
        (true, v) => write!(out, "0x{v:x}").unwrap(),
        (false, 0) => value(&reg, out),
        (false, v) => {
            value(&reg, out);
            write!(out, " offset:0x{v:x}").unwrap();
        }
    }
}

/// `[a,b,c]` of the low `n` bits of `mask`.
fn bit_list(mask: u8, n: usize) -> String {
    let bits: Vec<String> = (0..n).map(|i| ((mask >> i) & 1).to_string()).collect();
    format!("[{}]", bits.join(","))
}

/// Number of source operands (Src0..Src2) of the instruction.
fn source_count(ins: &Instruction) -> usize {
    ins.info
        .operands
        .iter()
        .filter(|s| matches!(s.field, Field::Src0 | Field::Src1 | Field::Src2))
        .count()
}

/// The modifiers after the operands.
fn modifiers(ins: &Instruction, out: &mut String) {
    let flags = ins.info.flags;
    match ins.mods {
        Modifiers::None => {}
        // s_memtime and the cache controls take no address and print no cache bits.
        Modifiers::Smem { glc, dlc, .. }
            if ins.info.operands.iter().any(|s| s.field == Field::Sbase) =>
        {
            flag(out, glc, "glc");
            flag(out, dlc, "dlc");
        }
        Modifiers::Smem { .. } => {}
        Modifiers::Vop3 {
            clamp,
            omod,
            op_sel,
        } => {
            if ins.info.name.starts_with("v_interp") {
                flag(out, op_sel & 8 != 0, "high");
            } else if ins.info.name.starts_with("v_permlane") {
                // op_sel holds fetch-inactive and bound-control for v_permlane(x)16: two entries.
                if op_sel & 3 != 0 {
                    write!(out, " op_sel:{}", bit_list(op_sel, 2)).unwrap();
                }
            } else if flags & mods::OP_SEL != 0 && op_sel != 0 {
                write!(out, " op_sel:{}", vop3_op_sel(op_sel, source_count(ins))).unwrap();
            }
            flag(out, clamp && flags & mods::CLAMP != 0, "clamp");
            if flags & mods::OMOD != 0 {
                out.push_str(["", " mul:2", " mul:4", " div:2"][usize::from(omod & 3)]);
            }
        }
        Modifiers::Vop3p {
            clamp,
            op_sel,
            op_sel_hi,
            neg_lo,
            neg_hi,
        } => {
            let n = source_count(ins);
            let mask = (1u8 << n) - 1;
            let default_hi = if flags & mods::OP_SEL_HI_ZERO != 0 {
                0
            } else {
                mask
            };
            if op_sel & mask != 0 {
                write!(out, " op_sel:{}", bit_list(op_sel, n)).unwrap();
            }
            if op_sel_hi & mask != default_hi {
                write!(out, " op_sel_hi:{}", bit_list(op_sel_hi, n)).unwrap();
            }
            if flags & mods::ABS_NEG == 0 {
                if neg_lo & mask != 0 {
                    write!(out, " neg_lo:{}", bit_list(neg_lo, n)).unwrap();
                }
                if neg_hi & mask != 0 {
                    write!(out, " neg_hi:{}", bit_list(neg_hi, n)).unwrap();
                }
            }
            flag(out, clamp && flags & mods::CLAMP != 0, "clamp");
        }
        Modifiers::Sdwa(s) => {
            flag(out, s.clamp, "clamp");
            out.push_str(["", " mul:2", " mul:4", " div:2"][usize::from(s.omod & 3)]);
            if ins.encoding != Encoding::Vopc {
                write!(
                    out,
                    " dst_sel:{}",
                    names::SDWA_SEL[usize::from(s.dst_sel & 7)]
                )
                .unwrap();
                write!(
                    out,
                    " dst_unused:{}",
                    names::SDWA_UNUSED[usize::from(s.dst_unused & 3)]
                )
                .unwrap();
            }
            write!(
                out,
                " src0_sel:{}",
                names::SDWA_SEL[usize::from(s.src0_sel & 7)]
            )
            .unwrap();
            if ins.info.operands.iter().any(|s| s.field == Field::Vsrc1) {
                write!(
                    out,
                    " src1_sel:{}",
                    names::SDWA_SEL[usize::from(s.src1_sel & 7)]
                )
                .unwrap();
            }
        }
        Modifiers::Dpp(d) => {
            if let Some(c) = names::dpp_ctrl(d.ctrl) {
                write!(out, " {c}").unwrap();
            }
            write!(
                out,
                " row_mask:0x{:x} bank_mask:0x{:x}",
                d.row_mask, d.bank_mask
            )
            .unwrap();
            flag(out, d.bound_ctrl, "bound_ctrl:1");
            flag(out, d.fi, "fi:1");
        }
        Modifiers::Dpp8 { sel, fi } => {
            let s: Vec<String> = sel.iter().map(u8::to_string).collect();
            write!(out, " dpp8:[{}]", s.join(",")).unwrap();
            flag(out, fi, "fi:1");
        }
        Modifiers::Ds {
            offset0,
            offset1,
            gds,
        } => {
            if flags & memflags::TWO_OFFSETS != 0 {
                if offset0 != 0 {
                    write!(out, " offset0:{offset0}").unwrap();
                }
                if offset1 != 0 {
                    write!(out, " offset1:{offset1}").unwrap();
                }
            } else {
                let off = u16::from(offset0) | u16::from(offset1) << 8;
                if ins.info.name == "ds_swizzle_b32" && off & 0xff00 == 0x8000 {
                    // QUAD_PERM: each lane of a quad reads the lane its 2-bit field names.
                    let lanes: Vec<String> =
                        (0..4).map(|i| ((off >> (2 * i)) & 3).to_string()).collect();
                    write!(out, " offset:swizzle(QUAD_PERM,{})", lanes.join(",")).unwrap();
                } else if off != 0 {
                    write!(out, " offset:{off}").unwrap();
                }
            }
            flag(out, gds, "gds");
        }
        Modifiers::Buffer(b) => {
            if let Some(f) = b.format {
                if f != 1 {
                    match BUF_FORMATS.get(usize::from(f)).copied().flatten() {
                        Some(name) => write!(out, " format:[{name}]").unwrap(),
                        None => write!(out, " format:{f}").unwrap(),
                    }
                }
            }
            flag(out, b.offen, "offen");
            flag(out, b.idxen, "idxen");
            if b.offset != 0 {
                write!(out, " offset:{}", b.offset).unwrap();
            }
            flag(out, b.glc, "glc");
            flag(out, b.slc, "slc");
            flag(out, b.dlc, "dlc");
            flag(out, b.lds, "lds");
            flag(out, b.tfe, "tfe");
        }
        Modifiers::Image(m) => {
            if flags & memflags::BVH == 0 {
                write!(out, " dmask:0x{:x}", m.dmask).unwrap();
                write!(out, " dim:{}", names::DIMS[usize::from(m.dim & 7)]).unwrap();
            }
            // The BVH opcodes require unorm and r128, and LLVM prints neither.
            let bvh = flags & memflags::BVH != 0;
            flag(out, m.unorm && !bvh, "unorm");
            flag(out, m.glc, "glc");
            flag(out, m.slc, "slc");
            flag(out, m.dlc, "dlc");
            flag(out, m.r128 && !bvh, "r128");
            flag(out, m.a16, "a16");
            flag(out, m.tfe, "tfe");
            flag(out, m.lwe, "lwe");
            flag(out, m.d16, "d16");
        }
        Modifiers::Flat(f) => {
            if f.offset != 0 {
                write!(out, " offset:{}", f.offset).unwrap();
            }
            flag(out, f.glc, "glc");
            flag(out, f.slc, "slc");
            flag(out, f.dlc, "dlc");
            flag(out, f.lds, "lds");
        }
        Modifiers::Export(e) => {
            flag(out, e.done, "done");
            flag(out, e.compr, "compr");
            flag(out, e.vm, "vm");
        }
        Modifiers::Interp { high } => flag(out, high, "high"),
    }
}

/// LLVM's VOP3 `op_sel` list: one bit per source, then the destination's (bit 3).
fn vop3_op_sel(op_sel: u8, sources: usize) -> String {
    let mut bits: Vec<String> = (0..sources.min(3))
        .map(|i| ((op_sel >> i) & 1).to_string())
        .collect();
    bits.push(((op_sel >> 3) & 1).to_string());
    format!("[{}]", bits.join(","))
}

fn flag(out: &mut String, on: bool, name: &str) {
    if on {
        out.push(' ');
        out.push_str(name);
    }
}

impl Instruction {
    /// The instruction in LLVM syntax, without the encoding comment.
    pub fn to_llvm(&self) -> String {
        let mut out = String::with_capacity(64);
        out.push_str(&self.mnemonic());
        if self.encoding == Encoding::Exp {
            let Modifiers::Export(e) = self.mods else {
                unreachable!("EXP has export modifiers")
            };
            write!(out, " {} ", names::exp_target(e.target)).unwrap();
            let ops: Vec<String> = self
                .operands
                .iter()
                .map(|o| {
                    let mut s = String::new();
                    operand(o, &mut s);
                    s
                })
                .collect();
            out.push_str(&ops.join(", "));
        } else if !self.operands.is_empty() {
            // LLVM's NSA image syntax has a second space after the mnemonic.
            let nsa = matches!(self.mods, Modifiers::Image(m) if m.nsa > 0)
                && self.info.flags & memflags::NSA_WIDE != 0;
            out.push_str(if nsa { "  " } else { " " });
            operand_list(self, &mut out);
        }
        if self.form == Form::Plain || !matches!(self.mods, Modifiers::None) {
            modifiers(self, &mut out);
        }
        out
    }
}

impl fmt::Display for Instruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_llvm())
    }
}
