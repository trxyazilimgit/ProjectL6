//! Whole-program decoding and the `.s` listing the Python translator reads.
//!
//! The listing has the layout `tools/shader_library.py --disasm` writes with llvm-mc:
//!
//! ```text
//! ; lib_ps_04927  code 0x24..0x4548 (fspx), gfx1013, 0 invalid words
//! <TAB>s_inst_prefetch 0x3                     ; encoding: [0x03,0x00,0xa0,0xbf]
//! ```
//!
//! (`<TAB>` is a tab character.)
//!
//! A word that does not decode is skipped as llvm-mc skips it (4 bytes), counted in the header, and reported after
//! a `; ---` line, where `tools/shader_ir.py` stops reading and counts "invalid instruction encoding". The
//! translator then re-anchors the instructions on the code bytes, as it does for llvm-mc listings.

use crate::decode::{decode, DecodeError};
use crate::encoding::Encoding;
use crate::instruction::{Form, Instruction};
use crate::operand::{Special, Value};
use crate::tables::Field;
use std::fmt::Write;

/// One decoded program.
#[derive(Clone, Debug, Default)]
pub struct Program {
    /// The instructions with their byte offsets in the decoded range.
    pub instructions: Vec<(usize, Instruction)>,
    /// The words that did not decode.
    pub errors: Vec<DecodeError>,
}

impl Program {
    /// Decodes `code` from its start to its end.
    pub fn decode(code: &[u8]) -> Self {
        let mut p = Program::default();
        let mut pc = 0;
        while pc + 4 <= code.len() {
            match decode(code, pc) {
                Ok(ins) => {
                    let size = ins.size;
                    p.instructions.push((pc, ins));
                    pc += size;
                }
                Err(e) => {
                    p.errors.push(e);
                    pc += 4;
                }
            }
        }
        p
    }
}

/// The header fields of a listing.
#[derive(Clone, Debug)]
pub struct Header<'a> {
    /// The program's name (`lib_ps_04927`).
    pub name: &'a str,
    /// Offset of the decoded range in the `.code` file.
    pub start: usize,
    /// End of the decoded range (exclusive).
    pub end: usize,
    /// Where the code came from (`fspx`).
    pub source: &'a str,
    /// The CPU named in the header (`gfx1013`).
    pub mcpu: &'a str,
    /// The program runs in wave64: a VOPC DPP compare then writes `vcc`, not `vcc_lo`.
    pub wave64: bool,
    /// With `wave64`: name the SGPR pair of a lane-mask scalar operand ([`wave64_lane_mask_operands`]). Only when
    /// the wave size is known (a compute dispatch state's flag): the pair drops the operand's low bit, and a wave32
    /// program's `v_cmp_*_e64 s27` written as `s[26:27]` overwrites s26 (run 180: lib_ps_11588 read its texture
    /// index from s26). A graphics program's wave size is decided by the translator from the code, which then
    /// widens the text itself (rdna2-spirv `ir::widen_wave64_lane_masks`).
    pub lane_mask_pairs: bool,
}

/// VOPC with DPP writes the whole VCC in wave64. LLVM's gfx10 decoder skips those words, so the listing names the
/// destination by the program's wave size; the e32 forms keep LLVM's (wave32) `vcc_lo`.
fn wave64_vopc_dpp(ins: &mut Instruction) {
    if ins.encoding == Encoding::Vopc && matches!(ins.form, Form::Dpp | Form::Dpp8) {
        for op in &mut ins.operands {
            if matches!(
                op.value,
                Value::Special(Special::VccLo) | Value::Fixed("vcc_lo")
            ) {
                op.value = Value::Special(Special::Vcc);
            }
        }
    }
}

/// The scalar operands that stand for VCC (a lane mask) are 64-bit in wave64: the destination of a compare
/// (VOP3 `v_cmp*_e64`, VOPC SDWA with SD set), the carry-out of VOP3b (`v_add_co_u32_e64`, `v_div_scale`,
/// `v_mad_u64_u32`, ...), and the mask source of `v_cndmask_b32_e64` / `v_*_co_ci_u32_e64`. LLVM's gfx10 decoder
/// runs as wave32 and names one SGPR; the hardware reads or writes the aligned pair, so the listing names it.
fn wave64_lane_mask_operands(ins: &mut Instruction) {
    let slots = ins.info.operands;
    let name = ins.info.name;
    let mask_src = name.starts_with("v_cndmask_b32") || name.contains("_co_ci_u32");
    for (i, op) in ins.operands.iter_mut().enumerate() {
        let Some(slot) = slots.get(i) else { break };
        let wide = match (ins.encoding, slot.field) {
            (Encoding::Vopc, Field::Fixed(_)) => ins.form == Form::Sdwa,
            (Encoding::Vop3, Field::SdstVdst) => name.starts_with("v_cmp_") || name.starts_with("v_cmp_class"),
            (Encoding::Vop3, Field::Sdst) => true,
            (Encoding::Vop3, Field::Src2) => mask_src,
            _ => false,
        };
        if !wide {
            continue;
        }
        match op.value {
            Value::Sgpr { index, count: 1 } => {
                op.value = Value::Sgpr {
                    index: index & !1,
                    count: 2,
                }
            }
            Value::Special(Special::VccLo) if ins.encoding == Encoding::Vop3 => {
                op.value = Value::Special(Special::Vcc)
            }
            _ => {}
        }
    }
}

/// One listing line: a tab, the text padded to column 40 (at least one space), the encoding comment.
pub fn line(text: &str, bytes: &[u8], out: &mut String) {
    out.push('\t');
    out.push_str(text);
    let pad = 40usize.saturating_sub(text.len()).max(1);
    out.extend(std::iter::repeat_n(' ', pad));
    out.push_str("; encoding: [");
    for (i, b) in bytes.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write!(out, "0x{b:02x}").unwrap();
    }
    out.push_str("]\n");
}

/// Writes the listing of `code` (the bytes of the header's range).
pub fn listing(header: &Header<'_>, code: &[u8]) -> String {
    let program = Program::decode(code);
    let mut out = String::with_capacity(code.len() * 16);
    writeln!(
        out,
        "; {}  code 0x{:x}..0x{:x} ({}), {}, {} invalid words",
        header.name,
        header.start,
        header.end,
        header.source,
        header.mcpu,
        program.errors.len()
    )
    .unwrap();
    for (pc, ins) in &program.instructions {
        let text = if header.wave64 {
            let mut ins = ins.clone();
            wave64_vopc_dpp(&mut ins);
            if header.lane_mask_pairs && pl6_env::var_os("RC_WAVE64_SDST32").is_none() {
                wave64_lane_mask_operands(&mut ins);
            }
            ins.to_llvm()
        } else {
            ins.to_llvm()
        };
        line(&text, &code[*pc..*pc + ins.size], &mut out);
    }
    if !program.errors.is_empty() {
        out.push_str("\n; --- decoder messages ---\n");
        for e in &program.errors {
            writeln!(out, "; invalid instruction encoding: {e}").unwrap();
        }
    }
    out
}
