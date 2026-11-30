//! Learning an opcode's operand template from LLVM's text.
//!
//! A probe sets every field of an instruction to a value no other field has (s10, v20, s[20:23], ...). Each
//! operand LLVM prints is then matched back to the field holding its register number, which gives the field order
//! and the register count of every operand. A second round puts constants into each source field and records how
//! the operand prints them, which tells the operand's type.

use crate::text::{self, Split};
use anyhow::{bail, Result};
use llvm_mc::{LlvmMc, Outcome};

/// What a field holds in the base probe, for matching printed operands back to it.
#[derive(Clone, Copy, Debug)]
pub enum Holds {
    /// A register of file `'s'`, `'v'` or `'t'` with this first number.
    Reg(char, u32),
    /// An immediate with this value (printed in decimal or hex).
    Imm(u32),
}

/// One expected field of a family's base probe.
#[derive(Clone, Copy, Debug)]
pub struct Expect {
    /// The `Field` variant name in rdna2-decode.
    pub field: &'static str,
    /// What it holds.
    pub holds: Holds,
}

/// A learned operand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LearnedSlot {
    /// An operand read from `field`, `regs` registers wide (0 for immediates).
    Field { field: &'static str, regs: u32 },
    /// An operand printed as this text whatever the fields hold.
    Fixed(String),
}

/// One opcode as LLVM printed its base probe.
#[derive(Clone, Debug)]
pub struct Learned {
    /// The opcode field value.
    pub opcode: u32,
    /// The index of the probe candidate that decoded.
    pub candidate: usize,
    /// The text as printed.
    pub text: String,
    /// The text, split.
    pub split: Split,
    /// The operands matched to fields.
    pub slots: Vec<LearnedSlot>,
}

/// Runs the candidate probes of every opcode, in order, until one decodes as a single instruction; returns the
/// opcodes LLVM knows with their texts. `probes(op)` lists the candidates (fields zeroed one after the other,
/// since LLVM rejects some encodings with nonzero unused fields).
pub fn run_candidates(
    mc: &LlvmMc,
    opcodes: impl IntoIterator<Item = u32>,
    probes: &dyn Fn(u32) -> Vec<Vec<u32>>,
) -> Result<Vec<(u32, usize, String)>> {
    let mut pending: Vec<(u32, Vec<Vec<u32>>)> =
        opcodes.into_iter().map(|op| (op, probes(op))).collect();
    let mut found = Vec::new();
    let mut round = 0;
    while !pending.is_empty() {
        let inputs: Vec<Vec<u8>> = pending.iter().map(|(_, c)| bytes(&c[round])).collect();
        let outcomes = mc.disassemble(&inputs)?;
        let mut next = Vec::new();
        for (((op, cands), outcome), input) in pending.into_iter().zip(outcomes).zip(&inputs) {
            match whole(&outcome, input.len()) {
                Some(text) => found.push((op, round, text)),
                None if round + 1 < cands.len() => next.push((op, cands)),
                None => {}
            }
        }
        pending = next;
        round += 1;
    }
    found.sort_by_key(|(op, _, _)| *op);
    Ok(found)
}

/// The text of an outcome that is exactly one printed instruction covering all `len` input bytes.
pub fn whole(outcome: &Outcome, len: usize) -> Option<String> {
    match outcome {
        Outcome::Printed(p) if p.len() == 1 && p[0].encoding.len() == len => {
            Some(p[0].text.clone())
        }
        _ => None,
    }
}

/// The text of an outcome that is exactly one printed instruction.
pub fn single(outcome: &Outcome) -> Option<String> {
    match outcome {
        Outcome::Printed(p) if p.len() == 1 => Some(p[0].text.clone()),
        _ => None,
    }
}

/// Matches the printed operands of `text` to the expected fields.
pub fn match_fields(
    opcode: u32,
    candidate: usize,
    text: &str,
    expect: &[Expect],
) -> Result<Learned> {
    let split = text::split(&text::strip_comments(text));
    let mut slots = Vec::new();
    for operand in &split.operands {
        slots.push(
            match_operand(operand, expect).unwrap_or_else(|| LearnedSlot::Fixed(operand.clone())),
        );
    }
    Ok(Learned {
        opcode,
        candidate,
        text: text.to_string(),
        split,
        slots,
    })
}

/// The field an operand comes from, or `None` for an operand no field explains.
fn match_operand(operand: &str, expect: &[Expect]) -> Option<LearnedSlot> {
    if operand == "off" && expect.iter().any(|e| e.field == "Saddr") {
        return Some(LearnedSlot::Field {
            field: "Saddr",
            regs: 0,
        });
    }
    if operand.starts_with("attr") {
        return Some(LearnedSlot::Field {
            field: "Attr",
            regs: 0,
        });
    }
    if let Some(r) = text::reg(operand) {
        return expect.iter().find_map(|e| match e.holds {
            Holds::Reg(file, n) if file == r.file && n == r.first => Some(LearnedSlot::Field {
                field: e.field,
                regs: r.count,
            }),
            _ => None,
        });
    }
    let value = parse_int(text::strip_mods(operand))?;
    expect.iter().find_map(|e| match e.holds {
        Holds::Imm(v) if v as i64 == value => Some(LearnedSlot::Field {
            field: e.field,
            regs: 0,
        }),
        _ => None,
    })
}

/// A decimal or `0x` hexadecimal integer.
pub fn parse_int(s: &str) -> Option<i64> {
    let (neg, digits) = match s.strip_prefix('-') {
        Some(d) => (true, d),
        None => (false, s),
    };
    let v = match digits.strip_prefix("0x") {
        Some(h) => i64::from_str_radix(h, 16).ok()?,
        None => digits.parse().ok()?,
    };
    Some(if neg { -v } else { v })
}

/// Little-endian bytes of instruction dwords.
pub fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The constants a type probe puts into a source field: inline 1.0, inline 1/(2*pi), inline -1, and three
/// literals. How the operand prints them identifies its type ([`classify`]).
pub const CONST_PROBES: [(u32, Option<u32>); 6] = [
    (0xf2, None),
    (0xf8, None),
    (0xc1, None),
    (0xff, Some(0x1234_5678)),
    (0xff, Some(0xffff_fff0)),
    (0xff, Some(0x3c00)),
];

/// The `Ty` variant a type-probe fingerprint stands for.
pub fn classify(prints: &[String]) -> Result<&'static str> {
    let p: Vec<&str> = prints.iter().map(String::as_str).collect();
    Ok(match p.as_slice() {
        ["1.0", "0.15915494", "-1", "0x12345678", "-16", "0x3c00"] => "B32",
        ["1.0", "0.15915494309189532", "-1", "0x12345678", "0xfffffff0", "0x3c00"] => "F64",
        ["1.0", "0.15915494309189532", "-1", "0x12345678", "-16", "0x3c00"] => "B64",
        ["1.0", "0.15915494", "-1", "0x5678", "-16", "1.0"] => "F16",
        ["0x3c00", "0x3118", "-1", "0x5678", "-16", "0x3c00"] => "I16",
        ["1.0", "0.15915494", "-1", "0x12345678", "-16", "1.0"] => "V2F16",
        _ => bail!("unknown constant fingerprint {p:?}"),
    })
}
