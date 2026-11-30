//! Printed encodings against the bytes they came from: ports of `same_encoding`, `mix_literal`,
//! `mix_literal_inlined` and `restore_mix_literal` in `tools/rdna2spirv.py`.
//!
//! The translator reads LLVM's text, which shows the instruction LLVM decoded, not the bytes it read. These checks
//! accept the printed encoding only where it is the stored one, up to fields the hardware ignores.

use crate::ir::{base_op, Insn, Kind};

/// RDNA2 VOP3_SDST_ENC forms with both VDST and SDST in the printed operands (`VOP3_TWO_DESTS`).
pub const VOP3_TWO_DESTS: [&str; 10] = [
    "v_add_co_u32",
    "v_sub_co_u32",
    "v_subrev_co_u32",
    "v_add_co_ci_u32",
    "v_sub_co_ci_u32",
    "v_subrev_co_ci_u32",
    "v_div_scale_f32",
    "v_div_scale_f64",
    "v_mad_u64_u32",
    "v_mad_i64_i32",
];

fn le(bytes: &[u8]) -> u128 {
    bytes
        .iter()
        .rev()
        .fold(0u128, |acc, &b| (acc << 8) | u128::from(b))
}

/// True if the stored bytes `raw` are the instruction LLVM printed as `printed` (`same_encoding`).
pub fn same_encoding(raw: &[u8], printed: &[u8], op: &str, operand_count: usize) -> bool {
    if raw == printed {
        return true;
    }
    if raw.len() != printed.len() || raw.len() < 8 {
        return false;
    }
    let r = le(raw);
    let mut diff = r ^ le(printed);
    let vop3 = (printed[3] >> 2) == 0x35;
    let vop3p = printed[3] == 0xCC;
    if !(vop3 || vop3p) {
        return false;
    }
    let op = base_op(op);
    let source_count = if op.starts_with("v_cmpx_") {
        2
    } else {
        let dest_count = if VOP3_TWO_DESTS.contains(&op) { 2 } else { 1 };
        operand_count as i64 - dest_count
    };
    for (index, shift) in [(1i64, 41u32), (2, 50)] {
        if (0..=index).contains(&source_count)
            && (diff >> shift) & 0x1FF == 0x80
            && (r >> shift) & 0x1FF == 0
        {
            diff &= !(0x1FFu128 << shift);
        }
    }
    let two_src = op.starts_with("v_pk_") && !op.contains("fma") && !op.contains("mad");
    if vop3p && source_count == 2 && two_src {
        diff &= !(1u128 << 14);
    }
    diff == 0
}

/// The 32-bit literal of a `v_fma_mix*` when LLVM printed it cut to its low half (`mix_literal`).
pub fn mix_literal(raw: &[u8], printed: &[u8], op: &str) -> Option<u32> {
    if !op.starts_with("v_fma_mix") || raw.len() != 12 || printed.len() != 12 || raw[3] != 0xCC {
        return None;
    }
    if !same_encoding(&raw[..8], &printed[..8], op, 4) {
        return None;
    }
    let stored = le(&raw[8..]) as u32;
    let shown = le(&printed[8..]) as u32;
    (stored != shown && shown == stored & 0xFFFF).then_some(stored)
}

/// True when a `v_fma_mix*` stored with a literal source was printed as the 8-byte form with an inline integer of
/// the same 32-bit value (`mix_literal_inlined`).
pub fn mix_literal_inlined(blob: &[u8], pc: usize, printed: &[u8], op: &str) -> bool {
    if !op.starts_with("v_fma_mix") || printed.len() != 8 || pc + 12 > blob.len() {
        return false;
    }
    let raw = &blob[pc..pc + 12];
    if raw[..4] != printed[..4] || raw[3] != 0xCC {
        return false;
    }
    let (w_raw, w_shown) = (le(&raw[4..8]) as u32, le(&printed[4..8]) as u32);
    let literal = le(&raw[8..12]) as u32;
    let mut changed = false;
    for i in 0..3 {
        let (a, b) = ((w_raw >> (9 * i)) & 0x1FF, (w_shown >> (9 * i)) & 0x1FF);
        if a == b {
            continue;
        }
        if a != 0xFF || !(0x80..=0xD0).contains(&b) {
            return false;
        }
        let value = if b <= 0xC0 {
            b - 0x80
        } else {
            (b - 0xC0).wrapping_neg()
        };
        if value != literal {
            return false;
        }
        changed = true;
    }
    changed && (w_raw >> 27) == (w_shown >> 27)
}

/// Gives every source the stored bytes encode as the literal (SRC 0xff) its 32-bit value (`restore_mix_literal`).
pub fn restore_mix_literal(ins: &mut Insn, raw: &[u8], literal: u32) {
    let w1 = le(&raw[4..8]) as u32;
    for i in 0..3 {
        if (w1 >> (9 * i)) & 0x1FF == 0xFF {
            if let Some(arg) = ins.args.get_mut(1 + i) {
                if matches!(arg.kind, Kind::Imm(_)) {
                    arg.kind = Kind::Imm(i128::from(literal));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignored_vop3_fields() {
        // v_rcp_f32_e64 v0, v1: LLVM prints the unused SRC1 as 0x80, the blob holds 0.
        let printed = [0x00, 0x00, 0xaa, 0xd5, 0x01, 0x00, 0x01, 0x00];
        let raw = [0x00, 0x00, 0xaa, 0xd5, 0x01, 0x00, 0x00, 0x00];
        assert!(same_encoding(&raw, &printed, "v_rcp_f32_e64", 2));
        assert!(!same_encoding(&raw, &printed, "v_add_f32_e64", 3));
        assert!(!same_encoding(
            &[0, 0, 0x80, 0xbf],
            &[1, 0, 0x80, 0xbf],
            "s_nop",
            1
        ));
    }

    #[test]
    fn mix_literals() {
        let mut raw = vec![0, 0, 0x20, 0xcc, 0xff, 0x00, 0x00, 0x04];
        let mut printed = raw.clone();
        raw.extend(0x3c00_4000u32.to_le_bytes());
        printed.extend(0x0000_4000u32.to_le_bytes());
        assert_eq!(
            mix_literal(&raw, &printed, "v_fma_mix_f32"),
            Some(0x3c00_4000)
        );
        let blob = [vec![0; 4], raw.clone()].concat();
        assert!(!mix_literal_inlined(
            &blob,
            4,
            &printed[..8],
            "v_fma_mix_f32"
        ));
    }
}
