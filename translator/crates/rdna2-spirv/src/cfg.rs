//! Control-flow preparation of a listing: ports of `fold_far_branches` and `reachable_code` in
//! `tools/rdna2spirv.py`.

use crate::gen::Unsupported;
use crate::ir::{Insn, Kind, Operand};
use std::collections::{BTreeSet, HashMap};

/// The branch mnemonics (`BRANCHES`).
pub const BRANCHES: [&str; 7] = [
    "s_branch",
    "s_cbranch_scc0",
    "s_cbranch_scc1",
    "s_cbranch_vccz",
    "s_cbranch_vccnz",
    "s_cbranch_execz",
    "s_cbranch_execnz",
];

fn reg(a: Option<&Operand>) -> Option<u32> {
    match a?.kind {
        Kind::Sgpr { r, .. } | Kind::Vgpr { r, .. } => Some(r),
        _ => None,
    }
}

fn imm(a: Option<&Operand>) -> Option<i128> {
    match a?.kind {
        Kind::Imm(v) => Some(v),
        _ => None,
    }
}

/// Folds `s_getpc_b64 s[a:a+1]; s_add_u32 sa, sa, K; s_addc_u32 sa+1, sa+1, 0|-1; s_setpc_b64 s[a:a+1]` (and the
/// `s_sub_u32`/`s_subb_u32` backward form) into one `s_branch` with an explicit byte target, so the CFG sees an
/// ordinary branch where the code jumps further than `s_branch` reaches.
pub fn fold_far_branches(insns: Vec<Insn>) -> Vec<Insn> {
    let mut out = Vec::with_capacity(insns.len());
    let mut i = 0;
    while i < insns.len() {
        if let Some(folded) = insns.get(i..i + 4).and_then(far_branch) {
            out.push(folded);
            i += 4;
        } else {
            out.push(insns[i].clone());
            i += 1;
        }
    }
    out
}

fn far_branch(w: &[Insn]) -> Option<Insn> {
    if !w.iter().all(|x| x.enc.is_some()) {
        return None;
    }
    let ops: Vec<&str> = w.iter().map(Insn::base_op).collect();
    let backward = match ops.as_slice() {
        ["s_getpc_b64", "s_add_u32", "s_addc_u32", "s_setpc_b64"] => false,
        ["s_getpc_b64", "s_sub_u32", "s_subb_u32", "s_setpc_b64"] => true,
        _ => return None,
    };
    let (g, ad, ac, sp) = (&w[0], &w[1], &w[2], &w[3]);
    let r = match g.args.first()?.kind {
        Kind::Sgpr { r, .. } => r,
        _ => return None,
    };
    let regs = |x: &Insn| [reg(x.args.first()), reg(x.args.get(1))];
    if regs(ad) != [Some(r), Some(r)]
        || regs(ac) != [Some(r + 1), Some(r + 1)]
        || reg(sp.args.first()) != Some(r)
    {
        return None;
    }
    let mut k = (imm(ad.args.get(2))? & 0xFFFF_FFFF) as i64;
    match imm(ac.args.get(2))? & 0xFFFF_FFFF {
        0xFFFF_FFFF => k -= 1 << 32,
        0 => {}
        _ => return None,
    }
    if backward {
        k = -k;
    }
    let enc: Vec<u8> = w
        .iter()
        .flat_map(|x| x.enc.clone().unwrap_or_default())
        .collect();
    Some(Insn {
        op: "s_branch".into(),
        args: Vec::new(),
        mods: Vec::new(),
        enc: Some(enc),
        pc: g.pc,
        target: Some((g.pc as i64 + 4 + k) as usize),
    })
}

/// The instructions reachable from the first, following fall-through and branch targets. Fall-through stops after
/// `s_endpgm`, `s_branch` and `s_setpc_b64`. A branch to something that is not an instruction start, or a
/// fall-through into undecodable words before `code_end`, is refused.
pub fn reachable_code(insns: &[Insn], code_end: Option<usize>) -> Result<Vec<Insn>, Unsupported> {
    let by_pc: HashMap<usize, usize> = insns.iter().enumerate().map(|(k, i)| (i.pc, k)).collect();
    let code_end = insns
        .iter()
        .map(|i| i.pc + i.len())
        .chain([code_end.unwrap_or(0)])
        .max()
        .unwrap_or(0);
    let mut seen = BTreeSet::new();
    let mut work = vec![0usize];
    while let Some(start) = work.pop() {
        let mut k = Some(start);
        while let Some(at) = k.filter(|&at| at < insns.len() && !seen.contains(&at)) {
            seen.insert(at);
            let ins = &insns[at];
            let op = ins.base_op();
            let next = ins.pc + ins.len();
            if BRANCHES.contains(&op) {
                let v = ins
                    .args
                    .iter()
                    .find_map(|a| imm(Some(a)))
                    .map_or(0, |v| (v & 0xFFFF) as i64);
                let target = match ins.target {
                    Some(t) => t as i64,
                    None => next as i64 + 4 * if v & 0x8000 != 0 { v - 0x10000 } else { v },
                };
                let t = usize::try_from(target)
                    .ok()
                    .and_then(|t| by_pc.get(&t).copied());
                work.push(t.ok_or_else(|| Unsupported("branch into data".into()))?);
                if op == "s_branch" {
                    break;
                }
            }
            if op == "s_endpgm" || op == "s_setpc_b64" {
                break;
            }
            k = by_pc.get(&next).copied();
            if k.is_none() && next < code_end {
                return Err(Unsupported(format!(
                    "fall-through into undecodable words ({} at 0x{:x})",
                    ins.op, ins.pc
                )));
            }
        }
    }
    Ok(seen.into_iter().map(|k| insns[k].clone()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_listing;

    fn listing(lines: &[(&str, &[u8])]) -> Vec<Insn> {
        let mut text = String::from("; t  code 0x0..0x100 (fspx), gfx1013, 0 invalid words\n");
        for (t, enc) in lines {
            let e: Vec<String> = enc.iter().map(|b| format!("0x{b:02x}")).collect();
            text.push_str(&format!("\t{t} ; encoding: [{}]\n", e.join(",")));
        }
        parse_listing("t", &text).insns
    }

    #[test]
    fn far_branch_is_folded() {
        let insns = listing(&[
            ("s_getpc_b64 s[4:5]", &[0, 0x1f, 0x84, 0xbe]),
            ("s_add_u32 s4, s4, 0x100", &[0; 8]),
            ("s_addc_u32 s5, s5, 0", &[0; 4]),
            ("s_setpc_b64 s[4:5]", &[4, 0x20, 0x80, 0xbe]),
        ]);
        let f = fold_far_branches(insns);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].op, "s_branch");
        assert_eq!(f[0].target, Some(4 + 0x100));
        assert_eq!(f[0].len(), 20);
    }

    #[test]
    fn reachability() {
        let insns = listing(&[
            ("s_cbranch_scc0 1", &[1, 0, 0x84, 0xbf]),
            ("s_endpgm", &[0, 0, 0x81, 0xbf]),
            ("s_mov_b32 s0, s1", &[1, 3, 0x80, 0xbe]),
            ("s_endpgm", &[0, 0, 0x81, 0xbf]),
            ("s_nop 0", &[0, 0, 0x80, 0xbf]),
        ]);
        let r = reachable_code(&insns, None).unwrap();
        assert_eq!(r.iter().map(|i| i.pc).collect::<Vec<_>>(), [0, 4, 8, 12]);
        let bad = listing(&[("s_branch 5", &[5, 0, 0x82, 0xbf])]);
        assert!(reachable_code(&bad, None).is_err());
        let gap = listing(&[("s_nop 0", &[0, 0, 0x80, 0xbf])]);
        assert!(reachable_code(&gap, Some(8)).is_err());
    }
}
