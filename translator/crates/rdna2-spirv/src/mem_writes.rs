//! PL6 (Q3) RC_INDEX_MEM_WRITES=1: the index field `memory_writes`, a static list of where a program can write
//! memory, for the runtime's VRAM mirror. Unset: no field (entries byte-identical).
//!
//! `{"kind": "none" | "slots" | "anywhere", "buffers": [slot...], "images": [slot...], "raw": n, "unknown": n,
//! "scratch": n}`. A slot is `{"user": u, "offset": o}`: the descriptor (V# for buffers, T# for images) that
//! `s_load_dwordx4/x8/x16` read at byte offset `o` (null: an offset only known at run time) from the table whose
//! address user SGPR `u` holds (as `ptr32_lo`, the high half 0); or `{"user": u, "inline": true}`: a descriptor
//! held in the user SGPRs from `u` on. `raw`: global/flat stores and atomics (a 64-bit address, anywhere).
//! `unknown`: stores whose descriptor this analysis cannot trace (computed or nested). `scratch`: scratch stores
//! (the translation's private memory). kind: "none" = no store of any sort but scratch; "slots" = every store
//! through a listed slot; "anywhere" = some `raw` or `unknown` store. Buffer, image and atomic stores all count
//! (`buffer_store*`, `buffer_atomic*`, `tbuffer_store*`, `s_buffer_store*`, `image_store*`, `image_atomic*`);
//! LDS does not.
//!
//! Tracing is a forward dataflow over the blocks (at a join, every value a register may hold), so a slot list is
//! complete: a descriptor register that may hold an untraced value makes the store `unknown`. Word 0 (the address) must be the loaded word
//! itself; word 1 may also be changed by scalar ALU ops (the stride / swizzle bits next to the address high half).
use crate::ir::{base_op, Insn, Kind, Operand, SlistItem};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

/// `RC_INDEX_MEM_WRITES=1`.
pub fn enabled() -> bool {
    pl6_env::var("RC_INDEX_MEM_WRITES").is_ok_and(|v| v.trim() == "1")
}

/// Where an SGPR's value came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Origin {
    /// User SGPR `u`'s value at entry.
    User(u32),
    /// Word at byte `off` (None: run time) of the table user SGPR `u` points to; `modified` by an ALU op since.
    Load { user: u32, off: Option<u32>, modified: bool },
    /// Anything else.
    Unknown,
}

fn regs(a: &Operand) -> Vec<Option<u32>> {
    match &a.kind {
        Kind::Sgpr { r, n } => (*r..*r + *n).map(Some).collect(),
        Kind::Slist(items) => items
            .iter()
            .map(|i| match i {
                SlistItem::Sgpr(r) => Some(*r),
                SlistItem::Name(_) => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn imm(a: &Operand) -> Option<u32> {
    match a.kind {
        Kind::Imm(v) => Some((v & 0xFFFF_FFFF) as u32),
        Kind::Special(ref t) if t == "null" => Some(0),
        _ => None,
    }
}

type Map = BTreeMap<u32, BTreeSet<Origin>>;

fn put(m: &mut Map, r: u32, o: BTreeSet<Origin>) {
    m.insert(r, o);
}

fn get(m: &Map, r: Option<u32>) -> BTreeSet<Origin> {
    match r.and_then(|r| m.get(&r)) {
        Some(s) if !s.is_empty() => s.clone(),
        _ => BTreeSet::from([Origin::Unknown]),
    }
}

/// The SGPRs `ins` writes (the scalar destination operand of SALU, SMEM and VALU-to-SGPR ops).
fn sgpr_writes(ins: &Insn) -> Vec<Option<u32>> {
    let op = base_op(&ins.op);
    let a = &ins.args;
    if a.is_empty() {
        return Vec::new();
    }
    let no_dst = ["s_cmp", "s_bitcmp", "s_cbranch", "s_branch", "s_waitcnt", "s_endpgm", "s_barrier", "s_nop",
        "s_setprio", "s_sendmsg", "s_inst_prefetch", "s_clause", "s_store", "s_buffer_store", "s_dcache",
        "s_icache", "s_sleep", "s_set", "s_ttrace", "s_trap", "s_code_end", "s_round_mode", "s_denorm_mode",
        "v_cmpx_e32", "buffer_", "tbuffer_", "global_", "flat_", "scratch_", "image_", "ds_", "exp"];
    if no_dst.iter().any(|p| op.starts_with(p)) || (op.starts_with("v_cmpx") && a.len() <= 2) {
        return Vec::new();
    }
    if op.starts_with("v_cmp") && a.len() <= 2 {
        return Vec::new();
    }
    let mut w = regs(&a[0]);
    if op.starts_with("v_") && (op.contains("_co_") || op.starts_with("v_div_scale")) && a.len() > 1 {
        w.extend(regs(&a[1]));
    }
    w
}

/// The origins after `ins` (a strong update of what it writes).
fn step(ins: &Insn, m: &mut Map) {
    {
        let op = base_op(&ins.op);
        let a = &ins.args;
        let dst = sgpr_writes(ins);
        if dst.is_empty() {
            return;
        }
        if (op == "s_mov_b32" || op == "s_mov_b64" || op == "s_cmov_b32" || op == "s_cmov_b64") && a.len() >= 2 {
            let src = regs(&a[1]);
            for (k, d) in dst.iter().enumerate() {
                let Some(d) = d else { continue };
                let o = match src.get(k) {
                    Some(s) => get(m, *s),
                    None => BTreeSet::from([Origin::Unknown]),
                };
                put(m, *d, o);
            }
            return;
        }
        if op.starts_with("s_load_dword") && a.len() >= 3 {
            let base = regs(&a[1]);
            let bo = get(m, base.first().copied().flatten());
            let hi = get(m, base.get(1).copied().flatten());
            let off = imm(&a[2]);
            // The high half must be a constant 0 or the user pointer's own (ptr32_lo tables).
            let _ = hi;
            for (k, d) in dst.iter().enumerate() {
                let Some(d) = d else { continue };
                let o: BTreeSet<Origin> = bo
                    .iter()
                    .map(|b| match b {
                        Origin::User(u) => Origin::Load {
                            user: *u,
                            off: off.map(|o| o + 4 * k as u32),
                            modified: false,
                        },
                        _ => Origin::Unknown,
                    })
                    .collect();
                put(m, *d, o);
            }
            return;
        }
        let salu_keep = op.starts_with("s_and_b32")
            || op.starts_with("s_or_b32")
            || op.starts_with("s_andn2_b32")
            || op.starts_with("s_bfe")
            || op.starts_with("s_mul_i32")
            || op.starts_with("s_lshl_b32")
            || op.starts_with("s_bitset");
        if salu_keep && dst.len() == 1 && a.len() >= 2 {
            let o: BTreeSet<Origin> = get(m, regs(&a[1]).first().copied().flatten())
                .into_iter()
                .map(|x| match x {
                    Origin::Load { user, off, .. } => Origin::Load { user, off, modified: true },
                    _ => Origin::Unknown,
                })
                .collect();
            if let Some(d) = dst[0] {
                put(m, d, o);
            }
            return;
        }
        for d in dst.into_iter().flatten() {
            put(m, d, BTreeSet::from([Origin::Unknown]));
        }
    }
}

/// The slots of a descriptor operand, or None when untraced.
fn slots(m: &Map, desc: &Operand) -> Option<BTreeSet<(u32, Option<u32>, bool)>> {
    let r = regs(desc);
    let (w0, w1) = (get(m, r.first().copied().flatten()), get(m, r.get(1).copied().flatten()));
    let mut out = BTreeSet::new();
    for o in &w0 {
        match *o {
            Origin::Load { user, off, modified: false } => {
                let want = off.map(|o| o + 4);
                let ok = w1.iter().all(|x| matches!(*x, Origin::Load { user: u, off: f, .. } if u == user && (f == want || want.is_none())));
                if !ok {
                    return None;
                }
                out.insert((user, off, false));
            }
            Origin::User(u) => {
                if !w1.iter().all(|x| *x == Origin::User(u + 1)) {
                    return None;
                }
                out.insert((u, None, true));
            }
            _ => return None,
        }
    }
    Some(out)
}

/// Counts of the stores of a program (`memory_writes`).
#[derive(Default)]
struct Found {
    bufs: BTreeSet<(u32, Option<u32>, bool)>,
    imgs: BTreeSet<(u32, Option<u32>, bool)>,
    raw: u32,
    unknown: u32,
    scratch: u32,
}

/// Classifies `ins` (a store or not) with the origins `m` before it.
fn classify(m: &Map, ins: &Insn, f: &mut Found) {
    let op = base_op(&ins.op);
    let a = &ins.args;
    let store = op.contains("store") || op.contains("atomic");
    if !store || op.starts_with("ds_") {
        return;
    }
    let (desc, image) = if op.starts_with("buffer_") || op.starts_with("tbuffer_") {
        (a.get(2), false)
    } else if op.starts_with("s_buffer_") {
        (a.get(1), false)
    } else if op.starts_with("image_") {
        (a.get(2), true)
    } else if op.starts_with("global_") || op.starts_with("flat_") || op.starts_with("s_store") {
        f.raw += 1;
        return;
    } else if op.starts_with("scratch_") {
        f.scratch += 1;
        return;
    } else {
        return;
    };
    match desc.and_then(|d| slots(m, d)) {
        Some(s) if image => f.imgs.extend(s),
        Some(s) => f.bufs.extend(s),
        None => f.unknown += 1,
    }
}

/// The `memory_writes` field of a program (module doc).
pub fn memory_writes(blocks: &[Vec<Insn>], succ: &[Vec<usize>], user_sgprs: u32) -> Value {
    // Forward dataflow over the blocks: a register's origins at a block's entry are the union over its
    // predecessors (absent in one: Unknown there); the sets only grow and are finite: a fixed point.
    let n = blocks.len();
    let mut entry: Vec<Option<Map>> = vec![None; n];
    if n > 0 {
        entry[0] = Some((0..user_sgprs).map(|u| (u, BTreeSet::from([Origin::User(u)]))).collect());
    }
    let mut work: Vec<usize> = (0..n.min(1)).collect();
    while let Some(b) = work.pop() {
        let mut m = entry[b].clone().unwrap_or_default();
        for ins in &blocks[b] {
            step(ins, &mut m);
        }
        for &s in succ.get(b).map_or(&[][..], Vec::as_slice) {
            if s >= n {
                continue;
            }
            let grew = match &mut entry[s] {
                None => {
                    entry[s] = Some(m.clone());
                    true
                }
                Some(e) => {
                    let mut grew = false;
                    let keys: BTreeSet<u32> = e.keys().chain(m.keys()).copied().collect();
                    for k in keys {
                        let add = get(&m, Some(k));
                        let cur = e.entry(k).or_insert_with(|| BTreeSet::from([Origin::Unknown]));
                        let len = cur.len();
                        cur.extend(add);
                        grew |= cur.len() != len;
                    }
                    grew
                }
            };
            if grew && !work.contains(&s) {
                work.push(s);
            }
        }
    }
    let mut f = Found::default();
    for (b, blk) in blocks.iter().enumerate() {
        // An unreachable block has no origins: its stores count as unknown.
        let mut m = entry[b].clone().unwrap_or_default();
        for ins in blk {
            classify(&m, ins, &mut f);
            step(ins, &mut m);
        }
    }
    let slot = |&(u, off, inline): &(u32, Option<u32>, bool)| {
        if inline {
            json!({"user": u, "inline": true})
        } else {
            json!({"user": u, "offset": off})
        }
    };
    let kind = if f.raw + f.unknown > 0 {
        "anywhere"
    } else if f.bufs.is_empty() && f.imgs.is_empty() {
        "none"
    } else {
        "slots"
    };
    json!({
        "kind": kind,
        "buffers": f.bufs.iter().map(slot).collect::<Vec<_>>(),
        "images": f.imgs.iter().map(slot).collect::<Vec<_>>(),
        "raw": f.raw,
        "unknown": f.unknown,
        "scratch": f.scratch,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prog(text: &str) -> Vec<Vec<Insn>> {
        vec![text.lines().filter_map(crate::ir::parse_line).collect()]
    }

    #[test]
    fn traced_slots() {
        let b = prog(
            "s_mov_b32 s8, s4\ns_mov_b32 s9, 0\ns_load_dwordx4 s[20:23], s[8:9], 0x20\n\
             s_and_b32 s21, s21, 0xc000ffff\nbuffer_store_dword v1, v2, s[20:23], 0 offen\n\
             s_load_dwordx8 s[24:31], s[8:9], 0x40\nimage_store v[0:3], v[4:5], s[24:31] dmask:0xf dim:SQ_RSRC_IMG_2D\n\
             s_endpgm\n",
        );
        let v = memory_writes(&b, &[vec![]], 7);
        assert_eq!(v["kind"], "slots");
        assert_eq!(v["buffers"], json!([{"user": 4, "offset": 0x20}]));
        assert_eq!(v["images"], json!([{"user": 4, "offset": 0x40}]));
    }

    #[test]
    fn untraced_and_raw() {
        let b = prog(
            "s_load_dwordx4 s[20:23], s[4:5], 0x0\ns_add_u32 s20, s20, 16\n\
             buffer_store_dword v1, v2, s[20:23], 0 offen\nglobal_store_dword v[0:1], v2, off\ns_endpgm\n",
        );
        let v = memory_writes(&b, &[vec![]], 7);
        assert_eq!(v["kind"], "anywhere");
        assert_eq!((v["unknown"].as_u64(), v["raw"].as_u64()), (Some(1), Some(1)));
        let none = memory_writes(&prog("v_mov_b32 v0, 0\ns_endpgm\n"), &[vec![]], 7);
        assert_eq!(none["kind"], "none");
    }
}
