//! Barrier rounds (SHADER-91): a native wave32 compute shader whose s_barrier is not in uniform control flow runs
//! its blocks in rounds, each s_barrier ending a segment (`x_split`, `x_spill`, `bar_scheduler`,
//! `bar_scheduler_tail` and `bar_counts_in_lds` in `tools/rdna2spirv.py`).

use super::{Gen, Unsupported};

impl Gen {
    /// Whether the round counts borrow LDS word 0 instead of `%x_buf` (`bar_counts_in_lds`, SHADER-579): only when
    /// the 12 bytes of `%x_buf` would take the workgroup memory past 16384 B. `lds_used`: assume the LDS is used
    /// (before any code is generated).
    pub fn bar_counts_in_lds(&self, lds_used: Option<bool>) -> bool {
        let used = lds_used.unwrap_or(self.uses_lds);
        self.bar_rounds && used && 4 * self.lds_dwords + 12 > 16384
    }

}

/// `(%id, opcode, first operand when it is an id)` of a definition line (`_DEF`).
fn def_of(line: &str) -> Option<(&str, &str, Option<&str>)> {
    let (id, rest) = line.split_once(" = ")?;
    if !id.starts_with('%') || id.len() < 2 || !id[1..].bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_') {
        return None;
    }
    let mut words = rest.split(' ');
    let opc = words.next()?;
    if !opc.starts_with("Op") {
        return None;
    }
    let ty = words.next().filter(|w| {
        w.starts_with('%') && w.len() > 1 && w[1..].bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
    });
    Some((id, opc, ty))
}

/// The `%\w+` tokens of a line, in order.
fn id_refs(line: &str) -> Vec<&str> {
    let b = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let mut j = i + 1;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') {
                j += 1;
            }
            if j > i + 1 {
                out.push(&line[i..j]);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// Replaces whole `%\w+` tokens by `rename`.
fn rename_refs(line: &str, rename: &std::collections::HashMap<String, String>) -> String {
    let b = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let (mut i, mut last) = (0, 0);
    while i < b.len() {
        if b[i] == b'%' {
            let mut j = i + 1;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') {
                j += 1;
            }
            if let Some(to) = rename.get(&line[i..j]) {
                out.push_str(&line[last..i]);
                out.push_str(to);
                last = j;
            }
            i = j.max(i + 1);
        } else {
            i += 1;
        }
    }
    out.push_str(&line[last..]);
    out
}

/// The segments of one block run in different rounds, so an SSA value defined in one and used in a later one goes
/// through a Function variable: stored at the end of its segment, loaded under a new id where used (`x_spill`).
pub(crate) fn x_spill(g: &mut Gen, parts: Vec<Vec<String>>) -> Result<Vec<Vec<String>>, Unsupported> {
    // ref -> (segment, type, spill variable)
    let mut defs: std::collections::HashMap<String, (usize, Option<String>, Option<String>)> =
        std::collections::HashMap::new();
    let mut out: Vec<Vec<String>> = Vec::new();
    for (k, part) in parts.iter().enumerate() {
        let mut used: Vec<String> = Vec::new();
        for line in part {
            for r in id_refs(line) {
                if defs.contains_key(r) && !used.iter().any(|u| u == r) {
                    used.push(r.to_string());
                }
            }
        }
        let mut loads = Vec::new();
        let mut rename = std::collections::HashMap::new();
        for r in &used {
            let (seg, typ, var) = defs[r].clone();
            let typ_s = typ.clone().unwrap_or_default();
            let var = match var {
                Some(v) => v,
                None => {
                    if typ.is_none() || typ_s.starts_with("%_ptr") {
                        return Err(Unsupported("barrier rounds: a pointer lives across a round".into()));
                    }
                    let ptr = match typ_s.as_str() {
                        "%uint" => "%_ptr_Function_uint".to_string(),
                        "%bool" => "%_ptr_Function_bool".to_string(),
                        t => g
                            .x.ptr_types
                            .entry(t.to_string())
                            .or_insert_with(|| format!("%_ptr_Function_x_{}", &t[1..]))
                            .clone(),
                    };
                    let v = format!("%xs_{}", &r[1..]);
                    g.x.spills.push((v.clone(), ptr));
                    out[seg].push(format!("OpStore {v} {r}"));
                    defs.insert(r.clone(), (seg, typ.clone(), Some(v.clone())));
                    v
                }
            };
            let new = format!("{r}_r{k}");
            loads.push(format!("{new} = OpLoad {typ_s} {var}"));
            rename.insert(r.clone(), new);
        }
        let body: Vec<String> = if rename.is_empty() {
            part.clone()
        } else {
            part.iter().map(|l| rename_refs(l, &rename)).collect()
        };
        loads.extend(body);
        out.push(loads);
        for line in part {
            if let Some((id, opc, ty)) = def_of(line) {
                if opc != "OpLabel" {
                    defs.insert(id.to_string(), (k, ty.map(str::to_string), None));
                }
            }
        }
    }
    Ok(out)
}

/// The round scheduler's head (`bar_scheduler`): the first two lines are the Function variables `%pc` and
/// `%done`.
pub(crate) fn bar_scheduler(g: &Gen) -> Vec<String> {
    let c = |v: u32| g.consts[&v].clone();
    let [sx, sy, _] = g.cs.as_ref().expect("compute").size;
    let in_lds = g.bar_counts_in_lds(None);
    let mut l: Vec<String> = vec![
        "%pc = OpVariable %_ptr_Function_uint Function %c0".into(),
        "%done = OpVariable %_ptr_Function_bool Function %false".into(),
        "%xb_lid = OpLoad %v3uint %local_id".into(),
        "%xb_lx = OpCompositeExtract %uint %xb_lid 0".into(),
        "%xb_ly = OpCompositeExtract %uint %xb_lid 1".into(),
        "%xb_lz = OpCompositeExtract %uint %xb_lid 2".into(),
        format!("%xb_ly2 = OpIMul %uint %xb_ly {}", c(sx)),
        format!("%xb_lz2 = OpIMul %uint %xb_lz {}", c(sx * sy)),
        "%xb_lxy = OpIAdd %uint %xb_lx %xb_ly2".into(),
        "%xb_li = OpIAdd %uint %xb_lxy %xb_lz2".into(),
        format!("%xb_first = OpIEqual %bool %xb_li {}", c(0)),
    ];
    if !in_lds {
        l.extend([
            "OpSelectionMerge %xb_z_end None".into(),
            "OpBranchConditional %xb_first %xb_z %xb_z_end".into(),
            "%xb_z = OpLabel".into(),
            format!("%xb_zp = OpAccessChain %_ptr_WG_uint_x %x_buf {}", c(0)),
            format!("OpStore %xb_zp {}", c(0)),
            "OpBranch %xb_z_end".into(),
            "%xb_z_end = OpLabel".into(),
            format!("OpControlBarrier {} {} {}", c(2), c(2), c(0x108)),
        ]);
    }
    l.extend([
        "OpBranch %loop_head".into(),
        "%loop_head = OpLabel".into(),
        "OpLoopMerge %loop_exit %loop_cont None".into(),
        "OpBranch %xb_round".into(),
        "%xb_round = OpLabel".into(),
        "%xb_itv = OpLoad %uint %x_it".into(),
    ]);
    if !in_lds {
        l.extend([
            format!("%xb_s = OpUMod %uint %xb_itv {}", c(3)),
            format!("%xb_n1 = OpIAdd %uint %xb_itv {}", c(1)),
            format!("%xb_sn = OpUMod %uint %xb_n1 {}", c(3)),
            "OpSelectionMerge %xb_r_end None".into(),
            "OpBranchConditional %xb_first %xb_r %xb_r_end".into(),
            "%xb_r = OpLabel".into(),
            "%xb_rp = OpAccessChain %_ptr_WG_uint_x %x_buf %xb_sn".into(),
            format!("OpStore %xb_rp {}", c(0)),
            "OpBranch %xb_r_end".into(),
            "%xb_r_end = OpLabel".into(),
        ]);
    }
    let mut cases: Vec<u32> = (0..g.blocks.len() as u32).chain(g.x.segs.keys().copied()).collect();
    cases.sort_unstable();
    let cases: Vec<String> = cases.iter().map(|i| format!("{i} %blk{i}")).collect();
    l.extend([
        "%xb_d = OpLoad %bool %done".into(),
        "OpSelectionMerge %xb_ran None".into(),
        "OpBranchConditional %xb_d %xb_ran %xb_run".into(),
        "%xb_run = OpLabel".into(),
        "OpBranch %xb_in_head".into(),
        "%xb_in_head = OpLabel".into(),
        "OpLoopMerge %xb_in_merge %xb_in_cont None".into(),
        "OpBranch %dispatch".into(),
        "%dispatch = OpLabel".into(),
        "%pcv = OpLoad %uint %pc".into(),
        "OpSelectionMerge %sw_merge None".into(),
        format!("OpSwitch %pcv %sw_default {}", cases.join(" ")),
    ]);
    l
}

/// The end of a round, after the switch (`bar_scheduler_tail`).
pub(crate) fn bar_scheduler_tail(g: &Gen) -> Vec<String> {
    let c = |v: u32| g.consts[&v].clone();
    let bar = format!("OpControlBarrier {} {} {}", c(2), c(2), c(0x108));
    let mut l: Vec<String> = [
        "%sw_default = OpLabel",
        "OpStore %done %true",
        "OpBranch %sw_merge",
        "%sw_merge = OpLabel",
        "OpBranch %xb_in_cont",
        "%xb_in_cont = OpLabel",
        "%xb_d1 = OpLoad %bool %done",
        "%xb_b1 = OpLoad %bool %x_bar",
        "%xb_stop = OpLogicalOr %bool %xb_d1 %xb_b1",
        "OpBranchConditional %xb_stop %xb_in_merge %xb_in_head",
        "%xb_in_merge = OpLabel",
    ]
    .map(String::from)
    .to_vec();
    if g.bar_counts_in_lds(None) {
        l.extend([
            "OpBranch %xb_ran".into(),
            "%xb_ran = OpLabel".into(),
            bar.clone(),
            format!("%xb_wp = OpAccessChain %_ptr_WG_uint %lds {}", c(0)),
            "OpSelectionMerge %xb_sv_end None".into(),
            "OpBranchConditional %xb_first %xb_sv %xb_sv_end".into(),
            "%xb_sv = OpLabel".into(),
            "%xb_old = OpLoad %uint %xb_wp".into(),
            "OpStore %xb_save %xb_old".into(),
            format!("OpStore %xb_wp {}", c(0)),
            "OpBranch %xb_sv_end".into(),
            "%xb_sv_end = OpLabel".into(),
            bar.clone(),
            "%xb_d2 = OpLoad %bool %done".into(),
            "OpSelectionMerge %xb_c_end None".into(),
            "OpBranchConditional %xb_d2 %xb_c_end %xb_c".into(),
            "%xb_c = OpLabel".into(),
            format!("%xb_ca = OpAtomicIAdd %uint %xb_wp {} {} {}", c(2), c(0), c(1)),
            "OpBranch %xb_c_end".into(),
            "%xb_c_end = OpLabel".into(),
            bar.clone(),
            "%xb_left = OpLoad %uint %xb_wp".into(),
            bar.clone(),
            "OpSelectionMerge %xb_rs_end None".into(),
            "OpBranchConditional %xb_first %xb_rs %xb_rs_end".into(),
            "%xb_rs = OpLabel".into(),
            "%xb_old2 = OpLoad %uint %xb_save".into(),
            "OpStore %xb_wp %xb_old2".into(),
            "OpBranch %xb_rs_end".into(),
            "%xb_rs_end = OpLabel".into(),
            "OpBranch %loop_cont".into(),
            "%loop_cont = OpLabel".into(),
            bar,
            "OpStore %x_bar %false".into(),
            format!("%xb_it1 = OpIAdd %uint %xb_itv {}", c(1)),
            "OpStore %x_it %xb_it1".into(),
            format!("%xb_fin = OpIEqual %bool %xb_left {}", c(0)),
            "OpBranchConditional %xb_fin %loop_exit %loop_head".into(),
            "%loop_exit = OpLabel".into(),
        ]);
        return l;
    }
    l.extend([
        "%xb_d2 = OpLoad %bool %done".into(),
        "OpSelectionMerge %xb_c_end None".into(),
        "OpBranchConditional %xb_d2 %xb_c_end %xb_c".into(),
        "%xb_c = OpLabel".into(),
        "%xb_cp = OpAccessChain %_ptr_WG_uint_x %x_buf %xb_s".into(),
        format!("%xb_ca = OpAtomicIAdd %uint %xb_cp {} {} {}", c(2), c(0), c(1)),
        "OpBranch %xb_c_end".into(),
        "%xb_c_end = OpLabel".into(),
        "OpBranch %xb_ran".into(),
        "%xb_ran = OpLabel".into(),
        "OpBranch %loop_cont".into(),
        "%loop_cont = OpLabel".into(),
        bar,
        "%xb_lp = OpAccessChain %_ptr_WG_uint_x %x_buf %xb_s".into(),
        "%xb_left = OpLoad %uint %xb_lp".into(),
        "OpStore %x_bar %false".into(),
        format!("%xb_it1 = OpIAdd %uint %xb_itv {}", c(1)),
        "OpStore %x_it %xb_it1".into(),
        format!("%xb_fin = OpIEqual %bool %xb_left {}", c(0)),
        "OpBranchConditional %xb_fin %loop_exit %loop_head".into(),
        "%loop_exit = OpLabel".into(),
    ]);
    l
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_used_in_a_later_segment_goes_through_a_variable() {
        let mut g = Gen::new("cs", false, false);
        let parts = vec![
            vec!["%t1 = OpIAdd %uint %c1 %c2".to_string(), "OpStore %pc %c9".to_string()],
            vec!["%t2 = OpIMul %uint %t1 %t1".to_string()],
        ];
        let out = x_spill(&mut g, parts).expect("spill");
        assert_eq!(out[0].last().unwrap(), "OpStore %xs_t1 %t1");
        assert_eq!(out[1][0], "%t1_r1 = OpLoad %uint %xs_t1");
        assert_eq!(out[1][1], "%t2 = OpIMul %uint %t1_r1 %t1_r1");
        assert_eq!(g.x.spills, vec![("%xs_t1".to_string(), "%_ptr_Function_uint".to_string())]);
    }

    #[test]
    fn a_pointer_across_a_round_is_refused() {
        let mut g = Gen::new("cs", false, false);
        let parts = vec![
            vec!["%p = OpAccessChain %_ptr_Function_uint %vgpr %c1".to_string()],
            vec!["OpStore %p %c0".to_string()],
        ];
        assert!(x_spill(&mut g, parts).is_err());
    }

    #[test]
    fn the_count_moves_to_lds_only_past_16_kib() {
        let mut g = Gen::new("cs", false, false);
        g.bar_rounds = true;
        g.uses_lds = true;
        g.lds_dwords = 1024;
        assert!(!g.bar_counts_in_lds(None));
        assert_eq!(g.x_buf_bytes(), 12);
        g.lds_dwords = 4096;
        assert!(g.bar_counts_in_lds(None));
        assert_eq!(g.x_buf_bytes(), 0);
    }
}
