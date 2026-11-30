//! Beyond Python: register forwarding in `%main` (`translate::Options::forward`).
//!
//! The generator keeps the RDNA2 registers in `Function` variables (`%vgpr`/`%sgpr` elements and scalar
//! variables such as `%active`) and every instruction loads its operands and stores its results. Within one block
//! this pass
//!
//! * replaces a load of a register whose value the block already knows (the last value stored to it, or an earlier
//!   load of it) by that value;
//! * drops a store that a later store to the same register in the same block overwrites before anything reads it;
//! * replaces `OpBitcast T (OpBitcast U x)` by `x` when `x` has type `T`;
//! * removes instructions whose results nothing uses any more (pure operations only), with their decorations.
//!
//! A register is a `Function` pointer of `%main` whose element is fixed (an `OpVariable`, or an `OpAccessChain` of
//! one with constant indices): two such pointers with the same variable and indices are the same register. Any
//! other use of a `Function` pointer (a dynamic index, a call argument, a whole-array access) forgets everything the
//! block knows, so an aliasing access is never forwarded across. Registers are private to the invocation and only
//! `%main` reaches them, so every value the program computes stays the same.

use std::collections::{HashMap, HashSet};

fn parse(line: &str) -> Option<(Option<&str>, &str, Vec<&str>)> {
    let t = line.trim();
    if t.is_empty() || t.starts_with(';') {
        return None;
    }
    let mut it = t.split_whitespace();
    let first = it.next()?;
    if first.starts_with('%') {
        if it.next() != Some("=") {
            return None;
        }
        let op = it.next()?;
        Some((Some(first), op, it.collect()))
    } else {
        Some((None, first, it.collect()))
    }
}

/// [`pure`] instructions whose id operands (after the result type) are all plain values (no struct index).
pub(crate) fn pure_arith(op: &str) -> bool {
    pure(op) && !matches!(op, "OpAccessChain" | "OpInBoundsAccessChain")
}

/// Instructions without side effects whose result may be dropped when unused.
fn pure(op: &str) -> bool {
    matches!(
        op,
        "OpAccessChain"
            | "OpInBoundsAccessChain"
            | "OpBitcast"
            | "OpCopyObject"
            | "OpCompositeExtract"
            | "OpCompositeConstruct"
            | "OpCompositeInsert"
            | "OpVectorShuffle"
            | "OpVectorExtractDynamic"
            | "OpVectorInsertDynamic"
            | "OpSelect"
            | "OpPhi"
            | "OpIAdd"
            | "OpISub"
            | "OpIMul"
            | "OpUDiv"
            | "OpSDiv"
            | "OpUMod"
            | "OpSRem"
            | "OpSMod"
            | "OpSNegate"
            | "OpShiftLeftLogical"
            | "OpShiftRightLogical"
            | "OpShiftRightArithmetic"
            | "OpBitwiseAnd"
            | "OpBitwiseOr"
            | "OpBitwiseXor"
            | "OpNot"
            | "OpBitFieldInsert"
            | "OpBitFieldSExtract"
            | "OpBitFieldUExtract"
            | "OpBitReverse"
            | "OpBitCount"
            | "OpLogicalAnd"
            | "OpLogicalOr"
            | "OpLogicalNot"
            | "OpLogicalEqual"
            | "OpLogicalNotEqual"
            | "OpIEqual"
            | "OpINotEqual"
            | "OpULessThan"
            | "OpULessThanEqual"
            | "OpUGreaterThan"
            | "OpUGreaterThanEqual"
            | "OpSLessThan"
            | "OpSLessThanEqual"
            | "OpSGreaterThan"
            | "OpSGreaterThanEqual"
            | "OpFOrdEqual"
            | "OpFOrdNotEqual"
            | "OpFOrdLessThan"
            | "OpFOrdLessThanEqual"
            | "OpFOrdGreaterThan"
            | "OpFOrdGreaterThanEqual"
            | "OpFUnordEqual"
            | "OpFUnordNotEqual"
            | "OpFUnordLessThan"
            | "OpFUnordLessThanEqual"
            | "OpFUnordGreaterThan"
            | "OpFUnordGreaterThanEqual"
            | "OpIsNan"
            | "OpIsInf"
            | "OpAny"
            | "OpAll"
            | "OpFAdd"
            | "OpFSub"
            | "OpFMul"
            | "OpFDiv"
            | "OpFRem"
            | "OpFMod"
            | "OpFNegate"
            | "OpVectorTimesScalar"
            | "OpDot"
            | "OpUConvert"
            | "OpSConvert"
            | "OpFConvert"
            | "OpConvertFToU"
            | "OpConvertFToS"
            | "OpConvertUToF"
            | "OpConvertSToF"
            | "OpConvertUToPtr"
            | "OpConvertPtrToU"
            | "OpQuantizeToF16"
    )
}

/// GLSL.std.450 instructions that are pure (all but the pointer-writing `Modf`/`Frexp` forms).
fn pure_ext(ops: &[&str]) -> bool {
    ops.get(2).is_some_and(|f| !matches!(*f, "Modf" | "Frexp" | "ModfStruct" | "FrexpStruct" | "InterpolateAtCentroid" | "InterpolateAtSample" | "InterpolateAtOffset"))
}

/// The forwarding pass (see the module documentation).
pub fn forward(text: &str) -> String {
    forward_inner(text).unwrap_or_else(|| text.to_string())
}

fn forward_inner(text: &str) -> Option<String> {
    let lines: Vec<&str> = text.split('\n').collect();
    let main_start = lines.iter().position(|l| l.trim_start().starts_with("%main = OpFunction "))?;
    let main_end = main_start + lines[main_start..].iter().position(|l| l.trim() == "OpFunctionEnd")?;

    // Function pointer types and value types of the module.
    let mut fptr: HashSet<&str> = HashSet::new();
    let mut ty: HashMap<&str, &str> = HashMap::new();
    let mut globals: HashSet<&str> = HashSet::new();
    let mut decos: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, raw) in lines[..main_start].iter().enumerate() {
        let Some((res, op, ops)) = parse(raw) else { continue };
        if let Some(r) = res {
            globals.insert(r);
            if op == "OpTypePointer" && ops.first() == Some(&"Function") {
                fptr.insert(r);
            } else if !op.starts_with("OpType") {
                if let Some(t) = ops.first() {
                    ty.insert(r, t);
                }
            }
        }
        if op == "OpDecorate" {
            if let Some(t) = ops.first() {
                decos.entry(t).or_default().push(i);
            }
        }
    }

    // Register keys: pointer id -> "variable indices".
    let mut key: HashMap<&str, String> = HashMap::new();
    let mut fptr_ids: HashSet<&str> = HashSet::new();
    for raw in &lines[main_start + 1..main_end] {
        let Some((Some(r), op, ops)) = parse(raw) else { continue };
        if let Some(t) = ops.first() {
            ty.insert(r, t);
            if fptr.contains(t) {
                fptr_ids.insert(r);
            }
        }
        match op {
            "OpVariable" => {
                key.insert(r, r.to_string());
            }
            "OpAccessChain" | "OpInBoundsAccessChain" if ops.len() >= 3 && fptr.contains(ops[0]) => {
                if let Some(base) = key.get(ops[1]).cloned() {
                    if ops[2..].iter().all(|x| globals.contains(x)) {
                        key.insert(r, format!("{base} {}", ops[2..].join(" ")));
                    }
                }
            }
            _ => {}
        }
    }
    // A variable that is itself indexed is an aggregate: a load or store of the whole would alias its elements.
    let mut aggregate: HashSet<String> = HashSet::new();
    for raw in &lines[main_start + 1..main_end] {
        if let Some((_, "OpAccessChain" | "OpInBoundsAccessChain", ops)) = parse(raw) {
            if let Some(k) = ops.get(1).and_then(|b| key.get(b)) {
                aggregate.insert(k.clone());
            }
        }
    }

    let mut out: Vec<Option<String>> = Vec::with_capacity(main_end - main_start);
    let mut rename: HashMap<String, String> = HashMap::new();
    let mut known: HashMap<String, String> = HashMap::new();
    let mut pending: HashMap<String, usize> = HashMap::new();
    let mut bitcast_of: HashMap<String, String> = HashMap::new();
    let look = |rename: &HashMap<String, String>, t: &str| -> String {
        let mut x = t.to_string();
        while let Some(y) = rename.get(&x) {
            x = y.clone();
        }
        x
    };
    for raw in &lines[main_start + 1..main_end] {
        let Some((res, op, ops0)) = parse(raw) else {
            out.push(Some(raw.to_string()));
            continue;
        };
        let ops: Vec<String> = ops0.iter().map(|t| if t.starts_with('%') { look(&rename, t) } else { t.to_string() }).collect();
        let line = || {
            let mut s = String::from("         ");
            if let Some(r) = res {
                s.push_str(r);
                s.push_str(" = ");
            }
            s.push_str(op);
            for o in &ops {
                s.push(' ');
                s.push_str(o);
            }
            s
        };
        let reg = |p: &str| key.get(p).filter(|k| !aggregate.contains(*k)).cloned();
        match op {
            "OpLabel" => {
                known.clear();
                pending.clear();
                out.push(Some(raw.to_string()));
                continue;
            }
            "OpLoad" if ops.len() >= 2 => {
                if let Some(k) = reg(&ops[1]) {
                    if let Some(v) = known.get(&k) {
                        rename.insert(res?.to_string(), v.clone());
                        continue;
                    }
                    pending.remove(&k);
                    known.insert(k, res?.to_string());
                } else if fptr_ids.contains(ops[1].as_str()) {
                    pending.clear();
                }
                out.push(Some(line()));
                continue;
            }
            "OpStore" if ops.len() >= 2 => {
                if let Some(k) = reg(&ops[0]) {
                    if ops.len() == 2 {
                        if let Some(&prev) = pending.get(&k) {
                            out[prev] = None;
                        }
                        pending.insert(k.clone(), out.len());
                    } else {
                        pending.remove(&k);
                    }
                    known.insert(k, ops[1].clone());
                } else if fptr_ids.contains(ops[0].as_str()) {
                    known.clear();
                    pending.clear();
                }
                out.push(Some(line()));
                continue;
            }
            "OpBitcast" if ops.len() == 2 => {
                if let Some(src) = bitcast_of.get(&ops[1]) {
                    if ty.get(src.as_str()).copied() == Some(ops[0].as_str()) {
                        rename.insert(res?.to_string(), src.clone());
                        continue;
                    }
                }
                bitcast_of.insert(res?.to_string(), ops[1].clone());
            }
            "OpVariable" => {}
            "OpAccessChain" | "OpInBoundsAccessChain" if res.is_some_and(|r| key.contains_key(r)) => {}
            _ => {
                // Any other use of a register pointer (call argument, dynamic index, copy): forget the block.
                if ops.iter().any(|o| fptr_ids.contains(o.as_str())) {
                    known.clear();
                    pending.clear();
                }
            }
        }
        out.push(Some(line()));
    }

    // Dead pure instructions (iterated: a removed use can free another).
    let mut removed: HashSet<String> = HashSet::new();
    loop {
        let mut used: HashMap<&str, usize> = HashMap::new();
        for l in out.iter().flatten() {
            if let Some((_, _, ops)) = parse(l) {
                for o in ops {
                    if o.starts_with('%') {
                        *used.entry(o).or_default() += 1;
                    }
                }
            }
        }
        let mut dead: Vec<usize> = Vec::new();
        for (i, l) in out.iter().enumerate() {
            let Some(l) = l else { continue };
            let Some((Some(r), op, ops)) = parse(l) else { continue };
            if used.contains_key(r) {
                continue;
            }
            let p = match op {
                "OpLoad" => ops.get(1).is_some_and(|p| fptr_ids.contains(p)),
                "OpExtInst" => pure_ext(&ops),
                _ => pure(op),
            };
            if p && !key.contains_key(r) {
                dead.push(i);
            }
        }
        if dead.is_empty() {
            break;
        }
        for i in dead {
            if let Some(l) = out[i].take() {
                if let Some((Some(r), _, _)) = parse(&l) {
                    removed.insert(r.to_string());
                }
            }
        }
    }

    let mut drop: HashSet<usize> = HashSet::new();
    for r in removed.iter().chain(rename.keys()) {
        if let Some(ls) = decos.get(r.as_str()) {
            drop.extend(ls);
        }
    }
    let mut res: Vec<String> = Vec::with_capacity(lines.len());
    for (i, l) in lines[..=main_start].iter().enumerate() {
        if !drop.contains(&i) {
            res.push(l.to_string());
        }
    }
    res.extend(out.into_iter().flatten());
    res.extend(lines[main_end..].iter().map(|l| l.to_string()));
    Some(res.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forwards_within_a_block() {
        let text = "OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main \"main\"
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %m NoContraction
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%c2 = OpConstant %uint 2
%arr = OpTypeArray %uint %c2
%pa = OpTypePointer Function %arr
%pu = OpTypePointer Function %uint
%main = OpFunction %void None %fn
%entry = OpLabel
%v = OpVariable %pa Function
%r0 = OpAccessChain %pu %v %c0
%r1 = OpAccessChain %pu %v %c1
OpStore %r0 %c1
%a = OpLoad %uint %r0
%f = OpBitcast %float %a
%m = OpFMul %float %f %f
%u = OpBitcast %uint %m
OpStore %r1 %u
%b = OpLoad %uint %r1
%g = OpBitcast %float %b
%dead = OpFMul %float %g %g
%u2 = OpBitcast %uint %g
OpStore %r1 %u2
OpBranch %next
%next = OpLabel
%c = OpLoad %uint %r1
OpStore %r0 %c
OpReturn
OpFunctionEnd";
        let out = forward(text);
        // %a forwarded from the store, %b from %u, %g folded to %m; the first store to %r1 is dead.
        assert!(!out.contains("%a = OpLoad"), "{out}");
        assert!(!out.contains("%b = OpLoad"), "{out}");
        assert!(out.contains("%f = OpBitcast %float %c1"), "{out}");
        assert!(!out.contains("OpStore %r1 %u\n"), "{out}");
        assert!(out.contains("OpStore %r1 %u2"), "{out}");
        assert!(out.contains("%u2 = OpBitcast %uint %m"), "{out}");
        assert!(!out.contains("%dead"), "{out}");
        // The next block loads again.
        assert!(out.contains("%c = OpLoad %uint %r1"), "{out}");
        assert!(out.contains("OpDecorate %m NoContraction"), "{out}");
        crate::asm::assemble_words(&out, "vulkan1.3").expect("assembles");
    }
}
