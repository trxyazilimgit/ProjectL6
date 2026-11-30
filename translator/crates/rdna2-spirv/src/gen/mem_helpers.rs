//! PL6 (C3, P3): memory-instruction helpers for the compute giants (`RC_MEM_HELPERS`, default off).
//!
//! 44-47% of a compute giant's body is the expansion of its memory instructions (s_load / s_buffer_load /
//! buffer_load: address math, `host_addr`, bounds, guarded loads). The outliner (`outline.rs`) already turns
//! repeated instruction ranges into shared functions, but where helpers are real calls (compute without workgroup
//! memory, `passes::dont_inline`) it is off, and with `RC_OUTLINE_REAL_CALLS=1` it refuses every range with a call
//! in it, i.e. every memory range (each one calls `%h_host_addr`).
//!
//! The switch:
//! * unset / `0`: today's output.
//! * `1` (leaf): `host_addr` is emitted inline in compute (no `%h_host_addr` call, `Gen::mem_leaf`), and the
//!   outliner runs over the memory-instruction ranges only. Each shared function is then a leaf: `%main` calls it,
//!   it calls nothing. This keeps the driver from inlining a call chain (outline_with's exab2 note).
//! * `2` (nested): `host_addr` stays a helper and the outliner may outline memory ranges that call it. Measures the
//!   nesting cost directly against `1`.
//!
//! `RC_MEM_HELPERS_MIN` (default 8): the fewest instructions an outlined memory range has, so only big ranges become
//! functions (the outliner's default of 3 made tiny functions, hypothesis (b) in the C3 notes).
//! With `RC_OUTLINE_REAL_CALLS=1` as well, the other (non-memory) ranges are outlined too (variant V1 + V2).
//! With `RC_NO_NOINLINE=1` the same functions are made but without `DontInline` (variant V4).
//!
//! Where workgroup memory exists the outliner is not run in this mode (`translate_into`); a `host_addr` emitted
//! inline there before the workgroup variable was known simply stays inline (correct, a little bigger).

use super::Gen;

/// The `RC_MEM_HELPERS` mode from its text: 0 off, 1 leaf, 2 nested.
pub(crate) fn parse_mode(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        Some("1") | Some("leaf") => 1,
        Some("2") | Some("nested") => 2,
        _ => 0,
    }
}

/// The `RC_MEM_HELPERS` mode of this process.
pub(crate) fn mode() -> u8 {
    parse_mode(pl6_env::var("RC_MEM_HELPERS").ok().as_deref())
}

/// A source opcode whose expansion is a memory access through `host_addr` (scalar loads, MUBUF/MTBUF, global).
/// Image ops are left out: their ranges hold image handles, which the outliner does not pass.
pub(crate) fn is_mem_op(op: &str) -> bool {
    let op = op.trim();
    op.starts_with("s_load_")
        || op.starts_with("s_buffer_load_")
        || op.starts_with("buffer_load_")
        || op.starts_with("buffer_store_")
        || op.starts_with("tbuffer_load_")
        || op.starts_with("tbuffer_store_")
        || op.starts_with("global_load_")
        || op.starts_with("global_store_")
}

/// How `translate_into` runs the outliner for this module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    pub min_insns: usize,
    pub calls_stay: bool,
    /// Only memory-instruction ranges (false: every range, `RC_OUTLINE_REAL_CALLS=1` given too).
    pub only_mem: bool,
}

impl Plan {
    pub(crate) fn keep(&self, op: &str) -> bool {
        !self.only_mem || is_mem_op(op)
    }
}

/// The plan from the mode and the module: `cs_no_wg` is a compute shader without workgroup memory. `real_calls`
/// does not change the ranges (V2 and V4 must outline the same ones); it only decides `calls_stay` in mode 0
/// semantics, which this plan never uses.
pub(crate) fn plan_for(mode: u8, cs_no_wg: bool, outline_real_calls: bool, min: Option<usize>) -> Option<Plan> {
    if mode == 0 || !cs_no_wg {
        return None;
    }
    Some(Plan {
        min_insns: min.unwrap_or(8),
        // Leaf: no range has a call any more except fmt_decode / desc lookups; keep those in %main.
        calls_stay: mode == 1,
        only_mem: !outline_real_calls,
    })
}

/// [`plan_for`] with this process's environment.
pub(crate) fn plan(cs_no_wg: bool, real_calls: bool) -> Option<Plan> {
    let _ = real_calls;
    let min = pl6_env::var("RC_MEM_HELPERS_MIN").ok().and_then(|v| v.parse().ok());
    plan_for(mode(), cs_no_wg, pl6_env::var_os("RC_OUTLINE_REAL_CALLS").is_some(), min)
}

impl Gen {
    /// `host_addr` is emitted inline even in a compact module: mode 1, a compute shader, no LDS and no exchange
    /// buffer so far (both make the module keep workgroup memory, where the outliner does not run).
    pub(crate) fn mem_leaf(&self) -> bool {
        self.stage == "cs" && !self.uses_lds && !self.x.on && mode() == 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_text() {
        assert_eq!(parse_mode(None), 0);
        assert_eq!(parse_mode(Some("")), 0);
        assert_eq!(parse_mode(Some("0")), 0);
        assert_eq!(parse_mode(Some("1")), 1);
        assert_eq!(parse_mode(Some("leaf")), 1);
        assert_eq!(parse_mode(Some(" 2 ")), 2);
        assert_eq!(parse_mode(Some("nested")), 2);
        assert_eq!(parse_mode(Some("3")), 0);
    }

    #[test]
    fn memory_ops() {
        for op in ["s_load_dwordx4", "s_buffer_load_dwordx16", "buffer_load_format_x", "buffer_load_dword",
            "tbuffer_load_format_xyzw", "buffer_store_dwordx2", "global_load_dword"]
        {
            assert!(is_mem_op(op), "{op}");
        }
        for op in ["v_mul_f32", "image_sample_lz", "s_waitcnt", "ds_read_b32", "v_readlane_b32", ""] {
            assert!(!is_mem_op(op), "{op}");
        }
    }

    #[test]
    fn plans() {
        assert_eq!(plan_for(0, true, false, None), None);
        assert_eq!(plan_for(1, false, false, None), None);
        let p = plan_for(1, true, false, None).expect("plan");
        assert_eq!(p, Plan { min_insns: 8, calls_stay: true, only_mem: true });
        assert!(p.keep("s_buffer_load_dwordx8") && !p.keep("v_add_f32"));
        let p = plan_for(2, true, true, Some(20)).expect("plan");
        assert_eq!(p, Plan { min_insns: 20, calls_stay: false, only_mem: false });
        assert!(p.keep("v_add_f32"));
    }

    /// Two equal memory ranges and two equal ALU ranges: with the memory-only filter only the memory pair becomes a
    /// function.
    #[test]
    fn only_memory_ranges_are_outlined() {
        let head = "OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main \"main\"
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%c2 = OpConstant %uint 2
%c3 = OpConstant %uint 3
%c4 = OpConstant %uint 4
%arr = OpTypeArray %uint %c4
%_ptr_Function_arr = OpTypePointer Function %arr
%_ptr_Function_uint = OpTypePointer Function %uint
";
        let range = |op: &str, n: usize, src: &str, dst: &str| {
            format!(
                "; @x {op}
%a{n} = OpLoad %uint {src}
%b{n} = OpIAdd %uint %a{n} %c1
%k{n} = OpIMul %uint %b{n} %b{n}
%d{n} = OpBitwiseXor %uint %k{n} %a{n}
%e{n} = OpShiftLeftLogical %uint %d{n} %c1
%f{n} = OpIAdd %uint %e{n} %k{n}
%g{n} = OpISub %uint %f{n} %b{n}
%h{n} = OpBitwiseAnd %uint %g{n} %d{n}
%i{n} = OpIAdd %uint %h{n} %c1
%x0_{n} = OpIMul %uint %i{n} %b{n}
%x1_{n} = OpIMul %uint %x0_{n} %b{n}
%x2_{n} = OpIMul %uint %x1_{n} %b{n}
%x3_{n} = OpIMul %uint %x2_{n} %b{n}
%x4_{n} = OpIMul %uint %x3_{n} %b{n}
%x5_{n} = OpIMul %uint %x4_{n} %b{n}
%x6_{n} = OpIMul %uint %x5_{n} %b{n}
%x7_{n} = OpIMul %uint %x6_{n} %b{n}
%x8_{n} = OpIMul %uint %x7_{n} %b{n}
%x9_{n} = OpIMul %uint %x8_{n} %b{n}
%x10_{n} = OpIMul %uint %x9_{n} %b{n}
%x11_{n} = OpIMul %uint %x10_{n} %b{n}
%x12_{n} = OpIMul %uint %x11_{n} %b{n}
%x13_{n} = OpIMul %uint %x12_{n} %b{n}
%x14_{n} = OpIMul %uint %x13_{n} %b{n}
%x15_{n} = OpIMul %uint %x14_{n} %b{n}
OpStore {dst} %x15_{n}
; @e
"
            )
        };
        let mut body = String::new();
        body.push_str(&range("s_buffer_load_dwordx4", 1, "%r0", "%r1"));
        body.push_str(&range("s_buffer_load_dwordx4", 2, "%r2", "%r3"));
        body.push_str(&range("v_mad_u32_u24", 3, "%r1", "%r2"));
        body.push_str(&range("v_mad_u32_u24", 4, "%r3", "%r0"));
        let text = format!(
            "{head}%main = OpFunction %void None %fn
%entry = OpLabel
%v = OpVariable %_ptr_Function_arr Function
%r0 = OpAccessChain %_ptr_Function_uint %v %c0
%r1 = OpAccessChain %_ptr_Function_uint %v %c1
%r2 = OpAccessChain %_ptr_Function_uint %v %c2
%r3 = OpAccessChain %_ptr_Function_uint %v %c3
{body}OpReturn
OpFunctionEnd
"
        );
        let all = crate::outline::outline_only(&text, 3, true, &|_| true);
        let mem = crate::outline::outline_only(&text, 3, true, &is_mem_op);
        assert!(!mem.contains("; @"), "{mem}");
        // Memory only: the two s_buffer_load ranges become calls, the ALU ranges stay in %main.
        assert_eq!(mem.matches("OpFunctionCall").count(), 2, "{mem}");
        assert_eq!(all.matches("OpFunctionCall").count(), 4, "{all}");
        assert_eq!(mem.matches("OpIMul").count(), 3 * 17, "{mem}");
    }
}
