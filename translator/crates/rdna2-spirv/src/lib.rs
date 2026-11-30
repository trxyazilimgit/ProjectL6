//! RDNA2 to SPIR-V translation: the Rust port of `tools/rdna2spirv.py`, in progress.
//!
//! Ported so far:
//!
//! * [`asm`]: the SPIR-V assembler of `tools/spirv_asm.py` (text to binary), checked word for word against the
//!   Python assembler and `spirv-as` by `shader-recompiler check-asm`.
//! * [`ir`]: the listing model of `tools/shader_ir.py` (operands, modifiers, encodings, offsets), checked against
//!   the Python parser by `shader-recompiler check-ir`.
//! * [`gen`]: the emission core of `Gen` (ids, constants, bitcasts, register access, EXEC, 32-bit sources),
//!   checked by unit tests against recorded output of the Python generator.
//! * [`cfg`]: far-branch folding and reachability (`fold_far_branches`, `reachable_code`).
//! * [`passes`]: text passes over the finished module (`dedupe_types`, `no_contraction`).
//!
//! The translator itself (instruction semantics, control flow, resource bindings) still runs in Python; the
//! pipeline keeps that path until each part here is measured to produce the same SPIR-V.

pub mod abi;
pub mod asm;
pub mod assemble;
pub mod assemble_vsms;
pub mod cfg;
pub mod emulate;
pub mod encoding;
pub mod gen;
pub mod inputs;
pub mod ir;
pub mod lane_masks;
pub mod mem_writes;
pub mod meta;
pub mod outline;
pub mod passes;
pub mod regfwd;
pub mod stage_vsms;
pub mod w64_emulate_opt;
pub mod w64_lane_local;
pub mod w64_own_bits;
pub mod w64_half;
pub mod w64_spills;
pub mod reduce;
pub mod structure;
pub mod translate;
