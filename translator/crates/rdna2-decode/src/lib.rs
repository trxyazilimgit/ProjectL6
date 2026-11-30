//! Native decoder for AMD RDNA2 (gfx10, gfx1013 family) machine code.
//!
//! [`decode`] reads one instruction into an [`Instruction`]: its encoding, opcode, operands (registers, constants,
//! literals) and modifiers. [`Instruction::to_llvm`] prints it in LLVM's AMDGPU syntax, the input of ProjectL6's
//! Python translator, and [`listing::listing`] writes a whole program as a `.s` listing.
//!
//! Unlike `llvm-mc` (LLVM 21), the decoder reads SGPR ranges that run into s106/s107, keeps VOP3P literals and
//! decodes VOPC with DPP, so a listing never loses or shifts instructions.
//!
//! ```
//! let code = [0x09, 0x03, 0x88, 0xbe]; // s_mov_b32 s8, s9
//! let ins = rdna2_decode::decode(&code, 0).unwrap();
//! assert_eq!(ins.to_llvm(), "s_mov_b32 s8, s9");
//! assert_eq!(ins.size, 4);
//! ```

pub mod decode;
pub mod encoding;
pub mod instruction;
pub mod listing;
pub mod operand;
pub mod print;
pub mod tables;

pub use decode::{decode, DecodeError};
pub use encoding::Encoding;
pub use instruction::{Form, Instruction, Modifiers};
pub use operand::{Operand, Special, SrcMods, Value};
