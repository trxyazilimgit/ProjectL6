//! Hand-written opcodes that `llvm-mc` does not decode for gfx1013 (the generated tables' target) but that code
//! for gfx103x contains: the FidelityFX FSPX programs (docs/fspx.md) use the signed-byte dot products. The slots
//! are empty on gfx1013, so no console word decodes differently. Entries are spelled and laid out as LLVM prints
//! them for gfx1030.

use super::Field::*;
use super::{mods, OpInfo, Slot, Ty};

/// VOP2 opcodes of gfx103x missing from [`super::VOP2`] (sorted by opcode).
pub static VOP2_GFX103: &[OpInfo] = &[OpInfo {
    opcode: 0x00d,
    name: "v_dot4c_i32_i8_e32",
    operands: &[
        Slot { field: Vdst, regs: 1, ty: Ty::None },
        Slot { field: Src0, regs: 1, ty: Ty::B32 },
        Slot { field: Vsrc1, regs: 1, ty: Ty::None },
    ],
    flags: 0,
}];

/// VOP3P opcodes of gfx103x missing from [`super::VOP3P`] (sorted by opcode).
pub static VOP3P_GFX103: &[OpInfo] = &[OpInfo {
    opcode: 0x016,
    name: "v_dot4_i32_i8",
    operands: &[
        Slot { field: Vdst, regs: 1, ty: Ty::None },
        Slot { field: Src0, regs: 1, ty: Ty::B32 },
        Slot { field: Src1, regs: 1, ty: Ty::B32 },
        Slot { field: Src2, regs: 1, ty: Ty::B32 },
    ],
    flags: mods::CLAMP,
}];
