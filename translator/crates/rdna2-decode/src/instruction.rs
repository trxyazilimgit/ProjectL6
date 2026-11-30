//! The decoded form of one instruction.

use crate::encoding::Encoding;
use crate::operand::Operand;
use crate::tables::OpInfo;

/// Which variant of a vector-ALU encoding an instruction uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Form {
    /// The encoding's only form.
    Plain,
    /// SDWA: sub-dword selects on VOP1/VOP2/VOPC (source 0 is code 249).
    Sdwa,
    /// DPP16: data-parallel lane permutes (code 250).
    Dpp,
    /// DPP8: eight-lane permutes (code 233, or 234 with fetch-inactive).
    Dpp8,
}

/// SDWA operand selects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Sdwa {
    /// Destination select (0..=6: BYTE_0..BYTE_3, WORD_0, WORD_1, DWORD).
    pub dst_sel: u8,
    /// What happens to the destination bits outside the select (0 pad, 1 sign-extend, 2 preserve).
    pub dst_unused: u8,
    /// Source 0 select.
    pub src0_sel: u8,
    /// Source 1 select.
    pub src1_sel: u8,
    /// Clamp.
    pub clamp: bool,
    /// Output modifier (0 none, 1 ×2, 2 ×4, 3 ÷2).
    pub omod: u8,
}

/// DPP16 controls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Dpp {
    /// The 9-bit `dpp_ctrl` (quad_perm, row_shl, ...).
    pub ctrl: u16,
    /// Row mask.
    pub row_mask: u8,
    /// Bank mask.
    pub bank_mask: u8,
    /// Bound control: out-of-range lanes read zero.
    pub bound_ctrl: bool,
    /// Fetch inactive lanes.
    pub fi: bool,
}

/// Buffer (MUBUF/MTBUF) controls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Buffer {
    /// The 12-bit unsigned byte offset.
    pub offset: u16,
    /// The address includes a VGPR offset.
    pub offen: bool,
    /// The address includes a VGPR index.
    pub idxen: bool,
    /// Globally coherent.
    pub glc: bool,
    /// Device-level coherent.
    pub dlc: bool,
    /// System-level coherent.
    pub slc: bool,
    /// Load to LDS.
    pub lds: bool,
    /// Texture fail enable: one more data register receives the fail status.
    pub tfe: bool,
    /// MTBUF data format (`None` for MUBUF).
    pub format: Option<u8>,
}

/// Image (MIMG) controls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Image {
    /// Data channel mask.
    pub dmask: u8,
    /// Resource dimension (0 1D, 1 2D, 2 3D, 3 cube, 4 1D array, 5 2D array, 6 2D MSAA, 7 2D MSAA array).
    pub dim: u8,
    /// Unnormalized coordinates.
    pub unorm: bool,
    /// Globally coherent.
    pub glc: bool,
    /// Device-level coherent.
    pub dlc: bool,
    /// System-level coherent.
    pub slc: bool,
    /// 128-bit resource descriptor.
    pub r128: bool,
    /// Texture fail enable.
    pub tfe: bool,
    /// LOD warning enable.
    pub lwe: bool,
    /// 16-bit addresses.
    pub a16: bool,
    /// 16-bit data.
    pub d16: bool,
    /// Number of NSA address dwords (0: contiguous address VGPRs).
    pub nsa: u8,
}

/// FLAT/GLOBAL/SCRATCH controls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Flat {
    /// Segment: 0 flat, 1 scratch, 2 global.
    pub seg: u8,
    /// Byte offset: 12-bit signed for global and scratch, 11-bit unsigned for flat.
    pub offset: i16,
    /// Globally coherent.
    pub glc: bool,
    /// System-level coherent.
    pub slc: bool,
    /// Device-level coherent.
    pub dlc: bool,
    /// Load to LDS.
    pub lds: bool,
}

/// Export controls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Export {
    /// Target: 0..=7 mrt, 8 mrtz, 9 null, 12..=16 pos, 20 prim, 32..=63 param.
    pub target: u8,
    /// Channel enable mask.
    pub en: u8,
    /// The data is compressed (two 16-bit values per VGPR).
    pub compr: bool,
    /// Last export of this type.
    pub done: bool,
    /// The EXEC mask is valid (positions and MRTs).
    pub vm: bool,
}

/// Encoding-specific controls that are not operands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Modifiers {
    /// No controls.
    #[default]
    None,
    /// SMEM controls.
    Smem {
        /// Globally coherent.
        glc: bool,
        /// Device-level coherent.
        dlc: bool,
        /// The scalar offset register (125, `null`, when there is none).
        soffset: u8,
    },
    /// VOP3 output controls.
    Vop3 {
        /// Clamp.
        clamp: bool,
        /// Output modifier.
        omod: u8,
        /// `op_sel` bits (sources 0..2, destination in bit 3).
        op_sel: u8,
    },
    /// VOP3P controls.
    Vop3p {
        /// Clamp.
        clamp: bool,
        /// `op_sel`: which half each source's low lane reads.
        op_sel: u8,
        /// `op_sel_hi`: which half each source's high lane reads.
        op_sel_hi: u8,
        /// Negate the low halves.
        neg_lo: u8,
        /// Negate the high halves (abs for the mix ops).
        neg_hi: u8,
    },
    /// VOP1/VOP2/VOPC SDWA selects.
    Sdwa(Sdwa),
    /// VOP1/VOP2/VOPC DPP16 controls.
    Dpp(Dpp),
    /// VOP1/VOP2/VOPC DPP8 lane selects.
    Dpp8 {
        /// Source lane of each of the eight lanes.
        sel: [u8; 8],
        /// Fetch inactive lanes.
        fi: bool,
    },
    /// DS offsets.
    Ds {
        /// Low offset byte (or the first 8-bit offset).
        offset0: u8,
        /// High offset byte (or the second 8-bit offset).
        offset1: u8,
        /// Global data share.
        gds: bool,
    },
    /// Buffer controls.
    Buffer(Buffer),
    /// Image controls.
    Image(Image),
    /// FLAT controls.
    Flat(Flat),
    /// Export controls.
    Export(Export),
    /// VINTRP / VOP3 interpolation: read the high half of the attribute.
    Interp {
        /// High half (16-bit interpolation).
        high: bool,
    },
}

/// One decoded instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Instruction {
    /// The encoding.
    pub encoding: Encoding,
    /// The opcode field value.
    pub opcode: u16,
    /// The opcode's table entry.
    pub info: &'static OpInfo,
    /// Size in bytes, literal and NSA dwords included.
    pub size: usize,
    /// Which variant of the encoding.
    pub form: Form,
    /// The operands, in LLVM's printed order.
    pub operands: Vec<Operand>,
    /// Encoding-specific controls.
    pub mods: Modifiers,
}

impl Instruction {
    /// The mnemonic as LLVM prints it, with the `_sdwa`/`_dpp` suffix of those forms.
    pub fn mnemonic(&self) -> std::borrow::Cow<'static, str> {
        let name = self.info.name;
        match self.form {
            Form::Plain => name.into(),
            Form::Sdwa => format!("{}_sdwa", name.trim_end_matches("_e32")).into(),
            Form::Dpp | Form::Dpp8 => format!("{}_dpp", name.trim_end_matches("_e32")).into(),
        }
    }
}
