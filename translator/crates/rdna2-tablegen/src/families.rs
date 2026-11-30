//! The probe instructions of every encoding family.
//!
//! Field layouts are those of AMD's "RDNA 2" Instruction Set Architecture reference (gfx10), chapter 13
//! ("Microcode Formats"). Each family's base probe puts a distinct register number in every field.

use crate::learn::{Expect, Holds};

/// Sets a source field of probe words to a constant code (an 8- or 9-bit source value).
pub type SetConst = fn(&mut [u32], u32);

/// One encoding family: how to build its probes and what the base probe's fields hold.
pub struct Family {
    /// The table name (`SOP2`, `VOP3`, ...), which is also the generated static's name.
    pub table: &'static str,
    /// The opcode values to try.
    pub opcodes: Vec<u32>,
    /// Probe candidates per opcode, tried in order.
    pub probes: fn(u32) -> Vec<Vec<u32>>,
    /// What each field holds in the probes.
    pub expect: Vec<Expect>,
    /// Source fields that take constants, with how to set them.
    pub consts: Vec<(&'static str, SetConst)>,
}

const fn reg(field: &'static str, file: char, n: u32) -> Expect {
    Expect {
        field,
        holds: Holds::Reg(file, n),
    }
}

const fn imm(field: &'static str, v: u32) -> Expect {
    Expect {
        field,
        holds: Holds::Imm(v),
    }
}

/// VGPR n as a 9-bit source value.
const fn v(n: u32) -> u32 {
    256 + n
}

// ---- scalar ALU -------------------------------------------------------------------------------------------------

fn sop2(op: u32) -> Vec<Vec<u32>> {
    let w = |d: u32, a: u32, b: u32| vec![(0b10 << 30) | (op << 23) | (d << 16) | (b << 8) | a];
    vec![w(10, 20, 30), w(0, 20, 30), w(10, 20, 0)]
}

fn sop1(op: u32) -> Vec<Vec<u32>> {
    let w = |d: u32, a: u32| vec![(0b1_0111_1101 << 23) | (d << 16) | (op << 8) | a];
    vec![w(10, 20), w(0, 20), w(10, 0), w(0, 0)]
}

fn sopc(op: u32) -> Vec<Vec<u32>> {
    let w = |a: u32, b: u32| vec![(0b1_0111_1110 << 23) | (op << 16) | (b << 8) | a];
    vec![w(20, 30), w(20, 0)]
}

fn sopk(op: u32) -> Vec<Vec<u32>> {
    let w0 = (0b1011 << 28) | (op << 23) | (10 << 16) | 0x1234;
    vec![vec![w0], vec![w0, 0x5678_9abc], vec![w0 & !(0x7f << 16)]]
}

fn sopp(op: u32) -> Vec<Vec<u32>> {
    vec![
        vec![(0b1_0111_1111 << 23) | (op << 16) | 0x1234],
        vec![(0b1_0111_1111 << 23) | (op << 16)],
    ]
}

fn set_ssrc0(w: &mut [u32], c: u32) {
    w[0] = (w[0] & !0xff) | c;
}

fn set_ssrc1(w: &mut [u32], c: u32) {
    w[0] = (w[0] & !0xff00) | (c << 8);
}

/// The scalar ALU families.
pub fn scalar() -> Vec<Family> {
    vec![
        Family {
            table: "SOP2",
            opcodes: (0..0x60).collect(),
            probes: sop2,
            expect: vec![
                reg("Sdst", 's', 10),
                reg("Ssrc0", 's', 20),
                reg("Ssrc1", 's', 30),
            ],
            consts: vec![("Ssrc0", set_ssrc0), ("Ssrc1", set_ssrc1)],
        },
        Family {
            table: "SOP1",
            opcodes: (0..0x100).collect(),
            probes: sop1,
            expect: vec![reg("Sdst", 's', 10), reg("Ssrc0", 's', 20)],
            consts: vec![("Ssrc0", set_ssrc0)],
        },
        Family {
            table: "SOPC",
            opcodes: (0..0x80).collect(),
            probes: sopc,
            expect: vec![reg("Ssrc0", 's', 20), reg("Ssrc1", 's', 30)],
            consts: vec![("Ssrc0", set_ssrc0), ("Ssrc1", set_ssrc1)],
        },
        Family {
            table: "SOPK",
            opcodes: (0..0x1d).collect(),
            probes: sopk,
            expect: vec![
                reg("Sdst", 's', 10),
                imm("Simm16", 0x1234),
                imm("Simm32", 0x5678_9abc),
            ],
            consts: vec![],
        },
        Family {
            table: "SOPP",
            opcodes: (0..0x80).collect(),
            probes: sopp,
            expect: vec![imm("Simm16", 0x1234)],
            consts: vec![],
        },
    ]
}

// ---- scalar memory ----------------------------------------------------------------------------------------------

fn smem(op: u32) -> Vec<Vec<u32>> {
    let w = |sdata: u32, sbase: u32| {
        vec![
            (0x3d << 26) | (op << 18) | (sdata << 6) | sbase,
            (0x7d << 25) | 0x1234,
        ]
    };
    vec![w(32, 10), w(0, 10), w(32, 0), w(0, 0)]
}

/// The SMEM family.
pub fn smem_family() -> Family {
    Family {
        table: "SMEM",
        opcodes: (0..0x100).collect(),
        probes: smem,
        expect: vec![
            reg("Sdata", 's', 32),
            imm("SdataImm", 32),
            reg("Sbase", 's', 20),
            imm("Offset", 0x1234),
        ],
        consts: vec![],
    }
}

// ---- vector ALU -------------------------------------------------------------------------------------------------

fn vop1(op: u32) -> Vec<Vec<u32>> {
    let w = |d: u32, s: u32| vec![(0x3f << 25) | (d << 17) | (op << 9) | s];
    vec![w(10, v(20)), w(0, v(20)), w(10, v(0))]
}

fn vop2(op: u32) -> Vec<Vec<u32>> {
    let w0 = (op << 25) | (10 << 17) | (30 << 9) | v(20);
    vec![vec![w0], vec![w0, 0x1234_5678]]
}

fn vopc(op: u32) -> Vec<Vec<u32>> {
    vec![vec![(0x3e << 25) | (op << 17) | (30 << 9) | v(20)]]
}

fn vop3(op: u32) -> Vec<Vec<u32>> {
    let w = |d: u32, a: u32, b: u32, c: u32| {
        vec![(0x35 << 26) | (op << 16) | d, a | (b << 9) | (c << 18)]
    };
    vec![
        w(10, v(20), v(30), v(40)),
        w(10, v(20), v(30), 0),
        w(10, v(20), 0, 0),
        w(10, 0, 0, 0),
        w(0, v(20), v(30), v(40)),
        w(0, v(20), v(30), 0),
        w(0, v(20), 0, 0),
    ]
}

/// The VOP3 base probe with the VOP3B scalar destination (bits 14:8) set to s50.
pub fn vop3_sdst(op: u32) -> Vec<Vec<u32>> {
    vop3(op)
        .into_iter()
        .map(|mut w| {
            w[0] |= 50 << 8;
            w
        })
        .collect()
}

fn vop3p(op: u32) -> Vec<Vec<u32>> {
    // op_sel_hi = all ones (bit 14 and bits 60:59), the packed-math default.
    let w = |a: u32, b: u32, c: u32| {
        vec![
            (0x33 << 26) | (op << 16) | (1 << 14) | 10,
            a | (b << 9) | (c << 18) | (3 << 27),
        ]
    };
    vec![w(v(20), v(30), v(40)), w(v(20), v(30), 0), w(v(20), 0, 0)]
}

fn set_src0_w0(w: &mut [u32], c: u32) {
    w[0] = (w[0] & !0x1ff) | c;
}

fn set_src0(w: &mut [u32], c: u32) {
    w[1] = (w[1] & !0x1ff) | c;
}

fn set_src1(w: &mut [u32], c: u32) {
    w[1] = (w[1] & !(0x1ff << 9)) | (c << 9);
}

fn set_src2(w: &mut [u32], c: u32) {
    w[1] = (w[1] & !(0x1ff << 18)) | (c << 18);
}

/// The vector ALU families (VOP3 is handled separately for its VOP3B destination).
pub fn vector() -> Vec<Family> {
    let vop_expect = vec![
        reg("Vdst", 'v', 10),
        reg("SdstVdst", 's', 10),
        reg("Src0", 'v', 20),
        reg("Vsrc1", 'v', 30),
        imm("LiteralK", 0x1234_5678),
    ];
    let vop3_expect = vec![
        reg("Vdst", 'v', 10),
        reg("SdstVdst", 's', 10),
        reg("Src0", 'v', 20),
        reg("Src1", 'v', 30),
        reg("Src2", 'v', 40),
        reg("Sdst", 's', 50),
    ];
    vec![
        Family {
            table: "VOP1",
            opcodes: (0..0x100).collect(),
            probes: vop1,
            expect: vop_expect.clone(),
            consts: vec![("Src0", set_src0_w0)],
        },
        Family {
            table: "VOP2",
            opcodes: (0..0x3e).collect(),
            probes: vop2,
            expect: vop_expect.clone(),
            consts: vec![("Src0", set_src0_w0)],
        },
        Family {
            table: "VOPC",
            opcodes: (0..0x100).collect(),
            probes: vopc,
            expect: vop_expect,
            consts: vec![("Src0", set_src0_w0)],
        },
        Family {
            table: "VOP3",
            opcodes: (0..0x400).collect(),
            probes: vop3,
            expect: vop3_expect.clone(),
            consts: vec![("Src0", set_src0), ("Src1", set_src1), ("Src2", set_src2)],
        },
        Family {
            table: "VOP3P",
            opcodes: (0..0x80).collect(),
            probes: vop3p,
            expect: vop3_expect,
            consts: vec![("Src0", set_src0), ("Src1", set_src1), ("Src2", set_src2)],
        },
    ]
}

// ---- vector memory ----------------------------------------------------------------------------------------------

fn ds(op: u32) -> Vec<Vec<u32>> {
    let w = |d: u32, a: u32, d0: u32, d1: u32| {
        vec![
            (0x36 << 26) | (op << 18) | (5 << 8) | 3,
            (d << 24) | (d1 << 16) | (d0 << 8) | a,
        ]
    };
    vec![
        w(10, 20, 30, 40),
        w(10, 20, 30, 0),
        w(10, 20, 0, 0),
        w(0, 20, 30, 40),
        w(0, 20, 30, 0),
        w(0, 20, 0, 0),
        // ds_append / ds_consume take only vdst: LLVM rejects a nonzero addr field.
        w(10, 0, 0, 0),
    ]
}

/// MUBUF opcodes are 8 bits: bits 24:18 and bit 25.
pub fn mubuf_word0(op: u32) -> u32 {
    (0x38 << 26) | ((op & 0x7f) << 18) | ((op >> 7) << 25)
}

fn mubuf(op: u32) -> Vec<Vec<u32>> {
    let w = |data: u32| {
        vec![
            mubuf_word0(op) | (1 << 12) | 0x123,
            (30 << 24) | (5 << 16) | (data << 8) | 20,
        ]
    };
    vec![w(10), w(0)]
}

/// MTBUF opcodes are 4 bits: bits 18:16 and bit 53 (bit 21 of the second dword).
pub fn mtbuf_words(op: u32, format: u32) -> [u32; 2] {
    [
        (0x3a << 26) | (format << 19) | ((op & 7) << 16),
        (op >> 3) << 21,
    ]
}

fn mtbuf(op: u32) -> Vec<Vec<u32>> {
    let [w0, w1] = mtbuf_words(op, 0x3f);
    vec![vec![
        w0 | (1 << 12) | 0x123,
        w1 | (30 << 24) | (5 << 16) | (10 << 8) | 20,
    ]]
}

/// MIMG opcodes are 8 bits: bits 24:18 and bit 0.
pub fn mimg_word0(op: u32) -> u32 {
    (0x3c << 26) | ((op & 0x7f) << 18) | (op >> 7)
}

fn mimg(op: u32) -> Vec<Vec<u32>> {
    // Loads and stores have no sampler: LLVM rejects them with a nonzero ssamp field.
    let w = |data: u32, samp: u32| {
        vec![
            mimg_word0(op) | (0xf << 8) | (1 << 3),
            (samp << 21) | (5 << 16) | (data << 8) | 20,
        ]
    };
    // The BVH intersect-ray opcodes decode only with unorm and r128 set and dim 0.
    let bvh = vec![
        mimg_word0(op) | (0xf << 8) | BVH_BITS,
        (5 << 16) | (10 << 8) | 20,
    ];
    vec![w(10, 10), w(0, 10), w(10, 0), w(0, 0), bvh]
}

/// The word-0 bits LLVM requires of `image_bvh*_intersect_ray`: unorm (12) and r128 (15).
pub const BVH_BITS: u32 = (1 << 12) | (1 << 15);

fn flat_seg(op: u32, seg: u32) -> Vec<Vec<u32>> {
    let w = |d: u32, data: u32, saddr: u32| {
        vec![
            (0x37 << 26) | (op << 18) | (seg << 14) | 0x123,
            (d << 24) | (saddr << 16) | (data << 8) | 20,
        ]
    };
    vec![
        w(10, 30, 0x7d),
        w(10, 0, 0x7d),
        w(0, 30, 0x7d),
        w(0, 0, 0x7d),
    ]
}

fn flat(op: u32) -> Vec<Vec<u32>> {
    flat_seg(op, 0)
}

fn scratch(op: u32) -> Vec<Vec<u32>> {
    flat_seg(op, 1)
}

fn global(op: u32) -> Vec<Vec<u32>> {
    flat_seg(op, 2)
}

/// The vector memory families.
pub fn memory() -> Vec<Family> {
    let buf = vec![
        reg("Vdata", 'v', 10),
        reg("Vaddr", 'v', 20),
        reg("Srsrc", 's', 20),
        reg("Soffset", 's', 30),
    ];
    let flat_expect = vec![
        reg("Vdst", 'v', 10),
        reg("Vaddr", 'v', 20),
        reg("Vdata", 'v', 30),
        reg("Saddr", 's', 40),
    ];
    vec![
        Family {
            table: "DS",
            opcodes: (0..0x100).collect(),
            probes: ds,
            expect: vec![
                reg("Vdst", 'v', 10),
                reg("Vaddr", 'v', 20),
                reg("Vdata", 'v', 30),
                reg("Data1", 'v', 40),
            ],
            consts: vec![],
        },
        Family {
            table: "MUBUF",
            opcodes: (0..0x100).collect(),
            probes: mubuf,
            expect: buf.clone(),
            consts: vec![],
        },
        Family {
            table: "MTBUF",
            opcodes: (0..0x10).collect(),
            probes: mtbuf,
            expect: buf,
            consts: vec![],
        },
        Family {
            table: "MIMG",
            opcodes: (0..0x100).collect(),
            probes: mimg,
            expect: vec![
                reg("Vdata", 'v', 10),
                reg("Vaddr", 'v', 20),
                reg("Srsrc", 's', 20),
                reg("Ssamp", 's', 40),
            ],
            consts: vec![],
        },
        Family {
            table: "FLAT",
            opcodes: (0..0x80).collect(),
            probes: flat,
            expect: flat_expect.clone(),
            consts: vec![],
        },
        Family {
            table: "SCRATCH",
            opcodes: (0..0x80).collect(),
            probes: scratch,
            expect: flat_expect.clone(),
            consts: vec![],
        },
        Family {
            table: "GLOBAL",
            opcodes: (0..0x80).collect(),
            probes: global,
            expect: flat_expect,
            consts: vec![],
        },
    ]
}
