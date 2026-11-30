//! Decoder tests on hand-written instruction words.

use super::decode;

/// Decodes little-endian dwords and prints the instruction.
fn text(words: &[u32]) -> (String, usize) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ins = decode(&bytes, 0).expect("decodes");
    (ins.to_llvm(), ins.size)
}

#[test]
fn scalar_alu() {
    assert_eq!(text(&[0xbe88_0309]), ("s_mov_b32 s8, s9".into(), 4));
    assert_eq!(text(&[0x808a_1e14]), ("s_sub_u32 s10, s20, s30".into(), 4));
    assert_eq!(
        text(&[0x9390_ff09, 0x000e_0010]),
        ("s_bfe_u32 s16, s9, 0xe0010".into(), 8)
    );
    assert_eq!(text(&[0xbf81_0000]), ("s_endpgm".into(), 4));
}

#[test]
fn vector_alu() {
    assert_eq!(text(&[0x7e00_02f2]), ("v_mov_b32_e32 v0, 1.0".into(), 4));
    assert_eq!(
        text(&[0x3404_0484]),
        ("v_lshlrev_b32_e32 v2, 4, v2".into(), 4)
    );
    assert_eq!(
        text(&[0xd541_870a, 0xeca2_3d14]),
        (
            "v_mad_f32 v10, -|v20|, -|v30|, -|v40| clamp mul:2".into(),
            8
        )
    );
}

#[test]
fn sgpr_ranges_into_vcc() {
    // s_load_dwordx4 s[104:107], s[8:9], 0x40: LLVM 21 rejects the destination range.
    let w0 = (0x3d << 26) | (2 << 18) | (104 << 6) | 4;
    assert_eq!(
        text(&[w0, (0x7d << 25) | 0x40]).0,
        "s_load_dwordx4 s[104:107], s[8:9], 0x40"
    );
}

#[test]
fn smem_and_interp() {
    assert_eq!(
        text(&[0xf408_0204, 0xfa00_0040]).0,
        "s_load_dwordx4 s[8:11], s[8:9], 0x40"
    );
    assert_eq!(
        text(&[0xc80a_0802]).0,
        "v_interp_mov_f32_e32 v2, p0, attr2.x"
    );
}

#[test]
fn ds_append_consume() {
    // vdst only; LLVM rejects a nonzero addr field, so the probes once missed them.
    assert_eq!(text(&[0xd8f8_0008, 0x0400_0000]).0, "ds_append v4 offset:8");
    assert_eq!(
        text(&[0xd8f4_0503, 0x0a00_0000]).0,
        "ds_consume v10 offset:1283"
    );
}

#[test]
fn fma_mix_literal() {
    // The low half 0 is an inline constant, so LLVM prints the stored dword.
    assert_eq!(
        text(&[0xcc20_008b, 0x9200_d0ff, 0x4220_0000]),
        (
            "v_fma_mix_f32 v139, 0x42200000, s104, neg(0) op_sel_hi:[0,1,0]".into(),
            12
        )
    );
}

#[test]
fn bvh_intersect_ray_nsa() {
    // unorm and r128 set, dim 0; three NSA dwords carry eleven more address registers.
    assert_eq!(
        text(&[0xf19c_9f07, 0x000e_442e, 0x3736_262f, 0x3b3a_3938, 0x000f_2a29]),
        (
            "image_bvh64_intersect_ray v[68:71], [v46, v47, v38, v54, v55, v56, v57, v58, v59, v41, v42, v15], s[56:59]"
                .into(),
            20
        )
    );
}

#[test]
fn vopc_dpp_vcc_by_wave_size() {
    use crate::listing::{listing, Header};
    let code = [0xfa, 0x0a, 0x08, 0x7c, 0x05, 0x4e, 0x4c, 0xff];
    let text = |wave64| {
        let h = Header {
            name: "t",
            start: 0,
            end: 8,
            source: "fspx",
            mcpu: "gfx1013",
            wave64,
            lane_mask_pairs: wave64,
        };
        listing(&h, &code)
    };
    assert!(
        text(true).contains("v_cmp_gt_f32_dpp vcc, v5, -v5 quad_perm:[2,3,0,1]"),
        "{}",
        text(true)
    );
    assert!(text(false).contains("v_cmp_gt_f32_dpp vcc_lo, v5, -v5"));
}

#[test]
fn smem_range_into_vcc() {
    // Mesh shaders load T#s into s[100:107], whose last two registers are VCC's encodings (106, 107). llvm-mc
    // refuses the range and slides the listing; the native decoder keeps the 8-byte instruction.
    assert_eq!(
        text(&[0xf42c_191e, 0xfa00_00b8]),
        ("s_buffer_load_dwordx8 s[100:107], s[60:63], 0xb8".into(), 8)
    );
    assert_eq!(
        text(&[0xf40c_1908, 0xfa00_0f00]),
        ("s_load_dwordx8 s[100:107], s[16:17], 0xf00".into(), 8)
    );
}

#[test]
fn gfx103x_signed_byte_dot_products() {
    // The FSPX programs' gfx1030 code (tables::extra). 0xCC165008 0x0C0E0501 is the form llvm-mc does not decode:
    // op_sel 2, op_sel_hi 5 (docs/fspx.md; measured on gfx1036).
    assert_eq!(
        text(&[0xcc16_5008, 0x0c0e_0501]),
        ("v_dot4_i32_i8 v8, v1, v2, v3 op_sel:[0,1,0] op_sel_hi:[1,0,1]".into(), 8)
    );
    assert_eq!(text(&[0xcc16_4008, 0x1c0e_0501]), ("v_dot4_i32_i8 v8, v1, v2, v3".into(), 8));
    assert_eq!(text(&[0xcc16_c008, 0x1c0e_0501]), ("v_dot4_i32_i8 v8, v1, v2, v3 clamp".into(), 8));
    assert_eq!(text(&[0x1a10_0501]), ("v_dot4c_i32_i8_e32 v8, v1, v2".into(), 4));
}

#[test]
fn wave64_lane_mask_scalar_operands_are_pairs() {
    use crate::listing::{listing, Header};
    let text = |code: &[u8], wave64: bool| {
        let h = Header { name: "t", start: 0, end: code.len(), source: "fspx", mcpu: "gfx1013", wave64, lane_mask_pairs: wave64 };
        listing(&h, code)
    };
    // lib_ms_11456: VOPC SDWA with SD=1 writes the pair in wave64 (the loop exit test reads both halves).
    let sdwa = [0xf9, 0xb8, 0x04, 0x7d, 0x1d, 0x96, 0x86, 0x00];
    assert!(text(&sdwa, true).contains("v_cmp_eq_i32_sdwa s[22:23], s29, v92 src0_sel:DWORD src1_sel:BYTE_0"));
    assert!(text(&sdwa, false).contains("v_cmp_eq_i32_sdwa s22, s29, v92"));
    // The mask select of a VOP3 v_cndmask reads the pair.
    let sel = [0x12, 0x00, 0x01, 0xd5, 0x12, 0x23, 0x7a, 0x00];
    assert!(text(&sel, true).contains("v_cndmask_b32_e64 v18, v18, v17, s[30:31]"), "{}", text(&sel, true));
    assert!(text(&sel, false).contains("v_cndmask_b32_e64 v18, v18, v17, s30"));
    // A VOP3 compare's destination, and a VOP3b carry-out and carry-in.
    let cmp = [0x18, 0x00, 0x85, 0xd4, 0xc1, 0x1c, 0x02, 0x00];
    assert!(text(&cmp, true).contains("v_cmp_ne_i32_e64 s[24:25], -1, v14"), "{}", text(&cmp, true));
    let carry = [0x10, 0x18, 0x2a, 0xd5, 0xc1, 0x20, 0x4a, 0x00];
    assert!(
        text(&carry, true).contains("v_subrev_co_ci_u32_e64 v16, s[24:25], -1, v16, s[18:19]"),
        "{}",
        text(&carry, true)
    );
    assert!(text(&carry, false).contains("v_subrev_co_ci_u32_e64 v16, s24, -1, v16, s18"));
}
