//! Symbolic names LLVM uses for immediate fields: hardware registers, messages, wait counters, image dimensions,
//! SDWA selects, DPP controls and export targets (gfx10 values, from AMD's RDNA2 ISA reference).

use std::fmt::Write;

/// `hwreg(...)` names by register id.
fn hwreg_name(id: u32) -> Option<&'static str> {
    Some(match id {
        1 => "HW_REG_MODE",
        2 => "HW_REG_STATUS",
        3 => "HW_REG_TRAPSTS",
        4 => "HW_REG_HW_ID",
        5 => "HW_REG_GPR_ALLOC",
        6 => "HW_REG_LDS_ALLOC",
        7 => "HW_REG_IB_STS",
        15 => "HW_REG_SH_MEM_BASES",
        16 => "HW_REG_TBA_LO",
        17 => "HW_REG_TBA_HI",
        18 => "HW_REG_TMA_LO",
        19 => "HW_REG_TMA_HI",
        20 => "HW_REG_FLAT_SCR_LO",
        21 => "HW_REG_FLAT_SCR_HI",
        22 => "HW_REG_XNACK_MASK",
        23 => "HW_REG_HW_ID1",
        24 => "HW_REG_HW_ID2",
        25 => "HW_REG_POPS_PACKER",
        29 => "HW_REG_SHADER_CYCLES",
        _ => return None,
    })
}

/// `hwreg(id, offset, size)` from a SOPK immediate: id 5:0, offset 10:6, size - 1 15:11. The offset and size are
/// left out when the field is the whole register.
pub fn hwreg(simm16: u32) -> String {
    let (id, offset, size) = (
        simm16 & 0x3f,
        (simm16 >> 6) & 0x1f,
        ((simm16 >> 11) & 0x1f) + 1,
    );
    let name = hwreg_name(id).map_or_else(|| id.to_string(), str::to_string);
    if offset == 0 && size == 32 {
        format!("hwreg({name})")
    } else {
        format!("hwreg({name}, {offset}, {size})")
    }
}

/// `s_sendmsg` operand as LLVM 21 prints it for gfx10: message 3:0, operation 6:4, stream 9:8. A message LLVM
/// knows with a valid operation prints by name (`sendmsg(MSG_GS, GS_OP_EMIT, 0)`); any other combination of the
/// three fields prints as numbers (`sendmsg(2, 0, 0)`), and a value with other bits set as a plain decimal.
pub fn sendmsg(simm16: u32) -> String {
    let (msg, op, stream) = (simm16 & 0xf, (simm16 >> 4) & 7, (simm16 >> 8) & 3);
    if simm16 & !0x37f & 0xffff != 0 {
        return simm16.to_string();
    }
    let numeric = || format!("sendmsg({msg}, {op}, {stream})");
    let name = match msg {
        1 => "MSG_INTERRUPT",
        2 => "MSG_GS",
        3 => "MSG_GS_DONE",
        4 => "MSG_SAVEWAVE",
        5 => "MSG_STALL_WAVE_GEN",
        6 => "MSG_HALT_WAVES",
        7 => "MSG_ORDERED_PS_DONE",
        8 => "MSG_EARLY_PRIM_DEALLOC",
        9 => "MSG_GS_ALLOC_REQ",
        10 => "MSG_GET_DOORBELL",
        11 => "MSG_GET_DDID",
        15 => "MSG_SYSMSG",
        _ => return numeric(),
    };
    const GS_OPS: [&str; 4] = ["GS_OP_NOP", "GS_OP_CUT", "GS_OP_EMIT", "GS_OP_EMIT_CUT"];
    const SYS_OPS: [&str; 4] = [
        "SYSMSG_OP_ECC_ERR_INTERRUPT",
        "SYSMSG_OP_REG_RD",
        "SYSMSG_OP_HOST_TRAP_ACK",
        "SYSMSG_OP_TTRACE_PC",
    ];
    match msg {
        // MSG_GS needs an operation; MSG_GS_DONE also takes NOP. The stream is printed after an operation.
        2 | 3 if op <= 3 && (op != 0 || msg == 3) => {
            if op == 0 {
                if stream != 0 {
                    return numeric();
                }
                format!("sendmsg({name}, {})", GS_OPS[0])
            } else {
                format!("sendmsg({name}, {}, {stream})", GS_OPS[op as usize])
            }
        }
        2 | 3 => numeric(),
        15 if (1..=4).contains(&op) && stream == 0 => {
            format!("sendmsg({name}, {})", SYS_OPS[op as usize - 1])
        }
        15 => numeric(),
        _ if op == 0 && stream == 0 => format!("sendmsg({name})"),
        _ => numeric(),
    }
}

/// `s_waitcnt` counters from the immediate (gfx10): vmcnt 3:0 and 15:14, expcnt 6:4, lgkmcnt 13:8. LLVM prints the
/// counters that are not at their maximum, or all three when all are.
pub fn waitcnt(simm16: u32) -> String {
    let vm = (simm16 & 0xf) | ((simm16 >> 10) & 0x30);
    let exp = (simm16 >> 4) & 7;
    let lgkm = (simm16 >> 8) & 0x3f;
    let mut parts = Vec::new();
    if vm != 0x3f {
        parts.push(format!("vmcnt({vm})"));
    }
    if exp != 7 {
        parts.push(format!("expcnt({exp})"));
    }
    if lgkm != 0x3f {
        parts.push(format!("lgkmcnt({lgkm})"));
    }
    if parts.is_empty() {
        return format!("vmcnt({vm}) expcnt({exp}) lgkmcnt({lgkm})");
    }
    parts.join(" ")
}

/// `s_waitcnt_depctr` fields: (name, low bit, width, default). LLVM prints the fields that are not at their
/// default, and the raw value in hexadecimal when a bit outside the fields is set or every field is at its
/// default.
const DEPCTR: [(&str, u32, u32, u32); 6] = [
    ("depctr_sa_sdst", 0, 1, 1),
    ("depctr_va_vdst", 12, 4, 0xf),
    ("depctr_va_sdst", 9, 3, 7),
    ("depctr_va_ssrc", 8, 1, 1),
    ("depctr_va_vcc", 1, 1, 1),
    ("depctr_vm_vsrc", 2, 3, 7),
];

/// `s_waitcnt_depctr` operand.
pub fn depctr(v: u32) -> String {
    let known: u32 = DEPCTR
        .iter()
        .map(|&(_, lo, w, _)| ((1 << w) - 1) << lo)
        .sum();
    let parts: Vec<String> = DEPCTR
        .iter()
        .filter(|&&(_, lo, w, d)| (v >> lo) & ((1 << w) - 1) != d)
        .map(|&(n, lo, w, _)| format!("{n}({})", (v >> lo) & ((1 << w) - 1)))
        .collect();
    if v & !known & 0xffff != 0 || parts.is_empty() {
        format!("0x{v:x}")
    } else {
        parts.join(" ")
    }
}

/// MIMG `dim:` names.
pub const DIMS: [&str; 8] = [
    "SQ_RSRC_IMG_1D",
    "SQ_RSRC_IMG_2D",
    "SQ_RSRC_IMG_3D",
    "SQ_RSRC_IMG_CUBE",
    "SQ_RSRC_IMG_1D_ARRAY",
    "SQ_RSRC_IMG_2D_ARRAY",
    "SQ_RSRC_IMG_2D_MSAA",
    "SQ_RSRC_IMG_2D_MSAA_ARRAY",
];

/// SDWA select names.
pub const SDWA_SEL: [&str; 8] = [
    "BYTE_0", "BYTE_1", "BYTE_2", "BYTE_3", "WORD_0", "WORD_1", "DWORD", "7",
];

/// SDWA `dst_unused:` names.
pub const SDWA_UNUSED: [&str; 4] = ["UNUSED_PAD", "UNUSED_SEXT", "UNUSED_PRESERVE", "3"];

/// The DPP16 control (`quad_perm:[...]`, `row_shl:n`, ...), or `None` for a reserved value.
pub fn dpp_ctrl(ctrl: u16) -> Option<String> {
    let n = ctrl & 0xf;
    Some(match ctrl {
        0..=0xff => {
            let mut s = String::from("quad_perm:[");
            for i in 0..4 {
                if i > 0 {
                    s.push(',');
                }
                write!(s, "{}", (ctrl >> (2 * i)) & 3).unwrap();
            }
            s.push(']');
            s
        }
        0x101..=0x10f => format!("row_shl:{n}"),
        0x111..=0x11f => format!("row_shr:{n}"),
        0x121..=0x12f => format!("row_ror:{n}"),
        0x140 => "row_mirror".into(),
        0x141 => "row_half_mirror".into(),
        0x150..=0x15f => format!("row_share:{n}"),
        0x160..=0x16f => format!("row_xmask:{n}"),
        _ => return None,
    })
}

/// Export target names.
pub fn exp_target(t: u8) -> String {
    match t {
        0..=7 => format!("mrt{t}"),
        8 => "mrtz".into(),
        9 => "null".into(),
        12..=16 => format!("pos{}", t - 12),
        20 => "prim".into(),
        32..=63 => format!("param{}", t - 32),
        _ => format!("invalid_target_{t}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_registers() {
        assert_eq!(hwreg(0xf801), "hwreg(HW_REG_MODE)");
        assert_eq!(hwreg(1 | (3 << 11)), "hwreg(HW_REG_MODE, 0, 4)");
    }

    #[test]
    fn wait_counters() {
        assert_eq!(waitcnt(0xc07f), "lgkmcnt(0)");
        assert_eq!(waitcnt(0x3f70), "vmcnt(0)");
    }

    #[test]
    fn dependency_counters() {
        assert_eq!(depctr(0x41), "0x41");
        assert_eq!(depctr(0x0a), "depctr_sa_sdst(0) depctr_va_vdst(0) depctr_va_sdst(0) depctr_va_ssrc(0) depctr_vm_vsrc(2)");
        assert_eq!(depctr(1), "depctr_va_vdst(0) depctr_va_sdst(0) depctr_va_ssrc(0) depctr_va_vcc(0) depctr_vm_vsrc(0)");
    }

    #[test]
    fn dpp_controls() {
        assert_eq!(dpp_ctrl(0xe4).as_deref(), Some("quad_perm:[0,1,2,3]"));
        assert_eq!(dpp_ctrl(0x111).as_deref(), Some("row_shr:1"));
        assert_eq!(dpp_ctrl(0x140).as_deref(), Some("row_mirror"));
    }

    #[test]
    fn messages_and_targets() {
        assert_eq!(sendmsg(9), "sendmsg(MSG_GS_ALLOC_REQ)");
        assert_eq!(sendmsg(3), "sendmsg(MSG_GS_DONE, GS_OP_NOP)");
        assert_eq!(sendmsg(0x13), "sendmsg(MSG_GS_DONE, GS_OP_CUT, 0)");
        assert_eq!(sendmsg(0x222), "sendmsg(MSG_GS, GS_OP_EMIT, 2)");
        assert_eq!(sendmsg(2), "sendmsg(2, 0, 0)");
        assert_eq!(sendmsg(0x103), "sendmsg(3, 0, 1)");
        assert_eq!(sendmsg(0x42), "sendmsg(2, 4, 0)");
        assert_eq!(sendmsg(0x19), "sendmsg(9, 1, 0)");
        assert_eq!(sendmsg(0xf), "sendmsg(15, 0, 0)");
        assert_eq!(
            sendmsg(0x1f),
            "sendmsg(MSG_SYSMSG, SYSMSG_OP_ECC_ERR_INTERRUPT)"
        );
        assert_eq!(sendmsg(0), "sendmsg(0, 0, 0)");
        assert_eq!(sendmsg(0x402), "1026");
        assert_eq!(exp_target(0), "mrt0");
        assert_eq!(exp_target(12), "pos0");
        assert_eq!(exp_target(33), "param1");
    }
}
