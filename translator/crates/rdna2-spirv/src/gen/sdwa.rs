//! SDWA (sub-dword addressing) source and destination selects (`sdwa_src`, `sdwa_dst`).

use super::{File, Gen};

/// (bit offset, width) of an SDWA select (`SDWA_SEL`).
fn select(sel: &str) -> (u32, u32) {
    match sel {
        "BYTE_0" => (0, 8),
        "BYTE_1" => (8, 8),
        "BYTE_2" => (16, 8),
        "BYTE_3" => (24, 8),
        "WORD_0" => (0, 16),
        "WORD_1" => (16, 16),
        _ => (0, 32),
    }
}

impl Gen {
    /// A source narrowed to its select, zero- or sign-extended.
    pub(super) fn sdwa_src(&mut self, v: &str, sel: &str, sext: bool) -> String {
        let (off, width) = select(sel);
        if width == 32 {
            return v.to_string();
        }
        let r = self.tmp();
        let f = if sext {
            "OpBitFieldSExtract"
        } else {
            "OpBitFieldUExtract"
        };
        let (o, w) = (self.cu(off), self.cu(width));
        self.emit(format!("{r} = {f} %uint {v} {o} {w}"));
        r
    }

    /// A result placed at `dst_sel` of VGPR `reg`, the other bits per `dst_unused`.
    pub(super) fn sdwa_dst(&mut self, reg: u32, val: &str, sel: &str, unused: &str) -> String {
        let (off, width) = select(sel);
        if width == 32 {
            return val.to_string();
        }
        let r = self.tmp();
        if unused == "UNUSED_PRESERVE" {
            let old = self.load_reg(File::Vgpr, reg);
            let (o, w) = (self.cu(off), self.cu(width));
            self.emit(format!("{r} = OpBitFieldInsert %uint {old} {val} {o} {w}"));
            return r;
        }
        let lo = self.tmp();
        let ext = if unused == "UNUSED_SEXT" {
            "OpBitFieldSExtract"
        } else {
            "OpBitFieldUExtract"
        };
        let (z, w) = (self.cu(0), self.cu(width));
        self.emit(format!("{lo} = {ext} %uint {val} {z} {w}"));
        let o = self.cu(off);
        self.emit(format!("{r} = OpShiftLeftLogical %uint {lo} {o}"));
        r
    }
}
