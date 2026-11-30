//! GLOBAL memory (the FLAT encoding's global segment): ports of `Gen.global_address`, `global_mem`,
//! `global_byte_ptr`, `global_sub`, `global_atomic`, `global_atomic_float` and `global_atomic_x2`.
//!
//! An access goes to an Xbox GPU VA, (saddr: an SGPR pair + the zero-extended 32-bit vaddr | off: a VGPR pair)
//! plus the signed 12-bit instruction offset, translated to a host address through `host_addr`. Python has no
//! flat_* or scratch_* support, so neither has this port.

use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};

/// 8- and 16-bit global stores and the d16 loads (`GLOBAL_SUB`): (bytes, store, signed, VGPR half or `None`).
fn global_sub_entry(op: &str) -> Option<(u32, bool, bool, Option<u32>)> {
    Some(match op {
        "global_store_byte" => (1, true, false, None),
        "global_store_byte_d16_hi" => (1, true, false, Some(1)),
        "global_store_short" => (2, true, false, None),
        "global_store_short_d16_hi" => (2, true, false, Some(1)),
        "global_load_ubyte_d16" => (1, false, false, Some(0)),
        "global_load_ubyte_d16_hi" => (1, false, false, Some(1)),
        "global_load_sbyte_d16" => (1, false, true, Some(0)),
        "global_load_sbyte_d16_hi" => (1, false, true, Some(1)),
        "global_load_short_d16" => (2, false, false, Some(0)),
        "global_load_short_d16_hi" => (2, false, false, Some(1)),
        _ => return None,
    })
}

/// The 32-bit buffer/global atomics and their SPIR-V op (`BUF_ATOMICS`).
pub(super) fn buf_atomic_op(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "add" => "OpAtomicIAdd",
        "sub" => "OpAtomicISub",
        "umin" => "OpAtomicUMin",
        "umax" => "OpAtomicUMax",
        "smin" => "OpAtomicSMin",
        "smax" => "OpAtomicSMax",
        "and" => "OpAtomicAnd",
        "or" => "OpAtomicOr",
        "xor" => "OpAtomicXor",
        "swap" => "OpAtomicExchange",
        "cmpswap" => "OpAtomicCompareExchange",
        _ => return None,
    })
}

fn has(mods: &[String], m: &str) -> bool {
    mods.iter().any(|x| x == m)
}

fn is_vgpr_n(a: &Operand, n: u32) -> bool {
    matches!(a.kind, Kind::Vgpr { n: c, .. } if c == n)
}

impl Gen {
    /// The 64-bit Xbox GPU VA a global_* instruction accesses (`global_address`).
    pub(super) fn global_address(
        &mut self,
        op: &str,
        vaddr: &Operand,
        saddr: &Operand,
        mods: &[String],
    ) -> Result<String, Unsupported> {
        let inst: Vec<&str> = mods
            .iter()
            .filter_map(|m| m.split_once(':').filter(|(k, _)| *k == "offset").map(|(_, v)| v))
            .collect();
        if inst.len() > 1 {
            return Err(Unsupported(format!("{op} offset form")));
        }
        let mut inst: i128 = match inst.first() {
            Some(t) => {
                super::parse_int(t).ok_or_else(|| Unsupported(format!("{op} offset:{t}")))?
            }
            None => 0,
        };
        if (0x800..=0xFFF).contains(&inst) {
            inst -= 0x1000;
        }
        if !(-0x800..=0x7FF).contains(&inst) {
            return Err(Unsupported(format!("{op} offset:{inst}")));
        }
        let pair = matches!(saddr.kind, Kind::Sgpr { n: 2, .. })
            || matches!(&saddr.kind, Kind::Slist(r) if r.len() == 2);
        let va;
        if pair {
            let w = self.sgpr_words(saddr, 2)?;
            let Some(vr) = vaddr.reg().filter(|_| matches!(vaddr.kind, Kind::Vgpr { .. })) else {
                return Err(Unsupported(format!("{op} addressing")));
            };
            let voff = self.load_reg(File::Vgpr, vr);
            let [l64, h64, sh, base, v64, v] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{l64} = OpUConvert %ulong {}", w[0]));
            self.emit(format!("{h64} = OpUConvert %ulong {}", w[1]));
            self.emit(format!("{sh} = OpShiftLeftLogical %ulong {h64} %c64_32"));
            self.emit(format!("{base} = OpBitwiseOr %ulong {sh} {l64}"));
            self.emit(format!("{v64} = OpUConvert %ulong {voff}"));
            self.emit(format!("{v} = OpIAdd %ulong {base} {v64}"));
            va = v;
        } else if matches!(&saddr.kind, Kind::Special(t) if t == "off") && is_vgpr_n(vaddr, 2) {
            let r = vaddr.reg().expect("vgpr");
            let lo = self.load_reg(File::Vgpr, r);
            let hi = self.load_reg(File::Vgpr, r + 1);
            let [l64, h64, sh, v] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{l64} = OpUConvert %ulong {lo}"));
            self.emit(format!("{h64} = OpUConvert %ulong {hi}"));
            self.emit(format!("{sh} = OpShiftLeftLogical %ulong {h64} %c64_32"));
            self.emit(format!("{v} = OpBitwiseOr %ulong {sh} {l64}"));
            va = v;
        } else {
            return Err(Unsupported(format!("{op} addressing")));
        }
        self.uses_psb = true;
        let (off64, full) = (self.tmp(), self.tmp());
        let ioff = self.tmp();
        let c = self.cu((inst as i64 as u64 & 0xFFFF_FFFF) as u32);
        let ci = self.as_int(&c);
        self.emit(format!("{ioff} = OpBitcast %uint {ci}"));
        let ii = self.as_int(&ioff);
        self.emit(format!("{off64} = OpSConvert %long {ii}"));
        let o2 = self.tmp();
        self.emit(format!("{o2} = OpBitcast %ulong {off64}"));
        self.emit(format!("{full} = OpIAdd %ulong {va} {o2}"));
        Ok(full)
    }

    /// (pointer to the dword holding byte `va`, bit offset of that byte in it) (`global_byte_ptr`); `write`: the store form (`host_addr_w`).
    pub(super) fn global_byte_ptr(&mut self, va: &str, write: bool) -> (String, String) {
        let [lo, b3, b64, al, arr, p, sh] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{lo} = OpUConvert %uint {va}"));
        let c3 = self.cu(3);
        self.emit(format!("{b3} = OpBitwiseAnd %uint {lo} {c3}"));
        self.emit(format!("{b64} = OpUConvert %ulong {b3}"));
        self.emit(format!("{al} = OpISub %ulong {va} {b64}"));
        let host = if write { self.host_addr_w(&al) } else { self.host_addr(&al) };
        self.emit(format!("{arr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));
        let c0 = self.cu(0);
        self.emit(format!("{p} = OpAccessChain %_ptr_PSB_uint {arr} {c0}"));
        let c3 = self.cu(3);
        self.emit(format!("{sh} = OpShiftLeftLogical %uint {b3} {c3}"));
        (p, sh)
    }

    /// The global_* family of `_insn`: atomics, 8/16-bit d16 accesses, dword loads and stores.
    pub(super) fn global_op(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        if let Some(kind) = op.strip_prefix("global_atomic_") {
            return self.global_atomic(op, kind, a, mods);
        }
        if a.len() < 3 {
            return Err(Unsupported(format!("rust: {op} operands")));
        }
        if let Some(e) = global_sub_entry(op) {
            return self.global_sub(op, e, a, mods);
        }
        if op.starts_with("global_load_dword")
            || op.starts_with("global_store_dword")
            || matches!(
                op,
                "global_load_ushort" | "global_load_sshort" | "global_load_ubyte" | "global_load_sbyte"
            )
        {
            return self.global_mem(op, a, mods);
        }
        Err(Unsupported(format!("rust: {op}")))
    }

    /// 8- and 16-bit global stores and d16 loads, one byte at a time (`global_sub`).
    fn global_sub(
        &mut self,
        op: &str,
        (nbytes, store, signed, half): (u32, bool, bool, Option<u32>),
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        if ["lds", "tfe", "slc", "dlc"].iter().any(|m| has(mods, m)) {
            return Err(Unsupported(format!("{op} form")));
        }
        let (data, vaddr, saddr) = if store {
            (&a[1], &a[0], &a[2])
        } else {
            (&a[0], &a[1], &a[2])
        };
        if !is_vgpr_n(data, 1) {
            return Err(Unsupported(format!("{op} data")));
        }
        let dr = data.reg().expect("vgpr");
        let full = self.global_address(op, vaddr, saddr, mods)?;
        let act = self.active_b();
        let (lbl_do, lbl_end) = (format!("{}_do", self.tmp()), format!("{}_end", self.tmp()));
        let old = self.load_reg(File::Vgpr, dr);
        let pre = self.current_label_placeholder()?;
        self.emit(format!("OpSelectionMerge {lbl_end} None"));
        self.emit(format!("OpBranchConditional {act} {lbl_do} {lbl_end}"));
        self.emit(format!("{lbl_do} = OpLabel"));
        let mut value: Option<String> = None;
        for k in 0..nbytes {
            let mut va = full.clone();
            if k != 0 {
                va = self.tmp();
                let ck = self.cl(u64::from(k));
                self.emit(format!("{va} = OpIAdd %ulong {full} {ck}"));
            }
            let (p, sh) = self.global_byte_ptr(&va, store);
            if store {
                let [byte, mk, inv, vs, t1, t2] = std::array::from_fn(|_| self.tmp());
                let (cpos, c8) = (self.cu(16 * half.unwrap_or(0) + 8 * k), self.cu(8));
                self.emit(format!("{byte} = OpBitFieldUExtract %uint {old} {cpos} {c8}"));
                let cff = self.cu(0xFF);
                self.emit(format!("{mk} = OpShiftLeftLogical %uint {cff} {sh}"));
                self.emit(format!("{inv} = OpNot %uint {mk}"));
                self.emit(format!("{vs} = OpShiftLeftLogical %uint {byte} {sh}"));
                let (c1, c0) = (self.cu(1), self.cu(0));
                self.emit(format!("{t1} = OpAtomicAnd %uint {p} {c1} {c0} {inv}"));
                let (c1, c0) = (self.cu(1), self.cu(0));
                self.emit(format!("{t2} = OpAtomicOr %uint {p} {c1} {c0} {vs}"));
            } else {
                let (w, b) = (self.tmp(), self.tmp());
                self.emit(format!("{w} = OpLoad %uint {p} Aligned 4"));
                let c8 = self.cu(8);
                self.emit(format!("{b} = OpBitFieldUExtract %uint {w} {sh} {c8}"));
                value = Some(match value {
                    None => b,
                    Some(v) => {
                        let (hi8, v2) = (self.tmp(), self.tmp());
                        let c8 = self.cu(8);
                        self.emit(format!("{hi8} = OpShiftLeftLogical %uint {b} {c8}"));
                        self.emit(format!("{v2} = OpBitwiseOr %uint {v} {hi8}"));
                        v2
                    }
                });
            }
        }
        let mut new = None;
        if !store {
            let mut v = value.expect("loaded");
            if signed {
                let sx = self.tmp();
                let (c0, cb) = (self.cu(0), self.cu(8 * nbytes));
                self.emit(format!("{sx} = OpBitFieldSExtract %uint {v} {c0} {cb}"));
                v = sx;
            }
            let n = self.tmp();
            let (cpos, c16) = (self.cu(16 * half.expect("d16 half")), self.cu(16));
            self.emit(format!("{n} = OpBitFieldInsert %uint {old} {v} {cpos} {c16}"));
            new = Some(n);
        }
        self.emit(format!("OpBranch {lbl_end}"));
        self.emit(format!("{lbl_end} = OpLabel"));
        if let Some(new) = new {
            let ph = self.tmp();
            self.emit(format!("{ph} = OpPhi %uint {new} {lbl_do} {old} {pre}"));
            self.store_reg(File::Vgpr, dr, &ph);
        }
        Ok(())
    }

    /// `global_load_dword[xN]`, `global_store_dword[xN]` and the plain 8/16-bit loads (`global_mem`).
    fn global_mem(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let load = op.starts_with("global_load");
        if op.ends_with("_addtid") {
            return Err(Unsupported(op.into()));
        }
        if ["lds", "tfe", "d16"].iter().any(|m| has(mods, m)) {
            return Err(Unsupported(format!("{op} form")));
        }
        let sub = match op {
            "global_load_ushort" => Some((16, false)),
            "global_load_sshort" => Some((16, true)),
            "global_load_ubyte" => Some((8, false)),
            "global_load_sbyte" => Some((8, true)),
            _ => None,
        };
        let n: u32 = if op.ends_with("dword") || sub.is_some() {
            1
        } else {
            op.rsplit('x')
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| Unsupported(format!("rust: {op}")))?
        };
        let (data, vaddr, saddr) = if load {
            (&a[0], &a[1], &a[2])
        } else {
            (&a[1], &a[0], &a[2])
        };
        let Some(dr) = data.reg().filter(|_| matches!(data.kind, Kind::Vgpr { .. })) else {
            return Err(Unsupported(format!("rust: {op} data")));
        };
        let full = self.global_address(op, vaddr, saddr, mods)?;
        let act = self.active_b();
        let (lbl_do, lbl_end) = (format!("{}_do", self.tmp()), format!("{}_end", self.tmp()));
        if load {
            let olds: Vec<String> = (0..n).map(|i| self.load_reg(File::Vgpr, dr + i)).collect();
            let pre = self.current_label_placeholder()?;
            self.emit(format!("OpSelectionMerge {lbl_end} None"));
            self.emit(format!("OpBranchConditional {act} {lbl_do} {lbl_end}"));
            self.emit(format!("{lbl_do} = OpLabel"));
            let mut vals = Vec::new();
            if let Some((bits, signed)) = sub {
                let [lo32, b3, b64, al, ptr, p0, w, shb, v] = std::array::from_fn(|_| self.tmp());
                self.emit(format!("{lo32} = OpUConvert %uint {full}"));
                let c3 = self.cu(3);
                self.emit(format!("{b3} = OpBitwiseAnd %uint {lo32} {c3}"));
                self.emit(format!("{b64} = OpUConvert %ulong {b3}"));
                self.emit(format!("{al} = OpISub %ulong {full} {b64}"));
                let host = self.host_addr(&al);
                self.emit(format!("{ptr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));
                let c0 = self.cu(0);
                self.emit(format!("{p0} = OpAccessChain %_ptr_PSB_uint {ptr} {c0}"));
                self.emit(format!("{w} = OpLoad %uint {p0} Aligned 4"));
                let c3 = self.cu(3);
                self.emit(format!("{shb} = OpShiftLeftLogical %uint {b3} {c3}"));
                let ext = if signed {
                    "OpBitFieldSExtract"
                } else {
                    "OpBitFieldUExtract"
                };
                if bits == 8 {
                    let c8 = self.cu(8);
                    self.emit(format!("{v} = {ext} %uint {w} {shb} {c8}"));
                } else {
                    let [lo_part, cross, p1, w1, hi_byte, hi_sh, crossed, raw] =
                        std::array::from_fn(|_| self.tmp());
                    let (lbl_cross, lbl_cend) =
                        (format!("{}_cross", self.tmp()), format!("{}_cend", self.tmp()));
                    self.emit(format!("{lo_part} = OpShiftRightLogical %uint {w} {shb}"));
                    let c3 = self.cu(3);
                    self.emit(format!("{cross} = OpIEqual %bool {b3} {c3}"));
                    self.emit(format!("OpSelectionMerge {lbl_cend} None"));
                    self.emit(format!("OpBranchConditional {cross} {lbl_cross} {lbl_cend}"));
                    self.emit(format!("{lbl_cross} = OpLabel"));
                    let c1 = self.cu(1);
                    self.emit(format!("{p1} = OpAccessChain %_ptr_PSB_uint {ptr} {c1}"));
                    self.emit(format!("{w1} = OpLoad %uint {p1} Aligned 4"));
                    let (c0, c8) = (self.cu(0), self.cu(8));
                    self.emit(format!("{hi_byte} = OpBitFieldUExtract %uint {w1} {c0} {c8}"));
                    let c8 = self.cu(8);
                    self.emit(format!("{hi_sh} = OpShiftLeftLogical %uint {hi_byte} {c8}"));
                    self.emit(format!("{crossed} = OpBitwiseOr %uint {lo_part} {hi_sh}"));
                    self.emit(format!("OpBranch {lbl_cend}"));
                    self.emit(format!("{lbl_cend} = OpLabel"));
                    self.emit(format!(
                        "{raw} = OpPhi %uint {crossed} {lbl_cross} {lo_part} {lbl_do}"
                    ));
                    let (c0, c16) = (self.cu(0), self.cu(16));
                    self.emit(format!("{v} = {ext} %uint {raw} {c0} {c16}"));
                }
                vals.push(v);
            } else {
                let ptr = self.tmp();
                let host = self.host_addr(&full);
                self.emit(format!("{ptr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));
                for i in 0..n {
                    let (p, v) = (self.tmp(), self.tmp());
                    let ci = self.cu(i);
                    self.emit(format!("{p} = OpAccessChain %_ptr_PSB_uint {ptr} {ci}"));
                    self.emit(format!("{v} = OpLoad %uint {p} Aligned 4"));
                    vals.push(v);
                }
            }
            let done_lbl = self.current_label_placeholder()?;
            self.emit(format!("OpBranch {lbl_end}"));
            self.emit(format!("{lbl_end} = OpLabel"));
            let phis: Vec<String> = (0..n as usize)
                .map(|i| {
                    let ph = self.tmp();
                    self.emit(format!(
                        "{ph} = OpPhi %uint {} {done_lbl} {} {pre}",
                        vals[i], olds[i]
                    ));
                    ph
                })
                .collect();
            for (i, ph) in phis.iter().enumerate() {
                self.store_reg(File::Vgpr, dr + i as u32, ph);
            }
        } else {
            let vals: Vec<String> = (0..n).map(|i| self.load_reg(File::Vgpr, dr + i)).collect();
            self.emit(format!("OpSelectionMerge {lbl_end} None"));
            self.emit(format!("OpBranchConditional {act} {lbl_do} {lbl_end}"));
            self.emit(format!("{lbl_do} = OpLabel"));
            let ptr = self.tmp();
            let host = self.host_addr_w(&full);
            self.emit(format!("{ptr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));
            for (i, v) in vals.iter().enumerate() {
                let p = self.tmp();
                let ci = self.cu(i as u32);
                self.emit(format!("{p} = OpAccessChain %_ptr_PSB_uint {ptr} {ci}"));
                self.emit(format!("OpStore {p} {v} Aligned 4"));
            }
            self.emit(format!("OpBranch {lbl_end}"));
            self.emit(format!("{lbl_end} = OpLabel"));
        }
        Ok(())
    }

    /// The `[vdst,] vaddr, vdata, saddr` operands of a global atomic: (vdst, vaddr, vdata, saddr).
    fn global_atomic_operands<'a>(
        op: &str,
        a: &'a [Operand],
        mods: &[String],
    ) -> Result<(Option<&'a Operand>, &'a Operand, &'a Operand, &'a Operand), Unsupported> {
        let rtn = has(mods, "glc");
        if a.len() != if rtn { 4 } else { 3 } {
            return Err(Unsupported(format!("{op} operands")));
        }
        Ok(if rtn {
            (Some(&a[0]), &a[1], &a[2], &a[3])
        } else {
            (None, &a[0], &a[1], &a[2])
        })
    }

    /// `global_atomic_<op>` (`global_atomic`).
    fn global_atomic(
        &mut self,
        op: &str,
        kind: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        if matches!(kind, "and_x2" | "or_x2" | "xor_x2" | "swap_x2") {
            return self.global_atomic_x2(op, &kind[..kind.len() - 3], a, mods);
        }
        if matches!(kind, "fmin" | "fmax") {
            return self.global_atomic_float(op, kind, a, mods);
        }
        let is_inc_dec = matches!(kind, "inc" | "dec" | "csub");
        let fcmp = kind == "fcmpswap";
        let known = buf_atomic_op(kind).is_some() || is_inc_dec || fcmp;
        if !known {
            return Err(Unsupported(op.into()));
        }
        if ["slc", "dlc", "lds"].iter().any(|m| has(mods, m)) {
            return Err(Unsupported(format!("{op} form")));
        }
        let (vdst, vaddr, vdata, saddr) = Self::global_atomic_operands(op, a, mods)?;
        let pair = matches!(kind, "cmpswap" | "fcmpswap");
        if !is_vgpr_n(vdata, if pair { 2 } else { 1 }) || vdst.is_some_and(|d| !is_vgpr_n(d, 1)) {
            return Err(Unsupported(format!("{op} operands")));
        }
        let full = self.global_address(op, vaddr, saddr, mods)?;
        let vr = vdata.reg().expect("vgpr");
        let val = self.load_reg(File::Vgpr, vr);
        let cmp = if pair {
            Some(self.load_reg(File::Vgpr, vr + 1))
        } else {
            None
        };
        let al = self.atomic_aligned(&full, 4);
        let cond = self.tmp();
        let act = self.active_b();
        self.emit(format!("{cond} = OpLogicalAnd %bool {act} {al}"));
        let (lbl_do, lbl_end, old) = (
            format!("{}_do", self.tmp()),
            format!("{}_end", self.tmp()),
            self.tmp(),
        );
        let pre = self.current_label_placeholder()?;
        self.emit(format!("OpSelectionMerge {lbl_end} None"));
        self.emit(format!("OpBranchConditional {cond} {lbl_do} {lbl_end}"));
        self.emit(format!("{lbl_do} = OpLabel"));
        let (ptr, p) = (self.tmp(), self.tmp());
        let host = self.host_addr_w(&full);
        self.emit(format!("{ptr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));
        let c0 = self.cu(0);
        self.emit(format!("{p} = OpAccessChain %_ptr_PSB_uint {ptr} {c0}"));
        let (res, done_lbl) = if is_inc_dec {
            self.atomic_inc_dec_cas(&p, &val, kind, &lbl_do)
        } else if fcmp {
            let c1 = self.cu(1);
            let r = self.float_cmpswap_loop(&p, &val, cmp.as_deref().expect("cmp"), &c1)?;
            (r, self.current_label_placeholder()?)
        } else {
            let res = self.tmp();
            let (c1, c0) = (self.cu(1), self.cu(0));
            if kind == "cmpswap" {
                let c0b = self.cu(0);
                self.emit(format!(
                    "{res} = OpAtomicCompareExchange %uint {p} {c1} {c0} {c0b} {val} {}",
                    cmp.as_deref().expect("cmp")
                ));
            } else {
                let spv = buf_atomic_op(kind).expect("atomic");
                self.emit(format!("{res} = {spv} %uint {p} {c1} {c0} {val}"));
            }
            (res, lbl_do.clone())
        };
        self.emit(format!("OpBranch {lbl_end}"));
        self.emit(format!("{lbl_end} = OpLabel"));
        let c0 = self.cu(0);
        self.emit(format!("{old} = OpPhi %uint {res} {done_lbl} {c0} {pre}"));
        if let Some(d) = vdst {
            self.dst(d, &old)?;
        }
        Ok(())
    }

    /// `global_atomic_{fmin,fmax}` (`global_atomic_float`).
    fn global_atomic_float(
        &mut self,
        op: &str,
        kind: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        if ["slc", "dlc", "lds"].iter().any(|m| has(mods, m)) {
            return Err(Unsupported(format!("{op} form")));
        }
        let (vdst, vaddr, vdata, saddr) = Self::global_atomic_operands(op, a, mods)?;
        if !is_vgpr_n(vdata, 1) || vdst.is_some_and(|d| !is_vgpr_n(d, 1)) {
            return Err(Unsupported(format!("{op} operands")));
        }
        let full = self.global_address(op, vaddr, saddr, mods)?;
        let u = self.load_reg(File::Vgpr, vdata.reg().expect("vgpr"));
        let val_f = self.tof(&u);
        let al = self.atomic_aligned(&full, 4);
        let cond = self.tmp();
        let act = self.active_b();
        self.emit(format!("{cond} = OpLogicalAnd %bool {act} {al}"));
        let old = self.atomic_fminmax_cas(kind, &full, &val_f, &cond)?;
        if let Some(d) = vdst {
            self.dst(d, &old)?;
        }
        Ok(())
    }

    /// `global_atomic_{and,or,xor,swap}_x2`: one 32-bit atomic per dword (`global_atomic_x2`).
    fn global_atomic_x2(
        &mut self,
        op: &str,
        kind: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        if ["slc", "dlc", "lds"].iter().any(|m| has(mods, m)) {
            return Err(Unsupported(format!("{op} form")));
        }
        let (vdst, vaddr, vdata, saddr) = Self::global_atomic_operands(op, a, mods)?;
        if !is_vgpr_n(vdata, 2) || vdst.is_some_and(|d| !is_vgpr_n(d, 2)) {
            return Err(Unsupported(format!("{op} operands")));
        }
        let full = self.global_address(op, vaddr, saddr, mods)?;
        let vr = vdata.reg().expect("vgpr");
        let vals: Vec<String> = (0..2).map(|w| self.load_reg(File::Vgpr, vr + w)).collect();
        let spv = buf_atomic_op(kind).expect("atomic");
        let al = self.atomic_aligned(&full, 8);
        let cond = self.tmp();
        let act = self.active_b();
        self.emit(format!("{cond} = OpLogicalAnd %bool {act} {al}"));
        let olds = self.atomic_x2_body(&cond, &full, spv, &vals)?;
        if let Some(d) = vdst {
            let r = d.reg().expect("vgpr");
            for (w, o) in olds.iter().enumerate() {
                self.dst(&Operand::vgpr(r + w as u32), o)?;
            }
        }
        Ok(())
    }
}
