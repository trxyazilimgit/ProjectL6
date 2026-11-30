//! Memory atomics on buffer device addresses: ports of `Gen.atomic_aligned`, `atomic_inc_dec_cas`,
//! `float_cmpswap_loop`, `_emit_atomic_fminmax_cas`, `buffer_atomic`, `buffer_atomic_float` and
//! `buffer_atomic_x2`. Inactive, out-of-range or unaligned lanes leave memory untouched; with glc an active one
//! of those gets 0 and an inactive one keeps its register.

use super::global::buf_atomic_op;
use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};

impl Gen {
    /// True iff the 64-bit VA `addr` is aligned to `align_bytes` (`atomic_aligned`).
    pub(super) fn atomic_aligned(&mut self, addr: &str, align_bytes: u32) -> String {
        let [lo, rem, ok] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{lo} = OpUConvert %uint {addr}"));
        let c = self.cu(align_bytes - 1);
        self.emit(format!("{rem} = OpBitwiseAnd %uint {lo} {c}"));
        let c0 = self.cu(0);
        self.emit(format!("{ok} = OpIEqual %bool {rem} {c0}"));
        ok
    }

    /// The CAS loop of a wrapping inc/dec or a clamped csub on PSB pointer `p` (`atomic_inc_dec_cas`): (old value,
    /// the loop's exit label).
    pub(super) fn atomic_inc_dec_cas(
        &mut self,
        p: &str,
        val: &str,
        kind: &str,
        lbl_do: &str,
    ) -> (String, String) {
        let hdr = format!("{}_hdr", self.tmp());
        let cont = format!("{}_cont", self.tmp());
        let exit = format!("{}_exit", self.tmp());
        let init = self.tmp();
        let (c1, c0) = (self.cu(1), self.cu(0));
        self.emit(format!("{init} = OpAtomicLoad %uint {p} {c1} {c0}"));
        self.emit(format!("OpBranch {hdr}"));
        self.emit(format!("{hdr} = OpLabel"));
        let (cur, got) = (self.tmp(), self.tmp());
        self.emit(format!("{cur} = OpPhi %uint {init} {lbl_do} {got} {cont}"));
        let new_u;
        if kind == "csub" || kind == "inc" {
            let [wrap, step, n] = std::array::from_fn(|_| self.tmp());
            if kind == "csub" {
                self.emit(format!("{wrap} = OpUGreaterThan %bool {val} {cur}"));
                self.emit(format!("{step} = OpISub %uint {cur} {val}"));
            } else {
                self.emit(format!("{wrap} = OpUGreaterThanEqual %bool {cur} {val}"));
                let c1 = self.cu(1);
                self.emit(format!("{step} = OpIAdd %uint {cur} {c1}"));
            }
            let c0 = self.cu(0);
            self.emit(format!("{n} = OpSelect %uint {wrap} {c0} {step}"));
            new_u = n;
        } else {
            let [is_z, gt, wrap, step, n] = std::array::from_fn(|_| self.tmp());
            let c0 = self.cu(0);
            self.emit(format!("{is_z} = OpIEqual %bool {cur} {c0}"));
            self.emit(format!("{gt} = OpUGreaterThan %bool {cur} {val}"));
            self.emit(format!("{wrap} = OpLogicalOr %bool {is_z} {gt}"));
            let c1 = self.cu(1);
            self.emit(format!("{step} = OpISub %uint {cur} {c1}"));
            self.emit(format!("{n} = OpSelect %uint {wrap} {val} {step}"));
            new_u = n;
        }
        let done = self.tmp();
        let (c1, c0, c0b) = (self.cu(1), self.cu(0), self.cu(0));
        self.emit(format!(
            "{got} = OpAtomicCompareExchange %uint {p} {c1} {c0} {c0b} {new_u} {cur}"
        ));
        self.emit(format!("{done} = OpIEqual %bool {got} {cur}"));
        self.emit(format!("OpLoopMerge {exit} {cont} None"));
        self.emit(format!("OpBranchConditional {done} {exit} {cont}"));
        self.emit(format!("{cont} = OpLabel"));
        self.emit(format!("OpBranch {hdr}"));
        self.emit(format!("{exit} = OpLabel"));
        (cur, exit)
    }

    /// A binary32-compare swap as a CAS loop (`float_cmpswap_loop`); returns the value read.
    pub(super) fn float_cmpswap_loop(
        &mut self,
        p: &str,
        new: &str,
        cmp: &str,
        scope: &str,
    ) -> Result<String, Unsupported> {
        let hdr = format!("{}_hdr", self.tmp());
        let cont = format!("{}_cont", self.tmp());
        let exit = format!("{}_exit", self.tmp());
        let init = self.tmp();
        let c0 = self.cu(0);
        self.emit(format!("{init} = OpAtomicLoad %uint {p} {scope} {c0}"));
        let entry = self.current_label_placeholder()?;
        self.emit(format!("OpBranch {hdr}"));
        self.emit(format!("{hdr} = OpLabel"));
        let [cur, cf, kf, eq, st, got, done] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{cur} = OpPhi %uint {init} {entry} {got} {cont}"));
        self.emit(format!("{cf} = OpBitcast %float {cur}"));
        self.emit(format!("{kf} = OpBitcast %float {cmp}"));
        self.emit(format!("{eq} = OpFOrdEqual %bool {cf} {kf}"));
        self.emit(format!("{st} = OpSelect %uint {eq} {new} {cur}"));
        let (c0, c0b) = (self.cu(0), self.cu(0));
        self.emit(format!(
            "{got} = OpAtomicCompareExchange %uint {p} {scope} {c0} {c0b} {st} {cur}"
        ));
        self.emit(format!("{done} = OpIEqual %bool {got} {cur}"));
        self.emit(format!("OpLoopMerge {exit} {cont} None"));
        self.emit(format!("OpBranchConditional {done} {exit} {cont}"));
        self.emit(format!("{cont} = OpLabel"));
        self.emit(format!("OpBranch {hdr}"));
        self.emit(format!("{exit} = OpLabel"));
        Ok(cur)
    }

    /// The float min/max CAS loop at `addr` under `cond` (`_emit_atomic_fminmax_cas`): the old word or 0.
    pub(super) fn atomic_fminmax_cas(
        &mut self,
        kind: &str,
        addr: &str,
        val_f: &str,
        cond: &str,
    ) -> Result<String, Unsupported> {
        let [l_do, l_hdr, l_cont, l_exit, l_end] = ["_do", "_hdr", "_cont", "_exit", "_end"]
            .map(|s| format!("{}{s}", self.tmp()));
        let pre = self.current_label_placeholder()?;
        self.emit(format!("OpSelectionMerge {l_end} None"));
        self.emit(format!("OpBranchConditional {cond} {l_do} {l_end}"));
        self.emit(format!("{l_do} = OpLabel"));
        let [ptr, p, init] = std::array::from_fn(|_| self.tmp());
        let host = self.host_addr_w(addr);
        self.emit(format!("{ptr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));
        let c0 = self.cu(0);
        self.emit(format!("{p} = OpAccessChain %_ptr_PSB_uint {ptr} {c0}"));
        let (c1, c0) = (self.cu(1), self.cu(0));
        self.emit(format!("{init} = OpAtomicLoad %uint {p} {c1} {c0}"));
        self.emit(format!("OpBranch {l_hdr}"));
        self.emit(format!("{l_hdr} = OpLabel"));
        let [cur, cur_f, new_f, new_u, got, done] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{cur} = OpPhi %uint {init} {l_do} {got} {l_cont}"));
        self.emit(format!("{cur_f} = OpBitcast %float {cur}"));
        let g = if kind == "fmin" { "NMin" } else { "NMax" };
        self.emit(format!("{new_f} = OpExtInst %float %glsl {g} {cur_f} {val_f}"));
        self.emit(format!("{new_u} = OpBitcast %uint {new_f}"));
        let (c1, c0, c0b) = (self.cu(1), self.cu(0), self.cu(0));
        self.emit(format!(
            "{got} = OpAtomicCompareExchange %uint {p} {c1} {c0} {c0b} {new_u} {cur}"
        ));
        self.emit(format!("{done} = OpIEqual %bool {got} {cur}"));
        self.emit(format!("OpLoopMerge {l_exit} {l_cont} None"));
        self.emit(format!("OpBranchConditional {done} {l_exit} {l_cont}"));
        self.emit(format!("{l_cont} = OpLabel"));
        self.emit(format!("OpBranch {l_hdr}"));
        self.emit(format!("{l_exit} = OpLabel"));
        self.emit(format!("OpBranch {l_end}"));
        self.emit(format!("{l_end} = OpLabel"));
        let old = self.tmp();
        let c0 = self.cu(0);
        self.emit(format!("{old} = OpPhi %uint {cur} {l_exit} {c0} {pre}"));
        Ok(old)
    }

    /// One 32-bit atomic per dword of a 64-bit element under `cond`; the two old words or 0 (the body of
    /// `buffer_atomic_x2` / `global_atomic_x2`).
    pub(super) fn atomic_x2_body(
        &mut self,
        cond: &str,
        addr: &str,
        spv: &str,
        vals: &[String],
    ) -> Result<Vec<String>, Unsupported> {
        let (l_do, l_end) = (format!("{}_do", self.tmp()), format!("{}_end", self.tmp()));
        let pre = self.current_label_placeholder()?;
        self.emit(format!("OpSelectionMerge {l_end} None"));
        self.emit(format!("OpBranchConditional {cond} {l_do} {l_end}"));
        self.emit(format!("{l_do} = OpLabel"));
        let ptr = self.tmp();
        let host = self.host_addr_w(addr);
        self.emit(format!("{ptr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));
        let mut res = Vec::new();
        for (w, v) in vals.iter().enumerate() {
            let (p, r) = (self.tmp(), self.tmp());
            let cw = self.cu(w as u32);
            self.emit(format!("{p} = OpAccessChain %_ptr_PSB_uint {ptr} {cw}"));
            let (c1, c0) = (self.cu(1), self.cu(0));
            self.emit(format!("{r} = {spv} %uint {p} {c1} {c0} {v}"));
            res.push(r);
        }
        self.emit(format!("OpBranch {l_end}"));
        self.emit(format!("{l_end} = OpLabel"));
        Ok(res
            .iter()
            .map(|r| {
                let old = self.tmp();
                let c0 = self.cu(0);
                self.emit(format!("{old} = OpPhi %uint {r} {l_do} {c0} {pre}"));
                old
            })
            .collect())
    }

    /// `buffer_atomic_<op>` (`buffer_atomic`).
    pub(super) fn buffer_atomic(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        let kind = &op["buffer_atomic_".len()..];
        if matches!(kind, "and_x2" | "or_x2" | "xor_x2" | "swap_x2") {
            return self.buffer_atomic_x2(op, &kind[..kind.len() - 3], a, mods);
        }
        if matches!(kind, "fmin" | "fmax") {
            return self.buffer_atomic_float(op, kind, a, mods);
        }
        let is_inc_dec = matches!(kind, "inc" | "dec" | "csub");
        let fcmp = kind == "fcmpswap";
        if (buf_atomic_op(kind).is_none() && !is_inc_dec && !fcmp) || kind.contains("x2") {
            return Err(Unsupported(op.into()));
        }
        let vd = &a[0];
        if is_inc_dec && !matches!(vd.kind, Kind::Vgpr { n: 1, .. }) {
            return Err(Unsupported(format!("{op} data")));
        }
        let Some(vr) = vd.reg().filter(|_| matches!(vd.kind, Kind::Vgpr { .. })) else {
            return Err(Unsupported(format!("rust: {op} data")));
        };
        let acc = self.buffer_address(a, mods, None)?;
        let val = self.load_reg(File::Vgpr, vr);
        let al = self.atomic_aligned(&acc.addr, 4);
        let (ok, cond) = (self.tmp(), self.tmp());
        self.emit(format!("{ok} = OpLogicalAnd %bool {} {al}", acc.in_b));
        let act = self.active_b();
        self.emit(format!("{cond} = OpLogicalAnd %bool {act} {ok}"));
        let (l_do, l_end, old) = (
            format!("{}_do", self.tmp()),
            format!("{}_end", self.tmp()),
            self.tmp(),
        );
        let pre = self.current_label_placeholder()?;
        self.emit(format!("OpSelectionMerge {l_end} None"));
        self.emit(format!("OpBranchConditional {cond} {l_do} {l_end}"));
        self.emit(format!("{l_do} = OpLabel"));
        let (ptr, p) = (self.tmp(), self.tmp());
        let host = self.host_addr_w(&acc.addr);
        self.emit(format!("{ptr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));
        let c0 = self.cu(0);
        self.emit(format!("{p} = OpAccessChain %_ptr_PSB_uint {ptr} {c0}"));
        let (res, done_lbl) = if is_inc_dec {
            self.atomic_inc_dec_cas(&p, &val, kind, &l_do)
        } else if fcmp {
            let cmp = self.load_reg(File::Vgpr, vr + 1);
            let c1 = self.cu(1);
            let r = self.float_cmpswap_loop(&p, &val, &cmp, &c1)?;
            (r, self.current_label_placeholder()?)
        } else {
            let spv = buf_atomic_op(kind).expect("atomic");
            let res = self.tmp();
            if kind == "cmpswap" {
                let cmp = self.load_reg(File::Vgpr, vr + 1);
                let (c1, c0, c0b) = (self.cu(1), self.cu(0), self.cu(0));
                self.emit(format!(
                    "{res} = OpAtomicCompareExchange %uint {p} {c1} {c0} {c0b} {val} {cmp}"
                ));
            } else {
                let (c1, c0) = (self.cu(1), self.cu(0));
                self.emit(format!("{res} = {spv} %uint {p} {c1} {c0} {val}"));
            }
            (res, l_do.clone())
        };
        self.emit(format!("OpBranch {l_end}"));
        self.emit(format!("{l_end} = OpLabel"));
        let c0 = self.cu(0);
        self.emit(format!("{old} = OpPhi %uint {res} {done_lbl} {c0} {pre}"));
        if mods.iter().any(|m| m == "glc") {
            self.dst(&Operand::vgpr(vr), &old)?;
        }
        Ok(())
    }

    /// `buffer_atomic_{fmin,fmax}` (`buffer_atomic_float`).
    fn buffer_atomic_float(
        &mut self,
        op: &str,
        kind: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        if mods.iter().any(|m| m == "lds") {
            return Err(Unsupported(format!("{op} form")));
        }
        let vd = &a[0];
        if !matches!(vd.kind, Kind::Vgpr { n: 1, .. }) {
            return Err(Unsupported(format!("{op} data")));
        }
        let vr = vd.reg().expect("vgpr");
        let acc = self.buffer_address(a, mods, None)?;
        let u = self.load_reg(File::Vgpr, vr);
        let val_f = self.tof(&u);
        let al = self.atomic_aligned(&acc.addr, 4);
        let (ok, cond) = (self.tmp(), self.tmp());
        self.emit(format!("{ok} = OpLogicalAnd %bool {} {al}", acc.in_b));
        let act = self.active_b();
        self.emit(format!("{cond} = OpLogicalAnd %bool {act} {ok}"));
        let old = self.atomic_fminmax_cas(kind, &acc.addr, &val_f, &cond)?;
        if mods.iter().any(|m| m == "glc") {
            self.dst(&Operand::vgpr(vr), &old)?;
        }
        Ok(())
    }

    /// `buffer_atomic_{and,or,xor,swap}_x2` (`buffer_atomic_x2`).
    fn buffer_atomic_x2(
        &mut self,
        op: &str,
        kind: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        let vd = &a[0];
        if !matches!(vd.kind, Kind::Vgpr { n: 2, .. }) {
            return Err(Unsupported(format!("{op} data")));
        }
        let vr = vd.reg().expect("vgpr");
        let acc = self.buffer_address_fmt(a, mods, Some(62))?;
        let vals: Vec<String> = (0..2).map(|w| self.load_reg(File::Vgpr, vr + w)).collect();
        let al = self.atomic_aligned(&acc.addr, 8);
        let (ok, cond) = (self.tmp(), self.tmp());
        self.emit(format!("{ok} = OpLogicalAnd %bool {} {al}", acc.in_b));
        let act = self.active_b();
        self.emit(format!("{cond} = OpLogicalAnd %bool {act} {ok}"));
        let spv = buf_atomic_op(kind).expect("atomic");
        let olds = self.atomic_x2_body(&cond, &acc.addr, spv, &vals)?;
        if mods.iter().any(|m| m == "glc") {
            for (w, o) in olds.iter().enumerate() {
                self.dst(&Operand::vgpr(vr + w as u32), o)?;
            }
        }
        Ok(())
    }
}
