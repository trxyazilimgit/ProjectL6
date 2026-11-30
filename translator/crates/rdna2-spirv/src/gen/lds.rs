//! LDS (the GFX10 DS encoding): a port of `Gen.lds_ptr`, `lds_access`, `lds_load`, `lds_store`, `lds_atomic`,
//! `lds_u16_cross_read` and `lds_op`, plus `ds_append` / `ds_consume`, which the Python translator refuses.
//!
//! LDS is the Workgroup array `%lds` of `lds_dwords` uints. Addresses are bytes. Without `lds_bound` an access
//! wraps to the power-of-two array; with it (the program reaches past its RSRC2 allocation) an access outside
//! the allocation reads 0 and drops its write, as RDNA2 LDS does.

use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};

/// One LDS dword access: emits the access on the pointer and returns its uint result, if any.
type Access<'a> = dyn FnMut(&mut Gen, &str) -> Option<String> + 'a;

/// LDS atomics (non-returning name -> SPIR-V atomic); the `_rtn_` forms share the entry (`LDS_ATOMICS`).
fn lds_atomic_op(name: &str) -> Option<&'static str> {
    Some(match name {
        "ds_add_u32" => "OpAtomicIAdd",
        "ds_sub_u32" => "OpAtomicISub",
        "ds_min_u32" => "OpAtomicUMin",
        "ds_max_u32" => "OpAtomicUMax",
        "ds_min_i32" => "OpAtomicSMin",
        "ds_max_i32" => "OpAtomicSMax",
        "ds_and_b32" => "OpAtomicAnd",
        "ds_or_b32" => "OpAtomicOr",
        "ds_xor_b32" => "OpAtomicXor",
        "ds_wrxchg_rtn_b32" => "OpAtomicExchange",
        _ => return None,
    })
}

/// An integer modifier `name:N` (`mod_int`).
pub(super) fn mod_int(mods: &[String], name: &str, default: i128) -> Result<i128, Unsupported> {
    let key = format!("{name}:");
    match mods.iter().find_map(|m| m.strip_prefix(&key)) {
        Some(v) => super::parse_int(v).ok_or_else(|| Unsupported(format!("modifier {name}:{v}"))),
        None => Ok(default),
    }
}

fn vgpr_n(a: &Operand) -> Option<(u32, u32)> {
    match a.kind {
        Kind::Vgpr { r, n } => Some((r, n)),
        _ => None,
    }
}

impl Gen {
    /// Pointer to the LDS dword at (addr + byte_off) / 4, wrapped to the array (`lds_ptr`).
    pub(super) fn lds_ptr(&mut self, addr: &str, byte_off: u32) -> String {
        let [s1, i, m, p] = std::array::from_fn(|_| self.tmp());
        let c = self.cu(byte_off);
        self.emit(format!("{s1} = OpIAdd %uint {addr} {c}"));
        let c2 = self.cu(2);
        self.emit(format!("{i} = OpShiftRightLogical %uint {s1} {c2}"));
        let mask = self.cu(self.lds_dwords - 1);
        self.emit(format!("{m} = OpBitwiseAnd %uint {i} {mask}"));
        self.emit(format!("{p} = OpAccessChain %_ptr_WG_uint %lds {m}"));
        p
    }

    /// One LDS dword access, bounds-checked when `lds_bound` (or `bound`) is set (`lds_access`).
    pub(super) fn lds_access(
        &mut self,
        addr: &str,
        byte_off: u32,
        f: &mut Access<'_>,
        bound: Option<u32>,
    ) -> Result<Option<String>, Unsupported> {
        let Some(bound) = bound.or(self.lds_bound) else {
            let p = self.lds_ptr(addr, byte_off);
            return Ok(f(self, &p));
        };
        let [s1, i, ok, p] = std::array::from_fn(|_| self.tmp());
        let pre = format!("{}_lb", self.tmp());
        let do_ = format!("{}_lin", self.tmp());
        let end = format!("{}_lend", self.tmp());
        let c = self.cu(byte_off);
        self.emit(format!("{s1} = OpIAdd %uint {addr} {c}"));
        let c2 = self.cu(2);
        self.emit(format!("{i} = OpShiftRightLogical %uint {s1} {c2}"));
        let cb = self.cu(bound);
        self.emit(format!("{ok} = OpULessThan %bool {i} {cb}"));
        self.emit(format!("OpBranch {pre}"));
        self.emit(format!("{pre} = OpLabel"));
        self.emit(format!("OpSelectionMerge {end} None"));
        self.emit(format!("OpBranchConditional {ok} {do_} {end}"));
        self.emit(format!("{do_} = OpLabel"));
        self.emit(format!("{p} = OpAccessChain %_ptr_WG_uint %lds {i}"));
        let r = f(self, &p);
        let done = self.current_label_placeholder()?;
        self.emit(format!("OpBranch {end}"));
        self.emit(format!("{end} = OpLabel"));
        let Some(r) = r else { return Ok(None) };
        let v = self.tmp();
        let z = self.cu(0);
        self.emit(format!("{v} = OpPhi %uint {r} {done} {z} {pre}"));
        Ok(Some(v))
    }

    pub(crate) fn lds_load(&mut self, addr: &str, byte_off: u32, bound: Option<u32>) -> Result<String, Unsupported> {
        let mut f = |g: &mut Gen, p: &str| {
            let v = g.tmp();
            g.emit(format!("{v} = OpLoad %uint {p}"));
            Some(v)
        };
        Ok(self.lds_access(addr, byte_off, &mut f, bound)?.expect("load"))
    }

    fn lds_store(&mut self, addr: &str, byte_off: u32, val: &str) -> Result<(), Unsupported> {
        let mut f = |g: &mut Gen, p: &str| {
            g.emit(format!("OpStore {p} {val}"));
            None
        };
        self.lds_access(addr, byte_off, &mut f, None)?;
        Ok(())
    }

    /// `rest` is the atomic after its result id, with `{p}` where the pointer goes (`lds_atomic`).
    /// Keeps this lane's LDS byte address of each dword a `ds_read*` writes (`XState::lds_keys`), computed before
    /// the read's `if (active)` so a later `v_readfirstlane_b32` of the block can compare it with the first lane's.
    fn lds_keys(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let (Some(addr_op), Some((d, _))) = (a.get(1), a.first().and_then(vgpr_n)) else {
            return Ok(());
        };
        let offs: Vec<u32> = if op.starts_with("ds_read2") {
            let words = if op.ends_with("_b64") { 2 } else { 1 };
            let unit = 4 * words * if op.contains("st64") { 64 } else { 1 };
            let mut v = Vec::new();
            for key in ["offset0", "offset1"] {
                let o = (mod_int(mods, key, 0)? as u32).wrapping_mul(unit);
                v.extend((0..words).map(|w| o + 4 * w));
            }
            v
        } else {
            let off = mod_int(mods, "offset", 0)? as u32;
            let n = match op.rsplit('_').next() {
                Some("b64") => 2,
                Some("b96") => 3,
                Some("b128") => 4,
                _ => 1,
            };
            (0..n).map(|k| off + 4 * k).collect()
        };
        let addr = self.src_u(addr_op)?;
        for (k, o) in offs.into_iter().enumerate() {
            let key = self.tmp();
            let c = self.cu(o);
            self.emit(format!("{key} = OpIAdd %uint {addr} {c}"));
            self.x.lds_keys.insert(d + k as u32, key);
        }
        Ok(())
    }

    fn lds_atomic(&mut self, addr: &str, byte_off: u32, rest: &str) -> Result<String, Unsupported> {
        let mut f = |g: &mut Gen, p: &str| {
            let v = g.tmp();
            g.emit(format!("{v} = {}", rest.replace("{p}", p)));
            Some(v)
        };
        Ok(self.lds_access(addr, byte_off, &mut f, None)?.expect("atomic"))
    }

    /// Bound (dwords) for the next dword a dword-crossing access reaches (`lds_cross_bound`).
    fn lds_cross_bound(&self) -> u32 {
        if let Some(b) = self.lds_bound {
            return b;
        }
        if self.lds_declared != 0 {
            self.lds_declared.min(self.lds_dwords)
        } else {
            self.lds_dwords
        }
    }

    /// Bool: the dword after the one at (addr + byte_off) is inside the allocation (`lds_next_in_bounds`).
    fn lds_next_in_bounds(&mut self, addr: &str, byte_off: u32) -> String {
        let [s1, i, ok] = std::array::from_fn(|_| self.tmp());
        let c = self.cu(byte_off + 1);
        self.emit(format!("{s1} = OpIAdd %uint {addr} {c}"));
        let c2 = self.cu(2);
        self.emit(format!("{i} = OpShiftRightLogical %uint {s1} {c2}"));
        let cb = self.cu(self.lds_cross_bound());
        self.emit(format!("{ok} = OpULessThan %bool {i} {cb}"));
        ok
    }

    /// A 16-bit read at byte 3 of a dword also takes byte 0 of the next one (`lds_u16_cross_read`).
    fn lds_u16_cross_read(
        &mut self,
        addr: &str,
        byte_off: u32,
        w: &str,
        sh: &str,
    ) -> Result<(String, String), Unsupported> {
        let [cross, lo, hi, both, comb, w2, sh2] = std::array::from_fn(|_| self.tmp());
        let x_do = format!("{}_x", self.tmp());
        let x_end = format!("{}_xend", self.tmp());
        let c24 = self.cu(24);
        self.emit(format!("{cross} = OpIEqual %bool {sh} {c24}"));
        let pre = self.current_label_placeholder()?;
        self.emit(format!("OpSelectionMerge {x_end} None"));
        self.emit(format!("OpBranchConditional {cross} {x_do} {x_end}"));
        self.emit(format!("{x_do} = OpLabel"));
        let ok = self.lds_next_in_bounds(addr, byte_off);
        let bound = self.lds_cross_bound();
        let nxt = self.lds_load(addr, byte_off + 1, Some(bound))?;
        let c24 = self.cu(24);
        self.emit(format!("{lo} = OpShiftRightLogical %uint {w} {c24}"));
        let c8 = self.cu(8);
        self.emit(format!("{hi} = OpShiftLeftLogical %uint {nxt} {c8}"));
        self.emit(format!("{both} = OpBitwiseOr %uint {lo} {hi}"));
        let z = self.cu(0);
        self.emit(format!("{comb} = OpSelect %uint {ok} {both} {z}"));
        let last = self.current_label_placeholder()?;
        self.emit(format!("OpBranch {x_end}"));
        self.emit(format!("{x_end} = OpLabel"));
        self.emit(format!("{w2} = OpPhi %uint {comb} {last} {w} {pre}"));
        let z = self.cu(0);
        self.emit(format!("{sh2} = OpSelect %uint {cross} {z} {sh}"));
        Ok((w2, sh2))
    }

    /// A CAS loop on an LDS dword: `step(g, cur)` gives the new value (the `cas` of `lds_op`).
    fn lds_cas_loop(
        &mut self,
        p: &str,
        sc: &str,
        sem: &str,
        step: &mut dyn FnMut(&mut Gen, &str) -> String,
    ) -> Result<String, Unsupported> {
        let entry = self.current_label_placeholder()?;
        let hdr = format!("{}_hdr", self.tmp());
        let cont = format!("{}_cont", self.tmp());
        let exit = format!("{}_exit", self.tmp());
        let init = self.tmp();
        self.emit(format!("{init} = OpAtomicLoad %uint {p} {sc} {sem}"));
        self.emit(format!("OpBranch {hdr}"));
        self.emit(format!("{hdr} = OpLabel"));
        let (cur, got) = (self.tmp(), self.tmp());
        self.emit(format!("{cur} = OpPhi %uint {init} {entry} {got} {cont}"));
        let new_u = step(self, &cur);
        let done = self.tmp();
        self.emit(format!(
            "{got} = OpAtomicCompareExchange %uint {p} {sc} {sem} {sem} {new_u} {cur}"
        ));
        self.emit(format!("{done} = OpIEqual %bool {got} {cur}"));
        self.emit(format!("OpLoopMerge {exit} {cont} None"));
        self.emit(format!("OpBranchConditional {done} {exit} {cont}"));
        self.emit(format!("{cont} = OpLabel"));
        self.emit(format!("OpBranch {hdr}"));
        self.emit(format!("{exit} = OpLabel"));
        Ok(cur)
    }

    /// One DS instruction on LDS (`lds_op`). Writes and atomics run only in active lanes.
    pub(super) fn lds_op(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        if self.stage != "cs" && self.stage != "ms" {
            return Err(Unsupported(format!("{op} outside compute")));
        }
        if a.is_empty() {
            return Err(Unsupported(format!("{op} operands")));
        }
        self.uses_lds = true;
        let rtn = op.contains("_rtn_");
        let name = if op == "ds_wrxchg_rtn_b32" {
            op.to_string()
        } else {
            op.replace("_rtn_", "_")
        };
        if self.x.on && matches!(op, "ds_append" | "ds_consume") {
            // Every lane takes part in the emulation's exchange rounds, so not inside `if (active)`.
            let off = u32::try_from(mod_int(mods, "offset", 0)?)
                .map_err(|_| Unsupported(format!("{op} offset")))?;
            let (sc, sem) = (self.cu(2), self.cu(0));
            return self.ds_append(op, a, mods, off, &sc, &sem);
        }
        if self.x.on && self.x.uni_reads.contains(&self.x.pos) {
            self.lds_keys(op, a, mods)?;
        }
        let act = self.active_b();
        let lbl_do = format!("{}_do", self.tmp());
        let lbl_end = format!("{}_end", self.tmp());
        self.emit(format!("OpSelectionMerge {lbl_end} None"));
        self.emit(format!("OpBranchConditional {act} {lbl_do} {lbl_end}"));
        self.emit(format!("{lbl_do} = OpLabel"));
        let off_i = mod_int(mods, "offset", 0)?;
        let off = u32::try_from(off_i).map_err(|_| Unsupported(format!("{op} offset")))?;
        let (sc, sem) = (self.cu(2), self.cu(0));
        let size = |op: &str| match op.rsplit('_').next() {
            Some("b64") => 2,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        let vreg = |x: &Operand| x.reg().ok_or_else(|| Unsupported(format!("{op} operand")));
        match op {
            "ds_read_addtid_b32" | "ds_write_addtid_b32" => {
                if mods.iter().any(|m| m == "gds") || !(0..=0xFFFF).contains(&off_i) {
                    return Err(Unsupported(format!("{op} addressing")));
                }
                if a.len() != 1 || !matches!(a[0].kind, Kind::Vgpr { n: 1, .. }) {
                    return Err(Unsupported(format!("{op} operand")));
                }
                let [m0, base, lane_bytes, addr] = std::array::from_fn(|_| self.tmp());
                self.emit(format!("{m0} = OpLoad %uint %m0"));
                let ff = self.cu(0xFFFF);
                self.emit(format!("{base} = OpBitwiseAnd %uint {m0} {ff}"));
                let lane = self.thread_lane()?;
                let c2 = self.cu(2);
                self.emit(format!("{lane_bytes} = OpShiftLeftLogical %uint {lane} {c2}"));
                self.emit(format!("{addr} = OpIAdd %uint {base} {lane_bytes}"));
                let ptr = self.lds_ptr(&addr, off);
                if op == "ds_read_addtid_b32" {
                    let value = self.tmp();
                    self.emit(format!("{value} = OpLoad %uint {ptr}"));
                    self.dst(&a[0], &value)?;
                } else {
                    let v = self.src_u(&a[0])?;
                    self.emit(format!("OpStore {ptr} {v}"));
                }
            }
            "ds_append" | "ds_consume" => self.ds_append(op, a, mods, off, &sc, &sem)?,
            "ds_read_b32" | "ds_read_b64" | "ds_read_b96" | "ds_read_b128" => {
                let addr = self.src_u(&a[1])?;
                let d = vreg(&a[0])?;
                for k in 0..size(op) {
                    let v = self.lds_load(&addr, off + 4 * k, None)?;
                    self.dst(&Operand::vgpr(d + k), &v)?;
                }
            }
            "ds_write_b32" | "ds_write_b64" | "ds_write_b96" | "ds_write_b128" => {
                let addr = self.src_u(&a[0])?;
                let d = vreg(&a[1])?;
                for k in 0..size(op) {
                    let v = self.load_reg(File::Vgpr, d + k);
                    self.lds_store(&addr, off + 4 * k, &v)?;
                }
            }
            "ds_read2_b32" | "ds_read2st64_b32" | "ds_write2_b32" | "ds_write2st64_b32"
            | "ds_read2_b64" | "ds_read2st64_b64" | "ds_write2_b64" | "ds_write2st64_b64" => {
                let words = if op.ends_with("_b64") { 2 } else { 1 };
                let unit = 4 * words * if op.contains("st64") { 64 } else { 1 };
                let o0 = mod_int(mods, "offset0", 0)?;
                let o1 = mod_int(mods, "offset1", 0)?;
                let offs = [o0, o1].map(|o| (o as u32).wrapping_mul(unit));
                if op.starts_with("ds_read2") {
                    let addr = self.src_u(&a[1])?;
                    let d = vreg(&a[0])?;
                    let mut vals = Vec::new();
                    for o in offs {
                        for w in 0..words {
                            vals.push(self.lds_load(&addr, o + 4 * w, None)?);
                        }
                    }
                    for (k, v) in vals.iter().enumerate() {
                        self.dst(&Operand::vgpr(d + k as u32), v)?;
                    }
                } else {
                    let addr = self.src_u(&a[0])?;
                    for (k, o) in offs.into_iter().enumerate() {
                        let data = a
                            .get(1 + k)
                            .ok_or_else(|| Unsupported(format!("{op} data")))?;
                        for w in 0..words {
                            let v = if words == 1 {
                                self.src_u(data)?
                            } else if let Some((r, 2)) = vgpr_n(data) {
                                self.load_reg(File::Vgpr, r + w)
                            } else {
                                return Err(Unsupported(format!("{op} data")));
                            };
                            self.lds_store(&addr, o + 4 * w, &v)?;
                        }
                    }
                }
            }
            "ds_read_u16" | "ds_read_i16" | "ds_read_u8" | "ds_read_i8" | "ds_read_u16_d16_hi"
            | "ds_read_u16_d16" | "ds_read_u8_d16" | "ds_read_u8_d16_hi" | "ds_read_i8_d16"
            | "ds_read_i8_d16_hi" => {
                let part = op.split('_').nth(2).unwrap_or_default();
                let bits = if part.contains("16") { 16 } else { 8 };
                let addr = self.src_u(&a[1])?;
                let [s1, sh, sh2, _w, v] = std::array::from_fn(|_| self.tmp());
                let c = self.cu(off);
                self.emit(format!("{s1} = OpIAdd %uint {addr} {c}"));
                let c3 = self.cu(3);
                self.emit(format!("{sh} = OpShiftLeftLogical %uint {s1} {c3}"));
                let c31 = self.cu(31);
                self.emit(format!("{sh2} = OpBitwiseAnd %uint {sh} {c31}"));
                let mut w = self.lds_load(&addr, off, None)?;
                let mut sh2 = sh2;
                if bits == 16 {
                    (w, sh2) = self.lds_u16_cross_read(&addr, off, &w, &sh2)?;
                }
                let f = if part.starts_with('i') {
                    "OpBitFieldSExtract"
                } else {
                    "OpBitFieldUExtract"
                };
                let cb = self.cu(bits);
                self.emit(format!("{v} = {f} %uint {w} {sh2} {cb}"));
                let d = &a[0];
                let mut v = v;
                if op.contains("_d16") {
                    let hi = op.ends_with("_hi");
                    let r = self.tmp();
                    let old = self.load_reg(File::Vgpr, vreg(d)?);
                    let (cpos, c16) = (self.cu(if hi { 16 } else { 0 }), self.cu(16));
                    self.emit(format!(
                        "{r} = OpBitFieldInsert %uint {old} {v} {cpos} {c16}"
                    ));
                    v = r;
                }
                self.dst(d, &v)?;
            }
            "ds_write_b16" | "ds_write_b8" | "ds_write_b16_d16_hi" | "ds_write_b8_d16_hi" => {
                let bits: u32 = if op.contains("b16") { 16 } else { 8 };
                let addr = self.src_u(&a[0])?;
                let mut val = self.src_u(&a[1])?;
                if op.ends_with("_d16_hi") {
                    let hv = self.tmp();
                    let c16 = self.cu(16);
                    self.emit(format!("{hv} = OpShiftRightLogical %uint {val} {c16}"));
                    val = hv;
                }
                let [s1, sh, sh2, fld, pos, msk, inv] = std::array::from_fn(|_| self.tmp());
                let c = self.cu(off);
                self.emit(format!("{s1} = OpIAdd %uint {addr} {c}"));
                let c3 = self.cu(3);
                self.emit(format!("{sh} = OpShiftLeftLogical %uint {s1} {c3}"));
                let c31 = self.cu(31);
                self.emit(format!("{sh2} = OpBitwiseAnd %uint {sh} {c31}"));
                let fm = self.cu((1 << bits) - 1);
                self.emit(format!("{fld} = OpBitwiseAnd %uint {val} {fm}"));
                self.emit(format!("{pos} = OpShiftLeftLogical %uint {fld} {sh2}"));
                let fm = self.cu((1 << bits) - 1);
                self.emit(format!("{msk} = OpShiftLeftLogical %uint {fm} {sh2}"));
                self.emit(format!("{inv} = OpNot %uint {msk}"));
                let mut sub_dword = |g: &mut Gen, p: &str| {
                    let (t1, t2) = (g.tmp(), g.tmp());
                    g.emit(format!("{t1} = OpAtomicAnd %uint {p} {sc} {sem} {inv}"));
                    g.emit(format!("{t2} = OpAtomicOr %uint {p} {sc} {sem} {pos}"));
                    None
                };
                if bits != 16 {
                    self.lds_access(&addr, off, &mut sub_dword, None)?;
                } else {
                    let [cross, _ok, nok, drop, keep, both, hb] =
                        std::array::from_fn(|_| self.tmp());
                    let k_do = format!("{}_k", self.tmp());
                    let k_end = format!("{}_kend", self.tmp());
                    let x_do = format!("{}_x", self.tmp());
                    let x_end = format!("{}_xend", self.tmp());
                    let c24 = self.cu(24);
                    self.emit(format!("{cross} = OpIEqual %bool {sh2} {c24}"));
                    let ok = self.lds_next_in_bounds(&addr, off);
                    self.emit(format!("{nok} = OpLogicalNot %bool {ok}"));
                    self.emit(format!("{drop} = OpLogicalAnd %bool {cross} {nok}"));
                    self.emit(format!("{keep} = OpLogicalNot %bool {drop}"));
                    self.emit(format!("{both} = OpLogicalAnd %bool {cross} {ok}"));
                    self.emit(format!("OpSelectionMerge {k_end} None"));
                    self.emit(format!("OpBranchConditional {keep} {k_do} {k_end}"));
                    self.emit(format!("{k_do} = OpLabel"));
                    self.lds_access(&addr, off, &mut sub_dword, None)?;
                    self.emit(format!("OpBranch {k_end}"));
                    self.emit(format!("{k_end} = OpLabel"));
                    self.emit(format!("OpSelectionMerge {x_end} None"));
                    self.emit(format!("OpBranchConditional {both} {x_do} {x_end}"));
                    self.emit(format!("{x_do} = OpLabel"));
                    let c8 = self.cu(8);
                    self.emit(format!("{hb} = OpShiftRightLogical %uint {fld} {c8}"));
                    let mut next_byte0 = |g: &mut Gen, p: &str| {
                        let (t1, t2) = (g.tmp(), g.tmp());
                        let m = g.cu(0xFFFF_FF00);
                        g.emit(format!("{t1} = OpAtomicAnd %uint {p} {sc} {sem} {m}"));
                        g.emit(format!("{t2} = OpAtomicOr %uint {p} {sc} {sem} {hb}"));
                        None
                    };
                    let bound = self.lds_cross_bound();
                    self.lds_access(&addr, off + 1, &mut next_byte0, Some(bound))?;
                    self.emit(format!("OpBranch {x_end}"));
                    self.emit(format!("{x_end} = OpLabel"));
                }
            }
            _ if lds_atomic_op(&name).is_some() => {
                let (d, ad, dat) = if rtn {
                    (Some(&a[0]), &a[1], &a[2])
                } else {
                    (None, &a[0], a.get(1).ok_or_else(|| Unsupported(format!("{op} operands")))?)
                };
                let addr = self.src_u(ad)?;
                let data = self.src_u(dat)?;
                let k = lds_atomic_op(&name).expect("atomic");
                let old = self.lds_atomic(&addr, off, &format!("{k} %uint {{p}} {sc} {sem} {data}"))?;
                if let Some(d) = d {
                    self.dst(d, &old)?;
                }
            }
            "ds_wrxchg2_rtn_b32" | "ds_wrxchg2st64_rtn_b32" => {
                let d = &a[0];
                if !matches!(d.kind, Kind::Vgpr { n: 2, .. }) || a.len() < 4 {
                    return Err(Unsupported(format!("{op} destination")));
                }
                let unit: u32 = 4 * if op.contains("st64") { 64 } else { 1 };
                let addr = self.src_u(&a[1])?;
                let mut olds = Vec::new();
                for (k, key) in ["offset0", "offset1"].into_iter().enumerate() {
                    let o = (mod_int(mods, key, 0)? as u32).wrapping_mul(unit);
                    let v = self.src_u(&a[2 + k])?;
                    olds.push(self.lds_atomic(
                        &addr,
                        o,
                        &format!("OpAtomicExchange %uint {{p}} {sc} {sem} {v}"),
                    )?);
                }
                let r = vreg(d)?;
                for (k, old) in olds.iter().enumerate() {
                    self.dst(&Operand::vgpr(r + k as u32), old)?;
                }
            }
            _ if matches!(name.as_str(), "ds_and_b64" | "ds_or_b64" | "ds_xor_b64") => {
                let (d, ad, dat) = if rtn {
                    (Some(&a[0]), &a[1], &a[2])
                } else {
                    (None, &a[0], &a[1])
                };
                let bad_d = d.is_some_and(|d| vgpr_n(d).is_none_or(|(_, n)| n != 2));
                let Some((dr, 2)) = vgpr_n(dat) else {
                    return Err(Unsupported(format!("{op} operands")));
                };
                if bad_d {
                    return Err(Unsupported(format!("{op} operands")));
                }
                let k = match name.as_str() {
                    "ds_and_b64" => "OpAtomicAnd",
                    "ds_or_b64" => "OpAtomicOr",
                    _ => "OpAtomicXor",
                };
                let addr = self.src_u(ad)?;
                let vals: Vec<String> = (0..2).map(|w| self.load_reg(File::Vgpr, dr + w)).collect();
                let mut olds = Vec::new();
                for (w, v) in vals.iter().enumerate() {
                    olds.push(self.lds_atomic(
                        &addr,
                        off + 4 * w as u32,
                        &format!("{k} %uint {{p}} {sc} {sem} {v}"),
                    )?);
                }
                if let Some(d) = d {
                    let r = vreg(d)?;
                    for (w, old) in olds.iter().enumerate() {
                        self.dst(&Operand::vgpr(r + w as u32), old)?;
                    }
                }
            }
            "ds_mskor_b32" | "ds_mskor_rtn_b32" => {
                let (d, ad, msk, dat) = if rtn {
                    (Some(&a[0]), &a[1], &a[2], &a[3])
                } else {
                    (None, &a[0], &a[1], &a[2])
                };
                let addr = self.src_u(ad)?;
                let inv = self.tmp();
                let m_val = self.src_u(msk)?;
                let d_val = self.src_u(dat)?;
                self.emit(format!("{inv} = OpNot %uint {m_val}"));
                let mut mskor = |g: &mut Gen, p: &str| {
                    let (old, or) = (g.tmp(), g.tmp());
                    g.emit(format!("{old} = OpAtomicAnd %uint {p} {sc} {sem} {inv}"));
                    g.emit(format!("{or} = OpAtomicOr %uint {p} {sc} {sem} {d_val}"));
                    Some(old)
                };
                let old = self.lds_access(&addr, off, &mut mskor, None)?.expect("mskor");
                if let Some(d) = d {
                    self.dst(d, &old)?;
                }
            }
            "ds_add_f32" | "ds_add_rtn_f32" => {
                let (d, ad, dat) = if rtn {
                    (Some(&a[0]), &a[1], &a[2])
                } else {
                    (None, &a[0], &a[1])
                };
                let addr = self.src_u(ad)?;
                let p = self.lds_ptr(&addr, off);
                let xu = self.src_u(dat)?;
                let x = self.tof(&xu);
                let entry_hdr = format!("{}_hdr", self.tmp());
                let cont = format!("{}_cont", self.tmp());
                let exit = format!("{}_exit", self.tmp());
                let init = self.tmp();
                self.emit(format!("{init} = OpAtomicLoad %uint {p} {sc} {sem}"));
                let entry = self.current_label_placeholder()?;
                self.emit(format!("OpBranch {entry_hdr}"));
                self.emit(format!("{entry_hdr} = OpLabel"));
                let [cur, cur_f, sum_f, new, got, done] = std::array::from_fn(|_| self.tmp());
                self.emit(format!("{cur} = OpPhi %uint {init} {entry} {got} {cont}"));
                self.emit(format!("{cur_f} = OpBitcast %float {cur}"));
                self.emit(format!("{sum_f} = OpFAdd %float {cur_f} {x}"));
                self.emit(format!("{new} = OpBitcast %uint {sum_f}"));
                self.emit(format!(
                    "{got} = OpAtomicCompareExchange %uint {p} {sc} {sem} {sem} {new} {cur}"
                ));
                self.emit(format!("{done} = OpIEqual %bool {got} {cur}"));
                self.emit(format!("OpLoopMerge {exit} {cont} None"));
                self.emit(format!("OpBranchConditional {done} {exit} {cont}"));
                self.emit(format!("{cont} = OpLabel"));
                self.emit(format!("OpBranch {entry_hdr}"));
                self.emit(format!("{exit} = OpLabel"));
                if let Some(d) = d {
                    self.dst(d, &cur)?;
                }
            }
            "ds_cmpst_rtn_b32" | "ds_cmpst_b32" => {
                let (d, ad, cmp, src) = if rtn {
                    (Some(&a[0]), &a[1], &a[2], &a[3])
                } else {
                    (None, &a[0], &a[1], &a[2])
                };
                let addr = self.src_u(ad)?;
                let s = self.src_u(src)?;
                let c = self.src_u(cmp)?;
                let old = self.lds_atomic(
                    &addr,
                    off,
                    &format!("OpAtomicCompareExchange %uint {{p}} {sc} {sem} {sem} {s} {c}"),
                )?;
                if let Some(d) = d {
                    self.dst(d, &old)?;
                }
            }
            _ if matches!(
                name.as_str(),
                "ds_inc_u32" | "ds_dec_u32" | "ds_rsub_u32" | "ds_min_f32" | "ds_max_f32"
            ) =>
            {
                if a.len() != if rtn { 3 } else { 2 } {
                    return Err(Unsupported(format!("{op} operands")));
                }
                let (d, ad, dat) = if rtn {
                    (Some(&a[0]), &a[1], &a[2])
                } else {
                    (None, &a[0], &a[1])
                };
                let one = |x: &Operand| matches!(x.kind, Kind::Vgpr { n: 1, .. });
                if !one(dat) || d.is_some_and(|d| !one(d)) {
                    return Err(Unsupported(format!("{op} operands")));
                }
                let addr = self.src_u(ad)?;
                let val = self.src_u(dat)?;
                let is_f = matches!(name.as_str(), "ds_min_f32" | "ds_max_f32");
                let val_f = if is_f {
                    let f = self.tmp();
                    self.emit(format!("{f} = OpBitcast %float {val}"));
                    Some(f)
                } else {
                    None
                };
                let has_d = d.is_some();
                let name_s = name.clone();
                let mut err = None;
                let mut cas = |g: &mut Gen, p: &str| {
                    let mut step = |g: &mut Gen, cur: &str| -> String {
                        match name_s.as_str() {
                            "ds_inc_u32" => {
                                let [wrap, st, new_u] = std::array::from_fn(|_| g.tmp());
                                g.emit(format!("{wrap} = OpUGreaterThanEqual %bool {cur} {val}"));
                                let c1 = g.cu(1);
                                g.emit(format!("{st} = OpIAdd %uint {cur} {c1}"));
                                let z = g.cu(0);
                                g.emit(format!("{new_u} = OpSelect %uint {wrap} {z} {st}"));
                                new_u
                            }
                            "ds_dec_u32" => {
                                let [is_z, gt, wrap, st, new_u] = std::array::from_fn(|_| g.tmp());
                                let z = g.cu(0);
                                g.emit(format!("{is_z} = OpIEqual %bool {cur} {z}"));
                                g.emit(format!("{gt} = OpUGreaterThan %bool {cur} {val}"));
                                g.emit(format!("{wrap} = OpLogicalOr %bool {is_z} {gt}"));
                                let c1 = g.cu(1);
                                g.emit(format!("{st} = OpISub %uint {cur} {c1}"));
                                g.emit(format!("{new_u} = OpSelect %uint {wrap} {val} {st}"));
                                new_u
                            }
                            "ds_rsub_u32" => {
                                let new_u = g.tmp();
                                g.emit(format!("{new_u} = OpISub %uint {val} {cur}"));
                                new_u
                            }
                            _ => {
                                let [cur_f, new_f, new_u] = std::array::from_fn(|_| g.tmp());
                                g.emit(format!("{cur_f} = OpBitcast %float {cur}"));
                                let o = if name_s == "ds_min_f32" { "NMin" } else { "NMax" };
                                let vf = val_f.clone().expect("float data");
                                g.emit(format!("{new_f} = OpExtInst %float %glsl {o} {cur_f} {vf}"));
                                g.emit(format!("{new_u} = OpBitcast %uint {new_f}"));
                                new_u
                            }
                        }
                    };
                    match g.lds_cas_loop(p, &sc, &sem, &mut step) {
                        Ok(cur) => has_d.then_some(cur),
                        Err(e) => {
                            err = Some(e);
                            None
                        }
                    }
                };
                let old = self.lds_access(&addr, off, &mut cas, None)?;
                if let Some(e) = err {
                    return Err(e);
                }
                if let (Some(d), Some(old)) = (d, old) {
                    self.dst(d, &old)?;
                }
            }
            _ => return Err(Unsupported(op.to_string())),
        }
        self.emit(format!("OpBranch {lbl_end}"));
        self.emit(format!("{lbl_end} = OpLabel"));
        Ok(())
    }

    /// `ds_append vD offset:N` / `ds_consume`: the wave adds (subtracts) the number of its active lanes to the
    /// LDS dword at M0[15:0] + N and every active lane gets the value before the update (RDNA2 ISA, DS_APPEND).
    /// One elected invocation of the subgroup does the atomic and broadcasts its old value. The Python translator
    /// refuses these (rust-only); `gds` is refused.
    fn ds_append(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
        off: u32,
        sc: &str,
        sem: &str,
    ) -> Result<(), Unsupported> {
        if mods.iter().any(|m| m == "gds") {
            return Err(Unsupported(format!("{op} gds")));
        }
        if a.len() != 1 || !matches!(a[0].kind, Kind::Vgpr { n: 1, .. }) {
            return Err(Unsupported(format!("{op} operand")));
        }
        if self.x.on {
            return self.ds_append_emulated(op, a, off, sc, sem);
        }
        self.uses_ballot = true;
        self.uses_bcast_first = true;
        let [m0, base, bal, cnt, el, phi, r] = std::array::from_fn(|_| self.tmp());
        let e_do = format!("{}_ap", self.tmp());
        let e_end = format!("{}_apend", self.tmp());
        self.emit(format!("{m0} = OpLoad %uint %m0"));
        let ff = self.cu(0xFFFF);
        self.emit(format!("{base} = OpBitwiseAnd %uint {m0} {ff}"));
        let c3 = self.cu(3);
        self.emit(format!("{bal} = OpGroupNonUniformBallot %v4uint_bal {c3} %true"));
        self.emit(format!(
            "{cnt} = OpGroupNonUniformBallotBitCount %uint {c3} Reduce {bal}"
        ));
        self.emit(format!("{el} = OpGroupNonUniformElect %bool {c3}"));
        let pre = self.current_label_placeholder()?;
        self.emit(format!("OpSelectionMerge {e_end} None"));
        self.emit(format!("OpBranchConditional {el} {e_do} {e_end}"));
        self.emit(format!("{e_do} = OpLabel"));
        let k = if op == "ds_append" {
            "OpAtomicIAdd"
        } else {
            "OpAtomicISub"
        };
        let old = self.lds_atomic(&base, off, &format!("{k} %uint {{p}} {sc} {sem} {cnt}"))?;
        let last = self.current_label_placeholder()?;
        self.emit(format!("OpBranch {e_end}"));
        self.emit(format!("{e_end} = OpLabel"));
        let z = self.cu(0);
        self.emit(format!("{phi} = OpPhi %uint {old} {last} {z} {pre}"));
        self.emit(format!(
            "{r} = OpGroupNonUniformBroadcastFirst %uint {c3} {phi}"
        ));
        self.dst(&a[0], &r)
    }
}

impl Gen {
    /// `ds_append` / `ds_consume` under the wave64 emulation (no subgroup ops): one exchange round gives the
    /// wave's active lanes as two mask words, the first active lane adds (subtracts) their count to the LDS
    /// dword, and a second round broadcasts the value before the update from that lane (as
    /// `v_readfirstlane_b32` does).
    fn ds_append_emulated(
        &mut self,
        op: &str,
        a: &[Operand],
        off: u32,
        sc: &str,
        sem: &str,
    ) -> Result<(), Unsupported> {
        let act = self.active_b();
        let (lo_in, hi_in) = self.lane_bits(&act)?;
        let (_, res) = self.x_round(None, Some((Some(&lo_in), Some(&hi_in))));
        let (lo, hi) = res.expect("x_round bits");
        let hi = hi.expect("both words");
        let [lz, hz, l, h, h32, fh, first, cl, ch, cnt, lane, me, el] =
            std::array::from_fn(|_| self.tmp());
        let z = self.cu(0);
        self.emit(format!("{lz} = OpINotEqual %bool {lo} {z}"));
        self.emit(format!("{hz} = OpINotEqual %bool {hi} {z}"));
        self.emit(format!("{l} = OpExtInst %uint %glsl FindILsb {lo}"));
        self.emit(format!("{h} = OpExtInst %uint %glsl FindILsb {hi}"));
        let c32 = self.cu(32);
        self.emit(format!("{h32} = OpIAdd %uint {h} {c32}"));
        self.emit(format!("{fh} = OpSelect %uint {hz} {h32} {z}"));
        self.emit(format!("{first} = OpSelect %uint {lz} {l} {fh}"));
        self.emit(format!("{cl} = OpBitCount %uint {lo}"));
        self.emit(format!("{ch} = OpBitCount %uint {hi}"));
        self.emit(format!("{cnt} = OpIAdd %uint {cl} {ch}"));
        let wl = self.wave_lane()?;
        self.emit(format!("{lane} = OpCopyObject %uint {wl}"));
        self.emit(format!("{me} = OpIEqual %bool {lane} {first}"));
        self.emit(format!("{el} = OpLogicalAnd %bool {me} {act}"));
        let [m0, base, phi] = std::array::from_fn(|_| self.tmp());
        let e_do = format!("{}_ap", self.tmp());
        let e_end = format!("{}_apend", self.tmp());
        self.emit(format!("{m0} = OpLoad %uint %m0"));
        let ff = self.cu(0xFFFF);
        self.emit(format!("{base} = OpBitwiseAnd %uint {m0} {ff}"));
        let pre = self.current_label_placeholder()?;
        self.emit(format!("OpSelectionMerge {e_end} None"));
        self.emit(format!("OpBranchConditional {el} {e_do} {e_end}"));
        self.emit(format!("{e_do} = OpLabel"));
        let k = if op == "ds_append" {
            "OpAtomicIAdd"
        } else {
            "OpAtomicISub"
        };
        let old = self.lds_atomic(&base, off, &format!("{k} %uint {{p}} {sc} {sem} {cnt}"))?;
        let last = self.current_label_placeholder()?;
        self.emit(format!("OpBranch {e_end}"));
        self.emit(format!("{e_end} = OpLabel"));
        self.emit(format!("{phi} = OpPhi %uint {old} {last} {z} {pre}"));
        let r = self.tmp();
        self.g_shuffle(&r, &phi, &first);
        self.dst(&a[0], &r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_is_one_elected_atomic() {
        let mut g = Gen::new("cs", false, false);
        g.lds_dwords = 64;
        g.lds_op("ds_append", &[Operand::vgpr(4)], &["offset:8".into()])
            .expect("ds_append");
        let body = g.body.join("\n");
        assert!(body.contains("OpGroupNonUniformBallotBitCount %uint %c3 Reduce"), "{body}");
        assert!(body.contains("OpGroupNonUniformElect %bool %c3"), "{body}");
        assert!(body.contains("OpAtomicIAdd %uint"), "{body}");
        assert!(body.contains("OpGroupNonUniformBroadcastFirst %uint %c3"), "{body}");
        assert!(g.uses_lds && g.uses_ballot && g.uses_bcast_first);
    }

    #[test]
    fn consume_subtracts_and_refuses_gds() {
        let mut g = Gen::new("cs", false, false);
        g.lds_dwords = 64;
        g.lds_op("ds_consume", &[Operand::vgpr(1)], &[]).expect("ds_consume");
        assert!(g.body.join("\n").contains("OpAtomicISub %uint"));
        let mut g = Gen::new("cs", false, false);
        assert!(g
            .lds_op("ds_append", &[Operand::vgpr(1)], &["gds".into()])
            .is_err());
    }
}
