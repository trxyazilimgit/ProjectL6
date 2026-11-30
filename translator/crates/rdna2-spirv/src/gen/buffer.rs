//! MUBUF raw loads and stores: `buffer_address` (V# decode, swizzle, OOB_SELECT bounds checks), `buffer_load`,
//! `buffer_load_sub`, the raw half of `buffer_store`, and the lane/thread indices they need. Typed (format)
//! accesses are refused until the format tables are ported.

use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand, SlistItem};
use std::collections::HashMap;

/// A bool that is known when the V# word is a literal, or a run-time `%bool` id.
#[derive(Clone, Debug, PartialEq)]
enum Flag {
    Known(bool),
    Id(String),
}

/// Where an access ends: a byte count, or a `%ulong` id (a run-time format size).
enum End {
    Bytes(u64),
    Id(String),
}

/// What `buffer_address` leaves for the bounds checks of one access (its closures `end_ok` / `check_end`).
pub(super) struct BufAccess {
    /// The 64-bit Xbox VA of the first byte.
    pub addr: String,
    /// V# word 3 (its FORMAT field, for the typed accesses).
    #[allow(dead_code)]
    pub d3: String,
    /// In range: the first dword (raw), or the whole element.
    pub in_b: String,
    /// Bytes between consecutive dwords (scratch swizzle); `None` for linear.
    pub step: Option<String>,
    /// Literal OOB_SELECT, `None` at run time.
    mode: Option<u32>,
    sw3: Flag,
    p1: Option<String>,
    p2: Option<String>,
    p3_idx: Option<String>,
    lim0: Option<(String, String)>,
    lim3: Option<(String, String)>,
    sel: Option<[String; 3]>,
    ends: HashMap<(String, String), String>,
}

impl BufAccess {
    /// Whether per-dword checks differ from the first one (`parts`: modes 0 and 3 or a run-time V#).
    pub fn per_dword(&self) -> bool {
        matches!(self.mode, None | Some(0) | Some(3))
    }
}

impl Gen {
    /// LocalInvocationIndex of a compute invocation, flattened from LocalInvocationId (`local_index`).
    pub fn local_index(&mut self) -> Result<String, Unsupported> {
        if self.stage == "ms" {
            let li = self.tmp();
            self.emit(format!("{li} = OpLoad %uint %local_index"));
            return Ok(li);
        }
        let Some(cs) = self.cs.clone() else {
            return Err(Unsupported("rust: local index outside compute".into()));
        };
        let li = self.tmp();
        let [lid, x, y, z, lx, t1, t2] = std::array::from_fn(|_| self.tmp());
        let [sx, sy, _] = cs.size;
        self.emit(format!("{lid} = OpLoad %v3uint %local_id"));
        self.emit(format!("{x} = OpCompositeExtract %uint {lid} 0"));
        self.emit(format!("{y} = OpCompositeExtract %uint {lid} 1"));
        self.emit(format!("{z} = OpCompositeExtract %uint {lid} 2"));
        let csx = self.cu(sx);
        self.emit(format!("{t1} = OpIMul %uint {y} {csx}"));
        let csxy = self.cu(sx * sy);
        self.emit(format!("{t2} = OpIMul %uint {z} {csxy}"));
        self.emit(format!("{lx} = OpIAdd %uint {x} {t1}"));
        self.emit(format!("{li} = OpIAdd %uint {lx} {t2}"));
        Ok(li)
    }

    /// This invocation's lane in its wave (`wave_lane`): LocalInvocationIndex mod the wave size in compute, the
    /// subgroup lane elsewhere (within either 32-lane half in a wave32 pixel shader).
    pub fn wave_lane(&mut self) -> Result<String, Unsupported> {
        let lane = self.tmp();
        if self.stage != "cs" && self.stage != "ms" {
            let sl = self.subgroup_lane();
            if self.stage == "ps" && !self.wave64 {
                let c31 = self.cu(31);
                self.emit(format!("{lane} = OpBitwiseAnd %uint {sl} {c31}"));
            } else {
                self.emit(format!("{lane} = OpCopyObject %uint {sl}"));
            }
            return Ok(lane);
        }
        let m = self.cu(if self.wave64 { 63 } else { 31 });
        if !self.x.on && !self.ll.on && pl6_env::var_os("RC_CS_LOCAL_LANE").is_none() {
            // A compute or mesh wave run on the host subgroup: its lane is the subgroup lane, the index every
            // ballot bit, shuffle and permlane uses, so lane masks, v_mbcnt, v_writelane and the lane reads agree
            // whatever order the driver gives the invocations (they equal LocalInvocationIndex mod the wave size
            // when it is row-major and the subgroups are full). RC_CS_LOCAL_LANE=1: the local index as before.
            let sl = self.subgroup_lane();
            self.emit(format!("{lane} = OpBitwiseAnd %uint {sl} {m}"));
            return Ok(lane);
        }
        let li = self.local_index()?;
        self.emit(format!("{lane} = OpBitwiseAnd %uint {li} {m}"));
        Ok(lane)
    }

    /// The thread's lane for memory addressing by thread (`*_addtid`): LocalInvocationIndex mod the wave size in
    /// compute, as on the console, else [`Gen::wave_lane`].
    pub fn thread_lane(&mut self) -> Result<String, Unsupported> {
        if self.stage != "cs" && self.stage != "ms" {
            return self.wave_lane();
        }
        let lane = self.tmp();
        let li = self.local_index()?;
        let m = self.cu(if self.wave64 { 63 } else { 31 });
        self.emit(format!("{lane} = OpBitwiseAnd %uint {li} {m}"));
        Ok(lane)
    }

    /// Pointer to dword `i` of a buffer access (`buf_dword_ptr`).
    pub(super) fn buf_dword_ptr(
        &mut self,
        arr: &str,
        host: &str,
        step: Option<&str>,
        i: &str,
        first: bool,
        same_base: bool,
    ) -> String {
        let p = self.tmp();
        let Some(step) = step.filter(|_| !first) else {
            self.emit(format!("{p} = OpAccessChain %_ptr_PSB_uint {arr} {i}"));
            return p;
        };
        if same_base {
            let (q, k) = (self.tmp(), self.tmp());
            let c2 = self.cu(2);
            self.emit(format!("{q} = OpShiftRightLogical %uint {step} {c2}"));
            self.emit(format!("{k} = OpIMul %uint {i} {q}"));
            self.emit(format!("{p} = OpAccessChain %_ptr_PSB_uint {arr} {k}"));
            return p;
        }
        let (o, o64, h) = (self.tmp(), self.tmp(), self.tmp());
        self.emit(format!("{o} = OpIMul %uint {i} {step}"));
        self.emit(format!("{o64} = OpUConvert %ulong {o}"));
        self.emit(format!("{h} = OpIAdd %ulong {host} {o64}"));
        self.emit(format!("{p} = OpConvertUToPtr %_ptr_PSB_uint {h}"));
        p
    }

    /// The address and bounds state of a MUBUF access `vdata, vaddr, srsrc, soffset` (`buffer_address`). `elem` is
    /// the byte size of a sub-dword element; `None` is a raw dword access.
    pub(super) fn buffer_address(
        &mut self,
        a: &[Operand],
        mods: &[String],
        elem: Option<u64>,
    ) -> Result<BufAccess, Unsupported> {
        self.buffer_address_with(a, mods, elem, None)
    }

    /// `buffer_address` of a typed element (`elem="fmt"`): all or nothing, ending at its format's size.
    pub(super) fn buffer_address_fmt(
        &mut self,
        a: &[Operand],
        mods: &[String],
        fixed: Option<u32>,
    ) -> Result<BufAccess, Unsupported> {
        self.buffer_address_with(a, mods, None, Some(fixed))
    }

    fn buffer_address_with(
        &mut self,
        a: &[Operand],
        mods: &[String],
        elem: Option<u64>,
        fmt: Option<Option<u32>>,
    ) -> Result<BufAccess, Unsupported> {
        let fixed = fmt.flatten();
        let fmt = fmt.is_some();
        let (vaddr, rsrc) = (&a[1], &a[2]);
        let zero = Operand::new(Kind::Imm(0));
        let soff = a.get(3).unwrap_or(&zero);
        let (lit3, lit1) = match &rsrc.kind {
            Kind::Sgpr { r, n: 4 } => (
                self.sgpr_imm.get(&(r + 3)).copied(),
                self.sgpr_imm.get(&(r + 1)).copied(),
            ),
            Kind::Slist(items) if items.len() == 4 => {
                let lit = |i: usize| match items[i] {
                    SlistItem::Sgpr(r) => self.sgpr_imm.get(&r).copied(),
                    _ => None,
                };
                (lit(3), lit(1))
            }
            _ => return Err(Unsupported("buffer V#".into())),
        };
        let w = self.sgpr_words(rsrc, 4)?;
        let (d0, d1, d2, d3) = (w[0].clone(), w[1].clone(), w[2].clone(), w[3].clone());
        let (hi, stride) = (self.tmp(), self.tmp());
        let c = self.cu(0xFFFF);
        self.emit(format!("{hi} = OpBitwiseAnd %uint {d1} {c}"));
        let (c16, c14) = (self.cu(16), self.cu(14));
        self.emit(format!(
            "{stride} = OpBitFieldUExtract %uint {d1} {c16} {c14}"
        ));
        let swz = lit1.map(|v| v >> 31 != 0);
        let tid = lit3.map(|v| (v >> 23) & 1 != 0);
        let has_idx = mods.iter().any(|m| m == "idxen");
        let inst = mods
            .iter()
            .find_map(|m| m.strip_prefix("offset:"))
            .map(|v| super::parse_int(v).ok_or_else(|| Unsupported("buffer offset".into())))
            .transpose()?
            .unwrap_or(0) as u32;
        let soff_zero = matches!(soff.kind, Kind::Imm(0));
        let soff_v = self.src_u(soff)?;
        let vregs: Vec<u32> = match vaddr.kind {
            Kind::Special(_) => vec![],
            Kind::Vgpr { r, n } => (r..r + n).collect(),
            _ => return Err(Unsupported("buffer vaddr".into())),
        };
        let mut voff = None;
        if mods.iter().any(|m| m == "offen") {
            let r = *vregs
                .get(usize::from(has_idx))
                .ok_or_else(|| Unsupported("buffer vaddr".into()))?;
            voff = Some(self.load_reg(File::Vgpr, r));
        }
        let mut tid_b = None;
        let idx = if has_idx {
            let r = *vregs
                .first()
                .ok_or_else(|| Unsupported("buffer vindex".into()))?;
            Some(self.load_reg(File::Vgpr, r))
        } else if tid == Some(false) {
            None
        } else {
            let lane = self.thread_lane()?;
            if tid.is_none() {
                let (t, i) = (self.tmp(), self.tmp());
                let (c23, c1) = (self.cu(23), self.cu(1));
                self.emit(format!("{t} = OpBitFieldUExtract %uint {d3} {c23} {c1}"));
                self.emit(format!("{i} = OpIMul %uint {lane} {t}"));
                tid_b = Some(t);
                Some(i)
            } else {
                Some(lane)
            }
        };
        let mut swz_u = None;
        let (swz_active, scratch_swz) = if has_idx {
            if swz.is_none() {
                let s = self.tmp();
                let (c31, c1) = (self.cu(31), self.cu(1));
                self.emit(format!("{s} = OpBitFieldUExtract %uint {d1} {c31} {c1}"));
                swz_u = Some(s);
            }
            (swz, Some(false))
        } else if swz == Some(false) || tid == Some(false) {
            (Some(false), Some(false))
        } else if swz == Some(true) && tid == Some(true) {
            (Some(true), Some(true))
        } else {
            if swz == Some(true) {
                swz_u = tid_b.clone();
            } else {
                let sb = self.tmp();
                let (c31, c1) = (self.cu(31), self.cu(1));
                self.emit(format!("{sb} = OpBitFieldUExtract %uint {d1} {c31} {c1}"));
                if tid == Some(true) {
                    swz_u = Some(sb);
                } else {
                    let u = self.tmp();
                    let tb = tid_b.clone().expect("run-time ADD_TID_ENABLE");
                    self.emit(format!("{u} = OpBitwiseAnd %uint {sb} {tb}"));
                    swz_u = Some(u);
                }
            }
            (None, None)
        };
        let off = match voff {
            Some(v) if inst != 0 => {
                let o = self.tmp();
                let c = self.cu(inst);
                self.emit(format!("{o} = OpIAdd %uint {v} {c}"));
                o
            }
            Some(v) => v,
            None => self.cu(inst),
        };
        let mut step = None;
        let total;
        let sw3;
        if swz_active == Some(false) {
            let mut t = if soff_zero {
                off.clone()
            } else {
                let t = self.tmp();
                self.emit(format!("{t} = OpIAdd %uint {soff_v} {off}"));
                t
            };
            if let Some(i) = &idx {
                let (m, t2) = (self.tmp(), self.tmp());
                self.emit(format!("{m} = OpIMul %uint {i} {stride}"));
                self.emit(format!("{t2} = OpIAdd %uint {t} {m}"));
                t = t2;
            }
            total = t;
            sw3 = Flag::Known(false);
        } else {
            let idx = idx.clone().expect("swizzle index");
            let (mut l, mut li) = match lit3 {
                Some(v) => {
                    let li = 3 + ((v >> 21) & 3);
                    (self.cu(li), Some(li))
                }
                None => {
                    let (f, l) = (self.tmp(), self.tmp());
                    let (c21, c2) = (self.cu(21), self.cu(2));
                    self.emit(format!("{f} = OpBitFieldUExtract %uint {d3} {c21} {c2}"));
                    let c3 = self.cu(3);
                    self.emit(format!("{l} = OpIAdd %uint {f} {c3}"));
                    (l, None)
                }
            };
            if swz_active.is_none() {
                let t = self.tmp();
                let u = swz_u.clone().expect("swizzle bit");
                self.emit(format!("{t} = OpIMul %uint {l} {u}"));
                l = t;
                li = None;
            }
            let (om4, ol, sh) = (self.tmp(), self.tmp(), self.tmp());
            let c = self.cu(0xFFFF_FFFC);
            self.emit(format!("{om4} = OpBitwiseAnd %uint {off} {c}"));
            let c3 = self.cu(3);
            self.emit(format!("{ol} = OpBitwiseAnd %uint {off} {c3}"));
            let [msb, ms, inner, lsb, l4, im] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{msb} = OpShiftRightLogical %uint {idx} {l}"));
            self.emit(format!("{ms} = OpIMul %uint {msb} {stride}"));
            self.emit(format!("{inner} = OpIAdd %uint {ms} {om4}"));
            self.emit(format!("{sh} = OpShiftLeftLogical %uint {inner} {l}"));
            if let Some(li) = li {
                let c = self.cu((1 << li) - 1);
                self.emit(format!("{lsb} = OpBitwiseAnd %uint {idx} {c}"));
            } else {
                let hp = self.tmp();
                self.emit(format!("{hp} = OpShiftLeftLogical %uint {msb} {l}"));
                self.emit(format!("{lsb} = OpISub %uint {idx} {hp}"));
            }
            let c2 = self.cu(2);
            self.emit(format!("{l4} = OpShiftLeftLogical %uint {lsb} {c2}"));
            self.emit(format!("{im} = OpIAdd %uint {sh} {l4}"));
            let b_off = self.tmp();
            self.emit(format!("{b_off} = OpIAdd %uint {im} {ol}"));
            total = if soff_zero {
                b_off
            } else {
                let t = self.tmp();
                self.emit(format!("{t} = OpIAdd %uint {soff_v} {b_off}"));
                t
            };
            if !fmt && scratch_swz != Some(false) {
                step = Some(match li {
                    Some(li) => self.cu(4 << li),
                    None => {
                        let s = self.tmp();
                        let c4 = self.cu(4);
                        self.emit(format!("{s} = OpShiftLeftLogical %uint {c4} {l}"));
                        s
                    }
                });
            }
            sw3 = if lit1.is_some_and(|v| (v >> 16) & 0x3FFF == 0) {
                Flag::Known(false)
            } else if swz_active == Some(true) {
                if lit1.is_some() {
                    Flag::Known(true)
                } else {
                    let s = self.tmp();
                    let z = self.cu(0);
                    self.emit(format!("{s} = OpINotEqual %bool {stride} {z}"));
                    Flag::Id(s)
                }
            } else {
                let (ls, s) = (self.tmp(), self.tmp());
                self.emit(format!("{ls} = OpIMul %uint {l} {stride}"));
                let z = self.cu(0);
                self.emit(format!("{s} = OpINotEqual %bool {ls} {z}"));
                Flag::Id(s)
            };
        }
        self.uses_psb = true;
        let [l64, h64, sh, base, o64, addr] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{l64} = OpUConvert %ulong {d0}"));
        self.emit(format!("{h64} = OpUConvert %ulong {hi}"));
        self.emit(format!("{sh} = OpShiftLeftLogical %ulong {h64} %c64_32"));
        self.emit(format!("{base} = OpBitwiseOr %ulong {sh} {l64}"));
        self.emit(format!("{o64} = OpUConvert %ulong {total}"));
        self.emit(format!("{addr} = OpIAdd %ulong {base} {o64}"));
        let mode = lit3.map(|v| (v >> 28) & 3);
        let mode0_rule =
            matches!(mode, None | Some(0)) || (mode == Some(3) && sw3 != Flag::Known(false));
        let need_raw = matches!(mode, None | Some(3)) && sw3 != Flag::Known(true);
        let need_p3 = matches!(mode, None | Some(3)) && sw3 != Flag::Known(false);
        let need_p1 = matches!(mode, None | Some(0) | Some(1)) || (need_p3 && soff_zero);
        let mut p1 = None;
        if need_p1 {
            let p = self.tmp();
            match &idx {
                None => {
                    let z = self.cu(0);
                    self.emit(format!("{p} = OpINotEqual %bool {d2} {z}"));
                }
                Some(i) => self.emit(format!("{p} = OpULessThan %bool {i} {d2}")),
            }
            p1 = Some(p);
        }
        let mut p2 = None;
        if matches!(mode, None | Some(2)) {
            let p = self.tmp();
            let z = self.cu(0);
            self.emit(format!("{p} = OpINotEqual %bool {d2} {z}"));
            p2 = Some(p);
        }
        let (mut off64, mut d2_64, mut soff64) = (None, None, None);
        if mode0_rule || need_raw {
            let t = self.tmp();
            self.emit(format!("{t} = OpUConvert %ulong {off}"));
            off64 = Some(t);
        }
        if need_raw || (need_p3 && !soff_zero && idx.is_some()) {
            let t = self.tmp();
            self.emit(format!("{t} = OpUConvert %ulong {d2}"));
            d2_64 = Some(t);
        }
        if !soff_zero && (need_raw || (need_p3 && idx.is_some())) {
            let t = self.tmp();
            self.emit(format!("{t} = OpUConvert %ulong {soff_v}"));
            soff64 = Some(t);
        }
        let mut p3_idx = None;
        if need_p3 {
            p3_idx = Some(if soff_zero {
                p1.clone().expect("p1")
            } else if let Some(i) = &idx {
                let [i64_, is, p] = std::array::from_fn(|_| self.tmp());
                self.emit(format!("{i64_} = OpUConvert %ulong {i}"));
                let s64 = soff64.clone().expect("soffset");
                self.emit(format!("{is} = OpIAdd %ulong {i64_} {s64}"));
                let d = d2_64.clone().expect("num_records");
                self.emit(format!("{p} = OpULessThan %bool {is} {d}"));
                p
            } else {
                let p = self.tmp();
                self.emit(format!("{p} = OpULessThan %bool {soff_v} {d2}"));
                p
            });
        }
        let mut lim0 = None;
        if mode0_rule {
            let st64 = self.tmp();
            self.emit(format!("{st64} = OpUConvert %ulong {stride}"));
            lim0 = Some((off64.clone().expect("off64"), st64));
        }
        let mut lim3 = None;
        if need_raw {
            let o = off64.clone().expect("off64");
            let offs64 = if soff_zero {
                o
            } else {
                let t = self.tmp();
                let s = soff64.clone().expect("soffset");
                self.emit(format!("{t} = OpIAdd %ulong {o} {s}"));
                t
            };
            lim3 = Some((offs64, d2_64.clone().expect("num_records")));
        }
        let mut sel = None;
        if mode.is_none() {
            let [md, m1, m2, m3] = std::array::from_fn(|_| self.tmp());
            let (c28, c2) = (self.cu(28), self.cu(2));
            self.emit(format!("{md} = OpBitFieldUExtract %uint {d3} {c28} {c2}"));
            for (m, v) in [(&m1, 1), (&m2, 2), (&m3, 3)] {
                let c = self.cu(v);
                self.emit(format!("{m} = OpIEqual %bool {md} {c}"));
            }
            sel = Some([m1, m2, m3]);
        }
        let mut acc = BufAccess {
            addr,
            d3,
            in_b: String::new(),
            step,
            mode,
            sw3,
            p1,
            p2,
            p3_idx,
            lim0,
            lim3,
            sel,
            ends: HashMap::new(),
        };
        if !fmt {
            acc.in_b = self.check_end(&mut acc, elem.unwrap_or(4));
            return Ok(acc);
        }
        // A typed element is all or nothing and ends at the size of the V#'s format.
        let code = fixed.or(lit3.map(|l3| (l3 >> 12) & 0x7F));
        let size = match code {
            Some(c) => End::Bytes(super::format::format(c).map_or(4, |f| f.0).into()),
            None => {
                let fc = self.tmp();
                let (c12, c7) = (self.cu(12), self.cu(7));
                self.emit(format!(
                    "{fc} = OpBitFieldUExtract %uint {} {c12} {c7}",
                    acc.d3
                ));
                let tab = self.fmt_size_of(&fc);
                let (unknown, sz) = (self.tmp(), self.tmp());
                let c0 = self.cu(0);
                self.emit(format!("{unknown} = OpIEqual %bool {tab} {c0}"));
                let c4 = self.cu(4);
                self.emit(format!("{sz} = OpSelect %uint {unknown} {c4} {tab}"));
                let size = self.tmp();
                self.emit(format!("{size} = OpUConvert %ulong {sz}"));
                End::Id(size)
            }
        };
        let mut in_b = self.check_end_at(&mut acc, &size);
        if scratch_swz != Some(false) {
            // Scratch swizzle suppresses typed elements over 4 bytes, even in OOB_SELECT 2.
            match &size {
                End::Bytes(n) => {
                    if *n > 4 {
                        if scratch_swz == Some(true) {
                            in_b = "%false".into();
                        } else {
                            let (ns, ok) = (self.tmp(), self.tmp());
                            let u = swz_u.clone().expect("swizzle bit");
                            let c0 = self.cu(0);
                            self.emit(format!("{ns} = OpIEqual %bool {u} {c0}"));
                            self.emit(format!("{ok} = OpLogicalAnd %bool {in_b} {ns}"));
                            in_b = ok;
                        }
                    }
                }
                End::Id(sz) => {
                    let le4 = self.tmp();
                    let c4 = self.cl(4);
                    self.emit(format!("{le4} = OpULessThanEqual %bool {sz} {c4}"));
                    if scratch_swz == Some(true) {
                        let ok = self.tmp();
                        self.emit(format!("{ok} = OpLogicalAnd %bool {in_b} {le4}"));
                        in_b = ok;
                    } else {
                        let (ns, allow, ok) = (self.tmp(), self.tmp(), self.tmp());
                        let u = swz_u.clone().expect("swizzle bit");
                        let c0 = self.cu(0);
                        self.emit(format!("{ns} = OpIEqual %bool {u} {c0}"));
                        self.emit(format!("{allow} = OpLogicalOr %bool {ns} {le4}"));
                        self.emit(format!("{ok} = OpLogicalAnd %bool {in_b} {allow}"));
                        in_b = ok;
                    }
                }
            }
        }
        acc.in_b = in_b;
        acc.step = None;
        Ok(acc)
    }

    /// The access ends inside its limit (mode 0: the stride, 3: num_records) (`end_ok`).
    fn end_ok(&mut self, acc: &mut BufAccess, which: u32, end_bytes: &End) -> String {
        let (x, limit) = if which == 0 {
            acc.lim0.clone().expect("mode 0 limit")
        } else {
            acc.lim3.clone().expect("mode 3 limit")
        };
        let c = match end_bytes {
            End::Bytes(n) => self.cl(*n),
            End::Id(id) => id.clone(),
        };
        let end = match acc.ends.get(&(x.clone(), c.clone())) {
            Some(e) => e.clone(),
            None => {
                let e = self.tmp();
                self.emit(format!("{e} = OpIAdd %ulong {x} {c}"));
                acc.ends.insert((x, c), e.clone());
                e
            }
        };
        let ok = self.tmp();
        self.emit(format!("{ok} = OpULessThanEqual %bool {end} {limit}"));
        ok
    }

    fn raw_or_swizzled(&mut self, acc: &mut BufAccess, e3_sw: String, end_bytes: &End) -> String {
        if acc.sw3 == Flag::Known(true) {
            return e3_sw;
        }
        let raw = self.end_ok(acc, 3, end_bytes);
        match acc.sw3.clone() {
            Flag::Known(_) => raw,
            Flag::Id(s) => {
                let r = self.tmp();
                self.emit(format!("{r} = OpSelect %bool {s} {e3_sw} {raw}"));
                r
            }
        }
    }

    /// In range: an access that ends `end_bytes` after its first byte (`check_end`).
    pub(super) fn check_end(&mut self, acc: &mut BufAccess, end_bytes: u64) -> String {
        self.check_end_at(acc, &End::Bytes(end_bytes))
    }

    fn check_end_at(&mut self, acc: &mut BufAccess, end_bytes: &End) -> String {
        match acc.mode {
            Some(1) => return acc.p1.clone().expect("p1"),
            Some(2) => return acc.p2.clone().expect("p2"),
            Some(3) if acc.sw3 == Flag::Known(false) => return self.end_ok(acc, 3, end_bytes),
            _ => {}
        }
        let off_ok = self.end_ok(acc, 0, end_bytes);
        let p1 = acc.p1.clone().expect("p1");
        if acc.mode == Some(0) {
            let e0 = self.tmp();
            self.emit(format!("{e0} = OpLogicalAnd %bool {p1} {off_ok}"));
            return e0;
        }
        let p3 = acc.p3_idx.clone().expect("p3");
        if acc.mode == Some(3) {
            let e = self.tmp();
            self.emit(format!("{e} = OpLogicalAnd %bool {p3} {off_ok}"));
            return self.raw_or_swizzled(acc, e, end_bytes);
        }
        let e0 = self.tmp();
        self.emit(format!("{e0} = OpLogicalAnd %bool {p1} {off_ok}"));
        let e3 = if acc.sw3 == Flag::Known(false) {
            self.end_ok(acc, 3, end_bytes)
        } else {
            let e3_sw = if p3 == p1 {
                e0.clone()
            } else {
                let e = self.tmp();
                self.emit(format!("{e} = OpLogicalAnd %bool {p3} {off_ok}"));
                e
            };
            self.raw_or_swizzled(acc, e3_sw, end_bytes)
        };
        let [m1, m2, m3] = acc.sel.clone().expect("run-time mode");
        let p2 = acc.p2.clone().expect("p2");
        let (s12, s3, r) = (self.tmp(), self.tmp(), self.tmp());
        self.emit(format!("{s12} = OpSelect %bool {m1} {p1} {e0}"));
        self.emit(format!("{s3} = OpSelect %bool {m2} {p2} {s12}"));
        self.emit(format!("{r} = OpSelect %bool {m3} {e3} {s3}"));
        r
    }

    /// Loads under `cond` and gives 0 otherwise, through phis (`guarded` in `buffer_load`).
    fn guarded_loads(
        &mut self,
        cond: &str,
        ptr: &str,
        host: &str,
        step: Option<&str>,
        dwords: std::ops::Range<u32>,
    ) -> Result<Vec<String>, Unsupported> {
        let (lbl_do, lbl_end) = (format!("{}_do", self.tmp()), format!("{}_end", self.tmp()));
        let pre = self.current_label_placeholder()?;
        self.emit(format!("OpSelectionMerge {lbl_end} None"));
        self.emit(format!("OpBranchConditional {cond} {lbl_do} {lbl_end}"));
        self.emit(format!("{lbl_do} = OpLabel"));
        let mut loaded = Vec::new();
        for i in dwords {
            let ci = self.cu(i);
            let p = self.buf_dword_ptr(ptr, host, step, &ci, i == 0, false);
            let v = self.tmp();
            self.emit(format!("{v} = OpLoad %uint {p} Aligned 4"));
            loaded.push(v);
        }
        self.emit(format!("OpBranch {lbl_end}"));
        self.emit(format!("{lbl_end} = OpLabel"));
        let z = self.cu(0);
        Ok(loaded
            .into_iter()
            .map(|v_do| {
                let v = self.tmp();
                self.emit(format!("{v} = OpPhi %uint {v_do} {lbl_do} {z} {pre}"));
                v
            })
            .collect())
    }

    /// `buffer_load_dword[xN]` (`buffer_load`).
    pub(super) fn buffer_load(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        if mods.iter().any(|m| m == "lds" || m == "tfe") || op.contains("format") {
            return Err(Unsupported(format!("{op} form")));
        }
        let n: u32 = if op.ends_with("dword") {
            1
        } else {
            op.rsplit('x')
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| Unsupported(op.into()))?
        };
        let Some(vd) = a[0].reg() else {
            return Err(Unsupported(format!("{op} destination")));
        };
        let mut acc = self.buffer_address(a, mods, None)?;
        let act = self.active_b();
        let ptr = self.tmp();
        let host = if self.witness {
            // The witness records a clamp only for a lane that loads (active, first dword in range).
            let guard = self.tmp();
            self.emit(format!("{guard} = OpLogicalAnd %bool {act} {}", acc.in_b));
            self.host_addr_g(&acc.addr, false, &guard)
        } else {
            self.host_addr(&acc.addr)
        };
        self.emit(format!("{ptr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));
        let step = acc.step.clone();
        let mut phis = Vec::new();
        if !acc.per_dword() {
            let cond = self.tmp();
            self.emit(format!("{cond} = OpLogicalAnd %bool {act} {}", acc.in_b));
            phis = self.guarded_loads(&cond, &ptr, &host, step.as_deref(), 0..n)?;
        } else {
            for i in 0..n {
                let cond = self.tmp();
                let part = if i == 0 {
                    acc.in_b.clone()
                } else {
                    self.check_end(&mut acc, 4 * u64::from(i) + 4)
                };
                self.emit(format!("{cond} = OpLogicalAnd %bool {act} {part}"));
                phis.extend(self.guarded_loads(&cond, &ptr, &host, step.as_deref(), i..i + 1)?);
            }
        }
        for (i, v) in phis.iter().enumerate() {
            self.dst(&Operand::vgpr(vd + i as u32), v)?;
        }
        Ok(())
    }

    /// `buffer_load_ubyte/sbyte/ushort/sshort` (`buffer_load_sub`).
    pub(super) fn buffer_load_sub(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        if mods.iter().any(|m| m == "lds" || m == "tfe" || m == "d16") {
            return Err(Unsupported(format!("{op} form")));
        }
        let (nbytes, signed) = match op {
            "buffer_load_ubyte" => (1, false),
            "buffer_load_sbyte" => (1, true),
            "buffer_load_ushort" => (2, false),
            _ => (2, true),
        };
        if !matches!(a[0].kind, Kind::Vgpr { n: 1, .. }) {
            return Err(Unsupported(format!("{op} destination")));
        }
        let acc = self.buffer_address(a, mods, Some(nbytes))?;
        let act = self.active_b();
        let cond = self.tmp();
        self.emit(format!("{cond} = OpLogicalAnd %bool {act} {}", acc.in_b));
        let (lbl_do, lbl_end) = (format!("{}_do", self.tmp()), format!("{}_end", self.tmp()));
        let pre = self.current_label_placeholder()?;
        self.emit(format!("OpSelectionMerge {lbl_end} None"));
        self.emit(format!("OpBranchConditional {cond} {lbl_do} {lbl_end}"));
        self.emit(format!("{lbl_do} = OpLabel"));
        let [alo, b3, b64, aligned, sh] = std::array::from_fn(|_| self.tmp());
        let addr = &acc.addr;
        self.emit(format!("{alo} = OpUConvert %uint {addr}"));
        let c3 = self.cu(3);
        self.emit(format!("{b3} = OpBitwiseAnd %uint {alo} {c3}"));
        self.emit(format!("{b64} = OpUConvert %ulong {b3}"));
        self.emit(format!("{aligned} = OpISub %ulong {addr} {b64}"));
        self.emit(format!("{sh} = OpShiftLeftLogical %uint {b3} {c3}"));
        let ptr = self.tmp();
        let host = self.host_addr(&aligned);
        self.emit(format!("{ptr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));
        let step = acc.step.clone();
        let c0 = self.cu(0);
        let p0 = self.buf_dword_ptr(&ptr, &host, step.as_deref(), &c0, true, false);
        let w0 = self.tmp();
        self.emit(format!("{w0} = OpLoad %uint {p0} Aligned 4"));
        let ext = if signed {
            "OpBitFieldSExtract"
        } else {
            "OpBitFieldUExtract"
        };
        let val = self.tmp();
        if nbytes == 1 {
            let c8 = self.cu(8);
            self.emit(format!("{val} = {ext} %uint {w0} {sh} {c8}"));
        } else {
            let [cross, idx1, w1, lo_part, hi_byte, hi_sh, crossed, raw] =
                std::array::from_fn(|_| self.tmp());
            self.emit(format!("{cross} = OpIEqual %bool {b3} {c3}"));
            let c1 = self.cu(1);
            self.emit(format!("{idx1} = OpSelect %uint {cross} {c1} {c0}"));
            let p1 = self.buf_dword_ptr(&ptr, &host, step.as_deref(), &idx1, false, true);
            self.emit(format!("{w1} = OpLoad %uint {p1} Aligned 4"));
            self.emit(format!("{lo_part} = OpShiftRightLogical %uint {w0} {sh}"));
            let c8 = self.cu(8);
            self.emit(format!(
                "{hi_byte} = OpBitFieldUExtract %uint {w1} {c0} {c8}"
            ));
            self.emit(format!("{hi_sh} = OpShiftLeftLogical %uint {hi_byte} {c8}"));
            self.emit(format!("{crossed} = OpBitwiseOr %uint {lo_part} {hi_sh}"));
            self.emit(format!(
                "{raw} = OpSelect %uint {cross} {crossed} {lo_part}"
            ));
            let c16 = self.cu(16);
            self.emit(format!("{val} = {ext} %uint {raw} {c0} {c16}"));
        }
        self.emit(format!("OpBranch {lbl_end}"));
        self.emit(format!("{lbl_end} = OpLabel"));
        let res = self.tmp();
        self.emit(format!("{res} = OpPhi %uint {val} {lbl_do} {c0} {pre}"));
        self.dst(&a[0], &res)
    }

    /// `buffer_store_dword[xN]` (the raw half of `buffer_store`).
    pub(super) fn buffer_store_raw(
        &mut self,
        op: &str,
        a: &[Operand],
        mods: &[String],
    ) -> Result<(), Unsupported> {
        if mods.iter().any(|m| m == "lds" || m == "tfe" || m == "d16") {
            return Err(Unsupported(format!("{op} form")));
        }
        let Some(vd) = a[0].reg() else {
            return Err(Unsupported(format!("{op} data")));
        };
        let mut acc = self.buffer_address(a, mods, None)?;
        let n: u32 = if op.ends_with("dword") {
            1
        } else {
            op.rsplit('x')
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| Unsupported(op.into()))?
        };
        let words: Vec<String> = (0..n).map(|i| self.load_reg(File::Vgpr, vd + i)).collect();
        let step = acc.step.clone();
        if acc.per_dword() && n > 1 {
            let ptr = self.tmp();
            let host = self.host_addr_w(&acc.addr);
            self.emit(format!("{ptr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));
            for (i, w) in words.iter().enumerate() {
                let cond = self.tmp();
                let (lbl_do, lbl_end) =
                    (format!("{}_do", self.tmp()), format!("{}_end", self.tmp()));
                let act = self.active_b();
                let part = if i == 0 {
                    acc.in_b.clone()
                } else {
                    self.check_end(&mut acc, 4 * i as u64 + 4)
                };
                self.emit(format!("{cond} = OpLogicalAnd %bool {act} {part}"));
                self.emit(format!("OpSelectionMerge {lbl_end} None"));
                self.emit(format!("OpBranchConditional {cond} {lbl_do} {lbl_end}"));
                self.emit(format!("{lbl_do} = OpLabel"));
                let ci = self.cu(i as u32);
                let p = self.buf_dword_ptr(&ptr, &host, step.as_deref(), &ci, i == 0, false);
                self.emit(format!("OpStore {p} {w} Aligned 4"));
                self.emit(format!("OpBranch {lbl_end}"));
                self.emit(format!("{lbl_end} = OpLabel"));
            }
            return Ok(());
        }
        let act = self.tmp();
        let ab = self.active_b();
        self.emit(format!("{act} = OpLogicalAnd %bool {ab} {}", acc.in_b));
        let (lbl_do, lbl_end) = (format!("{}_do", self.tmp()), format!("{}_end", self.tmp()));
        self.emit(format!("OpSelectionMerge {lbl_end} None"));
        self.emit(format!("OpBranchConditional {act} {lbl_do} {lbl_end}"));
        self.emit(format!("{lbl_do} = OpLabel"));
        let ptr = self.tmp();
        let host = self.host_addr_w(&acc.addr);
        self.emit(format!("{ptr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));
        for (i, w) in words.iter().enumerate() {
            let ci = self.cu(i as u32);
            let p = self.buf_dword_ptr(&ptr, &host, step.as_deref(), &ci, i == 0, false);
            self.emit(format!("OpStore {p} {w} Aligned 4"));
        }
        self.emit(format!("OpBranch {lbl_end}"));
        self.emit(format!("{lbl_end} = OpLabel"));
        Ok(())
    }
}
