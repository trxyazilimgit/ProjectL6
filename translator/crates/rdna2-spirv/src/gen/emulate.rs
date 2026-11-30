//! The wave64 emulation for compute and mesh shaders (`--wave64-emulate`, Python's `Gen.emulate`): a port of the
//! `x_*` machinery of `tools/rdna2spirv.py`.
//!
//! The 64 lanes of a wave exchange data through a workgroup buffer, `%x_buf`. The shader runs in rounds: in a
//! round every wave that isn't done or waiting at `s_barrier` runs one segment of its program, then the whole
//! workgroup meets at one `OpControlBarrier` in uniform control flow. A cross-lane operation ends a segment after
//! its lane has written its share (`x_split`), and the code after it runs in the next round, when every lane of
//! the wave has. In the structured form (`emulate_inline`, `wave64_emulate_opt.plan_structured_emulation`) the
//! barrier runs in place instead. Buffer layout, L = x_lanes:
//!
//! * `[0, 2L)`: per-lane data, double-buffered by round parity (written in round r, read in r + 1);
//! * `[2L, 2L + 6W)`: two mask words per wave, ORed atomically, 3 slots by round mod 3 (W = waves);
//! * `[2L + 6W, +6)`: per round slot: lanes not done, lanes neither done nor waiting at `s_barrier`;
//! * the last word: a sink for the stores of lanes that have nothing to reset.

use super::{Gen, Unsupported};
use crate::ir::{Kind, Operand};
use indexmap::IndexMap;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// `x_dirty` bits: memory kinds accessed since the last round (`("mem", "r")`, ...).
pub const MEM_R: u8 = 1;
/// `("mem", "w")`.
pub const MEM_W: u8 = 2;
/// `("lds", "r")`.
pub const LDS_R: u8 = 4;
/// `("lds", "w")`.
pub const LDS_W: u8 = 8;

/// The emulation state of one translation (Python's `x_*` fields of `Gen`).
#[derive(Debug, Default)]
pub struct XState {
    /// `emulate`: the program runs emulated.
    pub on: bool,
    /// `emulate_inline`: the current block emits barriers in place (no `x_split`).
    pub inline: bool,
    /// `x_lanes`: workgroup invocations rounded up to whole waves.
    pub lanes: u32,
    /// `x_seg`: number of the next continuation segment.
    pub seg: u32,
    /// `x_marks`: (index into the body, segment) where a segment of the current block ends.
    pub marks: Vec<(usize, u32)>,
    /// Blocks folded into another (`g.blocks[n] is None`).
    pub absent: BTreeSet<usize>,
    /// `x_segs`: continuation segment -> its lines.
    pub segs: BTreeMap<u32, Vec<String>>,
    /// `x_spills`: (Function variable, pointer type) carrying a value across a round.
    pub spills: Vec<(String, String)>,
    /// `x_ptr_types`: value type -> Function pointer type declared for spills.
    pub ptr_types: IndexMap<String, String>,
    /// `x_dirty`: memory accessed since the last round (`MEM_R` ...).
    pub dirty: u8,
    /// `x_tok`: register -> the SSA id last stored to it in this block.
    pub tok: HashMap<String, String>,
    /// `x_gen`: bumped at every label.
    pub gen: u64,
    /// `x_mcache`: wave_mask key -> (lo, hi) already exchanged in this block.
    pub mcache: HashMap<String, (String, String)>,
    /// `scc_live`: instructions (block, index) whose SCC write is live-out; `None` = all.
    pub scc_live: Option<BTreeSet<(usize, usize)>>,
    /// Not `cur_scc_live`: the current instruction's SCC result is dead (no vote needed).
    pub cur_scc_dead: bool,
    /// `uses_perm`: `%x_perm` is used.
    pub uses_perm: bool,
    /// `x_round_fns`: inline pre-barrier helper functions by kind, in creation order.
    pub round_fns: IndexMap<&'static str, Vec<String>>,
    /// `x_round_fn_types`: arity -> OpTypeFunction id.
    pub round_fn_types: BTreeMap<usize, String>,
    /// `mini_segs`: mini-scheduler index -> its continuation segments.
    pub mini_segs: BTreeMap<usize, Vec<u32>>,
    /// `tail_segs`: continuation segments of the tail scheduler.
    pub tail_segs: Vec<u32>,
    /// The structured plan has mini schedulers (`emulate_plan.get("mini_blocks")`).
    pub has_mini: bool,
    /// A structured plan exists (`emulate_plan is not None`).
    pub planned: bool,
    /// The structured plan (`emulate_plan`).
    pub plan: PlanBox,
    /// Beyond Python: `ds_read*` positions (block, index) whose per-dword LDS byte addresses are kept in `lds_keys`
    /// for a later `v_readfirstlane_b32` of `uni_rfl` (`emulate::uniform_lds_reads`).
    pub uni_reads: BTreeSet<(usize, usize)>,
    /// The `v_readfirstlane_b32` positions that also give their source VGPR the first lane's value where the lane
    /// read the same LDS address.
    pub uni_rfl: BTreeSet<(usize, usize)>,
    /// VGPR -> the LDS byte address its `uni_reads` value came from (this lane's).
    pub lds_keys: HashMap<u32, String>,
    /// The current instruction's (block, index).
    pub pos: (usize, usize),
    /// PL6 (Y2, RC_X_UNIFORM_RFL): `v_readfirstlane_b32` positions whose source is one value in every lane (the
    /// lane's own value, no round), and ones that read a mesh shader's thread index with every lane on (the
    /// lane's own value less its lane number).
    pub rfl_uni: BTreeSet<(usize, usize)>,
    /// The thread-index reads of `rfl_uni`'s analysis.
    pub rfl_tid: BTreeSet<(usize, usize)>,
}

/// `emulate_plan`, kept for assemble.
#[derive(Default)]
pub struct PlanBox(pub Option<crate::w64_emulate_opt::Plan>);

impl std::fmt::Debug for PlanBox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() { "Some(plan)" } else { "None" })
    }
}

/// What `x_round`'s `read(lane)` loads from (Python's closure).
#[derive(Clone, Debug)]
pub enum XRead {
    /// Inline, data only: `data_base` from the helper.
    InlineData(String),
    /// Inline, data and bits: the round's `it`.
    InlineBoth(String),
    /// Round loop: the previous round `prev`.
    Rounds(String),
}

impl Gen {
    /// `(waves, mask, sched, sink)` word offsets of `%x_buf` (`x_sizes`).
    pub fn x_sizes(&self) -> (u32, u32, u32, u32) {
        let w = self.x.lanes / 64;
        let mask = 2 * self.x.lanes;
        let sched = mask + 6 * w;
        (w, mask, sched, sched + 6)
    }

    /// Workgroup bytes of `%x_buf` (`x_buf_bytes`): the wave64 exchange (emulate) or the barrier-round counts.
    pub fn x_buf_bytes(&self) -> u32 {
        if self.x.on {
            4 * (self.x_sizes().3 + 1)
        } else if self.bar_rounds && !self.bar_counts_in_lds(None) {
            12
        } else {
            0
        }
    }

    /// End the current segment here: the rest of the block runs as a new segment in the next round (`x_split`).
    pub fn x_split(&mut self) {
        let seg = self.x.seg;
        self.x.seg += 1;
        let c = self.cu(seg);
        self.emit(format!("OpStore %pc {c}"));
        self.x.marks.push((self.body.len(), seg));
        self.desc_cache.clear();
        self.sgpr_imm.clear();
        self.active_ssa = None;
        self.block_label = format!("%blk{seg}");
        self.x.dirty = 0;
    }

    /// Forgets what the current block knew (the resets around a folded region, `emit_folded_region`).
    pub fn x_forget(&mut self) {
        self.desc_cache.clear();
        self.active_ssa = None;
        self.sgpr_imm.clear();
        self.x.tok.clear();
        self.x.mcache.clear();
    }

    fn x_word(&mut self, idx: &str) -> String {
        let (p, v) = (self.tmp(), self.tmp());
        self.emit(format!("{p} = OpAccessChain %_ptr_WG_uint_x %x_buf {idx}"));
        self.emit(format!("{v} = OpLoad %uint {p}"));
        v
    }

    /// Index of the wave's first mask word in the slot of round `it` (`x_mask_slot`).
    fn x_mask_slot(&mut self, it: &str) -> String {
        let [s, a, b, c] = std::array::from_fn(|_| self.tmp());
        let (w, mask, _, _) = self.x_sizes();
        let c3 = self.cu(3);
        self.emit(format!("{s} = OpUMod %uint {it} {c3}"));
        let cw = self.cu(w);
        self.emit(format!("{a} = OpIMul %uint {s} {cw}"));
        self.emit(format!("{b} = OpIAdd %uint {a} %x_wave"));
        let c2 = self.cu(2);
        self.emit(format!("{c} = OpIMul %uint {b} {c2}"));
        let r = self.tmp();
        let cm = self.cu(mask);
        self.emit(format!("{r} = OpIAdd %uint {c} {cm}"));
        r
    }

    fn x_barrier_line(&mut self) -> String {
        let (c2a, c2b, sem) = (self.cu(2), self.cu(2), self.cu(0x948));
        format!("OpControlBarrier {c2a} {c2b} {sem}")
    }

    /// Order pending memory/LDS accesses across both halves of an emulated wave64 (`x_order_barrier`).
    pub fn x_order_barrier(&mut self) {
        if self.x.inline {
            let l = self.x_barrier_line();
            self.emit(l);
            self.x.dirty = 0;
        } else {
            self.x_split();
        }
    }

    /// The barrier-free helper function of an inline x_round's pre-barrier step, built once (`_ensure_x_pre_fn`).
    fn ensure_x_pre_fn(&mut self, kind: &'static str) -> String {
        let fn_name = format!("%x_pre_{kind}_fn");
        if self.x.round_fns.contains_key(kind) {
            return fn_name;
        }
        let (w, mask, sched, sink) = self.x_sizes();
        let tail: &[&str] = match kind {
            "vote" | "data" => &["val"],
            "mask" => &["b0", "b1"],
            _ => &["val", "b0", "b1"],
        };
        let mut p_names: Vec<&str> = if w == 1 {
            vec!["it", "li"]
        } else {
            vec!["it", "li", "lane", "wave"]
        };
        p_names.extend_from_slice(tail);
        let arity = p_names.len();
        let fn_type = self
            .x
            .round_fn_types
            .entry(arity)
            .or_insert_with(|| format!("%fn_x_pre{arity}"))
            .clone();
        let param = |k: &str| format!("%xp_{kind}_{k}");
        let (p_it, p_li) = (param("it"), param("li"));
        let saved = std::mem::take(&mut self.body);
        let (n1, sn) = (self.tmp(), self.tmp());
        let c1 = self.cu(1);
        self.emit(format!("{n1} = OpIAdd %uint {p_it} {c1}"));
        let c3 = self.cu(3);
        self.emit(format!("{sn} = OpUMod %uint {n1} {c3}"));
        if w == 1 {
            let [m2, m3, m4, ml, m5, m6, mp5, mp6] = std::array::from_fn(|_| self.tmp());
            let c2 = self.cu(2);
            self.emit(format!("{m2} = OpIMul %uint {sn} {c2}"));
            let cm = self.cu(mask);
            self.emit(format!("{m3} = OpIAdd %uint {m2} {cm}"));
            let c1 = self.cu(1);
            self.emit(format!("{m4} = OpIAdd %uint {m3} {c1}"));
            let c0 = self.cu(0);
            self.emit(format!("{ml} = OpIEqual %bool {p_li} {c0}"));
            let cs = self.cu(sink);
            self.emit(format!("{m5} = OpSelect %uint {ml} {m3} {cs}"));
            self.emit(format!("{m6} = OpSelect %uint {ml} {m4} {cs}"));
            self.emit(format!("{mp5} = OpAccessChain %_ptr_WG_uint_x %x_buf {m5}"));
            self.emit(format!("OpStore {mp5} {c0}"));
            self.emit(format!("{mp6} = OpAccessChain %_ptr_WG_uint_x %x_buf {m6}"));
            self.emit(format!("OpStore {mp6} {c0}"));
        } else {
            let (p_lane, p_wave) = (param("lane"), param("wave"));
            let [m0, m1, m2, m3, m4, ml, m5, m6, mp5, mp6] = std::array::from_fn(|_| self.tmp());
            let cw = self.cu(w);
            self.emit(format!("{m0} = OpIMul %uint {sn} {cw}"));
            self.emit(format!("{m1} = OpIAdd %uint {m0} {p_wave}"));
            let c2 = self.cu(2);
            self.emit(format!("{m2} = OpIMul %uint {m1} {c2}"));
            let cm = self.cu(mask);
            self.emit(format!("{m3} = OpIAdd %uint {m2} {cm}"));
            let c1 = self.cu(1);
            self.emit(format!("{m4} = OpIAdd %uint {m3} {c1}"));
            let c0 = self.cu(0);
            self.emit(format!("{ml} = OpIEqual %bool {p_lane} {c0}"));
            let cs = self.cu(sink);
            self.emit(format!("{m5} = OpSelect %uint {ml} {m3} {cs}"));
            self.emit(format!("{m6} = OpSelect %uint {ml} {m4} {cs}"));
            self.emit(format!("{mp5} = OpAccessChain %_ptr_WG_uint_x %x_buf {m5}"));
            self.emit(format!("OpStore {mp5} {c0}"));
            self.emit(format!("{mp6} = OpAccessChain %_ptr_WG_uint_x %x_buf {m6}"));
            self.emit(format!("OpStore {mp6} {c0}"));
            let [q0, q1, q2, ql, q3, q4, qp3, qp4] = std::array::from_fn(|_| self.tmp());
            self.emit(format!("{q0} = OpIMul %uint {sn} {c2}"));
            let csch = self.cu(sched);
            self.emit(format!("{q1} = OpIAdd %uint {q0} {csch}"));
            self.emit(format!("{q2} = OpIAdd %uint {q1} {c1}"));
            self.emit(format!("{ql} = OpIEqual %bool {p_li} {c0}"));
            self.emit(format!("{q3} = OpSelect %uint {ql} {q1} {cs}"));
            self.emit(format!("{q4} = OpSelect %uint {ql} {q2} {cs}"));
            self.emit(format!("{qp3} = OpAccessChain %_ptr_WG_uint_x %x_buf {q3}"));
            self.emit(format!("OpStore {qp3} {c0}"));
            self.emit(format!("{qp4} = OpAccessChain %_ptr_WG_uint_x %x_buf {q4}"));
            self.emit(format!("OpStore {qp4} {c0}"));
        }
        let mut ret_id = String::new();
        if kind == "data" || kind == "both" {
            let [par, data_base, i, p] = std::array::from_fn(|_| self.tmp());
            let c1 = self.cu(1);
            self.emit(format!("{par} = OpBitwiseAnd %uint {p_it} {c1}"));
            let cl = self.cu(self.x.lanes);
            self.emit(format!("{data_base} = OpIMul %uint {par} {cl}"));
            self.emit(format!("{i} = OpIAdd %uint {data_base} {p_li}"));
            self.emit(format!("{p} = OpAccessChain %_ptr_WG_uint_x %x_buf {i}"));
            let val = param("val");
            self.emit(format!("OpStore {p} {val}"));
            ret_id = data_base;
        }
        if kind != "data" {
            let rm;
            if w == 1 {
                let [s, c, r] = std::array::from_fn(|_| self.tmp());
                let c3 = self.cu(3);
                self.emit(format!("{s} = OpUMod %uint {p_it} {c3}"));
                let c2 = self.cu(2);
                self.emit(format!("{c} = OpIMul %uint {s} {c2}"));
                let cm = self.cu(mask);
                self.emit(format!("{r} = OpIAdd %uint {c} {cm}"));
                rm = r;
            } else {
                let [s, a, b, c, r] = std::array::from_fn(|_| self.tmp());
                let c3 = self.cu(3);
                self.emit(format!("{s} = OpUMod %uint {p_it} {c3}"));
                let cw = self.cu(w);
                self.emit(format!("{a} = OpIMul %uint {s} {cw}"));
                let pw = param("wave");
                self.emit(format!("{b} = OpIAdd %uint {a} {pw}"));
                let c2 = self.cu(2);
                self.emit(format!("{c} = OpIMul %uint {b} {c2}"));
                let cm = self.cu(mask);
                self.emit(format!("{r} = OpIAdd %uint {c} {cm}"));
                rm = r;
            }
            let (p0, old0) = (self.tmp(), self.tmp());
            self.emit(format!("{p0} = OpAccessChain %_ptr_WG_uint_x %x_buf {rm}"));
            let (c2, c0) = (self.cu(2), self.cu(0));
            let v0 = param(if kind == "mask" || kind == "both" {
                "b0"
            } else {
                "val"
            });
            self.emit(format!("{old0} = OpAtomicOr %uint {p0} {c2} {c0} {v0}"));
            if kind == "mask" || kind == "both" {
                let [rm1, p1, old1] = std::array::from_fn(|_| self.tmp());
                let c1 = self.cu(1);
                self.emit(format!("{rm1} = OpIAdd %uint {rm} {c1}"));
                self.emit(format!("{p1} = OpAccessChain %_ptr_WG_uint_x %x_buf {rm1}"));
                let (c2, c0) = (self.cu(2), self.cu(0));
                let b1 = param("b1");
                self.emit(format!("{old1} = OpAtomicOr %uint {p1} {c2} {c0} {b1}"));
            }
            ret_id = rm;
        }
        let lines = std::mem::replace(&mut self.body, saved);
        let mut f = vec![format!("{fn_name} = OpFunction %uint None {fn_type}")];
        f.extend(
            p_names
                .iter()
                .map(|k| format!("{} = OpFunctionParameter %uint", param(k))),
        );
        f.push(format!("{fn_name}_entry = OpLabel"));
        f.extend(lines);
        f.push(format!("         OpReturnValue {ret_id}"));
        f.push("OpFunctionEnd".into());
        self.x.round_fns.insert(kind, f);
        fn_name
    }

    /// The inline helper's call (`x_round`, emulate_inline): its result id.
    fn x_inline_call(&mut self, kind: &'static str, it: &str, tail: &str) -> String {
        let w = self.x_sizes().0;
        let f = self.ensure_x_pre_fn(kind);
        let args = if w == 1 {
            format!("{it} %x_li {tail}")
        } else {
            format!("{it} %x_li %x_lane %x_wave {tail}")
        };
        let r = self.tmp();
        self.emit(format!("{r} = OpFunctionCall %uint {f} {args}"));
        r
    }

    /// One exchange (`x_round`): this lane's uint `data` goes to its slot, `bits` (lo, hi; `None` = nothing) are
    /// ORed into the wave's two mask words. Returns how to read a lane's `data` and the OR over all 64 lanes.
    pub fn x_round(
        &mut self,
        data: Option<&str>,
        bits: Option<(Option<&str>, Option<&str>)>,
    ) -> (XRead, Option<(String, Option<String>)>) {
        if self.x.inline {
            let w = self.x_sizes().0;
            let (it, n1) = (self.tmp(), self.tmp());
            self.emit(format!("{it} = OpLoad %uint %x_it"));
            let barrier = |g: &mut Gen| {
                let l = g.x_barrier_line();
                g.emit(l);
                let c1 = g.cu(1);
                g.emit(format!("{n1} = OpIAdd %uint {it} {c1}"));
                g.emit(format!("OpStore %x_it {n1}"));
                g.x.dirty = 0;
            };
            match (data, bits) {
                (Some(d), None) => {
                    let base = self.x_inline_call("data", &it, d);
                    barrier(self);
                    return (XRead::InlineData(base), None);
                }
                (None, Some((Some(b0), None))) => {
                    let rm = self.x_inline_call("vote", &it, b0);
                    barrier(self);
                    let lo = self.x_word(&rm);
                    return (XRead::InlineData(String::new()), Some((lo, None)));
                }
                (None, Some((b0, b1))) => {
                    let b0 = b0.map_or_else(|| self.cu(0), str::to_string);
                    let b1 = b1.map_or_else(|| self.cu(0), str::to_string);
                    let tail = format!("{b0} {b1}");
                    let w = self.x_sizes().0;
                    let f = self.ensure_x_pre_fn("mask");
                    let args = if w == 1 {
                        format!("{it} %x_li {tail}")
                    } else {
                        format!("{it} %x_li %x_lane %x_wave {tail}")
                    };
                    let (rm, hi_i) = (self.tmp(), self.tmp());
                    self.emit(format!("{rm} = OpFunctionCall %uint {f} {args}"));
                    barrier(self);
                    let c1 = self.cu(1);
                    self.emit(format!("{hi_i} = OpIAdd %uint {rm} {c1}"));
                    let lo = self.x_word(&rm);
                    let hi = self.x_word(&hi_i);
                    return (XRead::InlineData(String::new()), Some((lo, Some(hi))));
                }
                (Some(d), Some((b0, b1))) => {
                    let b0 = b0.map_or_else(|| self.cu(0), str::to_string);
                    let b1 = b1.map_or_else(|| self.cu(0), str::to_string);
                    let tail = format!("{d} {b0} {b1}");
                    let f = self.ensure_x_pre_fn("both");
                    let args = if w == 1 {
                        format!("{it} %x_li {tail}")
                    } else {
                        format!("{it} %x_li %x_lane %x_wave {tail}")
                    };
                    let (rm, hi_i) = (self.tmp(), self.tmp());
                    self.emit(format!("{rm} = OpFunctionCall %uint {f} {args}"));
                    barrier(self);
                    let c1 = self.cu(1);
                    self.emit(format!("{hi_i} = OpIAdd %uint {rm} {c1}"));
                    let lo = self.x_word(&rm);
                    let hi = self.x_word(&hi_i);
                    return (XRead::InlineBoth(it), Some((lo, Some(hi))));
                }
                (None, None) => unreachable!("x_round without data or bits"),
            }
        }
        let it = self.tmp();
        self.emit(format!("{it} = OpLoad %uint %x_it"));
        if let Some(d) = data {
            let [par, base, i, p] = std::array::from_fn(|_| self.tmp());
            let c1 = self.cu(1);
            self.emit(format!("{par} = OpBitwiseAnd %uint {it} {c1}"));
            let cl = self.cu(self.x.lanes);
            self.emit(format!("{base} = OpIMul %uint {par} {cl}"));
            self.emit(format!("{i} = OpIAdd %uint {base} %x_li"));
            self.emit(format!("{p} = OpAccessChain %_ptr_WG_uint_x %x_buf {i}"));
            self.emit(format!("OpStore {p} {d}"));
        }
        if let Some((b0, b1)) = bits {
            let m = self.x_mask_slot(&it);
            for (k, b) in [b0, b1].into_iter().enumerate() {
                let Some(b) = b else { continue };
                let [i, p, old] = std::array::from_fn(|_| self.tmp());
                let ck = self.cu(k as u32);
                self.emit(format!("{i} = OpIAdd %uint {m} {ck}"));
                self.emit(format!("{p} = OpAccessChain %_ptr_WG_uint_x %x_buf {i}"));
                let (c2, c0) = (self.cu(2), self.cu(0));
                self.emit(format!("{old} = OpAtomicOr %uint {p} {c2} {c0} {b}"));
            }
        }
        self.x_split();
        let (now, prev) = (self.tmp(), self.tmp());
        self.emit(format!("{now} = OpLoad %uint %x_it"));
        let c1 = self.cu(1);
        self.emit(format!("{prev} = OpISub %uint {now} {c1}"));
        let mut res = None;
        if bits.is_some() {
            let m = self.x_mask_slot(&prev);
            let hi_i = self.tmp();
            let c1 = self.cu(1);
            self.emit(format!("{hi_i} = OpIAdd %uint {m} {c1}"));
            let lo = self.x_word(&m);
            let hi = self.x_word(&hi_i);
            res = Some((lo, Some(hi)));
        }
        (XRead::Rounds(prev), res)
    }

    /// `read(lane)` of an `x_round`: `data` of a lane (0-63) of this wave.
    pub fn x_read(&mut self, rd: &XRead, lane: &str) -> String {
        let w = self.x_sizes().0;
        match rd {
            XRead::InlineData(base) => {
                if w == 1 {
                    let j = self.tmp();
                    self.emit(format!("{j} = OpIAdd %uint {base} {lane}"));
                    return self.x_word(&j);
                }
                let (i, j) = (self.tmp(), self.tmp());
                self.emit(format!("{i} = OpIAdd %uint {base} %x_wbase"));
                self.emit(format!("{j} = OpIAdd %uint {i} {lane}"));
                self.x_word(&j)
            }
            XRead::InlineBoth(it) => {
                let (par2, base) = (self.tmp(), self.tmp());
                let c1 = self.cu(1);
                self.emit(format!("{par2} = OpBitwiseAnd %uint {it} {c1}"));
                let cl = self.cu(self.x.lanes);
                self.emit(format!("{base} = OpIMul %uint {par2} {cl}"));
                if w == 1 {
                    let j = self.tmp();
                    self.emit(format!("{j} = OpIAdd %uint {base} {lane}"));
                    return self.x_word(&j);
                }
                let (i, j) = (self.tmp(), self.tmp());
                self.emit(format!("{i} = OpIAdd %uint {base} %x_wbase"));
                self.emit(format!("{j} = OpIAdd %uint {i} {lane}"));
                self.x_word(&j)
            }
            XRead::Rounds(prev) => {
                let [par, base, i] = std::array::from_fn(|_| self.tmp());
                let c1 = self.cu(1);
                self.emit(format!("{par} = OpBitwiseAnd %uint {prev} {c1}"));
                let cl = self.cu(self.x.lanes);
                self.emit(format!("{base} = OpIMul %uint {par} {cl}"));
                self.emit(format!("{i} = OpIAdd %uint {base} %x_wbase"));
                let j = self.tmp();
                self.emit(format!("{j} = OpIAdd %uint {i} {lane}"));
                self.x_word(&j)
            }
        }
    }

    /// Two halves of an emulated wave can be in different subgroups: an access conflicting with an earlier one of
    /// the same segment waits for the next round (`x_memory_order`).
    pub fn x_memory_order(&mut self, op: &str) {
        if matches!(op, "ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32") {
            return;
        }
        let lds = op.starts_with("ds_");
        if !lds
            && ![
                "buffer_",
                "tbuffer_",
                "global_",
                "flat_",
                "image_load",
                "image_store",
                "image_atomic",
                "s_load_",
                "s_buffer_load_",
            ]
            .iter()
            .any(|p| op.starts_with(p))
        {
            return;
        }
        let (r_bit, w_bit) = if lds { (LDS_R, LDS_W) } else { (MEM_R, MEM_W) };
        let store = op.contains("store") || op.starts_with("ds_write");
        let reads = !store;
        let writes = store || op.contains("atomic") || (lds && !op.starts_with("ds_read"));
        if self.x.dirty & w_bit != 0 || (writes && self.x.dirty & r_bit != 0) {
            self.x_order_barrier();
        }
        if reads {
            self.x.dirty |= r_bit;
        }
        if writes {
            self.x.dirty |= w_bit;
        }
    }

    /// This lane's bool as its bit of a 64-lane mask: (lanes 0-31 word, lanes 32-63 word) (`lane_bits`).
    pub fn lane_bits(&mut self, b: &str) -> Result<(String, String), Unsupported> {
        let lane = self.wave_lane()?;
        let [low, sh, bit, v, lo_in, hi_in] = std::array::from_fn(|_| self.tmp());
        let c32 = self.cu(32);
        self.emit(format!("{low} = OpULessThan %bool {lane} {c32}"));
        let c31 = self.cu(31);
        self.emit(format!("{sh} = OpBitwiseAnd %uint {lane} {c31}"));
        let c1 = self.cu(1);
        self.emit(format!("{bit} = OpShiftLeftLogical %uint {c1} {sh}"));
        let c0 = self.cu(0);
        self.emit(format!("{v} = OpSelect %uint {b} {bit} {c0}"));
        self.emit(format!("{lo_in} = OpSelect %uint {low} {v} {c0}"));
        self.emit(format!("{hi_in} = OpSelect %uint {low} {c0} {v}"));
        Ok((lo_in, hi_in))
    }

    /// `r` = `v` of lane `src` of this wave (`g_shuffle`): a subgroup shuffle, or the exchange when emulated.
    pub fn g_shuffle(&mut self, r: &str, v: &str, src: &str) {
        if !self.x.on {
            let s = self.wave_source_lane(src);
            self.emit(format!("{r} = OpGroupNonUniformShuffle %uint %c3 {v} {s}"));
            return;
        }
        let (rd, _) = self.x_round(Some(v), None);
        let got = self.x_read(&rd, src);
        self.emit(format!("{r} = OpCopyObject %uint {got}"));
    }

    /// The emulated `g_vote`: an exchange of one bit per lane.
    pub(super) fn x_vote(&mut self, r: &str, kind: &str, b: &str) {
        let mut b = b.to_string();
        if kind == "All" {
            let nb = self.tmp();
            self.emit(format!("{nb} = OpLogicalNot %bool {b}"));
            b = nb;
        }
        let bit = self.tmp();
        let (c1, c0) = (self.cu(1), self.cu(0));
        self.emit(format!("{bit} = OpSelect %uint {b} {c1} {c0}"));
        let (_, res) = self.x_round(None, Some((Some(&bit), None)));
        let lo = res.expect("x_round bits").0;
        let k = if kind == "All" {
            "OpIEqual"
        } else {
            "OpINotEqual"
        };
        let c0 = self.cu(0);
        self.emit(format!("{r} = {k} %bool {lo} {c0}"));
    }

    /// The `x_mcache` key of a mask operand (`wave_mask`), when the value can be told apart.
    pub(super) fn x_mask_key(&self, a: &Operand) -> Option<String> {
        let g = self.x.gen;
        match &a.kind {
            Kind::Special(t) if t.starts_with("exec") => Some(format!(
                "exec {g} {}",
                self.x.tok.get("%active").map_or("start", String::as_str)
            )),
            Kind::Sgpr { r, n } => {
                let toks: Vec<String> = (0..*n)
                    .map(|i| {
                        self.x
                            .tok
                            .get(&format!("s{}", r + i))
                            .cloned()
                            .unwrap_or_else(|| format!("start{}", r + i))
                    })
                    .collect();
                Some(format!("s {g} {}", toks.join(",")))
            }
            // VCC as data (`cur_vcc_data`) has its bits in both words.
            Kind::Special(t) if matches!(t.as_str(), "vcc" | "vcc_lo" | "vcc_hi") && self.cur_vcc_data => Some(format!(
                "vd {g} {t} {} {}",
                self.x.tok.get("%vcc").map_or("startvcc", String::as_str),
                self.x.tok.get("%vcc_hi").map_or("startvcc_hi", String::as_str)
            )),
            Kind::Special(t) if matches!(t.as_str(), "vcc" | "vcc_lo" | "vcc_hi") => Some(format!(
                "v {g} {}",
                self.x.tok.get("%vcc").map_or("startvcc", String::as_str)
            )),
            _ => None,
        }
    }
}
