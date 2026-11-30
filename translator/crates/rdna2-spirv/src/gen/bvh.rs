//! Port of `Gen.image_bvh` (image_bvh_intersect_ray / image_bvh64_intersect_ray emulated over buffer reads) and the
//! round-toward-zero f32 helpers it uses (`f32_sub_rtz`, `f32_mul_rtz` and their private steps).

use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand};

/// PL6 (Y2) RC_BVH_LEAN=1 (`Gen::bvh_lean_boxes`).
fn bvh_lean() -> bool {
    pl6_env::var_os("RC_BVH_LEAN").is_some_and(|v| v == "1")
}

/// The words of a box node's 4 x 6 bounds, child by child (min x, y, z, max x, y, z): BOX16 (word, half) from
/// words 4..15, BOX32 (word, 0) from words 4..27. The default path reads m16[c] = half (c % 2) of word 4 + 3i + c / 2
/// and m32[c] = word 4 + 6i + c, the same words.
fn lean_bound_words(half: bool) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for i in 0..4u32 {
        for c in 0..6u32 {
            out.push(if half { (4 + 3 * i + c / 2, c % 2) } else { (4 + 6 * i + c, 0) });
        }
    }
    out
}

impl Gen {
    fn bvh_fop(&mut self, o: &str, x: &str, y: &str) -> String {
        let r = self.tmp();
        self.emit(format!("{r} = {o} %float {x} {y}"));
        r
    }

    fn bvh_fext(&mut self, name: &str, xs: &[&str]) -> String {
        let r = self.tmp();
        self.emit(format!("{r} = OpExtInst %float %glsl {name} {}", xs.join(" ")));
        r
    }

    fn bvh_bop(&mut self, o: &str, x: &str, y: &str) -> String {
        let r = self.tmp();
        self.emit(format!("{r} = {o} %bool {x} {y}"));
        r
    }

    fn bvh_sel(&mut self, c: &str, x: &str, y: &str, ty: &str) -> String {
        let r = self.tmp();
        self.emit(format!("{r} = OpSelect {ty} {c} {x} {y}"));
        r
    }

    /// `_f32_step_toward_zero`.
    fn rtz_step_toward_zero(&mut self, r: &str, step: &str) -> String {
        let [rb, nb, sb, out] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{rb} = OpBitcast %uint {r}"));
        let c1 = self.cu(1);
        self.emit(format!("{nb} = OpISub %uint {rb} {c1}"));
        self.emit(format!("{sb} = OpSelect %uint {step} {nb} {rb}"));
        self.emit(format!("{out} = OpBitcast %float {sb}"));
        out
    }

    /// `_f32_finite`.
    fn rtz_finite(&mut self, x: &str) -> String {
        let [i, n, o, f] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{i} = OpIsInf %bool {x}"));
        self.emit(format!("{n} = OpIsNan %bool {x}"));
        self.emit(format!("{o} = OpLogicalOr %bool {i} {n}"));
        self.emit(format!("{f} = OpLogicalNot %bool {o}"));
        f
    }

    /// `_f32_overflowed`.
    fn rtz_overflowed(&mut self, r: &str, x: &str, y: &str) -> String {
        let [ri, _fx, _fy, both, of] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{ri} = OpIsInf %bool {r}"));
        let fx = self.rtz_finite(x);
        let fy = self.rtz_finite(y);
        self.emit(format!("{both} = OpLogicalAnd %bool {fx} {fy}"));
        self.emit(format!("{of} = OpLogicalAnd %bool {ri} {both}"));
        of
    }

    /// `_f32_away`.
    fn rtz_away(&mut self, r: &str, e: &str) -> String {
        let [rp, rn, ep, en, a1, a2, away] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{rp} = OpFOrdGreaterThan %bool {r} %f0"));
        self.emit(format!("{rn} = OpFOrdLessThan %bool {r} %f0"));
        self.emit(format!("{ep} = OpFOrdGreaterThan %bool {e} %f0"));
        self.emit(format!("{en} = OpFOrdLessThan %bool {e} %f0"));
        self.emit(format!("{a1} = OpLogicalAnd %bool {rp} {en}"));
        self.emit(format!("{a2} = OpLogicalAnd %bool {rn} {ep}"));
        self.emit(format!("{away} = OpLogicalOr %bool {a1} {a2}"));
        away
    }

    /// x - y rounded toward zero (`f32_sub_rtz`).
    fn rtz_sub_f32(&mut self, x: &str, y: &str) -> String {
        let [r, bb, t1, t2, t3, e] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{r} = OpFSub %float {x} {y}"));
        self.emit(format!("{bb} = OpFSub %float {r} {x}"));
        self.emit(format!("{t1} = OpFSub %float {r} {bb}"));
        self.emit(format!("{t2} = OpFSub %float {x} {t1}"));
        self.emit(format!("{t3} = OpFAdd %float {y} {bb}"));
        self.emit(format!("{e} = OpFSub %float {t2} {t3}"));
        let step = self.tmp();
        let away = self.rtz_away(&r, &e);
        let over = self.rtz_overflowed(&r, x, y);
        self.emit(format!("{step} = OpLogicalOr %bool {away} {over}"));
        self.rtz_step_toward_zero(&r, &step)
    }

    /// x * y rounded toward zero (`f32_mul_rtz`).
    fn rtz_mul_f32(&mut self, x: &str, y: &str) -> String {
        let m = self.tmp();
        self.emit(format!("{m} = OpFMul %float {x} {y}"));
        let mant = |g: &mut Self, v: &str| {
            let [b, k, s, f, ex, nz, nm, ok] = std::array::from_fn(|_| g.tmp());
            g.emit(format!("{b} = OpBitcast %uint {v}"));
            let c = g.cu(0x007F_FFFF);
            g.emit(format!("{k} = OpBitwiseAnd %uint {b} {c}"));
            let c = g.cu(0x3F80_0000);
            g.emit(format!("{s} = OpBitwiseOr %uint {k} {c}"));
            g.emit(format!("{f} = OpBitcast %float {s}"));
            let (c23, c8) = (g.cu(23), g.cu(8));
            g.emit(format!("{ex} = OpBitFieldUExtract %uint {b} {c23} {c8}"));
            let c0 = g.cu(0);
            g.emit(format!("{nz} = OpINotEqual %bool {ex} {c0}"));
            let cff = g.cu(0xFF);
            g.emit(format!("{nm} = OpINotEqual %bool {ex} {cff}"));
            g.emit(format!("{ok} = OpLogicalAnd %bool {nz} {nm}"));
            (f, ok)
        };
        let split = |g: &mut Self, v: &str| {
            let [c, d, hi, lo] = std::array::from_fn(|_| g.tmp());
            let k = g.cu(0x4580_1000);
            let kf = g.tof(&k);
            g.emit(format!("{c} = OpFMul %float {kf} {v}"));
            g.emit(format!("{d} = OpFSub %float {c} {v}"));
            g.emit(format!("{hi} = OpFSub %float {c} {d}"));
            g.emit(format!("{lo} = OpFSub %float {v} {hi}"));
            (hi, lo)
        };
        let (xm, xok) = mant(self, x);
        let (ym, yok) = mant(self, y);
        let p = self.tmp();
        self.emit(format!("{p} = OpFMul %float {xm} {ym}"));
        let (xh, xl) = split(self, &xm);
        let (yh, yl) = split(self, &ym);
        let [hh, hl, lh, ll, e1, e2, e3, e] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{hh} = OpFMul %float {xh} {yh}"));
        self.emit(format!("{hl} = OpFMul %float {xh} {yl}"));
        self.emit(format!("{lh} = OpFMul %float {xl} {yh}"));
        self.emit(format!("{ll} = OpFMul %float {xl} {yl}"));
        self.emit(format!("{e1} = OpFSub %float {hh} {p}"));
        self.emit(format!("{e2} = OpFAdd %float {e1} {hl}"));
        self.emit(format!("{e3} = OpFAdd %float {e2} {lh}"));
        self.emit(format!("{e} = OpFAdd %float {e3} {ll}"));
        let [over, normals, mfin, valid, step] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{over} = OpFOrdLessThan %bool {e} %f0"));
        self.emit(format!("{normals} = OpLogicalAnd %bool {xok} {yok}"));
        let mf = self.rtz_finite(&m);
        self.emit(format!("{mfin} = OpLogicalAnd %bool {normals} {mf}"));
        self.emit(format!("{valid} = OpLogicalAnd %bool {mfin} {over}"));
        let of = self.rtz_overflowed(&m, x, y);
        self.emit(format!("{step} = OpLogicalOr %bool {valid} {of}"));
        self.rtz_step_toward_zero(&m, &step)
    }

    fn bvh_u64(&mut self, lo: &str, hi: &str) -> String {
        let [l, h, sh, r] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{l} = OpUConvert %ulong {lo}"));
        self.emit(format!("{h} = OpUConvert %ulong {hi}"));
        self.emit(format!("{sh} = OpShiftLeftLogical %ulong {h} %c64_32"));
        self.emit(format!("{r} = OpBitwiseOr %ulong {sh} {l}"));
        r
    }

    fn bvh_ldw(&mut self, ptr: &str, i: &str) -> String {
        let (pp, v) = (self.tmp(), self.tmp());
        self.emit(format!("{pp} = OpAccessChain %_ptr_PSB_uint {ptr} {i}"));
        self.emit(format!("{v} = OpLoad %uint {pp} Aligned 4"));
        v
    }

    fn bvh_ldw_c(&mut self, ptr: &str, i: u32) -> String {
        let (pp, v) = (self.tmp(), self.tmp());
        let c = self.cu(i);
        self.emit(format!("{pp} = OpAccessChain %_ptr_PSB_uint {ptr} {c}"));
        self.emit(format!("{v} = OpLoad %uint {pp} Aligned 4"));
        v
    }

    fn bvh_vx(&mut self, vec: &str, i: &str) -> String {
        let r = self.tmp();
        self.emit(format!("{r} = OpVectorExtractDynamic %float {vec} {i}"));
        r
    }

    /// PL6 (Y2) RC_BVH_LEAN=1: a box node's four child words and 4 x 6 bounds, loaded for its type only: BOX16
    /// (type 4) words 0..15, three UnpackHalf2x16 words a child; BOX32 (type 5) words 0..27, six floats a child.
    /// The default path loads both layouts (40 words) and selects; the selected values are the same words, so the
    /// result is identical (`lean_tests`). Two blocks and a merge with 28 OpPhi; NOT BUILT when written.
    fn bvh_lean_boxes(&mut self, ptr: &str, is_b16: &str) -> ([String; 4], [[String; 6]; 4]) {
        let [l16, l32, lm] = ["b16", "b32", "bm"].map(|k| format!("{}_{k}", self.tmp()));
        self.emit(format!("OpSelectionMerge {lm} None"));
        self.emit(format!("OpBranchConditional {is_b16} {l16} {l32}"));
        let mut arms: Vec<(String, Vec<String>, Vec<String>)> = Vec::new();
        for (label, half) in [(&l16, true), (&l32, false)] {
            self.emit(format!("{label} = OpLabel"));
            let mut children = Vec::new();
            let mut bounds = Vec::new();
            for i in 0..4u32 {
                children.push(self.bvh_ldw_c(ptr, i));
            }
            // BOX16: each word holds two halves; it is loaded and unpacked once.
            let mut unpacked: std::collections::HashMap<u32, String> = std::collections::HashMap::new();
            for (w, h) in lean_bound_words(half) {
                if half {
                    let v2 = match unpacked.get(&w) {
                        Some(v2) => v2.clone(),
                        None => {
                            let wd = self.bvh_ldw_c(ptr, w);
                            let v2 = self.tmp();
                            self.emit(format!("{v2} = OpExtInst %v2float %glsl UnpackHalf2x16 {wd}"));
                            unpacked.insert(w, v2.clone());
                            v2
                        }
                    };
                    let x = self.tmp();
                    self.emit(format!("{x} = OpCompositeExtract %float {v2} {h}"));
                    bounds.push(x);
                } else {
                    let v = self.bvh_ldw_c(ptr, w);
                    let x = self.tmp();
                    self.emit(format!("{x} = OpBitcast %float {v}"));
                    bounds.push(x);
                }
            }
            self.emit(format!("OpBranch {lm}"));
            arms.push((label.clone(), children, bounds));
        }
        self.emit(format!("{lm} = OpLabel"));
        let (a, b) = (&arms[0], &arms[1]);
        let phi = |g: &mut Self, ty: &str, x: &str, y: &str| {
            let r = g.tmp();
            g.emit(format!("{r} = OpPhi {ty} {x} {} {y} {}", a.0, b.0));
            r
        };
        let children: [String; 4] = std::array::from_fn(|i| phi(self, "%uint", &a.1[i], &b.1[i]));
        let bounds: [[String; 6]; 4] =
            std::array::from_fn(|i| std::array::from_fn(|c| phi(self, "%float", &a.2[6 * i + c], &b.2[6 * i + c])));
        (children, bounds)
    }

    /// One BVH traversal step against AMD's node format (`image_bvh`).
    pub(super) fn image_bvh(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        if mods.iter().any(|m| m == "a16") {
            return Err(Unsupported(format!("{op} a16")));
        }
        let is64 = op.starts_with("image_bvh64");
        self.uses_bvh = true;
        let vd = &a[0];
        let regs = Self::addr_regs(&a[1])?;
        let need = if is64 { 12 } else { 11 };
        let Kind::Vgpr { r: vr, .. } = vd.kind else {
            return Err(Unsupported(format!("{op} operands")));
        };
        if regs.len() < need {
            return Err(Unsupported(format!("{op} operands")));
        }
        let desc = self.sgpr_words(&a[2], 4)?;
        self.uses_psb = true;
        let ld = |g: &mut Self, r: u32| g.load_reg(File::Vgpr, r);

        let [bhi, _base40, base] = std::array::from_fn(|_| self.tmp());
        let cff = self.cu(0xFF);
        self.emit(format!("{bhi} = OpBitwiseAnd %uint {} {cff}", desc[1]));
        let base40 = self.bvh_u64(&desc[0], &bhi);
        let c8 = self.cl(8);
        self.emit(format!("{base} = OpShiftLeftLogical %ulong {base40} {c8}"));
        let (sortb, sort) = (self.tmp(), self.tmp());
        let c31 = self.cu(31);
        self.emit(format!("{sortb} = OpShiftRightLogical %uint {} {c31}", desc[1]));
        let c0 = self.cu(0);
        self.emit(format!("{sort} = OpINotEqual %bool {sortb} {c0}"));
        let (node, rest) = if is64 {
            let lo = ld(self, regs[0]);
            let hi = ld(self, regs[1]);
            (self.bvh_u64(&lo, &hi), &regs[2..])
        } else {
            let n32 = self.tmp();
            let v = ld(self, regs[0]);
            self.emit(format!("{n32} = OpUConvert %ulong {v}"));
            (n32, &regs[1..])
        };
        let (nlo, ntype) = (self.tmp(), self.tmp());
        self.emit(format!("{nlo} = OpUConvert %uint {node}"));
        let c7 = self.cu(7);
        self.emit(format!("{ntype} = OpBitwiseAnd %uint {nlo} {c7}"));
        let [nm, off, addr] = std::array::from_fn(|_| self.tmp());
        let m = self.cl(0xFFFF_FFFF_FFFF_FFF8);
        self.emit(format!("{nm} = OpBitwiseAnd %ulong {node} {m}"));
        let c3 = self.cl(3);
        self.emit(format!("{off} = OpShiftLeftLogical %ulong {nm} {c3}"));
        self.emit(format!("{addr} = OpIAdd %ulong {base} {off}"));
        let ptr = self.tmp();
        let host = self.host_addr(&addr);
        self.emit(format!("{ptr} = OpConvertUToPtr %_ptr_PSB_arr {host}"));

        let f = |g: &mut Self, r: u32| {
            let v = g.load_reg(File::Vgpr, r);
            g.tof(&v)
        };
        let tmax = f(self, rest[0]);
        let org: Vec<String> = rest[1..4].iter().map(|&r| f(self, r)).collect();
        let dirv: Vec<String> = rest[4..7].iter().map(|&r| f(self, r)).collect();
        let inv: Vec<String> = rest[7..10].iter().map(|&r| f(self, r)).collect();
        let [inf, one, neginf] = [0x7F80_0000u32, 0x3F80_0000, 0xFF80_0000].map(|x| {
            let c = self.cu(x);
            self.tof(&c)
        });

        let [is_tri, is_b16, is_box] = std::array::from_fn(|_| self.tmp());
        let c4 = self.cu(4);
        self.emit(format!("{is_tri} = OpULessThan %bool {ntype} {c4}"));
        self.emit(format!("{is_b16} = OpIEqual %bool {ntype} {c4}"));
        let bx16 = self.tmp();
        let c5 = self.cu(5);
        self.emit(format!("{bx16} = OpIEqual %bool {ntype} {c5}"));
        self.emit(format!("{is_box} = OpLogicalOr %bool {is_b16} {bx16}"));
        let [l_tri, l_nt, l_box, l_oth, l_end1, l_end2] =
            ["tri", "nt", "box", "oth", "end1", "end2"].map(|k| format!("{}_{k}", self.tmp()));
        self.emit(format!("OpSelectionMerge {l_end1} None"));
        self.emit(format!("OpBranchConditional {is_tri} {l_tri} {l_nt}"));

        // ---------------- triangle ----------------
        self.emit(format!("{l_tri} = OpLabel"));
        let nsh = self.tmp();
        let c2 = self.cu(2);
        self.emit(format!("{nsh} = OpShiftLeftLogical %uint {ntype} {c2}"));
        let mut verts: Vec<Vec<String>> = Vec::new();
        for table in [0x2210u32, 0x4331, 0x0422] {
            let (slot, w0) = (self.tmp(), self.tmp());
            let (ct, c4) = (self.cu(table), self.cu(4));
            self.emit(format!("{slot} = OpBitFieldUExtract %uint {ct} {nsh} {c4}"));
            let c3 = self.cu(3);
            self.emit(format!("{w0} = OpIMul %uint {slot} {c3}"));
            let mut row = Vec::new();
            for c in 0..3 {
                let mut wc = w0.clone();
                if c != 0 {
                    wc = self.tmp();
                    let cc = self.cu(c);
                    self.emit(format!("{wc} = OpIAdd %uint {w0} {cc}"));
                }
                let v = self.bvh_ldw(&ptr, &wc);
                row.push(self.tof(&v));
            }
            verts.push(row);
        }
        let ad: Vec<String> = dirv.iter().map(|d| self.bvh_fext("FAbs", &[d])).collect();
        let c01 = self.bvh_bop("OpFOrdGreaterThanEqual", &ad[0], &ad[1]);
        let c02 = self.bvh_bop("OpFOrdGreaterThanEqual", &ad[0], &ad[2]);
        let c12 = self.bvh_bop("OpFOrdGreaterThanEqual", &ad[1], &ad[2]);
        let (p1, p2) = (self.cu(2 << 2 | 1), self.cu(2 << 4 | 1 << 2));
        let k_a = self.bvh_sel(&c02, &p1, &p2, "%uint");
        let (p1, p2) = (self.cu(1 << 4 | 2), self.cu(2 << 4 | 1 << 2));
        let k_b = self.bvh_sel(&c12, &p1, &p2, "%uint");
        let pk = self.bvh_sel(&c01, &k_a, &k_b, "%uint");
        let [kx0, ky0, kz] = std::array::from_fn(|_| self.tmp());
        let c3 = self.cu(3);
        self.emit(format!("{kx0} = OpBitwiseAnd %uint {pk} {c3}"));
        let c2 = self.cu(2);
        self.emit(format!("{ky0} = OpBitFieldUExtract %uint {pk} {c2} {c2}"));
        let c4 = self.cu(4);
        self.emit(format!("{kz} = OpShiftRightLogical %uint {pk} {c4}"));
        let dvec = self.tmp();
        self.emit(format!("{dvec} = OpCompositeConstruct %v3float {}", dirv.join(" ")));
        let dkz = self.bvh_vx(&dvec, &kz);
        let neg = self.bvh_bop("OpFOrdLessThan", &dkz, "%f0");
        let kx = self.bvh_sel(&neg, &ky0, &kx0, "%uint");
        let ky = self.bvh_sel(&neg, &kx0, &ky0, "%uint");
        let adz = self.bvh_fext("FAbs", &[&dkz]);
        let cneg1 = self.cu(0xBF80_0000);
        let neg1 = self.tof(&cneg1);
        let sgz = self.bvh_sel(&neg, &neg1, &one, "%float");
        let dx = self.bvh_vx(&dvec, &kx);
        let sx = self.bvh_fop("OpFMul", &sgz, &dx);
        let dy = self.bvh_vx(&dvec, &ky);
        let sy = self.bvh_fop("OpFMul", &sgz, &dy);
        let mut rel = Vec::new();
        for row in &verts {
            let vv = self.tmp();
            let comps: Vec<String> = (0..3).map(|c| self.bvh_fop("OpFSub", &row[c], &org[c])).collect();
            self.emit(format!("{vv} = OpCompositeConstruct %v3float {}", comps.join(" ")));
            rel.push(vv);
        }
        let mut sheared = Vec::new();
        for vv in &rel {
            let zk = self.bvh_vx(vv, &kz);
            let vxk = self.bvh_vx(vv, &kx);
            let m1 = self.bvh_fop("OpFMul", &vxk, &adz);
            let m2 = self.bvh_fop("OpFMul", &sx, &zk);
            let s1 = self.bvh_fop("OpFSub", &m1, &m2);
            let vyk = self.bvh_vx(vv, &ky);
            let m3 = self.bvh_fop("OpFMul", &vyk, &adz);
            let m4 = self.bvh_fop("OpFMul", &sy, &zk);
            let s2 = self.bvh_fop("OpFSub", &m3, &m4);
            sheared.push((s1, s2, zk));
        }
        let [(ax, ay, az0), (bx, by, bz0), (cx, cy, cz0)]: [(String, String, String); 3] =
            sheared.try_into().expect("three vertices");
        let cross = |g: &mut Self, p: &str, q: &str, r: &str, s: &str| {
            let m1 = g.bvh_fop("OpFMul", p, q);
            let m2 = g.bvh_fop("OpFMul", r, s);
            g.bvh_fop("OpFSub", &m1, &m2)
        };
        let uu = cross(self, &cx, &by, &cy, &bx);
        let vv_ = cross(self, &ax, &cy, &ay, &cx);
        let ww = cross(self, &bx, &ay, &by, &ax);
        let inner = self.bvh_fop("OpFAdd", &vv_, &ww);
        let det = self.bvh_fop("OpFAdd", &uu, &inner);
        let m1 = self.bvh_fop("OpFMul", &uu, &az0);
        let m2 = self.bvh_fop("OpFMul", &vv_, &bz0);
        let a1 = self.bvh_fop("OpFAdd", &m1, &m2);
        let m3 = self.bvh_fop("OpFMul", &ww, &cz0);
        let tt = self.bvh_fop("OpFAdd", &a1, &m3);
        let tk = self.bvh_fop("OpFMul", &sgz, &tt);
        let dpos = self.bvh_bop("OpFOrdGreaterThan", &det, "%f0");
        let dneg = self.bvh_bop("OpFOrdLessThan", &det, "%f0");
        let sd = self.bvh_sel(&dpos, &one, &neg1, "%float");
        let sdz = self.bvh_fop("OpFMul", &sgz, &sd);
        let inside = |g: &mut Self, x: &str, p: (&str, &str), q: (&str, &str)| {
            let tx0 = g.bvh_fop("OpFSub", q.0, p.0);
            let ty0 = g.bvh_fop("OpFSub", q.1, p.1);
            let tx = g.bvh_sel(&neg, &ty0, &tx0, "%float");
            let ty = g.bvh_sel(&neg, &tx0, &ty0, "%float");
            let ez = g.bvh_bop("OpFOrdEqual", &ty, "%f0");
            let mx = g.bvh_fop("OpFMul", &sd, &tx);
            let gx = g.bvh_bop("OpFOrdGreaterThan", &mx, "%f0");
            let my = g.bvh_fop("OpFMul", &sdz, &ty);
            let gy = g.bvh_bop("OpFOrdGreaterThan", &my, "%f0");
            let tie = g.bvh_sel(&ez, &gx, &gy, "%bool");
            let ex = g.bvh_bop("OpFOrdEqual", x, "%f0");
            let mxx = g.bvh_fop("OpFMul", &sd, x);
            let gxx = g.bvh_bop("OpFOrdGreaterThan", &mxx, "%f0");
            g.bvh_sel(&ex, &tie, &gxx, "%bool")
        };
        let mf = self.bvh_fop("OpFMul", &sd, &tk);
        let front = self.bvh_bop("OpFOrdGreaterThanEqual", &mf, "%f0");
        let o = self.bvh_bop("OpLogicalOr", &dpos, &dneg);
        let i1 = inside(self, &uu, (&bx, &by), (&cx, &cy));
        let i2 = inside(self, &vv_, (&cx, &cy), (&ax, &ay));
        let a12 = self.bvh_bop("OpLogicalAnd", &i1, &i2);
        let left = self.bvh_bop("OpLogicalAnd", &o, &a12);
        let i3 = inside(self, &ww, (&ax, &ay), (&bx, &by));
        let right = self.bvh_bop("OpLogicalAnd", &i3, &front);
        let hit = self.bvh_bop("OpLogicalAnd", &left, &right);
        let [tid, tsh, tby] = std::array::from_fn(|_| self.tmp());
        let c3 = self.cu(3);
        self.emit(format!("{tsh} = OpShiftLeftLogical %uint {ntype} {c3}"));
        let w15 = self.bvh_ldw_c(&ptr, 15);
        self.emit(format!("{tid} = OpShiftRightLogical %uint {w15} {tsh}"));
        let cf = self.cu(0xF);
        self.emit(format!("{tby} = OpBitwiseAnd %uint {tid} {cf}"));
        let pick = |g: &mut Self, shift: u32| {
            let s = g.tmp();
            let (cs, c2) = (g.cu(shift), g.cu(2));
            g.emit(format!("{s} = OpBitFieldUExtract %uint {tby} {cs} {c2}"));
            let (is1, is2) = (g.tmp(), g.tmp());
            let c1 = g.cu(1);
            g.emit(format!("{is1} = OpIEqual %bool {s} {c1}"));
            let c2 = g.cu(2);
            g.emit(format!("{is2} = OpIEqual %bool {s} {c2}"));
            let inner = g.bvh_sel(&is1, &vv_, &uu, "%float");
            g.bvh_sel(&is2, &ww, &inner, "%float")
        };
        let canon = |g: &mut Self, x: &str| {
            let u = g.tou(x);
            let nan = g.tmp();
            g.emit(format!("{nan} = OpIsNan %bool {x}"));
            let cnan = g.cu(0xFFC0_0000);
            let ez = g.bvh_bop("OpFOrdEqual", x, "%f0");
            let c0 = g.cu(0);
            let inner = g.bvh_sel(&ez, &c0, &u, "%uint");
            g.bvh_sel(&nan, &cnan, &inner, "%uint")
        };
        let p0 = pick(self, 0);
        let p2 = pick(self, 2);
        let scaled: Vec<String> = [&det, &p0, &p2]
            .iter()
            .map(|x| self.bvh_fop("OpFMul", &adz, x))
            .collect();
        let mut w = vec![canon(self, &tk)];
        for x in &scaled {
            w.push(canon(self, x));
        }
        let (sgn, minf) = (self.tmp(), self.tmp());
        let cs = self.cu(0x8000_0000);
        self.emit(format!("{sgn} = OpBitwiseAnd %uint {} {cs}", w[1]));
        let ci = self.cu(0x7F80_0000);
        self.emit(format!("{minf} = OpBitwiseOr %uint {sgn} {ci}"));
        w[0] = self.bvh_sel(&hit, &w[0], &minf, "%uint");
        let mut tests: Vec<(String, &str)> = vec![(tmax.clone(), "OpIsNan")];
        for x in org.iter().chain(&dirv).chain(&inv) {
            tests.push((x.clone(), "OpIsNan"));
        }
        for x in &org {
            tests.push((x.clone(), "OpIsInf"));
        }
        let mut bad: Option<String> = None;
        for (x, test) in &tests {
            let b = self.tmp();
            self.emit(format!("{b} = {test} %bool {x}"));
            bad = Some(match bad {
                None => b,
                Some(prev) => self.bvh_bop("OpLogicalOr", &prev, &b),
            });
        }
        let bad = bad.expect("tests");
        for (k, (v, c)) in w.iter().zip([0x7F80_0000u32, 0x3F80_0000, 0, 0]).enumerate() {
            let cc = self.cu(c);
            let s = self.bvh_sel(&bad, &cc, v, "%uint");
            self.dst(&Operand::vgpr(vr + k as u32), &s)?;
        }
        self.emit(format!("OpBranch {l_end1}"));

        // ---------------- not a triangle ----------------
        self.emit(format!("{l_nt} = OpLabel"));
        self.emit(format!("OpSelectionMerge {l_end2} None"));
        self.emit(format!("OpBranchConditional {is_box} {l_box} {l_oth}"));
        self.emit(format!("{l_box} = OpLabel"));
        // PL6 (Y2) RC_BVH_LEAN=1: the node's four children and bounds, read for its own type only.
        let lean = if bvh_lean() { Some(self.bvh_lean_boxes(&ptr, &is_b16)) } else { None };
        let (mut dist, mut idx) = (Vec::new(), Vec::new());
        for i in 0..4u32 {
            let (child, mm) = if let Some((children, bounds)) = &lean {
                (children[i as usize].clone(), bounds[i as usize].to_vec())
            } else {
            let child = self.bvh_ldw_c(&ptr, i);
            let m32: Vec<String> = (0..6)
                .map(|c| {
                    let v = self.bvh_ldw_c(&ptr, 4 + 6 * i + c);
                    self.tof(&v)
                })
                .collect();
            let h: Vec<String> = (0..3).map(|c| self.bvh_ldw_c(&ptr, 4 + 3 * i + c)).collect();
            let mut m16 = Vec::new();
            for wd in &h {
                let v2 = self.tmp();
                self.emit(format!("{v2} = OpExtInst %v2float %glsl UnpackHalf2x16 {wd}"));
                for c in 0..2 {
                    let x = self.tmp();
                    self.emit(format!("{x} = OpCompositeExtract %float {v2} {c}"));
                    m16.push(x);
                }
            }
            let mm: Vec<String> = (0..6)
                .map(|c| self.bvh_sel(&is_b16, &m16[c], &m32[c], "%float"))
                .collect();
            (child, mm)
            };
            let b0: Vec<String> = (0..3)
                .map(|c| {
                    let s = self.rtz_sub_f32(&mm[c], &org[c]);
                    self.rtz_mul_f32(&s, &inv[c])
                })
                .collect();
            let b1: Vec<String> = (0..3)
                .map(|c| {
                    let s = self.rtz_sub_f32(&mm[3 + c], &org[c]);
                    self.rtz_mul_f32(&s, &inv[c])
                })
                .collect();
            let (mut near, mut far, mut nnan, mut fnan) = (vec![], vec![], vec![], vec![]);
            for c in 0..3 {
                let pos = self.bvh_bop("OpFOrdGreaterThanEqual", &inv[c], "%f0");
                let n_ = self.bvh_sel(&pos, &b0[c], &b1[c], "%float");
                let f_ = self.bvh_sel(&pos, &b1[c], &b0[c], "%float");
                let (nn, fnn) = (self.tmp(), self.tmp());
                self.emit(format!("{nn} = OpIsNan %bool {n_}"));
                self.emit(format!("{fnn} = OpIsNan %bool {f_}"));
                near.push(self.bvh_sel(&nn, &neginf, &n_, "%float"));
                far.push(self.bvh_sel(&fnn, &inf, &f_, "%float"));
                nnan.push(nn);
                fnan.push(fnn);
            }
            let t = self.bvh_fext("FMax", &[&near[0], &near[1]]);
            let tmin = self.bvh_fext("FMax", &[&t, &near[2]]);
            let t = self.bvh_fext("FMin", &[&far[0], &far[1]]);
            let tmx = self.bvh_fext("FMin", &[&t, &far[2]]);
            let nonan = self.tmp();
            let x = self.bvh_bop("OpLogicalAnd", &nnan[0], &nnan[1]);
            let allnn = self.bvh_bop("OpLogicalAnd", &x, &nnan[2]);
            let x = self.bvh_bop("OpLogicalAnd", &fnan[0], &fnan[1]);
            let allfn = self.bvh_bop("OpLogicalAnd", &x, &fnan[2]);
            let either = self.bvh_bop("OpLogicalOr", &allnn, &allfn);
            self.emit(format!("{nonan} = OpLogicalNot %bool {either}"));
            let tnear = self.bvh_fext("FMax", &["%f0", &tmin]);
            let h1 = self.bvh_bop("OpFOrdGreaterThanEqual", &tmx, &tnear);
            let h2 = self.bvh_bop("OpFOrdLessThan", &tmin, &tmax);
            let h12 = self.bvh_bop("OpLogicalAnd", &h1, &h2);
            let hb = self.bvh_bop("OpLogicalAnd", &nonan, &h12);
            dist.push(self.bvh_sel(&hb, &tnear, &inf, "%float"));
            let miss = self.cu(0xFFFF_FFFF);
            idx.push(self.bvh_sel(&hb, &child, &miss, "%uint"));
        }
        for (p, q) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
            let lt = self.bvh_bop("OpFOrdLessThan", &dist[q], &dist[p]);
            let sw = self.bvh_bop("OpLogicalAnd", &sort, &lt);
            let np = self.bvh_sel(&sw, &dist[q], &dist[p], "%float");
            let nq = self.bvh_sel(&sw, &dist[p], &dist[q], "%float");
            (dist[p], dist[q]) = (np, nq);
            let np = self.bvh_sel(&sw, &idx[q], &idx[p], "%uint");
            let nq = self.bvh_sel(&sw, &idx[p], &idx[q], "%uint");
            (idx[p], idx[q]) = (np, nq);
        }
        for (k, v) in idx.iter().enumerate() {
            self.dst(&Operand::vgpr(vr + k as u32), v)?;
        }
        self.emit(format!("OpBranch {l_end2}"));
        self.emit(format!("{l_oth} = OpLabel"));
        for k in 0..4 {
            let c = self.cu(0xFFFF_FFFF);
            self.dst(&Operand::vgpr(vr + k), &c)?;
        }
        self.emit(format!("OpBranch {l_end2}"));
        self.emit(format!("{l_end2} = OpLabel"));
        self.emit(format!("OpBranch {l_end1}"));
        self.emit(format!("{l_end1} = OpLabel"));
        Ok(())
    }
}

#[cfg(test)]
mod lean_tests {
    //! PL6 (Y2) RC_BVH_LEAN=1. NOT BUILT when written (2026-11-30, the user's no-compile rule): run with the next
    //! build (`cargo test -p rdna2-spirv lean_tests`).
    use super::lean_bound_words;
    use crate::ir::{Kind, Operand};

    /// The tests that set RC_BVH_LEAN run one at a time (the test harness runs tests on several threads).
    static ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn half_to_f32(h: u16) -> f32 {
        let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
        let bits = if e == 0 {
            if m == 0 {
                s << 31
            } else {
                let mut e2 = 127 - 15 + 1;
                let mut m2 = m;
                while m2 & 0x400 == 0 {
                    m2 <<= 1;
                    e2 -= 1;
                }
                (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
            }
        } else if e == 31 {
            (s << 31) | 0x7f80_0000 | (m << 13)
        } else {
            (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
        };
        f32::from_bits(bits)
    }

    /// The default path's bounds: both layouts read, then the type's selected.
    fn default_bounds(node: &[u32], b16: bool) -> Vec<u32> {
        let mut out = Vec::new();
        for i in 0..4usize {
            for c in 0..6usize {
                let m32 = node[4 + 6 * i + c];
                let w = node[4 + 3 * i + c / 2];
                let m16 = half_to_f32((w >> (16 * (c % 2))) as u16).to_bits();
                out.push(if b16 { m16 } else { m32 });
            }
        }
        out
    }

    /// The lean path's bounds: only the type's words.
    fn lean_bounds(node: &[u32], b16: bool, touched: &mut Vec<u32>) -> Vec<u32> {
        lean_bound_words(b16)
            .into_iter()
            .map(|(w, h)| {
                touched.push(w);
                let x = node[w as usize];
                if b16 {
                    half_to_f32((x >> (16 * h)) as u16).to_bits()
                } else {
                    x
                }
            })
            .collect()
    }

    #[test]
    fn synthetic_box_nodes_give_the_same_bounds() {
        // 32 words (BOX32 is 28 + padding; BOX16 is 16, the rest belongs to the next node / spare unit).
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for round in 0..200 {
            let node: Vec<u32> = (0..32)
                .map(|k| match (round % 4, k) {
                    // finite floats, specials (inf, nan, -0, denormal halves), raw bits
                    (0, _) => ((next() % 2000) as f32 - 1000.0).to_bits(),
                    (1, k) if k % 5 == 0 => [0x7f80_0000, 0xffc0_0000, 0x8000_0000, 0x0000_0001][k % 4],
                    (2, _) => next() & 0x83ff_83ff,
                    _ => next(),
                })
                .collect();
            for b16 in [false, true] {
                let mut touched = Vec::new();
                let lean = lean_bounds(&node, b16, &mut touched);
                let def = default_bounds(&node, b16);
                assert_eq!(lean, def, "round {round} b16 {b16}");
                let hi = touched.iter().max().copied().unwrap_or(0);
                assert!(hi < if b16 { 16 } else { 28 }, "lean reads past its node: word {hi}");
            }
        }
    }

    fn bvh_body(lean: bool) -> String {
        if lean {
            std::env::set_var("RC_BVH_LEAN", "1");
        }
        let mut g = crate::gen::Gen::new("cs", true, true);
        let a = [
            Operand::new(Kind::Vgpr { r: 44, n: 4 }),
            Operand::new(Kind::Vgpr { r: 0, n: 12 }),
            Operand::new(Kind::Sgpr { r: 44, n: 4 }),
        ];
        let r = g.image_bvh("image_bvh64_intersect_ray", &a, &[]);
        std::env::remove_var("RC_BVH_LEAN");
        r.expect("image_bvh");
        g.body.join("\n")
    }

    #[test]
    fn unset_is_the_default_path() {
        let _env = ENV.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let off = bvh_body(false);
        std::env::set_var("RC_BVH_LEAN", "0");
        let mut g = crate::gen::Gen::new("cs", true, true);
        let a = [
            Operand::new(Kind::Vgpr { r: 44, n: 4 }),
            Operand::new(Kind::Vgpr { r: 0, n: 12 }),
            Operand::new(Kind::Sgpr { r: 44, n: 4 }),
        ];
        g.image_bvh("image_bvh64_intersect_ray", &a, &[]).expect("image_bvh");
        std::env::remove_var("RC_BVH_LEAN");
        assert_eq!(off, g.body.join("\n"), "RC_BVH_LEAN=0 is the default text");
        assert!(!off.contains("_b16 = OpLabel"), "{off}");
    }

    #[test]
    fn lean_box_arms_load_16_and_28_words() {
        let _env = ENV.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let on = bvh_body(true);
        let off = bvh_body(false);
        let between = |t: &str, a: &str, b: &str| {
            let i = t.find(a).unwrap_or_else(|| panic!("{a} in {t}"));
            let j = t[i..].find(b).map(|j| i + j).unwrap_or_else(|| panic!("{b} after {a}"));
            t[i..j].matches("OpLoad %uint").count()
        };
        // the arms: the BOX16 one from its label to the BOX32 label, the BOX32 one to the merge.
        let l16 = on.lines().find(|l| l.contains("_b16 = OpLabel")).expect("b16 arm").trim().to_string();
        let l32 = on.lines().find(|l| l.contains("_b32 = OpLabel")).expect("b32 arm").trim().to_string();
        let lm = on.lines().find(|l| l.contains("_bm = OpLabel")).expect("merge").trim().to_string();
        assert_eq!(between(&on, &l16, &l32), 16, "BOX16: 4 children + 12 half words");
        assert_eq!(between(&on, &l32, &lm), 28, "BOX32: 4 children + 24 floats");
        assert_eq!(on.matches("OpPhi").count() - off.matches("OpPhi").count(), 28, "4 children + 24 bounds");
        // the default path loads 40 box words in one block; the triangle path is the same text in both.
        let tri = |t: &str| t[..t.find("_nt = OpLabel").expect("nt")].to_string();
        assert_eq!(tri(&on), tri(&off), "the triangle path does not change");
    }
}
