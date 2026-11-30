//! `v_cubema_f32`, `v_cubeid_f32`, `v_cubesc_f32`, `v_cubetc_f32`: cube face selection (port of their branch in
//! `Gen._insn`). Major axis Z if |z| >= |x| and |z| >= |y|, else Y if |y| >= |x|, else X; faces +X0 -X1 +Y2 -Y3
//! +Z4 -Z5. cubema is 2 * the signed major-axis coordinate, +0 for a zero axis (measured on gfx1036).

use super::{Gen, Unsupported};
use crate::ir::Operand;

impl Gen {
    fn cube_neg(&mut self, v: &str) -> String {
        let n = self.tmp();
        self.emit(format!("{n} = OpFNegate %float {v}"));
        n
    }

    fn cube_lt0(&mut self, v: &str) -> String {
        let b = self.tmp();
        self.emit(format!("{b} = OpFOrdLessThan %bool {v} %f0"));
        b
    }

    fn cube_sel(&mut self, c: &str, t: &str, f: &str) -> String {
        let r = self.tmp();
        self.emit(format!("{r} = OpSelect %float {c} {t} {f}"));
        r
    }

    /// `v_cube*_f32`.
    pub(super) fn cube(&mut self, op: &str, a: &[Operand], mods: &[String]) -> Result<(), Unsupported> {
        let (x, y, z) = (self.src_f(&a[1])?, self.src_f(&a[2])?, self.src_f(&a[3])?);
        let [ax, ay, az] = std::array::from_fn(|_| self.tmp());
        for (t, s) in [(&ax, &x), (&ay, &y), (&az, &z)] {
            self.emit(format!("{t} = OpExtInst %float %glsl FAbs {s}"));
        }
        let [zx, zy, zmaj, yx, ymaj] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{zx} = OpFOrdGreaterThanEqual %bool {az} {ax}"));
        self.emit(format!("{zy} = OpFOrdGreaterThanEqual %bool {az} {ay}"));
        self.emit(format!("{zmaj} = OpLogicalAnd %bool {zx} {zy}"));
        self.emit(format!("{yx} = OpFOrdGreaterThanEqual %bool {ay} {ax}"));
        let nz = self.tmp();
        self.emit(format!("{nz} = OpLogicalNot %bool {zmaj}"));
        self.emit(format!("{ymaj} = OpLogicalAnd %bool {nz} {yx}"));
        let (xn, yn, zn) = (self.cube_lt0(&x), self.cube_lt0(&y), self.cube_lt0(&z));
        let pick = |g: &mut Self, zv: &str, yv: &str, xv: &str| {
            let (t1, t2) = (g.tmp(), g.tmp());
            g.emit(format!("{t1} = OpSelect %float {ymaj} {yv} {xv}"));
            g.emit(format!("{t2} = OpSelect %float {zmaj} {zv} {t1}"));
            t2
        };
        let r = match op {
            "v_cubema_f32" => {
                let m = pick(self, &z, &y, &x);
                let [is_z, m2, r] = std::array::from_fn(|_| self.tmp());
                self.emit(format!("{is_z} = OpFOrdEqual %bool {m} %f0"));
                let two = self.fconst(2.0);
                self.emit(format!("{m2} = OpFMul %float {m} {two}"));
                self.emit(format!("{r} = OpSelect %float {is_z} %f0 {m2}"));
                r
            }
            "v_cubeid_f32" => {
                let (c5, c4) = (self.fconst(5.0), self.fconst(4.0));
                let zv = self.cube_sel(&zn, &c5, &c4);
                let (c3, c2) = (self.fconst(3.0), self.fconst(2.0));
                let yv = self.cube_sel(&yn, &c3, &c2);
                let (c1, c0) = (self.fconst(1.0), self.fconst(0.0));
                let xv = self.cube_sel(&xn, &c1, &c0);
                pick(self, &zv, &yv, &xv)
            }
            "v_cubesc_f32" => {
                let nx = self.cube_neg(&x);
                let zv = self.cube_sel(&zn, &nx, &x);
                let nzv = self.cube_neg(&z);
                let xv = self.cube_sel(&xn, &z, &nzv);
                pick(self, &zv, &x, &xv)
            }
            _ => {
                let ny = self.cube_neg(&y);
                let nzv = self.cube_neg(&z);
                let yv = self.cube_sel(&yn, &nzv, &z);
                let ny2 = self.cube_neg(&y);
                pick(self, &ny, &yv, &ny2)
            }
        };
        let r = self.clamp_mods(&r, mods, true);
        let u = self.tou(&r);
        self.dst(&a[0], &u)
    }
}
