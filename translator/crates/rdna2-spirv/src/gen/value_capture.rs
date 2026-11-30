//! PL6 (Q3) RC_VALUE_CAPTURE: register values of selected pixel-shader fragments at chosen instructions, written
//! into the loop-probe table's capture area (`loop_probe::Capture` docs: same records, same runtime printer).
//! A diagnostic for "which term of this shader is zero": it changes no result (it reads registers and writes
//! only the capture area).
//!
//! `RC_VALUE_CAPTURE=[<program>@]<pc>:<reg>,<reg>...[;<pc>:<regs>...]` (pc = the listing offset the loop probe
//! prints, e.g. 0x3848; at most CAPTURE_REGS registers per site, `v<n>` / `s<n>`). The registers are read just
//! before the instruction at `pc` runs.
//! `RC_VALUE_CAPTURE_XY=<x0>,<y0>[,<w>,<h>[,<step>]]` (default 640,360,1,1,1): a fragment is selected when its
//! integer FragCoord is in the rectangle and (x - x0) and (y - y0) are multiples of `step`.
//! `RC_VALUE_CAPTURE_MAX=<n>` (default 4): records per site and fragment invocation (sites in loops).
//! A selected, active invocation writes one record per visit: [1] site word = pc | 1 << 29, [2] visit number,
//! [4] FragCoord x, [5] FragCoord y (the runtime prints them as "group x,y"), registers as the values.
use super::loop_probe::{probe_site, Capture, CAPTURE_REGS};
use super::{File, Gen};

/// One capture site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Site {
    /// Instruction offset.
    pub pc: u32,
    /// Registers: (is SGPR, index).
    pub regs: Vec<(bool, u32)>,
}

/// The parsed switches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// Program base name (None: any pixel shader).
    pub program: Option<String>,
    /// Sites.
    pub sites: Vec<Site>,
    /// x0, y0, w, h, step.
    pub rect: [u32; 5],
    /// Records per site and invocation.
    pub max: u32,
}

fn num(s: &str) -> Option<u32> {
    let s = s.trim();
    s.strip_prefix("0x")
        .map_or_else(|| s.parse().ok(), |h| u32::from_str_radix(h, 16).ok())
}

fn regs(text: &str) -> Option<Vec<(bool, u32)>> {
    let r: Option<Vec<(bool, u32)>> = text
        .split(',')
        .map(|r| {
            let r = r.trim();
            let n = r.get(1..)?.parse().ok()?;
            match r.as_bytes().first()? {
                b's' => Some((true, n)),
                b'v' => Some((false, n)),
                _ => None,
            }
        })
        .collect();
    r.filter(|v| !v.is_empty() && v.len() <= CAPTURE_REGS)
}

impl Plan {
    /// Parses the three switches' texts; None when the site list is malformed.
    pub fn parse(sites: &str, xy: Option<&str>, max: Option<&str>) -> Option<Self> {
        let sites = sites.trim();
        let (program, rest) = match sites.split_once('@') {
            Some((p, r)) => (Some(p.trim().rsplit(['/', '\\']).next()?.to_string()), r),
            None => (None, sites),
        };
        let sites: Option<Vec<Site>> = rest
            .split(';')
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                let (pc, r) = s.split_once(':')?;
                Some(Site {
                    pc: num(pc)?,
                    regs: regs(r)?,
                })
            })
            .collect();
        let sites = sites.filter(|s| !s.is_empty())?;
        let mut rect = [640, 360, 1, 1, 1];
        if let Some(xy) = xy {
            for (i, v) in xy.split(',').take(5).enumerate() {
                rect[i] = num(v)?;
            }
        }
        rect[2] = rect[2].max(1);
        rect[3] = rect[3].max(1);
        rect[4] = rect[4].max(1);
        let max = max.and_then(num).unwrap_or(4).max(1);
        Some(Self {
            program,
            sites,
            rect,
            max,
        })
    }

    /// From the environment, for the program of module id `module` (None: unset, malformed, another program).
    pub fn from_env(module: u32) -> Option<Self> {
        let text = pl6_env::var("RC_VALUE_CAPTURE").ok()?;
        let xy = pl6_env::var("RC_VALUE_CAPTURE_XY").ok();
        let max = pl6_env::var("RC_VALUE_CAPTURE_MAX").ok();
        let Some(p) = Self::parse(&text, xy.as_deref(), max.as_deref()) else {
            eprintln!("RC_VALUE_CAPTURE: malformed: {text}");
            return None;
        };
        p.program
            .as_deref()
            .is_none_or(|n| super::memory::witness_module_id(n) == module)
            .then_some(p)
    }
}

impl Gen {
    /// The visit counters (`Private`, so outlined ranges see them) and their interface names.
    pub fn value_capture_globals(&mut self, types: &mut Vec<String>, gvars: &mut Vec<String>) {
        let Some(p) = &self.value_capture else { return };
        let n = p.sites.len();
        if !types.iter().any(|t| t.starts_with("%_ptr_Private_uint ")) {
            types.push("%_ptr_Private_uint = OpTypePointer Private %uint".into());
        }
        for k in 0..n {
            gvars.push(format!(
                "%vcap{k} = OpVariable %_ptr_Private_uint Private %c0"
            ));
        }
    }

    /// The counters for the entry point's interface.
    pub fn value_capture_iface(&self) -> Vec<String> {
        self.value_capture.as_ref().map_or_else(Vec::new, |p| {
            (0..p.sites.len()).map(|k| format!("%vcap{k}")).collect()
        })
    }

    /// A capture site is at `pc`.
    pub fn value_capture_here(&self, pc: u32) -> bool {
        self.value_capture
            .as_ref()
            .is_some_and(|p| p.sites.iter().any(|s| s.pc == pc))
    }

    /// Before the instruction at `pc` (`insn`): the record of each site at `pc`.
    pub fn value_capture_at(&mut self, pc: u32) {
        let Some(p) = self.value_capture.clone() else {
            return;
        };
        for (k, s) in p.sites.iter().enumerate() {
            if s.pc == pc {
                self.value_capture_site(&p, k, s);
            }
        }
    }

    fn value_capture_site(&mut self, p: &Plan, k: usize, s: &Site) {
        self.cu(0);
        let (c1, cmax) = (self.cu(1), self.cu(p.max));
        // Visit count of this invocation.
        let [old, hit] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{old} = OpLoad %uint %vcap{k}"));
        self.emit(format!("{hit} = OpIAdd %uint {old} {c1}"));
        self.emit(format!("OpStore %vcap{k} {hit}"));
        // Selected: active, in the rectangle on the step grid, within the record budget.
        let [fc, fxf, fyf, fx, fy, dx, dy, inx, iny, mx, my, gx, gy, sel0, sel1, sel2, few, act, go] =
            std::array::from_fn(|_| self.tmp());
        let [x0, y0, w, h, st] = p.rect.map(|v| self.cu(v));
        let z = self.cu(0);
        self.emit(format!("{fc} = OpLoad %v4float %frag_coord"));
        self.emit(format!("{fxf} = OpCompositeExtract %float {fc} 0"));
        self.emit(format!("{fyf} = OpCompositeExtract %float {fc} 1"));
        self.emit(format!("{fx} = OpConvertFToU %uint {fxf}"));
        self.emit(format!("{fy} = OpConvertFToU %uint {fyf}"));
        self.emit(format!("{dx} = OpISub %uint {fx} {x0}"));
        self.emit(format!("{dy} = OpISub %uint {fy} {y0}"));
        self.emit(format!("{inx} = OpULessThan %bool {dx} {w}"));
        self.emit(format!("{iny} = OpULessThan %bool {dy} {h}"));
        self.emit(format!("{mx} = OpUMod %uint {dx} {st}"));
        self.emit(format!("{my} = OpUMod %uint {dy} {st}"));
        self.emit(format!("{gx} = OpIEqual %bool {mx} {z}"));
        self.emit(format!("{gy} = OpIEqual %bool {my} {z}"));
        self.emit(format!("{sel0} = OpLogicalAnd %bool {inx} {iny}"));
        self.emit(format!("{sel1} = OpLogicalAnd %bool {gx} {gy}"));
        self.emit(format!("{sel2} = OpLogicalAnd %bool {sel0} {sel1}"));
        self.emit(format!("{few} = OpULessThanEqual %bool {hit} {cmax}"));
        let a = self.active_b();
        self.emit(format!("{act} = OpLogicalAnd %bool {sel2} {a}"));
        self.emit(format!("{go} = OpLogicalAnd %bool {act} {few}"));
        let mut ids = vec![0u32; CAPTURE_REGS / 2];
        for (i, r) in s.regs.iter().enumerate() {
            ids[i / 2] |= Capture::reg_id(r) << (16 * (i % 2));
        }
        let mut vals: Vec<String> = s
            .regs
            .iter()
            .map(|&(sg, r)| self.load_reg(if sg { File::Sgpr } else { File::Vgpr }, r))
            .collect();
        while vals.len() < CAPTURE_REGS {
            vals.push(z.clone());
        }
        self.uses_heap = true;
        self.uses_psb = true;
        let mut args: Vec<String> = vec![go, "%heap_base".into()];
        args.extend([
            self.cu(self.module_id),
            self.cu(probe_site(s.pc)),
            hit,
            z.clone(),
            fx,
            fy,
        ]);
        for &id in &ids {
            args.push(self.cu(id));
        }
        args.extend(vals.iter().cloned());
        args.extend(vals);
        args.push(self.cu(s.regs.len() as u32));
        let mut params: Vec<&str> = vec!["%bool", "%ulong"];
        params.extend(std::iter::repeat_n(
            "%uint",
            6 + CAPTURE_REGS / 2 + 2 * CAPTURE_REGS + 1,
        ));
        let a: Vec<&str> = args.iter().map(String::as_str).collect();
        let last = 8 + CAPTURE_REGS / 2 + 2 * CAPTURE_REGS;
        let _ = self.helper_call("pl6_value_capture", "%bool", &params, &a, move |g, p| {
            let count = p[last].clone();
            g.loop_capture_body(p, CAPTURE_REGS, Some(&count))
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_texts() {
        let p = Plan::parse(
            "libgfx/lib_ps_04923@0x258:v1,v12;0x3848:v63,s11",
            Some("600,300,80,60,8"),
            Some("2"),
        )
        .expect("parses");
        assert_eq!(p.program.as_deref(), Some("lib_ps_04923"));
        assert_eq!(p.sites.len(), 2);
        assert_eq!(
            p.sites[1],
            Site {
                pc: 0x3848,
                regs: vec![(false, 63), (true, 11)]
            }
        );
        assert_eq!(p.rect, [600, 300, 80, 60, 8]);
        assert_eq!(p.max, 2);
        let d = Plan::parse("0x10:v0", None, None).expect("defaults");
        assert_eq!((d.program, d.rect, d.max), (None, [640, 360, 1, 1, 1], 4));
        assert!(Plan::parse("0x10:", None, None).is_none());
        assert!(Plan::parse("0x10:q1", None, None).is_none());
        assert!(Plan::parse("", None, None).is_none());
    }
}
