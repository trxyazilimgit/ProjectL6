//! The runtime's timing and system lines: PROJECTL6_GPU_TIMES (GPU time per pipeline class and per pipeline),
//! PROJECTL6_FRAME_TIMES (the CPU split of a frame), PROJECTL6_GPU_SLOW, PROJECTL6_SUBMIT_SPLIT, PROJECTL6_PIPELINE_WAIT_BUDGET, PROJECTL6_TDR,
//! PROJECTL6_PREEMPTION, PROJECTL6_MESH_PROPS, PROJECTL6_FAULT_KIND, PROJECTL6_WITNESS, PROJECTL6_VA_PAGE_MAP and the in-game compile count.
//!
//! Most of these lines are `key value` fields split by " | " (formats: the runtime's gpu_times.h / frame_times.h).

use super::{after, num_after, num_before, parse_f};
use std::collections::BTreeMap;

/// The " | " fields of a line's rest.
fn fields(rest: &str) -> Vec<&str> {
    rest.split(" | ").map(str::trim).collect()
}

/// The number of the field `key <number>`.
fn field(f: &[&str], key: &str) -> Option<f64> {
    f.iter().find_map(|x| x.strip_prefix(key).and_then(|v| v.strip_prefix(' ')).and_then(|v| parse_f(v.trim_end_matches('%'))))
}

/// The text of the field `key <text>`.
fn field_text<'a>(f: &[&'a str], key: &str) -> Option<&'a str> {
    f.iter().find_map(|x| x.strip_prefix(key).and_then(|v| v.strip_prefix(' ')))
}

/// A GPU pipeline class (the GPU bar's segments; `wave64_emulated` overlaps the others).
pub const GPU_CLASSES: [&str; 5] = ["mesh", "draw", "compute", "transfer", "other"];

/// One "top i" line: a pipeline and its GPU time.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct TopPipe {
    /// Rank (1 = most expensive).
    pub rank: u32,
    /// Its name.
    pub name: String,
    /// Its class.
    pub class: String,
    /// ms in the period.
    pub total_ms: f64,
    /// ms per frame.
    pub ms_per_frame: f64,
    /// Calls per frame.
    pub calls_per_frame: f64,
    /// The longest single span, ms.
    pub max_span_ms: f64,
    /// Share of the GPU time, %.
    pub share: f64,
    /// A wave64 program emulated on wave32.
    pub wave64: bool,
}

/// One PROJECTL6_GPU_TIMES period.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct GpuPeriod {
    /// Seconds.
    pub secs: f64,
    /// Frames (PresentX) in it.
    pub frames: u64,
    /// GPU ms per frame, mean.
    pub ms_mean: f64,
    /// GPU ms per frame, max.
    pub ms_max: f64,
    /// GPU ms in all.
    pub ms_total: f64,
    /// No PresentX in the period: per-frame values are per period.
    pub no_present: bool,
    /// class -> (ms per frame, share %).
    pub classes: BTreeMap<String, (f64, f64)>,
    /// The emulated wave64 programs: ms per frame, share %, calls per frame.
    pub wave64: Option<(f64, f64, f64)>,
    /// The most expensive pipelines.
    pub top: Vec<TopPipe>,
}

impl GpuPeriod {
    /// Frames were finished in it (with 0 or 1 the per-frame values are per period).
    pub fn has_frames(&self) -> bool {
        self.frames >= 2 && !self.no_present
    }
}

/// One PROJECTL6_FRAME_TIMES period: the CPU side of a frame, ms per frame.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct FramePeriod {
    /// Seconds.
    pub secs: f64,
    /// Frames.
    pub frames: u64,
    /// Wall ms per frame, mean.
    pub wall_mean: f64,
    /// Wall ms per frame, max.
    pub wall_max: f64,
    /// The buckets by key (`ecl_ms`, `heap_copy_ms`, ...).
    pub ms: BTreeMap<String, f64>,
    /// ExecuteCommandLists calls per frame.
    pub ecl_calls: f64,
    /// The longest ExecuteCommandLists, ms.
    pub ecl_max: f64,
    /// The other numbers (`write_faults_per_frame`, `submits_per_frame`, ...).
    pub counts: BTreeMap<String, f64>,
}

/// The CPU bar's segments: key in PROJECTL6_FRAME_TIMES, the parts of `ecl_ms` (the rest of ecl is its own segment).
pub const ECL_PARTS: [&str; 9] = [
    "heap_copy_ms",
    "heap_wait_ms",
    "prebuild_gfx_ms",
    "room_ms",
    "prebuild_cs_ms",
    "prepare_ms",
    "tracker_ms",
    "record_ms",
    "submit_ms",
];

/// The presenting thread's parts (newer runtimes): they add up to the wall time of a frame.
const PRESENT_THREAD: [(&str, &str); 4] = [
    ("ecl_pt", "ecl_on_present_thread_ms"),
    ("outside_pt", "outside_on_present_thread_ms"),
    ("present", "present_ms"),
    ("latency", "latency_ms"),
];

/// Keys with their own rows (not stacked, not in the all-threads list).
pub const OWN_ROWS: [&str; 4] = ["variant_wait_in_ecl_ms", "variant_wait_outside_ecl_ms", "capture_ms", "dump_ms"];

/// The CPU bar of one period: parts that add up to the wall time.
#[derive(Clone, Debug, PartialEq)]
pub struct CpuBar {
    /// (key, ms per frame); the last is the unmeasured rest (`unmeasured`).
    pub parts: Vec<(&'static str, f64)>,
    /// The measured parts were sums over threads past the wall time: drawn scaled down to it (old runtimes).
    pub scaled: bool,
    /// From the presenting thread's own split (newer runtimes).
    pub thread_split: bool,
}

impl FramePeriod {
    /// The newer runtime's presenting-thread split is in the line.
    pub fn has_thread_split(&self) -> bool {
        self.ms.contains_key("ecl_on_present_thread_ms")
    }

    /// The bar: the measured parts and the rest up to the wall time ("oyunun kendi süresi / bekleme"), so it
    /// always adds up to `wall_mean`.
    pub fn bar(&self) -> CpuBar {
        let split = self.has_thread_split();
        let mut parts: Vec<(&'static str, f64)> = if split {
            PRESENT_THREAD.iter().map(|(n, k)| (*n, self.get(k).max(0.0))).collect()
        } else {
            self.segments()
        };
        let sum: f64 = parts.iter().map(|p| p.1).sum();
        let wall = self.wall_mean.max(0.0);
        let mut scaled = false;
        if sum > wall && sum > 0.0 {
            // Old runtimes: the buckets are sums over all threads.
            let f = wall / sum;
            for p in &mut parts {
                p.1 *= f;
            }
            scaled = true;
        }
        let rest = (wall - parts.iter().map(|p| p.1).sum::<f64>()).max(0.0);
        parts.push(("unmeasured", rest));
        CpuBar { parts, scaled, thread_split: split }
    }

    /// The all-thread sums (not stacked: they can pass the frame time): every `_ms` key the bar and the own rows do
    /// not use, largest first.
    pub fn thread_sums(&self) -> Vec<(&str, f64)> {
        let used: Vec<&str> = if self.has_thread_split() {
            PRESENT_THREAD.iter().map(|x| x.1).chain(["unaccounted_ms"]).collect()
        } else {
            ["ecl_ms", "present_ms", "latency_ms"].into_iter().chain(ECL_PARTS).collect()
        };
        let mut v: Vec<(&str, f64)> = self
            .ms
            .iter()
            .filter(|(k, _)| !used.contains(&k.as_str()) && !OWN_ROWS.contains(&k.as_str()))
            .map(|(k, v)| (k.as_str(), *v))
            .collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }


    /// A bucket, ms per frame.
    pub fn get(&self, k: &str) -> f64 {
        self.ms.get(k).copied().unwrap_or(0.0)
    }

    /// The CPU segments (key, ms per frame): the ECL parts grouped as the panel shows them, the rest of ECL,
    /// present, latency.
    pub fn segments(&self) -> Vec<(&'static str, f64)> {
        let parts: f64 = ECL_PARTS.iter().map(|k| self.get(k)).sum();
        vec![
            ("ecl_rest", (self.get("ecl_ms") - parts).max(0.0)),
            ("heap_copy", self.get("heap_copy_ms")),
            ("heap_wait", self.get("heap_wait_ms")),
            ("prebuild", self.get("prebuild_gfx_ms") + self.get("room_ms") + self.get("prebuild_cs_ms") + self.get("prepare_ms") + self.get("tracker_ms")),
            ("record", self.get("record_ms")),
            ("submit", self.get("submit_ms")),
            ("present", self.get("present_ms")),
            ("latency", self.get("latency_ms")),
        ]
    }
}

/// PROJECTL6_GPU_SLOW: a command buffer running long.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct GpuSlow {
    /// The frame.
    pub frame: u64,
    /// ms it has been executing.
    pub executing_ms: f64,
    /// Where (the crumb).
    pub at: String,
    /// Draws/dispatches after it in the buffer.
    pub after: u64,
    /// A draw (else a dispatch).
    pub draw: bool,
    /// The pipeline's program names as the log has them (`a + b`), empty when the crumb names none.
    pub names: String,
    /// The work groups its record holds now (`now X,Y,Z`).
    pub groups: Option<[u64; 3]>,
    /// PROJECTL6_INDIRECT_ARGS: the GPU had not written the indirect arguments (the group count may be stale).
    pub args_unwritten: bool,
    /// The whole line.
    pub raw: String,
}

impl GpuSlow {
    /// Parses the crumb text: `#1118142 1x12x0 draw indirect of pipeline 000002BDEE5D30D0 NAMES; its record at
    /// 0x485d7b5ce0 now 1,1,1` (other `; ...` parts may sit between).
    fn read_crumb(&mut self) {
        let at = self.at.as_str();
        self.draw = !at.contains("dispatch");
        let names: String = match at.split_once(" of pipeline ") {
            // the pipeline handle is the first word after it
            Some((_, r)) => r.split_once(' ').map_or("", |x| x.1).to_string(),
            None => at
                .split_whitespace()
                .skip_while(|w| w.starts_with('#') || (w.contains('x') && w.chars().all(|c| c.is_ascii_digit() || c == 'x')))
                .skip_while(|w| ["draw", "dispatch", "indirect", "indexed", "instanced", "mesh"].contains(w))
                .collect::<Vec<_>>()
                .join(" "),
        };
        self.names = names.split(';').next().unwrap_or("").trim().to_string();
        self.args_unwritten = at.contains("not written by the GPU");
        self.groups = after(at, " now ").and_then(|r| {
            let v: Vec<u64> = r.split(|c: char| !c.is_ascii_digit()).take_while(|x| !x.is_empty()).take(3).filter_map(|x| x.parse().ok()).collect();
            (v.len() == 3).then(|| [v[0], v[1], v[2]])
        });
    }

    /// Work groups in all.
    pub fn group_count(&self) -> Option<u64> {
        self.groups.map(|g| g[0] * g[1] * g[2])
    }
}

/// A program name for display: no folder (`libgfx/lib_ms_12985` -> `lib_ms_12985`), no leading sigil (`; % ! $ +`),
/// no `_Wrapped` (the `~N` variant stays), unknown parts (`?`) left out; parts joined by " + ". Text that is not a
/// program name (`copy buffer to image`) comes back as it is.
pub fn display_name(full: &str) -> String {
    let parts: Vec<String> = full
        .split(" + ")
        .map(str::trim)
        .filter(|p| !p.is_empty() && *p != "?")
        .map(|p| {
            if p.contains(' ') {
                return p.to_string();
            }
            let p = p.rsplit('/').next().unwrap_or(p);
            let p = p.trim_start_matches([';', '%', '!', '$', '+']);
            p.replace("_Wrapped", "")
        })
        .collect();
    if parts.is_empty() {
        full.to_string()
    } else {
        parts.join(" + ")
    }
}

/// A span of the command buffer in flight at the device loss.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct LostSpan {
    /// The pipeline.
    pub name: String,
    /// Its class.
    pub class: String,
    /// ms.
    pub ms: f64,
    /// Calls.
    pub calls: u64,
}

/// PROJECTL6_FAULT_KIND.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultKind {
    /// A data address is named.
    Address,
    /// The TDR pattern.
    Timeout,
    /// Probably a timeout.
    ProbablyTimeout,
    /// No addresses.
    Unknown,
}

/// The registry's TDR values (`None`: not read); each `(value, is the OS default)`.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Tdr {
    /// TdrDelay, s.
    pub delay: Option<(f64, bool)>,
    /// TdrDdiDelay, s.
    pub ddi_delay: Option<(f64, bool)>,
    /// TdrLevel.
    pub level: Option<(f64, bool)>,
    /// TdrLimitCount.
    pub limit_count: Option<(f64, bool)>,
    /// TdrLimitTime, s.
    pub limit_time: Option<(f64, bool)>,
}

/// `<n>`, `<n> s`, `default(<n>)` or `default(<n> s)`.
fn tdr_value(v: &str) -> Option<(f64, bool)> {
    let unit = |x: &str| parse_f(x.trim().trim_end_matches(" s").trim_end_matches('s'));
    match v.strip_prefix("default(") {
        Some(d) => unit(d.trim_end_matches(')')).map(|x| (x, true)),
        None => unit(v).map(|x| (x, false)),
    }
}

/// A witness site (a redirected access the shaders reported).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct WitnessSite {
    /// The access: read or write.
    pub write: bool,
    /// The last VA.
    pub va: String,
    /// Hits over the run (the last line's count).
    pub hits: u64,
    /// Why it was redirected.
    pub why: String,
}

/// The timing / system state.
#[derive(Clone, Debug, Default)]
pub struct GpuTimes {
    /// PROJECTL6_GPU_TIMES on (its startup line).
    pub on: Option<bool>,
    /// The period being read (its top/class lines follow its first line).
    pub cur: Option<GpuPeriod>,
    /// The last complete period.
    pub last: Option<GpuPeriod>,
    /// The last complete period in which frames were finished (2 or more).
    pub last_framed: Option<GpuPeriod>,
    /// The last PROJECTL6_FRAME_TIMES period.
    pub frame: Option<FramePeriod>,
    /// The last PROJECTL6_GPU_SLOW line.
    pub slow: Option<GpuSlow>,
    /// PROJECTL6_SUBMIT_SPLIT: splits, per frame, not split for want of room.
    pub split: Option<(u64, f64, u64)>,
    /// PROJECTL6_PIPELINE_WAIT_BUDGET: skipped draws, the names with counts.
    pub wait_budget: Option<(u64, Vec<(String, u64)>)>,
    /// "at device loss": its fields as the log has them.
    pub at_loss: Option<String>,
    /// "lost span" lines.
    pub lost_spans: Vec<LostSpan>,
    /// PROJECTL6_FAULT_KIND: kind, data addresses, ip addresses.
    pub fault_kind: Option<(FaultKind, u64, u64)>,
    /// PROJECTL6_TDR.
    pub tdr: Option<Tdr>,
    /// PROJECTL6_PREEMPTION: adapter, graphics, compute.
    pub preemption: Option<(String, String, String)>,
    /// PROJECTL6_MESH_PROPS: the fields.
    pub mesh_props: Vec<(String, String)>,
    /// PROJECTL6_WITNESS: module -> pc -> site.
    pub witness: BTreeMap<String, BTreeMap<String, WitnessSite>>,
    /// PROJECTL6_VA_PAGE_MAP: pages backed, set, cleared; buffers mapped, unmapped.
    pub page_map: Option<(u64, u64, u64, u64, u64)>,
    /// PROJECTL6_VA_PAGE_MAP: the startup / fault lines (their own words).
    pub page_map_notes: Vec<String>,
    /// "this run compiled N pipelines in-game": n, graphics, compute.
    pub ingame: Option<(u64, u64, u64)>,
}

impl GpuTimes {
    /// The period to show: the last complete one, else the one being read.
    pub fn period(&self) -> Option<&GpuPeriod> {
        self.last.as_ref().or(self.cur.as_ref())
    }

    /// Ends the period being read.
    fn close_period(&mut self) {
        if let Some(c) = self.cur.take() {
            if c.has_frames() {
                self.last_framed = Some(c.clone());
            }
            self.last = Some(c);
        }
    }

    /// The mesh props' preferred workgroup invocations.
    pub fn mesh_preferred(&self) -> Option<&str> {
        self.mesh_props.iter().find(|(k, _)| k == "maxPreferredMeshWorkGroupInvocations").map(|x| x.1.as_str())
    }

    /// Feeds one line; true when it was one of these.
    pub fn feed(&mut self, line: &str) -> bool {
        if let Some(r) = after(line, "PROJECTL6_GPU_TIMES over ") {
            let f = fields(r);
            let p = GpuPeriod {
                secs: num_before(f[0], " s:").unwrap_or(0.0),
                frames: num_after(f[0], "frames ").unwrap_or(0.0) as u64,
                ms_mean: field(&f, "gpu_ms_per_frame_mean").unwrap_or(0.0),
                ms_max: field(&f, "gpu_ms_per_frame_max").unwrap_or(0.0),
                ms_total: field(&f, "gpu_ms_total").unwrap_or(0.0),
                no_present: r.contains("no PresentX in the period"),
                ..GpuPeriod::default()
            };
            self.close_period();
            self.cur = Some(p);
        } else if let Some(r) = after(line, "PROJECTL6_GPU_TIMES top ") {
            let f = fields(r);
            let t = TopPipe {
                rank: parse_f(f[0]).unwrap_or(0.0) as u32,
                name: f.get(1).copied().unwrap_or("").to_string(),
                class: field_text(&f, "class").unwrap_or("").to_string(),
                total_ms: field(&f, "total_ms").unwrap_or(0.0),
                ms_per_frame: field(&f, "ms_per_frame").unwrap_or(0.0),
                calls_per_frame: field(&f, "calls_per_frame").unwrap_or(0.0),
                max_span_ms: field(&f, "max_span_ms").unwrap_or(0.0),
                share: field(&f, "share").unwrap_or(0.0),
                wave64: field(&f, "wave64_emulated").unwrap_or(0.0) != 0.0,
            };
            if let Some(c) = &mut self.cur {
                c.top.push(t);
            }
        } else if let Some(r) = after(line, "PROJECTL6_GPU_TIMES class ") {
            let f = fields(r);
            let ms = field(&f, "ms_per_frame").unwrap_or(0.0);
            let share = field(&f, "share").unwrap_or(0.0);
            if let Some(c) = &mut self.cur {
                if f[0] == "wave64_emulated" {
                    c.wave64 = Some((ms, share, field(&f, "calls_per_frame").unwrap_or(0.0)));
                } else {
                    c.classes.insert(f[0].to_string(), (ms, share));
                }
            }
            // The wave64 line ends a period's block.
            if f[0] == "wave64_emulated" {
                self.close_period();
            }
        } else if let Some(r) = after(line, "PROJECTL6_GPU_TIMES at device loss") {
            self.at_loss = Some(r.trim_start_matches([' ', '|', ':']).to_string());
        } else if let Some(r) = after(line, "PROJECTL6_GPU_TIMES lost span | ") {
            let f = fields(r);
            // cb <ptr> | #j | name | class c | ms f | calls n
            if self.lost_spans.len() >= 64 {
                return true;
            }
            self.lost_spans.push(LostSpan {
                name: f.get(2).copied().unwrap_or("").to_string(),
                class: field_text(&f, "class").unwrap_or("").to_string(),
                ms: field(&f, "ms").unwrap_or(0.0),
                calls: field(&f, "calls").unwrap_or(0.0) as u64,
            });
        } else if let Some(r) = after(line, "PROJECTL6_GPU_TIMES: ") {
            if r.starts_with("on") || r.starts_with("off") {
                self.on = Some(r.starts_with("on"));
            }
        } else if line.contains("PROJECTL6_GPU_TIMES frame ") {
            // verbose per-frame lines: not shown
        } else if let Some(r) = after(line, "PROJECTL6_FRAME_TIMES over ") {
            let f = fields(r);
            let mut p = FramePeriod {
                secs: num_before(f[0], " s:").unwrap_or(0.0),
                frames: num_after(f[0], "frames ").unwrap_or(0.0) as u64,
                wall_mean: field(&f, "wall_ms_per_frame_mean").unwrap_or(0.0),
                wall_max: field(&f, "wall_ms_per_frame_max").unwrap_or(0.0),
                ecl_calls: field(&f, "ecl_calls_per_frame").unwrap_or(0.0),
                ecl_max: field(&f, "ecl_max_ms").unwrap_or(0.0),
                ..FramePeriod::default()
            };
            for x in &f[1..] {
                if let Some((k, v)) = x.split_once(' ') {
                    if k.ends_with("_ms") && !k.starts_with("wall_") && k != "ecl_max_ms" {
                        if let Some(v) = parse_f(v) {
                            p.ms.insert(k.to_string(), v);
                        }
                    } else if !k.starts_with("wall_") && !k.ends_with("_ms") {
                        if let Some(v) = parse_f(v) {
                            p.counts.insert(k.to_string(), v);
                        }
                    }
                }
            }
            self.frame = Some(p);
        } else if let Some(r) = after(line, "PROJECTL6_GPU_SLOW | ") {
            let f = fields(r);
            let mut s = GpuSlow {
                frame: field(&f, "frame").unwrap_or(0.0) as u64,
                executing_ms: field(&f, "executing_ms").unwrap_or(0.0),
                at: field_text(&f, "in").unwrap_or("").to_string(),
                after: field(&f, "draws_dispatches_after_it").unwrap_or(0.0) as u64,
                raw: line.trim().to_string(),
                ..GpuSlow::default()
            };
            s.read_crumb();
            self.slow = Some(s);
        } else if let Some(r) = after(line, "PROJECTL6_SUBMIT_SPLIT over ") {
            let f = fields(r);
            let splits = f[0].rsplit_once("splits ").and_then(|x| parse_f(x.1)).unwrap_or(0.0) as u64;
            self.split = Some((splits, field(&f, "splits_per_frame").unwrap_or(0.0), field(&f, "not_split_no_room").unwrap_or(0.0) as u64));
        } else if let Some(r) = after(line, "PROJECTL6_PIPELINE_WAIT_BUDGET over ") {
            let f = fields(r);
            let skipped = num_after(f[0], "skipped_draws ").unwrap_or(0.0) as u64;
            let names = f[1..]
                .iter()
                .filter_map(|x| x.split_once(" = ").map(|(n, c)| (n.trim().to_string(), parse_f(c).unwrap_or(0.0) as u64)))
                .collect();
            self.wait_budget = Some((skipped, names));
        } else if let Some(r) = after(line, "PROJECTL6_FAULT_KIND: ") {
            let f = fields(r);
            let k = if f[0].starts_with("address fault") {
                FaultKind::Address
            } else if f[0].starts_with("timeout") {
                FaultKind::Timeout
            } else if f[0].starts_with("probably a timeout") {
                FaultKind::ProbablyTimeout
            } else {
                FaultKind::Unknown
            };
            self.fault_kind = Some((k, field(&f, "data_addresses").unwrap_or(0.0) as u64, field(&f, "ip_addresses").unwrap_or(0.0) as u64));
        } else if let Some(r) = after(line, "PROJECTL6_TDR: ") {
            let f = fields(r.split(" (HKLM").next().unwrap_or(r));
            let v = |k: &str| field_text(&f, k).and_then(tdr_value);
            self.tdr = Some(Tdr {
                delay: v("TdrDelay"),
                ddi_delay: v("TdrDdiDelay"),
                level: v("TdrLevel"),
                limit_count: v("TdrLimitCount"),
                limit_time: v("TdrLimitTime"),
            });
        } else if let Some(r) = after(line, "PROJECTL6_PREEMPTION: ") {
            let f = fields(r);
            let g = field_text(&f, "graphics").unwrap_or("").to_string();
            let c = field_text(&f, "compute").unwrap_or("").to_string();
            self.preemption = Some((f[0].to_string(), g, c));
        } else if let Some(r) = after(line, "PROJECTL6_MESH_PROPS: ") {
            self.mesh_props = fields(r)
                .iter()
                .filter_map(|x| x.split_once(' ').map(|(k, v)| (k.to_string(), v.to_string())))
                .collect();
        } else if let Some(r) = after(line, "PROJECTL6_WITNESS: ") {
            // `<name> (module 0x..) site #pc 0x.. (base from sN) read VA 0x.. (VA48 .., page ..): redirected (why);
            // h hits this period, H hits over P periods (...)`
            let Some((name, rest)) = r.split_once(" (module 0x") else {
                return true; // "on, ring of 256 records ..."
            };
            let pc = after(rest, "site #pc ").and_then(|x| x.split(' ').next()).unwrap_or("?").to_string();
            let write = rest.contains(") write VA ");
            let va = after(rest, " VA ").and_then(|x| x.split(' ').next()).unwrap_or("").to_string();
            let why = after(rest, "redirected (").and_then(|x| x.split(')').next()).unwrap_or("").to_string();
            let hits = num_before(rest, " hits over").unwrap_or(0.0) as u64;
            // `name` may carry a "when" word after the module name.
            let module = match name.find('>') {
                Some(i) if name.starts_with('<') => name[..=i].to_string(),
                _ => name.split(' ').next().unwrap_or(name).to_string(),
            };
            self.witness.entry(module).or_default().insert(pc, WitnessSite { write, va, hits, why });
        } else if let Some(r) = after(line, "PROJECTL6_VA_PAGE_MAP: ") {
            if let Some(backed) = num_before(r, " pages backed now") {
                let set = num_after(r, "now (").unwrap_or(0.0) as u64;
                let cleared = num_before(r, " cleared in all").unwrap_or(0.0) as u64;
                let mapped = num_before(r, " buffers mapped").unwrap_or(0.0) as u64;
                let unmapped = num_before(r, " unmapped").unwrap_or(0.0) as u64;
                self.page_map = Some((backed as u64, set, cleared, mapped, unmapped));
            } else if self.page_map_notes.len() < 8 {
                self.page_map_notes.push(r.trim().to_string());
            }
        } else if let Some(r) = after(line, "pso: this run compiled ") {
            let n = num_before(r, " pipelines in-game").unwrap_or(0.0) as u64;
            let g = num_after(r, "(graphics ").unwrap_or(0.0) as u64;
            let c = num_after(r, "; compute ").unwrap_or(0.0) as u64;
            self.ingame = Some((n, g, c));
        } else {
            return false;
        }
        true
    }

    /// The witness modules: name, sites, hits (most hits first).
    pub fn witness_groups(&self) -> Vec<(String, usize, u64)> {
        let mut v: Vec<_> = self.witness.iter().map(|(m, s)| (m.clone(), s.len(), s.values().map(|x| x.hits).sum::<u64>())).collect();
        v.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(lines: &[&str]) -> GpuTimes {
        let mut g = GpuTimes::default();
        for l in lines {
            assert!(g.feed(l), "not recognised: {l}");
        }
        g
    }

    #[test]
    fn gpu_times_period() {
        let g = feed(&[
            "[rt] vulkan: PROJECTL6_GPU_TIMES: on (mode 1, 2048 queries per command buffer, 2 of 3 queue families timed, 1.0 ns per tick, report every 5 s); PROJECTL6_SUBMIT_SPLIT off; PROJECTL6_GPU_SLOW_MS 1500",
            "[rt] vulkan: PROJECTL6_GPU_TIMES over 5.0 s: frames 120 | gpu_ms_per_frame_mean 28.40 | gpu_ms_per_frame_max 61.20 | gpu_ms_total 3408.00 | spans 50000 | command_buffers 600 | overflowed 0 | unread_spans 0",
            "[rt] vulkan: PROJECTL6_GPU_TIMES top 1 | libgfx/lib_ms_11826 + libgfx/lib_ps_11825 | class mesh | total_ms 1200.00 | ms_per_frame 10.00 | calls_per_frame 3.00 | max_span_ms 8.10 | share 35.2% | wave64_emulated 1",
            "[rt] vulkan: PROJECTL6_GPU_TIMES top 2 | lib/lib_cs_01230 | class compute | total_ms 240.00 | ms_per_frame 2.00 | calls_per_frame 40.00 | max_span_ms 0.40 | share 7.0% | wave64_emulated 0",
            "[rt] vulkan: PROJECTL6_GPU_TIMES class mesh | total_ms 1800.00 | ms_per_frame 15.00 | share 52.8%",
            "[rt] vulkan: PROJECTL6_GPU_TIMES class compute | total_ms 900.00 | ms_per_frame 7.50 | share 26.4%",
            "[rt] vulkan: PROJECTL6_GPU_TIMES class wave64_emulated | total_ms 1300.00 | ms_per_frame 10.83 | share 38.1% | calls_per_frame 5.00",
        ]);
        assert_eq!(g.on, Some(true));
        assert!(g.cur.is_none(), "the wave64 line closes the period");
        let p = g.period().unwrap();
        assert_eq!((p.frames, p.ms_mean, p.ms_max), (120, 28.4, 61.2));
        assert_eq!(p.top.len(), 2);
        assert_eq!(p.top[0].name, "libgfx/lib_ms_11826 + libgfx/lib_ps_11825");
        assert_eq!((p.top[0].class.as_str(), p.top[0].ms_per_frame, p.top[0].calls_per_frame, p.top[0].max_span_ms, p.top[0].share, p.top[0].wave64), ("mesh", 10.0, 3.0, 8.1, 35.2, true));
        assert!(!p.top[1].wave64);
        assert_eq!(p.classes.get("mesh"), Some(&(15.0, 52.8)));
        assert_eq!(p.wave64, Some((10.83, 38.1, 5.0)));
        // The next period's first line closes this one.
        let mut g = g;
        g.feed("[rt] vulkan: PROJECTL6_GPU_TIMES over 5.0 s: frames 0 | gpu_ms_per_frame_mean 900.00 | gpu_ms_per_frame_max 900.00 | gpu_ms_total 900.00 | spans 10 | command_buffers 2 | overflowed 0 | unread_spans 0 | no PresentX in the period: per-frame values are per period");
        assert_eq!(g.period().unwrap().frames, 120);
        assert!(g.cur.as_ref().unwrap().no_present);
        assert!(g.feed("[rt] vulkan: PROJECTL6_GPU_TIMES frame 812 | gpu_ms 30.10 | command_buffers 5"));
        // A period without finished frames (the device loss) closes; the framed one stays for comparison.
        g.feed("[rt] vulkan: PROJECTL6_GPU_TIMES class wave64_emulated | total_ms 0.00 | ms_per_frame 0.00 | share 0.0% | calls_per_frame 0.0");
        assert_eq!(g.period().unwrap().frames, 0);
        assert_eq!(g.last_framed.as_ref().unwrap().frames, 120);
    }

    #[test]
    fn frame_times() {
        let g = feed(&["[rt] d3d12: PROJECTL6_FRAME_TIMES over 5.0 s: frames 120 | wall_ms_per_frame_mean 33.40 | wall_ms_per_frame_max 70.00 | ecl_ms 20.00 | heap_copy_ms 3.00 | heap_wait_ms 1.00 | prebuild_gfx_ms 2.00 | room_ms 0.50 | prebuild_cs_ms 0.50 | prepare_ms 1.00 | tracker_ms 1.00 | record_ms 6.00 | submit_ms 2.00 | present_ms 1.50 | latency_ms 4.00 | ecl_calls_per_frame 12.00 | ecl_max_ms 9.00"]);
        let f = g.frame.unwrap();
        assert_eq!((f.frames, f.wall_mean, f.wall_max, f.ecl_calls, f.ecl_max), (120, 33.4, 70.0, 12.0, 9.0));
        assert_eq!(f.get("record_ms"), 6.0);
        assert!(!f.ms.contains_key("ecl_max_ms") && !f.ms.contains_key("wall_ms_per_frame_mean"));
        let s = f.segments();
        assert_eq!(s[0], ("ecl_rest", 3.0));
        assert_eq!(s[3], ("prebuild", 5.0));
        assert_eq!(s[7], ("latency", 4.0));
    }

    #[test]
    fn slow_split_budget() {
        let g = feed(&[
            "[rt] vulkan: PROJECTL6_GPU_SLOW | cb 000001A2B3C4D5E0 | frame 812 | executing_ms 1536 | in draw indirect libgfx/lib_ms_11826 + libgfx/lib_ps_11825 | draws_dispatches_after_it 14 | recorded 230",
            "[rt] vulkan: PROJECTL6_SUBMIT_SPLIT over 5.0 s: splits 240 | splits_per_frame 2.00 | not_split_no_room 3",
            "[rt] vulkan: PROJECTL6_PIPELINE_WAIT_BUDGET over 5.0 s: skipped_draws 17 | libgfx/lib_ms_13679 = 12 | rect-list geometry = 5",
        ]);
        let s = g.slow.unwrap();
        assert_eq!((s.frame, s.executing_ms, s.after), (812, 1536.0, 14));
        assert_eq!(s.at, "draw indirect libgfx/lib_ms_11826 + libgfx/lib_ps_11825");
        assert_eq!(g.split, Some((240, 2.0, 3)));
        assert_eq!(g.wait_budget, Some((17, vec![("libgfx/lib_ms_13679".into(), 12), ("rect-list geometry".into(), 5)])));
    }

    #[test]
    fn device_loss_lines() {
        let g = feed(&[
            "[rt] vulkan: PROJECTL6_GPU_TIMES at device loss | cb 000001A2B3C4D5E0 | frame 812 | submitted | spans 40 | resolved 12 | resolved_ms 2050.40 | began_not_ended #13 libgfx/lib_ms_11826 (3 calls)",
            "[rt] vulkan: PROJECTL6_GPU_TIMES lost span | cb 000001A2B3C4D5E0 | #13 | libgfx/lib_ms_11826 + libgfx/lib_ps_11825 | class mesh | ms 2001.20 | calls 3",
            "[rt] vulkan: PROJECTL6_FAULT_KIND: timeout (TDR pattern: many instruction-pointer addresses, no data address) | data_addresses 0 | ip_addresses 9",
        ]);
        assert!(g.at_loss.as_deref().unwrap().starts_with("cb 000001A2B3C4D5E0 | frame 812"));
        assert_eq!(g.lost_spans, vec![LostSpan { name: "libgfx/lib_ms_11826 + libgfx/lib_ps_11825".into(), class: "mesh".into(), ms: 2001.2, calls: 3 }]);
        assert_eq!(g.fault_kind, Some((FaultKind::Timeout, 0, 9)));
        let g = feed(&["[rt] vulkan: PROJECTL6_FAULT_KIND: address fault (a data address is named) | data_addresses 1 | ip_addresses 1"]);
        assert_eq!(g.fault_kind, Some((FaultKind::Address, 1, 1)));
        let g = feed(&["[rt] vulkan: PROJECTL6_FAULT_KIND: probably a timeout (2 instruction-pointer addresses) | data_addresses 0 | ip_addresses 2"]);
        assert_eq!(g.fault_kind.unwrap().0, FaultKind::ProbablyTimeout);
        let g = feed(&["[rt] vulkan: PROJECTL6_FAULT_KIND: unknown (no addresses) | data_addresses 0 | ip_addresses 0"]);
        assert_eq!(g.fault_kind.unwrap().0, FaultKind::Unknown);
    }

    #[test]
    fn system_lines() {
        let g = feed(&[
            "[rt] d3d12: PROJECTL6_TDR: TdrDelay default(2) | TdrDdiDelay default(5) | TdrLevel default(3) | TdrLimitCount 10 | TdrLimitTime default(60) (HKLM\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers, read only)",
            "[rt] d3d12: PROJECTL6_PREEMPTION: NVIDIA GeForce RTX 4060 Laptop GPU | graphics pixel (3) | compute dispatch (1)",
            "[rt] d3d12: PROJECTL6_MESH_PROPS: maxPreferredMeshWorkGroupInvocations 32 | maxMeshWorkGroupInvocations 128 | maxMeshSharedMemorySize 28672 | maxMeshOutputVertices 256 | maxMeshOutputPrimitives 256 | maxMeshOutputMemorySize 32768 | prefersLocalInvocationVertexOutput 0 | prefersLocalInvocationPrimitiveOutput 0 | prefersCompactVertexOutput 0 | prefersCompactPrimitiveOutput 0 | subgroupSize 32",
        ]);
        let t = g.tdr.clone().unwrap();
        assert_eq!(t.delay, Some((2.0, true)));
        assert_eq!(t.limit_count, Some((10.0, false)));
        assert_eq!(t.limit_time, Some((60.0, true)));
        assert_eq!(g.preemption, Some(("NVIDIA GeForce RTX 4060 Laptop GPU".into(), "pixel (3)".into(), "dispatch (1)".into())));
        assert_eq!(g.mesh_preferred(), Some("32"));
        assert_eq!(g.mesh_props.len(), 11);
        // The real line has units in it (precompile.log of 2026-11-29).
        let g = feed(&["[rt] d3d12: PROJECTL6_TDR: TdrDelay default(2 s) | TdrDdiDelay default(5 s) | TdrLevel default(3) | TdrLimitCount default(5) | TdrLimitTime default(60 s) (HKLM, read only)"]);
        let t = g.tdr.unwrap();
        assert_eq!((t.delay, t.ddi_delay, t.level, t.limit_count, t.limit_time), (Some((2.0, true)), Some((5.0, true)), Some((3.0, true)), Some((5.0, true)), Some((60.0, true))));
        let g = feed(&["[rt] d3d12: PROJECTL6_TDR: TdrDelay 8 s | TdrDdiDelay default(5 s) | TdrLevel default(3) | TdrLimitCount default(5) | TdrLimitTime default(60 s) (HKLM, read only)"]);
        assert_eq!(g.tdr.unwrap().delay, Some((8.0, false)));
    }

    #[test]
    fn witness_page_map_ingame() {
        let g = feed(&[
            "[rt] d3d12: PROJECTL6_WITNESS: on, ring of 256 records at device 0x7f0000",
            "[rt] d3d12: PROJECTL6_WITNESS: libgfx/lib_ms_11649 (module 0x1a2b3c4d) site #pc 0x1f4 (base from s4) read VA 0x2b832001c (VA48 0x2b832001c, page 0x2b832): redirected (page not backed); 3 hits this period, 7 hits over 2 periods (7 page not backed, 0 outside the bands)",
            "[rt] d3d12: PROJECTL6_WITNESS: libgfx/lib_ms_11649 (module 0x1a2b3c4d) site #pc 0x200 (base from s4) write VA 0x2b8320040 (VA48 0x2b8320040, page 0x2b832): redirected (page not backed); 1 hits this period, 1 hits over 1 periods (1 page not backed, 0 outside the bands)",
            "[rt] d3d12: PROJECTL6_WITNESS: lib/lib_cs_01230 (module 0x0badf00d) site #pc 0x80 (base register unknown) read VA 0x99990000 (VA48 0x99990000, page 0x9999): redirected (outside the arena, window and bands); 64 hits this period (capped), 900 hits over 9 periods (0 page not backed, 900 outside the bands)",
            "[rt] d3d12: PROJECTL6_VA_PAGE_MAP: on, 1048576 pages (64 GiB of VA) per band, 256 KiB at device 0x7e0000",
            "[rt] d3d12: PROJECTL6_VA_PAGE_MAP: 5123 pages backed now (6000 set, 877 cleared in all); 410 buffers mapped, 52 unmapped; low map 0x200d, high map (unused) 0x0 (+0x100000 pages each); buffers with pages beyond the map: low 0, high 0",
            "[rt] pso: this run compiled 26 pipelines in-game (graphics 20: ms+ps 3, ms 6, vs+ps 1, rect-list 10, other 0; compute 6; no key 0); now in the journal: yes (26 yes, 0 no); listed in C:\\x\\ingame_compiled.txt",
        ]);
        let w = g.witness_groups();
        assert_eq!(w, vec![("lib/lib_cs_01230".into(), 1, 900), ("libgfx/lib_ms_11649".into(), 2, 8)]);
        let s = &g.witness["libgfx/lib_ms_11649"]["0x200"];
        assert!(s.write && s.why == "page not backed" && s.va == "0x2b8320040");
        assert_eq!(g.page_map, Some((5123, 6000, 877, 410, 52)));
        assert_eq!(g.page_map_notes.len(), 1);
        assert_eq!(g.ingame, Some((26, 20, 6)));
    }

    /// Real lines of runs 184-186.
    #[test]
    fn slow_crumbs_and_names() {
        let g = feed(&["[rt] vulkan: PROJECTL6_GPU_SLOW | cb 000002BBB47C00D0 | frame 4902 | executing_ms 12853 | in #1118142 1x12x0 draw indirect of pipeline 000002BDEE5D30D0 _MS_VS_TransformD_c5fd36bb_Wrapped~23 + %PS_DeferredTextured_c5fd36bb_Wrapped~1; its record at 0x485d7b5ce0 now 1,1,1 | draws_dispatches_after_it 1479 | recorded 1836"]);
        let s = g.slow.unwrap();
        assert!(s.draw);
        assert_eq!(s.names, "_MS_VS_TransformD_c5fd36bb_Wrapped~23 + %PS_DeferredTextured_c5fd36bb_Wrapped~1");
        assert_eq!((s.groups, s.group_count(), s.after, s.frame), (Some([1, 1, 1]), Some(1), 1479, 4902));
        assert_eq!(display_name(&s.names), "_MS_VS_TransformD_c5fd36bb~23 + PS_DeferredTextured_c5fd36bb~1");
        let g = feed(&["[rt] vulkan: PROJECTL6_GPU_SLOW | cb 000001A4471A00D0 | frame 2944 | executing_ms 1508 | in #895517 1x12x0 draw indirect of pipeline 000001A67B3390D0 libgfx/lib_ms_11467 + libgfx/lib_ps_13107; PROJECTL6_INDIRECT_ARGS: entry #1767 not written by the GPU (not reached, or reused); its record at 0x485d7b5900 now 9,1,1 | draws_dispatches_after_it 1561 | recorded 1895"]);
        let s = g.slow.unwrap();
        assert_eq!(display_name(&s.names), "lib_ms_11467 + lib_ps_13107");
        assert_eq!(s.group_count(), Some(9));
        let g = feed(&["[rt] vulkan: PROJECTL6_GPU_SLOW | cb 0 | frame 7 | executing_ms 2000 | in #5 dispatch lib/lib_cs_01726; its record at 0x10 now 4,2,1 | draws_dispatches_after_it 3 | recorded 9"]);
        let s = g.slow.unwrap();
        assert!(!s.draw);
        assert_eq!((display_name(&s.names).as_str(), s.groups), ("lib_cs_01726", Some([4, 2, 1])));
        assert_eq!(display_name("VS_Blit_6e5520d1_Wrapped + PS_BlitColour_6e5520d1_Wrapped + ?"), "VS_Blit_6e5520d1 + PS_BlitColour_6e5520d1");
        assert_eq!(display_name("$VBatchVertexEAlpha_a701d3d4_Wrapped + FVertexEAlpha_a701d3d4_Wrapped"), "VBatchVertexEAlpha_a701d3d4 + FVertexEAlpha_a701d3d4");
        assert_eq!(display_name("copy buffer to image"), "copy buffer to image");
        assert_eq!(display_name("(command buffer start: uploads, barriers before the first command)"), "(command buffer start: uploads, barriers before the first command)");
    }

    /// The CPU bar always adds up to the wall time: old lines get an unmeasured rest, newer lines use the presenting
    /// thread's split; all-thread sums are listed apart.
    #[test]
    fn cpu_bar_adds_up() {
        let close = |a: f64, b: f64| (a - b).abs() < 1e-6;
        // Run 216's kind of line (old fields): 37 ms wall, ~5 ms measured.
        let g = feed(&["[rt] d3d12: PROJECTL6_FRAME_TIMES over 5.0 s: frames 135 | wall_ms_per_frame_mean 37.28 | wall_ms_per_frame_max 414.94 | ecl_ms 1.83 | heap_copy_ms 0.40 | heap_wait_ms 0.02 | prebuild_gfx_ms 0.05 | room_ms 0.01 | prebuild_cs_ms 0.01 | prepare_ms 0.10 | tracker_ms 0.20 | record_ms 0.30 | submit_ms 1.02 | present_ms 1.12 | latency_ms 0.01 | ecl_calls_per_frame 2.0 | ecl_max_ms 9.00 | submit_lock_ms 0.21 | queue_submit_ms 1.27 | staging_ms 3.91 | submits_per_frame 213.3"]);
        let f = g.frame.unwrap();
        let b = f.bar();
        assert!(!b.thread_split && !b.scaled);
        assert!(close(b.parts.iter().map(|p| p.1).sum(), 37.28));
        let rest = b.parts.last().unwrap();
        assert_eq!(rest.0, "unmeasured");
        assert!(rest.1 > 30.0, "{rest:?}");
        let sums = f.thread_sums();
        assert_eq!(sums[0].0, "staging_ms");
        assert!(sums.iter().all(|(k, _)| *k != "ecl_ms" && *k != "present_ms"));
        assert_eq!(f.counts.get("submits_per_frame"), Some(&213.3));
        // Newer fields.
        let g = feed(&["[rt] d3d12: PROJECTL6_FRAME_TIMES over 5.0 s: frames 150 | wall_ms_per_frame_mean 33.40 | wall_ms_per_frame_max 120.00 | ecl_ms 9.00 | present_ms 1.10 | latency_ms 0.30 | ecl_calls_per_frame 2.0 | ecl_max_ms 9.00 | staging_ms 50.00 | variant_wait_in_ecl_ms 2.50 | variant_wait_outside_ecl_ms 0.50 | capture_ms 0.00 | dump_ms 0.20 | write_faults_per_frame 3.5 | ecl_on_present_thread_ms 8.00 | outside_on_present_thread_ms 4.00 | staging_on_present_thread_ms 1.00 | unaccounted_ms 20.00"]);
        let f = g.frame.unwrap();
        let b = f.bar();
        assert!(b.thread_split && !b.scaled);
        assert_eq!(b.parts.iter().map(|p| p.0).collect::<Vec<_>>(), ["ecl_pt", "outside_pt", "present", "latency", "unmeasured"]);
        assert!(close(b.parts[4].1, 20.0));
        let sums: Vec<&str> = f.thread_sums().into_iter().map(|x| x.0).collect();
        assert_eq!(sums[0], "staging_ms");
        assert!(sums.contains(&"ecl_ms") && sums.contains(&"staging_on_present_thread_ms") && !sums.contains(&"capture_ms") && !sums.contains(&"unaccounted_ms"));
        assert_eq!(f.counts.get("write_faults_per_frame"), Some(&3.5));
        // Sums past the wall time (old runtime, all threads) are drawn scaled down to it.
        let g = feed(&["[rt] d3d12: PROJECTL6_FRAME_TIMES over 5.0 s: frames 10 | wall_ms_per_frame_mean 10.00 | wall_ms_per_frame_max 20.00 | ecl_ms 30.00 | present_ms 1.00 | latency_ms 0.00"]);
        let b = g.frame.unwrap().bar();
        assert!(b.scaled && close(b.parts.iter().map(|p| p.1).sum(), 10.0));
    }

    #[test]
    fn other_lines_are_not_taken() {
        let mut g = GpuTimes::default();
        assert!(!g.feed("[rt] d3d12_xs: PresentX 61.6 calls/s over the last 5.0 s (at 2900.4 s, 12000 in all)"));
        assert!(!g.feed("[rt] vulkan: VK_ERROR_DEVICE_LOST: the GPU device was lost"));
    }
}
