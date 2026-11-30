//! The game run's log (`play.log`, the runtime's stderr under `--run`) and the game window's title.
//!
//! The run's state is an estimate: the log has no explicit menu / loading / scene markers. "Menu" and "scene" are
//! told apart by the number of draws the replay prepared so far; "compiling" by compile lines arriving while no
//! frames come; "entering a scene" by the window title counting shaders while nothing is compiled.

use super::gpu_times::{FaultKind, GpuTimes};
use super::{after, num_after, num_before, parse_u};
use crate::i18n::{num, Lang, S};
use std::collections::VecDeque;

/// Draws prepared from which the run counts as "in a scene" (the menus stay below it).
pub const SCENE_DRAWS: u64 = 16384;
/// Seconds without frames from which the run counts as waiting.
pub const WAIT_S: f64 = 10.0;
/// Lines kept after a device loss.
pub const FAULT_LINES: usize = 14;
/// Compiled pipelines kept for the list.
pub const RECENT: usize = 10;
/// History samples kept (one a second from the title, else one per 5 s rate line).
pub const HISTORY: usize = 300;
/// Words from which a compute shader counts as a giant.
pub const GIANT_WORDS: u64 = 1_000_000;
/// Seconds a compile counts as recent (for "compiling now").
pub const RECENT_COMPILE_S: f64 = 15.0;

/// What the game window's title says.
#[derive(Clone, Debug, PartialEq)]
pub enum Title {
    /// `... - 61.1 FPS (16.4 ms)`.
    Fps(f64),
    /// `... - waiting (no frame for 407 s, compiling 222 shaders)`.
    Waiting {
        /// Seconds without a frame.
        secs: f64,
        /// Shaders the runtime is compiling (or loading) for the wait.
        compiling: Option<u64>,
    },
    /// Only the name (no frame yet).
    Plain,
}

/// Reads a window title.
pub fn parse_title(t: &str) -> Title {
    let Some((_, rest)) = t.split_once(" - ") else { return Title::Plain };
    if let Some(f) = num_before(rest, " FPS") {
        return Title::Fps(f);
    }
    if let Some(w) = after(rest, "no frame for ") {
        return Title::Waiting { secs: num_before(w, " s").unwrap_or(0.0), compiling: num_after(w, "compiling ").map(|x| x as u64) };
    }
    Title::Plain
}

/// The phase of the run (for the timeline).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// No frame yet.
    Boot,
    /// Logos and menus.
    Intro,
    /// A short stop of the frames.
    Loading,
    /// The title counts shaders while nothing compiles: pipelines come from the caches.
    Entering,
    /// Pipelines being compiled while no frames come.
    Compiling,
    /// No frames for long.
    Waiting,
    /// Many draws, frames.
    Scene,
    /// The device is lost.
    DeviceLost,
}

impl Phase {
    /// Its short name in `l`.
    pub fn name(self, l: Lang) -> &'static str {
        match self {
            Phase::Boot => S::PhBoot,
            Phase::Intro => S::PhIntro,
            Phase::Loading => S::PhLoading,
            Phase::Entering => S::PhEntering,
            Phase::Compiling => S::PhCompiling,
            Phase::Waiting => S::PhWaiting,
            Phase::Scene => S::PhScene,
            Phase::DeviceLost => S::PhLost,
        }
        .t(l)
    }
}

/// What kind of device loss.
#[derive(Clone, Debug, PartialEq)]
pub enum LossKind {
    /// A read of an invalid address.
    Read(String),
    /// A write to an invalid address.
    Write(String),
    /// No address, the instruction pointers unknown: a timeout (TDR) of a long command.
    Timeout,
    /// The fault report has no address.
    NoAddress,
    /// Not known.
    Unknown,
}

/// A device loss as the log tells it.
#[derive(Clone, Debug, Default)]
pub struct DeviceLoss {
    /// The loss line and the ones after it.
    pub lines: Vec<String>,
    /// The runtime's clock then (s).
    pub at_clock: f64,
    /// Seconds into the scene then.
    pub scene_secs: Option<f64>,
    /// `N addresses` of the fault report.
    pub addresses: Option<u64>,
    /// `read invalid address 0x..`.
    pub read: Option<String>,
    /// `write invalid address 0x..`.
    pub write: Option<String>,
    /// `instruction pointer unknown address` lines.
    pub unknown_ip: u64,
    /// Where the address falls (`as a device address: ...` lines: INSIDE an import, PAST ITS END, in none).
    pub where_lines: Vec<String>,
    /// The last PROJECTL6_VA_BAND line before the loss.
    pub band: Option<String>,
    /// The oldest unfinished command after the loss (the pipeline in flight).
    pub pipeline: Option<String>,
    /// The PROJECTL6_VA_HISTORY verdict.
    pub verdict: Option<String>,
    /// The runtime's own verdict (PROJECTL6_FAULT_KIND).
    pub fault_kind: Option<FaultKind>,
    /// The fault report's "verdicts" block.
    pub verdict_lines: Vec<String>,
    /// Inside the verdicts block now.
    in_verdicts: bool,
    /// Where the data address falls (from the verdicts).
    pub place: Option<AddrPlace>,
    /// PROJECTL6_WITNESS at the fault: records in all.
    pub witness_records: Option<u64>,
}

/// Where a faulting data address falls, as the verdicts block tells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddrPlace {
    /// In a band, on a page the page map says is not backed.
    BandUnbacked,
    /// In a band.
    Band,
    /// Outside the arena and both bands.
    Outside,
}

impl DeviceLoss {
    /// The kind (the runtime's PROJECTL6_FAULT_KIND when it gave one, else an estimate from the fault report).
    pub fn kind(&self) -> LossKind {
        if let Some(a) = &self.read {
            LossKind::Read(a.clone())
        } else if let Some(a) = &self.write {
            LossKind::Write(a.clone())
        } else if matches!(self.fault_kind, Some(FaultKind::Timeout | FaultKind::ProbablyTimeout)) {
            LossKind::Timeout
        } else if self.fault_kind == Some(FaultKind::Unknown) {
            LossKind::NoAddress
        } else if self.unknown_ip >= 4 {
            LossKind::Timeout
        } else if self.addresses == Some(0) {
            LossKind::NoAddress
        } else {
            LossKind::Unknown
        }
    }

    /// Whether the address falls inside an import (`Some(true)`), only past their ends / in none (`Some(false)`).
    pub fn inside(&self) -> Option<bool> {
        if self.where_lines.is_empty() {
            return None;
        }
        Some(self.where_lines.iter().any(|l| l.contains("(INSIDE)")))
    }

    /// The pipeline's short name (`lib_ms_11826`) and whether it is a draw.
    pub fn pipeline_short(&self) -> Option<(String, bool)> {
        let p = self.pipeline.as_deref()?;
        let draw = p.starts_with("draw");
        let name = p
            .split_whitespace()
            .find(|w| w.contains('/') || w.starts_with("lib_") || w.contains("_Wrapped"))
            .map(|w| super::gpu_times::display_name(w.trim_end_matches(';')))
            .unwrap_or_else(|| p.split(" (last").next().unwrap_or(p).to_string());
        Some((name, draw))
    }

    /// The kind in words.
    pub fn kind_text(&self, l: Lang) -> String {
        match self.kind() {
            LossKind::Read(a) => S::LossRead.f(l, &[&a]),
            LossKind::Write(a) => S::LossWrite.f(l, &[&a]),
            LossKind::Timeout => S::LossTimeout.t(l).into(),
            LossKind::NoAddress => S::LossNoAddr.t(l).into(),
            LossKind::Unknown => S::LossUnknown.t(l).into(),
        }
    }

    /// The loss in plain words, no addresses: "Adres hatası: korumasız bir okuma (sayfa haritasında bağlı olmayan
    /// sayfa, bant içinde)", "Zaman aşımı".
    pub fn plain(&self, l: Lang) -> String {
        let access = match self.kind() {
            LossKind::Read(_) => S::PlainRead,
            LossKind::Write(_) => S::PlainWrite,
            LossKind::Timeout => return S::PlainTimeout.t(l).into(),
            LossKind::NoAddress | LossKind::Unknown => {
                return if self.fault_kind == Some(FaultKind::Address) { S::PlainAddress.t(l).into() } else { S::PlainUnknown.t(l).into() };
            }
        };
        let place = match self.place {
            Some(AddrPlace::BandUnbacked) => S::PlaceUnbacked.t(l),
            Some(AddrPlace::Band) => S::PlaceBand.t(l),
            Some(AddrPlace::Outside) => S::PlaceOutside.t(l),
            None => "",
        };
        let what = access.t(l);
        if place.is_empty() {
            S::PlainAddrNoPlace.f(l, &[&what])
        } else {
            S::PlainAddrPlace.f(l, &[&what, &place])
        }
    }

    /// A summary for the clipboard.
    pub fn summary(&self, l: Lang) -> String {
        let mut s = format!("{}: {}\n", S::DeviceLostTitle.t(l), self.kind_text(l));
        if let Some(p) = &self.pipeline {
            s += &format!("{}: {p}\n", S::LossPipeline.t(l));
        }
        if let Some(i) = self.inside() {
            s += &format!("{}: {}\n", S::LossWhere.t(l), if i { S::LossInside.t(l) } else { S::LossOutside.t(l) });
        }
        for w in &self.where_lines {
            s += &format!("  {}\n", w.trim());
        }
        if let Some(b) = &self.band {
            s += &format!("PROJECTL6_VA_BAND: {b}\n");
        }
        if let Some(v) = &self.verdict {
            s += &format!("PROJECTL6_VA_HISTORY: {v}\n");
        }
        if let Some(t) = self.scene_secs {
            s += &format!("{}: {}\n", S::LossSceneSecs.t(l), num(l, t, 1));
        }
        s += &format!("{}: {}\n", S::GameClock.t(l), num(l, self.at_clock, 1));
        for x in &self.lines {
            s += x;
            s.push('\n');
        }
        s
    }

    fn feed(&mut self, line: &str) {
        if self.lines.len() < FAULT_LINES {
            self.lines.push(line.to_string());
        }
        if line.contains("fault report: verdicts begin") {
            self.in_verdicts = true;
            return;
        }
        if line.contains("fault report: verdicts end") {
            self.in_verdicts = false;
            return;
        }
        if self.in_verdicts {
            if self.verdict_lines.len() < 32 {
                self.verdict_lines.push(after(line, "vulkan:").unwrap_or(line).trim().to_string());
            }
            if line.contains("NOT backed in the page map") {
                self.place = Some(AddrPlace::BandUnbacked);
            } else if line.contains("OUTSIDE the arena and both bands") {
                self.place = Some(AddrPlace::Outside);
            } else if (line.contains("is INSIDE the low band") || line.contains("is INSIDE the high band")) && self.place.is_none() {
                self.place = Some(AddrPlace::Band);
            }
        }
        if let Some(r) = after(line, "PROJECTL6_WITNESS at the fault: ") {
            self.witness_records = num_before(r, " records in all").map(|x| x as u64);
        }
        if let Some(r) = after(line, "device fault (") {
            if self.addresses.is_none() {
                self.addresses = num_before(r, " addresses").map(|x| x as u64);
            }
        } else if let Some(r) = after(line, "read invalid address ") {
            self.read.get_or_insert_with(|| r.split(' ').next().unwrap_or("").to_string());
        } else if let Some(r) = after(line, "write invalid address ") {
            self.write.get_or_insert_with(|| r.split(' ').next().unwrap_or("").to_string());
        } else if line.contains("instruction pointer unknown address") {
            self.unknown_ip += 1;
        } else if let Some(r) = after(line, "as a device address: ") {
            if self.where_lines.len() < 6 {
                self.where_lines.push(r.trim().to_string());
            }
        } else if let Some(r) = after(line, "PROJECTL6_VA_HISTORY: ") {
            if self.verdict.is_none() && (r.contains("use after free") || r.contains("nothing was bound") || r.contains("faulting address")) {
                self.verdict = Some(r.trim().to_string());
            }
        }
    }
}

/// A pipeline created in the game (most come from the driver's cache; `new`: really compiled).
#[derive(Clone, Debug, PartialEq)]
pub struct Compiled {
    /// Its name (`libgfx/lib_cs_01689`), or the driver call for graphics pipelines.
    pub name: String,
    /// Milliseconds.
    pub ms: f64,
    /// A graphics pipeline.
    pub gfx: bool,
    /// Really compiled ("pipeline creation N ms: compiled into the side cache"), not loaded from a cache.
    pub new: bool,
}

/// Compute pipelines a submission needs now and the runtime builds.
#[derive(Clone, Debug, PartialEq)]
pub struct Building {
    /// Pipelines needed.
    pub needed: u64,
    /// Threads building them.
    pub threads: u64,
    /// The first names (`; first: a, b`), when the runtime prints them.
    pub names: Vec<String>,
}

/// The state read from the log (and the title) so far.
#[derive(Clone, Debug, Default)]
pub struct PlayState {
    /// Lines parsed.
    pub lines: u64,
    /// A PresentX happened.
    pub first_present: bool,
    /// The first lit (non-black) present happened.
    pub first_lit: bool,
    /// `startup: first PresentX at N ms`.
    pub first_present_ms: Option<f64>,
    /// `startup: first non-black present at N ms`.
    pub first_lit_ms: Option<f64>,
    /// `startup: first Bink frame at N ms` (a video played).
    pub first_bink_ms: Option<f64>,
    /// The last PresentX rate (calls/s over the last 5 s).
    pub fps: Option<f64>,
    /// The runtime's clock of the last line that carries one (s).
    pub clock_s: f64,
    /// The clock of the last PresentX line with frames.
    pub last_frames_clock: Option<f64>,
    /// Driver compute pipeline calls so far (in-game compiles).
    pub compute_calls: u64,
    /// Their total ms (the runtime's count).
    pub compute_ms: f64,
    /// Of them deferred to their first use.
    pub first_use: u64,
    /// Of them giants (>= GIANT_WORDS words).
    pub compute_giants: u64,
    /// Slow graphics pipeline driver calls (`driver call: vkCreateGraphicsPipelines took`).
    pub gfx_calls: u64,
    /// Their total ms.
    pub gfx_ms: f64,
    /// Submissions that waited for graphics pipeline variants.
    pub gfx_waits: u64,
    /// Draws that waited for their pipeline variant.
    pub draw_waits: u64,
    /// compute_calls at the last line with frames.
    pub calls_at_frames: u64,
    /// Pipelines created (the startup counter lines).
    pub pipelines: u64,
    /// Draws prepared (replay counter).
    pub draws: u64,
    /// The last compiled pipelines, newest last.
    pub recent: VecDeque<Compiled>,
    /// A submission waits for compute pipelines being built.
    pub building: Option<Building>,
    /// The last such wait: ms, pipelines, slowest name, its ms.
    pub last_build_wait: Option<(f64, u64, String, f64)>,
    /// PROJECTL6_PIPELINE_PRELOAD's last status (its own words).
    pub preload: Option<String>,
    /// `pipeline caches:` main-cache hits, side-cache hits, compiled into the side cache.
    pub caches: Option<(u64, u64, u64)>,
    /// `pipeline side cache: wrote` bytes, compiled into it, found in it, in the main cache.
    pub side_write: Option<(u64, u64, u64, u64)>,
    /// PROJECTL6_WAIT_HOLD: holding now.
    pub holding: bool,
    /// Holds so far.
    pub holds: u64,
    /// PROJECTL6_HEAP_SYNC's last line (its own words).
    pub heap_sync: Option<String>,
    /// `main profile`: waiting samples, all samples.
    pub main_waiting: Option<(u64, u64)>,
    /// GPU busy % (`something in flight in P%`).
    pub gpu_busy: Option<f64>,
    /// The oldest unfinished commands by share (top 3).
    pub gpu_top: Vec<(f64, String)>,
    collect_top: bool,
    /// The game's Vulkan view of VRAM: counted, heap usage, budget (MiB).
    pub vram: Option<(f64, f64, f64)>,
    /// The process' working set and private commit (GiB).
    pub process_mem: Option<(f64, f64)>,
    /// The last two APU summaries' decoded frames.
    pub audio_frames: (Option<u64>, Option<u64>),
    /// The device loss.
    pub device_lost: Option<DeviceLoss>,
    last_band: Option<String>,
    /// The last hang dump's title.
    pub last_hang: Option<String>,
    /// Lines that look like errors.
    pub errors: u64,
    /// The timing and system lines (PROJECTL6_GPU_TIMES, PROJECTL6_FRAME_TIMES, PROJECTL6_TDR, PROJECTL6_WITNESS, ...).
    pub gt: GpuTimes,
    /// The window title now (None: no window).
    pub title: Option<Title>,
    /// The largest shader count the title showed in this wait.
    pub wait_peak: u64,
    /// The panel's clock (s), the real-compile count and the pipeline-creation count at the last title reads (for
    /// "compiling now" versus "loading from the caches").
    compile_marks: VecDeque<(f64, u64, u64)>,
    /// Really compiled pipelines so far (`pipeline creation N ms: compiled into the side cache`, or the runtime's
    /// own counts when larger).
    pub new_compiles: u64,
    /// The longest real compile, ms.
    pub new_longest_ms: f64,
    /// The last real compile: name (empty: not known), ms.
    pub new_last: Option<(String, f64)>,
    /// A real compile's ms waiting for its name (the compute line follows the creation line).
    pending_new: Option<f64>,
    /// `a submission needs` lines so far.
    pub build_events: u64,
    /// Pipeline creations still running at the last driver-call dump (`STILL RUNNING for N ms`), ms each.
    pub running_ms: Vec<f64>,
    /// Pipelines the last saved run had created in all (its last `pipeline caches:` line): the expected total.
    pub expected_pipelines: Option<u64>,
    /// fps samples (title, else the rate lines).
    pub fps_hist: VecDeque<f32>,
    title_seen: bool,
    /// Phase changes: phase, the runtime's clock (s).
    pub timeline: Vec<(Phase, f64)>,
    /// The clock when the current scene began.
    pub scene_start: Option<f64>,
    fps_sum: f64,
    fps_n: u64,
}

impl PlayState {
    /// Feeds one line.
    pub fn feed(&mut self, line: &str) {
        self.lines += 1;
        if super::level::is_error(line) {
            self.errors += 1;
        }
        if self.collect_top {
            if let Some(r) = after(line, "vulkan:") {
                let r = r.trim_start();
                if let Some((p, cmd)) = r.split_once("%  ") {
                    if let Ok(p) = p.trim().parse::<f64>() {
                        if self.gpu_top.len() < 3 {
                            self.gpu_top.push((p, cmd.trim().to_string()));
                        }
                        if let Some(d) = &mut self.device_lost {
                            if d.pipeline.is_none() {
                                d.pipeline = Some(cmd.trim().to_string());
                            }
                        }
                        return;
                    }
                }
            }
            self.collect_top = false;
        }
        if let Some(d) = &mut self.device_lost {
            d.feed(line);
        }
        if self.gt.feed(line) {
            if let (Some(d), Some(k)) = (&mut self.device_lost, self.gt.fault_kind) {
                d.fault_kind = Some(k.0);
            }
            return;
        }
        if line.contains("VK_ERROR_DEVICE_LOST") && self.device_lost.is_none() {
            self.device_lost = Some(DeviceLoss {
                lines: vec![line.to_string()],
                at_clock: self.clock_s,
                scene_secs: self.scene_start.map(|s| (self.clock_s - s).max(0.0)),
                band: self.last_band.clone(),
                fault_kind: self.gt.fault_kind.map(|k| k.0),
                ..DeviceLoss::default()
            });
            self.mark();
            return;
        }
        // The driver-call dump of a stall: `driver calls: N in all; stall at ...`, then `  #id vkCreateComputePipelines
        // at T ms (...): STILL RUNNING for N ms, tid ...` rows. The running pipeline creations are what the game waits
        // for.
        if line.starts_with("driver calls: ") && line.contains(" in all;") {
            self.running_ms.clear();
            return;
        }
        if line.starts_with("  #") && line.contains("Pipelines at ") {
            if let Some(ms) = after(line, "STILL RUNNING for ").and_then(|r| num_before(r, " ms")) {
                self.running_ms.push(ms);
            }
            return;
        }
        if let Some(rest) = after(line, "PresentX ") {
            // `61.6 calls/s over the last 5.0 s (at 2900.4 s, 3431 in all)`
            if let Some(fps) = num_before(rest, " calls/s") {
                self.first_present = true;
                self.fps = Some(fps);
                if fps >= 1.0 {
                    // Frames came: the stall dump and an older first-use wait are over.
                    self.running_ms.clear();
                    self.building = None;
                }
                if let Some(c) = num_after(rest, "(at ") {
                    self.clock_s = self.clock_s.max(c);
                    if fps >= 1.0 || self.last_frames_clock.is_none() {
                        self.last_frames_clock = Some(c);
                        self.calls_at_frames = self.compute_calls;
                    }
                }
                if !self.title_seen {
                    push_hist(&mut self.fps_hist, fps as f32);
                }
                self.mark();
                if self.phase() == Phase::Scene && fps >= 1.0 && !self.title_seen {
                    self.fps_sum += fps;
                    self.fps_n += 1;
                }
                return;
            }
        }
        if let Some(r) = after(line, "startup: first PresentX at ") {
            self.first_present = true;
            self.first_present_ms = num_before(r, " ms");
            self.mark();
        } else if let Some(r) = after(line, "startup: first non-black present at ") {
            self.first_lit = true;
            self.first_lit_ms = num_before(r, " ms");
        } else if let Some(r) = after(line, "startup: first Bink frame at ") {
            self.first_bink_ms.get_or_insert(num_before(r, " ms").unwrap_or(0.0));
        } else if let Some(rest) = after(line, "driver compute pipelines: ") {
            // `998 calls, 28857 ms total, this one 250 ms: libgfx/lib_cs_01689 (1203210 words, deferred to its
            // first use) (tid 68740)`
            if let Some(n) = parse_u(rest.split(' ').next().unwrap_or("")) {
                self.compute_calls = self.compute_calls.max(n);
            }
            if let Some(t) = num_before(rest, " ms total") {
                self.compute_ms = self.compute_ms.max(t);
            }
            if rest.contains("deferred to its first use") {
                self.first_use += 1;
            }
            let words = after(rest, " (").and_then(|w| num_before(w, " words")).unwrap_or(0.0) as u64;
            if words >= GIANT_WORDS {
                self.compute_giants += 1;
            }
            if let Some(one) = after(rest, "this one ") {
                let ms = num_before(one, " ms").unwrap_or(0.0);
                let name = after(one, ": ").and_then(|x| x.split(' ').next()).unwrap_or("?").to_string();
                // The creation line of a real compile comes just before, with the same ms.
                let new = self.pending_new.is_some_and(|p| (p - ms).abs() <= 5.0);
                if new {
                    self.pending_new = None;
                    self.new_last = Some((name.clone(), ms));
                }
                self.push_recent(Compiled { name, ms, gfx: false, new });
            }
        } else if let Some(rest) = after(line, "driver call: vkCreateGraphicsPipelines took ") {
            let ms = num_before(rest, " ms").unwrap_or(0.0);
            self.gfx_calls += 1;
            self.gfx_ms += ms;
            self.push_recent(Compiled { name: "vkCreateGraphicsPipelines".into(), ms, gfx: true, new: false });
        } else if line.contains("a submission waited ") && line.contains("graphics pipeline variants") {
            self.gfx_waits += 1;
        } else if line.contains("draw waited ") && line.contains("for its pipeline variant") {
            self.draw_waits += 1;
        } else if let Some(rest) = after(line, "a submission needs ") {
            // `11 deferred compute pipelines not built yet: building them on 8 threads; PROJECTL6_PIPELINE_PRELOAD: ...`
            let needed = parse_u(rest.split(' ').next().unwrap_or("")).unwrap_or(0);
            let threads = num_before(rest, " threads").unwrap_or(0.0) as u64;
            let names = after(rest, "; first: ")
                .map_or(Vec::new(), |x| x.split(", ").map(|n| n.trim().to_string()).filter(|n| !n.is_empty()).collect());
            self.building = Some(Building { needed, threads, names });
            self.build_events += 1;
            self.mark();
        } else if let Some(rest) = after(line, "submission waited ").filter(|r| r.contains("deferred compute pipelines needed now")) {
            // `122 ms on tid 41804 for 12 deferred compute pipelines needed now; slowest lib/lib_cs_01213 (107 ms); ...`
            let ms = num_before(rest, " ms").unwrap_or(0.0);
            let n = after(rest, " for ").and_then(|x| parse_u(x.split(' ').next().unwrap_or(""))).unwrap_or(0);
            let (slow, sms) = after(rest, "slowest ")
                .map(|x| (x.split(' ').next().unwrap_or("").to_string(), num_after(x, "(").unwrap_or(0.0)))
                .unwrap_or_default();
            if !slow.is_empty() {
                self.push_recent(Compiled { name: slow.clone(), ms: sms, gfx: false, new: false });
            }
            self.last_build_wait = Some((ms, n, slow, sms));
            self.building = None;
            self.mark();
        } else if let Some(rest) = after(line, "pipeline creation ") {
            // `15232 ms: compiled into the side cache (result 0)` (a real compile) or `924 ms: main-cache hit ...`.
            if rest.contains("ms: compiled into the side cache") {
                let ms = num_before(rest, " ms").unwrap_or(0.0);
                self.new_compiles += 1;
                self.new_longest_ms = self.new_longest_ms.max(ms);
                self.pending_new = Some(ms);
                self.new_last = Some((String::new(), ms));
                // A graphics pipeline: its driver-call line came just before.
                if let Some(c) = self.recent.back_mut().filter(|c| c.gfx && (c.ms - ms).abs() <= 5.0) {
                    c.new = true;
                    self.pending_new = None;
                }
                self.mark();
            }
        } else if let Some(rest) = after(line, "pso: this run compiled ") {
            if let Some(n) = parse_u(rest.split(' ').next().unwrap_or("")) {
                self.new_compiles = self.new_compiles.max(n);
            }
        } else if let Some(rest) = after(line, "PROJECTL6_PIPELINE_PRELOAD: ") {
            if rest.starts_with("preloaded ") || rest.starts_with("off") || rest.starts_with("no more") {
                self.preload = Some(rest.split(';').next().unwrap_or(rest).trim().to_string());
            }
        } else if let Some(rest) = after(line, "pipeline caches: ") {
            // `77 main-cache hits, 0 side-cache hits, 1 compiled into the side cache`
            let m = parse_u(rest.split(' ').next().unwrap_or("")).unwrap_or(0);
            let s = after(rest, "hits, ").and_then(|x| parse_u(x.split(' ').next().unwrap_or(""))).unwrap_or(0);
            let c = num_before(rest, " compiled into the side cache").unwrap_or(0.0) as u64;
            self.caches = Some((m, s, c));
            self.new_compiles = self.new_compiles.max(c);
        } else if let Some(rest) = after(line, "pipeline side cache: wrote ") {
            // `654792548 bytes (this run: 13 compiled into it, 0 found in it, 980 in the main cache)`
            let b = parse_u(rest.split(' ').next().unwrap_or("")).unwrap_or(0);
            let c = after(rest, "this run: ").and_then(|x| parse_u(x.split(' ').next().unwrap_or(""))).unwrap_or(0);
            let f = num_before(rest, " found in it").unwrap_or(0.0) as u64;
            let m = num_before(rest, " in the main cache").unwrap_or(0.0) as u64;
            self.side_write = Some((b, c, f, m));
        } else if let Some(rest) = after(line, "PROJECTL6_WAIT_HOLD: hold #") {
            let n = parse_u(rest.split(' ').next().unwrap_or("")).unwrap_or(0);
            self.holds = self.holds.max(n);
            if rest.contains(" started") {
                self.holding = true;
            } else if rest.contains(" ended") {
                self.holding = false;
            }
        } else if let Some(rest) = after(line, "PROJECTL6_HEAP_SYNC over ") {
            self.heap_sync = Some(rest.split(';').next().unwrap_or(rest).trim().to_string());
        } else if let Some(rest) = after(line, "main profile (") {
            // `thread 101360, at 94356250 ms): 365 samples, 193 waiting, 172 running: ...`
            let all = num_before(rest, " samples").map(|x| x as u64);
            let waiting = num_before(rest, " waiting").map(|x| x as u64);
            if let (Some(a), Some(w)) = (all, waiting) {
                self.main_waiting = Some((w, a));
            }
        } else if let Some(rest) = after(line, "GPU sample over ") {
            self.gpu_busy = num_after(rest, "in flight in ");
            self.gpu_top.clear();
            self.collect_top = rest.contains("oldest unfinished command");
        } else if let Some(rest) = after(line, "device-local: counted ") {
            // `3041.7 MiB, heap usage 3580.9 MiB, so the driver's own ... about 539.1 MiB; budget 7188.0 MiB (...)`
            let counted = num_before(rest, " MiB").unwrap_or(0.0);
            let heap = num_after(rest, "heap usage ").unwrap_or(0.0);
            let budget = num_after(rest, "budget ").unwrap_or(0.0);
            self.vram = Some((counted, heap, budget));
        } else if let Some(rest) = after(line, "process: working set ") {
            // `24.32 GiB (peak 24.41), private commit 27.02 GiB (peak 27.03)`
            let ws = num_before(rest, " GiB").unwrap_or(0.0);
            let pc = num_after(rest, "private commit ").unwrap_or(0.0);
            self.process_mem = Some((ws, pc));
        } else if let Some(rest) = after(line, "audio: APU summary") {
            if let Some(f) = num_before(rest, " frames decoded") {
                self.audio_frames = (self.audio_frames.1, Some(f as u64));
            }
        } else if let Some(rest) = after(line, "PROJECTL6_VA_BAND: ") {
            self.last_band = Some(rest.trim().to_string());
        } else if let Some(rest) = after(line, "replay: ") {
            if let Some(n) = num_before(rest, " draws prepared") {
                self.draws = self.draws.max(n as u64);
                self.mark();
            }
        } else if let Some(rest) = after(line, "===== hang dump #") {
            self.last_hang = Some(format!("#{}", rest.trim_end_matches(" =====").trim()));
            if let Some(c) = rest.rsplit_once("at ").and_then(|x| num_before(x.1, " s)")) {
                self.clock_s = self.clock_s.max(c);
            }
        } else if let Some(rest) = after(line, " shader modules at ") {
            // `startup: 2000 shader modules at 106075 ms: ... pipelines 49260 ms (1550)`
            if let Some(p) = after(rest, "pipelines ").and_then(|x| num_after(x, "(")) {
                self.pipelines = self.pipelines.max(p as u64);
            }
        }
    }

    /// The window title read at the panel's clock `now_s` (None: no window).
    pub fn set_title(&mut self, t: Option<Title>, now_s: f64) {
        if let Some(t) = &t {
            self.title_seen = true;
            match t {
                Title::Fps(f) => {
                    self.wait_peak = 0;
                    push_hist(&mut self.fps_hist, *f as f32);
                }
                Title::Waiting { compiling, .. } => {
                    self.wait_peak = self.wait_peak.max(compiling.unwrap_or(0));
                    push_hist(&mut self.fps_hist, 0.0);
                }
                Title::Plain => {}
            }
            self.compile_marks.push_back((now_s, self.compiles(), self.creations()));
            while self.compile_marks.front().is_some_and(|m| now_s - m.0 > RECENT_COMPILE_S) {
                self.compile_marks.pop_front();
            }
        }
        self.title = t;
        self.mark();
        if let (Some(Title::Fps(f)), Phase::Scene) = (&self.title, self.phase()) {
            self.fps_sum += *f;
            self.fps_n += 1;
        }
    }

    /// Real in-game compiles so far, and first-use builds a submission waited for.
    pub fn compiles(&self) -> u64 {
        self.new_compiles + self.build_events
    }

    /// Pipeline creations so far, most from the caches (compute calls, slow graphics calls, cache hits).
    pub fn creations(&self) -> u64 {
        self.compute_calls + self.gfx_calls + self.caches.map_or(0, |c| c.0 + c.1)
    }

    /// A real compile happened within the last RECENT_COMPILE_S seconds (needs title reads).
    pub fn compiling_recently(&self) -> bool {
        match (self.compile_marks.front(), self.compile_marks.back()) {
            (Some(a), Some(b)) => b.1 > a.1,
            _ => false,
        }
    }

    /// Pipelines were created (from the caches) within the last RECENT_COMPILE_S seconds (needs title reads).
    pub fn loading_recently(&self) -> bool {
        match (self.compile_marks.front(), self.compile_marks.back()) {
            (Some(a), Some(b)) => b.2 > a.2,
            _ => false,
        }
    }

    /// Pipelines loaded from the caches so far (main + side hits; else the creation count).
    pub fn cache_hits(&self) -> u64 {
        self.caches.map_or(self.compute_calls + self.gfx_calls, |c| c.0 + c.1)
    }

    /// Seconds without a frame (the title's count when there is one).
    pub fn secs_without_frame(&self) -> Option<f64> {
        match &self.title {
            Some(Title::Waiting { secs, .. }) => Some(*secs),
            Some(Title::Fps(_)) => Some(0.0),
            _ => {
                let fps = self.fps?;
                if fps >= 1.0 {
                    return Some(0.0);
                }
                Some(self.last_frames_clock.map_or(0.0, |c| (self.clock_s - c).max(0.0)))
            }
        }
    }

    /// fps now (the title's when there is one).
    pub fn fps_now(&self) -> Option<f64> {
        match &self.title {
            Some(Title::Fps(f)) => Some(*f),
            Some(Title::Waiting { .. }) => Some(0.0),
            _ => self.fps,
        }
    }

    /// Average fps since the scene began.
    pub fn fps_scene_avg(&self) -> Option<f64> {
        (self.fps_n > 0).then(|| self.fps_sum / self.fps_n as f64)
    }

    /// Whether audio is being decoded (frames grew between the last two APU summaries).
    pub fn audio_running(&self) -> Option<bool> {
        match self.audio_frames {
            (Some(a), Some(b)) => Some(b > a),
            _ => None,
        }
    }

    /// The phase now (an estimate).
    pub fn phase(&self) -> Phase {
        match self.state() {
            GameState::Boot => Phase::Boot,
            GameState::Intro { .. } => Phase::Intro,
            GameState::Loading => Phase::Loading,
            GameState::Entering { .. } => Phase::Entering,
            GameState::Compiling { .. } | GameState::FirstUseWait { .. } => Phase::Compiling,
            GameState::CacheLoading { .. } => Phase::Entering,
            GameState::Waiting { .. } => Phase::Waiting,
            GameState::Scene { .. } => Phase::Scene,
            GameState::DeviceLost { .. } => Phase::DeviceLost,
        }
    }

    fn mark(&mut self) {
        let p = self.phase();
        let prev = self.timeline.last().map(|x| x.0);
        if prev != Some(p) {
            if p == Phase::Scene && !matches!(prev, Some(Phase::Waiting | Phase::Compiling | Phase::Entering | Phase::Loading)) {
                self.scene_start = Some(self.clock_s);
                self.fps_sum = 0.0;
                self.fps_n = 0;
            }
            if self.timeline.len() >= 64 {
                self.timeline.remove(1);
            }
            self.timeline.push((p, self.clock_s));
        }
    }

    fn push_recent(&mut self, c: Compiled) {
        if self.recent.len() == RECENT {
            self.recent.pop_front();
        }
        self.recent.push_back(c);
        self.mark();
    }

    /// The run's state now (an estimate; see the module's notes).
    pub fn state(&self) -> GameState {
        if let Some(d) = &self.device_lost {
            return GameState::DeviceLost { kind: d.kind(), pipeline: d.pipeline_short(), place: d.place, addr_fault: d.fault_kind == Some(FaultKind::Address) };
        }
        let fps = self.fps_now();
        if !self.first_present && !matches!(self.title, Some(Title::Fps(_) | Title::Waiting { .. })) {
            return GameState::Boot;
        }
        let without = self.secs_without_frame().unwrap_or(0.0);
        if fps.unwrap_or(0.0) < 1.0 {
            let title_compiling = match &self.title {
                Some(Title::Waiting { compiling: Some(c), .. }) if *c > 0 => Some(*c),
                _ => None,
            };
            // The game waits for pipelines at their first use (a submission needs them, or the driver is still
            // creating some): say so with the names and the time, so a long wait is not taken for a hang.
            if self.building.is_some() || !self.running_ms.is_empty() {
                let needed = self.building.as_ref().map_or(self.running_ms.len() as u64, |b| b.needed.max(1));
                let names = self.building.as_ref().map_or(Vec::new(), |b| b.names.clone());
                let longest = self.running_ms.iter().copied().fold(0.0, f64::max);
                let secs = if longest > 0.0 { Some(longest / 1000.0) } else { self.secs_without_frame().filter(|s| *s > 0.0) };
                return GameState::FirstUseWait { needed, names, secs, running: self.running_ms.len() as u64 };
            }
            if self.title.is_some() && self.compiling_recently() && self.new_compiles > 0 {
                return GameState::Compiling { new: self.new_compiles, longest_ms: self.new_longest_ms, last: self.new_last.clone() };
            }
            if let Some(left) = title_compiling {
                return GameState::Entering { total: self.wait_peak.max(left), left };
            }
            if self.title.is_some() && self.loading_recently() {
                return GameState::CacheLoading { hits: self.cache_hits(), total: self.expected_pipelines };
            }
            if without >= WAIT_S {
                return GameState::Waiting { secs: without };
            }
            return if self.first_lit || self.draws > 0 { GameState::Loading } else { GameState::Boot };
        }
        let fps = fps.unwrap_or(0.0);
        if self.draws >= SCENE_DRAWS {
            GameState::Scene { fps }
        } else {
            GameState::Intro { fps }
        }
    }
}

fn push_hist(h: &mut VecDeque<f32>, v: f32) {
    if h.len() == HISTORY {
        h.pop_front();
    }
    h.push_back(v);
}

/// The run's state.
#[derive(Clone, Debug, PartialEq)]
pub enum GameState {
    /// No frame yet.
    Boot,
    /// Frames, few draws so far: logos, menus.
    Intro {
        /// fps.
        fps: f64,
    },
    /// Frames stopped for a short while.
    Loading,
    /// No frames; the title counts shaders while nothing compiles: they come from the caches.
    Entering {
        /// The most the title showed in this wait.
        total: u64,
        /// The title's count now.
        left: u64,
    },
    /// No frames; pipelines are being compiled.
    Compiling {
        /// Real compiles so far.
        new: u64,
        /// The longest, ms.
        longest_ms: f64,
        /// The last: name (empty: not known), ms.
        last: Option<(String, f64)>,
    },
    /// No frames; the game waits for pipelines at their first use (being built: compiled or from the caches).
    FirstUseWait {
        /// Pipelines it waits for.
        needed: u64,
        /// Their first names, when the runtime prints them.
        names: Vec<String>,
        /// How long the wait has lasted (the longest running creation, else the time without frames).
        secs: Option<f64>,
        /// Pipeline creations still running in the driver.
        running: u64,
    },
    /// No frames; pipelines are created from the caches (nothing compiles).
    CacheLoading {
        /// Loaded so far.
        hits: u64,
        /// The last run's total, when known.
        total: Option<u64>,
    },
    /// No frames for `secs` seconds and nothing compiling.
    Waiting {
        /// Seconds without frames.
        secs: f64,
    },
    /// Frames and many draws: the game or a cutscene.
    Scene {
        /// fps.
        fps: f64,
    },
    /// VK_ERROR_DEVICE_LOST.
    DeviceLost {
        /// The kind.
        kind: LossKind,
        /// The pipeline in flight: short name, a draw.
        pipeline: Option<(String, bool)>,
        /// Where the data address falls.
        place: Option<AddrPlace>,
        /// The runtime said: an address fault.
        addr_fault: bool,
    },
}

impl GameState {
    /// The plain-language sentence in `l`.
    pub fn sentence(&self, l: Lang) -> String {
        match self {
            GameState::Boot => S::StBoot.t(l).into(),
            GameState::Intro { fps } => S::StIntro.f(l, &[&num(l, *fps, 0)]),
            GameState::Loading => S::StLoading.t(l).into(),
            GameState::Entering { total, left } => S::StEntering.f(l, &[total, left]),
            GameState::Compiling { new, longest_ms, last } => {
                let name = match last {
                    Some((n, _)) if !n.is_empty() => super::gpu_times::display_name(n),
                    _ => S::GfxPipeline.t(l).to_string(),
                };
                S::StCompiling.f(l, &[&name, new, &crate::i18n::ms_short(l, *longest_ms)])
            }
            GameState::FirstUseWait { needed, names, secs, running } => {
                let mut list: Vec<String> = names.iter().take(4).map(|n| super::gpu_times::display_name(n)).collect();
                if names.len() > 4 {
                    list.push("…".into());
                }
                let list = if list.is_empty() { String::new() } else { format!(" ({})", list.join(", ")) };
                let run = if *running > 0 { S::StFirstUseRunning.f(l, &[running]) } else { String::new() };
                match secs {
                    Some(s) => S::StFirstUse.f(l, &[needed, &list, &crate::i18n::dur(l, *s), &run]),
                    None => S::StFirstUseNoTime.f(l, &[needed, &list, &run]),
                }
            }
            GameState::CacheLoading { hits, total } => match total {
                Some(t) if *t > 0 => S::StCacheLoading.f(l, &[hits, t]),
                _ => S::StCacheLoadingN.f(l, &[hits]),
            },
            GameState::Waiting { secs } => S::StWaiting.f(l, &[&num(l, *secs, 0)]),
            GameState::Scene { fps } => S::StScene.f(l, &[&num(l, *fps, 0)]),
            GameState::DeviceLost { kind, pipeline, place, addr_fault } => {
                let d = DeviceLoss {
                    read: match kind {
                        LossKind::Read(a) => Some(a.clone()),
                        _ => None,
                    },
                    write: match kind {
                        LossKind::Write(a) => Some(a.clone()),
                        _ => None,
                    },
                    unknown_ip: if *kind == LossKind::Timeout { 4 } else { 0 },
                    addresses: if *kind == LossKind::NoAddress { Some(0) } else { None },
                    place: *place,
                    fault_kind: addr_fault.then_some(FaultKind::Address),
                    ..DeviceLoss::default()
                };
                let p = pipeline.as_ref().map_or(String::new(), |(n, draw)| {
                    if *draw { S::LossDraw.f(l, &[n]) } else { S::LossOther.f(l, &[n]) }
                });
                S::StLost.f(l, &[&d.plain(l), &p])
            }
        }
    }

    /// How the state was derived (the tooltip).
    pub fn how(&self, l: Lang) -> &'static str {
        match self {
            GameState::Boot => S::HowBoot,
            GameState::Intro { .. } | GameState::Scene { .. } => S::HowScene,
            GameState::Loading | GameState::Waiting { .. } => S::HowWaiting,
            GameState::Entering { .. } => S::HowEntering,
            GameState::Compiling { .. } => S::HowCompiling,
            GameState::FirstUseWait { .. } => S::HowFirstUse,
            GameState::CacheLoading { .. } => S::HowCacheLoading,
            GameState::DeviceLost { .. } => S::HowLost,
        }
        .t(l)
    }
}

/// How many pipelines a saved run compiled in the game: its "pso: this run compiled N pipelines in-game" line when
/// it has one, else the last `compiled into the side cache` count.
pub fn side_cache_compiled(text: &str) -> Option<u64> {
    let mut found = None;
    let mut ingame = None;
    for l in text.lines() {
        if let Some(r) = after(l, "pso: this run compiled ") {
            ingame = num_before(r, " pipelines in-game").map(|x| x as u64).or(ingame);
        } else if let Some(r) = after(l, "pipeline caches: ") {
            if let Some(c) = num_before(r, " compiled into the side cache") {
                found = Some(c as u64);
            }
        } else if let Some(r) = after(l, "pipeline side cache: wrote ") {
            if let Some(c) = after(r, "this run: ").and_then(|x| parse_u(x.split(' ').next().unwrap_or(""))) {
                found = Some(c);
            }
        }
    }
    ingame.or(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOSS: [&str; 9] = [
        "[rt] d3d12: PROJECTL6_VA_BAND: outside-arena VAs (x 64 KiB, of VA mod 2^48) low band [0x55b7, 0x55b8), high band [0xfffd8ab6, 0xfffd8aed) after 6 buffers (change #3; marker 0x55b7; last VA 0x55b70000 + 0x8)",
        "[rt] vulkan: VK_ERROR_DEVICE_LOST: the GPU device was lost; fences now read UINT64_MAX",
        "[rt] vulkan: device fault (5): ; 2 addresses, 0 vendor records",
        "[rt] vulkan:   instruction pointer fault address 0x2034ea990 (precision 0x10)",
        "[rt] vulkan:   read invalid address 0x4be035000 (precision 0x1000)",
        "[rt] vulkan:   as a device address: live import 1725 (0x45f4330000..0x45f4370000 at device 0x4bdb10000) +0x525000 PAST ITS END, made 32688 ms ago",
        "[rt] vulkan:   PROJECTL6_VA_HISTORY: the faulting address was UNBOUND last: a use after free of the object above",
        "[rt] vulkan: GPU sample over 5.0 s (GPU_SAMPLE): 3618 ticks, something in flight in 100.0%, 1.00 command buffers executing on average; the oldest unfinished command, by share of ticks:",
        "[rt] vulkan:   100.0%  draw indirect libgfx/lib_ms_11826 + libgfx/lib_ps_11825 (last 1x12x0)",
    ];

    #[test]
    fn titles() {
        assert_eq!(parse_title("PROJECT L6 - 61.1 FPS (16.4 ms)"), Title::Fps(61.1));
        assert_eq!(
            parse_title("PROJECT L6 - waiting (no frame for 407 s, compiling 222 shaders)"),
            Title::Waiting { secs: 407.0, compiling: Some(222) }
        );
        assert_eq!(parse_title("PROJECT L6 - waiting (no frame for 12 s)"), Title::Waiting { secs: 12.0, compiling: None });
        assert_eq!(parse_title("PROJECT L6"), Title::Plain);
    }

    #[test]
    fn boot_intro_scene() {
        let mut s = PlayState::default();
        assert_eq!(s.state(), GameState::Boot);
        assert_eq!(s.state().sentence(Lang::Tr), "Başlıyor: henüz kare yok");
        s.feed("[rt] startup: first PresentX at 10675 ms");
        assert_eq!(s.first_present_ms, Some(10675.0));
        s.feed("[rt] d3d12_xs: PresentX 61.6 calls/s over the last 5.0 s (at 2900.4 s, 12000 in all)");
        assert_eq!(s.fps, Some(61.6));
        assert_eq!(s.clock_s, 2900.4);
        assert_eq!(s.state(), GameState::Intro { fps: 61.6 });
        assert_eq!(s.state().sentence(Lang::Tr), "Açılış ekranları / menü: 62 kare/sn");
        s.feed("[rt] replay: 16384 draws prepared");
        assert_eq!(s.state(), GameState::Scene { fps: 61.6 });
        assert_eq!(s.state().sentence(Lang::En), "In a scene (gameplay or a cutscene): 62 frames/s");
        s.set_title(Some(Title::Fps(24.0)), 1.0);
        assert_eq!(s.state().sentence(Lang::Tr), "Sahnede (oyun ya da ara sahne): 24 kare/sn");
        assert_eq!(s.scene_start, Some(2900.4));
        assert_eq!(s.fps_scene_avg(), Some(24.0));
        let phases: Vec<Phase> = s.timeline.iter().map(|x| x.0).collect();
        assert_eq!(phases, vec![Phase::Boot, Phase::Intro, Phase::Scene]);
    }

    #[test]
    fn other_presentx_lines_are_not_rates() {
        let mut s = PlayState::default();
        s.feed("[rt] d3d12_xs: PresentX(2 planes) plane words 1 1 1475e0de0 754a7fe2a0 754a7fe270 0 0 0 0 1, params 000000754A7FE280, a4 3");
        s.feed("[rt] d3d12_xs: PresentX: game window 0000000001380BD2, presentation ready");
        assert_eq!(s.fps, None);
    }

    #[test]
    fn loading_then_waiting() {
        let mut s = PlayState::default();
        s.feed("[rt] startup: first non-black present at 24284 ms (present #587, 99.94% of samples lit)");
        s.feed("[rt] d3d12_xs: PresentX 49.2 calls/s over the last 5.0 s (at 100.0 s, 584 in all)");
        s.feed("[rt] d3d12_xs: PresentX 0.4 calls/s over the last 5.0 s (at 105.0 s, 590 in all)");
        assert_eq!(s.state(), GameState::Loading);
        assert_eq!(s.state().sentence(Lang::Tr), "Yükleme ekranı");
        s.feed("[rt] d3d12_xs: PresentX 0.0 calls/s over the last 5.0 s (at 124.4 s, 590 in all)");
        match s.state() {
            GameState::Waiting { secs } => assert!((secs - 24.4).abs() < 1e-6),
            x => panic!("{x:?}"),
        }
        // The title's count wins.
        s.set_title(Some(Title::Waiting { secs: 407.0, compiling: None }), 0.0);
        assert_eq!(s.state().sentence(Lang::Tr), "Bekliyor: 407 sn'dir kare yok");
        assert_eq!(s.state().sentence(Lang::En), "Waiting: no frame for 407 s");
    }

    #[test]
    fn compiling_and_entering() {
        let mut s = PlayState::default();
        s.feed("[rt] d3d12_xs: PresentX 0.0 calls/s over the last 5.0 s (at 100.0 s, 584 in all)");
        // The title counts shaders, nothing compiles: entering a scene from the caches.
        s.set_title(Some(Title::Waiting { secs: 20.0, compiling: Some(222) }), 0.0);
        s.set_title(Some(Title::Waiting { secs: 21.0, compiling: Some(73) }), 1.0);
        assert_eq!(s.state(), GameState::Entering { total: 222, left: 73 });
        assert_eq!(s.state().sentence(Lang::Tr), "Sahneye giriyor: 222 shader önbellekten yükleniyor (kalan 73)");
        // A submission needs compute pipelines at their first use (real line of run 265): a wait, with the names.
        s.feed("[rt] vulkan: a submission needs 4 deferred compute pipelines not built yet: building them on 4 threads; PROJECTL6_PIPELINE_PRELOAD: 0 of them preloaded ahead, 0 being preloaded, 0 queued for it, 4 left to first use, 0 not known to it; first: lib/lib_cs_02863, lib/lib_cs_02869, lib/lib_cs_02884, lib/lib_cs_02912");
        assert_eq!(s.building.as_ref().map(|b| (b.needed, b.threads, b.names.len())), Some((4, 4, 4)));
        assert!(matches!(s.state(), GameState::FirstUseWait { needed: 4, .. }));
        assert!(s.state().sentence(Lang::Tr).starts_with("Oyun ilk kez kullanılan 4 pipeline'ı bekliyor (lib_cs_02863, lib_cs_02869, lib_cs_02884, lib_cs_02912), süre "));
        // Creations from the driver cache are not compiles.
        for _ in 0..237 {
            s.feed("[rt] driver call: vkCreateGraphicsPipelines took 3431 ms on tid 42476 (at 93749 ms on the submit-log clock)");
        }
        s.feed("[rt] d3d12: driver compute pipelines: 12 calls, 28857 ms total, this one 255 ms: libgfx/lib_cs_02292 (1203210 words, deferred to its first use) (tid 74164)");
        assert_eq!((s.gfx_calls, s.compute_calls, s.compute_giants, s.first_use, s.new_compiles), (237, 12, 1, 1, 0));
        // A real compile (run 262): the creation line, then the compute line with the same ms names it.
        s.feed("[rt] d3d12: pipeline creation 15232 ms: compiled into the side cache (result 0)");
        s.feed("[rt] d3d12: pipeline caches: 2348 main-cache hits, 4 side-cache hits, 1 compiled into the side cache");
        s.feed("[rt] d3d12: driver compute pipelines: 13 calls, 44089 ms total, this one 15232 ms: lib/lib_cs_02447 (177468 words, deferred to its first use) (tid 66160)");
        assert_eq!((s.new_compiles, s.new_longest_ms), (1, 15232.0));
        assert_eq!(s.new_last, Some(("lib/lib_cs_02447".to_string(), 15232.0)));
        assert!(s.recent.back().unwrap().new);
        s.feed("[rt] vulkan: submission waited 4067 ms on tid 41804 for 304 deferred compute pipelines needed now; slowest libgfx/lib_cs_01349 (289 ms); PROJECTL6_PIPELINE_PRELOAD: 0 of them preloaded ahead");
        assert_eq!(s.building, None);
        assert_eq!(s.last_build_wait.as_ref().map(|x| (x.0, x.1, x.2.as_str(), x.3)), Some((4067.0, 304, "libgfx/lib_cs_01349", 289.0)));
        assert_eq!(s.recent.back().map(|c| c.name.as_str()), Some("libgfx/lib_cs_01349"));
        // A real compile within the last seconds of title reads: compiling, with its name.
        s.set_title(Some(Title::Waiting { secs: 30.0, compiling: Some(5) }), 2.0);
        assert!(s.compiling_recently());
        assert_eq!(s.state().sentence(Lang::Tr), "Derleniyor: lib_cs_02447 (1 yeni, en uzun 15 sn)");
        // The driver still creates pipelines in a stall (run 262's dump): a first-use wait with the time.
        s.feed("driver calls: 330430 in all; stall at 603285 ms (unknown: now), now 603285 ms");
        s.feed("  #330302 vkCreateComputePipelines at 495791 ms (-107494 from the stall): STILL RUNNING for 107494 ms, tid 110864, detail 0x1, extra 0x0");
        s.feed("  #330305 vkCreateComputePipelines at 495793 ms (-107492 from the stall): STILL RUNNING for 107492 ms, tid 88476, detail 0x1, extra 0x0");
        s.feed("  #330411 vkCreateBuffer at 496490 ms (-106795 from the stall): took 0 ms, tid 118608, detail 0x210000, extra 0x0");
        assert_eq!(s.running_ms.len(), 2);
        let st = s.state();
        assert!(matches!(st, GameState::FirstUseWait { needed: 2, running: 2, .. }), "{st:?}");
        assert!(st.sentence(Lang::Tr).contains("sürücüde 2 oluşturma sürüyor"), "{}", st.sentence(Lang::Tr));
        // Frames again: the dump is over.
        s.feed("[rt] d3d12_xs: PresentX 30.0 calls/s over the last 5.0 s (at 700.0 s, 900 in all)");
        assert!(s.running_ms.is_empty());
        s.feed("[rt] d3d12_xs: PresentX 0.0 calls/s over the last 5.0 s (at 705.0 s, 900 in all)");
        s.set_title(Some(Title::Waiting { secs: 50.0, compiling: Some(5) }), 30.0);
        assert!(!s.compiling_recently());
        assert!(matches!(s.state(), GameState::Entering { .. }));
    }

    /// Pipelines created from the caches while no frames come: "loading from the caches", not "compiling".
    #[test]
    fn cache_loading_is_not_compiling() {
        let mut s = PlayState::default();
        s.expected_pipelines = Some(2329);
        s.feed("[rt] d3d12_xs: PresentX 0.0 calls/s over the last 5.0 s (at 100.0 s, 584 in all)");
        s.set_title(Some(Title::Waiting { secs: 20.0, compiling: None }), 0.0);
        s.feed("[rt] d3d12: pipeline caches: 722 main-cache hits, 0 side-cache hits, 0 compiled into the side cache");
        s.feed("[rt] d3d12: driver compute pipelines: 869 calls, 52965 ms total, this one 255 ms: libgfx/lib_cs_02292 (891813 words, deferred to its first use) (tid 74164)");
        s.set_title(Some(Title::Waiting { secs: 21.0, compiling: None }), 1.0);
        assert_eq!(s.state(), GameState::CacheLoading { hits: 722, total: Some(2329) });
        assert_eq!(s.state().sentence(Lang::Tr), "Önbellekten yükleniyor (722 / ~2329): shader derlenmiyor");
    }

    #[test]
    fn counters() {
        let mut s = PlayState::default();
        s.feed("[rt] vulkan: a submission waited 676 ms (no lock held) for its 89 graphics pipeline variants, built in parallel on the pipeline workers (#2)");
        s.feed("[rt] d3d12: draw waited 556 ms for its pipeline variant (unbound slots, waited for its background build) #1: vs=VS_Blit_6e5520d1_Wrapped ps=PS_BlitColour_6e5520d1_Wrapped");
        s.feed("[rt] d3d12: pipeline caches: 77 main-cache hits, 0 side-cache hits, 1 compiled into the side cache");
        s.feed("[rt] d3d12: pipeline side cache: wrote 654792548 bytes (this run: 13 compiled into it, 0 found in it, 980 in the main cache)");
        s.feed("[rt] PROJECTL6_PIPELINE_PRELOAD: preloaded 10/20, hits 3, misses 1, waiting title 0 (pauses of 20 ms); 10 compiled");
        s.feed("[rt] PROJECTL6_WAIT_HOLD: hold #2 started: the title has waited 300 ms for pipelines (3 waits); audio parked, title clock frozen");
        s.feed("[rt] d3d12: PROJECTL6_HEAP_SYNC over 10.0 s: 697 syncs, 501 with changed pages, 3428 pages (13.4 MiB) written to the mirror, compare+copy 4634.6 ms in all; 501 GPU waits");
        s.feed("[rt] main profile (thread 101360, at 94356250 ms): 365 samples, 193 waiting, 172 running: 0x2215eca 96%");
        s.feed("[rt] vulkan: GPU sample over 5.0 s (GPU_SAMPLE): 3217 ticks, something in flight in 13.2%, 0.13 command buffers executing on average; the oldest unfinished command, by share of ticks:");
        s.feed("[rt] vulkan:     5.9%  draw VS_Blit_6e5520d1_Wrapped + PS_BlitColour_6e5520d1_Wrapped + ? (last 3x1x0)");
        s.feed("[rt] vulkan:     5.6%  copy image to buffer (last 1x0x0)");
        s.feed("[rt] vulkan:     1.4%  pipeline barrier (last 1x0x0)");
        s.feed("[rt] vulkan:     0.2%  clear color image (last 1x0x0)");
        s.feed("[rt] vram at 32.8 s: VRAM breakdown (live allocations through the runtime; MiB device-local / elsewhere / count):");
        s.feed("  device-local: counted 3041.7 MiB, heap usage 3580.9 MiB, so the driver's own (shader heap and the like) about 539.1 MiB; budget 7188.0 MiB (within budget)");
        s.feed("process: working set 24.32 GiB (peak 24.41), private commit 27.02 GiB (peak 27.03)");
        s.feed("[rt] audio: APU summary at 94365234 ms: activate 2 process 122 reset 0 deactivate 1, 0 errors, 116496 frames decoded, 5529 polls");
        assert_eq!(s.audio_running(), None);
        s.feed("[rt] audio: APU summary at 94375234 ms: activate 2 process 122 reset 0 deactivate 1, 0 errors, 117496 frames decoded, 5529 polls");
        assert_eq!((s.gfx_waits, s.draw_waits), (1, 1));
        assert_eq!(s.caches, Some((77, 0, 1)));
        assert_eq!(s.side_write, Some((654792548, 13, 0, 980)));
        assert_eq!(s.preload.as_deref(), Some("preloaded 10/20, hits 3, misses 1, waiting title 0 (pauses of 20 ms)"));
        assert!(s.holding);
        assert_eq!(s.holds, 2);
        s.feed("[rt] PROJECTL6_WAIT_HOLD: hold #2 ended after 900 ms (frames again): audio 3 calls parked on 1 threads");
        assert!(!s.holding);
        assert!(s.heap_sync.as_deref().unwrap().starts_with("10.0 s: 697 syncs"));
        assert_eq!(s.main_waiting, Some((193, 365)));
        assert_eq!(s.gpu_busy, Some(13.2));
        assert_eq!(s.gpu_top.len(), 3);
        assert_eq!(s.gpu_top[1], (5.6, "copy image to buffer (last 1x0x0)".to_string()));
        assert_eq!(s.vram, Some((3041.7, 3580.9, 7188.0)));
        assert_eq!(s.process_mem, Some((24.32, 27.02)));
        assert_eq!(s.audio_running(), Some(true));
        assert_eq!(s.errors, 0, "status lines are not errors");
    }

    #[test]
    fn device_loss_report() {
        let mut s = PlayState::default();
        s.feed("[rt] d3d12_xs: PresentX 30.0 calls/s over the last 5.0 s (at 100.0 s, 100 in all)");
        s.feed("[rt] replay: 20000 draws prepared");
        s.feed("[rt] d3d12_xs: PresentX 30.0 calls/s over the last 5.0 s (at 120.5 s, 700 in all)");
        for l in LOSS {
            s.feed(l);
        }
        let d = s.device_lost.clone().unwrap();
        assert_eq!(d.kind(), LossKind::Read("0x4be035000".into()));
        assert_eq!(d.addresses, Some(2));
        assert_eq!(d.inside(), Some(false));
        assert!(d.band.as_deref().unwrap().starts_with("outside-arena VAs"));
        assert!(d.verdict.as_deref().unwrap().contains("use after free"));
        assert_eq!(d.pipeline.as_deref(), Some("draw indirect libgfx/lib_ms_11826 + libgfx/lib_ps_11825 (last 1x12x0)"));
        assert_eq!(d.pipeline_short(), Some(("lib_ms_11826".into(), true)));
        assert!((d.scene_secs.unwrap() - 20.5).abs() < 1e-9);
        assert_eq!(s.state().sentence(Lang::Tr), "Cihaz kaybı: adres hatası: geçersiz bir okuma (lib_ms_11826 çizimi)");
        assert_eq!(s.state().sentence(Lang::En), "Device lost: address fault: an invalid read (drawing lib_ms_11826)");
        let sum = d.summary(Lang::En);
        assert!(sum.contains("PAST ITS END") && sum.contains("use after free") && sum.contains("outside"));
        for _ in 0..40 {
            s.feed("x");
        }
        assert_eq!(s.device_lost.as_ref().unwrap().lines.len(), FAULT_LINES);
    }

    #[test]
    fn device_loss_kinds() {
        let mut d = DeviceLoss::default();
        for _ in 0..8 {
            d.feed("[rt] vulkan:   instruction pointer unknown address 0x2055be300 (precision 0x10)");
        }
        assert_eq!(d.kind(), LossKind::Timeout);
        let mut d = DeviceLoss::default();
        d.feed("[rt] vulkan: device fault (5): ; 0 addresses, 0 vendor records");
        assert_eq!(d.kind(), LossKind::NoAddress);
        let mut d = DeviceLoss::default();
        d.feed("[rt] vulkan:   as a device address: live import 6687 (0x488a000000..0x488f000000 at device 0x733828000) +0x2dad000 (INSIDE), made 2360 ms ago");
        assert_eq!(d.inside(), Some(true));
        let p = DeviceLoss { pipeline: Some("draw indirect ;MSNC_VS_CascadeShadows_drawskinnedTexture_a14f0f80_Wrapped~30 + +PS_CascadeShadows_texture_a14f0f80_Wrapped~21 (last 1x12x0)".into()), ..DeviceLoss::default() };
        assert_eq!(p.pipeline_short(), Some(("MSNC_VS_CascadeShadows_drawskinnedTexture_a14f0f80~30".into(), true)));
        d.feed("[rt] vulkan:   PROJECTL6_VA_HISTORY: nothing was bound at the faulting address in the kept events (x)");
        assert!(d.verdict.unwrap().starts_with("nothing was bound"));
    }

    #[test]
    fn hang_dump_and_pipelines() {
        let mut s = PlayState::default();
        s.feed("[rt] ===== hang dump #7 (idle: no ExecuteCommandLists for 105.3 s, at 209.2 s) =====");
        assert_eq!(s.clock_s, 209.2);
        assert_eq!(s.last_hang.as_deref(), Some("#7 (idle: no ExecuteCommandLists for 105.3 s, at 209.2 s)"));
        s.feed("[rt] startup: 2000 shader modules at 106075 ms: spirv read 4716 ms (2764 files, 758.6 MiB), vkCreateShaderModule 573 ms, pipelines 49260 ms (1550)");
        assert_eq!(s.pipelines, 1550);
    }

    #[test]
    fn side_cache_of_a_saved_run() {
        let t = "a\n[rt] d3d12: pipeline caches: 77 main-cache hits, 0 side-cache hits, 1 compiled into the side cache\n\
                 [rt] d3d12: pipeline side cache: wrote 654792548 bytes (this run: 13 compiled into it, 0 found in it, 980 in the main cache)\n";
        assert_eq!(side_cache_compiled(t), Some(13));
        assert_eq!(side_cache_compiled("nothing"), None);
        let t2 = "[rt] pso: this run compiled 26 pipelines in-game (graphics 20: ms+ps 3, ms 6, vs+ps 1, rect-list 10, other 0; compute 6; no key 0); now in the journal: yes (26 yes, 0 no); listed in C:/x/ingame_compiled.txt\n[rt] d3d12: pipeline caches: 7 main-cache hits, 0 side-cache hits, 1 compiled into the side cache\n";
        assert_eq!(side_cache_compiled(t2), Some(26));
    }

    #[test]
    fn fault_kind_from_the_runtime() {
        let mut s = PlayState::default();
        s.feed("[rt] vulkan: VK_ERROR_DEVICE_LOST: the GPU device was lost; fences now read UINT64_MAX");
        s.feed("[rt] vulkan: device fault (5): ; 2 addresses, 0 vendor records");
        s.feed("[rt] vulkan: PROJECTL6_FAULT_KIND: timeout (TDR pattern: many instruction-pointer addresses, no data address) | data_addresses 0 | ip_addresses 2");
        s.feed("[rt] vulkan: PROJECTL6_GPU_TIMES lost span | cb 000001A2B3C4D5E0 | #13 | libgfx/lib_ms_11826 + libgfx/lib_ps_11825 | class mesh | ms 2001.20 | calls 3");
        assert_eq!(s.device_lost.as_ref().unwrap().kind(), LossKind::Timeout);
        assert_eq!(s.gt.lost_spans.len(), 1);
        assert!(s.state().sentence(Lang::Tr).starts_with("Cihaz kaybı: zaman aşımı"));
    }

    /// Runs 184-186 (the first runs with the timing lines), when they exist: the plain-language loss and timing.
    #[test]
    fn real_runs_184_186() {
        let want = [
            (184, "adres hatası: korumasız bir okuma (bütün geçerli aralıkların dışında)"),
            (185, "adres hatası: korumasız bir okuma (sayfa haritasında bağlı olmayan sayfa, bant içinde)"),
            (186, "adres hatası: korumasız bir okuma (sayfa haritasında bağlı olmayan sayfa, bant içinde)"),
        ];
        for (run, plain) in want {
            let Some(text) = crate::env::saved_log(&format!("play.log.seriess{run}.txt")) else { continue };
            let mut s = PlayState::default();
            for l in String::from_utf8_lossy(&text).lines() {
                s.feed(l);
            }
            let d = s.device_lost.as_ref().unwrap_or_else(|| panic!("{run}: no loss"));
            assert_eq!(d.plain(Lang::Tr), plain, "run {run}");
            assert_eq!(d.witness_records, Some(0), "run {run}");
            assert!(d.verdict_lines.len() >= 4, "run {run}");
            let slow = s.gt.slow.as_ref().unwrap();
            assert!(slow.draw && slow.group_count().is_some() && slow.after > 0, "run {run}: {slow:?}");
            assert_eq!(slow.args_unwritten, run == 185, "run {run}");
            assert!(!super::super::gpu_times::display_name(&slow.names).contains("Wrapped"));
            assert_eq!(s.gt.tdr.as_ref().unwrap().delay, Some((2.0, true)));
            assert!(s.gt.last_framed.as_ref().unwrap().has_frames());
            assert!(s.gt.frame.is_some() && s.gt.mesh_preferred() == Some("32"));
            let sentence = s.state().sentence(Lang::Tr);
            assert!(sentence.starts_with("Cihaz kaybı: adres hatası") && !sentence.contains("0x"), "{sentence}");
        }
    }

    /// Real lines: the last 300 KB of a saved run, when it exists.
    #[test]
    fn real_saved_run_tail() {
        let p = crate::env::data_root().join("play.log.seriess176.txt");
        let Some(text) = crate::tail::read_tail_text(&p, 300 << 10) else { return };
        if !text.contains("PROJECTL6_") {
            return;
        }
        let mut s = PlayState::default();
        for l in text.lines() {
            s.feed(l);
        }
        assert!(s.lines > 100);
        assert!(s.fps.is_some(), "the tail has PresentX rate lines");
        assert!(s.clock_s > 0.0);
        let _ = s.state().sentence(Lang::Tr);
    }
}

#[cfg(test)]
mod real_compiles {
    use super::*;

    /// Runs 262 (24 real compiles, ended waiting on driver creations) and 264 (none), when saved.
    #[test]
    fn runs_262_264() {
        for (run, new_min, new_max) in [(262u32, 24u64, 1000u64), (264, 0, 0)] {
            let Some(t) = crate::env::saved_log(&format!("play.log.seriess{run}.txt")) else { continue };
            let mut s = PlayState::default();
            for line in String::from_utf8_lossy(&t).lines() {
                s.feed(line);
            }
            let st = s.state();
            eprintln!("run {run}: new {} longest {} last {:?} caches {:?} running {:?} building {:?}\n  {}", s.new_compiles, s.new_longest_ms, s.new_last, s.caches, s.running_ms, s.building, st.sentence(Lang::Tr));
            assert!((new_min..=new_max).contains(&s.new_compiles), "run {run}: {}", s.new_compiles);
            if run == 262 {
                assert!(matches!(st, GameState::FirstUseWait { .. }), "{st:?}");
            }
        }
    }

    /// A run of the current runtime (PROJECTL6_ prefixes): the panel reads its frame and GPU times, the pipeline
    /// counts and the device loss.
    #[test]
    fn current_runtime_run_288() {
        let Some(t) = crate::env::saved_log("play.log.seriess288.txt") else { return };
        let mut s = PlayState::default();
        for l in String::from_utf8_lossy(&t).lines() {
            s.feed(l);
        }
        assert!(s.first_present && s.first_lit && s.pipelines > 0 && s.compute_calls > 0);
        assert!(s.gt.frame.is_some() && s.gt.last_framed.as_ref().unwrap().has_frames());
        assert_eq!(s.gt.tdr.as_ref().unwrap().delay, Some((2.0, true)));
        assert_eq!(s.gt.mesh_preferred(), Some("32"));
        assert!(!s.gt.witness.is_empty() && s.device_lost.is_none());
        assert!(matches!(s.state(), GameState::FirstUseWait { .. }), "{:?}", s.state());
    }
}
