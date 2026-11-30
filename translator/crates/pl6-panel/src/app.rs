//! The window: a header strip (language, machine, GPU chips, job badges), a tab bar (Overview, Translation,
//! Precompile, Game, Log) and the tab's page; under every page but the log a collapsible strip of the job's last
//! log lines. The UI thread only draws the latest snapshot and sends commands; it never touches files or processes.
//! Every text comes from [`crate::i18n`]; only lines of the tools' logs are shown as they are.

use crate::env;
use crate::gpu::{self, Src};
use crate::i18n::{self, bytes, dur, ms_short, num, Lang, Msg, S};
use crate::jobs::Scope;
use crate::monitor::{blocked, Cmd, Job, LogLine, Snapshot};
use crate::parse::play::{GameState, Title};
use crate::settings::Settings;
use eframe::egui::{self, Align, Color32, Layout, ProgressBar, RichText, ScrollArea, Sense, Stroke, TextEdit, Ui, Vec2};
use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

/// From this width (points) a page uses two columns.
const WIDE: f32 = 1100.0;
/// Lines in the recent-lines strip.
const STRIP_LINES: usize = 6;

/// The Turkish letters the font must have.
pub const TURKISH_GLYPHS: &str = "ğĞşŞıİöÖüÜçÇ";

pub(crate) fn green(ui: &Ui) -> Color32 {
    if ui.visuals().dark_mode { Color32::from_rgb(110, 200, 120) } else { Color32::from_rgb(20, 120, 40) }
}
pub(crate) fn red(ui: &Ui) -> Color32 {
    if ui.visuals().dark_mode { Color32::from_rgb(255, 110, 100) } else { Color32::from_rgb(180, 20, 20) }
}
pub(crate) fn orange(ui: &Ui) -> Color32 {
    if ui.visuals().dark_mode { Color32::from_rgb(255, 180, 80) } else { Color32::from_rgb(170, 90, 0) }
}
pub(crate) fn blue(ui: &Ui) -> Color32 {
    if ui.visuals().dark_mode { Color32::from_rgb(120, 170, 255) } else { Color32::from_rgb(30, 80, 190) }
}
pub(crate) fn dim(ui: &Ui) -> Color32 {
    ui.visuals().weak_text_color()
}

/// The pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tab {
    Overview,
    Translate,
    Precompile,
    Game,
    Log,
}

const TABS: [Tab; 5] = [Tab::Overview, Tab::Translate, Tab::Precompile, Tab::Game, Tab::Log];

impl Tab {
    fn from_index(i: usize) -> Tab {
        TABS.get(i).copied().unwrap_or(Tab::Overview)
    }
    fn index(self) -> usize {
        TABS.iter().position(|&t| t == self).unwrap_or(0)
    }
    fn label(self, l: Lang) -> &'static str {
        match self {
            Tab::Overview => S::TabOverview,
            Tab::Translate => S::JobTranslate,
            Tab::Precompile => S::JobPrecompile,
            Tab::Game => S::JobGame,
            Tab::Log => S::TabLog,
        }
        .t(l)
    }
    /// The job of the page (0 translator, 1 precompile, 2 game).
    fn job(self) -> Option<usize> {
        match self {
            Tab::Translate => Some(0),
            Tab::Precompile => Some(1),
            Tab::Game => Some(2),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum PendKind {
    Start,
    Stop,
}

struct Pending {
    kind: PendKind,
    since: Instant,
    notices_at: Option<SystemTime>,
}

#[derive(Default)]
struct Filtered {
    key: (usize, u64, String, bool),
    rows: Vec<usize>,
    lines: Arc<Vec<LogLine>>,
}

/// UI timings for the self-check.
#[derive(Default)]
struct Metrics {
    created_ms: f64,
    first_frame_ms: Option<f64>,
    frames: u64,
    build_ms: Vec<f64>,
    gaps_ms: Vec<f64>,
    last_frame: Option<Instant>,
    snapshots: u64,
    causes: std::collections::BTreeMap<String, u64>,
    glyphs_ok: Option<bool>,
    per_tab_ms: [Vec<f64>; 5],
    start_lang: Option<Lang>,
}

/// The panel.
pub struct App {
    st: Settings,
    saved: Settings,
    lang: Lang,
    last_save: Instant,
    rx: Receiver<Snapshot>,
    tx: Sender<Cmd>,
    snap: Snapshot,
    pending: [Option<Pending>; 3],
    confirm: Option<(&'static str, Instant)>,
    log_tab: usize,
    log_auto: bool,
    filtered: Filtered,
    run_number: u32,
    run_touched: bool,
    copied_at: Option<Instant>,
    launched: Instant,
    m: Metrics,
    self_check: Option<f64>,
    /// A self-check run never writes the settings.
    no_save: bool,
}

impl App {
    /// A panel fed by `rx`, commanding through `tx`; `lang`: the language to start with.
    pub fn new(st: Settings, lang: Lang, rx: Receiver<Snapshot>, tx: Sender<Cmd>, launched: Instant, self_check: Option<f64>) -> Self {
        App {
            saved: st.clone(),
            st,
            lang,
            last_save: Instant::now(),
            rx,
            tx,
            snap: Snapshot::default(),
            pending: [None, None, None],
            confirm: None,
            log_tab: 1,
            log_auto: true,
            filtered: Filtered::default(),
            run_number: 0,
            run_touched: false,
            copied_at: None,
            launched,
            m: Metrics { created_ms: launched.elapsed().as_secs_f64() * 1000.0, ..Metrics::default() },
            self_check,
            no_save: self_check.is_some(),
        }
    }

    fn tab(&self) -> Tab {
        Tab::from_index(self.st.tab)
    }

    fn send(&mut self, c: Cmd, job: Option<(usize, PendKind)>) {
        if let Some((j, kind)) = job {
            self.pending[j] = Some(Pending { kind, since: Instant::now(), notices_at: self.snap.notices.last().map(|n| n.at) });
        }
        let _ = self.tx.send(c);
    }

    fn running(&self, j: usize) -> bool {
        let p = &self.snap.procs;
        match j {
            0 => !p.translator.is_empty(),
            1 => !p.precompile.is_empty(),
            _ => !p.game.is_empty(),
        }
    }

    fn settle_pending(&mut self) {
        for j in 0..3 {
            let running = self.running(j);
            let Some(p) = &self.pending[j] else { continue };
            let newer_error = self.snap.notices.last().is_some_and(|n| n.error && Some(n.at) != p.notices_at);
            let done = match p.kind {
                PendKind::Start => running || p.since.elapsed() > Duration::from_secs(30),
                PendKind::Stop => !running || p.since.elapsed() > Duration::from_secs(600),
            };
            if done || newer_error {
                self.pending[j] = None;
            }
        }
    }

    fn pending_label(&self, j: usize) -> Option<&'static str> {
        self.pending[j].as_ref().map(|p| match p.kind {
            PendKind::Start => S::Starting.t(self.lang),
            PendKind::Stop => S::Stopping.t(self.lang),
        })
    }

    /// A button that needs a second click within 5 s.
    fn confirm_button(&mut self, ui: &mut Ui, id: &'static str, label: &str, enabled: bool) -> bool {
        let armed = self.confirm.is_some_and(|(c, t)| c == id && t.elapsed() < Duration::from_secs(5));
        let text = if armed { S::ConfirmAgain.f(self.lang, &[&label]) } else { label.to_string() };
        let r = ui.add_enabled(enabled, egui::Button::new(text));
        if r.clicked() {
            if armed {
                self.confirm = None;
                return true;
            }
            self.confirm = Some((id, Instant::now()));
        }
        false
    }

    // ------------------------------------------------------------------------------------------------------------
    // Header and tab bar.

    fn header(&mut self, ui: &mut Ui) {
        let l = self.lang;
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("PROJECT L6").strong());
            // The language switch: TR | EN.
            ui.separator();
            let r1 = ui.selectable_label(l == Lang::Tr, S::LangTr.t(l)).on_hover_text(S::LangTip.t(l));
            ui.label("|");
            let r2 = ui.selectable_label(l == Lang::En, S::LangEn.t(l)).on_hover_text(S::LangTip.t(l));
            if r1.clicked() {
                self.lang = Lang::Tr;
                self.st.lang = Some(Lang::Tr);
            }
            if r2.clicked() {
                self.lang = Lang::En;
                self.st.lang = Some(Lang::En);
            }
            ui.separator();
            let l = self.lang;
            let sys = self.snap.sys;
            let low_disk = sys.disk_total > 0 && sys.disk_free < 20_000_000_000;
            let c = if low_disk { red(ui) } else { ui.visuals().text_color() };
            ui.label(RichText::new(S::DiskFree.f(l, &[&bytes(l, sys.disk_free)])).color(c));
            ui.label(S::RamFree.f(l, &[&bytes(l, sys.ram_avail), &bytes(l, sys.ram_total)]));
            ui.separator();
            gpu_chips(ui, &self.snap, l);
            ui.separator();
            for (j, k) in [S::JobTranslate, S::JobPrecompile, S::JobGame].iter().enumerate() {
                let on = self.running(j);
                let c = if on { green(ui) } else { dim(ui) };
                ui.label(RichText::new(format!("{} {}", if on { "●" } else { "○" }, k.t(l))).color(c));
            }
            if !self.snap.procs.build.is_empty() {
                let b = S::JobBuild.f(l, &[&self.snap.procs.build.join(", ")]);
                ui.label(RichText::new(format!("● {b}")).color(orange(ui)));
            }
        });
        if self.tab() != Tab::Overview {
            let (text, color) = self.waiting_sentence(ui);
            ui.add(egui::Label::new(RichText::new(&text).strong().color(color)).truncate()).on_hover_text(&text);
        }
    }

    fn tab_bar(&mut self, ui: &mut Ui) {
        let l = self.lang;
        ui.horizontal_wrapped(|ui| {
            for t in TABS {
                let mut text = t.label(l).to_string();
                let mut color = None;
                if let Some(j) = t.job() {
                    if self.running(j) || self.pending[j].is_some() {
                        text.push_str(" ●");
                        color = Some(green(ui));
                    }
                    if j == 2 && self.snap.play.device_lost.is_some() {
                        text.push_str(" !");
                        color = Some(red(ui));
                    }
                }
                let mut rt = RichText::new(text).size(15.0);
                if self.tab() == t {
                    rt = rt.strong();
                }
                if let Some(c) = color {
                    rt = rt.color(c);
                }
                if ui.selectable_label(self.tab() == t, rt).clicked() {
                    self.st.tab = t.index();
                }
            }
        });
    }

    fn waiting_sentence(&self, ui: &Ui) -> (String, Color32) {
        let (s, l) = (&self.snap, self.lang);
        if self.running(0) {
            let t = &s.tr;
            let eta = if t.eta_s >= 0.0 { S::EtaSuffix.f(l, &[&dur(l, t.eta_s)]) } else { String::new() };
            return (S::WaitTr.f(l, &[&tr_phase(l, &t.phase), &t.done, &t.total, &eta]), ui.visuals().text_color());
        }
        if self.running(1) {
            let p = &s.pre;
            let eta = p.eta_min.map_or(String::new(), |m| S::EtaSuffix.f(l, &[&dur(l, m * 60.0)]));
            let stop = if s.stop_requested { S::StopSuffix.t(l) } else { "" };
            return (S::WaitPre.f(l, &[&pre_phase(l, &p.phase), &p.done, &p.total, &eta, &stop]), ui.visuals().text_color());
        }
        if self.running(2) {
            let st = s.play.state();
            return (S::WaitGame.f(l, &[&st.sentence(l)]), state_color(ui, &st));
        }
        (S::WaitNone.t(l).into(), dim(ui))
    }

    fn start_stop_row(&mut self, ui: &mut Ui, j: usize, job: Job) -> (bool, bool) {
        let l = self.lang;
        let why = blocked(&self.snap.procs, job).map(|m| m.render(l));
        let pend = self.pending_label(j);
        let mut start = false;
        let mut stop = false;
        ui.horizontal_wrapped(|ui| {
            let can_start = why.is_none() && pend.is_none();
            let r = ui.add_enabled(can_start, egui::Button::new(RichText::new(S::Start.t(l)).strong()));
            if let Some(w) = &why {
                r.clone().on_disabled_hover_text(S::CannotStart.f(l, &[w]));
            }
            start = r.clicked();
            if j == 0 {
                stop = ui.add_enabled(self.running(0) && pend.is_none(), egui::Button::new(S::Stop.t(l))).clicked();
            }
            if let Some(p) = pend {
                ui.spinner();
                ui.label(p);
            } else if let Some(w) = &why {
                if !self.running(j) {
                    ui.label(RichText::new(S::CannotStart.f(l, &[w])).color(orange(ui)));
                }
            }
        });
        (start, stop)
    }

    fn status(&self, ui: &mut Ui, running: bool, exit: Option<Option<i32>>) {
        let l = self.lang;
        if running {
            ui.label(RichText::new(S::Running.t(l)).color(green(ui)));
        } else if let Some(e) = exit {
            let (text, c) = match e {
                Some(0) => (S::ExitOk.t(l).to_string(), dim(ui)),
                Some(n) => (S::ExitErr.f(l, &[&n]), red(ui)),
                None => (S::ExitKilled.t(l).to_string(), orange(ui)),
            };
            ui.label(RichText::new(text).color(c));
        } else {
            ui.label(RichText::new(S::Idle.t(l)).color(dim(ui)));
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // Overview.

    fn page_overview(&mut self, ui: &mut Ui) {
        let l = self.lang;
        let (text, color) = self.waiting_sentence(ui);
        headline(ui, &text, color, None, None);
        ui.add_space(6.0);
        ui.label(RichText::new(S::Jobs.t(l)).strong());
        // Translation.
        let t = &self.snap.tr;
        let tr = (t.total > 0).then(|| (t.done as f32 / t.total as f32, S::PhaseProgress.f(l, &[&tr_phase(l, &t.phase), &t.done, &t.total])));
        self.job_row(ui, 0, S::JobTranslate, tr, Tab::Translate);
        // Precompile.
        let p = &self.snap.pre;
        let pre = (p.total > 0).then(|| (p.done as f32 / p.total as f32, S::PhaseProgress.f(l, &[&pre_phase(l, &p.phase), &p.done, &p.total])));
        self.job_row(ui, 1, S::JobPrecompile, pre, Tab::Precompile);
        // Game.
        let g = self.snap.logs[2].exists.then(|| {
            let st = self.snap.play.state();
            let frac = match &st {
                GameState::Entering { total, left } if *total > 0 => 1.0 - *left as f32 / *total as f32,
                GameState::Scene { .. } | GameState::Intro { .. } => 1.0,
                _ => 0.0,
            };
            (frac, st.sentence(l))
        });
        self.job_row(ui, 2, S::JobGame, g, Tab::Game);
        ui.separator();
        let wide = ui.available_width() >= WIDE;
        let left = |ui: &mut Ui, me: &mut Self| {
            ui.label(RichText::new(S::Machine.t(l)).strong());
            let sys = me.snap.sys;
            if sys.disk_total > 0 {
                let used = 1.0 - sys.disk_free as f32 / sys.disk_total as f32;
                ui.add(ProgressBar::new(used).text(S::DiskFree.f(l, &[&bytes(l, sys.disk_free)])));
            }
            if sys.ram_total > 0 {
                let used = 1.0 - sys.ram_avail as f32 / sys.ram_total as f32;
                ui.add(ProgressBar::new(used).text(S::RamFree.f(l, &[&bytes(l, sys.ram_avail), &bytes(l, sys.ram_total)])));
            }
            ui.add_space(4.0);
            me.gpu_block(ui, false);
        };
        let right = |ui: &mut Ui, me: &mut Self| {
            ui.label(RichText::new(S::LastResults.t(l)).strong());
            me.last_results(ui);
            ui.add_space(6.0);
            crate::times_ui::census_box(ui, me.snap.census.as_deref(), l);
        };
        if wide {
            ui.columns(2, |c| {
                let (a, b) = c.split_at_mut(1);
                left(&mut a[0], self);
                right(&mut b[0], self);
            });
        } else {
            left(ui, self);
            ui.separator();
            right(ui, self);
        }
    }

    fn job_row(&mut self, ui: &mut Ui, j: usize, name: S, bar: Option<(f32, String)>, tab: Tab) {
        let l = self.lang;
        let running = self.running(j);
        ui.horizontal(|ui| {
            let c = if running { green(ui) } else { dim(ui) };
            let w = (ui.available_width() * 0.18).clamp(90.0, 180.0);
            let h = ui.spacing().interact_size.y;
            ui.allocate_ui_with_layout(Vec2::new(w, h), Layout::left_to_right(Align::Center), |ui| {
                ui.set_min_width(w);
                let mark = if running { "●" } else { "○" };
                ui.add(egui::Label::new(RichText::new(format!("{mark} {}", name.t(l))).strong().color(c)).truncate());
            });
            let bw = (ui.available_width() - 70.0).max(80.0);
            match bar {
                Some((f, text)) => {
                    ui.add(ProgressBar::new(f.clamp(0.0, 1.0)).desired_width(bw).text(text.clone())).on_hover_text(text);
                }
                None => {
                    let text = match self.pending_label(j) {
                        Some(p) => p.to_string(),
                        None if running => S::Running.t(l).to_string(),
                        None => S::Idle.t(l).to_string(),
                    };
                    ui.allocate_ui_with_layout(Vec2::new(bw, h), Layout::left_to_right(Align::Center), |ui| {
                        ui.set_min_width(bw);
                        ui.label(RichText::new(text).color(dim(ui)));
                    });
                }
            }
            if ui.small_button(S::OpenTab.t(l)).clicked() {
                self.st.tab = tab.index();
            }
        });
    }

    fn last_results(&mut self, ui: &mut Ui) {
        let l = self.lang;
        let mut any = false;
        let t = self.snap.tr.clone();
        if let Some(sm) = &t.summary {
            any = true;
            kv(ui, S::JobTranslate.t(l), sm.as_str()).on_hover_text(sm);
        }
        let p = self.snap.pre.clone();
        if p.finished || p.journal_summary.is_some() {
            any = true;
            if let Some(j) = &p.journal_summary {
                kv(ui, S::PreSplitGfx.t(l), j.as_str()).on_hover_text(j);
            }
            if let Some(d) = &p.deferred_summary {
                kv(ui, S::PreSplitCompute.t(l), d.as_str()).on_hover_text(d);
            }
        }
        if self.ingame_rows(ui) {
            any = true;
        }
        if !self.running(2) && self.snap.logs[2].exists && self.snap.play.lines > 0 {
            any = true;
            let st = self.snap.play.state();
            kv(ui, S::LastGameRun.t(l), RichText::new(st.sentence(l)).color(state_color(ui, &st)));
        }
        if !any {
            ui.label(RichText::new(S::NoResults.t(l)).color(dim(ui)));
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // GPU.

    /// The GPU's numbers; `graphs`: with the 5-minute graphs and the game's share.
    fn gpu_block(&mut self, ui: &mut Ui, graphs: bool) {
        let l = self.lang;
        let g = self.snap.gpu.clone();
        let h = &self.snap.gpu_hist;
        let title = match &g.adapter {
            Some(a) => format!("{} — {a}", S::GpuTitle.t(l)),
            None => S::GpuTitle.t(l).to_string(),
        };
        ui.label(RichText::new(title).strong()).on_hover_text(probe_text(&self.snap, l));
        if self.snap.gpu_backends.is_empty() {
            ui.label(RichText::new(S::NoSource.t(l)).color(dim(ui)));
            return;
        }
        // VRAM.
        let vram = match (g.vram_used, g.vram_total) {
            (Some((u, src)), Some(t)) => {
                let near = gpu::vram_near_full(u, t);
                let text = S::ChipVram.f(l, &[&num(l, gpu::bytes_to_gb(u), 1), &num(l, gpu::bytes_to_gb(t), 1)]);
                let mut bar = ProgressBar::new((u as f64 / t as f64) as f32).text(text);
                if near {
                    bar = bar.fill(red(ui));
                }
                let mut tip = S::ChipTip.f(l, &[&src_name(src, l)]);
                if let (Some(n), Some(w)) = (g.nvml_vram_used, g.win_vram_used) {
                    tip += &format!("\n{}", S::VramCompare.f(l, &[&bytes(l, n), &bytes(l, w)]));
                }
                if near {
                    tip += &format!("\n{}", S::VramNear.t(l));
                }
                Some((bar, tip))
            }
            _ => None,
        };
        if let Some((bar, tip)) = vram {
            ui.label(RichText::new(S::OsVram.t(l)).color(dim(ui)));
            ui.add(bar).on_hover_text(tip);
            if graphs {
                sparkline(ui, &h.vram_gb, blue(ui), g.vram_total.map(|t| gpu::bytes_to_gb(t) as f32), l, "GB");
            }
        }
        if graphs {
            if let Some((c, heap, budget)) = self.snap.play.vram {
                kv(ui, S::VulkanVram.t(l), S::VulkanVramVal.f(l, &[&num(l, c, 0), &num(l, heap, 0), &num(l, budget, 0)]));
            }
            if g.game_vram.is_some() || g.game_load.is_some() {
                let gv = g.game_vram.map_or("—".into(), |b| bytes(l, b));
                let gl = g.game_load.map_or("—".into(), |x| num(l, x as f64, 0));
                kv(ui, S::GameShare.t(l), S::GameShareVal.f(l, &[&gv, &gl])).on_hover_text(S::ChipTip.f(l, &[&S::SrcWin.t(l)]));
            }
        }
        let val = |x: Option<(f32, Src)>, k: S, dec: usize| -> (String, String) {
            match x {
                Some((v, s)) => (k.f(l, &[&num(l, v as f64, dec)]), S::ChipTip.f(l, &[&src_name(s, l)])),
                None => (S::ChipNone.t(l).to_string(), S::NoSource.t(l).to_string()),
            }
        };
        let (lt, ltip) = val(g.load, S::PctVal, 0);
        kv(ui, S::Load.t(l), lt).on_hover_text(ltip);
        if graphs {
            sparkline(ui, &h.load, green(ui), Some(100.0), l, "%");
            if g.game_load.is_some() {
                sparkline(ui, &h.game_load, orange(ui), Some(100.0), l, "%");
            }
        }
        let (mut pt, mut ptip) = val(g.power_w, S::ChipPower, 0);
        if let (Some((p, _)), Some(lim)) = (g.power_w, g.power_limit_w) {
            pt = S::PowerVal.f(l, &[&num(l, p as f64, 0), &num(l, lim as f64, 0)]);
        }
        if g.power_w.is_none() && g.adl_no_power {
            ptip = format!("{}\n{}", S::NoPowerAdl.t(l), S::AmdUntested.t(l));
        }
        kv(ui, S::Power.t(l), pt).on_hover_text(ptip);
        if graphs {
            sparkline(ui, &h.power, orange(ui), g.power_limit_w, l, "W");
        }
        let (mut tt, ttip) = val(g.temp_c, S::ChipTemp, 0);
        if let (Some((t, _)), Some(hs)) = (g.temp_c, g.hotspot_c) {
            tt = S::TempHot.f(l, &[&num(l, t as f64, 0), &num(l, hs as f64, 0)]);
        }
        kv(ui, S::Temp.t(l), tt).on_hover_text(ttip);
        if graphs {
            sparkline(ui, &h.temp, red(ui), Some(100.0), l, "°C");
            if g.fan_pct.is_some() || g.clock_mhz.is_some() {
                let f = g.fan_pct.map_or("—".into(), |x| num(l, x as f64, 0));
                let c = g.clock_mhz.map_or("—".into(), |x| num(l, x as f64, 0));
                kv(ui, S::FanClock.t(l), S::FanClockVal.f(l, &[&f, &c]));
            }
            let p = self.snap.gpu_peaks;
            if p != gpu::GpuPeaks::default() {
                kv(
                    ui,
                    S::Peaks.t(l),
                    S::PeaksVal.f(l, &[&num(l, p.vram_gb as f64, 1), &num(l, p.game_vram_gb as f64, 1), &num(l, p.load as f64, 0), &num(l, p.power as f64, 0), &num(l, p.temp as f64, 0)]),
                );
            }
        }
    }

    /// The last saved run's in-game compiles: a neutral row (first-seen variants are normal), a warning only when
    /// some were lost (no key / not journaled) or the same keys were compiled in-game in two runs in a row, and the
    /// precompile hint when the compile time was long. False when there is nothing to show.
    fn ingame_rows(&self, ui: &mut Ui) -> bool {
        let l = self.lang;
        let Some((run, g)) = &self.snap.last_run_side else { return false };
        if g.compiled == 0 {
            ui.label(RichText::new(S::PreNoInGame.f(l, &[run])).color(dim(ui)));
            return true;
        }
        let secs = num(l, g.compile_ms / 1000.0, 1);
        ui.add(egui::Label::new(RichText::new(S::PreInGameInfo.f(l, &[run, &g.compiled, &secs, &num(l, g.draw_wait_ms / 1000.0, 1)])).color(dim(ui))).wrap())
            .on_hover_text(S::PreInGameTip.t(l));
        if g.lost() {
            let t = S::PreInGameLost.f(l, &[run, &g.no_key, &g.journal_no]);
            ui.add(egui::Label::new(RichText::new(format!("⚠ {t}")).color(orange(ui))).wrap());
        }
        if let Some(r) = &self.snap.ingame_repeat {
            let names: Vec<String> = r.names.iter().map(|n| crate::parse::gpu_times::display_name(n)).collect();
            let t = S::PreInGameRepeat.f(l, &[&r.count, &names.join(", ")]);
            ui.add(egui::Label::new(RichText::new(format!("⚠ {t}")).color(orange(ui))).wrap()).on_hover_text(r.names.join("\n"));
        }
        if g.compile_ms.max(g.draw_wait_ms) > crate::ingame::HINT_MS {
            ui.add(egui::Label::new(RichText::new(S::PreInGameHint.t(l)).color(dim(ui))).wrap());
        }
        true
    }

    // ------------------------------------------------------------------------------------------------------------
    // Translation.

    fn page_translate(&mut self, ui: &mut Ui) {
        let l = self.lang;
        let running = self.running(0);
        ui.horizontal(|ui| {
            ui.heading(S::JobTranslate.t(l));
            self.status(ui, running, self.snap.tr_exit);
        });
        let o = &mut self.st.translate;
        ui.add_enabled_ui(!running, |ui| {
            ui.radio_value(&mut o.scope, Scope::Used, S::ScopeUsed.t(l));
            if o.scope == Scope::Used {
                ui.add(TextEdit::singleline(&mut o.extra_list).hint_text(S::ExtraListHint.t(l)).desired_width(f32::INFINITY));
            }
            ui.radio_value(&mut o.scope, Scope::All, S::ScopeAll.t(l));
            ui.radio_value(&mut o.scope, Scope::List, S::ScopeList.t(l));
            if o.scope == Scope::List {
                ui.add(TextEdit::singleline(&mut o.list).hint_text(S::ListHint.t(l)).desired_width(f32::INFINITY));
            }
            ui.horizontal_wrapped(|ui| {
                ui.label(S::Mode.t(l));
                ui.radio_value(&mut o.install, false, S::DryRun.t(l));
                ui.radio_value(&mut o.install, true, S::Install.t(l));
            });
            let n = std::thread::available_parallelism().map_or(32, |n| n.get());
            ui.add(egui::Slider::new(&mut o.jobs, 1..=n).text(S::Threads.t(l)));
            ui.horizontal(|ui| {
                ui.label(S::Note.t(l));
                ui.add(TextEdit::singleline(&mut o.note).desired_width(f32::INFINITY));
            });
        });
        let install_phase = self.snap.tr.phase == "install";
        let (start, stop) = self.start_stop_row(ui, 0, Job::Translate);
        if start {
            let o = self.st.translate.clone();
            self.send(Cmd::StartTranslate(o), Some((0, PendKind::Start)));
        }
        if stop {
            if install_phase {
                self.confirm = Some(("tr-stop", Instant::now()));
            } else {
                self.send(Cmd::StopTranslate, Some((0, PendKind::Stop)));
            }
        }
        if install_phase
            && self.confirm.is_some_and(|(c, _)| c == "tr-stop")
            && self.confirm_button(ui, "tr-stop", S::StopAnyway.t(l), true)
        {
            self.send(Cmd::StopTranslate, Some((0, PendKind::Stop)));
        }
        ui.collapsing(S::WhatIfStop.t(l), |ui| {
            ui.add(egui::Label::new(S::WhatIfStopText.t(l)).wrap());
        });
        ui.separator();
        let t = self.snap.tr.clone();
        crate::times_ui::translator_runs(ui, &self.snap.ext_tr, t.lines > 0, l);
        ui.add_space(4.0);
        crate::times_ui::census_box(ui, self.snap.census.as_deref(), l);
        ui.separator();
        if t.lines == 0 {
            ui.label(RichText::new(S::NoTrLog.t(l)).color(dim(ui)));
            // Started outside the panel: its progress shows above when it writes a progress file; say why not.
            if running && !self.snap.ext_tr.is_empty() && self.snap.ext_tr.iter().all(|r| r.progress.is_none()) {
                ui.add(egui::Label::new(RichText::new(S::ExternalTr.t(l)).color(orange(ui))).wrap());
            }
            return;
        }
        let frac = if t.total > 0 { t.done as f32 / t.total as f32 } else { 0.0 };
        ui.add(ProgressBar::new(frac).text(S::PhaseProgress.f(l, &[&tr_phase(l, &t.phase), &t.done, &t.total])));
        kv(ui, S::Counts.t(l), S::CountsVal.f(l, &[&t.changed, &t.unchanged, &t.fallback]));
        kv(ui, S::Rate.t(l), S::RateTr.f(l, &[&num(l, t.rate, 2)]));
        kv(ui, S::Left.t(l), if t.phase == "done" { "-".into() } else { dur(l, t.eta_s) });
        kv(ui, S::Elapsed.t(l), dur(l, t.elapsed_s));
        kv(ui, S::LastDone.t(l), &t.current).on_hover_text(&t.current);
        kv(ui, S::PeakMem.t(l), S::MbVal.f(l, &[&t.peak_mb]));
        if let Some(e) = &t.error {
            ui.label(RichText::new(e).color(red(ui)));
        }
        if let Some(sm) = &t.summary {
            ui.add(egui::Label::new(RichText::new(sm).monospace().small()).wrap());
        }
        if t.summary.is_some() && ui.button(S::OpenReport.t(l)).clicked() {
            self.send(Cmd::Open(env::translator_report()), None);
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // Precompile.

    fn page_precompile(&mut self, ui: &mut Ui) {
        let l = self.lang;
        let running = self.running(1);
        ui.horizontal(|ui| {
            ui.heading(S::JobPrecompile.t(l));
            self.status(ui, running, None);
            if let Some(p) = self.snap.procs.precompile.first() {
                ui.label(RichText::new(S::Pid.f(l, &[&p.pid])).small().color(dim(ui))).on_hover_text(&p.cmd);
            }
        });
        ui.add_enabled_ui(!running, |ui| {
            ui.horizontal_wrapped(|ui| {
                for (i, k) in i18n::PRECOMPILE_MODES.iter().enumerate() {
                    ui.radio_value(&mut self.st.precompile_mode, i, k.t(l));
                }
            });
        });
        let (start, _) = self.start_stop_row(ui, 1, Job::Precompile);
        if start {
            let m = self.st.precompile_mode;
            self.send(Cmd::StartPrecompile(m), Some((1, PendKind::Start)));
        }
        ui.horizontal_wrapped(|ui| {
            let can = running && !self.snap.stop_requested;
            if ui.add_enabled(can, egui::Button::new(S::SaveStop.t(l))).on_hover_text(S::SaveStopTip.t(l)).clicked() {
                self.send(Cmd::SavePrecompile, Some((1, PendKind::Stop)));
            }
            if self.confirm_button(ui, "pre-kill", S::ForceStop.t(l), running) {
                self.send(Cmd::KillPrecompile, Some((1, PendKind::Stop)));
            }
            if self.snap.stop_requested && running {
                ui.label(RichText::new(S::SavingStopping.t(l)).color(orange(ui)));
            }
        });
        // What the last game run compiled in the game (normal for first-seen variants; a warning only for real misses).
        self.ingame_rows(ui);
        ui.separator();
        let p = self.snap.pre.clone();
        let lv = &self.snap.logs[1];
        if !lv.exists {
            ui.label(RichText::new(S::NoPreLog.t(l)).color(dim(ui)));
            return;
        }
        if lv.behind {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(S::ReadingLog.t(l));
            });
        }
        if !running {
            let k = if p.finished { S::PreFinished } else { S::PreNotRunning };
            ui.label(RichText::new(k.t(l)).color(dim(ui)));
        }
        let frac = if p.total > 0 { p.done as f32 / p.total as f32 } else { 0.0 };
        ui.add(ProgressBar::new(frac).text(S::PhaseProgress.f(l, &[&pre_phase(l, &p.phase), &p.done, &p.total])));
        // Graphics vs compute.
        for (k, v) in [(S::PreSplitGfx, p.journal_progress), (S::PreSplitCompute, p.deferred_progress)] {
            if let Some((d, t)) = v {
                let f = if t > 0 { d as f32 / t as f32 } else { 0.0 };
                ui.add(ProgressBar::new(f).text(S::PhaseProgress.f(l, &[&k.t(l), &d, &t])).fill(blue(ui).gamma_multiply(0.7)));
            }
        }
        crate::times_ui::plan_rows(ui, &p, l);
        if p.giants_total > 0 {
            let g = p.giants_done as f32 / p.giants_total as f32;
            ui.add(ProgressBar::new(g).text(S::Giants.f(l, &[&p.giants_done, &p.giants_total])));
        }
        let wide = ui.available_width() >= WIDE;
        let numbers = |ui: &mut Ui| {
            kv(ui, S::InFlight.t(l), S::InFlightVal.f(l, &[&p.in_flight, &p.in_flight_giants]));
            kv(ui, S::Rate.t(l), S::PreRate.f(l, &[&num(l, p.mods_per_min, 1), &num(l, p.giants_per_min, 1)]));
            kv(ui, S::Left.t(l), p.eta_min.map_or(S::Unknown.t(l).into(), |m| dur(l, m * 60.0)));
            kv(ui, S::RunTime.t(l), p.run_min.map_or("-".into(), |m| dur(l, m * 60.0)));
            let save = match &p.last_write {
                None => S::NotYet.t(l).into(),
                Some(w) => {
                    let mut s = S::SaveVal.f(l, &[&bytes(l, w.bytes), &num(l, w.secs, 0)]);
                    if let Some(m) = w.run_min {
                        s += &S::SaveAtMin.f(l, &[&num(l, m, 1)]);
                    }
                    if let Some(t) = w.seen_at {
                        let age = SystemTime::now().duration_since(t).unwrap_or_default().as_secs_f64();
                        s += &format!(", {}", S::Ago.f(l, &[&dur(l, age)]));
                    }
                    s
                }
            };
            kv(ui, S::LastSave.t(l), save);
            if let Some(b) = p.loaded_bytes {
                kv(ui, S::Loaded.t(l), bytes(l, b));
            }
            let failed = p.failed();
            let c = if failed > 0 { red(ui) } else { ui.visuals().text_color() };
            kv(ui, S::Failed.t(l), RichText::new(failed.to_string()).color(c));
            if p.phys_mib > 0 {
                let phys = p.phys_mib as f32;
                ui.add(ProgressBar::new(p.ws_mib as f32 / phys).text(S::MemWs.f(l, &[&p.ws_mib])));
                ui.add(ProgressBar::new(p.committed_mib as f32 / phys).text(S::MemCommit.f(l, &[&p.committed_mib])));
                ui.add(ProgressBar::new(p.free_mib as f32 / phys).text(S::MemFree.f(l, &[&p.free_mib, &p.phys_mib])).fill(green(ui).gamma_multiply(0.6)));
            }
            if p.journal_summary.is_some() || p.deferred_summary.is_some() {
                ui.label(RichText::new(S::PreSummary.t(l)).strong());
            }
            if let Some(j) = &p.journal_summary {
                ui.add(egui::Label::new(RichText::new(S::JournalSum.f(l, &[j])).small()).wrap());
            }
            if let Some(d) = &p.deferred_summary {
                ui.add(egui::Label::new(RichText::new(S::DeferredSum.f(l, &[d])).small()).wrap());
            }
        };
        let recent = |ui: &mut Ui| {
            ui.label(RichText::new(S::RecentTitle.f(l, &[&p.finished_count])).strong());
            for f in p.recent.iter().rev() {
                let full = match f.words {
                    Some(w) => S::Words.f(l, &[&f.name, &w]),
                    None => f.name.clone(),
                };
                let (how, c) = match f.how.as_str() {
                    "compiled" => (S::Compiled.t(l), green(ui)),
                    "cached" => (S::Cached.t(l), dim(ui)),
                    x => (x, dim(ui)),
                };
                name_row(ui, &f.name, &full, &S::DurS.f(l, &[&num(l, f.ms as f64 / 1000.0, 1)]), RichText::new(how).color(c));
            }
        };
        if wide {
            ui.columns(2, |c| {
                numbers(&mut c[0]);
                recent(&mut c[1]);
            });
        } else {
            numbers(ui);
            recent(ui);
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // Game.

    fn page_game(&mut self, ui: &mut Ui) {
        let l = self.lang;
        let running = self.running(2);
        ui.horizontal(|ui| {
            ui.heading(S::JobGame.t(l));
            self.status(ui, running, None);
            if let Some(p) = self.snap.procs.game.first() {
                ui.label(RichText::new(S::Pid.f(l, &[&p.pid])).small().color(dim(ui))).on_hover_text(&p.cmd);
            }
        });
        if !self.run_touched {
            self.run_number = self.snap.highest_run + 1;
        }
        egui::CollapsingHeader::new(S::StartSettings.t(l)).id_salt("game-settings").default_open(!running).show(ui, |ui| {
            ui.add_enabled_ui(!running, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(S::RunNo.t(l));
                    if ui.add(egui::DragValue::new(&mut self.run_number).range(1..=99999)).changed() {
                        self.run_touched = true;
                    }
                    ui.label(RichText::new(S::LastSaved.f(l, &[&self.snap.highest_run])).color(dim(ui)));
                    if self.run_touched && ui.small_button(S::Auto.t(l)).clicked() {
                        self.run_touched = false;
                    }
                });
                let g = &mut self.st.game;
                ui.horizontal(|ui| {
                    ui.label(S::ShaderTree.t(l));
                    ui.add(TextEdit::singleline(&mut g.tree).desired_width(f32::INFINITY));
                });
                ui.label(S::ExtraEnv.t(l));
                ui.add(TextEdit::singleline(&mut g.extra).desired_width(f32::INFINITY));
                ui.label(S::KeepFlag.t(l));
            });
        });
        let (start, _) = self.start_stop_row(ui, 2, Job::Game);
        if start {
            let (o, n) = (self.st.game.clone(), self.run_number);
            self.send(Cmd::StartGame(o, n), Some((2, PendKind::Start)));
        }
        ui.horizontal_wrapped(|ui| {
            if self.confirm_button(ui, "game-kill", S::Close.t(l), running) {
                self.send(Cmd::KillGame, Some((2, PendKind::Stop)));
            }
            let n = self.snap.game_run.unwrap_or(self.run_number);
            let exists = self.snap.highest_run >= n && crate::jobs::saved_run_path(n).exists();
            let r = ui
                .add_enabled(self.snap.logs[2].exists && !exists, egui::Button::new(S::KeepLog.f(l, &[&n])))
                .on_hover_text(S::KeepLogTip.t(l));
            if exists {
                r.clone().on_disabled_hover_text(S::KeepLogExists.t(l));
            }
            if r.clicked() {
                self.send(Cmd::KeepLog(n), None);
            }
        });
        ui.separator();
        if !self.snap.logs[2].exists {
            ui.label(RichText::new(S::NoPlayLog.t(l)).color(dim(ui)));
            self.gpu_block(ui, true);
            return;
        }
        if !running {
            ui.label(RichText::new(S::GameNotRunning.t(l)).color(dim(ui)));
        }
        // The answer: what the game is doing now.
        let st = self.snap.play.state();
        let how = st.how(l);
        headline(ui, &st.sentence(l), state_color(ui, &st), Some(S::Estimate.t(l)), Some(how));
        if self.snap.play.device_lost.is_some() {
            self.loss_box(ui);
        }
        egui::CollapsingHeader::new(S::BreakTitle.t(l)).id_salt("breakdown").default_open(true).show(ui, |ui| {
            crate::times_ui::frame_breakdown(ui, &self.snap.play.gt, self.snap.census.as_deref(), l);
        });
        let wide = ui.available_width() >= WIDE;
        if wide {
            ui.columns(2, |c| {
                let (a, b) = c.split_at_mut(1);
                self.game_left(&mut a[0]);
                self.game_right(&mut b[0]);
            });
        } else {
            self.game_left(ui);
            ui.separator();
            self.game_right(ui);
        }
        ui.separator();
        self.timeline(ui);
        ui.separator();
        let gt = &self.snap.play.gt;
        if ui.available_width() >= WIDE {
            ui.columns(2, |c| {
                crate::times_ui::system_box(&mut c[0], gt, l);
                crate::times_ui::black_box(&mut c[1], gt, l);
            });
        } else {
            crate::times_ui::system_box(ui, gt, l);
            ui.separator();
            crate::times_ui::black_box(ui, gt, l);
        }
    }

    fn loss_box(&mut self, ui: &mut Ui) {
        let l = self.lang;
        let Some(d) = self.snap.play.device_lost.clone() else { return };
        let gt = self.snap.play.gt.clone();
        let r = red(ui);
        egui::Frame::group(ui.style()).stroke(Stroke::new(2.0, r)).fill(r.gamma_multiply(0.08)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            // In plain words first; the log's own words under "Ayrıntı".
            crate::times_ui::loss_plain(ui, &d, &gt, l);
            ui.horizontal(|ui| {
                if ui.button(S::CopyDetails.t(l)).clicked() {
                    let mut s = d.summary(l);
                    if let Some(x) = &gt.slow {
                        s += &format!("{}\n", x.raw);
                    }
                    for v in &d.verdict_lines {
                        s += &format!("{v}\n");
                    }
                    ui.ctx().copy_text(s);
                    self.copied_at = Some(Instant::now());
                }
                if self.copied_at.is_some_and(|t| t.elapsed() < Duration::from_secs(4)) {
                    ui.label(RichText::new(S::Copied.t(l)).color(dim(ui)));
                }
            });
            egui::CollapsingHeader::new(S::Details.t(l)).id_salt("loss-details").show(ui, |ui| {
                kv(ui, S::LossKindL.t(l), RichText::new(d.kind_text(l)).color(r)).on_hover_text(S::LossTip.t(l));
                if let Some(p) = &d.pipeline {
                    kv(ui, S::LossPipeline.t(l), p.as_str()).on_hover_text(p);
                }
                if let Some(i) = d.inside() {
                    kv(ui, S::LossWhere.t(l), if i { S::LossInside.t(l) } else { S::LossOutside.t(l) }).on_hover_text(d.where_lines.join("\n"));
                }
                if let Some(b) = &d.band {
                    kv(ui, S::LossBand.t(l), b.as_str()).on_hover_text(b);
                }
                if let Some(v) = &d.verdict {
                    kv(ui, S::LossVerdict.t(l), v.as_str()).on_hover_text(v);
                }
                crate::times_ui::loss_extra(ui, &gt, l);
                if !d.verdict_lines.is_empty() {
                    ui.label(RichText::new(S::VerdictLines.t(l)).strong());
                    for v in &d.verdict_lines {
                        ui.add(egui::Label::new(RichText::new(v).monospace().small()).wrap());
                    }
                }
                ui.label(RichText::new(S::RecentLines.t(l)).strong());
                for line in &d.lines {
                    ui.add(egui::Label::new(RichText::new(line).monospace().small().color(r)).truncate()).on_hover_text(line);
                }
            });
        });
    }

    fn game_left(&mut self, ui: &mut Ui) {
        let l = self.lang;
        let p = &self.snap.play;
        ui.label(RichText::new(S::Frames.t(l)).strong());
        let now = p.fps_now().map_or("—".into(), |f| num(l, f, 1));
        let avg = p.fps_scene_avg().map_or("—".into(), |f| num(l, f, 1));
        kv(ui, S::FpsNowAvg.t(l), S::FpsPair.f(l, &[&now, &avg]));
        sparkline(ui, &p.fps_hist, green(ui), None, l, "fps");
        if let Some(s) = p.secs_without_frame() {
            let c = if s >= crate::parse::play::WAIT_S { orange(ui) } else { ui.visuals().text_color() };
            kv(ui, S::NoFrameFor.t(l), RichText::new(dur(l, s)).color(c));
        }
        if let Some(Title::Waiting { compiling: Some(c), .. }) = &p.title {
            kv(ui, S::TitleCompiling.t(l), c.to_string()).on_hover_text(self.snap.title.clone().unwrap_or_default());
        }
        ui.add_space(4.0);
        ui.label(RichText::new(S::Compiles.t(l)).strong());
        ui.label(S::CompilesSplit.f(l, &[&p.gfx_calls, &p.compute_calls, &p.compute_giants, &p.first_use]));
        // Most creations come from the caches; the real compiles apart.
        let real = if p.new_compiles > 0 {
            RichText::new(S::RealCompilesVal.f(l, &[&p.new_compiles, &ms_short(l, p.new_longest_ms)])).color(orange(ui))
        } else {
            RichText::new(S::RealCompilesNone.t(l)).color(green(ui))
        };
        kv(ui, S::RealCompiles.t(l), real);
        if let Some(c) = p.caches {
            let t = match p.expected_pipelines {
                Some(e) if e > 0 => S::FromCacheValTotal.f(l, &[&(c.0 + c.1), &e]),
                _ => S::FromCacheVal.f(l, &[&(c.0 + c.1)]),
            };
            kv(ui, S::FromCache.t(l), t);
        }
        kv(ui, S::CompileTime.t(l), S::CompileTimeVal.f(l, &[&dur(l, p.gfx_ms / 1000.0), &dur(l, p.compute_ms / 1000.0)]));
        kv(ui, S::Waits.t(l), format!("{} / {}", p.gfx_waits, p.draw_waits));
        if let Some(b) = &p.building {
            kv(ui, S::Building.t(l), RichText::new(S::BuildingVal.f(l, &[&b.needed, &b.threads])).color(orange(ui)));
            for n in &b.names {
                name_row(ui, &crate::parse::gpu_times::display_name(n), n, "", RichText::new(S::FirstUseTag.t(l)).color(orange(ui)));
            }
        }
        if !p.running_ms.is_empty() {
            let longest = p.running_ms.iter().copied().fold(0.0, f64::max);
            kv(ui, S::RunningCreations.t(l), RichText::new(S::RunningCreationsVal.f(l, &[&p.running_ms.len(), &dur(l, longest / 1000.0)])).color(orange(ui)));
        }
        if let Some((ms, n, name, sms)) = &p.last_build_wait {
            kv(ui, S::LastBuildWait.t(l), S::LastBuildWaitVal.f(l, &[&num(l, *ms, 0), n, name, &num(l, *sms, 0)]));
        }
        ui.label(RichText::new(S::LastCompiled.t(l)).color(dim(ui)));
        if p.recent.is_empty() {
            ui.label(RichText::new(S::NoneYet.t(l)).color(dim(ui)));
        }
        for c in p.recent.iter().rev() {
            let kind = if c.gfx { S::Gfx.t(l) } else { S::Compute.t(l) };
            let (how, col) = if c.new { (S::HowNew.t(l), orange(ui)) } else { (S::HowCached.t(l), dim(ui)) };
            name_row(ui, &crate::parse::gpu_times::display_name(&c.name), &c.name, &ms_short(l, c.ms), RichText::new(format!("{kind}, {how}")).color(col));
        }
        ui.add_space(4.0);
        crate::times_ui::ingame_row(ui, &p.gt, l);
        if let Some((m, s, c)) = p.caches {
            kv(ui, S::CacheHits.t(l), format!("{m} / {s} / {c}"));
        }
        if let Some((b, c, f, m)) = p.side_write {
            kv(ui, S::SideWrite.t(l), S::SideWriteVal.f(l, &[&bytes(l, b), &c, &f, &m]));
        }
        if let Some(pr) = &p.preload {
            kv(ui, S::Preload.t(l), pr.as_str()).on_hover_text(pr);
        }
    }

    fn game_right(&mut self, ui: &mut Ui) {
        let l = self.lang;
        self.gpu_block(ui, true);
        let p = self.snap.play.clone();
        ui.add_space(4.0);
        ui.label(RichText::new(S::GpuLog.t(l)).strong());
        if let Some(b) = p.gpu_busy {
            kv(ui, S::GpuBusy.t(l), S::PctVal.f(l, &[&num(l, b, 1)]));
        }
        for (pct, cmd) in &p.gpu_top {
            name_row(ui, cmd, cmd, &S::PctVal.f(l, &[&num(l, *pct, 1)]), RichText::new(""));
        }
        ui.add_space(4.0);
        ui.label(RichText::new(S::Process.t(l)).strong());
        let pr = &self.snap.procs;
        if let Some(c) = pr.game_cpu {
            kv(ui, "CPU", S::CpuCores.f(l, &[&num(l, c as f64 / 100.0, 1), &pr.cores]));
        }
        if let Some(m) = pr.game_mem {
            let mut v = bytes(l, m);
            if let Some((ws, pc)) = p.process_mem {
                v += &format!(" ({})", S::LogMem.f(l, &[&num(l, ws, 1), &num(l, pc, 1)]));
            }
            kv(ui, S::WorkingSet.t(l), v);
        } else if let Some((ws, pc)) = p.process_mem {
            kv(ui, S::WorkingSet.t(l), S::LogMem.f(l, &[&num(l, ws, 1), &num(l, pc, 1)]));
        }
        if let Some(a) = p.audio_running() {
            let (t, c) = if a { (S::AudioOn.t(l), green(ui)) } else { (S::AudioOff.t(l), orange(ui)) };
            kv(ui, S::Audio.t(l), RichText::new(t).color(c));
        }
        if p.holds > 0 {
            kv(ui, S::WaitHold.t(l), if p.holding { S::HoldOn.f(l, &[&p.holds]) } else { S::HoldOff.f(l, &[&p.holds]) });
        }
        if let Some((w, a)) = p.main_waiting {
            let pct = if a > 0 { w as f64 * 100.0 / a as f64 } else { 0.0 };
            kv(ui, S::MainWaiting.t(l), S::MainWaitingVal.f(l, &[&num(l, pct, 0), &w, &a]));
        }
        if let Some(h) = &p.heap_sync {
            kv(ui, "PROJECTL6_HEAP_SYNC", h.as_str()).on_hover_text(h);
        }
        if let Some(h) = &p.last_hang {
            kv(ui, S::LastHang.t(l), h.as_str()).on_hover_text(h);
        }
        kv(ui, S::Draws.t(l), p.draws.to_string());
    }

    fn timeline(&mut self, ui: &mut Ui) {
        let l = self.lang;
        let p = &self.snap.play;
        let ms = |x: Option<f64>| x.map_or("—".into(), |v| dur(l, v / 1000.0));
        kv(ui, S::Startup.t(l), S::StartupVal.f(l, &[&ms(p.first_present_ms), &ms(p.first_lit_ms), &ms(p.first_bink_ms)]));
        kv(ui, S::GameClock.t(l), dur(l, p.clock_s));
        ui.label(RichText::new(S::Timeline.t(l)).strong());
        ui.horizontal_wrapped(|ui| {
            for (i, (ph, at)) in p.timeline.iter().enumerate() {
                if i > 0 {
                    ui.label(RichText::new("→").color(dim(ui)));
                }
                ui.label(RichText::new(format!("{} {}", ph.name(l), dur(l, *at))).small());
            }
        });
    }

    // ------------------------------------------------------------------------------------------------------------
    // Log.

    fn page_log(&mut self, ui: &mut Ui) {
        let l = self.lang;
        if self.log_auto {
            for j in [0, 1, 2] {
                if self.running(j) {
                    self.log_tab = j;
                    break;
                }
            }
        }
        ui.horizontal_wrapped(|ui| {
            for (j, k) in [S::JobTranslate, S::JobPrecompile, S::JobGame].iter().enumerate() {
                if ui.selectable_label(self.log_tab == j, k.t(l)).clicked() {
                    self.log_tab = j;
                    self.log_auto = false;
                }
            }
            ui.checkbox(&mut self.log_auto, S::Auto.t(l));
            ui.label(S::Filter.t(l));
            ui.add(TextEdit::singleline(&mut self.st.log_filter).desired_width(180.0).hint_text(S::FilterHint.t(l)));
            ui.checkbox(&mut self.st.log_errors_only, S::ErrorsOnly.t(l));
        });
        let lv = &self.snap.logs[self.log_tab];
        let key = (self.log_tab, lv.version, self.st.log_filter.to_lowercase(), self.st.log_errors_only);
        if key != self.filtered.key || !Arc::ptr_eq(&self.filtered.lines, &lv.lines) {
            let f = &key.2;
            self.filtered.rows = lv
                .lines
                .iter()
                .enumerate()
                .filter(|(_, x)| (!key.3 || x.error) && (f.is_empty() || x.text.to_lowercase().contains(f.as_str())))
                .map(|(i, _)| i)
                .collect();
            self.filtered.lines = Arc::clone(&lv.lines);
            self.filtered.key = key;
        }
        let info = S::LogInfo.f(l, &[&log_path(self.log_tab).display(), &self.filtered.rows.len(), &lv.lines.len(), &bytes(l, lv.offset)]);
        ui.label(RichText::new(info).small().color(dim(ui)));
        let row_h = ui.text_style_height(&egui::TextStyle::Monospace);
        let rows = &self.filtered.rows;
        let lines = &self.filtered.lines;
        let err_c = red(ui);
        ScrollArea::vertical()
            .id_salt(("log", self.log_tab))
            .stick_to_bottom(true)
            .auto_shrink([false, false])
            .show_rows(ui, row_h, rows.len(), |ui, range| {
                for &i in &rows[range] {
                    let x = &lines[i];
                    let mut t = RichText::new(&x.text).monospace();
                    if x.error {
                        t = t.color(err_c);
                    }
                    ui.add(egui::Label::new(t).truncate()).on_hover_text(&x.text);
                }
            });
    }

    /// The last lines of the page's job log (the running job's on the overview).
    fn strip(&mut self, ui: &mut Ui) {
        let l = self.lang;
        let j = self.tab().job().unwrap_or_else(|| (0..3).find(|&j| self.running(j)).unwrap_or(2));
        let lv = &self.snap.logs[j];
        let open = self.st.strip_open;
        let r = egui::CollapsingHeader::new(format!("{} — {}", S::RecentLines.t(l), log_path(j).file_name().map_or(String::new(), |f| f.to_string_lossy().into_owned())))
            .id_salt("strip")
            .open(Some(open))
            .show(ui, |ui| {
                let n = lv.lines.len();
                for x in &lv.lines[n.saturating_sub(STRIP_LINES)..] {
                    let mut t = RichText::new(&x.text).monospace().small();
                    if x.error {
                        t = t.color(red(ui));
                    }
                    ui.add(egui::Label::new(t).truncate()).on_hover_text(&x.text);
                }
            });
        if r.header_response.clicked() {
            self.st.strip_open = !open;
        }
    }

    fn save_settings(&mut self, ctx: &egui::Context) {
        ctx.input(|i| {
            let v = i.viewport();
            if let Some(r) = v.inner_rect {
                self.st.window_size = Some([r.width(), r.height()]);
            }
            if let Some(r) = v.outer_rect {
                self.st.window_pos = Some([r.min.x, r.min.y]);
            }
        });
        let closing = ctx.input(|i| i.viewport().close_requested());
        if self.no_save {
            return;
        }
        if (self.st != self.saved && self.last_save.elapsed() > Duration::from_secs(3)) || (closing && self.st != self.saved) {
            self.st.save();
            self.saved = self.st.clone();
            self.last_save = Instant::now();
        }
    }

    /// `--self-check`: diagnostics for the developer, in English (not part of the UI). It visits every tab and
    /// both languages (without saving the settings).
    fn self_check(&mut self, ctx: &egui::Context) {
        let Some(secs) = self.self_check else { return };
        if self.m.glyphs_ok.is_none() {
            let ok = ctx.fonts_mut(|f| f.has_glyphs(&egui::FontId::proportional(14.0), TURKISH_GLYPHS));
            self.m.glyphs_ok = Some(ok);
        }
        let el = self.launched.elapsed().as_secs_f64();
        // Each tab for a share of the time; the second half in the other language.
        let slot = ((el / secs) * 10.0) as usize;
        self.st.tab = slot % TABS.len();
        let first = *self.m.start_lang.get_or_insert(self.lang);
        self.lang = if slot >= 5 { if first == Lang::Tr { Lang::En } else { Lang::Tr } } else { first };
        if el < secs {
            return;
        }
        self.self_check = None;
        let end_lang = self.lang;
        self.lang = self.saved.lang.unwrap_or(first);
        self.st.tab = self.saved.tab;
        let avg = |v: &[f64]| if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 };
        let max = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
        let s = &self.snap;
        let mut causes: Vec<_> = self.m.causes.iter().collect();
        causes.sort_by(|a, b| b.1.cmp(a.1));
        let tabs: Vec<String> = TABS
            .iter()
            .enumerate()
            .map(|(i, t)| format!("{:?} avg {:.2} max {:.2} ms", t, avg(&self.m.per_tab_ms[i]), max(&self.m.per_tab_ms[i])))
            .collect();
        let g = &s.gpu;
        let gb = |x: Option<u64>| x.map_or("-".to_string(), |b| format!("{:.2} GB", gpu::bytes_to_gb(b)));
        let vram_cmp = match (g.nvml_vram_used, g.win_vram_used) {
            (Some(n), Some(w)) => format!("NVML {:.2} GB vs Windows counter {:.2} GB: differ by {:.0} MB", gpu::bytes_to_gb(n), gpu::bytes_to_gb(w), (n as f64 - w as f64).abs() / 1e6),
            _ => "no comparison (one of the two missing)".into(),
        };
        let pre_plan = format!("plan {:?}; left out {:?}; in-game self-check {:?}", s.pre.plan, s.pre.plan_left.as_ref().map(|x| x.0), s.pre.self_check);
        let gt = &s.play.gt;
        let play_gt = format!(
            "GPU_TIMES on {:?}, period {:?} ms/frame ({} classes, {} top), FRAME_TIMES {:?} ms/frame, slow {:?}, fault kind {:?}, lost spans {}, TDR delay {:?}, preemption {:?}, mesh preferred {:?}, witness modules {}, page map {:?}, in-game {:?}",
            gt.on,
            gt.period().map(|x| x.ms_mean),
            gt.period().map_or(0, |x| x.classes.len()),
            gt.period().map_or(0, |x| x.top.len()),
            gt.frame.as_ref().map(|x| x.wall_mean),
            gt.slow.as_ref().map(|x| x.executing_ms),
            gt.fault_kind,
            gt.lost_spans.len(),
            gt.tdr.as_ref().and_then(|t| t.delay),
            gt.preemption,
            gt.mesh_preferred(),
            gt.witness.len(),
            gt.page_map,
            gt.ingame
        );
        let p = &s.play;
        let text = format!(
            "pl6-panel self-check after {secs:.0} s: window and GL context ready {:.0} ms, first frame {:.0} ms after launch; {} frames; UI build avg {:.2} ms, max {:.2} ms; frame gap avg {:.0} ms, max {:.0} ms; {} snapshots; worker loop {:.1} ms\n\
             per tab: {}\n\
             play.log: {} bytes read, {} lines parsed, behind {}; state now: {} | first PresentX {:?} ms, first lit {:?} ms; fps now {:?}, scene avg {:?}; compiles gfx {} compute {}; errors {}; window title {:?}\n\
             precompile.log: {} bytes read, {} lines parsed, phase '{}', {}/{}, journal {:?}, deferred {:?}\n\
             precompile plan: {pre_plan}\n\
             play timing lines: {play_gt}\n\
             translator log: {} lines, phase '{}', {}/{}, summary {}\n\
             newest saved run in-game compiles (side cache): {:?}\n\
             processes: precompile {:?}, game {:?} (cpu {:?} %, ws {:?}), translator {:?}, build {:?}\n\
             gpu probe: {}\n\
             gpu back-ends loaded: {:?}; adapter {:?}; VRAM total {}, used {} ({:?}); load {:?}; power {:?} W (limit {:?}); temp {:?} C; fan {:?} %; clock {:?} MHz; game VRAM {}, game 3D load {:?}\n\
             vram check: {vram_cmp}\n\
             font has the Turkish letters {TURKISH_GLYPHS}: {:?}; language at the end {:?} (saved choice {:?})\n\
             repaint causes: {:?}\n",
            self.m.created_ms,
            self.m.first_frame_ms.unwrap_or(-1.0),
            self.m.frames,
            avg(&self.m.build_ms),
            max(&self.m.build_ms),
            avg(&self.m.gaps_ms),
            max(&self.m.gaps_ms),
            self.m.snapshots,
            s.worker_ms,
            tabs.join("; "),
            s.logs[2].offset,
            p.lines,
            s.logs[2].behind,
            p.state().sentence(Lang::En),
            p.first_present_ms,
            p.first_lit_ms,
            p.fps_now(),
            p.fps_scene_avg(),
            p.gfx_calls,
            p.compute_calls,
            p.errors,
            s.title,
            s.logs[1].offset,
            s.pre.lines,
            s.pre.phase,
            s.pre.done,
            s.pre.total,
            s.pre.journal_progress,
            s.pre.deferred_progress,
            s.tr.lines,
            s.tr.phase,
            s.tr.done,
            s.tr.total,
            s.tr.summary.is_some(),
            s.last_run_side,
            s.procs.precompile.iter().map(|p| p.pid).collect::<Vec<_>>(),
            s.procs.game.iter().map(|p| p.pid).collect::<Vec<_>>(),
            s.procs.game_cpu,
            s.procs.game_mem,
            s.procs.translator.iter().map(|p| p.pid).collect::<Vec<_>>(),
            s.procs.build,
            s.gpu_probe.join(" | "),
            s.gpu_backends,
            g.adapter,
            gb(g.vram_total),
            gb(g.vram_used.map(|x| x.0)),
            g.vram_used.map(|x| x.1),
            g.load,
            g.power_w,
            g.power_limit_w,
            g.temp_c,
            g.fan_pct,
            g.clock_mhz,
            gb(g.game_vram),
            g.game_load,
            self.m.glyphs_ok,
            end_lang,
            self.saved.lang,
            &causes[..causes.len().min(6)],
        );
        eprint!("{text}");
        let _ = std::fs::create_dir_all(env::panel_dir());
        let _ = std::fs::write(env::panel_dir().join("selfcheck.txt"), &text);
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }
}

/// The header chips: VRAM, GPU load, power, temperature (a missing value shows "—"; the tooltip names the source).
fn gpu_chips(ui: &mut Ui, s: &Snapshot, l: Lang) {
    let g = &s.gpu;
    if s.gpu_backends.is_empty() {
        return;
    }
    let tip = |src: Option<Src>| src.map_or(S::NoSource.t(l).to_string(), |x| S::ChipTip.f(l, &[&src_name(x, l)]));
    match (g.vram_used, g.vram_total) {
        (Some((u, src)), Some(t)) => {
            let near = gpu::vram_near_full(u, t);
            let c = if near { red(ui) } else { ui.visuals().text_color() };
            let mut tt = tip(Some(src));
            if near {
                tt += &format!("\n{}", S::VramNear.t(l));
            }
            ui.label(RichText::new(S::ChipVram.f(l, &[&num(l, gpu::bytes_to_gb(u), 1), &num(l, gpu::bytes_to_gb(t), 1)])).color(c)).on_hover_text(tt);
        }
        (Some((u, src)), None) => {
            ui.label(S::ChipVramUsed.f(l, &[&num(l, gpu::bytes_to_gb(u), 1)])).on_hover_text(tip(Some(src)));
        }
        _ => {
            ui.label(format!("VRAM {}", S::ChipNone.t(l))).on_hover_text(tip(None));
        }
    }
    let chip = |ui: &mut Ui, v: Option<(f32, Src)>, k: S, none: &str, extra: Option<&str>| {
        let (text, src) = match v {
            Some((x, src)) => (k.f(l, &[&num(l, x as f64, 0)]), Some(src)),
            None => (none.to_string(), None),
        };
        let mut t = tip(src);
        if let Some(e) = extra {
            t = format!("{e}\n{t}");
        }
        ui.label(text).on_hover_text(t);
    };
    chip(ui, g.load, S::ChipLoad, &format!("GPU {}", S::ChipNone.t(l)), None);
    let no_power = (g.power_w.is_none() && g.adl_no_power).then(|| format!("{} — {}", S::NoPowerAdl.t(l), S::AmdUntested.t(l)));
    chip(ui, g.power_w, S::ChipPower, &format!("{} W", S::ChipNone.t(l)), no_power.as_deref());
    chip(ui, g.temp_c, S::ChipTemp, &format!("{} °C", S::ChipNone.t(l)), None);
}

fn src_name(s: Src, l: Lang) -> String {
    match s {
        Src::Win => S::SrcWin,
        Src::Nvml => S::SrcNvml,
        Src::Adl => S::SrcAdl,
    }
    .t(l)
    .to_string()
}

fn probe_text(s: &Snapshot, l: Lang) -> String {
    let mut t = S::Backends.f(l, &[&s.gpu_backends.join(", ")]);
    for p in &s.gpu_probe {
        t += "\n";
        t += p;
    }
    t
}

fn state_color(ui: &Ui, st: &GameState) -> Color32 {
    match st {
        GameState::DeviceLost { .. } => red(ui),
        GameState::Waiting { .. } | GameState::Compiling { .. } | GameState::FirstUseWait { .. } => orange(ui),
        GameState::Entering { .. } | GameState::CacheLoading { .. } | GameState::Loading => blue(ui),
        GameState::Scene { .. } | GameState::Intro { .. } => green(ui),
        GameState::Boot => ui.visuals().text_color(),
    }
}

fn log_path(j: usize) -> std::path::PathBuf {
    match j {
        0 => env::translator_log(),
        1 => env::precompile_log(),
        _ => env::play_log(),
    }
}

/// A small graph of the last samples (NaN: a gap), right-aligned; the tooltip gives the highest value.
fn sparkline(ui: &mut Ui, v: &VecDeque<f32>, color: Color32, max: Option<f32>, l: Lang, unit: &str) {
    let w = ui.available_width().max(40.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 34.0), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 2.0, ui.visuals().extreme_bg_color);
    let hi = v.iter().copied().filter(|x| x.is_finite()).fold(0.0f32, f32::max);
    let top = max.unwrap_or(hi).max(hi).max(1e-3);
    let cap = crate::gpu::GPU_HISTORY.max(v.len()) as f32;
    let start = cap - v.len() as f32;
    let mut prev: Option<egui::Pos2> = None;
    for (i, &x) in v.iter().enumerate() {
        if !x.is_finite() {
            prev = None;
            continue;
        }
        let px = rect.left() + (start + i as f32) / (cap - 1.0).max(1.0) * rect.width();
        let py = rect.bottom() - (x / top).clamp(0.0, 1.0) * (rect.height() - 2.0) - 1.0;
        let pt = egui::pos2(px, py);
        if let Some(p) = prev {
            painter.line_segment([p, pt], Stroke::new(1.5, color));
        }
        prev = Some(pt);
    }
    resp.on_hover_text(S::GraphTip.f(l, &[&format!("{} {unit}", num(l, hi as f64, 1))]));
}

/// A state sentence as a headline: the short state (before the first ": ") at a moderate size (1.4x the body text,
/// 1.15x on narrow windows), elided with the full sentence in the tooltip; the detail under it in body size,
/// wrapped (long names and addresses break, never widening the layout) and selectable. `note`: a small label after
/// the state; `tip`: the tooltip of the state and the note.
pub(crate) fn headline(ui: &mut Ui, text: &str, color: Color32, note: Option<&str>, tip: Option<&str>) {
    let (head, detail) = match text.split_once(": ") {
        Some((h, d)) if !h.is_empty() && h.len() <= 60 => (h, Some(d)),
        _ => (text, None),
    };
    let body = egui::TextStyle::Body.resolve(ui.style()).size;
    let size = if ui.available_width() >= 700.0 { body * 1.4 } else { body * 1.15 };
    let hover = match tip {
        Some(t) => format!("{text}\n\n{t}"),
        None => text.to_string(),
    };
    let w = ui.available_width();
    ui.allocate_ui_with_layout(Vec2::new(w, size * 1.35), Layout::right_to_left(Align::Center), |ui| {
        ui.set_max_width(w);
        if let Some(n) = note {
            ui.label(RichText::new(n).small().color(dim(ui))).on_hover_text(&hover);
        }
        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
            ui.add(egui::Label::new(RichText::new(head).size(size).strong().color(color)).truncate()).on_hover_text(&hover);
        });
    });
    if let Some(d) = detail {
        ui.add(egui::Label::new(RichText::new(d).color(color)).wrap().selectable(true));
    }
}

/// A key / value row: the key takes a share of the width (no fixed pixel column, no grid whose measured widths
/// could change from frame to frame), the value the rest, elided when too long.
pub(crate) fn kv(ui: &mut Ui, k: &str, v: impl Into<egui::WidgetText>) -> egui::Response {
    ui.horizontal(|ui| {
        let kw = (ui.available_width() * 0.42).max(60.0);
        let h = ui.spacing().interact_size.y;
        ui.allocate_ui_with_layout(Vec2::new(kw, h), Layout::left_to_right(Align::Center), |ui| {
            ui.set_min_width(kw);
            ui.add(egui::Label::new(RichText::new(k).color(dim(ui))).truncate());
        });
        ui.add(egui::Label::new(v).truncate())
    })
    .inner
}

/// A name (elided, full text in the tooltip), a duration and a note.
pub(crate) fn name_row(ui: &mut Ui, name: &str, full: &str, time: &str, note: RichText) {
    ui.horizontal(|ui| {
        let w = (ui.available_width() - 150.0).max(60.0);
        let h = ui.text_style_height(&egui::TextStyle::Body);
        ui.allocate_ui_with_layout(Vec2::new(w, h), Layout::left_to_right(Align::Center), |ui| {
            ui.set_min_width(w);
            ui.add(egui::Label::new(RichText::new(name).monospace()).truncate()).on_hover_text(full);
        });
        ui.label(time);
        ui.label(note);
    });
}

/// The translator's phase in `l`.
pub(crate) fn tr_phase(l: Lang, p: &str) -> String {
    let k = match p {
        "enumerate" => S::PhEnumerate,
        "prefilter" => S::PhPrefilter,
        "translate" => S::PhTranslate,
        "validate" => S::PhValidate,
        "install" => S::PhInstall,
        "done" => S::PhDone,
        "" => S::PhStart,
        x => return x.to_string(),
    };
    k.t(l).into()
}

/// The precompile's phase in `l` (the log's own phase names `journal` / `deferred` stay as they are).
fn pre_phase(l: Lang, p: &str) -> String {
    match p {
        "done" => S::PhDone.t(l).into(),
        "" => S::PhStart.t(l).into(),
        x => x.to_string(),
    }
}

/// A notice's text in `l`.
fn notice_text(m: &Msg, l: Lang) -> String {
    m.render(l)
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let t = Instant::now();
        if self.m.first_frame_ms.is_none() {
            self.m.first_frame_ms = Some(self.launched.elapsed().as_secs_f64() * 1000.0);
        }
        if let Some(l) = self.m.last_frame {
            self.m.gaps_ms.push(l.elapsed().as_secs_f64() * 1000.0);
        }
        if self.self_check.is_some() {
            for c in ctx.repaint_causes() {
                *self.m.causes.entry(format!("{c:?}")).or_default() += 1;
            }
        }
        while let Ok(s) = self.rx.try_recv() {
            self.snap = s;
            self.m.snapshots += 1;
        }
        self.settle_pending();
        if self.confirm.is_some_and(|(_, t)| t.elapsed() > Duration::from_secs(5)) {
            self.confirm = None;
        }

        egui::TopBottomPanel::top("header").show(ctx, |ui| {
            ui.add_space(4.0);
            self.header(ui);
            if let Some(n) = self.snap.notices.last() {
                if SystemTime::now().duration_since(n.at).unwrap_or_default() < Duration::from_secs(60) {
                    let c = if n.error { red(ui) } else { dim(ui) };
                    let text = notice_text(&n.msg, self.lang);
                    ui.add(egui::Label::new(RichText::new(&text).color(c)).truncate()).on_hover_text(&text);
                }
            }
            ui.separator();
            self.tab_bar(ui);
            ui.add_space(2.0);
        });
        let tab = self.tab();
        if tab != Tab::Log {
            egui::TopBottomPanel::bottom("strip").resizable(false).show(ctx, |ui| self.strip(ui));
        }
        egui::CentralPanel::default().show(ctx, |ui| match tab {
            Tab::Log => self.page_log(ui),
            _ => {
                ScrollArea::vertical().id_salt(("page", tab.index())).auto_shrink([false, false]).show(ui, |ui| match tab {
                    Tab::Overview => self.page_overview(ui),
                    Tab::Translate => self.page_translate(ui),
                    Tab::Precompile => self.page_precompile(ui),
                    _ => self.page_game(ui),
                });
            }
        });
        self.save_settings(ctx);
        self.self_check(ctx);
        self.m.frames += 1;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        self.m.build_ms.push(ms);
        self.m.per_tab_ms[tab.index()].push(ms);
        if self.m.build_ms.len() > 20_000 {
            self.m.build_ms.drain(..10_000);
            self.m.gaps_ms.drain(..self.m.gaps_ms.len().min(10_000));
            for v in &mut self.m.per_tab_ms {
                v.clear();
            }
        }
        self.m.last_frame = Some(Instant::now());
        let busy = (0..3).any(|j| self.running(j)) || self.pending.iter().any(Option::is_some);
        ctx.request_repaint_after(if busy { Duration::from_millis(250) } else { Duration::from_secs(1) });
    }
}
