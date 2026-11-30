//! The game page's timing sections: where a frame's 33 ms go (GPU per class, CPU per bucket, the most expensive
//! pipelines), the system box (TDR, preemption, mesh props), the black box (witness records) and the device-loss
//! additions; and the precompile page's plan / self-check rows.

use crate::app::{dim, green, kv, name_row, orange, red};
use crate::i18n::{num, Lang, S};
use crate::census::{Census, Flavor};
use crate::parse::gpu_times::{display_name, FaultKind, FramePeriod, GpuSlow, GpuTimes, GPU_CLASSES};
use crate::parse::play::DeviceLoss;
use crate::parse::precompile::PrecompileState;
use eframe::egui::{self, Align2, Color32, FontId, Layout, Align, RichText, Sense, Stroke, Ui, Vec2};

/// The frame-time target (30 fps).
pub const TARGET_MS: f64 = 1000.0 / 30.0;

/// Rows of the pipeline table.
const TOP_ROWS: usize = 15;

/// Segment colours (the same in both themes: mid tones that read on dark and light).
const PALETTE: [Color32; 8] = [
    Color32::from_rgb(86, 140, 230),
    Color32::from_rgb(90, 180, 120),
    Color32::from_rgb(230, 150, 60),
    Color32::from_rgb(170, 120, 210),
    Color32::from_rgb(130, 130, 140),
    Color32::from_rgb(220, 100, 110),
    Color32::from_rgb(70, 175, 185),
    Color32::from_rgb(200, 180, 70),
];

/// The CPU bar's colours (no grey: grey is the unmeasured rest).
const CPU_COLORS: [Color32; 8] = [
    Color32::from_rgb(86, 140, 230),
    Color32::from_rgb(90, 180, 120),
    Color32::from_rgb(230, 150, 60),
    Color32::from_rgb(170, 120, 210),
    Color32::from_rgb(220, 100, 110),
    Color32::from_rgb(70, 175, 185),
    Color32::from_rgb(200, 180, 70),
    Color32::from_rgb(175, 125, 90),
];

/// The unmeasured rest of a frame (the title's own time / waiting): a neutral grey.
const NEUTRAL: Color32 = Color32::from_rgb(165, 165, 170);

/// The colour of the emulated wave64 strip.
const WAVE64: Color32 = Color32::from_rgb(235, 90, 60);

/// A GPU class's name in `l`.
fn class_name(l: Lang, c: &str) -> String {
    match c {
        "mesh" => S::ClsMesh.t(l).into(),
        "draw" => S::ClsDraw.t(l).into(),
        "compute" => S::ClsCompute.t(l).into(),
        "transfer" => S::ClsTransfer.t(l).into(),
        "other" => S::ClsOther.t(l).into(),
        x => x.to_string(),
    }
}

/// A CPU bucket's name in `l`.
fn cpu_name(l: Lang, k: &str) -> &'static str {
    match k {
        "ecl_rest" => S::CpuEcl.t(l),
        "heap_copy" => S::CpuHeapCopy.t(l),
        "heap_wait" => S::CpuHeapWait.t(l),
        "prebuild" => S::CpuPrebuild.t(l),
        "record" => S::CpuRecord.t(l),
        "submit" => S::CpuSubmit.t(l),
        "present" => S::CpuPresent.t(l),
        "ecl_pt" => S::CpuEclPt.t(l),
        "outside_pt" => S::CpuOutsidePt.t(l),
        "unmeasured" => S::CpuUnmeasured.t(l),
        _ => S::CpuLatency.t(l),
    }
}

/// One segment of a stacked bar.
struct Seg {
    name: String,
    ms: f64,
    pct: f64,
    color: Color32,
}

/// "15,0 ms".
fn ms(l: Lang, x: f64) -> String {
    S::MsF.f(l, &[&num(l, x, 1)])
}

/// A stacked bar of `segs` (ms per frame) on a scale of `scale` ms, with the 33 ms marker; `strip`: an overlay
/// strip under the bar (ms, colour, hover text).
#[allow(clippy::too_many_arguments)]
fn stacked_bar(ui: &mut Ui, l: Lang, title: &str, head: &str, total: f64, segs: &[Seg], scale: f64, strip: Option<(f64, Color32, String)>) {
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(title).strong());
        let c = if total > TARGET_MS { orange(ui) } else { green(ui) };
        ui.label(RichText::new(head).color(c));
    });
    let w = ui.available_width().max(80.0);
    let h = 22.0;
    let strip_h = if strip.is_some() { 7.0 } else { 0.0 };
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h + strip_h + 14.0), Sense::hover());
    let painter = ui.painter_at(rect);
    let bar = egui::Rect::from_min_size(rect.min, Vec2::new(w, h));
    painter.rect_filled(bar, 2.0, ui.visuals().extreme_bg_color);
    let x_of = |v: f64| bar.left() + (v / scale).clamp(0.0, 1.0) as f32 * w;
    let font = FontId::proportional(11.0);
    let mut x0 = 0.0;
    let mut hover = Vec::new();
    for s in segs {
        if s.ms <= 0.0 {
            continue;
        }
        let r = egui::Rect::from_min_max(egui::pos2(x_of(x0), bar.top()), egui::pos2(x_of(x0 + s.ms), bar.bottom()));
        painter.rect_filled(r, 0.0, s.color);
        let label = format!("{} {}", s.name, S::PctVal.f(l, &[&num(l, s.pct, 0)]));
        let galley = painter.layout_no_wrap(label, font.clone(), Color32::BLACK);
        if galley.size().x + 4.0 < r.width() {
            painter.galley(egui::pos2(r.left() + 2.0, r.center().y - galley.size().y / 2.0), galley, Color32::BLACK);
        } else if r.width() > 26.0 {
            painter.text(r.center(), Align2::CENTER_CENTER, num(l, s.pct, 0), font.clone(), Color32::BLACK);
        }
        hover.push(format!("{}: {} ({})", s.name, ms(l, s.ms), S::PctVal.f(l, &[&num(l, s.pct, 1)])));
        x0 += s.ms;
    }
    if let Some((v, c, t)) = &strip {
        let r = egui::Rect::from_min_max(egui::pos2(bar.left(), bar.bottom() + 1.0), egui::pos2(x_of(*v), bar.bottom() + strip_h));
        painter.rect_filled(r, 0.0, *c);
        hover.push(t.clone());
    }
    // The 33 ms marker.
    let mx = x_of(TARGET_MS);
    let marker = ui.visuals().strong_text_color();
    painter.line_segment([egui::pos2(mx, rect.top()), egui::pos2(mx, bar.bottom() + strip_h + 2.0)], Stroke::new(2.0, marker));
    painter.text(egui::pos2(mx, rect.bottom()), Align2::CENTER_BOTTOM, S::Target.f(l, &[&num(l, TARGET_MS, 0)]), font.clone(), marker);
    if total > scale * 0.999 {
        painter.text(egui::pos2(bar.right(), rect.bottom()), Align2::RIGHT_BOTTOM, S::OffScale.f(l, &[&ms(l, total)]), font, red(ui));
    }
    resp.on_hover_text(hover.join("\n"));
}

/// The scale both bars share: the target with room, or the longer bar.
fn scale(a: f64, b: f64) -> f64 {
    (TARGET_MS * 1.5).max(a).max(b).min(TARGET_MS * 6.0)
}

/// The GPU busy share of the frame time, %: GPU ms per frame over wall ms per frame.
pub fn gpu_busy(gpu_mean: f64, wall_mean: Option<f64>) -> Option<f64> {
    wall_mean.filter(|w| *w > 0.0 && gpu_mean >= 0.0).map(|w| gpu_mean * 100.0 / w)
}

/// An all-thread sum's name: (TR, EN).
fn thread_sum_name(k: &str) -> (&str, &str) {
    match k {
        "ecl_ms" => ("ECL (tüm iş parçacıkları)", "ECL (all threads)"),
        "staging_ms" => ("staging kopyası", "staging copy"),
        "staging_read_ms" => ("staging okuma", "staging read"),
        "staging_on_present_thread_ms" => ("staging (sunum iş parçacığında)", "staging (on the presenting thread)"),
        "outside_map_ms" => ("ECL dışı: Map", "outside ECL: Map"),
        "outside_create_resource_ms" => ("ECL dışı: kaynak oluşturma", "outside ECL: resource creation"),
        "outside_create_pipeline_ms" => ("ECL dışı: pipeline oluşturma", "outside ECL: pipeline creation"),
        "outside_fence_wait_ms" => ("ECL dışı: fence bekleme", "outside ECL: fence wait"),
        "fault_handler_ms" => ("sayfa hatası işleyicisi", "page fault handler"),
        "lock_window_page_ms" => ("kilit: pencere sayfası", "lock: window page"),
        "lock_pipeline_info_ms" => ("kilit: pipeline bilgisi", "lock: pipeline info"),
        "lock_alias_pages_ms" => ("kilit: takma ad sayfaları", "lock: alias pages"),
        "queue_submit_ms" => ("kuyruğa gönderim", "queue submit"),
        "submit_lock_ms" => ("gönderim kilidi", "submit lock"),
        "present_wait_ms" => ("present bekleme", "present wait"),
        "present_submit_ms" => ("present gönderimi", "present submit"),
        "present_handoff_ms" => ("present devri", "present handoff"),
        _ => {
            let s = k.strip_suffix("_ms").unwrap_or(k);
            (s, s)
        }
    }
}

/// Under the CPU bar: the own rows (pipeline wait, capture, dump, write faults) and the all-thread sums, never stacked.
fn cpu_rows(ui: &mut Ui, f: &FramePeriod, l: Lang) {
    let has = |k: &str| f.ms.contains_key(k);
    if has("variant_wait_in_ecl_ms") || has("variant_wait_outside_ecl_ms") {
        let a = f.get("variant_wait_in_ecl_ms");
        let b = f.get("variant_wait_outside_ecl_ms");
        kv(ui, S::VariantWaitL.t(l), S::VariantWaitVal.f(l, &[&ms(l, a + b), &ms(l, a), &ms(l, b)]));
    }
    if has("capture_ms") {
        kv(ui, S::CaptureL.t(l), S::PerFrame.f(l, &[&ms(l, f.get("capture_ms"))]));
    }
    if has("dump_ms") {
        kv(ui, S::DumpL.t(l), S::PerFrame.f(l, &[&ms(l, f.get("dump_ms"))]));
    }
    if let Some(n) = f.counts.get("write_faults_per_frame") {
        kv(ui, S::WriteFaultsL.t(l), S::WriteFaultsVal.f(l, &[&num(l, *n, 1)]));
    }
    let sums: Vec<String> = f
        .thread_sums()
        .into_iter()
        .filter(|(_, v)| *v >= 0.005)
        .map(|(k, v)| {
            let (tr, en) = thread_sum_name(k);
            format!("{} {}", if l == Lang::Tr { tr } else { en }, ms(l, v))
        })
        .collect();
    if !sums.is_empty() {
        ui.add_space(2.0);
        ui.label(RichText::new(S::ThreadSumsTitle.t(l)).small().strong());
        ui.add(egui::Label::new(RichText::new(sums.join(" · ")).small().color(dim(ui))).wrap());
    }
}

/// "Kare süresi dökümü": where a frame's time goes.
pub fn frame_breakdown(ui: &mut Ui, gt: &GpuTimes, census: Option<&Census>, l: Lang) {
    // The title is the collapsing header's; here only its explanation.
    ui.add(egui::Label::new(RichText::new(S::BreakTip.t(l)).small().color(dim(ui))).wrap());
    let gp = gt.period();
    if gp.is_none() && gt.frame.is_none() {
        let t = if gt.on == Some(false) { S::BreakOff } else { S::BreakNone };
        ui.add(egui::Label::new(RichText::new(t.t(l)).color(dim(ui))).wrap());
        return;
    }
    // A period in which no frame was finished (a device loss, a long stall): its "per-frame" values are per period.
    // Say so in words and show the last period that had frames.
    let mut shown = gp;
    if let Some(p) = gp.filter(|p| !p.has_frames()) {
        ui.add(egui::Label::new(RichText::new(S::NoFrameInPeriod.f(l, &[&ms(l, p.ms_total)])).color(orange(ui))).wrap());
        shown = gt.last_framed.as_ref();
        let t = match shown {
            Some(f) => S::LastFramed.f(l, &[&ms(l, f.ms_mean)]),
            None => S::NoFramedYet.t(l).into(),
        };
        ui.add(egui::Label::new(RichText::new(t).color(dim(ui))).wrap());
    }
    let frame = gt.frame.as_ref().filter(|f| f.frames >= 2);
    let gpu_total = shown.map_or(0.0, |p| p.ms_mean);
    let cpu_total = frame.map_or(0.0, |f| f.wall_mean);
    let sc = scale(gpu_total, cpu_total);
    if let Some(p) = shown {
        let segs: Vec<Seg> = GPU_CLASSES
            .iter()
            .enumerate()
            .filter_map(|(i, c)| p.classes.get(*c).map(|(m, s)| Seg { name: class_name(l, c), ms: *m, pct: *s, color: PALETTE[i] }))
            .collect();
        let strip = p.wave64.filter(|w| w.0 > 0.0).map(|(m, s, c)| {
            (m, WAVE64, S::Wave64Strip.f(l, &[&ms(l, m), &num(l, s, 1), &num(l, c, 1)]))
        });
        let mut head = S::MeanMax.f(l, &[&ms(l, p.ms_mean), &ms(l, p.ms_max)]);
        if let Some(b) = gpu_busy(p.ms_mean, frame.map(|f| f.wall_mean)) {
            head += &format!(" · {}", S::GpuBusyShare.f(l, &[&num(l, b, 0)]));
        }
        stacked_bar(ui, l, S::BarGpu.t(l), &head, p.ms_mean, &segs, sc, strip);
        let note = S::GpuPeriodNote.f(l, &[&num(l, p.secs, 0), &p.frames]);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(note).small().color(dim(ui)));
            if let Some((m, s, _)) = p.wave64.filter(|w| w.0 > 0.0) {
                ui.label(RichText::new("—").strong().color(WAVE64));
                ui.label(RichText::new(S::Wave64Legend.f(l, &[&ms(l, m), &num(l, s, 0)])).small().color(dim(ui)));
            }
        });
    }
    match (frame, &gt.frame) {
        (Some(f), _) => {
            let wall = f.wall_mean.max(1e-6);
            let bar = f.bar();
            let segs: Vec<Seg> = bar
                .parts
                .iter()
                .enumerate()
                .map(|(i, (k, m))| Seg {
                    name: cpu_name(l, k).into(),
                    ms: *m,
                    pct: m * 100.0 / wall,
                    color: if *k == "unmeasured" { NEUTRAL } else { CPU_COLORS[i % CPU_COLORS.len()] },
                })
                .collect();
            ui.add_space(2.0);
            let head = S::MeanMax.f(l, &[&ms(l, f.wall_mean), &ms(l, f.wall_max)]);
            stacked_bar(ui, l, S::BarCpu.t(l), &head, f.wall_mean, &segs, sc, None);
            let rest = bar.parts.last().map_or(0.0, |p| p.1);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("■").color(NEUTRAL));
                let t = S::UnmeasuredLine.f(l, &[&ms(l, rest), &num(l, rest * 100.0 / wall, 0)]);
                ui.add(egui::Label::new(RichText::new(t).small().color(dim(ui))).wrap());
            });
            let mut note = S::CpuPeriodNote.f(l, &[&num(l, f.secs, 0), &f.frames, &num(l, f.ecl_calls, 1), &ms(l, f.ecl_max)]);
            if bar.scaled {
                note += &format!(" {}", S::CpuOverlap.t(l));
            }
            ui.add(egui::Label::new(RichText::new(note).small().color(dim(ui))).wrap());
            cpu_rows(ui, f, l);
        }
        (None, Some(f)) => {
            ui.add(egui::Label::new(RichText::new(S::CpuFewFrames.f(l, &[&f.frames])).color(dim(ui))).wrap());
        }
        _ => {}
    }
    if let Some(s) = &gt.slow {
        slow_row(ui, s, l);
    }
    if let Some((n, pf, room)) = gt.split {
        kv(ui, S::SplitL.t(l), S::SplitVal.f(l, &[&n, &num(l, pf, 2), &room]));
    }
    if let Some((n, names)) = &gt.wait_budget {
        let all: Vec<String> = names.iter().map(|(a, c)| format!("{a} = {c}")).collect();
        kv(ui, S::BudgetL.t(l), S::BudgetVal.f(l, &[n])).on_hover_text(all.join("\n"));
    }
    if let Some(p) = shown {
        if !p.top.is_empty() {
            ui.add_space(4.0);
            top_table(ui, l, &p.top, census);
        }
    }
}

/// The slow command in words: a title ("Bir çizim 12,9 saniyedir bitmiyor") and one body line (short names, work
/// groups, what waits behind it, the frame). No handles, crumb ids or addresses: those stay in the raw line.
pub fn slow_text(s: &GpuSlow, l: Lang) -> (String, String) {
    let secs = num(l, s.executing_ms / 1000.0, 1);
    let title = if s.draw { S::SlowTitleDraw.f(l, &[&secs]) } else { S::SlowTitleCompute.f(l, &[&secs]) };
    let mut parts = Vec::new();
    if !s.names.is_empty() {
        parts.push(display_name(&s.names));
    }
    if let Some(g) = s.groups {
        let n = g[0] * g[1] * g[2];
        parts.push(if s.draw { S::Groups.f(l, &[&n]) } else { S::GroupsDims.f(l, &[&g[0], &g[1], &g[2], &n]) });
    }
    if s.args_unwritten {
        parts.push(S::ArgsUnwritten.t(l).into());
    }
    parts.push(S::BehindIt.f(l, &[&s.after]));
    parts.push(S::FrameN.f(l, &[&s.frame]));
    (title, parts.join(" · "))
}

/// The slow-command warning: title, body, the raw line in the tooltip.
fn slow_row(ui: &mut Ui, s: &GpuSlow, l: Lang) {
    let (title, body) = slow_text(s, l);
    let r = red(ui);
    ui.add(egui::Label::new(RichText::new(format!("⚠ {title}")).strong().color(r)).wrap()).on_hover_text(&s.raw);
    ui.add(egui::Label::new(RichText::new(body).color(r)).wrap()).on_hover_text(&s.raw);
}

/// The device loss in plain words: what kind, the draw that had not finished, the black box, the time into the
/// scene. The log's own lines are the caller's "Ayrıntı".
pub fn loss_plain(ui: &mut Ui, d: &DeviceLoss, gt: &GpuTimes, l: Lang) {
    let r = red(ui);
    ui.label(RichText::new(S::DeviceLostTitle.t(l)).strong().color(r)).on_hover_text(S::LossTip.t(l));
    let body = egui::TextStyle::Body.resolve(ui.style()).size;
    let plain = capitalize(&d.plain(l));
    ui.add(egui::Label::new(RichText::new(plain).size(body * 1.15).strong().color(r)).wrap()).on_hover_text(d.kind_text(l));
    if let Some(s) = &gt.slow {
        let mut parts = Vec::new();
        if !s.names.is_empty() {
            parts.push(display_name(&s.names));
        }
        if let Some(n) = s.group_count() {
            parts.push(S::Groups.f(l, &[&n]));
        }
        parts.push(S::SecsShort.f(l, &[&num(l, s.executing_ms / 1000.0, 1)]));
        let k = if s.draw { S::LossSlowDraw } else { S::LossSlowCompute };
        ui.add(egui::Label::new(k.f(l, &[&parts.join(", ")])).wrap()).on_hover_text(&s.raw);
    }
    if let Some(n) = d.witness_records {
        ui.label(S::BlackBoxCount.f(l, &[&n]));
    }
    if let Some(t) = d.scene_secs {
        ui.label(S::SceneSecsLine.f(l, &[&num(l, t, 1)]));
    }
}

/// The first letter upper-case (the sentences start lower-case to sit after "Cihaz kaybı: ").
fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some('i') => format!("İ{}", c.as_str()),
        Some(f) => f.to_uppercase().chain(c).collect(),
        None => String::new(),
    }
}

/// The wave64 column of a pipeline: from the installed index (the census) when it knows the pipeline, else from
/// the runtime's flag.
fn wave64_cell(ui: &Ui, l: Lang, t: &crate::parse::gpu_times::TopPipe, census: Option<&Census>) -> RichText {
    match census.and_then(|c| c.pipeline(&t.name)) {
        Some(Flavor::Emulated) => RichText::new(S::W64Emulated.t(l)).color(orange(ui)),
        Some(Flavor::LaneProven) => RichText::new(S::W64LaneProven.t(l)).color(green(ui)),
        Some(Flavor::LaneAssumed) => RichText::new(S::W64LaneAssumed.t(l)).color(green(ui)),
        Some(Flavor::Paired) => RichText::new(S::W64Paired.t(l)).color(green(ui)),
        Some(Flavor::Native) => RichText::new(S::W64Native.t(l)).color(green(ui)),
        Some(Flavor::Plain) => RichText::new(S::W64Plain.t(l)).color(dim(ui)),
        None if t.wave64 => RichText::new(S::W64Emulated.t(l)).color(orange(ui)),
        None => RichText::new(S::W64Plain.t(l)).color(dim(ui)),
    }
}

/// The "en pahalı 15 pipeline" table: rows of fixed-share columns (no grid).
fn top_table(ui: &mut Ui, l: Lang, top: &[crate::parse::gpu_times::TopPipe], census: Option<&Census>) {
    ui.label(RichText::new(S::TopTitle.f(l, &[&top.len().min(TOP_ROWS)])).strong());
    // name gets the rest; the numbers fixed widths.
    const COLS: [f32; 5] = [72.0, 72.0, 84.0, 52.0, 110.0];
    let row = |ui: &mut Ui, cells: [RichText; 6], hover: Option<&str>| {
        ui.horizontal(|ui| {
            let h = ui.text_style_height(&egui::TextStyle::Body);
            let fixed: f32 = COLS.iter().sum::<f32>() + ui.spacing().item_spacing.x * 6.0;
            let nw = (ui.available_width() - fixed).max(80.0);
            let [c0, c1, c2, c3, c4, c5] = cells;
            ui.allocate_ui_with_layout(Vec2::new(nw, h), Layout::left_to_right(Align::Center), |ui| {
                ui.set_min_width(nw);
                let r = ui.add(egui::Label::new(c0).truncate());
                if let Some(t) = hover {
                    r.on_hover_text(t);
                }
            });
            for (c, w) in [c1, c2, c3, c4, c5].into_iter().zip(COLS) {
                ui.allocate_ui_with_layout(Vec2::new(w, h), Layout::right_to_left(Align::Center), |ui| {
                    ui.set_min_width(w);
                    ui.add(egui::Label::new(c).truncate());
                });
            }
        });
    };
    let d = dim(ui);
    let head = |s: S| RichText::new(s.t(l)).small().color(d);
    row(ui, [head(S::ColName), head(S::ColMsFrame), head(S::ColCalls), head(S::ColMax), head(S::ColShare), head(S::ColWave64)], Some(S::W64Tip.t(l)));
    for t in top.iter().take(TOP_ROWS) {
        let hot = t.ms_per_frame >= TARGET_MS * 0.25;
        let c = if hot { orange(ui) } else { ui.visuals().text_color() };
        let w64 = wave64_cell(ui, l, t, census);
        let full = format!("#{} {} ({})", t.rank, t.name, class_name(l, &t.class));
        row(
            ui,
            [
                RichText::new(display_name(&t.name)).monospace(),
                RichText::new(num(l, t.ms_per_frame, 2)).color(c),
                RichText::new(num(l, t.calls_per_frame, 1)),
                RichText::new(ms(l, t.max_span_ms)),
                RichText::new(S::PctVal.f(l, &[&num(l, t.share, 1)])),
                w64,
            ],
            Some(&full),
        );
    }
}

/// The device-loss box's additions: the runtime's fault kind and the spans in flight.
pub fn loss_extra(ui: &mut Ui, gt: &GpuTimes, l: Lang) {
    if let Some((k, data, ip)) = gt.fault_kind {
        let t = match k {
            FaultKind::Address => S::FkAddress,
            FaultKind::Timeout => S::FkTimeout,
            FaultKind::ProbablyTimeout => S::FkProbTimeout,
            FaultKind::Unknown => S::FkUnknown,
        };
        kv(ui, S::FaultKindL.t(l), RichText::new(S::FaultKindVal.f(l, &[&t.t(l), &data, &ip])).color(red(ui))).on_hover_text(S::FaultKindTip.t(l));
    }
    if let Some(a) = &gt.at_loss {
        kv(ui, S::AtLossL.t(l), a.as_str()).on_hover_text(a);
    }
    if !gt.lost_spans.is_empty() {
        ui.label(RichText::new(S::LostSpans.t(l)).strong());
        let mut v = gt.lost_spans.clone();
        v.sort_by(|a, b| b.ms.total_cmp(&a.ms));
        for s in v.iter().take(12) {
            let note = S::LostSpanNote.f(l, &[&class_name(l, &s.class), &s.calls]);
            name_row(ui, &display_name(&s.name), &s.name, &ms(l, s.ms), RichText::new(note).color(dim(ui)));
        }
    }
}

/// The "Sistem" box: TDR, preemption, mesh props.
pub fn system_box(ui: &mut Ui, gt: &GpuTimes, l: Lang) {
    ui.label(RichText::new(S::SysTitle.t(l)).strong());
    if gt.tdr.is_none() && gt.preemption.is_none() && gt.mesh_props.is_empty() {
        ui.label(RichText::new(S::SysNone.t(l)).color(dim(ui)));
        return;
    }
    if let Some(t) = &gt.tdr {
        let v = |x: Option<(f64, bool)>, secs: bool| match x {
            None => "—".to_string(),
            Some((n, def)) => {
                let s = if secs { S::SecsVal.f(l, &[&num(l, n, 0)]) } else { num(l, n, 0) };
                if def { format!("{s} {}", S::DefaultTag.t(l)) } else { s }
            }
        };
        kv(ui, "TdrDelay", v(t.delay, true));
        kv(ui, "TdrDdiDelay", v(t.ddi_delay, true));
        kv(ui, "TdrLevel", v(t.level, false));
        kv(ui, "TdrLimitCount / Time", format!("{} / {}", v(t.limit_count, false), v(t.limit_time, true)));
        if t.delay.is_some_and(|(n, def)| def || n <= 2.0) {
            ui.add(egui::Label::new(RichText::new(S::TdrNote.t(l)).small().color(orange(ui))).wrap());
        }
    }
    if let Some((a, g, c)) = &gt.preemption {
        kv(ui, S::PreemptGfx.t(l), g.as_str()).on_hover_text(a);
        kv(ui, S::PreemptCompute.t(l), c.as_str()).on_hover_text(a);
    }
    if let Some(p) = gt.mesh_preferred() {
        let all: Vec<String> = gt.mesh_props.iter().map(|(k, v)| format!("{k} {v}")).collect();
        kv(ui, S::MeshPreferred.t(l), p).on_hover_text(all.join("\n"));
    }
}

/// The "Kara kutu": the witness records by module, and the page map's counters.
pub fn black_box(ui: &mut Ui, gt: &GpuTimes, l: Lang) {
    ui.label(RichText::new(S::BoxTitle.t(l)).strong()).on_hover_text(S::BoxTip.t(l));
    if let Some((backed, set, cleared, mapped, unmapped)) = gt.page_map {
        kv(ui, S::PageMapL.t(l), S::PageMapVal.f(l, &[&backed, &set, &cleared, &mapped, &unmapped])).on_hover_text(gt.page_map_notes.join("\n"));
    }
    let groups = gt.witness_groups();
    if groups.is_empty() {
        ui.label(RichText::new(S::BoxEmpty.t(l)).color(dim(ui)));
        return;
    }
    for (m, sites, hits) in groups.iter().take(20) {
        egui::CollapsingHeader::new(RichText::new(S::BoxModule.f(l, &[m, sites, hits])).monospace()).id_salt(("witness", m.as_str())).show(ui, |ui| {
            if let Some(s) = gt.witness.get(m) {
                for (pc, w) in s {
                    let rw = if w.write { S::Write.t(l) } else { S::Read.t(l) };
                    let why = if w.why.starts_with("page not backed") { S::WhyPage.t(l) } else { S::WhyOutside.t(l) };
                    name_row(ui, &format!("#pc {pc} {rw} {}", w.va), &w.why, &S::HitsVal.f(l, &[&w.hits]), RichText::new(why).color(dim(ui)));
                }
            }
        });
    }
    if groups.len() > 20 {
        ui.label(RichText::new(S::MoreModules.f(l, &[&(groups.len() - 20)])).color(dim(ui)));
    }
}

/// The in-game compile count of this run ("pso: this run compiled N pipelines in-game").
pub fn ingame_row(ui: &mut Ui, gt: &GpuTimes, l: Lang) {
    if let Some((n, g, c)) = gt.ingame {
        let col = if n > 0 { orange(ui) } else { green(ui) };
        kv(ui, S::IngameL.t(l), RichText::new(S::IngameVal.f(l, &[&n, &g, &c])).color(col));
    }
}

/// The precompile page: the plan split and the self-check row.
pub fn plan_rows(ui: &mut Ui, p: &PrecompileState, l: Lang) {
    if let Some(pl) = &p.plan {
        let [a, b, c, d, e] = pl.gfx_kinds;
        kv(ui, S::PlanL.t(l), S::PlanVal.f(l, &[&pl.all, &pl.graphics, &pl.compute, &pl.giants]))
            .on_hover_text(S::PlanGfxKinds.f(l, &[&a, &b, &c, &d, &e]));
        if pl.forced > 0 {
            kv(ui, S::PlanForcedL.t(l), S::PlanForcedVal.f(l, &[&pl.forced]));
        }
    }
    if let Some((n, why)) = &p.plan_left {
        kv(ui, S::PlanLeftL.t(l), n.to_string()).on_hover_text(why);
    }
    if let Some(s) = &p.self_check {
        let (c, mark) = if s.ok() { (green(ui), "✔") } else { (red(ui), "❌") };
        let text = S::SelfCheckVal.f(l, &[&s.listed, &s.covered, &s.newer, &s.missing]);
        egui::Frame::group(ui.style()).stroke(Stroke::new(1.5, c)).fill(c.gamma_multiply(0.08)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.add(egui::Label::new(RichText::new(format!("{mark} {}: {text}", S::SelfCheckL.t(l))).color(c)).wrap())
                .on_hover_text(if s.tail.is_empty() { "-" } else { s.tail.as_str() });
        });
    }
}

/// The installed programs' census (Genel tab): the page test, and emulated vs lane-local wave64 for mesh and compute.
pub fn census_box(ui: &mut Ui, census: Option<&Census>, l: Lang) {
    ui.label(RichText::new(S::CensusTitle.t(l)).strong()).on_hover_text(S::W64Tip.t(l));
    let Some(c) = census else {
        ui.label(RichText::new(S::CensusReading.t(l)).color(dim(ui)));
        return;
    };
    let tip = format!(
        "{}\n{}",
        S::CensusTip.f(l, &[&c.files.len(), &num(l, c.read_ms, 0)]),
        c.files.iter().map(|(p, _)| p.display().to_string()).chain(c.errors.iter().cloned()).collect::<Vec<_>>().join("\n")
    );
    kv(ui, S::CensusPage.t(l), S::CensusPageVal.f(l, &[&c.page_test, &c.programs])).on_hover_text(&tip);
    for (name, k) in [(S::CensusMesh, &c.mesh), (S::CensusCompute, &c.compute)] {
        let v = if k.by_form {
            S::CensusForms.f(l, &[&k.total, &k.emulated, &k.lane_proven, &k.lane_assumed, &k.paired, &k.native, &k.plain])
        } else {
            S::CensusKinds.f(l, &[&k.total, &k.emulated, &k.lane_proven, &k.lane_assumed, &k.plain])
        };
        kv(ui, name.t(l), v.as_str()).on_hover_text(&v);
    }
    for e in &c.errors {
        ui.add(egui::Label::new(RichText::new(e).small().color(red(ui))).truncate()).on_hover_text(e);
    }
}

/// What kind of translator run a command line is, and what it is limited to (`--only a,b` / `--list file`).
pub fn translator_kind(cmd: &str, l: Lang) -> String {
    let kind = if cmd.contains("--sites-only") {
        S::TrKindSites
    } else if cmd.contains("--dry-run") {
        S::TrKindDry
    } else if cmd.contains("--install") {
        S::TrKindInstall
    } else {
        S::TrKindOther
    };
    let mut s = kind.t(l).to_string();
    let words: Vec<&str> = cmd.split_whitespace().collect();
    let arg = |k: &str| words.iter().position(|w| *w == k).and_then(|i| words.get(i + 1)).copied();
    if let Some(o) = arg("--only") {
        let n = o.split([',', ';']).filter(|x| !x.trim().is_empty()).count();
        s += &format!(" · {}", S::TrOnly.f(l, &[&n]));
    } else if let Some(f) = arg("--list") {
        let name = f.rsplit(['\\', '/']).next().unwrap_or(f);
        s += &format!(" · {}", S::TrListFile.f(l, &[&name]));
    }
    s
}

/// The translators running now (the panel's own and those started outside it, frozen `sr_*.exe` copies too): each
/// with its kind, lists, mode, jobs and note from its command line, and its progress from its progress file (newer
/// translators); `own_progress`: the panel's own run shows its progress below (from its log).
pub fn translator_runs(ui: &mut Ui, runs: &[crate::ext_tr::ExtRun], own_progress: bool, l: Lang) {
    use crate::ext_tr::Mode;
    use crate::i18n::dur;
    if runs.is_empty() {
        return;
    }
    ui.label(RichText::new(S::TrRunsTitle.f(l, &[&runs.len()])).strong());
    for r in runs {
        let p = &r.proc;
        let mut head = translator_kind(&p.cmd, l);
        if p.copy {
            let exe = p.args.first().map_or("", |a| a.rsplit(['\\', '/']).next().unwrap_or(a)).trim_matches('"').to_string();
            head += &format!(" ({})", S::TrCopy.f(l, &[&exe]));
        }
        let cpu = p.cpu_s.map_or("—".to_string(), |c| num(l, c, 0));
        let time = S::TrRunTime.f(l, &[&dur(l, p.run_s as f64), &cpu]);
        name_row(ui, &head, &p.cmd, "", RichText::new(time).color(dim(ui)));
        let i = &r.info;
        let mut facts = vec![match i.mode {
            Mode::Install => S::TrModeInstall.t(l).to_string(),
            Mode::DryRun => S::TrModeDry.t(l).to_string(),
            Mode::Sites => S::TrModeSites.t(l).to_string(),
            Mode::Select => S::TrModeSelect.t(l).to_string(),
            Mode::Revert => S::TrModeRevert.t(l).to_string(),
        }];
        for lf in &i.lists {
            facts.push(match lf.programs {
                Some(n) => S::TrListCount.f(l, &[&lf.name(), &n]),
                None => S::TrListFile.f(l, &[&lf.name()]),
            });
        }
        if !i.only.is_empty() {
            facts.push(S::TrOnlyPat.f(l, &[&i.only.join(", ")]));
        }
        if let Some(j) = i.jobs {
            facts.push(S::TrJobs.f(l, &[&j]));
        }
        ui.add(egui::Label::new(RichText::new(facts.join(" · ")).small()).wrap());
        if !i.note.is_empty() {
            ui.add(egui::Label::new(RichText::new(S::TrNote.f(l, &[&i.note])).small().color(dim(ui))).wrap());
        }
        match &r.progress {
            Some(f) => {
                let frac = if f.total > 0 { f.done as f32 / f.total as f32 } else { 0.0 };
                let phase = crate::app::tr_phase(l, &f.phase);
                ui.add(egui::ProgressBar::new(frac).text(S::PhaseProgress.f(l, &[&phase, &f.done, &f.total])));
                let left = if f.eta_s >= 0.0 && f.phase != "done" { dur(l, f.eta_s) } else { "—".into() };
                let t = S::TrProgressLine.f(
                    l,
                    &[&f.changed, &f.unchanged, &f.fallback, &dur(l, f.elapsed_s), &left, &num(l, f.rate_per_s, 2)],
                );
                ui.add(egui::Label::new(RichText::new(t).small()).wrap());
                if !f.current.is_empty() {
                    ui.add(egui::Label::new(RichText::new(S::TrLastDone.f(l, &[&f.current])).small().color(dim(ui))).truncate())
                        .on_hover_text(&f.current);
                }
            }
            None if p.copy || !own_progress => {
                ui.add(egui::Label::new(RichText::new(S::TrNoProgressFile.t(l)).small().color(orange(ui))).wrap());
            }
            None => {}
        }
        ui.add_space(3.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sections draw without a window (a bare egui context) for both languages, with and without data.
    #[test]
    fn sections_draw() {
        let mut gt = GpuTimes::default();
        let mut pre = PrecompileState::default();
        for line in [
            "[rt] vulkan: PROJECTL6_GPU_TIMES over 5.0 s: frames 120 | gpu_ms_per_frame_mean 41.40 | gpu_ms_per_frame_max 61.20 | gpu_ms_total 4968.00 | spans 50000 | command_buffers 600 | overflowed 0 | unread_spans 0",
            "[rt] vulkan: PROJECTL6_GPU_TIMES top 1 | libgfx/lib_ms_11826 + libgfx/lib_ps_11825 | class mesh | total_ms 1200.00 | ms_per_frame 10.00 | calls_per_frame 3.00 | max_span_ms 8.10 | share 24.2% | wave64_emulated 1",
            "[rt] vulkan: PROJECTL6_GPU_TIMES class mesh | total_ms 1800.00 | ms_per_frame 25.00 | share 60.4%",
            "[rt] vulkan: PROJECTL6_GPU_TIMES class draw | total_ms 300.00 | ms_per_frame 4.00 | share 9.7%",
            "[rt] vulkan: PROJECTL6_GPU_TIMES class compute | total_ms 900.00 | ms_per_frame 11.40 | share 27.5%",
            "[rt] vulkan: PROJECTL6_GPU_TIMES class transfer | total_ms 60.00 | ms_per_frame 0.80 | share 1.9%",
            "[rt] vulkan: PROJECTL6_GPU_TIMES class other | total_ms 10.00 | ms_per_frame 0.20 | share 0.5%",
            "[rt] vulkan: PROJECTL6_GPU_TIMES class wave64_emulated | total_ms 1300.00 | ms_per_frame 10.83 | share 26.1% | calls_per_frame 5.00",
            "[rt] d3d12: PROJECTL6_FRAME_TIMES over 5.0 s: frames 120 | wall_ms_per_frame_mean 33.40 | wall_ms_per_frame_max 70.00 | ecl_ms 20.00 | heap_copy_ms 3.00 | heap_wait_ms 1.00 | prebuild_gfx_ms 2.00 | room_ms 0.50 | prebuild_cs_ms 0.50 | prepare_ms 1.00 | tracker_ms 1.00 | record_ms 6.00 | submit_ms 2.00 | present_ms 1.50 | latency_ms 4.00 | ecl_calls_per_frame 12.00 | ecl_max_ms 9.00",
            "[rt] vulkan: PROJECTL6_GPU_SLOW | cb 000001A2B3C4D5E0 | frame 812 | executing_ms 1536 | in draw indirect libgfx/lib_ms_11826 | draws_dispatches_after_it 14 | recorded 230",
            "[rt] vulkan: PROJECTL6_FAULT_KIND: timeout (TDR pattern: many instruction-pointer addresses, no data address) | data_addresses 0 | ip_addresses 9",
            "[rt] vulkan: PROJECTL6_GPU_TIMES lost span | cb 000001A2B3C4D5E0 | #13 | libgfx/lib_ms_11826 | class mesh | ms 2001.20 | calls 3",
            "[rt] d3d12: PROJECTL6_TDR: TdrDelay default(2) | TdrDdiDelay default(5) | TdrLevel default(3) | TdrLimitCount default(5) | TdrLimitTime default(60) (HKLM\\SYSTEM, read only)",
            "[rt] d3d12: PROJECTL6_PREEMPTION: GPU | graphics pixel (3) | compute dispatch (1)",
            "[rt] d3d12: PROJECTL6_MESH_PROPS: maxPreferredMeshWorkGroupInvocations 32 | subgroupSize 32",
            "[rt] d3d12: PROJECTL6_WITNESS: lib/lib_cs_01230 (module 0x0badf00d) site #pc 0x80 (base register unknown) read VA 0x99990000 (VA48 0x99990000, page 0x9999): redirected (outside the arena, window and bands); 64 hits this period (capped), 900 hits over 9 periods (0 page not backed, 900 outside the bands)",
        ] {
            assert!(gt.feed(line));
        }
        pre.feed("[rt] pso: --precompile: plan: 1885 pipelines: graphics 941 (ms+ps 538, ms 122, vs+ps 276, rect-list 0, other 5), compute 944 (giants 30 of 40000+ words, others 914); 26 first as compiled in-game by the last runs", false);
        pre.feed("[rt] pso: --precompile: self-check: 26 pipelines the last runs compiled in-game: 23 covered, 0 built from newer shader files than that run had, 3 not covered: a, b, c", false);
        for (g, p) in [(GpuTimes::default(), PrecompileState::default()), (gt, pre)] {
            for l in [Lang::Tr, Lang::En] {
                let ctx = egui::Context::default();
                let _ = ctx.run(egui::RawInput::default(), |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        frame_breakdown(ui, &g, None, l);
                        loss_extra(ui, &g, l);
                        system_box(ui, &g, l);
                        black_box(ui, &g, l);
                        ingame_row(ui, &g, l);
                        plan_rows(ui, &p, l);
                    });
                });
            }
        }
    }

    /// The longest realistic strings never push the page wider than the window (900x600 and 1600x1000, TR and EN).
    #[test]
    fn long_strings_fit() {
        use crate::parse::play::{GameState, LossKind};
        const ROOT: &str = ";MSNC_VS_CascadeShadows_drawskinnedTexture_a14f0f80_Wrapped~30";
        const LONG: &str = "libgfx/lib_ms_11826 + libgfx/lib_ps_11825 + ;MSNC_VS_CascadeShadows_drawskinnedTexture_a14f0f80_Wrapped~30";
        let mut gt = GpuTimes::default();
        for line in [
            "[rt] vulkan: PROJECTL6_GPU_TIMES over 5.0 s: frames 120 | gpu_ms_per_frame_mean 141.40 | gpu_ms_per_frame_max 261.20 | gpu_ms_total 16968.00 | spans 50000 | command_buffers 600 | overflowed 0 | unread_spans 0",
            &format!("[rt] vulkan: PROJECTL6_GPU_TIMES top 1 | {LONG} | class mesh | total_ms 12000.00 | ms_per_frame 100.00 | calls_per_frame 3.00 | max_span_ms 1808.10 | share 70.2% | wave64_emulated 1"),
            "[rt] vulkan: PROJECTL6_GPU_TIMES class mesh | total_ms 12000.00 | ms_per_frame 100.00 | share 70.7%",
            "[rt] vulkan: PROJECTL6_GPU_TIMES class compute | total_ms 900.00 | ms_per_frame 41.40 | share 29.3%",
            &format!("[rt] vulkan: PROJECTL6_GPU_SLOW | cb 000001A2B3C4D5E0 | frame 812 | executing_ms 1536 | in draw indirect {LONG} | draws_dispatches_after_it 14 | recorded 230"),
            &format!("[rt] vulkan: PROJECTL6_GPU_TIMES lost span | cb 000001A2B3C4D5E0 | #13 | {LONG} | class mesh | ms 2001.20 | calls 3"),
            &format!("[rt] d3d12: PROJECTL6_WITNESS: {ROOT} (module 0x0badf00d) site #pc 0x80 (base register unknown) read VA 0xffffd8ab699990000 (VA48 0x99990000, page 0x9999): redirected (outside the arena, window and bands); 64 hits this period (capped), 900 hits over 9 periods (0 page not backed, 900 outside the bands)"),
        ] {
            assert!(gt.feed(line));
        }
        for l in [Lang::Tr, Lang::En] {
            let lost = GameState::DeviceLost { kind: LossKind::Read("0x4f01bf000".into()), pipeline: Some((ROOT.trim_start_matches(';').into(), true)), place: Some(crate::parse::play::AddrPlace::BandUnbacked), addr_fault: true };
            let compiling = GameState::Compiling { new: 24, longest_ms: 125_000.0, last: Some((LONG.into(), 125_000.0)) };
            let first_use = GameState::FirstUseWait { needed: 12, names: vec![LONG.into(), LONG.into(), "lib/lib_cs_02863".into(), "lib/lib_cs_02869".into(), "lib/lib_cs_02884".into()], secs: Some(214.0), running: 3 };
            let cache = GameState::CacheLoading { hits: 1234, total: Some(2329) };
            let waiting = S::WaitGame.f(l, &[&LONG]);
            for (w, h) in [(900.0, 600.0), (1600.0, 1000.0)] {
                let ctx = egui::Context::default();
                let input = || egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, Vec2::new(w, h))),
                    ..Default::default()
                };
                for _ in 0..2 {
                    let _ = ctx.run(input(), |ctx| {
                        egui::CentralPanel::default().show(ctx, |ui| {
                            egui::ScrollArea::vertical().show(ui, |ui| {
                                for st in [&lost, &compiling, &first_use, &cache] {
                                    crate::app::headline(ui, &st.sentence(l), red(ui), Some(S::Estimate.t(l)), Some("how"));
                                }
                                crate::app::headline(ui, &waiting, orange(ui), None, None);
                                kv(ui, S::LossPipeline.t(l), LONG);
                                name_row(ui, LONG, LONG, "1 ms", RichText::new("compute"));
                                frame_breakdown(ui, &gt, None, l);
                                loss_extra(ui, &gt, l);
                                black_box(ui, &gt, l);
                                let right = ui.min_rect().right();
                                assert!(right <= w + 0.5, "{l:?} {w}x{h}: content reaches x {right}");
                            });
                        });
                    });
                }
            }
        }
    }

    /// The slow-command row in words (the coordinator's example from run 186).
    #[test]
    fn slow_row_in_words() {
        let mut g = GpuTimes::default();
        g.feed("[rt] vulkan: PROJECTL6_GPU_SLOW | cb 000002BBB47C00D0 | frame 4902 | executing_ms 12853 | in #1118142 1x12x0 draw indirect of pipeline 000002BDEE5D30D0 _MS_VS_TransformD_c5fd36bb_Wrapped~23 + %PS_DeferredTextured_c5fd36bb_Wrapped~1; its record at 0x485d7b5ce0 now 1,1,1 | draws_dispatches_after_it 1479 | recorded 1836");
        let s = g.slow.as_ref().unwrap();
        assert_eq!(
            slow_text(s, Lang::Tr),
            ("Bir çizim 12,9 saniyedir bitmiyor".to_string(), "_MS_VS_TransformD_c5fd36bb~23 + PS_DeferredTextured_c5fd36bb~1 · 1 iş grubu · arkasında 1479 komut bekliyor · kare 4902".to_string())
        );
        assert_eq!(slow_text(s, Lang::En).0, "A draw has not finished for 12.9 s");
        g.feed("[rt] vulkan: PROJECTL6_GPU_SLOW | cb 0 | frame 7 | executing_ms 2000 | in #5 dispatch lib/lib_cs_01726; its record at 0x10 now 4,2,1 | draws_dispatches_after_it 3 | recorded 9");
        let (t, b) = slow_text(g.slow.as_ref().unwrap(), Lang::Tr);
        assert_eq!((t.as_str(), b.as_str()), ("Bir hesap (compute) 2,0 saniyedir bitmiyor", "lib_cs_01726 · 4×2×1 = 8 iş grubu · arkasında 3 komut bekliyor · kare 7"));
    }

    /// The CPU bar with the newer fields and with run 216 / 218 (when saved) fits 900 px in both languages, and its
    /// parts add up to the headline.
    #[test]
    fn cpu_bar_draws() {
        let new_line = "[rt] d3d12: PROJECTL6_FRAME_TIMES over 5.0 s: frames 150 | wall_ms_per_frame_mean 37.40 | wall_ms_per_frame_max 415.00 | ecl_ms 9.00 | heap_copy_ms 3.00 | present_ms 1.10 | latency_ms 0.30 | ecl_calls_per_frame 2.0 | ecl_max_ms 9.00 | staging_ms 50.00 | staging_read_ms 4.00 | outside_map_ms 0.40 | outside_create_resource_ms 0.30 | outside_create_pipeline_ms 2.20 | outside_fence_wait_ms 1.10 | fault_handler_ms 0.70 | write_faults_per_frame 12.5 | variant_wait_in_ecl_ms 2.50 | variant_wait_outside_ecl_ms 0.50 | capture_ms 0.00 | dump_ms 0.20 | lock_window_page_ms 0.10 | lock_pipeline_info_ms 0.05 | lock_alias_pages_ms 0.02 | staging_on_present_thread_ms 1.00 | outside_on_present_thread_ms 4.00 | ecl_on_present_thread_ms 8.00 | unaccounted_ms 24.00";
        let gpu_line = "[rt] vulkan: PROJECTL6_GPU_TIMES over 5.0 s: frames 150 | gpu_ms_per_frame_mean 9.40 | gpu_ms_per_frame_max 20.20 | gpu_ms_total 1410.00 | spans 5000 | command_buffers 600 | overflowed 0 | unread_spans 0";
        let mut sets: Vec<GpuTimes> = Vec::new();
        let mut g = GpuTimes::default();
        assert!(g.feed(new_line) && g.feed(gpu_line));
        assert_eq!(gpu_busy(9.4, g.frame.as_ref().map(|f| f.wall_mean)).map(|b| b.round()), Some(25.0));
        sets.push(g);
        for run in [216, 218] {
            let Some(text) = crate::env::saved_log(&format!("play.log.seriess{run}.txt")) else { continue };
            let mut s = crate::parse::play::PlayState::default();
            for line in String::from_utf8_lossy(&text).lines() {
                s.feed(line);
            }
            let f = s.gt.frame.clone().expect("a frame-times line");
            let b = f.bar();
            let sum: f64 = b.parts.iter().map(|p| p.1).sum();
            assert!((sum - f.wall_mean).abs() < 1e-6, "run {run}: {sum} vs {}", f.wall_mean);
            sets.push(s.gt);
        }
        for g in &sets {
            for l in [Lang::Tr, Lang::En] {
                let ctx = egui::Context::default();
                for _ in 0..2 {
                    let _ = ctx.run(
                        egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, Vec2::new(900.0, 600.0))), ..Default::default() },
                        |ctx| {
                            egui::CentralPanel::default().show(ctx, |ui| {
                                egui::ScrollArea::vertical().show(ui, |ui| {
                                    frame_breakdown(ui, g, None, l);
                                    let right = ui.min_rect().right();
                                    assert!(right <= 900.5, "{l:?}: {right}");
                                });
                            });
                        },
                    );
                }
            }
        }
    }

    /// Runs 184-186 drawn headless at 900x600: nothing past the edge; the translator kinds from command lines.
    #[test]
    fn real_runs_draw() {
        for run in [184, 185, 186] {
            let Some(text) = crate::env::saved_log(&format!("play.log.seriess{run}.txt")) else { continue };
            let mut s = crate::parse::play::PlayState::default();
            for line in String::from_utf8_lossy(&text).lines() {
                s.feed(line);
            }
            let d = s.device_lost.clone().unwrap();
            for l in [Lang::Tr, Lang::En] {
                let ctx = egui::Context::default();
                for _ in 0..2 {
                    let _ = ctx.run(
                        egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, Vec2::new(900.0, 600.0))), ..Default::default() },
                        |ctx| {
                            egui::CentralPanel::default().show(ctx, |ui| {
                                egui::ScrollArea::vertical().show(ui, |ui| {
                                    loss_plain(ui, &d, &s.gt, l);
                                    frame_breakdown(ui, &s.gt, None, l);
                                    system_box(ui, &s.gt, l);
                                    black_box(ui, &s.gt, l);
                                    census_box(ui, None, l);
                                    let right = ui.min_rect().right();
                                    assert!(right <= 900.5, "run {run} {l:?}: {right}");
                                });
                            });
                        },
                    );
                }
            }
        }
        let l = Lang::Tr;
        assert_eq!(translator_kind(r"C:\x\sr_mesh.exe retranslate --top C:\t --installed C:\t\shaders_v3 --install --only a,b,c", l), "Kurulum çevirisi · 3 program");
        assert_eq!(translator_kind(r"shader-recompiler.exe retranslate --dry-run --list C:\x\used.txt", l), "Deneme çevirisi (kurulum yok) · liste: used.txt");
        assert_eq!(translator_kind(r"shader-recompiler.exe retranslate --sites-only C:\w", l), "Yan dosyalar");
    }

    #[test]
    fn plan_and_self_check_parse() {
        let mut p = PrecompileState::default();
        p.feed("[rt] pso: --precompile: plan: 1885 pipelines: graphics 941 (ms+ps 538, ms 122, vs+ps 276, rect-list 0, other 5), compute 944 (giants 30 of 40000+ words, others 914); 26 first as compiled in-game by the last runs", false);
        p.feed("[rt] pso: --precompile: plan: left out 9707: not in the used list 6482, the same pipeline as another once rebuilt by name 3225, watchdog skip list 0, PRECOMPILE_JOURNAL_KIND 0, PRECOMPILE_JOURNAL_NAME 0, PRECOMPILE_JOURNAL_MAX 0; 12 kept whose layer-made modules (rect-list geometry, ...) are not in the used list (PROJECTL6_PRECOMPILE_USED_LAYER_MODULES=1 leaves them out)", false);
        let pl = p.plan.clone().unwrap();
        assert_eq!((pl.all, pl.graphics, pl.compute, pl.giants, pl.forced), (1885, 941, 944, 30, 26));
        assert_eq!(pl.gfx_kinds, [538, 122, 276, 0, 5]);
        let (n, why) = p.plan_left.clone().unwrap();
        assert_eq!(n, 9707);
        assert!(why.starts_with("not in the used list 6482"));
        p.feed("[rt] pso: --precompile: self-check: 26 pipelines the last runs compiled in-game: 23 covered, 1 built from newer shader files than that run had, 2 not covered: libgfx/lib_ms_13679, ms_07592", false);
        let s = p.self_check.clone().unwrap();
        assert_eq!((s.listed, s.covered, s.newer, s.missing, s.ok()), (26, 23, 1, 2, false));
        assert_eq!(s.tail, ": libgfx/lib_ms_13679, ms_07592");
        p.feed("[rt] pso: --precompile: self-check: 26 pipelines the last runs compiled in-game: 26 covered, 0 built from newer shader files than that run had, 0 not covered (all covered: the list is now ingame_compiled.covered.txt)", false);
        assert!(p.self_check.clone().unwrap().ok());
        // The library self-check is another line.
        let mut q = PrecompileState::default();
        q.feed("[rt] pso: self-check: 13299 modules: 13299 in the library (0 of another size than the journal)", false);
        assert!(q.self_check.is_none());
    }
}
