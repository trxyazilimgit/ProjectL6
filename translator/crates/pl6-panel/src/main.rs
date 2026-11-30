//! PROJECT L6 panel: one window that starts and watches the project's long jobs (shader translation, the
//! pipeline precompile, game test runs) and enforces the project's rule that the game never runs next to one of
//! the others. No admin rights, no network.
//!
//! `pl6-panel.exe [--self-check <seconds> [--size WxH]]`: with --self-check the panel closes itself after that many seconds and
//! prints its UI timings to stderr (and to %LOCALAPPDATA%\ProjectL6\selfcheck.txt).

#![cfg_attr(not(test), windows_subsystem = "windows")]

mod app;
mod env;
mod i18n;
mod jobs;
mod monitor;
mod parse;
mod procs;
mod settings;
mod tail;
mod window;
mod gpu;
mod times_ui;
mod census;
mod ingame;
mod ext_tr;

use eframe::egui;
use std::time::Instant;

fn main() -> eframe::Result<()> {
    pl6_env::warn_environment(); // PROJECT L6: unknown or old switch names in the environment
    let launched = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let self_check = args
        .iter()
        .position(|a| a == "--self-check")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse::<f64>().ok());
    let mut st = settings::Settings::load();
    // `--size WxH` (with --self-check): try a window size without touching the saved one.
    if let Some(sz) = args.iter().position(|a| a == "--size").and_then(|i| args.get(i + 1)) {
        if let Some((w, h)) = sz.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))) {
            st.window_size = Some([w, h]);
        }
    }
    let lang = st.lang.unwrap_or_else(i18n::Lang::detect);
    let mut vp = egui::ViewportBuilder::default()
        .with_title("PROJECT L6 Panel")
        .with_min_inner_size([640.0, 420.0])
        .with_inner_size(st.window_size.unwrap_or([1280.0, 860.0]));
    if let Some(p) = st.window_pos {
        // A position saved on a monitor that is gone would put the window off screen: keep it near the origin.
        if p[0] > -200.0 && p[1] > -50.0 && p[0] < 7000.0 && p[1] < 4000.0 {
            vp = vp.with_position(p);
        }
    }
    let options = eframe::NativeOptions { viewport: vp, persist_window: false, ..Default::default() };
    eframe::run_native(
        "PROJECT L6 Panel",
        options,
        Box::new(move |cc| {
            let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
            let (snap_tx, snap_rx) = std::sync::mpsc::channel();
            let ctx = cc.egui_ctx.clone();
            std::thread::Builder::new()
                .name("pl6-monitor".into())
                .spawn(move || monitor::run(cmd_rx, snap_tx, move || ctx.request_repaint()))
                .expect("monitor thread");
            Ok(Box::new(app::App::new(st, lang, snap_rx, cmd_tx, launched, self_check)))
        }),
    )
}
