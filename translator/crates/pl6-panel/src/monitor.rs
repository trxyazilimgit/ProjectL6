//! The worker thread: tails the three logs, parses them, watches the processes, runs the UI's commands and sends
//! snapshots to the UI (never more than the UI needs: at most ~4 a second, and only when something changed or a
//! second passed).

use crate::jobs::{self, GameOpts, TranslateOpts};
use crate::parse::{play::PlayState, precompile::PrecompileState, translate::TranslateState};
use crate::procs::{Procs, SysInfo, Watcher};
use crate::tail::Tailer;
use crate::env;
use crate::i18n::{Arg, Msg, S};
use std::collections::VecDeque;
use std::process::Child;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

/// Lines kept per log for the log pane.
pub const LOG_LINES: usize = 4000;

/// A command from the UI.
#[derive(Debug)]
pub enum Cmd {
    /// Start a translation.
    StartTranslate(TranslateOpts),
    /// Kill the translator.
    StopTranslate,
    /// Start a precompile (mode index).
    StartPrecompile(usize),
    /// Create the stop file.
    SavePrecompile,
    /// Kill the precompile.
    KillPrecompile,
    /// Start a game run.
    StartGame(GameOpts, u32),
    /// Kill the game.
    KillGame,
    /// Copy play.log to the saved run `n`.
    KeepLog(u32),
    /// Open a file.
    Open(std::path::PathBuf),
}

/// One log line for the pane.
#[derive(Clone, Debug)]
pub struct LogLine {
    /// The text.
    pub text: String,
    /// Looks like an error.
    pub error: bool,
}

/// A log's lines as the UI sees them.
#[derive(Clone, Debug, Default)]
pub struct LogView {
    /// The lines (oldest first).
    pub lines: Arc<Vec<LogLine>>,
    /// Bumped when the lines change.
    pub version: u64,
    /// Read offset in the file.
    pub offset: u64,
    /// The file exists.
    pub exists: bool,
    /// Still catching up with the file's end.
    pub behind: bool,
}

/// A message to show.
#[derive(Clone, Debug)]
pub struct Notice {
    /// When.
    pub at: SystemTime,
    /// Text.
    pub msg: Msg,
    /// An error.
    pub error: bool,
}

/// What the UI shows.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    /// Processes.
    pub procs: Procs,
    /// Disk / memory.
    pub sys: SysInfo,
    /// Precompile log state.
    pub pre: PrecompileState,
    /// Game log state.
    pub play: PlayState,
    /// Translator log state.
    pub tr: TranslateState,
    /// The logs: translator, precompile, game.
    pub logs: [LogView; 3],
    /// The highest saved run number.
    pub highest_run: u32,
    /// The translator the panel started: its exit code once it ended (`Some(None)`: killed).
    pub tr_exit: Option<Option<i32>>,
    /// The game run number the panel started last.
    pub game_run: Option<u32>,
    /// The stop file exists.
    pub stop_requested: bool,
    /// Messages, newest last.
    pub notices: Vec<Notice>,
    /// Snapshots sent so far.
    pub seq: u64,
    /// Worker time of the last loop (ms).
    pub worker_ms: f64,
    /// The game window's title now.
    pub title: Option<String>,
    /// GPU telemetry now.
    pub gpu: crate::gpu::GpuTelemetry,
    /// What the GPU probe found (one line per back-end).
    pub gpu_probe: Vec<String>,
    /// The back-ends that loaded.
    pub gpu_backends: Vec<&'static str>,
    /// The last 5 minutes of GPU samples.
    pub gpu_hist: crate::gpu::GpuHistory,
    /// GPU peaks since the game run started.
    pub gpu_peaks: crate::gpu::GpuPeaks,
    /// The newest saved run and what it compiled in the game.
    pub last_run_side: Option<(u32, crate::ingame::InGame)>,
    /// Pipelines compiled in-game in both of the last two runs (the cache did not keep them).
    pub ingame_repeat: Option<crate::ingame::Repeat>,
    /// The running translators with what they do and, when they write one, their progress file.
    pub ext_tr: Vec<crate::ext_tr::ExtRun>,
    /// The installed programs' census (None until read).
    pub census: Option<std::sync::Arc<crate::census::Census>>,
}

struct Log {
    tail: Tailer,
    lines: VecDeque<LogLine>,
    version: u64,
    exists: bool,
    behind: bool,
}

impl Log {
    fn new(p: std::path::PathBuf) -> Self {
        Log { tail: Tailer::new(p), lines: VecDeque::new(), version: 0, exists: false, behind: false }
    }

    fn view(&self) -> LogView {
        LogView {
            lines: Arc::new(self.lines.iter().cloned().collect()),
            version: self.version,
            offset: self.tail.offset(),
            exists: self.exists,
            behind: self.behind,
        }
    }

    fn push(&mut self, text: &str, error: bool) {
        if self.lines.len() == LOG_LINES {
            self.lines.pop_front();
        }
        self.lines.push_back(LogLine { text: text.to_string(), error });
    }
}

/// Runs the worker until the UI's side of `rx` is gone.
pub fn run(rx: Receiver<Cmd>, tx: Sender<Snapshot>, wake: impl Fn() + Send + 'static) {
    let mut w = Watcher::new();
    let mut logs = [Log::new(env::translator_log()), Log::new(env::precompile_log()), Log::new(env::play_log())];
    let mut s = Snapshot::default();
    let mut tr_child: Option<Child> = None;
    let mut other_children: Vec<Child> = Vec::new();
    let mut last_procs = Instant::now() - Duration::from_secs(10);
    let mut last_sys = last_procs;
    let mut last_runs = last_procs;
    let mut last_send = last_procs;
    let mut dirty = true;
    let t0 = Instant::now();
    // Probed after the first snapshot went out: the window shows data at once.
    let mut gpu: Option<crate::gpu::GpuMonitor> = None;
    let mut last_gpu = last_procs;
    let mut peaks_pid: Option<u32> = None;
    let mut side_run = 0u32;
    let mut ext_tr = crate::ext_tr::Watcher::default();
    let census = crate::census::start(env::census_spirv());
    loop {
        let t = Instant::now();
        // The census thread's newest result.
        let c = census.lock().ok().and_then(|g| g.clone());
        if c.as_ref().map(std::sync::Arc::as_ptr) != s.census.as_ref().map(std::sync::Arc::as_ptr) {
            s.census = c;
            dirty = true;
        }
        // Commands.
        loop {
            match rx.try_recv() {
                Ok(c) => {
                    // A start re-reads the processes first: the rule holds even between two process reads.
                    s.procs = w.procs();
                    last_procs = Instant::now();
                    handle(c, &mut s, &mut w, &mut tr_child, &mut other_children);
                    dirty = true;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => return,
            }
        }
        // Children.
        if let Some(c) = &mut tr_child {
            if let Ok(Some(st)) = c.try_wait() {
                s.tr_exit = Some(st.code());
                tr_child = None;
                dirty = true;
            }
        }
        other_children.retain_mut(|c| !matches!(c.try_wait(), Ok(Some(_))));
        // Processes, disk, memory, saved runs.
        if last_procs.elapsed() >= Duration::from_millis(1000) {
            s.procs = w.procs();
            s.ext_tr = ext_tr.runs(&s.procs.translator, &crate::ext_tr::progress_dir());
            s.stop_requested = env::precompile_stop_file().exists();
            last_procs = Instant::now();
            dirty = true;
        }
        if last_sys.elapsed() >= Duration::from_secs(2) {
            s.sys = w.sys();
            last_sys = Instant::now();
        }
        if last_runs.elapsed() >= Duration::from_secs(10) {
            s.highest_run = jobs::highest_saved_run();
            // The runtime's in-game compile lists (small files): merged into the panel's history.
            s.ingame_repeat = crate::ingame::refresh(&env::pso_dir(), &env::ingame_history_file());
            last_runs = Instant::now();
            if s.highest_run != side_run {
                side_run = s.highest_run;
                // The newest saved run: how many pipelines it compiled in the game (its last cache lines).
                let text = crate::tail::read_tail_text(&jobs::saved_run_path(side_run), 8 << 20);
                s.last_run_side = text.as_deref().and_then(crate::ingame::from_log).map(|g| (side_run, g));
                dirty = true;
            }
        }
        // The game window's title and the GPU, once a second.
        if last_gpu.elapsed() >= Duration::from_millis(1000) {
            last_gpu = Instant::now();
            let game_pid = s.procs.game.first().map(|p| p.pid);
            let title = crate::window::title_of_class(env::GAME_WINDOW_CLASS).map(|x| x.0);
            if title != s.title || title.is_some() {
                s.play.set_title(title.as_deref().map(crate::parse::play::parse_title), t0.elapsed().as_secs_f64());
                s.title = title;
            }
            if game_pid.is_some() && game_pid != peaks_pid {
                peaks_pid = game_pid;
                s.gpu_peaks = crate::gpu::GpuPeaks::default();
            }
            if gpu.is_none() && s.seq > 0 {
                let g = crate::gpu::GpuMonitor::new();
                s.gpu_probe = g.probe.clone();
                s.gpu_backends = g.loaded();
                gpu = Some(g);
            }
            if let Some(g) = &mut gpu {
                s.gpu = g.sample(game_pid);
            }
            let mut peaks = s.gpu_peaks;
            s.gpu_hist.push(&s.gpu, &mut peaks);
            if game_pid.is_some() {
                s.gpu_peaks = peaks;
            }
            dirty = true;
        }
        // Logs.
        for (i, l) in logs.iter_mut().enumerate() {
            let p = l.tail.poll();
            if p.reset {
                l.lines.clear();
                l.version += 1;
                match i {
                    0 => s.tr = TranslateState::default(),
                    1 => s.pre = PrecompileState::default(),
                    _ => s.play = PlayState::default(),
                }
                dirty = true;
            }
            if l.exists != p.exists || l.behind != p.behind {
                l.exists = p.exists;
                l.behind = p.behind;
                dirty = true;
            }
            if p.lines.is_empty() {
                continue;
            }
            for line in &p.lines {
                let err = crate::parse::precompile::is_error(line);
                match i {
                    0 => {
                        s.tr.feed(line);
                        if !TranslateState::is_progress_line(line) {
                            l.push(line, err);
                        }
                    }
                    1 => {
                        s.pre.feed(line, !p.first_read);
                        l.push(line, err);
                    }
                    _ => {
                        s.play.expected_pipelines = s.last_run_side.as_ref().and_then(|r| r.1.cache_total);
                        s.play.feed(line);
                        l.push(line, err || line.contains("DEVICE_LOST"));
                    }
                }
            }
            l.version += 1;
            dirty = true;
        }
        s.worker_ms = t.elapsed().as_secs_f64() * 1000.0;
        let since = last_send.elapsed();
        if (dirty && since >= Duration::from_millis(240)) || since >= Duration::from_secs(1) {
            for (i, l) in logs.iter().enumerate() {
                if s.logs[i].version != l.version || s.logs[i].exists != l.exists || s.logs[i].behind != l.behind {
                    s.logs[i] = l.view();
                } else {
                    s.logs[i].offset = l.tail.offset();
                }
            }
            s.seq += 1;
            if tx.send(s.clone()).is_err() {
                return;
            }
            wake();
            last_send = Instant::now();
            dirty = false;
        }
        // Catch up fast while a log is behind; otherwise 4 polls a second.
        let behind = logs.iter().any(|l| l.behind);
        std::thread::sleep(if behind { Duration::from_millis(5) } else { Duration::from_millis(250) });
    }
}

fn note(s: &mut Snapshot, msg: Msg, error: bool) {
    s.notices.push(Notice { at: SystemTime::now(), msg, error });
    if s.notices.len() > 12 {
        s.notices.remove(0);
    }
}

/// Why a job may not start now (the project's rule: the game never runs next to a precompile, a translation or a
/// build; a precompile and a translation do not run side by side either).
pub fn blocked(p: &Procs, job: Job) -> Option<Msg> {
    let game = !p.game.is_empty();
    let pre = !p.precompile.is_empty();
    let tr = !p.translator.is_empty();
    match job {
        Job::Translate => {
            if tr {
                Some(Msg::k(S::BlkTrRunning))
            } else if game {
                Some(Msg::k(S::BlkGame))
            } else if pre {
                Some(Msg::k(S::BlkPre))
            } else {
                None
            }
        }
        Job::Precompile => {
            if pre {
                Some(Msg::k(S::BlkPreRunning))
            } else if game {
                Some(Msg::k(S::BlkGame))
            } else if tr {
                Some(Msg::k(S::BlkTr))
            } else {
                None
            }
        }
        Job::Game => {
            if game {
                Some(Msg::k(S::BlkGameRunning))
            } else if pre {
                Some(Msg::k(S::BlkPre))
            } else if tr {
                Some(Msg::k(S::BlkTr))
            } else if !p.build.is_empty() {
                Some(Msg::t(S::BlkBuild, p.build.join(", ")))
            } else {
                None
            }
        }
    }
}

/// The three jobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Job {
    /// Translation.
    Translate,
    /// Precompile.
    Precompile,
    /// Game run.
    Game,
}

fn handle(c: Cmd, s: &mut Snapshot, w: &mut Watcher, tr_child: &mut Option<Child>, others: &mut Vec<Child>) {
    match c {
        Cmd::StartTranslate(o) => {
            if let Some(why) = blocked(&s.procs, Job::Translate) {
                return note(s, Msg::wrap(S::NTrNotStarted, why), true);
            }
            match jobs::start_translator(&o) {
                Ok(ch) => {
                    note(s, Msg { key: S::NTrStarted, args: vec![Arg::T(ch.id().to_string()), Arg::K(if o.install { S::Install } else { S::DryRun })] }, false);
                    s.tr_exit = None;
                    *tr_child = Some(ch);
                }
                Err(e) => note(s, Msg::wrap(S::NTrStartFail, e), true),
            }
        }
        Cmd::StopTranslate => {
            let mut any = false;
            if let Some(ch) = tr_child {
                any |= ch.kill().is_ok();
            }
            // Only the translator itself: the frozen copies (sr_*.exe) belong to other runs.
            for p in s.procs.translator.clone().into_iter().filter(|p| !p.copy) {
                any |= w.kill(p.pid);
            }
            note(s, Msg::k(if any { S::NTrStopped } else { S::NNothingTr }), !any);
        }
        Cmd::StartPrecompile(mode) => {
            if let Some(why) = blocked(&s.procs, Job::Precompile) {
                return note(s, Msg::wrap(S::NPreNotStarted, why), true);
            }
            match jobs::start_precompile(mode) {
                Ok(ch) => {
                    note(s, Msg { key: S::NPreStarted, args: vec![Arg::K(crate::i18n::PRECOMPILE_MODES[mode])] }, false);
                    others.push(ch);
                }
                Err(e) => note(s, Msg::wrap(S::NPreStartFail, e), true),
            }
        }
        Cmd::SavePrecompile => {
            if s.procs.precompile.is_empty() {
                return note(s, Msg::k(S::NNoPre), true);
            }
            match jobs::request_precompile_stop() {
                Ok(()) => note(s, Msg::k(S::NStopFileWritten), false),
                Err(e) => note(s, e, true),
            }
        }
        Cmd::KillPrecompile => {
            let mut any = false;
            for p in s.procs.precompile.clone() {
                any |= w.kill(p.pid);
            }
            note(s, Msg::k(if any { S::NPreKilled } else { S::NNothingPre }), !any);
        }
        Cmd::StartGame(o, run) => {
            if let Some(why) = blocked(&s.procs, Job::Game) {
                return note(s, Msg::wrap(S::NGameNotStarted, why), true);
            }
            match jobs::start_game(&o, run) {
                Ok(ch) => {
                    note(s, Msg { key: S::NGameStarting, args: vec![Arg::T(run.to_string()), Arg::T(o.tree.clone())] }, false);
                    s.game_run = Some(run);
                    others.push(ch);
                }
                Err(e) => note(s, Msg::wrap(S::NGameStartFail, e), true),
            }
        }
        Cmd::KillGame => {
            let mut any = false;
            for p in s.procs.game.clone() {
                any |= w.kill(p.pid);
            }
            note(s, Msg::k(if any { S::NGameKilled } else { S::NNothingGame }), !any);
        }
        Cmd::KeepLog(n) => match jobs::keep_play_log(n) {
            Ok(p) => {
                note(s, Msg::t(S::NLogKept, p.display()), false);
                s.highest_run = s.highest_run.max(n);
            }
            Err(e) => note(s, Msg::wrap(S::NLogKeepFail, e), true),
        },
        Cmd::Open(p) => {
            if let Err(e) = jobs::open_file(&p) {
                note(s, Msg::wrap(S::NOpenFail, e), true);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procs::ProcInfo;

    fn pi() -> Vec<ProcInfo> {
        vec![ProcInfo { pid: 1, ..ProcInfo::default() }]
    }

    #[test]
    fn the_rule() {
        let idle = Procs::default();
        assert!(blocked(&idle, Job::Game).is_none());
        assert!(blocked(&idle, Job::Precompile).is_none());
        let game = Procs { game: pi(), ..Default::default() };
        assert!(blocked(&game, Job::Precompile).is_some());
        assert!(blocked(&game, Job::Translate).is_some());
        let pre = Procs { precompile: pi(), ..Default::default() };
        assert_eq!(blocked(&pre, Job::Game).map(|m| m.key), Some(S::BlkPre));
        let build = Procs { build: vec!["ninja.exe".into()], ..Default::default() };
        assert!(blocked(&build, Job::Game).is_some());
        assert!(blocked(&build, Job::Translate).is_none());
    }
}
