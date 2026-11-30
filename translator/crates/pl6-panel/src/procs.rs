//! Which of the project's processes run, and the machine's free disk and memory (read on the worker thread).

use crate::env;
use sysinfo::{Disks, MemoryRefreshKind, Pid, ProcessRefreshKind, ProcessesToUpdate, System, UpdateKind};

/// One process.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProcInfo {
    /// Its id.
    pub pid: u32,
    /// Its command line.
    pub cmd: String,
    /// A frozen copy of the translator (`sr_*.exe`), not the panel's own.
    pub copy: bool,
    /// Seconds it has run.
    pub run_s: u64,
    /// CPU seconds it used (translators only).
    pub cpu_s: Option<f64>,
    /// Its arguments one by one (translators only).
    pub args: Vec<String>,
}

/// The project's processes.
#[derive(Clone, Debug, Default)]
pub struct Procs {
    /// The runtime without `--precompile` (a game run).
    pub game: Vec<ProcInfo>,
    /// The runtime with `--precompile`.
    pub precompile: Vec<ProcInfo>,
    /// The translator.
    pub translator: Vec<ProcInfo>,
    /// Builds (image names).
    pub build: Vec<String>,
    /// The game's CPU use (% of one core, summed over cores).
    pub game_cpu: Option<f32>,
    /// The game's working set, bytes.
    pub game_mem: Option<u64>,
    /// Logical cores of the machine.
    pub cores: usize,
}

/// Disk and memory.
#[derive(Clone, Copy, Debug, Default)]
pub struct SysInfo {
    /// Free bytes on C:.
    pub disk_free: u64,
    /// Size of C:.
    pub disk_total: u64,
    /// Available physical memory.
    pub ram_avail: u64,
    /// Physical memory.
    pub ram_total: u64,
}

/// The reader.
pub struct Watcher {
    sys: System,
    disks: Disks,
}

impl Default for Watcher {
    fn default() -> Self {
        Self::new()
    }
}

impl Watcher {
    /// A reader (nothing read yet).
    pub fn new() -> Self {
        Watcher { sys: System::new(), disks: Disks::new_with_refreshed_list() }
    }

    /// Reads the processes.
    pub fn procs(&mut self) -> Procs {
        self.sys.refresh_processes_specifics(
            ProcessesToUpdate::All,
            true,
            ProcessRefreshKind::nothing().with_cmd(UpdateKind::OnlyIfNotSet),
        );
        let mut p = Procs::default();
        for (pid, pr) in self.sys.processes() {
            let name = pr.name().to_string_lossy().to_ascii_lowercase();
            let cmd = || pr.cmd().iter().map(|a| a.to_string_lossy()).collect::<Vec<_>>().join(" ");
            if name == env::RUNTIME_PROCESS {
                let c = cmd();
                let info = ProcInfo { pid: pid.as_u32(), cmd: c.clone(), run_s: pr.run_time(), ..ProcInfo::default() };
                if c.contains("--precompile") {
                    p.precompile.push(info);
                } else {
                    p.game.push(info);
                }
            } else if name == env::TRANSLATOR_PROCESS || (name.starts_with(env::TRANSLATOR_COPY_PREFIX) && name.ends_with(".exe")) {
                let copy = name != env::TRANSLATOR_PROCESS;
                let args = pr.cmd().iter().map(|a| a.to_string_lossy().into_owned()).collect();
                p.translator.push(ProcInfo { pid: pid.as_u32(), cmd: cmd(), copy, run_s: pr.run_time(), args, ..ProcInfo::default() });
            } else if env::BUILD_PROCESSES.contains(&name.as_str()) {
                p.build.push(name);
            } else if name == "cargo.exe" {
                let c = cmd();
                if c.split_whitespace().skip(1).take(3).any(|w| env::CARGO_BUILD_WORDS.contains(&w)) {
                    p.build.push(name);
                }
            }
        }
        p.build.sort();
        p.build.dedup();
        p.cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        // The translators' CPU time (their progress may not be readable: started outside the panel).
        let tr: Vec<Pid> = p.translator.iter().map(|t| Pid::from_u32(t.pid)).collect();
        if !tr.is_empty() {
            self.sys.refresh_processes_specifics(ProcessesToUpdate::Some(&tr), false, ProcessRefreshKind::nothing().with_cpu());
            for t in &mut p.translator {
                t.cpu_s = self.sys.process(Pid::from_u32(t.pid)).map(|x| x.accumulated_cpu_time() as f64 / 1000.0);
            }
        }
        if let Some(g) = p.game.first() {
            let pid = Pid::from_u32(g.pid);
            self.sys.refresh_processes_specifics(
                ProcessesToUpdate::Some(&[pid]),
                false,
                ProcessRefreshKind::nothing().with_cpu().with_memory(),
            );
            if let Some(pr) = self.sys.process(pid) {
                p.game_cpu = Some(pr.cpu_usage());
                p.game_mem = Some(pr.memory());
            }
        }
        p
    }

    /// Reads disk and memory.
    pub fn sys(&mut self) -> SysInfo {
        self.sys.refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram());
        self.disks.refresh(false);
        let c = self
            .disks
            .list()
            .iter()
            .find(|d| d.mount_point().to_string_lossy().to_ascii_uppercase().starts_with("C:"));
        SysInfo {
            disk_free: c.map_or(0, |d| d.available_space()),
            disk_total: c.map_or(0, |d| d.total_space()),
            ram_avail: self.sys.available_memory(),
            ram_total: self.sys.total_memory(),
        }
    }

    /// Terminates a process; true when it was asked to.
    pub fn kill(&mut self, pid: u32) -> bool {
        let p = Pid::from_u32(pid);
        self.sys.refresh_processes_specifics(ProcessesToUpdate::Some(&[p]), true, ProcessRefreshKind::nothing());
        self.sys.process(p).is_some_and(|x| x.kill())
    }
}
