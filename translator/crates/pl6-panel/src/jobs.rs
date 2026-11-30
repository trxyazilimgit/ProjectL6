//! Starting the jobs (child processes without a console window) and the small file actions.

use crate::env;
use crate::i18n::{Msg, S};
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

/// CREATE_NO_WINDOW: no console window for the child.
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// The translation's scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
pub enum Scope {
    /// The used list (+ an optional extra list).
    #[default]
    Used,
    /// The whole tree.
    All,
    /// A list file.
    List,
}

/// The translation's options.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct TranslateOpts {
    /// Scope.
    pub scope: Scope,
    /// The extra list merged with the used list (may be empty).
    pub extra_list: String,
    /// The list file of scope List.
    pub list: String,
    /// Install (else dry-run).
    pub install: bool,
    /// Worker threads.
    pub jobs: usize,
    /// The CHANGED rows' note.
    pub note: String,
    /// The installed tree (folder under the top folder).
    pub tree: String,
}

impl Default for TranslateOpts {
    fn default() -> Self {
        TranslateOpts {
            scope: Scope::Used,
            extra_list: String::new(),
            list: String::new(),
            install: false,
            jobs: std::thread::available_parallelism().map_or(8, |n| n.get()),
            note: String::new(),
            tree: env::default_tree(),
        }
    }
}

impl TranslateOpts {
    /// The translator's arguments.
    pub fn args(&self) -> Vec<String> {
        let mut a = env::translator_base_args(&self.tree);
        a.push(if self.install { "--install" } else { "--dry-run" }.into());
        match self.scope {
            Scope::Used => {
                a.push("--list".into());
                a.push(env::used_order_file().display().to_string());
                if !self.extra_list.trim().is_empty() {
                    a.push("--list".into());
                    a.push(self.extra_list.trim().into());
                }
            }
            Scope::All => {}
            Scope::List => {
                a.push("--list".into());
                a.push(self.list.trim().into());
            }
        }
        a.extend(["--jobs".into(), self.jobs.max(1).to_string()]);
        a.extend(["--note".into(), self.note.clone()]);
        a.extend(["--report".into(), env::translator_report().display().to_string()]);
        a.push("--progress-json".into());
        a
    }
}

/// The game run's options.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct GameOpts {
    /// Shader tree folder under the top folder.
    pub tree: String,
    /// Extra environment, `K=V;K=V`.
    pub extra: String,
    /// Keep saves and settings (-Keep).
    pub keep: bool,
}

impl Default for GameOpts {
    fn default() -> Self {
        GameOpts { tree: env::default_tree(), extra: String::new(), keep: true }
    }
}

fn hidden(cmd: &mut Command) -> &mut Command {
    cmd.creation_flags(CREATE_NO_WINDOW).stdin(Stdio::null())
}

fn powershell_file(script: &std::path::Path) -> Command {
    let mut c = Command::new("powershell.exe");
    c.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]).arg(script);
    c
}

/// Starts the translator; its stdout and stderr go to the panel's translator log (so a later panel attaches).
pub fn start_translator(o: &TranslateOpts) -> Result<Child, Msg> {
    match o.scope {
        Scope::Used if !env::used_order_file().is_file() => {
            return Err(Msg::t(S::EUsedMissing, env::used_order_file().display()))
        }
        Scope::Used if !o.extra_list.trim().is_empty() && !PathBuf::from(o.extra_list.trim()).is_file() => {
            return Err(Msg::t(S::EExtraMissing, o.extra_list.trim()))
        }
        Scope::List if !PathBuf::from(o.list.trim()).is_file() => {
            return Err(Msg::t(S::EListMissing, o.list.trim()))
        }
        _ => {}
    }
    let exe = env::translator_exe();
    if !exe.is_file() {
        return Err(Msg::t(S::EExeMissing, exe.display()));
    }
    std::fs::create_dir_all(env::panel_dir()).map_err(|e| Msg::t(S::ELogFile, e))?;
    let log = std::fs::File::create(env::translator_log()).map_err(|e| Msg::t(S::ELogFile, e))?;
    let err = log.try_clone().map_err(|e| Msg::t(S::ELogFile, e))?;
    let mut c = Command::new(&exe);
    c.args(o.args()).current_dir(env::panel_dir()).stdout(log).stderr(err);
    hidden(&mut c).spawn().map_err(|e| Msg::t(S::ESpawn, e))
}

/// Starts precompile mode `mode` (`env::precompile_mode_args`) with scriptsprecompile.ps1; an old stop file is removed first.
pub fn start_precompile(mode: usize) -> Result<Child, Msg> {
    let args = env::precompile_mode_args(mode).ok_or(Msg::k(S::EUnknownMode))?;
    let p = env::precompile_script();
    if !p.is_file() {
        return Err(Msg::t(S::EScriptMissing, p.display()));
    }
    let stop = env::precompile_stop_file();
    if stop.exists() {
        std::fs::remove_file(&stop).map_err(|e| Msg::t(S::EStopFileOld, e))?;
    }
    let mut c = powershell_file(&p);
    c.args(&args);
    c.current_dir(env::data_root()).stdout(Stdio::null()).stderr(Stdio::null());
    hidden(&mut c).spawn().map_err(|e| Msg::t(S::ESpawn, e))
}

/// Asks the precompile to save its cache and exit.
pub fn request_precompile_stop() -> Result<(), Msg> {
    std::fs::write(env::precompile_stop_file(), b"stop\n").map_err(|e| Msg::t(S::EStopFileWrite, e))
}

/// The arguments of scripts\play.ps1 for a game run (Series S profile, no key presses, the chosen tree). The script
/// never touches the save profile or the settings, so `keep` needs no argument.
pub fn game_args(o: &GameOpts, run: u32) -> Result<Vec<String>, Msg> {
    let extra: Vec<String> = o.extra.split(';').map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect();
    if let Some(bad) = extra.iter().find(|kv| !kv.contains('=')) {
        return Err(Msg::t(S::EExtraBad, bad));
    }
    let mut a = vec!["-SeriesS".to_string(), "-N".into(), run.to_string(), "-Autopress".into(), "none".into()];
    a.extend(["-ShaderTree".into(), env::tree_dir(&o.tree).display().to_string()]);
    if !extra.is_empty() {
        a.extend(["-Extra".into(), extra.join(";")]);
    }
    Ok(a)
}

/// Starts a game run (scripts\play.ps1, no key presses).
pub fn start_game(o: &GameOpts, run: u32) -> Result<Child, Msg> {
    let p = env::play_script();
    if !p.is_file() {
        return Err(Msg::t(S::EScriptMissing, p.display()));
    }
    let rt = env::runtime_exe();
    if !rt.is_file() {
        return Err(Msg::t(S::ERuntimeMissing, rt.display()));
    }
    let args = game_args(o, run)?;
    let mut c = powershell_file(&p);
    c.args(&args);
    c.current_dir(env::data_root()).stdout(Stdio::null()).stderr(Stdio::null());
    hidden(&mut c).spawn().map_err(|e| Msg::t(S::ESpawn, e))
}

/// The saved copy of run `n`'s log.
pub fn saved_run_path(n: u32) -> PathBuf {
    env::data_root().join(format!("{}{n}.txt", env::SAVED_RUN_PREFIX))
}

/// Copies play.log to the saved copy of run `n` (never over an existing one).
pub fn keep_play_log(n: u32) -> Result<PathBuf, Msg> {
    let dst = saved_run_path(n);
    if dst.exists() {
        return Err(Msg::t(S::EExists, dst.display()));
    }
    std::fs::copy(env::play_log(), &dst).map_err(|e| Msg::t(S::ECopy, e))?;
    Ok(dst)
}

/// The highest saved run number (`play.log.seriess<N>...`), 0 if none.
pub fn highest_saved_run() -> u32 {
    let Ok(rd) = std::fs::read_dir(env::data_root()) else { return 0 };
    rd.flatten()
        .filter_map(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            let r = n.strip_prefix(env::SAVED_RUN_PREFIX)?;
            let d: String = r.chars().take_while(char::is_ascii_digit).collect();
            d.parse::<u32>().ok()
        })
        .max()
        .unwrap_or(0)
}

/// Opens a file with its default program (explorer).
pub fn open_file(p: &std::path::Path) -> Result<(), Msg> {
    Command::new("explorer.exe").arg(p).spawn().map(|_| ()).map_err(|e| Msg::t(S::ESpawn, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translator_args() {
        let o = TranslateOpts { scope: Scope::Used, extra_list: "C:\\x.txt".into(), jobs: 6, note: "n".into(), ..Default::default() };
        let a = o.args();
        assert_eq!(a[0], "retranslate");
        assert!(a.contains(&"--dry-run".to_string()));
        assert_eq!(a.iter().filter(|x| *x == "--list").count(), 2);
        assert!(a.windows(2).any(|w| w[0] == "--jobs" && w[1] == "6"));
        assert!(a.windows(2).any(|w| w[0] == "--carve" && w[1] == r"exe_embedded\dxbc"));
        assert_eq!(a.last().unwrap(), "--progress-json");
        let o = TranslateOpts { scope: Scope::All, install: true, ..Default::default() };
        let a = o.args();
        assert!(a.contains(&"--install".to_string()) && !a.contains(&"--list".to_string()));
    }

    #[test]
    fn game_args_name_the_tree_and_keep_the_extra() {
        let o = GameOpts { tree: "t3".into(), extra: "PROJECTL6_A=1; PROJECTL6_B=0".into(), keep: true };
        let a = game_args(&o, 7).unwrap();
        assert_eq!(&a[..5], ["-SeriesS", "-N", "7", "-Autopress", "none"]);
        assert!(a.windows(2).any(|w| w[0] == "-ShaderTree" && w[1].ends_with("t3")));
        assert!(a.windows(2).any(|w| w[0] == "-Extra" && w[1] == "PROJECTL6_A=1;PROJECTL6_B=0"));
        assert!(game_args(&GameOpts { extra: "X".into(), ..o }, 7).is_err());
    }
}
