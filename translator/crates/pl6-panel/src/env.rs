//! Every path, process name and environment variable name the panel relies on, in one place.
//!
//! Nothing here names a folder of this PC. The locations come, in this order, from:
//! * `PROJECTL6_TOP`: the repository (the folder holding `scripts\`, `translator\` and `local\`); without it the
//!   folder above the panel's exe that holds `scripts\common.ps1` (the exe sits in `translator\target\<profile>\`);
//! * the scripts' machine-local paths, `<repo>\local\paths.psd1` (`DataRoot`, `ShaderTree`, `ReferenceTree`,
//!   `WorkDir`, `PsoDir`, `InstallDir`), the same file `scripts\*.ps1` read;
//! * `PROJECTL6_PSO_DIR` for the PSO folder (over the paths file), else `%LOCALAPPDATA%\ProjectL6\pso`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The variable naming the repository folder.
pub const ENV_TOP: &str = "PROJECTL6_TOP";
/// The runtime's PSO folder variable (pipeline cache, used list, stop file).
pub const ENV_PSO_DIR: &str = "PROJECTL6_PSO_DIR";

/// The runtime's process image name (game runs use `--run`, precompiles `--precompile`).
pub const RUNTIME_PROCESS: &str = "projectl6rt.exe";
/// The translator's process image name.
pub const TRANSLATOR_PROCESS: &str = "shader-recompiler.exe";
/// Frozen copies of the translator other runs use (`sr_<something>.exe`): shown, never stopped by the panel.
pub const TRANSLATOR_COPY_PREFIX: &str = "sr_";
/// Image names counted as "a build is running" (the game must not start meanwhile).
pub const BUILD_PROCESSES: &[&str] = &["ninja.exe", "msbuild.exe", "cl.exe", "link.exe"];
/// cargo counts as a build only with one of these subcommands (cargo check from an editor does not).
pub const CARGO_BUILD_WORDS: &[&str] = &["build", "test", "install"];

/// The PSO folder under %LOCALAPPDATA% when neither `PROJECTL6_PSO_DIR` nor the paths file names one.
pub const PSO_DIR_DEFAULT: &str = r"ProjectL6\pso";
/// The panel's own folder name under %LOCALAPPDATA% (settings, translator log and report).
pub const PANEL_DIR_NAME: &str = "ProjectL6";

/// The game's log name prefix of saved runs: `play.log.seriess<N>.txt`.
pub const SAVED_RUN_PREFIX: &str = "play.log.seriess";
/// The window class of the game window the runtime creates (its title carries fps / the wait).
pub const GAME_WINDOW_CLASS: &str = "ProjectL6GameWindow";

/// The locations, resolved once per process.
#[derive(Debug, Clone)]
pub struct Locations {
    /// The repository (scripts\, translator\, local\).
    pub repo: PathBuf,
    /// The data root (play.log, precompile.log, saved runs, shader trees).
    pub data_root: PathBuf,
    /// The installed shader tree (holding spirv\).
    pub shader_tree: PathBuf,
    /// The reference tree's spirv folder (retranslate --reference).
    pub reference_tree: Option<PathBuf>,
    /// The staged roots (retranslate --work).
    pub work_dir: PathBuf,
    /// The runtime's PSO folder.
    pub pso_dir: PathBuf,
    /// Where projectl6rt.exe is installed.
    pub install_dir: PathBuf,
}

/// `%NAME%` parts replaced by the environment (left as they are when unset).
fn expand(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find('%') {
        let Some(j) = rest[i + 1..].find('%') else { break };
        let name = &rest[i + 1..i + 1 + j];
        out.push_str(&rest[..i]);
        match (!name.is_empty()).then(|| std::env::var(name).ok()).flatten() {
            Some(v) => out.push_str(&v),
            None => out.push_str(&rest[i..i + 2 + j]),
        }
        rest = &rest[i + 2 + j..];
    }
    out.push_str(rest);
    out
}

/// The `Key = 'value'` entries of a PowerShell data file (`local\paths.psd1`); `#` comments and other lines are
/// ignored, `%VAR%` is expanded.
pub fn parse_psd1(text: &str) -> HashMap<String, String> {
    let mut m = HashMap::new();
    for line in text.lines() {
        let l = line.trim();
        if l.starts_with('#') {
            continue;
        }
        let Some((k, v)) = l.split_once('=') else { continue };
        let k = k.trim();
        if k.is_empty() || !k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            continue;
        }
        let v = v.trim();
        let val = if let Some(r) = v.strip_prefix('\'') {
            r.find('\'').map(|e| r[..e].to_string())
        } else if let Some(r) = v.strip_prefix('"') {
            r.find('"').map(|e| r[..e].to_string())
        } else {
            None
        };
        if let Some(val) = val {
            m.insert(k.to_string(), expand(&val));
        }
    }
    m
}

/// The repository: `PROJECTL6_TOP`, else the folder above `start` that holds `scripts\common.ps1`.
fn find_repo(start: Option<&Path>) -> Option<PathBuf> {
    if let Some(t) = pl6_env::var_os(ENV_TOP) {
        return Some(PathBuf::from(t));
    }
    let mut d = start?.to_path_buf();
    loop {
        if d.join("scripts").join("common.ps1").is_file() {
            return Some(d);
        }
        if !d.pop() {
            return None;
        }
    }
}

/// The locations from a repository folder, its paths file (if any) and the environment.
pub fn resolve(repo: PathBuf, paths: &HashMap<String, String>, pso_env: Option<PathBuf>, local_appdata: &Path) -> Locations {
    // A relative entry is relative to the repository, as in scripts\common.ps1 (an absolute one replaces it).
    let p = |k: &str| paths.get(k).filter(|v| !v.is_empty()).map(|v| repo.join(v));
    let data_root = p("DataRoot").unwrap_or_else(|| repo.join("data"));
    let shader_tree = p("ShaderTree").unwrap_or_else(|| data_root.join("shaders"));
    Locations {
        work_dir: p("WorkDir").unwrap_or_else(|| data_root.join("work")),
        reference_tree: p("ReferenceTree"),
        pso_dir: pso_env.or_else(|| p("PsoDir")).unwrap_or_else(|| local_appdata.join(PSO_DIR_DEFAULT)),
        install_dir: p("InstallDir").unwrap_or_else(|| repo.join("install")),
        repo,
        data_root,
        shader_tree,
    }
}

/// The locations of this process.
pub fn locations() -> &'static Locations {
    static L: OnceLock<Locations> = OnceLock::new();
    L.get_or_init(|| {
        let exe_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf));
        let repo = find_repo(exe_dir.as_deref())
            .or_else(|| find_repo(std::env::current_dir().ok().as_deref()))
            .unwrap_or_else(|| PathBuf::from("."));
        let paths = std::fs::read_to_string(repo.join("local").join("paths.psd1")).map(|t| parse_psd1(&t)).unwrap_or_default();
        resolve(repo, &paths, pl6_env::var_os(ENV_PSO_DIR).map(PathBuf::from), &local_appdata())
    })
}

/// The data root (play.log, precompile.log, saved runs, shader trees).
pub fn data_root() -> PathBuf {
    locations().data_root.clone()
}

/// The folder of the precompile and game launch scripts.
pub fn scripts_dir() -> PathBuf {
    locations().repo.join("scripts")
}

/// The translator exe the panel starts (this tree's release build).
pub fn translator_exe() -> PathBuf {
    locations().repo.join("translator").join("target").join("release").join(TRANSLATOR_PROCESS)
}

/// The installed runtime.
pub fn runtime_exe() -> PathBuf {
    locations().install_dir.join(RUNTIME_PROCESS)
}

/// The installed shader tree's folder name (the tree choice is a folder of the data root).
pub fn default_tree() -> String {
    locations().shader_tree.file_name().map_or_else(|| "shaders".into(), |n| n.to_string_lossy().into_owned())
}

/// A tree chosen by name: a folder of the data root.
pub fn tree_dir(tree: &str) -> PathBuf {
    data_root().join(tree)
}

/// The installed shader tree the census reads.
pub fn census_spirv() -> PathBuf {
    locations().shader_tree.join("spirv")
}

/// %LOCALAPPDATA%.
pub fn local_appdata() -> PathBuf {
    pl6_env::var_os("LOCALAPPDATA").map_or_else(|| PathBuf::from(r"%LOCALAPPDATA%"), PathBuf::from)
}

/// The runtime's PSO folder.
pub fn pso_dir() -> PathBuf {
    locations().pso_dir.clone()
}

/// The precompile's clean-stop file.
pub fn precompile_stop_file() -> PathBuf {
    pso_dir().join("precompile.stop")
}

/// The list of shaders the game used, in first-use order.
pub fn used_order_file() -> PathBuf {
    pso_dir().join("used_order.txt")
}

/// The panel's folder.
pub fn panel_dir() -> PathBuf {
    local_appdata().join(PANEL_DIR_NAME)
}

/// The panel's history of the runtime's in-game compile lists.
pub fn ingame_history_file() -> PathBuf {
    panel_dir().join("ingame_history.json")
}

/// The panel's settings.
pub fn settings_file() -> PathBuf {
    panel_dir().join("panel.json")
}

/// Where the panel sends the translator's stdout and stderr.
pub fn translator_log() -> PathBuf {
    panel_dir().join("retranslate.log")
}

/// The translator's report as the panel asks for it.
pub fn translator_report() -> PathBuf {
    panel_dir().join("retranslate_report.json")
}

/// The precompile's log (stderr of the runtime).
pub fn precompile_log() -> PathBuf {
    data_root().join("precompile.log")
}

/// The game's log (stderr of the runtime).
pub fn play_log() -> PathBuf {
    data_root().join("play.log")
}

/// The precompile script.
pub fn precompile_script() -> PathBuf {
    scripts_dir().join("precompile.ps1")
}

/// The precompile modes (labels in `i18n::PRECOMPILE_MODES`): the script's arguments for used only, graphics +
/// small compute, everything.
pub fn precompile_mode_args(mode: usize) -> Option<Vec<String>> {
    Some(match mode {
        0 => vec![],
        1 => vec![
            "-All".into(),
            "-Extra".into(),
            "PROJECTL6_PRECOMPILE_MAX_WORDS=300000;PROJECTL6_PRECOMPILE_JOURNAL_KIND=graphics".into(),
        ],
        2 => vec!["-All".into()],
        _ => return None,
    })
}

/// The game launch script.
pub fn play_script() -> PathBuf {
    scripts_dir().join("play.ps1")
}

/// The translator's fixed arguments besides scope, mode, jobs and note.
pub fn translator_base_args(installed_tree: &str) -> Vec<String> {
    let l = locations();
    let mut a = vec!["retranslate".into(), "--work".into(), l.work_dir.display().to_string()];
    if let Some(r) = &l.reference_tree {
        a.push("--reference".into());
        a.push(r.display().to_string());
    }
    a.extend([
        "--installed".into(),
        tree_dir(installed_tree).display().to_string(),
        "--carve".into(),
        r"shaders\dxbc".into(),
        "--carve".into(),
        r"exe_embedded\dxbc".into(),
    ]);
    a
}

/// A saved log of the data root for the tests that read real runs, only when this runtime wrote it (its lines carry
/// the `PROJECTL6_` prefixes; logs of the runtime before the migration use other prefixes and are skipped).
#[cfg(test)]
pub fn saved_log(name: &str) -> Option<Vec<u8>> {
    let t = std::fs::read(data_root().join(name)).ok()?;
    t.windows(10).any(|w| w == b"PROJECTL6_").then_some(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_paths_file_is_read_like_the_scripts_read_it() {
        let m = parse_psd1(
            "# c\n@{\n    DataRoot   = 'D:\\d'   # data\n    PsoDir = \"D:\\p\"\n    Bad Key = 'x'\n    InstallDir='D:\\i'\n}\n",
        );
        assert_eq!(m.get("DataRoot").map(String::as_str), Some("D:\\d"));
        assert_eq!(m.get("PsoDir").map(String::as_str), Some("D:\\p"));
        assert_eq!(m.get("InstallDir").map(String::as_str), Some("D:\\i"));
        assert!(!m.contains_key("Bad Key"));
    }

    #[test]
    fn the_pso_variable_wins_and_defaults_follow_the_data_root() {
        let mut m = HashMap::new();
        m.insert("DataRoot".to_string(), r"D:\d".to_string());
        m.insert("ShaderTree".to_string(), r"D:\d\shaders_v3".to_string());
        m.insert("PsoDir".to_string(), r"D:\p".to_string());
        let l = resolve(PathBuf::from(r"C:\r"), &m, Some(PathBuf::from(r"E:\pso")), Path::new(r"C:\la"));
        assert_eq!(l.pso_dir, PathBuf::from(r"E:\pso"));
        assert_eq!(l.work_dir, PathBuf::from(r"D:\d\work"));
        assert_eq!(l.install_dir, PathBuf::from(r"C:\r\install"));
        assert_eq!(l.shader_tree.file_name().unwrap(), "shaders_v3");
        let l = resolve(PathBuf::from(r"C:\r"), &HashMap::new(), None, Path::new(r"C:\la"));
        assert_eq!(l.pso_dir, PathBuf::from(r"C:\la\ProjectL6\pso"));
        assert_eq!(l.data_root, PathBuf::from(r"C:\r\data"));
        let mut m = HashMap::new();
        m.insert("DataRoot".to_string(), r"..\pl6-data".to_string());
        let l = resolve(PathBuf::from(r"C:\r"), &m, None, Path::new(r"C:\la"));
        assert_eq!(l.data_root, PathBuf::from(r"C:\r\..\pl6-data"));
    }
}
