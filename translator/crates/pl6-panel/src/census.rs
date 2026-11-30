//! The installed programs' census, from the translator's index.json files (the top folder's and each known
//! subfolder's): how many carry the page test, and how the mesh and compute programs run wave64 (emulated, lane-local
//! "taklitsiz", or not wave64 at all). Read on its own thread, again only when a file's write time changes.

use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

/// The subfolders with their own index.json (no directory listing of the big shader folders).
pub const SUBFOLDERS: [&str; 5] = ["lib", "libgfx", "fspx", "bvh", "exe"];

/// How a program runs wave64.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flavor {
    /// "emulated wave64 ..." control flow.
    Emulated,
    /// "lane-local wave64 ...", the translator proved it.
    LaneProven,
    /// "lane-local wave64 ...", assumed.
    LaneAssumed,
    /// Wave64 as paired wave32 halves (`wave64_form: paired`).
    Paired,
    /// Native wave64 (`wave64_form: native`).
    Native,
    /// Not a wave64 program.
    Plain,
}

/// Counts of one stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Kinds {
    /// Programs.
    pub total: u64,
    /// Emulated wave64.
    pub emulated: u64,
    /// Lane-local, proven.
    pub lane_proven: u64,
    /// Lane-local, assumed.
    pub lane_assumed: u64,
    /// Paired halves.
    pub paired: u64,
    /// Native wave64.
    pub native: u64,
    /// Not wave64.
    pub plain: u64,
    /// Counted by the index's `wave64_form` (newer translators).
    pub by_form: bool,
}

impl Kinds {
    fn add(&mut self, f: Flavor) {
        self.total += 1;
        match f {
            Flavor::Emulated => self.emulated += 1,
            Flavor::LaneProven => self.lane_proven += 1,
            Flavor::LaneAssumed => self.lane_assumed += 1,
            Flavor::Paired => self.paired += 1,
            Flavor::Native => self.native += 1,
            Flavor::Plain => self.plain += 1,
        }
    }
}

/// The census.
#[derive(Clone, Debug, Default)]
pub struct Census {
    /// Programs in all.
    pub programs: u64,
    /// With the page test (`va_page_map_header`).
    pub page_test: u64,
    /// Mesh programs.
    pub mesh: Kinds,
    /// Compute programs.
    pub compute: Kinds,
    /// Mesh and compute programs by name as the runtime names them (`libgfx/lib_ms_11826`,
    /// `_MS_VS_TransformD_c5fd36bb_Wrapped`).
    pub by_name: HashMap<String, Flavor>,
    /// The files read and their write times.
    pub files: Vec<(PathBuf, SystemTime)>,
    /// Milliseconds the read took.
    pub read_ms: f64,
    /// Files that could not be read.
    pub errors: Vec<String>,
}

#[derive(Deserialize)]
struct Entry {
    #[serde(default)]
    abi_features: Vec<String>,
    #[serde(default)]
    control_flow: String,
    #[serde(default)]
    stage: String,
    #[serde(default)]
    wave64_lane_local: Option<serde_json::Value>,
    #[serde(default)]
    wave64_form: Option<String>,
}

/// A program's flavour from its index entry.
fn flavor(control_flow: &str, lane_local: Option<&serde_json::Value>, form: Option<&str>) -> Flavor {
    let assumed = matches!(lane_local, Some(serde_json::Value::String(s)) if s == "assumed");
    if let Some(form) = form {
        // Newer translators: the form decides (lane-local modules are no longer marked emulated).
        return match form {
            "rounds" => Flavor::Emulated,
            "lane_local" if assumed => Flavor::LaneAssumed,
            "lane_local" => Flavor::LaneProven,
            "paired" => Flavor::Paired,
            "native" => Flavor::Native,
            _ => Flavor::Plain,
        };
    }
    if control_flow.starts_with("emulated wave64") {
        Flavor::Emulated
    } else if control_flow.starts_with("lane-local wave64") {
        match lane_local {
            Some(serde_json::Value::String(s)) if s == "assumed" => Flavor::LaneAssumed,
            _ => Flavor::LaneProven,
        }
    } else {
        Flavor::Plain
    }
}

impl Census {
    /// Adds one index.json's text; `prefix`: the subfolder ("" for the top one).
    pub fn add_text(&mut self, prefix: &str, text: &str) -> Result<(), String> {
        let m: HashMap<String, Entry> = serde_json::from_str(text).map_err(|e| e.to_string())?;
        for (k, e) in m {
            self.programs += 1;
            if e.abi_features.iter().any(|f| f == "va_page_map_header") {
                self.page_test += 1;
            }
            let f = flavor(&e.control_flow, e.wave64_lane_local.as_ref(), e.wave64_form.as_deref());
            let kinds = match e.stage.as_str() {
                "ms" => &mut self.mesh,
                "cs" => &mut self.compute,
                _ => continue,
            };
            kinds.add(f);
            kinds.by_form |= e.wave64_form.is_some();
            let name = if prefix.is_empty() { k } else { format!("{prefix}/{k}") };
            self.by_name.insert(name, f);
        }
        Ok(())
    }

    /// The flavour of a pipeline the runtime names (`a + b`, parts may carry a `~N` variant): the flavour of its
    /// mesh or compute program, `None` when none is known.
    pub fn pipeline(&self, name: &str) -> Option<Flavor> {
        name.split(" + ").find_map(|p| {
            let p = p.trim();
            let p = p.split('~').next().unwrap_or(p);
            self.by_name.get(p).copied()
        })
    }
}

/// The index files of `spirv` with their write times (missing ones left out).
fn stamps(spirv: &Path) -> Vec<(PathBuf, SystemTime)> {
    std::iter::once(spirv.join("index.json"))
        .chain(SUBFOLDERS.iter().map(|d| spirv.join(d).join("index.json")))
        .filter_map(|p| std::fs::metadata(&p).and_then(|m| m.modified()).ok().map(|t| (p, t)))
        .collect()
}

/// Reads the census of `spirv`.
pub fn read(spirv: &Path) -> Census {
    let t0 = Instant::now();
    let mut c = Census { files: stamps(spirv), ..Census::default() };
    for (p, _) in c.files.clone() {
        let prefix = p.parent().filter(|d| d != &spirv).and_then(|d| d.file_name()).map_or(String::new(), |n| n.to_string_lossy().into_owned());
        match std::fs::read_to_string(&p) {
            Ok(t) => {
                if let Err(e) = c.add_text(&prefix, &t) {
                    c.errors.push(format!("{}: {e}", p.display()));
                }
            }
            Err(e) => c.errors.push(format!("{}: {e}", p.display())),
        }
    }
    c.read_ms = t0.elapsed().as_secs_f64() * 1000.0;
    c
}

/// The shared result of the census thread.
pub type Shared = Arc<Mutex<Option<Arc<Census>>>>;

/// Starts the census thread: it reads `spirv`'s index files, then every 30 s checks their write times and reads
/// them again when one changed.
pub fn start(spirv: PathBuf) -> Shared {
    let shared: Shared = Arc::new(Mutex::new(None));
    let out = shared.clone();
    let _ = std::thread::Builder::new().name("census".into()).spawn(move || {
        let mut seen: Vec<(PathBuf, SystemTime)> = Vec::new();
        loop {
            let now = stamps(&spirv);
            if now != seen {
                let c = read(&spirv);
                seen = c.files.clone();
                if let Ok(mut g) = out.lock() {
                    *g = Some(Arc::new(c));
                }
            }
            std::thread::sleep(Duration::from_secs(30));
        }
    });
    shared
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_and_names() {
        let top = r#"{
 "_MS_VS_TransformD_c5fd36bb_Wrapped": {"abi_features": ["va_page_map_header"], "control_flow": "emulated wave64 rounds", "stage": "ms"},
 "!FSGrad_506f2136_Wrapped": {"abi_features": ["va_page_map_header"], "control_flow": "structured", "stage": "ps"}
}"#;
        let gfx = r#"{
 "lib_ms_11826": {"abi_features": [], "control_flow": "lane-local wave64 structured", "stage": "ms", "wave64_lane_local": "assumed"},
 "lib_ms_11116": {"abi_features": ["va_page_map_header"], "control_flow": "lane-local wave64 straight line", "stage": "ms", "wave64_lane_local": true},
 "lib_cs_01726": {"control_flow": "straight line", "stage": "cs"}
}"#;
        let mut c = Census::default();
        c.add_text("", top).unwrap();
        c.add_text("libgfx", gfx).unwrap();
        assert_eq!((c.programs, c.page_test), (5, 3));
        assert_eq!(c.mesh, Kinds { total: 3, emulated: 1, lane_proven: 1, lane_assumed: 1, plain: 0, ..Kinds::default() });
        assert_eq!(c.compute, Kinds { total: 1, emulated: 0, lane_proven: 0, lane_assumed: 0, plain: 1, ..Kinds::default() });
        assert_eq!(c.pipeline("_MS_VS_TransformD_c5fd36bb_Wrapped~23 + %PS_DeferredTextured_c5fd36bb_Wrapped~1"), Some(Flavor::Emulated));
        assert_eq!(c.pipeline("libgfx/lib_ms_11826 + libgfx/lib_ps_11825"), Some(Flavor::LaneAssumed));
        assert_eq!(c.pipeline("libgfx/lib_ms_11116 + libgfx/lib_ps_11115"), Some(Flavor::LaneProven));
        assert_eq!(c.pipeline("copy buffer to image"), None);
        assert!(c.add_text("", "not json").is_err());
    }

    /// Newer indexes carry `wave64_form`: it decides, and lane-local modules are no longer "emulated".
    #[test]
    fn counts_by_wave64_form() {
        let t = r#"{
 "a_ms": {"control_flow": "emulated wave64 rounds", "stage": "ms", "wave64_form": "rounds"},
 "b_ms": {"control_flow": "structured", "stage": "ms", "wave64_form": "lane_local", "wave64_lane_local": true},
 "c_ms": {"control_flow": "structured", "stage": "ms", "wave64_form": "lane_local", "wave64_lane_local": "assumed"},
 "d_cs": {"control_flow": "structured", "stage": "cs", "wave64_form": "paired"},
 "e_cs": {"control_flow": "structured", "stage": "cs", "wave64_form": "native"},
 "f_cs": {"control_flow": "emulated wave64 rounds", "stage": "cs", "wave64_form": "none"}
}"#;
        let mut c = Census::default();
        c.add_text("", t).unwrap();
        assert_eq!(c.mesh, Kinds { total: 3, emulated: 1, lane_proven: 1, lane_assumed: 1, by_form: true, ..Kinds::default() });
        assert_eq!(c.compute, Kinds { total: 3, paired: 1, native: 1, plain: 1, by_form: true, ..Kinds::default() });
        assert_eq!(c.pipeline("d_cs"), Some(Flavor::Paired));
        assert_eq!(c.pipeline("e_cs~2"), Some(Flavor::Native));
    }

    /// The installed tree, when it exists (reads about 140 MB of JSON once).
    #[test]
    fn installed_tree() {
        let spirv = crate::env::census_spirv();
        if !spirv.join("index.json").exists() {
            return;
        }
        let c = read(&spirv);
        assert!(c.errors.is_empty(), "{:?}", c.errors);
        assert!(c.programs > 1000 && c.mesh.total > 100 && c.compute.total > 100);
        println!("census: {} programs, {} with the page test, mesh {:?}, compute {:?}, {:.0} ms", c.programs, c.page_test, c.mesh, c.compute, c.read_ms);
    }
}
