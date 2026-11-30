//! What the translator reads besides the listing: ports of the input readers of `tools/rdna2spirv.py`.
//!
//! A listing `<root>/disasm/<name>.s` has its sources next to its folder: the DXBC container `<root>/<name>.dxbc`
//! (signatures, PSV0), the FSSM blob `<root>/fssm/<name>.fssm` for the game's shaders, or the FSPX program
//! `<root>/fspx/<name>.code` with its `<name>.json` dispatch state, and the carve index `<root>/index.json`
//! naming each program's stage.

use crate::gen::Unsupported;
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The carve folders a staged program without `<name>.dxbc` takes its source container from ([`set_carve_folders`]).
static CARVE_FOLDERS: OnceLock<Vec<PathBuf>> = OnceLock::new();
/// `HASH` digest -> (shader name, container path) over [`CARVE_FOLDERS`], built on first use.
type CarveMap = HashMap<[u8; 16], Vec<(String, PathBuf)>>;
static CARVE_MAP: OnceLock<CarveMap> = OnceLock::new();

/// Sets the carve folders once per process (`tools/stage_shader_dump.py --carve`): a carve output with
/// `index.json` (`<work>/shaders/dxbc`) or a folder of loose `*.dxbc` (`<work>/exe_embedded/dxbc`). A staged
/// pipeline-library program whose root has no `<name>.dxbc` then reads the carve container whose `HASH` digest is
/// one of its stage digests (`fspx/<name>.json` `digest`), as the staging copied it. Returns false when already set.
pub fn set_carve_folders(folders: Vec<PathBuf>) -> bool {
    CARVE_FOLDERS.set(folders).is_ok()
}

/// The `HASH` part's 16-byte digest of a DXBC container (`shader_carve.parts` checks), if it has one.
pub fn container_hash(c: &[u8]) -> Option<[u8; 16]> {
    let count = u32_at(c, 28)? as usize;
    let table_end = 32 + 4 * count;
    if c.len() < 32 || table_end > c.len() {
        return None;
    }
    let mut hash = None;
    for k in 0..count {
        let off = u32_at(c, 32 + 4 * k)? as usize;
        if !(table_end <= off && off + 8 <= c.len()) {
            return None;
        }
        let size = u32_at(c, off + 4)? as usize;
        if off + 8 + size > c.len() {
            return None;
        }
        if &c[off..off + 4] == b"HASH" {
            // Python's dict keeps the last part of a tag.
            hash = (size >= 20).then(|| c[off + 12..off + 28].try_into().expect("16 bytes"));
        }
    }
    hash
}

fn carve_map() -> Option<&'static CarveMap> {
    let folders = CARVE_FOLDERS.get().filter(|f| !f.is_empty())?;
    Some(CARVE_MAP.get_or_init(|| build_carve_map(folders)))
}

/// `shader_library.carve_digests` (a folder with `index.json`) or `stage_shader_dump.loose_digests` (sorted loose
/// `*.dxbc`) over each folder, in order.
fn build_carve_map(folders: &[PathBuf]) -> CarveMap {
    let mut out = CarveMap::new();
    let mut add = |name: String, path: PathBuf| {
        if let Some(h) = std::fs::read(&path)
            .ok()
            .as_deref()
            .and_then(container_hash)
        {
            out.entry(h).or_default().push((name, path));
        }
    };
    for folder in folders {
        let index = folder.join("index.json");
        if index.is_file() {
            let entries: Vec<Value> = std::fs::read_to_string(&index)
                .ok()
                .and_then(|t| serde_json::from_str(&t).ok())
                .unwrap_or_default();
            for e in entries {
                if let (Some(n), Some(f)) = (
                    e.get("name").and_then(Value::as_str),
                    e.get("file").and_then(Value::as_str),
                ) {
                    add(n.to_string(), folder.join(f));
                }
            }
        } else {
            let mut names: Vec<String> = std::fs::read_dir(folder)
                .into_iter()
                .flatten()
                .flatten()
                .map(|d| d.file_name().to_string_lossy().into_owned())
                .filter(|n| n.ends_with(".dxbc"))
                .collect();
            names.sort();
            for n in names {
                let p = folder.join(&n);
                if p.is_file() {
                    add(n[..n.len() - 5].to_string(), p);
                }
            }
        }
    }
    out
}

/// The carve container for an fspx metadata object: the first (name, path) among the matches of its `digest` list.
fn pick_carved(map: &CarveMap, meta: &Value) -> Option<PathBuf> {
    let mut found: BTreeSet<&(String, PathBuf)> = BTreeSet::new();
    for d in meta.get("digest")?.as_array()? {
        if let Some(v) = d.as_str().and_then(hex16).and_then(|k| map.get(&k)) {
            found.extend(v.iter());
        }
    }
    found.into_iter().next().map(|(_, p)| p.clone())
}

fn hex16(s: &str) -> Option<[u8; 16]> {
    if s.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(out)
}

/// Byte offset of the FSSM wave-size flags word (`fssm_header.WAVE_FLAGS_OFFSET`).
pub const FSSM_WAVE_FLAGS_OFFSET: usize = 0xD4;
/// Byte offset of the FSSM pixel-input table.
const FSSM_TABLE_OFFSET: usize = 0x138;
/// Read method bit: `v_interp_mov_f32` (flat).
pub const READ_MOV: u8 = 0x01;
/// Read method bit: `v_interp_p1/p2` and the f16 forms.
pub const READ_INTERP: u8 = 0x02;

fn u32_at(d: &[u8], off: usize) -> Option<u32> {
    d.get(off..off + 4)
        .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
}

/// The sources of one listing.
#[derive(Clone, Debug)]
pub struct Sources {
    /// The folder above the listing's folder.
    pub root: PathBuf,
    /// Program name (the listing's stem).
    pub name: String,
}

impl Sources {
    /// The sources of the listing at `path` (`<root>/<dir>/<name>.s`).
    pub fn of_listing(path: &Path) -> Self {
        let real = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let root = real
            .parent()
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .unwrap_or_default();
        let name = real
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        Self { root, name }
    }

    /// `fssm/<name>.fssm`.
    pub fn fssm_path(&self) -> PathBuf {
        self.root.join("fssm").join(format!("{}.fssm", self.name))
    }

    /// `fspx/<name>.code`.
    pub fn fspx_code_path(&self) -> PathBuf {
        self.root.join("fspx").join(format!("{}.code", self.name))
    }

    /// `fspx/<name>.json`.
    pub fn fspx_meta_path(&self) -> PathBuf {
        self.root.join("fspx").join(format!("{}.json", self.name))
    }

    /// The DXBC container (`shader_container`): `<root>/<name>.dxbc`, or, for a staged pipeline-library program
    /// without one, its source container from the carve folders ([`set_carve_folders`]).
    pub fn container(&self) -> Result<Vec<u8>, Unsupported> {
        self.container_path()
            .and_then(|p| std::fs::read(p).ok())
            .ok_or_else(|| Unsupported("no shader container (signatures, PSV0)".into()))
    }

    /// The file [`Sources::container`] reads, if any.
    pub fn container_path(&self) -> Option<PathBuf> {
        let own = self.root.join(format!("{}.dxbc", self.name));
        if own.is_file() {
            return Some(own);
        }
        self.carved_container()
    }

    /// The source container of a staged program by its `fspx/<name>.json` stage digests, as
    /// `tools/stage_shader_dump.py --carve` chose it: of all carve containers whose `HASH` digest is one of the
    /// program's digests, the first by (shader name, path). Only for the stages that cannot be translated without a
    /// container (PS, MS, GS: signatures, PSV0): a VS or CS without `<name>.dxbc` keeps translating without one, as
    /// the reference build did (its entries have no input_signature). `None` without carve folders, metadata or a
    /// match.
    pub fn carved_container(&self) -> Option<PathBuf> {
        let meta = self.fspx_meta()?;
        if !matches!(
            meta.get("stage").and_then(Value::as_str),
            Some("ps" | "ms" | "gs")
        ) {
            return None;
        }
        pick_carved(carve_map()?, &meta)
    }

    /// The bytes the listing was disassembled from (`native_blob`): the FSSM blob, or the FSPX program when there
    /// is no FSSM for this name.
    pub fn native_blob(&self) -> std::io::Result<Vec<u8>> {
        let fssm = self.fssm_path();
        let code = self.fspx_code_path();
        std::fs::read(if fssm.is_file() || !code.is_file() {
            fssm
        } else {
            code
        })
    }

    /// Whether either native source exists.
    pub fn has_native(&self) -> bool {
        self.fssm_path().is_file() || self.fspx_code_path().is_file()
    }

    fn fspx_meta(&self) -> Option<Value> {
        let text = std::fs::read_to_string(self.fspx_meta_path()).ok()?;
        serde_json::from_str(&text).ok()
    }

    /// `(COMPUTE_PGM_RSRC2, group x, y, z)` (`cs_dispatch_state`): FSSM header words 0x138..0x144, or an FSPX
    /// program's kind-0 entry.
    pub fn cs_dispatch_state(&self) -> Result<[u32; 4], Unsupported> {
        let fssm = self.fssm_path();
        if fssm.is_file() || !self.fspx_meta_path().is_file() {
            let hdr = std::fs::read(&fssm)
                .map_err(|e| Unsupported(format!("{}: {e}", fssm.display())))?;
            let w = |k: usize| u32_at(&hdr, 0x138 + 4 * k);
            return match (w(0), w(1), w(2), w(3)) {
                (Some(a), Some(b), Some(c), Some(d)) => Ok([a, b, c, d]),
                _ => Err(Unsupported("FSSM header too short".into())),
            };
        }
        let m = self
            .fspx_meta()
            .ok_or_else(|| Unsupported("unreadable fspx metadata".into()))?;
        let num = |v: &Value| v.as_u64().map(|x| x as u32);
        let rsrc2 = m.get("rsrc2").and_then(num);
        let threads: Option<Vec<u32>> = m
            .get("threads")
            .and_then(Value::as_array)
            .and_then(|a| a.iter().map(num).collect());
        match (rsrc2, threads.as_deref()) {
            (Some(r), Some(&[x, y, z])) => Ok([r, x, y, z]),
            _ => Err(Unsupported("fspx metadata without dispatch state".into())),
        }
    }

    /// 32 or 64 from an FSPX program's dispatch state (`fspx_wave_size`); `None` when the program has an FSSM
    /// blob, no `fspx/<name>.json`, or no boolean `wave32` field.
    pub fn fspx_wave_size(&self) -> Option<u32> {
        if self.fssm_path().is_file() || !self.fspx_meta_path().is_file() {
            return None;
        }
        match self.fspx_meta()?.get("wave32")? {
            Value::Bool(true) => Some(32),
            Value::Bool(false) => Some(64),
            _ => None,
        }
    }

    /// The wave size from the FSSM header flags (`fssm_header.wave_size`), when there is an FSSM blob.
    pub fn fssm_wave_size(&self) -> Option<u32> {
        let blob = std::fs::read(self.fssm_path()).ok()?;
        if blob.len() < FSSM_WAVE_FLAGS_OFFSET + 4 || &blob[..4] != b"FSSM" {
            return None;
        }
        Some(if u32_at(&blob, FSSM_WAVE_FLAGS_OFFSET)? & 0x20 != 0 {
            32
        } else {
            64
        })
    }

    /// The FSSM pixel-input table's flags bytes, or `None` without an FSSM blob.
    pub fn fssm_pixel_flags(&self) -> Option<Vec<u8>> {
        let blob = std::fs::read(self.fssm_path()).ok()?;
        Some(pixel_input_flags(&blob))
    }
}

/// The flags byte of each FSSM pixel-input record, in table order (`fssm_header.pixel_inputs`).
pub fn pixel_input_flags(blob: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut off = FSSM_TABLE_OFFSET;
    while off + 8 <= blob.len() && blob[off] == 6 {
        out.push(blob[off + 7]);
        off += 8;
    }
    out
}

/// `(count, fp16 mask)` of the pixel-input table (`fssm_header.interpolants`).
pub fn interpolants(flags: &[u8]) -> (usize, u64) {
    let mask = flags
        .iter()
        .enumerate()
        .filter(|(_, f)| *f & 0x10 != 0)
        .fold(0u64, |m, (i, _)| m | (1 << i));
    (flags.len(), mask)
}

/// The read method (flags bits 0-1) of each pixel input (`fssm_header.read_methods`).
pub fn read_methods(flags: &[u8]) -> Vec<u8> {
    flags.iter().map(|f| f & 3).collect()
}

/// One 32-byte element of an ISG1/OSG1 signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SigElement {
    /// Semantic index.
    pub semantic_index: u32,
    /// System value (D3D_NAME).
    pub system_value: u32,
    /// Component type (1 uint, 2 sint, 3 float).
    pub component_type: u32,
    /// Register.
    pub register: u32,
    /// Declared mask.
    pub mask: u8,
    /// Read/write mask.
    pub rw_mask: u8,
}

/// The elements of the container's `tag` signature part (`ISG1` or `OSG1`); empty when there is none.
pub fn signature(container: &[u8], tag: &[u8; 4]) -> Vec<SigElement> {
    let parse = || -> Option<Vec<SigElement>> {
        let parts = u32_at(container, 28)? as usize;
        for k in 0..parts {
            let off = u32_at(container, 32 + 4 * k)? as usize;
            if container.get(off..off + 4)? != tag {
                continue;
            }
            let size = u32_at(container, off + 4)? as usize;
            let p = container.get(off + 8..(off + 8 + size).min(container.len()))?;
            let cnt = u32_at(p, 0)? as usize;
            let eo = u32_at(p, 4)? as usize;
            let mut out = Vec::with_capacity(cnt);
            for i in 0..cnt {
                let e = p.get(eo + 32 * i..eo + 32 * i + 32)?;
                out.push(SigElement {
                    semantic_index: u32_at(e, 8)?,
                    system_value: u32_at(e, 12)?,
                    component_type: u32_at(e, 16)?,
                    register: u32_at(e, 20)?,
                    mask: e[24],
                    rw_mask: e[25],
                });
            }
            return Some(out);
        }
        Some(Vec::new())
    };
    parse().unwrap_or_default()
}

/// ISG1 as `(register, mask, system value, component type)` (`input_signature`).
pub fn input_signature(container: &[u8]) -> Vec<(u32, u8, u32, u32)> {
    signature(container, b"ISG1")
        .iter()
        .map(|e| (e.register, e.mask, e.system_value, e.component_type))
        .collect()
}

/// ISG1 as `(system value, declared mask, read/write mask)` (`input_signature_full`).
pub fn input_signature_full(container: &[u8]) -> Vec<(u32, u8, u8)> {
    signature(container, b"ISG1")
        .iter()
        .map(|e| (e.system_value, e.mask, e.rw_mask))
        .collect()
}

/// OSG1 as `(register, system value)`, one per register (first element wins), sorted (`output_signature`).
pub fn output_signature(container: &[u8]) -> Vec<(u32, u32)> {
    let mut seen: Vec<(u32, u32)> = Vec::new();
    for e in signature(container, b"OSG1") {
        if !seen.iter().any(|(r, _)| *r == e.register) {
            seen.push((e.register, e.system_value));
        }
    }
    seen.sort_unstable();
    seen
}

/// OSG1 as `(register, semantic index, system value, mask, rw mask)` (`output_signature_full`); empty without a
/// container.
pub fn output_signature_full(container: Option<&[u8]>) -> Vec<(u32, u32, u32, u8, u8)> {
    container.map_or_else(Vec::new, |c| {
        signature(c, b"OSG1")
            .iter()
            .map(|e| {
                (
                    e.register,
                    e.semantic_index,
                    e.system_value,
                    e.mask,
                    e.rw_mask,
                )
            })
            .collect()
    })
}

/// One `(register, component type)` per declared input register, in first-seen order (`vertex_input_locations`).
pub fn vertex_input_locations(sig: &[(u32, u8, u32, u32)]) -> Result<Vec<(u32, u32)>, Unsupported> {
    let mut seen: Vec<(u32, u32)> = Vec::new();
    for &(reg, _, _, ctype) in sig {
        match seen.iter().find(|(r, _)| *r == reg) {
            Some(&(_, t)) if t != ctype => {
                return Err(Unsupported(
                    "vertex input register with mixed component types".into(),
                ))
            }
            Some(_) => {}
            None => seen.push((reg, ctype)),
        }
    }
    Ok(seen)
}

/// The stages of a root's carve index (`index.json`: `file` -> `stage`).
#[derive(Clone, Debug, Default)]
pub struct Stages(HashMap<String, String>);

impl Stages {
    /// Reads `<root>/index.json` (no index: no entries).
    pub fn load(root: &Path) -> Self {
        let mut map = HashMap::new();
        if let Ok(text) = std::fs::read_to_string(root.join("index.json")) {
            if let Ok(Value::Array(entries)) = serde_json::from_str::<Value>(&text) {
                for e in entries {
                    if let (Some(f), Some(s)) = (
                        e.get("file").and_then(Value::as_str),
                        e.get("stage").and_then(Value::as_str),
                    ) {
                        let stem = &f[..f.len().saturating_sub(5)];
                        map.insert(stem.to_string(), s.to_string());
                    }
                }
            }
        }
        Self(map)
    }

    /// The program's stage (`stage_of`): from the index, else the name's two-letter prefix, else `?`.
    pub fn stage_of(&self, name: &str) -> String {
        if let Some(s) = self.0.get(name).filter(|s| !s.is_empty()) {
            return s.clone();
        }
        if name.as_bytes().get(2) == Some(&b'_') {
            name.chars().take(2).collect::<String>().to_lowercase()
        } else {
            "?".into()
        }
    }
}

/// PSV0 runtime info of a mesh shader (`mesh_psv`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshPsv {
    /// MaxOutputVertices.
    pub maxv: u32,
    /// MaxOutputPrimitives.
    pub maxp: u32,
    /// Output topology.
    pub topology: u8,
    /// NumThreads product.
    pub threads: u32,
    /// NumThreads.
    pub size: [u32; 3],
    /// GroupSharedBytesUsed.
    pub shared: u32,
}

/// The mesh PSV0 of a container, or `None` (no PSV0, too short, not a mesh shader).
pub fn mesh_psv(container: &[u8]) -> Option<MeshPsv> {
    let parts = u32_at(container, 28)? as usize;
    for k in 0..parts {
        let off = u32_at(container, 32 + 4 * k)? as usize;
        if container.get(off..off + 4)? != b"PSV0" {
            continue;
        }
        let p = container.get(off + 8..)?;
        let size = u32_at(p, 0)? as usize;
        let r = p.get(4..4 + size)?;
        if size < 48 || r[24] != 13 {
            return None;
        }
        let h = |o: usize| u16::from_le_bytes([r[o], r[o + 1]]) as u32;
        let size3 = [u32_at(r, 36)?, u32_at(r, 40)?, u32_at(r, 44)?];
        return Some(MeshPsv {
            maxv: h(12),
            maxp: h(14),
            topology: r[27],
            threads: size3[0].wrapping_mul(size3[1]).wrapping_mul(size3[2]),
            size: size3,
            shared: u32_at(r, 0)?,
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A container with one signature part of the given elements: (sem idx, sysv, ctype, reg, mask, rw).
    fn container(tag: &[u8; 4], elems: &[(u32, u32, u32, u32, u8, u8)]) -> Vec<u8> {
        let mut part = Vec::new();
        part.extend((elems.len() as u32).to_le_bytes());
        part.extend(8u32.to_le_bytes());
        for &(sem, sv, ct, reg, mask, rw) in elems {
            for w in [0, 0, sem, sv, ct, reg] {
                part.extend(w.to_le_bytes());
            }
            part.extend([mask, rw, 0, 0, 0, 0, 0, 0]);
        }
        let mut d = vec![0u8; 36];
        d[..4].copy_from_slice(b"DXBC");
        d[28..32].copy_from_slice(&1u32.to_le_bytes());
        d[32..36].copy_from_slice(&36u32.to_le_bytes());
        d.extend(tag);
        d.extend((part.len() as u32).to_le_bytes());
        d.extend(part);
        d
    }

    #[test]
    fn signatures() {
        let c = container(
            b"ISG1",
            &[
                (0, 0, 3, 0, 0xf, 0x7),
                (1, 0, 3, 1, 0x3, 0x3),
                (2, 0, 3, 1, 0xc, 0xc),
            ],
        );
        assert_eq!(
            input_signature(&c),
            [(0, 0xf, 0, 3), (1, 3, 0, 3), (1, 0xc, 0, 3)]
        );
        assert_eq!(input_signature_full(&c)[0], (0, 0xf, 0x7));
        assert_eq!(
            vertex_input_locations(&input_signature(&c)).unwrap(),
            [(0, 3), (1, 3)]
        );
        assert!(output_signature(&c).is_empty());
        let mixed = [(1, 3, 0, 1), (1, 0xc, 0, 2)];
        assert!(vertex_input_locations(&mixed).is_err());
        let o = container(
            b"OSG1",
            &[
                (0, 1, 3, 2, 0xf, 0),
                (0, 64, 3, 0, 0xf, 0),
                (1, 64, 3, 2, 1, 0),
            ],
        );
        assert_eq!(output_signature(&o), [(0, 64), (2, 1)]);
        assert_eq!(output_signature_full(Some(&o))[1], (0, 0, 64, 0xf, 0));
    }

    /// A container with one HASH part (flags 0, then the digest).
    fn hashed(digest: [u8; 16]) -> Vec<u8> {
        let mut d = vec![0u8; 36];
        d[..4].copy_from_slice(b"DXBC");
        d[28..32].copy_from_slice(&1u32.to_le_bytes());
        d[32..36].copy_from_slice(&36u32.to_le_bytes());
        d.extend(b"HASH");
        d.extend(20u32.to_le_bytes());
        d.extend([0u8; 4]);
        d.extend(digest);
        d
    }

    #[test]
    fn carve_by_digest() {
        let dir = std::env::temp_dir().join(format!("rdna2_carve_test_{}", std::process::id()));
        let (idx, loose) = (dir.join("idx"), dir.join("loose"));
        std::fs::create_dir_all(&idx).unwrap();
        std::fs::create_dir_all(&loose).unwrap();
        let (a, b) = ([0x11u8; 16], [0x22u8; 16]);
        assert_eq!(container_hash(&hashed(a)), Some(a));
        assert_eq!(container_hash(&hashed(a)[..50]), None);
        std::fs::write(idx.join("zz.dxbc"), hashed(a)).unwrap();
        std::fs::write(idx.join("yy.dxbc"), hashed(b)).unwrap();
        std::fs::write(
            idx.join("index.json"),
            r#"[{"name": "zz", "file": "zz.dxbc"}, {"name": "yy", "file": "yy.dxbc"}, {"name": "gone", "file": "gone.dxbc"}]"#,
        )
        .unwrap();
        std::fs::write(loose.join("container_00.dxbc"), hashed(a)).unwrap();
        let map = build_carve_map(&[idx.clone(), loose.clone()]);
        let meta = |d: &[&str]| serde_json::json!({ "digest": d });
        let hex = |h: [u8; 16]| h.iter().map(|x| format!("{x:02x}")).collect::<String>();
        // Two matches of digest a: the first by name (container_00 < zz), whatever the folder order.
        assert_eq!(
            pick_carved(&map, &meta(&[&hex(a)])),
            Some(loose.join("container_00.dxbc"))
        );
        assert_eq!(
            pick_carved(&map, &meta(&[&hex(b)])),
            Some(idx.join("yy.dxbc"))
        );
        assert_eq!(pick_carved(&map, &meta(&[&hex([0x33; 16])])), None);
        assert_eq!(pick_carved(&map, &serde_json::json!({})), None);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn stage_names() {
        let s = Stages::default();
        assert_eq!(s.stage_of("lib_ps_00001"), "?");
        assert_eq!(s.stage_of("PS_foo"), "ps");
    }

    #[test]
    fn pixel_table() {
        let mut blob = vec![0u8; 0x138];
        blob.extend([6, 0, 0, 0, 0, 0, 0, 0x12, 6, 0, 0, 0, 0, 0, 0, 0x01, 7]);
        let f = pixel_input_flags(&blob);
        assert_eq!(interpolants(&f), (2, 1));
        assert_eq!(read_methods(&f), [READ_INTERP, READ_MOV]);
    }
}
