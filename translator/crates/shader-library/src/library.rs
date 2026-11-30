//! The pipeline library's layout (docs/shader_library.md §2), as `tools/shader_library.py` reads it.
//!
//! ```text
//! 0x00  'PS' 00 09, a name ("0x65F41EDD") and a version string ("930.048.020")
//! 0x48  u64 hash
//! 0x50  u32 graphics pipelines G, u32 compute pipelines C, u32 blobs B, u32 programs P
//! 0x60  u32 blob section size, u32 code section size
//! 0x80  G x 0x70  graphics:  u64 hash, u32 state blob, u32 input-layout blob, 40 bytes, 7 x (u32 program, u32 blob)
//!       C x 24    compute:   u64 hash, u32 state blob, u32 blob, u32 program, u32 blob
//!       B x 8     (offset, size) into the blob section
//!       P x 8     (offset, size) into the code section, 256-byte aligned
//!       blob section, then code section; the file ends exactly there
//! ```

use crate::LibraryError;
use std::collections::{BTreeMap, BTreeSet};

/// The library's magic.
pub const MAGIC: &[u8; 4] = b"PS\x00\x09";
const HEADER: usize = 0x80;
const GFX_SIZE: usize = 0x70;
const CS_SIZE: usize = 24;
const NONE: u32 = 0xFFFF_FFFF;

/// The stage of each graphics record slot (slot 6 is used by two records and not identified).
pub fn slot_stage(slot: usize) -> String {
    match slot {
        0 => "ps".into(),
        1 => "vs".into(),
        2 => "ms".into(),
        n => format!("slot{n}"),
    }
}

/// The library header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    /// Name, NUL-padded in the file.
    pub name: String,
    /// Version string.
    pub version: String,
    /// The 64-bit hash, as 16 hex digits.
    pub hash: String,
    /// Graphics pipeline records.
    pub graphics: usize,
    /// Compute pipeline records.
    pub compute: usize,
    /// Blob table entries.
    pub blobs: usize,
    /// Program table entries.
    pub programs: usize,
    /// Blob section size.
    pub blob_bytes: usize,
    /// Code section size.
    pub code_bytes: usize,
}

/// Section offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Graphics records.
    pub graphics: usize,
    /// Compute records.
    pub compute: usize,
    /// Blob table.
    pub blob_table: usize,
    /// Program table.
    pub program_table: usize,
    /// Blob section.
    pub blob_data: usize,
    /// Code section.
    pub code: usize,
    /// The size the file must have.
    pub end: usize,
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from(u32_at(b, o)) | (u64::from(u32_at(b, o + 4)) << 32)
}

fn c_string(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    b[..end].iter().map(|&c| c as char).collect()
}

impl Header {
    /// Reads the header.
    pub fn read(b: &[u8]) -> Result<Self, LibraryError> {
        if b.len() < HEADER || &b[..4] != MAGIC {
            return Err(LibraryError::new(
                "not a pipeline library (no 'PS' 00 09 header)",
            ));
        }
        let n = |i: usize| u32_at(b, 0x50 + 4 * i) as usize;
        Ok(Self {
            name: c_string(&b[4..0x24]),
            version: c_string(&b[0x24..0x48]),
            hash: format!("{:016x}", u64_at(b, 0x48)),
            graphics: n(0),
            compute: n(1),
            blobs: n(2),
            programs: n(3),
            blob_bytes: n(4),
            code_bytes: n(5),
        })
    }

    /// The section offsets this header implies.
    pub fn layout(&self) -> Layout {
        let graphics = HEADER;
        let compute = graphics + self.graphics * GFX_SIZE;
        let blob_table = compute + self.compute * CS_SIZE;
        let program_table = blob_table + self.blobs * 8;
        let blob_data = program_table + self.programs * 8;
        let code = blob_data + self.blob_bytes;
        Layout {
            graphics,
            compute,
            blob_table,
            program_table,
            blob_data,
            code,
            end: code + self.code_bytes,
        }
    }
}

/// One stage of a graphics pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageRef {
    /// Program index.
    pub program: usize,
    /// Stage (resource-layout) blob index.
    pub blob: Option<usize>,
}

/// A graphics pipeline record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Graphics {
    /// Hash (16 hex digits).
    pub hash: String,
    /// State blob.
    pub state: Option<usize>,
    /// Input-layout blob.
    pub input_layout: Option<usize>,
    /// Stages by name.
    pub stages: BTreeMap<String, StageRef>,
}

/// A compute pipeline record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Compute {
    /// Hash (16 hex digits).
    pub hash: String,
    /// Dispatch-state blob (an FSPX kind-0 entry).
    pub state: Option<usize>,
    /// The kind-1 blob.
    pub blob: Option<usize>,
    /// Program index.
    pub program: Option<usize>,
    /// Resource-layout blob.
    pub layout: Option<usize>,
}

/// A parsed library over its bytes.
pub struct Library<'a> {
    bytes: &'a [u8],
    /// The header.
    pub header: Header,
    /// Section offsets.
    pub layout: Layout,
    /// Blob table: (offset, size) in the blob section.
    pub blobs: Vec<(usize, usize)>,
    /// Program table: (offset, size) in the code section.
    pub programs: Vec<(usize, usize)>,
    /// Graphics pipelines.
    pub graphics: Vec<Graphics>,
    /// Compute pipelines.
    pub compute: Vec<Compute>,
    /// The stages each program is used as.
    pub stage: BTreeMap<usize, BTreeSet<String>>,
    /// The 16-byte source digests each program's resource-layout blobs end with.
    pub digest: BTreeMap<usize, BTreeSet<[u8; 16]>>,
}

impl<'a> Library<'a> {
    /// Parses a reassembled library. Fails unless every size and index is consistent.
    pub fn parse(b: &'a [u8]) -> Result<Self, LibraryError> {
        let header = Header::read(b)?;
        let layout = header.layout();
        if layout.end != b.len() {
            return Err(LibraryError::new(format!(
                "file is {} bytes, the header gives {}",
                b.len(),
                layout.end
            )));
        }
        let table = |off: usize, count: usize| -> Vec<(usize, usize)> {
            (0..count)
                .map(|i| {
                    (
                        u32_at(b, off + 8 * i) as usize,
                        u32_at(b, off + 8 * i + 4) as usize,
                    )
                })
                .collect()
        };
        let blobs = table(layout.blob_table, header.blobs);
        let programs = table(layout.program_table, header.programs);
        for (what, tab, size) in [
            ("blob", &blobs, header.blob_bytes),
            ("program", &programs, header.code_bytes),
        ] {
            if let Some(i) = tab.iter().position(|&(o, s)| o + s > size) {
                return Err(LibraryError::new(format!(
                    "{what} {i} ends past its section"
                )));
            }
        }
        let refer = |i: u32, limit: usize, what: &str| -> Result<Option<usize>, LibraryError> {
            match i {
                NONE => Ok(None),
                i if (i as usize) < limit => Ok(Some(i as usize)),
                i => Err(LibraryError::new(format!("{what} index {i} out of range"))),
            }
        };
        let mut lib = Library {
            bytes: b,
            header,
            layout,
            blobs,
            programs,
            graphics: Vec::new(),
            compute: Vec::new(),
            stage: BTreeMap::new(),
            digest: BTreeMap::new(),
        };
        let (np, nb) = (lib.header.programs, lib.header.blobs);
        let mut links = Vec::new();
        for i in 0..lib.header.graphics {
            let r = layout.graphics + i * GFX_SIZE;
            let mut rec = Graphics {
                hash: format!("{:016x}", u64_at(b, r)),
                state: refer(u32_at(b, r + 8), nb, "blob")?,
                input_layout: refer(u32_at(b, r + 12), nb, "blob")?,
                stages: BTreeMap::new(),
            };
            for slot in 0..7 {
                let p = refer(u32_at(b, r + 56 + 8 * slot), np, "program")?;
                let blob = refer(u32_at(b, r + 60 + 8 * slot), nb, "blob")?;
                let Some(p) = p else { continue };
                let st = slot_stage(slot);
                lib.stage.entry(p).or_default().insert(st.clone());
                rec.stages.insert(st, StageRef { program: p, blob });
                if let Some(blob) = blob {
                    links.push((p, blob));
                }
            }
            lib.graphics.push(rec);
        }
        for i in 0..lib.header.compute {
            let r = layout.compute + i * CS_SIZE;
            let rec = Compute {
                hash: format!("{:016x}", u64_at(b, r)),
                state: refer(u32_at(b, r + 8), nb, "blob")?,
                blob: refer(u32_at(b, r + 12), nb, "blob")?,
                program: refer(u32_at(b, r + 16), np, "program")?,
                layout: refer(u32_at(b, r + 20), nb, "blob")?,
            };
            if let Some(p) = rec.program {
                lib.stage.entry(p).or_default().insert("cs".into());
                if let Some(l) = rec.layout {
                    links.push((p, l));
                }
            }
            lib.compute.push(rec);
        }
        for (p, blob) in links {
            if let Some(d) = stage_digest(lib.blob(blob)) {
                lib.digest.entry(p).or_default().insert(d);
            }
        }
        Ok(lib)
    }

    /// Blob `i`'s bytes.
    pub fn blob(&self, i: usize) -> &'a [u8] {
        let (o, s) = self.blobs[i];
        let base = self.layout.blob_data;
        &self.bytes[base + o..base + o + s]
    }

    /// Program `i`'s bytes.
    pub fn program(&self, i: usize) -> &'a [u8] {
        let (o, s) = self.programs[i];
        let base = self.layout.code;
        &self.bytes[base + o..base + o + s]
    }

    /// `lib_<stages>_<index>`, the name `tools/shader_library.py` gives a program.
    pub fn program_name(&self, i: usize) -> String {
        format!("lib_{}_{i:05}", self.stage_name(i))
    }

    /// The program's stages joined with `+` (`unused` when no pipeline names it).
    pub fn stage_name(&self, i: usize) -> String {
        match self.stage.get(&i) {
            Some(s) if !s.is_empty() => s.iter().cloned().collect::<Vec<_>>().join("+"),
            _ => "unused".into(),
        }
    }
}

/// The 16-byte digest a stage's resource-layout blob ends with: a head of 16 (kind 2, graphics) or 24 (kind 3,
/// compute) bytes whose last word is tagged 0x40, 32-byte records tagged 0x41 or 0x42, then a word 0x43 and the
/// digest — the shape of an FSPX kind-7 entry, whose digest is its container's `HASH` part (docs/fspx.md).
pub fn stage_digest(y: &[u8]) -> Option<[u8; 16]> {
    let head = match y.first()? {
        2 => 16,
        3 => 24,
        _ => return None,
    };
    if y.len() < head || y[head - 4] != 0x40 {
        return None;
    }
    let mut o = head;
    while o + 4 <= y.len() {
        match u32_at(y, o) {
            0x41 | 0x42 => o += 32,
            0x43 if o + 20 <= y.len() => return y[o + 4..o + 20].try_into().ok(),
            _ => return None,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hand-built library: one graphics pipeline (PS program 0 with stage blob 0), one compute pipeline
    /// (program 1, state blob 1, layout blob 2).
    fn sample() -> Vec<u8> {
        let mut stage_blob = vec![2u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x40, 0, 0, 0];
        stage_blob.extend(0x43u32.to_le_bytes());
        stage_blob.extend([7u8; 16]);
        stage_blob.extend([0u8; 12]);
        let state = vec![0u8; 28];
        let mut cs_layout = vec![3u8; 1];
        cs_layout.extend([0u8; 19]);
        cs_layout.extend(0x40u32.to_le_bytes());
        cs_layout.extend(0x43u32.to_le_bytes());
        cs_layout.extend([9u8; 16]);
        let blobs = [stage_blob, state, cs_layout];
        let progs = [vec![0xAAu8; 256], vec![0xBBu8; 256]];
        let blob_bytes: usize = blobs.iter().map(Vec::len).sum();
        let mut b = Vec::new();
        b.extend(MAGIC);
        b.extend(b"0x65F41EDD".iter().chain([0u8; 22].iter()));
        b.extend(b"930.048.020".iter().chain([0u8; 25].iter()));
        b.extend(0x1122_3344_5566_7788u64.to_le_bytes());
        for n in [1u32, 1, 3, 2, blob_bytes as u32, 512] {
            b.extend(n.to_le_bytes());
        }
        b.resize(HEADER, 0);
        // graphics record
        b.extend(1u64.to_le_bytes());
        b.extend(NONE.to_le_bytes());
        b.extend(NONE.to_le_bytes());
        b.extend([0u8; 40]);
        for slot in 0..7u32 {
            let (p, blob) = if slot == 0 { (0, 0) } else { (NONE, NONE) };
            b.extend(p.to_le_bytes());
            b.extend(blob.to_le_bytes());
        }
        // compute record
        b.extend(2u64.to_le_bytes());
        for v in [1u32, NONE, 1, 2] {
            b.extend(v.to_le_bytes());
        }
        let mut off = 0;
        for blob in &blobs {
            b.extend((off as u32).to_le_bytes());
            b.extend((blob.len() as u32).to_le_bytes());
            off += blob.len();
        }
        for (i, p) in progs.iter().enumerate() {
            b.extend((256 * i as u32).to_le_bytes());
            b.extend((p.len() as u32).to_le_bytes());
        }
        for blob in &blobs {
            b.extend(blob);
        }
        for p in &progs {
            b.extend(p);
        }
        b
    }

    #[test]
    fn parses_header_tables_and_digests() {
        let b = sample();
        let lib = Library::parse(&b).unwrap();
        assert_eq!(lib.header.name, "0x65F41EDD");
        assert_eq!(lib.header.version, "930.048.020");
        assert_eq!(lib.header.hash, "1122334455667788");
        assert_eq!(lib.program_name(0), "lib_ps_00000");
        assert_eq!(lib.program_name(1), "lib_cs_00001");
        assert_eq!(lib.program(1)[0], 0xBB);
        assert_eq!(lib.digest[&0].iter().next(), Some(&[7u8; 16]));
        assert_eq!(lib.digest[&1].iter().next(), Some(&[9u8; 16]));
        assert_eq!(lib.compute[0].state, Some(1));
    }

    #[test]
    fn rejects_wrong_sizes() {
        let mut b = sample();
        b.push(0);
        assert!(Library::parse(&b).is_err());
        assert!(Header::read(b"XX\0\x09").is_err());
    }
}
