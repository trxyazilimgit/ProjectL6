//! Images through a runtime-filled descriptor hash table: ports of `Gen.desc_lookup`, `Gen.image_op` (image_load),
//! `Gen.image_read_typed` and `Gen.image_store`.
//!
//! A T# or S# is looked up by its dwords in a storage buffer (set 0, binding 2: a mask, then entries of 10 uints:
//! key[0..7], index, pad), probing 8 slots from an FNV-1a hash; a miss reads index 0, where the runtime puts a
//! fallback. The image format in T# word 1 picks the float, uint or sint view at run time.

use super::{File, Gen, Unsupported};
use crate::ir::{Kind, Operand, SlistItem};
use std::sync::LazyLock;

/// Slots probed per lookup (`Gen.PROBES`).
const PROBES: u32 = 8;

/// PL6 (Q3) RC_DESC_PROBE_EARLY=1: each probed slot compares word 0 before loading the other 7 (`desc_probe`).
pub fn probe_early() -> bool {
    pl6_env::var_os("RC_DESC_PROBE_EARLY").is_some_and(|v| v == "1")
}

/// The GFX10 image/buffer format names by code (Mesa's `gfx10-rsrc.json`, `tools/gfx10_formats.json`).
static GFX10_FORMATS: LazyLock<Vec<(u32, String)>> = LazyLock::new(|| {
    let map: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(include_str!("../../data/gfx10_formats.json")).expect("format table");
    map.into_iter()
        .filter_map(|(k, v)| Some((k.parse().ok()?, v.as_str()?.to_string())))
        .collect()
});

/// The (uint, sint) 512-bit format masks over the T# FORMAT field (`Gen.int_format_masks`).
pub fn int_format_masks() -> &'static ([u32; 16], [u32; 16]) {
    static MASKS: LazyLock<([u32; 16], [u32; 16])> = LazyLock::new(|| {
        let (mut u, mut s) = ([0u32; 16], [0u32; 16]);
        for (k, name) in GFX10_FORMATS.iter() {
            if name.ends_with("_UINT") {
                u[(k >> 5) as usize] |= 1 << (k & 31);
            } else if name.ends_with("_SINT") {
                s[(k >> 5) as usize] |= 1 << (k & 31);
            }
        }
        (u, s)
    });
    &MASKS
}

/// The (UNORM/SNORM, 32-bit-channel float) 512-bit format masks over the T# FORMAT field (`Gen.float_format_masks`).
pub fn float_format_masks() -> &'static ([u32; 16], [u32; 16]) {
    static MASKS: LazyLock<([u32; 16], [u32; 16])> = LazyLock::new(|| {
        let (mut n, mut f) = ([0u32; 16], [0u32; 16]);
        for (k, name) in GFX10_FORMATS.iter() {
            if name.ends_with("_UNORM") || name.ends_with("_SNORM") {
                n[(k >> 5) as usize] |= 1 << (k & 31);
            } else if let Some(mid) = name
                .strip_prefix("GFX10_FORMAT_")
                .and_then(|m| m.strip_suffix("_FLOAT"))
            {
                if mid.split('_').all(|p| p == "32") {
                    f[(k >> 5) as usize] |= 1 << (k & 31);
                }
            }
        }
        (n, f)
    });
    &MASKS
}

/// A storage-capable image dimension (`STORE_DIMS`): (index, SPIR-V dim, arrayed, coordinates).
pub fn store_dim(dim: &str) -> Option<(u32, &'static str, u32, usize)> {
    Some(match dim {
        "dim:SQ_RSRC_IMG_2D" => (0, "2D", 0, 2),
        "dim:SQ_RSRC_IMG_2D_ARRAY" => (1, "2D", 1, 3),
        "dim:SQ_RSRC_IMG_3D" => (2, "3D", 0, 3),
        "dim:SQ_RSRC_IMG_1D" => (3, "1D", 0, 1),
        _ => return None,
    })
}

/// The `STORE_DIMS` entry of index `di`.
pub fn store_dim_by_index(di: u32) -> (u32, &'static str, u32, usize) {
    [
        "dim:SQ_RSRC_IMG_2D",
        "dim:SQ_RSRC_IMG_2D_ARRAY",
        "dim:SQ_RSRC_IMG_3D",
        "dim:SQ_RSRC_IMG_1D",
    ]
    .iter()
    .find_map(|d| store_dim(d).filter(|s| s.0 == di))
    .expect("store dim index")
}

/// The sampled binding of each `STORE_DIMS` index (`SAMPLED_BINDINGS`).
pub fn sampled_binding(di: u32) -> u32 {
    [0, 3, 6, 5][di as usize]
}

/// A modifier's value (`dmask:0xf` -> 15) with Python's `int(x, 0)`.
pub(super) fn mod_value(mods: &[String], key: &str, default: &str) -> Result<u32, Unsupported> {
    let m = mods
        .iter()
        .find(|m| m.starts_with(key))
        .map_or(default, String::as_str);
    let v = m.split(':').nth(1).unwrap_or_default();
    super::parse_int(v)
        .map(|v| v as u32)
        .ok_or_else(|| Unsupported(format!("modifier {m}")))
}

impl Gen {
    /// The bindless index of 8 descriptor words (`desc_lookup`); the probe is one function in the module.
    pub fn desc_lookup(&mut self, words: &[String]) -> Result<String, Unsupported> {
        let r = self.desc_lookup_raw(words);
        Ok(self.desc_uniform(&r))
    }

    /// The call of the probe function on `words`, the invocation's own result (`desc_lookup` without the
    /// broadcast).
    pub(super) fn desc_lookup_raw(&mut self, words: &[String]) -> String {
        self.uses_tex = true;
        if self.desc_fn.is_none() {
            let params: Vec<String> = (0..8).map(|i| format!("%dl_w{i}")).collect();
            let mut result = String::new();
            let lines = self.with_body(|g| result = g.desc_probe(&params));
            let mut f = vec!["%desc_lookup_fn = OpFunction %uint None %fn_desc_lookup".to_string()];
            f.extend(
                params
                    .iter()
                    .map(|p| format!("{p} = OpFunctionParameter %uint")),
            );
            f.push("%dl_entry = OpLabel".into());
            f.extend(lines);
            f.push(format!("         OpReturnValue {result}"));
            f.push("OpFunctionEnd".into());
            self.desc_fn = Some(f);
        }
        let r = self.tmp();
        self.emit(format!(
            "{r} = OpFunctionCall %uint %desc_lookup_fn {}",
            words.join(" ")
        ));
        r
    }

    /// A lookup result made the wave's: broadcast from the first running lane (`desc_lookup`'s tail).
    pub(super) fn desc_uniform(&mut self, r: &str) -> String {
        if self.x.on || self.ll.on {
            // The words are scalars, the same in every lane: each lane's own lookup is the wave's.
            return r.to_string();
        }
        if self.stage == "ps" && !self.wave64 {
            // Each 32-lane half of a wider subgroup is its own wave: broadcast from the half's first running lane.
            let b = self.tmp();
            let first = self.wave32_first_running_lane();
            let src = self.wave_source_lane(&first);
            self.emit(format!(
                "{b} = OpGroupNonUniformShuffle %uint %c3 {r} {src}"
            ));
            return b;
        }
        let b = self.tmp();
        let c3 = self.cu(3);
        self.emit(format!(
            "{b} = OpGroupNonUniformBroadcastFirst %uint {c3} {r}"
        ));
        self.uses_bcast_first = true;
        b
    }

    /// FNV-1a of the 8 dwords, then `PROBES` slots compared in turn (`desc_probe`).
    fn desc_probe(&mut self, words: &[String]) -> String {
        let mut h = self.cu(2_166_136_261);
        for w in words {
            let (x, m) = (self.tmp(), self.tmp());
            self.emit(format!("{x} = OpBitwiseXor %uint {h} {w}"));
            let p = self.cu(16_777_619);
            self.emit(format!("{m} = OpIMul %uint {x} {p}"));
            h = m;
        }
        let (mp, mask) = (self.tmp(), self.tmp());
        self.emit(format!(
            "{mp} = OpAccessChain %_ptr_SB_uint %desc_map %c0 %c0"
        ));
        self.emit(format!("{mask} = OpLoad %uint {mp}"));
        let (kv, iv) = ("%dl_k", "%dl_idx");
        self.body.splice(
            0..0,
            [
                format!("         {kv} = OpVariable %_ptr_Function_uint Function %c0"),
                format!("         {iv} = OpVariable %_ptr_Function_uint Function %c0"),
            ],
        );
        self.emit("OpBranch %dl_head");
        self.body.push("%dl_head = OpLabel".into());
        self.emit("OpLoopMerge %dl_end %dl_cont None");
        self.emit("OpBranch %dl_body");
        self.body.push("%dl_body = OpLabel".into());
        let (k, s, slot, base) = (self.tmp(), self.tmp(), self.tmp(), self.tmp());
        self.emit(format!("{k} = OpLoad %uint {kv}"));
        self.emit(format!("{s} = OpIAdd %uint {h} {k}"));
        self.emit(format!("{slot} = OpBitwiseAnd %uint {s} {mask}"));
        let c10 = self.cu(10);
        self.emit(format!("{base} = OpIMul %uint {slot} {c10}"));
        // PL6 (Q3) RC_DESC_PROBE_EARLY=1 (`probe_early`): a slot's word 0 first; its other 7 words only when word 0
        // matches. The same slot wins (the first whose 8 words all match), so the result is the same; a slot of
        // another key costs 1 load instead of 8 (a miss: 8 loads instead of 64). Unset: no module changes.
        let early = probe_early();
        let compare = |g: &mut Gen, range: std::ops::Range<usize>| {
            let mut matched = "%true".to_string();
            for (j, w) in words.iter().enumerate().take(range.end).skip(range.start) {
                let (o, p, v, e, m2) = (g.tmp(), g.tmp(), g.tmp(), g.tmp(), g.tmp());
                let cj = g.cu(1 + j as u32);
                g.emit(format!("{o} = OpIAdd %uint {base} {cj}"));
                g.emit(format!(
                    "{p} = OpAccessChain %_ptr_SB_uint %desc_map %c0 {o}"
                ));
                g.emit(format!("{v} = OpLoad %uint {p}"));
                g.emit(format!("{e} = OpIEqual %bool {v} {w}"));
                g.emit(format!("{m2} = OpLogicalAnd %bool {matched} {e}"));
                matched = m2;
            }
            matched
        };
        if early {
            let first = compare(self, 0..1);
            self.emit("OpSelectionMerge %dl_next None");
            self.emit(format!("OpBranchConditional {first} %dl_rest %dl_next"));
            self.body.push("%dl_rest = OpLabel".into());
            let rest = compare(self, 1..words.len());
            self.emit("OpSelectionMerge %dl_rmerge None");
            self.emit(format!("OpBranchConditional {rest} %dl_hit %dl_rmerge"));
        } else {
            let matched = compare(self, 0..words.len());
            self.emit("OpSelectionMerge %dl_next None");
            self.emit(format!("OpBranchConditional {matched} %dl_hit %dl_next"));
        }
        self.body.push("%dl_hit = OpLabel".into());
        let (o, p, v) = (self.tmp(), self.tmp(), self.tmp());
        let c9 = self.cu(9);
        self.emit(format!("{o} = OpIAdd %uint {base} {c9}"));
        self.emit(format!(
            "{p} = OpAccessChain %_ptr_SB_uint %desc_map %c0 {o}"
        ));
        self.emit(format!("{v} = OpLoad %uint {p}"));
        self.emit(format!("OpStore {iv} {v}"));
        let cp = self.cu(PROBES);
        self.emit(format!("OpStore {kv} {cp}"));
        if early {
            self.emit("OpBranch %dl_rmerge");
            self.body.push("%dl_rmerge = OpLabel".into());
        }
        self.emit("OpBranch %dl_next");
        self.body.push("%dl_next = OpLabel".into());
        self.emit("OpBranch %dl_cont");
        self.body.push("%dl_cont = OpLabel".into());
        let (k2, k3, more, r) = (self.tmp(), self.tmp(), self.tmp(), self.tmp());
        self.emit(format!("{k2} = OpLoad %uint {kv}"));
        let c1 = self.cu(1);
        self.emit(format!("{k3} = OpIAdd %uint {k2} {c1}"));
        self.emit(format!("OpStore {kv} {k3}"));
        let cp = self.cu(PROBES);
        self.emit(format!("{more} = OpULessThan %bool {k3} {cp}"));
        self.emit(format!("OpBranchConditional {more} %dl_head %dl_end"));
        self.body.push("%dl_end = OpLabel".into());
        self.emit(format!("{r} = OpLoad %uint {iv}"));
        r
    }

    /// `desc_lookup` for an SGPR descriptor range (n = 8: T#, n = 4: S#), cached for the rest of the basic block
    /// (`desc_lookup_sgpr`).
    pub fn desc_lookup_sgpr(&mut self, a: &Operand, n: u32) -> Result<String, Unsupported> {
        let pad = |g: &mut Self, mut words: Vec<String>| {
            while words.len() < 8 {
                words.push(g.cu(0xFFFF_FFFF));
            }
            words
        };
        if let Kind::Slist(r) = &a.kind {
            if r.len() >= n as usize {
                let words = self.sgpr_words(a, n)?;
                let words = pad(self, words);
                return self.desc_lookup(&words);
            }
        }
        let Kind::Sgpr { r, n: count } = a.kind else {
            return Err(Unsupported("descriptor operand".into()));
        };
        if count < n {
            return Err(Unsupported("descriptor operand".into()));
        }
        if let Some(hit) = self.desc_cache.get(&(r, n)) {
            return Ok(hit.clone());
        }
        let top = self.desc_cache_ok();
        let idx = if let Some(k) = self.desc_memo_key(r, n) {
            // PL6 (Q3) RC_DESC_MEMO=1: the memoised lookup, made the wave's as `desc_lookup` does.
            self.uses_tex = true;
            let m = self.desc_memo_lookup(k, r, n);
            self.desc_uniform(&m)
        } else {
            let words = self.sgpr_words(a, n)?;
            let words = pad(self, words);
            self.desc_lookup(&words)?
        };
        if top {
            self.desc_cache.insert((r, n), idx.clone());
        }
        Ok(idx)
    }

    /// Word `i` of a descriptor operand (`sgpr_word`).
    pub fn sgpr_word(&mut self, a: &Operand, i: u32) -> Result<String, Unsupported> {
        match &a.kind {
            Kind::Sgpr { r, .. } => Ok(self.load_reg(File::Sgpr, r + i)),
            Kind::Slist(items) => match items.get(i as usize) {
                Some(SlistItem::Sgpr(r)) => Ok(self.load_reg(File::Sgpr, *r)),
                Some(SlistItem::Name(n)) => {
                    let t = self.tmp();
                    let var = if n == "vcc_lo" { "%vcc" } else { "%vcc_hi" };
                    self.emit(format!("{t} = OpLoad %uint {var}"));
                    Ok(t)
                }
                None => Err(Unsupported("descriptor operand".into())),
            },
            _ => Err(Unsupported("descriptor operand".into())),
        }
    }

    /// The first `n` words of a descriptor operand (`sgpr_words`).
    pub fn sgpr_words(&mut self, a: &Operand, n: u32) -> Result<Vec<String>, Unsupported> {
        match &a.kind {
            Kind::Sgpr { r, n: count } if *count >= n => {
                Ok((0..n).map(|i| self.load_reg(File::Sgpr, r + i)).collect())
            }
            Kind::Slist(items) if items.len() >= n as usize => {
                (0..n).map(|i| self.sgpr_word(a, i)).collect()
            }
            _ => Err(Unsupported("descriptor operand".into())),
        }
    }

    /// The VGPRs of an image address operand: contiguous `v[x:y]` or an NSA list (`addr_regs`).
    pub fn addr_regs(a: &Operand) -> Result<Vec<u32>, Unsupported> {
        match &a.kind {
            Kind::Vgpr { r, n } => Ok((*r..r + n).collect()),
            Kind::Vlist(r) => Ok(r.clone()),
            _ => Err(Unsupported("image address operand".into())),
        }
    }

    pub(super) fn dynamic_sampled_access(&mut self, ptr: &str, ptr_type: &str, array: &str, index: &str) {
        self.uses_dynamic_sampled_index = true;
        self.emit(format!("{ptr} = OpAccessChain {ptr_type} {array} {index}"));
    }

    pub(super) fn dynamic_storage_access(&mut self, ptr: &str, ptr_type: &str, array: &str, index: &str) {
        self.uses_dynamic_storage_index = true;
        self.emit(format!("{ptr} = OpAccessChain {ptr_type} {array} {index}"));
    }

    /// Unpacks the unsigned 16-bit address halves of a samplerless MIMG instruction (`unpack_image_a16_uints`).
    pub(super) fn unpack_image_a16_uints(&mut self, words: &[String]) -> Vec<String> {
        let mut halves = Vec::new();
        for w in words {
            let (lo, hi) = (self.tmp(), self.tmp());
            let m = self.cu(0xFFFF);
            self.emit(format!("{lo} = OpBitwiseAnd %uint {w} {m}"));
            let c16 = self.cu(16);
            self.emit(format!("{hi} = OpShiftRightLogical %uint {w} {c16}"));
            halves.push(lo);
            halves.push(hi);
        }
        halves
    }

    /// The (is UINT, is SINT) flags of a T# word 1 FORMAT field (`fmt_int_flags`).
    pub(super) fn fmt_int_flags(&mut self, word1: &str) -> (String, String) {
        let (u, s) = int_format_masks();
        self.cu(16);
        for w in u.iter().chain(s) {
            self.cu(*w);
        }
        let (fmt, word, bit) = (self.tmp(), self.tmp(), self.tmp());
        let (c20, c9) = (self.cu(20), self.cu(9));
        self.emit(format!(
            "{fmt} = OpBitFieldUExtract %uint {word1} {c20} {c9}"
        ));
        let c5 = self.cu(5);
        self.emit(format!("{word} = OpShiftRightLogical %uint {fmt} {c5}"));
        let c31 = self.cu(31);
        self.emit(format!("{bit} = OpBitwiseAnd %uint {fmt} {c31}"));
        let mut flags = Vec::new();
        for mask in ["%fmt_uint_mask", "%fmt_sint_mask"] {
            let (p, w, b, nz) = (self.tmp(), self.tmp(), self.tmp(), self.tmp());
            self.emit(format!(
                "{p} = OpAccessChain %_ptr_Private_uint {mask} {word}"
            ));
            self.emit(format!("{w} = OpLoad %uint {p}"));
            let c1 = self.cu(1);
            self.emit(format!("{b} = OpBitFieldUExtract %uint {w} {bit} {c1}"));
            let z = self.cu(0);
            self.emit(format!("{nz} = OpINotEqual %bool {b} {z}"));
            flags.push(nz);
        }
        let s = flags.pop().expect("sint");
        (flags.pop().expect("uint"), s)
    }

    /// (s, t, face) of a cube sample onto the 6-layer 2D-array view (`cube_coords`).
    pub(super) fn cube_coords(&mut self, f: &[String]) -> Vec<String> {
        let [s, t, q, fl, d, layer] = std::array::from_fn(|_| self.tmp());
        self.emit(format!("{s} = OpFSub %float {} %f1", f[0]));
        self.emit(format!("{t} = OpFSub %float {} %f1", f[1]));
        let eighth = self.fconst(0.125);
        self.emit(format!("{q} = OpFMul %float {} {eighth}", f[2]));
        self.emit(format!("{fl} = OpExtInst %float %glsl Floor {q}"));
        let two = self.fconst(2.0);
        self.emit(format!("{d} = OpFMul %float {fl} {two}"));
        self.emit(format!("{layer} = OpFSub %float {} {d}", f[2]));
        let mut out = vec![s, t, layer];
        out.extend(f[3..].iter().cloned());
        out
    }

    /// `image_store vData, vAddr, T#` (`image_store`): the view is picked at run time from T# word 1 FORMAT.
    pub fn image_store(
        &mut self,
        a: &[Operand],
        mods: &[String],
        dim: &str,
    ) -> Result<(), Unsupported> {
        let has = |m: &str| mods.iter().any(|x| x == m);
        let view_dim = if dim == "dim:SQ_RSRC_IMG_CUBE" {
            "dim:SQ_RSRC_IMG_2D_ARRAY"
        } else {
            dim
        };
        let Some((di, _, _, nc)) = store_dim(view_dim).filter(|_| !has("tfe") && !has("lwe"))
        else {
            return Err(Unsupported(format!("image_store {dim}")));
        };
        if has("glc") {
            self.coherent_images = true;
        }
        let dmask = mod_value(mods, "dmask:", "dmask:0xf")?;
        let vdata = &a[0];
        let addr = Self::addr_regs(&a[1])?;
        let Some(vbase) = vdata
            .reg()
            .filter(|_| matches!(vdata.kind, Kind::Vgpr { .. }))
        else {
            return Err(Unsupported("image_store vdata".into()));
        };
        let mut raw: Vec<String> = addr.iter().map(|&r| self.load_reg(File::Vgpr, r)).collect();
        if has("a16") {
            raw = self.unpack_image_a16_uints(&raw);
        }
        if raw.len() < nc {
            return Err(Unsupported("image_store coords".into()));
        }
        let (fv, uv, sv) = if has("d16") {
            let n_en = (0..4).filter(|c| dmask >> c & 1 != 0).count() as u32;
            let regs: Vec<String> = (0..n_en.div_ceil(2))
                .map(|i| self.load_reg(File::Vgpr, vbase + i))
                .collect();
            let pairs: Vec<String> = regs
                .iter()
                .map(|reg| {
                    let v2 = self.tmp();
                    self.emit(format!(
                        "{v2} = OpExtInst %v2float %glsl UnpackHalf2x16 {reg}"
                    ));
                    v2
                })
                .collect();
            let (mut fv, mut uv, mut sv) = (Vec::new(), Vec::new(), Vec::new());
            let mut pos = 0usize;
            for c in 0..4 {
                if dmask >> c & 1 != 0 {
                    let (ri, hi) = (pos >> 1, (pos & 1) as u32);
                    let (fc, uc, sc) = (self.tmp(), self.tmp(), self.tmp());
                    self.emit(format!(
                        "{fc} = OpCompositeExtract %float {} {hi}",
                        pairs[ri]
                    ));
                    let (off, c16) = (self.cu(16 * hi), self.cu(16));
                    self.emit(format!(
                        "{uc} = OpBitFieldUExtract %uint {} {off} {c16}",
                        regs[ri]
                    ));
                    let (off, c16) = (self.cu(16 * hi), self.cu(16));
                    self.emit(format!(
                        "{sc} = OpBitFieldSExtract %uint {} {off} {c16}",
                        regs[ri]
                    ));
                    fv.push(fc);
                    uv.push(uc);
                    sv.push(self.as_int(&sc));
                    pos += 1;
                } else {
                    let z = self.cu(0);
                    fv.push(self.tof(&z));
                    uv.push(self.cu(0));
                    let z = self.cu(0);
                    sv.push(self.as_int(&z));
                }
            }
            (fv, uv, sv)
        } else {
            let mut next = vbase;
            let vals: Vec<String> = (0..4)
                .map(|c| {
                    if dmask >> c & 1 != 0 {
                        next += 1;
                        self.load_reg(File::Vgpr, next - 1)
                    } else {
                        self.cu(0)
                    }
                })
                .collect();
            let fv = vals.iter().map(|v| self.tof(v)).collect();
            let sv = vals.iter().map(|v| self.as_int(v)).collect();
            (fv, vals, sv)
        };
        let coords: Vec<String> = raw[..nc].iter().map(|c| self.as_int(c)).collect();
        let idx = self.desc_lookup_sgpr(&a[2], 8)?;
        let t1 = self.sgpr_word(&a[2], 1)?;
        self.uses_store_views.insert(di);
        let (u, s) = int_format_masks();
        self.cu(16);
        for w in u.iter().chain(s) {
            self.cu(*w);
        }
        let iv = if nc == 1 {
            coords[0].clone()
        } else {
            let iv = self.tmp();
            let ty = if nc == 2 { "%v2int" } else { "%v3int" };
            self.emit(format!(
                "{iv} = OpCompositeConstruct {ty} {}",
                coords.join(" ")
            ));
            iv
        };
        let (is_u, is_s) = self.fmt_int_flags(&t1);
        let (v4f, v4u, v4s) = (self.tmp(), self.tmp(), self.tmp());
        self.emit(format!(
            "{v4f} = OpCompositeConstruct %v4float {}",
            fv.join(" ")
        ));
        self.emit(format!(
            "{v4u} = OpCompositeConstruct %v4uint_st {}",
            uv.join(" ")
        ));
        self.emit(format!(
            "{v4s} = OpCompositeConstruct %v4int_st {}",
            sv.join(" ")
        ));
        let act = self.active_b();
        let l: Vec<String> = ["do", "end", "s", "rest", "e2", "u", "f", "e3"]
            .iter()
            .map(|k| format!("{}_{k}", self.tmp()))
            .collect();
        let [l_do, l_end, l_s, l_rest, l_e2, l_u, l_f, l_e3] =
            <[String; 8]>::try_from(l).expect("8 labels");
        let write = |g: &mut Self, cls: u32, texel: &str| {
            let (ip, im) = (g.tmp(), g.tmp());
            g.dynamic_storage_access(
                &ip,
                &format!("%_ptr_UC_stv{cls}_{di}"),
                &format!("%stv{cls}_{di}"),
                &idx,
            );
            g.emit(format!("{im} = OpLoad %stimg{cls}_{di} {ip}"));
            g.emit(format!("OpImageWrite {im} {iv} {texel}"));
        };
        self.emit(format!("OpSelectionMerge {l_end} None"));
        self.emit(format!("OpBranchConditional {act} {l_do} {l_end}"));
        self.emit(format!("{l_do} = OpLabel"));
        self.emit(format!("OpSelectionMerge {l_e2} None"));
        self.emit(format!("OpBranchConditional {is_s} {l_s} {l_rest}"));
        self.emit(format!("{l_s} = OpLabel"));
        write(self, 2, &v4s);
        self.emit(format!("OpBranch {l_e2}"));
        self.emit(format!("{l_rest} = OpLabel"));
        self.emit(format!("OpSelectionMerge {l_e3} None"));
        self.emit(format!("OpBranchConditional {is_u} {l_u} {l_f}"));
        self.emit(format!("{l_u} = OpLabel"));
        write(self, 1, &v4u);
        self.emit(format!("OpBranch {l_e3}"));
        self.emit(format!("{l_f} = OpLabel"));
        if super::e5::enabled() {
            // PL6 (Q3) RC_E5_STORAGE=1: a 5_9_9_9 T# is an R32_UINT image at the uint view (`gen::e5`).
            let is_e5 = self.fmt_is_e5(&t1);
            let word = self.e5_pack([&fv[0], &fv[1], &fv[2]]);
            let (v4e, z) = (self.tmp(), self.cu(0));
            self.emit(format!("{v4e} = OpCompositeConstruct %v4uint_st {word} {z} {z} {z}"));
            let (l_e, l_n, l_e4) = (
                format!("{}_e5", self.tmp()),
                format!("{}_n5", self.tmp()),
                format!("{}_e4", self.tmp()),
            );
            self.emit(format!("OpSelectionMerge {l_e4} None"));
            self.emit(format!("OpBranchConditional {is_e5} {l_e} {l_n}"));
            self.emit(format!("{l_e} = OpLabel"));
            write(self, 1, &v4e);
            self.emit(format!("OpBranch {l_e4}"));
            self.emit(format!("{l_n} = OpLabel"));
            write(self, 0, &v4f);
            self.emit(format!("OpBranch {l_e4}"));
            self.emit(format!("{l_e4} = OpLabel"));
        } else {
            write(self, 0, &v4f);
        }
        self.emit(format!("OpBranch {l_e3}"));
        self.emit(format!("{l_e3} = OpLabel"));
        self.emit(format!("OpBranch {l_e2}"));
        self.emit(format!("{l_e2} = OpLabel"));
        self.emit(format!("OpBranch {l_end}"));
        self.emit(format!("{l_end} = OpLabel"));
        Ok(())
    }
}

#[cfg(test)]
mod probe_early_tests {
    /// RC_DESC_PROBE_EARLY=1: one load of word 0 per slot before the other 7; the hit block and the loop stay.
    /// NOT BUILT when written (2026-11-30, the user's no-compile rule): run with the next build.
    #[test]
    fn the_early_probe_loads_word_0_first() {
        let words: Vec<String> = (0..8).map(|i| format!("%w{i}")).collect();
        let probe = |on: bool| {
            if on {
                std::env::set_var("RC_DESC_PROBE_EARLY", "1");
            }
            let mut g = crate::gen::Gen::new("cs", true, true);
            g.desc_lookup_raw(&words);
            std::env::remove_var("RC_DESC_PROBE_EARLY");
            g.desc_fn.expect("the probe function").join("\n")
        };
        let off = probe(false);
        assert!(!off.contains("%dl_rest") && !off.contains("%dl_rmerge"), "{off}");
        let on = probe(true);
        assert!(on.contains("%dl_rest = OpLabel") && on.contains("%dl_rmerge = OpLabel"), "{on}");
        let loads = |t: &str| t.matches("OpLoad %uint").count();
        assert_eq!(loads(&on), loads(&off), "the same loads, word 1..7 behind word 0's test");
        let rest = on.find("%dl_rest = OpLabel").unwrap();
        assert_eq!(on[..rest].matches("OpAccessChain %_ptr_SB_uint %desc_map %c0 %").count(), 2, "the mask and word 0: {on}");
    }
}
