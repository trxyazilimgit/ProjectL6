//! `rdna2-tablegen`: generates `rdna2-decode`'s opcode tables by probing LLVM's `llvm-mc`.
//!
//! For each encoding it disassembles every opcode with a distinct register in each field, matches the printed
//! operands back to the fields, and probes source fields with constants to learn their types. VOP3/VOP3P modifier
//! support, DS offset forms, MIMG address counts and MTBUF format names are probed the same way. The output is
//! Rust source under `crates/rdna2-decode/src/tables/`.
//!
//! This is a development tool: the decoder itself never runs LLVM.

mod emit;
mod families;
mod learn;
mod text;

use anyhow::{bail, Context, Result};
use clap::Parser;
use emit::{File, Row};
use families::Family;
use learn::{Learned, LearnedSlot, CONST_PROBES};
use llvm_mc::LlvmMc;
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Generate rdna2-decode's opcode tables from llvm-mc")]
struct Args {
    /// llvm-mc executable (default: $LLVM_MC, ~/.pl6/llvm-mc, PATH).
    #[arg(long)]
    llvm_mc: Option<PathBuf>,
    /// The CPU to disassemble for.
    #[arg(long, default_value = "gfx1013")]
    mcpu: String,
    /// The tables folder to write (crates/rdna2-decode/src/tables).
    #[arg(long)]
    out: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let exe = args
        .llvm_mc
        .or_else(LlvmMc::locate)
        .context("llvm-mc not found (set --llvm-mc or LLVM_MC)")?;
    let mc = LlvmMc::new(exe, &args.mcpu);
    let llvm = format!("llvm-mc --mcpu={}", args.mcpu);
    let mut g = Generator {
        mc,
        problems: Vec::new(),
    };

    let mut scalar = File::new(
        "Scalar ALU opcode tables (SOP1, SOP2, SOPC, SOPK, SOPP).",
        &llvm,
    );
    for fam in families::scalar() {
        let mut rows = g.family(&fam)?;
        if matches!(fam.table, "SOPK" | "SOPP") {
            let small = g.small_immediates(&fam, &rows)?;
            immediate_style(&mut rows, &small);
        }
        scalar.table(fam.table, &format!("{} opcodes.", fam.table), &rows);
    }
    let mut smem = File::new("Scalar memory (SMEM) opcode table.", &llvm);
    smem.table(
        "SMEM",
        "SMEM opcodes.",
        &g.family(&families::smem_family())?,
    );

    let mut vector = File::new(
        "Vector ALU opcode tables (VOP1, VOP2, VOPC, VOP3, VOP3P).",
        &llvm,
    );
    for fam in families::vector() {
        let mut rows = g.family(&fam)?;
        match fam.table {
            "VOP3" => g.vop3_extras(&fam, &mut rows)?,
            "VOP3P" => g.vop3p_extras(&fam, &mut rows)?,
            _ => {}
        }
        vector.table(fam.table, &format!("{} opcodes.", fam.table), &rows);
    }

    let mut ds = File::new("Data share (DS) opcode table.", &llvm);
    let mut mubuf = File::new(
        "Buffer (MUBUF, MTBUF) opcode tables and MTBUF format names.",
        &llvm,
    );
    let mut mimg = File::new("Image (MIMG) opcode table.", &llvm);
    let mut flat = File::new("FLAT, SCRATCH and GLOBAL opcode tables.", &llvm);
    for fam in families::memory() {
        let mut rows = g.family(&fam)?;
        match fam.table {
            "DS" => {
                g.ds_extras(&mut rows)?;
                ds.table("DS", "DS opcodes.", &rows);
            }
            "MUBUF" | "MTBUF" => {
                memory_flags(&mut rows);
                mubuf.table(fam.table, &format!("{} opcodes.", fam.table), &rows);
            }
            "MIMG" => {
                g.mimg_extras(&mut rows)?;
                mimg.table("MIMG", "MIMG opcodes.", &rows);
                mimg.image_addresses(&rows);
            }
            _ => {
                memory_flags(&mut rows);
                flat.table(fam.table, &format!("{} opcodes.", fam.table), &rows);
            }
        }
    }
    let formats = g.mtbuf_formats()?;
    mubuf.strings(
        "BUF_FORMATS",
        "MTBUF `format:[...]` names by format value (`None`: printed as a number).",
        &formats,
    );

    for (name, file) in [
        ("gen_scalar.rs", scalar),
        ("gen_smem.rs", smem),
        ("gen_vector.rs", vector),
        ("gen_ds.rs", ds),
        ("gen_mubuf.rs", mubuf),
        ("gen_mimg.rs", mimg),
        ("gen_flat.rs", flat),
    ] {
        std::fs::write(args.out.join(name), file.finish())
            .with_context(|| format!("writing {name}"))?;
    }
    if !g.problems.is_empty() {
        let path = args.out.join("tablegen-problems.txt");
        std::fs::write(
            &path,
            g.problems.join(
                "
",
            ),
        )?;
        eprintln!(
            "{} problems, listed in {}",
            g.problems.len(),
            path.display()
        );
    }
    Ok(())
}

/// Runs the probes and keeps what could not be learned, for the final report.
struct Generator {
    mc: LlvmMc,
    problems: Vec<String>,
}

impl Generator {
    /// Learns every opcode of a family: templates, then operand types.
    fn family(&mut self, fam: &Family) -> Result<Vec<Row>> {
        let found = learn::run_candidates(&self.mc, fam.opcodes.iter().copied(), &fam.probes)?;
        let mut learned = Vec::new();
        for (op, cand, text) in found {
            learned.push(learn::match_fields(op, cand, &text, &fam.expect)?);
        }
        let types = self.types(fam, &learned)?;
        let mut rows = Vec::new();
        for l in &learned {
            let mut slots = Vec::new();
            for (i, s) in l.slots.iter().enumerate() {
                slots.push(match s {
                    LearnedSlot::Field { field, regs } => {
                        let ty = types.get(&(l.opcode, i)).copied().unwrap_or("None");
                        (field.to_string(), *regs, ty)
                    }
                    LearnedSlot::Fixed(t) => (format!("Fixed({t:?})"), 0, "None"),
                });
            }
            rows.push(Row {
                opcode: l.opcode,
                name: l.split.mnemonic.clone(),
                slots,
                flags: "0".into(),
                addr: [[0; 16]; 2],
                text: l.text.clone(),
                candidate: l.candidate,
            });
        }
        eprintln!("{}: {} opcodes", fam.table, rows.len());
        Ok(rows)
    }

    /// Operand types: `(opcode, operand index) -> Ty` for every constant-capable operand.
    fn types(
        &mut self,
        fam: &Family,
        learned: &[Learned],
    ) -> Result<BTreeMap<(u32, usize), &'static str>> {
        let mut jobs = Vec::new();
        let mut inputs = Vec::new();
        for l in learned {
            if l.slots.iter().any(|s| {
                matches!(
                    s,
                    LearnedSlot::Field {
                        field: "LiteralK",
                        ..
                    }
                )
            }) {
                continue; // v_madmk & co: the literal slot is taken by K
            }
            let base = (fam.probes)(l.opcode).swap_remove(l.candidate);
            for (i, s) in l.slots.iter().enumerate() {
                let LearnedSlot::Field { field, .. } = s else {
                    continue;
                };
                let Some((_, set)) = fam.consts.iter().find(|(f, _)| f == field) else {
                    continue;
                };
                jobs.push((l.opcode, i));
                for (code, lit) in CONST_PROBES {
                    let mut w = base.clone();
                    set(&mut w, code);
                    w.extend(lit);
                    inputs.push(learn::bytes(&w));
                }
            }
        }
        let outcomes = self.mc.disassemble(&inputs)?;
        let mut out = BTreeMap::new();
        for (j, (op, i)) in jobs.into_iter().enumerate() {
            let prints: Vec<String> = outcomes
                [j * CONST_PROBES.len()..(j + 1) * CONST_PROBES.len()]
                .iter()
                .map(|o| {
                    learn::single(o)
                        .and_then(|t| {
                            text::split(&text::strip_comments(&t))
                                .operands
                                .get(i)
                                .cloned()
                        })
                        .unwrap_or_else(|| "?".into())
                })
                .collect();
            match learn::classify(&prints) {
                Ok(ty) => {
                    out.insert((op, i), ty);
                }
                Err(e) => self
                    .problems
                    .push(format!("{} op 0x{op:x} operand {i}: {e}", fam.table)),
            }
        }
        Ok(out)
    }

    /// SOPK/SOPP texts with the 16-bit immediate set to 5, one per row.
    fn small_immediates(&mut self, fam: &Family, rows: &[Row]) -> Result<Vec<Option<String>>> {
        let inputs: Vec<Vec<u8>> = rows
            .iter()
            .map(|r| {
                let mut w = (fam.probes)(r.opcode).swap_remove(r.candidate);
                w[0] = (w[0] & !0xffff) | 5;
                learn::bytes(&w)
            })
            .collect();
        Ok(self
            .mc
            .disassemble(&inputs)?
            .iter()
            .map(learn::single)
            .collect())
    }

    /// VOP3: the VOP3B scalar destination and the modifiers each opcode prints.
    fn vop3_extras(&mut self, fam: &Family, rows: &mut [Row]) -> Result<()> {
        // VOP3B: re-learn the template with bits 14:8 holding s50; an opcode that prints s50 has an sdst.
        let ops: Vec<u32> = rows.iter().map(|r| r.opcode).collect();
        let sdst = learn::run_candidates(&self.mc, ops.iter().copied(), &families::vop3_sdst)?;
        let mut vop3b = BTreeMap::new();
        for (op, cand, text) in sdst {
            let l = learn::match_fields(op, cand, &text, &fam.expect)?;
            if l.slots
                .iter()
                .any(|s| matches!(s, LearnedSlot::Field { field: "Sdst", .. }))
            {
                vop3b.insert(op, l);
            }
        }
        // Modifier probes: abs = 7, neg = 7, clamp, omod = 1, op_sel = 0xf, op_sel = 1.
        type Tweak = fn(&mut [u32]);
        let tweaks: [(&str, Tweak); 7] = [
            ("abs", |w| w[0] |= 7 << 8),
            ("neg", |w| w[1] |= 7 << 29),
            ("clamp", |w| w[0] |= 1 << 15),
            ("omod", |w| w[1] |= 1 << 27),
            ("opsel", |w| w[0] |= 0xf << 11),
            ("opsel0", |w| w[0] |= 1 << 11), // some ops reject the destination bit
            ("opsel1", |w| w[0] |= 1 << 12), // or the first source's
        ];
        let mut inputs = Vec::new();
        for r in rows.iter() {
            let base = (fam.probes)(r.opcode).swap_remove(r.candidate);
            for (_, t) in tweaks {
                let mut w = base.clone();
                t(&mut w);
                inputs.push(learn::bytes(&w));
            }
        }
        let outcomes = self.mc.disassemble(&inputs)?;
        for (k, r) in rows.iter_mut().enumerate() {
            let texts: Vec<Option<String>> = outcomes[k * tweaks.len()..(k + 1) * tweaks.len()]
                .iter()
                .map(learn::single)
                .collect();
            let mut flags = Vec::new();
            let has = |t: &Option<String>, pat: &str| t.as_deref().is_some_and(|t| t.contains(pat));
            if let Some(l) = vop3b.get(&r.opcode) {
                r.slots = l
                    .slots
                    .iter()
                    .map(|s| match s {
                        LearnedSlot::Field { field, regs } => {
                            let ty = r
                                .slots
                                .iter()
                                .find(|(f, _, _)| f == field)
                                .map(|(_, _, ty)| *ty)
                                .unwrap_or("None");
                            (field.to_string(), *regs, ty)
                        }
                        LearnedSlot::Fixed(t) => (format!("Fixed({t:?})"), 0, "None"),
                    })
                    .collect();
            } else {
                if has(&texts[0], "|") || has(&texts[1], "-") || has(&texts[1], "neg(") {
                    flags.push("mods::ABS_NEG");
                }
                if (4..7).any(|i| has(&texts[i], "op_sel")) {
                    flags.push("mods::OP_SEL");
                }
            }
            if vop3b.contains_key(&r.opcode) && (has(&texts[1], "-") || has(&texts[1], "neg(")) {
                flags.push("mods::ABS_NEG");
            }
            if has(&texts[2], "clamp") {
                flags.push("mods::CLAMP");
            }
            if has(&texts[3], "mul:2") {
                flags.push("mods::OMOD");
            }
            r.flags = if flags.is_empty() {
                "0".into()
            } else {
                flags.join(" | ")
            };
        }
        Ok(())
    }

    /// VOP3P: the default `op_sel_hi`, float input modifiers (mix ops) and clamp.
    fn vop3p_extras(&mut self, fam: &Family, rows: &mut [Row]) -> Result<()> {
        let mut inputs = Vec::new();
        for r in rows.iter() {
            let base = (fam.probes)(r.opcode).swap_remove(r.candidate);
            let mut abs = base.clone();
            abs[0] |= 7 << 8;
            let mut clamp = base.clone();
            clamp[0] |= 1 << 15;
            inputs.extend([
                learn::bytes(&base),
                learn::bytes(&abs),
                learn::bytes(&clamp),
            ]);
        }
        let outcomes = self.mc.disassemble(&inputs)?;
        for (k, r) in rows.iter_mut().enumerate() {
            let t: Vec<Option<String>> = outcomes[k * 3..k * 3 + 3]
                .iter()
                .map(learn::single)
                .collect();
            let has = |t: &Option<String>, pat: &str| t.as_deref().is_some_and(|t| t.contains(pat));
            let mut flags = Vec::new();
            if has(&t[0], "op_sel_hi") {
                flags.push("mods::OP_SEL_HI_ZERO");
            }
            if has(&t[1], "|") {
                flags.push("mods::ABS_NEG");
            }
            if has(&t[2], "clamp") {
                flags.push("mods::CLAMP");
            }
            r.flags = if flags.is_empty() {
                "0".into()
            } else {
                flags.join(" | ")
            };
        }
        Ok(())
    }

    /// DS: which opcodes print two 8-bit offsets.
    fn ds_extras(&mut self, rows: &mut [Row]) -> Result<()> {
        for r in rows.iter_mut() {
            let two = r.text.contains("offset0:") || r.text.contains("offset1:");
            let mut flags = Vec::new();
            if two {
                flags.push("memflags::TWO_OFFSETS");
            }
            if r.name.contains("write") || r.name.contains("store") {
                flags.push("memflags::STORE");
            }
            r.flags = if flags.is_empty() {
                "0".into()
            } else {
                flags.join(" | ")
            };
        }
        Ok(())
    }

    /// MIMG: address counts per dimension and a16, the gather and sampler flags.
    fn mimg_extras(&mut self, rows: &mut [Row]) -> Result<()> {
        for r in rows.iter_mut() {
            let mut flags = Vec::new();
            if r.slots.iter().any(|(f, _, _)| f == "Ssamp") {
                flags.push("memflags::SAMPLER");
            }
            if r.name.contains("gather4") {
                flags.push("memflags::GATHER");
            }
            if r.name.contains("bvh") {
                flags.push("memflags::BVH");
            }
            if r.name.contains("store") {
                flags.push("memflags::STORE");
            }
            if r.name.contains("atomic") {
                flags.push("memflags::ATOMIC");
            }
            r.flags = if flags.is_empty() {
                "0".into()
            } else {
                flags.join(" | ")
            };
        }
        // Exact address counts from NSA probes (nsa = 1..3), the dimension in bits 5:3 and a16 in bit 62; the
        // contiguous form (nsa = 0) where no NSA form decodes.
        let mut inputs = Vec::new();
        for r in rows.iter() {
            // Loads, stores and atomics take no sampler: LLVM rejects them with a nonzero ssamp field.
            let ssamp = if r.flags.contains("SAMPLER") { 10 } else { 0 };
            // Atomics take the dmask of their data: one dword, two for compare-swap.
            let dmask = match (r.flags.contains("ATOMIC"), r.name.contains("cmpswap")) {
                (true, true) => 0x3,
                (true, false) => 0x1,
                _ => 0xf,
            };
            let bvh = if r.flags.contains("BVH") {
                families::BVH_BITS
            } else {
                0
            };
            for idx in 0..16u32 {
                let (dim, a16) = (idx & 7, idx >> 3);
                for nsa in 0..=3u32 {
                    let w0 = families::mimg_word0(r.opcode)
                        | (dmask << 8)
                        | (dim << 3)
                        | (nsa << 1)
                        | bvh;
                    let w1 = (a16 << 30) | (ssamp << 21) | (5 << 16) | (10 << 8) | 20;
                    let mut w = vec![w0, w1];
                    for k in 0..nsa {
                        let base = 21 + 4 * k;
                        w.push(base | ((base + 1) << 8) | ((base + 2) << 16) | ((base + 3) << 24));
                    }
                    inputs.push(learn::bytes(&w));
                }
            }
        }
        let outcomes = self.mc.disassemble(&inputs)?;
        for (k, r) in rows.iter_mut().enumerate() {
            // Sampling instructions print their NSA form with two spaces after the mnemonic.
            let wide = (0..16).any(|idx| {
                learn::whole(
                    &outcomes[(k * 16 + idx) * 4 + 1],
                    inputs[(k * 16 + idx) * 4 + 1].len(),
                )
                .is_some_and(|t| t.contains("  "))
            });
            if wide {
                r.flags = if r.flags == "0" {
                    "memflags::NSA_WIDE".into()
                } else {
                    format!("{} | memflags::NSA_WIDE", r.flags)
                };
            }
            for idx in 0..16 {
                let base = (k * 16 + idx) * 4;
                // The contiguous form's register tuple, and the NSA list of the nsa = 3 probe, which LLVM prints
                // with the opcode's exact address count (up to 13). A single address has no NSA form.
                let printed = |nsa: usize| {
                    let t = learn::whole(&outcomes[base + nsa], inputs[base + nsa].len())?;
                    let s = text::split(&t);
                    s.operands
                        .iter()
                        .find(|o| o.contains("v20") || o.starts_with("v[20:"))
                        .cloned()
                };
                let contiguous = printed(0)
                    .and_then(|a| text::reg(&a))
                    .map(|r| r.count as u8)
                    .unwrap_or(0);
                // LLVM lists the exact address count when the NSA dwords fit it, and as many registers as the
                // dwords hold (1 + 4k) when they do not: take the first probe whose list fits its dword count
                // without filling it, or the last that fits.
                let mut nsa = contiguous.min(1);
                for k in 1..=3usize {
                    if let Some(list) = printed(k) {
                        let c = list.matches('v').count();
                        if c > 1 && (c - 1).div_ceil(4) == k {
                            nsa = c as u8;
                            if c < 1 + 4 * k {
                                break;
                            }
                        }
                    }
                }
                r.addr = [r.addr[0], r.addr[1]];
                r.addr[0][idx] = contiguous;
                r.addr[1][idx] = nsa;
            }
        }
        Ok(())
    }

    /// MTBUF format names by format value.
    fn mtbuf_formats(&mut self) -> Result<Vec<Option<String>>> {
        let inputs: Vec<Vec<u8>> = (0..128)
            .map(|f| {
                let [w0, w1] = families::mtbuf_words(0, f);
                learn::bytes(&[w0 | (1 << 12), w1 | (30 << 24) | (5 << 16) | (10 << 8) | 20])
            })
            .collect();
        let outcomes = self.mc.disassemble(&inputs)?;
        let mut out = Vec::new();
        for (f, o) in outcomes.iter().enumerate() {
            let Some(t) = learn::single(o) else {
                out.push(None);
                continue;
            };
            let s = text::split(&t);
            let name = s
                .modifiers
                .iter()
                .find_map(|m| m.strip_prefix("format:"))
                .map(|m| m.trim_start_matches('[').trim_end_matches(']').to_string());
            if name.is_none() && f != 1 {
                bail!("MTBUF format {f} printed no format: {t}");
            }
            out.push(name);
        }
        Ok(out)
    }
}

/// SOPK/SOPP: an operand LLVM prints in a special syntax (`hwreg(...)`, `vmcnt(...)`, `sendmsg(...)`) is the
/// 16-bit immediate; the flag records how a plain immediate prints: 1 decimal, 2 hexadecimal, 3 special syntax,
/// 4 decimal up to 64 and hexadecimal above (LLVM's inline-integer rule). `small` is each row's text with the
/// immediate 5.
fn immediate_style(rows: &mut [Row], small: &[Option<String>]) {
    for (r, small) in rows.iter_mut().zip(small) {
        let mut style = 0;
        let small_hex = small.as_deref().is_some_and(|t| t.contains("0x5"));
        for s in r.slots.iter_mut() {
            if s.0 == "Simm16" {
                let st = match (r.text.contains("0x1234"), small_hex) {
                    (false, _) => 1,
                    (true, true) => 2,
                    (true, false) => 4,
                };
                style = style.max(st);
            } else if s.0.starts_with("Fixed(") && !s.0.contains("s0") {
                *s = ("Simm16".into(), 0, "None");
                style = 3;
            }
        }
        r.flags = style.to_string();
    }
}

/// MUBUF/MTBUF/FLAT: store and atomic flags from the mnemonic.
fn memory_flags(rows: &mut [Row]) {
    for r in rows.iter_mut() {
        let mut flags = Vec::new();
        if r.name.contains("store") {
            flags.push("memflags::STORE");
        }
        if r.name.contains("atomic") {
            flags.push("memflags::ATOMIC");
        }
        r.flags = if flags.is_empty() {
            "0".into()
        } else {
            flags.join(" | ")
        };
    }
}
