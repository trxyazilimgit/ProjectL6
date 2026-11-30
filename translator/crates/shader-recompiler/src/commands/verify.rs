//! `verify-decoder`: compares the native decoder with llvm-mc on a corpus of staged programs.
//!
//! Every program is decoded natively; each distinct instruction (by its bytes) is then given to llvm-mc on a line
//! of its own, with the native decoder's boundaries, and the two texts are compared. Disagreements in the classes
//! where llvm-mc 21 is known to misread console code are counted separately from unexplained ones:
//!
//! * `sgpr-range-into-vcc`: an SGPR range reaching s106/s107, which LLVM rejects;
//! * `vop3p-literal`: a VOP3P literal, which LLVM drops (printing the inline constant 0);
//! * `vopc-dpp`: VOPC with DPP, which LLVM's gfx10 decoder does not decode;
//! * `llvm-crash`: llvm-mc crashes on the instruction alone.

use crate::corpus;
use anyhow::{Context, Result};
use llvm_mc::{LlvmMc, Outcome};
use rdna2_decode::listing::Program;
use rdna2_decode::{Encoding, Form, Instruction, Value};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Options of a verification run.
pub struct Options {
    /// Corpus folders (each with `fspx/`).
    pub corpus: Vec<PathBuf>,
    /// Decode at most this many programs per folder.
    pub limit: Option<usize>,
    /// Worker threads (llvm-mc processes).
    pub jobs: usize,
    /// llvm-mc executable.
    pub llvm_mc: PathBuf,
    /// `--mcpu` for llvm-mc.
    pub mcpu: String,
    /// Where to write the full report.
    pub report: Option<PathBuf>,
}

/// One distinct instruction of the corpus.
struct Distinct {
    text: String,
    known: Option<&'static str>,
    encoding: Encoding,
    count: usize,
    first: String,
}

/// The known llvm-mc bug class an instruction falls in, from its decoded form.
fn known_class(ins: &Instruction) -> Option<&'static str> {
    let into_vcc = ins.operands.iter().any(|o| match o.value {
        Value::Sgpr { index, count } => count > 1 && u32::from(index) + u32::from(count) > 106,
        _ => false,
    });
    if into_vcc {
        Some("sgpr-range-into-vcc")
    } else if ins.encoding == Encoding::Vop3p
        && ins
            .operands
            .iter()
            .any(|o| matches!(o.value, Value::Literal(_)))
    {
        Some("vop3p-literal")
    } else if ins.encoding == Encoding::Vopc && matches!(ins.form, Form::Dpp | Form::Dpp8) {
        Some("vopc-dpp")
    } else {
        None
    }
}

/// Runs the verification and prints the summary.
pub fn run(opts: &Options) -> Result<()> {
    let mut programs = Vec::new();
    for dir in &opts.corpus {
        let mut list = corpus::list(dir)?;
        if let Some(n) = opts.limit {
            list.truncate(n);
        }
        programs.extend(list);
    }
    eprintln!("decoding {} programs", programs.len());
    let distinct: Mutex<HashMap<Vec<u8>, Distinct>> = Mutex::new(HashMap::new());
    let stats = Mutex::new((0usize, 0usize, 0usize)); // programs, instructions, undecoded words
    let undecoded: Mutex<BTreeMap<String, usize>> = Mutex::new(BTreeMap::new());
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..opts.jobs {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(p) = programs.get(i) else { break };
                let Ok(Some((code, _, _))) = p.code() else {
                    continue;
                };
                let prog = Program::decode(&code);
                let mut local: HashMap<Vec<u8>, Distinct> = HashMap::new();
                for (pc, ins) in &prog.instructions {
                    let bytes = code[*pc..*pc + ins.size].to_vec();
                    local
                        .entry(bytes)
                        .or_insert_with(|| Distinct {
                            text: ins.to_llvm(),
                            known: known_class(ins),
                            encoding: ins.encoding,
                            count: 0,
                            first: p.name.clone(),
                        })
                        .count += 1;
                }
                {
                    let mut u = undecoded.lock().unwrap();
                    for e in &prog.errors {
                        let key = match e {
                            rdna2_decode::DecodeError::UnknownOpcode {
                                encoding, opcode, ..
                            } => {
                                format!("{encoding} opcode 0x{opcode:x}")
                            }
                            rdna2_decode::DecodeError::UnknownEncoding { word, .. } => {
                                format!("reserved encoding {:02b}..", word >> 26)
                            }
                            rdna2_decode::DecodeError::Truncated { .. } => {
                                "truncated at the end of the code".into()
                            }
                            rdna2_decode::DecodeError::ReservedOperand { encoding, .. } => {
                                format!("{encoding} with a reserved source code")
                            }
                        };
                        *u.entry(key).or_default() += 1;
                    }
                    let mut st = stats.lock().unwrap();
                    st.0 += 1;
                    st.1 += prog.instructions.len();
                    st.2 += prog.errors.len();
                }
                let mut d = distinct.lock().unwrap();
                for (k, v) in local {
                    d.entry(k).and_modify(|e| e.count += v.count).or_insert(v);
                }
            });
        }
    });
    let distinct = distinct.into_inner().unwrap();
    let (n_prog, n_ins, n_undecoded) = stats.into_inner().unwrap();
    eprintln!(
        "{n_prog} programs, {n_ins} instructions, {} distinct, {n_undecoded} undecoded words",
        distinct.len()
    );

    let entries: Vec<(&Vec<u8>, &Distinct)> = distinct.iter().collect();
    let mc = LlvmMc::new(&opts.llvm_mc, &opts.mcpu);
    let chunk = 20_000;
    let chunks: Vec<&[(&Vec<u8>, &Distinct)]> = entries.chunks(chunk).collect();
    let results: Mutex<Vec<(usize, Vec<Outcome>)>> = Mutex::new(Vec::new());
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::new();
        for _ in 0..opts.jobs {
            handles.push(s.spawn(|| -> Result<()> {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(c) = chunks.get(i) else {
                        return Ok(());
                    };
                    let inputs: Vec<&[u8]> = c.iter().map(|(b, _)| b.as_slice()).collect();
                    let out = mc.disassemble(&inputs).context("running llvm-mc")?;
                    results.lock().unwrap().push((i, out));
                    let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                    eprint!("\rllvm-mc: {n}/{} batches", chunks.len());
                }
            }));
        }
        for h in handles {
            h.join().expect("worker panicked")?;
        }
        Ok(())
    })?;
    eprintln!();
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|(i, _)| *i);
    let mut outcomes: Vec<Outcome> = results.into_iter().flat_map(|(_, o)| o).collect();

    // Disagreements are checked again with each instruction alone in its llvm-mc run: an input llvm-mc reads
    // differently in a batch (it shifted onto a neighbour) gets its own result.
    let suspects: Vec<usize> = (0..entries.len())
        .filter(|&i| entries[i].1.known.is_none() && text_of(&outcomes[i]) != entries[i].1.text)
        .collect();
    eprintln!("re-checking {} disagreements one by one", suspects.len());
    let next = AtomicUsize::new(0);
    let redone: Mutex<Vec<(usize, Outcome)>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..opts.jobs {
            s.spawn(|| {
                while let Some(&i) = suspects.get(next.fetch_add(1, Ordering::Relaxed)) {
                    if let Ok(mut o) = mc.disassemble(&[entries[i].0.as_slice()]) {
                        redone.lock().unwrap().push((i, o.remove(0)));
                    }
                }
            });
        }
    });
    for (i, o) in redone.into_inner().unwrap() {
        outcomes[i] = o;
    }

    let mut report = Report::default();
    for ((bytes, d), outcome) in entries.iter().zip(&outcomes) {
        report.add(bytes, d, outcome);
    }
    let mut text = report.render(n_prog, n_ins, distinct.len(), n_undecoded);
    let mut undecoded: Vec<(String, usize)> = undecoded.into_inner().unwrap().into_iter().collect();
    undecoded.sort_by(|a, b| b.1.cmp(&a.1));
    text.push_str(
        "
== undecoded words (data in the code range, or opcodes LLVM does not know) ==
",
    );
    for (k, n) in &undecoded {
        writeln!(text, "  {n:>8}  {k}").unwrap();
    }
    println!(
        "{}",
        report.summary(n_prog, n_ins, distinct.len(), n_undecoded)
    );
    if let Some(path) = &opts.report {
        write_report(path, &text)?;
        println!("full report: {}", path.display());
    }
    Ok(())
}

fn write_report(path: &Path, text: &str) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, text).with_context(|| format!("writing {}", path.display()))
}

/// A mismatch example.
struct Example {
    bytes: String,
    ours: String,
    llvm: String,
    program: String,
}

/// Counts by category: distinct instructions and occurrences, with a few examples.
#[derive(Default)]
struct Group {
    distinct: usize,
    occurrences: usize,
    examples: Vec<Example>,
}

impl Group {
    fn add(&mut self, d: &Distinct, bytes: &[u8], llvm: String) {
        self.distinct += 1;
        self.occurrences += d.count;
        if self.examples.len() < 4 {
            self.examples.push(Example {
                bytes: bytes.iter().map(|b| format!("{b:02x}")).collect(),
                ours: d.text.clone(),
                llvm,
                program: d.first.clone(),
            });
        }
    }
}

#[derive(Default)]
struct Report {
    matched: Group,
    known: BTreeMap<&'static str, Group>,
    unexplained: BTreeMap<String, Group>,
}

/// The text llvm-mc printed for an input.
fn text_of(outcome: &Outcome) -> String {
    match outcome {
        Outcome::Printed(p) if p.len() == 1 => p[0].text.clone(),
        Outcome::Printed(p) if p.is_empty() => "<rejected>".into(),
        Outcome::Printed(p) => p
            .iter()
            .map(|x| x.text.as_str())
            .collect::<Vec<_>>()
            .join(" | "),
        Outcome::Crashed => "<crash>".into(),
        Outcome::Marker => "<marker>".into(),
    }
}

/// Text with runs of spaces collapsed.
fn normalize(t: &str) -> String {
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// LLVM's text without `/*...*/` comments.
fn strip_comments(t: &str) -> String {
    let mut out = String::new();
    let mut rest = t;
    while let Some(i) = rest.find("/*") {
        out.push_str(&rest[..i]);
        rest = rest[i..].find("*/").map_or("", |j| &rest[i + j + 2..]);
    }
    out.push_str(rest);
    out
}

impl Report {
    fn add(&mut self, bytes: &[u8], d: &Distinct, outcome: &Outcome) {
        let llvm = text_of(outcome);
        if llvm == d.text {
            self.matched.add(d, bytes, llvm);
            return;
        }
        if let Some(k) = d.known {
            self.known.entry(k).or_default().add(d, bytes, llvm);
        } else if normalize(&strip_comments(&llvm)) == normalize(&d.text) {
            // LLVM flags a reserved field value (`/* Invalid dpp_ctrl value */`) and prints the rest the same.
            self.known
                .entry("llvm-invalid-field-comment")
                .or_default()
                .add(d, bytes, llvm);
        } else if matches!(outcome, Outcome::Crashed) {
            self.known
                .entry("llvm-crash")
                .or_default()
                .add(d, bytes, llvm);
        } else {
            let mnemonic = d.text.split_whitespace().next().unwrap_or("").to_string();
            let key = if strip_comments(&llvm) != llvm {
                format!("{} {mnemonic} (llvm prints a warning comment)", d.encoding)
            } else {
                format!("{} {mnemonic}", d.encoding)
            };
            self.unexplained.entry(key).or_default().add(d, bytes, llvm);
        }
    }

    fn summary(
        &self,
        programs: usize,
        instructions: usize,
        distinct: usize,
        undecoded: usize,
    ) -> String {
        let mut s = String::new();
        writeln!(s, "programs decoded:        {programs}").unwrap();
        writeln!(
            s,
            "instructions:            {instructions} ({distinct} distinct)"
        )
        .unwrap();
        writeln!(s, "undecoded words:         {undecoded}").unwrap();
        writeln!(
            s,
            "identical to llvm-mc:    {} distinct, {} occurrences",
            self.matched.distinct, self.matched.occurrences
        )
        .unwrap();
        for (k, g) in &self.known {
            writeln!(
                s,
                "known llvm-mc bug {k:<22} {} distinct, {} occurrences",
                g.distinct, g.occurrences
            )
            .unwrap();
        }
        let (d, o) = self
            .unexplained
            .values()
            .fold((0, 0), |(d, o), g| (d + g.distinct, o + g.occurrences));
        writeln!(
            s,
            "unexplained mismatches:  {d} distinct, {o} occurrences in {} groups",
            self.unexplained.len()
        )
        .unwrap();
        s
    }

    fn render(
        &self,
        programs: usize,
        instructions: usize,
        distinct: usize,
        undecoded: usize,
    ) -> String {
        let mut s = self.summary(programs, instructions, distinct, undecoded);
        let mut section = |title: &str, groups: Vec<(String, &Group)>| {
            writeln!(s, "\n== {title} ==").unwrap();
            for (k, g) in groups {
                writeln!(
                    s,
                    "\n{k}: {} distinct, {} occurrences",
                    g.distinct, g.occurrences
                )
                .unwrap();
                for e in &g.examples {
                    writeln!(
                        s,
                        "  [{}] {}\n    ours: {}\n    llvm: {}",
                        e.bytes, e.program, e.ours, e.llvm
                    )
                    .unwrap();
                }
            }
        };
        section(
            "known llvm-mc bug classes",
            self.known.iter().map(|(k, g)| (k.to_string(), g)).collect(),
        );
        let mut un: Vec<(String, &Group)> = self
            .unexplained
            .iter()
            .map(|(k, g)| (k.clone(), g))
            .collect();
        un.sort_by(|a, b| b.1.occurrences.cmp(&a.1.occurrences));
        section("unexplained mismatches", un);
        s
    }
}
