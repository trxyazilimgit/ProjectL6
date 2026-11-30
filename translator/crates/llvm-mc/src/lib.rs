//! Runs LLVM's `llvm-mc` disassembler on gfx10 instructions, one instruction per input line.
//!
//! `llvm-mc --disassemble` decodes each input line as its own byte stream. Fed a whole program it misreads console
//! code (it rejects SGPR ranges that reach s106/s107, drops VOP3P literals, skips VOPC+DPP words), and one misread
//! instruction shifts the rest of the line. Here the caller gives the instruction boundaries: every instruction is a
//! line of its own, followed by a marker line, so each printed instruction is attributed to the input it came from.
//! A batch on which `llvm-mc` crashes is split in halves until the crashing instruction is alone.
//!
//! Used by `rdna2-tablegen` (to learn the opcode tables) and by `shader-recompiler verify-decoder` (to compare the
//! native decoder with LLVM).

#![forbid(unsafe_code)]

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// The marker instruction that separates inputs: `s_waitcnt_depctr 0x1234`. The console compiler never emits this
/// value (it uses 0xffe3 and similar masks); an input with these exact bytes is reported as [`Outcome::Marker`].
pub const MARKER: [u8; 4] = [0x34, 0x12, 0xa3, 0xbf];

/// One instruction as `llvm-mc --show-encoding` printed it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Printed {
    /// The instruction text, without the leading tab and the encoding comment.
    pub text: String,
    /// The encoding LLVM printed: the bytes it would assemble the text to, which can differ from the input.
    pub encoding: Vec<u8>,
}

/// What `llvm-mc` made of one input line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The printed instructions, in order. Empty when LLVM rejected every word; more than one when it decoded the
    /// line as several instructions.
    Printed(Vec<Printed>),
    /// `llvm-mc` crashed on this input alone.
    Crashed,
    /// The input is the marker instruction itself and was not run.
    Marker,
}

/// A located `llvm-mc` executable and the CPU it disassembles for.
#[derive(Clone, Debug)]
pub struct LlvmMc {
    exe: PathBuf,
    mcpu: String,
}

impl LlvmMc {
    /// Uses the given executable and `--mcpu` value (such as `gfx1013`).
    pub fn new(exe: impl Into<PathBuf>, mcpu: impl Into<String>) -> Self {
        Self {
            exe: exe.into(),
            mcpu: mcpu.into(),
        }
    }

    /// Finds `llvm-mc`: `$LLVM_MC`, then `~/.pl6/llvm-mc/llvm-mc(.exe)` (where ProjectL6's setup installs it),
    /// then the `PATH`.
    pub fn locate() -> Option<PathBuf> {
        if let Some(p) = pl6_env::var_os("LLVM_MC") {
            return Some(PathBuf::from(p));
        }
        let exe = if cfg!(windows) {
            "llvm-mc.exe"
        } else {
            "llvm-mc"
        };
        let home = pl6_env::var_os("USERPROFILE").or_else(|| pl6_env::var_os("HOME"));
        if let Some(home) = home {
            let p = Path::new(&home).join(".pl6").join("llvm-mc").join(exe);
            if p.is_file() {
                return Some(p);
            }
        }
        pl6_env::var_os("PATH")
            .into_iter()
            .flat_map(|paths| std::env::split_paths(&paths).collect::<Vec<_>>())
            .map(|dir| dir.join(exe))
            .find(|p| p.is_file())
    }

    /// The executable this instance runs.
    pub fn exe(&self) -> &Path {
        &self.exe
    }

    /// Disassembles each input separately. The result has one [`Outcome`] per input, in order.
    pub fn disassemble<B: AsRef<[u8]>>(&self, inputs: &[B]) -> io::Result<Vec<Outcome>> {
        let mut out = vec![Outcome::Printed(Vec::new()); inputs.len()];
        let runnable: Vec<usize> = (0..inputs.len())
            .filter(|&i| inputs[i].as_ref() != MARKER)
            .collect();
        for (i, o) in out.iter_mut().enumerate() {
            if inputs[i].as_ref() == MARKER {
                *o = Outcome::Marker;
            }
        }
        let refs: Vec<&[u8]> = runnable.iter().map(|&i| inputs[i].as_ref()).collect();
        let mut results = vec![Outcome::Crashed; refs.len()];
        self.run_split(&refs, 0, &mut results)?;
        for (slot, r) in runnable.into_iter().zip(results) {
            out[slot] = r;
        }
        Ok(out)
    }

    /// Runs `inputs`, results to `results[base..]`. After a crash the inputs llvm-mc finished are kept, the next
    /// one is run alone (a crash there marks it), and the run resumes after it: one extra process per crash.
    fn run_split(&self, inputs: &[&[u8]], base: usize, results: &mut [Outcome]) -> io::Result<()> {
        let mut at = 0;
        while at < inputs.len() {
            let (done, complete) = self.run_once(&inputs[at..])?;
            let n = done.len();
            for (i, r) in done.into_iter().enumerate() {
                results[base + at + i] = Outcome::Printed(r);
            }
            at += n;
            if complete || at >= inputs.len() {
                break;
            }
            if n > 0 && overran(&results[base + at - 1], inputs[at - 1]) {
                continue; // the last result read into the marker: resume right after it
            }
            // Output lost in the crashed process's buffer only delays progress: the suspect alone settles it.
            let (alone, ok) = self.run_once(&inputs[at..=at])?;
            results[base + at] = if ok {
                Outcome::Printed(alone.into_iter().next().unwrap_or_default())
            } else {
                Outcome::Crashed
            };
            at += 1;
        }
        Ok(())
    }

    /// One `llvm-mc` process over `inputs`: the results of the inputs it finished (a marker printed after each), and
    /// whether that is all of them (false after a crash).
    fn run_once(&self, inputs: &[&[u8]]) -> io::Result<(Vec<Vec<Printed>>, bool)> {
        let mut src = String::with_capacity(inputs.len() * 48);
        let marker = hex_list(&MARKER);
        for bytes in inputs {
            src.push_str(&hex_list(bytes));
            src.push('\n');
            src.push_str(&marker);
            src.push('\n');
        }
        let mut child = Command::new(&self.exe)
            .args([
                "--disassemble",
                "-arch=amdgcn",
                &format!("--mcpu={}", self.mcpu),
                "--show-encoding",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            // A crash should end the process quickly: no symbolizer, no crash report.
            .env("LLVM_DISABLE_SYMBOLIZATION", "1")
            .env("LLVM_DISABLE_CRASH_REPORT", "1")
            .spawn()?;
        let mut stdin = child.stdin.take().expect("piped stdin");
        let writer = std::thread::spawn(move || {
            // A crashing llvm-mc closes the pipe early; that shows as missing markers, not as an error here.
            let _ = stdin.write_all(src.as_bytes());
        });
        let mut stdout = String::new();
        child
            .stdout
            .take()
            .expect("piped stdout")
            .read_to_string(&mut stdout)?;
        // The exit status is not consulted: a crash shows as missing markers.
        let _ = child.wait()?;
        let _ = writer.join();
        let mut batch = Vec::with_capacity(inputs.len());
        let mut current = Vec::new();
        for line in stdout.lines() {
            let Some(p) = parse_line(line) else { continue };
            if p.encoding == MARKER {
                batch.push(std::mem::take(&mut current));
            } else {
                current.push(p);
            }
        }
        // An input shorter than the instruction llvm-mc reads makes it read on into the marker line, so the outputs
        // after it shift by one. Results are kept up to and including the first such input (its text shows what
        // llvm-mc read), and the caller resumes after it.
        if let Some(k) = batch
            .iter()
            .zip(inputs)
            .position(|(out, inp)| out.iter().map(|p| p.encoding.len()).sum::<usize>() > inp.len())
        {
            batch.truncate(k + 1);
            return Ok((batch, false));
        }
        batch.truncate(inputs.len());
        let complete = batch.len() == inputs.len();
        Ok((batch, complete))
    }
}

/// `0x12,0x34,...` â€” the input syntax `llvm-mc --disassemble` reads.
/// Whether llvm-mc printed more bytes for an input than it has (it read on into the next line).
fn overran(outcome: &Outcome, input: &[u8]) -> bool {
    matches!(outcome, Outcome::Printed(p) if p.iter().map(|x| x.encoding.len()).sum::<usize>() > input.len())
}

/// `0x12,0x34,...` — the input syntax `llvm-mc --disassemble` reads.
fn hex_list(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 5);
    for (i, b) in bytes.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("0x{b:02x}"));
    }
    s
}

/// Parses one output line, `\t<text>  ; encoding: [0x..,...]`.
pub fn parse_line(line: &str) -> Option<Printed> {
    let body = line.strip_prefix('\t')?;
    let at = body.rfind("; encoding: [")?;
    let list = body[at + "; encoding: [".len()..].strip_suffix(']')?;
    let encoding = list
        .split(',')
        .map(|b| u8::from_str_radix(b.trim().trim_start_matches("0x"), 16))
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    Some(Printed {
        text: body[..at].trim_end().to_string(),
        encoding,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_an_output_line() {
        let p = parse_line(
            "\ts_mov_b32 s8, s9                        ; encoding: [0x09,0x03,0x88,0xbe]",
        )
        .unwrap();
        assert_eq!(p.text, "s_mov_b32 s8, s9");
        assert_eq!(p.encoding, vec![0x09, 0x03, 0x88, 0xbe]);
    }

    #[test]
    fn ignores_other_lines() {
        assert!(parse_line("\t.text").is_none());
        assert!(parse_line("<stdin>:1:1: warning: invalid instruction encoding").is_none());
    }

    #[test]
    fn hex_list_syntax() {
        assert_eq!(hex_list(&[0x0a, 0xff]), "0x0a,0xff");
    }
}
