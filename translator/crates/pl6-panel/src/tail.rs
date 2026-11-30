//! Incremental tail of a log that is still being written: remembers the offset, reads only what was added
//! (a bounded amount per poll), and notices a truncation or a replaced file (a script moves the old log aside
//! and starts a new one under the same name; Windows may even keep the old creation time then, so the first
//! bytes are compared too).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// How much of an existing log the first poll reads (from its end).
pub const FIRST_READ: u64 = 16 << 20;
/// At most this much per poll (a log growing faster is caught up over several polls).
pub const PER_POLL: u64 = 8 << 20;
const HEAD: usize = 256;

/// The result of one poll.
#[derive(Debug, Default)]
pub struct Poll {
    /// The file was replaced or truncated: everything parsed before belongs to another file.
    pub reset: bool,
    /// Complete new lines.
    pub lines: Vec<String>,
    /// These lines come from the first read of an existing file (not seen live).
    pub first_read: bool,
    /// The file exists.
    pub exists: bool,
    /// More is waiting (the per-poll cap was hit).
    pub behind: bool,
}

/// One tailed file.
#[derive(Debug)]
pub struct Tailer {
    path: PathBuf,
    offset: u64,
    head: Vec<u8>,
    partial: Vec<u8>,
    started: bool,
    catching: bool,
}

impl Tailer {
    /// A tailer of `path` (nothing read yet).
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Tailer { path: path.into(), offset: 0, head: Vec::new(), partial: Vec::new(), started: false, catching: false }
    }

    /// The offset read up to.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Starts over at the next poll (as on a new file).
    pub fn restart(&mut self) {
        self.started = false;
        self.offset = 0;
        self.head.clear();
        self.partial.clear();
    }

    /// Reads what was added since the last poll.
    pub fn poll(&mut self) -> Poll {
        let mut out = Poll::default();
        let Ok(mut f) = File::open(&self.path) else {
            if self.started {
                self.restart();
                out.reset = true;
            }
            return out;
        };
        out.exists = true;
        let len = f.metadata().map_or(0, |m| m.len());
        let mut head = vec![0u8; HEAD.min(len as usize)];
        if f.read_exact(&mut head).is_err() {
            head.clear();
        }
        if self.started {
            let replaced = len < self.offset || !head.starts_with(&self.head[..self.head.len().min(head.len())]);
            if replaced {
                self.restart();
                out.reset = true;
            }
        }
        let mut initial = false;
        if !self.started {
            self.started = true;
            self.catching = true;
            initial = true;
            self.offset = len.saturating_sub(FIRST_READ);
            self.partial.clear();
        }
        // The head grows until HEAD bytes are known.
        if head.len() > self.head.len() {
            self.head = head;
        }
        if len <= self.offset {
            self.catching = false;
            return out;
        }
        let want = (len - self.offset).min(PER_POLL);
        out.behind = len - self.offset > PER_POLL;
        if f.seek(SeekFrom::Start(self.offset)).is_err() {
            return out;
        }
        let mut buf = vec![0u8; want as usize];
        let got = match f.read(&mut buf) {
            Ok(n) => n,
            Err(_) => return out,
        };
        buf.truncate(got);
        out.first_read = self.catching;
        if !out.behind {
            self.catching = false;
        }
        let skip_first = initial && self.offset > 0;
        self.offset += got as u64;
        let mut data = std::mem::take(&mut self.partial);
        data.extend_from_slice(&buf);
        let mut start = 0;
        let mut first = true;
        for (i, &b) in data.iter().enumerate() {
            if b == b'\n' {
                if !(first && skip_first) {
                    let mut l = &data[start..i];
                    if l.last() == Some(&b'\r') {
                        l = &l[..l.len() - 1];
                    }
                    out.lines.push(String::from_utf8_lossy(l).into_owned());
                }
                first = false;
                start = i + 1;
            }
        }
        self.partial = data[start..].to_vec();
        // A partial line longer than a poll is kept whole only up to 1 MiB.
        if self.partial.len() > 1 << 20 {
            self.partial.clear();
        }
        out
    }
}

/// The last `max` bytes of a file as text (from its first full line); for tests and one-off reads.
#[cfg_attr(not(test), allow(dead_code))]
pub fn read_tail_text(path: &Path, max: u64) -> Option<String> {
    let mut f = File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    let from = len.saturating_sub(max);
    f.seek(SeekFrom::Start(from)).ok()?;
    let mut buf = Vec::new();
    f.take(max).read_to_end(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf).into_owned();
    Some(if from > 0 { text.split_once('\n').map_or(String::new(), |x| x.1.to_string()) } else { text })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("pl6-panel-test-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d.join(name)
    }

    #[test]
    fn incremental_partial_lines_and_rotation() {
        let p = tmp("a.log");
        std::fs::write(&p, "one\r\ntwo\nthr").unwrap();
        let mut t = Tailer::new(&p);
        let r = t.poll();
        assert!(r.first_read && !r.reset);
        assert_eq!(r.lines, ["one", "two"]);
        let mut f = std::fs::OpenOptions::new().append(true).open(&p).unwrap();
        f.write_all(b"ee\nfour\n").unwrap();
        drop(f);
        let r = t.poll();
        assert_eq!(r.lines, ["three", "four"]);
        assert!(t.poll().lines.is_empty());
        // Replaced by a new, shorter file.
        std::fs::write(&p, "new\n").unwrap();
        let r = t.poll();
        assert!(r.reset);
        assert_eq!(r.lines, ["new"]);
        // Replaced by a longer file with other first bytes.
        std::fs::write(&p, "other start, much longer than before\nx\n").unwrap();
        let r = t.poll();
        assert!(r.reset);
        assert_eq!(r.lines.len(), 2);
        // Gone.
        std::fs::remove_file(&p).unwrap();
        assert!(t.poll().reset);
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }

    #[test]
    fn first_read_of_a_large_file_starts_at_a_line() {
        let p = tmp("big.log");
        let line = "x".repeat(99) + "\n";
        let n = (FIRST_READ as usize / line.len()) + 50;
        std::fs::write(&p, line.repeat(n)).unwrap();
        let mut t = Tailer::new(&p);
        let mut total = 0;
        loop {
            let r = t.poll();
            assert!(r.lines.iter().all(|l| l.len() == 99));
            total += r.lines.len();
            if !r.behind {
                break;
            }
        }
        assert!(total < n && total + 60 > FIRST_READ as usize / line.len());
        std::fs::remove_file(&p).unwrap();
    }
}
