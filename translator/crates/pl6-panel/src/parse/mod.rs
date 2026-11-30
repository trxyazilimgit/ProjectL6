//! Parsers of the jobs' logs: pure functions over lines, unit-tested with real lines.

pub mod gpu_times;
pub mod level;
pub mod play;
pub mod precompile;
pub mod translate;

/// The text after the first `pat`.
pub fn after<'a>(s: &'a str, pat: &str) -> Option<&'a str> {
    s.find(pat).map(|i| &s[i + pat.len()..])
}

/// The number right before the first `pat` (`"12.5 min"` with `" min"` -> 12.5).
pub fn num_before(s: &str, pat: &str) -> Option<f64> {
    let i = s.find(pat)?;
    let head = &s[..i];
    let start = head
        .char_indices()
        .rev()
        .take_while(|(_, c)| c.is_ascii_digit() || *c == '.' || *c == '-')
        .last()
        .map(|(j, _)| j)?;
    parse_f(&head[start..])
}

/// The number right after the first `pat`.
pub fn num_after(s: &str, pat: &str) -> Option<f64> {
    let r = after(s, pat)?;
    let end = r
        .char_indices()
        .find(|(_, c)| !(c.is_ascii_digit() || *c == '.' || *c == '-'))
        .map_or(r.len(), |(j, _)| j);
    parse_f(&r[..end])
}

/// A float (a trailing `.` allowed).
pub fn parse_f(s: &str) -> Option<f64> {
    s.trim().trim_end_matches('.').parse().ok()
}

/// An unsigned integer.
pub fn parse_u(s: &str) -> Option<u64> {
    s.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers() {
        assert_eq!(num_before("ETA 31 min; x", " min"), Some(31.0));
        assert_eq!(num_before("over 9.5 min", " min"), Some(9.5));
        assert_eq!(num_after("working set 28513 MiB", "working set "), Some(28513.0));
        assert_eq!(num_before("no number min", " min"), None);
        assert_eq!(after("a: b", ": "), Some("b"));
    }
}
