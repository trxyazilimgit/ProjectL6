//! The rename map: text rules applied to every migrated text file, in a fixed order, each counted under a class.
//!
//! Order: protected lines are masked first (cache/journal signatures and anything listed as data-owned), then
//! links that name the title or the old project are removed, then personal paths become placeholders, then the
//! executable name, the title's names, the publisher, the old project name and the PL6_ switch prefix.

use crate::hidden as h;
use std::collections::BTreeMap;

/// Replacement counts per class, plus the distinct (old -> new) token pairs seen per class.
#[derive(Default, Debug, Clone)]
pub struct Tally {
    pub counts: BTreeMap<String, usize>,
    pub pairs: BTreeMap<String, BTreeMap<(String, String), usize>>,
}

impl Tally {
    pub fn add(&mut self, class: &str, old: &str, new: &str) {
        *self.counts.entry(class.to_string()).or_default() += 1;
        let p = self.pairs.entry(class.to_string()).or_default();
        let key = (shorten(old), shorten(new));
        *p.entry(key).or_default() += 1;
    }
    pub fn merge(&mut self, o: &Tally) {
        for (k, v) in &o.counts {
            *self.counts.entry(k.clone()).or_default() += v;
        }
        for (k, m) in &o.pairs {
            let p = self.pairs.entry(k.clone()).or_default();
            for (kk, v) in m {
                *p.entry(kk.clone()).or_default() += v;
            }
        }
    }
    pub fn total(&self) -> usize {
        self.counts.values().sum()
    }
}

fn shorten(s: &str) -> String {
    if s.chars().count() > 90 {
        let t: String = s.chars().take(87).collect();
        format!("{t}...")
    } else {
        s.to_string()
    }
}

/// Lines that must stay byte-identical (cache and journal signatures, data-owned names).
pub struct Protect {
    pub needles: Vec<String>,
}

impl Protect {
    pub fn default_set() -> Protect {
        Protect {
            needles: vec![
                // cache / journal / blob signatures (see the migration notes): format IDs, never renamed
                "0x4f53504c".into(), // "LPSO" cached PSO blob
                "{'L', 'E', 'O', 'P', 'S', 'O', 'J', '1'}".into(), // PSO journal file magic
                "0x31434552".into(), // "REC1" journal record tag
                "0x4d565053".into(), // "SPVM" SPIR-V meta cache
                "0x314C504Cu".into(), // "LPL1" pipeline library blob
                "0x3143534Cu".into(), // "LSC1" shader cache disk magic
            ],
        }
    }
}

const MASK_OPEN: char = '\u{E000}';
const MASK_CLOSE: char = '\u{E001}';

fn is_word(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// Applies `f` to the text outside protected lines.
fn masked(text: &str, protect: &Protect, f: impl FnOnce(&str) -> String) -> (String, usize) {
    let mut kept: Vec<String> = Vec::new();
    let mut work = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        if protect.needles.iter().any(|n| line.contains(n.as_str())) {
            work.push(MASK_OPEN);
            work.push_str(&kept.len().to_string());
            work.push(MASK_CLOSE);
            kept.push(line.to_string());
        } else {
            work.push_str(line);
        }
    }
    let n = kept.len();
    let done = f(&work);
    if n == 0 {
        return (done, 0);
    }
    let mut out = String::with_capacity(done.len());
    let mut rest = done.as_str();
    while let Some(p) = rest.find(MASK_OPEN) {
        out.push_str(&rest[..p]);
        let after = &rest[p + MASK_OPEN.len_utf8()..];
        let q = after.find(MASK_CLOSE).expect("mask");
        let idx: usize = after[..q].parse().expect("mask index");
        out.push_str(&kept[idx]);
        rest = &after[q + MASK_CLOSE.len_utf8()..];
    }
    out.push_str(rest);
    (out, n)
}

/// Case-insensitive ASCII find from `from`.
fn find_ci(hay: &str, needle: &str, from: usize) -> Option<usize> {
    let h = hay.as_bytes();
    let nd = needle.as_bytes();
    if nd.is_empty() || h.len() < nd.len() {
        return None;
    }
    let mut i = from;
    while i + nd.len() <= h.len() {
        if h[i].eq_ignore_ascii_case(&nd[0]) && h[i..i + nd.len()].eq_ignore_ascii_case(nd) {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Replace every occurrence found by `matcher(text, from) -> Option<(start, end)>` with `repl(matched)`.
fn replace_with(
    text: &str,
    class: &str,
    tally: &mut Tally,
    mut matcher: impl FnMut(&str, usize) -> Option<(usize, usize)>,
    mut repl: impl FnMut(&str) -> Option<String>,
) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut from = 0;
    while let Some((s, e)) = matcher(text, from) {
        let m = &text[s..e];
        match repl(m) {
            Some(r) => {
                out.push_str(&text[last..s]);
                out.push_str(&r);
                tally.add(class, m, &r);
                last = e;
                from = e;
            }
            None => from = s + 1,
        }
        if from >= text.len() {
            break;
        }
    }
    out.push_str(&text[last..]);
    out
}

/// URLs (with or without a scheme for the common hosts) that name the title, the publisher or the old project.
fn remove_links(text: &str, t: &mut Tally) -> String {
    let bad: Vec<String> = vec![
        h::old_name_lower(),
        h::title_abbrev().to_lowercase(),
        h::title_long().to_lowercase().replace(' ', ""),
        h::publisher().to_lowercase(),
        "steamgriddb".into(),
    ];
    let starts = ["https://", "http://", "github.com/", "www."];
    replace_with(
        text,
        "link removed",
        t,
        |s, from| {
            let mut best: Option<usize> = None;
            for st in starts {
                if let Some(p) = find_ci(s, st, from) {
                    // "github.com/" inside an https:// URL is found through the scheme
                    best = Some(best.map_or(p, |b: usize| b.min(p)));
                }
            }
            let p = best?;
            let b = s.as_bytes();
            let mut e = p;
            while e < b.len() && !b" \t\r\n)]>\"'`|,".contains(&b[e]) {
                e += 1;
            }
            Some((p, e))
        },
        |m| {
            let l = m.to_lowercase().replace(['-', '_', ' '], "");
            if bad.iter().any(|w| l.contains(&w.replace(['-', '_', ' '], ""))) {
                Some("<link removed>".to_string())
            } else {
                None
            }
        },
    )
}

/// Matches a path written with any separators (\, \\, /) case-insensitively: segments separated by runs of / or \.
fn find_path(hay: &str, segs: &[String], from: usize) -> Option<(usize, usize)> {
    let b = hay.as_bytes();
    let first = &segs[0];
    let mut p = from;
    while let Some(s) = find_ci(hay, first, p) {
        let mut i = s + first.len();
        let mut ok = true;
        for seg in &segs[1..] {
            let st = i;
            while i < b.len() && (b[i] == b'\\' || b[i] == b'/') {
                i += 1;
            }
            if i == st || i + seg.len() > b.len() || !b[i..i + seg.len()].eq_ignore_ascii_case(seg.as_bytes()) {
                ok = false;
                break;
            }
            i += seg.len();
        }
        if ok && (i >= b.len() || !is_word(b[i])) {
            return Some((s, i));
        }
        p = s + 1;
    }
    None
}

fn personal_paths(text: &str, docs: bool, t: &mut Tally) -> String {
    let user = h::user_folder();
    let mut table: Vec<(Vec<String>, &str)> = vec![
        (vec!["C:".into(), "Users".into(), user.clone(), "Downloads".into(), format!("{}.Xbox.v1.0.2.1", h::title_abbrev() + "6")], "<game-dir>"),
        (vec!["C:".into(), "Users".into(), user.clone(), "Documents".into(), h::old_name_cap()], "<data-root>"),
        (vec!["C:".into(), "Users".into(), user.clone(), "AppData".into(), "Local".into()], "%LOCALAPPDATA%"),
        (vec!["C:".into(), "Users".into(), user.clone()], "%USERPROFILE%"),
    ];
    if docs {
        // only in prose: in code the default folder string is renamed with the project name instead
        table.push((vec!["Documents".into(), h::old_name_cap()], "<data-root>"));
    }
    let mut s = text.to_string();
    for (segs, repl) in &table {
        s = replace_with(&s, "personal path", t, |x, f| find_path(x, segs, f), |_| Some(repl.to_string()));
    }
    s
}

fn case_like(src: &str, lower: &str) -> String {
    if src.bytes().all(|c| !c.is_ascii_lowercase()) {
        lower.to_uppercase()
    } else {
        lower.to_string()
    }
}

/// The old executable stem, in any case, also inside identifiers (`<stem>_tls_host`, `.<stem>-temp`).
fn exe_name(text: &str, t: &mut Tally) -> String {
    let stem = h::old_exe_lower();
    replace_with(text, "executable name", t, |s, f| find_ci(s, &stem, f).map(|p| (p, p + stem.len())), |m| {
        Some(case_like(m, "projectl6rt"))
    })
}

/// A fixed word with ASCII word boundaries on both sides (case-sensitive unless `ci`).
fn find_word(hay: &str, w: &str, from: usize, ci: bool, right_ok: impl Fn(&[u8], usize) -> bool) -> Option<(usize, usize)> {
    let b = hay.as_bytes();
    let mut p = from;
    loop {
        let s = if ci { find_ci(hay, w, p)? } else { hay[p..].find(w).map(|x| x + p)? };
        let e = s + w.len();
        let left = s == 0 || !b[s - 1].is_ascii_alphanumeric();
        if left && right_ok(b, e) {
            return Some((s, e));
        }
        p = s + 1;
    }
}

fn not_alnum_at(b: &[u8], e: usize) -> bool {
    e >= b.len() || !b[e].is_ascii_alphanumeric()
}

/// The title's names in prose and identifiers.
fn title_names(text: &str, t: &mut Tally) -> String {
    let ab = h::title_abbrev();
    let long = h::title_long();
    let pred = "the predecessor title";
    let cur = "Project L6";
    let rules: Vec<(String, &str, bool)> = vec![
        (format!("{long} VI"), cur, true),
        (format!("{long} V"), pred, true),
        (format!("{long}"), cur, true),
        (format!("{ab}6-Asset-Info"), "community asset reference", false),
        (format!("{ab} VI"), cur, false),
        (format!("{ab}VI"), cur, false),
        (format!("{ab} 6"), cur, false),
        (format!("{ab}6"), cur, false),
        (format!("{ab} V"), pred, false),
        (format!("{ab}V"), pred, false),
        (format!("{ab} 5"), pred, false),
        (format!("{ab}5"), pred, false),
        (ab.clone(), cur, false),
        (ab.to_lowercase(), "community", false),
    ];
    let mut s = text.to_string();
    for (w, r, ci) in &rules {
        s = replace_with(&s, "title name", t, |x, f| find_word(x, w, f, *ci, not_alnum_at), |_| Some(r.to_string()));
    }
    s
}

fn publisher_names(text: &str, t: &mut Tally) -> String {
    let p = h::publisher();
    let parent = h::publisher_parent();
    let rules: Vec<(String, &str, bool)> = vec![
        (format!("{p} Social Club"), "the publisher's launcher", true),
        (format!("{p} Games"), "the publisher", true),
        (format!("{parent} Interactive"), "the publisher's parent company", false),
        (parent.clone(), "the publisher's parent company", false),
        (p.clone(), "the publisher", true),
    ];
    let mut s = text.to_string();
    for (w, r, ci) in &rules {
        s = replace_with(&s, "publisher name", t, |x, f| find_word(x, w, f, *ci, not_alnum_at), |_| Some(r.to_string()));
    }
    s
}

/// The old project name: UPPER -> PROJECTL6, Capitalised -> ProjectL6, lower -> pl6 (namespace, file names).
/// The default package identifier keeps its length (32 characters, the title reads a fixed-size field).
fn old_project_name(text: &str, t: &mut Tally) -> String {
    let pkg = h::old_package_id();
    let mut s = text.replace(&pkg, "ProjectL6PackageIdentifier000000");
    let n = text.matches(&pkg).count();
    for _ in 0..n {
        t.add("package identifier", &pkg, "ProjectL6PackageIdentifier000000");
    }
    for (old, new) in [(h::old_name_upper(), "PROJECTL6"), (h::old_name_cap(), "ProjectL6"), (h::old_name_lower(), "pl6")] {
        s = replace_with(&s, "old project name", t, |x, f| x[f..].find(old.as_str()).map(|p| (p + f, p + f + old.len())), |_| {
            Some(new.to_string())
        });
    }
    s
}

/// `PL6_X` upper-case tokens (switches, log tags, build options) -> `PROJECTL6_X`.
fn pl6_prefix(text: &str, t: &mut Tally) -> String {
    replace_with(
        text,
        "PL6_ prefix",
        t,
        |s, from| {
            let b = s.as_bytes();
            let mut p = from;
            while let Some(q) = s[p..].find("PL6_").map(|x| x + p) {
                let left = q == 0 || !is_word(b[q - 1]);
                let mut e = q + 4;
                while e < b.len() && (b[e].is_ascii_uppercase() || b[e].is_ascii_digit() || b[e] == b'_') {
                    e += 1;
                }
                if left && e > q + 4 && (e >= b.len() || !b[e].is_ascii_lowercase()) {
                    return Some((q, e));
                }
                p = q + 1;
            }
            None
        },
        |m| Some(format!("PROJECTL6_{}", &m[4..])),
    )
}

/// All text rules in order. Returns the new text; the tally gets one entry per replacement.
pub fn apply(text: &str, docs: bool, protect: &Protect, t: &mut Tally) -> String {
    let (out, kept) = masked(text, protect, |s| {
        let s = remove_links(s, t);
        let s = personal_paths(&s, docs, t);
        let s = exe_name(&s, t);
        let s = title_names(&s, t);
        let s = publisher_names(&s, t);
        let s = old_project_name(&s, t);
        pl6_prefix(&s, t)
    });
    for _ in 0..kept {
        t.counts.entry("protected line kept".into()).and_modify(|c| *c += 1).or_insert(1);
    }
    out
}

/// Rules for a relative file path (file and folder names).
pub fn apply_path(path: &str, t: &mut Tally) -> String {
    let p = exe_name(path, t);
    old_project_name(&p, t)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(s: &str) -> String {
        let mut t = Tally::default();
        apply(s, true, &Protect::default_set(), &mut t)
    }
    fn up(s: &str) -> String {
        h::rot13(s)
    }

    #[test]
    fn old_name_forms() {
        // namespace, macro, class name, env switch, path
        let src = up("anzrfcnpr yrbavqn { } YRBAVQN_SBB Yrbavqn::Jvaqbj %YBPNYNCCQNGN%\\Yrbavqn\\fnirf");
        assert_eq!(run(&src), "namespace pl6 { } PROJECTL6_FOO ProjectL6::Window %LOCALAPPDATA%\\ProjectL6\\saves");
    }

    #[test]
    fn exe_name_keeps_case() {
        let src = up("tgn6eg.rkr tgn6eg_gyf_ubfg.qyy TGN6EG_FQX .tgn6eg-grzc");
        assert_eq!(run(&src), "projectl6rt.exe projectl6rt_tls_host.dll PROJECTL6RT_SDK .projectl6rt-temp");
    }

    #[test]
    fn pl6_prefix_only_upper_tokens() {
        assert_eq!(run("PL6_GPU_TIMES over; pl6_env_one(\"PL6_X\"); XPL6_Y; PL6_dlss"), "PROJECTL6_GPU_TIMES over; pl6_env_one(\"PROJECTL6_X\"); XPL6_Y; PL6_dlss");
        // idempotent
        assert_eq!(run("PROJECTL6_GPU_TIMES"), "PROJECTL6_GPU_TIMES");
    }

    #[test]
    fn title_names_and_false_positives() {
        let src = up("Gur TGN IV ohvyq, abg TGN I; Tenaq Gursg Nhgb IV. bcNeovgenelSybngTGNYGREN cebpGnTGNoyr OvaqvatGnoyr");
        let kept = up("bcNeovgenelSybngTGNYGREN cebpGnTGNoyr OvaqvatGnoyr");
        assert_eq!(run(&src), format!("The Project L6 build, not the predecessor title; Project L6. {kept}"));
        // a lower-case org name of the abbreviation (third-party project) becomes neutral
        assert_eq!(run(&up("[tgn-bc/urvtugznc]")), "[community-op/heightmap]");
    }

    #[test]
    fn publisher_and_plain_prose() {
        let src = up("Ab Ebpxfgne freivprf; Ebpxfgne Fbpvny Pyho; qenjf gnxr gjb nethzragf");
        let kept = up("qenjf gnxr gjb nethzragf");
        assert_eq!(run(&src), format!("No the publisher services; the publisher's launcher; {kept}"));
    }

    #[test]
    fn links_removed() {
        let src = up("frr [K](uggcf://tvguho.pbz/fbzrbar/TGN6-Nffrg-Vasb/oybo/znva/n.zq) naq uggcf://tvguho.pbz/XuebabfTebhc/FCVEI-Urnqref");
        assert_eq!(run(&src), "see [X](<link removed>) and https://github.com/KhronosGroup/SPIRV-Headers");
    }

    #[test]
    fn personal_paths_any_separator() {
        let src = up("P:\\\\Hfref\\\\lhfhs\\\\Qbphzragf\\\\Yrbavqn\\\\funqref_i3 naq P:/Hfref/lhfhs/NccQngn/Ybpny/K");
        assert_eq!(run(&src), "<data-root>\\\\shaders_v3 and %LOCALAPPDATA%/X");
    }

    #[test]
    fn package_identifier_keeps_length() {
        let src = format!("\"{}\"", h::old_package_id());
        let out = run(&src);
        assert_eq!(out, "\"ProjectL6PackageIdentifier000000\"");
        assert_eq!(out.len(), src.len());
    }

    #[test]
    fn protected_signature_lines_untouched() {
        let line = format!("constexpr char kMagic[8] = {{'L', 'E', 'O', 'P', 'S', 'O', 'J', '1'}};  // {} PL6_X\n", h::old_name_cap());
        let src = format!("{line}PL6_Y\n");
        let out = run(&src);
        assert!(out.starts_with(&line));
        assert!(out.ends_with("PROJECTL6_Y\n"));
    }

    #[test]
    fn whole_rule_set_is_idempotent() {
        let src = format!("{} PL6_X", up("Yrbavqn TGN IV tgn6eg Ebpxfgne uggcf://k.bet/Yrbavqn P:\\Hfref\\lhfhs\\Qbphzragf\\Yrbavqn"));
        let once = run(&src);
        assert_eq!(run(&once), once);
    }

    #[test]
    fn file_paths() {
        let mut t = Tally::default();
        assert_eq!(apply_path(&up("ehagvzr/kzn_qrpbqre/yrbavqn_kzn2_qrpbqre.u"), &mut t), "runtime/xma_decoder/pl6_xma2_decoder.h");
    }
}
