//! Splitting LLVM's instruction text into a mnemonic, operands and trailing modifiers.

/// An instruction text split at its top-level commas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Split {
    /// The mnemonic.
    pub mnemonic: String,
    /// The comma-separated operands, without modifiers.
    pub operands: Vec<String>,
    /// The space-separated words after the last operand (`clamp`, `offset:16`, `dmask:0xf`, ...).
    pub modifiers: Vec<String>,
}

/// Splits `text`. A LLVM operand never contains a top-level space except in the first operand of `exp` and in
/// `s_waitcnt`, which the generator does not split.
pub fn split(text: &str) -> Split {
    let text = text.trim();
    let (mnemonic, rest) = match text.find(char::is_whitespace) {
        Some(i) => (&text[..i], text[i..].trim_start()),
        None => (text, ""),
    };
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for ch in rest.chars() {
        match ch {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            _ => {}
        }
        if ch == ',' && depth == 0 {
            parts.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    let mut modifiers = Vec::new();
    let last = cur.trim().to_string();
    if !last.is_empty() {
        // The last operand ends at its first top-level space; the words after it are modifiers.
        let words = top_level_words(&last);
        let mut words = words.into_iter();
        if parts.is_empty()
            && is_modifier(words.as_slice().first().map(String::as_str).unwrap_or(""))
        {
            modifiers.extend(words.by_ref());
        } else if let Some(first) = words.next() {
            parts.push(first);
            modifiers.extend(words);
        }
    }
    Split {
        mnemonic: mnemonic.to_string(),
        operands: parts,
        modifiers,
    }
}

/// Words of `s` separated by spaces outside brackets.
fn top_level_words(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for ch in s.chars() {
        match ch {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            _ => {}
        }
        if ch == ' ' && depth == 0 {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// True for words LLVM prints as modifiers rather than operands.
fn is_modifier(word: &str) -> bool {
    // `dmask:0xf`, `op_sel:[0,1]` are modifiers; `s[10:11]` (a colon inside brackets) is a register range.
    word.find(':')
        .is_some_and(|c| word.find('[').is_none_or(|b| c < b))
        || matches!(
            word,
            "glc"
                | "slc"
                | "dlc"
                | "gds"
                | "offen"
                | "idxen"
                | "clamp"
                | "unorm"
                | "tfe"
                | "lwe"
                | "a16"
        )
}

/// The text without LLVM's `/*...*/` comments (`v40/*Invalid register, operand has ... class*/`).
pub fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find("/*") {
        out.push_str(&rest[..i]);
        rest = rest[i..].find("*/").map_or("", |j| &rest[i + j + 2..]);
    }
    out.push_str(rest);
    out
}

/// A register operand: file (`s`, `v`, `ttmp`), first register and count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reg {
    /// `'s'`, `'v'` or `'t'` (ttmp).
    pub file: char,
    /// First register number.
    pub first: u32,
    /// Number of registers.
    pub count: u32,
}

/// Parses `s10`, `s[10:11]`, `v[20:23]`, `ttmp4`; strips `-`, `|...|`, `neg(...)`, `abs(...)`, `sext(...)` first.
pub fn reg(token: &str) -> Option<Reg> {
    let t = strip_mods(token);
    let (file, rest) = if let Some(r) = t.strip_prefix("ttmp") {
        ('t', r)
    } else if let Some(r) = t.strip_prefix('s') {
        ('s', r)
    } else if let Some(r) = t.strip_prefix('v') {
        ('v', r)
    } else {
        return None;
    };
    if let Some(range) = rest.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        let (a, b) = range.split_once(':')?;
        let (a, b): (u32, u32) = (a.parse().ok()?, b.parse().ok()?);
        return (b >= a).then_some(Reg {
            file,
            first: a,
            count: b - a + 1,
        });
    }
    let n: u32 = rest.parse().ok()?;
    Some(Reg {
        file,
        first: n,
        count: 1,
    })
}

/// The operand without its source modifiers.
pub fn strip_mods(token: &str) -> &str {
    let mut t = token.trim();
    loop {
        let before = t;
        t = t.trim_start_matches('-');
        if t.len() >= 2 && t.starts_with('|') && t.ends_with('|') {
            t = &t[1..t.len() - 1];
        }
        for f in ["neg(", "abs(", "sext("] {
            if let Some(inner) = t.strip_prefix(f).and_then(|r| r.strip_suffix(')')) {
                t = inner;
            }
        }
        if t == before {
            return t;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_range_operand() {
        assert_eq!(
            split("s_getpc_b64 s[10:11]").operands,
            vec!["s[10:11]".to_string()]
        );
        assert!(split("s_nop dmask:0x1").operands.is_empty());
    }

    #[test]
    fn splits_operands_and_modifiers() {
        let s = split("v_mad_f32 v10, -|v20|, -|v30|, -|v40| clamp mul:2");
        assert_eq!(s.mnemonic, "v_mad_f32");
        assert_eq!(s.operands, ["v10", "-|v20|", "-|v30|", "-|v40|"]);
        assert_eq!(s.modifiers, ["clamp", "mul:2"]);
    }

    #[test]
    fn splits_register_lists() {
        let s = split("image_sample_d  v[9:11], [v20, v22, v18], s[40:47], s[36:39] dmask:0x7 dim:SQ_RSRC_IMG_2D");
        assert_eq!(
            s.operands,
            ["v[9:11]", "[v20, v22, v18]", "s[40:47]", "s[36:39]"]
        );
        assert_eq!(s.modifiers, ["dmask:0x7", "dim:SQ_RSRC_IMG_2D"]);
    }

    #[test]
    fn modifiers_without_operands() {
        let s = split("buffer_gl0_inv");
        assert!(s.operands.is_empty() && s.modifiers.is_empty());
    }

    #[test]
    fn parses_registers() {
        assert_eq!(
            reg("s[10:11]"),
            Some(Reg {
                file: 's',
                first: 10,
                count: 2
            })
        );
        assert_eq!(
            reg("-|v20|"),
            Some(Reg {
                file: 'v',
                first: 20,
                count: 1
            })
        );
        assert_eq!(
            reg("ttmp4"),
            Some(Reg {
                file: 't',
                first: 4,
                count: 1
            })
        );
        assert_eq!(reg("vcc_lo"), None);
        assert_eq!(reg("0x12"), None);
    }
}
