//! Numeric literals as `tools/spirv_asm.py` (and SPIRV-Tools' `spirv-as`) read them.

use super::AsmError;

/// Python's `int(tok, 0)`: an optional sign, then decimal (no leading zeros), `0x`, `0o` or `0b` digits, with
/// single underscores allowed between digits.
pub fn parse_int(tok: &str, line: usize) -> Result<i128, AsmError> {
    let bad = || AsmError::new(line, format!("invalid integer literal '{tok}'"));
    let s = tok.trim();
    let (neg, body) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let lower = body.to_ascii_lowercase();
    let (radix, digits) = match lower.get(..2) {
        Some("0x") => (16, &body[2..]),
        Some("0o") => (8, &body[2..]),
        Some("0b") => (2, &body[2..]),
        _ => (10, body),
    };
    // Prefixed literals may start with an underscore (0x_ff); otherwise underscores only separate digits.
    let digits = if radix != 10 {
        digits.strip_prefix('_').unwrap_or(digits)
    } else {
        digits
    };
    if digits.is_empty()
        || digits.starts_with('_')
        || digits.ends_with('_')
        || digits.contains("__")
    {
        return Err(bad());
    }
    let clean: String = digits.chars().filter(|&c| c != '_').collect();
    if radix == 10 && clean.len() > 1 && clean.starts_with('0') && clean.bytes().any(|b| b != b'0')
    {
        return Err(bad());
    }
    let v = i128::from_str_radix(&clean, radix).map_err(|_| bad())?;
    Ok(if neg { -v } else { v })
}

/// The bits of integer literal `tok` for a `width`-bit integer type (see `_int_literal` in spirv_asm.py): an
/// unsigned type takes 0..2^width-1 and no minus sign; a signed type takes its range, or a bare hex literal read
/// as the bit pattern. Returns the value as an unsigned number of max(width, 32) bits.
pub fn int_literal(tok: &str, width: u32, signed: bool, line: usize) -> Result<u64, AsmError> {
    let mut val = parse_int(tok, line)?;
    let kind = if signed { "signed" } else { "unsigned" };
    let fit = || {
        AsmError::new(
            line,
            format!("integer {tok} does not fit in a {width}-bit {kind} integer"),
        )
    };
    let w = i128::from(width);
    if !signed {
        if tok.starts_with('-') {
            return Err(AsmError::new(
                line,
                format!("cannot put a negative number in an unsigned literal: {tok}"),
            ));
        }
        if val >> w != 0 {
            return Err(fit());
        }
    } else if (tok.starts_with("0x") || tok.starts_with("0X")) && val >> w == 0 {
        if val >> (w - 1) != 0 {
            val -= 1 << w;
        }
    } else if !(-(1i128 << (w - 1)) <= val && val < 1i128 << (w - 1)) {
        return Err(fit());
    }
    let keep = width.max(32);
    Ok((val & ((1i128 << keep) - 1)) as u64)
}

/// IEEE layout of a float width: exponent bits, mantissa bits, bias.
fn layout(width: u32) -> Option<(u32, u32, i64)> {
    match width {
        16 => Some((5, 10, 15)),
        32 => Some((8, 23, 127)),
        64 => Some((11, 52, 1023)),
        _ => None,
    }
}

/// `struct.pack` of a double at `width` bits: round to nearest even; a finite value too large for the width
/// raises in Python, which spirv_asm.py turns into an infinity of the literal's sign.
fn pack(v: f64, width: u32, negative_literal: bool) -> u64 {
    match width {
        64 => v.to_bits(),
        32 => {
            let f = v as f32;
            if f.is_infinite() && v.is_finite() {
                // struct.pack('<f') raises OverflowError for finite values beyond f32's range.
                return u64::from(if negative_literal {
                    0xff80_0000u32
                } else {
                    0x7f80_0000
                });
            }
            u64::from(f.to_bits())
        }
        _ => {
            let (h, overflow) = f64_to_f16(v);
            if overflow {
                if negative_literal {
                    0xfc00
                } else {
                    0x7c00
                }
            } else {
                u64::from(h)
            }
        }
    }
}

/// `m >> shift` rounded to nearest, ties to even.
fn round_shift(m: u64, shift: u32) -> u64 {
    if shift == 0 {
        return m;
    }
    let m = u128::from(m);
    if shift >= 100 {
        return 0;
    }
    let q = m >> shift;
    let rem = m & ((1u128 << shift) - 1);
    let half = 1u128 << (shift - 1);
    (if rem > half || (rem == half && q & 1 == 1) {
        q + 1
    } else {
        q
    }) as u64
}

/// Rounds a double to binary16 (round to nearest even). The flag is set when a finite value overflows (Python's
/// `struct.pack('<e')` raises then).
pub fn f64_to_f16(v: f64) -> (u16, bool) {
    let bits = v.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let e64 = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if e64 == 0x7ff {
        // Infinity, or a NaN keeping the top payload bits with the quiet bit set (as Python does).
        return (
            sign | 0x7c00
                | if frac == 0 {
                    0
                } else {
                    ((frac >> 42) as u16) | 0x200
                },
            false,
        );
    }
    if e64 == 0 {
        return (sign, false); // zero, or a double subnormal: far below f16's smallest subnormal
    }
    let exp = e64 - 1023;
    let m = frac | (1u64 << 52);
    if exp >= -14 {
        let mut r = round_shift(m, 42);
        let mut exp = exp;
        if r >= 1 << 11 {
            r >>= 1;
            exp += 1;
        }
        if exp > 15 {
            return (sign | 0x7c00, true);
        }
        (
            sign | (((exp + 15) as u16) << 10) | (r as u16 & 0x3ff),
            false,
        )
    } else {
        // Subnormal: units of 2^-24. A result of 0x400 is the smallest normal, which has the same bits.
        (
            sign | round_shift(m, (42 + (-14 - exp)) as u32) as u16,
            false,
        )
    }
}

/// A SPIR-V float literal (decimal or hex float, with SPIRV-Tools' Inf/NaN spelling) as IEEE bits of `width`.
pub fn float_bits(tok: &str, width: u32, line: usize) -> Result<u64, AsmError> {
    let (exp_bits, mant_bits, bias) = layout(width)
        .ok_or_else(|| AsmError::new(line, format!("unsupported float constant width {width}")))?;
    let bad = || AsmError::new(line, format!("invalid float literal '{tok}'"));
    let exp_max = (1i64 << exp_bits) - 1;
    let sign_shift = exp_bits + mant_bits;
    if let Some(h) = hex_float(tok) {
        let (negative, int_part, frac_part, exp) = h;
        if int_part.is_empty() && frac_part.is_empty() {
            return Err(bad());
        }
        let sign = u64::from(negative);
        let digits = format!("{int_part}{frac_part}");
        let sig = u128::from_str_radix(&digits, 16).map_err(|_| bad())?;
        if sig == 0 {
            return Ok(sign << sign_shift);
        }
        let exp = exp - 4 * frac_part.len() as i64;
        let top = i64::from(127 - sig.leading_zeros()); // bit_length - 1
        let e_biased = exp + top + bias;
        let frac = sig & ((1u128 << top) - 1);
        let mant_of = |frac: u128| -> u64 {
            if top <= i64::from(mant_bits) {
                (frac << (i64::from(mant_bits) - top)) as u64
            } else {
                (frac >> (top - i64::from(mant_bits))) as u64
            }
        };
        if e_biased == exp_max {
            return Ok((sign << sign_shift) | ((exp_max as u64) << mant_bits) | mant_of(frac));
        }
        if e_biased > exp_max {
            return Ok((sign << sign_shift) | ((exp_max as u64) << mant_bits));
        }
        if 0 < e_biased && e_biased < exp_max && top <= i64::from(mant_bits) {
            return Ok((sign << sign_shift) | ((e_biased as u64) << mant_bits) | mant_of(frac));
        }
        // float.fromhex, then pack: subnormals and literals with more digits than the width holds.
        let mut v = sig as f64 * 2f64.powi(exp as i32);
        if negative {
            v = -v;
        }
        if v.is_infinite() {
            return Ok((sign << sign_shift) | ((exp_max as u64) << mant_bits));
        }
        return Ok(pack(v, width, negative));
    }
    let v = python_float(tok).ok_or_else(bad)?;
    Ok(pack(v, width, tok.starts_with('-')))
}

/// `[+-]0x<hex>[.<hex>]p[+-]<dec>` split into sign, integer digits, fraction digits and exponent.
fn hex_float(tok: &str) -> Option<(bool, &str, &str, i64)> {
    let (negative, rest) = match tok.as_bytes().first()? {
        b'-' => (true, &tok[1..]),
        b'+' => (false, &tok[1..]),
        _ => (false, tok),
    };
    let rest = rest
        .strip_prefix("0x")
        .or_else(|| rest.strip_prefix("0X"))?;
    let p = rest.find(['p', 'P'])?;
    let (mantissa, exp) = (&rest[..p], &rest[p + 1..]);
    let (int_part, frac_part) = match mantissa.find('.') {
        Some(d) => (&mantissa[..d], &mantissa[d + 1..]),
        None => (mantissa, ""),
    };
    let hex = |s: &str| s.bytes().all(|b| b.is_ascii_hexdigit());
    let exp_digits = exp.strip_prefix(['+', '-']).unwrap_or(exp);
    if !hex(int_part)
        || !hex(frac_part)
        || exp_digits.is_empty()
        || !exp_digits.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((negative, int_part, frac_part, exp.parse().ok()?))
}

/// Python's `float(tok)` for the spellings it accepts: decimal and exponent forms, `inf`/`infinity`/`nan` in
/// any case, underscores between digits.
fn python_float(tok: &str) -> Option<f64> {
    let s = tok.trim();
    let lower = s.to_ascii_lowercase();
    let body = lower.trim_start_matches(['+', '-']);
    if body.len() + 1 < lower.len() {
        return None;
    }
    let negative = lower.starts_with('-');
    let special = match body {
        "inf" | "infinity" => Some(f64::INFINITY),
        "nan" => Some(f64::NAN),
        _ => None,
    };
    if let Some(v) = special {
        return Some(if negative { -v } else { v });
    }
    if s.contains("__") || s.starts_with('_') || s.ends_with('_') {
        return None;
    }
    let clean: String = s.chars().filter(|&c| c != '_').collect();
    if !clean
        .bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-'))
    {
        return None;
    }
    clean.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integers() {
        assert_eq!(parse_int("0x10", 1).unwrap(), 16);
        assert_eq!(parse_int("-5", 1).unwrap(), -5);
        assert_eq!(parse_int("1_000", 1).unwrap(), 1000);
        assert!(parse_int("012", 1).is_err());
        assert_eq!(parse_int("000", 1).unwrap(), 0);
        assert_eq!(int_literal("0xFFFF", 16, true, 1).unwrap(), 0xffff_ffff);
        assert_eq!(int_literal("-1", 32, true, 1).unwrap(), 0xffff_ffff);
        assert!(int_literal("-1", 32, false, 1).is_err());
        assert!(int_literal("4294967296", 32, false, 1).is_err());
        assert_eq!(int_literal("-1", 64, true, 1).unwrap(), u64::MAX);
    }

    #[test]
    fn floats() {
        assert_eq!(float_bits("1.0", 32, 1).unwrap(), 0x3f80_0000);
        assert_eq!(float_bits("-0.5", 32, 1).unwrap(), 0xbf00_0000);
        assert_eq!(float_bits("1e40", 32, 1).unwrap(), 0x7f80_0000);
        assert_eq!(float_bits("0x1p+128", 32, 1).unwrap(), 0x7f80_0000);
        assert_eq!(float_bits("0x1.8p+128", 32, 1).unwrap(), 0x7fc0_0000);
        assert_eq!(float_bits("0x1.4p+1", 32, 1).unwrap(), 0x4020_0000);
        assert_eq!(float_bits("1.0", 16, 1).unwrap(), 0x3c00);
        assert_eq!(float_bits("65504", 16, 1).unwrap(), 0x7bff);
        assert_eq!(float_bits("70000", 16, 1).unwrap(), 0x7c00);
        assert_eq!(float_bits("5.960464477539063e-08", 16, 1).unwrap(), 1);
        assert_eq!(float_bits("1.0", 64, 1).unwrap(), 0x3ff0_0000_0000_0000);
        assert_eq!(float_bits("0x1p-149", 32, 1).unwrap(), 1);
    }
}
