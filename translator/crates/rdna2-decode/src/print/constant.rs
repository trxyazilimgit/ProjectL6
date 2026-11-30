//! Constants as LLVM prints them (`AMDGPUInstPrinter::printImmediate*`).
//!
//! An inline integer prints in decimal, an inline float by its value (`1.0`, `0.15915494`), anything else in
//! hexadecimal. A literal whose value one of these forms covers prints in that form, so a literal 1.0 reads `1.0`
//! and a literal -1 reads `-1`: the text shows the value, not whether it was encoded inline. How a value is read
//! depends on the operand's type: a 16-bit operand keeps the literal's low half, a 64-bit float operand takes the
//! literal as the high half of a double, and a 16-bit integer operand shows an inline float as its bit pattern.

use crate::operand::Value;
use crate::tables::Ty;

/// The inline float constants 240..=247, as LLVM spells them.
const FLOAT_NAMES: [&str; 8] = ["0.5", "-0.5", "1.0", "-1.0", "2.0", "-2.0", "4.0", "-4.0"];
/// 1/(2*pi), inline constant 248, in single and half precision.
const INV_2PI: &str = "0.15915494";
/// 1/(2*pi) in double precision.
const INV_2PI_F64: &str = "0.15915494309189532";

/// The f32 bit patterns of inline constants 240..=248.
const F32_BITS: [u32; 9] = [
    0x3f00_0000,
    0xbf00_0000,
    0x3f80_0000,
    0xbf80_0000,
    0x4000_0000,
    0xc000_0000,
    0x4080_0000,
    0xc080_0000,
    0x3e22_f983,
];
/// The f16 bit patterns of inline constants 240..=248.
const F16_BITS: [u16; 9] = [
    0x3800, 0xb800, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x4400, 0xc400, 0x3118,
];
/// The high dwords of the f64 bit patterns of inline constants 240..=247 (their low dwords are zero).
const F64_HIGH: [u32; 8] = [
    0x3fe0_0000,
    0xbfe0_0000,
    0x3ff0_0000,
    0xbff0_0000,
    0x4000_0000,
    0xc000_0000,
    0x4010_0000,
    0xc010_0000,
];

/// True for the integers the inline constants cover.
fn inline_int(v: i64) -> bool {
    (-16..=64).contains(&v)
}

/// Formats a constant operand (`Value::Inline` or `Value::Literal`) of type `ty`; `None` for other values.
pub fn format(value: &Value, ty: Ty) -> Option<String> {
    match *value {
        Value::Inline(code) => Some(inline(code, ty)),
        Value::Literal(v) => Some(literal(v, ty)),
        _ => None,
    }
}

/// An inline constant code (128..=208, 240..=248).
fn inline(code: u8, ty: Ty) -> String {
    if let Some(v) = Value::inline_int(code) {
        return v.to_string();
    }
    let i = usize::from(code - 240);
    match ty {
        Ty::I16 | Ty::V2I16 => format!("0x{:x}", F16_BITS[i]),
        Ty::F64 | Ty::B64 if i == 8 => INV_2PI_F64.to_string(),
        _ if i == 8 => INV_2PI.to_string(),
        _ => FLOAT_NAMES[i].to_string(),
    }
}

/// A 32-bit literal.
fn literal(v: u32, ty: Ty) -> String {
    match ty {
        Ty::V2F16 => {
            // The literal is the whole packed pair: LLVM names it only when the high half is zero.
            let h = (v & 0xffff) as u16;
            match F16_BITS.iter().position(|&b| b == h) {
                _ if inline_int(i64::from(v as i32)) => (v as i32).to_string(),
                Some(i) if v >> 16 == 0 => float_name(i),
                _ => format!("0x{v:x}"),
            }
        }
        Ty::F16 => {
            let h = (v & 0xffff) as u16;
            let low_inline = inline_int(i64::from(h as i16)) || F16_BITS.contains(&h);
            if low_inline && v >> 16 != 0 && !inline_int(i64::from(v as i32)) {
                // LLVM shows the low half, except when that half alone would read as an inline constant: then it
                // prints the whole stored dword (v_fma_mix_f32 v139, 0x42200000, ...).
                format!("0x{v:x}")
            } else if inline_int(i64::from(h as i16)) {
                (h as i16).to_string()
            } else if let Some(i) = F16_BITS.iter().position(|&b| b == h) {
                float_name(i)
            } else {
                format!("0x{h:x}")
            }
        }
        Ty::I16 | Ty::V2I16 => {
            let h = v & 0xffff;
            if inline_int(i64::from(v as i32)) {
                (v as i32).to_string()
            } else {
                format!("0x{h:x}")
            }
        }
        Ty::F64 => {
            if v == 0 {
                "0".to_string()
            } else if let Some(i) = F64_HIGH.iter().position(|&b| b == v) {
                FLOAT_NAMES[i].to_string()
            } else {
                format!("0x{v:x}")
            }
        }
        Ty::B32 | Ty::B64 | Ty::None => {
            if inline_int(i64::from(v as i32)) {
                (v as i32).to_string()
            } else if let Some(i) = F32_BITS.iter().position(|&b| b == v) {
                float_name(i)
            } else {
                format!("0x{v:x}")
            }
        }
    }
}

fn float_name(i: usize) -> String {
    if i == 8 {
        INV_2PI.to_string()
    } else {
        FLOAT_NAMES[i].to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(v: u32, ty: Ty) -> String {
        format(&Value::Literal(v), ty).unwrap()
    }

    #[test]
    fn f16_literal_with_an_inline_low_half() {
        // Seen in llvm-mc listings of v_fma_mix*: the low half shows unless it is an inline constant.
        assert_eq!(lit(0x4220_0000, Ty::F16), "0x42200000");
        assert_eq!(lit(0xbe80_0000, Ty::F16), "0xbe800000");
        assert_eq!(lit(0x3e59_999a, Ty::F16), "0x999a");
        assert_eq!(lit(0xbf36_0419, Ty::F16), "0x419");
    }

    fn inl(code: u8, ty: Ty) -> String {
        format(&Value::Inline(code), ty).unwrap()
    }

    #[test]
    fn inline_constants() {
        assert_eq!(inl(0x80, Ty::B32), "0");
        assert_eq!(inl(0xc1, Ty::B32), "-1");
        assert_eq!(inl(0xf2, Ty::B32), "1.0");
        assert_eq!(inl(0xf8, Ty::B32), "0.15915494");
        assert_eq!(inl(0xf8, Ty::F64), "0.15915494309189532");
        assert_eq!(inl(0xf2, Ty::I16), "0x3c00");
        assert_eq!(inl(0xf8, Ty::I16), "0x3118");
    }

    #[test]
    fn literals_by_type() {
        assert_eq!(lit(0x1234_5678, Ty::B32), "0x12345678");
        assert_eq!(lit(0x3f80_0000, Ty::B32), "1.0");
        assert_eq!(lit(0xffff_fff0, Ty::B32), "-16");
        assert_eq!(lit(0x1234_5678, Ty::F16), "0x5678");
        assert_eq!(lit(0xffff_fff0, Ty::F16), "-16");
        assert_eq!(lit(0x3c00, Ty::F16), "1.0");
        assert_eq!(lit(0xffff_fff0, Ty::I16), "-16");
        assert_eq!(lit(0x0000_fff0, Ty::I16), "0xfff0");
        assert_eq!(lit(0x31d7_31d7, Ty::V2F16), "0x31d731d7");
        assert_eq!(lit(0x3c00, Ty::V2F16), "1.0");
        assert_eq!(lit(1, Ty::I16), "1");
        assert_eq!(lit(0xffff_fff0, Ty::F64), "0xfffffff0");
        assert_eq!(lit(0x3ff0_0000, Ty::F64), "1.0");
    }
}
