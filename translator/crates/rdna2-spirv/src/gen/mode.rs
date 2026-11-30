//! Writes of the MODE register (`s_round_mode`, `s_setreg*` on HW_REG_MODE, `s_denorm_mode`): ports of
//! `Gen.mode_write` / `write_half_round_mode` and the `s_round_mode` branch of `Gen.insn` in `tools/rdna2spirv.py`.
//! Only FP_ROUND[3:2] (f16/f64 rounding: nearest even or toward zero) is modelled, in `%mode_r16`.

use super::{Gen, Unsupported};
use crate::ir::{Kind, Operand};

/// `hwreg(NAME)` or `hwreg(NAME, off, size)` -> (name, off, size).
fn hwreg(t: &str) -> Option<(String, Option<(u32, u32)>)> {
    let inner = t.strip_prefix("hwreg(")?.strip_suffix(')')?;
    let mut parts = inner.split(',').map(str::trim);
    let name = parts.next()?;
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    match (parts.next(), parts.next(), parts.next()) {
        (None, ..) => Some((name.to_string(), None)),
        (Some(o), Some(s), None) => {
            Some((name.to_string(), Some((o.parse().ok()?, s.parse().ok()?))))
        }
        _ => None,
    }
}

impl Gen {
    fn write_half_round_mode(&mut self, op: &str, mode: u32) -> Result<(), Unsupported> {
        if mode == 1 || mode == 2 {
            return Err(Unsupported(format!(
                "{op}: MODE.FP_ROUND[3:2] directed rounding (+inf/-inf)"
            )));
        }
        let c = self.cu(mode);
        self.emit(format!("OpStore %mode_r16 {c}"));
        Ok(())
    }

    /// `s_setreg_imm32_b32` / `s_setreg_b32` (`mode_write`): other hardware registers are ignored.
    pub(super) fn mode_write(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let t = match a.first().map(|x| &x.kind) {
            Some(Kind::Special(t)) => t.as_str(),
            _ => "",
        };
        let Some((name, field)) = hwreg(t) else {
            return Ok(());
        };
        if name != "HW_REG_MODE" {
            return Ok(());
        }
        let (off, size) = field.unwrap_or((0, 32));
        if (off, size) != (2, 2) {
            return Err(Unsupported(format!(
                "{op} on MODE bits {off}..{} (only FP_ROUND[3:2] as a whole is modelled)",
                off + size - 1
            )));
        }
        match a.get(1).map(|x| &x.kind) {
            Some(Kind::Imm(v)) if op == "s_setreg_imm32_b32" => {
                self.write_half_round_mode(op, (*v & 3) as u32)
            }
            _ => Err(Unsupported(format!(
                "{op} with a register value on MODE.FP_ROUND"
            ))),
        }
    }

    /// `s_round_mode imm`: FP32 must stay nearest even; bits 3:2 set the f16/f64 rounding.
    pub(super) fn round_mode_op(&mut self, op: &str, a: &[Operand]) -> Result<(), Unsupported> {
        let mode = match a {
            [x] => match x.kind {
                Kind::Imm(v) => v as u32,
                _ => return Err(Unsupported(format!("{op} requires an immediate"))),
            },
            _ => return Err(Unsupported(format!("{op} requires an immediate"))),
        };
        if mode & 3 != 0 {
            return Err(Unsupported(format!(
                "{op}: only nearest-even FP32 rounding is modelled"
            )));
        }
        self.write_half_round_mode(op, (mode >> 2) & 3)
    }
}

#[cfg(test)]
mod tests {
    use super::hwreg;

    #[test]
    fn hwreg_fields() {
        assert_eq!(
            hwreg("hwreg(HW_REG_MODE, 2, 2)"),
            Some(("HW_REG_MODE".into(), Some((2, 2))))
        );
        assert_eq!(
            hwreg("hwreg(HW_REG_MODE)"),
            Some(("HW_REG_MODE".into(), None))
        );
        assert_eq!(hwreg("vcc"), None);
    }
}
