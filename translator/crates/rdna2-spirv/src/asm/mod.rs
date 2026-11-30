//! SPIR-V assembler: text (`.spvasm`) to binary, a port of `tools/spirv_asm.py`.
//!
//! The output is the same as the Python assembler's and SPIRV-Tools' `spirv-as` for the text the translator
//! writes: ids are numbered in order of first appearance and the header's bound is one past the last id. The
//! two differ only in the header's generator word, which [`Generator`] selects.

mod grammar;
mod literal;

pub use literal::{f64_to_f16, float_bits, int_literal, parse_int};
use std::collections::{HashMap, HashSet};
use std::fmt;

/// An operand kind of the SPIR-V grammar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Any id (`IdRef`, `IdResultType`, `IdScope`, ...).
    IdRef,
    /// One 32-bit unsigned word.
    LiteralInteger,
    /// A 32-bit float.
    LiteralFloat,
    /// A NUL-terminated UTF-8 string, padded to words.
    LiteralString,
    /// A number whose width comes from the result type (`OpConstant`).
    LiteralContextDependentNumber,
    /// An extended instruction by name or number.
    LiteralExtInstInteger,
    /// The opcode of `OpSpecConstantOp` and its operands.
    LiteralSpecConstantOpInteger,
    /// `OpSwitch` case: literal and label.
    PairLiteralIntegerIdRef,
    /// `OpPhi` pair: value and parent.
    PairIdRefIdRef,
    /// Pair of id and literal.
    PairIdRefLiteralInteger,
    /// An operand enum: an index into [`grammar::ENUMS`].
    Enum(usize),
}

/// How often an operand appears.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quant {
    /// Exactly once.
    One,
    /// At most once.
    Optional,
    /// Any number of times.
    Many,
}

/// One instruction of the grammar.
#[derive(Debug)]
pub struct Instruction {
    /// `OpIAdd`.
    pub name: &'static str,
    /// Opcode.
    pub opcode: u16,
    /// Has a result type id.
    pub result_type: bool,
    /// Has a result id.
    pub result: bool,
    /// Operands after the result.
    pub operands: &'static [(Kind, Quant)],
}

/// An enumerant with the operands it takes.
#[derive(Debug)]
pub struct Enumerant {
    /// Name.
    pub name: &'static str,
    /// Value (or bit).
    pub value: u32,
    /// Extra operands.
    pub params: &'static [Kind],
}

/// An operand enum.
#[derive(Debug)]
pub struct Enum {
    /// Name.
    pub name: &'static str,
    /// A bit mask (`A|B`) rather than one value.
    pub bits: bool,
    /// Enumerants sorted by name.
    pub values: &'static [Enumerant],
}

impl Enum {
    fn get(&self, name: &str) -> Option<&'static Enumerant> {
        self.values
            .binary_search_by(|e| e.name.cmp(name))
            .ok()
            .map(|i| &self.values[i])
    }
}

/// The grammar entry of an instruction name.
pub fn instruction(name: &str) -> Option<&'static Instruction> {
    let t = grammar::INSTRUCTIONS;
    t.binary_search_by(|i| i.name.cmp(name)).ok().map(|i| &t[i])
}

fn glsl(name: &str) -> Option<u32> {
    let t = grammar::GLSL_STD_450;
    t.binary_search_by(|(n, _)| n.cmp(&name))
        .ok()
        .map(|i| t[i].1)
}

/// Text that does not assemble.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsmError {
    /// 1-based line.
    pub line: usize,
    /// What is wrong.
    pub message: String,
}

impl AsmError {
    fn new(line: usize, message: impl Into<String>) -> Self {
        Self {
            line,
            message: message.into(),
        }
    }
}

impl fmt::Display for AsmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for AsmError {}

/// The SPIR-V version word of a target environment (`vulkan1.2`, `spv1.5`, ...).
pub fn target_version(env: &str) -> Option<u32> {
    Some(match env {
        "vulkan1.0" | "spv1.0" => 0x0001_0000,
        "vulkan1.1" => 0x0001_0300,
        "spv1.1" => 0x0001_0100,
        "spv1.2" => 0x0001_0200,
        "spv1.3" => 0x0001_0300,
        "spv1.4" => 0x0001_0400,
        "vulkan1.2" | "spv1.5" => 0x0001_0500,
        "vulkan1.3" | "vulkan1.4" | "spv1.6" => 0x0001_0600,
        _ => return None,
    })
}

/// Splits a line into tokens, dropping a `;` comment outside quoted strings. Strings keep their quotes and
/// escapes.
fn tokenize(line: &str, lineno: usize) -> Result<Vec<&str>, AsmError> {
    if !line.contains('"') {
        let code = line.find(';').map_or(line, |i| &line[..i]);
        return Ok(code.split_whitespace().collect());
    }
    let b = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c <= b' ' {
            i += 1;
        } else if c == b';' {
            break;
        } else if c == b'"' {
            let mut j = i + 1;
            loop {
                match b.get(j) {
                    None => return Err(AsmError::new(lineno, "unterminated string literal")),
                    Some(b'\\') if j + 1 < b.len() => j += 2,
                    Some(b'"') => break,
                    Some(_) => j += 1,
                }
            }
            out.push(&line[i..=j]);
            i = j + 1;
        } else {
            let mut j = i + 1;
            while j < b.len() && b[j] > b' ' && b[j] != b';' {
                j += 1;
            }
            out.push(&line[i..j]);
            i = j;
        }
    }
    Ok(out)
}

/// A string literal's text: `\c` stands for `c`, as SPIRV-Tools reads it.
fn unquote(tok: &str, line: usize) -> Result<String, AsmError> {
    let raw = tok
        .strip_prefix('"')
        .and_then(|t| t.strip_suffix('"'))
        .filter(|_| tok.len() >= 2)
        .ok_or_else(|| AsmError::new(line, format!("expected string literal, got '{tok}'")))?;
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(n) = chars.next() {
                out.push(n);
                continue;
            }
        }
        out.push(c);
    }
    Ok(out)
}

fn string_words(s: &str, out: &mut Vec<u32>) {
    let mut raw = s.as_bytes().to_vec();
    raw.push(0);
    while raw.len() % 4 != 0 {
        raw.push(0);
    }
    out.extend(
        raw.chunks(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
    );
}

/// A scalar type the assembler tracks for constants and `OpSwitch`.
#[derive(Clone, Copy, Debug)]
enum Scalar {
    Int { width: u32, signed: bool },
    Float { width: u32 },
}

/// The state of one assembly.
struct Assembler<'t> {
    ids: HashMap<&'t str, u32>,
    next: u32,
    types: HashMap<u32, Scalar>,
    type_of: HashMap<u32, u32>,
    defined_types: HashSet<&'t str>,
    glsl_sets: HashSet<u32>,
}

/// One instruction's operand context.
struct Ctx<'t, 'a> {
    toks: &'a [&'t str],
    line: usize,
    result_type: Option<u32>,
    glsl: bool,
    switch: Option<(u32, bool)>,
}

impl<'t> Assembler<'t> {
    fn id(&mut self, tok: &'t str, line: usize) -> Result<u32, AsmError> {
        if let Some(&v) = self.ids.get(tok) {
            return Ok(v);
        }
        let name = tok
            .strip_prefix('%')
            .ok_or_else(|| AsmError::new(line, format!("expected %id, got '{tok}'")))?;
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return Err(AsmError::new(line, format!("invalid ID '{tok}'")));
        }
        let v = self.next;
        self.next += 1;
        self.ids.insert(tok, v);
        Ok(v)
    }

    fn operand(
        &mut self,
        kind: Kind,
        c: &Ctx<'t, '_>,
        idx: usize,
        out: &mut Vec<u32>,
    ) -> Result<usize, AsmError> {
        let line = c.line;
        let tok = *c
            .toks
            .get(idx)
            .ok_or_else(|| AsmError::new(line, format!("missing operand {kind:?}")))?;
        let u32_lit = |t: &str| int_literal(t, 32, false, line).map(|v| v as u32);
        match kind {
            Kind::IdRef => out.push(self.id(tok, line)?),
            Kind::LiteralInteger => out.push(u32_lit(tok)?),
            Kind::LiteralFloat => out.push(float_bits(tok, 32, line)? as u32),
            Kind::LiteralString => string_words(&unquote(tok, line)?, out),
            Kind::LiteralContextDependentNumber => {
                let ty = c
                    .result_type
                    .and_then(|t| self.types.get(&t))
                    .ok_or_else(|| {
                        AsmError::new(line, "OpConstant references unknown scalar type")
                    })?;
                match *ty {
                    Scalar::Int { width, signed } => {
                        if width > 32 && width != 64 {
                            return Err(AsmError::new(
                                line,
                                format!("unsupported integer constant width {width}"),
                            ));
                        }
                        let v = int_literal(tok, width, signed, line)?;
                        out.push(v as u32);
                        if width == 64 {
                            out.push((v >> 32) as u32);
                        }
                    }
                    Scalar::Float { width } => {
                        let v = float_bits(tok, width, line)?;
                        out.push(v as u32);
                        if width == 64 {
                            out.push((v >> 32) as u32);
                        }
                    }
                }
            }
            Kind::LiteralExtInstInteger => match glsl(tok).filter(|_| c.glsl) {
                Some(v) => out.push(v),
                None => out.push(u32_lit(tok)?),
            },
            Kind::PairLiteralIntegerIdRef => {
                let (width, signed) = c.switch.unwrap_or((32, tok.starts_with('-')));
                let v = int_literal(tok, width, signed, line)?;
                out.push(v as u32);
                if width == 64 {
                    out.push((v >> 32) as u32);
                }
                let label = c
                    .toks
                    .get(idx + 1)
                    .ok_or_else(|| AsmError::new(line, "missing label in OpSwitch"))?;
                out.push(self.id(label, line)?);
                return Ok(idx + 2);
            }
            Kind::PairIdRefIdRef | Kind::PairIdRefLiteralInteger => {
                let second = *c
                    .toks
                    .get(idx + 1)
                    .ok_or_else(|| AsmError::new(line, "missing second operand"))?;
                out.push(self.id(tok, line)?);
                out.push(if kind == Kind::PairIdRefIdRef {
                    self.id(second, line)?
                } else {
                    u32_lit(second)?
                });
                return Ok(idx + 2);
            }
            Kind::LiteralSpecConstantOpInteger => {
                let sub = instruction(tok)
                    .or_else(|| instruction(&format!("Op{tok}")))
                    .ok_or_else(|| {
                        AsmError::new(line, format!("unknown OpSpecConstantOp opcode '{tok}'"))
                    })?;
                out.push(u32::from(sub.opcode));
                return self.operands(sub.operands, c, idx + 1, out);
            }
            Kind::Enum(e) => return self.enum_operand(&grammar::ENUMS[e], c, idx, out),
        }
        Ok(idx + 1)
    }

    fn enum_operand(
        &mut self,
        e: &Enum,
        c: &Ctx<'t, '_>,
        idx: usize,
        out: &mut Vec<u32>,
    ) -> Result<usize, AsmError> {
        let (tok, line) = (c.toks[idx], c.line);
        let numeric = |t: &str| {
            t.as_bytes().first().is_some_and(u8::is_ascii_digit)
                || t.starts_with("0x")
                || t.starts_with("0X")
        };
        let mut params: Vec<(u32, &'static [Kind])> = Vec::new();
        if e.bits {
            let mut mask = 0;
            for part in tok.split('|') {
                match e.get(part) {
                    Some(en) => {
                        mask |= en.value;
                        if !en.params.is_empty() {
                            params.push((en.value, en.params));
                        }
                    }
                    None if numeric(part) => mask |= int_literal(part, 32, false, line)? as u32,
                    None => {
                        return Err(AsmError::new(
                            line,
                            format!("unknown {} flag '{part}' in '{tok}'", e.name),
                        ))
                    }
                }
            }
            out.push(mask);
            // Operands of mask bits follow in ascending bit order.
            params.sort_by_key(|p| p.0);
        } else {
            match e.get(tok) {
                Some(en) => {
                    out.push(en.value);
                    params.push((en.value, en.params));
                }
                None if numeric(tok) => out.push(int_literal(tok, 32, false, line)? as u32),
                None => {
                    return Err(AsmError::new(
                        line,
                        format!("unknown {} value '{tok}'", e.name),
                    ))
                }
            }
        }
        let mut idx = idx + 1;
        for (_, ps) in params {
            for &k in ps {
                idx = self.operand(k, c, idx, out)?;
            }
        }
        Ok(idx)
    }

    fn operands(
        &mut self,
        specs: &[(Kind, Quant)],
        c: &Ctx<'t, '_>,
        mut idx: usize,
        out: &mut Vec<u32>,
    ) -> Result<usize, AsmError> {
        for &(kind, q) in specs {
            match q {
                Quant::Many => {
                    while idx < c.toks.len() {
                        idx = self.operand(kind, c, idx, out)?;
                    }
                }
                Quant::Optional => {
                    if idx < c.toks.len() {
                        idx = self.operand(kind, c, idx, out)?;
                    }
                }
                Quant::One => {
                    if idx >= c.toks.len() {
                        return Err(AsmError::new(c.line, format!("missing operand ({kind:?})")));
                    }
                    idx = self.operand(kind, c, idx, out)?;
                }
            }
        }
        Ok(idx)
    }

    fn line(
        &mut self,
        toks: &[&'t str],
        line: usize,
        words: &mut Vec<u32>,
    ) -> Result<(), AsmError> {
        let (res_tok, opname, mut at) = if toks.len() >= 3 && toks[1] == "=" {
            (Some(toks[0]), toks[2], 3)
        } else {
            (None, toks[0], 1)
        };
        let spec = instruction(opname)
            .ok_or_else(|| AsmError::new(line, format!("unknown opcode '{opname}'")))?;
        if let Some(r) = res_tok {
            if spec.result && spec.name.starts_with("OpType") && !self.defined_types.insert(r) {
                return Err(AsmError::new(
                    line,
                    format!("type ID {r} is already defined"),
                ));
            }
        }
        let mut out = Vec::with_capacity(toks.len());
        let mut result_type = None;
        if spec.result_type {
            let t = *toks
                .get(at)
                .ok_or_else(|| AsmError::new(line, format!("{opname} missing result type")))?;
            let id = self.id(t, line)?;
            out.push(id);
            result_type = Some(id);
            at += 1;
        }
        let mut result = None;
        match (spec.result, res_tok) {
            (true, Some(r)) => {
                let id = self.id(r, line)?;
                out.push(id);
                if let Some(t) = result_type {
                    self.type_of.insert(id, t);
                }
                result = Some(id);
            }
            (true, None) => {
                return Err(AsmError::new(
                    line,
                    format!("{opname} requires '%id =' result"),
                ))
            }
            (false, Some(_)) => {
                return Err(AsmError::new(
                    line,
                    format!("{opname} does not produce a result id"),
                ))
            }
            (false, None) => {}
        }
        let mut glsl_set = false;
        let mut switch = None;
        match (opname, result) {
            ("OpTypeInt", Some(id)) if at + 1 < toks.len() => {
                let width = parse_int(toks[at], line)? as u32;
                let signed = parse_int(toks[at + 1], line)? != 0;
                self.types.insert(id, Scalar::Int { width, signed });
            }
            ("OpTypeFloat", Some(id)) if at < toks.len() => {
                self.types.insert(
                    id,
                    Scalar::Float {
                        width: parse_int(toks[at], line)? as u32,
                    },
                );
            }
            ("OpExtInstImport", Some(id)) if at < toks.len() => {
                if unquote(toks[at], line)? == "GLSL.std.450" {
                    self.glsl_sets.insert(id);
                }
            }
            ("OpExtInst", _) if at < toks.len() => {
                let set = self.id(toks[at], line)?;
                glsl_set = self.glsl_sets.contains(&set);
            }
            ("OpSwitch", _) if at < toks.len() => {
                let sel = self.id(toks[at], line)?;
                let ty = self.type_of.get(&sel).ok_or_else(|| {
                    AsmError::new(
                        line,
                        format!("OpSwitch selector {} has no known type", toks[at]),
                    )
                })?;
                if let Some(Scalar::Int { width, signed }) = self.types.get(ty) {
                    if *width <= 32 || *width == 64 {
                        switch = Some((*width, *signed));
                    }
                }
            }
            _ => {}
        }
        let c = Ctx {
            toks,
            line,
            result_type,
            glsl: glsl_set,
            switch,
        };
        let end = self.operands(spec.operands, &c, at, &mut out)?;
        if end != toks.len() {
            return Err(AsmError::new(
                line,
                format!("{opname} unexpected trailing tokens {:?}", &toks[end..]),
            ));
        }
        let count = out.len() + 1;
        if count > 0xffff {
            return Err(AsmError::new(
                line,
                format!("{opname} word count {count} exceeds 65535"),
            ));
        }
        words.push(((count as u32) << 16) | u32::from(spec.opcode));
        words.extend(out);
        Ok(())
    }
}

/// The header's generator word.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Generator {
    /// 0, as `tools/spirv_asm.py` writes it.
    #[default]
    Python,
    /// 0x00070000 (Khronos SPIRV-Tools, tool version 0), as `spirv-as` writes it.
    SpirvAs,
}

impl Generator {
    fn word(self) -> u32 {
        match self {
            Generator::Python => 0,
            Generator::SpirvAs => 0x0007_0000,
        }
    }
}

/// Assembles SPIR-V text for `target_env` (`vulkan1.2`, ...) into words, with the Python assembler's header.
pub fn assemble_words(text: &str, target_env: &str) -> Result<Vec<u32>, AsmError> {
    assemble_words_as(text, target_env, Generator::Python)
}

/// Assembles SPIR-V text into words with the given generator word.
pub fn assemble_words_as(
    text: &str,
    target_env: &str,
    generator: Generator,
) -> Result<Vec<u32>, AsmError> {
    let version = target_version(target_env).ok_or_else(|| {
        AsmError::new(0, format!("unsupported target environment: '{target_env}'"))
    })?;
    let mut a = Assembler {
        ids: HashMap::new(),
        next: 1,
        types: HashMap::new(),
        type_of: HashMap::new(),
        defined_types: HashSet::new(),
        glsl_sets: HashSet::new(),
    };
    let mut words = vec![0x0723_0203, version, generator.word(), 0, 0];
    for (i, raw) in text.lines().enumerate() {
        let toks = tokenize(raw, i + 1)?;
        if !toks.is_empty() {
            a.line(&toks, i + 1, &mut words)?;
        }
    }
    words[3] = a.next;
    Ok(words)
}

/// Assembles SPIR-V text into little-endian bytes, with the Python assembler's header.
pub fn assemble(text: &str, target_env: &str) -> Result<Vec<u8>, AsmError> {
    assemble_as(text, target_env, Generator::Python)
}

/// Assembles SPIR-V text into little-endian bytes with the given generator word.
pub fn assemble_as(
    text: &str,
    target_env: &str,
    generator: Generator,
) -> Result<Vec<u8>, AsmError> {
    Ok(assemble_words_as(text, target_env, generator)?
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODULE: &str = r#"
               OpCapability Shader
          %1 = OpExtInstImport "GLSL.std.450"
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 64 1 1
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
      %float = OpTypeFloat 32
       %uint = OpTypeInt 32 0
        %one = OpConstant %float 1.0
         %c5 = OpConstant %uint 5
       %main = OpFunction %void None %fn
      %entry = OpLabel
          %x = OpExtInst %float %1 Sqrt %one ; a comment
               OpSelectionMerge %end None
               OpSwitch %c5 %end 1 %end
        %end = OpLabel
               OpReturn
               OpFunctionEnd
"#;

    #[test]
    fn assembles_a_module() {
        let w = assemble_words(MODULE, "vulkan1.2").unwrap();
        assert_eq!(&w[..5], &[0x0723_0203, 0x0001_0500, 0, 12, 0]);
        // OpCapability Shader
        assert_eq!(&w[5..7], &[(2 << 16) | 17, 1]);
        // OpExtInstImport "GLSL.std.450": 1 + id + 4 string words
        assert_eq!(w[7], (6 << 16) | 11);
        // %x = OpExtInst %float %1 Sqrt %one
        let ext = w.iter().position(|&x| x == ((6 << 16) | 12)).unwrap();
        assert_eq!(w[ext + 4], 31);
    }

    #[test]
    fn rejects_bad_text() {
        assert!(assemble("OpFoo", "vulkan1.2").is_err());
        assert!(assemble("%a = OpTypeVoid\n%a = OpTypeVoid", "vulkan1.2").is_err());
        assert!(assemble("OpCapability Shader", "vulkan9").is_err());
        assert!(assemble("OpName %a \"x", "vulkan1.2").is_err());
    }

    #[test]
    fn bit_masks_and_strings() {
        let w = assemble_words(
            "OpName %a \"ab\\\"c\"\nOpLoopMerge %a %b Unroll|DontUnroll",
            "spv1.0",
        )
        .unwrap();
        assert_eq!(
            &w[5..9],
            &[(4 << 16) | 5, 1, u32::from_le_bytes(*b"ab\"c"), 0]
        );
        assert_eq!(&w[9..], &[(4 << 16) | 246, 1, 2, 3]);
    }
}
