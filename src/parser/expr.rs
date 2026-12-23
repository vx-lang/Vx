//===- expr.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Parser for Vx expressions. Handles precedence climbing for binary operators and method chains.
//
//===----------------------------------------------------------------------===//

use super::formatting::{RecordedKind, SyntaxRecord};
use super::*;
use std::collections::HashSet;

/// Split a numeric literal token into its numeric part and *explicit* element type.
///
/// Only a suffix (`80i32`, `1.5f64`) types the literal. An unsuffixed literal is *untyped*
/// (`None`) — Rust's model (#240): it adopts the expected type of its context during
/// type-checking, falling back to [`default_number_elem`] when no context supplies one. This
/// keeps implicit numeric conversion out of the language: the literal is born at the right type
/// rather than silently coerced.
///
/// The numeric part comes back as plain decimal text whatever the literal's spelling. `0x2A`,
/// `0b101010`, `0o52` and `4_2` all come back as `42`. This is the one place that knows about
/// the spellings, so everything after the parser keeps reading a literal with `str::parse`.
/// The formatter never sees this: it prints tokens, so the file keeps the spelling it had.
pub(crate) fn infer_number_literal(s: &str) -> Result<(String, Option<ElementType>), String> {
    let (base, prefix, digits, suffix_part) = split_number_literal(s);

    let el_ty = if !suffix_part.is_empty() {
        if base != 10 && suffix_part.starts_with('.') {
            return Err(format!(
                "{} literal cannot have a fraction: '{}'",
                base_name(base),
                s
            ));
        }
        // `0b1f32`: the `f32` is a type, so calling `f` a bad digit would mislead.
        if base != 10
            && suffix_part
                .parse::<ElementType>()
                .is_ok_and(|el| el.is_float())
        {
            return Err(format!(
                "{} literal cannot have a float suffix: '{}'",
                base_name(base),
                s
            ));
        }
        if base != 10 && !suffix_part.starts_with(['i', 'u']) {
            return Err(format!(
                "'{}' is not {} digit in '{}'",
                suffix_part.chars().next().unwrap(),
                base_name(base),
                s
            ));
        }
        Some(suffix_part.parse::<ElementType>()?)
    } else {
        None
    };

    // The grammar wants a digit after the point, as Rust does: `1._5` is not `1.5`.
    if digits.contains("._") {
        return Err(format!("a digit must follow the '.' in '{}'", s));
    }
    // `_` separates groups of digits and means nothing: `1_000_000` is `1000000`.
    let digits: String = digits.chars().filter(|c| *c != '_').collect();
    if base == 10 {
        return Ok((digits, el_ty));
    }
    if digits.is_empty() {
        return Err(format!(
            "'{}' needs at least one digit after '{}'",
            s, prefix
        ));
    }
    // Each digit is valid in `base`: `split_number_literal` stops at the first that is not.
    let value = num_bigint::BigUint::parse_bytes(digits.as_bytes(), base)
        .expect("digits of the literal's base");
    if value.bits() > 256 {
        return Err(format!("'{}' does not fit in 256 bits", s));
    }
    Ok((value.to_string(), el_ty))
}

/// Split a literal token into its base, its prefix (`0x`), its digits and its type suffix.
/// In base 10 the first letter that does not start an exponent is the suffix. In the other
/// bases a letter can be a digit (`0xFF`), so the digits run as far as the base allows and
/// whatever is left is the suffix.
fn split_number_literal(s: &str) -> (u32, &str, &str, &str) {
    let (base, prefix) = match s.as_bytes() {
        [b'0', b'x', ..] => (16, "0x"),
        [b'0', b'o', ..] => (8, "0o"),
        [b'0', b'b', ..] => (2, "0b"),
        _ => (10, ""),
    };
    // `0bf16` is zero as a `bf16`: the `b` starts the type, not a binary literal.
    if base != 10 && s[1..].parse::<ElementType>().is_ok() {
        return (10, "", &s[..1], &s[1..]);
    }
    let body = &s[prefix.len()..];
    let idx = if base == 10 {
        number_suffix_start(body)
    } else {
        body.find(|c: char| !(c == '_' || c.is_digit(base)))
    }
    .unwrap_or(body.len());
    (base, prefix, &body[..idx], &body[idx..])
}

/// The number part of a literal token as the program wrote it, without the type suffix:
/// `0x1FF` from `0x1FFu8`, `42` from `42_u8`. An error message shows this, not the decimal
/// value [`infer_number_literal`] computes from it.
pub(crate) fn written_number(s: &str) -> &str {
    let (_, prefix, digits, _) = split_number_literal(s);
    s[..prefix.len() + digits.len()].trim_end_matches('_')
}

/// How an error message names a literal's base, with its article: `0x` is "a hex".
fn base_name(base: u32) -> &'static str {
    match base {
        16 => "a hex",
        8 => "an octal",
        2 => "a binary",
        _ => "a decimal",
    }
}

/// Byte index where a type suffix begins (`i32`, `f64`, …), or `None` when the whole
/// spelling is the number. An `e`/`E` that starts a scientific exponent (`1e-15`, `3.4E39`)
/// stays in the number; only a letter that is not part of an exponent is the suffix.
fn number_suffix_start(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_digit() || c == '_' || c == '.' || c == '+' || c == '-' {
            i += 1;
            continue;
        }
        if c == 'e' || c == 'E' {
            let mut rest = s[i + 1..].chars();
            let exp_ok = match rest.next() {
                Some('+') | Some('-') => rest.next().is_some_and(|d| d.is_ascii_digit()),
                Some(d) if d.is_ascii_digit() => true,
                _ => false,
            };
            if exp_ok {
                i += 1;
                continue;
            }
        }
        if c.is_alphabetic() {
            return Some(i);
        }
        return Some(i);
    }
    None
}

pub(crate) use crate::syntax::types::is_float_literal_spelling;

/// The spelling-based default element type for an *untyped* numeric literal — used when no
/// context supplies an expected type (a bare `42` or `3.14`). Reproduces the historical parser
/// defaults so an un-annotated literal keeps the type it always had: a decimal is `f32` (`f64`
/// only when it overflows `f32`); an integer is the narrowest of `i32`/`i64`/`i128` it fits.
///
/// This is the single source of the fallback default, shared by the type checker's untyped-literal
/// arm and the flat lowerer's `infer_elem`, so both backends agree on an un-annotated literal's
/// type (a differential-parity requirement). `num_part` is already suffix-stripped.
pub(crate) fn default_number_elem(num_part: &str) -> ElementType {
    if crate::syntax::types::is_float_literal_spelling(num_part) {
        if let Ok(f32_val) = num_part.parse::<f32>() {
            if f32_val.is_infinite() {
                if let Ok(f64_val) = num_part.parse::<f64>() {
                    if f64_val.is_finite() {
                        return ElementType::F64;
                    }
                }
            }
        }
        ElementType::F32
    } else if num_part.parse::<i32>().is_ok() {
        ElementType::I32
    } else if num_part.parse::<i64>().is_ok() {
        ElementType::I64
    } else {
        ElementType::I128
    }
}

/// Give untyped numeric literals in a *type-position* dimension (a tensor shape or topology index)
/// their concrete default type. Unlike a value-position literal — which stays untyped and adopts
/// its type from context during type-checking (#240) — a dimension is a compile-time integer whose
/// type never varies. It also participates in structural type equality (a parsed `Tensor<f32, 10>`
/// must equal a synthesized one, whose dimensions are built typed), so it must be typed at parse
/// time rather than left for inference. Walks the compound dimension forms (ranges, arithmetic).
pub(crate) fn stamp_dim_literals(expr: &mut Expr) {
    match expr {
        Expr::Number(n) if n.ty.is_none() => {
            n.ty = Some(default_number_elem(&n.value));
        }
        Expr::Range(RangeExpr { start, end, .. }) => {
            stamp_dim_literals(start);
            stamp_dim_literals(end);
        }
        Expr::BinaryOp(b) => {
            stamp_dim_literals(&mut b.lhs);
            stamp_dim_literals(&mut b.rhs);
        }
        _ => {}
    }
}
/// Where `<<` and `>>` sit in the precedence ladder: tighter than `&` (60) and looser
/// than `+` (70), which is Rust's order. It is a constant rather than an entry in
/// `get_operator_precedence` because that function is handed a single token and a shift
/// is written as two.
const SHIFT_PRECEDENCE: u8 = 65;

/// Find a repeated binding before tuple matching rewrites one arm into several scopes.
fn duplicate_binding<'p>(
    pattern: &'p Pattern,
    seen: &mut HashSet<&'p crate::symbol::Symbol>,
) -> Option<&'p crate::symbol::Symbol> {
    match pattern {
        Pattern::Identifier(name, _) if !seen.insert(name) => Some(name),
        Pattern::EnumVariant {
            payload: Some(parts),
            ..
        }
        | Pattern::Tuple(parts) => parts.iter().find_map(|part| duplicate_binding(part, seen)),
        _ => None,
    }
}

impl<'a> Parser<'a> {
    pub(crate) fn parse_expr(&mut self) -> ParseResult<'a, Expr> {
        self.parse_binary_expr(0)
    }

    /// Two angle brackets written with nothing between them: `<<` or `>>`.
    ///
    /// The lexer deliberately does not join them into one token. `Vec<Vec<i32>>` ends
    /// with two closing brackets, the type parser closes one generic per token, and an
    /// inline `mlir!` block is full of types like `memref<memref<?x?xf32>>` that are
    /// reassembled from the token stream. Joining them in the lexer would break all
    /// three. A shift is recognized here instead, in operator position, where a closing
    /// generic bracket can never appear.
    ///
    /// Adjacency is what separates `a >> b` from `a > > b`: the second stays the syntax
    /// error it already was, rather than quietly becoming a shift.
    fn shift_at(&self) -> Option<BinaryOp> {
        let first = self.peek();
        let second = self.peek_n(1);
        if second.line != first.line || second.column != first.column + first.length {
            return None;
        }
        match (&first.kind, &second.kind) {
            (TokenType::LeftAngle, TokenType::LeftAngle) => Some(BinaryOp::Shl),
            (TokenType::RightAngle, TokenType::RightAngle)
                if !self.closing_angles_end_const_arg || self.inside_brackets_of_const_arg() =>
            {
                Some(BinaryOp::Shr)
            }
            _ => None,
        }
    }

    /// How many `(`, `[` and `{` are open in front of the next token.
    pub(crate) fn bracket_depth_here(&self) -> u32 {
        self.bracket_depth.get(self.pos).copied().unwrap_or(0)
    }

    /// Whether the next token is inside `( )`, `[ ]` or `{ }` that opened after the constant
    /// generic argument being parsed started, such as the arguments of `twice(8 >> 2)` in
    /// `Grid<twice(8 >> 2)>`. There two adjacent `>` are a shift.
    fn inside_brackets_of_const_arg(&self) -> bool {
        self.bracket_depth_here() > self.const_arg_bracket_depth
    }

    /// Two `>` written with nothing between them, at the next token.
    pub(crate) fn adjacent_right_angles(&self) -> bool {
        let first = self.peek();
        let second = self.peek_n(1);
        first.kind == TokenType::RightAngle
            && second.kind == TokenType::RightAngle
            && second.line == first.line
            && second.column == first.column + first.length
    }

    /// Whether a value starts right after two adjacent `>`, so the two `>` were meant as a
    /// shift: `8 >> 1`. A closing bracket, a comma or `{` after them means they close generics.
    pub(crate) fn shift_operand_follows_two_right_angles(&self) -> bool {
        matches!(
            self.peek_n(2).kind,
            TokenType::Number(_)
                | TokenType::Identifier(_)
                | TokenType::LeftParen
                | TokenType::Minus
                | TokenType::Bang
        )
    }

    /// A shift-assignment written as two tokens: `<` then `<=`, or `>` then `>=`. The
    /// reason is the one behind `shift_at` -- the lexer leaves angle brackets alone so a
    /// nested generic keeps working -- and the adjacency rule is the same, so `a > >= b`
    /// is not one.
    pub(crate) fn shift_assign_at(&self) -> Option<BinaryOp> {
        let first = self.peek();
        let second = self.peek_n(1);
        if second.line != first.line || second.column != first.column + first.length {
            return None;
        }
        match (&first.kind, &second.kind) {
            (TokenType::LeftAngle, TokenType::LessEq) => Some(BinaryOp::Shl),
            (TokenType::RightAngle, TokenType::GreaterEq) => Some(BinaryOp::Shr),
            _ => None,
        }
    }

    pub(crate) fn parse_binary_expr(&mut self, precedence: u8) -> ParseResult<'a, Expr> {
        let mut left = self.parse_as_expr()?;

        loop {
            // A shift-assignment ends the expression. `x <<= 5` opens with the same `<`
            // that starts a comparison, and without this the loop would take it as one
            // and then fail on the `<=` behind it, before the statement parser ever saw
            // that this was an assignment.
            if self.shift_assign_at().is_some() {
                break;
            }
            // The operator's own token, so a diagnostic about the operation points at it
            // rather than at 0:0.
            let op_span = Span {
                line: self.peek().line,
                column: self.peek().column,
                length: self.peek().length,
                expansion: self.expansion(),
            };
            // A shift is checked first: on its own, the leading `<` or `>` would read as
            // a comparison, which binds looser and would take the second bracket as the
            // start of its right operand.
            let shift = self.shift_at();
            let op_prec = match shift {
                Some(_) => SHIFT_PRECEDENCE,
                None => match self.get_operator_precedence(&self.peek().kind) {
                    Some(p) => p,
                    None => break,
                },
            };
            if op_prec < precedence {
                break;
            }
            if let Some(op) = shift {
                self.advance();
                self.advance();
                let right = self.parse_binary_expr(op_prec + 1)?;
                left = Expr::BinaryOp(BinaryOpExpr {
                    lhs: Box::new(left),
                    op,
                    rhs: Box::new(right),
                    span: op_span,
                    operand_ty: None,
                });
                continue;
            }
            let token = self.advance().clone();
            match token.kind {
                TokenType::OrOr => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::LogicalOp(LogicalOpExpr {
                        lhs: Box::new(left),
                        op: LogicalOp::Or,
                        rhs: Box::new(right),
                        span: op_span,
                    });
                }
                TokenType::AndAnd => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::LogicalOp(LogicalOpExpr {
                        lhs: Box::new(left),
                        op: LogicalOp::And,
                        rhs: Box::new(right),
                        span: op_span,
                    });
                }
                TokenType::EqEq => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::RelationalOp(RelationalOpExpr {
                        lhs: Box::new(left),
                        op: RelationalOp::Eq,
                        rhs: Box::new(right),
                        span: op_span,
                        operand_ty: None,
                    });
                }
                TokenType::NotEq => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::RelationalOp(RelationalOpExpr {
                        lhs: Box::new(left),
                        op: RelationalOp::NotEq,
                        rhs: Box::new(right),
                        span: op_span,
                        operand_ty: None,
                    });
                }
                TokenType::LessEq => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::RelationalOp(RelationalOpExpr {
                        lhs: Box::new(left),
                        op: RelationalOp::Le,
                        rhs: Box::new(right),
                        span: op_span,
                        operand_ty: None,
                    });
                }
                TokenType::GreaterEq => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::RelationalOp(RelationalOpExpr {
                        lhs: Box::new(left),
                        op: RelationalOp::Ge,
                        rhs: Box::new(right),
                        span: op_span,
                        operand_ty: None,
                    });
                }
                TokenType::LeftAngle => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::RelationalOp(RelationalOpExpr {
                        lhs: Box::new(left),
                        op: RelationalOp::Lt,
                        rhs: Box::new(right),
                        span: op_span,
                        operand_ty: None,
                    });
                }
                TokenType::RightAngle => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::RelationalOp(RelationalOpExpr {
                        lhs: Box::new(left),
                        op: RelationalOp::Gt,
                        rhs: Box::new(right),
                        span: op_span,
                        operand_ty: None,
                    });
                }
                TokenType::Plus => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::BinaryOp(BinaryOpExpr {
                        lhs: Box::new(left),
                        op: BinaryOp::Add,
                        rhs: Box::new(right),
                        span: op_span,
                        operand_ty: None,
                    });
                }
                TokenType::Minus => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::BinaryOp(BinaryOpExpr {
                        lhs: Box::new(left),
                        op: BinaryOp::Sub,
                        rhs: Box::new(right),
                        span: op_span,
                        operand_ty: None,
                    });
                }
                TokenType::Star => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::BinaryOp(BinaryOpExpr {
                        lhs: Box::new(left),
                        op: BinaryOp::Mul,
                        rhs: Box::new(right),
                        span: op_span,
                        operand_ty: None,
                    });
                }
                TokenType::At => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::BinaryOp(BinaryOpExpr {
                        lhs: Box::new(left),
                        op: BinaryOp::MatMul,
                        rhs: Box::new(right),
                        span: op_span,
                        operand_ty: None,
                    });
                }
                TokenType::Slash => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::BinaryOp(BinaryOpExpr {
                        lhs: Box::new(left),
                        op: BinaryOp::Div,
                        rhs: Box::new(right),
                        span: op_span,
                        operand_ty: None,
                    });
                }
                TokenType::Percent => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::BinaryOp(BinaryOpExpr {
                        lhs: Box::new(left),
                        op: BinaryOp::Rem,
                        rhs: Box::new(right),
                        span: op_span,
                        operand_ty: None,
                    });
                }
                TokenType::Ampersand => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::BinaryOp(BinaryOpExpr {
                        lhs: Box::new(left),
                        op: BinaryOp::BitAnd,
                        rhs: Box::new(right),
                        span: op_span,
                        operand_ty: None,
                    });
                }
                TokenType::Pipe => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::BinaryOp(BinaryOpExpr {
                        lhs: Box::new(left),
                        op: BinaryOp::BitOr,
                        rhs: Box::new(right),
                        span: op_span,
                        operand_ty: None,
                    });
                }
                TokenType::Caret => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::BinaryOp(BinaryOpExpr {
                        lhs: Box::new(left),
                        op: BinaryOp::BitXor,
                        rhs: Box::new(right),
                        span: op_span,
                        operand_ty: None,
                    });
                }
                TokenType::DoubleDot => {
                    let right = self.parse_binary_expr(op_prec + 1)?;
                    left = Expr::Range(RangeExpr {
                        start: Box::new(left),
                        end: Box::new(right),
                        span: op_span,
                    });
                }
                _ => return Err(self.error("Unknown binary operator")),
            };
        }

        Ok(left)
    }

    pub(crate) fn get_operator_precedence(&self, kind: &TokenType) -> Option<u8> {
        match kind {
            TokenType::OrOr => Some(10),
            TokenType::AndAnd => Some(20),
            TokenType::EqEq | TokenType::NotEq => Some(30),
            TokenType::LessEq
            | TokenType::GreaterEq
            | TokenType::LeftAngle
            | TokenType::RightAngle => Some(40),
            TokenType::DoubleDot => Some(45),
            // The bitwise levels sit between the comparisons and `+`, in Rust's order:
            // `|` loosest, then `^`, then `&`. The numbers are spaced so a level can be
            // added between two of them without renumbering the rest; nothing outside
            // this function reads them.
            TokenType::Pipe => Some(50),
            // `<<` and `>>` are two tokens and are handled by `shift_at`, at
            // `SHIFT_PRECEDENCE` -- which belongs in this ladder at 65, between `&` and
            // `+`, even though it cannot be listed here.
            TokenType::Caret => Some(55),
            TokenType::Ampersand => Some(60),
            TokenType::Plus | TokenType::Minus => Some(70),
            TokenType::Star | TokenType::Slash | TokenType::Percent | TokenType::At => Some(80),
            _ => None,
        }
    }

    pub(crate) fn parse_pattern(&mut self) -> ParseResult<'a, Pattern> {
        if self.match_token(&TokenType::Identifier("_")) {
            return Ok(Pattern::Wildcard);
        }
        let token = self.peek().clone();
        match token.kind {
            TokenType::LeftParen => {
                self.advance();
                let mut elements = Vec::new();
                while !self.check(&TokenType::RightParen) {
                    elements.push(self.parse_pattern()?);
                    if !self.match_token(&TokenType::Comma) {
                        break;
                    }
                }
                self.consume(&TokenType::RightParen, "Expected ')' after a tuple pattern")?;
                self.tuple_struct(elements.len())?;
                Ok(Pattern::Tuple(elements))
            }
            TokenType::Number(_) | TokenType::StringLiteral(_) => {
                let expr = self.parse_primary_expr()?; // parses number or string
                Ok(Pattern::Literal(Box::new(expr)))
            }
            TokenType::Minus if matches!(self.peek_n(1).kind, TokenType::Number(_)) => {
                self.advance();
                let mut expr = self.parse_primary_expr()?;
                if let Expr::Number(n) = &mut expr {
                    n.value = format!("-{}", n.value).into();
                }
                Ok(Pattern::Literal(Box::new(expr)))
            }
            // `true` and `false` are the two values of a `bool`, not names that bind it.
            TokenType::Identifier(s) if s == "true" || s == "false" => {
                self.advance();
                Ok(Pattern::Literal(Box::new(Expr::Identifier(
                    IdentifierExpr {
                        local: None,
                        name: s.into(),
                        span: Span {
                            line: token.line,
                            column: token.column,
                            length: token.length,
                            expansion: self.expansion(),
                        },
                    },
                ))))
            }
            TokenType::Identifier(s) => {
                let mut enum_name = s.to_string();
                let mut type_args = None;
                self.advance();
                // In an impl, `Self::None` is `Option` with the type arguments of the impl.
                if enum_name == "Self" {
                    if let Some(target) = &self.impl_self {
                        if let Type::GenericInstance(base, args) = target {
                            enum_name = base.to_string();
                            type_args = Some(args.clone());
                        } else {
                            enum_name = target.to_string();
                        }
                    }
                }
                if self.check(&TokenType::LeftAngle) {
                    // A list, not one argument: `Result<T, E>::Ok(v)` has two. Each is a whole
                    // type, so `Option<Pair<i64, i64>>::Some(p)` parses.
                    self.advance();
                    let mut args = Vec::new();
                    loop {
                        args.push(self.parse_type()?);
                        if !self.match_token(&TokenType::Comma) {
                            break;
                        }
                    }
                    self.consume(&TokenType::RightAngle, "Expected '>' in generic pattern")?;
                    type_args = Some(args);
                }
                if self.match_token(&TokenType::DoubleColon) {
                    let variant_name = match self.advance().kind.clone() {
                        TokenType::Identifier(v) => v.to_string(),
                        _ => return Err(self.error("Expected variant name")),
                    };
                    let mut payload = None;
                    if self.match_token(&TokenType::LeftParen) {
                        let mut p = Vec::new();
                        if !self.check(&TokenType::RightParen) {
                            loop {
                                p.push(self.parse_pattern()?);
                                if !self.match_token(&TokenType::Comma) {
                                    break;
                                }
                            }
                        }
                        self.consume(&TokenType::RightParen, "Expected ')'")?;
                        payload = Some(p);
                    }
                    Ok(Pattern::EnumVariant {
                        enum_name: enum_name.into(),
                        type_args,
                        variant_name: variant_name.into(),
                        payload,
                    })
                } else {
                    // A name with no `::Variant`, printed the way a type prints.
                    let name = match type_args {
                        Some(args) => Type::GenericInstance(
                            Box::new(Type::Struct(enum_name.into(), None)),
                            args,
                        )
                        .to_string(),
                        None => enum_name,
                    };
                    Ok(Pattern::Identifier(name.into(), None))
                }
            }
            _ => Err(self.error(&format!("Unexpected token in pattern: {:?}", token.kind))),
        }
    }

    /// After a name, `::Item::` follows when the name owns an associated type.
    fn is_associated_type_path(&self) -> bool {
        matches!(
            (
                self.tokens.get(self.pos).map(|t| &t.kind),
                self.tokens.get(self.pos + 1).map(|t| &t.kind),
                self.tokens.get(self.pos + 2).map(|t| &t.kind),
            ),
            (
                Some(TokenType::DoubleColon),
                Some(TokenType::Identifier(_)),
                Some(TokenType::DoubleColon)
            )
        )
    }

    pub(crate) fn parse_identifier_expr(
        &mut self,
        mut call_name: String,
        span: Span,
    ) -> ParseResult<'a, Expr> {
        // The caller has read the first name of the path.
        let start = self.pos.saturating_sub(1);
        // In an impl, `Self { .. }`, `Self::new()` and `Self::Variant` name the impl's type,
        // spelled as the type prints: `Pair<T>`. `Self::Item::default()` keeps its `Self`.
        let mut self_type_args = None;
        if call_name == "Self" && !self.is_associated_type_path() {
            if let Some(target) = &self.impl_self {
                if let Type::GenericInstance(base, args) = target {
                    call_name = base.to_string();
                    self_type_args = Some(args.clone());
                } else {
                    call_name = target.to_string();
                }
            }
        }
        if call_name == "sizeof" {
            self.consume(&TokenType::LeftAngle, "Expected '<' after sizeof")?;
            let target_ty = self.parse_type()?;
            self.consume(&TokenType::RightAngle, "Expected '>' after sizeof type")?;
            self.consume(&TokenType::LeftParen, "Expected '(' after sizeof<...>")?;
            self.consume(&TokenType::RightParen, "Expected ')' after sizeof<...>(")?;
            return Ok(Expr::SizeOf(SizeOfExpr {
                target_ty,
                span: Span::default(),
            }));
        }

        // `Tensor<f32, [4, 4], Memory::X>::uninit()`: the type says what to build, and the
        // constructor says whether it arrives initialized.
        //
        // Read with the real type parser rather than `parse_generic_type_args`, because a tensor
        // type's arguments are not all types -- `[4, 4]` is a shape and `Memory::X` a placement --
        // so the generic-argument parser cannot read them at all. Falls through to the older
        // `Tensor<f32>([4, 4])` spelling when the type does not parse or no `::` follows.
        if (call_name == "Tensor" || call_name == "DynTensor") && self.check(&TokenType::LeftAngle)
        {
            let saved = self.pos;
            self.pos -= 1; // back onto the identifier, which `parse_named_type` consumes
            match self.parse_named_type() {
                Ok(ty) if self.check(&TokenType::DoubleColon) => {
                    return self.parse_tensor_constructor(ty, span);
                }
                // `Tensor<f32, [2, 2]>()` would fall through to the older spelling, which takes
                // the shape from the arguments and so built a tensor with no dimensions.
                Ok(ty) if self.check(&TokenType::LeftParen) => {
                    return Err(self.error(&format!(
                        "`{ty}` is built with `{ty}::new()` for zeroed storage, or \
                         `unsafe {{ {ty}::uninit() }}` for storage left as it was found"
                    )));
                }
                // The older spelling has no `aligned(N)`, so its error is the one to give.
                Err(e @ ParserError::Custom { .. })
                    if matches!(&e, ParserError::Custom { message, .. }
                        if message.contains("`aligned(N)`")) =>
                {
                    return Err(e);
                }
                _ => self.pos = saved,
            }
        }

        // `Reachable<A, B>` as a value: a comptime transferability predicate. Same constraint
        // as the `where` clause of the same name, usable in `if comptime`. Spelled
        // `Transfer<A, B>` until Vx#353; see the `where` parser for why it moved.
        if call_name == "Reachable" && self.check(&TokenType::LeftAngle) {
            self.advance(); // consume '<'
            let from = self.parse_topology_operand()?;
            self.consume(&TokenType::Comma, "Expected ',' in Reachable<A, B>")?;
            let to = self.parse_topology_operand()?;
            self.consume(&TokenType::RightAngle, "Expected '>' after Reachable<A, B>")?;
            return Ok(Expr::TransferPredicate(TransferPredicateExpr {
                from,
                to,
                span,
            }));
        }

        let mut parsed_type_args = self_type_args;
        // After a variable, `<` is a comparison: `f(a < b, c > (d))` passes two `bool`s. Vx has
        // no `::<`, so only the name tells a comparison from type arguments.
        if self.check(&TokenType::LeftAngle) && !self.is_local_in_scope(&call_name) {
            let saved_pos = self.pos;
            self.advance(); // consume '<'
            match self.parse_generic_type_args() {
                Ok(type_args) => {
                    if !type_args.is_empty() {
                        parsed_type_args = Some(type_args);
                    }
                }
                Err(e) if matches!(&e, crate::parser::ParserError::Custom { message, .. } if message.contains(crate::parser::SHIFT_IN_CONST_ARG)) => {
                    return Err(e)
                }
                Err(_) => {
                    self.pos = saved_pos;
                }
            }
        }
        // `Self::Item::default()`, `I::Item::default()`: the associated type is the owner of the
        // call, so its segment joins the name before the method's does.
        let is_type_var = call_name == "Self" || self.generic_params.contains(&call_name);
        if is_type_var
            && parsed_type_args.is_none()
            && matches!(
                (
                    self.tokens.get(self.pos).map(|t| &t.kind),
                    self.tokens.get(self.pos + 1).map(|t| &t.kind),
                    self.tokens.get(self.pos + 2).map(|t| &t.kind),
                ),
                (
                    Some(TokenType::DoubleColon),
                    Some(TokenType::Identifier(_)),
                    Some(TokenType::DoubleColon)
                )
            )
        {
            self.advance(); // consume '::'
            let assoc = self.expect_identifier("Expected an associated type name")?;
            call_name = format!("{call_name}::{assoc}");
        }
        let mut owner_type_args = None;
        if self.check(&TokenType::DoubleColon) {
            let t1 = self.tokens.get(self.pos + 1).map(|t| &t.kind);
            let t2 = self.tokens.get(self.pos + 2).map(|t| &t.kind);
            let has_paren = matches!(
                (t1, t2),
                (Some(TokenType::Identifier(_)), Some(TokenType::LeftParen))
                    | (Some(TokenType::Identifier(_)), Some(TokenType::LeftAngle))
            );

            if has_paren {
                owner_type_args = parsed_type_args.take();
                Self::apply_type_args(&mut call_name, owner_type_args.clone());

                self.advance(); // consume '::'
                if let TokenType::Identifier(method_name) = self.peek().kind.clone() {
                    self.advance(); // consume method name
                    call_name = format!("{}::{}", call_name, method_name);

                    if self.check(&TokenType::LeftAngle) {
                        let saved_pos = self.pos;
                        self.advance(); // consume '<'
                        if let Ok(type_args) = self.parse_generic_type_args() {
                            if !type_args.is_empty() {
                                parsed_type_args = Some(type_args);
                            }
                        } else {
                            self.pos = saved_pos;
                        }
                    }
                }
            }
        }
        if self.match_token(&TokenType::LeftParen) {
            let mut args = Vec::new();
            if !self.check(&TokenType::RightParen) {
                loop {
                    args.push(self.parse_expr()?);
                    if !self.match_token(&TokenType::Comma) {
                        break;
                    }
                }
            }
            self.consume(&TokenType::RightParen, "Expected ')'")?;
            Ok(Expr::FunctionCall(FunctionCallExpr {
                owner_type_args,
                name: call_name.into(),
                type_args: parsed_type_args,
                args,
                span,
                by_the_compiler: false,
            }))
        } else if self.check(&TokenType::LeftBrace) {
            let after = |n: usize| self.tokens.get(self.pos + n).map(|t| &t.kind);
            let has_fields = matches!(
                (after(1), after(2)),
                (Some(TokenType::Identifier(_)), Some(TokenType::Colon))
            );
            let empty = after(1) == Some(&TokenType::RightBrace);
            let before_block = self.block_follows_here();
            // A block cannot start with `name :`, so this can only be a struct literal.
            if has_fields && before_block {
                return Err(self.error(&format!(
                    "a struct literal cannot come directly before a block. Put it in \
                     parentheses: `({call_name} {{ .. }})`"
                )));
            }
            if (has_fields || empty) && !before_block {
                self.advance(); // consume '{'
                let mut fields = Vec::new();
                while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
                    let field_start = self.pos;
                    let token_kind = self.advance().kind.clone();
                    let f_name = match token_kind {
                        TokenType::Identifier(f) => f.to_string(),
                        _ => {
                            return Err(self.error(&format!(
                                "Expected field name in struct init, found {:?}",
                                token_kind
                            )))
                        }
                    };
                    self.consume(&TokenType::Colon, "Expected ':'")?;
                    let f_expr = self.parse_expr()?;
                    self.record(RecordedKind::StructField, field_start);
                    fields.push((f_name.into(), f_expr));
                    if !self.match_token(&TokenType::Comma) {
                        break;
                    }
                }
                self.consume(&TokenType::RightBrace, "Expected '}'")?;
                self.record(RecordedKind::StructLiteral, start);
                Ok(Expr::StructInit(StructInitExpr {
                    name: call_name.into(),
                    type_args: parsed_type_args.unwrap_or_default(),
                    fields,
                    type_id: None,
                    made_by_the_compiler: false,
                    span,
                }))
            } else if self.match_token(&TokenType::DoubleColon) {
                self.parse_enum_variant_expr(call_name, parsed_type_args)
            } else {
                Self::apply_type_args(&mut call_name, parsed_type_args);
                Ok(Expr::Identifier(IdentifierExpr {
                    local: None,
                    name: call_name.into(),
                    span,
                }))
            }
        } else if self.match_token(&TokenType::DoubleColon) {
            self.parse_enum_variant_expr(call_name, parsed_type_args)
        } else {
            Self::apply_type_args(&mut call_name, parsed_type_args);
            Ok(Expr::Identifier(IdentifierExpr {
                local: None,
                name: call_name.into(),
                span,
            }))
        }
    }

    /// `<tensor type>::new(..)` or `::uninit(..)`, with the type already parsed.
    ///
    /// The two differ only in whether the storage arrives zeroed. Both are spelled out because
    /// which one a program wants is a real choice: zeroing a weight matrix that is about to be
    /// overwritten is a full pass over the buffer, and inference does that per token.
    ///
    /// The parsed type rides on `type_args` rather than being re-derived downstream from the
    /// call's name and arguments, which is what the older spelling forces three separate places to
    /// do -- and which cannot carry a placement at all.
    fn parse_tensor_constructor(&mut self, ty: Type, span: Span) -> ParseResult<'a, Expr> {
        self.consume(&TokenType::DoubleColon, "Expected '::' after a tensor type")?;
        let ctor = self.expect_identifier("Expected a constructor after a tensor type")?;
        if ctor != "new" && ctor != "uninit" && ctor != "fill" {
            return Err(self.error(
                "A tensor type is built with `::new()` for zeroed storage, or with `::uninit()` \
                 inside `unsafe` for storage left as it was found",
            ));
        }
        let head = "Tensor";
        self.consume(&TokenType::LeftParen, "Expected '(' after the constructor")?;
        let mut args = Vec::new();
        if !self.check(&TokenType::RightParen) {
            loop {
                args.push(self.parse_expr()?);
                if !self.match_token(&TokenType::Comma) {
                    break;
                }
            }
        }
        self.consume(&TokenType::RightParen, "Expected ')' after the constructor")?;
        Ok(Expr::FunctionCall(FunctionCallExpr {
            owner_type_args: None,
            name: format!("{head}::{ctor}").into(),
            type_args: Some(vec![ty]),
            args,
            span,
            by_the_compiler: false,
        }))
    }

    /// Applies parsed generic type arguments to a call name, e.g. `Foo` + `[i32, f64]` → `Foo<i32, f64>`.
    fn apply_type_args(call_name: &mut String, type_args: Option<Vec<Type>>) {
        if let Some(tys) = type_args {
            let ty_args_str = tys
                .iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            *call_name = format!("{}<{}>", call_name, ty_args_str);
        }
    }

    /// Parses an enum variant expression after `::` has been consumed.
    /// Expects `VariantName` optionally followed by `(args...)`.
    fn parse_enum_variant_expr(
        &mut self,
        call_name: String,
        parsed_type_args: Option<Vec<Type>>,
    ) -> ParseResult<'a, Expr> {
        if self.check(&TokenType::LeftAngle) {
            return Err(self.error(
                "Vx writes type arguments without '::', as in `Vec<i32>::new()` \
                 and not `Vec::<i32>::new()`",
            ));
        }
        let variant_line = self.peek().line;
        let variant_column = self.peek().column;
        let variant = match self.advance().kind.clone() {
            TokenType::Identifier(v) => v,
            _ => return Err(self.error("Expected enum variant after ::")),
        };
        let mut payload = None;
        if self.match_token(&TokenType::LeftParen) {
            let mut args = Vec::new();
            if !self.check(&TokenType::RightParen) {
                loop {
                    args.push(self.parse_expr()?);
                    if !self.match_token(&TokenType::Comma) {
                        break;
                    }
                }
            }
            self.consume(&TokenType::RightParen, "Expected ')' after enum payload")?;
            payload = Some(args);
        }
        Ok(Expr::EnumVariant(EnumVariantExpr {
            enum_name: call_name.into(),
            type_args: parsed_type_args,
            variant_name: variant.to_string().into(),
            payload,
            span: Span {
                line: variant_line,
                column: variant_column,
                length: 0,
                expansion: self.expansion(),
            },
        }))
    }

    pub(crate) fn parse_primary_expr(&mut self) -> ParseResult<'a, Expr> {
        // Where the `!` or `-` is, so a refused operand is reported at it rather than at 0:0.
        let (bang_line, bang_column) = (self.peek().line, self.peek().column);
        if self.match_token(&TokenType::Bang) {
            let inner = self.parse_primary_expr()?;
            return Ok(Expr::UnaryOp(UnaryOpExpr {
                op: UnaryOp::Not,
                expr: Box::new(inner),
                span: Span {
                    line: bang_line,
                    column: bang_column,
                    length: 1,
                    expansion: self.expansion(),
                },
            }));
        } else if self.match_token(&TokenType::Minus) {
            let inner = self.parse_primary_expr()?;
            return Ok(Expr::UnaryOp(UnaryOpExpr {
                op: UnaryOp::Neg,
                expr: Box::new(inner),
                span: Span {
                    line: bang_line,
                    column: bang_column,
                    length: 1,
                    expansion: self.expansion(),
                },
            }));
        } else if self.check(&TokenType::Ampersand) {
            // The `&` token, so a borrow conflict is reported where the borrow is written.
            let amp_span = crate::syntax::Span {
                line: self.peek().line,
                column: self.peek().column,
                length: self.peek().length,
                expansion: self.expansion(),
            };
            self.advance();
            let is_mut = self.match_token(&TokenType::Mut);
            let inner = self.parse_primary_expr()?;
            return Ok(Expr::Borrow(BorrowExpr {
                expr: Box::new(inner),
                is_mut,
                span: amp_span,
            }));
        } else if self.check(&TokenType::AndAnd) {
            // `&&x` borrows a borrow; the lexer made the two `&`s one token. The outer borrow is
            // the first `&` and the inner one the second.
            let (line, column) = (self.peek().line, self.peek().column);
            self.advance();
            let is_mut = self.match_token(&TokenType::Mut);
            let inner = self.parse_primary_expr()?;
            return Ok(Expr::Borrow(BorrowExpr {
                expr: Box::new(Expr::Borrow(BorrowExpr {
                    expr: Box::new(inner),
                    is_mut,
                    span: Span {
                        line,
                        column: column + 1,
                        length: 1,
                        expansion: self.expansion(),
                    },
                })),
                is_mut: false,
                span: Span {
                    line,
                    column,
                    length: 1,
                    expansion: self.expansion(),
                },
            }));
        } else if self.check(&TokenType::Star) {
            // The `*` token, so a diagnostic about the dereference points at it.
            let star_span = crate::syntax::Span {
                line: self.peek().line,
                column: self.peek().column,
                length: self.peek().length,
                expansion: self.expansion(),
            };
            self.advance();
            let inner = self.parse_primary_expr()?;
            return Ok(Expr::Dereference(DereferenceExpr {
                expr: Box::new(inner),
                ty: None,
                span: star_span,
            }));
        } else if self.check(&TokenType::Unsafe) {
            // The `unsafe` token, so a warning about the block points at it. Its own expansion
            // id, so `--no-trusted-code` finds the file that wrote it.
            let unsafe_span = crate::syntax::Span {
                line: self.peek().line,
                column: self.peek().column,
                length: self.peek().length,
                expansion: self.peek().expansion,
            };
            self.advance();
            self.consume(&TokenType::LeftBrace, "Expected '{' after unsafe")?;
            let mut stmts = Vec::new();
            while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
                self.parse_statement_into(&mut stmts)?;
            }
            let mut ret = None;
            if let Some(Statement::ExprStmt(ExprStmtStmt {
                expr,
                has_semi,
                span: _,
            })) = stmts.last().cloned()
            {
                if !has_semi {
                    stmts.pop();
                    ret = Some(Box::new(expr));
                }
            }
            self.consume(&TokenType::RightBrace, "Expected '}'")?;
            let expr = Expr::UnsafeBlock(UnsafeBlockExpr {
                stmts,
                ret,
                span: unsafe_span,
                generated: false,
                task: None,
                fails_as: None,
                cancels_on_err: None,
                value_ty: None,
                closure_body: false,
                takes: Vec::new(),
            });
            let expr = self.wrap_try(expr);
            // `unsafe { .. }.len()` calls a method on the value of the block. Only a `.` starts the
            // postfix operators here, because a `(` or a `[` after the block starts a statement.
            if self.check(&TokenType::Dot) {
                return self.parse_postfix(expr);
            }
            return Ok(expr);
        } else if self.check(&TokenType::If) {
            let expr = Expr::If(self.parse_if_expr()?);
            return Ok(self.wrap_try(expr));
        } else if self.check(&TokenType::Match) {
            // The `match` token, so a diagnostic about the `match` points at it.
            let match_span = Span {
                line: self.peek().line,
                column: self.peek().column,
                length: self.peek().length,
                expansion: self.expansion(),
            };
            let match_start = self.pos;
            self.advance();
            let at_statement = std::mem::take(&mut self.match_is_statement);
            let expr = self.parse_expr()?;
            self.consume(&TokenType::LeftBrace, "Expected '{' after match expr")?;
            let mut arms = Vec::new();
            let mut tuple_arms = Vec::new();
            while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
                let arm_token = self.peek().clone();
                let arm_start = self.pos;
                let pattern = self.parse_pattern()?;
                // The formatter records syntax even for a program with duplicate bindings.
                if self.recorder.is_none() {
                    if let Some(name) = duplicate_binding(&pattern, &mut HashSet::new()) {
                        return Err(self.error_at(
                            &arm_token,
                            &format!("this match pattern binds `{name}` more than once"),
                        ));
                    }
                }
                self.consume(&TokenType::FatArrow, "Expected '=>' after pattern")?;
                let mut body = Vec::new();
                if self.match_token(&TokenType::LeftBrace) {
                    while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
                        self.parse_statement_into(&mut body)?;
                    }
                    self.consume(&TokenType::RightBrace, "Expected '}'")?;
                    self.record(RecordedKind::MatchArm, arm_start);
                    self.match_token(&TokenType::Comma); // optional comma
                } else {
                    let body_start = self.peek().clone();
                    if let Err(error) = self.parse_statement_into(&mut body) {
                        // A Rust programmer writes `0 => 7,`. The statement stops at the comma
                        // because it wants a ';', which hides that the body should be a block.
                        return Err(match error {
                            ParserError::UnexpectedToken { found, expected }
                                if found.kind == TokenType::Comma && expected == "Expected ';'" =>
                            {
                                self.error_at(
                                    &body_start,
                                    "The body of a match arm is a block in braces, as in `0 => { 7 }`",
                                )
                            }
                            other => other,
                        });
                    }
                    self.record(RecordedKind::MatchArm, arm_start);
                    self.match_token(&TokenType::Comma); // optional comma
                }
                tuple_arms.push((pattern, body, arm_token));
            }
            self.consume(&TokenType::RightBrace, "Expected '}'")?;
            self.record(RecordedKind::Match, match_start);
            if tuple_arms
                .iter()
                .any(|(p, _, _)| matches!(p, Pattern::Tuple(_)))
            {
                let expr = self.lower_tuple_match(expr, tuple_arms, at_statement)?;
                return Ok(self.wrap_try(expr));
            }
            for (pattern, body, arm_token) in tuple_arms {
                arms.push(MatchArm {
                    pattern,
                    body,
                    span: Span {
                        line: arm_token.line,
                        column: arm_token.column,
                        length: arm_token.length,
                        expansion: self.expansion(),
                    },
                });
            }
            let expr = Expr::Match(MatchExpr::new(Box::new(expr), arms, match_span));
            return Ok(self.wrap_try(expr));
        }

        let peeked_token = self.peek().clone();
        let expr = match peeked_token.kind {
            TokenType::Transfer | TokenType::TransferAsync => {
                let is_async = self.advance().kind == TokenType::TransferAsync;
                self.consume(&TokenType::LeftParen, "Expected '(' after transfer")?;
                let inner = self.parse_expr()?;
                self.consume(&TokenType::Comma, "Expected ','")?;
                // `transfer(x, Topology::X[i])` names a device. The checker replaces this space
                // with the memory that the declaration of the device gives.
                let (mem, device) = if self.check(&TokenType::Topology) {
                    let device = self.parse_topology()?;
                    (
                        crate::arch::builtin_default_space(&device.kind()),
                        Some(device),
                    )
                } else {
                    (self.parse_memory_space()?, None)
                };
                self.consume(&TokenType::RightParen, "Expected ')'")?;
                Expr::Transfer(TransferExpr {
                    expr: Box::new(inner),
                    space: mem,
                    device,
                    cost: None,
                    lowering: None,
                    is_async,
                    shared: false,
                    read_only_source: false,
                    source_borrowed_for_call: false,
                    span: Span {
                        line: peeked_token.line,
                        column: peeked_token.column,
                        length: peeked_token.length,
                        expansion: self.expansion(),
                    },
                })
            }
            TokenType::LeftBracket => {
                self.advance();
                let span = Span {
                    line: peeked_token.line,
                    column: peeked_token.column,
                    length: peeked_token.length,
                    expansion: self.expansion(),
                };
                let mut elements = Vec::new();
                if !self.check(&TokenType::RightBracket) {
                    loop {
                        elements.push(self.parse_expr()?);
                        if !self.match_token(&TokenType::Comma) {
                            break;
                        }
                    }
                }
                self.consume(&TokenType::RightBracket, "Expected ']'")?;
                Expr::Array(ArrayExpr { elements, span })
            }
            TokenType::Memory => Expr::MemorySpace(MemorySpaceExpr {
                space: self.parse_memory_space()?,
                span: Span::default(),
            }),
            TokenType::Topology => Expr::Topology(TopologyExpr {
                top: self.parse_topology()?,
                span: Span::default(),
            }),
            TokenType::Verified => {
                self.advance();
                self.consume(&TokenType::LeftParen, "Expected '(' after Verified")?;
                let inner = self.parse_expr()?;
                self.consume(&TokenType::RightParen, "Expected ')'")?;
                Expr::FunctionCall(FunctionCallExpr {
                    owner_type_args: None,
                    name: "Verified".to_string().into(),
                    type_args: None,
                    args: vec![inner],
                    span: Span::default(),
                    by_the_compiler: false,
                })
            }
            // `Distinct::check(t)` and `DisjointRanges::check(t)` check the values of `t` and
            // call `core::distinct`.
            TokenType::Distinct | TokenType::DisjointRanges
                if self.peek_n(1).kind == TokenType::DoubleColon =>
            {
                let claim = if peeked_token.kind == TokenType::Distinct {
                    "Distinct"
                } else {
                    "DisjointRanges"
                };
                self.advance();
                self.advance();
                match &self.advance().kind {
                    TokenType::Identifier(s) if *s == "check" => {}
                    _ => return Err(self.error(&format!("Expected 'check' after '{claim}::'"))),
                }
                self.consume(
                    &TokenType::LeftParen,
                    &format!("Expected '(' after {claim}::check"),
                )?;
                let mut args = Vec::new();
                if !self.check(&TokenType::RightParen) {
                    args.push(self.parse_expr()?);
                    while self.match_token(&TokenType::Comma) {
                        args.push(self.parse_expr()?);
                    }
                }
                self.consume(&TokenType::RightParen, "Expected ')'")?;
                self.uses_distinct_check = true;
                Expr::FunctionCall(FunctionCallExpr {
                    owner_type_args: None,
                    name: format!("{claim}::check").into(),
                    type_args: None,
                    args,
                    span: Span {
                        line: peeked_token.line,
                        column: peeked_token.column,
                        length: peeked_token.length,
                        expansion: self.expansion(),
                    },
                    by_the_compiler: false,
                })
            }
            TokenType::Distinct | TokenType::DisjointRanges => {
                let name = if peeked_token.kind == TokenType::Distinct {
                    "Distinct"
                } else {
                    "DisjointRanges"
                };
                self.advance();
                self.consume(&TokenType::LeftParen, &format!("Expected '(' after {name}"))?;
                let inner = self.parse_expr()?;
                self.consume(&TokenType::RightParen, "Expected ')'")?;
                Expr::FunctionCall(FunctionCallExpr {
                    owner_type_args: None,
                    name: name.to_string().into(),
                    type_args: None,
                    args: vec![inner],
                    span: Span {
                        line: peeked_token.line,
                        column: peeked_token.column,
                        length: peeked_token.length,
                        expansion: self.expansion(),
                    },
                    by_the_compiler: false,
                })
            }
            TokenType::Grad => {
                self.advance();
                self.consume(&TokenType::LeftParen, "Expected '(' after 'grad'")?;
                let target_fn = match self.advance().kind.clone() {
                    TokenType::Identifier(s) => s.to_string(),
                    _ => {
                        return Err(
                            self.error("Expected function identifier as first argument to grad")
                        )
                    }
                };
                let mut args = Vec::new();
                if self.match_token(&TokenType::Comma) && !self.check(&TokenType::RightParen) {
                    loop {
                        args.push(self.parse_expr()?);
                        if !self.match_token(&TokenType::Comma) {
                            break;
                        }
                    }
                }
                self.consume(&TokenType::RightParen, "Expected ')'")?;
                Expr::Grad(GradExpr {
                    target_fn: target_fn.into(),
                    args,
                    span: Span::default(),
                })
            }
            TokenType::Vjp => {
                self.advance();
                self.consume(&TokenType::LeftParen, "Expected '(' after 'vjp'")?;
                let target_fn = match self.advance().kind.clone() {
                    TokenType::Identifier(s) => s.to_string(),
                    _ => {
                        return Err(
                            self.error("Expected function identifier as first argument to vjp")
                        )
                    }
                };
                self.consume(&TokenType::Comma, "Expected comma after function name")?;
                let mut all_args = Vec::new();
                if !self.check(&TokenType::RightParen) {
                    loop {
                        all_args.push(self.parse_expr()?);
                        if !self.match_token(&TokenType::Comma) {
                            break;
                        }
                    }
                }
                self.consume(&TokenType::RightParen, "Expected ')'")?;
                if all_args.is_empty() {
                    return Err(self.error("Expected cotangent argument for vjp"));
                }
                let cotangent = all_args.pop().unwrap();
                Expr::Vjp(VjpExpr {
                    target_fn: target_fn.into(),
                    args: all_args,
                    cotangent: Box::new(cotangent),
                    span: Span::default(),
                })
            }
            TokenType::Jvp => {
                self.advance();
                self.consume(&TokenType::LeftParen, "Expected '(' after 'jvp'")?;
                let target_fn = match self.advance().kind.clone() {
                    TokenType::Identifier(s) => s.to_string(),
                    _ => {
                        return Err(
                            self.error("Expected function identifier as first argument to jvp")
                        )
                    }
                };
                self.consume(&TokenType::Comma, "Expected comma after function name")?;
                let mut all_args = Vec::new();
                if !self.check(&TokenType::RightParen) {
                    loop {
                        all_args.push(self.parse_expr()?);
                        if !self.match_token(&TokenType::Comma) {
                            break;
                        }
                    }
                }
                self.consume(&TokenType::RightParen, "Expected ')'")?;
                if all_args.is_empty() {
                    return Err(self.error("Expected tangent argument for jvp"));
                }
                let tangent = all_args.pop().unwrap();
                Expr::Jvp(JvpExpr {
                    target_fn: target_fn.into(),
                    args: all_args,
                    tangent: Box::new(tangent),
                    span: Span::default(),
                })
            }
            _ => {
                let token = self.advance().clone();
                match token.kind {
                    TokenType::LeftParen => {
                        // Parentheses are a fresh expression context, so a shift inside them
                        // is a shift even when the parentheses sit in a constant generic argument.
                        let saved_closing_angles = self.closing_angles_end_const_arg;
                        self.closing_angles_end_const_arg = false;
                        let grouped = (|| -> ParseResult<'a, Expr> {
                            let expr = self.parse_expr()?;
                            if self.check(&TokenType::Comma) {
                                // `(a, b)`: a tuple, which is the struct `core::tuple` declares for
                                // its length, its type arguments inferred from `a` and `b`.
                                let mut elems = vec![expr];
                                while self.match_token(&TokenType::Comma) {
                                    if self.check(&TokenType::RightParen) {
                                        break;
                                    }
                                    elems.push(self.parse_expr()?);
                                }
                                self.consume(&TokenType::RightParen, "Expected ')' after a tuple")?;
                                let name = self.tuple_struct(elems.len())?;
                                Ok(Expr::StructInit(StructInitExpr {
                                    name: name.into(),
                                    type_args: Vec::new(),
                                    fields: elems
                                        .into_iter()
                                        .enumerate()
                                        .map(|(i, e)| (format!("_{i}").into(), e))
                                        .collect(),
                                    type_id: None,
                                    made_by_the_compiler: false,
                                    span: Span {
                                        line: token.line,
                                        column: token.column,
                                        length: token.length,
                                        expansion: token.expansion,
                                    },
                                }))
                            } else {
                                self.consume(
                                    &TokenType::RightParen,
                                    "Expected ')' after expression",
                                )?;
                                Ok(expr)
                            }
                        })();
                        self.closing_angles_end_const_arg = saved_closing_angles;
                        grouped?
                    }
                    TokenType::Identifier(s) => {
                        let ident_line = token.line;
                        let ident_end_col = token.column + token.length;

                        let mut is_macro = false;
                        if self.check(&TokenType::Bang) {
                            let bang_token = self.peek();
                            if bang_token.line == ident_line && bang_token.column == ident_end_col {
                                is_macro = true;
                            } else {
                                return Err(self.error_at(&token, &format!("Macro invocations must not have spaces between the macro name and '!'. Did you mean `{}!`?", s)));
                            }
                        }

                        if is_macro {
                            self.advance(); // consume Bang
                            let token_tree = self.parse_token_tree()?;
                            // Only `mlir!` has a `{ .. }` block after its arguments. After any
                            // other macro the `{` is not its own, as in `if x == m!(a) {`.
                            let mut block_tree = None;
                            if s == "mlir" && self.check(&TokenType::LeftBrace) {
                                block_tree = Some(self.parse_token_tree()?);
                            }
                            Expr::MacroCall(MacroCallExpr {
                                name: s.to_string().into(),
                                token_tree,
                                block_tree,
                                span: crate::syntax::Span {
                                    line: token.line,
                                    column: token.column,
                                    length: token.length,
                                    expansion: token.expansion,
                                },
                                locals: self.locals_in_scope(),
                            })
                        } else {
                            let span = crate::syntax::Span {
                                line: token.line,
                                column: token.column,
                                length: token.length,
                                expansion: token.expansion,
                            };
                            self.parse_identifier_expr(s.to_string(), span)?
                        }
                    }
                    TokenType::Return => self.parse_identifier_expr(
                        "return".to_string(),
                        crate::syntax::Span {
                            line: token.line,
                            column: token.column,
                            length: token.length,
                            expansion: self.expansion(),
                        },
                    )?,
                    TokenType::Number(s) => {
                        let (num_str, el_ty) =
                            infer_number_literal(s).map_err(|e| self.error_at(&token, &e))?;

                        Expr::Number(NumberExpr {
                            value: num_str.into(),
                            written: Some(WrittenNumber {
                                text: written_number(s).into(),
                                span: Span {
                                    line: token.line,
                                    column: token.column,
                                    length: token.length,
                                    expansion: self.expansion(),
                                },
                                has_suffix: el_ty.is_some(),
                            }),
                            ty: el_ty,
                            span: crate::syntax::Span {
                                line: token.line,
                                column: token.column,
                                length: token.length,
                                expansion: self.expansion(),
                            },
                        })
                    }
                    TokenType::StringLiteral(s) => Expr::StringLiteral(StringLiteralExpr {
                        value: s.into(),
                        span: Span::default(),
                    }),

                    TokenType::Comptime => {
                        self.consume(&TokenType::LeftBrace, "Expected '{' for comptime block")?;
                        let mut stmts = Vec::new();
                        let mut ret_expr = None;
                        while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
                            // A statement that a desugaring puts before this one goes in the block.
                            let mark = self.prefix_stmts.len();
                            let stmt = self.parse_statement()?;
                            stmts.extend(self.prefix_stmts.drain(mark..));
                            // Only a last expression with no `;` is the block's value. A last
                            // statement that ends with `;` stays one of the block's statements.
                            if self.check(&TokenType::RightBrace) {
                                if let Statement::ExprStmt(ExprStmtStmt {
                                    expr: e,
                                    has_semi: false,
                                    span: _,
                                }) = stmt
                                {
                                    ret_expr = Some(Box::new(e));
                                    break;
                                }
                            }
                            stmts.push(stmt);
                            stmts.append(&mut self.pending_stmts);
                        }
                        self.consume(&TokenType::RightBrace, "Expected '}'")?;
                        Expr::ComptimeBlock(ComptimeBlockExpr {
                            stmts,
                            ret: ret_expr,
                            span: Span {
                                line: token.line,
                                column: token.column,
                                length: token.length,
                                expansion: self.expansion(),
                            },
                        })
                    }
                    TokenType::Pipe | TokenType::OrOr => {
                        let mut params = Vec::new();
                        if token.kind == TokenType::Pipe {
                            if !self.check(&TokenType::Pipe) {
                                loop {
                                    let name = match self.advance().kind.clone() {
                                        TokenType::Identifier(s) => s.to_string(),
                                        _ => {
                                            return Err(
                                                self.error("Expected identifier in closure params")
                                            )
                                        }
                                    };
                                    let ty = if self.match_token(&TokenType::Colon) {
                                        self.parse_type()?
                                    } else {
                                        Type::Unknown
                                    };
                                    params.push((name.into(), ty));
                                    if !self.match_token(&TokenType::Comma) {
                                        break;
                                    }
                                }
                            }
                            self.consume(&TokenType::Pipe, "Expected '|' after closure params")?;
                        }
                        // `|x| -> T { .. }`: a closure with a return type has a block body.
                        let ret_ty = if self.match_token(&TokenType::Arrow) {
                            Some(self.parse_type()?)
                        } else {
                            None
                        };
                        let body = if self.check(&TokenType::LeftBrace) {
                            Box::new(self.parse_closure_block()?)
                        } else if ret_ty.is_some() {
                            return Err(self.error(
                                "A closure with a return type needs a block body: `|x| -> T { .. }`",
                            ));
                        } else {
                            Box::new(self.parse_expr()?)
                        };
                        Expr::Closure(ClosureExpr {
                            param_locals: Vec::new(),
                            params,
                            body,
                            ret_ty,
                            captures: vec![],
                            span: Span {
                                line: token.line,
                                column: token.column,
                                length: token.length,
                                expansion: self.expansion(),
                            },
                        })
                    }
                    // Like `unsafe`, a `tasks` or `spawn` block returns before the postfix loop
                    // below. A `(` or `[` on the next line then starts a new statement.
                    TokenType::Tasks => {
                        let expr = self.parse_task_block(TaskBlockKind::Tasks, &token)?;
                        return Ok(self.wrap_try(expr));
                    }
                    TokenType::Spawn if self.check(&TokenType::LeftBrace) => {
                        let expr = self.parse_task_block(TaskBlockKind::Spawn, &token)?;
                        return Ok(self.wrap_try(expr));
                    }
                    TokenType::Spawn => {
                        self.consume(&TokenType::On, "Expected 'on' or '{' after 'spawn'")?;
                        self.consume(&TokenType::LeftParen, "Expected '('")?;
                        let top = self.parse_topology()?;
                        let mut max_registers = None;
                        while self.match_token(&TokenType::Comma) {
                            if self.check(&TokenType::RightParen) {
                                break;
                            }
                            let opt_token = self.peek().clone();
                            let opt_name = match &opt_token.kind {
                                TokenType::Identifier(id) => (*id).to_string(),
                                _ => {
                                    return Err(self.error_at(
                                        &opt_token,
                                        "Expected option name in 'on(...)'",
                                    ));
                                }
                            };
                            self.advance();
                            match opt_name.as_ref() {
                                "max_registers" => {
                                    if max_registers.is_some() {
                                        return Err(self.error_at(
                                            &opt_token,
                                            "Duplicate option 'max_registers' in 'on(...)'",
                                        ));
                                    }
                                    self.consume(
                                        &TokenType::Colon,
                                        "Expected ':' after 'max_registers'",
                                    )?;
                                    let val_token = self.peek().clone();
                                    if let TokenType::Number(n_str) = val_token.kind {
                                        self.advance();
                                        // A `Number` token keeps its type suffix (`96i32`), so the
                                        // digits run to the first letter. The value is parsed as
                                        // `u64` and the checker compares it, so a value that PTX
                                        // cannot take is error E6044, not a parse error.
                                        let digits =
                                            match n_str.find(|c: char| c.is_ascii_alphabetic()) {
                                                Some(pos) => &n_str[..pos],
                                                None => n_str,
                                            };
                                        match digits.parse::<u64>() {
                                            Ok(val) => max_registers = Some(val),
                                            Err(_) => {
                                                return Err(self.error_at(
                                                    &val_token,
                                                    "Expected a valid integer for 'max_registers'",
                                                ));
                                            }
                                        }
                                    } else {
                                        return Err(self.error_at(
                                            &val_token,
                                            "Expected a number after 'max_registers:'",
                                        ));
                                    }
                                }
                                other => {
                                    return Err(self.error_at(
                                        &opt_token,
                                        &format!("Unknown option '{}' in 'on(...)'", other),
                                    ));
                                }
                            }
                        }
                        self.consume(&TokenType::RightParen, "Expected ')'")?;
                        self.consume(&TokenType::LeftBrace, "Expected '{'")?;
                        let mut stmts = Vec::new();
                        let mut ret_expr = None;
                        while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
                            // A statement that a desugaring puts before this one goes in the block.
                            let mark = self.prefix_stmts.len();
                            let stmt = self.parse_statement()?;
                            stmts.extend(self.prefix_stmts.drain(mark..));
                            if self.check(&TokenType::RightBrace) {
                                if let Statement::ExprStmt(ExprStmtStmt {
                                    expr: e,
                                    has_semi,
                                    span: _,
                                }) = &stmt
                                {
                                    if !*has_semi {
                                        ret_expr = Some(Box::new(e.clone()));
                                        break;
                                    }
                                }
                            }
                            stmts.push(stmt);
                            stmts.append(&mut self.pending_stmts);
                        }
                        self.consume(&TokenType::RightBrace, "Expected '}'")?;
                        let mut spawn_expr = SpawnOnExpr::new(
                            top,
                            stmts,
                            ret_expr,
                            Span {
                                line: token.line,
                                column: token.column,
                                length: token.length,
                                expansion: self.expansion(),
                            },
                        );
                        spawn_expr.max_registers = max_registers;
                        return Ok(self.wrap_try(Expr::SpawnOn(spawn_expr)));
                    }
                    TokenType::Unknown('"') => {
                        return Err(self.error_at(&token, super::UNCLOSED_STRING))
                    }
                    TokenType::UnknownEscape(c, _) => {
                        return Err(self.error_at(
                            &token,
                            &format!(
                                "this string has the escape `\\{c}`, which Vx does not know. A \
                                 string can use `\\n`, `\\t`, `\\r`, `\\\"` and `\\\\`"
                            ),
                        ))
                    }
                    _ => {
                        return Err(self.error_at(
                            &token,
                            &format!("Expected expression, found {:?}", token.kind),
                        ))
                    }
                }
            }
        };

        self.parse_postfix(expr)
    }

    /// The postfix operators after an expression: `.member`, `.method()`, `(args)`, `[index]`
    /// and `?`.
    fn parse_postfix(&mut self, mut expr: Expr) -> ParseResult<'a, Expr> {
        loop {
            if self.match_token(&TokenType::Dot) {
                // The method name's own token, so a diagnostic about the call points at it.
                let name_span = crate::syntax::Span {
                    line: self.peek().line,
                    column: self.peek().column,
                    length: self.peek().length,
                    expansion: self.peek().expansion,
                };
                let ident = match self.advance().kind.clone() {
                    TokenType::Identifier(s) => s.to_string(),
                    // `t.0`, a tuple's element, is its field `_0`. `t.0.1` lexes its tail as the
                    // number `0.1`, so each part is one step.
                    TokenType::Number(n) if n.chars().all(|c| c.is_ascii_digit() || c == '.') => {
                        for part in n.split('.') {
                            expr = Expr::MemberAccess(MemberAccessExpr {
                                base: Box::new(expr),
                                member: format!("_{part}").into(),
                                struct_ty: None,
                                span: name_span,
                            });
                        }
                        continue;
                    }
                    _ => return Err(self.error("Expected identifier after '.'")),
                };
                if self.match_token(&TokenType::LeftParen) {
                    let mut args = Vec::new();
                    if !self.check(&TokenType::RightParen) {
                        loop {
                            args.push(self.parse_expr()?);
                            if !self.match_token(&TokenType::Comma) {
                                break;
                            }
                        }
                    }
                    self.consume(&TokenType::RightParen, "Expected ')'")?;
                    expr = Expr::MethodCall(MethodCallExpr {
                        base: Box::new(expr),
                        method_name: ident.to_string().into(),
                        type_args: None,
                        args,
                        span: name_span,
                    });
                } else {
                    expr = Expr::MemberAccess(MemberAccessExpr {
                        base: Box::new(expr),
                        member: ident.into(),
                        struct_ty: None,
                        span: name_span,
                    });
                }
            } else if self.match_token(&TokenType::LeftParen) {
                let mut args = Vec::new();
                if !self.check(&TokenType::RightParen) {
                    loop {
                        args.push(self.parse_expr()?);
                        if !self.match_token(&TokenType::Comma) {
                            break;
                        }
                    }
                }
                self.consume(&TokenType::RightParen, "Expected ')'")?;
                let span = expr.span();
                expr = Expr::IndirectCall(IndirectCallExpr {
                    callee: Box::new(expr),
                    args,
                    target_func_ty: None,
                    span,
                });
            } else if self.check(&TokenType::LeftBracket) {
                // The `[` token, so a diagnostic about the index points at it.
                let ix_span = crate::syntax::Span {
                    line: self.peek().line,
                    column: self.peek().column,
                    length: self.peek().length,
                    expansion: self.expansion(),
                };
                self.advance();
                let index = self.parse_expr()?;
                self.consume(&TokenType::RightBracket, "Expected ']'")?;
                expr = Expr::IndexAccess(IndexAccessExpr {
                    base: Box::new(expr),
                    index: Box::new(index),
                    span: ix_span,
                });
            } else if self.check(&TokenType::Question) {
                expr = self.wrap_try(expr);
            } else {
                break;
            }
        }

        Ok(expr)
    }

    fn parse_if_expr(&mut self) -> ParseResult<'a, IfExpr> {
        let start = self.pos;
        let if_span = self.next_span();
        self.advance();
        let is_comptime = self.match_token(&TokenType::Comptime);
        self.reject_let_condition("if")?;
        let cond = self.parse_expr_before_block()?;
        let then_start = self.pos;
        self.consume(&TokenType::LeftBrace, "Expected '{'")?;
        let mut then_block = Vec::new();
        while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
            self.parse_statement_into(&mut then_block)?;
        }
        self.consume(&TokenType::RightBrace, "Expected '}'")?;
        let then_end = self.pos;

        let mut else_block = None;
        let mut else_range = None;
        if self.match_token(&TokenType::Else) {
            if self.check(&TokenType::If) {
                // `else if`
                let inner_if = self.parse_if_expr()?;
                else_block = Some(vec![Statement::ExprStmt(ExprStmtStmt {
                    expr: Expr::If(inner_if),
                    has_semi: false,
                    span: Span::default(),
                })]);
            } else {
                let else_start = self.pos;
                self.consume(&TokenType::LeftBrace, "Expected '{'")?;
                let mut block = Vec::new();
                while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
                    self.parse_statement_into(&mut block)?;
                }
                self.consume(&TokenType::RightBrace, "Expected '}'")?;
                else_range = Some(else_start..self.pos);
                else_block = Some(block);
            }
        }
        // For the formatter: an `if` value that can stay on one line, as in
        // `if c { 1 } else { 0 }`, with one value and no statement in each branch. A macro call
        // such as `vec![1]` can be the value too.
        let one_value = |block: &[Statement]| {
            matches!(
                block,
                [Statement::ExprStmt(ExprStmtStmt {
                    has_semi: false,
                    ..
                })] | [Statement::MacroCall(crate::syntax::stmt::MacroCallStmt {
                    has_semi: false,
                    ..
                })]
            )
        };
        if let (Some(else_range), Some(else_statements)) = (&else_range, &else_block) {
            if self.recording() && one_value(&then_block) && one_value(else_statements) {
                if let Some(records) = &mut self.recorder {
                    for tokens in [then_start..then_end, else_range.clone()] {
                        records.push(SyntaxRecord {
                            kind: RecordedKind::IfValueBranch,
                            tokens,
                        });
                    }
                }
                self.record(RecordedKind::IfValue, start);
            }
        }
        Ok(IfExpr {
            is_comptime,
            cond: Box::new(cond),
            then_block,
            else_block,
            span: if_span,
        })
    }

    fn wrap_try(&mut self, mut expr: Expr) -> Expr {
        while self.check(&TokenType::Question) {
            let token = self.advance();
            let span = Span {
                line: token.line,
                column: token.column,
                length: token.length,
                expansion: self.expansion(),
            };
            expr = Expr::UnaryOp(UnaryOpExpr {
                op: UnaryOp::Try,
                expr: Box::new(expr),
                span,
            });
        }
        expr
    }

    /// `parse_primary_expr` followed by any `as` casts.
    /// This level sits between binary operators (looser) and unary operators
    /// (tighter), matching Rust: `*r as T` is `(*r) as T`, not `*(r as T)`.
    pub(crate) fn parse_as_expr(&mut self) -> ParseResult<'a, Expr> {
        let mut expr = self.parse_primary_expr()?;
        while self.check(&TokenType::As) {
            let as_span = self.next_span();
            self.advance();
            let target_ty = self.parse_type()?;
            expr = Expr::AsCast(AsCastExpr {
                expr: Box::new(expr),
                target_ty,
                source_ty: None,
                span: as_span,
            });
            let op = match self.peek().kind {
                TokenType::Question => Some(("`?`", "(x as T)?")),
                TokenType::Dot => Some(("`.`", "(x as T).f")),
                TokenType::LeftBracket => Some(("`[`", "(x as T)[i]")),
                TokenType::LeftParen => Some(("`(`", "(x as T)(arg)")),
                _ => None,
            };
            if let Some((op, example)) = op {
                return Err(self.error(&format!(
                    "a cast cannot have {op} directly after it. Put the cast in parentheses, as in `{example}`"
                )));
            }
        }
        Ok(expr)
    }

    /// The body of `tasks { .. }` or `spawn { .. }`, after the keyword `token`. A last
    /// expression with no `;` is the value of the block.
    fn parse_task_block(
        &mut self,
        kind: TaskBlockKind,
        token: &Token<'a>,
    ) -> ParseResult<'a, Expr> {
        self.consume(&TokenType::LeftBrace, "Expected '{'")?;
        let mut stmts = Vec::new();
        while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
            self.parse_statement_into(&mut stmts)?;
        }
        let mut ret = None;
        if let Some(Statement::ExprStmt(ExprStmtStmt {
            expr,
            has_semi: false,
            span: _,
        })) = stmts.last().cloned()
        {
            stmts.pop();
            ret = Some(Box::new(expr));
        }
        self.consume(&TokenType::RightBrace, "Expected '}'")?;
        Ok(Expr::TaskBlock(TaskBlockExpr {
            kind,
            stmts,
            ret,
            span: Span {
                line: token.line,
                column: token.column,
                length: token.length,
                expansion: self.expansion(),
            },
        }))
    }

    /// The block body of a closure, `{ ..; v }`: a plain block whose last expression with no
    /// `;` is its value.
    fn parse_closure_block(&mut self) -> ParseResult<'a, Expr> {
        let brace = self.peek().clone();
        self.consume(&TokenType::LeftBrace, "Expected '{'")?;
        let mut stmts = Vec::new();
        while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
            self.parse_statement_into(&mut stmts)?;
        }
        let mut ret = None;
        if let Some(Statement::ExprStmt(ExprStmtStmt {
            has_semi: false, ..
        })) = stmts.last()
        {
            let Some(Statement::ExprStmt(e)) = stmts.pop() else {
                unreachable!("matched above")
            };
            ret = Some(Box::new(e.expr));
        }
        self.consume(&TokenType::RightBrace, "Expected '}'")?;
        let mut block = UnsafeBlockExpr::new(
            stmts,
            ret,
            crate::syntax::Span {
                line: brace.line,
                column: brace.column,
                length: brace.length,
                expansion: self.expansion(),
            },
        );
        block.closure_body = true;
        Ok(Expr::UnsafeBlock(block))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::Lexer;

    fn parse_expr(input: &str) -> Expr {
        let mut lexer = Lexer::new(input);
        let tokens = lexer.tokenize();
        let mut parser = Parser::new(&tokens, input);
        parser.parse_expr().expect("Failed to parse expression")
    }

    fn parse_expr_err(input: &str) -> String {
        let mut lexer = Lexer::new(input);
        let tokens = lexer.tokenize();
        let mut parser = Parser::new(&tokens, input);
        match parser.parse_expr() {
            Ok(expr) => panic!("Expected parse error for '{}', but got {:?}", input, expr),
            Err(crate::parser::ParserError::Custom { message, .. }) => message,
            Err(other) => other.format(input, None),
        }
    }

    fn parse_program(input: &str) -> crate::syntax::Program {
        let mut lexer = Lexer::new(input);
        let tokens = lexer.tokenize();
        let mut parser = Parser::new(&tokens, input);
        parser.parse().expect("Failed to parse program")
    }

    #[test]
    fn test_parse_enum_variant_no_payload() {
        let input = "Option::None";
        let expr = parse_expr(input);
        if let Expr::EnumVariant(EnumVariantExpr {
            enum_name,
            variant_name,
            payload,
            span: _,
            type_args: _,
        }) = expr
        {
            assert_eq!(enum_name.as_ref(), "Option");
            assert_eq!(variant_name.as_ref(), "None");
            assert!(payload.is_none());
        } else {
            panic!("Expected EnumVariant, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_enum_variant_with_payload() {
        let input = "Option::Some(x)";
        let expr = parse_expr(input);
        // Enum variants with payloads are parsed as FunctionCall in the parser phase.
        // They are later rewritten to EnumVariant by Sema.
        if let Expr::FunctionCall(FunctionCallExpr {
            owner_type_args: _,
            name,
            args,
            ..
        }) = expr
        {
            assert_eq!(name.as_ref(), "Option::Some");
            assert_eq!(args.len(), 1);
            if let Expr::Identifier(IdentifierExpr {
                local: _,
                name,
                span: _,
            }) = &args[0]
            {
                assert_eq!(name.as_ref(), "x");
            } else {
                panic!("Expected Identifier payload");
            }
        } else {
            panic!("Expected FunctionCall, got {:?}", expr);
        }
    }

    #[test]
    fn self_enum_constructions_keep_the_impl_type_arguments() {
        let argument =
            crate::parser::types::parse_type_text("*const Tensor<f32, [4], Memory::GPU_HBM>")
                .unwrap();
        for input in ["Self::None", "Self::Some(p)"] {
            let mut lexer = Lexer::new(input);
            let tokens = lexer.tokenize();
            let mut parser = Parser::new(&tokens, input);
            parser.impl_self = Some(Type::GenericInstance(
                Box::new(Type::Enum("Opt".into(), None)),
                vec![argument.clone()],
            ));
            let expr = parser.parse_expr().expect("enum construction");
            let arguments = match &expr {
                Expr::EnumVariant(expr) => &expr.type_args,
                Expr::FunctionCall(expr) => &expr.owner_type_args,
                _ => panic!("expected enum construction"),
            };
            assert_eq!(
                arguments.as_deref(),
                Some(std::slice::from_ref(&argument)),
                "{input} retains its structural type arguments"
            );
        }
    }

    #[test]
    fn test_parse_generic_enum_variant() {
        let input = "Option<i32>::Some(x)";
        let expr = parse_expr(input);
        // Similarly, generic enum variants with payloads are FunctionCalls initially.
        if let Expr::FunctionCall(FunctionCallExpr {
            owner_type_args: _,
            name,
            args,
            ..
        }) = expr
        {
            assert_eq!(name.as_ref(), "Option<i32>::Some");
            assert_eq!(args.len(), 1);
        } else {
            panic!("Expected FunctionCall, got {:?}", expr);
        }
    }

    #[test]
    fn a_constant_argument_before_another_closing_angle_is_not_a_shift() {
        for input in [
            "Pair<i64, Grid<4>> { a : 1i64, b : g }",
            "Pair<i64, Grid<4>>",
        ] {
            let expr = parse_expr(input);
            let text = format!("{expr:?}");
            assert!(
                !text.contains("Shr"),
                "{input} read the two closing angles as a shift: {text}"
            );
        }
        let ty = crate::parser::types::parse_type_text("Pair<i64, Grid<4>>")
            .expect("Pair<i64, Grid<4>> parses as a type");
        assert_eq!(ty.to_string(), "Pair<i64, Grid<4>>");
    }

    #[test]
    fn a_shift_in_parentheses_stays_a_shift_inside_a_constant_argument() {
        let ty = crate::parser::types::parse_type_text("Grid<(8 >> 1)>")
            .expect("a parenthesized shift is a constant argument");
        let text = format!("{ty:?}");
        assert!(
            text.contains("Shr"),
            "the parenthesized shift was lost: {text}"
        );
    }

    #[test]
    fn a_shift_in_the_arguments_of_a_call_stays_a_shift_inside_a_constant_argument() {
        for input in ["Grid<twice(8 >> 2)> { n : 2 }", "Grid<xs[8 >> 2]>"] {
            let expr = parse_expr(input);
            let text = format!("{expr:?}");
            assert!(
                text.contains("Shr"),
                "{input} lost the shift inside the brackets: {text}"
            );
        }
        // A bare name keeps its type arguments in its name, which is written from the parsed
        // shift.
        let input = "Grid<twice(8 >> 2)>";
        match parse_expr(input) {
            Expr::Identifier(id) => assert_eq!(id.name.to_string(), input),
            other => panic!("{input} is not a name: {other:?}"),
        }
    }

    #[test]
    fn a_shift_without_parentheses_in_a_constant_argument_says_to_add_them() {
        let message = parse_expr_err("Grid<8 >> 1> { n : 2 }");
        assert!(
            message.contains("a shift in a constant argument needs parentheses"),
            "unexpected message: {message}"
        );
    }

    #[test]
    fn a_struct_literal_keeps_its_type_arguments_out_of_its_name() {
        let expr = parse_expr("Pair<Grid<4>, i64> { a : g, b : 1i64 }");
        let Expr::StructInit(literal) = expr else {
            panic!("expected a struct literal, got {expr:?}");
        };
        assert_eq!(literal.name.as_ref(), "Pair");
        assert_eq!(literal.type_args.len(), 2);
        assert_eq!(literal.type_args[0].to_string(), "Grid<4>");
        assert_eq!(literal.type_args[1], Type::Scalar(ElementType::I64));
        assert_eq!(literal.ty().to_string(), "Pair<Grid<4>, i64>");
    }

    #[test]
    fn a_self_struct_literal_gets_the_type_arguments_of_the_impl() {
        let input = "Self { a : x }";
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let t = Type::Generic("T".into(), None);
        parser.impl_self = Some(Type::GenericInstance(
            Box::new(Type::Struct("Pair".into(), None)),
            vec![t.clone()],
        ));
        let expr = parser.parse_expr().expect("a struct literal");
        let Expr::StructInit(literal) = expr else {
            panic!("expected a struct literal, got {expr:?}");
        };
        assert_eq!(literal.name.as_ref(), "Pair");
        assert_eq!(literal.type_args, vec![t]);
    }

    #[test]
    fn an_enum_value_keeps_its_type_arguments_out_of_its_name() {
        let expr = parse_expr("Choice<Grid<4>, i64>::Neither");
        let Expr::EnumVariant(value) = expr else {
            panic!("expected an enum value, got {expr:?}");
        };
        assert_eq!(value.enum_name.as_ref(), "Choice");
        let args = value.type_args.as_deref().expect("the type arguments");
        assert_eq!(args.len(), 2);
        assert_eq!(args[0].to_string(), "Grid<4>");
        assert_eq!(args[1], Type::Scalar(ElementType::I64));
        assert_eq!(value.ty().to_string(), "Choice<Grid<4>, i64>");
    }

    #[test]
    fn a_self_enum_value_gets_the_type_arguments_of_the_impl() {
        let input = "Self::None";
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let t = Type::Generic("T".into(), None);
        parser.impl_self = Some(Type::GenericInstance(
            Box::new(Type::Struct("Option".into(), None)),
            vec![t.clone()],
        ));
        let expr = parser.parse_expr().expect("an enum value");
        let Expr::EnumVariant(value) = expr else {
            panic!("expected an enum value, got {expr:?}");
        };
        assert_eq!(value.enum_name.as_ref(), "Option");
        assert_eq!(value.type_args, Some(vec![t]));
    }

    #[test]
    fn an_enum_pattern_keeps_its_type_arguments_out_of_its_name() {
        let input = "Result<Pair<i64, i64>, i32>::Ok(p)";
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let pattern = parser.parse_pattern().expect("an enum pattern");
        let Pattern::EnumVariant {
            enum_name,
            type_args,
            variant_name,
            payload,
        } = pattern
        else {
            panic!("expected an enum pattern, got {pattern:?}");
        };
        assert_eq!(enum_name.as_ref(), "Result");
        let args = type_args.as_deref().expect("the type arguments");
        assert_eq!(args.len(), 2);
        assert_eq!(args[0].to_string(), "Pair<i64, i64>");
        assert_eq!(args[1], Type::Scalar(ElementType::I32));
        assert_eq!(variant_name.as_ref(), "Ok");
        assert_eq!(payload, Some(vec![Pattern::Identifier("p".into(), None)]));
    }

    #[test]
    fn tuple_payload_pattern_preserves_names_and_wildcards() {
        let input = "Option<(i64, i64)>::Some((a, _))";
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let pattern = parser.parse_pattern().expect("a tuple payload pattern");
        let Pattern::EnumVariant { payload, .. } = pattern else {
            panic!("expected an enum pattern, got {pattern:?}");
        };
        assert_eq!(
            payload,
            Some(vec![Pattern::Tuple(vec![
                Pattern::Identifier("a".into(), None),
                Pattern::Wildcard,
            ])])
        );
        assert!(parser.uses_tuples);
        assert!(parser.check(&TokenType::Eof));
    }

    #[test]
    fn tuple_payload_pattern_stays_inside_the_match() {
        let expr =
            parse_expr("match value { Option::Some((a, b)) => { a + b }, Option::None => { 0 } }");
        let Expr::Match(MatchExpr { arms, .. }) = expr else {
            panic!("expected an unchanged match expression, got {expr:?}");
        };
        assert_eq!(arms.len(), 2);
        let Pattern::EnumVariant { payload, .. } = &arms[0].pattern else {
            panic!("expected an enum pattern");
        };
        assert_eq!(
            payload,
            &Some(vec![Pattern::Tuple(vec![
                Pattern::Identifier("a".into(), None),
                Pattern::Identifier("b".into(), None),
            ])])
        );
    }

    #[test]
    fn tuple_payload_pattern_preserves_nesting_and_other_payloads() {
        let input = "Packet::Data(tag, ((a, _), b,), tail)";
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let pattern = parser
            .parse_pattern()
            .expect("a nested tuple payload pattern");
        let Pattern::EnumVariant { payload, .. } = pattern else {
            panic!("expected an enum pattern, got {pattern:?}");
        };
        assert_eq!(
            payload,
            Some(vec![
                Pattern::Identifier("tag".into(), None),
                Pattern::Tuple(vec![
                    Pattern::Tuple(vec![
                        Pattern::Identifier("a".into(), None),
                        Pattern::Wildcard
                    ]),
                    Pattern::Identifier("b".into(), None),
                ]),
                Pattern::Identifier("tail".into(), None),
            ])
        );
        assert!(parser.check(&TokenType::Eof));
    }

    #[test]
    fn tuple_payload_pattern_accepts_the_largest_tuple() {
        let input = "Packet::Data((a, b, c, d, e, f))";
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let pattern = parser.parse_pattern().expect("a six-element tuple pattern");
        let Pattern::EnumVariant { payload, .. } = pattern else {
            panic!("expected an enum pattern, got {pattern:?}");
        };
        let parts = payload.expect("a payload");
        let Pattern::Tuple(elements) = &parts[0] else {
            panic!("expected a tuple, got {parts:?}");
        };
        assert_eq!(elements.len(), Parser::MAX_TUPLE);
        assert!(parser.check(&TokenType::Eof));
    }

    #[test]
    fn tuple_payload_pattern_rejects_unsupported_arities() {
        for (input, arity) in [
            ("Packet::Data(())", 0),
            ("Packet::Data((a))", 1),
            ("Packet::Data((a,))", 1),
            ("Packet::Data((a, b, c, d, e, f, g))", 7),
        ] {
            let tokens = Lexer::new(input).tokenize();
            let mut parser = Parser::new(&tokens, input);
            let error = parser.parse_pattern().expect_err(input);
            assert!(
                error.format(input, None).contains(&format!(
                    "a tuple has 2 to {} elements; this one has {arity}",
                    Parser::MAX_TUPLE
                )),
                "{input}: {error:?}"
            );
        }
    }

    #[test]
    fn tuple_payload_pattern_requires_a_closing_parenthesis() {
        let input = "Packet::Data((a, b";
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let error = parser.parse_pattern().expect_err("an unclosed tuple");
        assert!(error
            .format(input, None)
            .contains("Expected ')' after a tuple pattern"));
    }

    #[test]
    fn a_self_enum_pattern_gets_the_type_arguments_of_the_impl() {
        let input = "Self::Some(x)";
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let t = Type::Generic("T".into(), None);
        parser.impl_self = Some(Type::GenericInstance(
            Box::new(Type::Struct("Option".into(), None)),
            vec![t.clone()],
        ));
        let pattern = parser.parse_pattern().expect("an enum pattern");
        let Pattern::EnumVariant {
            enum_name,
            type_args,
            ..
        } = pattern
        else {
            panic!("expected an enum pattern, got {pattern:?}");
        };
        assert_eq!(enum_name.as_ref(), "Option");
        assert_eq!(type_args, Some(vec![t]));
    }

    #[test]
    fn test_parse_generic_vector() {
        let input = "Vec<i32>::new()";
        let expr = parse_expr(input);
        if let Expr::FunctionCall(FunctionCallExpr {
            owner_type_args: _,
            name,
            args,
            ..
        }) = expr
        {
            assert_eq!(name.as_ref(), "Vec<i32>::new");
            assert_eq!(args.len(), 0);
        } else {
            panic!("Expected FunctionCall, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_generic_vector_push() {
        let input = "vec.push(10)";
        let expr = parse_expr(input);
        if let Expr::MethodCall(MethodCallExpr {
            base,
            method_name,
            args,
            span: _,
            type_args: _,
        }) = expr
        {
            if let Expr::Identifier(IdentifierExpr {
                local: _,
                name,
                span: _,
            }) = &*base
            {
                assert_eq!(name.as_ref(), "vec");
            } else {
                panic!("Expected Identifier base");
            }
            assert_eq!(method_name.as_ref(), "push");
            assert_eq!(args.len(), 1);
            if let Expr::Number(NumberExpr { value, .. }) = &args[0] {
                assert_eq!(value.as_ref(), "10");
            } else {
                panic!("Expected Number payload");
            }
        } else {
            panic!("Expected MethodCall, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_iterators() {
        let input = "vec.iter().map(f)";
        let expr = parse_expr(input);
        if let Expr::MethodCall(MethodCallExpr {
            base,
            method_name,
            args,
            span: _,
            type_args: _,
        }) = expr
        {
            assert_eq!(method_name.as_ref(), "map");
            assert_eq!(args.len(), 1);
            if let Expr::MethodCall(MethodCallExpr {
                base: inner_base,
                method_name: inner_method_name,
                args: inner_args,
                span: _,
                type_args: _,
            }) = &*base
            {
                assert_eq!(inner_method_name.as_ref(), "iter");
                assert_eq!(inner_args.len(), 0);
                if let Expr::Identifier(IdentifierExpr {
                    local: _,
                    name,
                    span: _,
                }) = &**inner_base
                {
                    assert_eq!(name.as_ref(), "vec");
                } else {
                    panic!("Expected Identifier inner_base");
                }
            } else {
                panic!("Expected inner MethodCall");
            }
        } else {
            panic!("Expected MethodCall, got {:?}", expr);
        }
    }

    // ---- infer_number_literal tests ----

    #[test]
    fn test_unsuffixed_literal_is_untyped() {
        // An unsuffixed literal carries no type — it is inferred from context (#240).
        let (num, ty) = infer_number_literal("42").unwrap();
        assert_eq!(num, "42");
        assert_eq!(ty, None);
    }

    #[test]
    fn test_default_integer_i32() {
        assert_eq!(default_number_elem("42"), ElementType::I32);
    }

    #[test]
    fn test_default_integer_large_promotes_to_i64() {
        // 3_000_000_000 overflows i32 but fits i64
        assert_eq!(default_number_elem("3000000000"), ElementType::I64);
    }

    #[test]
    fn test_default_integer_huge_promotes_to_i128() {
        // Overflows i64
        assert_eq!(
            default_number_elem("99999999999999999999"),
            ElementType::I128
        );
    }

    #[test]
    fn test_default_float_defaults_to_f32() {
        assert_eq!(default_number_elem("3.14"), ElementType::F32);
    }

    #[test]
    fn test_infer_scientific_notation() {
        let (num, ty) = infer_number_literal("1e10").unwrap();
        assert_eq!(num, "1e10");
        assert_eq!(ty, None);
        let (num, ty) = infer_number_literal("1.0e-15").unwrap();
        assert_eq!(num, "1.0e-15");
        assert_eq!(ty, None);
        let (num, ty) = infer_number_literal("3.4E39").unwrap();
        assert_eq!(num, "3.4E39");
        assert_eq!(ty, None);
        let (num, ty) = infer_number_literal("1e-15f64").unwrap();
        assert_eq!(num, "1e-15");
        assert_eq!(ty, Some(ElementType::F64));
        let (num, ty) = infer_number_literal("1.5E3f32").unwrap();
        assert_eq!(num, "1.5E3");
        assert_eq!(ty, Some(ElementType::F32));
    }

    #[test]
    fn test_default_scientific_is_float() {
        assert_eq!(default_number_elem("1e-15"), ElementType::F32);
        // 3.4e39 overflows f32 but fits f64
        assert_eq!(default_number_elem("3.4e39"), ElementType::F64);
    }

    #[test]
    fn test_infer_suffixed_literal() {
        let (num, ty) = infer_number_literal("42i64").unwrap();
        assert_eq!(num, "42");
        assert_eq!(ty, Some(ElementType::I64));
    }

    #[test]
    fn test_infer_suffixed_float_literal() {
        let (num, ty) = infer_number_literal("3.14f64").unwrap();
        assert_eq!(num, "3.14");
        assert_eq!(ty, Some(ElementType::F64));
    }

    #[test]
    fn hex_binary_and_octal_literals_become_decimal_text() {
        assert_eq!(
            infer_number_literal("0x2A").unwrap(),
            ("42".to_string(), None)
        );
        assert_eq!(
            infer_number_literal("0xff").unwrap(),
            ("255".to_string(), None)
        );
        assert_eq!(
            infer_number_literal("0b101010").unwrap(),
            ("42".to_string(), None)
        );
        assert_eq!(
            infer_number_literal("0o52").unwrap(),
            ("42".to_string(), None)
        );
        assert_eq!(
            infer_number_literal("0x0").unwrap(),
            ("0".to_string(), None)
        );
    }

    #[test]
    fn a_prefixed_literal_keeps_its_integer_suffix() {
        assert_eq!(
            infer_number_literal("0xFFu8").unwrap(),
            ("255".to_string(), Some(ElementType::U8))
        );
        assert_eq!(
            infer_number_literal("0b1i64").unwrap(),
            ("1".to_string(), Some(ElementType::I64))
        );
        // `f` is a hex digit, so there is no float suffix on a hex literal: `0xFFf32` is the
        // number 0xFFF32, as in Rust.
        assert_eq!(
            infer_number_literal("0xFFf32").unwrap(),
            ("1048370".to_string(), None)
        );
    }

    #[test]
    fn underscores_separate_digits_in_any_base() {
        assert_eq!(
            infer_number_literal("1_000_000").unwrap(),
            ("1000000".to_string(), None)
        );
        assert_eq!(
            infer_number_literal("1_000.5").unwrap(),
            ("1000.5".to_string(), None)
        );
        assert_eq!(
            infer_number_literal("0xDEAD_BEEF").unwrap(),
            ("3735928559".to_string(), None)
        );
        assert_eq!(
            infer_number_literal("0b1111_0000").unwrap(),
            ("240".to_string(), None)
        );
        // An underscore between the digits and the suffix is allowed, as in Rust.
        assert_eq!(
            infer_number_literal("42_u8").unwrap(),
            ("42".to_string(), Some(ElementType::U8))
        );
    }

    #[test]
    fn a_prefixed_literal_with_no_digits_is_an_error() {
        assert!(infer_number_literal("0x")
            .unwrap_err()
            .contains("at least one digit"));
        assert!(infer_number_literal("0b_")
            .unwrap_err()
            .contains("at least one digit"));
    }

    #[test]
    fn a_digit_outside_the_base_is_an_error() {
        let err = infer_number_literal("0b102").unwrap_err();
        assert!(err.contains("'2' is not a binary digit"), "{err}");
        let err = infer_number_literal("0o79").unwrap_err();
        assert!(err.contains("'9' is not an octal digit"), "{err}");
        let err = infer_number_literal("0xZZ").unwrap_err();
        assert!(err.contains("'Z' is not a hex digit"), "{err}");
    }

    #[test]
    fn a_prefixed_literal_cannot_have_a_fraction() {
        let err = infer_number_literal("0x1.5").unwrap_err();
        assert!(
            err.contains("a hex literal cannot have a fraction"),
            "{err}"
        );
    }

    #[test]
    fn zero_with_a_type_that_starts_with_b_is_not_a_binary_literal() {
        assert_eq!(
            infer_number_literal("0bf16").unwrap(),
            ("0".to_string(), Some(ElementType::BF16))
        );
    }

    #[test]
    fn a_prefixed_literal_cannot_have_a_float_suffix() {
        let err = infer_number_literal("0b1f32").unwrap_err();
        assert!(
            err.contains("a binary literal cannot have a float suffix"),
            "{err}"
        );
        let err = infer_number_literal("0o7bf16").unwrap_err();
        assert!(
            err.contains("an octal literal cannot have a float suffix"),
            "{err}"
        );
    }

    #[test]
    fn an_underscore_cannot_follow_the_point() {
        let err = infer_number_literal("1._5").unwrap_err();
        assert!(err.contains("a digit must follow the '.'"), "{err}");
        // An underscore before the point, or after a digit of the fraction, is a separator.
        assert_eq!(
            infer_number_literal("1_.5_0").unwrap(),
            ("1.50".to_string(), None)
        );
    }

    #[test]
    fn an_e_in_a_hex_literal_is_a_digit_and_not_an_exponent() {
        assert_eq!(
            infer_number_literal("0x1E").unwrap(),
            ("30".to_string(), None)
        );
        // In decimal, `_` can separate the digits of an exponent too.
        assert_eq!(
            infer_number_literal("1_0e1_0f64").unwrap(),
            ("10e10".to_string(), Some(ElementType::F64))
        );
    }

    #[test]
    fn the_written_number_keeps_the_spelling_and_drops_the_suffix() {
        assert_eq!(written_number("0x1FFu8"), "0x1FF");
        assert_eq!(written_number("42_u8"), "42");
        assert_eq!(written_number("0xFFFF_FFFF"), "0xFFFF_FFFF");
        assert_eq!(written_number("1_000.5f64"), "1_000.5");
        assert_eq!(written_number("1e-15f64"), "1e-15");
        assert_eq!(written_number("0bf16"), "0");
        assert_eq!(written_number("0b1010_1010u8"), "0b1010_1010");
    }

    #[test]
    fn a_hex_literal_wider_than_256_bits_is_an_error() {
        let err = infer_number_literal(&format!("0x1{}", "0".repeat(64))).unwrap_err();
        assert!(err.contains("256 bits"), "{err}");
        // The largest value that does fit, and the first value past 128 bits.
        assert_eq!(
            infer_number_literal(&format!("0x{}u256", "f".repeat(64))).unwrap(),
            (
                "115792089237316195423570985008687907853269984665640564039457584007913129639935"
                    .to_string(),
                Some(ElementType::U256)
            )
        );
        assert_eq!(
            infer_number_literal("0x1_0000_0000_0000_0000_0000_0000_0000_0000").unwrap(),
            ("340282366920938463463374607431768211456".to_string(), None)
        );
    }

    // ---- Binary operator precedence tests ----

    #[test]
    fn test_parse_binary_add_mul_precedence() {
        // "a + b * c" should parse as Add(a, Mul(b, c)) due to * having higher precedence
        let expr = parse_expr("a + b * c");
        if let Expr::BinaryOp(BinaryOpExpr { lhs, op, rhs, .. }) = expr {
            assert_eq!(op, BinaryOp::Add);
            assert!(matches!(&*lhs, Expr::Identifier(_)));
            if let Expr::BinaryOp(BinaryOpExpr { op: inner_op, .. }) = &*rhs {
                assert_eq!(*inner_op, BinaryOp::Mul);
            } else {
                panic!("Expected Mul on RHS, got {:?}", rhs);
            }
        } else {
            panic!("Expected BinaryOp, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_logical_and_or_precedence() {
        // "a && b || c" → Or(And(a, b), c) because && binds tighter than ||
        let expr = parse_expr("a && b || c");
        if let Expr::LogicalOp(LogicalOpExpr { op, lhs, .. }) = expr {
            assert_eq!(op, LogicalOp::Or);
            if let Expr::LogicalOp(LogicalOpExpr { op: inner_op, .. }) = &*lhs {
                assert_eq!(*inner_op, LogicalOp::And);
            } else {
                panic!("Expected And on LHS, got {:?}", lhs);
            }
        } else {
            panic!("Expected LogicalOp, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_relational_less_equal() {
        let expr = parse_expr("a <= b");
        if let Expr::RelationalOp(RelationalOpExpr { op, .. }) = expr {
            assert_eq!(op, RelationalOp::Le);
        } else {
            panic!("Expected RelationalOp, got {:?}", expr);
        }
    }

    // ---- Unary operator tests ----

    #[test]
    fn test_parse_unary_negation() {
        let expr = parse_expr("-x");
        if let Expr::UnaryOp(UnaryOpExpr {
            op, expr: inner, ..
        }) = expr
        {
            assert_eq!(op, UnaryOp::Neg);
            assert!(matches!(&*inner, Expr::Identifier(_)));
        } else {
            panic!("Expected UnaryOp(Neg), got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_unary_not() {
        let expr = parse_expr("!flag");
        if let Expr::UnaryOp(UnaryOpExpr {
            op, expr: inner, ..
        }) = expr
        {
            assert_eq!(op, UnaryOp::Not);
            if let Expr::Identifier(IdentifierExpr { name, .. }) = &*inner {
                assert_eq!(name.as_ref(), "flag");
            } else {
                panic!("Expected Identifier, got {:?}", inner);
            }
        } else {
            panic!("Expected UnaryOp(Not), got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_borrow_immutable() {
        let expr = parse_expr("&x");
        if let Expr::Borrow(BorrowExpr { is_mut, .. }) = expr {
            assert!(!is_mut);
        } else {
            panic!("Expected Borrow, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_borrow_mutable() {
        let expr = parse_expr("&mut x");
        if let Expr::Borrow(BorrowExpr { is_mut, .. }) = expr {
            assert!(is_mut);
        } else {
            panic!("Expected Borrow, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_dereference() {
        let expr = parse_expr("*ptr");
        if let Expr::Dereference(DereferenceExpr { expr: inner, .. }) = expr {
            if let Expr::Identifier(IdentifierExpr { name, .. }) = &*inner {
                assert_eq!(name.as_ref(), "ptr");
            } else {
                panic!("Expected Identifier, got {:?}", inner);
            }
        } else {
            panic!("Expected Dereference, got {:?}", expr);
        }
    }

    // ---- Expression kind tests ----

    #[test]
    fn test_parse_function_call() {
        let expr = parse_expr("foo(a, b, c)");
        if let Expr::FunctionCall(FunctionCallExpr { name, args, .. }) = expr {
            assert_eq!(name.as_ref(), "foo");
            assert_eq!(args.len(), 3);
        } else {
            panic!("Expected FunctionCall, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_function_call_no_args() {
        let expr = parse_expr("bar()");
        if let Expr::FunctionCall(FunctionCallExpr { name, args, .. }) = expr {
            assert_eq!(name.as_ref(), "bar");
            assert_eq!(args.len(), 0);
        } else {
            panic!("Expected FunctionCall, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_struct_init() {
        let input = "Point { x: 1, y: 2 }";
        let expr = parse_expr(input);
        if let Expr::StructInit(StructInitExpr { name, fields, .. }) = expr {
            assert_eq!(name.as_ref(), "Point");
            assert_eq!(fields.len(), 2);
            assert_eq!(fields[0].0.as_ref(), "x");
            assert_eq!(fields[1].0.as_ref(), "y");
        } else {
            panic!("Expected StructInit, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_array_literal() {
        let expr = parse_expr("[1, 2, 3]");
        if let Expr::Array(ArrayExpr { elements, .. }) = expr {
            assert_eq!(elements.len(), 3);
        } else {
            panic!("Expected Array, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_range() {
        let expr = parse_expr("0..10");
        if let Expr::Range(RangeExpr { start, end, .. }) = expr {
            if let Expr::Number(NumberExpr { value, .. }) = &*start {
                assert_eq!(value.as_ref(), "0");
            } else {
                panic!("Expected Number start");
            }
            if let Expr::Number(NumberExpr { value, .. }) = &*end {
                assert_eq!(value.as_ref(), "10");
            } else {
                panic!("Expected Number end");
            }
        } else {
            panic!("Expected Range, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_member_access_chain() {
        let expr = parse_expr("a.b.c");
        // Should be MemberAccess(MemberAccess(a, b), c)
        if let Expr::MemberAccess(MemberAccessExpr { base, member, .. }) = expr {
            assert_eq!(member.as_ref(), "c");
            if let Expr::MemberAccess(MemberAccessExpr {
                base: inner_base,
                member: inner_member,
                ..
            }) = &*base
            {
                assert_eq!(inner_member.as_ref(), "b");
                if let Expr::Identifier(IdentifierExpr { name, .. }) = &**inner_base {
                    assert_eq!(name.as_ref(), "a");
                } else {
                    panic!("Expected Identifier at root");
                }
            } else {
                panic!("Expected inner MemberAccess, got {:?}", base);
            }
        } else {
            panic!("Expected MemberAccess, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_matmul_operator() {
        let expr = parse_expr("a @ b");
        if let Expr::BinaryOp(BinaryOpExpr { op, .. }) = expr {
            assert_eq!(op, BinaryOp::MatMul);
        } else {
            panic!("Expected BinaryOp(MatMul), got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_index_access() {
        let expr = parse_expr("arr[0]");
        if let Expr::IndexAccess(IndexAccessExpr { base, index, .. }) = expr {
            if let Expr::Identifier(IdentifierExpr { name, .. }) = &*base {
                assert_eq!(name.as_ref(), "arr");
            } else {
                panic!("Expected Identifier base");
            }
            if let Expr::Number(NumberExpr { value, .. }) = &*index {
                assert_eq!(value.as_ref(), "0");
            } else {
                panic!("Expected Number index");
            }
        } else {
            panic!("Expected IndexAccess, got {:?}", expr);
        }
    }

    // ---- If expression tests ----

    #[test]
    fn test_parse_if_basic() {
        let expr = parse_expr("if x { 1; }");
        if let Expr::If(IfExpr {
            is_comptime,
            cond,
            then_block,
            else_block,
            ..
        }) = expr
        {
            assert!(!is_comptime);
            assert!(matches!(&*cond, Expr::Identifier(_)));
            assert_eq!(then_block.len(), 1);
            assert!(else_block.is_none());
        } else {
            panic!("Expected If, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_if_comptime() {
        let expr = parse_expr("if comptime x { 1; }");
        if let Expr::If(IfExpr { is_comptime, .. }) = expr {
            assert!(is_comptime);
        } else {
            panic!("Expected If(comptime), got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_if_else() {
        let expr = parse_expr("if x { 1; } else { 2; }");
        if let Expr::If(IfExpr {
            then_block,
            else_block,
            ..
        }) = expr
        {
            assert_eq!(then_block.len(), 1);
            assert!(else_block.is_some());
            assert_eq!(else_block.unwrap().len(), 1);
        } else {
            panic!("Expected If with else, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_if_else_if_chain() {
        let expr = parse_expr("if a { 1; } else if b { 2; } else { 3; }");
        if let Expr::If(IfExpr { else_block, .. }) = expr {
            // else if → else_block = Some([ExprStmt(If(...))])
            let else_b = else_block.expect("Expected else block");
            assert_eq!(else_b.len(), 1);
            if let Statement::ExprStmt(ExprStmtStmt { expr: inner, .. }) = &else_b[0] {
                assert!(matches!(inner, Expr::If(_)));
            } else {
                panic!("Expected inner If in else-if chain");
            }
        } else {
            panic!("Expected If, got {:?}", expr);
        }
    }

    // ---- Match expression tests ----

    #[test]
    fn test_parse_match_with_wildcard() {
        let expr = parse_expr("match x { _ => { 0; } }");
        if let Expr::Match(MatchExpr {
            expr: scrutinee,
            arms,
            ..
        }) = expr
        {
            assert!(matches!(&*scrutinee, Expr::Identifier(_)));
            assert_eq!(arms.len(), 1);
            assert_eq!(arms[0].pattern, Pattern::Wildcard);
        } else {
            panic!("Expected Match, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_match_with_literal_and_identifier() {
        let expr = parse_expr("match x { 1 => { a; } y => { b; } }");
        if let Expr::Match(MatchExpr { arms, .. }) = expr {
            assert_eq!(arms.len(), 2);
            assert!(matches!(
                &arms[0].pattern,
                Pattern::Literal(lit) if matches!(**lit, Expr::Number(_))
            ));
            assert!(matches!(&arms[1].pattern, Pattern::Identifier(_, _)));
        } else {
            panic!("Expected Match, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_match_with_bool_and_negative_literals() {
        let expr = parse_expr("match x { true => { a; } false => { b; } -1 => { c; } }");
        let Expr::Match(MatchExpr { arms, .. }) = expr else {
            panic!("Expected Match, got {:?}", expr);
        };
        let literal = |i: usize| match &arms[i].pattern {
            Pattern::Literal(lit) => match &**lit {
                Expr::Identifier(id) => id.name.to_string(),
                Expr::Number(n) => n.value.to_string(),
                other => panic!("Expected true, false or a number, got {:?}", other),
            },
            other => panic!("Expected a literal pattern, got {:?}", other),
        };
        assert_eq!(
            (literal(0), literal(1), literal(2)),
            ("true".into(), "false".into(), "-1".into())
        );
    }

    #[test]
    fn test_parse_match_enum_variant_pattern() {
        let expr = parse_expr("match x { Option::None => { 0; } Option::Some(v) => { v; } }");
        if let Expr::Match(MatchExpr { arms, .. }) = expr {
            assert_eq!(arms.len(), 2);
            if let Pattern::EnumVariant {
                enum_name,
                type_args,
                variant_name,
                payload,
            } = &arms[0].pattern
            {
                assert_eq!(enum_name.as_ref(), "Option");
                assert!(type_args.is_none());
                assert_eq!(variant_name.as_ref(), "None");
                assert!(payload.is_none());
            } else {
                panic!("Expected EnumVariant pattern for first arm");
            }
            if let Pattern::EnumVariant {
                variant_name,
                payload,
                ..
            } = &arms[1].pattern
            {
                assert_eq!(variant_name.as_ref(), "Some");
                assert!(payload.is_some());
                assert_eq!(payload.as_ref().unwrap().len(), 1);
            } else {
                panic!("Expected EnumVariant pattern for second arm");
            }
        } else {
            panic!("Expected Match, got {:?}", expr);
        }
    }

    // ---- Unsafe block expression tests ----

    #[test]
    fn test_parse_unsafe_block_with_stmts() {
        let expr = parse_expr("unsafe { call(); }");
        if let Expr::UnsafeBlock(UnsafeBlockExpr { stmts, ret, .. }) = expr {
            assert_eq!(stmts.len(), 1);
            assert!(ret.is_none());
        } else {
            panic!("Expected UnsafeBlock, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_unsafe_block_tail_expr() {
        let expr = parse_expr("unsafe { x }");
        if let Expr::UnsafeBlock(UnsafeBlockExpr { stmts, ret, .. }) = expr {
            assert!(stmts.is_empty());
            assert!(ret.is_some());
            assert!(matches!(&*ret.unwrap(), Expr::Identifier(_)));
        } else {
            panic!("Expected UnsafeBlock with tail, got {:?}", expr);
        }
    }

    // ---- Comptime block expression tests ----

    #[test]
    fn test_parse_comptime_block_tail_expr() {
        let expr = parse_expr("comptime { 42 }");
        if let Expr::ComptimeBlock(ComptimeBlockExpr { stmts, ret, .. }) = expr {
            assert!(stmts.is_empty());
            assert!(ret.is_some());
            if let Expr::Number(NumberExpr { value, .. }) = &*ret.unwrap() {
                assert_eq!(value.as_ref(), "42");
            } else {
                panic!("Expected Number in comptime ret");
            }
        } else {
            panic!("Expected ComptimeBlock, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_comptime_block_with_stmts() {
        let expr = parse_expr("comptime { let x : i32 = 1; x }");
        if let Expr::ComptimeBlock(ComptimeBlockExpr { stmts, ret, .. }) = expr {
            assert_eq!(stmts.len(), 1);
            assert!(ret.is_some());
        } else {
            panic!("Expected ComptimeBlock, got {:?}", expr);
        }
    }

    // ---- Grad expression tests ----

    #[test]
    fn test_parse_grad() {
        let expr = parse_expr("grad(f, x, y)");
        if let Expr::Grad(GradExpr {
            target_fn, args, ..
        }) = expr
        {
            assert_eq!(target_fn.as_ref(), "f");
            assert_eq!(args.len(), 2);
        } else {
            panic!("Expected Grad, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_grad_no_args() {
        let expr = parse_expr("grad(f)");
        if let Expr::Grad(GradExpr {
            target_fn, args, ..
        }) = expr
        {
            assert_eq!(target_fn.as_ref(), "f");
            assert!(args.is_empty());
        } else {
            panic!("Expected Grad with no args, got {:?}", expr);
        }
    }

    // ---- Vjp expression tests ----

    #[test]
    fn test_parse_vjp() {
        let expr = parse_expr("vjp(f, x, y, ct)");
        if let Expr::Vjp(VjpExpr {
            target_fn,
            args,
            cotangent,
            ..
        }) = expr
        {
            assert_eq!(target_fn.as_ref(), "f");
            // Last arg split off as cotangent
            assert_eq!(args.len(), 2);
            assert!(matches!(&*cotangent, Expr::Identifier(_)));
        } else {
            panic!("Expected Vjp, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_vjp_single_arg_is_cotangent() {
        // vjp(f, ct) — ct is the cotangent, args should be empty
        let expr = parse_expr("vjp(f, ct)");
        if let Expr::Vjp(VjpExpr {
            target_fn,
            args,
            cotangent,
            ..
        }) = expr
        {
            assert_eq!(target_fn.as_ref(), "f");
            assert!(args.is_empty());
            if let Expr::Identifier(IdentifierExpr { name, .. }) = &*cotangent {
                assert_eq!(name.as_ref(), "ct");
            } else {
                panic!("Expected Identifier cotangent");
            }
        } else {
            panic!("Expected Vjp, got {:?}", expr);
        }
    }

    // ---- Jvp expression tests ----

    #[test]
    fn test_parse_jvp() {
        let expr = parse_expr("jvp(f, x, tn)");
        if let Expr::Jvp(JvpExpr {
            target_fn,
            args,
            tangent,
            ..
        }) = expr
        {
            assert_eq!(target_fn.as_ref(), "f");
            assert_eq!(args.len(), 1);
            if let Expr::Identifier(IdentifierExpr { name, .. }) = &*tangent {
                assert_eq!(name.as_ref(), "tn");
            } else {
                panic!("Expected Identifier tangent");
            }
        } else {
            panic!("Expected Jvp, got {:?}", expr);
        }
    }

    // ---- Closure expression tests ----

    #[test]
    fn test_parse_closure_typed_params() {
        let expr = parse_expr("|x: i32, y: f32| x");
        if let Expr::Closure(ClosureExpr { params, body, .. }) = expr {
            assert_eq!(params.len(), 2);
            assert_eq!(params[0].0.as_ref(), "x");
            assert_eq!(params[1].0.as_ref(), "y");
            assert!(matches!(&*body, Expr::Identifier(_)));
        } else {
            panic!("Expected Closure, got {:?}", expr);
        }
    }

    #[test]
    fn a_closure_has_a_block_body_and_a_written_type() {
        let expr = parse_expr("|x : i32| -> i32 { let y = x; y }");
        let Expr::Closure(ClosureExpr { body, ret_ty, .. }) = expr else {
            panic!("expected a closure, got {expr:?}");
        };
        assert_eq!(ret_ty, Some(Type::Scalar(ElementType::I32)));
        let Expr::UnsafeBlock(block) = &*body else {
            panic!("expected a block body, got {body:?}");
        };
        assert!(
            block.closure_body,
            "the body is not marked as the body of a closure"
        );
        assert_eq!(block.stmts.len(), 1);
        assert!(block.ret.is_some(), "the block has no last value");
    }

    #[test]
    fn a_closure_with_a_written_type_needs_a_block() {
        let input = "|x : i32| -> i32 x";
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let error = parser
            .parse_expr()
            .expect_err("a body that is not a block parsed");
        assert!(
            format!("{error:?}").contains("needs a block body"),
            "another error: {error:?}"
        );
    }

    #[test]
    fn test_parse_closure_zero_arg() {
        let expr = parse_expr("|| 42");
        if let Expr::Closure(ClosureExpr { params, body, .. }) = expr {
            assert!(params.is_empty());
            assert!(matches!(&*body, Expr::Number(_)));
        } else {
            panic!("Expected Closure(zero-arg), got {:?}", expr);
        }
    }

    // ---- AsCast expression tests ----

    #[test]
    fn test_parse_as_cast() {
        let expr = parse_expr("x as f64");
        if let Expr::AsCast(AsCastExpr {
            expr: inner,
            target_ty,
            ..
        }) = expr
        {
            assert!(matches!(&*inner, Expr::Identifier(_)));
            assert_eq!(target_ty.to_string(), "f64");
        } else {
            panic!("Expected AsCast, got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_as_cast_chained() {
        // x as i32 as f64 → AsCast(AsCast(x, i32), f64)
        let expr = parse_expr("x as i32 as f64");
        if let Expr::AsCast(AsCastExpr {
            expr: inner,
            target_ty,
            ..
        }) = expr
        {
            assert_eq!(target_ty.to_string(), "f64");
            assert!(matches!(&*inner, Expr::AsCast(_)));
        } else {
            panic!("Expected chained AsCast, got {:?}", expr);
        }
    }

    // ---- IndirectCall expression tests ----

    #[test]
    fn test_parse_indirect_call() {
        // A parenthesized expression followed by (args) produces an IndirectCall
        let expr = parse_expr("(get_fn())(a, b)");
        if let Expr::IndirectCall(IndirectCallExpr { callee, args, .. }) = expr {
            assert_eq!(args.len(), 2);
            assert!(matches!(&*callee, Expr::FunctionCall(_)));
        } else {
            panic!("Expected IndirectCall, got {:?}", expr);
        }
    }

    // ---- SizeOf expression tests ----

    #[test]
    fn test_parse_sizeof() {
        let expr = parse_expr("sizeof<i32>()");
        if let Expr::SizeOf(SizeOfExpr { target_ty, .. }) = expr {
            assert_eq!(target_ty.to_string(), "i32");
        } else {
            panic!("Expected SizeOf, got {:?}", expr);
        }
    }

    // ---- StringLiteral expression tests ----

    #[test]
    fn test_parse_string_literal() {
        let expr = parse_expr("\"hello world\"");
        if let Expr::StringLiteral(StringLiteralExpr { value, .. }) = expr {
            assert_eq!(value.as_ref(), "hello world");
        } else {
            panic!("Expected StringLiteral, got {:?}", expr);
        }
    }

    // ---- Dereference chain test ----

    #[test]
    fn test_parse_dereference_chain() {
        // **ptr → Dereference(Dereference(ptr))
        let expr = parse_expr("**ptr");
        if let Expr::Dereference(DereferenceExpr { expr: inner, .. }) = expr {
            if let Expr::Dereference(DereferenceExpr {
                expr: innermost, ..
            }) = &*inner
            {
                assert!(matches!(&**innermost, Expr::Identifier(_)));
            } else {
                panic!("Expected inner Dereference, got {:?}", inner);
            }
        } else {
            panic!("Expected Dereference, got {:?}", expr);
        }
    }

    // ---- Complex expression composition tests ----

    #[test]
    fn test_parse_borrow_then_deref() {
        // *&x → Dereference(Borrow(x))
        let expr = parse_expr("*&x");
        if let Expr::Dereference(DereferenceExpr { expr: inner, .. }) = expr {
            assert!(matches!(&*inner, Expr::Borrow(_)));
        } else {
            panic!("Expected Dereference(Borrow), got {:?}", expr);
        }
    }

    #[test]
    fn test_parse_negation_of_function_call() {
        // -foo(x) → UnaryOp(Neg, FunctionCall)
        let expr = parse_expr("-foo(x)");
        if let Expr::UnaryOp(UnaryOpExpr {
            op, expr: inner, ..
        }) = expr
        {
            assert_eq!(op, UnaryOp::Neg);
            assert!(matches!(&*inner, Expr::FunctionCall(_)));
        } else {
            panic!("Expected UnaryOp(Neg, FunctionCall), got {:?}", expr);
        }
    }

    #[test]
    fn test_deref_binds_tighter_than_as() {
        // *p as i32 must parse as (*p) as i32, matching Rust.
        let expr = parse_expr("*p as i32");
        match expr {
            Expr::AsCast(AsCastExpr { expr: inner, .. }) => {
                assert!(
                    matches!(&*inner, Expr::Dereference(_)),
                    "expected (*p) as i32, got cast of {:?}",
                    inner
                );
            }
            other => panic!("expected AsCast, got {:?}", other),
        }
    }

    #[test]
    fn test_unary_neg_binds_tighter_than_as() {
        // -x as i64 must parse as (-x) as i64.
        let expr = parse_expr("-x as i64");
        match expr {
            Expr::AsCast(AsCastExpr { expr: inner, .. }) => {
                assert!(
                    matches!(&*inner, Expr::UnaryOp(u) if u.op == UnaryOp::Neg),
                    "expected (-x) as i64, got cast of {:?}",
                    inner
                );
            }
            other => panic!("expected AsCast, got {:?}", other),
        }
    }

    #[test]
    fn test_deref_cast_chain() {
        // *p as i64 as f64 → AsCast(AsCast(Dereference(p), i64), f64)
        let expr = parse_expr("*p as i64 as f64");
        match expr {
            Expr::AsCast(AsCastExpr {
                expr: mid,
                target_ty: outer_ty,
                ..
            }) => {
                assert!(matches!(
                    outer_ty,
                    Type::Scalar(crate::syntax::ElementType::F64)
                ));
                match *mid {
                    Expr::AsCast(AsCastExpr {
                        expr: inner,
                        target_ty: inner_ty,
                        ..
                    }) => {
                        assert!(matches!(
                            inner_ty,
                            Type::Scalar(crate::syntax::ElementType::I64)
                        ));
                        match *inner {
                            Expr::Dereference(DereferenceExpr { expr: target, .. }) => {
                                match *target {
                                    Expr::Identifier(IdentifierExpr { name, .. }) => {
                                        assert_eq!(name.as_ref(), "p");
                                    }
                                    other => panic!("expected Identifier(p), got {:?}", other),
                                }
                            }
                            other => panic!("expected Dereference, got {:?}", other),
                        }
                    }
                    other => panic!("expected inner AsCast, got {:?}", other),
                }
            }
            other => panic!("expected outer AsCast, got {:?}", other),
        }
    }

    #[test]
    fn test_indexed_operand_cast_precedence() {
        // -values[0] as i64 must parse as (-values[0]) as i64
        let expr = parse_expr("-values[0] as i64");
        match expr {
            Expr::AsCast(AsCastExpr { expr: inner, .. }) => match *inner {
                Expr::UnaryOp(UnaryOpExpr {
                    op: UnaryOp::Neg,
                    expr: neg_inner,
                    ..
                }) => match *neg_inner {
                    Expr::IndexAccess(IndexAccessExpr { base, index, .. }) => {
                        assert!(
                            matches!(*base, Expr::Identifier(ref id) if id.name.as_ref() == "values")
                        );
                        assert!(
                            matches!(*index, Expr::Number(ref num) if num.value.as_ref() == "0")
                        );
                    }
                    other => panic!("expected IndexAccess, got {:?}", other),
                },
                other => panic!("expected UnaryOp(Neg), got {:?}", other),
            },
            other => panic!("expected AsCast, got {:?}", other),
        }
    }

    #[test]
    fn test_unsafe_block_cast() {
        // unsafe { 7i32 } as i64 must parse as (unsafe { 7i32 }) as i64
        let expr = parse_expr("unsafe { 7i32 } as i64");
        match expr {
            Expr::AsCast(AsCastExpr {
                expr: inner,
                target_ty,
                ..
            }) => {
                assert!(matches!(
                    target_ty,
                    Type::Scalar(crate::syntax::ElementType::I64)
                ));
                match *inner {
                    Expr::UnsafeBlock(ref block) => {
                        assert!(block.stmts.is_empty());
                        match &block.ret {
                            Some(ret_expr) => {
                                assert!(
                                    matches!(**ret_expr, Expr::Number(ref num) if num.value.as_ref() == "7" && num.ty == Some(crate::syntax::ElementType::I32))
                                );
                            }
                            None => panic!("expected return expression in UnsafeBlock"),
                        }
                    }
                    other => panic!("expected UnsafeBlock, got {:?}", other),
                }
            }
            other => panic!("expected AsCast, got {:?}", other),
        }
    }

    #[test]
    fn test_unary_not_binds_tighter_than_as() {
        // !b as i32 must parse as (!b) as i32
        let expr = parse_expr("!b as i32");
        match expr {
            Expr::AsCast(AsCastExpr { expr: inner, .. }) => match *inner {
                Expr::UnaryOp(UnaryOpExpr {
                    op: UnaryOp::Not,
                    expr: not_inner,
                    ..
                }) => {
                    assert!(
                        matches!(*not_inner, Expr::Identifier(ref id) if id.name.as_ref() == "b")
                    );
                }
                other => panic!("expected UnaryOp(Not), got {:?}", other),
            },
            other => panic!("expected AsCast, got {:?}", other),
        }
    }

    #[test]
    fn test_unary_ref_binds_tighter_than_as() {
        // &x as *const i32 must parse as (&x) as *const i32
        let expr = parse_expr("&x as *const i32");
        match expr {
            Expr::AsCast(AsCastExpr {
                expr: inner,
                target_ty,
                ..
            }) => {
                assert!(matches!(target_ty, Type::Pointer(..)));
                match *inner {
                    Expr::Borrow(BorrowExpr {
                        expr: ref_inner,
                        is_mut,
                        ..
                    }) => {
                        assert!(!is_mut);
                        assert!(
                            matches!(*ref_inner, Expr::Identifier(ref id) if id.name.as_ref() == "x")
                        );
                    }
                    other => panic!("expected Borrow, got {:?}", other),
                }
            }
            other => panic!("expected AsCast, got {:?}", other),
        }
    }

    #[test]
    fn test_try_binds_tighter_than_as() {
        // x? as i64 must parse as (x?) as i64
        let expr = parse_expr("x? as i64");
        match expr {
            Expr::AsCast(AsCastExpr { expr: inner, .. }) => match *inner {
                Expr::UnaryOp(UnaryOpExpr {
                    op: UnaryOp::Try,
                    expr: try_inner,
                    ..
                }) => {
                    assert!(
                        matches!(*try_inner, Expr::Identifier(ref id) if id.name.as_ref() == "x")
                    );
                }
                other => panic!("expected UnaryOp(Try), got {:?}", other),
            },
            other => panic!("expected AsCast, got {:?}", other),
        }
    }

    #[test]
    fn test_cast_followed_by_postfix_refused() {
        // Rust refuses ?, ., [, and ( directly after a cast, asking for parentheses.
        let err_try = parse_expr_err("x as i64?");
        assert!(err_try.contains(
            "a cast cannot have `?` directly after it. Put the cast in parentheses, as in `(x as T)?`"
        ));

        let err_dot = parse_expr_err("x as f64.sqrt()");
        assert!(err_dot.contains(
            "a cast cannot have `.` directly after it. Put the cast in parentheses, as in `(x as T).f`"
        ));

        let err_index = parse_expr_err("x as i64[0]");
        assert!(err_index.contains(
            "a cast cannot have `[` directly after it. Put the cast in parentheses, as in `(x as T)[i]`"
        ));

        let err_call = parse_expr_err("x as i64(0)");
        assert!(err_call.contains(
            "a cast cannot have `(` directly after it. Put the cast in parentheses, as in `(x as T)(arg)`"
        ));

        // With parentheses around the cast, each is accepted:
        let expr = parse_expr("(x as i64)?");
        assert!(matches!(
            expr,
            Expr::UnaryOp(UnaryOpExpr {
                op: UnaryOp::Try,
                ..
            })
        ));

        let expr = parse_expr("(x as f64).sqrt()");
        assert!(matches!(expr, Expr::MethodCall(_)));

        let expr = parse_expr("(x as i64)[0]");
        assert!(matches!(expr, Expr::IndexAccess(_)));
    }

    #[test]
    fn test_if_else_if_chain_trailing_try() {
        // if a { Ok(1) } else if b { Ok(2) } else { Err(3) }?
        // must parse with Try wrapping the entire outer If expression,
        // and the inner else-if must not be wrapped in Try.
        let expr = parse_expr("if a { Ok(1) } else if b { Ok(2) } else { Err(3) }?");
        match expr {
            Expr::UnaryOp(UnaryOpExpr {
                op: UnaryOp::Try,
                expr: inner,
                ..
            }) => match *inner {
                Expr::If(IfExpr { else_block, .. }) => {
                    let stmts = else_block.expect("expected else block");
                    match &stmts[0] {
                        Statement::ExprStmt(ExprStmtStmt { expr: inner_if, .. }) => {
                            assert!(matches!(inner_if, Expr::If(_)));
                        }
                        other => panic!("expected inner If expression statement, got {:?}", other),
                    }
                }
                other => panic!("expected outer If, got {:?}", other),
            },
            other => panic!("expected Try, got {:?}", other),
        }
    }

    #[test]
    fn test_match_block_cast() {
        // match x { _ => { 0; } } as i64 must parse as (match ...) as i64
        let expr = parse_expr("match x { _ => { 0; } } as i64");
        match expr {
            Expr::AsCast(AsCastExpr {
                expr: inner,
                target_ty,
                ..
            }) => {
                assert!(matches!(
                    target_ty,
                    Type::Scalar(crate::syntax::ElementType::I64)
                ));
                assert!(matches!(*inner, Expr::Match(_)));
            }
            other => panic!("expected AsCast, got {:?}", other),
        }
    }

    #[test]
    fn test_unary_neg_unsafe_block_try() {
        // -unsafe { r }? must parse as -(unsafe { r }?)
        let expr = parse_expr("-unsafe { r }?");
        match expr {
            Expr::UnaryOp(UnaryOpExpr {
                op: UnaryOp::Neg,
                expr: inner,
                ..
            }) => match *inner {
                Expr::UnaryOp(UnaryOpExpr {
                    op: UnaryOp::Try,
                    expr: try_inner,
                    ..
                }) => {
                    assert!(matches!(*try_inner, Expr::UnsafeBlock(_)));
                }
                other => panic!("expected Try wrapping UnsafeBlock, got {:?}", other),
            },
            other => panic!("expected Neg wrapping Try, got {:?}", other),
        }
    }

    #[test]
    fn test_unary_ref_match_try() {
        // &match x { _ => { r; } }? must parse as &(match x { _ => { r; } }?)
        let expr = parse_expr("&match x { _ => { r; } }?");
        match expr {
            Expr::Borrow(BorrowExpr { expr: inner, .. }) => match *inner {
                Expr::UnaryOp(UnaryOpExpr {
                    op: UnaryOp::Try,
                    expr: try_inner,
                    ..
                }) => {
                    assert!(matches!(*try_inner, Expr::Match(_)));
                }
                other => panic!("expected Try wrapping Match, got {:?}", other),
            },
            other => panic!("expected Borrow wrapping Try, got {:?}", other),
        }
    }

    #[test]
    fn test_unsafe_block_cast_full_function() {
        let input = r#"
            fn value() -> i64 {
                unsafe { 7i32 } as i64
            }
        "#;
        let program = parse_program(input);

        let func = program.functions.first().expect("No function parsed");
        assert_eq!(func.name.to_string(), "value");

        let last_stmt = func.body.last().expect("Function body is empty");

        // The parser turns the final expression into a Return statement
        match last_stmt {
            Statement::Return(ret) => {
                if let Some(expr) = &ret.expr {
                    match &expr {
                        Expr::AsCast(cast) => {
                            assert!(
                                matches!(&*cast.expr, Expr::UnsafeBlock(_)),
                                "Expected cast of UnsafeBlock, got cast of {:?}",
                                cast.expr
                            );
                        }
                        other => panic!("Expected AsCast, got {:?}", other),
                    }
                } else {
                    panic!("Expected a return expression");
                }
            }
            other => panic!("Expected final statement to be a Return, got {:?}", other),
        }
    }

    #[test]
    fn test_unsafe_block_statement_boundary() {
        let input = r#"
            fn update(x: &mut i32) -> i32 {
                unsafe {
                    let value = 7i32;
                }
                *x = 1;
            }
        "#;
        let program = parse_program(input);

        let func = program.functions.first().expect("No function parsed");
        assert_eq!(func.name.to_string(), "update");

        assert_eq!(
            func.body.len(),
            2,
            "Expected exactly 2 statements, got {:?}",
            func.body
        );

        match &func.body[0] {
            Statement::ExprStmt(stmt) => {
                assert!(
                    matches!(&stmt.expr, Expr::UnsafeBlock(_)),
                    "Expected first statement to be UnsafeBlock, got {:?}",
                    stmt.expr
                );
            }
            other => panic!("Expected ExprStmt for first statement, got {:?}", other),
        }

        match &func.body[1] {
            Statement::Assign(assign) => {
                assert!(
                    matches!(&assign.lhs, Expr::Dereference(_)),
                    "Expected LHS of second statement to be Dereference, got {:?}",
                    assign.lhs
                );
            }
            other => panic!(
                "Expected Assign statement for second statement, got {:?}",
                other
            ),
        }
    }

    #[test]
    fn test_parse_spawn_with_max_registers() {
        let input = r#"
            fn main() -> i32 {
                spawn on(Topology::GPU, max_registers: 96) {
                    let x = 1;
                }
                return 0;
            }
        "#;
        let program = parse_program(input);
        let func = &program.functions[0];

        match &func.body[0] {
            Statement::ExprStmt(stmt) => match &stmt.expr {
                Expr::SpawnOn(spawn) => {
                    assert_eq!(
                        spawn.max_registers,
                        Some(96),
                        "max_registers was not parsed correctly"
                    );
                }
                other => panic!("Expected SpawnOn, got {:?}", other),
            },
            other => panic!("Expected ExprStmt, got {:?}", other),
        }
    }
}
