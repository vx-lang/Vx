//===- tuple_match.rs - Vx Compiler -----------------------------------------===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//! A `match` on a tuple, rewritten by the parser into an `if`/`else if` chain over the tuple's
//! fields, the way `let (a, b) = e;` is rewritten into one `let` per field:
//!
//! ```text
//! match t {                      if t._0 == 0 {
//!   (0, y) => { A }                let y = t._1; A
//!   (x, _) => { B }      ==>     } else {
//! }                                let x = t._0; B
//!                                }
//! ```
//!
//! A literal in a pattern becomes a test, and a name becomes a `let` at the top of the arm. An enum
//! variant becomes a test too: a `match` through a reference to the element, so it moves nothing.
//! An arm is one `if` of all its tests, and the arms below it are its `else`. When the tests pass,
//! a `match` on each element binds the names in its payload. The last arm must match every value,
//! so it is the final `else` and the result is a value wherever the `match` was.

use super::*;
use crate::symbol::Symbol;

/// A `match` arm's pattern: a tuple of patterns, or any other pattern.
pub(crate) enum ArmPattern {
    Tuple(Vec<ArmPattern>),
    Plain(Box<Pattern>),
}

impl<'a> Parser<'a> {
    /// A `match` arm's pattern, which may be a tuple: `(0, y)`.
    pub(crate) fn parse_arm_pattern(&mut self) -> ParseResult<'a, ArmPattern> {
        if !self.match_token(&TokenType::LeftParen) {
            return Ok(ArmPattern::Plain(Box::new(self.parse_pattern()?)));
        }
        let mut elems = Vec::new();
        while !self.check(&TokenType::RightParen) {
            elems.push(self.parse_arm_pattern()?);
            if !self.match_token(&TokenType::Comma) {
                break;
            }
        }
        self.consume(&TokenType::RightParen, "Expected ')' after a tuple pattern")?;
        self.tuple_struct(elems.len())?;
        Ok(ArmPattern::Tuple(elems))
    }

    /// Rewrite `match scrutinee { arms }`, where some arm is a tuple pattern, into `if`s and `match`es.
    pub(crate) fn lower_tuple_match(
        &mut self,
        scrutinee: Expr,
        arms: Vec<(ArmPattern, Vec<Statement>, Token<'a>)>,
        at_statement: bool,
    ) -> ParseResult<'a, Expr> {
        // The matched value is read once per test, so it must be one that can be read again: a
        // variable, or a tuple literal of variables and constants. Anything else goes in a
        // temporary, which needs the `match` to be a whole statement.
        let value = if is_rereadable(&scrutinee) {
            scrutinee
        } else if at_statement {
            let temp = format!("$match{}", self.tuple_lets);
            self.tuple_lets += 1;
            self.prefix_stmts.push(Statement::LetDecl(LetDeclStmt {
                local: None,
                name: temp.clone().into(),
                is_mut: false,
                ty_ann: None,
                expr: scrutinee,
                span: Span::default(),
            }));
            identifier(&temp)
        } else {
            return Err(self.error_at(
                &arms[0].2,
                "a `match` on a tuple used as a value must match a variable; \
                 put the value in a `let` first",
            ));
        };

        let (arity, first_tuple) = arms
            .iter()
            .find_map(|(p, _, token)| match p {
                ArmPattern::Tuple(e) => Some((e.len(), token)),
                ArmPattern::Plain(_) => None,
            })
            .expect("a tuple match has a tuple pattern");
        let first_tuple = Span {
            line: first_tuple.line,
            column: first_tuple.column,
            length: first_tuple.length,
            expansion: self.expansion(),
        };
        // The number of elements is checked once, before the first test: by counting a tuple
        // literal here, or by `core::tuple`'s `has_N_elements`, which only that size of tuple fits.
        let size_check = match &value {
            Expr::StructInit(lit) => {
                if lit.fields.len() != arity {
                    return Err(self.error_at(
                        &arms[0].2,
                        &format!(
                            "the patterns have {arity} elements, but the tuple has {}",
                            lit.fields.len()
                        ),
                    ));
                }
                None
            }
            _ => Some(has_elements(arity, &value, first_tuple)),
        };
        let mut lowered = Vec::new();
        let last = arms.len() - 1;
        for (i, (pattern, body, token)) in arms.into_iter().enumerate() {
            let span = Span {
                line: token.line,
                column: token.column,
                length: token.length,
                expansion: self.expansion(),
            };
            if let ArmPattern::Tuple(e) = &pattern {
                if e.len() != arity {
                    return Err(self.error_at(
                        &token,
                        &format!(
                            "every tuple pattern in this `match` has {arity} elements; this one has {}",
                            e.len()
                        ),
                    ));
                }
            }
            let mut steps = Vec::new();
            let mut binds = Vec::new();
            self.arm_steps(&pattern, &value, span, &mut steps, &mut binds);
            if i < last && steps.is_empty() {
                return Err(self.error_at(
                    &token,
                    "this arm matches every value, so the arms after it can never run",
                ));
            }
            if i == last && !steps.is_empty() {
                return Err(self.error_at(
                    &token,
                    "a `match` on a tuple must end with an arm that matches every value, \
                     such as `_` or `(a, b)`",
                ));
            }
            binds.extend(body);
            lowered.push((steps, binds));
        }

        if lowered.len() == 1 {
            // One arm that matches everything: run it unconditionally, after the size check.
            let (_, body) = lowered.pop().expect("one arm");
            let cond = size_check.unwrap_or_else(|| identifier("true"));
            return Ok(Expr::If(IfExpr::new_value(cond, body.clone(), body)));
        }
        if let Some(check) = size_check {
            lowered[0].0.insert(0, Step::Test(check));
        }
        let mut tree = build(&lowered, 0);
        assert!(
            tree.len() == 1,
            "a match of two or more arms starts with a test"
        );
        let Some(Statement::ExprStmt(top)) = tree.pop() else {
            unreachable!("a test is an `if`")
        };
        Ok(top.expr)
    }

    /// The steps `pattern` takes on `value`, in order, and the `let`s that bind its names. An
    /// element of the tuple gets `span`, the place of the arm.
    fn arm_steps(
        &mut self,
        pattern: &ArmPattern,
        value: &Expr,
        span: Span,
        steps: &mut Vec<Step>,
        binds: &mut Vec<Statement>,
    ) {
        match pattern {
            ArmPattern::Tuple(elems) => {
                for (i, elem) in elems.iter().enumerate() {
                    self.arm_steps(elem, &element(value, i, span), span, steps, binds);
                }
            }
            ArmPattern::Plain(plain) => match plain.as_ref() {
                Pattern::Wildcard => {}
                Pattern::Literal(lit) => steps.push(Step::Equals {
                    value: value.clone(),
                    literal: lit.clone(),
                }),
                Pattern::Identifier(name, _) => binds.push(Statement::LetDecl(LetDeclStmt {
                    local: None,
                    name: name.clone(),
                    is_mut: false,
                    ty_ann: None,
                    expr: value.clone(),
                    span: Span::default(),
                })),
                // A name or `_` in the payload stays a part of the variant's pattern. Anything
                // else, a literal or another variant, is bound to a temporary and tested.
                Pattern::EnumVariant {
                    enum_name,
                    type_args,
                    variant_name: variant,
                    payload,
                } => {
                    let parts = payload.as_ref().map(|elems| {
                        elems
                            .iter()
                            .map(|p| match p {
                                Pattern::Wildcard => Part::Any,
                                Pattern::Identifier(name, _) => Part::Name(name.clone()),
                                _ => {
                                    let temp = format!("$payload{}", self.tuple_lets);
                                    self.tuple_lets += 1;
                                    let mut steps = Vec::new();
                                    self.arm_steps(
                                        &ArmPattern::Plain(Box::new(p.clone())),
                                        &identifier(&temp),
                                        span,
                                        &mut steps,
                                        binds,
                                    );
                                    Part::Tested {
                                        temp: temp.into(),
                                        steps,
                                    }
                                }
                            })
                            .collect()
                    });
                    let holder = (!matches!(value, Expr::Identifier(_))).then(|| {
                        let temp = format!("$element{}", self.tuple_lets);
                        self.tuple_lets += 1;
                        temp.into()
                    });
                    steps.push(Step::Variant {
                        value: value.clone(),
                        holder,
                        enum_name: enum_name.clone(),
                        type_args: type_args.clone(),
                        variant: variant.clone(),
                        parts,
                    });
                }
            },
        }
    }
}

/// One step of an arm's pattern. Every step must pass for the arm to run.
#[derive(Clone)]
enum Step {
    /// This `bool` is true.
    Test(Expr),
    /// `value` equals `literal`.
    Equals { value: Expr, literal: Box<Expr> },
    /// `value` is this enum variant, and each part of its payload matches. To bind the names in
    /// the payload, a `value` that is not a variable moves to the variable `holder` first. A
    /// `match` on a variable moves only the parts that its arm binds.
    Variant {
        value: Expr,
        holder: Option<Symbol>,
        enum_name: Symbol,
        type_args: Option<Vec<Type>>,
        variant: Symbol,
        parts: Option<Vec<Part>>,
    },
}

/// A part of the payload in a variant's pattern.
#[derive(Clone)]
enum Part {
    /// `_`.
    Any,
    /// A name that the arm binds to the part.
    Name(Symbol),
    /// A literal or another variant: `temp` holds the part, and `steps` test it.
    Tested { temp: Symbol, steps: Vec<Step> },
}

/// The statements for arms `i..`: `if <arm i's tests> { arm i } else { arms i + 1.. }`.
fn build(arms: &[(Vec<Step>, Vec<Statement>)], i: usize) -> Vec<Statement> {
    let (steps, body) = &arms[i];
    if i == arms.len() - 1 {
        return body.clone();
    }
    let tests = steps.iter().map(|s| test(s, false)).collect();
    vec![statement(Expr::If(IfExpr::new_value(
        all_of(tests),
        bind(steps, body.clone()),
        build(arms, i + 1),
    )))]
}

/// A `bool` that is true when `step` passes. A variant's test matches through a reference, so
/// it moves nothing, and the arms below can test the same value again. `value` is a reference
/// already when `behind_ref` is true: it is a part that such a test bound.
fn test(step: &Step, behind_ref: bool) -> Expr {
    match step {
        Step::Test(t) => t.clone(),
        Step::Equals { value, literal } if behind_ref => equals(
            &Expr::Dereference(DereferenceExpr::new(
                Box::new(value.clone()),
                Span::default(),
            )),
            literal,
        ),
        Step::Equals { value, literal } => equals(value, literal),
        Step::Variant { value, parts, .. } => {
            let scrutinee = if behind_ref {
                value.clone()
            } else {
                Expr::Borrow(BorrowExpr::new(
                    Box::new(value.clone()),
                    false,
                    Span::default(),
                ))
            };
            let payload = parts.as_ref().map(|parts| {
                parts
                    .iter()
                    .map(|p| match p {
                        Part::Any | Part::Name(_) => Pattern::Wildcard,
                        Part::Tested { temp, .. } => Pattern::Identifier(temp.clone(), None),
                    })
                    .collect()
            });
            let tests: Vec<Expr> = parts
                .iter()
                .flatten()
                .flat_map(|p| match p {
                    Part::Tested { steps, .. } => steps.iter().map(|s| test(s, true)).collect(),
                    Part::Any | Part::Name(_) => Vec::new(),
                })
                .collect();
            let matched = if tests.is_empty() {
                identifier("true")
            } else {
                all_of(tests)
            };
            Expr::Match(MatchExpr::new(
                Box::new(scrutinee),
                vec![
                    arm(variant_pattern(step, payload), vec![value_of(matched)]),
                    arm(Pattern::Wildcard, vec![value_of(identifier("false"))]),
                ],
                Span::default(),
            ))
        }
    }
}

/// `body`, inside a `match` for each variant in `steps` that binds a name. The tests passed, so
/// each `match` takes the arm of its variant, and its other arm never runs.
fn bind(steps: &[Step], body: Vec<Statement>) -> Vec<Statement> {
    steps.iter().rev().fold(body, |body, step| {
        let Step::Variant {
            value,
            holder,
            parts,
            ..
        } = step
        else {
            return body;
        };
        if !binds_a_name(step) {
            return body;
        }
        let parts = parts.as_deref().unwrap_or_default();
        let inner = parts.iter().rev().fold(body, |body, part| match part {
            Part::Tested { steps, .. } => bind(steps, body),
            Part::Any | Part::Name(_) => body,
        });
        let payload = parts
            .iter()
            .map(|p| match p {
                Part::Name(name) => Pattern::Identifier(name.clone(), None),
                Part::Tested { temp, steps } if steps.iter().any(binds_a_name) => {
                    Pattern::Identifier(temp.clone(), None)
                }
                Part::Any | Part::Tested { .. } => Pattern::Wildcard,
            })
            .collect();
        let never = Statement::ExprStmt(ExprStmtStmt {
            expr: Expr::FunctionCall(FunctionCallExpr::new(
                "abort".into(),
                None,
                Vec::new(),
                Span::default(),
            )),
            has_semi: true,
            span: Span::default(),
        });
        let mut stmts = Vec::new();
        let scrutinee = match holder {
            Some(holder) => {
                stmts.push(Statement::LetDecl(LetDeclStmt {
                    local: None,
                    name: holder.clone(),
                    is_mut: false,
                    ty_ann: None,
                    expr: value.clone(),
                    span: Span::default(),
                }));
                identifier(holder.as_ref())
            }
            None => value.clone(),
        };
        stmts.push(statement(Expr::Match(MatchExpr::new(
            Box::new(scrutinee),
            vec![
                arm(variant_pattern(step, Some(payload)), inner),
                arm(Pattern::Wildcard, vec![never]),
            ],
            Span::default(),
        ))));
        stmts
    })
}

/// Whether `step` is a variant with a name somewhere in its payload.
fn binds_a_name(step: &Step) -> bool {
    let Step::Variant { parts, .. } = step else {
        return false;
    };
    parts.iter().flatten().any(|p| match p {
        Part::Name(_) => true,
        Part::Tested { steps, .. } => steps.iter().any(binds_a_name),
        Part::Any => false,
    })
}

/// The pattern of the variant of `step`, with `payload`.
fn variant_pattern(step: &Step, payload: Option<Vec<Pattern>>) -> Pattern {
    let Step::Variant {
        enum_name,
        type_args,
        variant,
        ..
    } = step
    else {
        unreachable!("only a variant has a pattern")
    };
    Pattern::EnumVariant {
        enum_name: enum_name.clone(),
        type_args: type_args.clone(),
        variant_name: variant.clone(),
        payload,
    }
}

fn arm(pattern: Pattern, body: Vec<Statement>) -> MatchArm {
    MatchArm {
        pattern,
        body,
        span: Span::default(),
    }
}

/// A block's last statement, which gives the block its value.
fn value_of(expr: Expr) -> Statement {
    Statement::ExprStmt(ExprStmtStmt {
        expr,
        has_semi: false,
        span: Span::default(),
    })
}

/// `expr`, an `if` or a `match`, as a statement. One that returns on every path is not a value.
/// The checker types a `match` from the arms that end in a value, and in a `match` the parser has
/// turned into `return <match>` this one would otherwise count as a `void` value.
fn statement(expr: Expr) -> Statement {
    let mut stmt = value_of(expr);
    if crate::syntax::expr::statement_always_exits(&stmt, &|_| false) {
        let Statement::ExprStmt(e) = &mut stmt else {
            unreachable!("built above")
        };
        e.has_semi = true;
    }
    stmt
}

impl IfExpr {
    /// `if cond { then_block } else { else_block }`.
    fn new_value(cond: Expr, then_block: Vec<Statement>, else_block: Vec<Statement>) -> Self {
        Self {
            is_comptime: false,
            cond: Box::new(cond),
            then_block,
            else_block: Some(else_block),
            span: Span::default(),
        }
    }
}

/// Whether reading `e` again gives the same value with no effect: a variable, a constant, a field
/// of one, or a tuple literal of those.
fn is_rereadable(e: &Expr) -> bool {
    match e {
        Expr::Identifier(_) | Expr::Number(_) | Expr::StringLiteral(_) => true,
        Expr::MemberAccess(m) => is_rereadable(&m.base),
        Expr::StructInit(s) => {
            s.name.as_ref().starts_with("Tuple") && s.fields.iter().all(|(_, f)| is_rereadable(f))
        }
        _ => false,
    }
}

/// Element `i` of the tuple `value`: the literal's own element, or the field `_i` at `span`.
fn element(value: &Expr, i: usize, span: Span) -> Expr {
    if let Expr::StructInit(s) = value {
        if s.name.as_ref().starts_with("Tuple") {
            return s.fields[i].1.clone();
        }
    }
    Expr::MemberAccess(MemberAccessExpr {
        base: Box::new(value.clone()),
        member: format!("_{i}").into(),
        struct_ty: None,
        span,
    })
}

/// `has_N_elements(&value)`, from `core::tuple`: `true`, and a type error unless `value` is a
/// tuple of `n` elements. The error is at `span`, the pattern's place.
pub(crate) fn has_elements(n: usize, value: &Expr, span: Span) -> Expr {
    Expr::FunctionCall(FunctionCallExpr::new(
        format!("has_{n}_elements").into(),
        None,
        vec![Expr::Borrow(BorrowExpr::new(
            Box::new(value.clone()),
            false,
            span,
        ))],
        span,
    ))
}

fn identifier(name: &str) -> Expr {
    Expr::Identifier(IdentifierExpr {
        local: None,
        name: name.into(),
        span: Span::default(),
    })
}

/// `lhs == literal`, at the place of the literal in the pattern.
fn equals(lhs: &Expr, literal: &Expr) -> Expr {
    Expr::RelationalOp(RelationalOpExpr {
        lhs: Box::new(lhs.clone()),
        op: RelationalOp::Eq,
        rhs: Box::new(literal.clone()),
        span: literal.span(),
        operand_ty: None,
    })
}

/// The tests joined with `&&`.
fn all_of(tests: Vec<Expr>) -> Expr {
    tests
        .into_iter()
        .reduce(|a, b| {
            Expr::LogicalOp(LogicalOpExpr::new(
                Box::new(a),
                LogicalOp::And,
                Box::new(b),
                Span::default(),
            ))
        })
        .expect("a group of tests is never empty")
}
