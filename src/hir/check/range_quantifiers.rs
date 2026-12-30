//===- range_quantifiers.rs - Vx Compiler ----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A contract states a fact about each number of a range with `range(a, b).all(| i : i64 | P)`,
// and about one of them with `.any`. When `a` and `b` are constants, the prover gets one fact
// for each number: `P(a) && P(a + 1) && ... && P(b - 1)`. Otherwise the clause becomes the call
// `$all(a, b, v, P)`, where `v` is a name that no variable can have. Each proof writes such a
// call out for the numbers that it reads (`TypeChecker::write_out_ranges`). A fact `all` with
// constant ends keeps the call too, so a read at an index that is not a constant gets `P`.
//
// The checker writes the facts out where it reads a clause from its declaration, or the condition
// of an `assert` as the program wrote it, before it puts any value in place of a name. So no later
// rewrite of a fact has to look inside a closure.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use crate::symbol::Symbol;

/// The most facts that the ranges of one contract clause give.
pub(crate) const MAX_RANGE_FACTS: usize = 1024;

/// The name of `$all` for a fact that the checker also wrote out for each number.
pub(crate) const WRITTEN_OUT: &str = "$all_written_out";

/// How the prover uses a contract clause.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ClauseUse {
    /// A fact that the prover knows, as a `requires` in the body of its function.
    Fact,
    /// A goal that the prover proves, as a `requires` at a call.
    Goal,
    /// A loop invariant. Each range at its top stays one fact, so that an error shows it in its
    /// short form. Each range in the body of one is written out, as in a goal, so that
    /// `range(0, 16).all(| l : i64 | f[16 * g + l] < b)` reads each of the 16 elements.
    Invariant,
}

impl<'a> TypeChecker<'a> {
    /// `clause` with each `range(a, b).all(f)` and `range(a, b).any(f)` whose ends are
    /// constants written out for each number of the range. Any other is left as it is, and the
    /// prover cannot read it. A name for which `hides` is true, such as a parameter, hides
    /// a module `const` of that name.
    pub(crate) fn expand_range_quantifiers(
        &self,
        clause: &Expr,
        hides: &dyn Fn(&Symbol) -> bool,
        used: ClauseUse,
    ) -> Expr {
        let mut left = MAX_RANGE_FACTS;
        self.expand_ranges_in(clause, hides, &mut left, used)
    }

    fn expand_ranges_in(
        &self,
        e: &Expr,
        hides: &dyn Fn(&Symbol) -> bool,
        left: &mut usize,
        used: ClauseUse,
    ) -> Expr {
        match e {
            Expr::MethodCall(m) => self
                .expand_range_quantifier(m, hides, left, used)
                .unwrap_or_else(|| e.clone()),
            Expr::LogicalOp(l) => {
                let mut l = l.clone();
                l.lhs = Box::new(self.expand_ranges_in(&l.lhs, hides, left, used));
                l.rhs = Box::new(self.expand_ranges_in(&l.rhs, hides, left, used));
                Expr::LogicalOp(l)
            }
            Expr::RelationalOp(r) => {
                let mut r = r.clone();
                r.lhs = Box::new(self.expand_ranges_in(&r.lhs, hides, left, used));
                r.rhs = Box::new(self.expand_ranges_in(&r.rhs, hides, left, used));
                Expr::RelationalOp(r)
            }
            Expr::UnaryOp(u) => {
                let mut u = u.clone();
                u.expr = Box::new(self.expand_ranges_in(&u.expr, hides, left, used));
                Expr::UnaryOp(u)
            }
            _ => e.clone(),
        }
    }

    /// `range(a, b).all(| i : i64 | body)` as the `&&` of `body` for each `i` from `a` to
    /// `b - 1`, and `.any` as their `||`. A range whose ends are not constants, or that has more
    /// numbers than `left`, becomes the call `$all(a, b, v, body)` or `$any(a, b, v, body)`. `v`
    /// is a name that no variable can have, and each proof writes the call out for the numbers
    /// that it reads. A fact `all` that is written out keeps the call too. `None` for any other
    /// method call.
    fn expand_range_quantifier(
        &self,
        m: &MethodCallExpr,
        hides: &dyn Fn(&Symbol) -> bool,
        left: &mut usize,
        used: ClauseUse,
    ) -> Option<Expr> {
        let all = match m.method_name.as_ref() {
            "all" => true,
            "any" => false,
            _ => return None,
        };
        let [Expr::Closure(f)] = &m.args[..] else {
            return None;
        };
        let [(var, Type::Scalar(ElementType::I64))] = &f.params[..] else {
            return None;
        };
        let Expr::FunctionCall(call) = &*m.base else {
            return None;
        };
        if call.args.len() != 2 || !self.is_the_range_of_core_iter(&call.name) {
            return None;
        }
        let at = self.constant_range_end(&call.args[0], hides);
        let end = self.constant_range_end(&call.args[1], hides);
        if let (Some(at), Some(end)) = (at, end) {
            let count = usize::try_from(end.saturating_sub(at).max(0)).ok()?;
            if count <= *left {
                *left -= count;
                let mut facts = Vec::with_capacity(count);
                for value in at..end {
                    let number = Expr::Number(NumberExpr {
                        value: value.to_string().into(),
                        ty: Some(ElementType::I64),
                        span: f.span,
                        written: None,
                    });
                    let fact = substitute_bound_name(&f.body, var, &number, None)?;
                    facts.push(self.expand_ranges_in(&fact, hides, left, used));
                }
                let op = if all { LogicalOp::And } else { LogicalOp::Or };
                let written = join(facts, op, m.span);
                if !(all && used == ClauseUse::Fact) {
                    return Some(written);
                }
                // A read at an index that is not a constant gets no fact from the numbers.
                let Expr::FunctionCall(mut one) = self.one_range_fact(m, hides, &mut 0, used)?
                else {
                    return None;
                };
                one.name = WRITTEN_OUT.into();
                return Some(join(
                    vec![written, Expr::FunctionCall(one)],
                    LogicalOp::And,
                    m.span,
                ));
            }
        }
        self.one_range_fact(m, hides, left, used)
    }

    /// The range `m`, `range(a, b).all(| v : i64 | body)` or `.any`, as one fact: the call
    /// `$all(a, b, v, body)` or `$any(a, b, v, body)`, with `v` a name that no variable can have.
    fn one_range_fact(
        &self,
        m: &MethodCallExpr,
        hides: &dyn Fn(&Symbol) -> bool,
        left: &mut usize,
        used: ClauseUse,
    ) -> Option<Expr> {
        let [Expr::Closure(f)] = &m.args[..] else {
            return None;
        };
        let [(var, _)] = &f.params[..] else {
            return None;
        };
        let Expr::FunctionCall(call) = &*m.base else {
            return None;
        };
        // The place of the closure makes the name: two closures of one clause are in two places.
        let bound = format!("$bound_{}_{}", f.span.line, f.span.column);
        let bound = Expr::Identifier(IdentifierExpr::new(bound.into(), f.span));
        let body = substitute_bound_name(&f.body, var, &bound, None)?;
        let body = match used {
            ClauseUse::Invariant => {
                let mut budget = MAX_RANGE_FACTS;
                self.expand_ranges_in(&body, hides, &mut budget, ClauseUse::Goal)
            }
            _ => self.expand_ranges_in(&body, hides, left, used),
        };
        let name = if m.method_name.as_ref() == "all" {
            "$all"
        } else {
            "$any"
        };
        let args = vec![call.args[0].clone(), call.args[1].clone(), bound, body];
        Some(Expr::FunctionCall(FunctionCallExpr::by_the_compiler(
            name.into(),
            args,
            m.span,
        )))
    }

    /// The invariants of a loop, with each range as one fact `$all(..)` or `$any(..)`, also when
    /// its ends are constants. So an error shows an invariant in its short form.
    pub(crate) fn invariants_with_ranges(&self, invariants: &[Expr]) -> Vec<Expr> {
        let hides = |name: &Symbol| self.has_a_variable_named(name.as_ref());
        let write_out = |e: &Expr| self.expand_ranges_in(e, &hides, &mut 0, ClauseUse::Invariant);
        invariants.iter().map(write_out).collect()
    }

    /// Whether `name` is the function `range` of `core::iter`. A program can declare a function
    /// of that name, whose `all` can mean anything.
    fn is_the_range_of_core_iter(&self, name: &Symbol) -> bool {
        name.as_ref() == "range"
            && (self.env.standard_library_functions.get(name))
                .is_some_and(|module| module.as_ref() == "core::iter")
    }

    /// The value of `e`, an end of a range, when it is a constant that fits an `i64`: a number,
    /// a module `const`, or `+`, `-`, `*` and casts of those.
    pub(crate) fn constant_range_end(
        &self,
        e: &Expr,
        hides: &dyn Fn(&Symbol) -> bool,
    ) -> Option<i128> {
        let value = match e {
            Expr::Number(n) if n.ty.as_ref().is_none_or(|t| !t.is_float()) => {
                n.value.parse::<i128>().ok()?
            }
            Expr::UnaryOp(u) if u.op == UnaryOp::Neg => {
                self.constant_range_end(&u.expr, hides)?.checked_neg()?
            }
            Expr::Identifier(id) if !hides(&id.name) => {
                let value = self.module_const_literal(&id.name)?;
                self.constant_range_end(&value, hides)?
            }
            Expr::AsCast(c) => self.constant_range_end(&c.expr, hides)?,
            Expr::BinaryOp(b) => {
                let lhs = self.constant_range_end(&b.lhs, hides)?;
                let rhs = self.constant_range_end(&b.rhs, hides)?;
                match b.op {
                    BinaryOp::Add => lhs.checked_add(rhs)?,
                    BinaryOp::Sub => lhs.checked_sub(rhs)?,
                    BinaryOp::Mul => lhs.checked_mul(rhs)?,
                    _ => return None,
                }
            }
            _ => return None,
        };
        (i128::from(i64::MIN)..=i128::from(i64::MAX))
            .contains(&value)
            .then_some(value)
    }
}

/// `e` with `value` in place of the name `var`. With an `index`, whose value as an `i64` is
/// `value`, a cast `var as T` becomes `index as T`. So `a[var as usize]` gets the name of the
/// element `a[index]` that a query reads. `None` when `e` has a kind of expression that this does
/// not walk and that names `var`, so that no copy of `var` stays behind.
fn substitute_bound_name(
    e: &Expr,
    var: &Symbol,
    value: &Expr,
    index: Option<&Expr>,
) -> Option<Expr> {
    let sub = |x: &Expr| substitute_bound_name(x, var, value, index).map(Box::new);
    Some(match e {
        Expr::Identifier(id) if id.name == *var => value.clone(),
        Expr::AsCast(c) if index.is_some() && is_the_name(&c.expr, var) => {
            Expr::AsCast(AsCastExpr {
                expr: Box::new(index?.clone()),
                target_ty: c.target_ty.clone(),
                source_ty: None,
                span: c.span,
            })
        }
        Expr::Identifier(_) | Expr::Number(_) => e.clone(),
        // Each operator is built from its new operands. A clone of the old one would copy the
        // whole tree under it at each level, and a long `||` of guards would take quadratic time.
        Expr::BinaryOp(b) => Expr::BinaryOp(BinaryOpExpr {
            lhs: sub(&b.lhs)?,
            op: b.op.clone(),
            rhs: sub(&b.rhs)?,
            span: b.span,
            operand_ty: b.operand_ty.clone(),
        }),
        Expr::RelationalOp(r) => Expr::RelationalOp(RelationalOpExpr {
            lhs: sub(&r.lhs)?,
            op: r.op.clone(),
            rhs: sub(&r.rhs)?,
            span: r.span,
            operand_ty: r.operand_ty.clone(),
        }),
        Expr::LogicalOp(l) => Expr::LogicalOp(LogicalOpExpr {
            lhs: sub(&l.lhs)?,
            op: l.op.clone(),
            rhs: sub(&l.rhs)?,
            span: l.span,
        }),
        Expr::UnaryOp(u) => Expr::UnaryOp(UnaryOpExpr {
            op: u.op.clone(),
            expr: sub(&u.expr)?,
            span: u.span,
        }),
        Expr::AsCast(c) => {
            let mut c = c.clone();
            c.expr = sub(&c.expr)?;
            Expr::AsCast(c)
        }
        Expr::MemberAccess(m) => {
            let mut m = m.clone();
            m.base = sub(&m.base)?;
            Expr::MemberAccess(m)
        }
        Expr::IndexAccess(i) => {
            let mut i = i.clone();
            i.base = sub(&i.base)?;
            i.index = sub(&i.index)?;
            Expr::IndexAccess(i)
        }
        Expr::Borrow(b) => {
            let mut b = b.clone();
            b.expr = sub(&b.expr)?;
            Expr::Borrow(b)
        }
        Expr::FunctionCall(c) => {
            let mut c = c.clone();
            c.args = c
                .args
                .iter()
                .map(|a| sub(a).map(|a| *a))
                .collect::<Option<_>>()?;
            Expr::FunctionCall(c)
        }
        Expr::MethodCall(m) => {
            let mut m = m.clone();
            m.base = sub(&m.base)?;
            m.args = m
                .args
                .iter()
                .map(|a| sub(a).map(|a| *a))
                .collect::<Option<_>>()?;
            Expr::MethodCall(m)
        }
        // A closure with a parameter of the same name hides `var`.
        Expr::Closure(f) if f.params.iter().any(|(p, _)| p == var) => e.clone(),
        Expr::Closure(f) => {
            let mut f = f.clone();
            f.body = sub(&f.body)?;
            Expr::Closure(f)
        }
        _ => {
            let mut names_var = false;
            crate::syntax::visit_expr(e, &mut |x| {
                names_var |= matches!(x, Expr::Identifier(id) if id.name == *var);
            });
            if names_var {
                return None;
            }
            e.clone()
        }
    })
}

/// The `&&` or `||` of `facts`, as a balanced tree so that a long range does not make a deep
/// one. `true` for no facts with `&&`, and `false` with `||`.
fn join(mut facts: Vec<Expr>, op: LogicalOp, span: Span) -> Expr {
    if facts.len() <= 1 {
        return facts.pop().unwrap_or_else(|| {
            let empty = if op == LogicalOp::And {
                "true"
            } else {
                "false"
            };
            Expr::Identifier(IdentifierExpr::new(empty.into(), span))
        });
    }
    let rhs = facts.split_off(facts.len() / 2);
    Expr::LogicalOp(LogicalOpExpr {
        lhs: Box::new(join(facts, op.clone(), span)),
        op: op.clone(),
        rhs: Box::new(join(rhs, op, span)),
        span,
    })
}

fn is_the_name(e: &Expr, var: &Symbol) -> bool {
    matches!(e, Expr::Identifier(id) if id.name == *var)
}

/// A range that the checker could not write out, `$all(a, b, v, c)` or `$any(a, b, v, c)`: `c`
/// holds for each `v` from `a` up to `b - 1`, or for one of them. Or a fact `all` with constant
/// ends that the checker also wrote out, `$all_written_out(a, b, v, c)`.
pub(crate) struct Quantifier<'e> {
    pub(crate) all: bool,
    /// The facts hold `c` for each number already, so a constant number adds nothing.
    pub(crate) written_out: bool,
    pub(crate) at: &'e Expr,
    pub(crate) end: &'e Expr,
    pub(crate) var: &'e Symbol,
    pub(crate) body: &'e Expr,
}

/// `e` as a `Quantifier`, when it is one.
pub(crate) fn quantifier(e: &Expr) -> Option<Quantifier<'_>> {
    let Expr::FunctionCall(c) = e else {
        return None;
    };
    let all = match c.name.as_ref() {
        "$all" | WRITTEN_OUT => true,
        "$any" => false,
        _ => return None,
    };
    let [at, end, Expr::Identifier(var), body] = &c.args[..] else {
        return None;
    };
    Some(Quantifier {
        all,
        written_out: c.name.as_ref() == WRITTEN_OUT,
        at,
        end,
        var: &var.name,
        body,
    })
}

/// A number at which a proof writes out a quantifier: `int`, an `i64`. When the number comes from
/// the element `a[index]` that the query reads, `int` is `index as i64`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Candidate {
    pub(crate) int: Expr,
    pub(crate) index: Option<Expr>,
}

impl Candidate {
    /// The number of the name `name`, an `i64`.
    pub(crate) fn named(name: &str) -> Self {
        Candidate {
            int: Expr::Identifier(IdentifierExpr::new(name.into(), Span::default())),
            index: None,
        }
    }
}

impl Quantifier<'_> {
    /// `a <= t && t < b`, for the number `t` of `at`.
    pub(crate) fn in_range(&self, at: &Candidate) -> Expr {
        let compare = |lhs: &Expr, op, rhs: &Expr| {
            Expr::RelationalOp(RelationalOpExpr {
                lhs: Box::new(lhs.clone()),
                op,
                rhs: Box::new(rhs.clone()),
                span: Span::default(),
                operand_ty: Some(ElementType::I64),
            })
        };
        Expr::LogicalOp(LogicalOpExpr {
            lhs: Box::new(compare(self.at, RelationalOp::Le, &at.int)),
            op: LogicalOp::And,
            rhs: Box::new(compare(&at.int, RelationalOp::Lt, self.end)),
            span: Span::default(),
        })
    }

    /// The body for the number of `at`.
    pub(crate) fn body_at(&self, at: &Candidate) -> Option<Expr> {
        substitute_bound_name(self.body, self.var, &at.int, at.index.as_ref())
    }

    /// The fact that `$all` gives for the number of `at`: `!(a <= t && t < b) || c(t)`.
    pub(crate) fn instance(&self, at: &Candidate) -> Option<Expr> {
        Some(guarded(&not(self.in_range(at)), self.body_at(at)?))
    }

    /// The fact that `$any` gives, or that `$all` needs as a goal, for the number of `at`, a new
    /// name: `a <= t && t < b && c(t)`, with `c(t)` negated when `negate` is true.
    pub(crate) fn witness(&self, at: &Candidate, negate: bool) -> Option<Expr> {
        let body = self.body_at(at)?;
        Some(Expr::LogicalOp(LogicalOpExpr {
            lhs: Box::new(self.in_range(at)),
            op: LogicalOp::And,
            rhs: Box::new(if negate { not(body) } else { body }),
            span: Span::default(),
        }))
    }

    /// The numbers at which the element reads `reads` of a query ask for the body: for a read
    /// `a[e]` of a base that the body reads at `v` or at `v as T`. The start of the range is one
    /// too, for a body that reads no element at `v`. A range that the checker wrote out needs
    /// only the reads at an index that is not a number.
    pub(crate) fn candidates(&self, reads: &[(Expr, Expr)]) -> Vec<Candidate> {
        let mut shapes = Vec::new();
        element_reads(self.body, &mut shapes, Some(self.var));
        let mut out = Vec::new();
        if !self.written_out {
            out.push(Candidate {
                int: self.at.clone(),
                index: None,
            });
        }
        // Two reads of one base are at two places in the source, so the text compares them. A
        // cast in an index changes the text, as in the row `a[i as usize]` for the read `a[i]`.
        // Each instance of a range is true, so a match without the casts only adds instances.
        let text = |base: &Expr| crate::hir::prover::to_source(&without_index_casts(base));
        for (base, index) in &shapes {
            let Some(base) = text(base) else {
                continue;
            };
            let same_base = |(b, _): &&(Expr, Expr)| text(b).as_ref() == Some(&base);
            for (_, read) in reads.iter().filter(same_base) {
                if self.written_out && is_a_number(read) {
                    continue;
                }
                let cast = matches!(index, Expr::AsCast(c) if is_the_name(&c.expr, self.var));
                let candidate = match index {
                    Expr::Identifier(_) => Candidate {
                        int: read.clone(),
                        index: None,
                    },
                    _ if cast => Candidate {
                        int: Expr::AsCast(AsCastExpr {
                            expr: Box::new(read.clone()),
                            target_ty: Type::Scalar(ElementType::I64),
                            source_ty: None,
                            span: Span::default(),
                        }),
                        index: Some(read.clone()),
                    },
                    _ => match number_at_an_affine_index(index, read, self.var) {
                        Some(int) => Candidate { int, index: None },
                        None => continue,
                    },
                };
                if !out.contains(&candidate) {
                    out.push(candidate);
                }
            }
        }
        out
    }
}

/// `e` with no cast in the index of an element read: `a[i][j]` for `a[i as usize][j as usize]`.
fn without_index_casts(e: &Expr) -> Expr {
    match e {
        Expr::IndexAccess(i) => {
            let mut index = &*i.index;
            while let Expr::AsCast(c) = index {
                index = &c.expr;
            }
            let mut i = i.clone();
            i.base = Box::new(without_index_casts(&i.base));
            i.index = Box::new(index.clone());
            Expr::IndexAccess(i)
        }
        Expr::MemberAccess(m) => {
            let mut m = m.clone();
            m.base = Box::new(without_index_casts(&m.base));
            Expr::MemberAccess(m)
        }
        _ => e.clone(),
    }
}

/// The index `e` as a sum of numbers times atoms, plus a number: `16 * (g as usize) + 5` is
/// `16` times the atom `g as usize`, plus 5. An atom is a part that is not a number, `+`, `-`, or
/// `*` by a number. `None` for an index with no such form.
pub(crate) fn linear(e: &Expr) -> Option<(Vec<(Expr, i128)>, i128)> {
    linear_with(e, false)
}

/// `linear`, which looks through each cast when `through_casts` holds: `(g + 1) as i64` is `g`
/// plus 1. A cast can wrap, so that form is only a guess at the value.
fn linear_with(e: &Expr, through_casts: bool) -> Option<(Vec<(Expr, i128)>, i128)> {
    let linear = |e: &Expr| linear_with(e, through_casts);
    match e {
        Expr::Number(n) => Some((Vec::new(), n.value.parse::<i128>().ok()?)),
        Expr::AsCast(c) if through_casts || is_a_number(&c.expr) => linear(&c.expr),
        Expr::BinaryOp(b) => {
            let (lhs, c1) = linear(&b.lhs)?;
            let (rhs, c2) = linear(&b.rhs)?;
            let scaled = |atoms: Vec<(Expr, i128)>, k: i128| {
                atoms
                    .into_iter()
                    .map(|(a, n)| Some((a, n.checked_mul(k)?)))
                    .collect::<Option<Vec<_>>>()
            };
            match b.op {
                crate::syntax::BinaryOp::Add => {
                    Some((lhs.into_iter().chain(rhs).collect(), c1.checked_add(c2)?))
                }
                crate::syntax::BinaryOp::Sub => {
                    let rhs = scaled(rhs, -1)?;
                    Some((lhs.into_iter().chain(rhs).collect(), c1.checked_sub(c2)?))
                }
                crate::syntax::BinaryOp::Mul if lhs.is_empty() => {
                    Some((scaled(rhs, c1)?, c1.checked_mul(c2)?))
                }
                crate::syntax::BinaryOp::Mul if rhs.is_empty() => {
                    Some((scaled(lhs, c2)?, c1.checked_mul(c2)?))
                }
                // `128 / 16` of a const parameter: a number when the division is exact.
                crate::syntax::BinaryOp::Div
                    if lhs.is_empty() && rhs.is_empty() && c2 != 0 && c1 % c2 == 0 =>
                {
                    Some((Vec::new(), c1 / c2))
                }
                _ => Some((vec![(e.clone(), 1)], 0)),
            }
        }
        _ => Some((vec![(e.clone(), 1)], 0)),
    }
}

/// The index `e` as `linear` gives it, with each atom by its text and the numbers of one atom
/// added up.
pub(crate) type LinearForm = (std::collections::BTreeMap<String, i128>, i128);

/// `e` as a `LinearForm`.
pub(crate) fn linear_form(e: &Expr) -> Option<LinearForm> {
    form_of(linear(e)?)
}

/// `b - a` for two indexes whose atoms are the same after the casts are taken away. A cast can
/// wrap, so the number is only a guess, which a proof must check.
pub(crate) fn distance_through_casts(a: &Expr, b: &Expr) -> Option<i128> {
    let (atoms_a, ca) = form_of(linear_with(a, true)?)?;
    let (atoms_b, cb) = form_of(linear_with(b, true)?)?;
    (atoms_a == atoms_b).then(|| cb - ca)
}

/// The atoms of a linear form by their text, with the numbers of one atom added up.
fn form_of((atoms, c): (Vec<(Expr, i128)>, i128)) -> Option<LinearForm> {
    let mut by_text = std::collections::BTreeMap::new();
    for (atom, n) in atoms {
        let text = crate::hir::prover::to_source(&atom)?;
        let sum = by_text
            .get(&text)
            .copied()
            .unwrap_or(0i128)
            .checked_add(n)?;
        by_text.insert(text, sum);
    }
    by_text.retain(|_, n| *n != 0);
    Some((by_text, c))
}

/// Whether two indexes cannot be equal: their atoms are the same and their numbers differ, or
/// each number of an atom is a multiple of `g` and their numbers differ by a number that is not.
/// `16 * c + 3` and `16 * w + 5` are never equal, unless a value wraps. The prover uses it only to
/// leave out a fact, which cannot prove anything false.
pub(crate) fn never_equal(a: &LinearForm, b: &LinearForm) -> bool {
    if a.0 == b.0 {
        return a.1 != b.1;
    }
    fn gcd(x: i128, y: i128) -> i128 {
        if y == 0 {
            x.abs()
        } else {
            gcd(y, x % y)
        }
    }
    let g = a.0.values().chain(b.0.values()).fold(0, |g, n| gcd(g, *n));
    g > 1 && (a.1 - b.1) % g != 0
}

/// `b - a` for two indexes whose atoms are the same: 1 for `16 * (c as usize) + 3` and
/// `16 * (c as usize) + 4`.
pub(crate) fn distance(a: &Expr, b: &Expr) -> Option<i128> {
    let (atoms_a, ca) = linear_form(a)?;
    let (atoms_b, cb) = linear_form(b)?;
    (atoms_a == atoms_b).then(|| cb - ca)
}

/// The index `e` as `a` times `v` or `v as T`, plus `c`, with `a` not 0: `16 * (g as usize) + 5`.
/// The atom is `v` or the cast.
fn affine_in(e: &Expr, v: &Symbol) -> Option<(Expr, i128, i128)> {
    let (atoms, c) = linear(e)?;
    let [(atom, a)] = &atoms[..] else {
        return None;
    };
    let of_v = is_the_name(atom, v) || matches!(atom, Expr::AsCast(x) if is_the_name(&x.expr, v));
    (of_v && *a != 0).then(|| (atom.clone(), *a, c))
}

/// The number of `v` at which `shape`, an index such as `16 * (v as usize) + 5`, is the index
/// `read`: `w` for a read `16 * (w as usize) + 5`, or `(n - 5) / 16` for a number `n` that 16
/// divides after the 5 is taken away.
fn number_at_an_affine_index(shape: &Expr, read: &Expr, v: &Symbol) -> Option<Expr> {
    let (atom, a, c) = affine_in(shape, v)?;
    let (atoms, n) = linear(read)?;
    match &atoms[..] {
        [] => ((n - c) % a == 0).then(|| {
            Expr::Number(NumberExpr {
                value: ((n - c) / a).to_string().into(),
                ty: Some(ElementType::I64),
                span: Span::default(),
                written: None,
            })
        }),
        [(r, ra)] if *ra == a && n == c => match (&atom, r) {
            (Expr::AsCast(s), Expr::AsCast(r)) if s.target_ty == r.target_ty => {
                Some((*r.expr).clone())
            }
            (Expr::Identifier(_), r) => Some(r.clone()),
            _ => None,
        },
        _ => None,
    }
}

/// Whether `e` is a number, or a cast of one, as `5 as usize`.
fn is_a_number(e: &Expr) -> bool {
    match e {
        Expr::Number(_) => true,
        Expr::AsCast(c) => is_a_number(&c.expr),
        _ => false,
    }
}

/// `unless || e`, with `unless` moved into each part `$all(..)` of `e` under `&&`, so that a range
/// stays at the top of a fact. `unless` does not name the variable of such a range, so
/// `unless || $all(a, b, v, c)` is `$all(a, b, v, unless || c)`.
fn guarded(unless: &Expr, e: Expr) -> Expr {
    if let Some(q) = quantifier(&e) {
        if q.all {
            let body = guarded(unless, q.body.clone());
            let mut e = e;
            if let Expr::FunctionCall(c) = &mut e {
                c.args[3] = body;
            }
            return e;
        }
    }
    match e {
        Expr::LogicalOp(mut l) if l.op == LogicalOp::And => {
            l.lhs = Box::new(guarded(unless, *l.lhs));
            l.rhs = Box::new(guarded(unless, *l.rhs));
            Expr::LogicalOp(l)
        }
        e => Expr::LogicalOp(LogicalOpExpr {
            lhs: Box::new(unless.clone()),
            op: LogicalOp::Or,
            rhs: Box::new(e),
            span: Span::default(),
        }),
    }
}

/// The value of a fact when comparisons of two numbers in it decide it.
pub(crate) enum Decided {
    Value(bool),
    /// The fact with each comparison of two numbers left out where its value allows.
    Open(Box<Expr>),
}

/// `e` with each comparison of two numbers replaced by its value. After writes to a tensor at
/// numbers, a range over it holds `k == 0 || k == 1 || ..`, and each number of the range makes
/// all of these but one false.
pub(crate) fn decide(e: Expr) -> Decided {
    use Decided::{Open, Value};
    match e {
        Expr::LogicalOp(l) => {
            let LogicalOpExpr { lhs, op, rhs, span } = l;
            let or = op == LogicalOp::Or;
            let (lhs, rhs) = (decide(*lhs), decide(*rhs));
            // `true || x` is true, and `false && x` is false.
            if [&lhs, &rhs]
                .iter()
                .any(|d| matches!(d, Value(v) if *v == or))
            {
                return Value(or);
            }
            match (lhs, rhs) {
                // `false || x` and `true && x` are `x`.
                (Value(_), other) | (other, Value(_)) => other,
                (Open(lhs), Open(rhs)) => Open(Box::new(Expr::LogicalOp(LogicalOpExpr {
                    lhs,
                    op,
                    rhs,
                    span,
                }))),
            }
        }
        Expr::UnaryOp(u) if u.op == UnaryOp::Not => match decide(*u.expr) {
            Value(v) => Value(!v),
            Open(e) => Open(Box::new(not(*e))),
        },
        Expr::RelationalOp(r) => {
            let number = |e: &Expr| match e {
                Expr::Number(n) if n.ty.as_ref().is_none_or(|t| !t.is_float()) => {
                    n.value.parse::<i128>().ok()
                }
                _ => None,
            };
            match (number(&r.lhs), number(&r.rhs)) {
                (Some(a), Some(b)) => Value(match r.op {
                    RelationalOp::Eq => a == b,
                    RelationalOp::NotEq => a != b,
                    RelationalOp::Lt => a < b,
                    RelationalOp::Le => a <= b,
                    RelationalOp::Gt => a > b,
                    RelationalOp::Ge => a >= b,
                }),
                _ => Open(Box::new(Expr::RelationalOp(r))),
            }
        }
        e => Open(Box::new(e)),
    }
}

fn not(e: Expr) -> Expr {
    Expr::UnaryOp(UnaryOpExpr {
        op: UnaryOp::Not,
        expr: Box::new(e),
        span: Span::default(),
    })
}

/// Pushes onto `out` each element read `a[i]` of `e` outside a quantifier, as `(a, i)`. With
/// `var`, only the reads whose index is `var` or `var as T`, also in the body of a quantifier,
/// as `a[k]` in `$all(0, n, l, a[k][l] == 0)` for `k`. Without it, only the reads whose index
/// names no variable of a quantifier.
pub(crate) fn element_reads(e: &Expr, out: &mut Vec<(Expr, Expr)>, var: Option<&Symbol>) {
    let mut more = |x: &Expr| element_reads(x, out, var);
    match e {
        _ if quantifier(e).is_some() => {
            if let (Some(_), Some(q)) = (var, quantifier(e)) {
                more(q.body);
            }
        }
        Expr::IndexAccess(i) => {
            let wanted = match var {
                Some(v) => {
                    is_the_name(&i.index, v)
                        || matches!(&*i.index, Expr::AsCast(c) if is_the_name(&c.expr, v))
                        || affine_in(&i.index, v).is_some()
                }
                None => !names_a_bound_variable(&i.index),
            };
            more(&i.base);
            more(&i.index);
            if wanted {
                out.push(((*i.base).clone(), (*i.index).clone()));
            }
        }
        Expr::BinaryOp(b) => {
            more(&b.lhs);
            more(&b.rhs);
        }
        Expr::RelationalOp(r) => {
            more(&r.lhs);
            more(&r.rhs);
        }
        Expr::LogicalOp(l) => {
            more(&l.lhs);
            more(&l.rhs);
        }
        Expr::UnaryOp(u) => more(&u.expr),
        Expr::AsCast(c) => more(&c.expr),
        Expr::MemberAccess(m) => more(&m.base),
        Expr::Borrow(b) => more(&b.expr),
        Expr::FunctionCall(c) => c.args.iter().for_each(more),
        _ => {}
    }
}

/// `(x, y)` when `fact` is `x == y` of two names, as the prover's `equal_value_facts` reads it.
pub(crate) fn equal_names(fact: &Expr) -> Option<(Expr, Expr)> {
    match fact {
        Expr::RelationalOp(r)
            if r.op == RelationalOp::Eq
                && matches!(&*r.lhs, Expr::Identifier(_))
                && matches!(&*r.rhs, Expr::Identifier(_)) =>
        {
            Some(((*r.lhs).clone(), (*r.rhs).clone()))
        }
        _ => None,
    }
}

/// `reads` with a read `y[i]` for each read `x[i]` and each `x == y` of `equal`. Equal values
/// have equal elements, so a range over `y` is about the elements that a copy `x` reads.
pub(crate) fn reads_of_equal_bases(
    reads: &[(Expr, Expr)],
    equal: &[(Expr, Expr)],
) -> Vec<(Expr, Expr)> {
    use crate::hir::prover::to_source;
    let mut out = reads.to_vec();
    let mut at = 0;
    while at < out.len() {
        let (base, index) = out[at].clone();
        for (x, y) in equal.iter().flat_map(|(x, y)| [(x, y), (y, x)]) {
            let read = (y.clone(), index.clone());
            if to_source(x) == to_source(&base) && !out.contains(&read) {
                out.push(read);
            }
        }
        at += 1;
    }
    out
}

fn names_a_bound_variable(e: &Expr) -> bool {
    let mut found = false;
    crate::syntax::visit_expr(e, &mut |x| {
        found |= matches!(x, Expr::Identifier(id) if id.name.as_ref().starts_with("$bound_"));
    });
    found
}

/// Whether `e` holds a range that the checker could not write out.
pub(crate) fn has_a_range(e: &Expr) -> bool {
    let mut found = false;
    crate::syntax::visit_expr(e, &mut |x| found |= quantifier(x).is_some());
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(n: &str) -> Expr {
        Expr::Identifier(IdentifierExpr::new(n.into(), Span::default()))
    }

    fn number(n: &str, ty: ElementType) -> Expr {
        Expr::Number(NumberExpr::new(n.to_string(), Some(ty), Span::default()))
    }

    fn compare(lhs: Expr, op: RelationalOp, rhs: Expr) -> Expr {
        Expr::RelationalOp(RelationalOpExpr {
            lhs: Box::new(lhs),
            op,
            rhs: Box::new(rhs),
            span: Span::default(),
            operand_ty: None,
        })
    }

    fn logical(lhs: Expr, op: LogicalOp, rhs: Expr) -> Expr {
        Expr::LogicalOp(LogicalOpExpr {
            lhs: Box::new(lhs),
            op,
            rhs: Box::new(rhs),
            span: Span::default(),
        })
    }

    /// The source of `e` after `decide`, or `true` and `false` for a value.
    fn decided(e: Expr) -> String {
        match decide(e) {
            Decided::Value(v) => v.to_string(),
            Decided::Open(e) => crate::hir::prover::to_source(&e).unwrap(),
        }
    }

    #[test]
    fn comparisons_of_two_numbers_decide_a_fact() {
        use LogicalOp::{And, Or};
        use RelationalOp::{Eq, Ge, Le, Lt, NotEq};
        let int = |n| number(n, ElementType::I64);
        let fact = || compare(name("r"), Eq, name("t"));
        // An instance at 5 after a write at 0, and after a write at 5.
        let guard = |w| compare(int("5"), Eq, int(w));
        assert_eq!(decided(logical(guard("0"), Or, fact())), "r == t");
        assert_eq!(decided(logical(guard("5"), Or, fact())), "true");
        // The range `0..128` holds 5 and not 200.
        let in_range = |k| {
            let at = compare(int("0"), Le, int(k));
            not(logical(at, And, compare(int(k), Lt, int("128"))))
        };
        assert_eq!(decided(logical(in_range("5"), Or, fact())), "r == t");
        assert_eq!(decided(logical(in_range("200"), Or, fact())), "true");
        assert_eq!(
            decided(logical(compare(int("3"), NotEq, int("3")), And, fact())),
            "false"
        );
        assert_eq!(
            decided(logical(compare(int("4"), Ge, int("4")), And, fact())),
            "r == t"
        );
        // A name or a float stays.
        let i_in_range = logical(compare(int("0"), Le, name("i")), And, fact());
        assert_eq!(decided(i_in_range), "(0 <= i) && (r == t)");
        let float = || number("1.0", ElementType::F32);
        assert_eq!(decided(compare(float(), Eq, float())), "1.0 == 1.0");
    }

    #[test]
    fn a_read_of_a_name_is_a_read_of_each_name_equal_to_it() {
        // `c == b` and `b == a`: the read `a[i]` is a read of `b[i]` and of `c[i]` too. The read
        // `d[j]` has no equal name.
        let reads = [(name("a"), name("i")), (name("d"), name("j"))];
        let equal = [(name("c"), name("b")), (name("b"), name("a"))];
        let out: Vec<(String, String)> = reads_of_equal_bases(&reads, &equal)
            .iter()
            .map(|(base, index)| {
                let source = |e| crate::hir::prover::to_source(e).unwrap();
                (source(base), source(index))
            })
            .collect();
        let expected = [("a", "i"), ("d", "j"), ("b", "i"), ("c", "i")];
        assert_eq!(out, expected.map(|(b, i)| (b.to_string(), i.to_string())));
    }
}
