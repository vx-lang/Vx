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
// for each number: `P(a) && P(a + 1) && ... && P(b - 1)`.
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

impl<'a> TypeChecker<'a> {
    /// `clause` with each `range(a, b).all(f)` and `range(a, b).any(f)` whose ends are
    /// constants written out for each number of the range. Any other is left as it is, and the
    /// prover cannot read it. A name for which `hides` is true, such as a parameter, hides
    /// a module `const` of that name.
    pub(crate) fn expand_range_quantifiers(
        &self,
        clause: &Expr,
        hides: &dyn Fn(&Symbol) -> bool,
    ) -> Expr {
        let mut left = MAX_RANGE_FACTS;
        self.expand_ranges_in(clause, hides, &mut left)
    }

    fn expand_ranges_in(
        &self,
        e: &Expr,
        hides: &dyn Fn(&Symbol) -> bool,
        left: &mut usize,
    ) -> Expr {
        match e {
            Expr::MethodCall(m) => self
                .expand_range_quantifier(m, hides, left)
                .unwrap_or_else(|| e.clone()),
            Expr::LogicalOp(l) => {
                let mut l = l.clone();
                l.lhs = Box::new(self.expand_ranges_in(&l.lhs, hides, left));
                l.rhs = Box::new(self.expand_ranges_in(&l.rhs, hides, left));
                Expr::LogicalOp(l)
            }
            Expr::RelationalOp(r) => {
                let mut r = r.clone();
                r.lhs = Box::new(self.expand_ranges_in(&r.lhs, hides, left));
                r.rhs = Box::new(self.expand_ranges_in(&r.rhs, hides, left));
                Expr::RelationalOp(r)
            }
            Expr::UnaryOp(u) => {
                let mut u = u.clone();
                u.expr = Box::new(self.expand_ranges_in(&u.expr, hides, left));
                Expr::UnaryOp(u)
            }
            _ => e.clone(),
        }
    }

    /// `range(a, b).all(| i : i64 | body)` as the `&&` of `body` for each `i` from `a` to
    /// `b - 1`, and `.any` as their `||`. `None` for any other method call, for ends that are
    /// not constants, and for a range with more numbers than `left`.
    fn expand_range_quantifier(
        &self,
        m: &MethodCallExpr,
        hides: &dyn Fn(&Symbol) -> bool,
        left: &mut usize,
    ) -> Option<Expr> {
        let op = match m.method_name.as_ref() {
            "all" => LogicalOp::And,
            "any" => LogicalOp::Or,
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
        let at = self.constant_range_end(&call.args[0], hides)?;
        let end = self.constant_range_end(&call.args[1], hides)?;
        let count = usize::try_from(end.saturating_sub(at).max(0)).ok()?;
        if count > *left {
            return None;
        }
        *left -= count;
        let mut facts = Vec::with_capacity(count);
        for value in at..end {
            let number = Expr::Number(NumberExpr {
                value: value.to_string().into(),
                ty: Some(ElementType::I64),
                span: f.span,
                written: None,
            });
            let fact = substitute_bound_name(&f.body, var, &number)?;
            facts.push(self.expand_ranges_in(&fact, hides, left));
        }
        Some(join(facts, op, m.span))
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
    fn constant_range_end(&self, e: &Expr, hides: &dyn Fn(&Symbol) -> bool) -> Option<i128> {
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

/// `e` with `value` in place of the name `var`. `None` when `e` has a kind of expression that
/// this does not walk and that names `var`, so that no copy of `var` stays behind.
fn substitute_bound_name(e: &Expr, var: &Symbol, value: &Expr) -> Option<Expr> {
    let sub = |x: &Expr| substitute_bound_name(x, var, value).map(Box::new);
    Some(match e {
        Expr::Identifier(id) if id.name == *var => value.clone(),
        Expr::Identifier(_) | Expr::Number(_) => e.clone(),
        Expr::BinaryOp(b) => {
            let mut b = b.clone();
            b.lhs = sub(&b.lhs)?;
            b.rhs = sub(&b.rhs)?;
            Expr::BinaryOp(b)
        }
        Expr::RelationalOp(r) => {
            let mut r = r.clone();
            r.lhs = sub(&r.lhs)?;
            r.rhs = sub(&r.rhs)?;
            Expr::RelationalOp(r)
        }
        Expr::LogicalOp(l) => {
            let mut l = l.clone();
            l.lhs = sub(&l.lhs)?;
            l.rhs = sub(&l.rhs)?;
            Expr::LogicalOp(l)
        }
        Expr::UnaryOp(u) => {
            let mut u = u.clone();
            u.expr = sub(&u.expr)?;
            Expr::UnaryOp(u)
        }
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
