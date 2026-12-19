//===- element_writes.rs - Vx Compiler ------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

//! The facts that stay true after a write to one element of a tensor, `a[i] = v`.

use super::range_quantifiers::{has_a_range, quantifier};
use crate::hir::check::raw::{expr_mentions, no_fact};
use crate::hir::check_state::Fact;
use crate::hir::prover::{is_modelled, substitute_names, to_source};
use crate::hir::stmt::read_lost_invariant;
use crate::syntax::{
    ElementType, Expr, IdentifierExpr, LogicalOp, LogicalOpExpr, RelationalOp, RelationalOpExpr,
    Span, Type, UnaryOp,
};
use std::collections::HashMap;

/// `fact` after the write `a[i] = ..`, or `None` when the fact must end. A read `a[t]` keeps its
/// value unless `t == i`, so the fact becomes `t == i || fact`. In a range `$all(..)` or
/// `$any(..)`, the guard goes into the body, where `t` can name the number of the range. A fact
/// that names `a` in another way ends, as does a range under `!`. With `fields_stay`, a read of
/// a field `a.f` stays too, as a write of an element of a `Vec` keeps `v.len`.
pub(crate) fn after_a_write(fact: &Expr, a: &str, i: &Expr, fields_stay: bool) -> Option<Expr> {
    if !expr_mentions(fact, a) {
        return Some(fact.clone());
    }
    if let Some(q) = quantifier(fact) {
        if expr_mentions(q.at, a) || expr_mentions(q.end, a) {
            return None;
        }
        let body = after_a_write(q.body, a, i, fields_stay)?;
        let mut fact = fact.clone();
        if let Expr::FunctionCall(c) = &mut fact {
            c.args[3] = body;
        }
        return Some(fact);
    }
    if let Expr::LogicalOp(l) = fact {
        let lhs = after_a_write(&l.lhs, a, i, fields_stay);
        let rhs = after_a_write(&l.rhs, a, i, fields_stay);
        return match (&l.op, lhs, rhs) {
            (op, Some(lhs), Some(rhs)) => Some(logical(lhs, op.clone(), rhs)),
            (LogicalOp::And, Some(one), None) | (LogicalOp::And, None, Some(one)) => Some(one),
            _ => None,
        };
    }
    if has_a_range(fact) {
        return None;
    }
    let mut indexes = Vec::new();
    if !only_element_reads(fact, a, &mut indexes, fields_stay) {
        return None;
    }
    let i_text = to_source(i)?;
    let mut texts = Vec::new();
    let mut guard: Option<Expr> = None;
    for t in indexes {
        let text = to_source(&t)?;
        // The fact reads the element that the write changes.
        if text == i_text {
            return None;
        }
        if texts.contains(&text) {
            continue;
        }
        texts.push(text);
        // Two numbers name one element when they are equal, and two elements when they differ.
        if let (Some(t), Some(i)) = (number(&t), number(i)) {
            if t == i {
                return None;
            }
            continue;
        }
        let same = equal(t, i.clone());
        guard = Some(match guard {
            None => same,
            Some(g) => logical(g, LogicalOp::Or, same),
        });
    }
    Some(match guard {
        Some(g) => logical(g, LogicalOp::Or, fact.clone()),
        None => fact.clone(),
    })
}

/// The value of the number `e`, written in decimal digits only.
fn number(e: &Expr) -> Option<u128> {
    match e {
        Expr::Number(n) => n.value.parse().ok(),
        _ => None,
    }
}

/// Pushes the index of each read `a[t]` of `e` onto `indexes`. Returns `false` when `e` names `a`
/// in another way, as `f(a)` and `a[a[0]]` do. With `fields_stay`, the value of a field `a.f` is
/// not such a name. A read behind the field, as in `a.f[0]` or `a.f.g`, is.
fn only_element_reads(e: &Expr, a: &str, indexes: &mut Vec<Expr>, fields_stay: bool) -> bool {
    let is_a_field = |x: &Expr| {
        fields_stay
            && matches!(x, Expr::MemberAccess(m)
                if matches!(&*m.base, Expr::Identifier(b) if b.name.as_ref() == a))
    };
    let reads_behind_a_field = match e {
        Expr::IndexAccess(i) => is_a_field(&i.base),
        Expr::MemberAccess(m) => is_a_field(&m.base),
        _ => false,
    };
    if reads_behind_a_field {
        return false;
    }
    let mut each = |x: &Expr| only_element_reads(x, a, indexes, fields_stay);
    match e {
        Expr::MemberAccess(m)
            if fields_stay && matches!(&*m.base, Expr::Identifier(b) if b.name.as_ref() == a) =>
        {
            true
        }
        Expr::IndexAccess(i) if matches!(&*i.base, Expr::Identifier(b) if b.name.as_ref() == a) => {
            if expr_mentions(&i.index, a) {
                return false;
            }
            indexes.push((*i.index).clone());
            true
        }
        Expr::Identifier(id) => id.name.as_ref() != a,
        Expr::Number(_) => true,
        Expr::FunctionCall(c) => c.args.iter().all(each),
        Expr::AsCast(c) => each(&c.expr),
        Expr::BinaryOp(b) => each(&b.lhs) && each(&b.rhs),
        Expr::RelationalOp(r) => each(&r.lhs) && each(&r.rhs),
        Expr::LogicalOp(l) => each(&l.lhs) && each(&l.rhs),
        Expr::UnaryOp(u) => each(&u.expr),
        Expr::MemberAccess(m) => each(&m.base),
        Expr::IndexAccess(i) => each(&i.base) && each(&i.index),
        e => !expr_mentions(e, a),
    }
}

/// Whether `e` reads `a` only as the values of its fields, such as `a.len`.
pub(crate) fn reads_only_the_fields_of(e: &Expr, a: &str) -> bool {
    let mut indexes = Vec::new();
    only_element_reads(e, a, &mut indexes, true) && indexes.is_empty()
}

/// Whether the index `e` of a write reads only variables, numbers and arithmetic, so that the
/// facts can name it again after the write.
fn is_a_plain_index(e: &Expr) -> bool {
    match e {
        Expr::Number(_) | Expr::Identifier(_) => true,
        Expr::AsCast(c) => is_a_plain_index(&c.expr),
        Expr::BinaryOp(b) => is_a_plain_index(&b.lhs) && is_a_plain_index(&b.rhs),
        Expr::UnaryOp(u) => u.op == UnaryOp::Neg && is_a_plain_index(&u.expr),
        Expr::MemberAccess(m) => is_a_plain_index(&m.base),
        Expr::IndexAccess(i) => is_a_plain_index(&i.base) && is_a_plain_index(&i.index),
        _ => false,
    }
}

/// Whether `ty` is a tensor with one dimension, or a reference to one.
fn has_one_dimension(ty: &Type) -> bool {
    match ty {
        Type::Tensor(_, dims, _) => dims.len() == 1,
        Type::Borrow { inner, .. } | Type::Ref(inner, _) => has_one_dimension(inner),
        _ => false,
    }
}

pub(crate) fn equal(lhs: Expr, rhs: Expr) -> Expr {
    Expr::RelationalOp(RelationalOpExpr {
        lhs: Box::new(lhs),
        op: RelationalOp::Eq,
        rhs: Box::new(rhs),
        span: Span::default(),
        operand_ty: None,
    })
}

pub(crate) fn logical(lhs: Expr, op: LogicalOp, rhs: Expr) -> Expr {
    Expr::LogicalOp(LogicalOpExpr {
        lhs: Box::new(lhs),
        op,
        rhs: Box::new(rhs),
        span: Span::default(),
    })
}

impl crate::hir::TypeChecker<'_> {
    /// Before the write `place = value`, where `place` is an element `a[i]` of a tensor with one
    /// dimension: changes each fact about `a` to the form that stays true after the write. Returns
    /// the fact `a[i] == value`, with `$tensor_N` for each `a` that `value` reads, or `None` inside
    /// when the prover cannot read it. Returns `None` when the write must end each fact about `a`,
    /// as other writes do.
    pub(crate) fn keep_facts_over_an_element_write(
        &mut self,
        place: &Expr,
        ty: &Type,
        value: &Expr,
        value_is_known: bool,
    ) -> Option<Option<Expr>> {
        let Expr::IndexAccess(access) = place else {
            return None;
        };
        let Expr::Identifier(base) = &*access.base else {
            return None;
        };
        if !self
            .lookup(base.name.as_ref())
            .is_some_and(|(t, _)| has_one_dimension(t))
        {
            return None;
        }
        self.keep_facts_over_a_write_to(&base.name, &access.index, ty, value, value_is_known, false)
    }

    /// As `keep_facts_over_an_element_write`, for the write `a[index] = value` of an element of
    /// type `ty`. With `fields_stay`, each fact about a field of `a` stays, because the write
    /// changes only the element.
    pub(crate) fn keep_facts_over_a_write_to(
        &mut self,
        base: &crate::symbol::Symbol,
        index: &Expr,
        ty: &Type,
        value: &Expr,
        value_is_known: bool,
        fields_stay: bool,
    ) -> Option<Option<Expr>> {
        let a = base.as_ref();
        // A change inside a call ends the facts after the call, which would end these facts too.
        if !self.fact_change_frames.is_empty()
            || !is_a_plain_index(index)
            || !is_modelled(index)
            || expr_mentions(index, a)
        {
            return None;
        }
        self.pointer_facts.forget(a);
        let int = match ty {
            Type::Scalar(e) if e.int_bits().is_some() && *e != ElementType::Bool => Some(e),
            _ => None,
        };
        let mut reads = Vec::new();
        let known = int.is_some()
            && value_is_known
            && is_modelled(value)
            && only_element_reads(value, a, &mut reads, fields_stay);
        // A value that reads `a`, as in `a[i] = a[i] + 1`, reads it before the write. So that
        // tensor gets a new name, `$tensor_N`, and each fact about `a` gets a copy about it.
        let before = match int {
            Some(int) if known && !reads.is_empty() => {
                let name = format!("$tensor_{}", self.tensor_values.len());
                self.tensor_values.push(int.clone());
                let name = Expr::Identifier(IdentifierExpr::new(name.into(), Span::default()));
                Some(HashMap::from([(base.clone(), name)]))
            }
            _ => None,
        };
        let mut copies = Vec::new();
        let ended = Fact::new(no_fact());
        self.consteval.constraints.rewrite_naming(a, |fact| {
            if !fact.mentions(a) {
                return None;
            }
            if let Some(before) = &before {
                if read_lost_invariant(fact).is_none()
                    && only_element_reads(fact, a, &mut Vec::new(), false)
                {
                    copies.push(substitute_names(fact, before));
                }
            }
            Some(
                after_a_write(fact, a, index, fields_stay).map_or_else(|| ended.clone(), Fact::new),
            )
        });
        self.consteval.add_facts(copies);
        let value = match &before {
            Some(before) => substitute_names(value, before),
            None => value.clone(),
        };
        let place = Expr::IndexAccess(crate::syntax::IndexAccessExpr::new(
            Box::new(Expr::Identifier(IdentifierExpr::new(
                base.clone(),
                Span::default(),
            ))),
            Box::new(index.clone()),
            Span::default(),
        ));
        Some(known.then(|| equal(place, value)))
    }
}
