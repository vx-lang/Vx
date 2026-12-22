//===- element_writes.rs - Vx Compiler ------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

//! The facts that stay true after a write to one element of a tensor, `a[i] = v` or
//! `a[i][j] = v`.

use super::range_quantifiers::{equal_names, has_a_range, quantifier};
use crate::hir::check::raw::{expr_mentions, no_fact};
use crate::hir::check_state::Fact;
use crate::hir::prover::{is_modelled, substitute_names, to_source};
use crate::hir::stmt::read_lost_invariant;
use crate::syntax::{
    ElementType, Expr, FunctionCallExpr, IdentifierExpr, IndexAccessExpr, LogicalOp, LogicalOpExpr,
    NumberExpr, RelationalOp, RelationalOpExpr, Span, Type, UnaryOp,
};
use std::collections::HashMap;

/// `fact` after the write `a[i] = ..`, or `None` when the fact must end. A read `a[t]` keeps its
/// value unless `t == i`, so the fact becomes `t == i || fact`. For the write `a[i][j] = ..`, a
/// read `a[s][t]` gives `s == i && t == j || fact`. In a range `$all(..)` or `$any(..)`, the guard
/// goes into the body, where `t` can name the number of the range. A fact that names `a` in
/// another way ends, as does a range under `!`. With `fields_stay`, a read of a field `a.f` stays
/// too, as a write of an element of a `Vec` keeps `v.len`.
pub(crate) fn after_a_write(fact: &Expr, a: &str, i: &[Expr], fields_stay: bool) -> Option<Expr> {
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
    let mut reads = Vec::new();
    if !only_element_reads(fact, a, i.len(), &mut reads, fields_stay) {
        return None;
    }
    let i_texts = i.iter().map(to_source).collect::<Option<Vec<_>>>()?;
    let mut seen = Vec::new();
    let mut guard: Option<Expr> = None;
    for t in reads {
        let texts = t.iter().map(to_source).collect::<Option<Vec<_>>>()?;
        // The fact reads the element that the write changes.
        if texts == i_texts {
            return None;
        }
        if seen.contains(&texts) {
            continue;
        }
        seen.push(texts);
        // Two numbers name one index when they are equal, and two indexes when they differ. So
        // the read is of another element when two numbers differ.
        let mut same: Option<Expr> = None;
        let mut another = false;
        for (t, i) in t.into_iter().zip(i) {
            if let (Some(t), Some(i)) = (number(&t), number(i)) {
                another |= t != i;
                continue;
            }
            let e = equal(t, i.clone());
            same = Some(match same {
                None => e,
                Some(s) => logical(s, LogicalOp::And, e),
            });
        }
        if another {
            continue;
        }
        // Each index is a number that is equal to the number of the write.
        let same = same?;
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

/// The indexes of `e` when it reads `a` by indexes only: `[i, j]` for `a[i][j]`.
fn indexes_into<'e>(e: &'e Expr, a: &str) -> Option<Vec<&'e Expr>> {
    let mut indexes = Vec::new();
    let mut base = e;
    while let Expr::IndexAccess(i) = base {
        indexes.push(&*i.index);
        base = &i.base;
    }
    let reads_a = matches!(base, Expr::Identifier(b) if b.name.as_ref() == a);
    indexes.reverse();
    (reads_a && !indexes.is_empty()).then_some(indexes)
}

/// Pushes the indexes of each read of an element of `a` onto `reads`, as `[s, t]` for `a[s][t]`.
/// An element has `rank` indexes. Returns `false` when `e` names `a` in another way, as `f(a)`,
/// `a[a[0]]` and the row `a[s]` of a tensor with two dimensions do. With `fields_stay`, the value
/// of a field `a.f` is not such a name. A read behind the field, as in `a.f[0]` or `a.f.g`, is.
fn only_element_reads(
    e: &Expr,
    a: &str,
    rank: usize,
    reads: &mut Vec<Vec<Expr>>,
    fields_stay: bool,
) -> bool {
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
    if let Some(indexes) = indexes_into(e, a) {
        if indexes.len() != rank || indexes.iter().any(|t| expr_mentions(t, a)) {
            return false;
        }
        reads.push(indexes.into_iter().cloned().collect());
        return true;
    }
    let mut each = |x: &Expr| only_element_reads(x, a, rank, reads, fields_stay);
    match e {
        Expr::MemberAccess(m)
            if fields_stay && matches!(&*m.base, Expr::Identifier(b) if b.name.as_ref() == a) =>
        {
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
    let mut reads = Vec::new();
    only_element_reads(e, a, 1, &mut reads, true) && reads.is_empty()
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

/// The fact `x == y` about two tensors, one of which is `a`, as a fact about each element:
/// `$all(0, n, k, x[k] == y[k])`, with a range in a range for two dimensions. The write rule
/// then keeps each element that a write to `a` does not change. `None` unless both tensors have
/// one integer or `bool` element type and one shape of numbers. A float element can be a NaN,
/// which `==` does not find equal to itself.
fn equal_tensors_as_elements<'t>(
    fact: &Expr,
    a: &str,
    type_of: &dyn Fn(&str) -> Option<&'t Type>,
) -> Option<Expr> {
    let (Expr::Identifier(x), Expr::Identifier(y)) = equal_names(fact)? else {
        return None;
    };
    if x.name.as_ref() != a && y.name.as_ref() != a {
        return None;
    }
    let shape = |name: &str| match type_of(name)? {
        Type::Tensor(element, dims, _) if element.int_bits().is_some() => {
            let lengths = dims.iter().map(|d| match d.as_static()? {
                Expr::Number(n) => n.value.parse::<i64>().ok(),
                _ => None,
            });
            Some((element, lengths.collect::<Option<Vec<_>>>()?))
        }
        _ => None,
    };
    let (element, lengths) = shape(x.name.as_ref())?;
    let (other_element, other_lengths) = shape(y.name.as_ref())?;
    // A proof writes a range out two levels deep, so a third would give no fact.
    if element != other_element || lengths != other_lengths || lengths.len() > 2 {
        return None;
    }
    let span = Span::default();
    let name = |axis: usize| {
        Expr::Identifier(IdentifierExpr::new(
            format!("$bound_element_{axis}").into(),
            span,
        ))
    };
    let element = |tensor: &IdentifierExpr| {
        (0..lengths.len()).fold(Expr::Identifier(tensor.clone()), |base, axis| {
            Expr::IndexAccess(IndexAccessExpr::new(
                Box::new(base),
                Box::new(name(axis)),
                span,
            ))
        })
    };
    let number =
        |n: i64| Expr::Number(NumberExpr::new(n.to_string(), Some(ElementType::I64), span));
    let mut fact = equal(element(&x), element(&y));
    for (axis, n) in lengths.iter().enumerate().rev() {
        let args = vec![number(0), number(*n), name(axis), fact];
        fact = Expr::FunctionCall(FunctionCallExpr::by_the_compiler("$all".into(), args, span));
    }
    Some(fact)
}

/// The number of dimensions of the tensor `ty`, or of the tensor that it refers to.
fn rank(ty: &Type) -> Option<usize> {
    match ty {
        Type::Tensor(_, dims, _) => Some(dims.len()),
        Type::Borrow { inner, .. } | Type::Ref(inner, _) => rank(inner),
        _ => None,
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
    /// Before the write `place = value`, where `place` is an element `a[i]` or `a[i][j]` of a
    /// tensor: changes each fact about `a` to the form that stays true after the write. Returns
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
        let mut base = place;
        while let Expr::IndexAccess(access) = base {
            base = &access.base;
        }
        let Expr::Identifier(base) = base else {
            return None;
        };
        let indexes: Vec<Expr> = indexes_into(place, base.name.as_ref())?
            .into_iter()
            .cloned()
            .collect();
        if self.lookup(base.name.as_ref()).and_then(|(t, _)| rank(t)) != Some(indexes.len()) {
            return None;
        }
        self.keep_facts_over_a_write_to(&base.name, &indexes, ty, value, value_is_known, false)
    }

    /// As `keep_facts_over_an_element_write`, for the write `a[index[0]][index[1]].. = value` of
    /// an element of type `ty`. With `fields_stay`, each fact about a field of `a` stays, because
    /// the write changes only the element.
    pub(crate) fn keep_facts_over_a_write_to(
        &mut self,
        base: &crate::symbol::Symbol,
        index: &[Expr],
        ty: &Type,
        value: &Expr,
        value_is_known: bool,
        fields_stay: bool,
    ) -> Option<Option<Expr>> {
        let a = base.as_ref();
        // A change inside a call ends the facts after the call, which would end these facts too.
        if !self.fact_change_frames.is_empty()
            || !index
                .iter()
                .all(|i| is_a_plain_index(i) && is_modelled(i) && !expr_mentions(i, a))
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
            && only_element_reads(value, a, index.len(), &mut reads, fields_stay);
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
        let scopes = &self.scopes;
        let type_of = |name: &str| {
            scopes
                .iter()
                .rev()
                .find_map(|s| s.get(name))
                .map(|(t, _)| t)
        };
        self.consteval.constraints.rewrite_naming(a, |fact| {
            if !fact.mentions(a) {
                return None;
            }
            let elements = equal_tensors_as_elements(fact, a, &type_of);
            let fact: &Expr = elements.as_ref().unwrap_or(fact);
            if let Some(before) = &before {
                if read_lost_invariant(fact).is_none()
                    && only_element_reads(fact, a, index.len(), &mut Vec::new(), false)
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
        let place = index.iter().fold(
            Expr::Identifier(IdentifierExpr::new(base.clone(), Span::default())),
            |place, i| {
                Expr::IndexAccess(crate::syntax::IndexAccessExpr::new(
                    Box::new(place),
                    Box::new(i.clone()),
                    Span::default(),
                ))
            },
        );
        Some(known.then(|| equal(place, value)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::syntax::Dim;

    fn tensor(element: ElementType, lengths: &[i64]) -> Type {
        let dims = lengths
            .iter()
            .map(|n| {
                Dim::Static(Expr::Number(NumberExpr::new(
                    n.to_string(),
                    None,
                    Span::default(),
                )))
            })
            .collect();
        Type::Tensor(element, dims, None)
    }

    fn name(n: &str) -> Expr {
        Expr::Identifier(IdentifierExpr::new(n.into(), Span::default()))
    }

    #[test]
    fn two_equal_tensors_of_one_shape_of_integers_have_equal_elements() {
        let types = HashMap::from([
            ("r", tensor(ElementType::I64, &[4])),
            ("t", tensor(ElementType::I64, &[4])),
            ("m", tensor(ElementType::I64, &[2, 3])),
            ("n", tensor(ElementType::I64, &[2, 3])),
        ]);
        let type_of = |n: &str| types.get(n);
        let as_elements =
            |x: &str, y: &str| equal_tensors_as_elements(&equal(name(x), name(y)), x, &type_of);
        let fact = as_elements("r", "t").expect("two tensors of one shape");
        let q = quantifier(&fact).expect("a range");
        assert_eq!(
            (to_source(q.at), to_source(q.end), q.var.as_ref()),
            (Some("0".into()), Some("4".into()), "$bound_element_0")
        );
        assert_eq!(
            to_source(q.body).as_deref(),
            Some("r[$bound_element_0] == t[$bound_element_0]")
        );
        // Each name ranges over the length of its own dimension.
        let fact = as_elements("m", "n").expect("two tensors of one shape");
        let rows = quantifier(&fact).expect("a range of rows");
        let columns = quantifier(rows.body).expect("a range of columns");
        assert_eq!(
            [rows.var.as_ref(), columns.var.as_ref()],
            ["$bound_element_0", "$bound_element_1"]
        );
        assert_eq!(
            [to_source(rows.end), to_source(columns.end)],
            [Some("2".into()), Some("3".into())]
        );
        assert_eq!(
            to_source(columns.body).as_deref(),
            Some("m[$bound_element_0][$bound_element_1] == n[$bound_element_0][$bound_element_1]")
        );
    }

    #[test]
    fn other_tensors_give_no_facts_about_elements() {
        let types = HashMap::from([
            ("r", tensor(ElementType::I64, &[4])),
            ("t", tensor(ElementType::I64, &[4])),
            ("u", tensor(ElementType::I64, &[5])),
            ("w", tensor(ElementType::I32, &[4])),
            ("f", tensor(ElementType::F32, &[4])),
            ("g", tensor(ElementType::F32, &[4])),
            ("c", tensor(ElementType::I64, &[2, 2, 2])),
            ("d", tensor(ElementType::I64, &[2, 2, 2])),
        ]);
        let type_of = |n: &str| types.get(n);
        let as_elements = |x: &str, y: &str, written: &str| {
            equal_tensors_as_elements(&equal(name(x), name(y)), written, &type_of)
        };
        assert!(as_elements("r", "u", "r").is_none(), "two lengths");
        assert!(as_elements("r", "w", "r").is_none(), "two element types");
        assert!(as_elements("f", "g", "f").is_none(), "floats");
        assert!(as_elements("c", "d", "c").is_none(), "three dimensions");
        assert!(
            as_elements("r", "t", "u").is_none(),
            "a write to another tensor"
        );
        assert!(as_elements("r", "q", "r").is_none(), "a name with no type");
    }
}
