//===- check submodule - Vx Compiler ----------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tier 2 of `docs/discussions/borrow_disjoint_ranges.md`: the checker shows that two places
// such as `q[j]` and the rows `0..4` of a view share no row, from the facts that the prover
// knows at that point of the program. It uses each fact of the form `x + c <= y + d` between
// integer variables, and finds the bounds with a shortest-path search.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use crate::hir::places::{End, Interval, Term};
use crate::hir::prover::Var;
use std::collections::HashMap;

/// `x - y <= c`, where each of `x` and `y` is a variable or the number 0.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Atom {
    x: usize,
    y: usize,
    c: i128,
}

/// A side of a comparison: a variable plus a number, or a number.
type Linear<'e> = (Option<&'e IdentifierExpr>, i128);

/// The facts `x - y <= c` that hold at one point of the program. Node 0 is the number 0. Each
/// variable has a node of its own, also one that a variable of its name hides.
struct DifferenceFacts {
    nodes: HashMap<Var, usize>,
    types: Vec<Option<ElementType>>,
    atoms: Vec<Atom>,
}

/// The smallest and largest value of an integer type of at most 64 bits. Sums of wider values
/// need more than an `i128`, so the facts leave those types out.
fn int_bounds(ty: &ElementType) -> Option<(i128, i128)> {
    let bits = ty
        .int_bits()
        .filter(|&b| *ty != ElementType::Bool && b <= 64)?;
    Some(match ty.is_signed_int() {
        true => (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1),
        false => (0, (1i128 << bits) - 1),
    })
}

/// A number, such as `4` or `-4`.
fn number(e: &Expr) -> Option<i128> {
    match e {
        Expr::Number(n) => n.value.parse::<i128>().ok(),
        Expr::UnaryOp(u) if u.op == UnaryOp::Neg => match &*u.expr {
            Expr::Number(n) => n.value.parse::<i128>().ok()?.checked_neg(),
            _ => None,
        },
        _ => None,
    }
}

/// A variable.
fn var(e: &Expr) -> Option<&IdentifierExpr> {
    match e {
        Expr::Identifier(id) => Some(id),
        _ => None,
    }
}

/// `e` as a variable plus a number, or as a number. A sum of two variables is not of this form.
fn linear(e: &Expr) -> Option<Linear<'_>> {
    if let Some(n) = number(e) {
        return Some((None, n));
    }
    if let Some(v) = var(e) {
        return Some((Some(v), 0));
    }
    let Expr::BinaryOp(b) = e else {
        return None;
    };
    match b.op {
        BinaryOp::Add => match (var(&b.lhs), number(&b.rhs)) {
            (Some(v), Some(n)) => Some((Some(v), n)),
            _ => Some((Some(var(&b.rhs)?), number(&b.lhs)?)),
        },
        BinaryOp::Sub => Some((Some(var(&b.lhs)?), number(&b.rhs)?.checked_neg()?)),
        _ => None,
    }
}

/// The relation that holds when `op` does not.
fn negated(op: &RelationalOp) -> RelationalOp {
    match op {
        RelationalOp::Eq => RelationalOp::NotEq,
        RelationalOp::NotEq => RelationalOp::Eq,
        RelationalOp::Lt => RelationalOp::Ge,
        RelationalOp::Ge => RelationalOp::Lt,
        RelationalOp::Gt => RelationalOp::Le,
        RelationalOp::Le => RelationalOp::Gt,
    }
}

impl DifferenceFacts {
    fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            types: vec![None],
            atoms: Vec::new(),
        }
    }

    /// The node of the variable `var`, of the integer type `ty`. A new node gets the bounds of
    /// its type as facts.
    fn node(&mut self, var: Var, ty: ElementType) -> usize {
        if let Some(&n) = self.nodes.get(&var) {
            return n;
        }
        let n = self.types.len();
        self.nodes.insert(var, n);
        let bounds = int_bounds(&ty);
        self.types.push(Some(ty));
        if let Some((lo, hi)) = bounds {
            self.atoms.push(Atom { x: n, y: 0, c: hi });
            self.atoms.push(Atom { x: 0, y: n, c: -lo });
        }
        n
    }

    /// The smallest sum of the `c` of a chain of facts from `y` to each node, or `None` when the
    /// facts contradict each other. Bellman-Ford: the graphs are small.
    fn distances_from(&self, y: usize) -> Option<Vec<Option<i128>>> {
        let mut dist: Vec<Option<i128>> = vec![None; self.types.len()];
        dist[y] = Some(0);
        for round in 0..=self.types.len() {
            let mut changed = false;
            for a in &self.atoms {
                let Some(d) = dist[a.y] else { continue };
                let through = d.saturating_add(a.c);
                if dist[a.x].is_none_or(|old| through < old) {
                    dist[a.x] = Some(through);
                    changed = true;
                }
            }
            if !changed {
                return Some(dist);
            }
            if round == self.types.len() {
                return None;
            }
        }
        None
    }

    /// Whether the facts show `x - y <= c`. Facts that contradict each other show nothing.
    fn shows(&self, x: usize, y: usize, c: i128) -> bool {
        if x == y {
            return 0 <= c;
        }
        self.distances_from(y)
            .and_then(|dist| dist[x])
            .is_some_and(|d| d <= c)
    }

    /// Whether `x + offset` gives the same value in the program as in the integers. A `usize`
    /// sum stops the program when it overflows, so it never gives another value.
    fn exact(&self, x: usize, offset: i128) -> bool {
        let Some(ty) = &self.types[x] else {
            return false;
        };
        if offset == 0 || *ty == ElementType::USize {
            return true;
        }
        let Some((lo, hi)) = int_bounds(ty) else {
            return false;
        };
        match offset > 0 {
            true => self.shows(x, 0, hi - offset),
            false => self.shows(0, x, offset - lo),
        }
    }
}

impl TypeChecker<'_> {
    /// With the index checks, the default, the program stops at `q[a..b]` unless
    /// `0 <= a <= b <= rows`. So the code after it can use these facts. A GPU kernel has no checks, so only CPU code gets
    /// them. `base` is the type of `q`.
    pub(crate) fn add_facts_of_a_range_check(&mut self, base: &Type, index: &Expr) {
        let checked = self.worker.global.bounds_checks
            && self.active_topology == Topology::CPU
            && !self.speculating
            && self.consteval.comptime_depth == 0
            && self.consteval.code_that_may_not_run_depth == 0;
        let base = match base {
            Type::Borrow { inner, .. } => inner,
            other => other,
        };
        let (Type::Tensor(_, dims, _), Expr::Range(range), true) = (base, index, checked) else {
            return;
        };
        let (Some(a), Some(b)) = (linear(&range.start), linear(&range.end)) else {
            return;
        };
        // The type of the ends, from the variables that they name.
        let mut types = [a.0, b.0]
            .into_iter()
            .flatten()
            .map(|id| match self.type_of_local(id) {
                Some(Type::Scalar(e)) => Some(e.clone()),
                _ => None,
            });
        let Some(Some(ty)) = types.next() else {
            return;
        };
        if types.any(|other| other.as_ref() != Some(&ty)) {
            return;
        }
        let Some((_, max)) = int_bounds(&ty) else {
            return;
        };
        // The check allows `b - a` rows from `a`. So `b` is `a` plus that number of rows only
        // where `rows` fits in the type of the ends.
        let rows = match dims.first() {
            Some(Dim::Static(Expr::Number(n))) => n.value.parse::<i128>().ok(),
            _ => None,
        };
        if rows.unwrap_or(i64::MAX as i128) > max {
            return;
        }
        // Each fact has the form `x >= y`. The check of an index `q[j]` reads a fact `j <= n` as
        // a bound on `j`. But `q[0..j]` allows `j == rows`, so it must not stop `q[j]` from
        // compiling.
        let number = |n: i128| Expr::Number(NumberExpr::new(n.to_string(), None, Span::default()));
        let at_least = |lhs: Expr, rhs: Expr| {
            Expr::RelationalOp(RelationalOpExpr {
                lhs: Box::new(lhs),
                op: RelationalOp::Ge,
                rhs: Box::new(rhs),
                span: Span::default(),
                operand_ty: None,
            })
        };
        let (a, b) = ((*range.start).clone(), (*range.end).clone());
        self.add_fact(at_least(a.clone(), number(0)));
        self.add_fact(at_least(b.clone(), a));
        if let Some(rows) = rows {
            self.add_fact(at_least(number(rows), b));
        }
    }

    /// Whether `new`, a place that the program uses or borrows now, and `held`, the place of a
    /// live borrow of the same variable, can share memory. A row that a variable gives, as in
    /// `q[j]`, uses the facts known here.
    pub(crate) fn places_may_alias(&self, new: &[String], held: &[String]) -> bool {
        let terms: Vec<Term<'_>> = crate::hir::places::terms(new)
            .into_iter()
            .chain(crate::hir::places::terms(held))
            .collect();
        if terms.is_empty() {
            return crate::hir::places::paths_may_alias(new, held);
        }
        let facts = self.difference_facts(&terms);
        // Two ranges are apart when each has its start at or before its end, and one ends at or
        // before the start of the other. A range with no check of its ends can have them the
        // other way round.
        let disjoint = |a: Interval<'_>, b: Interval<'_>| match (
            self.interval_ends(&facts, a),
            self.interval_ends(&facts, b),
        ) {
            (Some((s1, e1)), Some((s2, e2))) => {
                let le = |(x, a): (usize, i128), (y, b): (usize, i128)| facts.shows(x, y, b - a);
                le(s1, e1) && le(s2, e2) && (le(e1, s2) || le(e2, s1))
            }
            _ => false,
        };
        crate::hir::places::paths_may_alias_with(new, held, &disjoint)
    }

    /// The integer type of the variable `var` that the facts name: a variable in scope, also a
    /// hidden one, or a value that a change or the end of a scope renamed.
    fn integer_type_in_facts(&self, var: &Var) -> Option<ElementType> {
        let ty = match self.type_of_local(&var.as_use()) {
            Some(Type::Scalar(e)) => e,
            Some(_) => return None,
            None => self.old_values.type_of(&var.name)?,
        };
        int_bounds(ty).map(|_| ty.clone())
    }

    /// The facts known here, with a node for each variable in `terms`.
    fn difference_facts(&self, terms: &[Term<'_>]) -> DifferenceFacts {
        let mut facts = DifferenceFacts::new();
        for t in terms {
            let var = term_var(t);
            if let Some(ty) = self.integer_type_in_facts(&var) {
                facts.node(var, ty);
            }
        }
        // A fact about `x + c` with `c` not 0 is about the value that the program computed. It
        // says the same about `x` only where `x + c` does not wrap. So it waits until the other
        // facts show that.
        let mut waiting: Vec<(Atom, Vec<(usize, i128)>)> = Vec::new();
        for fact in self.consteval.constraints.iter() {
            self.add_atoms(&mut facts, fact, true, &mut waiting);
        }
        loop {
            let before = waiting.len();
            let mut i = 0;
            while i < waiting.len() {
                if waiting[i].1.iter().all(|&(x, c)| facts.exact(x, c)) {
                    let (atom, _) = waiting.swap_remove(i);
                    facts.atoms.push(atom);
                } else {
                    i += 1;
                }
            }
            if waiting.len() == before {
                break;
            }
        }
        facts
    }

    /// Adds the facts `x - y <= c` that `e` gives when it is true, or when it is false if
    /// `holds` is false.
    fn add_atoms(
        &self,
        facts: &mut DifferenceFacts,
        e: &Expr,
        holds: bool,
        waiting: &mut Vec<(Atom, Vec<(usize, i128)>)>,
    ) {
        match e {
            Expr::UnaryOp(u) if u.op == UnaryOp::Not => {
                self.add_atoms(facts, &u.expr, !holds, waiting)
            }
            Expr::LogicalOp(l) if (l.op == LogicalOp::And) == holds => {
                self.add_atoms(facts, &l.lhs, holds, waiting);
                self.add_atoms(facts, &l.rhs, holds, waiting);
            }
            Expr::RelationalOp(r) => {
                let op = if holds { r.op.clone() } else { negated(&r.op) };
                let (Some(lhs), Some(rhs)) = (linear(&r.lhs), linear(&r.rhs)) else {
                    return;
                };
                let mut side = |(id, offset): Linear<'_>| -> Option<(usize, i128)> {
                    let Some(id) = id else {
                        return Some((0, offset));
                    };
                    let var = Var::of(id);
                    let ty = self.integer_type_in_facts(&var)?;
                    Some((facts.node(var, ty), offset))
                };
                let (Some((x, a)), Some((y, b))) = (side(lhs), side(rhs)) else {
                    return;
                };
                if x == 0 && y == 0 {
                    return;
                }
                // `x + a OP y + b`.
                let atoms = match op {
                    RelationalOp::Le => vec![(x, y, b - a)],
                    RelationalOp::Lt => vec![(x, y, b - a - 1)],
                    RelationalOp::Ge => vec![(y, x, a - b)],
                    RelationalOp::Gt => vec![(y, x, a - b - 1)],
                    RelationalOp::Eq => vec![(x, y, b - a), (y, x, a - b)],
                    RelationalOp::NotEq => vec![],
                };
                let sums: Vec<(usize, i128)> = [(x, a), (y, b)]
                    .into_iter()
                    .filter(|&(n, c)| n != 0 && c != 0)
                    .collect();
                for (x, y, c) in atoms {
                    let atom = Atom { x, y, c };
                    match sums.is_empty() {
                        true => facts.atoms.push(atom),
                        false => waiting.push((atom, sums.clone())),
                    }
                }
            }
            _ => {}
        }
    }

    /// The start and the end of `interval` as a node and a number, or `None` when the facts
    /// cannot speak about it.
    fn interval_ends(
        &self,
        facts: &DifferenceFacts,
        interval: Interval<'_>,
    ) -> Option<((usize, i128), (usize, i128))> {
        let end = |e: End<'_>| match e {
            End::Number(n) => Some((0, n)),
            End::Term(t) => self.term_value(facts, t),
        };
        match interval {
            Interval::Rows { start, end } => Some(((0, start), (0, end))),
            Interval::Row(t) => {
                let (x, c) = self.term_value(facts, t)?;
                Some(((x, c), (x, c.checked_add(1)?)))
            }
            Interval::Span { start, end: last } => Some((end(start)?, end(last)?)),
        }
    }

    /// The term `t` as a node and a number, or `None` when the facts cannot speak about it. The
    /// term must name a variable that cannot change. Otherwise the facts here are about another
    /// value. A sum must not wrap.
    fn term_value(&self, facts: &DifferenceFacts, t: Term<'_>) -> Option<(usize, i128)> {
        if self.is_mutable_local(LocalId(t.local)) {
            return None;
        }
        let &x = facts.nodes.get(&term_var(&t))?;
        facts.exact(x, t.offset).then_some((x, t.offset))
    }
}

/// The variable of the term `t`.
fn term_var(t: &Term<'_>) -> Var {
    Var {
        name: t.name.into(),
        local: Some(LocalId(t.local)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bounds_of_each_integer_type() {
        assert_eq!(int_bounds(&ElementType::I8), Some((-128, 127)));
        assert_eq!(int_bounds(&ElementType::U8), Some((0, 255)));
        assert_eq!(int_bounds(&ElementType::USize), Some((0, u64::MAX as i128)));
        assert_eq!(int_bounds(&ElementType::Bool), None);
        assert_eq!(int_bounds(&ElementType::U128), None);
        assert_eq!(int_bounds(&ElementType::I256), None);
    }

    /// The variable `name` with the local `local`.
    fn named(name: &str, local: u32) -> Var {
        Var {
            name: name.into(),
            local: Some(LocalId(local)),
        }
    }

    #[test]
    fn a_chain_of_facts_gives_a_bound() {
        let mut facts = DifferenceFacts::new();
        let j = facts.node(named("j", 0), ElementType::I32);
        let k = facts.node(named("k", 1), ElementType::I32);
        // j >= k and k >= 4.
        facts.atoms.push(Atom { x: k, y: j, c: 0 });
        facts.atoms.push(Atom { x: 0, y: k, c: -4 });
        assert!(facts.shows(0, j, -4), "j >= 4");
        assert!(!facts.shows(0, j, -5), "not j >= 5");
        assert!(facts.shows(j, 0, i32::MAX as i128), "the type of j");
        assert!(!facts.exact(j, 1), "j + 1 can wrap");
        assert!(facts.exact(j, -1), "j - 1 cannot wrap: j >= 4");
    }

    #[test]
    fn facts_that_contradict_each_other_show_nothing() {
        let mut facts = DifferenceFacts::new();
        let j = facts.node(named("j", 0), ElementType::I32);
        // j <= 1 and j >= 2.
        facts.atoms.push(Atom { x: j, y: 0, c: 1 });
        facts.atoms.push(Atom { x: 0, y: j, c: -2 });
        assert!(!facts.shows(j, 0, 0));
        assert!(!facts.shows(0, j, 0));
    }

    #[test]
    fn a_side_of_a_fact_is_a_variable_plus_a_number() {
        use crate::syntax::{BinaryOpExpr, IdentifierExpr, NumberExpr, Span, UnaryOpExpr};
        let j = || Expr::Identifier(IdentifierExpr::new("j".into(), Span::default()));
        let n = |v: &str| Expr::Number(NumberExpr::new(v.to_string(), None, Span::default()));
        let op = |lhs: Expr, op: BinaryOp, rhs: Expr| {
            Expr::BinaryOp(BinaryOpExpr {
                lhs: Box::new(lhs),
                op,
                rhs: Box::new(rhs),
                span: Span::default(),
                operand_ty: None,
            })
        };
        let minus_three = Expr::UnaryOp(UnaryOpExpr::new(
            UnaryOp::Neg,
            Box::new(n("3")),
            Span::default(),
        ));
        // The side with the name of its variable.
        let linear = |e: &Expr| {
            let (id, c) = linear(e)?;
            Some((id.map(|id| id.name.to_string()), c))
        };
        let j_name = || Some("j".to_string());
        assert_eq!(linear(&j()), Some((j_name(), 0)));
        assert_eq!(linear(&minus_three), Some((None, -3)));
        assert_eq!(linear(&op(j(), BinaryOp::Add, n("2"))), Some((j_name(), 2)));
        assert_eq!(linear(&op(n("2"), BinaryOp::Add, j())), Some((j_name(), 2)));
        assert_eq!(
            linear(&op(j(), BinaryOp::Sub, n("2"))),
            Some((j_name(), -2))
        );
        assert_eq!(linear(&op(j(), BinaryOp::Mul, n("2"))), None);
        assert_eq!(linear(&op(j(), BinaryOp::Add, j())), None);
        assert_eq!(linear(&n("1.5")), None);
    }

    #[test]
    fn a_usize_sum_is_exact() {
        let mut facts = DifferenceFacts::new();
        let n = facts.node(named("n", 0), ElementType::USize);
        assert!(facts.exact(n, 1));
        assert!(facts.shows(0, n, 0), "n >= 0");
    }
}
