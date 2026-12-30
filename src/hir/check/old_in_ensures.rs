//===- old_in_ensures.rs - Vx Compiler -------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// `old(p)` in an `ensures` is the parameter `p` as it was when the function started, as in
// `ensures c.n == old(c).n + 1`. Verus writes it the same way. Where the body starts, each
// `old(p)` with its fields gets a name that no write changes, `$entry_N`. The prover gets the fact
// `$entry_N == p.f`, and a copy of each `requires` with `$entry_N` in place of `p.f`. So it keeps
// what it knew at the start after the facts about `p.f` end, for example after a call that gets
// `p`. Each `return` proves the `ensures` with the name in place of `old(p).f`.
//
// At a call, the argument `a` of a `&mut` parameter `p` takes the place of `p`. Before the call
// changes `a`, each fact about `a.f` names its value `$old_N`, as before an assignment to `a.f`.
// After the call, the `ensures` is a fact with `$old_N` in place of `old(p).f`.
//
//===----------------------------------------------------------------------===//

use crate::diagnostic::{DiagnosticCode, SourceSpan};
use crate::hir::check::raw::{field_var_path, substitute_field};
use crate::hir::check_state::Fact;
use crate::hir::env::TypeChecker;
use crate::symbol::Symbol;
use crate::syntax::{
    ElementType, Expr, Function, FunctionCallExpr, IdentifierExpr, LocalId, MemberAccessExpr,
    RelationalOp, RelationalOpExpr, Span, Type,
};

/// The call `old(..)` that `e` is, when it is one.
fn old_call(e: &Expr) -> Option<&FunctionCallExpr> {
    match e {
        Expr::FunctionCall(fc) if fc.name.as_ref() == "old" && fc.local.is_none() => Some(fc),
        _ => None,
    }
}

/// The call `old(..)` that `e` is, or whose fields `e` reads, as in `old(c).a.b`.
fn old_call_under_fields(e: &Expr) -> Option<&FunctionCallExpr> {
    match e {
        Expr::MemberAccess(m) => old_call_under_fields(&m.base),
        _ => old_call(e),
    }
}

/// `e`, which reads fields of a call `old(..)`, with `root` in place of the call.
fn with_root(e: &Expr, root: &Expr) -> Expr {
    match e {
        Expr::MemberAccess(m) => Expr::MemberAccess(MemberAccessExpr {
            base: Box::new(with_root(&m.base, root)),
            ..m.clone()
        }),
        _ => root.clone(),
    }
}

/// Each `old(p)` in `e` with the fields that `e` reads of it, as `old(c).n`.
fn old_values_in(e: &Expr) -> Vec<&Expr> {
    let mut found = Vec::new();
    crate::syntax::visit_expr_pruned(e, &mut |e| {
        let old = old_call_under_fields(e).is_some();
        if old {
            found.push(e);
        }
        !old
    });
    found
}

/// The parameter `p` of `old(p)`, when `call` names one parameter.
fn parameter_of(call: &FunctionCallExpr) -> Option<&IdentifierExpr> {
    match &call.args[..] {
        [Expr::Identifier(p)] => Some(p),
        _ => None,
    }
}

/// The names that the check of the last call gave to the values of its arguments before the
/// call, for the `old(p).f` in the `ensures` of the callee, by the text of `p.f`.
pub(crate) struct OldValuesAtACall {
    span: Span,
    callee: Symbol,
    names: Vec<(String, Expr)>,
}

/// `clause` with `name` in place of each expression that reads as `place`. `None` when `clause`
/// does not read `place`.
fn with_name_for(clause: &Expr, place: &str, name: &Expr) -> Option<Expr> {
    let mut clause = clause.clone();
    let mut changed = false;
    crate::syntax::visit_expr_mut(&mut clause, &mut |e| {
        if crate::hir::prover::to_source(e).as_deref() == Some(place) {
            *e = name.clone();
            changed = true;
        }
    });
    changed.then_some(clause)
}

impl TypeChecker<'_> {
    /// Where the body of `func` starts, after its `requires` became facts: gives each `old(p)` of
    /// its `ensures`, with its fields, a name, and the facts about that name. `param_locals` are
    /// the IDs of the parameters. Reports E8022 for an `old(..)` in a `requires`, for an
    /// `old(..)` of something other than one parameter, and for an `old(p).f` that is not an
    /// integer.
    pub(crate) fn name_the_old_values_of_the_ensures(
        &mut self,
        func: &Function,
        param_locals: &[LocalId],
    ) {
        let is_a_parameter =
            |p: &IdentifierExpr| p.local.is_some_and(|l| param_locals.contains(&l));
        for clause in &func.requires {
            crate::syntax::visit_expr(clause, &mut |e| {
                if let Some(call) = old_call(e) {
                    self.errors.error_with_code(
                        DiagnosticCode::E8022,
                        "`old(..)` names the value at the start of the function, so only an \
                         `ensures` can use it"
                            .to_string(),
                        Some(SourceSpan::from_ast_span(&call.span)),
                    );
                }
            });
        }
        let mut ensures = std::mem::take(&mut self.consteval.current_ensures);
        // The name of each `old(p).f` so far, by the text of `p.f`.
        let mut names: Vec<(String, Expr)> = Vec::new();
        // A clause with an E8022 has no proof, so it gets no E8001 too.
        ensures.retain_mut(|clause| {
            let mut wrong = false;
            crate::syntax::visit_expr_mut_pruned(clause, &mut |e| {
                let Some(call) = old_call_under_fields(e).cloned() else {
                    return true;
                };
                let message = match &call.args[..] {
                    [Expr::Identifier(p)] if is_a_parameter(p) => {
                        let place = with_root(e, &call.args[0]);
                        match self.name_an_old_value(func, &place, &mut names) {
                            Some(name) => {
                                *e = name;
                                return false;
                            }
                            None => {
                                "the prover can read `old(..)` only as an integer, such as \
                                 `old(c).n` for a field `n : i32`"
                            }
                        }
                    }
                    _ => "`old(..)` takes the name of one parameter, as in `old(c).n`",
                };
                wrong = true;
                self.errors.error_with_code(
                    DiagnosticCode::E8022,
                    message.to_string(),
                    Some(SourceSpan::from_ast_span(&call.span)),
                );
                false
            });
            !wrong
        });
        self.consteval.current_ensures = ensures;
    }

    /// The name of the value of `place`, a parameter or a field of one, where the body of `func`
    /// starts, from `names` or new. `None` when `place` is not an integer.
    fn name_an_old_value(
        &mut self,
        func: &Function,
        place: &Expr,
        names: &mut Vec<(String, Expr)>,
    ) -> Option<Expr> {
        let int = match self.check_expr_type_probe(place) {
            Type::Scalar(int) if int.int_bits().is_some() && int != ElementType::Bool => int,
            _ => return None,
        };
        let text = crate::hir::prover::to_source(place)?;
        if let Some((_, name)) = names.iter().find(|(t, _)| *t == text) {
            return Some(name.clone());
        }
        let name = self.old_values.new_entry_name(&int, place);
        let equal = Expr::RelationalOp(RelationalOpExpr {
            lhs: Box::new(name.clone()),
            op: RelationalOp::Eq,
            rhs: Box::new(place.clone()),
            span: Span::default(),
            operand_ty: None,
        });
        self.add_fact(equal);
        let copies: Vec<Expr> = (func.requires.iter())
            .filter(|e| crate::hir::check::atomic_contracts::is_prover_clause(e))
            .filter_map(|e| with_name_for(e, &text, &name))
            .collect();
        self.add_facts(copies);
        names.push((text, name.clone()));
        Some(name)
    }
}

impl TypeChecker<'_> {
    /// Before the call `call` changes its arguments: gives each `a.f` that an `old(p).f` of an
    /// `ensures` of the callee reads a name, where `a` is the argument of the `&mut` parameter
    /// `p`. Each fact about `a.f` names the value with it, as before an assignment to `a.f`, so
    /// the fact stays when the call ends the facts about `a`.
    pub(crate) fn name_the_old_values_at_a_call(&mut self, call: &Expr) {
        self.old_values_at_the_last_call = None;
        let Expr::FunctionCall(call) = crate::syntax::bare_unsafe_value(call) else {
            return;
        };
        // In the arguments of another call, an earlier argument can read `a.f` before this call
        // changes it. The `requires` of the other call would then read the new value.
        if self.fact_change_frames.len() != 1 {
            return;
        }
        let Some((params, _, ensures)) = self.declared_callee(call) else {
            return;
        };
        if params.len() != call.args.len() || ensures.iter().all(|e| old_values_in(e).is_empty()) {
            return;
        }
        let (params, ensures) = (params.to_vec(), ensures.to_vec());
        let mut names: Vec<(String, Expr)> = Vec::new();
        for old in ensures.iter().flat_map(old_values_in) {
            let Some(p) = old_call_under_fields(old).and_then(parameter_of) else {
                continue;
            };
            let Some(i) = params.iter().position(|(q, _)| *q == p.name) else {
                continue;
            };
            let Some(text) =
                crate::hir::prover::to_source(&with_root(old, &Expr::Identifier(p.clone())))
            else {
                continue;
            };
            if !matches!(params[i].1, Type::Borrow { is_mut: true, .. })
                || names.iter().any(|(t, _)| *t == text)
            {
                continue;
            }
            let arg = self.argument_place(&call.args[i]).clone();
            if let Some(name) = self.name_the_value_before_a_call(&with_root(old, &arg)) {
                names.push((text, name));
            }
        }
        self.old_values_at_the_last_call = Some(OldValuesAtACall {
            span: call.span,
            callee: call.name.clone(),
            names,
        });
    }

    /// Gives the value of the integer field `place`, such as `c.n` or `h.counter.n`, a new name
    /// `$old_N` in each fact. Returns the name, or `None` when `place` is not such a field.
    fn name_the_value_before_a_call(&mut self, place: &Expr) -> Option<Expr> {
        crate::hir::prover::to_source(place)?;
        let place = self.with_local_ids(place.clone());
        let (root, path) = field_var_path(&place).filter(|(_, path)| !path.is_empty())?;
        let int = match self.check_expr_type_probe(&place) {
            Type::Scalar(int) if int.int_bits().is_some() && int != ElementType::Bool => int,
            _ => return None,
        };
        // A raw pointer keeps no facts about the fields behind it.
        if matches!(
            self.lookup_local(&root.as_use()),
            Some((Type::Pointer(..), _))
        ) {
            return None;
        }
        let old = self.old_values.new_name(&int, &place);
        self.consteval
            .constraints
            .rewrite_naming(&root.name, |fact| {
                fact.mentions_var(&root)
                    .then(|| Fact::new(substitute_field(fact, &root, &path, &old)))
            });
        Some(old)
    }

    /// `clause`, an `ensures` of the callee of `call`, with each `old(p).f` in the form that a
    /// fact after the call reads: the name of the value before the call for a `&mut` parameter
    /// `p`, and `p.f` for another parameter, which the callee cannot change. `None` when an
    /// `old(..)` has no such form.
    pub(crate) fn with_the_old_values_of_the_call(
        &self,
        clause: &Expr,
        call: &FunctionCallExpr,
        params: &[(Symbol, Type)],
    ) -> Option<Expr> {
        let names = match &self.old_values_at_the_last_call {
            Some(at)
                if at.span == call.span && at.callee == call.name && at.span != Span::default() =>
            {
                &at.names[..]
            }
            _ => &[],
        };
        let mut clause = clause.clone();
        let mut named = true;
        crate::syntax::visit_expr_mut_pruned(&mut clause, &mut |e| {
            let Some(p) = old_call_under_fields(e).and_then(parameter_of).cloned() else {
                return true;
            };
            let by_value = (params.iter().find(|(q, _)| *q == p.name))
                .is_some_and(|(_, ty)| !matches!(ty, Type::Borrow { is_mut: true, .. }));
            let place = with_root(e, &Expr::Identifier(p));
            let text = crate::hir::prover::to_source(&place);
            match names.iter().find(|(t, _)| Some(t) == text.as_ref()) {
                _ if by_value => *e = place,
                Some((_, name)) => *e = name.clone(),
                None => named = false,
            }
            false
        });
        named.then_some(clause)
    }
}
