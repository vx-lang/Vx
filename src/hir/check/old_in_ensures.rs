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
//===----------------------------------------------------------------------===//

use crate::diagnostic::{DiagnosticCode, SourceSpan};
use crate::hir::env::TypeChecker;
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
