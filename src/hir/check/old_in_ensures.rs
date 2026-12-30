//===- old_in_ensures.rs - Vx Compiler -------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// `old(e)` in an `ensures` is the value of `e` when the function starts, as in
// `ensures c.n == old(c.n) + 1`. Where the body starts, each `old(e)` gets a name that no write
// changes, `$entry_N`. The prover gets the fact `$entry_N == e`, and a copy of each `requires`
// with `$entry_N` in place of `e`. So it keeps what it knew at the start after the facts about `e`
// end, for example after a call that gets `c`. Each `return` proves the `ensures` with the name in
// place of `old(e)`.
//
//===----------------------------------------------------------------------===//

use crate::diagnostic::{DiagnosticCode, SourceSpan};
use crate::hir::check::old_values::Place;
use crate::hir::env::TypeChecker;
use crate::syntax::{
    ElementType, Expr, Function, FunctionCallExpr, RelationalOp, RelationalOpExpr, Span, Type,
};

/// The call `old(e)` that `e` is, when it is one.
fn old_call(e: &Expr) -> Option<&FunctionCallExpr> {
    match e {
        Expr::FunctionCall(fc) if fc.name.as_ref() == "old" && fc.local.is_none() => Some(fc),
        _ => None,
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
    /// Where the body of `func` starts, after its `requires` became facts: gives each `old(e)` of
    /// its `ensures` a name, and the facts about that name. Reports E8022 for an `old(..)` in a
    /// `requires`, and for an `old(e)` whose `e` is not a number that the prover can name.
    pub(crate) fn name_the_old_values_of_the_ensures(&mut self, func: &Function) {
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
        // The name of each `old(e)` so far, by the text of `e`.
        let mut names: Vec<(String, Expr)> = Vec::new();
        // A clause with an E8022 has no proof, so it gets no E8001 too.
        ensures.retain_mut(|clause| {
            let mut wrong = false;
            crate::syntax::visit_expr_mut(clause, &mut |e| {
                let Some(call) = old_call(e) else {
                    return;
                };
                let named = match &call.args[..] {
                    [place] => self.name_an_old_value(func, place, &mut names),
                    _ => None,
                };
                match named {
                    Some(name) => *e = name,
                    None => {
                        wrong = true;
                        self.errors.error_with_code(
                            DiagnosticCode::E8022,
                            "`old(e)` needs one `e` that is a number: a parameter or a field of \
                             a parameter"
                                .to_string(),
                            Some(SourceSpan::from_ast_span(&call.span)),
                        );
                    }
                }
            });
            !wrong
        });
        self.consteval.current_ensures = ensures;
    }

    /// The name of the value of `place` where the body of `func` starts, from `names` or new.
    /// `None` when `place` is not a number that the prover can name.
    fn name_an_old_value(
        &mut self,
        func: &Function,
        place: &Expr,
        names: &mut Vec<(String, Expr)>,
    ) -> Option<Expr> {
        let is_a_parameter = |name: &str| func.params.iter().any(|(p, _)| p.as_ref() == name);
        let of_a_parameter = Place::of(place).is_some_and(|p| is_a_parameter(&p.root.name));
        let int = match self.check_expr_type_probe(place) {
            Type::Scalar(int) if int.int_bits().is_some() && int != ElementType::Bool => int,
            _ => return None,
        };
        let text = crate::hir::prover::to_source(place).filter(|_| of_a_parameter)?;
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
