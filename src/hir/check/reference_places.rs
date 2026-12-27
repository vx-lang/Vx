//===- reference_places.rs - Vx Compiler -----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The place behind a shared reference, for the prover. After `let r = &x;`, no code can change
// `x` while `r` lives. So the prover reads `*r` as `x` and `r[i]` as `x[i]`, and the facts about
// `x` are facts about them. A `&mut` gets no place: a call can change `x` through it, so `*r`
// before the call and `*r` after it are not one value.
//
//===----------------------------------------------------------------------===//

use crate::hir::env::TypeChecker;
use crate::syntax::{DereferenceExpr, Expr, IndexAccessExpr, LocalId};

impl TypeChecker<'_> {
    /// After `let r = value`: when `value` is `&place`, and neither `r` nor the borrow is `mut`,
    /// notes the place behind the local `r`. Returns whether it noted a place.
    pub(crate) fn note_the_place_behind_a_reference(
        &mut self,
        r: LocalId,
        r_is_mut: bool,
        value: &Expr,
    ) -> bool {
        let Expr::Borrow(b) = value else {
            return false;
        };
        if r_is_mut || b.is_mut || !self.is_a_fixed_place(&b.expr) {
            return false;
        }
        self.places_behind_references.insert(r, (*b.expr).clone());
        true
    }

    /// Whether `e` is one place for as long as a reference to it lives: a variable, a field of
    /// one, or an element at a number or at a variable that is not `mut`.
    fn is_a_fixed_place(&self, e: &Expr) -> bool {
        match e {
            Expr::Identifier(id) => id.local.is_some(),
            Expr::MemberAccess(m) => self.is_a_fixed_place(&m.base),
            Expr::IndexAccess(i) => {
                self.is_a_fixed_place(&i.base)
                    && match &*i.index {
                        Expr::Number(_) => true,
                        Expr::Identifier(id) => id.local.is_some_and(|l| !self.is_mutable_local(l)),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// Reads `*r` in `e` as the place behind `r`, and `r[i]` as the element `i` of that place.
    pub(crate) fn read_through_references(&self, e: &mut Expr) {
        if self.places_behind_references.is_empty() {
            return;
        }
        crate::syntax::visit_expr_mut_pruned(e, &mut |e| {
            let (Expr::Dereference(DereferenceExpr { expr: r, .. })
            | Expr::IndexAccess(IndexAccessExpr { base: r, .. })) = e
            else {
                return true;
            };
            let place = match &**r {
                Expr::Identifier(id) => id
                    .local
                    .and_then(|l| self.places_behind_references.get(&l))
                    .cloned(),
                _ => None,
            };
            let Some(place) = place else {
                return true;
            };
            match e {
                Expr::Dereference(_) => *e = place,
                Expr::IndexAccess(i) => *i.base = place,
                _ => unreachable!("only `*r` and `r[i]` get here"),
            }
            true
        });
    }
}
