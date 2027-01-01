//===- reference_places.rs - Vx Compiler -----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The place behind a reference, for the prover. After `let r = &x;`, no code can change `x`
// while `r` lives. So the prover reads `*r` as `x` and `r[i]` as `x[i]`, and the facts about `x`
// are facts about them.
//
// After `let r = &mut x;`, only a write through `r` can change `x` while `r` lives. When the
// function uses `r` only as `*r` and `r[i]`, the prover also reads `*r = v` as `x = v`. A `&mut`
// that the function uses in another way gets no place. For example, a call that gets `r` can
// change `x`, so `*r` before the call and `*r` after it are not one value.
//
// A parameter `r : &i64` has no place in the function. No code can change `*r` while the function
// runs, so the prover gives `*r` a name of its own, `*r`. At a call `f(&x)`, the `*r` in the
// contract of `f` is `x`.
//
//===----------------------------------------------------------------------===//

use crate::hir::env::TypeChecker;
use crate::hir::prover::Var;
use crate::symbol::Symbol;
use crate::syntax::{
    DereferenceExpr, ElementType, Expr, IdentifierExpr, IndexAccessExpr, LocalId, Statement, Type,
};
use std::collections::{HashMap, HashSet};

/// The places behind the references of the function that the checker checks.
#[derive(Clone, Default)]
pub(crate) struct ReferencePlaces {
    /// The place behind each local that holds a reference to it, as `x` for `r` after
    /// `let r = &x;`.
    places: HashMap<LocalId, Expr>,
    /// The locals of the `let r = &mut ..` that the function uses only as `*r` and `r[i]`.
    mut_references_that_stay: HashSet<LocalId>,
    /// The type of the number behind each parameter `r : &i64`, by the name `*r` that the
    /// prover gives that number.
    numbers_behind_parameters: HashMap<Symbol, ElementType>,
}

impl ReferencePlaces {
    /// The start for the function with the body `body`.
    pub(crate) fn of_a_body(body: &[Statement]) -> Self {
        ReferencePlaces {
            places: HashMap::new(),
            mut_references_that_stay: mut_references_that_stay(body),
            numbers_behind_parameters: HashMap::new(),
        }
    }
}

impl TypeChecker<'_> {
    /// For the parameter `r` of the local `local`: when `r` is not `mut` and `ty` is `&` of an
    /// integer, the prover reads `*r` as a number with the name `*r`.
    pub(crate) fn note_the_number_behind_a_parameter(
        &mut self,
        r: &Symbol,
        local: LocalId,
        r_is_mut: bool,
        ty: &Type,
    ) {
        let Type::Borrow {
            inner,
            is_mut: false,
            ..
        } = ty
        else {
            return;
        };
        let Type::Scalar(int) = &**inner else {
            return;
        };
        if r_is_mut || int.int_bits().is_none() || *int == ElementType::Bool {
            return;
        }
        let name: Symbol = format!("*{r}").into();
        let places = &mut self.places_behind_references;
        places
            .numbers_behind_parameters
            .insert(name.clone(), int.clone());
        let number = Expr::Identifier(IdentifierExpr {
            local: None,
            name,
            span: Default::default(),
        });
        places.places.insert(local, number);
    }

    /// The type of the number with the name `name`, when it is `*r` of a parameter `r : &i64`.
    pub(crate) fn type_of_the_number_behind_a_parameter(&self, name: &str) -> Option<ElementType> {
        let numbers = &self.places_behind_references.numbers_behind_parameters;
        numbers.get(name).cloned()
    }

    /// After `let r = value`: when `value` is `&place`, and `r` is not `mut`, notes the place
    /// behind the local `r`. A `&mut` gets a place only when the function uses `r` only as `*r`
    /// and `r[i]`, and `ty` is a reference to a number or a tensor. Returns whether it noted a
    /// place.
    pub(crate) fn note_the_place_behind_a_reference(
        &mut self,
        r: LocalId,
        r_is_mut: bool,
        value: &Expr,
        ty: &Type,
    ) -> bool {
        let Expr::Borrow(b) = value else {
            return false;
        };
        if r_is_mut || !self.is_a_fixed_place(&b.expr) {
            return false;
        }
        if b.is_mut {
            let stays = self
                .places_behind_references
                .mut_references_that_stay
                .contains(&r);
            let a_number_or_a_tensor = matches!(ty, Type::Borrow { inner, .. }
                if matches!(**inner, Type::Scalar(_) | Type::Tensor(..)));
            if !stays || !a_number_or_a_tensor {
                return false;
            }
        }
        self.places_behind_references
            .places
            .insert(r, (*b.expr).clone());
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
        let places = &self.places_behind_references.places;
        if places.is_empty() {
            return;
        }
        crate::syntax::visit_expr_mut_pruned(e, &mut |e| {
            let (Expr::Dereference(DereferenceExpr { expr: r, .. })
            | Expr::IndexAccess(IndexAccessExpr { base: r, .. })) = e
            else {
                return true;
            };
            let place = match &**r {
                Expr::Identifier(id) => id.local.and_then(|l| places.get(&l)).cloned(),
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

    /// `e` with `*r` read as the place behind `r`, or `None` when `e` reads through no
    /// reference with a place.
    pub(crate) fn read_through_references_in(&self, e: &Expr) -> Option<Expr> {
        if self.places_behind_references.places.is_empty() {
            return None;
        }
        let mut read = e.clone();
        self.read_through_references(&mut read);
        (read != *e).then_some(read)
    }

    /// The variable at the root of the place behind the reference `r`, as `u` for `r` after
    /// `let r = &mut u[0];`. A loop that writes through `r` writes that variable.
    pub(crate) fn var_behind_a_reference(&self, r: &Var) -> Option<Var> {
        let place = self.places_behind_references.places.get(&r.local?)?;
        crate::hir::places::root_use(place).map(Var::of)
    }
}

/// The locals of each `let r = &mut place` in `body` that is not `mut`, and that `body` uses only
/// to read or write `*r` and `r[i]`. Then no call gets `r`, and the function makes no other
/// reference from it.
/// A method call on `*r` or `r[i]`, and an `mlir!` block that writes them, count as other uses.
/// The checker reads a closure that writes `*r` as a closure that writes `x`.
fn mut_references_that_stay(body: &[Statement]) -> HashSet<LocalId> {
    let mut candidates = HashSet::new();
    lets_of_mut_references(body, &mut candidates);
    if candidates.is_empty() {
        return HashSet::new();
    }
    // For each candidate: its uses, and its uses as `*r` or `r[i]`.
    let mut uses: HashMap<LocalId, (usize, usize)> = HashMap::new();
    let mut other_uses = HashSet::new();
    let mut names_without_ids = HashSet::new();
    let local_at_the_root = |e: &Expr| crate::hir::places::root_use(e).and_then(|id| id.local);
    crate::syntax::visit_exprs(body, &mut |e| match e {
        Expr::Identifier(id) => match id.local {
            Some(l) => uses.entry(l).or_default().0 += 1,
            None => {
                names_without_ids.insert(id.name.clone());
            }
        },
        Expr::Dereference(DereferenceExpr { expr: r, .. })
        | Expr::IndexAccess(IndexAccessExpr { base: r, .. }) => {
            if let Expr::Identifier(id) = &**r {
                if let Some(l) = id.local {
                    uses.entry(l).or_default().1 += 1;
                }
            }
        }
        Expr::Borrow(b) => other_uses.extend(local_at_the_root(&b.expr)),
        Expr::MethodCall(m) => other_uses.extend(local_at_the_root(&m.base)),
        Expr::InlineMlir(m) => other_uses.extend(m.clobbers.iter().filter_map(local_at_the_root)),
        _ => {}
    });
    candidates.retain(|(r, name)| {
        let (all, through) = uses.get(r).copied().unwrap_or_default();
        all == through && !other_uses.contains(r) && !names_without_ids.contains(name)
    });
    candidates.into_iter().map(|(r, _)| r).collect()
}

/// The local and the name of each `let r = &mut ..` in `body` that is not `mut`. A `let` that
/// this does not find gets no place, so the search can skip some blocks.
fn lets_of_mut_references(body: &[Statement], out: &mut HashSet<(LocalId, crate::symbol::Symbol)>) {
    // The statements of one block and of the loops in it. `visit_exprs` finds the blocks that are
    // inside expressions.
    fn own(stmts: &[Statement], out: &mut HashSet<(LocalId, crate::symbol::Symbol)>) {
        for s in stmts {
            match s {
                Statement::LetDecl(l)
                    if !l.is_mut && matches!(&l.expr, Expr::Borrow(b) if b.is_mut) =>
                {
                    out.extend(l.local.map(|r| (r, l.name.clone())));
                }
                Statement::ForLoop(l) => own(&l.body, out),
                Statement::Loop(l) => own(&l.body, out),
                _ => {}
            }
        }
    }
    own(body, out);
    crate::syntax::visit_exprs(body, &mut |e| match e {
        Expr::If(i) => {
            own(&i.then_block, out);
            if let Some(b) = &i.else_block {
                own(b, out);
            }
        }
        Expr::Match(m) => m.arms.iter().for_each(|a| own(&a.body, out)),
        Expr::UnsafeBlock(u) => own(&u.stmts, out),
        _ => {}
    });
}

/// The contract `contract` of a callee with the parameters `params`, at a call with the arguments
/// `args`. Each `*r` of a parameter `r` whose argument is `&x` reads as `r`, and the call then
/// gives `r` the value `x`, as it does for each other use of `r`. For the argument `&*q`, the call
/// gives `r` the value `q`, so `*r` stays and reads as `*q`.
pub(crate) fn read_through_borrowed_arguments(
    contract: &Expr,
    params: &[Symbol],
    args: &[Expr],
) -> Expr {
    let borrowed: HashSet<&Symbol> = params
        .iter()
        .zip(args)
        .filter(|(_, a)| {
            matches!(a, Expr::Borrow(b) if !b.is_mut && !matches!(*b.expr, Expr::Dereference(_)))
        })
        .map(|(p, _)| p)
        .collect();
    let mut read = contract.clone();
    if borrowed.is_empty() {
        return read;
    }
    crate::syntax::visit_expr_mut_pruned(&mut read, &mut |e| {
        let r = match e {
            // A closure can declare a name of its own.
            Expr::Closure(_) => return false,
            Expr::Dereference(DereferenceExpr { expr, .. }) => match &**expr {
                Expr::Identifier(id) if borrowed.contains(&id.name) => Some((**expr).clone()),
                _ => None,
            },
            _ => None,
        };
        if let Some(r) = r {
            *e = r;
        }
        true
    });
    read
}
