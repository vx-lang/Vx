//===- escape.rs - Vx Compiler ---------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A value that points into this function's stack frame must not outlive the function
// (E4005). That is a reference to a local, a value holding one, or a closure that uses a
// local -- a closure becomes a struct of what it uses, and turning it into a `ClosureK`
// keeps a pointer to a copy in the frame.
//
// `ref_provenance_of` (check/access.rs) says where a value points. This file asks at the
// two places other than `return` where a value can leave the function: a store through a
// reference, and a call given a reference the callee could store it through. Vx has no
// written lifetimes, so the call rule is conservative: it may refuse a correct program, and
// does not accept a wrong one. A value that holds a `&mut` and a reference gets the same
// rule, since any method or its `drop` can store one through the other. A store through a
// local bound to `&mut x` is a store into `x`.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use crate::hir::borrow_cx::StoreHolder;
use crate::hir::env::RefProvenance;
use crate::hir::provenance::{ArgFlow, ReturnProvenance};

/// How an outer value keeps a part visited by [`TypeChecker::visit_value_parts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ValuePart {
    /// The outer value may point where this part points.
    Into,
    /// The outer value may point only where a reference held by this part points.
    HeldOnly,
    /// A call may store this part inside another value that it returns.
    Stored,
}

/// What a statement does with its value, for `check_values_of_ended_blocks`.
enum UseOfTheValue {
    /// A `let`, an assignment or a `return` keeps the value, of this type. Its own check
    /// reports a value that can hold a reference into a block that ended.
    Kept(Type),
    /// The value of a block, of this type when it is known: the code around the block gets it.
    Passed(Option<Type>),
    /// The statement uses the value: a call, an `assert`, a loop, a branch or an `op=`.
    Read,
}

impl<'a> TypeChecker<'a> {
    /// Run after a statement has been checked, when its values have types and its closure
    /// literals have become their structs. `return` is handled in `check_return_stmt`.
    /// `value_ty` is the type of the statement when it is the value of its block.
    pub(crate) fn check_frame_escape(&mut self, stmt: &Statement, value_ty: Option<&Type>) {
        if self.speculating {
            return;
        }
        match stmt {
            Statement::LetDecl(decl) => {
                self.check_escape_in_calls(&decl.expr);
                let declared = decl.local.and_then(|local| self.local_types.get(&local));
                let kept = match declared {
                    Some(ty) => ty.clone(),
                    None => self.check_expr_type_probe(&decl.expr),
                };
                self.check_values_of_ended_blocks(&decl.expr, UseOfTheValue::Kept(kept));
            }
            Statement::Assign(AssignStmt { lhs, rhs, .. }) => {
                self.check_escape_in_calls(rhs);
                let kept = self.stored_type(lhs, rhs);
                self.check_values_of_ended_blocks(rhs, UseOfTheValue::Kept(kept));
                // The error points at the place written to.
                let span = lhs.span();
                let retargeted = self.retarget_on_assign(lhs, rhs);
                let held = self.check_store_escape(lhs, rhs, &span);
                if let Expr::Identifier(id) = lhs {
                    let depth = self.scope_depth_of_use(id);
                    let reference = self.holder_of_use(id);
                    self.set_store_target_var(&reference, rhs, depth, false);
                }
                if let Some(root) = held.or(retargeted) {
                    self.check_writes_against_holds(Some(&root), &span);
                }
            }
            Statement::CompoundAssign(CompoundAssignStmt { rhs, .. }) => {
                self.check_escape_in_calls(rhs);
                self.check_values_of_ended_blocks(rhs, UseOfTheValue::Read);
            }
            Statement::ExprStmt(ExprStmtStmt { expr, has_semi, .. }) => {
                self.check_escape_in_calls(expr);
                let used = if *has_semi {
                    UseOfTheValue::Read
                } else {
                    UseOfTheValue::Passed(value_ty.cloned())
                };
                self.check_values_of_ended_blocks(expr, used);
            }
            Statement::ForLoop(floop) => {
                self.check_escape_in_calls(&floop.iterable);
                self.check_values_of_ended_blocks(&floop.iterable, UseOfTheValue::Read);
            }
            Statement::Assert(a) => {
                self.check_escape_in_calls(&a.expr);
                self.check_values_of_ended_blocks(&a.expr, UseOfTheValue::Read);
            }
            _ => {}
        }
        // The calls above can record a borrow, so this comes last. The value of a block has
        // no place as a statement, and a statement that the compiler wrote has no place at all.
        let value = match stmt {
            Statement::ExprStmt(ExprStmtStmt { expr, .. }) => expr.span(),
            _ => crate::syntax::Span::default(),
        };
        let at = [stmt.span(), value]
            .into_iter()
            .find(|span| *span != crate::syntax::Span::default())
            .unwrap_or(self.errors.at);
        self.drops_note_borrows_of_holders(at);
    }

    /// The calls in the value of a `return`. They are checked before the `return` drops what
    /// it leaves, because a call can store a reference in a value that is dropped there.
    pub(crate) fn check_frame_escape_of_a_return(&mut self, value: &Expr, ty: &Type) {
        if !self.speculating {
            self.check_escape_in_calls(value);
            self.check_values_of_ended_blocks(value, UseOfTheValue::Kept(ty.clone()));
        }
    }

    pub(crate) fn check_frame_escape_of_branch_head(&mut self, head: &Expr) {
        if !self.speculating {
            self.check_escape_in_calls(head);
            self.check_values_of_ended_blocks(head, UseOfTheValue::Read);
        }
    }

    /// The calls in the value of a block, `keep(..)` in `unsafe { keep(..) }`. The value is not
    /// a statement of the block, so `check_frame_escape` does not see it.
    pub(crate) fn check_frame_escape_of_a_block_value(&mut self, value: &Expr, ty: &Type) {
        if !self.speculating {
            self.check_escape_in_calls(value);
            self.check_values_of_ended_blocks(value, UseOfTheValue::Passed(Some(ty.clone())));
        }
    }

    /// E4005 for `f(if c { let w = ..; &w } else { .. })`. The value of the `if` points at
    /// `w`, and the block of `w` ends before the call uses that value.
    fn check_values_of_ended_blocks(&mut self, value: &Expr, used: UseOfTheValue) {
        let Some((at, kind)) = self.value_of_an_ended_block_in(value) else {
            return;
        };
        // `let n = *(if ..)` keeps an `i64`, and the check of the `let` looks only at a value
        // that can hold a reference. A block value that cannot hold one is read in its block.
        let report = match used {
            UseOfTheValue::Read => true,
            UseOfTheValue::Kept(ty) => {
                !(self.type_can_hold_reference(&ty)
                    && matches!(
                        self.ref_provenance_of(value),
                        Some(RefProvenance::Local(d)) if d > self.current_scope_depth()
                    ))
            }
            UseOfTheValue::Passed(ty) => ty.is_some_and(|ty| !self.type_can_hold_reference(&ty)),
        };
        if report {
            self.report_value_of_an_ended_block(&at, kind);
        }
    }

    /// After the check of the `if`, `match` or `unsafe` block `e`, of the type `ty`: whether
    /// its value points into one of its own blocks. A value with no name that lives to the end
    /// of the statement, such as `&make()` in `read(unsafe { &make() })`, is still there.
    pub(crate) fn note_a_value_into_its_own_blocks(&mut self, e: &Expr, ty: &Type) {
        if self.speculating
            || e.span() == crate::syntax::Span::default()
            || !self.type_can_hold_reference(ty)
        {
            return;
        }
        if matches!(
            self.ref_provenance_of(e),
            Some(RefProvenance::Local(d))
                if d > self.current_scope_depth() && d != RefProvenance::STATEMENT_END
        ) {
            self.borrow.values_into_their_own_blocks.insert(e.span());
        }
    }

    /// E4005 for each part of `e` that uses the value of a block after the block ends. Returns
    /// the block, and its kind, when the value of `e` itself still points into it.
    fn value_of_an_ended_block_in(
        &mut self,
        e: &Expr,
    ) -> Option<(crate::syntax::Span, &'static str)> {
        let kind = match e {
            Expr::If(_) => Some("`if`"),
            Expr::Match(_) => Some("`match`"),
            Expr::UnsafeBlock(_) => Some("`unsafe` block"),
            _ => None,
        };
        // The statements of the block were checked where they are.
        if let Some(kind) = kind {
            let points = self.borrow.values_into_their_own_blocks.contains(&e.span());
            return points.then(|| (e.span(), kind));
        }
        // A part of the value of `e`, and an operand that `e` only reads.
        let (parts, operands): (Vec<&Expr>, Vec<&Expr>) = match e {
            Expr::FunctionCall(c) => (c.args.iter().collect(), Vec::new()),
            Expr::MethodCall(c) => (
                std::iter::once(&*c.base).chain(c.args.iter()).collect(),
                Vec::new(),
            ),
            Expr::IndirectCall(c) => (c.args.iter().collect(), Vec::new()),
            Expr::IndexAccess(ix) => (vec![&*ix.base], vec![&*ix.index]),
            Expr::Range(r) => (Vec::new(), vec![&*r.start, &*r.end]),
            Expr::Print(p) => (Vec::new(), p.args.iter().collect()),
            Expr::Println(p) => (Vec::new(), p.args.iter().collect()),
            _ => (Self::value_parts(e), Vec::new()),
        };
        let holds = self.type_can_hold_reference(&self.check_expr_type_probe(e));
        let mut still_points = None;
        for part in parts {
            match self.value_of_an_ended_block_in(part) {
                Some(found) if holds => still_points = still_points.or(Some(found)),
                Some((at, kind)) => self.report_value_of_an_ended_block(&at, kind),
                None => {}
            }
        }
        for operand in operands {
            if let Some((at, kind)) = self.value_of_an_ended_block_in(operand) {
                self.report_value_of_an_ended_block(&at, kind);
            }
        }
        still_points
    }

    fn report_value_of_an_ended_block(&mut self, at: &crate::syntax::Span, kind: &str) {
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4005,
            format!(
                "this {kind} gives a value that points into one of its own blocks, and the code \
                 after the {kind} uses that value. What it points at is gone once that block \
                 ends. Put what it points at in a variable before the {kind}"
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(at)),
        );
    }

    /// The type that `lhs = rhs` stores. The place's type is the value's, and is known more
    /// often: a variant built inside a generic instance can still read as `Unknown`.
    fn stored_type(&mut self, lhs: &Expr, rhs: &Expr) -> Type {
        match self.check_expr_type_probe(lhs) {
            Type::Unknown => self.check_expr_type_probe(rhs),
            known => known,
        }
    }

    /// The escape checks for `lhs = rhs`. Returns the local that now holds a value pointing
    /// into a block, if there is one.
    fn check_store_escape(
        &mut self,
        lhs: &Expr,
        rhs: &Expr,
        span: &crate::syntax::Span,
    ) -> Option<IdentifierExpr> {
        let stored_ty = self.stored_type(lhs, rhs);
        // `n = *(&x)` stores a number, which points nowhere. A raw pointer is not checked for
        // escape, but where it points is kept.
        if !self.type_can_hold_reference(&stored_ty) && !Self::is_ref_type(&stored_ty) {
            return None;
        }
        let provenance = self.ref_provenance_of(rhs);
        let local_depth = match provenance {
            Some(RefProvenance::Local(depth)) if self.type_can_hold_reference(&stored_ty) => {
                Some(depth)
            }
            _ => None,
        };
        let Some(depth) = local_depth else {
            // `r = p` makes `r` point wherever `p` does now; a stale "local" would
            // refuse a later `return r` that is fine.
            if let Expr::Identifier(id) = lhs {
                self.set_binding_ref_provenance(id, provenance);
            }
            return None;
        };
        // `r = &x` gives the variable `r` a new value, even when `r` is itself a
        // reference; only a path through a field, an index or a `*` writes into
        // whatever the reference points at.
        let is_path = !matches!(lhs, Expr::Identifier(_));
        // `*r = v`, where `r` was bound to `&mut x`, gives `x` a new value.
        if let Some(var) = self.store_target_use_of(lhs) {
            self.hold_in_local(&var, depth, false, span);
            return Some(var);
        }
        match crate::hir::places::root_use_through(lhs) {
            Some((root, through_deref)) => {
                if through_deref || (is_path && self.is_reference_use(root)) {
                    self.report_frame_escape(
                        "this stores a value that points into this function's stack \
                         frame through a reference, where it can outlive the function",
                        span,
                    );
                } else {
                    // The local now holds it; returning that local is caught later.
                    // A field store adds to what the local already points at.
                    self.hold_in_local(root, depth, is_path, span);
                    return Some(root.clone());
                }
            }
            None => self.report_frame_escape(
                "this stores a value that points into this function's stack frame \
                 where it can outlive the function",
                span,
            ),
        }
        None
    }

    /// `return h.f`, where `f` is a `&mut` and `h` is a value of this function whose `drop` can
    /// use what it holds. `h` is dropped as the function returns, so its `drop` could write
    /// through the `&mut` while the caller still holds what was returned.
    pub(crate) fn check_return_of_a_mut_held_by_a_dropped_value(
        &mut self,
        expr: &Expr,
        span: &crate::syntax::Span,
    ) {
        let mut place = expr;
        while let Expr::Borrow(BorrowExpr { expr: inner, .. })
        | Expr::Dereference(DereferenceExpr { expr: inner, .. }) = place
        {
            place = inner;
        }
        let mut through_mut = false;
        let mut part = place;
        while let Expr::MemberAccess(m) = part {
            through_mut |= matches!(
                self.check_expr_type_probe(part),
                Type::Borrow { is_mut: true, .. }
            );
            part = &m.base;
        }
        let Expr::Identifier(holder) = part else {
            return;
        };
        if !through_mut || !self.drops_owner_reads_borrows(holder) {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4005,
            format!(
                "this returns a reference that `{h}` holds in a `&mut`. `{h}` is dropped when \
                 the function returns, and its `drop` can use that `&mut` while the reference is \
                 still in use. Take `{h}` by reference, so it is not dropped here",
                h = holder.name
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    pub(crate) fn report_frame_escape(&mut self, what: &str, span: &crate::syntax::Span) {
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4005,
            format!(
                "{what}. What it points at is gone once the function returns. Pass it in from \
                 the caller instead; for a closure, write it so it uses no variable of this \
                 function"
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// Record that the local `root` now holds a value pointing into the block at `depth`.
    /// When `root` was declared in an outer block, the value would outlive the block it
    /// points into, and is refused. `adds` keeps what `root` pointed at before: a field
    /// store or a call adds a value, a plain `root = ..` replaces it.
    fn hold_in_local(
        &mut self,
        root: &IdentifierExpr,
        depth: usize,
        adds: bool,
        span: &crate::syntax::Span,
    ) {
        if depth > self.scope_depth_of_use(root) {
            self.report_block_escape(&root.name, depth, span);
            return;
        }
        let mut held = RefProvenance::Local(depth);
        if adds {
            if let Some(old) = self.binding_ref_provenance_of_use(root) {
                held = RefProvenance::join(old, held);
            }
        }
        self.set_binding_ref_provenance(root, Some(held));
    }

    /// `root` is given a value pointing into the block at `depth`, which ends before `root` does.
    pub(crate) fn report_block_escape(
        &mut self,
        root: &str,
        depth: usize,
        span: &crate::syntax::Span,
    ) {
        let message = if depth == RefProvenance::STATEMENT_END {
            format!(
                "`{root}` is given a reference into a value with no name, which is dropped at \
                 the end of this statement. What it points at is gone once the statement ends. \
                 Put the value in a variable first, with `let`, so it lives as long as `{root}`"
            )
        } else {
            format!(
                "`{root}` is given a value that points at a variable of an inner block, and \
                 `{root}` outlives that block. What it points at is gone once the block ends. \
                 Declare that variable outside the block, where `{root}` is"
            )
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4005,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// Whether a call of the closure type `closure` can store an argument in the closure. Its
    /// fields are copies of the variables it uses, a `&mut` to each one that it changes, and a
    /// `&` to each struct that it only reads. So it can keep an argument when a copied field, or
    /// what a reference field points at, can hold a reference.
    fn closure_can_keep_an_argument(&self, closure: &str) -> bool {
        let Some(decl) = self
            .mono
            .generated_structs
            .iter()
            .find(|s| s.name.as_ref() == closure)
        else {
            return true;
        };
        decl.fields.iter().any(|(_, ty)| match ty {
            Type::Borrow { inner, .. } => self.type_can_hold_reference(inner),
            ty => self.type_can_hold_reference(ty),
        })
    }

    /// A call can store an argument through any mutable reference it is given whose target
    /// can hold a reference. So when an argument points into this frame, every such
    /// reference among the other arguments must point into this frame too: one into memory
    /// the caller owns is refused, and a local it points at is marked as holding the value.
    ///
    /// A method's receiver counts, since the method may take `&mut self`. An immutable
    /// reference does not: nothing can be stored through it. Blocks inside the expression
    /// are left alone; their statements are checked by themselves.
    fn check_escape_in_calls(&mut self, expr: &Expr) {
        let (args, receiver, span): (Vec<&Expr>, Option<&Expr>, _) = match expr {
            Expr::FunctionCall(c) => (c.args.iter().collect(), None, c.span),
            Expr::MethodCall(c) => (c.args.iter().collect(), Some(&*c.base), c.span),
            Expr::IndirectCall(c) => (c.args.iter().collect(), None, c.span),
            _ => {
                for sub in Self::value_parts(expr) {
                    self.check_escape_in_calls(sub);
                }
                // These run with the statement, but are not parts of its value.
                let operands: Vec<&Expr> = match expr {
                    Expr::IndexAccess(ix) => vec![&*ix.index],
                    Expr::Range(r) => vec![&*r.start, &*r.end],
                    Expr::Print(p) => p.args.iter().collect(),
                    Expr::Println(p) => p.args.iter().collect(),
                    _ => Vec::new(),
                };
                for sub in operands {
                    self.check_escape_in_calls(sub);
                }
                if matches!(expr, Expr::StructInit(_) | Expr::EnumVariant(_))
                    && self.type_can_hold_reference(&self.check_expr_type_probe(expr))
                {
                    // A literal may carry no position of its own; its parts do.
                    let span = std::iter::once(expr.span())
                        .chain(Self::value_parts(expr).iter().map(|e| e.span()))
                        .find(|s| *s != crate::syntax::Span::default())
                        .unwrap_or_default();
                    let held = self.ref_provenance_of(expr);
                    let target = self.store_target_of(expr);
                    let ty = self.check_expr_type_probe(expr);
                    self.report_write_conflict(None, Some(&ty), held, target, &span);
                }
                return;
            }
        };

        let all: Vec<&Expr> = receiver.into_iter().chain(args.iter().copied()).collect();
        for sub in &all {
            self.check_escape_in_calls(sub);
        }
        // A call stores no argument whose parameter says `!keeps`.
        let not_kept = match expr {
            Expr::FunctionCall(c) => self.not_kept_by(c.name.as_ref()),
            _ => 0,
        };
        let kept = |i: usize| i >= 32 || not_kept & (1 << i) == 0;
        // `add(x)` calls `Closure_N_call(&mut add, x)`, and stores nothing in `add` itself
        // unless the closure can keep an argument.
        let closure_keeps_nothing = match expr {
            Expr::FunctionCall(c) => c
                .name
                .strip_suffix("_call")
                .filter(|_| Self::is_closure_body(c.name.as_ref()))
                .is_some_and(|closure| !self.closure_can_keep_an_argument(closure)),
            _ => false,
        };
        let parameters = self.parameter_types_of_call(expr);
        let shared = |i: usize| {
            (i == 0 && closure_keeps_nothing)
                || match parameters.as_ref().and_then(|p| p.get(i)) {
                    Some(ty @ Type::Borrow { is_mut: false, .. }) => {
                        !self.type_can_interior_write_reference(ty)
                            && !self.type_can_interior_write_reference(
                                &self.check_expr_type_probe(all[i]),
                            )
                    }
                    _ => false,
                }
        };
        let shared: Vec<bool> = (0..all.len()).map(shared).collect();
        self.hold_borrows_a_call_may_store(&all, receiver.is_some(), &kept, &|i| shared[i]);
        // A method call may carry no position of its own; its receiver or first argument
        // does.
        let span = if span == crate::syntax::Span::default() {
            all.iter()
                .map(|e| match e {
                    Expr::Borrow(b) => b.expr.span(),
                    e => e.span(),
                })
                .find(|s| *s != crate::syntax::Span::default())
                .unwrap_or(span)
        } else {
            span
        };

        let mut holders: Vec<usize> = Vec::new();
        let mut depth = 0;
        for (i, arg) in all.iter().enumerate().filter(|&(i, _)| kept(i)) {
            if let Some(RefProvenance::Local(d)) = self.ref_provenance_of(arg) {
                if self.type_can_hold_reference(&self.check_expr_type_probe(arg)) {
                    holders.push(i);
                    depth = depth.max(d);
                }
            }
        }
        if holders.is_empty() {
            return;
        }

        for (i, arg) in all.iter().enumerate() {
            // Only a holder held by some *other* argument can be stored through this one.
            if !holders.iter().any(|&h| h != i) || (i == 0 && closure_keeps_nothing) {
                continue;
            }
            let is_receiver = receiver.is_some() && i == 0;
            let Some(target) = self.mutable_reference_target(arg, is_receiver) else {
                continue;
            };
            if !self.type_can_hold_reference(&target) {
                continue;
            }
            // No root means a temporary: nothing outlives the statement through it.
            if let Some((root, through_deref)) = crate::hir::places::root_use_through(arg) {
                // `&mut r` borrows the variable `r`, as in `store_target_of`.
                let borrows_the_variable =
                    matches!(arg, Expr::Borrow(b) if matches!(&*b.expr, Expr::Identifier(_)));
                if through_deref || (!borrows_the_variable && self.is_reference_use(root)) {
                    self.report_frame_escape(
                        &format!(
                            "this call is given a value that points into this function's \
                             stack frame, and a reference through `{}` it could store \
                             that value into, where it can outlive the function",
                            root.name
                        ),
                        &span,
                    );
                } else {
                    self.hold_in_local(root, depth, true, &span);
                    let others = all
                        .iter()
                        .enumerate()
                        .filter(|&(j, _)| j != i)
                        .map(|(_, e)| self.store_target_of(e));
                    if let Some(added) = Self::outermost(others.collect()) {
                        self.add_store_target(root, added, true);
                    }
                    self.check_writes_against_holds(Some(root), &span);
                }
            }
        }
    }

    /// Where a write through a `&mut` that `expr`'s value holds would land, when its value
    /// holds one to something that can hold a reference. See `BorrowCx::store_targets`.
    pub(crate) fn store_target_of(&self, expr: &Expr) -> Option<RefProvenance> {
        match expr {
            Expr::Borrow(b) if self.borrow_can_write_reference(b) => {
                if !self.type_can_hold_reference(&self.check_expr_type_probe(&b.expr)) {
                    return None;
                }
                // No root means a temporary: nothing outlives the statement through it.
                let (root, through_deref) = crate::hir::places::root_use_through(&b.expr)?;
                // `&mut r` borrows the variable `r`. `&mut *r` and `&mut r.field` write
                // through the reference `r` holds.
                let through_reference = through_deref
                    || (!matches!(&*b.expr, Expr::Identifier(_)) && self.is_reference_use(root));
                if !through_reference {
                    Some(RefProvenance::Local(self.scope_depth_of_use(root)))
                } else if self.current_param_use(root).is_some() {
                    Some(RefProvenance::External)
                } else {
                    // `&mut *r` writes wherever `r` does. Untracked, it may be anywhere.
                    Some(
                        self.binding_store_target_of_use(root)
                            .unwrap_or(RefProvenance::External),
                    )
                }
            }
            Expr::Identifier(id) => match self.current_param_use(id) {
                Some(pty) => self
                    .type_can_write_reference(pty)
                    .then_some(RefProvenance::External),
                None => self.binding_store_target_of_use(id),
            },
            Expr::StructInit(s) => Self::outermost(
                s.fields
                    .iter()
                    .map(|(_, e)| self.store_target_of(e))
                    .collect(),
            ),
            Expr::EnumVariant(v) => Self::outermost(
                v.payload
                    .iter()
                    .flatten()
                    .map(|e| self.store_target_of(e))
                    .collect(),
            ),
            Expr::MemberAccess(m) => self.store_target_of(&m.base),
            Expr::AsCast(c) => self.store_target_of(&c.expr),
            // A call's result may keep any `&mut` it was given.
            Expr::FunctionCall(c) => {
                Self::outermost(c.args.iter().map(|e| self.store_target_of(e)).collect())
            }
            Expr::MethodCall(c) => Self::outermost(
                std::iter::once(&*c.base)
                    .chain(c.args.iter())
                    .map(|e| self.store_target_of(e))
                    .collect(),
            ),
            _ => None,
        }
    }

    /// Of several store targets, the one that outlives the others: memory the caller owns,
    /// or else the shallowest block.
    fn outermost(targets: Vec<Option<RefProvenance>>) -> Option<RefProvenance> {
        targets.into_iter().flatten().reduce(|a, b| match (a, b) {
            (RefProvenance::Local(x), RefProvenance::Local(y)) => RefProvenance::Local(x.min(y)),
            _ => RefProvenance::External,
        })
    }

    fn add_store_target(&mut self, root: &IdentifierExpr, target: RefProvenance, adds: bool) {
        let old = if adds {
            self.binding_store_target_of_use(root)
        } else {
            None
        };
        if let Some(t) = Self::outermost(vec![old, Some(target)]) {
            self.set_binding_store_target(root, Some(t));
        }
    }

    /// Record the variable that the local `reference`, declared at `depth`, now points at, when
    /// `value` is `&mut` of a variable, or a reference that points at one (`rb` or `&mut *rb`).
    pub(crate) fn set_store_target_var(
        &mut self,
        reference: &crate::hir::env::Holder,
        value: &Expr,
        depth: usize,
        new_binding: bool,
    ) {
        let Some(key) = reference.local else {
            return;
        };
        let through = |r: &IdentifierExpr| {
            let var = self.store_target_var_of_use(r)?;
            let holders = self.known_field_holders(r).map(|holders| {
                let mut holders = holders.to_vec();
                holders.push(self.holder_of_use(r));
                holders
            });
            Some((var, holders))
        };
        let target = match value {
            Expr::Borrow(b) if b.is_mut => match &*b.expr {
                Expr::Identifier(v) => {
                    let var = self.holder_of_use(v);
                    let is_a_reference = matches!(
                        self.lookup_local(v).map(|(t, _)| t),
                        Some(Type::Ref(..) | Type::Borrow { .. } | Type::Pointer(..))
                    );
                    Some((var.clone(), (!is_a_reference).then(|| vec![var])))
                }
                Expr::Dereference(d) => match &*d.expr {
                    Expr::Identifier(r) => through(r),
                    _ => None,
                },
                _ => None,
            },
            Expr::Identifier(r) => through(r),
            _ => None,
        };
        match target {
            Some((variable, mut field_holders)) if variable.local != Some(key) => {
                if !new_binding {
                    let old = self
                        .borrow
                        .store_target_vars
                        .get(&key)
                        .filter(|old| old.depth == depth);
                    field_holders = field_holders.and_then(|mut holders| {
                        for alias in old?.field_holders.as_ref()? {
                            if !holders.contains(alias) {
                                holders.push(alias.clone());
                            }
                        }
                        Some(holders)
                    });
                }
                self.borrow.store_target_vars.insert(
                    key,
                    crate::hir::borrow_cx::LocalStoreTarget {
                        variable,
                        depth,
                        field_holders,
                    },
                );
            }
            _ => {
                self.borrow.store_target_vars.remove(&key);
            }
        }
    }

    /// The variable that `lhs` writes, when `lhs` is `*r` and `r` is a local bound to
    /// `&mut` of that variable, as a use with its ID. A later `let` can hide its name.
    pub(crate) fn store_target_use_of(&self, lhs: &Expr) -> Option<IdentifierExpr> {
        let Expr::Dereference(d) = lhs else {
            return None;
        };
        let Expr::Identifier(id) = &*d.expr else {
            return None;
        };
        let var = self.store_target_var_of_use(id)?;
        Some(IdentifierExpr {
            name: var.name.as_str().into(),
            span: id.span,
            local: var.local,
        })
    }

    /// The variable that the local of the use `r` points at, when it is bound to `&mut` of one.
    fn store_target_var_of_use(&self, r: &IdentifierExpr) -> Option<crate::hir::env::Holder> {
        let target = self.borrow.store_target_vars.get(&self.local_of_use(r)?)?;
        (target.depth == self.scope_depth_of_use(r)).then(|| target.variable.clone())
    }

    fn known_field_holders(&self, r: &IdentifierExpr) -> Option<&[crate::hir::env::Holder]> {
        let target = self.borrow.store_target_vars.get(&self.local_of_use(r)?)?;
        if target.depth != self.scope_depth_of_use(r)
            || (self.is_mutable_use(r) && target.depth != self.current_scope_depth())
        {
            return None;
        }
        target.field_holders.as_deref()
    }

    /// For `lhs = rhs`: record the `&mut` that `rhs` puts into a local. Returns that local.
    fn retarget_on_assign(&mut self, lhs: &Expr, rhs: &Expr) -> Option<IdentifierExpr> {
        if let Some(var) = self.store_target_use_of(lhs) {
            match self.store_target_of(rhs) {
                Some(target) => self.add_store_target(&var, target, false),
                None => self.set_binding_store_target(&var, None),
            }
            return Some(var);
        }
        let (root, through_deref) = crate::hir::places::root_use_through(lhs)?;
        let is_path = !matches!(lhs, Expr::Identifier(_));
        if through_deref || (is_path && self.is_reference_use(root)) {
            return None;
        }
        // A place whose type holds no reference cannot hold a `&mut` either.
        let target = if self.type_can_hold_reference(&self.check_expr_type_probe(lhs)) {
            self.store_target_of(rhs)
        } else {
            None
        };
        match target {
            Some(target) => {
                self.add_store_target(root, target, is_path);
                Some(root.clone())
            }
            None => {
                if !is_path {
                    self.set_binding_store_target(root, None);
                }
                None
            }
        }
    }

    /// A local that holds a `&mut` must not also hold a reference that the `&mut`'s target
    /// outlives: a write through the first could store the second there.
    fn check_writes_against_holds(
        &mut self,
        root: Option<&IdentifierExpr>,
        span: &crate::syntax::Span,
    ) {
        let Some(root) = root else { return };
        let held = self.binding_ref_provenance_of_use(root);
        let target = self.binding_store_target_of_use(root);
        let ty = self.type_of_local(root).cloned();
        self.report_write_conflict(Some(&root.name), ty.as_ref(), held, target, span);
    }

    fn report_write_conflict(
        &mut self,
        root: Option<&crate::symbol::Symbol>,
        ty: Option<&Type>,
        held: Option<RefProvenance>,
        target: Option<RefProvenance>,
        span: &crate::syntax::Span,
    ) {
        let (Some(RefProvenance::Local(depth)), Some(target)) = (held, target) else {
            return;
        };
        let what = match root {
            Some(r) => format!("`{r}`"),
            None => "this value".to_string(),
        };
        let (holds, through) = if ty.is_none_or(|ty| self.type_holds_a_mut_reference(ty)) {
            ("`&mut` to", "`&mut`")
        } else {
            ("`&` to a `SharedCell` in", "`&`")
        };
        let message = match target {
            RefProvenance::External => format!(
                "{what} holds a {holds} memory the caller owns and a reference to a variable \
                 of this function. A write through the {through} can store that reference where \
                 it outlives the function"
            ),
            RefProvenance::Local(t) if depth > t => format!(
                "{what} holds a {holds} a variable of an outer block and a reference to a \
                 variable of an inner block. A write through the {through} can store that \
                 reference where it outlives its block. Declare both variables in the same block"
            ),
            RefProvenance::Local(_) => return,
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4005,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// Whether code can store a reference in a value of type `ty` behind a `&`: the value holds a
    /// `SharedCell<U>`, and a `U` can hold a reference. A struct with a `SharedCell<&i64>` does. One
    /// with a `SharedCell<i64>` and a `&i64` does not. A `PhantomData<T>` counts as a `T`, because a
    /// handle such as `Arc<T>` reaches its value through a raw pointer.
    pub(crate) fn type_can_interior_write_reference(&self, ty: &Type) -> bool {
        self.type_can_interior_write_reference_in(ty, &mut std::collections::HashSet::new())
    }

    fn type_can_interior_write_reference_in(
        &self,
        ty: &Type,
        seen: &mut std::collections::HashSet<String>,
    ) -> bool {
        let (name, args): (_, &[Type]) = match ty {
            Type::Borrow { inner, .. }
            | Type::Ref(inner, _)
            | Type::Pointer(inner, ..)
            | Type::Pinned(inner, _)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner) => {
                return self.type_can_interior_write_reference_in(inner, seen)
            }
            Type::Struct(name, _) | Type::Enum(name, _) => (name, &[]),
            Type::GenericInstance(base, args) => match &**base {
                Type::Struct(name, _) | Type::Enum(name, _) => (name, args),
                _ => return false,
            },
            _ => return false,
        };
        match name.rsplit("::").next() {
            Some("SharedCell") => args.iter().any(|t| self.type_can_hold_reference(t)),
            Some("PhantomData") => {
                (args.iter()).any(|t| self.type_can_interior_write_reference_in(t, seen))
            }
            _ => {
                seen.insert(format!("{name}<{args:?}>"))
                    && (self.declared_part_types(name, args).iter())
                        .any(|t| self.type_can_interior_write_reference_in(t, seen))
            }
        }
    }

    /// Whether code can store a reference through the borrow `b`: a `&mut`, or a `&` to a value
    /// that `type_can_interior_write_reference` accepts.
    fn borrow_can_write_reference(&self, b: &BorrowExpr) -> bool {
        b.is_mut || self.type_can_interior_write_reference(&self.check_expr_type_probe(&b.expr))
    }

    /// The same, for the type of the variable `local`.
    fn local_can_interior_write_reference(&self, local: Option<crate::syntax::LocalId>) -> bool {
        local
            .and_then(|local| self.local_types.get(&local))
            .is_some_and(|ty| self.type_can_interior_write_reference(ty))
    }

    /// Can a value of this type write a reference somewhere: does it hold a `&mut` to
    /// something that can hold a reference? A raw pointer is left out, as in
    /// `type_can_hold_reference`, and so is a type parameter.
    pub(crate) fn type_can_write_reference(&self, ty: &Type) -> bool {
        self.type_can_write_reference_in(ty, &mut std::collections::HashSet::new())
    }

    fn type_can_write_reference_in(
        &self,
        ty: &Type,
        seen: &mut std::collections::HashSet<String>,
    ) -> bool {
        match ty {
            Type::Borrow {
                inner,
                is_mut: true,
                ..
            } => self.type_can_hold_reference(inner),
            // Through a shared reference, only a `SharedCell` can be written.
            Type::Borrow { inner, .. } => self.type_can_interior_write_reference(inner),
            Type::Pinned(inner, _)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner) => self.type_can_write_reference_in(inner, seen),
            Type::Struct(name, _) | Type::Enum(name, _) => {
                if !seen.insert(name.to_string()) {
                    return false;
                }
                self.declared_part_types(name, &[])
                    .iter()
                    .any(|t| self.type_can_write_reference_in(t, seen))
            }
            Type::GenericInstance(base, args) => match &**base {
                Type::Struct(name, _) | Type::Enum(name, _) => {
                    if !seen.insert(format!("{name}<{args:?}>")) {
                        return false;
                    }
                    self.declared_part_types(name, args)
                        .iter()
                        .any(|t| self.type_can_write_reference_in(t, seen))
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// Whether a value of type `ty` holds a `&mut`, in itself or in a part. A copy of such a
    /// value would give two `&mut` to one place.
    pub(crate) fn type_holds_a_mut_reference(&self, ty: &Type) -> bool {
        self.type_holds_a_mut_reference_in(ty, &mut std::collections::HashSet::new())
    }

    fn type_holds_a_mut_reference_in(
        &self,
        ty: &Type,
        seen: &mut std::collections::HashSet<String>,
    ) -> bool {
        match ty {
            Type::Borrow { is_mut, .. } => *is_mut,
            Type::Pinned(inner, _)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner) => self.type_holds_a_mut_reference_in(inner, seen),
            Type::Struct(name, _) | Type::Enum(name, _) => {
                if !seen.insert(name.to_string()) {
                    return false;
                }
                self.declared_part_types(name, &[])
                    .iter()
                    .any(|t| self.type_holds_a_mut_reference_in(t, seen))
            }
            Type::GenericInstance(base, args) => match &**base {
                Type::Struct(name, _) | Type::Enum(name, _) => {
                    if !seen.insert(format!("{name}<{args:?}>")) {
                        return false;
                    }
                    self.declared_part_types(name, args)
                        .iter()
                        .any(|t| self.type_holds_a_mut_reference_in(t, seen))
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// A call may store any reference it is given through any `&mut` it is given whose target
    /// can hold one, as the escape check above assumes. So after the call, the variable that
    /// `&mut` reaches holds the borrows of the other arguments: `set_r(&mut h, &y)` and
    /// `v.push(&y)` leave `h` and `v` borrowing `y`. An argument that `kept` says no for, whose
    /// parameter says `!keeps`, is stored nowhere.
    ///
    /// When the `&mut` reaches what a reference parameter `p` points at, the store lands in
    /// memory of the caller. The caller can read it after this function returns, so the borrows
    /// that `p` gets here last until then.
    ///
    /// `shared` says yes for an argument whose parameter is a `&`: nothing is stored through it.
    fn hold_borrows_a_call_may_store(
        &mut self,
        all: &[&Expr],
        has_receiver: bool,
        kept: &dyn Fn(usize) -> bool,
        shared: &dyn Fn(usize) -> bool,
    ) {
        if self.speculating {
            return;
        }
        struct StoreDestination<'e> {
            arg_index: usize,
            expr: &'e Expr,
            target: Type,
            is_direct: bool,
        }
        let mut destinations: Vec<StoreDestination<'_>> = Vec::new();
        for (i, arg) in all.iter().enumerate() {
            if shared(i) {
                continue;
            }
            match self.mutable_reference_target(arg, has_receiver && i == 0) {
                Some(target) if crate::hir::places::root_use_through(arg).is_some() => {
                    destinations.push(StoreDestination {
                        arg_index: i,
                        expr: arg,
                        target,
                        is_direct: true,
                    });
                }
                _ => {
                    let arg_ty = self.check_expr_type_probe(arg);
                    if crate::hir::places::root_use_through(arg).is_some()
                        && self.type_can_write_reference(&arg_ty)
                    {
                        destinations.push(StoreDestination {
                            arg_index: i,
                            expr: arg,
                            target: arg_ty,
                            is_direct: false,
                        });
                    } else {
                        let mut wrapped = Vec::new();
                        self.wrapped_mutable_references(arg, &mut wrapped);
                        destinations.extend(wrapped.into_iter().map(|(expr, target)| {
                            StoreDestination {
                                arg_index: i,
                                expr,
                                target,
                                is_direct: false,
                            }
                        }));
                    }
                }
            }
        }
        let mut holders: Vec<(usize, bool, Option<_>, StoreHolder)> = Vec::new();
        for dest in destinations {
            let (i, arg, target, is_direct) =
                (dest.arg_index, dest.expr, dest.target, dest.is_direct);
            if !self.type_can_hold_reference(&target) {
                continue;
            }
            let Some((root, through_deref)) = crate::hir::places::root_use_through(arg) else {
                continue;
            };
            let borrows_the_variable =
                matches!(arg, Expr::Borrow(b) if matches!(&*b.expr, Expr::Identifier(_)));
            // `links.left`, with `left : &mut Holder`, is a reference read out of `links`.
            let arg_ty = self.check_expr_type_probe(arg);
            let reads_a_reference = !matches!(arg, Expr::Borrow(_))
                && (matches!(arg_ty, Type::Borrow { .. } | Type::Pointer(..))
                    || self.type_can_write_reference(&arg_ty));
            // A call that gets `&mut c` can store through a field `h : &mut Holder` of `c`. So
            // the store lands in `h` too, as for a reference read from `c`.
            let writes_through_a_field = self.type_can_write_reference(&target);
            // `g` after `let mut g = m.lock()`. The guard `g` writes to `m` through a raw pointer, so
            // its type does not say that it can. A store through `g` lands in `m`.
            let guard = (self.holders_through_mut_reference(root).iter().skip(1))
                .any(|h| self.local_can_interior_write_reference(h.local))
                .then(|| self.holder_of_use(root));
            if !through_deref
                && guard.is_none()
                && !reads_a_reference
                && !writes_through_a_field
                && (borrows_the_variable || !self.is_reference_use(root))
            {
                holders.push((
                    i,
                    is_direct,
                    None,
                    StoreHolder {
                        for_caller: false,
                        ..self.store_holder_of_use(root)
                    },
                ));
                continue;
            }
            holders.extend(
                self.holders_through_mut_reference(root)
                    .into_iter()
                    .map(|holder| (i, is_direct, guard.clone(), holder)),
            );
        }
        for (
            i,
            is_direct,
            guard,
            StoreHolder {
                name: holder,
                local,
                depth,
                for_caller,
                ..
            },
        ) in holders
        {
            let held = |is_mut: bool, path: Vec<String>| crate::hir::env::BorrowRecord {
                is_mut,
                scope_depth: depth,
                borrower: Some(crate::hir::env::Holder {
                    name: holder.to_string(),
                    local,
                }),
                path,
                carried_from: None,
                through_reference: false,
            };
            for (j, other) in all.iter().enumerate() {
                // `g.get().push(r)` stores `r` in `m`, and not the `&mut g` of its receiver.
                let guard = guard.as_ref().filter(|_| j == i);
                let is_the_holder = |name: &str, var: Option<crate::syntax::LocalId>| {
                    (name == holder.as_ref() && var == local)
                        || guard.is_some_and(|g| g.name == name && g.local == var)
                };
                if (j == i && is_direct) || !kept(j) {
                    continue;
                }
                // A value that holds no reference, such as a number, gives the holder none.
                let other_ty = self.check_expr_type_probe(other);
                if !self.type_can_hold_reference(&other_ty) {
                    continue;
                }
                let mut made = Vec::new();
                // A `&mut` variable that the argument reads, as in `v.get_ref(0)`: the call can
                // store a reference to what `v` points at.
                let mut read: Vec<crate::hir::borrow_cx::BorrowedVar> = Vec::new();
                self.visit_value_parts(
                    other,
                    &mut |e, _| {
                        match e {
                            Expr::Borrow(b) => made.push(((*b.expr).clone(), b.is_mut)),
                            Expr::Identifier(id)
                                if matches!(
                                    self.type_of_local(id),
                                    Some(Type::Borrow { is_mut: true, .. })
                                ) =>
                            {
                                let var = self.borrowed_var_of_use(id);
                                if !is_the_holder(&var.name, var.local) && !read.contains(&var) {
                                    read.push(var);
                                }
                            }
                            _ => {}
                        }
                        true
                    },
                    &mut |_| {},
                );
                let mut passed_on: Vec<IdentifierExpr> = Vec::new();
                self.collect_passed_on_vars(other, &mut passed_on);
                let read_is_mut = matches!(other_ty, Type::Borrow { is_mut: true, .. })
                    || self.type_can_write_reference(&other_ty);
                let mut records: Vec<(crate::hir::borrow_cx::BorrowedVar, _)> = read
                    .into_iter()
                    .map(|var| (var, held(read_is_mut, Vec::new())))
                    .collect();
                for (place, is_mut) in made {
                    let Some((_, path)) = Self::extract_base_and_path(&place) else {
                        // `&*r` points where `r` points.
                        if self.reborrow_base_and_path(&place).is_some() {
                            let r =
                                crate::hir::places::root_use(&place).expect("a place has a root");
                            passed_on.push(r.clone());
                        }
                        continue;
                    };
                    let base = crate::hir::places::root_use(&place).expect("a place has a root");
                    let var = self.borrowed_var_of_use(base);
                    if is_the_holder(&var.name, var.local) {
                        continue;
                    }
                    // `&r.f` with `r` a reference points where `r` points.
                    if self.is_reference_use(base) {
                        passed_on.push(base.clone());
                        continue;
                    }
                    records.push((var, held(is_mut, path)));
                }
                // The value of `let h = ..` is checked after the `let`, so the name `h` finds the
                // new `h`. So each variable here is found by its ID.
                let passed_on: Vec<crate::hir::env::Holder> = passed_on
                    .iter()
                    .map(|var| self.holder_of_use(var))
                    .filter(|var| !is_the_holder(&var.name, var.local))
                    .collect();
                // `keep(h, r)` after `let r = v.get_ref(0)` gives `h` the borrows that `r` holds.
                let passes_a_borrow = passed_on
                    .iter()
                    .any(|var| !self.borrow.borrowed_by(var).is_empty());
                if for_caller && (!records.is_empty() || passes_a_borrow) {
                    self.borrow
                        .held_until_return
                        .insert(crate::hir::env::Holder {
                            name: holder.to_string(),
                            local,
                        });
                }
                for (var, record) in records {
                    self.borrow.record(&var, record);
                }
                let to = crate::hir::env::Holder {
                    name: holder.to_string(),
                    local,
                };
                for source in passed_on {
                    self.copy_borrows_through_tracked(&source, &to, depth);
                }
            }
        }
    }

    /// Adds to `out` each variable whose references the value of `expr` can hold. A call that
    /// stores this value gives the holder the borrows of those variables. One example for each
    /// kind of expression, with `r` and `s` variables that hold a reference:
    ///
    /// - a variable: `r`
    /// - a field: `s.f` gives `s`
    /// - a dereference: `*r` gives `r`
    /// - a struct or enum literal: `Pair { a : r, n : 1 }` gives `r`, and not the parts that
    ///   hold no reference
    /// - an `if`, a `match` or an `unsafe` block: the value of each branch, so
    ///   `if c { r } else { s }` gives `r` and `s`
    /// - a call of a function or a closure: each argument that can hold a reference, so
    ///   `pick(r, 1)` gives `r`
    /// - a borrow: `&s` gives `s`. The call of a method of a struct borrows its receiver, so
    ///   `s.get()` gives `s`
    pub(crate) fn collect_passed_on_vars(&self, expr: &Expr, out: &mut Vec<IdentifierExpr>) {
        if let Some(values) = crate::syntax::branch_values(expr) {
            for value in values {
                self.collect_passed_on_vars(value, out);
            }
            return;
        }
        match expr {
            Expr::Identifier(id)
                if self.type_can_hold_reference(&self.check_expr_type_probe(expr)) =>
            {
                out.push(id.clone());
            }
            Expr::MemberAccess(m) => {
                if Self::extract_base_and_path(expr).is_some() {
                    out.push(
                        crate::hir::places::root_use(expr)
                            .expect("a place has a root")
                            .clone(),
                    );
                } else {
                    self.collect_passed_on_vars(&m.base, out);
                }
            }
            Expr::Dereference(d) => self.collect_passed_on_vars(&d.expr, out),
            Expr::Borrow(b) => self.collect_passed_on_vars(&b.expr, out),
            Expr::StructInit(s) => {
                for (_, f) in &s.fields {
                    if self.type_can_hold_reference(&self.check_expr_type_probe(f)) {
                        self.collect_passed_on_vars(f, out);
                    }
                }
            }
            Expr::EnumVariant(v) => {
                for f in v.payload.iter().flatten() {
                    if self.type_can_hold_reference(&self.check_expr_type_probe(f)) {
                        self.collect_passed_on_vars(f, out);
                    }
                }
            }
            Expr::FunctionCall(c) => {
                let summary = self.call_summary(c);
                let not_kept = self.not_kept_by(c.name.as_ref());
                for (i, a) in c.args.iter().enumerate() {
                    if Self::call_arg_flow(summary, not_kept, i) != ArgFlow::NotInResult
                        && self.type_can_hold_reference(&self.check_expr_type_probe(a))
                    {
                        self.collect_passed_on_vars(a, out);
                    }
                }
            }
            _ => {}
        }
    }

    pub(crate) fn store_holders_through(
        &self,
        mut base: &Expr,
        root: &IdentifierExpr,
    ) -> Vec<StoreHolder> {
        loop {
            if matches!(
                self.check_expr_type_probe(base),
                Type::Borrow { is_mut: true, .. }
            ) {
                let holders = self.holders_through_mut_reference(root);
                if let Expr::Identifier(id) = base {
                    if let Some(locals) = self.known_field_holders(id) {
                        return holders
                            .into_iter()
                            .filter(|h| {
                                locals
                                    .iter()
                                    .any(|l| l.local == h.local && l.name == h.name.as_ref())
                            })
                            .map(|h| StoreHolder {
                                for_caller: false,
                                ..h
                            })
                            .collect();
                    }
                }
                return holders;
            }
            base = match base {
                Expr::MemberAccess(m) => &m.base,
                Expr::Dereference(d) => &d.expr,
                Expr::IndexAccess(i) => &i.base,
                _ => return Vec::new(),
            };
        }
    }

    /// The variable of the use `id`, as a holder of what a store puts in it.
    pub(crate) fn store_holder_of_use(&self, id: &IdentifierExpr) -> StoreHolder {
        let local = self.holder_of_use(id).local;
        StoreHolder {
            name: id.name.clone(),
            local,
            depth: self.scope_depth_of_use(id) + 1,
            holds_references: self
                .type_of_local(id)
                .is_some_and(|ty| self.type_can_hold_reference(ty)),
            for_caller: self.declared_once(&id.name)
                && (local.and_then(|l| self.borrow.current_params.get(&l)))
                    .is_some_and(|t| self.type_can_write_reference(t)),
        }
    }

    fn holders_through_mut_reference(&self, root: &IdentifierExpr) -> Vec<StoreHolder> {
        let start = self.store_holder_of_use(root);
        let mut reached = Vec::new();
        let mut pending = vec![start.clone()];
        while let Some(holder) = pending.pop() {
            if !reached.contains(&holder) {
                pending.extend(self.borrow.mut_borrowed_by(
                    &holder,
                    |var| self.store_holder_of_use(&var.as_use()),
                    |var| self.local_can_interior_write_reference(var.local),
                ));
                reached.push(holder);
            }
        }
        reached.retain(|holder| {
            (holder.name == start.name && holder.local == start.local) || holder.holds_references
        });
        reached
    }

    /// Whether `e` is an operator, or a call whose result can hold no reference. The value of
    /// such an expression is a number or the like, so it passes no borrow on.
    pub(crate) fn gives_a_value_with_no_reference(&self, e: &Expr) -> bool {
        matches!(
            e,
            Expr::BinaryOp(_) | Expr::UnaryOp(_) | Expr::RelationalOp(_) | Expr::LogicalOp(_)
        ) || (matches!(e, Expr::FunctionCall(_) | Expr::MethodCall(_))
            && !self.type_can_hold_reference(&self.check_expr_type_probe(e)))
    }

    /// Walks the parts of `expr` whose references its value can hold, and calls `visit` on each
    /// with how the value keeps that part. `visit` returns false to skip the inside of a part.
    /// `skipped` gets each part that the value cannot hold: a value with no reference, the
    /// condition of an `if`, and an argument that the call neither returns nor stores.
    pub(crate) fn visit_value_parts<'e>(
        &self,
        expr: &'e Expr,
        visit: &mut dyn FnMut(&'e Expr, ValuePart) -> bool,
        skipped: &mut dyn FnMut(&'e Expr),
    ) {
        self.visit_value_parts_with(expr, ValuePart::Into, visit, skipped);
    }

    fn visit_value_parts_with<'e>(
        &self,
        expr: &'e Expr,
        flow: ValuePart,
        visit: &mut dyn FnMut(&'e Expr, ValuePart) -> bool,
        skipped: &mut dyn FnMut(&'e Expr),
    ) {
        crate::syntax::visit_expr_pruned(expr, &mut |e| {
            if self.gives_a_value_with_no_reference(e) {
                skipped(e);
                return false;
            }
            // The references that `&place` holds are the value of `place`.
            if let (Expr::Borrow(b), ValuePart::HeldOnly) = (e, flow) {
                self.visit_value_parts_with(&b.expr, ValuePart::Into, visit, skipped);
                return false;
            }
            if !visit(e, flow) {
                return false;
            }
            match e {
                Expr::If(i) => {
                    skipped(&i.cond);
                    for block in std::iter::once(&i.then_block).chain(&i.else_block) {
                        crate::syntax::visit_exprs_pruned(block, &mut |part| {
                            self.visit_value_parts_with(part, flow, visit, skipped);
                            false
                        });
                    }
                    false
                }
                Expr::FunctionCall(fc) => {
                    let summary = self.call_summary(fc);
                    if !matches!(summary, ReturnProvenance::FromParams { .. }) {
                        return true;
                    }
                    let not_kept = self.not_kept_by(fc.name.as_ref());
                    for (i, arg) in fc.args.iter().enumerate() {
                        match summary.flow_of(i) {
                            ArgFlow::Into => self.visit_value_parts_with(arg, flow, visit, skipped),
                            // Only a reference argument has an outer `&` that the result does
                            // not keep. Every borrow inside an owned argument is a held one.
                            ArgFlow::HeldOnly => {
                                let held_flow = match self.check_expr_type_probe(arg) {
                                    Type::Borrow { .. } if flow != ValuePart::Stored => {
                                        ValuePart::HeldOnly
                                    }
                                    _ => flow,
                                };
                                self.visit_value_parts_with(arg, held_flow, visit, skipped)
                            }
                            ArgFlow::NotInResult if Self::param_not_kept(not_kept, i) => {
                                skipped(arg);
                            }
                            // The call may store this argument into another argument that it
                            // returns, so the returned value holds the argument directly.
                            ArgFlow::NotInResult => {
                                self.visit_value_parts_with(arg, ValuePart::Stored, visit, skipped)
                            }
                        }
                    }
                    false
                }
                _ => true,
            }
        });
    }

    pub(crate) fn wrapped_mutable_references<'e>(
        &self,
        expr: &'e Expr,
        out: &mut Vec<(&'e Expr, Type)>,
    ) {
        let gives_mut = || self.mutable_reference_target(expr, false).is_some();
        let parts: Vec<&Expr> = match expr {
            Expr::If(_) | Expr::Match(_) | Expr::UnsafeBlock(_) => {
                crate::syntax::branch_values(expr).unwrap_or_default()
            }
            Expr::StructInit(s) => s.fields.iter().map(|(_, e)| e).collect(),
            Expr::EnumVariant(v) => v.payload.iter().flatten().collect(),
            Expr::Array(a) => a.elements.iter().collect(),
            Expr::Borrow(b) if self.borrow_can_write_reference(b) => vec![&*b.expr],
            Expr::Dereference(d) => vec![&*d.expr],
            Expr::FunctionCall(c) if gives_mut() => c.args.iter().collect(),
            // `m.lock()` gives a guard that can store a reference in `m`.
            Expr::FunctionCall(c)
                if self.type_can_hold_reference(&self.check_expr_type_probe(expr)) =>
            {
                let is_a_cell = |a: &&Expr| {
                    matches!(self.check_expr_type_probe(a), Type::Borrow { inner, .. }
                        if self.type_can_interior_write_reference(&inner))
                };
                c.args.iter().filter(is_a_cell).collect()
            }
            Expr::MethodCall(c) if gives_mut() => {
                std::iter::once(&*c.base).chain(c.args.iter()).collect()
            }
            _ => return,
        };
        for part in parts {
            match self.mutable_reference_target(part, false) {
                Some(target) if Self::place_root_through(part).is_some() => {
                    out.push((part, target))
                }
                _ => self.wrapped_mutable_references(part, out),
            }
        }
    }

    /// The parameter types of the function that `call` calls, in the order of its arguments. A
    /// method's receiver comes first. `None` when the callee is not known here.
    fn parameter_types_of_call(&mut self, call: &Expr) -> Option<Vec<Type>> {
        match call {
            Expr::FunctionCall(c) => {
                if let Some(f) = self.env.functions.get(&c.name) {
                    return Some(f.2.clone());
                }
                let declared = self.env.syntax_functions.get(&c.name).copied().or_else(|| {
                    self.mono
                        .functions
                        .iter()
                        .find(|(f, _)| f.name == c.name)
                        .map(|(f, _)| f)
                });
                declared.map(|f| f.params.iter().map(|(_, t)| t.clone()).collect())
            }
            Expr::MethodCall(m) => {
                let receiver = self.check_expr_type_probe(&m.base);
                let speculating = std::mem::replace(&mut self.speculating, true);
                let method = self.resolve_method_in_impls(
                    &receiver,
                    &m.method_name,
                    &mut std::collections::HashMap::new(),
                );
                self.speculating = speculating;
                let (f, _) = method?;
                let takes_self = f.params.first().is_some_and(|(n, _)| n.as_ref() == "self");
                takes_self.then(|| f.params.into_iter().map(|(_, t)| t).collect())
            }
            _ => None,
        }
    }

    /// The type a mutable reference argument points at, when it is one: `&mut x` gives the
    /// type of `x`; a variable of type `&mut T` or `*mut T` gives `T`; a receiver is taken
    /// to be one, since the method may borrow it mutably.
    fn mutable_reference_target(&self, arg: &Expr, is_receiver: bool) -> Option<Type> {
        if let Expr::Borrow(b) = arg {
            return (self.borrow_can_write_reference(b))
                .then(|| self.check_expr_type_probe(&b.expr));
        }
        let ty = self.check_expr_type_probe(arg);
        match &ty {
            Type::Borrow {
                inner,
                is_mut: true,
                ..
            }
            | Type::Pointer(inner, _, true) => Some((**inner).clone()),
            Type::Borrow { inner, .. } if self.type_can_interior_write_reference(inner) => {
                Some((**inner).clone())
            }
            Type::Borrow { .. } | Type::Pointer(..) | Type::Ref(..) => None,
            _ if is_receiver => Some(ty),
            _ => None,
        }
    }

    /// The type of an expression that has already been checked, read without recording
    /// anything: no moves, no borrows, no diagnostics.
    pub(crate) fn check_expr_type_probe(&self, expr: &Expr) -> Type {
        match expr {
            // A name with an ID has the type of its local, also when a nearer variable of its name
            // hides it, as in a fact of the prover, and after the scope of the local ends.
            Expr::Identifier(id) => (self.type_of_local(id))
                .or_else(|| self.local_types.get(&id.local?))
                .cloned()
                .unwrap_or(Type::Unknown),
            Expr::Borrow(b) => Type::Borrow {
                inner: Box::new(self.check_expr_type_probe(&b.expr)),
                mem_space: None,
                is_mut: b.is_mut,
                region_id: self.scopes.len(),
            },
            Expr::Dereference(d) => match self.check_expr_type_probe(&d.expr) {
                Type::Borrow { inner, .. } | Type::Pointer(inner, ..) | Type::Ref(inner, _) => {
                    *inner
                }
                _ => Type::Unknown,
            },
            Expr::MemberAccess(m) => {
                let base = self.check_expr_type_probe(&m.base);
                let base = match base {
                    Type::Borrow { inner, .. } | Type::Pointer(inner, ..) | Type::Ref(inner, _) => {
                        *inner
                    }
                    other => other,
                };
                let (name, args) = match &base {
                    Type::Struct(n, _) => (n.clone(), Vec::new()),
                    Type::GenericInstance(b, a) => match &**b {
                        Type::Struct(n, _) => (n.clone(), a.clone()),
                        _ => return Type::Unknown,
                    },
                    _ => return Type::Unknown,
                };
                self.struct_field_type(&name, &args, &m.member)
                    .unwrap_or(Type::Unknown)
            }
            Expr::StructInit(s) => Type::Struct(s.name.clone(), None),
            // An element of a tensor is a number, and `out[g]` of a tensor with more dimensions
            // is a tensor of the rest. Neither holds a reference, so a store into one, such as
            // `y[r] = lanes::sum(&part, 256)` or `lanes::copy(&mut out[g], &acc[w], ..)`, keeps
            // nothing. A lane `v[k]` of a vector is a number too.
            Expr::IndexAccess(ix) => {
                let base = match self.check_expr_type_probe(&ix.base) {
                    Type::Borrow { inner, .. } | Type::Ref(inner, _) => *inner,
                    other => other,
                };
                match base {
                    Type::Tensor(el, dims, _) if dims.len() <= 1 => Type::Scalar(el),
                    Type::Simd(el, _) => Type::Scalar(el),
                    Type::Tensor(el, dims, top) if !matches!(&*ix.index, Expr::Range(_)) => {
                        Type::Tensor(el, dims[1..].to_vec(), top)
                    }
                    _ => Type::Unknown,
                }
            }
            // A cast's type is the type it names, when the checker can see into
            // that type. An integer cast is not Unknown, so it does not count as
            // a value that can hold a reference. A name the checker cannot find,
            // such as an alias or Self, stays Unknown, so the escape gate stays
            // conservative.
            Expr::AsCast(c) => {
                if self.type_is_visible_for_escape(&c.target_ty) {
                    c.target_ty.clone()
                } else {
                    Type::Unknown
                }
            }
            // A call to a function the checker has resolved: its declared return type.
            Expr::FunctionCall(fc) => {
                if let Some(f) = self.env.functions.get(&fc.name) {
                    return f.0.clone();
                }
                self.mono
                    .functions
                    .iter()
                    .find(|(f, _)| f.name == fc.name)
                    .map(|(f, _)| f.return_type.clone())
                    .unwrap_or(Type::Unknown)
            }

            Expr::UnaryOp(u) if u.op == UnaryOp::Try => {
                let inner = self.check_expr_type_probe(&u.expr);
                crate::hir::check::tasks::result_parts(&inner)
                    .map(|(ok, _)| ok)
                    .unwrap_or(Type::Unknown)
            }
            // Anything else: unknown, which the escape gate treats as "could hold one".
            _ => Type::Unknown,
        }
    }

    /// The declared type of `field` in struct `name`, with the struct's parameters
    /// substituted from `args`.
    pub(crate) fn struct_field_type(
        &self,
        name: &crate::symbol::Symbol,
        args: &[Type],
        field: &crate::symbol::Symbol,
    ) -> Option<Type> {
        let base = name.split('<').next().unwrap_or(name);
        let (generics, fields): (Vec<String>, Vec<(crate::symbol::Symbol, Type)>) =
            if let Some(s) = self.env.structs.get(base) {
                (
                    s.generics.iter().map(|g| g.name().to_string()).collect(),
                    s.fields.clone(),
                )
            } else {
                let s = self
                    .mono
                    .generated_structs
                    .iter()
                    .find(|s| s.name.as_ref() == base)?;
                (
                    s.generics.iter().map(|g| g.name().to_string()).collect(),
                    s.fields.clone(),
                )
            };
        let mapping: std::collections::HashMap<crate::symbol::Symbol, Type> = generics
            .iter()
            .zip(args.iter())
            .map(|(g, a)| (g.as_str().into(), a.clone()))
            .collect();
        fields
            .iter()
            .find(|(n, _)| n == field)
            .map(|(_, t)| t.substitute(&mapping))
    }

    /// The sub-expressions that `expr` evaluates as parts of itself: the parts of a value, and
    /// the operands of an operator. Blocks are not entered.
    fn value_parts(expr: &Expr) -> Vec<&Expr> {
        match expr {
            Expr::BinaryOp(o) => vec![&*o.lhs, &*o.rhs],
            Expr::RelationalOp(o) => vec![&*o.lhs, &*o.rhs],
            Expr::LogicalOp(o) => vec![&*o.lhs, &*o.rhs],
            Expr::UnaryOp(o) => vec![&*o.expr],
            Expr::StructInit(s) => s.fields.iter().map(|(_, e)| e).collect(),
            Expr::EnumVariant(v) => v.payload.iter().flatten().collect(),
            Expr::Array(a) => a.elements.iter().collect(),
            Expr::Transfer(t) => vec![&*t.expr],
            Expr::MemberAccess(m) => vec![&*m.base],
            Expr::IndexAccess(i) => vec![&*i.base],
            Expr::Borrow(b) => vec![&*b.expr],
            Expr::Dereference(d) => vec![&*d.expr],
            Expr::AsCast(c) => vec![&*c.expr],
            _ => Vec::new(),
        }
    }

    /// The variables whose value `expr` can be: `a` for `a`, and `a` and `b` for
    /// `if c { a } else { b }` and for a `match` whose arms end in `a` and `b`, and the handle
    /// `h` for `h.join()`.
    pub(crate) fn value_variables(expr: &Expr) -> Vec<crate::syntax::IdentifierExpr> {
        fn add(expr: &Expr, found: &mut Vec<crate::syntax::IdentifierExpr>) {
            let mut add_block = |stmts: &[Statement]| {
                if let Some(Statement::ExprStmt(e)) = stmts.last() {
                    if !e.has_semi {
                        add(&e.expr, found);
                    }
                }
            };
            match expr {
                Expr::Identifier(id) => found.push(id.clone()),
                // `h.join()` gives the value of the task, which the handle `h` holds.
                Expr::FunctionCall(_) => {
                    if let Some(handle) = crate::syntax::task_join_handle(expr) {
                        add(handle, found);
                    }
                }
                // `f as || -> i64` is `f`, with the type written out.
                Expr::AsCast(c) => add(&c.expr, found),
                Expr::If(i) => {
                    add_block(&i.then_block);
                    add_block(i.else_block.as_deref().unwrap_or_default());
                }
                Expr::Match(m) => m.arms.iter().for_each(|a| add_block(&a.body)),
                _ => {}
            }
        }
        let mut found = Vec::new();
        add(expr, &mut found);
        found
    }

    /// The variable a place expression is rooted in, and whether the path goes through a
    /// dereference on the way. Unlike `place_root`, this follows field reads too.
    pub(crate) fn place_root_through(expr: &Expr) -> Option<(crate::symbol::Symbol, bool)> {
        match expr {
            Expr::Identifier(id) => Some((id.name.clone(), false)),
            Expr::MemberAccess(m) => Self::place_root_through(&m.base),
            Expr::IndexAccess(i) => Self::place_root_through(&i.base),
            Expr::Borrow(b) => Self::place_root_through(&b.expr),
            Expr::Dereference(d) => Self::place_root_through(&d.expr).map(|(r, _)| (r, true)),
            _ => None,
        }
    }

    /// Is the variable `var` a reference or pointer, so that storing through it reaches memory
    /// this function does not own? This finds the variable by its ID. A name with no ID names no
    /// variable, so the answer is no.
    pub(crate) fn is_reference_var(&self, var: &crate::hir::borrow_cx::BorrowedVar) -> bool {
        var.local.is_some() && self.is_reference_use(&var.as_use())
    }

    /// [`Self::is_reference_var`] for the variable of the use `id`.
    pub(crate) fn is_reference_use(&self, id: &IdentifierExpr) -> bool {
        matches!(
            self.type_of_local(id),
            Some(Type::Ref(..)) | Some(Type::Borrow { .. }) | Some(Type::Pointer(..))
        )
    }
}
