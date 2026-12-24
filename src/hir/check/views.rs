//===- views.rs - Vx Compiler ----------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A row `q[i]` or a tensor field `h.t` is not a copy: it is a view of its owner's memory,
// and writing through one changes the other. So a view is a borrow of its owner, as `&q`
// is. Binding one records the borrow, and the existing rules then apply: the owner cannot
// be moved (E4007) or written (E4009) while the view is still used, and a view declared
// `mut` is a mutable borrow. A view also cannot outlive its owner (E4005), and cannot be
// stored in a variable that already exists or in a struct field (E4011): those hold a
// tensor of their own, and the view would replace it silently.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use crate::hir::borrow_cx::BorrowKey;
use crate::hir::env::RefProvenance;
use crate::hir::places;

/// What a view borrows: each tensor it may point into, with the path inside it, and where
/// those tensors live (`None` when the checker cannot tell). A view chosen by an `if` or a
/// `match` may point into any of several tensors.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct View {
    pub(crate) owners: Vec<(BorrowKey, Vec<String>)>,
    /// The tensors behind a reference among `owners`: `q` for `rq[1]` with `rq = &q`. The
    /// view keeps them borrowed too, but conflicts are checked on the reference, which
    /// already holds its own borrow of them.
    pub(crate) behind: Vec<(BorrowKey, Vec<String>)>,
    pub(crate) provenance: Option<RefProvenance>,
    /// A broadcast, or a view made from one. It repeats elements, so they are not in one block.
    pub(crate) repeats: bool,
    /// The shared reference (`&`) that the view goes through, as the program names it: `t` for
    /// `t[2]` with `t : &Tensor<..>`. Such a view only allows reading.
    pub(crate) through_shared: Option<String>,
}

impl View {
    /// The tensor to name in a message.
    pub(crate) fn owner(&self) -> &str {
        self.owners
            .first()
            .or_else(|| self.behind.first())
            .map_or("a local tensor", |(k, _)| k.name.as_ref())
    }

    /// The view whichever of `views` was chosen: all their owners, and the provenance that
    /// lives shortest.
    fn join(views: Vec<View>) -> Option<View> {
        let mut views = views.into_iter();
        let mut joined = views.next()?;
        for v in views {
            for o in v.owners {
                if !joined.owners.contains(&o) {
                    joined.owners.push(o);
                }
            }
            for o in v.behind {
                if !joined.behind.contains(&o) {
                    joined.behind.push(o);
                }
            }
            joined.provenance = match (joined.provenance, v.provenance) {
                (Some(a), Some(b)) => Some(RefProvenance::join(a, b)),
                (a, b) => a.or(b),
            };
            joined.repeats |= v.repeats;
            joined.through_shared = joined.through_shared.or(v.through_shared);
        }
        Some(joined)
    }
}

/// View and broadcast facts captured from the tail of an `if` or `match` expression while its
/// branch scopes are still open.
#[derive(Clone, Default)]
pub(crate) struct ExprTailSummary {
    pub(crate) view: Option<View>,
    pub(crate) repeats: bool,
}

impl<'a> TypeChecker<'a> {
    pub(crate) fn view_for(&self, name: &str) -> Option<&View> {
        let key = self.var_key(name)?;
        self.borrow.views.get(&key)
    }

    pub(crate) fn remove_view(&mut self, name: &str) {
        if let Some(key) = self.var_key(name) {
            self.borrow.views.remove(&key);
        }
    }

    pub(crate) fn capture_expr_tail(&self, expr: &Expr, ty: &Type, summary: &mut ExprTailSummary) {
        if self.speculating {
            return;
        }
        if let Some(v) = self.view_of(expr, ty) {
            let v = self.close_branch_view(v, self.scopes.len());
            summary.view = match summary.view.take() {
                Some(prev) => View::join(vec![prev, v]),
                None => Some(v),
            };
        }
        summary.repeats |= self.repeats(expr);
    }

    pub(crate) fn capture_block_tail(
        &self,
        stmts: &[Statement],
        ty: &Type,
        summary: &mut ExprTailSummary,
    ) {
        if let Some(Statement::ExprStmt(e)) = stmts.last() {
            if !e.has_semi {
                self.capture_expr_tail(&e.expr, ty, summary);
            }
        }
    }

    pub(crate) fn record_expr_tail_summary(
        &mut self,
        span: crate::syntax::Span,
        summary: ExprTailSummary,
    ) {
        if self.speculating || span.line == 0 {
            return;
        }
        self.borrow.expr_tails.insert(span, summary);
    }

    /// The view `expr` makes, when it makes one, and its value is a tensor: a field or index
    /// chain, `t.reshape(..)` without `PadMode::Pad`, `t.broadcast(..)`, a view variable, or an `if` or `match` whose value is one of
    /// these. A view of a view, or of a tensor reached through a reference, borrows the
    /// tensor itself.
    pub(crate) fn view_of(&self, expr: &Expr, ty: &Type) -> Option<View> {
        if !matches!(ty, Type::Tensor(..)) {
            return None;
        }
        match expr {
            Expr::Identifier(id) => self.view_for(id.name.as_ref()).cloned(),
            Expr::MemberAccess(m) if self.closure_moves_field(m) => None,
            Expr::IndexAccess(_) | Expr::MemberAccess(_) => {
                let (root, path) = Self::extract_base_and_path(expr)?;
                let mut view = self.view_into(root, path);
                // `h.r[2]` with `h.r : &Tensor<..>`, or `(*t)[2]`.
                if view.through_shared.is_none() {
                    view.through_shared = self.shared_reference_in_named_place(expr);
                }
                Some(view)
            }
            Expr::MethodCall(mc)
                if (mc.method_name.as_ref() == "reshape" && !mc.is_padding_reshape())
                    || mc.method_name.as_ref() == "broadcast" =>
            {
                let mut view = match &*mc.base {
                    Expr::Identifier(id) => self.view_into(id.name.to_string(), Vec::new()),
                    base => self.view_of(base, ty)?,
                };
                for (_, path) in view.owners.iter_mut().chain(&mut view.behind) {
                    places::push_whole(path);
                }
                view.repeats |= mc.method_name.as_ref() == "broadcast";
                Some(view)
            }
            // The views that the branches kept when they ended. A name in them can mean a
            // variable that has ended.
            Expr::If(_) | Expr::Match(_) if self.borrow.expr_views.contains_key(&expr.span()) => {
                View::join(self.borrow.expr_views[&expr.span()].clone())
            }
            Expr::If(i) => {
                if let Some(summary) = self.borrow.expr_tails.get(&i.span) {
                    return summary.view.clone();
                }
                let mut views = self.tail_views(&i.then_block, ty);
                views.extend(self.tail_views(i.else_block.as_deref().unwrap_or(&[]), ty));
                View::join(views)
            }
            Expr::Match(m) => {
                if let Some(summary) = self.borrow.expr_tails.get(&m.span) {
                    return summary.view.clone();
                }
                View::join(
                    m.arms
                        .iter()
                        .flat_map(|a| self.tail_views(&a.body, ty))
                        .collect(),
                )
            }
            _ => None,
        }
    }

    /// `_env.t` in the call of a closure, where the closure holds the tensor `t` itself and not a
    /// reference to it: its body moves `t`. The call takes `t`, so the variable that the call
    /// reads it into owns it.
    pub(crate) fn closure_moves_field(&self, m: &crate::syntax::MemberAccessExpr) -> bool {
        let Some(Type::Struct(name, _)) = &m.struct_ty else {
            return false;
        };
        matches!(&*m.base, Expr::Identifier(id) if id.name.as_ref() == "_env")
            && name.as_ref().starts_with("Closure_")
            && matches!(
                self.struct_field_type(name, &[], &m.member),
                Some(Type::Tensor(..))
            )
    }

    /// The views a block's value can be: its last expression, looked into when it is itself
    /// an `if` or a `match`. A `return` leaves the function, so it is not the block's value.
    fn tail_views(&self, stmts: &[Statement], ty: &Type) -> Vec<View> {
        match stmts.last() {
            Some(Statement::ExprStmt(e)) if !e.has_semi => {
                self.view_of(&e.expr, ty).into_iter().collect()
            }
            _ => Vec::new(),
        }
    }

    /// A view of `path` inside the variable `root`. When `root` is itself a view, or a
    /// reference, the view borrows what `root` borrows.
    pub(crate) fn view_into(&self, root: String, path: Vec<String>) -> View {
        if let Some(outer) = self.view_for(root.as_str()) {
            let extend = |list: &[(BorrowKey, Vec<String>)]| {
                list.iter()
                    .map(|(o, p)| (o.clone(), places::join_paths(p, &path)))
                    .collect()
            };
            return View {
                owners: extend(&outer.owners),
                behind: extend(&outer.behind),
                provenance: outer.provenance,
                repeats: outer.repeats,
                through_shared: outer.through_shared.clone(),
            };
        }
        let root_ty = self.lookup(&root).map(|(t, _)| t.clone());
        if root_ty.as_ref().is_some_and(Self::is_ref_type) {
            let provenance = match self.borrow.current_params.get(root.as_str()) {
                Some(_) => Some(RefProvenance::External),
                None => self.borrow.ref_provenance.get(root.as_str()).copied(),
            };
            // `rq[1]` with `rq = &q` points into `q`: the view keeps `q` borrowed after
            // `rq`'s last use.
            let root_key = self.base_key(&root);
            let repeats = self.refers_to_a_broadcast(&root);
            let behind = self
                .borrow
                .borrowed_by(&root_key)
                .into_iter()
                .map(|(o, p)| (o, places::join_paths(&p, &path)))
                .collect();
            let mut owner_path = path;
            if repeats {
                places::collapse_indices(&mut owner_path);
            }
            let through_shared =
                matches!(root_ty, Some(Type::Borrow { is_mut: false, .. })).then(|| root.clone());
            return View {
                owners: vec![(root_key, owner_path)],
                behind,
                provenance,
                repeats,
                through_shared,
            };
        }
        let (owner, provenance) = match root_ty {
            Some(_) => (
                self.base_key(&root),
                RefProvenance::Local(self.scope_depth_of(&root)),
            ),
            // The owner was declared in a block that has ended: the block of an `if` arm
            // whose value is this view.
            None => (
                BorrowKey::new(root, self.scopes.len() + 1),
                RefProvenance::Local(self.current_scope_depth() + 1),
            ),
        };
        View {
            owners: vec![(owner, path)],
            behind: Vec::new(),
            provenance: Some(provenance),
            repeats: false,
            through_shared: None,
        }
    }

    /// Drops branch-local references from `view` when their scope (`closing_depth`) ends, so a
    /// later block at the same depth with the same name does not inherit a stale borrow. Any
    /// surviving tensor in `behind` that is no longer fronted by a surviving reference moves into
    /// `owners` so conflict and mutability checks still run on it.
    pub(crate) fn close_branch_view(&self, mut view: View, closing_depth: usize) -> View {
        let mut dropped_ref = false;
        view.owners.retain(|(owner, _)| {
            let local_ref = owner.scope_depth >= closing_depth
                && self.type_at_key(owner).is_some_and(Self::is_ref_type);
            dropped_ref |= local_ref;
            !local_ref
        });
        view.behind
            .retain(|(owner, _)| owner.scope_depth < closing_depth);
        if dropped_ref {
            let still_behind: Vec<(BorrowKey, Vec<String>)> = view
                .owners
                .iter()
                .chain(&view.behind)
                .filter(|(owner, _)| self.type_at_key(owner).is_some_and(Self::is_ref_type))
                .flat_map(|(owner, path)| {
                    self.borrow
                        .borrowed_by(owner)
                        .into_iter()
                        .map(|(target, target_path)| {
                            (target, places::join_paths(&target_path, path))
                        })
                })
                .collect();
            let mut remaining_behind = Vec::new();
            for entry in std::mem::take(&mut view.behind) {
                let covered = still_behind.iter().any(|(target, path)| {
                    *target == entry.0 && self.places_may_alias(path, &entry.1)
                });
                if covered {
                    remaining_behind.push(entry);
                } else if !view.owners.contains(&entry) {
                    view.owners.push(entry);
                }
            }
            view.behind = remaining_behind;
        }
        view
    }

    /// `let name = expr`: when `expr` is a view, record that `name` borrows each tensor it
    /// may point into, mutably when `name` is declared `mut`. A closure that uses a view
    /// borrows what the view borrows, for as long as the closure is used.
    pub(crate) fn bind_view(
        &mut self,
        key: &crate::hir::borrow_cx::BorrowKey,
        local: crate::syntax::LocalId,
        is_mut: bool,
        expr: &Expr,
        ty: &Type,
        span: &crate::syntax::Span,
    ) {
        if self.speculating {
            return;
        }
        self.borrow.declared_views.remove(&local);
        if let Expr::StructInit(s) = expr {
            if s.name.starts_with("Closure_") {
                for (_, field) in &s.fields {
                    let captured = match field {
                        Expr::Borrow(b) => &*b.expr,
                        other => other,
                    };
                    let Expr::Identifier(id) = captured else {
                        continue;
                    };
                    // A captured view or reference: check view conflicts before copying borrows
                    // onto `key` so the new closure does not conflict with its own borrow.
                    let Some(from) = self.var_key(id.name.as_ref()) else {
                        continue;
                    };
                    if let Some(view) = self.borrow.views.get(&from).cloned() {
                        let view_is_mut = self.is_mutable(id.name.as_ref());
                        self.borrow_for_view(key, &view, view_is_mut, span);
                    }
                    self.copy_borrows_tracked(&from, key);
                }
                self.borrow.views.remove(key);
                return;
            }
        }
        // In `let r = r[0]` the value reads the view of the old `r`, which has the same key.
        let view = self.view_of(expr, ty);
        self.borrow.views.remove(key);
        let Some(view) = view else {
            self.borrow.view_owners_by_let.remove(span);
            return;
        };
        let owners = view
            .owners
            .iter()
            .map(|(owner, _)| owner.name.to_string())
            .collect();
        self.borrow.view_owners_by_let.insert(*span, owners);
        if let Some(RefProvenance::Local(depth)) = view.provenance {
            if depth > self.current_scope_depth() {
                self.report_block_escape(&key.name, depth, span);
            }
        }
        if let (true, Some(shared)) = (is_mut, &view.through_shared) {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E4006,
                format!(
                    "this view is declared `mut`, but it goes through `{shared}`, a shared \
                     reference (`&`), which only allows reading. Remove the `mut`, or use a \
                     `&mut` reference"
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        } else {
            for (owner, _) in &view.owners {
                // Skip an owner whose block has ended; a live outer owner shadowed by an inner
                // variable of the same name still runs the read-only check at its own scope depth.
                let Some((owner_ty, owner_is_mut)) = self.var_at_key(owner) else {
                    continue;
                };
                let through_reference = Self::is_ref_type(owner_ty);
                if is_mut && !through_reference {
                    let owner_name: &str = owner.name.as_ref();
                    self.changed_vars.insert(owner_name.to_string());
                    if !owner_is_mut {
                        self.report_read_only(
                            owner_name,
                            "a view of it cannot be declared `mut`",
                            span,
                        );
                    }
                }
            }
        }
        self.borrow_for_view(key, &view, is_mut, span);
        self.borrow
            .declared_views
            .insert(local, view.owner().to_string());
        self.borrow.views.insert(key.clone(), view);
    }

    /// Record that `borrower` borrows each tensor `view` may point into.
    fn borrow_for_view(
        &mut self,
        borrower: &crate::hir::borrow_cx::BorrowKey,
        view: &View,
        is_mut: bool,
        span: &crate::syntax::Span,
    ) {
        for (owner, path) in &view.owners {
            if self.type_at_key(owner).is_some() {
                self.check_borrow_conflicts_key(owner, path, is_mut, None, span);
            }
        }
        for (owner, path) in view.owners.iter().chain(&view.behind) {
            if self.type_at_key(owner).is_none() {
                continue;
            }
            self.borrow
                .record(owner, BorrowRecord::held_by(borrower, is_mut, path.clone()));
            if is_mut {
                self.consteval_forget(owner.name.as_ref());
                // A write through the view changes `owner`, so its facts end here, as at
                // `&mut owner`. The borrow checker refuses a read that could start a new one.
                self.note_a_change_to_variable(owner.name.to_string());
            }
        }
    }

    /// `return expr` of a view, where the function returns a tensor by value. A view of this
    /// function's own tensor is gone once the function returns (E4005). The caller of any other
    /// view would get a copy, and its writes would not reach the owner (E4011).
    pub(crate) fn check_view_return(&mut self, expr: &Expr, ty: &Type, span: &crate::syntax::Span) {
        if self.speculating {
            return;
        }
        let what = match self.view_of(expr, ty) {
            Some(
                view @ View {
                    provenance: Some(RefProvenance::Local(_)),
                    ..
                },
            ) => {
                let owner = view.owner();
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E4005,
                    format!(
                        "this returns a view of `{owner}`, a tensor this function owns, which is \
                         gone once the function returns. Take `{owner}` by reference (`&`), and \
                         return the view as a reference, so it points into the caller's tensor"
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
                return;
            }
            Some(view) => format!("a view of `{}`", view.owner()),
            None if self.is_foreign_view(expr) => "a view of memory from a raw pointer".to_string(),
            None => return,
        };
        let ty = match ty {
            Type::Tensor(..) => ty.to_string(),
            _ => "Tensor<..>".to_string(),
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4011,
            format!(
                "this returns {what} as a tensor of its own. The caller would get a copy, and \
                 its writes would not reach the memory of the view. Return a reference \
                 (`-> &{ty}` or `-> &mut {ty}`) to give the caller the view, or return \
                 `.clone()` to give it a copy"
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// Where the memory points that the variable `name` is a view of, when `name` is bound to
    /// a view of memory from a raw pointer. The inner `Option` is `None` when the checker
    /// cannot tell.
    pub(crate) fn foreign_view_of(&self, name: &str) -> Option<Option<RefProvenance>> {
        let key = self.var_key(name)?;
        self.borrow.foreign_views.get(&key).copied()
    }

    /// Whether the variable `name` is bound to a view of memory from a `*const` pointer.
    pub(crate) fn is_const_view(&self, name: &str) -> bool {
        self.var_key(name)
            .is_some_and(|key| self.borrow.const_views.contains(&key))
    }

    /// `tensor_view_1d(..)` or `tensor_view_2d(..)`, or a variable bound to one.
    fn is_foreign_view(&self, expr: &Expr) -> bool {
        match crate::syntax::expr::bare_unsafe_value(expr) {
            Expr::Identifier(id) => self.foreign_view_of(id.name.as_ref()).is_some(),
            e => Self::views_foreign_memory(e),
        }
    }

    /// `target = expr` where `target` is a variable or a field path (`t`, `h.t`) and `expr`
    /// a view: E4011. Writing into an element or a row, `p[i] = q[j]`, copies, and is fine.
    pub(crate) fn check_view_assign(&mut self, lhs: &Expr, rhs: &Expr, ty: &Type) {
        if !matches!(lhs, Expr::Identifier(_) | Expr::MemberAccess(_)) {
            return;
        }
        let mut place = lhs;
        while let Expr::MemberAccess(m) = place {
            place = &m.base;
        }
        if !matches!(place, Expr::Identifier(_)) {
            return;
        }
        if let Some((root, path)) = Self::extract_base_and_path(lhs) {
            let name = std::iter::once(root)
                .chain(path)
                .collect::<Vec<_>>()
                .join(".");
            self.check_view_stored(&format!("`{name}`"), rhs, ty);
        }
    }

    /// E4011 when `value` is a view and is stored in `what`, which holds a tensor of its own:
    /// a variable that already exists, or a struct field.
    pub(crate) fn check_view_stored(&mut self, what: &str, value: &Expr, ty: &Type) {
        if self.speculating {
            return;
        }
        let Some(view) = self.view_of(value, ty) else {
            self.check_spawn_capture_moved(value);
            return;
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4011,
            format!(
                "this stores a view of `{owner}` in {what}, which holds a tensor of its own. A \
                 view shares `{owner}`'s memory and is not a copy; bind it to a new variable \
                 with `let` instead",
                owner = view.owner()
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(&value.span())),
        );
    }

    /// `f(q[1])` where `f` takes a tensor by value: E4011. The function would own memory
    /// that is `q`'s. A row passed to a `&Tensor` parameter is fine.
    pub(crate) fn check_views_passed_by_value(
        &mut self,
        callee: &str,
        params: &[Type],
        args: &[Expr],
    ) {
        if self.speculating {
            return;
        }
        for (param, arg) in params.iter().zip(args) {
            let Some(view) = self.view_of(arg, param) else {
                if !matches!(param, Type::Borrow { .. } | Type::Ref(..)) {
                    self.check_spawn_capture_moved(arg);
                }
                continue;
            };
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E4011,
                format!(
                    "this passes a view of `{owner}` to `{callee}`, which takes a tensor of its \
                     own. A view shares `{owner}`'s memory and is not a copy; pass a copy with \
                     `.clone()`, or make `{callee}` take the tensor by reference (`&`)",
                    owner = view.owner()
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(&arg.span())),
            );
        }
    }

    /// Whether `name` is a broadcast view or a reference that may point to one.
    /// A broadcast repeats elements, so different indices on it can alias.
    pub(crate) fn is_broadcast_root(&self, name: &str) -> bool {
        self.view_for(name).is_some_and(|v| v.repeats) || self.refers_to_a_broadcast(name)
    }

    /// Whether `expr` is a broadcast, or a view made from one, such as a row of it. A broadcast
    /// repeats elements with a stride of 0, so its elements are not in one block of memory.
    pub(crate) fn repeats(&self, expr: &Expr) -> bool {
        let tail = |stmts: &[Statement]| matches!(stmts.last(), Some(Statement::ExprStmt(e)) if !e.has_semi && self.repeats(&e.expr));
        match expr {
            Expr::MethodCall(mc) => match mc.method_name.as_ref() {
                "broadcast" => true,
                "reshape" => self.repeats(&mc.base),
                _ => false,
            },
            Expr::Identifier(id) => self.is_broadcast_root(id.name.as_ref()),
            Expr::IndexAccess(ix) => self.repeats(&ix.base),
            Expr::MemberAccess(m) => self.repeats(&m.base),
            Expr::Borrow(b) => self.repeats(&b.expr),
            Expr::If(i) => {
                if let Some(summary) = self.borrow.expr_tails.get(&i.span) {
                    return summary.repeats;
                }
                tail(&i.then_block) || tail(i.else_block.as_deref().unwrap_or(&[]))
            }
            Expr::Match(m) => {
                if let Some(summary) = self.borrow.expr_tails.get(&m.span) {
                    return summary.repeats;
                }
                m.arms.iter().any(|a| tail(&a.body))
            }
            _ => false,
        }
    }

    /// Whether `name`, a `&` variable, may point to a broadcast, or to a view made from one.
    fn refers_to_a_broadcast(&self, name: &str) -> bool {
        self.local_of(name)
            .is_some_and(|local| self.borrow.refs_to_broadcasts.contains(&local))
    }

    /// `let name = value` or `name = value`, where `name` has the type `ty`: record whether
    /// `name` now may point to a broadcast. It records only a `&`, because a `&mut` of a broadcast
    /// got E4019 already.
    pub(crate) fn note_reference_to_a_broadcast(&mut self, name: &str, value: &Expr, ty: &Type) {
        if self.speculating {
            return;
        }
        let Some(key) = self.local_of(name) else {
            return;
        };
        if matches!(ty, Type::Borrow { is_mut: false, .. }) && self.repeats(value) {
            self.borrow.refs_to_broadcasts.insert(key);
        } else if self
            .scope_of(name)
            .is_some_and(|scope| scope + 1 == self.scopes.len())
        {
            self.borrow.refs_to_broadcasts.remove(&key);
        }
    }

    /// E4018 when `expr`, a tensor of type `ty`, is a broadcast or a view made from one, and goes
    /// to `to`, which needs the elements in one block of memory.
    pub(crate) fn check_not_a_broadcast(&mut self, expr: &Expr, ty: &Type, to: &str) {
        let tensor = match ty {
            Type::Borrow { inner, .. } | Type::Ref(inner, _) => inner.as_ref(),
            t => t,
        };
        // A `&mut` borrow of a broadcast already got E4019.
        let mut_borrow = matches!(expr, Expr::Borrow(b) if b.is_mut);
        if self.speculating
            || mut_borrow
            || !matches!(tensor, Type::Tensor(..))
            || !self.repeats(expr)
        {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4018,
            format!(
                "this is a broadcast, or a view made from one, and {to} needs the elements of a \
                 tensor in one block of memory. A broadcast repeats its elements and does not \
                 copy them. Pass a copy, made with `.clone()`"
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(&expr.span())),
        );
    }

    /// E4018 for each tensor that a closure captures and that is a broadcast, or a view made from
    /// one. The closure keeps a reference to the tensor, which needs its elements in one block
    /// of memory. The error points at the first use of the tensor in `body`. A closure in `body`
    /// that captures the tensor reported it already.
    pub(crate) fn check_captures_not_broadcasts(
        &mut self,
        captures: &[(crate::symbol::Symbol, Type)],
        uses: &[(crate::symbol::Symbol, crate::syntax::Span)],
        body: &Expr,
        closure: &crate::syntax::Span,
    ) {
        if self.speculating {
            return;
        }
        let mut inner_closures = Vec::new();
        crate::syntax::visit_expr(body, &mut |e| {
            if let Expr::StructInit(s) = e {
                if s.made_by_the_compiler && s.name.starts_with("Closure_") {
                    inner_closures.push(s.span);
                }
            }
        });
        for (name, ty) in captures {
            let what = match ty {
                Type::Tensor(..) if self.view_for(name.as_ref()).is_some_and(|v| v.repeats) => "is",
                Type::Borrow { .. } if self.refers_to_a_broadcast(name.as_ref()) => "refers to",
                _ => continue,
            };
            let mut used_here = uses.iter().filter(|(used, _)| used == name).peekable();
            let at = match used_here.peek() {
                None => *closure,
                Some(_) => match used_here.find(|(_, span)| !inner_closures.contains(span)) {
                    Some((_, span)) => *span,
                    None => continue,
                },
            };
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E4018,
                format!(
                    "this closure captures `{name}`, which {what} a broadcast or a view made \
                     from one. A closure needs the elements of a tensor that it captures in one \
                     block of memory. A broadcast repeats its elements and does not copy them. \
                     Capture a copy, made with `.clone()`"
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(&at)),
            );
        }
    }

    /// E4019 when `place`, which `what` changes, is a broadcast or a view made from one. An
    /// element of a broadcast shows at many indexes, so a write would change all of them. A
    /// write through a `&`, or through a view made through one, gets E4006 instead.
    pub(crate) fn check_broadcast_not_written(
        &mut self,
        place: &Expr,
        what: &str,
        span: &crate::syntax::Span,
    ) {
        if self.speculating || !self.repeats(place) || self.writes_through_a_shared_reference(place)
        {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4019,
            format!(
                "{what} a broadcast, or a view made from one. A broadcast is read-only, because \
                 each element of its tensor shows at many indexes. Write to the tensor itself, or \
                 to a copy made with `.clone()`"
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// Whether `place` goes through a shared reference (`&`): `r[0]` with `r : &T`, or `row[0]`
    /// with `row` a view through one, as after `let row = r[1]`.
    fn writes_through_a_shared_reference(&self, place: &Expr) -> bool {
        self.shared_reference_in_place(place).is_some()
            || Self::extract_base_and_path(place).is_some_and(|(root, _)| {
                self.view_for(root.as_str())
                    .is_some_and(|v| v.through_shared.is_some())
            })
    }

    /// E4018 for each argument of a call to `callee` that is a broadcast, or a view made from
    /// one. A view of a variable that a parameter takes by value already gets E4011.
    pub(crate) fn check_broadcasts_passed(
        &mut self,
        callee: &str,
        params: &[Type],
        args: &[&Expr],
    ) {
        for (param, arg) in params.iter().zip(args) {
            self.check_broadcast_goes_to(arg, param, &format!("`{callee}`"));
        }
    }

    /// E4018 when `value` goes to `to`, which takes a value of type `ty`, and `value` is a
    /// broadcast or a view made from one. A view that `to` takes by value already got E4011.
    pub(crate) fn check_broadcast_goes_to(&mut self, value: &Expr, ty: &Type, to: &str) {
        let by_value = !matches!(ty, Type::Borrow { .. } | Type::Ref(..));
        if by_value && self.view_of(value, ty).is_some() {
            return;
        }
        self.check_not_a_broadcast(value, ty, to);
    }
}
